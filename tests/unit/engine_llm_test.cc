// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The LLM serving adapter (runtime/serving.h) on the fake device
// backend: Llm's own conversation code (prompt sessions, generation
// sessions, waves, spills, turn checkpoints, kept conversations) over the
// shared runner, its step programs the fake step source's in its logits
// mode (tests/support/fake_step_source.h). A head row there names a token
// that follows from the row's token and position alone, but only while the
// target's state holds every earlier position; so an uninterrupted chain
// of choices is what every generation must reproduce exactly: plain,
// greedy on the device, speculative with two drafters (an MTP-like one
// that catches up and a DSpark-like block one, cascaded), joined in waves,
// after a spill, a turn checkpoint's restore, a recovery, and a restart
// that adopts the conversation from its kept record (D-105, version 2: a
// spill file a stage), where an old record of version 1 is refused.

#include <gmock/gmock.h>
#include <sys/stat.h>
#include <unistd.h>

#include <fstream>

#include "engine/support.h"
#include "llm_fixture.h"
#include "memory/reclaim.h"
#include "providers/device_runtime.h"
#include "runtime/adaptive_draft_prior.h"
#include "runtime/media_key.h"
#include "scheduler/commands.h"

namespace {
using namespace llmp::test_support::llm_fixture;
class EngineLlmTest : public LlmFixture {};

// Snapshot payload and variable metadata have one catalog charge. These are
// integration controls over the real slot copy/restore path on the fake node;
// no test receives a writable pointer into the opaque snapshot.
namespace {
// Pads the partial prompt so its first verify starts 253 cells in: its three
// real rows end at the 256-cell read class.
constexpr std::int32_t kPadding = 230;
// The head's cycle by position (StartHistoryOnly): n tokens after a prompt of `size`.
std::vector<std::int32_t> CycleAfter(std::size_t size, std::size_t n) {
  std::vector<std::int32_t> out;
  for (std::size_t i = 0; i < n; ++i) out.push_back(static_cast<std::int32_t>(10 + (size + i) % 4));
  return out;
}
}  // namespace

TEST_F(EngineLlmTest, MixedVerifyKeepsEachOwnersDeviceOrSampledOutputAndCompletedChain) {
  native_outputs_ = true;
  mixed_outputs_ = true;
  Start(true, true);
  const std::array prompts{Prompt(17, 3), Prompt(23, 5)};
  Open({&BranchAt(0), &BranchAt(1)});
  std::array<rt::Generation, 2> outputs;
  std::array<rt::GenerateOptions, 2> owned_options{};
  const auto finish = [](rt::Llm::GenerationSession* session) {
    if (!session) return;
    if (!session->done()) session->Cancel();
    (void)session->Finish();
    delete session;
  };
  std::array<std::unique_ptr<rt::Llm::GenerationSession, decltype(finish)>, 2> sessions;
  for (std::size_t i = 0; i < 2; ++i) {
    std::vector<float> head;
    std::uint32_t reused = 0;
    ASSERT_TRUE(BranchAt(i).PreparePrompt(prompts[i], 0, head, reused));
    auto& options = owned_options[i];
    options.max_tokens = 16;
    options.stop = false;
    if (i == 1)
      options.sampling =
          llmp::execution::SamplingParams{.temperature = 1, .top_k = 1, .top_p = 1, .min_p = 0};
    auto opened = BranchAt(i).BeginGeneration(head, options, outputs[i]);
    ASSERT_TRUE(opened);
    sessions[i].reset(opened->release());
  }
  for (unsigned guard = 0; guard < 32; ++guard) {
    std::vector<rt::Llm::GenerationSession*> active;
    for (auto& session : sessions)
      if (!session->done()) active.push_back(session.get());
    if (active.empty()) break;
    ASSERT_TRUE(llm_->RunGenerationWave(active));
  }
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    ASSERT_TRUE(sessions[i]->done());
    ASSERT_TRUE(sessions[i]->Finish());
    EXPECT_EQ(outputs[i].tokens, Chain(prompts[i], 16));
  }
  EXPECT_TRUE(std::ranges::any_of(source_->built(), [](const auto& built) {
    return !built.measuring && built.shape.phase == pl::Phase::kVerify &&
           built.shape.segments.size() == 2 &&
           built.shape.segments[0].greedy != built.shape.segments[1].greedy;
  }));
  Close();
}

TEST_F(EngineLlmTest, MixedCausalUnitKeepsEachRoleResultHistoryAndNextStep) {
  mixed_causal_ = mixed_outputs_ = true;
  Start(false, false);
  Open({&BranchAt(0), &BranchAt(1)});
  auto ready = ReadyCausal();
  ASSERT_TRUE(ready) << Failed(ready).value_or("");
  auto& sessions = **ready;
  const auto before = source_->executed();
  // /metrics' counts (D-044): the warm prompt's rows and its first token.
  EXPECT_EQ(llm_->counts().prompt_rows, sessions.original.size());
  EXPECT_EQ(llm_->counts().generated_tokens, 1U);
  const std::array prompts{sessions.prompt.get()};
  const std::array generations{sessions.generation.get()};
  const std::array<rt::PrefillGoOn, 1> callbacks{};
  ASSERT_TRUE(llm_->RunCausalWave(prompts, callbacks, generations));
  EXPECT_EQ(source_->executed(), before + 1);
  EXPECT_EQ(llm_->counts().joined_causal_steps, 1U);
  EXPECT_EQ(llm_->counts().joined_causal_rows, sessions.incoming.size() + 1);
  // The mixed wave's prompt rows and its decode row's token.
  EXPECT_EQ(llm_->counts().prompt_rows, sessions.original.size() + sessions.incoming.size());
  EXPECT_EQ(llm_->counts().generated_tokens, 2U);
  EXPECT_EQ(BranchAt(1).history(), sessions.incoming);
  EXPECT_EQ(sessions.out.tokens, Chain(sessions.original, 2));
  EXPECT_EQ(llm_->runner().slots().positions(0), sessions.original.size() + 1);
  EXPECT_EQ(llm_->runner().slots().positions(1), sessions.incoming.size());
  EXPECT_TRUE(std::ranges::any_of(source_->built(), [](const auto& built) {
    return !built.measuring && built.shape.phase == pl::Phase::kPrefill &&
           built.shape.segments.size() == 2 &&
           built.shape.segments[0].origin_phase == pl::Phase::kDecode &&
           built.shape.segments[0].greedy && !built.shape.segments[1].greedy;
  }));
  ASSERT_TRUE(sessions.prompt->done());
  const auto last = sessions.prompt->last();
  ASSERT_TRUE(sessions.prompt->Finish());
  while (!sessions.generation->done()) ASSERT_TRUE(llm_->RunGenerationWave(generations));
  ASSERT_TRUE(sessions.generation->Finish());
  EXPECT_EQ(sessions.out.tokens, Chain(sessions.original, sessions.options.max_tokens));
  rt::Generation next;
  ASSERT_TRUE(BranchAt(1).Generate(last, sessions.options, next));
  EXPECT_EQ(next.tokens, Chain(sessions.incoming, sessions.options.max_tokens));
  EXPECT_EQ(llm_->counts().generated_tokens, sessions.out.tokens.size() + next.tokens.size());
  Close();
}

// /metrics' counts (D-044): a turn runs only the prompt rows past its
// reuse, and every token a generation commits counts once, speculative
// verifies' kept tokens included; the state's positions are what
// vllm:kv_cache_usage_perc reads.
TEST_F(EngineLlmTest, MetricsCountPromptRowsPastTheReuseAndEveryCommittedToken) {
  Start(true, true);
  Open({&BranchAt(0)});
  const auto first = Prompt(40, 3);
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(first, 0, head, reused));
  EXPECT_EQ(reused, 0U);
  EXPECT_EQ(llm_->counts().prompt_rows, first.size());
  rt::GenerateOptions options;
  options.max_tokens = 12;
  options.stop = false;
  rt::Generation out;
  ASSERT_TRUE(BranchAt(0).Generate(head, options, out));
  EXPECT_EQ(out.tokens, Chain(first, 12));
  EXPECT_GT(llm_->counts().speculative_units, 0U);
  // vLLM's num_drafts: the units that proposed drafts, never more.
  EXPECT_GT(llm_->counts().drafted, 0U);
  EXPECT_GT(llm_->counts().drafts, 0U);
  EXPECT_LE(llm_->counts().drafts, llm_->counts().speculative_units);
  EXPECT_LE(llm_->counts().drafts, llm_->counts().drafted);
  EXPECT_EQ(llm_->counts().generated_tokens, out.tokens.size());

  auto second = first;
  second.insert(second.end(), out.tokens.begin(), out.tokens.end());
  const auto more = Prompt(9, 5);
  second.insert(second.end(), more.begin(), more.end());
  ASSERT_TRUE(BranchAt(0).PreparePrompt(second, 0, head, reused));
  EXPECT_GE(reused, first.size());
  EXPECT_EQ(llm_->counts().prompt_rows, first.size() + (second.size() - reused));
  EXPECT_EQ(llm_->StatePositions(BranchAt(0)), second.size());
  Close();
}

TEST_F(EngineLlmTest, MixedCausalWaveRunsSpeculativeVerificationWithPrefill) {
  mixed_causal_ = mixed_outputs_ = true;
  Start(/*drafters=*/true, /*speculate=*/true);
  EXPECT_TRUE(llm_->supports_causal_waves());
  Open({&BranchAt(0), &BranchAt(1)});
  auto ready = ReadyCausal();
  ASSERT_TRUE(ready) << Failed(ready).value_or("");
  auto& sessions = **ready;
  const auto before_steps = llm_->counts().joined_causal_steps;
  const auto before_spec = llm_->counts().speculative_units;
  const std::array prompts{sessions.prompt.get()};
  const std::array generations{sessions.generation.get()};
  const std::array<rt::PrefillGoOn, 1> callbacks{};
  ASSERT_TRUE(llm_->RunCausalWave(prompts, callbacks, generations));

  EXPECT_EQ(llm_->counts().joined_causal_steps, before_steps + 1);
  EXPECT_GT(llm_->counts().speculative_units, before_spec);
  EXPECT_GT(llm_->counts().drafted, 0U);
  EXPECT_FALSE(sessions.out.tokens.empty());
  EXPECT_EQ(BranchAt(1).history(), sessions.incoming);

  EXPECT_TRUE(std::ranges::any_of(source_->built(), [](const auto& built) {
    return !built.measuring && built.shape.phase == pl::Phase::kPrefill &&
           built.shape.segments.size() >= 2 &&
           std::ranges::any_of(built.shape.segments,
                               [](const auto& s) { return s.origin_phase == pl::Phase::kVerify; });
  }));

  ASSERT_TRUE(sessions.prompt->done());
  ASSERT_TRUE(sessions.prompt->Finish()) << Why(sessions.prompt->Finish());
  while (!sessions.generation->done()) ASSERT_TRUE(llm_->RunGenerationWave(generations));
  ASSERT_TRUE(sessions.generation->Finish()) << Why(sessions.generation->Finish());
  EXPECT_EQ(sessions.out.tokens, Chain(sessions.original, sessions.options.max_tokens));
  Close();
}

// A mixed causal wave of a prompt chunk, a speculative unit (its history
// proposes a draft) and a non-speculative one (it proposes none, so it takes
// a device greedy segment): the wave's non-speculative outcome reads its
// 4-byte device token, not a logits row.
TEST_F(EngineLlmTest, MixedCausalWaveMapsNonSpeculativeDeviceGreedyBesideSpeculativeUnit) {
  using Wave = llmp::execution::AdaptiveWaveMode;
  wave_mode_.emplace(Wave::Costs{}, Wave::Force::kSpeculative);
  native_outputs_ = true;
  mixed_causal_ = true;
  slot_count_ = 3;
  StartHistoryOnly();
  EXPECT_TRUE(llm_->supports_causal_waves());
  std::vector<std::int32_t> matching;
  for (std::int32_t q = 0; q < 40; ++q) matching.push_back(10 + q % 4);
  const std::vector<std::int32_t> unique{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  const std::array<const std::vector<std::int32_t>*, 2> originals{&matching, &unique};
  Open({&BranchAt(0), &BranchAt(1), &BranchAt(2)});
  std::array<rt::Generation, 2> outputs;
  std::array<rt::GenerateOptions, 2> options;  // outlive the sessions
  std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> sessions;
  for (std::size_t i = 0; i < 2; ++i) {
    std::vector<float> head;
    std::uint32_t reused = 0;
    ASSERT_TRUE(BranchAt(i).PreparePrompt(*originals[i], 0, head, reused));
    options[i].max_tokens = 8;
    options[i].stop = false;
    auto opened = BranchAt(i).BeginGeneration(head, options[i], outputs[i]);
    ASSERT_TRUE(opened);
    sessions[i].reset(opened->release());
  }
  const auto incoming = Prompt(5, 9);
  auto prompt = BranchAt(2).BeginPrompt(incoming);
  ASSERT_TRUE(prompt) << Failed(prompt).value_or("");
  while (!(*prompt)->done()) {
    const auto next = (*prompt)->NextUnit();
    ASSERT_TRUE(next) << Failed(next).value_or("");
    if (next->phase == rt::Llm::PromptSession::Phase::kChunk) break;
    ASSERT_TRUE((*prompt)->Advance());
  }
  const auto before_greedy = llm_->counts().greedy_tokens;
  const auto before_spec = llm_->counts().speculative_units;
  const std::array prompts{prompt->get()};
  const std::array generations{sessions[0].get(), sessions[1].get()};
  const std::array<rt::PrefillGoOn, 1> callbacks{};
  ASSERT_TRUE(llm_->RunCausalWave(prompts, callbacks, generations));
  EXPECT_GT(llm_->counts().speculative_units, before_spec)
      << llm_->counts().joined_causal_steps << ' ' << llm_->counts().drafted << ' '
      << llm_->counts().greedy_tokens;
  EXPECT_GT(llm_->counts().greedy_tokens, before_greedy);
  EXPECT_EQ(BranchAt(2).history(), incoming);
  ASSERT_TRUE((*prompt)->done());
  ASSERT_TRUE((*prompt)->Finish());
  for (unsigned guard = 0; guard < 64; ++guard) {
    std::vector<rt::Llm::GenerationSession*> active;
    for (auto& session : sessions)
      if (!session->done()) active.push_back(session.get());
    if (active.empty()) break;
    ASSERT_TRUE(llm_->RunGenerationWave(active));
  }
  for (std::size_t i = 0; i < 2; ++i) {
    ASSERT_TRUE(sessions[i]->done());
    ASSERT_TRUE(sessions[i]->Finish());
    EXPECT_EQ(outputs[i].tokens, CycleAfter(originals[i]->size(), 8)) << i;
  }
  Close();
}

TEST_F(EngineLlmTest, MixedCausalWaveFallsBackToPlainDecodeWhenAdaptiveModeSelectsPlain) {
  using Wave = llmp::execution::AdaptiveWaveMode;
  wave_mode_.emplace(Wave::Costs{}, Wave::Force::kPlain);
  mixed_causal_ = mixed_outputs_ = true;
  Start(/*drafters=*/true, /*speculate=*/true);
  EXPECT_TRUE(llm_->supports_causal_waves());
  Open({&BranchAt(0), &BranchAt(1)});
  auto ready = ReadyCausal();
  ASSERT_TRUE(ready) << Failed(ready).value_or("");
  auto& sessions = **ready;
  const auto before_steps = llm_->counts().joined_causal_steps;
  const auto before_spec = llm_->counts().speculative_units;
  const auto before_drafted = llm_->counts().drafted;
  const std::array prompts{sessions.prompt.get()};
  const std::array generations{sessions.generation.get()};
  const std::array<rt::PrefillGoOn, 1> callbacks{};
  ASSERT_TRUE(llm_->RunCausalWave(prompts, callbacks, generations));

  EXPECT_EQ(llm_->counts().joined_causal_steps, before_steps + 1);
  EXPECT_EQ(llm_->counts().speculative_units, before_spec + 1);
  EXPECT_EQ(llm_->counts().drafted, before_drafted);
  EXPECT_EQ(sessions.out.tokens, Chain(sessions.original, 2));
  EXPECT_EQ(BranchAt(1).history(), sessions.incoming);

  EXPECT_TRUE(std::ranges::any_of(source_->built(), [](const auto& built) {
    return !built.measuring && built.shape.phase == pl::Phase::kPrefill &&
           built.shape.segments.size() >= 2 &&
           std::ranges::any_of(built.shape.segments,
                               [](const auto& s) { return s.origin_phase == pl::Phase::kDecode; });
  }));

  ASSERT_TRUE(sessions.prompt->done());
  ASSERT_TRUE(sessions.prompt->Finish()) << Why(sessions.prompt->Finish());
  while (!sessions.generation->done()) ASSERT_TRUE(llm_->RunGenerationWave(generations));
  ASSERT_TRUE(sessions.generation->Finish()) << Why(sessions.generation->Finish());
  EXPECT_EQ(sessions.out.tokens, Chain(sessions.original, sessions.options.max_tokens));
  Close();
}

TEST_F(EngineLlmTest, MixedCausalPromptTokenHandoffKeepsBothOwnersAndPendingAnchor) {
  mixed_causal_ = mixed_outputs_ = true;
  Start(false, false);
  Open({&BranchAt(0), &BranchAt(1)});
  auto ready = ReadyCausal(true);
  ASSERT_TRUE(ready) << Failed(ready).value_or("");
  auto& sessions = **ready;
  const auto before = llm_->counts().greedy_tokens;
  const std::array prompts{sessions.prompt.get()};
  const std::array generations{sessions.generation.get()};
  const std::array<rt::PrefillGoOn, 1> callbacks{};
  ASSERT_TRUE(llm_->RunCausalWave(prompts, callbacks, generations));
  EXPECT_EQ(llm_->counts().greedy_tokens - before, 2U);
  EXPECT_TRUE(sessions.prompt->has_device_token());
  EXPECT_TRUE(sessions.prompt->last().empty());
  EXPECT_EQ(BranchAt(1).history(), sessions.incoming);
  rt::Generation out;
  auto begun = sessions.prompt->BeginGeneration(sessions.options, out);
  ASSERT_TRUE(begun) << Failed(begun).value_or("");
  auto second = std::move(*begun);
  while (!second->done()) ASSERT_TRUE(second->RunScalarStep());
  ASSERT_TRUE(second->Finish());
  EXPECT_EQ(out.tokens, Chain(sessions.incoming, sessions.options.max_tokens));
  while (!sessions.generation->done()) ASSERT_TRUE(llm_->RunGenerationWave(generations));
  ASSERT_TRUE(sessions.generation->Finish());
  EXPECT_EQ(sessions.out.tokens, Chain(sessions.original, sessions.options.max_tokens));
  Close();
}

TEST_F(EngineLlmTest, MixedCausalPromptCancellationLeavesItsPeerAndCursorExact) {
  mixed_causal_ = mixed_outputs_ = true;
  Start(false, false);
  Open({&BranchAt(0), &BranchAt(1)});
  auto ready = ReadyCausal();
  ASSERT_TRUE(ready) << Failed(ready).value_or("");
  auto& sessions = **ready;
  const auto before = source_->executed();
  unsigned calls = 0;
  const std::array<rt::PrefillGoOn, 1> callbacks{[&](std::uint32_t rows) {
    EXPECT_EQ(rows, sessions.incoming.size());
    ++calls;
    return false;
  }};
  const std::array prompts{sessions.prompt.get()};
  const std::array generations{sessions.generation.get()};
  ASSERT_TRUE(llm_->RunCausalWave(prompts, callbacks, generations));
  EXPECT_EQ(calls, 1U);
  EXPECT_EQ(source_->executed(), before + 1);
  EXPECT_TRUE(sessions.prompt->done());
  EXPECT_EQ(llm_->runner().slots().positions(1), 0U);
  EXPECT_TRUE(BranchAt(1).history().empty());
  EXPECT_EQ(sessions.out.tokens, Chain(sessions.original, 2));
  ASSERT_TRUE(sessions.prompt->Finish());
  while (!sessions.generation->done()) ASSERT_TRUE(llm_->RunGenerationWave(generations));
  ASSERT_TRUE(sessions.generation->Finish());
  EXPECT_EQ(sessions.out.tokens, Chain(sessions.original, sessions.options.max_tokens));
  EXPECT_EQ(calls, 1U);
  Close();
}

TEST_F(EngineLlmTest, MixedCausalUnknownWorkPublishesNeitherOwnersOutputs) {
  mixed_causal_ = mixed_outputs_ = true;
  Start(false, false);
  Open({&BranchAt(0), &BranchAt(1)});
  auto ready = ReadyCausal();
  ASSERT_TRUE(ready) << Failed(ready).value_or("");
  auto& sessions = **ready;
  source_->options().positioned = true;
  source_->options().fail_run = kn::StepError::kUnknown;
  source_->options().fail_phase = pl::Phase::kPrefill;
  const auto before = source_->executed();
  const auto output_before = sessions.out.tokens;
  const std::array prompts{sessions.prompt.get()};
  const std::array generations{sessions.generation.get()};
  const std::array<rt::PrefillGoOn, 1> callbacks{};
  (void)llm_->RunCausalWave(prompts, callbacks, generations);
  EXPECT_EQ(source_->executed(), before + 1);  // Real queued numeric fault fired.
  EXPECT_FALSE(sessions.prompt->last_unit_result());
  EXPECT_EQ(sessions.out.tokens, output_before);
  EXPECT_FALSE(llm_->runner().slots().usable(0));
  EXPECT_FALSE(llm_->runner().slots().usable(1));
  EXPECT_TRUE(sessions.prompt->done());
  EXPECT_TRUE(sessions.generation->done());
  EXPECT_FALSE(sessions.prompt->Finish());
  EXPECT_FALSE(sessions.generation->Finish());
  sessions.prompt.reset();
  sessions.generation.reset();
  source_->options().fail_run.reset();
  std::ignore = node_->EndRequest(0);
  ASSERT_TRUE(node_->Job(
      llmp::catalog::Closure{},
      [](llmp::providers::NativeStream) { return llmp::scheduler::JobResult::kQueued; },
      "fencing the test's stream", 0));
  ASSERT_TRUE(llm_->RecoverInPlace());
}

TEST_F(EngineLlmTest, ScoringBatchesGrowPastDecodeCapacityWithoutLosingAnyLikelihoodRow) {
  private_score_ = true;
  Start(false, false);
  const auto prompt = Prompt(2 * kChunk + 5, 3);
  auto& branch = BranchAt(0);
  Open({&branch});
  std::vector<float> last;
  std::size_t scores = 0;
  rt::PrefillRun run;
  const auto scored = branch.ScorePrompt(
      prompt, last,
      [&](std::int32_t token, std::span<const float> row) {
        EXPECT_EQ(token, prompt[scores + 1]);
        EXPECT_EQ(ArgmaxOf(row),
                  ts::FakeLogit(prompt[scores], static_cast<std::int32_t>(scores), kWidth));
        ++scores;
        return true;
      },
      {}, &run);
  ASSERT_TRUE(scored) << Why(scored);
  EXPECT_EQ(scores, prompt.size() - 1);
  EXPECT_EQ(run.end, prompt.size());
  EXPECT_EQ(run.published, prompt.size() - 1);
  EXPECT_LT(run.chunks, prompt.size());
  EXPECT_EQ(branch.history(), prompt);
  EXPECT_EQ(ArgmaxOf(last),
            ts::FakeLogit(prompt.back(), static_cast<std::int32_t>(prompt.size() - 1), kWidth));
  EXPECT_TRUE(std::ranges::any_of(source_->built(), [](const auto& build) {
    return build.shape.phase == pl::Phase::kScore && build.shape.segments.front().rows > 1;
  }));
  Close();
}

TEST_F(EngineLlmTest, ScoringCapacityBackoffRetriesWholeUntouchedBatchAndPublishesAllRows) {
  private_score_ = true;
  score_workspace_ = true;
  // Actual F32 head bytes, not an injected refusal or an invented row quota.
  // The ordinary one-row-per-owner setup fits; larger batches must compete
  // for the same 128-extent node budget as device, DMA and owned outputs.
  score_width_ = 1U << 20;
  Start(false, false);
  node_->SetHostFloor(0);
  const auto prompt = Prompt(kChunk + 5, 9);
  auto& branch = BranchAt(0);
  Open({&branch});
  std::size_t scores = 0;
  auto session =
      branch.BeginScoringPrompt(prompt, [&](std::int32_t token, std::span<const float> row) {
        EXPECT_EQ(token, prompt[scores + 1]);
        EXPECT_EQ(row.size(), score_width_);
        EXPECT_EQ(ArgmaxOf(row),
                  ts::FakeLogit(prompt[scores], static_cast<std::int32_t>(scores), score_width_));
        ++scores;
        return true;
      });
  ASSERT_TRUE(session);
  ASSERT_TRUE((*session)->Advance());  // empty-state reuse
  const auto queued = source_->queued();
  ASSERT_TRUE((*session)->Advance()) << Why((*session)->last_unit_result());
  std::uint32_t measured = 0;
  for (const auto& built : source_->built())
    if (built.shape.phase == pl::Phase::kScore)
      measured = std::max(measured, built.shape.segments.front().rows);
  EXPECT_GT(measured, (*session)->run().end);
  EXPECT_GT((*session)->run().end, 1U);
  EXPECT_EQ(source_->queued(), queued + 1);  // refused candidates had no numeric child
  EXPECT_EQ(source_->executed(), queued + 1);
  while (!(*session)->done()) ASSERT_TRUE((*session)->Advance());
  ASSERT_TRUE((*session)->Finish());
  EXPECT_EQ(scores, prompt.size() - 1);
  EXPECT_EQ(branch.history(), prompt);
  EXPECT_FALSE(branch.capacity_refused());
  Close();
}

// F63: plans and graphs charged inside the budget (past the node's host
// floor) give way to the conversation state a prompt wave's owned complete
// batch (PromptBatch) grows, as the start's state room promises. The batch
// admits its state while the runner is between steps; once it owns the
// runner none of its plans is a reclaim candidate, so a growth admitted
// there was refused "over budget" with the plans holding the room. The
// reclaimer is the plans-and-graphs part of the server's order
// (Server::Reclaim: the runner's candidates, all or nothing, each credited
// with the budget it actually gave back).
TEST_F(EngineLlmTest, APromptBatchsStateTakesBackPlansChargedInsideTheBudget) {
  private_score_ = true;  // prompt waves run as owned complete batches
  plan_host_bytes_ = std::uint64_t{1} << 20U;
  Start(false, false);
  node_->SetHostFloor(0);  // every plan and graph byte charged inside the budget
  std::vector<float> last;
  auto& first = BranchAt(0);
  Open({&first});
  ASSERT_TRUE(first.Prefill(Prompt(kChunk + 5, 1), last));
  Close();
  const std::uint64_t charged = node_->host_charged();
  ASSERT_GE(charged, kExtent);
  std::vector<llmp::memory::ReclaimCandidate> listed;
  llm_->ReclaimCandidates(0, true, listed);
  ASSERT_FALSE(listed.empty());
  // The budget: what the node holds now and half an extent more, so the
  // second conversation's first state extent fits only once plans go.
  const auto stats = node_->Stats();
  ASSERT_TRUE(stats);
  ASSERT_TRUE(node_->Call(
      [&]() -> rt::Status {
        (void)node_->ApplyBudget(Bytes(stats->catalog_occupancy_bytes + (kExtent / 2)));
        return {};
      },
      "setting the test budget"));
  std::uint64_t asked = 0, freed = 0;
  std::size_t offered = 0;
  node_->SetReclaimer([&](std::uint64_t needed, en::PagedNode::ReclaimFor what,
                          std::span<const llmp::catalog::ExtentId>) -> std::uint64_t {
    if (what != en::PagedNode::ReclaimFor::kMaterialize) return 0;
    asked += needed;
    const auto run = llmp::memory::RunReclaim(
        needed, false,
        [&](std::vector<llmp::memory::ReclaimCandidate>& candidates, double&) {
          llm_->ReclaimCandidates(0, true, candidates);
          offered += candidates.size();
        },
        [&](const llmp::memory::ReclaimCandidate& c) -> std::uint64_t {
          const auto before = node_->FreeBytes();
          (void)llm_->Reclaim(c.kind, c.id);
          const auto after = node_->FreeBytes();
          return before && after && *after > *before ? *after - *before : 0;
        });
    freed += run.freed;
    return run.freed;
  });
  auto& second = BranchAt(1);
  Open({&second});
  const auto prefilled = second.Prefill(Prompt(kChunk, 2), last);
  Close();
  node_->SetReclaimer({});
  ASSERT_TRUE(prefilled) << Why(prefilled);
  EXPECT_GT(asked, 0U);
  EXPECT_GT(offered, 0U);  // the runner's plans were candidates for the state
  EXPECT_GT(freed, 0U);
  EXPECT_EQ(second.history().size(), kChunk);
  EXPECT_EQ(first.history().size(), kChunk + 5);
}

// D3a-j: a scoring request's batches, and so its rows, do not depend on what
// idle conversations retain. After a clean capacity refusal the batch asks
// once for its measured shortfall (Llm::RoomReclaim); the asks here run the
// production selection and spill loop (RoomVictims, SpillForRoom, as
// Server::RelieveRoom does) over the fixture's real idle state. Only when
// that cannot cover the shortfall (active work's pressure, a failed spill)
// does the batch shrink, and the request still completes with every row.
class ScoringRoomTest : public EngineLlmTest {
 protected:
  struct Scored {
    std::vector<std::vector<float>> rows;
    rt::PrefillRun run;
  };
  Scored Score(const std::vector<std::int32_t>& prompt) {
    Scored out;
    auto& branch = BranchAt(0);
    Open({&branch});
    const auto cleared = branch.Clear();
    EXPECT_TRUE(cleared) << Why(cleared);
    std::vector<float> last;
    const auto scored = branch.ScorePrompt(
        prompt, last,
        [&](std::int32_t token, std::span<const float> row) {
          EXPECT_EQ(token, prompt[out.rows.size() + 1]);
          out.rows.emplace_back(row.begin(), row.end());
          return true;
        },
        {}, &out.run);
    EXPECT_TRUE(scored) << Why(scored);
    Close();
    return out;
  }
  // An idle conversation on `index` holding `tokens` positions of state.
  void Idle(std::size_t index, std::size_t tokens) {
    auto& branch = BranchAt(index);
    Open({&branch});
    std::vector<float> last;
    ASSERT_TRUE(branch.Prefill(Prompt(tokens, static_cast<std::int32_t>(index)), last));
    Close();
  }
  // The node's budget: what it holds now and `extents` more.
  void Room(std::uint64_t extents) {
    const auto stats = node_->Stats();
    ASSERT_TRUE(stats);
    auto set = node_->Call(
        [&]() -> rt::Status {
          (void)node_->ApplyBudget(
              Bytes(stats->catalog_occupancy_bytes + extents * kExtent + kExtent / 2));
          return {};
        },
        "setting the scoring room test budget");
    ASSERT_TRUE(set);
  }
  void SetUpRoom(std::uint64_t cell_bytes = 64 * 1024) {
    private_score_ = true;
    // 256 KiB logits a row: a whole 64-row batch's head (device, DMA and
    // host) is 48 MiB, an idle 900-position conversation 56 MiB.
    score_width_ = 1U << 16;
    cell_bytes_ = cell_bytes;
    slot_count_ = 4;
    Start(false, false);
  }
  const rt::IdleStateRates kRates{.spill_rate = 11.0e9, .restore_rate = 14.5e9};
  // The production ask over the fixture's idle state (no spill budget
  // limit here; Server::RelieveRoom adds the budget, the release tail and
  // its log), recording what it was asked. `spill` replaces SpillIdle.
  std::vector<std::uint64_t> asks;
  std::function<rt::Status(rt::Llm::Branch&)> spill;
  void AskRoom() {
    llm_->set_room_reclaim([this](std::uint64_t bytes) -> std::uint64_t {
      asks.push_back(bytes);
      const auto victims =
          rt::RoomVictims(*llm_, 0, bytes, kRates, [](std::uint64_t) { return true; });
      return rt::SpillForRoom(*llm_, victims, spill);
    });
  }
};

TEST_F(ScoringRoomTest, IdleStateGivesWayBeforeAScoringBatchShrinks) {
  SetUpRoom();
  const auto prompt = Prompt(kChunk + 5, 9);
  const Scored alone = Score(prompt);
  ASSERT_EQ(alone.rows.size(), prompt.size() - 1);
  EXPECT_EQ(alone.run.chunks, 2U);  // a whole chunk, then the rest
  Idle(1, 900);
  // Without the idle conversation the batch fits; with it, it does not.
  Room(10);
  AskRoom();
  const Scored pressed = Score(prompt);
  llm_->set_room_reclaim({});
  // One ask, after the refusal, for the measured shortfall in whole extents:
  // more than nothing, less than the room the batch itself needs (its head
  // alone is 48 MiB a 64-row chunk, its whole batch more), not the head
  // estimate's 48 MiB on top of what is free.
  ASSERT_EQ(asks.size(), 1U);
  EXPECT_GT(asks[0], 0U);
  EXPECT_EQ(asks[0] % kExtent, 0U);
  EXPECT_LT(asks[0], 64 * score_width_ * 12);
  EXPECT_TRUE(BranchAt(1).spilled());
  EXPECT_EQ(BranchAt(1).history().size(), 900U);  // spilled, not cleared
  EXPECT_EQ(pressed.run.chunks, alone.run.chunks);
  EXPECT_EQ(pressed.rows, alone.rows);  // bit for bit
}

TEST_F(ScoringRoomTest, ActiveWorkStillShrinksTheBatchAndEveryRowIsScored) {
  SetUpRoom();
  // One whole chunk alone; a shrunk first batch takes two.
  const auto prompt = Prompt(kChunk, 9);
  const Scored alone = Score(prompt);
  ASSERT_EQ(alone.run.chunks, 1U);
  Idle(1, 900);
  Room(10);
  // Nothing the ask may take: the pressure is active work's.
  llm_->set_room_reclaim([this](std::uint64_t bytes) -> std::uint64_t {
    asks.push_back(bytes);
    return 0;
  });
  const Scored pressed = Score(prompt);
  llm_->set_room_reclaim({});
  EXPECT_GE(asks.size(), 1U);  // asked once a refused size, each then halved
  EXPECT_FALSE(BranchAt(1).spilled());
  EXPECT_GT(pressed.run.chunks, alone.run.chunks);
  ASSERT_EQ(pressed.rows.size(), alone.rows.size());
  for (std::size_t i = 0; i < pressed.rows.size(); ++i)
    EXPECT_EQ(ArgmaxOf(pressed.rows[i]), ArgmaxOf(alone.rows[i])) << i;
}

TEST_F(ScoringRoomTest, AFailedSpillStopsTheAskAndTheBatchShrinks) {
  SetUpRoom();
  // One whole chunk alone; a shrunk first batch takes two.
  const auto prompt = Prompt(kChunk, 9);
  const Scored alone = Score(prompt);
  ASSERT_EQ(alone.run.chunks, 1U);
  for (std::size_t i = 1; i <= 3; ++i) Idle(i, 900);
  Room(10);
  // The first victim's spill fails (as a write error would): nothing after
  // it is tried, and the batch shrinks.
  std::size_t tried = 0;
  spill = [&](rt::Llm::Branch&) -> rt::Status {
    ++tried;
    return std::unexpected("an injected spill failure");
  };
  AskRoom();
  const Scored pressed = Score(prompt);
  llm_->set_room_reclaim({});
  ASSERT_GE(asks.size(), 1U);
  EXPECT_EQ(tried, asks.size());  // each ask stopped at its first, failed, spill
  for (std::size_t i = 1; i <= 3; ++i) EXPECT_FALSE(BranchAt(i).spilled()) << i;
  EXPECT_GT(pressed.run.chunks, alone.run.chunks);
  EXPECT_EQ(pressed.rows.size(), alone.rows.size());
}

TEST_F(ScoringRoomTest, RoomVictimsTakeTheLeastRecentlyUsedAllOrNothing) {
  SetUpRoom();
  for (std::size_t i = 1; i <= 3; ++i) Idle(i, 300);
  const auto one = llm_->ResidentStateBytes(BranchAt(1));
  ASSERT_GT(one, 0U);
  const auto any = [](std::uint64_t) { return true; };
  // The least recently used first, and no more than covers the need.
  auto victims = rt::RoomVictims(*llm_, 0, 1, kRates, any);
  ASSERT_EQ(victims.size(), 1U);
  EXPECT_EQ(victims[0], &BranchAt(1));
  victims = rt::RoomVictims(*llm_, 0, one + 1, kRates, any);
  ASSERT_EQ(victims.size(), 2U);
  EXPECT_EQ(victims[1], &BranchAt(2));
  // All of it or nothing: more than all three hold, or no room to spill.
  EXPECT_TRUE(rt::RoomVictims(*llm_, 0, 4 * one, kRates, any).empty());
  EXPECT_TRUE(rt::RoomVictims(*llm_, 0, 1, kRates, [](std::uint64_t) { return false; }).empty());
  // A request's leased branches are never victims.
  Open({&BranchAt(1)});
  victims = rt::RoomVictims(*llm_, 0, 1, kRates, any);
  ASSERT_EQ(victims.size(), 1U);
  EXPECT_EQ(victims[0], &BranchAt(2));
  Close();
}

// R5b1: a room ask's credit is what its spills actually freed. An idle
// conversation whose state the node already evicted unspilled (still
// counted by ResidentStateBytes) frees nothing when it spills for room, so
// it earns none, where its count was credited before; since R5b2a a room
// ask sizes it by its resident blocks (none), so it is not even chosen. A
// block out of residence is neither written nor freed by a spill, but its
// restore reads it back, and its file still counts it.
TEST_F(ScoringRoomTest, AlreadyEvictedStateEarnsARoomAskNoCredit) {
  SetUpRoom();
  Idle(1, 300);
  auto& idle = BranchAt(1);
  const auto counted = llm_->ResidentStateBytes(idle);
  ASSERT_GT(counted, 0U);
  const auto whole = llm_->SpillSizesOf(idle);
  ASSERT_GE(whole.file, 2 * kExtent);
  EXPECT_EQ(whole.frees, whole.file);
  EXPECT_EQ(whole.restores, whole.file);
  EXPECT_EQ(whole.writes, whole.file) << "never spilled: all of it";
  // One block evicted (written back to its place): the rest as before.
  const auto blocks = llm_->runner().slots().live(1, 0).extents();
  ASSERT_GE(blocks.size(), 2U);
  ASSERT_TRUE(node_->Evict(std::vector{blocks.front()}));
  const auto part = llm_->SpillSizesOf(idle);
  EXPECT_EQ(part.frees, whole.frees - kExtent);
  EXPECT_EQ(part.writes, whole.writes - kExtent);
  EXPECT_EQ(part.restores, whole.restores) << "a restore reads back every used extent";
  EXPECT_EQ(part.file, whole.file);
  ASSERT_TRUE(node_->Evict(llm_->state()));
  ASSERT_FALSE(idle.spilled());
  ASSERT_EQ(llm_->ResidentStateBytes(idle), counted);  // out of residence, still counted
  const auto evicted = llm_->SpillSizesOf(idle);
  EXPECT_EQ(evicted.frees, 0U) << "no resident block to free";
  EXPECT_EQ(evicted.writes, 0U);
  EXPECT_EQ(evicted.restores, whole.restores);
  EXPECT_EQ(evicted.file, whole.file);
  EXPECT_TRUE(rt::RoomVictims(*llm_, 0, 1, kRates, [](std::uint64_t) { return true; }).empty());
  // Spilled for room all the same (chosen by an older count), it earns
  // nothing.
  const std::array<rt::Llm::Branch*, 1> chosen{&idle};
  EXPECT_EQ(rt::SpillForRoom(*llm_, chosen), 0U);
  EXPECT_TRUE(idle.spilled());  // it went (spilled), it freed nothing
}

// M6 R5b2a review: a room ask credits a victim with what its spill frees,
// but its spill adds its whole file to the spill budget (every used extent
// whole, those left to other holders too, as SlotLifecycle::spilled_bytes
// counts it once spilled), so the budget's fit is asked of that, never of
// the smaller credit nor of its used bytes. The layout here is not
// extent-aligned (1,024 cells of 64.5 KiB: its last extent a quarter
// used) and the conversation reaches its last extent, so its file is more
// than its used bytes: a budget between the two does not fit it.
TEST_F(ScoringRoomTest, ARoomAskFitsTheSpillBudgetByTheWholeState) {
  SetUpRoom(64 * 1024 + 512);
  Idle(1, 1020);
  auto& idle = BranchAt(1);
  const auto held = llm_->ResidentStateBytes(idle);
  ASSERT_GT(held, 4 * kExtent);
  const auto file = llm_->SpillSizesOf(idle).file;
  ASSERT_GT(file, held) << "the layout's last extent is used in part";
  ASSERT_EQ(file % kExtent, 0U);
  // Another holder's claim (no entry of this branch's: no hook names it)
  // keeps its first blocks: its spill neither writes nor frees them.
  const std::array blocks = {
      llmp::engine::LiveState::Range{.region = 0, .offset = 0, .bytes = 4 * kExtent}};
  auto claim = llm_->runner().slots().live(1, 0).Publish(*node_, blocks);
  ASSERT_TRUE(claim) << claim.error();
  const auto sizes = llm_->SpillSizesOf(idle);
  EXPECT_GT(sizes.frees, 0U);
  EXPECT_LT(sizes.frees, held);
  EXPECT_EQ(sizes.file, file) << "its file counts the blocks left to the claim too";
  std::vector<std::uint64_t> asked;
  const auto victims = rt::RoomVictims(*llm_, 0, 1, kRates, [&](std::uint64_t bytes) {
    asked.push_back(bytes);
    return true;
  });
  EXPECT_EQ(victims.size(), 1U);
  EXPECT_EQ(asked, std::vector<std::uint64_t>{file})
      << "the spill budget fits its whole file, not what it frees";
  EXPECT_TRUE(
      rt::RoomVictims(*llm_, 0, 1, kRates, [&](std::uint64_t bytes) { return bytes <= held; })
          .empty())
      << "a budget between its used bytes and its file does not fit it";
  ASSERT_TRUE(node_->Call(
      [&]() -> rt::Status {
        if (!node_->catalog().DropClaim(*claim)) return std::unexpected("dropping the test claim");
        return {};
      },
      "ending the test's claim"));
}

// The reclaim order's idle-state take (Server::Reclaim) and a room ask's
// spills (SpillForRoom) credit through one measure: the drop in the node's
// catalog occupancy across the step, never what the step claims.
TEST_F(ScoringRoomTest, MeasuredFreeCreditsOnlyTheOccupancyDrop) {
  SetUpRoom();
  Idle(1, 300);
  const auto counted = llm_->ResidentStateBytes(BranchAt(1));
  ASSERT_GT(counted, 0U);
  const auto claim = [counted]() -> std::optional<std::uint64_t> { return counted; };
  // Nothing went: nothing, unmeasured; no node to ask: what it claims.
  EXPECT_EQ(rt::MeasuredFree(node_.get(), [] { return std::optional<std::uint64_t>(); }), 0U);
  EXPECT_EQ(rt::MeasuredFree(nullptr, claim), counted);
  // A step that frees nothing: none of its claim.
  EXPECT_EQ(rt::MeasuredFree(node_.get(), claim), 0U);
  // A step that evicts the resident state: what left residence.
  const auto before = rt::CatalogOccupancy(*node_);
  ASSERT_TRUE(before);
  const auto evict = [&]() -> std::optional<std::uint64_t> {
    if (!node_->Evict(llm_->state())) return std::nullopt;
    return counted;
  };
  const auto freed = rt::MeasuredFree(node_.get(), evict);
  const auto after = rt::CatalogOccupancy(*node_);
  ASSERT_TRUE(after);
  EXPECT_GT(freed, 0U);
  EXPECT_EQ(freed, *before - *after);
  // Already out: evicting it again earns nothing.
  EXPECT_EQ(rt::MeasuredFree(node_.get(), evict), 0U);
}

TEST_F(EngineLlmTest, ScoringSourceRefusalIsNotRetriedAsCapacityOrPublished) {
  private_score_ = true;
  Start(false, false);
  const auto prompt = Prompt(kChunk + 5, 4);
  auto& branch = BranchAt(0);
  Open({&branch});
  source_->options().refuse_build = [](const pl::StepShape& shape) {
    return shape.phase == pl::Phase::kScore;
  };
  std::uint32_t published = 0;
  std::vector<float> last;
  const auto queued = source_->queued();
  auto result = branch.ScorePrompt(prompt, last, [&](std::int32_t, std::span<const float>) {
    ++published;
    return true;
  });
  ASSERT_FALSE(result);
  EXPECT_EQ(published, 0U);
  EXPECT_EQ(source_->queued(), queued);
  EXPECT_TRUE(branch.history().empty());
  EXPECT_FALSE(branch.capacity_refused());
  EXPECT_EQ(std::ranges::count_if(
                source_->built(),
                [](const auto& built) { return built.shape.phase == pl::Phase::kScore; }),
            1);
  source_->options().refuse_build = {};
  ASSERT_TRUE(branch.Prefill(prompt, last));
  EXPECT_EQ(branch.history(), prompt);  // old model closure is still usable
  Close();
}

TEST_F(EngineLlmTest, ScoringCallbackStopKeepsRetiredRowsThroughSpillAndResumedPublication) {
  private_score_ = true;
  Start(false, false);
  const auto prompt = Prompt(2 * kChunk + 5, 7);
  auto& branch = BranchAt(0);
  Open({&branch});
  std::vector<std::int32_t> ids;
  const auto callback = [&](std::int32_t token, std::span<const float> row) {
    EXPECT_EQ(token, prompt[ids.size() + 1]);
    EXPECT_EQ(ArgmaxOf(row),
              ts::FakeLogit(prompt[ids.size()], static_cast<std::int32_t>(ids.size()), kWidth));
    ids.push_back(token);
    return ids.size() != 2;
  };
  auto first = branch.BeginScoringPrompt(prompt, callback);
  ASSERT_TRUE(first) << ts::Failed(first).value_or("");
  while (!(*first)->done()) ASSERT_TRUE((*first)->Advance());
  ASSERT_TRUE((*first)->Finish());
  EXPECT_TRUE((*first)->run().stopped);
  EXPECT_EQ((*first)->run().published, 2U);
  EXPECT_GT((*first)->run().end, 2U);
  const auto end = (*first)->run().end;
  const auto queued = source_->queued();
  EXPECT_EQ(branch.history().size(), end);
  first->reset();
  Close();
  branch.HoldContinuation();
  ASSERT_TRUE(llm_->SpillIdle(branch));
  Open({&branch});
  auto resumed = branch.BeginScoringPrompt(prompt, callback, true);
  ASSERT_TRUE(resumed);
  ASSERT_TRUE((*resumed)->Advance());  // actual state restore/reuse
  const auto after_restore = source_->queued();
  ASSERT_FALSE((*resumed)->done());
  const auto next = (*resumed)->NextUnit();
  ASSERT_TRUE(next);
  EXPECT_EQ(next->phase, rt::Llm::PromptSession::Phase::kScores);
  ASSERT_TRUE((*resumed)->Advance());  // publish remaining owned rows, no native work
  EXPECT_EQ(source_->queued(), after_restore);
  EXPECT_GE(after_restore, queued);
  while (!(*resumed)->done()) ASSERT_TRUE((*resumed)->Advance());
  ASSERT_TRUE((*resumed)->Finish());
  EXPECT_EQ(ids.size(), prompt.size() - 1);
  EXPECT_EQ(branch.history(), prompt);
  Close();
  branch.ReleaseContinuation();
}

// The spill write budget gates a slot's write-back (D-055 as amended
// 2026-12-17; Llm::set_spill_writes): asked for what the spill newly
// writes, a refusal drops the idle state instead (its next turn
// recomputes), and a spill that went ahead reports its bytes once.
TEST_F(EngineLlmTest, TheSpillWriteBudgetGatesAWriteBackAndCountsItOnce) {
  Start(false, false);
  std::vector<std::uint64_t> asked;
  std::uint64_t wrote = 0;
  bool allow = false;
  llm_->set_spill_writes({.charge =
                              [&](const rt::Llm::Branch&, std::uint64_t bytes, std::uint64_t) {
                                asked.push_back(bytes);
                                return allow;
                              },
                          .admits = {},
                          .wrote = [&](std::uint64_t bytes) { wrote += bytes; },
                          .pressure = {}});
  auto& branch = BranchAt(0);
  Open({&branch});
  std::vector<float> last;
  const auto prompt = Prompt(2 * kChunk + 5, 3);
  ASSERT_TRUE(branch.Prefill(prompt, last));
  Close();
  const std::uint64_t bytes = llm_->SpillWriteBytes(branch);
  ASSERT_GT(bytes, 0U);
  // Refused: nothing written, the state dropped.
  const auto refused = llm_->SpillIdle(branch);
  ASSERT_FALSE(refused);
  EXPECT_THAT(ts::Failed(refused).value_or(""), ::testing::HasSubstr("spill write budget"));
  EXPECT_THAT(asked, ::testing::ElementsAre(bytes));
  EXPECT_EQ(wrote, 0U);
  EXPECT_FALSE(branch.spilled());
  EXPECT_EQ(llm_->ResidentStateBytes(branch), 0U);
  EXPECT_TRUE(branch.history().empty());
  // Allowed: spilled, its bytes counted once.
  allow = true;
  Open({&branch});
  ASSERT_TRUE(branch.Prefill(prompt, last));
  Close();
  const std::uint64_t again = llm_->SpillWriteBytes(branch);
  ASSERT_TRUE(llm_->SpillIdle(branch));
  EXPECT_TRUE(branch.spilled());
  EXPECT_EQ(asked.back(), again);
  EXPECT_EQ(wrote, again);
}

// A paused request's state is no exception to the budget: refused, it is
// dropped (its entries end with `write budget`), and its continuation
// prefills it again; nothing is written.
TEST_F(EngineLlmTest, TheSpillWriteBudgetDropsAPausedRequestsStateItRefuses) {
  Start(false, false);
  std::uint64_t wrote = 0;
  llm_->set_spill_writes(
      {.charge = [](const rt::Llm::Branch&, std::uint64_t, std::uint64_t) { return false; },
       .admits = {},
       .wrote = [&](std::uint64_t bytes) { wrote += bytes; },
       .pressure = {}});
  std::vector<rt::SourceChange> heard;
  llm_->set_source_change(
      [&](const rt::Llm::Branch&, rt::SourceChange change) { heard.push_back(change); });
  auto& branch = BranchAt(0);
  Open({&branch});
  std::vector<float> last;
  const auto prompt = Prompt(2 * kChunk + 5, 3);
  ASSERT_TRUE(branch.Prefill(prompt, last));
  Close();
  branch.HoldContinuation();
  const auto refused = llm_->SpillIdle(branch);
  ASSERT_FALSE(refused);
  EXPECT_THAT(ts::Failed(refused).value_or(""), ::testing::HasSubstr("cleared instead"));
  EXPECT_EQ(wrote, 0U);
  EXPECT_FALSE(branch.spilled());
  EXPECT_EQ(llm_->ResidentStateBytes(branch), 0U);
  EXPECT_TRUE(branch.history().empty());
  ASSERT_FALSE(heard.empty());
  EXPECT_EQ(heard.front(), rt::SourceChange::kRefused);
  // Its continuation prefills what was dropped: the same chain.
  Open({&branch});
  ASSERT_TRUE(branch.Prefill(prompt, last));
  Close();
  branch.ReleaseContinuation();
  EXPECT_EQ(branch.history(), prompt);
  llm_->set_source_change({});
}

// A turn checkpoint's file is a spill write: charged before it is written,
// counted once it is complete, and skipped (no checkpoint) when refused.
TEST_F(EngineLlmTest, ATurnCheckpointIsChargedAndCountedOnceWritten) {
  Start(true, true);
  std::vector<std::uint64_t> asked;
  std::uint64_t wrote = 0;
  bool allow = false;
  llm_->set_spill_writes({.charge =
                              [&](const rt::Llm::Branch&, std::uint64_t bytes, std::uint64_t) {
                                asked.push_back(bytes);
                                return allow;
                              },
                          .admits = {},
                          .wrote = [&](std::uint64_t bytes) { wrote += bytes; },
                          .pressure = {}});
  rt::Llm::Branch& branch = BranchAt(0);
  Turned turn = Turn(0, Prompt(300, 4), 8, false, /*boundary=*/200);
  EXPECT_EQ(branch.turn_checkpoints(), 0U);
  ASSERT_EQ(asked.size(), 1U);
  EXPECT_GT(asked.front(), 0U);
  EXPECT_EQ(wrote, 0U);
  EXPECT_EQ(turn.out.tokens, Chain(Prompt(300, 4), 8));
  allow = true;
  const auto next = Continue(0, turn.out, Prompt(40, 5));
  turn = Turn(0, next, 8, false, static_cast<std::uint32_t>(next.size() - 10));
  ASSERT_EQ(branch.turn_checkpoints(), 1U);
  ASSERT_EQ(asked.size(), 2U);
  EXPECT_EQ(wrote, asked.back());
  EXPECT_EQ(turn.out.tokens, Chain(next, 8));
}

// A checkpoint the spill write budget would refuse deletes nothing for its
// room: the budget is asked before the disk budget's admission (which
// deletes older checkpoints), and neither charged nor admitted.
TEST_F(EngineLlmTest, ATurnCheckpointTheBudgetRefusesMakesNoRoom) {
  Start(true, true);
  std::size_t charged = 0;
  std::size_t admitted = 0;
  llm_->set_spill_writes(
      {.charge =
           [&](const rt::Llm::Branch&, std::uint64_t, std::uint64_t) {
             ++charged;
             return true;
           },
       .admits = [](const rt::Llm::Branch&, std::uint64_t, std::uint64_t) { return false; },
       .wrote = {},
       .pressure = {}});
  llm_->set_checkpoint_admission([&](std::uint64_t) {
    ++admitted;
    return true;
  });
  rt::Llm::Branch& branch = BranchAt(0);
  const Turned turn = Turn(0, Prompt(300, 4), 8, false, /*boundary=*/200);
  EXPECT_EQ(branch.turn_checkpoints(), 0U);
  EXPECT_EQ(admitted, 0U);
  EXPECT_EQ(charged, 0U);
  EXPECT_EQ(turn.out.tokens, Chain(Prompt(300, 4), 8));
}

// A turn checkpoint of a conversation not kept across a restart is a reuse
// cache: written only under memory pressure (D-055 as amended 2026-12-17).
TEST_F(EngineLlmTest, AnUnkeptTurnCheckpointWaitsForMemoryPressure) {
  Start(true, true);
  bool pressure = false;
  llm_->set_spill_writes(
      {.charge = {}, .admits = {}, .wrote = {}, .pressure = [&] { return pressure; }});
  rt::Llm::Branch& branch = BranchAt(0);
  Turned turn = Turn(0, Prompt(300, 4), 8, false, /*boundary=*/200);
  EXPECT_EQ(branch.turn_checkpoints(), 0U);  // no pressure: none
  pressure = true;                           // the server reclaimed persistable state since
  const auto next = Continue(0, turn.out, Prompt(40, 5));
  turn = Turn(0, next, 8, false, static_cast<std::uint32_t>(next.size() - 10));
  EXPECT_EQ(branch.turn_checkpoints(), 1U);
  EXPECT_EQ(turn.out.tokens, Chain(next, 8));
}

// A kept conversation's turn checkpoints (D-105) are durability writes the
// configuration opts into: made with no pressure.
TEST_F(EngineLlmTest, AKeptTurnCheckpointNeedsNoPressure) {
  const fs::path directory = root_ / "kept-no-pressure";
  auto opened = pf::OpenPrivateDirectory(-1, directory.c_str());
  ASSERT_TRUE(opened.has_value());
  const int dir = *opened;
  rt::StateKeeper keeper(1, {});
  const std::size_t model = keeper.AddModel(::dup(dir));
  Start(true, true, [&](rt::Llm& llm) {
    llm.set_kept({.keeper = &keeper,
                  .model = model,
                  .directory = dir,
                  .identity = {.build = "a test build",
                               .artifact = "abcdef",
                               .drafter = "",
                               .layout = llm.KeptLayout()},
                  .adopt = {}});
  });
  llm_->set_spill_writes(
      {.charge = {}, .admits = {}, .wrote = {}, .pressure = [] { return false; }});
  const Turned first = Turn(0, Prompt(220, 6), 10, false, /*boundary=*/150);
  EXPECT_EQ(BranchAt(0).turn_checkpoints(), 1U);
  EXPECT_EQ(first.out.tokens, Chain(Prompt(220, 6), 10));
  ASSERT_TRUE(keeper.Drain(std::chrono::steady_clock::now() + std::chrono::seconds(30)));
  Stop();
}

TEST_F(EngineLlmTest, AnUnbuiltStateEstimateIsAnErrorNotZeroBytes) {
  en::PagedNode node(en::NodeSettings{});
  rt::Llm model(node, entry_, Settings(false), roles_, 0, Build(false));
  auto bytes = model.StateBytesThrough(100);
  ASSERT_FALSE(bytes.has_value());
  EXPECT_NE(bytes.error().find("not built"), std::string::npos);
}

TEST_F(EngineLlmTest, PostFactoryExecutionSealGrowthRemainsInStartupAccounting) {
  class SealingSource final : public en::StepSource {
   public:
    SealingSource(std::unique_ptr<en::StepSource> source, std::function<en::Status()> seal)
        : source_(std::move(source)), seal_(std::move(seal)) {}
    pl::PlanKey KeyBase() const override { return source_->KeyBase(); }
    en::Status PrepareExecution() override {
      if (auto charged = seal_(); !charged) return charged;
      return source_->PrepareExecution();
    }
    std::expected<std::optional<llmp::base::Sha256Digest>, std::string> ExecutionIdentity()
        const override {
      return source_->ExecutionIdentity();
    }
    void EmitShapeParameters(const pl::StepShape& shape,
                             llmp::model::ShapeParameterSink& sink) const override {
      source_->EmitShapeParameters(shape, sink);
    }
    std::expected<en::SpecializationChange, en::SpecializationError> NextSpecializationChange(
        const en::SpecializationRequest& request) const override {
      return source_->NextSpecializationChange(request);
    }

    std::expected<std::unique_ptr<kn::StepProgram>, std::string> Build(
        const pl::StepShape& shape, const kn::Addresses& addresses) override {
      return source_->Build(shape, addresses);
    }

   private:
    std::unique_ptr<en::StepSource> source_;
    std::function<en::Status()> seal_;
  };
  node_ = std::make_unique<en::PagedNode>(
      en::NodeSettings{.compute_streams = 1, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node_->Open());
  auto paid = en::ExecutionMetadataAllowance::AdmitWithin(
      node_->catalog(), node_->domain(), kExtent, 128 * kExtent, 128 * kExtent, kExtent);
  ASSERT_TRUE(paid);
  auto payment = *paid;
  constexpr std::uint64_t fixed_host = 4096;
  const auto before_factory = fixed_host + payment->capacity() + payment->OverheadBytes();
  std::uint64_t factory_bytes = 0;
  auto build = [&, original = Build(false)](const rt::ModelSettings& settings) mutable
      -> std::expected<rt::LlmBuildParts, std::string> {
    auto parts = original(settings);
    if (!parts) return parts;
    parts->startup_host_bytes = fixed_host;
    parts->execution_metadata = payment;
    parts->source = std::make_unique<SealingSource>(std::move(parts->source), [&, payment] {
      // Production source sealing happens here, after the factory returns.
      return payment->ChargeOrGrow(node_->catalog(), node_->domain(), 2 * kExtent, 128 * kExtent,
                                   128 * kExtent, kExtent);
    });
    factory_bytes = fixed_host + payment->capacity() + payment->OverheadBytes();
    return parts;
  };
  llm_ = std::make_unique<rt::Llm>(*node_, entry_, Settings(false), roles_, 0, std::move(build));
  ASSERT_TRUE(llm_->Setup());
  EXPECT_EQ(factory_bytes, before_factory);
  EXPECT_GT(llm_->startup_host_bytes(), factory_bytes);
  EXPECT_EQ(llm_->startup_host_bytes(),
            fixed_host + payment->capacity() + payment->OverheadBytes());
  const auto extents = node_->catalog().ExtentsOf(node_->domain()).size();
  ASSERT_TRUE(payment->ChargeOrGrow(node_->catalog(), node_->domain(), kExtent, 128 * kExtent,
                                    128 * kExtent, kExtent));
  EXPECT_EQ(node_->catalog().ExtentsOf(node_->domain()).size(), extents);
  EXPECT_EQ(llm_->startup_host_bytes(),
            fixed_host + payment->capacity() + payment->OverheadBytes());
  Stop();
}

TEST_F(EngineLlmTest, OpaqueSnapshotRestoresCapturedBytesAndHistoryWithOneCharge) {
  Start(false, false);
  auto& branch = BranchAt(0);
  Open({&branch});
  const auto prompt = Prompt(17, 3);
  std::vector<float> logits;
  ASSERT_TRUE(branch.Prefill(prompt, logits));
  const auto occupancy = [&] {
    std::uint64_t value = 0;
    EXPECT_TRUE(node_->Call(
        [&]() -> rt::Status {
          value = node_->catalog().OccupancyOf(node_->domain()).Total().value();
          return {};
        },
        "snapshot test occupancy"));
    return value;
  };
  const auto before = occupancy();
  {
    rt::SnapshotStore store(*node_, 8 * kExtent);
    auto saved = branch.CaptureState(store);
    ASSERT_TRUE(saved) << Failed(saved).value_or("");
    auto original = store.Digest(*saved);
    ASSERT_TRUE(original) << Failed(original).value_or("");
    EXPECT_EQ(occupancy() - before, store.capacity());
    const auto tail = Prompt(3, 7);
    ASSERT_TRUE(branch.Prefill(tail, logits));
    EXPECT_NE(branch.history(), prompt);
    ASSERT_TRUE(branch.RestoreState(store, *saved));
    EXPECT_EQ(branch.history(), prompt);
    EXPECT_EQ(llm_->runner().slots().positions(0), prompt.size());
    // Capture again through the same owned allocation: old capability expires,
    // while the actual copied bytes match the first completed capture.
    auto again = branch.CaptureState(store);
    ASSERT_TRUE(again) << Failed(again).value_or("");
    EXPECT_FALSE(store.Digest(*saved));
    auto repeated = store.Digest(*again);
    ASSERT_TRUE(repeated) << Failed(repeated).value_or("");
    EXPECT_EQ(*repeated, *original);
  }
  // Plans/state may grow with the tail, so only the snapshot's exact charge is
  // checked while its lifetime is isolated, above. Continuation checks actual
  // logical state rather than only the diagnostic byte hash.
  rt::GenerateOptions options;
  options.max_tokens = 4;
  rt::Generation generated;
  // The captured frontier's logits are reconstructed by a one-row score-free
  // continuation prompt; the state prefix remains the captured history.
  const auto next = Prompt(1, 9);
  ASSERT_TRUE(branch.Prefill(next, logits));
  auto continued = prompt;
  continued.insert(continued.end(), next.begin(), next.end());
  ASSERT_TRUE(branch.Generate(logits, options, generated));
  EXPECT_EQ(generated.tokens, Chain(continued, 4));
  Close();
}

TEST_F(EngineLlmTest, RequiredExecutionIdentityRefusesBeforeSnapshotEffects) {
  const auto original = llmp::base::Sha256().Update(std::string_view("owned fake recipe")).Finish();
  execution_identity_ = std::optional{original};
  Start(false, false);
  auto& branch = BranchAt(0);
  Open({&branch});
  std::vector<float> logits;
  ASSERT_TRUE(branch.Prefill(Prompt(9, 2), logits));
  rt::SnapshotStore store(*node_, 8 * kExtent);
  auto saved = branch.CaptureState(store);
  ASSERT_TRUE(saved) << Failed(saved).value_or("");
  auto digest = store.Digest(*saved);
  ASSERT_TRUE(digest);
  const auto history = branch.history();
  const auto position = llm_->runner().slots().positions(0);
  const auto capacity = store.capacity();
  for (int mutation = 0; mutation < 3; ++mutation) {
    SCOPED_TRACE(mutation);
    if (mutation == 0) {
      auto changed = original;
      changed[0] ^= 1;
      execution_identity_ = std::optional{changed};
    } else if (mutation == 1) {
      execution_identity_ = std::nullopt;
    } else {
      execution_identity_ = std::unexpected("backend is not ready");
    }
    EXPECT_FALSE(llm_->ExecutionIdentity());
    EXPECT_FALSE(branch.CaptureState(store));
    EXPECT_FALSE(branch.RestoreState(store, *saved));
    EXPECT_EQ(branch.history(), history);
    EXPECT_EQ(llm_->runner().slots().positions(0), position);
    EXPECT_EQ(store.capacity(), capacity);
    EXPECT_EQ(store.Digest(*saved), digest);
  }
  execution_identity_ = std::optional{original};
  ASSERT_TRUE(branch.RestoreState(store, *saved));
  auto repeated = branch.CaptureState(store);
  ASSERT_TRUE(repeated);
  EXPECT_EQ(store.Digest(*repeated), digest);
  Close();
}

TEST_F(EngineLlmTest, OpaqueSnapshotRejectsForeignStoreAndOwnerBeforeAnyRestore) {
  Start(false, false);
  auto& a = BranchAt(0);
  auto& b = BranchAt(1);
  Open({&a, &b});
  std::vector<float> logits;
  ASSERT_TRUE(a.Prefill(Prompt(7, 1), logits));
  ASSERT_TRUE(b.Prefill(Prompt(7, 8), logits));
  rt::SnapshotStore first(*node_, 8 * kExtent);
  rt::SnapshotStore second(*node_, 8 * kExtent);
  auto saved = a.CaptureState(first);
  ASSERT_TRUE(saved) << Failed(saved).value_or("");
  const auto a_history = a.history();
  const auto b_history = b.history();
  const auto a_position = llm_->runner().slots().positions(0);
  const auto b_position = llm_->runner().slots().positions(1);
  EXPECT_FALSE(second.Digest(*saved));
  EXPECT_FALSE(a.RestoreState(second, *saved));
  EXPECT_FALSE(b.RestoreState(first, *saved));
  EXPECT_EQ(a.history(), a_history);
  EXPECT_EQ(b.history(), b_history);
  EXPECT_EQ(llm_->runner().slots().positions(0), a_position);
  EXPECT_EQ(llm_->runner().slots().positions(1), b_position);
  EXPECT_FALSE(llm_->runner().slots().owed(0));
  EXPECT_FALSE(llm_->runner().slots().owed(1));
  EXPECT_TRUE(first.Digest(*saved));
  Close();
}

TEST_F(EngineLlmTest, OpaqueSnapshotCanRecaptureAfterIssuerExpiryWithoutRevivingOldCapability) {
  Start(false, false);
  auto& branch = BranchAt(0);
  Open({&branch});
  std::vector<float> logits;
  ASSERT_TRUE(branch.Prefill(Prompt(9, 2), logits));
  rt::SnapshotStore store(*node_, 8 * kExtent);
  auto saved = branch.CaptureState(store);
  ASSERT_TRUE(saved) << Failed(saved).value_or("");
  const auto capacity = store.capacity();
  branch.InvalidateStateSnapshot();
  EXPECT_FALSE(store.Digest(*saved));
  EXPECT_FALSE(branch.RestoreState(store, *saved));
  auto current = branch.CaptureState(store);
  ASSERT_TRUE(current) << Failed(current).value_or("");
  EXPECT_EQ(store.capacity(), capacity);
  EXPECT_TRUE(store.Digest(*current));
  EXPECT_FALSE(store.Digest(*saved));
  Close();
}

TEST_F(EngineLlmTest, OpaqueSnapshotStoreAndCapabilityMayOutliveNodeAndBranch) {
  Start(false, false);
  auto& branch = BranchAt(0);
  Open({&branch});
  std::vector<float> logits;
  ASSERT_TRUE(branch.Prefill(Prompt(9, 2), logits));
  auto store = std::make_unique<rt::SnapshotStore>(*node_, 8 * kExtent);
  auto saved = branch.CaptureState(*store);
  ASSERT_TRUE(saved) << Failed(saved).value_or("");
  Close();
  const auto observer = node_->staging_lifetime().lock();
  ASSERT_TRUE(observer);
  Stop();  // node and branch retire while the non-owning capability remains
  EXPECT_FALSE(observer->live());
  EXPECT_FALSE(store->usable());
  EXPECT_FALSE(store->Digest(*saved));
  store.reset();  // must neither call the expired node nor reread freed bytes
}

TEST_F(EngineLlmTest, OpaqueSnapshotCeilingIncludesMetadataAndAllocatesNothingOnRefusal) {
  Start(false, false);
  auto& branch = BranchAt(0);
  Open({&branch});
  std::vector<float> logits;
  ASSERT_TRUE(branch.Prefill(Prompt(7, 4), logits));
  rt::SnapshotStore store(*node_, 1);
  const auto history = branch.history();
  auto refused = branch.CaptureState(store);
  EXPECT_FALSE(refused);
  EXPECT_EQ(store.capacity(), 0U);
  EXPECT_EQ(branch.history(), history);
  EXPECT_EQ(llm_->runner().slots().positions(0), history.size());
  Close();
}

// Prompts in chunks (state-only cuts, the last headed) and plain decoding,
// its greedy tokens chosen on the device or, with logits kept, by the host
// from each row; the next turn reuses the whole live history.
TEST_F(EngineLlmTest, PromptUnitsAndPlainGenerationFollowTheChain) {
  Start(/*drafters=*/false, /*speculate=*/false);
  EXPECT_EQ(llm_->KeptVersion(), kept::kStageFilesVersion);
  EXPECT_TRUE(llm_->KeptLayout().starts_with("llmp-state-v2:"));
  EXPECT_FALSE(llm_->speculative());
  const auto prompt = Prompt(150, 3);
  const Turned first = Turn(0, prompt, 20);
  EXPECT_EQ(first.reused, 0U);
  EXPECT_EQ(first.out.tokens, Chain(prompt, 20));
  EXPECT_GE(llm_->counts().greedy_tokens, 19U);
  EXPECT_EQ(BranchAt(0).history().size(), prompt.size() + 19);

  const auto next = Continue(0, first.out, Prompt(30, 7));
  const std::size_t history = BranchAt(0).history().size();
  const Turned second = Turn(0, next, 12, /*keep_logits=*/true);
  EXPECT_EQ(second.reused, history);
  EXPECT_EQ(second.out.tokens, Chain(next, 12));
  ASSERT_EQ(second.out.logits.size(), second.out.tokens.size());
  for (std::size_t i = 0; i < second.out.tokens.size(); ++i) {
    EXPECT_EQ(ArgmaxOf(second.out.logits[i]), second.out.tokens[i]) << i;
  }
  // Prefill was planned and run as steps of the runner.
  EXPECT_GT(llm_->runner().graph_stats().eager + llm_->runner().graph_stats().replayed, 0U);
}

// Two conversations joined: their prompts' chunks in joined prompt waves
// (with the next chunks as futures), their decode rows in generation waves;
// each follows its own chain.
TEST_F(EngineLlmTest, PromptAndGenerationWavesJoinTheSlots) {
  Start(false, false);
  EXPECT_EQ(llm_->prefill_wave_capacity(), kSlots);
  const std::array<std::vector<std::int32_t>, 2> prompts = {Prompt(128, 1), Prompt(128, 29)};
  rt::Llm::Branch& a = BranchAt(0);
  rt::Llm::Branch& b = BranchAt(1);
  Open({&a, &b});
  std::array<std::unique_ptr<rt::Llm::PromptSession>, 2> sessions;
  for (std::size_t i = 0; i < 2; ++i) {
    auto begun = BranchAt(i).BeginPrompt(prompts[i]);
    ASSERT_TRUE(begun.has_value()) << begun.error();
    sessions[i] = std::move(*begun);
    // Each one's reuse first, alone.
    while (!sessions[i]->done() && sessions[i]->NextUnit().has_value() &&
           sessions[i]->NextUnit()->phase != rt::Llm::PromptSession::Phase::kChunk) {
      auto advanced = sessions[i]->Advance();
      ASSERT_TRUE(advanced) << Why(advanced);
    }
  }
  const std::array<rt::PrefillGoOn, 2> go_on{};
  while (!sessions[0]->done() && !sessions[1]->done()) {
    const std::array<rt::Llm::PromptSession*, 2> both = {sessions[0].get(), sessions[1].get()};
    auto ran = llm_->RunPromptWave(both, go_on);
    ASSERT_TRUE(ran) << Why(ran);
  }
  EXPECT_TRUE(sessions[0]->done() && sessions[1]->done());
  EXPECT_GE(llm_->counts().joined_prefill_steps, 1U);
  std::array<std::vector<float>, 2> lasts = {sessions[0]->last(), sessions[1]->last()};
  for (auto& session : sessions) {
    auto finished = session->Finish();
    ASSERT_TRUE(finished) << Why(finished);
  }
  rt::GenerateOptions options;
  options.max_tokens = 16;
  std::array<rt::Generation, 2> outs;
  std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> generations;
  for (std::size_t i = 0; i < 2; ++i) {
    auto begun = BranchAt(i).BeginGeneration(lasts[i], options, outs[i]);
    ASSERT_TRUE(begun.has_value()) << begun.error();
    generations[i] = std::move(*begun);
  }
  for (int guard = 0; guard < 64; ++guard) {
    std::vector<rt::Llm::GenerationSession*> active;
    for (auto& g : generations) {
      if (!g->done()) active.push_back(g.get());
    }
    if (active.empty()) break;
    auto ran = llm_->RunGenerationWave(active);
    ASSERT_TRUE(ran) << Why(ran);
  }
  for (std::size_t i = 0; i < 2; ++i) {
    auto finished = generations[i]->Finish();
    ASSERT_TRUE(finished) << Why(finished);
    EXPECT_EQ(outs[i].tokens, Chain(prompts[i], 16)) << i;
  }
  Close();
  EXPECT_GE(llm_->counts().joined_waves, 1U);
}

// A joined prompt step whose owners' last chunks differ in rows (they step
// apart) builds both of those steps while it runs, so neither is planned
// on its own first run; the prompts still end on the chain.
TEST_F(EngineLlmTest, UnequalLastChunksAreBuiltAhead) {
  equal_prefill_ = true;
  Start(false, false);
  const std::array<std::vector<std::int32_t>, 2> prompts = {Prompt(kChunk + 20, 3),
                                                            Prompt(kChunk + 40, 17)};
  rt::Llm::Branch& a = BranchAt(0);
  rt::Llm::Branch& b = BranchAt(1);
  Open({&a, &b});
  std::array<std::unique_ptr<rt::Llm::PromptSession>, 2> sessions;
  for (std::size_t i = 0; i < 2; ++i) {
    auto begun = BranchAt(i).BeginPrompt(prompts[i]);
    ASSERT_TRUE(begun.has_value()) << begun.error();
    sessions[i] = std::move(*begun);
    while (!sessions[i]->done() && sessions[i]->NextUnit().has_value() &&
           sessions[i]->NextUnit()->phase != rt::Llm::PromptSession::Phase::kChunk) {
      auto advanced = sessions[i]->Advance();
      ASSERT_TRUE(advanced) << Why(advanced);
    }
  }
  const std::uint64_t before = llm_->runner().lookahead_stats().built;
  // The first chunks joined; then each prompt's last chunk alone.
  const std::array<rt::Llm::PromptSession*, 2> both = {sessions[0].get(), sessions[1].get()};
  const std::array<rt::PrefillGoOn, 2> go_on{};
  auto ran = llm_->RunPromptWave(both, go_on);
  ASSERT_TRUE(ran) << Why(ran);
  EXPECT_EQ(llm_->counts().joined_prefill_steps, 1U);
  EXPECT_EQ(llm_->runner().lookahead_stats().built - before, 2U);
  const std::size_t built = source_->built().size();
  for (auto& session : sessions) {
    while (!session->done()) {
      auto advanced = session->Advance();
      ASSERT_TRUE(advanced) << Why(advanced);
    }
  }
  // Nothing more was built: both last chunks ran on plans built ahead.
  EXPECT_EQ(source_->built().size(), built);
  for (std::size_t i = 0; i < 2; ++i) {
    EXPECT_EQ(ArgmaxOf(sessions[i]->last()), Chain(prompts[i], 1).front()) << i;
    auto finished = sessions[i]->Finish();
    ASSERT_TRUE(finished) << Why(finished);
  }
  Close();
}

// A joined prompt wave ran with both owners' next chunks predicted (built,
// captured and their state prepared ahead); then the first owner's
// callback stops it. Its peer runs on alone and ends on its chain; the
// stopped owner keeps the prefix its completed chunk wrote (an abandoned
// prediction leaves no pending preparation), and its next turn reuses that
// prefix and follows its own chain.
TEST_F(EngineLlmTest, AStoppedOwnerKeepsItsCompletedPrefixAndItsPeerRunsOn) {
  Start(false, false);
  const std::array<std::vector<std::int32_t>, 2> prompts = {Prompt(3 * kChunk, 5),
                                                            Prompt(3 * kChunk, 23)};
  rt::Llm::Branch& a = BranchAt(0);
  rt::Llm::Branch& b = BranchAt(1);
  Open({&a, &b});
  std::array<std::unique_ptr<rt::Llm::PromptSession>, 2> sessions;
  for (std::size_t i = 0; i < 2; ++i) {
    auto begun = BranchAt(i).BeginPrompt(prompts[i]);
    ASSERT_TRUE(begun.has_value()) << begun.error();
    sessions[i] = std::move(*begun);
    while (!sessions[i]->done() && sessions[i]->NextUnit().has_value() &&
           sessions[i]->NextUnit()->phase != rt::Llm::PromptSession::Phase::kChunk) {
      auto advanced = sessions[i]->Advance();
      ASSERT_TRUE(advanced) << Why(advanced);
    }
  }
  const std::array<rt::Llm::PromptSession*, 2> both = {sessions[0].get(), sessions[1].get()};
  const std::array<rt::PrefillGoOn, 2> go_on{};
  auto ran = llm_->RunPromptWave(both, go_on);
  ASSERT_TRUE(ran) << Why(ran);
  EXPECT_EQ(llm_->counts().joined_prefill_steps, 1U);
  EXPECT_GE(llm_->runner().lookahead_stats().built, 1U);
  ASSERT_EQ(a.history().size(), kChunk);
  const std::array<rt::PrefillGoOn, 2> stop_first = {[](std::uint32_t) { return false; },
                                                     rt::PrefillGoOn{}};
  ran = llm_->RunPromptWave(both, stop_first);
  ASSERT_TRUE(ran) << Why(ran);
  EXPECT_TRUE(sessions[0]->done());
  EXPECT_FALSE(node_->has_pending_state_preparation());
  auto finished = sessions[0]->Finish();
  ASSERT_TRUE(finished) << Why(finished);
  EXPECT_EQ(a.history(),
            std::vector<std::int32_t>(prompts[0].begin(), prompts[0].begin() + kChunk));
  while (!sessions[1]->done()) {
    const std::array<rt::Llm::PromptSession*, 1> alone = {sessions[1].get()};
    const std::array<rt::PrefillGoOn, 1> on{};
    ran = llm_->RunPromptWave(alone, on);
    ASSERT_TRUE(ran) << Why(ran);
  }
  EXPECT_EQ(ArgmaxOf(sessions[1]->last()), Chain(prompts[1], 1).front());
  finished = sessions[1]->Finish();
  ASSERT_TRUE(finished) << Why(finished);
  EXPECT_EQ(b.history(), prompts[1]);
  EXPECT_FALSE(node_->has_pending_state_preparation());
  Close();
  const Turned next = Turn(0, prompts[0], 6);
  EXPECT_EQ(next.reused, kChunk);
  EXPECT_EQ(next.out.tokens, Chain(prompts[0], 6));
}

TEST_F(EngineLlmTest, ConfiguredPlainCohortKeepsCompanionStateAndSpeculativeSessionResults) {
  using Wave = llmp::execution::AdaptiveWaveMode;
  wave_mode_.emplace(Wave::Costs{}, Wave::Force::kPlain);
  Start(true, true);
  const std::array prompts{Prompt(32, 5), Prompt(32, 17)};
  std::array<rt::Generation, 2> outputs;
  JoinedTurn(prompts, outputs);
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    EXPECT_EQ(outputs[i].tokens, Chain(prompts[i], 16));
    ASSERT_EQ(outputs[i].logits.size(), 16U);
    for (std::size_t row = 0; row < 16; ++row)
      EXPECT_EQ(ArgmaxOf(outputs[i].logits[row]), outputs[i].tokens[row]);
  }
  EXPECT_EQ(llm_->counts().speculative_units, 0U);
  // A lone owner still speculates and reads the companion state written by
  // the preceding ordinary target waves.
  const auto continuation = Continue(0, outputs[0], {});
  const auto next = Turn(0, continuation, 8);
  EXPECT_EQ(next.out.tokens, Chain(continuation, 8));
  EXPECT_GT(llm_->counts().drafted, 0U);
}

TEST_F(EngineLlmTest, ExplicitSpeculativeWaveKeepsTheExistingJoinedMode) {
  using Wave = llmp::execution::AdaptiveWaveMode;
  wave_mode_.emplace(Wave::Costs{}, Wave::Force::kSpeculative);
  Start(true, true);
  const std::array prompts{Prompt(32, 5), Prompt(32, 17)};
  std::array<rt::Generation, 2> outputs;
  JoinedTurn(prompts, outputs);
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    EXPECT_EQ(outputs[i].tokens, Chain(prompts[i], 16));
    EXPECT_EQ(outputs[i].logits.size(), 16U);
  }
  EXPECT_GT(llm_->counts().speculative_units, 0U);
  EXPECT_GT(llm_->counts().drafted, 0U);
}

// Speculation with two drafters in a cascade: the MTP-like drafter's two
// proposals and the block's first follow the chain, the block's second
// does not, so a verify keeps four of its five rows; the tokens are the
// plain chain's all the same, alone and in a joined wave, with their rows.
TEST_F(EngineLlmTest, SpeculationWithTwoDraftersKeepsThePlainChain) {
  Start(/*drafters=*/true, /*speculate=*/true);
  EXPECT_TRUE(llm_->speculative());
  const auto prompt = Prompt(200, 5);
  const Turned first = Turn(0, prompt, 40);
  EXPECT_EQ(first.out.tokens, Chain(prompt, 40));
  EXPECT_GT(first.out.drafted, 0U);
  EXPECT_GT(first.out.accepted, 0U);
  EXPECT_LT(first.out.accepted, first.out.drafted);  // the block's fill rows miss
  EXPECT_GT(llm_->counts().speculative_units, 0U);

  const auto other = Prompt(90, 17);
  const Turned rows = Turn(1, other, 25, /*keep_logits=*/true);
  EXPECT_EQ(rows.out.tokens, Chain(other, 25));
  ASSERT_EQ(rows.out.logits.size(), rows.out.tokens.size());
  for (std::size_t i = 0; i < rows.out.tokens.size(); ++i) {
    EXPECT_EQ(ArgmaxOf(rows.out.logits[i]), rows.out.tokens[i]) << i;
  }

  // Both continued in speculative waves.
  const auto next0 = Continue(0, first.out, Prompt(10, 2));
  const auto next1 = Continue(1, rows.out, Prompt(12, 4));
  rt::Llm::Branch& a = BranchAt(0);
  rt::Llm::Branch& b = BranchAt(1);
  Open({&a, &b});
  std::array<std::vector<float>, 2> lasts;
  for (std::size_t i = 0; i < 2; ++i) {
    std::uint32_t reused = 0;
    auto prepared = BranchAt(i).PreparePrompt(i == 0 ? next0 : next1, 0, lasts[i], reused);
    ASSERT_TRUE(prepared) << Why(prepared);
    EXPECT_GT(reused, 0U);
  }
  rt::GenerateOptions options;
  options.max_tokens = 20;
  std::array<rt::Generation, 2> outs;
  std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> generations;
  for (std::size_t i = 0; i < 2; ++i) {
    auto begun = BranchAt(i).BeginGeneration(lasts[i], options, outs[i]);
    ASSERT_TRUE(begun.has_value()) << begun.error();
    generations[i] = std::move(*begun);
  }
  const std::uint64_t waves = llm_->counts().joined_waves;
  for (int guard = 0; guard < 64; ++guard) {
    std::vector<rt::Llm::GenerationSession*> active;
    for (auto& g : generations) {
      if (!g->done()) active.push_back(g.get());
    }
    if (active.empty()) break;
    auto ran = llm_->RunGenerationWave(active);
    ASSERT_TRUE(ran) << Why(ran);
  }
  for (std::size_t i = 0; i < 2; ++i) {
    auto finished = generations[i]->Finish();
    ASSERT_TRUE(finished) << Why(finished);
  }
  Close();
  EXPECT_EQ(outs[0].tokens, Chain(next0, 20));
  EXPECT_EQ(outs[1].tokens, Chain(next1, 20));
  EXPECT_GT(llm_->counts().joined_waves, waves);
}

TEST_F(EngineLlmTest, DecodeObservationPreservesMappedTwoOwnerRunAndMarksOverflow) {
  struct Run {
    std::array<rt::Generation, 3> outputs;
    std::array<std::vector<std::int32_t>, 3> histories;
    std::array<std::vector<std::byte>, 3> images;
    std::uint64_t drafted = 0;
    std::uint64_t accepted = 0;
    std::size_t events_before_restore = 0;
    std::size_t events_after_restore = 0;
    std::unique_ptr<rt::LlmDecodeObservation> trace;
  };
  const auto exercise = [this](bool observe, std::size_t event_limit) {
    Run run;
    Start(/*drafters=*/true, /*speculate=*/true);
    if (!llm_) {
      ADD_FAILURE() << "fake speculative model did not start";
      return run;
    }
    auto mapped = rt::LlmTestAccess::SetMappedDrafterHeadForTest(*llm_, 1);
    if (!mapped) {
      ADD_FAILURE() << Why(mapped);
      Stop();
      return run;
    }
    if (observe) {
      const auto bytes = rt::LlmDecodeObservation::BoundedBytes(
          event_limit, rt::LlmDecodeObservation::kMaxTokensPerEvent);
      if (!node_->ChargeHost(bytes, false)) {
        ADD_FAILURE() << "cannot fund bounded decode trace";
        Stop();
        return run;
      }
      run.trace = std::make_unique<rt::LlmDecodeObservation>(
          event_limit, rt::LlmDecodeObservation::kMaxTokensPerEvent);
      auto installed = rt::LlmTestAccess::InstallDecodeObservation(*llm_, *run.trace, false);
      if (!installed) {
        ADD_FAILURE() << Why(installed);
        Stop();
        return run;
      }
    }
    const std::array prompts{Prompt(200, 5), Prompt(90, 17)};
    for (std::size_t owner = 0; owner < prompts.size(); ++owner) {
      const Turned turn = Turn(owner, prompts[owner], owner == 0 ? 40 : 25,
                               /*keep_logits=*/true);
      run.outputs[owner] = turn.out;
      EXPECT_EQ(turn.out.tokens, Chain(prompts[owner], owner == 0 ? 40 : 25));
      EXPECT_EQ(turn.out.logits.size(), turn.out.tokens.size());
      run.histories[owner] = BranchAt(owner).history();
      run.images[owner] = NativeImage(static_cast<std::uint32_t>(owner));
    }
    if (run.trace) run.events_before_restore = run.trace->count;
    const auto depth_before_spill = Depth(0);
    auto spilled = llm_->SpillIdle(BranchAt(0));
    if (!spilled) {
      ADD_FAILURE() << Why(spilled);
      Stop();
      return run;
    }
    Open({&BranchAt(0)});
    auto restore = BranchAt(0).BeginPrompt(BranchAt(0).history());
    if (!restore) {
      ADD_FAILURE() << restore.error();
      Close();
      Stop();
      return run;
    }
    while (!(*restore)->done()) {
      auto advanced = (*restore)->Advance();
      if (!advanced) {
        ADD_FAILURE() << Why(advanced);
        if (!(*restore)->done()) (*restore)->Cancel();
        (void)(*restore)->Finish();
        restore->reset();
        Close();
        Stop();
        return run;
      }
    }
    auto restored = (*restore)->Finish();
    if (!restored) {
      ADD_FAILURE() << Why(restored);
      restore->reset();
      Close();
      Stop();
      return run;
    }
    restore->reset();
    EXPECT_EQ(Depth(0), depth_before_spill);
    Close();
    const auto continuation = Continue(0, run.outputs[0], Prompt(10, 2));
    const Turned resumed = Turn(0, continuation, 12, /*keep_logits=*/true);
    run.outputs[2] = resumed.out;
    EXPECT_EQ(resumed.reused, run.histories[0].size());
    EXPECT_EQ(resumed.out.tokens, Chain(continuation, 12));
    run.histories[2] = BranchAt(0).history();
    run.images[2] = NativeImage(0);
    if (run.trace) run.events_after_restore = run.trace->count;
    run.drafted = llm_->counts().drafted;
    run.accepted = llm_->counts().accepted;
    EXPECT_GT(run.drafted, 0U);
    EXPECT_GT(run.accepted, 0U);
    Stop();  // destroys the orchestrator before the returned trace is inspected
    return run;
  };

  const Run plain = exercise(false, 0);
  const Run traced = exercise(true, rt::LlmDecodeObservation::kMaxEvents);
  const Run overflow = exercise(true, 1);
  ASSERT_TRUE(traced.trace);
  ASSERT_TRUE(overflow.trace);
  for (std::size_t owner = 0; owner < plain.outputs.size(); ++owner) {
    for (const Run* compared : {&traced, &overflow}) {
      EXPECT_EQ(compared->outputs[owner].tokens, plain.outputs[owner].tokens);
      EXPECT_EQ(compared->outputs[owner].logits, plain.outputs[owner].logits);
      EXPECT_EQ(compared->outputs[owner].drafted, plain.outputs[owner].drafted);
      EXPECT_EQ(compared->outputs[owner].accepted, plain.outputs[owner].accepted);
      EXPECT_EQ(compared->outputs[owner].steps, plain.outputs[owner].steps);
      EXPECT_EQ(compared->histories[owner], plain.histories[owner]);
      EXPECT_EQ(compared->images[owner], plain.images[owner]);
    }
  }
  EXPECT_EQ(traced.drafted, plain.drafted);
  EXPECT_EQ(traced.accepted, plain.accepted);
  EXPECT_EQ(overflow.drafted, plain.drafted);
  EXPECT_EQ(overflow.accepted, plain.accepted);

  ASSERT_FALSE(traced.trace->incomplete);
  ASSERT_GT(traced.trace->count, 0U);
  bool saw_first_drafter = false, saw_mapped_drafter = false;
  bool saw_discarded_suffix = false, saw_mapped_change = false;
  std::array<bool, 2> saw_slots{};
  std::array<std::uint32_t, 2> next_ordinal{};
  std::vector<std::int32_t> mapped_ids(kWidth);
  for (std::size_t row = 0; row < mapped_ids.size(); ++row)
    mapped_ids[row] = static_cast<std::int32_t>(mapped_ids.size() - row - 1);
  const std::string mapped_digest =
      llmp::base::ToHex(llmp::base::Sha256().Update(std::as_bytes(std::span(mapped_ids))).Finish());
  for (std::size_t i = 0; i < traced.trace->count; ++i) {
    const auto& event = traced.trace->events[i];
    ASSERT_LT(event.slot, saw_slots.size());
    saw_slots[event.slot] = true;
    EXPECT_EQ(event.ordinal, next_ordinal[event.slot]++);
    if (event.verify) {
      EXPECT_EQ(event.actual_rows, event.requested_rows);
      EXPECT_EQ(event.input_tokens.size(), event.requested_rows);
      EXPECT_FALSE(event.head_values.empty());  // all target verify rows, including suffix
      saw_discarded_suffix |= event.keep < event.requested_rows;
    } else if (event.drafter == 0) {
      saw_first_drafter = true;
      EXPECT_TRUE(event.head_map.empty());
    } else if (event.drafter == 1) {
      saw_mapped_drafter = true;
      EXPECT_EQ(event.head_map, mapped_digest);
      ASSERT_EQ(event.proposal_rows.size(), event.result_tokens.size());
      for (std::size_t row = 0; row < event.proposal_rows.size(); ++row) {
        ASSERT_LT(event.proposal_rows[row], mapped_ids.size());
        EXPECT_EQ(event.result_tokens[row], mapped_ids[event.proposal_rows[row]]);
        saw_mapped_change |=
            event.result_tokens[row] != static_cast<std::int32_t>(event.proposal_rows[row]);
      }
    }
  }
  EXPECT_TRUE(saw_slots[0]);
  EXPECT_TRUE(saw_slots[1]);
  EXPECT_TRUE(saw_first_drafter);
  EXPECT_TRUE(saw_mapped_drafter);
  EXPECT_TRUE(saw_discarded_suffix);
  EXPECT_TRUE(saw_mapped_change);
  EXPECT_GT(traced.events_after_restore, traced.events_before_restore);
  EXPECT_TRUE(overflow.trace->incomplete);
  EXPECT_EQ(overflow.trace->count, 1U);
}

TEST_F(EngineLlmTest, FullHeadDiagnosticMatchesConfiguredNativeTokenOutput) {
  struct Run {
    rt::Generation output;
    std::vector<std::int32_t> history;
    std::vector<std::byte> image;
    std::uint64_t drafted = 0;
    std::uint64_t accepted = 0;
    std::unique_ptr<rt::LlmDecodeObservation> trace;
  };
  const auto exercise = [this](bool observe, bool full_head) {
    Run run;
    native_outputs_ = true;
    Start(/*drafters=*/true, /*speculate=*/true);
    if (!llm_) {
      ADD_FAILURE() << "fake native-token model did not start";
      return run;
    }
    if (observe) {
      const auto bytes = rt::LlmDecodeObservation::BoundedBytes(
          rt::LlmDecodeObservation::kMaxEvents, rt::LlmDecodeObservation::kMaxTokensPerEvent);
      if (!node_->ChargeHost(bytes, false)) {
        ADD_FAILURE() << "cannot fund bounded decode trace";
        Stop();
        return run;
      }
      run.trace = std::make_unique<rt::LlmDecodeObservation>();
      auto installed = rt::LlmTestAccess::InstallDecodeObservation(*llm_, *run.trace, full_head);
      if (!installed) {
        ADD_FAILURE() << Why(installed);
        Stop();
        return run;
      }
    }
    const auto prompt = Prompt(120, 11);
    const Turned turn = Turn(0, prompt, 32, /*keep_logits=*/true);
    run.output = turn.out;
    EXPECT_EQ(run.output.tokens, Chain(prompt, 32));
    EXPECT_EQ(run.output.logits.size(), run.output.tokens.size());
    run.history = BranchAt(0).history();
    run.image = NativeImage(0);
    run.drafted = llm_->counts().drafted;
    run.accepted = llm_->counts().accepted;
    Stop();
    return run;
  };

  const Run plain = exercise(false, false);
  const Run configured = exercise(true, false);
  const Run full_head = exercise(true, true);
  ASSERT_TRUE(configured.trace);
  ASSERT_TRUE(full_head.trace);
  for (const Run* compared : {&configured, &full_head}) {
    EXPECT_EQ(compared->output.tokens, plain.output.tokens);
    EXPECT_EQ(compared->output.logits, plain.output.logits);
    EXPECT_EQ(compared->output.drafted, plain.output.drafted);
    EXPECT_EQ(compared->output.accepted, plain.output.accepted);
    EXPECT_EQ(compared->output.steps, plain.output.steps);
    EXPECT_EQ(compared->history, plain.history);
    EXPECT_EQ(compared->image, plain.image);
    EXPECT_EQ(compared->drafted, plain.drafted);
    EXPECT_EQ(compared->accepted, plain.accepted);
  }
  bool saw_native = false, saw_head = false;
  for (std::size_t i = 0; i < configured.trace->count; ++i) {
    const auto& event = configured.trace->events[i];
    if (!event.verify) {
      saw_native |= event.kind == rt::LlmDecodeObservation::Kind::kDeviceTokens;
      EXPECT_TRUE(event.proposal_rows.empty());
    }
  }
  for (std::size_t i = 0; i < full_head.trace->count; ++i) {
    const auto& event = full_head.trace->events[i];
    if (!event.verify) {
      saw_head |= event.kind == rt::LlmDecodeObservation::Kind::kHeadRows;
      EXPECT_EQ(event.head_width, kWidth);
      EXPECT_EQ(event.proposal_rows.size(), event.result_tokens.size());
      EXPECT_FALSE(event.head_values.empty());
    }
  }
  EXPECT_TRUE(saw_native);
  EXPECT_TRUE(saw_head);
  EXPECT_FALSE(configured.trace->incomplete);
  EXPECT_FALSE(full_head.trace->incomplete);
}

TEST_F(EngineLlmTest, DecodeObservationRefusesAnActivePromptWithoutAbandoningIt) {
  Start(/*drafters=*/true, /*speculate=*/true);
  ASSERT_NE(llm_, nullptr);
  auto& branch = BranchAt(0);
  Open({&branch});
  auto prompt = Prompt(12, 7);
  auto opened = branch.BeginPrompt(prompt);
  ASSERT_TRUE(opened) << opened.error();
  const auto bytes = rt::LlmDecodeObservation::BoundedBytes(
      rt::LlmDecodeObservation::kMaxEvents, rt::LlmDecodeObservation::kMaxTokensPerEvent);
  ASSERT_TRUE(node_->ChargeHost(bytes, false));
  auto observer = std::make_unique<rt::LlmDecodeObservation>();
  const auto refused = rt::LlmTestAccess::InstallDecodeObservation(*llm_, *observer, false);
  ASSERT_FALSE(refused);
  EXPECT_EQ(refused.error(), "observation requires an empty default branch");
  if (!(*opened)->done()) (*opened)->Cancel();
  auto finished = (*opened)->Finish();
  ASSERT_TRUE(finished) << Why(finished);
  opened->reset();
  Close();
  Stop();
}

// An idle conversation spilled (every stage's file) and restored by its
// next turn's first unit: the turn reuses the whole history and continues
// the chain.
TEST_F(EngineLlmTest, ASpilledConversationComesBackExactly) {
  Start(true, true);
  const auto prompt = Prompt(180, 9);
  const Turned first = Turn(0, prompt, 12);
  EXPECT_EQ(first.out.tokens, Chain(prompt, 12));
  rt::Llm::Branch& branch = BranchAt(0);
  const std::size_t history = branch.history().size();
  auto spilled = llm_->SpillIdle(branch);
  ASSERT_TRUE(spilled) << Why(spilled);
  EXPECT_TRUE(branch.spilled());
  EXPECT_GT(llm_->SpilledStateBytes(branch), 0U);
  EXPECT_EQ(llm_->ResidentStateBytes(branch), 0U);
  const auto steps = [&] {
    return llm_->acceptance_profile(0).Steps(llmp::execution::ProposalSource::kLearnedDrafter);
  };
  const std::uint64_t learnt = steps();
  ASSERT_GT(learnt, 0U);
  const auto next = Continue(0, first.out, Prompt(20, 1));
  const Turned second = Turn(0, next, 15);
  EXPECT_EQ(second.reused, history);
  EXPECT_EQ(second.out.tokens, Chain(next, 15));
  EXPECT_FALSE(branch.spilled());
  EXPECT_EQ(llm_->spill_stats().spills, 1U);
  EXPECT_EQ(llm_->spill_stats().restores, 1U);
  // The drafter's acceptance profile is the conversation's: the restored
  // conversation goes on learning from what it had (S1b-2).
  EXPECT_GT(steps(), learnt);
}

// The draft schedule (its acceptance profile) belongs to the conversation,
// not to the slot's state (S1b-2): a block drafter's profile restarts when
// another conversation takes the slot, and survives the same conversation
// prefilled again from its start.
TEST_F(EngineLlmTest, TheDrafterProfileRestartsOnlyAtTheConversationBoundary) {
  Start(true, true);
  const auto steps = [&] {
    return llm_->acceptance_profile(0).Steps(llmp::execution::ProposalSource::kLearnedDrafter);
  };
  const auto prompt = Prompt(180, 9);
  const Turned first = Turn(0, prompt, 12);
  EXPECT_EQ(first.out.tokens, Chain(prompt, 12));
  const std::uint64_t learnt = steps();
  ASSERT_GT(learnt, 0U);

  // Spilled, then the same conversation asked again: a prompt equal to its
  // history reuses none of its state (prefilled from its start) but
  // continues the conversation, keeping its profile.
  rt::Llm::Branch& branch = BranchAt(0);
  auto spilled = llm_->SpillIdle(branch);
  ASSERT_TRUE(spilled) << Why(spilled);
  const std::vector<std::int32_t> again = branch.history();
  const Turned second = Turn(0, again, 6);
  EXPECT_EQ(second.reused, 0U);
  EXPECT_EQ(second.out.tokens, Chain(again, 6));
  EXPECT_GT(steps(), learnt);

  // Another conversation on the slot starts from the prior.
  Open({&branch});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(branch.PreparePrompt(Prompt(40, 3), 0, head, reused));
  EXPECT_EQ(reused, 0U);
  EXPECT_EQ(steps(), 0U);
  Close();
}

// A turn checkpoint at the renderer's boundary, restored when a later
// prompt diverges after it: the lifecycle's three-step restore with its
// positions and footprint, every stage's pages.
TEST_F(EngineLlmTest, ATurnCheckpointRestoresItsPrefix) {
  Start(true, true);
  const auto prompt = Prompt(300, 4);
  const Turned first = Turn(0, prompt, 8, false, /*boundary=*/200);
  EXPECT_EQ(first.out.tokens, Chain(prompt, 8));
  ASSERT_EQ(BranchAt(0).turn_checkpoints(), 1U);
  std::vector<std::int32_t> diverged(prompt.begin(), prompt.begin() + 250);
  const auto tail = Prompt(30, 11);
  diverged.insert(diverged.end(), tail.begin(), tail.end());
  const Turned second = Turn(0, diverged, 10);
  EXPECT_EQ(second.reused, 200U);
  EXPECT_EQ(second.out.tokens, Chain(diverged, 10));
}

// A turn checkpoint records the drafter taps' bookkeeping beside the state
// it saves (the taps' cells are state it holds), and its restore puts it
// back, so the next draft catches up from the captured features rather than
// starting without them (only acceptance, never tokens, would differ).
TEST_F(EngineLlmTest, ATurnCheckpointRestoresItsDrafterTapRows) {
  Start(true, true);
  const auto prompt = Prompt(300, 4);
  const Turned first = Turn(0, prompt, 8, false, /*boundary=*/200);
  EXPECT_EQ(first.out.tokens, Chain(prompt, 8));
  rt::Llm::Branch& branch = BranchAt(0);
  ASSERT_EQ(branch.turn_checkpoints(), 1U);
  const auto captured = rt::LlmTestAccess::CheckpointTaps(branch, 0);
  ASSERT_NE(captured.stages, 0U);
  EXPECT_EQ(captured.positions, 200U);
  // This fixture's taps are position rings, which keep no per-row
  // bookkeeping: what a per-row tap would hold by now (a later chunk's rows)
  // stands in for the taps having moved on (the engine's own restore of
  // them: ChunkFeatureTest.CheckpointRestoreWithItsTapRowsReadsTheCapturedFeatures).
  auto moved = rt::LlmTestAccess::Taps(*llm_, branch);
  ASSERT_EQ(moved.positions, branch.history().size());
  moved.held[kMtp] = {.first = 290, .count = 18, .preceding = 4};
  ASSERT_TRUE(rt::LlmTestAccess::SetTaps(*llm_, branch, moved));
  ASSERT_NE(rt::LlmTestAccess::Taps(*llm_, branch), captured);
  std::vector<std::int32_t> diverged(prompt.begin(), prompt.begin() + 250);
  const auto tail = Prompt(30, 11);
  diverged.insert(diverged.end(), tail.begin(), tail.end());
  Open({&branch});
  auto session = branch.BeginPrompt(diverged);
  ASSERT_TRUE(session) << session.error();
  // The first unit is the reuse: the checkpoint's restore.
  ASSERT_TRUE((*session)->Advance());
  EXPECT_EQ((*session)->reused(), 200U);
  EXPECT_EQ(rt::LlmTestAccess::Taps(*llm_, branch), captured);
  if (!(*session)->done()) (*session)->Cancel();
  auto finished = (*session)->Finish();
  ASSERT_TRUE(finished) << Why(finished);
  session->reset();
  Close();
  // The continuation from the restored checkpoint is the chain.
  const Turned second = Turn(0, diverged, 10);
  EXPECT_EQ(second.out.tokens, Chain(diverged, 10));
}

// Turn checkpoints are bounded by real resources (retention, the spill
// budget's disk, the kept record's format), not a count: a conversation
// keeps one a turn, and the spill budget's trim drops the oldest first.
TEST_F(EngineLlmTest, TurnCheckpointsAreBoundByResourcesNotACount) {
  Start(true, true);
  Turned turn = Turn(0, Prompt(300, 4), 8, false, /*boundary=*/200);
  for (int i = 0; i < 2; ++i) {
    const auto next = Continue(0, turn.out, Prompt(40, 5 + i));
    turn = Turn(0, next, 8, false, static_cast<std::uint32_t>(next.size() - 10));
  }
  rt::Llm::Branch& branch = BranchAt(0);
  ASSERT_EQ(branch.turn_checkpoints(), 3U);  // past the count of two it once kept
  const std::uint64_t bytes = branch.turn_checkpoint_bytes();
  ASSERT_TRUE(llm_->OldestTurnCheckpoint(branch).has_value());
  const std::uint64_t dropped = llm_->DropOldestTurnCheckpoint(branch);
  EXPECT_GT(dropped, 0U);
  EXPECT_EQ(branch.turn_checkpoints(), 2U);
  EXPECT_EQ(branch.turn_checkpoint_bytes(), bytes - dropped);
}

TEST_F(EngineLlmTest, ACheckpointIsAdmittedBeforeItWritesAndRefusalKeepsTheConversation) {
  Start(true, true);
  rt::Llm::Branch& branch = BranchAt(0);
  std::uint64_t budget = 0;
  std::uint64_t asked = 0;
  std::size_t attempts = 0;
  llm_->set_checkpoint_admission([&](std::uint64_t bytes) {
    ++attempts;
    asked = bytes;
    // Capture runs while the prompt holds its branch: those checkpoints
    // cannot be trimmed, but their complete files still count.
    EXPECT_FALSE(llm_->OldestTurnCheckpoint(branch));
    return rt::TurnCheckpointFits(budget, 0, branch.turn_checkpoint_bytes(), bytes);
  });
  Turned turn = Turn(0, Prompt(300, 4), 8, false, /*boundary=*/200);
  EXPECT_EQ(branch.turn_checkpoints(), 0U);
  EXPECT_EQ(attempts, 1U);
  EXPECT_GT(asked, 0U);
  EXPECT_EQ(asked % kept::kFileAlignment, 0U);
  EXPECT_EQ(turn.out.tokens, Chain(Prompt(300, 4), 8));
  budget = asked;
  auto next = Continue(0, turn.out, Prompt(40, 5));
  turn = Turn(0, next, 8, false, static_cast<std::uint32_t>(next.size() - 10));
  ASSERT_EQ(branch.turn_checkpoints(), 1U);
  EXPECT_LE(branch.turn_checkpoint_bytes(), budget);
  const auto held = branch.turn_checkpoint_bytes();
  next = Continue(0, turn.out, Prompt(40, 6));
  turn = Turn(0, next, 8, false, static_cast<std::uint32_t>(next.size() - 10));
  EXPECT_EQ(branch.turn_checkpoints(), 1U);
  EXPECT_EQ(branch.turn_checkpoint_bytes(), held);
  EXPECT_EQ(attempts, 3U);
  EXPECT_EQ(turn.out.tokens, Chain(next, 8));
}

TEST_F(EngineLlmTest, TrimmingAKeptCheckpointCanSpillAnotherConversationSynchronously) {
  const fs::path directory = root_ / "trim-kept";
  auto opened = pf::OpenPrivateDirectory(-1, directory.c_str());
  ASSERT_TRUE(opened.has_value());
  const int dir = *opened;
  rt::RequestMemory memory(0, 128 * kExtent, true);
  rt::StateKeeper keeper(1, {});
  const auto model = keeper.AddModel(::dup(dir));
  Start(false, false, [&](rt::Llm& llm) {
    llm.SetTokenMemory(memory);
    llm.set_kept({.keeper = &keeper,
                  .model = model,
                  .directory = dir,
                  .identity = {.build = "test build",
                               .artifact = "abcdef",
                               .drafter = "",
                               .layout = llm.KeptLayout()},
                  .adopt = {}});
  });
  bool trimming = false, reentered = false;
  memory.SetDriver(std::this_thread::get_id(), [&](std::uint64_t incoming) {
    if (trimming && incoming != 0 && !reentered) {
      reentered = true;
      // Server's token grower can reclaim idle state this way while the
      // outer DropOldestTurnCheckpoint is updating its kept record.
      EXPECT_TRUE(llm_->SpillIdle(BranchAt(1)));
    }
    return true;
  });
  Turn(0, Prompt(300, 4), 8, false, 200);
  Turn(1, Prompt(40, 5), 8);
  auto& branch = BranchAt(0);
  ASSERT_EQ(branch.turn_checkpoints(), 1U);
  ASSERT_TRUE(llm_->SpillIdle(branch));
  ASSERT_TRUE(keeper.Drain(rt::Clock::now() + std::chrono::seconds(30)));
  ASSERT_TRUE(keeper.Kept(model, 0));
  // Drain reports completed publication before the worker destroys its
  // Job and returns the record's token charge. Once that charge is gone,
  // shrink the exact grant so the replacement record must call Grow.
  const auto released_by = rt::Clock::now() + std::chrono::seconds(30);
  while (memory.used() != llm_->token_history_bytes() && rt::Clock::now() < released_by) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_EQ(memory.used(), llm_->token_history_bytes());
  memory.Settle(0, std::chrono::milliseconds{0});
  ASSERT_EQ(memory.grant(), memory.used());
  const auto spilled = [&] {
    return llm_->SpilledStateBytes(branch) + llm_->SpilledStateBytes(BranchAt(1));
  };
  const auto checkpoints = [&] { return branch.turn_checkpoint_bytes(); };
  const auto extra = checkpoints();
  ASSERT_GT(extra, 0U);
  const auto initially_spilled = spilled();
  const auto newly_spilled = llm_->ResidentStateBytes(BranchAt(1));
  ASSERT_GT(newly_spilled, 0U);
  // Both the checkpoint and the smaller second conversation must exceed
  // the available room. Their file sizes need not be the same.
  const auto budget = initially_spilled + extra + std::min(extra, newly_spilled) - 1;
  ASSERT_FALSE(rt::TurnCheckpointFits(budget, initially_spilled, checkpoints(), extra));
  ASSERT_TRUE(rt::TurnCheckpointFits(budget, initially_spilled, 0, extra));
  trimming = true;
  const bool fits = rt::TrimTurnCheckpointBudget(budget, extra, spilled, checkpoints, [&] {
    return llm_->DropOldestTurnCheckpoint(branch) != 0;
  });
  trimming = false;
  EXPECT_TRUE(reentered);
  EXPECT_TRUE(BranchAt(1).spilled());
  EXPECT_GT(spilled(), initially_spilled);
  EXPECT_EQ(checkpoints(), 0U);
  EXPECT_FALSE(fits);
  EXPECT_FALSE(rt::TurnCheckpointFits(budget, spilled(), checkpoints(), extra));
  ASSERT_TRUE(keeper.Drain(rt::Clock::now() + std::chrono::seconds(30)));
  Stop();
  ::close(dir);
}

TEST_F(EngineLlmTest, CheckpointCapacityIsHeldWhileFallbackStagingReclaims) {
  Start(false, false);  // no reserved staging: Capture uses its fallback
  Turn(1, Prompt(40, 5), 8);
  auto& branch = BranchAt(0);
  Open({&branch});
  const auto tokens = Prompt(300, 4);
  auto begun = branch.BeginPrompt(tokens, 200);
  ASSERT_TRUE(begun) << Failed(begun).value_or("");
  auto prompt = std::move(*begun);
  for (;;) {
    auto next = prompt->NextUnit();
    ASSERT_TRUE(next) << Failed(next).value_or("");
    if (next->phase == rt::Llm::PromptSession::Phase::kCheckpoint) break;
    ASSERT_TRUE(prompt->Advance());
  }
  const auto occupied = node_->catalog().OccupancyOf(node_->domain()).Total().value();
  ASSERT_GT(node_->budget().value(), occupied + kExtent);
  std::vector<llmp::catalog::ExtentId> staging;
  auto pad = node_->Pinned(node_->budget().value() - occupied - kExtent, 0, staging);
  ASSERT_TRUE(pad) << Failed(pad).value_or("");
  const auto victim = llm_->ResidentStateBytes(BranchAt(1));
  ASSERT_GT(victim, 0U);
  std::uint64_t budget = 0, admitted = 0;
  llm_->set_checkpoint_admission([&](std::uint64_t bytes) {
    admitted = bytes;
    budget = std::max(bytes, victim);  // either fits alone, never both
    return rt::TurnCheckpointFits(budget, 0, branch.turn_checkpoint_bytes(), bytes);
  });
  bool reclaimed = false;
  node_->SetReclaimer([&](std::uint64_t, en::PagedNode::ReclaimFor what,
                          std::span<const llmp::catalog::ExtentId>) -> std::uint64_t {
    EXPECT_EQ(what, en::PagedNode::ReclaimFor::kStaging);
    reclaimed = true;
    EXPECT_GT(admitted, 0U);
    EXPECT_EQ(branch.turn_checkpoint_bytes(), admitted);
    EXPECT_FALSE(llm_->OldestTurnCheckpoint(branch));
    // The server's spill admission counts the capture's capacity even
    // though its file has not yet been published on the branch.
    if (!rt::TurnCheckpointFits(budget, 0, branch.turn_checkpoint_bytes(), victim)) return 0;
    EXPECT_TRUE(llm_->SpillIdle(BranchAt(1)));
    return victim;
  });
  ASSERT_TRUE(prompt->Advance());  // staging refuses this optional save
  EXPECT_TRUE(reclaimed);
  EXPECT_FALSE(BranchAt(1).spilled());
  EXPECT_EQ(branch.turn_checkpoints(), 0U);
  EXPECT_EQ(branch.turn_checkpoint_bytes(), 0U);  // failed capture returned its capacity
  node_->SetReclaimer({});
  ASSERT_TRUE(node_->FreePinned(*pad));
  while (!prompt->done()) ASSERT_TRUE(prompt->Advance());
  ASSERT_TRUE(prompt->Finish());
  prompt.reset();
  Close();
  // A later successful capture transfers the reservation to its file,
  // counted once, and still produces the uninterrupted token chain.
  const auto turn = Turn(0, Prompt(320, 7), 8, false, 220);
  EXPECT_EQ(turn.out.tokens, Chain(Prompt(320, 7), 8));
  EXPECT_EQ(branch.turn_checkpoints(), 1U);
  EXPECT_EQ(branch.turn_checkpoint_bytes(), admitted);
}

TEST_F(EngineLlmTest, CancelledCheckpointCaptureReturnsItsDiskCapacity) {
  Start(false, false);
  auto& branch = BranchAt(0);
  Open({&branch});
  auto begun = branch.BeginPrompt(Prompt(300, 4), 200);
  ASSERT_TRUE(begun) << Failed(begun).value_or("");
  auto prompt = std::move(*begun);
  for (;;) {
    auto next = prompt->NextUnit();
    ASSERT_TRUE(next) << Failed(next).value_or("");
    if (next->phase == rt::Llm::PromptSession::Phase::kCheckpoint) break;
    ASSERT_TRUE(prompt->Advance());
  }
  std::uint64_t admitted = 0;
  llm_->set_checkpoint_admission([&](std::uint64_t bytes) {
    admitted = bytes;
    return true;
  });
  unsigned calls = 0;
  ASSERT_TRUE(prompt->Advance([&](std::uint32_t) {
    if (++calls == 1) return true;  // before capture admission
    EXPECT_GT(admitted, 0U);
    EXPECT_EQ(branch.turn_checkpoint_bytes(), admitted);
    return false;  // Capture's first cancellation checkpoint
  }));
  EXPECT_EQ(calls, 2U);
  EXPECT_TRUE(prompt->done());
  EXPECT_EQ(branch.turn_checkpoints(), 0U);
  EXPECT_EQ(branch.turn_checkpoint_bytes(), 0U);
  ASSERT_TRUE(prompt->Finish());
  prompt.reset();
  Close();
}

// The speed gate's diagnostic (ServingOptions::diagnostic_skip_turn_
// checkpoints): the turn saves no checkpoint and is otherwise the same (its
// tokens and the steps it ran); a later divergent prompt then has none to
// restore and prefills, with the same reply.
TEST_F(EngineLlmTest, TheGateDiagnosticSkipsOnlyTheTurnCheckpointSave) {
  const auto prompt = Prompt(300, 4);
  std::vector<std::int32_t> diverged(prompt.begin(), prompt.begin() + 250);
  const auto tail = Prompt(30, 11);
  diverged.insert(diverged.end(), tail.begin(), tail.end());
  struct Seen {
    std::vector<std::int32_t> tokens;
    std::uint64_t queued = 0, executed = 0;
    std::size_t checkpoints = 0;
    std::uint32_t reused = 0;
  };
  std::array<Seen, 2> seen;
  for (const bool save : {true, false}) {
    save_checkpoints_ = save;
    Start(false, false);
    Seen& s = seen.at(save ? 0 : 1);
    const Turned first = Turn(0, prompt, 8, false, /*boundary=*/200);
    s.tokens = first.out.tokens;
    s.queued = source_->queued();
    s.executed = source_->executed();
    s.checkpoints = BranchAt(0).turn_checkpoints();
    const Turned second = Turn(0, diverged, 10);
    EXPECT_EQ(second.out.tokens, Chain(diverged, 10));
    s.reused = second.reused;
    Stop();
  }
  EXPECT_EQ(seen[0].tokens, Chain(prompt, 8));
  EXPECT_EQ(seen[1].tokens, seen[0].tokens);
  EXPECT_EQ(seen[1].queued, seen[0].queued);
  EXPECT_EQ(seen[1].executed, seen[0].executed);
  EXPECT_EQ(seen[0].checkpoints, 1U);
  EXPECT_EQ(seen[1].checkpoints, 0U);
  EXPECT_EQ(seen[0].reused, 200U);
  EXPECT_EQ(seen[1].reused, 0U);
}

// D-102's rung 2: a step that failed after it queued its work faults the
// cohort; recovery discards what the failure may have touched (the resident
// conversation, forgotten) and keeps the spilled one, which continues.
TEST_F(EngineLlmTest, RecoveryKeepsTheSpilledConversationAndForgetsTheRest) {
  Start(false, false);
  const auto kept_prompt = Prompt(100, 2);
  const Turned kept_turn = Turn(1, kept_prompt, 6);
  rt::Llm::Branch& spilled = BranchAt(1);
  ASSERT_TRUE(llm_->SpillIdle(spilled));
  const std::size_t history = spilled.history().size();

  rt::Llm::Branch& failing = BranchAt(0);
  Open({&failing});
  std::vector<float> last;
  std::uint32_t reused = 0;
  ASSERT_TRUE(failing.PreparePrompt(Prompt(70, 3), 0, last, reused));
  source_->options().fail_run = kn::StepError::kUnknown;
  rt::GenerateOptions options;
  options.max_tokens = 4;
  rt::Generation out;
  EXPECT_FALSE(failing.Generate(last, options, out));
  source_->options().fail_run.reset();
  std::ignore = node_->EndRequest(0);
  // The stream fenced, as the server's recovery does first.
  ASSERT_TRUE(node_->Job(
      llmp::catalog::Closure{},
      [](llmp::providers::NativeStream) { return llmp::scheduler::JobResult::kQueued; },
      "fencing the test's stream", 0));
  auto recovered = llm_->RecoverInPlace();
  ASSERT_TRUE(recovered) << Why(recovered);
  EXPECT_TRUE(failing.history().empty());
  EXPECT_TRUE(spilled.spilled());
  EXPECT_EQ(spilled.history().size(), history);

  const auto next = Continue(1, kept_turn.out, Prompt(9, 8));
  const Turned resumed = Turn(1, next, 7);
  EXPECT_EQ(resumed.reused, history);
  EXPECT_EQ(resumed.out.tokens, Chain(next, 7));
  const auto fresh = Prompt(40, 21);
  const Turned again = Turn(0, fresh, 5);
  EXPECT_EQ(again.out.tokens, Chain(fresh, 5));
}

// F15a: a chunk bound that is not a whole number of row tiles cuts tiled
// chunks (PrefillRows: 1024 of 1030), which are still full chunks, so the
// next one is recorded beside the current run and replays when prefill graph
// capture allows chunks that wide (default max_prefill_capture_rows is 512).
TEST_F(EngineLlmTest, ATiledFullChunkIsRecordedAheadOfItsUse) {
  context_rows_ = 4096;
  chunk_rows_ = 1030;
  max_prefill_capture_rows_ = 0;
  Start(false, false);
  const auto prompt = Prompt(3 * 1024 + 100, 7);
  const Turned turn = Turn(0, prompt, 2);
  EXPECT_EQ(turn.out.tokens, Chain(prompt, 2));
  EXPECT_GE(llm_->runner().lookahead_stats().captured_ahead, 1U);
}

// F15a: the drafter's catch-up after a prompt chunk (CatchUpPrompt) is a
// step of its own. One that fails after it queued its work faults the
// cohort although the chunk itself retired: the prompt fails, and after the
// fence the model recovers, prefills it again and drafts.
TEST_F(EngineLlmTest, APromptCatchUpOfUnknownEffectFailsThePromptAndRecovers) {
  native_outputs_ = true;
  Start(true, true);
  const auto prompt = Prompt(2 * kChunk + 5, 3);
  rt::Llm::Branch& branch = BranchAt(0);
  Open({&branch});
  source_->options().positioned = true;  // eager runs, so the fault reaches them
  source_->options().fail_run = kn::StepError::kUnknown;
  source_->options().fail_phase = pl::Phase::kDraft;
  const auto before = source_->executed();
  std::vector<float> last;
  std::uint32_t reused = 0;
  EXPECT_FALSE(branch.PreparePrompt(prompt, 0, last, reused));
  EXPECT_GT(source_->executed(), before);  // the queued catch-up ran
  EXPECT_FALSE(llm_->runner().slots().usable(0));
  source_->options().fail_run.reset();
  source_->options().fail_phase.reset();
  std::ignore = node_->EndRequest(0);
  ASSERT_TRUE(node_->Job(
      llmp::catalog::Closure{},
      [](llmp::providers::NativeStream) { return llmp::scheduler::JobResult::kQueued; },
      "fencing the test's stream", 0));
  auto recovered = llm_->RecoverInPlace();
  ASSERT_TRUE(recovered) << Why(recovered);
  EXPECT_TRUE(branch.history().empty());
  const Turned again = Turn(0, prompt, 12);
  EXPECT_EQ(again.reused, 0U);
  EXPECT_EQ(again.out.tokens, Chain(prompt, 12));
  EXPECT_GT(again.out.drafted, 0U);
  EXPECT_GT(again.out.accepted, 0U);
}

// Kept across a restart (D-105) with a spill file a stage (record version
// 2): the first process spills a conversation with a turn checkpoint and
// its record is written; the second checks the record and every stage's
// file, adopts it, and its next turn restores the state from the files and
// continues the chain. A record of version 1 for the other slot is refused
// and removed.
TEST_F(EngineLlmTest, AConversationIsKeptAcrossARestartInStageFiles) {
  const auto recipe = llmp::base::Sha256().Update("qualified kept execution").Finish();
  execution_identity_ = std::optional{recipe};
  const fs::path directory = root_ / "conversations";
  auto opened = pf::OpenPrivateDirectory(-1, directory.c_str());
  ASSERT_TRUE(opened.has_value());
  const int dir = *opened;
  kept::Identity identity{
      .build = "a test build", .artifact = "abcdef", .drafter = "", .layout = ""};
  std::vector<std::int32_t> history;
  rt::Generation reply;
  std::string layout;
  {
    rt::StateKeeper keeper(1, {});
    const std::size_t model = keeper.AddModel(::dup(dir));
    Start(true, true, [&](rt::Llm& llm) {
      layout = llm.KeptLayout();
      identity.layout = layout;
      llm.set_kept(
          {.keeper = &keeper, .model = model, .directory = dir, .identity = identity, .adopt = {}});
    });
    const auto prompt = Prompt(220, 6);
    const Turned first = Turn(0, prompt, 10, false, /*boundary=*/150);
    EXPECT_EQ(first.out.tokens, Chain(prompt, 10));
    reply = first.out;
    rt::Llm::Branch& branch = BranchAt(0);
    ASSERT_TRUE(llm_->SpillIdle(branch));
    history = branch.history();
    ASSERT_TRUE(keeper.Drain(std::chrono::steady_clock::now() + std::chrono::seconds(30)));
    EXPECT_TRUE(keeper.Kept(model, 0));
    llm_->PreserveKeptFiles();
    Stop();
  }
  for (const char* name :
       {"slot-0.state", "slot-0.stage-1.state", "slot-0.stage-2.state", "slot-0.record"}) {
    EXPECT_TRUE(fs::exists(directory / name)) << name;
  }
  auto text = pf::ReadPrivateFile(dir, "slot-0.record", kept::kMostRecordBytes);
  ASSERT_TRUE(text.has_value());
  auto record = kept::Decode(*text);
  ASSERT_TRUE(record.has_value()) << record.error();
  EXPECT_EQ(record->version, kept::kStageFilesVersion);
  ASSERT_EQ(record->files.size(), 3U);
  EXPECT_EQ(record->files[2].name, "slot-0.stage-2.state");
  EXPECT_EQ(record->tokens, history);
  EXPECT_EQ(record->checkpoints.size(), 1U);

  // A fresh owner with another backend/tuning/domain identity (or the legacy
  // null identity) must refuse the same saved record before adopting any state.
  // It uses ordinary scratch files: the authentic saved files stay untouched.
  for (int mutation = 0; mutation < 4; ++mutation) {
    SCOPED_TRACE(mutation);
    auto changed = recipe;
    if (mutation < 3) {
      changed[static_cast<std::size_t>(mutation)] ^= 1;
      execution_identity_ = std::optional{changed};
    } else {
      execution_identity_ = std::nullopt;
    }
    Start(true, true);
    EXPECT_NE(llm_->KeptLayout(), layout);
    EXPECT_EQ(llm_->KeptLayout(), llm_->runner().slots().kept_layout_id());
    auto expected_identity = identity;
    expected_identity.layout = llm_->KeptLayout();
    kept::Expected expected{.version = llm_->KeptVersion(),
                            .identity = expected_identity,
                            .slot = 0,
                            .regions = llm_->KeptRegions(),
                            .layouts = llm_->KeptLayouts(),
                            .context = llm_->usable_context(),
                            .vocabulary = kWidth,
                            .now_unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                               std::chrono::system_clock::now().time_since_epoch())
                                               .count(),
                            .retention_ms = 24LL * 3600 * 1000};
    auto candidate = *record;
    auto checked = kept::Check(candidate, expected);
    ASSERT_FALSE(checked);
    EXPECT_EQ(checked.error(),
              "a kept conversation's record: its state layout is not this runner's");
    std::vector<en::LiveState::Range> footprint;
    const auto layouts = llm_->KeptLayouts();
    for (const auto& extent : record->extents) {
      const auto offset = std::uint64_t{extent.index} * kExtent;
      ASSERT_LT(extent.region, layouts.size());
      ASSERT_LT(offset, layouts[extent.region]);
      footprint.push_back({.region = extent.region,
                           .offset = offset,
                           .bytes = std::min(kExtent, layouts[extent.region] - offset)});
    }
    auto& slots = llm_->runner().slots();
    ASSERT_TRUE(slots.ValidateFootprint(record->cursor, footprint));
    const auto before = NativeImage(0);
    const auto executed = source_->executed();
    auto adopt = slots.Adopt(0, record->cursor, footprint, layout);
    ASSERT_FALSE(adopt);
    EXPECT_NE(adopt.error().find("layout differs"), std::string::npos);
    EXPECT_FALSE(slots.adopted(0));
    EXPECT_EQ(NativeImage(0), before);
    EXPECT_TRUE(BranchAt(0).history().empty());
    Open({&BranchAt(0)});
    auto restore = slots.PrepareRestore(0, record->cursor, footprint, layout);
    ASSERT_FALSE(restore);
    EXPECT_NE(restore.error().find("source layout differs"), std::string::npos);
    EXPECT_EQ(NativeImage(0), before);
    EXPECT_EQ(source_->executed(), executed);
    Close();
    Stop();
    EXPECT_EQ(rt::VerifyKeptState(dir, *record), "");
  }
  execution_identity_ = std::optional{recipe};

  // The next process: the record checked against what it would write, its
  // files hashed, then adopted.
  rt::StateKeeper keeper(1, {});
  const std::size_t model = keeper.AddModel(::dup(dir));
  kept::Record old;
  Start(true, true, [&](rt::Llm& llm) {
    EXPECT_EQ(llm.KeptLayout(), layout);
    kept::Expected expected{.version = llm.KeptVersion(),
                            .identity = identity,
                            .slot = 0,
                            .regions = llm.KeptRegions(),
                            .layouts = llm.KeptLayouts(),
                            .context = llm.usable_context(),
                            .vocabulary = kWidth,
                            .now_unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                               std::chrono::system_clock::now().time_since_epoch())
                                               .count(),
                            .retention_ms = 24LL * 3600 * 1000};
    auto checked = kept::Check(*record, expected);
    ASSERT_TRUE(checked.has_value()) << checked.error();
    EXPECT_EQ(rt::VerifyKeptState(dir, *record), "");
    for (const kept::Checkpoint& c : record->checkpoints) {
      EXPECT_EQ(
          rt::VerifyKeptFile(dir, c.file, c.id, c.file_bytes, kept::CheckpointPlaces(c), c.digests),
          "");
    }
    EXPECT_EQ(rt::EmptyUnlisted(dir, *record), "");
    // The other slot's record of the old version: decoded, refused.
    old = *record;
    old.version = 1;  // the retired M3 runners' one spill file a slot
    old.slot = 1;
    old.files = {{.name = kept::StateFileName(1), .id = record->files[0].id, .bytes = 0}};
    old.checkpoints.clear();
    for (const std::uint64_t bytes : old.regions) old.files[0].bytes += bytes;
    expected.slot = 1;
    auto refused = kept::Check(old, expected);
    ASSERT_FALSE(refused.has_value());
    EXPECT_NE(refused.error().find("format version 1"), std::string::npos) << refused.error();
    std::vector<kept::FileId> ids;
    for (const kept::StateFile& file : record->files) ids.push_back(file.id);
    llm.set_kept({.keeper = &keeper,
                  .model = model,
                  .directory = dir,
                  .identity = identity,
                  .adopt = {0},
                  .files = {ids}});
  });
  rt::MemoryCharge charge;
  rt::Llm::Branch& branch = BranchAt(0);
  auto adopted = llm_->Adopt(branch, *record, charge);
  ASSERT_TRUE(adopted) << Why(adopted);
  EXPECT_EQ(branch.history(), history);
  EXPECT_TRUE(branch.spilled());
  EXPECT_EQ(branch.turn_checkpoints(), 1U);
  EXPECT_TRUE(keeper.Kept(model, 0));

  // The old record, written where the other slot's would be: no longer
  // read, and refused at adoption too (as decoded before), and removed.
  ASSERT_TRUE(pf::ReplacePrivateFile(dir, kept::RecordFileName(1).c_str(), kept::Encode(old)));
  auto old_text = pf::ReadPrivateFile(dir, kept::RecordFileName(1).c_str(), kept::kMostRecordBytes);
  ASSERT_TRUE(old_text.has_value());
  auto old_record = kept::Decode(*old_text);
  ASSERT_FALSE(old_record.has_value());
  EXPECT_NE(old_record.error().find("version"), std::string::npos) << old_record.error();
  rt::MemoryCharge old_charge;
  auto old_adopted = llm_->Adopt(BranchAt(1), old, old_charge);
  ASSERT_FALSE(old_adopted);
  EXPECT_NE(Why(old_adopted).find("format version"), std::string::npos) << Why(old_adopted);
  EXPECT_FALSE(fs::exists(directory / kept::RecordFileName(1)));
  EXPECT_TRUE(BranchAt(1).history().empty());
  // Only that slot's record went: the adopted slot's record and stage files
  // stay as they were.
  for (const char* name :
       {"slot-0.state", "slot-0.stage-1.state", "slot-0.stage-2.state", "slot-0.record"}) {
    EXPECT_TRUE(fs::exists(directory / name)) << name;
  }
  EXPECT_TRUE(keeper.Kept(model, 0));

  // Its next turn restores every stage from its files and continues.
  std::vector<std::int32_t> next = history;
  next.push_back(reply.tokens.back());
  const auto more = Prompt(15, 2);
  next.insert(next.end(), more.begin(), more.end());
  const Turned resumed = Turn(0, next, 12);
  EXPECT_EQ(resumed.reused, history.size());
  EXPECT_EQ(resumed.out.tokens, Chain(next, 12));
  EXPECT_FALSE(keeper.Kept(model, 0));  // live again: its record went
  Stop();
  (void)::close(dir);
}

// A file put under a kept name after the start checked it (between
// VerifyKeptState and the reopens that adopt it) is not the one its record
// names: a stage's spill file found so refuses the slot's adoption and a
// turn checkpoint found so is left out, and the file reached through the
// name is never adopted, written nor emptied (D-105 as amended).
TEST_F(EngineLlmTest, AFileSwappedInAfterTheChecksIsNeverAdoptedNorWritten) {
  const fs::path directory = root_ / "conversations";
  auto opened = pf::OpenPrivateDirectory(-1, directory.c_str());
  ASSERT_TRUE(opened.has_value());
  const int dir = *opened;
  kept::Identity identity{
      .build = "a test build", .artifact = "abcdef", .drafter = "", .layout = ""};
  {
    rt::StateKeeper keeper(1, {});
    const std::size_t model = keeper.AddModel(::dup(dir));
    Start(true, true, [&](rt::Llm& llm) {
      identity.layout = llm.KeptLayout();
      llm.set_kept(
          {.keeper = &keeper, .model = model, .directory = dir, .identity = identity, .adopt = {}});
    });
    for (const std::size_t slot : {std::size_t{0}, std::size_t{1}}) {
      const auto prompt = Prompt(220, 6 + static_cast<std::int32_t>(slot));
      (void)Turn(slot, prompt, 10, false, /*boundary=*/150);
      ASSERT_TRUE(llm_->SpillIdle(BranchAt(slot)));
    }
    ASSERT_TRUE(keeper.Drain(std::chrono::steady_clock::now() + std::chrono::seconds(30)));
    llm_->PreserveKeptFiles();
    Stop();
  }
  std::vector<kept::Record> records;
  for (const std::uint32_t slot : {0U, 1U}) {
    auto text =
        pf::ReadPrivateFile(dir, kept::RecordFileName(slot).c_str(), kept::kMostRecordBytes);
    ASSERT_TRUE(text.has_value()) << slot;
    auto record = kept::Decode(*text);
    ASSERT_TRUE(record.has_value()) << record.error();
    ASSERT_EQ(record->checkpoints.size(), 1U);
    // The start's checks pass: the files are the ones named.
    EXPECT_EQ(rt::VerifyKeptState(dir, *record), "");
    records.push_back(std::move(*record));
  }
  // Then each of two names becomes a link to a copy: the same bytes and
  // size, another file.
  const auto contents = [](const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  };
  const auto swap = [&](const std::string& name) {
    const fs::path foreign = root_ / ("foreign-" + name);
    fs::copy_file(directory / name, foreign);
    fs::remove(directory / name);
    fs::create_symlink(foreign, directory / name);
    return foreign;
  };
  const fs::path stage = swap("slot-0.stage-1.state");
  const fs::path checkpoint = swap(records[1].checkpoints[0].file);
  const std::string stage_bytes = contents(stage);
  const std::string checkpoint_bytes = contents(checkpoint);
  ASSERT_FALSE(stage_bytes.empty());
  ASSERT_FALSE(checkpoint_bytes.empty());

  // The next process reopens the files the start checked (PrepareKept
  // passes their identities).
  std::vector<std::vector<kept::FileId>> files;
  for (const kept::Record& record : records) {
    files.emplace_back();
    for (const kept::StateFile& file : record.files) files.back().push_back(file.id);
  }
  rt::StateKeeper keeper(1, {});
  const std::size_t model = keeper.AddModel(::dup(dir));
  Start(true, true, [&](rt::Llm& llm) {
    llm.set_kept({.keeper = &keeper,
                  .model = model,
                  .directory = dir,
                  .identity = identity,
                  .adopt = {0, 1},
                  .files = files});
  });
  rt::MemoryCharge first_charge;
  auto first = llm_->Adopt(BranchAt(0), records[0], first_charge);
  EXPECT_FALSE(first);
  if (!first) {
    EXPECT_NE(Why(first).find("not the one its record names"), std::string::npos) << Why(first);
    EXPECT_TRUE(BranchAt(0).ReleaseIdleState());  // as the server does with one refused
  }
  EXPECT_FALSE(fs::is_symlink(directory / "slot-0.stage-1.state"));
  rt::MemoryCharge second_charge;
  auto second = llm_->Adopt(BranchAt(1), records[1], second_charge);
  ASSERT_TRUE(second) << Why(second);
  EXPECT_EQ(BranchAt(1).turn_checkpoints(), 0U);
  // Both slots used and spilled again: neither file reached through a
  // swapped name changes.
  for (const std::size_t slot : {std::size_t{0}, std::size_t{1}}) {
    const auto prompt = Prompt(90, 30 + static_cast<std::int32_t>(slot));
    const Turned turned = Turn(slot, prompt, 6);
    EXPECT_EQ(turned.out.tokens, Chain(prompt, 6));
    ASSERT_TRUE(llm_->SpillIdle(BranchAt(slot)));
  }
  ASSERT_TRUE(keeper.Drain(std::chrono::steady_clock::now() + std::chrono::seconds(30)));
  EXPECT_TRUE(contents(stage) == stage_bytes);
  EXPECT_TRUE(contents(checkpoint) == checkpoint_bytes);
  Stop();
  (void)::close(dir);
}

// A slot set to be adopted without its record's file identities keeps
// none of its files: it gets new empty ones, so a file put under a name
// since the process before (here a link to a copy of the same size) is
// never used, nor emptied when the adoption is refused.
TEST_F(EngineLlmTest, AKeptSlotWithoutItsFileIdentitiesStartsFresh) {
  const fs::path directory = root_ / "conversations";
  auto opened = pf::OpenPrivateDirectory(-1, directory.c_str());
  ASSERT_TRUE(opened.has_value());
  const int dir = *opened;
  kept::Identity identity{
      .build = "a test build", .artifact = "abcdef", .drafter = "", .layout = ""};
  {
    rt::StateKeeper keeper(1, {});
    const std::size_t model = keeper.AddModel(::dup(dir));
    Start(true, true, [&](rt::Llm& llm) {
      identity.layout = llm.KeptLayout();
      llm.set_kept(
          {.keeper = &keeper, .model = model, .directory = dir, .identity = identity, .adopt = {}});
    });
    (void)Turn(0, Prompt(220, 6), 10, false);
    ASSERT_TRUE(llm_->SpillIdle(BranchAt(0)));
    ASSERT_TRUE(keeper.Drain(std::chrono::steady_clock::now() + std::chrono::seconds(30)));
    llm_->PreserveKeptFiles();
    Stop();
  }
  auto text = pf::ReadPrivateFile(dir, kept::RecordFileName(0).c_str(), kept::kMostRecordBytes);
  ASSERT_TRUE(text.has_value());
  auto record = kept::Decode(*text);
  ASSERT_TRUE(record.has_value()) << record.error();
  const std::string name = kept::StateFileName(0, 0);
  const fs::path foreign = root_ / "foreign";
  fs::copy_file(directory / name, foreign);
  fs::remove(directory / name);
  fs::create_symlink(foreign, directory / name);
  const auto contents = [](const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  };
  const std::string bytes = contents(foreign);
  ASSERT_FALSE(bytes.empty());
  ASSERT_NE(bytes.find_first_not_of('\0'), std::string::npos);

  rt::StateKeeper keeper(1, {});
  const std::size_t model = keeper.AddModel(::dup(dir));
  Start(true, true, [&](rt::Llm& llm) {
    llm.set_kept(
        {.keeper = &keeper, .model = model, .directory = dir, .identity = identity, .adopt = {0}});
  });
  rt::MemoryCharge charge;
  auto adopted = llm_->Adopt(BranchAt(0), *record, charge);
  ASSERT_FALSE(adopted);
  EXPECT_NE(Why(adopted).find("not the one its record names"), std::string::npos) << Why(adopted);
  EXPECT_TRUE(BranchAt(0).ReleaseIdleState());  // as the server does with one refused
  EXPECT_FALSE(fs::is_symlink(directory / name));
  EXPECT_TRUE(contents(foreign) == bytes);
  Stop();
  (void)::close(dir);
}

// A model's kept directory made unwritable after the start's checks, and
// an adopted slot's name made a link to nothing meanwhile: the model still
// registers, each slot spilling to an unnamed file (said, and kept for
// this run only), the adoption is refused and nothing in the directory is
// touched; the slots serve as fresh ones.
TEST_F(EngineLlmTest, ADirectoryUnwritableAfterTheChecksKeepsNothingAndStarts) {
  const fs::path directory = root_ / "conversations";
  auto opened = pf::OpenPrivateDirectory(-1, directory.c_str());
  ASSERT_TRUE(opened.has_value());
  const int dir = *opened;
  kept::Identity identity{
      .build = "a test build", .artifact = "abcdef", .drafter = "", .layout = ""};
  {
    rt::StateKeeper keeper(1, {});
    const std::size_t model = keeper.AddModel(::dup(dir));
    Start(true, true, [&](rt::Llm& llm) {
      identity.layout = llm.KeptLayout();
      llm.set_kept(
          {.keeper = &keeper, .model = model, .directory = dir, .identity = identity, .adopt = {}});
    });
    (void)Turn(0, Prompt(220, 6), 10, false);
    ASSERT_TRUE(llm_->SpillIdle(BranchAt(0)));
    ASSERT_TRUE(keeper.Drain(std::chrono::steady_clock::now() + std::chrono::seconds(30)));
    llm_->PreserveKeptFiles();
    Stop();
  }
  auto text = pf::ReadPrivateFile(dir, kept::RecordFileName(0).c_str(), kept::kMostRecordBytes);
  ASSERT_TRUE(text.has_value());
  auto record = kept::Decode(*text);
  ASSERT_TRUE(record.has_value()) << record.error();
  EXPECT_EQ(rt::VerifyKeptState(dir, *record), "");
  std::vector<kept::FileId> ids;
  for (const kept::StateFile& file : record->files) ids.push_back(file.id);
  // After the checks: the stage-0 name a link to nothing, the directory
  // closed to writes.
  const std::string name = kept::StateFileName(0, 0);
  fs::remove(directory / name);
  fs::create_symlink(root_ / "nothing", directory / name);
  const auto listing = [&] {
    std::vector<std::string> names;
    for (const auto& e : fs::directory_iterator(directory)) {
      names.push_back(e.path().filename().string());
    }
    std::ranges::sort(names);
    return names;
  };
  const std::vector<std::string> before = listing();

  // Writable again however the test ends, so TearDown removes it.
  struct Reopen {
    fs::path path;
    explicit Reopen(fs::path p) : path(std::move(p)) {}
    Reopen(const Reopen&) = delete;
    Reopen& operator=(const Reopen&) = delete;
    Reopen(Reopen&&) = delete;
    Reopen& operator=(Reopen&&) = delete;
    ~Reopen() {
      std::error_code ignored;
      fs::permissions(path, fs::perms::owner_all, fs::perm_options::replace, ignored);
    }
  } const reopen(directory);
  rt::StateKeeper keeper(1, {});
  const std::size_t model = keeper.AddModel(::dup(dir));
  Start(true, true, [&](rt::Llm& llm) {
    llm.set_kept({.keeper = &keeper,
                  .model = model,
                  .directory = dir,
                  .identity = identity,
                  .adopt = {0},
                  .files = {ids}});
    fs::permissions(directory, fs::perms::owner_read | fs::perms::owner_exec,
                    fs::perm_options::replace);
  });
  const std::vector<std::string> unkept = llm_->UnkeptSlots();
  ASSERT_EQ(unkept.size(), std::size_t{kSlots});
  EXPECT_NE(unkept[0].find("slot 0: the spill file"), std::string::npos) << unkept[0];
  rt::MemoryCharge charge;
  auto adopted = llm_->Adopt(BranchAt(0), *record, charge);
  ASSERT_FALSE(adopted);
  EXPECT_NE(Why(adopted).find("not the one its record names"), std::string::npos) << Why(adopted);
  EXPECT_TRUE(BranchAt(0).ReleaseIdleState());  // as the server does with one refused
  for (const std::size_t slot : {std::size_t{0}, std::size_t{1}}) {
    const auto prompt = Prompt(90, 30 + static_cast<std::int32_t>(slot));
    const Turned turned = Turn(slot, prompt, 6);
    EXPECT_EQ(turned.out.tokens, Chain(prompt, 6));
    ASSERT_TRUE(llm_->SpillIdle(BranchAt(slot)));
  }
  ASSERT_TRUE(keeper.Drain(std::chrono::steady_clock::now() + std::chrono::seconds(30)));
  fs::permissions(directory, fs::perms::owner_all, fs::perm_options::replace);
  EXPECT_EQ(listing(), before);
  EXPECT_TRUE(fs::is_symlink(directory / name));
  Stop();
  (void)::close(dir);
}

// Setup-only controls still own real runner mappings, staging and callbacks.
// Retire through the node while the serving adapter remains alive, including
// an early ASSERT return; dropping the adapter never authenticates a fence.
class SetupNodeRetirement {
 public:
  explicit SetupNodeRetirement(en::PagedNode& owner) : node_(owner) {}
  ~SetupNodeRetirement() {
    const auto retired = node_.TearDown({});
    EXPECT_TRUE(retired) << Why(retired);
  }

 private:
  en::PagedNode& node_;
};

// An adapter without its parts, or whose parts are refused, refuses Setup
// with its reason; nothing else runs.
TEST_F(EngineLlmTest, SetupRefusesWhatItCannotBuild) {
  en::PagedNode node(
      en::NodeSettings{.compute_streams = 1, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node.Open());
  // The adapters below hold no runner, so retiring after them is safe.
  const SetupNodeRetirement retirement(node);
  rt::Llm unbuilt(node, entry_, Settings(false), roles_, 0, {});
  EXPECT_FALSE(unbuilt.Setup());
  rt::Llm refused(node, entry_, Settings(false), roles_, 0,
                  [](const rt::ModelSettings&) -> std::expected<rt::LlmBuildParts, std::string> {
                    return std::unexpected(std::string("no step source yet"));
                  });
  auto set = refused.Setup();
  ASSERT_FALSE(set);
  EXPECT_NE(Why(set).find("no step source yet"), std::string::npos);
  EXPECT_FALSE(refused.SelectBranches({}));
  // Speculation on with parts that have no drafter: refused, never plain
  // in its place (M3's classes refused it too).
  rt::Llm plain(node, entry_, Settings(true), roles_, 0, Build(false));
  auto speculating = plain.Setup();
  ASSERT_FALSE(speculating);
  EXPECT_NE(Why(speculating).find("speculation is on but its parts have no drafter"),
            std::string::npos);
  // No runner: a server stopping after this failed start leaves it out of
  // the node's teardown (Server::TearDown) instead of asking for it.
  EXPECT_FALSE(unbuilt.has_paged());
  EXPECT_FALSE(refused.has_paged());
}

// A request's thinking when it names none: the slice's default (DeepSeek
// V4's on, as its M3 class served it), the template's own when unset, and
// off where thinking is not served; a request's own choice is kept.
TEST_F(EngineLlmTest, ConversationDefaultsFollowTheChatSlice) {
  struct Case {
    bool thinking;
    std::optional<bool> default_thinking;
    std::optional<bool> asked;
    std::optional<bool> expected;
  };
  for (const auto c :
       {Case{true, std::nullopt, std::nullopt, std::nullopt}, Case{true, true, std::nullopt, true},
        Case{true, false, std::nullopt, false}, Case{true, true, false, false},
        Case{true, false, true, true}, Case{false, std::nullopt, std::nullopt, false},
        Case{false, true, std::nullopt, false}, Case{false, true, true, true}}) {
    SCOPED_TRACE(
        std::format("{} {} {}", c.thinking, c.default_thinking.has_value(), c.asked.has_value()));
    en::PagedNode node(en::NodeSettings{
        .compute_streams = 1, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
    ASSERT_TRUE(node.Open());
    auto build = Build(false);
    rt::Llm llm(
        node, entry_, Settings(false), roles_, 0,
        [build,
         c](const rt::ModelSettings& settings) -> std::expected<rt::LlmBuildParts, std::string> {
          auto parts = build(settings);
          if (!parts) return parts;
          parts->chat.thinking = c.thinking;
          parts->chat.default_thinking = c.default_thinking;
          return parts;
        });
    const SetupNodeRetirement retirement(node);
    const auto set = llm.Setup();
    ASSERT_TRUE(set) << Why(set);
    llmp::chat::Conversation conversation;
    conversation.enable_thinking = c.asked;
    llm.Defaults(conversation);
    EXPECT_EQ(conversation.enable_thinking, c.expected);
  }
}

TEST_F(EngineLlmTest, CompleteDraftScheduleReservesOnlyItsEnabledDepth) {
  struct Case {
    bool enabled;
    std::uint32_t depth;
    bool complete;
    bool adaptive;
    std::uint32_t target_context;
    std::uint32_t usable;
  };
  for (const auto c :
       {Case{true, 2, true, false, kContext, 1022}, Case{true, 3, true, true, kContext, 1021},
        Case{false, 3, true, true, kContext, 1024}, Case{true, 3, false, true, kContext, 1024},
        Case{true, 2, true, false, 2, 0}}) {
    SCOPED_TRACE(c.enabled);
    SCOPED_TRACE(c.depth);
    SCOPED_TRACE(c.target_context);
    en::PagedNode node(en::NodeSettings{
        .compute_streams = 1, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
    ASSERT_TRUE(node.Open());
    auto build = Build(true);
    rt::Llm llm(
        node, entry_, Settings(c.enabled), roles_, 0,
        [build,
         c](const rt::ModelSettings& settings) -> std::expected<rt::LlmBuildParts, std::string> {
          auto parts = build(settings);
          if (!parts) return parts;
          parts->mode.drafters.resize(1);
          auto& draft = parts->mode.drafters.front();
          draft.max_depth = c.depth;
          draft.draft_before_limit = c.complete;
          draft.adaptive = c.adaptive;
          parts->branch_depth = 3;
          parts->config.slots.stages.front().layout.context = c.target_context;
          return parts;
        });
    const SetupNodeRetirement retirement(node);
    const auto set = llm.Setup();
    if (c.usable == 0) {
      ASSERT_FALSE(set);
      EXPECT_NE(Why(set).find("complete draft schedule does not fit"), std::string::npos);
      EXPECT_FALSE(llm.has_paged());
    } else {
      ASSERT_TRUE(set) << Why(set);
      EXPECT_EQ(llm.usable_context(), c.usable);
    }
  }
}

TEST_F(EngineLlmTest, NativeVerifyTokenRangeRefusesBeforeAcceptance) {
  native_outputs_ = true;
  Start(true, true);
  Open({&BranchAt(0)});
  const auto prompt = Prompt(37, 7);
  std::vector<float> head;
  ASSERT_TRUE(BranchAt(0).Prefill(prompt, head));
  source_->options().native_token_phase = pl::Phase::kVerify;
  rt::GenerateOptions options;
  options.max_tokens = 8;
  options.stop = false;
  for (const auto token : {-1, static_cast<std::int32_t>(kWidth)}) {
    source_->options().native_token = token;
    rt::Generation bad;
    const auto run = BranchAt(0).Generate(head, options, bad);
    ASSERT_FALSE(run);
    EXPECT_NE(run.error().find("outside the target vocabulary"), std::string::npos);
    EXPECT_EQ(bad.tokens.size(), 1U);  // only the already valid prefill choice
    EXPECT_EQ(llm_->runner().slots().positions(0), prompt.size());
    EXPECT_TRUE(llm_->runner().slots().usable(0));
  }
  source_->options().native_token.reset();
  rt::Generation good;
  ASSERT_TRUE(BranchAt(0).Generate(head, options, good));
  EXPECT_EQ(good.tokens, Chain(prompt, 8));
  Close();
}

// Native proposal tokens (followed by next features) and multirow verify
// tokens use the ordinary serving sampler/state path, including a truncated
// final verify and the branch-owned adaptive state preserved by snapshots.
TEST_F(EngineLlmTest, NativeDraftAndVerifyTokensPreserveRowsAndSnapshotContinuation) {
  native_outputs_ = true;
  Start(true, true);
  const auto prompt = Prompt(37, 7);
  const auto tokens = Turn(0, prompt, 18);
  EXPECT_EQ(tokens.out.tokens, Chain(prompt, 18));
  EXPECT_GT(tokens.out.drafted, 0U);
  const auto rows = Turn(1, prompt, 18, true);
  EXPECT_EQ(rows.out.tokens, tokens.out.tokens);
  ASSERT_EQ(rows.out.logits.size(), 18U);
  for (std::size_t i = 0; i < rows.out.tokens.size(); ++i)
    EXPECT_EQ(ArgmaxOf(rows.out.logits[i]), rows.out.tokens[i]);
  Open({&BranchAt(0)});
  rt::SnapshotStore store(*node_, 8 * kExtent);
  auto captured = BranchAt(0).CaptureState(store);
  ASSERT_TRUE(captured) << captured.error();
  const auto original = BranchAt(0).history();
  auto next = original;
  next.push_back(tokens.out.tokens.back());
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(next, 0, head, reused));
  rt::GenerateOptions options;
  options.max_tokens = 8;
  options.stop = false;
  rt::Generation first;
  ASSERT_TRUE(BranchAt(0).Generate(head, options, first));
  ASSERT_TRUE(BranchAt(0).RestoreState(store, *captured));
  EXPECT_EQ(BranchAt(0).history(), original);
  ASSERT_TRUE(BranchAt(0).PreparePrompt(next, 0, head, reused));
  rt::Generation again;
  ASSERT_TRUE(BranchAt(0).Generate(head, options, again));
  EXPECT_EQ(again.tokens, first.tokens);
  EXPECT_EQ(again.drafted, first.drafted);
  EXPECT_EQ(again.accepted, first.accepted);
  Close();
  // Changed prompt inputs still use the captured step programs.
  const auto changed = Turn(0, Prompt(37, 11), 18);
  EXPECT_EQ(changed.out.tokens, Chain(Prompt(37, 11), 18));
  EXPECT_NE(changed.out.tokens, tokens.out.tokens);
}

TEST_F(EngineLlmTest, FreshPromptPredictionUsesFutureSamplingAndReplaysTheCorrectDecodePlan) {
  Start(false, false);
  Open({&BranchAt(0), &BranchAt(1)});
  for (std::uint32_t owner = 0; owner < 2; ++owner) {
    const bool sampled = owner == 1;
    rt::GenerateOptions options;
    options.max_tokens = 3;
    options.stop = false;
    if (sampled)
      options.sampling =
          llmp::execution::SamplingParams{.temperature = 1, .top_k = 1, .top_p = 1, .min_p = 0};
    auto prompt = BranchAt(owner).BeginPrompt(Prompt(kChunk, static_cast<std::int32_t>(owner + 1)));
    ASSERT_TRUE(prompt) << Failed(prompt).value_or("");
    (*prompt)->SetContinuationRows(rt::PromptTargetRows(options.max_tokens, 0, false), sampled);
    while (!(*prompt)->done()) ASSERT_TRUE((*prompt)->Advance());
    auto head = (*prompt)->last();
    ASSERT_TRUE((*prompt)->Finish());
    bool predicted = false;
    for (const auto& built : source_->built()) {
      if (built.measuring || built.shape.phase != pl::Phase::kDecode ||
          built.shape.segments.size() != 1 || built.shape.segments[0].slot != owner)
        continue;
      predicted = true;
      EXPECT_EQ(built.shape.segments[0].greedy, !sampled);
    }
    ASSERT_TRUE(predicted);
    const auto before = source_->built().size();
    rt::Generation out;
    auto generation = BranchAt(owner).BeginGeneration(head, options, out);
    ASSERT_TRUE(generation) << Failed(generation).value_or("");
    const std::array<rt::Llm::GenerationSession*, 1> one{generation->get()};
    ASSERT_TRUE(llm_->RunGenerationWave(one));
    EXPECT_EQ(source_->built().size(), before);
    if (!(*generation)->done()) (*generation)->Cancel();
    ASSERT_TRUE((*generation)->Finish());
  }
  Close();
}

TEST_F(EngineLlmTest, PromptPolicyObservesTheActivePeersBudgetAfterItsCompletedApply) {
  Start(false, false);
  Open({&BranchAt(0), &BranchAt(1)});
  std::vector<float> head;
  ASSERT_TRUE(BranchAt(0).Prefill(Prompt(kChunk, 1), head));
  rt::GenerateOptions options;
  options.max_tokens = 4;
  options.stop = false;
  rt::Generation out;
  auto generation = BranchAt(0).BeginGeneration(head, options, out);
  ASSERT_TRUE(generation) << Failed(generation).value_or("");
  const std::array<rt::Llm::GenerationSession*, 1> one{generation->get()};
  ASSERT_TRUE(llm_->RunGenerationWave(one));
  ASSERT_EQ(out.tokens.size(), 2U);  // Two target rows remain before PrepareStep is called again.
  auto prompt = BranchAt(1).BeginPrompt(Prompt(kChunk, 2));
  ASSERT_TRUE(prompt) << Failed(prompt).value_or("");
  (*prompt)->SetContinuationRows(5, false);
  while (!(*prompt)->done()) ASSERT_TRUE((*prompt)->Advance());
  ASSERT_TRUE((*prompt)->Finish());
  bool joined = false, actual_tail = false;
  for (const auto& built : source_->built()) {
    if (built.measuring || built.shape.phase != pl::Phase::kDecode) continue;
    if (built.shape.segments.size() == 2) {
      joined = true;
      EXPECT_EQ(built.shape.segments[0].past, kChunk + 1);
      EXPECT_EQ(built.shape.segments[1].past, kChunk);
    } else if (built.shape.segments.size() == 1 && built.shape.segments[0].slot == 1 &&
               built.shape.segments[0].past == kChunk + 2) {
      actual_tail = true;
    }
  }
  EXPECT_TRUE(joined);
  EXPECT_TRUE(actual_tail);
  (*generation)->Cancel();
  ASSERT_TRUE((*generation)->Finish());
  Close();
}

TEST_F(EngineLlmTest, OneTokenFreshPromptDoesNotBuildUnusedPostPrefillWork) {
  Start(false, false);
  Open({&BranchAt(0)});
  auto prompt = BranchAt(0).BeginPrompt(Prompt(kChunk, 1));
  ASSERT_TRUE(prompt) << Failed(prompt).value_or("");
  (*prompt)->SetContinuationRows(rt::PromptTargetRows(1, 0, false), false);
  while (!(*prompt)->done()) ASSERT_TRUE((*prompt)->Advance());
  ASSERT_TRUE((*prompt)->Finish());
  for (const auto& built : source_->built()) {
    if (!built.measuring) EXPECT_NE(built.shape.phase, pl::Phase::kDecode);
  }
  Close();
}

TEST_F(EngineLlmTest, CapabilityAdmittedRaggedPromptSessionsUseOneActualSharedStep) {
  Start(false, false);
  Open({&BranchAt(0), &BranchAt(1)});
  EXPECT_TRUE(llm_->CompatiblePrefill(0, 1, 0, 2));
  EXPECT_FALSE(llm_->CompatiblePrefill(0, 1, 0, 2, true, false));
  std::array<std::unique_ptr<rt::Llm::PromptSession>, 2> prompts;
  const std::array<std::uint32_t, 2> lengths{3, 5};
  for (std::size_t i = 0; i < prompts.size(); ++i) {
    auto begun = BranchAt(i).BeginPrompt(Prompt(lengths[i], static_cast<std::int32_t>(i + 1)));
    ASSERT_TRUE(begun);
    prompts[i] = std::move(*begun);
    while (!prompts[i]->done()) {
      auto next = prompts[i]->NextUnit();
      ASSERT_TRUE(next);
      if (next->phase == rt::Llm::PromptSession::Phase::kChunk) break;
      ASSERT_TRUE(prompts[i]->Advance());
    }
  }
  ASSERT_TRUE(prompts[0]->CanJoin(*prompts[1]));
  const std::array<rt::Llm::PromptSession*, 2> both{prompts[0].get(), prompts[1].get()};
  const std::array<rt::PrefillGoOn, 2> go_on{};
  ASSERT_TRUE(llm_->RunPromptWave(both, go_on));
  EXPECT_EQ(llm_->counts().joined_prefill_steps, 1U);
  for (std::size_t i = 0; i < prompts.size(); ++i) {
    EXPECT_TRUE(prompts[i]->done());
    EXPECT_EQ(llm_->runner().slots().positions(static_cast<std::uint32_t>(i)), lengths[i]);
    ASSERT_TRUE(prompts[i]->Finish());
  }
  Close();
}

TEST(EngineLlmPartsTest, UninstalledPartsDestroyConfigBorrowersBeforeTheirSourceOwner) {
  struct Owner {
    explicit Owner(bool* value) : alive(value) { *alive = true; }
    ~Owner() { *alive = false; }
    bool* alive;
  };
  struct Borrower {
    const bool* alive;
    bool* observed;
    ~Borrower() { *observed = *alive; }
  };
  bool owner_lived = false, alive = false;
  {
    llmp::runtime::LlmBuildParts parts;
    auto owner = std::make_shared<Owner>(&alive);
    auto borrowed = std::make_shared<Borrower>(&alive, &owner_lived);
    parts.keep = owner;
    parts.config.retire = [borrowed] {};
  }
  EXPECT_TRUE(owner_lived);
}

TEST_F(EngineLlmTest, CertainSpanTruncatesBeforeStopTokenAndPreservesBranchStateInvariants) {
  Start(false, false);
  Open({&BranchAt(0)});
  const auto prompt = Prompt(20, 3);
  std::vector<float> head;
  ASSERT_TRUE(BranchAt(0).Prefill(prompt, head));

  llmp::tokenizer::TokenizerSpec spec;
  spec.pre_tokenizer = llmp::tokenizer::PreTokenizer::kRawBpe;
  constexpr std::string_view hex = "0123456789ABCDEF";
  for (unsigned b = 0; b < 256; ++b) {
    std::string value = "<0x00>";
    value[3] = hex[b >> 4U];
    value[4] = hex[b & 15U];
    spec.tokens.push_back(std::move(value));
    spec.kinds.push_back(llmp::tokenizer::TokenKind::kByte);
  }
  for (char ch = 'a'; ch <= 'z'; ++ch) {
    spec.tokens.emplace_back(1, ch);
    spec.kinds.push_back(llmp::tokenizer::TokenKind::kNormal);
  }
  spec.tokens.emplace_back("▁");
  spec.kinds.push_back(llmp::tokenizer::TokenKind::kNormal);
  auto tokenizer = llmp::tokenizer::Tokenizer::Create(std::move(spec));
  ASSERT_TRUE(tokenizer) << tokenizer.error().ToString();

  const llmp::base::json::Limits limits{
      .max_bytes = 65536, .max_depth = 32, .max_values = 65536, .max_string_bytes = 65536};
  const std::vector<llmp::chat::ToolDefinition> defs{
      {.name = "lookup", .description = "find", .parameters_json = R"({"type":"object"})"}};
  auto request = llmp::chat::ToolRequest::Create(defs, {}, true, limits);
  ASSERT_TRUE(request) << request.error();
  auto tool_sampling =
      std::make_shared<llmp::chat::ToolSampling>(*tokenizer, llmp::chat::QwenToolCalls(), *request,
                                                 limits, false, std::span<const std::int32_t>{});

  const auto chain = Chain(prompt, 5);
  const std::array<std::int32_t, 1> extra_stops{chain[2]};
  rt::GenerateOptions options;
  options.max_tokens = 10;
  options.stop = true;
  options.extra_stops = extra_stops;
  options.tool_sampling = tool_sampling;
  rt::Generation out;
  auto generation = BranchAt(0).BeginGeneration(head, options, out);
  ASSERT_TRUE(generation) << Failed(generation).value_or("");
  ASSERT_EQ(out.tokens, (std::vector<std::int32_t>{chain[0]}));

  // Queue a multi-token certain span containing a stop token (chain[2]) followed by chain[3].
  tool_sampling->Certain({chain[1], chain[2], chain[3]});
  const std::array<rt::Llm::GenerationSession*, 1> one{generation->get()};
  ASSERT_TRUE(llm_->RunGenerationWave(one));
  EXPECT_TRUE((*generation)->done());
  EXPECT_TRUE(out.stopped);
  EXPECT_EQ(out.tokens, (std::vector<std::int32_t>{chain[0], chain[1], chain[2]}));
  // Unconsumed certain tokens after the stop token remain preserved on tool_sampling.
  ASSERT_EQ(tool_sampling->certain().size(), 1U);
  EXPECT_EQ(tool_sampling->certain()[0], chain[3]);
  ASSERT_TRUE((*generation)->Finish());

  // Branch history and KV slot positions hold prompt + {chain[0], chain[1]}, while chain[2]
  // is the final anchor not yet committed into KV.
  EXPECT_EQ(BranchAt(0).history().size(), prompt.size() + 2);
  EXPECT_EQ(llm_->runner().slots().positions(0), prompt.size() + 2);
  Close();

  const auto continued = Continue(0, out, {});
  const Turned next = Turn(0, continued, 4);
  EXPECT_EQ(next.reused, prompt.size() + 2);
  EXPECT_EQ(next.out.tokens, Chain(continued, 4));
}

TEST_F(EngineLlmTest, SampledSpeculativeVerificationTracksAcceptanceProfile) {
  Start(/*drafters=*/true, /*speculate=*/true);
  llm_->set_min_draft_confidence(0.25f);
  EXPECT_FLOAT_EQ(llm_->min_draft_confidence(), 0.25f);

  const auto prompt = std::vector<std::int32_t>{4, 5, 6, 7, 8, 9, 4, 5, 6, 7};
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt, 0, head, reused));

  // Run speculative generation with non-greedy sampling (temperature > 0, top_k > 1)
  // exercising SampleDraft, VerifySampledDraft, and AcceptanceProfile observation.
  rt::GenerateOptions options;
  options.max_tokens = 8;
  options.stop = false;
  options.seed = 42;
  options.sampling = llmp::execution::SamplingParams{
      .temperature = 0.8f, .top_k = 4, .top_p = 0.95f, .min_p = 0.0f};
  rt::Generation out;
  ASSERT_TRUE(BranchAt(0).Generate(head, options, out));
  EXPECT_EQ(out.tokens.size(), 8U);
  EXPECT_GT(llm_->acceptance_profile(0).Steps(llmp::execution::ProposalSource::kLearnedDrafter),
            0U);
  Close();
}

// A model with no drafter speculates from history copies (history_depth). The
// prompt holds none of the cycle the fake's head walks (10 to 13 by position),
// so a proposer that matched only the prompt, as Branch::history() holds it,
// would never propose; the engine's DecodeWork::history holds the generated
// tokens, and the greedy output must equal the plain chain.
TEST_F(EngineLlmTest, DrafterlessHistoryCopyProposesFromGeneratedTokens) {
  StartHistoryOnly();
  const auto prompt = std::vector<std::int32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt, 0, head, reused));
  rt::GenerateOptions options;
  options.max_tokens = 24;
  options.stop = false;
  rt::Generation out;
  ASSERT_TRUE(BranchAt(0).Generate(head, options, out));
  Close();
  EXPECT_EQ(out.tokens, CycleAfter(prompt.size(), 24));
  EXPECT_GT(llm_->counts().speculative_units, 0U);
  EXPECT_GT(llm_->counts().drafted, 0U);
  EXPECT_GT(llm_->counts().accepted, 0U);
}

// SampSpec: a sampled owner speculates on history copies, its verify drawn
// by the device sampler a record a row, each row keyed at the position it
// generates as plain decode keys that position (the seed, stream 0). A copy
// (a point mass) is kept exactly when the target's draw there is that token,
// so the output is the plain sampled chain's for the same draws: here the
// draws follow the head's cycle except every seventh position, where the
// copied proposals must be refused and replaced by the draw.
TEST_F(EngineLlmTest, SampledHistoryCopiesVerifyOnTheDeviceByPlainDecodesKeys) {
  native_outputs_ = true;
  device_sampling_ = true;
  const auto draw = [](std::int32_t position) {
    return position % 7 == 0 ? 5 : 10 + ((position + 1) % 4);
  };
  struct Seen {
    pl::Phase phase{};
    std::int32_t position = 0;
    std::vector<std::int32_t> words;
  };
  auto seen = std::make_shared<std::vector<Seen>>();
  sample_ = [seen, draw](pl::Phase phase, std::int32_t, std::int32_t position,
                         std::span<const std::int32_t> words, std::int32_t) {
    seen->push_back({phase, position, {words.begin(), words.end()}});
    return llmp::execution::SampleRecord{.token = draw(position)};
  };
  StartHistoryOnly();
  const auto prompt = std::vector<std::int32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  const llmp::execution::SamplingParams params{.temperature = 0.8F, .top_k = 40, .top_p = 0.95F};
  const auto generate = [&] {
    Open({&BranchAt(0)});
    std::vector<float> head;
    std::uint32_t reused = 0;
    EXPECT_TRUE(BranchAt(0).PreparePrompt(prompt, 0, head, reused));
    rt::GenerateOptions options;
    options.max_tokens = 32;
    options.stop = false;
    options.sampling = params;
    options.seed = 0x5eedULL;
    rt::Generation out;
    EXPECT_TRUE(BranchAt(0).Generate(head, options, out));
    Close();
    EXPECT_TRUE(BranchAt(0).Clear());
    return out.tokens;
  };
  const auto speculative = generate();
  // The first token is the prompt row's (host); each later one the draw at
  // the row before it.
  ASSERT_EQ(speculative.size(), 32U);
  for (std::size_t i = 1; i < speculative.size(); ++i)
    EXPECT_EQ(speculative[i], draw(static_cast<std::int32_t>(prompt.size() + i - 1))) << i;
  EXPECT_GT(llm_->counts().speculative_units, 0U);
  EXPECT_GT(llm_->counts().accepted, 0U);
  EXPECT_LT(llm_->counts().accepted, llm_->counts().drafted);  // refused copies
  bool verified = false;
  for (const Seen& s : *seen) {
    verified = verified || s.phase == pl::Phase::kVerify;
    const auto want = llmp::execution::PackSampleRow(
        params,
        {.seed = 0x5eedULL, .stream = 0, .position = static_cast<std::uint64_t>(s.position) + 1});
    EXPECT_EQ(s.words, std::vector<std::int32_t>(want.begin(), want.end())) << s.position;
  }
  EXPECT_TRUE(verified);
  // Plain sampled decode (SampledSpeculation::kPlain) draws the same chain.
  const auto units = llm_->counts().speculative_units;
  llm_->set_sampled_speculation(rt::Llm::SampledSpeculation::kPlain);
  EXPECT_EQ(generate(), speculative);
  EXPECT_EQ(llm_->counts().speculative_units, units);
  // A host verdict reads back every row: a sampled owner then decodes plain
  // on a drafterless model.
  llm_->set_sampled_speculation(rt::Llm::SampledSpeculation::kHost);
  EXPECT_EQ(generate(), speculative);
  EXPECT_EQ(llm_->counts().speculative_units, units);
}

// SampSpec with a drafter: a sampled owner's drafts are the drafter's device
// argmax (point masses) and its verify the device sampler's draws, so the
// output equals plain sampled decode's under the same draws.
TEST_F(EngineLlmTest, SampledDrafterVerifyOnTheDeviceEqualsThePlainChain) {
  native_outputs_ = true;
  device_sampling_ = true;
  device_greedy_ = true;
  const auto draw = [](std::int32_t position) { return 3 + ((position * 5) % 11); };
  auto verified = std::make_shared<std::size_t>(0);
  sample_ = [draw, verified](pl::Phase phase, std::int32_t, std::int32_t position,
                             std::span<const std::int32_t>, std::int32_t) {
    if (phase == pl::Phase::kVerify) ++*verified;
    return llmp::execution::SampleRecord{.token = draw(position)};
  };
  Start(true, true);
  // kAuto verifies a drafter model on main's path (host q at a wave of one), never on the device.
  EXPECT_EQ(llm_->sampled_speculation(), rt::Llm::SampledSpeculation::kAuto);
  llm_->set_sampled_speculation(rt::Llm::SampledSpeculation::kDevice);
  const auto prompt = Prompt(17, 5);
  const auto generate = [&] {
    Open({&BranchAt(0)});
    std::vector<float> head;
    std::uint32_t reused = 0;
    EXPECT_TRUE(BranchAt(0).PreparePrompt(prompt, 0, head, reused));
    rt::GenerateOptions options;
    options.max_tokens = 24;
    options.stop = false;
    options.sampling = llmp::execution::SamplingParams{.temperature = 1.0F};
    options.seed = 7;
    rt::Generation out;
    EXPECT_TRUE(BranchAt(0).Generate(head, options, out));
    Close();
    EXPECT_TRUE(BranchAt(0).Clear());
    return out.tokens;
  };
  const auto speculative = generate();
  ASSERT_EQ(speculative.size(), 24U);
  EXPECT_GT(*verified, 0U);
  EXPECT_GT(llm_->counts().speculative_units, 0U);
  const auto units = llm_->counts().speculative_units;
  llm_->set_sampled_speculation(rt::Llm::SampledSpeculation::kPlain);
  EXPECT_EQ(generate(), speculative);
  EXPECT_EQ(llm_->counts().speculative_units, units);
  const auto rows = *verified;
  llm_->set_sampled_speculation(rt::Llm::SampledSpeculation::kAuto);
  generate();
  EXPECT_GT(llm_->counts().speculative_units, units);
  EXPECT_EQ(*verified, rows);
}

// The history index (HDraft-b) follows the conversation: built and charged to
// the token pool while it generates, kept (and extended, not rebuilt) into a
// continuing turn, and dropped with its charge at every conversation
// boundary (Clear, Conversation::kNew) and wherever the history is released.
TEST_F(EngineLlmTest, DrafterlessHistoryIndexFollowsTheConversation) {
  StartHistoryOnly();
  const auto prompt = std::vector<std::int32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  auto generate = [&](std::span<const std::int32_t> tokens) {
    Open({&BranchAt(0)});
    std::vector<float> head;
    std::uint32_t reused = 0;
    ASSERT_TRUE(BranchAt(0).PreparePrompt(tokens, 0, head, reused));
    rt::GenerateOptions options;
    options.max_tokens = 24;
    options.stop = false;
    rt::Generation out;
    ASSERT_TRUE(BranchAt(0).Generate(head, options, out));
    Close();
    EXPECT_EQ(out.tokens, CycleAfter(tokens.size(), 24));
  };
  generate(prompt);
  const auto& index = rt::LlmTestAccess::HistoryIndex(BranchAt(0));
  EXPECT_GT(index.size(), prompt.size());
  EXPECT_EQ(index.rebuilds(), 1U);  // built once, then extended as rows commit
  EXPECT_GE(rt::LlmTestAccess::HistoryIndexCharge(BranchAt(0)), index.bytes());
  EXPECT_GT(llm_->token_history_bytes(), BranchAt(0).history().size() * sizeof(std::int32_t));

  // A continuing turn: the prompt extends the history, so the index extends.
  std::vector<std::int32_t> turn(BranchAt(0).history().begin(), BranchAt(0).history().end());
  turn.insert(turn.end(), {1, 2, 3});
  generate(turn);
  EXPECT_EQ(index.rebuilds(), 1U);

  // A new conversation drops it and its charge.
  ASSERT_TRUE(BranchAt(0).Clear());
  EXPECT_EQ(index.size(), 0U);
  EXPECT_EQ(index.bytes(), 0U);
  EXPECT_EQ(rt::LlmTestAccess::HistoryIndexCharge(BranchAt(0)), 0U);

  generate(prompt);
  EXPECT_GT(index.size(), 0U);
  ASSERT_TRUE(BranchAt(0).ReleaseIdleState());
  EXPECT_EQ(index.size(), 0U);
  EXPECT_EQ(rt::LlmTestAccess::HistoryIndexCharge(BranchAt(0)), 0U);
}

// After the fake's first anchor (10), the suffix 7,8,9,10 has one earlier
// match, followed by 1,6,5 instead of the head's next token (11). No longer
// match exists, so consensus still proposes and rejection/rollback must run.
TEST_F(EngineLlmTest, DrafterlessHistoryCopyRejectionRollsBackToThePlainChain) {
  StartHistoryOnly();
  const std::vector<std::int32_t> prompt{7, 8, 9, 10, 1, 6, 5, 4, 0, 7, 8, 9};
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt, 0, head, reused));
  rt::GenerateOptions options;
  options.max_tokens = 24;
  options.stop = false;
  rt::Generation out;
  ASSERT_TRUE(BranchAt(0).Generate(head, options, out));
  Close();
  EXPECT_EQ(out.tokens, CycleAfter(prompt.size(), 24));
  EXPECT_GT(llm_->counts().drafted, 0U);
  EXPECT_LT(llm_->counts().accepted, llm_->counts().drafted);
  // The state holds exactly the plain chain's rows: a following turn reuses them.
  EXPECT_EQ(BranchAt(0).history().size(), prompt.size() + 23);
}

// Two requests in one wave, one with a history match from its first step
// and one without: the wave is one verify wave (the second verifies its anchor
// alone) and both outputs are their plain chains.
TEST_F(EngineLlmTest, DrafterlessWaveOfProposingAndNonProposingUnitsRunsOneVerifyWave) {
  StartHistoryOnly();
  std::vector<std::int32_t> matching;
  for (std::int32_t q = 0; q < 12; ++q) matching.push_back(10 + (q + 1) % 4);
  const std::vector<std::int32_t> unique{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  Open({&BranchAt(0), &BranchAt(1)});
  const std::array<const std::vector<std::int32_t>*, 2> prompts{&matching, &unique};
  std::array<rt::Generation, 2> outputs;
  std::array<rt::GenerateOptions, 2> options;  // outlive the sessions
  std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> sessions;
  for (std::size_t i = 0; i < 2; ++i) {
    // Isolate each branch's principal scope so live cross-history publishing
    // during BeginGeneration does not add cross-branch drafts compared to the
    // isolated solo runs above.
    const std::string scope = std::format("filled-verify-branch-{}", i);
    BranchAt(i).set_principal_scope(scope);
    std::vector<float> head;
    std::uint32_t reused = 0;
    ASSERT_TRUE(BranchAt(i).PreparePrompt(*prompts[i], 0, head, reused));
    options[i].max_tokens = 24;
    options[i].stop = false;
    options[i].principal_scope = scope;
    auto opened = BranchAt(i).BeginGeneration(head, options[i], outputs[i]);
    ASSERT_TRUE(opened);
    sessions[i].reset(opened->release());
  }
  for (unsigned guard = 0; guard < 64; ++guard) {
    std::vector<rt::Llm::GenerationSession*> active;
    for (auto& session : sessions)
      if (!session->done()) active.push_back(session.get());
    if (active.empty()) break;
    ASSERT_TRUE(llm_->RunGenerationWave(active));
  }
  ASSERT_TRUE(sessions[0]->done());
  ASSERT_TRUE(sessions[1]->done());
  for (std::size_t i = 0; i < 2; ++i) {
    ASSERT_TRUE(sessions[i]->Finish());
    EXPECT_EQ(outputs[i].tokens, CycleAfter(prompts[i]->size(), 24));
  }
  // A verify wave of both slots ran (the anchor-only unit beside a proposing one).
  EXPECT_TRUE(std::ranges::any_of(source_->built(), [](const auto& built) {
    return !built.measuring && built.shape.phase == pl::Phase::kVerify &&
           built.shape.segments.size() == 2;
  }));
  Close();
}

// A filled verify (DecodeWork::fill_verify, HDraft-b): in a wave of two greedy
// drafterless units, a unit's verify is padded by repeating its last row (to
// the verify rows within 8,192 past positions, as here), so the wave takes few
// shapes however long the proposals are. The greedy verdict
// judges filler rows like drafts, so the outputs are the plain chains; and
// filler is never counted as a draft, so the wave drafts and accepts exactly
// what each request does alone (a wave of one is never filled).
TEST_F(EngineLlmTest, DrafterlessFilledVerifyKeepsTheGreedyChainAndCountsOnlyDrafts) {
  native_outputs_ = true;  // a device-chosen verdict: only such a unit is filled
  StartHistoryOnly();
  std::vector<std::int32_t> matching;
  for (std::int32_t q = 0; q < 12; ++q) matching.push_back(10 + (q + 1) % 4);
  // After its first token (10, at position 20) the suffix 7 8 9 10 has two
  // earlier occurrences, continuing 1 6 5 and 1 6 4: it proposes 1 6, three
  // rows, filled to four (the head then refuses the 1).
  const std::vector<std::int32_t> partial{7, 8,  9, 10, 1, 6, 5, 2, 7, 8,
                                          9, 10, 1, 6,  4, 3, 0, 7, 8, 9};
  const std::array<const std::vector<std::int32_t>*, 2> prompts{&matching, &partial};

  std::uint64_t solo_drafted = 0;
  std::uint64_t solo_accepted = 0;
  for (const auto* prompt : prompts) {
    rt::Llm::SharedCrossHistoryPool().ClearAll();
    ASSERT_TRUE(BranchAt(0).Clear());
    const auto before = llm_->counts();
    Open({&BranchAt(0)});
    std::vector<float> head;
    std::uint32_t reused = 0;
    ASSERT_TRUE(BranchAt(0).PreparePrompt(*prompt, 0, head, reused));
    rt::GenerateOptions options;
    options.max_tokens = 24;
    options.stop = false;
    rt::Generation out;
    ASSERT_TRUE(BranchAt(0).Generate(head, options, out));
    Close();
    EXPECT_EQ(out.tokens, CycleAfter(prompt->size(), 24));
    solo_drafted += llm_->counts().drafted - before.drafted;
    solo_accepted += llm_->counts().accepted - before.accepted;
  }
  ASSERT_GT(solo_drafted, 0U);
  rt::Llm::SharedCrossHistoryPool().ClearAll();
  ASSERT_TRUE(BranchAt(0).Clear());

  const auto before = llm_->counts();
  const std::size_t built_before = source_->built().size();
  Open({&BranchAt(0), &BranchAt(1)});
  std::array<rt::Generation, 2> outputs;
  std::array<rt::GenerateOptions, 2> options;  // outlive the sessions
  std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> sessions;
  for (std::size_t i = 0; i < 2; ++i) {
    // Isolate each branch's principal scope so live cross-history publishing
    // during BeginGeneration does not add cross-branch drafts compared to the
    // isolated solo runs above.
    const std::string scope = std::format("filled-verify-branch-{}", i);
    BranchAt(i).set_principal_scope(scope);
    std::vector<float> head;
    std::uint32_t reused = 0;
    ASSERT_TRUE(BranchAt(i).PreparePrompt(*prompts[i], 0, head, reused));
    options[i].max_tokens = 24;
    options[i].stop = false;
    options[i].principal_scope = scope;
    auto opened = BranchAt(i).BeginGeneration(head, options[i], outputs[i]);
    ASSERT_TRUE(opened);
    sessions[i].reset(opened->release());
  }
  for (unsigned guard = 0; guard < 64; ++guard) {
    std::vector<rt::Llm::GenerationSession*> active;
    for (auto& session : sessions)
      if (!session->done()) active.push_back(session.get());
    if (active.empty()) break;
    ASSERT_TRUE(llm_->RunGenerationWave(active));
  }
  for (std::size_t i = 0; i < 2; ++i) {
    ASSERT_TRUE(sessions[i]->done());
    ASSERT_TRUE(sessions[i]->Finish());
    EXPECT_EQ(outputs[i].tokens, CycleAfter(prompts[i]->size(), 24));
  }
  Close();
  // The first wave: the second request's two drafts (three rows) were filled
  // to four (unfilled, its segment has three rows).
  const auto built = std::span(source_->built()).subspan(built_before);
  const auto wave = [](const auto& b) {
    return !b.measuring && b.shape.phase == pl::Phase::kVerify && b.shape.segments.size() == 2;
  };
  EXPECT_FALSE(std::ranges::any_of(
      built, [&](const auto& b) { return wave(b) && b.shape.segments[1].rows == 3; }));
  EXPECT_TRUE(std::ranges::any_of(
      built, [&](const auto& b) { return wave(b) && b.shape.segments[1].rows == 4; }));
  // Filler rows are never counted as drafts; at C >= 2, drafterless history
  // also skips 1-2 draft tail waves (min_avail = 3), so C = 2 drafts/accepts
  // no more than the isolated solo runs and matches per-request totals.
  const auto drafted = llm_->counts().drafted - before.drafted;
  const auto accepted = llm_->counts().accepted - before.accepted;
  EXPECT_GT(drafted, 0U);
  EXPECT_EQ(drafted, outputs[0].drafted + outputs[1].drafted);
  EXPECT_EQ(accepted, outputs[0].accepted + outputs[1].accepted);
  EXPECT_LE(drafted, solo_drafted);
  EXPECT_LE(accepted, solo_accepted);
  EXPECT_LE(accepted, drafted);
}

// Exact verify (D-092, mode.row_invariant) with a filled verify: the real rows
// stop before a read class (256 cells) and the filler must not cross it either,
// or the cells the real rows read would change. The second request sits where
// its three real rows end on the class boundary and the full fill (four rows)
// would pass it, so its segment keeps three rows.
TEST_F(EngineLlmTest, ExactVerifyFillStopsAtTheReadClassTheRealRowsStopBefore) {
  native_outputs_ = true;
  row_invariant_mode_ = true;
  StartHistoryOnly();
  std::vector<std::int32_t> matching;
  for (std::int32_t q = 0; q < 12; ++q) matching.push_back(10 + q % 4);
  std::vector<std::int32_t> partial;
  for (std::int32_t q = 0; q < kPadding; ++q) partial.push_back(20 + q % 11);
  for (const std::int32_t t : {7, 8, 9, 10, 1, 6, 5, 2, 7, 8, 9, 10, 1, 6, 4, 3, 0, 7, 8, 9})
    partial.push_back(t);
  const std::array<const std::vector<std::int32_t>*, 2> prompts{&matching, &partial};
  Open({&BranchAt(0), &BranchAt(1)});
  std::array<rt::Generation, 2> outputs;
  std::array<rt::GenerateOptions, 2> options;  // outlive the sessions
  std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> sessions;
  const std::size_t built_before = source_->built().size();
  for (std::size_t i = 0; i < 2; ++i) {
    // Isolate each branch's principal scope so live cross-history publishing
    // during BeginGeneration does not add cross-branch drafts compared to the
    // isolated solo runs above.
    const std::string scope = std::format("filled-verify-branch-{}", i);
    BranchAt(i).set_principal_scope(scope);
    std::vector<float> head;
    std::uint32_t reused = 0;
    ASSERT_TRUE(BranchAt(i).PreparePrompt(*prompts[i], 0, head, reused));
    options[i].max_tokens = 24;
    options[i].stop = false;
    options[i].principal_scope = scope;
    auto opened = BranchAt(i).BeginGeneration(head, options[i], outputs[i]);
    ASSERT_TRUE(opened);
    sessions[i].reset(opened->release());
  }
  for (unsigned guard = 0; guard < 64; ++guard) {
    std::vector<rt::Llm::GenerationSession*> active;
    for (auto& session : sessions)
      if (!session->done()) active.push_back(session.get());
    if (active.empty()) break;
    ASSERT_TRUE(llm_->RunGenerationWave(active));
  }
  for (std::size_t i = 0; i < 2; ++i) {
    ASSERT_TRUE(sessions[i]->done());
    ASSERT_TRUE(sessions[i]->Finish());
    EXPECT_EQ(outputs[i].tokens, CycleAfter(prompts[i]->size(), 24));
  }
  Close();
  const auto built = std::span(source_->built()).subspan(built_before);
  // Multi-owner exact verify batches peers into one row-invariant verify step.
  const auto wave = [](const auto& b) {
    return !b.measuring && b.shape.phase == pl::Phase::kVerify;
  };
  const auto has_segment = [&](std::uint32_t rows, std::uint32_t past) {
    return std::ranges::any_of(built, [&](const auto& b) {
      return wave(b) && std::ranges::any_of(b.shape.segments, [&](const auto& seg) {
               return seg.rows == rows && seg.past == past;
             });
    });
  };
  // The partial request's first verify has three real rows; none is filled to
  // four across the class boundary.
  EXPECT_TRUE(has_segment(3, kPadding + 23));
  EXPECT_FALSE(has_segment(4, kPadding + 23));
}

// Kept filler (fill_verify): a head that repeats one token keeps a filled
// verify's filler row, since it repeats the token the target chooses next.
// The reply is still the plain greedy chain, and the kept filler is reply,
// never an accepted draft, per request and in the model's counts.
TEST_F(EngineLlmTest, DrafterlessKeptFillerIsReplyNotAcceptedDrafts) {
  native_outputs_ = true;
  StartHistoryOnly();
  source_->options().transform_logits = [](pl::Phase, std::int32_t, std::int32_t,
                                           std::span<float> row) {
    std::ranges::fill(row, -100.0F);
    row[10] = 20.0F;
  };
  source_->options().transform_native_token = [](pl::Phase, std::int32_t, std::int32_t,
                                                 std::int32_t) { return 10; };
  // The first proposes three drafts (10, 10, 10) from its first step; the
  // second, after its first token (10), finds 5 6 7 10 continuing 10 10 1 and
  // 10 10 2: it proposes 10 10 (three rows), filled to four with a 10 the head
  // keeps.
  const std::vector<std::int32_t> repeating{1, 2, 3, 10, 10, 10, 10, 1, 2, 3};
  const std::vector<std::int32_t> partial{5, 6,  7,  10, 10, 10, 1, 5, 6,
                                          7, 10, 10, 10, 2,  0,  5, 6, 7};
  const std::array<const std::vector<std::int32_t>*, 2> prompts{&repeating, &partial};
  const auto before = llm_->counts();
  Open({&BranchAt(0), &BranchAt(1)});
  std::array<rt::Generation, 2> outputs;
  std::array<rt::GenerateOptions, 2> options;  // outlive the sessions
  std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> sessions;
  for (std::size_t i = 0; i < 2; ++i) {
    // Isolate each branch's principal scope so live cross-history publishing
    // during BeginGeneration does not add cross-branch drafts compared to the
    // isolated solo runs above.
    const std::string scope = std::format("filled-verify-branch-{}", i);
    BranchAt(i).set_principal_scope(scope);
    std::vector<float> head;
    std::uint32_t reused = 0;
    ASSERT_TRUE(BranchAt(i).PreparePrompt(*prompts[i], 0, head, reused));
    options[i].max_tokens = 24;
    options[i].stop = false;
    options[i].principal_scope = scope;
    auto opened = BranchAt(i).BeginGeneration(head, options[i], outputs[i]);
    ASSERT_TRUE(opened);
    sessions[i].reset(opened->release());
  }
  std::uint32_t partial_waves = 0;
  for (unsigned guard = 0; guard < 64; ++guard) {
    std::vector<rt::Llm::GenerationSession*> active;
    for (auto& session : sessions)
      if (!session->done()) active.push_back(session.get());
    if (active.empty()) break;
    partial_waves += sessions[1]->done() ? 0 : 1;
    ASSERT_TRUE(llm_->RunGenerationWave(active));
  }
  for (std::size_t i = 0; i < 2; ++i) {
    ASSERT_TRUE(sessions[i]->done());
    ASSERT_TRUE(sessions[i]->Finish());
    EXPECT_EQ(outputs[i].tokens, std::vector<std::int32_t>(24, 10));
    EXPECT_LE(outputs[i].accepted, outputs[i].drafted);
  }
  Close();
  // Its first token comes from its prompt's head, then each wave yields one
  // token plus its accepted drafts: fewer waves than that mean kept filler.
  ASSERT_LT(outputs[1].accepted, 23U);
  EXPECT_LT(partial_waves, 23U - outputs[1].accepted)
      << partial_waves << " waves, " << outputs[1].accepted << " accepted of "
      << outputs[1].drafted;
  const auto drafted = llm_->counts().drafted - before.drafted;
  const auto accepted = llm_->counts().accepted - before.accepted;
  EXPECT_EQ(drafted, outputs[0].drafted + outputs[1].drafted);
  EXPECT_EQ(accepted, outputs[0].accepted + outputs[1].accepted);
  EXPECT_LE(accepted, drafted);
}

// SampSpec + fill_verify guard: a device-sampled branch in a drafterless C=2
// wave gets filled to the uniform 4-row verify shape, but trailing filler
// drafts are sliced away before DeviceVerdict so they are NEVER accepted on
// the sampled branch (even when the sampler repeatedly draws the filler token).
TEST_F(EngineLlmTest, DrafterlessSampledFillVerifyNeverAcceptsTrailingFiller) {
  native_outputs_ = true;
  device_sampling_ = true;
  std::uint32_t sampled_verify_4row_waves = 0;
  sample_ = [&sampled_verify_4row_waves](pl::Phase phase, std::int32_t, std::int32_t,
                                         std::span<const std::int32_t>, std::int32_t) {
    if (phase == pl::Phase::kVerify) ++sampled_verify_4row_waves;
    return llmp::execution::SampleRecord{.token = 10};
  };
  StartHistoryOnly();
  source_->options().transform_logits = [](pl::Phase, std::int32_t, std::int32_t,
                                           std::span<float> row) {
    std::ranges::fill(row, -100.0F);
    row[10] = 20.0F;
  };
  source_->options().transform_native_token = [](pl::Phase, std::int32_t, std::int32_t,
                                                 std::int32_t) { return 10; };
  // Branch 0 proposes 3 drafts (4 rows); branch 1 is a sampled branch whose
  // prompt has no repeating 4-gram at all, so it proposes 0 drafts on its
  // first step and is filled to 4 rows with filler token 10.
  const std::vector<std::int32_t> repeating{1, 2, 3, 10, 10, 10, 10, 1, 2, 3};
  const std::vector<std::int32_t> unique{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  const std::array<const std::vector<std::int32_t>*, 2> prompts{&repeating, &unique};
  Open({&BranchAt(0), &BranchAt(1)});
  std::array<rt::Generation, 2> outputs;
  std::array<rt::GenerateOptions, 2> options;
  std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> sessions;
  for (std::size_t i = 0; i < 2; ++i) {
    const std::string scope = std::format("sampled-fill-verify-{}", i);
    BranchAt(i).set_principal_scope(scope);
    std::vector<float> head;
    std::uint32_t reused = 0;
    ASSERT_TRUE(BranchAt(i).PreparePrompt(*prompts[i], 0, head, reused));
    options[i].max_tokens = 12;
    options[i].stop = false;
    options[i].principal_scope = scope;
    if (i == 1) {
      options[i].sampling = llmp::execution::SamplingParams{.temperature = 0.8F, .top_k = 40};
      options[i].seed = 0x1234ULL;
    }
    auto opened = BranchAt(i).BeginGeneration(head, options[i], outputs[i]);
    ASSERT_TRUE(opened);
    sessions[i].reset(opened->release());
  }
  // Run the first wave: branch 0 proposes 3 drafts (4 rows); branch 1 proposes
  // 0 drafts (anchor-only, filled to 4 rows with filler 10). On branch 1, the
  // SampSpec guard must slice to real_rows == 1 so it emits ONLY 1 token (not 4!).
  {
    std::vector<rt::Llm::GenerationSession*> active{sessions[0].get(), sessions[1].get()};
    ASSERT_TRUE(llm_->RunGenerationWave(active));
    // Prompt head gave 1 token + first wave must give EXACTLY 1 token on
    // sampled branch 1 (0 real drafts, filler never accepted!).
    EXPECT_EQ(outputs[1].tokens.size(), 2U);
    EXPECT_EQ(outputs[1].accepted, 0U);
    // And verify DID pad branch 1 to 4 rows (4 sample records drawn on kVerify).
    EXPECT_EQ(sampled_verify_4row_waves, 4U);
  }
  for (unsigned guard = 0; guard < 64; ++guard) {
    std::vector<rt::Llm::GenerationSession*> active;
    for (auto& session : sessions)
      if (!session->done()) active.push_back(session.get());
    if (active.empty()) break;
    ASSERT_TRUE(llm_->RunGenerationWave(active));
  }
  for (std::size_t i = 0; i < 2; ++i) {
    ASSERT_TRUE(sessions[i]->done());
    ASSERT_TRUE(sessions[i]->Finish());
    EXPECT_EQ(outputs[i].tokens, std::vector<std::int32_t>(12, 10));
    EXPECT_LE(outputs[i].accepted, outputs[i].drafted);
  }
  Close();
}

// A sampled unit (top_k 1, so its chain is the head's) beside a proposing greedy unit:
// the sampled one is promoted into the verify wave and Choose runs through the verify
// judge. Both outputs are their plain chains.
TEST_F(EngineLlmTest, DrafterlessSampledUnitBesideAProposingGreedyUnitKeepsItsChain) {
  StartHistoryOnly();
  std::vector<std::int32_t> matching;
  for (std::int32_t q = 0; q < 12; ++q) matching.push_back(10 + (q + 1) % 4);
  const std::vector<std::int32_t> unique{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  Open({&BranchAt(0), &BranchAt(1)});
  const std::array<const std::vector<std::int32_t>*, 2> prompts{&matching, &unique};
  std::array<rt::Generation, 2> outputs;
  std::array<rt::GenerateOptions, 2> options;
  std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> sessions;
  for (std::size_t i = 0; i < 2; ++i) {
    std::vector<float> head;
    std::uint32_t reused = 0;
    ASSERT_TRUE(BranchAt(i).PreparePrompt(*prompts[i], 0, head, reused));
    options[i].max_tokens = 24;
    options[i].stop = false;
    if (i == 1)
      options[i].sampling =
          llmp::execution::SamplingParams{.temperature = 1, .top_k = 1, .top_p = 1, .min_p = 0};
    auto opened = BranchAt(i).BeginGeneration(head, options[i], outputs[i]);
    ASSERT_TRUE(opened);
    sessions[i].reset(opened->release());
  }
  for (unsigned guard = 0; guard < 64; ++guard) {
    std::vector<rt::Llm::GenerationSession*> active;
    for (auto& session : sessions)
      if (!session->done()) active.push_back(session.get());
    if (active.empty()) break;
    ASSERT_TRUE(llm_->RunGenerationWave(active));
  }
  ASSERT_TRUE(sessions[0]->done());
  ASSERT_TRUE(sessions[1]->done());
  for (std::size_t i = 0; i < 2; ++i) {
    ASSERT_TRUE(sessions[i]->Finish());
    EXPECT_EQ(outputs[i].tokens, CycleAfter(prompts[i]->size(), 24));
  }
  EXPECT_TRUE(std::ranges::any_of(source_->built(), [](const auto& built) {
    return !built.measuring && built.shape.phase == pl::Phase::kVerify &&
           built.shape.segments.size() == 2;
  }));
  Close();
}

// A forced (certain-span) unit beside ordinary units that do not match must not push
// them off graph-captured plain decode: nobody proposes, so no verify wave runs.
TEST_F(EngineLlmTest, DrafterlessForcedUnitDoesNotPromoteItsNonMatchingPeers) {
  StartHistoryOnly();
  const std::vector<std::int32_t> first{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  const std::vector<std::int32_t> second{2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  Open({&BranchAt(0), &BranchAt(1)});

  llmp::tokenizer::TokenizerSpec spec;
  spec.pre_tokenizer = llmp::tokenizer::PreTokenizer::kRawBpe;
  constexpr std::string_view hex = "0123456789ABCDEF";
  for (unsigned b = 0; b < 256; ++b) {
    std::string value = "<0x00>";
    value[3] = hex[b >> 4U];
    value[4] = hex[b & 15U];
    spec.tokens.push_back(std::move(value));
    spec.kinds.push_back(llmp::tokenizer::TokenKind::kByte);
  }
  for (char ch = 'a'; ch <= 'z'; ++ch) {
    spec.tokens.emplace_back(1, ch);
    spec.kinds.push_back(llmp::tokenizer::TokenKind::kNormal);
  }
  spec.tokens.emplace_back("▁");
  spec.kinds.push_back(llmp::tokenizer::TokenKind::kNormal);
  auto tokenizer = llmp::tokenizer::Tokenizer::Create(std::move(spec));
  ASSERT_TRUE(tokenizer) << tokenizer.error().ToString();
  const llmp::base::json::Limits limits{
      .max_bytes = 65536, .max_depth = 32, .max_values = 65536, .max_string_bytes = 65536};
  const std::vector<llmp::chat::ToolDefinition> defs{
      {.name = "lookup", .description = "find", .parameters_json = R"({"type":"object"})"}};
  auto request = llmp::chat::ToolRequest::Create(defs, {}, true, limits);
  ASSERT_TRUE(request) << request.error();
  auto tool_sampling =
      std::make_shared<llmp::chat::ToolSampling>(*tokenizer, llmp::chat::QwenToolCalls(), *request,
                                                 limits, false, std::span<const std::int32_t>{});

  std::array<rt::Generation, 2> outputs;
  std::array<rt::GenerateOptions, 2> options;
  std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> sessions;
  const std::array<const std::vector<std::int32_t>*, 2> prompts{&first, &second};
  for (std::size_t i = 0; i < 2; ++i) {
    std::vector<float> head;
    std::uint32_t reused = 0;
    ASSERT_TRUE(BranchAt(i).PreparePrompt(*prompts[i], 0, head, reused));
    options[i].max_tokens = 3;
    options[i].stop = false;
    if (i == 0) options[i].tool_sampling = tool_sampling;
    auto opened = BranchAt(i).BeginGeneration(head, options[i], outputs[i]);
    ASSERT_TRUE(opened) << Failed(opened).value_or("");
    sessions[i].reset(opened->release());
  }
  const auto cycle = CycleAfter(first.size(), 3);
  tool_sampling->Certain({cycle[1]});
  const std::array<rt::Llm::GenerationSession*, 2> both{sessions[0].get(), sessions[1].get()};
  ASSERT_TRUE(llm_->RunGenerationWave(both));
  EXPECT_EQ(llm_->counts().speculative_units, 0U);
  EXPECT_TRUE(std::ranges::none_of(source_->built(), [](const auto& built) {
    return !built.measuring && built.shape.phase == pl::Phase::kVerify;
  }));
  // The ordinary unit took one plain decode step.
  EXPECT_EQ(outputs[1].tokens, CycleAfter(second.size(), 2));
  while (!sessions[0]->done() || !sessions[1]->done()) {
    std::vector<rt::Llm::GenerationSession*> active;
    for (auto& session : sessions)
      if (!session->done()) active.push_back(session.get());
    ASSERT_TRUE(llm_->RunGenerationWave(active));
  }
  for (auto& session : sessions) ASSERT_TRUE(session->Finish());
  Close();
}

// history_depth 0 (history_rows = 0) is the unchanged model: no verify, no
// speculation, and the same chain.
TEST_F(EngineLlmTest, WithoutADrafterOrHistoryNothingSpeculatesAndNoVerifyIsBuilt) {
  Start(/*drafters=*/false, /*speculate=*/false);
  source_->options().transform_logits = [](pl::Phase, std::int32_t, std::int32_t pos,
                                           std::span<float> row) {
    std::ranges::fill(row, -100.0F);
    row[static_cast<std::size_t>(10 + (pos + 1) % 4)] = 20.0F;
  };
  source_->options().transform_native_token = [](pl::Phase, std::int32_t, std::int32_t pos,
                                                 std::int32_t) { return 10 + (pos + 1) % 4; };
  const auto prompt = std::vector<std::int32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  Open({&BranchAt(0)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt, 0, head, reused));
  rt::GenerateOptions options;
  options.max_tokens = 24;
  options.stop = false;
  rt::Generation out;
  ASSERT_TRUE(BranchAt(0).Generate(head, options, out));
  Close();
  EXPECT_EQ(out.tokens, CycleAfter(prompt.size(), 24));
  EXPECT_EQ(llm_->counts().speculative_units, 0U);
  EXPECT_EQ(llm_->counts().drafted, 0U);
  EXPECT_TRUE(std::ranges::none_of(
      source_->built(), [](const auto& built) { return built.shape.phase == pl::Phase::kVerify; }));
  EXPECT_FALSE(llm_->speculative());
  EXPECT_FALSE(llm_->drafted());
}

TEST_F(EngineLlmTest,
       MixedDrafterCascadePreservesTargetDistributionAcrossDeterministicAndSampledProposals) {
  // First drafter (kMtp): deterministic selected-head proposal of token 60 (point-mass).
  // Second drafter (kBlock): sampled narrower identity-head proposal (head_rows = 32 <
  // score_width_, padded with -inf to vocabulary width) with distribution Q(0) = 0.25, Q(1) = 0.75.
  // Target verify row 0 (verifying drafter 0's deterministic token 60): P(0) = 0.25, P(60) = 0.75.
  // Target verify row 1 (verifying drafter 1's sampled proposal): P(0) = 0.25, P(1) = 0.75 = Q.
  // Under exact sampled verification (VerifySampledDraft), since P == Q on row 1,
  // min(1, P(d)/Q(d)) = 1.0, so 100% of trials that accept row 0 must also accept row 1
  // (out.accepted == 2), whereas a broken point-mass fallback (VerifyDraft) would accept row 1
  // only 0.25^2 + 0.75^2 = 62.5% of the time.
  auto custom_build =
      [this](const rt::ModelSettings& settings) -> std::expected<rt::LlmBuildParts, std::string> {
    auto parts = Build(/*drafters=*/true)(settings);
    if (!parts) return parts;
    auto head_ids = std::make_shared<std::vector<std::int32_t>>(score_width_, 60);
    parts->mode.drafters[0].max_depth = 1;
    parts->mode.drafters[0].head_ids = head_ids;
    parts->mode.drafters[1].max_depth = 1;
    parts->mode.drafters[1].head_ids = nullptr;
    parts->mode.drafters[1].head_rows = 32;
    return parts;
  };

  node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
      .compute_streams = compute_streams_, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node_->Open());
  const std::uint64_t fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();
  llm_ = std::make_unique<rt::Llm>(*node_, entry_, Settings(/*speculate=*/true), roles_, 0,
                                   custom_build);
  ASSERT_TRUE(llm_->Setup());
  ASSERT_TRUE(
      node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
  ASSERT_TRUE(node_->Start(Bytes(fixed + (128 * kExtent))));
  ASSERT_TRUE(llm_->Register());
  node_->Run();
  ASSERT_TRUE(llm_->Bind());

  source_->options().transform_logits = [](pl::Phase phase, std::int32_t, std::int32_t pos,
                                           std::span<float> row) {
    std::ranges::fill(row, -100.0F);
    if (phase == pl::Phase::kDraft) {
      row[0] = 20.0F;
      row[1] = 20.0F + std::log(3.0F);
    } else if (phase == pl::Phase::kVerify) {
      if (pos == 16) {
        row[0] = 20.0F;
        row[60] = 20.0F + std::log(3.0F);
      } else {
        row[0] = 20.0F + std::log(3.0F);
        row[1] = 20.0F;
      }
    } else {
      row[0] = 20.0F;
    }
  };

  const auto prompt = Prompt(16, 3);
  std::uint32_t count_60 = 0;
  std::uint32_t count_0 = 0;
  std::uint32_t count_m1_1 = 0;
  std::uint32_t count_m1_0 = 0;
  constexpr std::uint32_t kTrials = 128;

  for (std::uint32_t trial = 0; trial < kTrials; ++trial) {
    Open({&BranchAt(0)});
    ASSERT_TRUE(BranchAt(0).Clear().has_value());
    std::vector<float> head;
    std::uint32_t reused = 0;
    ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt, 0, head, reused, {}, nullptr, /*fresh=*/true));

    rt::GenerateOptions options;
    options.max_tokens = 4;
    options.stop = false;
    options.seed = 1000 + trial;
    options.sampling = llmp::execution::SamplingParams{
        .temperature = 1.0f, .top_k = 61, .top_p = 1.0f, .min_p = 0.0f};
    rt::Generation out;
    ASSERT_TRUE(BranchAt(0).Generate(head, options, out));
    ASSERT_EQ(out.tokens.size(), 4U);
    ASSERT_GE(out.drafted, 2U);
    if (out.tokens[1] == 60) {
      ++count_60;
      if (out.tokens[2] == 1) {
        ++count_m1_1;
      } else if (out.tokens[2] == 0) {
        ++count_m1_0;
      }
    } else if (out.tokens[1] == 0) {
      ++count_0;
    }
    Close();
  }

  EXPECT_EQ(count_60 + count_0, kTrials);
  // Target distribution at row 0 has P(60) = 0.75 (expected 96/128), P(0) = 0.25 (expected 32/128).
  EXPECT_GE(count_60, 80U);
  EXPECT_LE(count_60, 112U);
  EXPECT_EQ(count_m1_1 + count_m1_0, count_60);
  // Draft distribution at row 1 has Q(1) = 0.75, Q(0) = 0.25, while target distribution at row 1
  // has P(1) = 0.25, P(0) = 0.75. Under exact sampled verification (VerifySampledDraft), the
  // committed token at row 1 follows P (token 0 ~75%, token 1 ~25%), opposite to Q.
  EXPECT_GT(count_m1_0, count_m1_1);
  EXPECT_GE(count_m1_1, 10U);
  Stop();
}

TEST_F(EngineLlmTest, PaddedHeadModelSupportsNonGreedySamplingAndPreallocatesDraftLogitsScratch) {
  // Simulate a padded-head model (RE-050): score_width_ (logit_width) = 320 > choice_vocabulary_ =
  // 283.
  llmp::tokenizer::TokenizerSpec tok_spec;
  tok_spec.pre_tokenizer = llmp::tokenizer::PreTokenizer::kRawBpe;
  constexpr std::string_view hex = "0123456789ABCDEF";
  for (unsigned b = 0; b < 256; ++b) {
    std::string value = "<0x00>";
    value[3] = hex[b >> 4U];
    value[4] = hex[b & 15U];
    tok_spec.tokens.push_back(std::move(value));
    tok_spec.kinds.push_back(llmp::tokenizer::TokenKind::kByte);
  }
  for (char ch = 'a'; ch <= 'z'; ++ch) {
    tok_spec.tokens.emplace_back(1, ch);
    tok_spec.kinds.push_back(llmp::tokenizer::TokenKind::kNormal);
  }
  tok_spec.tokens.emplace_back("▁");
  tok_spec.kinds.push_back(llmp::tokenizer::TokenKind::kNormal);
  const auto vocab_size = static_cast<std::uint32_t>(tok_spec.tokens.size());
  chat_assets_ = rt::ChatAssets{
      .spec = std::move(tok_spec), .chat_template = "{{ messages[0].content }}", .from = "test"};
  score_width_ = 320;
  choice_vocabulary_ = vocab_size;
  Start(/*drafters=*/true, /*speculate=*/true);

  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).Clear().has_value());
  const auto prompt = Prompt(16, 5);
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt, 0, head, reused, {}, nullptr, /*fresh=*/true));
  EXPECT_EQ(head.size(), score_width_);
  // Also verify truncated head of choice_vocabulary_ rows is accepted by PrepareSamplingScratchFor.
  head.resize(choice_vocabulary_);

  rt::GenerateOptions options;
  options.max_tokens = 6;
  options.stop = false;
  options.seed = 777;
  options.sampling = llmp::execution::SamplingParams{
      .temperature = 0.7f, .top_k = 8, .top_p = 0.9f, .min_p = 0.0f};
  rt::Generation out;
  auto opened = BranchAt(0).BeginGeneration(head, options, out);
  ASSERT_TRUE(opened.has_value());
  std::unique_ptr<rt::Llm::GenerationSession> session(opened->release());

  // Verify Branch::sampling_scratch_bytes() accounts for pre-reserved draft_logits_scratch_
  // in addition to sampling_indices_scratch_ and sampling_probs_scratch_.
  const std::size_t base_scratch =
      static_cast<std::size_t>(score_width_) * (sizeof(std::int32_t) + sizeof(float));
  EXPECT_GT(BranchAt(0).sampling_scratch_bytes(), base_scratch);

  while (!session->done()) {
    const std::array active{session.get()};
    ASSERT_TRUE(llm_->RunGenerationWave(active));
  }
  ASSERT_TRUE(session->Finish());
  EXPECT_EQ(out.tokens.size(), 6U);
  // After generation finishes, sampling and draft scratch are retired.
  EXPECT_EQ(BranchAt(0).sampling_scratch_bytes(), 0U);
  Close();
  Stop();
}

TEST_F(EngineLlmTest,
       DraftProposalLoopRollbackOnMidRowErrorPreservesCascadePositionAndStopCountsAcceptedDraft) {
  // Drafter 0 (kBlock, max_depth = 2): row 0 succeeds, row 1 has NaN logits (failing mid-loop).
  // ProposalLoopRollback must roll back row 0's DraftProposalMeta and draft_logits_scratch_ so
  // Drafter 1 (kMtp, max_depth = 1) proposes at base_pos + 0 instead of a stale base_pos + 1.
  // Also verify that when an accepted draft triggers a stop token, AcceptanceProfile::Observe
  // records accepted_drafts = m + 1 (not m).
  auto custom_build =
      [this](const rt::ModelSettings& settings) -> std::expected<rt::LlmBuildParts, std::string> {
    auto parts = Build(/*drafters=*/true)(settings);
    if (!parts) return parts;
    parts->mode.drafters[0] = {
        .stage = kBlock, .shape = en::DrafterSpec::Shape::kBlock, .max_depth = 2, .fill = kFill};
    parts->mode.drafters[1] = {.stage = kMtp,
                               .shape = en::DrafterSpec::Shape::kAutoregressive,
                               .max_depth = 1,
                               .catch_up = true};
    return parts;
  };

  node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
      .compute_streams = compute_streams_, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node_->Open());
  const std::uint64_t fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();
  llm_ = std::make_unique<rt::Llm>(*node_, entry_, Settings(/*speculate=*/true), roles_, 0,
                                   custom_build);
  ASSERT_TRUE(llm_->Setup());
  ASSERT_TRUE(
      node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
  ASSERT_TRUE(node_->Start(Bytes(fixed + (128 * kExtent))));
  ASSERT_TRUE(llm_->Register());
  node_->Run();
  ASSERT_TRUE(llm_->Bind());

  // In kDraft: when a 2-row block draft runs (pos == 17, second row), inject NaN so Drafter 0
  // fails on its second row after pushing row 0; Drafter 1 (1-row autoregressive at pos == 16)
  // succeeds and proposes token 2 (which is in options.extra_stops).
  bool saw_second_draft_row = false;
  source_->options().transform_logits = [&saw_second_draft_row](pl::Phase phase, std::int32_t,
                                                                std::int32_t pos,
                                                                std::span<float> row) {
    std::ranges::fill(row, -100.0F);
    if (phase == pl::Phase::kDraft) {
      if (pos == 17) {
        saw_second_draft_row = true;
        row[0] = std::numeric_limits<float>::quiet_NaN();
      } else {
        row[2] = 20.0F;
      }
    } else if (phase == pl::Phase::kVerify) {
      row[2] = 20.0F;
    } else {
      row[1] = 20.0F;
    }
  };

  Open({&BranchAt(0)});
  ASSERT_TRUE(BranchAt(0).Clear().has_value());
  const auto prompt = Prompt(16, 3);
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt, 0, head, reused, {}, nullptr, /*fresh=*/true));

  const std::array<std::int32_t, 1> extra_stops{2};
  rt::GenerateOptions options;
  options.max_tokens = 5;
  options.stop = true;
  options.extra_stops = extra_stops;
  options.seed = 123;
  options.sampling = llmp::execution::SamplingParams{
      .temperature = 1.0f, .top_k = 8, .top_p = 1.0f, .min_p = 0.0f};
  rt::Generation out;
  ASSERT_TRUE(BranchAt(0).Generate(head, options, out));
  EXPECT_TRUE(saw_second_draft_row);
  EXPECT_TRUE(out.stopped);
  // Drafter 0's 2-row proposal failed on row 1 and rolled back; Drafter 1 proposed 1 draft (token
  // 2) at position base_pos + 0, which verify accepted and then stopped on.
  // AcceptanceProfile::Observe must record 1 accepted draft out of 1 proposed (updating the 0.5
  // prior, which weighs as one observation, upward to 0.75 rather than down to 0.25).
  const auto& profile = llm_->acceptance_profile(0);
  EXPECT_EQ(profile.Steps(llmp::execution::ProposalSource::kLearnedDrafter), 1U);
  EXPECT_DOUBLE_EQ(profile.Conditional(llmp::execution::ProposalSource::kLearnedDrafter, 1), 0.75);
  Close();
  Stop();
}

}  // namespace

namespace {
using namespace llmp::test_support::llm_fixture;
// I2: Branch::BeginHiddenPrompt and the RunPrefill hidden path on the fake
// backend: every row and selected spans across chunks packed into the
// consumer's port, published_rows, the hidden-only CanJoin rule and the
// refusals (no measured hidden shapes, a port too small, a bad selection,
// generation, a plain peer).
class HiddenPromptLlmTest : public LlmFixture {
 protected:
  // Every row's bytes the fake publishes (its logits rows).
  static constexpr std::uint64_t kRow = std::uint64_t{kWidth} * sizeof(float);
  std::vector<std::byte> ReadPort(std::uint64_t offset, std::uint64_t bytes) {
    std::vector<llmp::catalog::ExtentId> staging;
    auto host = node_->Pinned((bytes + kExtent - 1) / kExtent * kExtent, 0, staging);
    EXPECT_TRUE(host.has_value());
    if (!host) return {};
    EXPECT_TRUE(node_->Job(
        llm_->request_closure(),
        [&](llmp::providers::NativeStream native) {
          return llmp::providers::CopyAsync(native, *host,
                                            en::support::Pointer(hidden_port_ + offset), bytes,
                                            llmp::providers::CopyKind::kDeviceToHost)
                         .ok()
                     ? llmp::scheduler::JobResult::kQueued
                     : llmp::scheduler::JobResult::kUnknown;
        },
        "read the hidden port", llm_->paged().stream()));
    const auto* b = static_cast<const std::byte*>(*host);
    std::vector<std::byte> out(b, b + bytes);
    (void)node_->FreePinned(*host);
    return out;
  }
  // A hidden prompt run to completion alone: its published rows.
  std::uint64_t RunAlone(rt::Llm::PromptSession& session) {
    while (!session.done()) {
      auto advanced = session.Advance();
      EXPECT_TRUE(advanced) << Why(advanced);
      if (!advanced) break;
    }
    EXPECT_TRUE(session.last().empty());
    return session.published_rows();
  }
};

TEST_F(HiddenPromptLlmTest, AModelWithoutHiddenShapesRefusesHiddenPrompts) {
  Start(false, false);
  const auto prompt = Prompt(100, 3);
  auto begun = BranchAt(0).BeginHiddenPrompt(prompt, {}, {.address = 4096, .bytes = 1 << 20});
  ASSERT_FALSE(begun.has_value());
  EXPECT_NE(begun.error().find("not set up for hidden prompts"), std::string::npos);
}

TEST_F(HiddenPromptLlmTest, RowsAndSpansPackAcrossChunksAndJoinOnlyHiddenPeers) {
  hidden_shapes_ = true;
  hidden_port_bytes_ = 4 * kExtent;
  Start(false, false);
  ASSERT_NE(hidden_port_, 0U);
  ASSERT_EQ(llm_->runner().hidden_row_bytes(), kRow);
  const auto prompt = Prompt(150, 3);  // chunks of 64, 64 and 22 rows
  rt::Llm::Branch& a = BranchAt(0);
  rt::Llm::Branch& b = BranchAt(1);
  const en::HiddenPort whole{.address = hidden_port_, .bytes = 2 * kExtent, .owner = 0};
  const en::HiddenPort part{
      .address = hidden_port_ + 2 * kExtent, .bytes = 2 * kExtent, .owner = 0};
  // Refusals before any work.
  EXPECT_FALSE(a.BeginHiddenPrompt(prompt, {},
                                   {.address = hidden_port_, .bytes = 150 * kRow - 1, .owner = 0}));
  EXPECT_FALSE(a.BeginHiddenPrompt(prompt, {}, {}));
  const std::array bad{en::RowSpan{.first = 10, .rows = 5}, en::RowSpan{.first = 12, .rows = 3}};
  EXPECT_FALSE(a.BeginHiddenPrompt(prompt, bad, whole));
  EXPECT_FALSE(a.HasRetainedState());
  // Every row on branch a, beside spans across both chunk boundaries and a
  // span in the last chunk on branch b: joined waves of hidden sessions.
  const std::array spans{en::RowSpan{.first = 3, .rows = 7}, en::RowSpan{.first = 60, .rows = 10},
                         en::RowSpan{.first = 120, .rows = 15},
                         en::RowSpan{.first = 148, .rows = 2}};
  Open({&a, &b});
  auto all = a.BeginHiddenPrompt(prompt, {}, whole);
  ASSERT_TRUE(all.has_value()) << all.error();
  auto some = b.BeginHiddenPrompt(prompt, spans, part);
  ASSERT_TRUE(some.has_value()) << some.error();
  EXPECT_TRUE((*all)->hidden());
  // Reuse units first, alone.
  for (auto* s : {all->get(), some->get()})
    while (!s->done() && s->NextUnit() &&
           s->NextUnit()->phase != rt::Llm::PromptSession::Phase::kChunk)
      ASSERT_TRUE(s->Advance());
  EXPECT_TRUE((*all)->CanJoin(**some));
  const std::array<rt::PrefillGoOn, 2> go_on{};
  while (!(*all)->done() && !(*some)->done()) {
    const std::array<rt::Llm::PromptSession*, 2> both = {all->get(), some->get()};
    auto ran = llm_->RunPromptWave(both, go_on);
    ASSERT_TRUE(ran) << Why(ran);
  }
  EXPECT_EQ(RunAlone(**all), 150U);
  EXPECT_EQ(RunAlone(**some), 34U);
  EXPECT_GE(llm_->counts().joined_prefill_steps, 1U);
  // The selected rows equal the same rows of every row's publication,
  // packed in prompt order.
  const auto every = ReadPort(0, 150 * kRow);
  const auto packed = ReadPort(2 * kExtent, 34 * kRow);
  std::uint64_t k = 0;
  for (const auto& span : spans)
    for (std::uint32_t r = span.first; r < span.first + span.rows; ++r, ++k)
      EXPECT_EQ(std::memcmp(packed.data() + k * kRow, every.data() + std::uint64_t{r} * kRow, kRow),
                0)
          << "port row " << k << " (prompt row " << r << ")";
  // A hidden session never generates.
  rt::GenerateOptions options;
  options.max_tokens = 4;
  rt::Generation out;
  EXPECT_FALSE((*all)->BeginGeneration(options, out).has_value());
  for (auto* s : {all->get(), some->get()}) ASSERT_TRUE(s->Finish());
  // A plain prompt never joins a hidden one.
  ASSERT_TRUE(a.Clear());
  ASSERT_TRUE(b.Clear());
  auto plain = a.BeginPrompt(prompt);
  ASSERT_TRUE(plain.has_value()) << plain.error();
  auto hidden = b.BeginHiddenPrompt(prompt, {}, whole);
  ASSERT_TRUE(hidden.has_value()) << hidden.error();
  for (auto* s : {plain->get(), hidden->get()})
    while (!s->done() && s->NextUnit() &&
           s->NextUnit()->phase != rt::Llm::PromptSession::Phase::kChunk)
      ASSERT_TRUE(s->Advance());
  EXPECT_FALSE((*plain)->CanJoin(**hidden));
  EXPECT_FALSE((*hidden)->CanJoin(**plain));
  const std::array<rt::Llm::PromptSession*, 2> mixed = {plain->get(), hidden->get()};
  EXPECT_FALSE(llm_->RunPromptWave(mixed, go_on));
  for (auto* s : {plain->get(), hidden->get()}) {
    s->Cancel();
    (void)s->Finish();
  }
  Close();
}

// A hidden step's port writes are queued outside its recording (with the
// carries): the same plan captured and replayed publishes each run's rows
// into that run's port range, for other prompts and other offsets.
TEST_F(HiddenPromptLlmTest, ReplayedHiddenStepsWriteEachRunsOwnPort) {
  hidden_shapes_ = true;
  hidden_port_bytes_ = 4 * kExtent;
  Start(false, false);
  ASSERT_NE(hidden_port_, 0U);
  rt::Llm::Branch& a = BranchAt(0);
  Open({&a});
  const std::uint64_t span = 64 * kRow;  // one 64-row chunk, every row published
  const std::vector<std::vector<std::int32_t>> prompts{Prompt(64, 3), Prompt(64, 9), Prompt(64, 3),
                                                       Prompt(64, 17)};
  for (std::size_t i = 0; i < prompts.size(); ++i) {
    ASSERT_TRUE(a.Clear());
    auto session = a.BeginHiddenPrompt(
        prompts[i], {}, {.address = hidden_port_ + (i * span), .bytes = span, .owner = 0});
    ASSERT_TRUE(session.has_value()) << session.error();
    EXPECT_EQ(RunAlone(**session), 64U);
    ASSERT_TRUE((*session)->Finish());
  }
  EXPECT_GE(llm_->graphs().replayed, 2U);
  std::vector<std::vector<std::byte>> rows;
  for (std::size_t i = 0; i < prompts.size(); ++i) rows.push_back(ReadPort(i * span, span));
  // The same prompt twice: the same rows at both offsets; other prompts' differ.
  EXPECT_EQ(rows[0], rows[2]);
  EXPECT_NE(rows[0], rows[1]);
  EXPECT_NE(rows[1], rows[3]);
  EXPECT_NE(rows[0], rows[3]);
  Close();
}

// I3: Branch::BeginMediaPrompt and the RunPrefill media path on the fake
// backend (its injected rows' values stand for the rows' tokens): the values
// reach the step, the history keys the media rows by digest (a prefix is
// reused over the same media only), chunks never split a bidirectional
// span, media and token prompts join one wave, and the refusals.
class MediaPromptLlmTest : public LlmFixture {
 protected:
  // The fake's logits row's choice (its argmax).
  static std::int32_t Argmax(const std::vector<float>& row) {
    return static_cast<std::int32_t>(std::ranges::max_element(row) - row.begin());
  }
  struct Ran {
    std::vector<float> last;
    std::uint32_t reused = 0, chunks = 0;
  };
  Ran RunAlone(rt::Llm::PromptSession& session) {
    while (!session.done()) {
      auto advanced = session.Advance();
      EXPECT_TRUE(advanced) << Why(advanced);
      if (!advanced) break;
    }
    Ran out{.last = session.last(), .reused = session.reused(), .chunks = session.run().chunks};
    EXPECT_TRUE(session.Finish());
    return out;
  }
};

TEST_F(MediaPromptLlmTest, AModelWithoutInjectedShapesRefusesMediaPrompts) {
  Start(false, false);
  const auto prompt = Prompt(100, 3);
  const std::vector<float> values(10, 5.0F);
  const std::array media{rt::Llm::PromptMedia{.first = 20, .rows = 10, .values = values}};
  auto begun = BranchAt(0).BeginMediaPrompt(prompt, media);
  ASSERT_FALSE(begun.has_value());
  EXPECT_NE(begun.error().find("not set up for injected rows"), std::string::npos) << begun.error();
}

// P3b-1a: a model whose programs take four-section rotary positions (M-RoPE)
// places a media prompt's rows by their grids (the branch's rotary map) in
// its prompt chunks, the shifts accumulating over two images and a grid
// split by a chunk boundary, and carries them into its decode steps; a
// later prompt reusing a cached prefix that ends after the first image
// places its new rows by that image's shift alone; a media span without a
// grid, or of another size, is refused; a text prompt takes the cells.
// The expected positions are written out from transformers' rule here, not
// computed by engine::RotaryPositions.
TEST_F(MediaPromptLlmTest, GridsPlaceMediaRowsAndShiftLaterSteps) {
  media_shapes_ = true;
  rotary_shapes_ = true;
  Start(false, false);
  ASSERT_EQ(llm_->runner().rotary_sections(), 4U);
  ASSERT_FALSE(llm_->runner().reads_block_positions());
  // Image A: rows [10, 34), a 6 x 4 grid (shift 6 - 24 = -18); image B:
  // rows [60, 100), 8 x 5 (shift -32), split by the 64-row chunk boundary.
  const auto prompt = Prompt(200, 3);
  std::vector<float> a_values(24), b_values(40);
  for (std::size_t r = 0; r < a_values.size(); ++r) a_values[r] = static_cast<float>(1 + r);
  for (std::size_t r = 0; r < b_values.size(); ++r) b_values[r] = static_cast<float>(30 + r);
  rt::Llm::PromptMedia a_media{
      .first = 10, .rows = 24, .values = a_values, .digest = {7}, .bidirectional = false};
  rt::Llm::PromptMedia b_media{
      .first = 60, .rows = 40, .values = b_values, .digest = {8}, .bidirectional = false};
  rt::Llm::Branch& a = BranchAt(0);
  // Spatial spans without a grid (sequential == false, grid_w == 0 && grid_h == 0) are refused.
  EXPECT_FALSE(a.BeginMediaPrompt(prompt, std::array{a_media, b_media})) << "no grid";
  // Explicit 1-D sequential spans (audio: sequential == true, grid_w == 0 && grid_h == 0) are
  // accepted without a 2-D rotary grid.
  {
    auto seq_a = a_media;
    auto seq_b = b_media;
    seq_a.sequential = true;
    seq_b.sequential = true;
    auto audio_like = a.BeginMediaPrompt(prompt, std::array{seq_a, seq_b});
    ASSERT_TRUE(audio_like) << audio_like.error();
    (*audio_like)->Cancel();
    std::ignore = (*audio_like)->Finish();
  }
  a_media.grid_w = 6;
  EXPECT_FALSE(a.BeginMediaPrompt(prompt, std::array{a_media, b_media})) << "partial grid";
  a_media.grid_h = 4;
  b_media.grid_w = 5;
  b_media.grid_h = 5;
  EXPECT_FALSE(a.BeginMediaPrompt(prompt, std::array{a_media, b_media})) << "a grid of other rows";
  b_media.grid_w = 8;
  // Cell c's four sections, by the rule: text at c plus the shifts before
  // it; a grid's row r at (s, s + r / w, s + r % w, 0), s its first row's
  // text position.
  const auto want = [](std::uint32_t c) -> std::array<std::int32_t, 4> {
    const auto i = static_cast<std::int32_t>(c);
    if (c < 10) return {i, i, i, i};
    if (c < 34) {
      const std::int32_t r = i - 10;
      return {10, 10 + (r / 6), 10 + (r % 6), 0};
    }
    if (c < 60) return {i - 18, i - 18, i - 18, i - 18};
    if (c < 100) {
      const std::int32_t r = i - 60;
      return {42, 42 + (r / 8), 42 + (r % 8), 0};
    }
    return {i - 50, i - 50, i - 50, i - 50};
  };
  const auto staged = [&] {
    const auto& bytes = source_->options().seen_inputs->at(0);
    std::vector<std::int32_t> values(bytes.size() / 4);
    std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
  };
  // Each step's staged positions against the rule, for cells [past, past + rows).
  // (The second prompt below has no image B: its cells past image A are
  // text at c - 18.)
  bool second = false;
  const auto check = [&](std::uint32_t past, std::string_view what) {
    const auto got = staged();
    EXPECT_EQ(got.size() % 4, 0U) << what;
    const auto rows = static_cast<std::uint32_t>(got.size() / 4);
    for (std::uint32_t r = 0; r < rows; ++r) {
      const auto c = past + r;
      const auto w = second && c >= 34
                         ? std::array<std::int32_t, 4>{static_cast<std::int32_t>(c) - 18,
                                                       static_cast<std::int32_t>(c) - 18,
                                                       static_cast<std::int32_t>(c) - 18,
                                                       static_cast<std::int32_t>(c) - 18}
                         : want(c);
      for (std::uint32_t s = 0; s < 4; ++s)
        EXPECT_EQ(got[(s * rows) + r], w[s]) << what << ": cell " << past + r << " section " << s;
    }
    return rows;
  };
  // Each prompt unit's chunk checked as it runs.
  const auto run = [&](rt::Llm::PromptSession& session, std::uint32_t from, std::string_view what) {
    std::uint32_t past = from;
    std::uint32_t chunks = 0;
    while (!session.done()) {
      const std::uint64_t before = source_->options().seen_inputs->empty()
                                       ? 0
                                       : source_->options().seen_inputs->at(0).size();
      const auto ran_before = session.run().chunks;
      auto advanced = session.Advance();
      EXPECT_TRUE(advanced) << Why(advanced);
      if (!advanced) break;
      if (session.run().chunks == ran_before) continue;  // a reuse or checkpoint unit
      (void)before;
      past += check(past, what);
      ++chunks;
    }
    std::vector<float> last = session.last();
    EXPECT_TRUE(session.Finish());
    return std::pair{last, chunks};
  };
  Open({&a});
  // Its turn boundary at row 50 keeps a checkpoint there (after image A).
  auto begun = a.BeginMediaPrompt(prompt, std::array{a_media, b_media}, /*stable_boundary=*/50);
  ASSERT_TRUE(begun.has_value()) << begun.error();
  const auto [last, chunks] = run(**begun, 0, "the prompt");
  EXPECT_GE(chunks, 4U);  // image B split by a chunk boundary
  // Decode steps after it (the first token is the prompt head's): cells
  // 200 and 201 at their shifted positions.
  rt::GenerateOptions options;
  options.max_tokens = 3;
  options.stop = false;
  rt::Generation out;
  ASSERT_TRUE(a.Generate(last, options, out));
  check(201, "the last decode step");
  Close();
  // The next prompt shares the first 50 rows (through image A) and then
  // differs: the reused prefix ends after image A, before image B, and its
  // new rows take image A's shift alone.
  std::vector<std::int32_t> next(prompt.begin(), prompt.begin() + 50);
  for (const std::int32_t t : Prompt(30, 11)) next.push_back(t);
  second = true;
  Open({&a});
  auto again = a.BeginMediaPrompt(next, std::array{a_media});
  ASSERT_TRUE(again.has_value()) << again.error();
  const std::uint32_t remaining = (*again)->remaining_rows();
  ASSERT_EQ(remaining, 30U) << "the reuse keeps the 50 shared rows (the turn checkpoint)";
  const auto [again_last, again_chunks] = run(**again, 50, "after the reused prefix");
  EXPECT_EQ(again_chunks, 1U);
  EXPECT_EQ((*again)->reused(), 50U);
  (void)again_last;
  Close();
  // A text prompt afterwards: its steps take the cells.
  ASSERT_TRUE(a.Clear());
  Open({&a});
  auto text = a.BeginPrompt(Prompt(20, 5));
  ASSERT_TRUE(text.has_value()) << text.error();
  RunAlone(**text);
  auto cells = staged();
  ASSERT_EQ(cells.size(), 4U * 20U);
  for (std::uint32_t s = 0; s < 4; ++s)
    for (std::uint32_t r = 0; r < 20; ++r)
      EXPECT_EQ(cells[(s * 20) + r], static_cast<std::int32_t>(r));
  Close();
}

// QSA models whose steps read block positions accept M-RoPE media grids and
// rotate each block key by its first cell's actual per-axis rotary coordinates
// without affecting a concurrent peer's text request.
TEST_F(MediaPromptLlmTest, BlockPositionModelsAcceptGridsAndPreservePeer) {
  media_shapes_ = true;
  rotary_shapes_ = true;
  block_positions_ = true;
  Start(false, false);
  ASSERT_TRUE(llm_->runner().reads_block_positions());
  rt::Llm::Branch& media_branch = BranchAt(0);
  rt::Llm::Branch& peer = BranchAt(1);
  Open({&media_branch, &peer});
  auto peer_session = peer.BeginPrompt(Prompt(90, 9));
  ASSERT_TRUE(peer_session.has_value()) << peer_session.error();
  ASSERT_TRUE((*peer_session)->Advance());  // the peer is mid-prompt
  const std::vector<float> values(20, 4.0F);
  const std::array media{rt::Llm::PromptMedia{.first = 5,
                                              .rows = 20,
                                              .values = values,
                                              .digest = {9},
                                              .bidirectional = false,
                                              .device = 0,
                                              .device_bytes = 0,
                                              .owner = 0,
                                              .grid_w = 5,
                                              .grid_h = 4}};
  auto media_session = media_branch.BeginMediaPrompt(Prompt(40, 2), media);
  ASSERT_TRUE(media_session.has_value()) << media_session.error();
  const Ran media_ran = RunAlone(**media_session);
  EXPECT_FALSE(media_ran.last.empty());
  EXPECT_EQ(media_branch.history().size(), 40U);
  const Ran ran = RunAlone(**peer_session);
  EXPECT_FALSE(ran.last.empty());
  EXPECT_EQ(peer.history().size(), 90U);
  Close();
}

TEST_F(MediaPromptLlmTest, InjectedRowsReachTheStepAndPrefixesAreKeyedByTheMedia) {
  media_shapes_ = true;
  Start(false, false);
  ASSERT_EQ(llm_->runner().embeds_row_bytes(), sizeof(float));
  const auto prompt = Prompt(150, 3);
  rt::Llm::Branch& a = BranchAt(0);
  // The media rows: the prompt's last 40 (so the head's row is one), each
  // value a token the fake's row then holds.
  std::vector<float> values(40), others(40);
  for (std::size_t r = 0; r < 40; ++r) {
    values[r] = static_cast<float>(1 + (r % 50));
    others[r] = static_cast<float>(2 + (r % 50));
  }
  const llmp::base::Sha256Digest d1{1}, d2{2};
  const std::array media{
      rt::Llm::PromptMedia{.first = 110, .rows = 40, .values = values, .digest = d1}};
  // Refusals before any work: values of another width, unsorted media, a
  // bidirectional span wider than the 64-row chunk, a turn boundary inside one.
  const std::vector<float> short_values(39);
  EXPECT_FALSE(a.BeginMediaPrompt(
      prompt, std::array{rt::Llm::PromptMedia{.first = 110, .rows = 40, .values = short_values}}));
  const std::vector<float> wide(70, 3.0F);
  EXPECT_FALSE(a.BeginMediaPrompt(
      prompt, std::array{rt::Llm::PromptMedia{.first = 10, .rows = 70, .values = wide}}));
  EXPECT_FALSE(a.BeginMediaPrompt(prompt, media, /*stable_boundary=*/120));
  EXPECT_FALSE(a.HasRetainedState());
  Open({&a});
  auto first = a.BeginMediaPrompt(prompt, media);
  ASSERT_TRUE(first.has_value()) << first.error();
  EXPECT_TRUE((*first)->media());
  const Ran one = RunAlone(**first);
  // Chunks of 64 that never split the span [110, 150): 64, 46, then 40.
  EXPECT_EQ(one.chunks, 3U);
  // The head's row is the last media row: its value's token, not the
  // prompt's placeholder.
  ASSERT_EQ(one.last.size(), kWidth);
  EXPECT_EQ(Argmax(one.last), ts::FakeLogit(static_cast<std::int32_t>(values.back()), 149, kWidth));
  EXPECT_NE(Argmax(one.last), ts::FakeLogit(prompt.back(), 149, kWidth));
  // The history holds the media's keys at its rows, the tokens elsewhere.
  ASSERT_EQ(a.history().size(), prompt.size());
  for (std::uint32_t r = 0; r < 150; ++r)
    EXPECT_EQ(a.history()[r], r < 110 ? prompt[r] : rt::Llm::MediaKey(d1, 40, r - 110)) << r;
  // The next turn (the prompt and more text) over the same media reuses
  // the whole history; over other media at the same rows (another digest)
  // the history is no prefix of it, so nothing is reused (no turn
  // checkpoint here).
  std::vector<std::int32_t> next(prompt.begin(), prompt.end());
  for (const std::int32_t t : Prompt(20, 11)) next.push_back(t);
  auto again = a.BeginMediaPrompt(next, media);
  ASSERT_TRUE(again.has_value()) << again.error();
  EXPECT_EQ(RunAlone(**again).reused, 150U);
  ASSERT_TRUE(a.Clear());
  auto seeded = a.BeginMediaPrompt(prompt, media);
  ASSERT_TRUE(seeded.has_value()) << seeded.error();
  RunAlone(**seeded);
  const std::array other{
      rt::Llm::PromptMedia{.first = 110, .rows = 40, .values = others, .digest = d2}};
  auto changed = a.BeginMediaPrompt(next, other);
  ASSERT_TRUE(changed.has_value()) << changed.error();
  const Ran two = RunAlone(**changed);
  EXPECT_EQ(two.reused, 0U);
  ASSERT_EQ(a.history().size(), next.size());
  EXPECT_EQ(a.history()[110], rt::Llm::MediaKey(d2, 40, 0));
  // Nor do the placeholder tokens themselves match the media's keys.
  ASSERT_TRUE(a.Clear());
  auto reseeded = a.BeginMediaPrompt(prompt, media);
  ASSERT_TRUE(reseeded.has_value()) << reseeded.error();
  RunAlone(**reseeded);
  auto plain = a.BeginPrompt(next);
  ASSERT_TRUE(plain.has_value()) << plain.error();
  EXPECT_EQ(RunAlone(**plain).reused, 0U);
  Close();
}

// N5: the hints of a media prompt's next chunks say which hold injected rows
// and spans, so their predicted plans are the chunks' own; a plain prompt's
// never do. N6: the session's injected rows and spans are paid host metadata,
// refunded when it ends.
TEST_F(MediaPromptLlmTest, HintsNameMediaChunksAndTheSessionsMetadataIsPaid) {
  media_shapes_ = true;
  Start(false, false);
  const auto prompt = Prompt(150, 3);
  rt::Llm::Branch& a = BranchAt(0);
  Open({&a});
  std::vector<float> values(40, 5.0F);
  const std::array media{
      rt::Llm::PromptMedia{.first = 110, .rows = 40, .values = values, .bidirectional = true}};
  const std::uint64_t before = node_->host_counted();
  auto begun = a.BeginMediaPrompt(prompt, media);
  ASSERT_TRUE(begun.has_value()) << begun.error();
  EXPECT_GE(node_->host_counted() - before,
            sizeof(llmp::engine::InjectedRows) + sizeof(llmp::engine::RowSpan));
  // Chunks of 64 that never split [110, 150): [0, 64), [64, 110), [110, 150).
  const auto from_start = rt::LlmTestAccess::Hint(**begun, 0);
  EXPECT_EQ(from_start.rows, 64U);
  EXPECT_FALSE(from_start.embeds || from_start.spans);
  EXPECT_EQ(from_start.after_rows, 46U);
  EXPECT_FALSE(from_start.after_embeds || from_start.after_spans);
  const auto from_64 = rt::LlmTestAccess::Hint(**begun, 64);
  EXPECT_EQ(from_64.rows, 46U);
  EXPECT_FALSE(from_64.embeds || from_64.spans);
  EXPECT_EQ(from_64.after_rows, 40U);
  EXPECT_TRUE(from_64.after_embeds);
  EXPECT_TRUE(from_64.after_spans);
  const auto from_110 = rt::LlmTestAccess::Hint(**begun, 110);
  EXPECT_EQ(from_110.rows, 40U);
  EXPECT_TRUE(from_110.embeds && from_110.spans);
  // Ending the session unrun refunds its payment.
  (*begun)->Cancel();
  ASSERT_TRUE((*begun)->Finish());
  begun->reset();
  EXPECT_EQ(node_->host_counted(), before);
  // A plain prompt's hints carry none.
  auto plain = a.BeginPrompt(prompt);
  ASSERT_TRUE(plain.has_value()) << plain.error();
  const auto hint = rt::LlmTestAccess::Hint(**plain, 0);
  EXPECT_FALSE(hint.embeds || hint.spans || hint.after_embeds || hint.after_spans);
  RunAlone(**plain);
  Close();
}

TEST_F(MediaPromptLlmTest, InjectedRowsFromADevicePortEqualTheHostValues) {
  media_shapes_ = true;
  hidden_port_bytes_ = kExtent;  // a consumer's device range (the fixture's runtime region)
  Start(false, false);
  ASSERT_NE(hidden_port_, 0U);
  const auto prompt = Prompt(100, 7);
  std::vector<float> values(30);
  for (std::size_t r = 0; r < values.size(); ++r) values[r] = static_cast<float>(3 + (r % 40));
  // The encoder stage's output, written to its port by a job of its own.
  {
    std::vector<llmp::catalog::ExtentId> staging;
    auto host = node_->Pinned(kExtent, 0, staging);
    ASSERT_TRUE(host.has_value());
    std::memcpy(*host, values.data(), values.size() * sizeof(float));
    ASSERT_TRUE(node_->Job(
        llm_->request_closure(),
        [&](llmp::providers::NativeStream native) {
          return llmp::providers::CopyAsync(native, en::support::Pointer(hidden_port_), *host,
                                            values.size() * sizeof(float),
                                            llmp::providers::CopyKind::kHostToDevice)
                         .ok()
                     ? llmp::scheduler::JobResult::kQueued
                     : llmp::scheduler::JobResult::kUnknown;
        },
        "write the encoder's port", llm_->paged().stream()));
    ASSERT_TRUE(node_->FreePinned(*host));
  }
  rt::Llm::Branch& a = BranchAt(0);
  rt::Llm::Branch& b = BranchAt(1);
  Open({&a, &b});
  const std::array host_media{
      rt::Llm::PromptMedia{.first = 70, .rows = 30, .values = values, .digest = {4}}};
  const std::array port_media{rt::Llm::PromptMedia{.first = 70,
                                                   .rows = 30,
                                                   .digest = {4},
                                                   .device = hidden_port_,
                                                   .device_bytes = 30 * sizeof(float),
                                                   .owner = 0}};
  // A range of other bytes, or one that is no owner's memory, is refused.
  const std::array short_port{rt::Llm::PromptMedia{
      .first = 70, .rows = 30, .device = hidden_port_, .device_bytes = 29 * sizeof(float)}};
  EXPECT_FALSE(b.BeginMediaPrompt(prompt, short_port));
  auto from_host = a.BeginMediaPrompt(prompt, host_media);
  ASSERT_TRUE(from_host.has_value()) << from_host.error();
  const Ran host = RunAlone(**from_host);
  auto from_port = b.BeginMediaPrompt(prompt, port_media);
  ASSERT_TRUE(from_port.has_value()) << from_port.error();
  const Ran port = RunAlone(**from_port);
  EXPECT_EQ(Argmax(port.last), ts::FakeLogit(static_cast<std::int32_t>(values.back()), 99, kWidth));
  EXPECT_EQ(host.last, port.last);
  EXPECT_EQ(a.history(), b.history());
  Close();
}

// The same step plan captured and replayed (D-090) over host values, a
// device port, the port at another row and other places in the chunk, and
// host values again: every run's rows are its own request's (no recording
// holds a range, a row or another request's values).
TEST_F(MediaPromptLlmTest, ReplayedStepsTakeEachRequestsOwnInjectedRows) {
  media_shapes_ = true;
  hidden_port_bytes_ = kExtent;
  Start(false, false);
  ASSERT_NE(hidden_port_, 0U);
  const auto prompt = Prompt(64, 5);  // one chunk: the same plan every run
  std::vector<float> port_values(256);
  for (std::size_t r = 0; r < port_values.size(); ++r)
    port_values[r] = static_cast<float>(1 + (r % 57));
  {
    std::vector<llmp::catalog::ExtentId> staging;
    auto host = node_->Pinned(kExtent, 0, staging);
    ASSERT_TRUE(host.has_value());
    std::memcpy(*host, port_values.data(), port_values.size() * sizeof(float));
    ASSERT_TRUE(node_->Job(
        llm_->request_closure(),
        [&](llmp::providers::NativeStream native) {
          return llmp::providers::CopyAsync(native, en::support::Pointer(hidden_port_), *host,
                                            port_values.size() * sizeof(float),
                                            llmp::providers::CopyKind::kHostToDevice)
                         .ok()
                     ? llmp::scheduler::JobResult::kQueued
                     : llmp::scheduler::JobResult::kUnknown;
        },
        "write the encoder's port", llm_->paged().stream()));
    ASSERT_TRUE(node_->FreePinned(*host));
  }
  std::vector<float> first(24, 11.0F), last(24, 44.0F);
  first.back() = 13.0F;
  last.back() = 46.0F;
  struct Run {
    std::uint32_t at, rows;
    const std::vector<float>* values;  // null: the port, from `port_row`
    std::uint32_t port_row;
    std::int32_t want;  // the last row's token
  };
  const std::vector<Run> runs{
      {.at = 40, .rows = 24, .values = &first, .port_row = 0, .want = 13},
      {.at = 40,
       .rows = 24,
       .values = nullptr,
       .port_row = 0,
       .want = static_cast<std::int32_t>(port_values[23])},
      {.at = 44,
       .rows = 20,
       .values = nullptr,
       .port_row = 100,
       .want = static_cast<std::int32_t>(port_values[119])},
      {.at = 40,
       .rows = 24,
       .values = nullptr,
       .port_row = 7,
       .want = static_cast<std::int32_t>(port_values[30])},
      {.at = 40, .rows = 24, .values = &last, .port_row = 0, .want = 46},
  };
  rt::Llm::Branch& a = BranchAt(0);
  Open({&a});
  for (std::size_t i = 0; i < runs.size(); ++i) {
    const Run& r = runs[i];
    SCOPED_TRACE(i);
    ASSERT_TRUE(a.Clear());
    const std::array media{rt::Llm::PromptMedia{
        .first = r.at,
        .rows = r.rows,
        .values =
            r.values != nullptr ? std::span<const float>(*r.values) : std::span<const float>{},
        .digest = {static_cast<std::uint8_t>(i + 1)},
        .device = r.values != nullptr ? 0 : hidden_port_ + (std::uint64_t{r.port_row} * 4),
        .device_bytes = r.values != nullptr ? 0 : std::uint64_t{r.rows} * 4,
        .owner = 0}};
    auto session = a.BeginMediaPrompt(prompt, media);
    ASSERT_TRUE(session.has_value()) << session.error();
    const Ran ran = RunAlone(**session);
    EXPECT_EQ(Argmax(ran.last), ts::FakeLogit(r.want, 63, kWidth));
  }
  // The later runs replayed the plan's recording.
  EXPECT_GE(llm_->graphs().replayed, 2U);
  Close();
}

// A history that ends inside a span's identity (a shorter media of the same
// digest before it) shares no key with the whole span: the span's keys belong
// to its digest and its row count together, so nothing of it is reused and the
// prompt is prefilled from its start, the span whole, and completes.
TEST_F(MediaPromptLlmTest, ASpanOfAnotherRowCountUnderOneDigestSharesNoKeys) {
  media_shapes_ = true;
  Start(false, false);
  const auto prompt = Prompt(150, 3);
  std::vector<float> values(40, 6.0F);
  const llmp::base::Sha256Digest d{3};
  rt::Llm::Branch& a = BranchAt(0);
  Open({&a});
  const auto head = std::span(prompt).first(130);
  const std::array part{rt::Llm::PromptMedia{
      .first = 110, .rows = 20, .values = std::span(values).first(20), .digest = d}};
  auto first = a.BeginMediaPrompt(head, part);
  ASSERT_TRUE(first.has_value()) << first.error();
  RunAlone(**first);
  ASSERT_EQ(a.history().size(), 130U);
  const std::array whole{
      rt::Llm::PromptMedia{.first = 110, .rows = 40, .values = values, .digest = d}};
  auto second = a.BeginMediaPrompt(prompt, whole);
  ASSERT_TRUE(second.has_value()) << second.error();
  EXPECT_EQ((*second)->remaining_rows(), 150U);
  const Ran ran = RunAlone(**second);
  EXPECT_EQ(ran.reused, 0U);
  EXPECT_EQ(ran.chunks, 3U);  // 64, 46 (cut before the span), 40
  EXPECT_EQ(Argmax(ran.last), ts::FakeLogit(6, 149, kWidth));
  ASSERT_EQ(a.history().size(), 150U);
  EXPECT_EQ(a.history()[149], rt::Llm::MediaKey(d, 40, 39));
  Close();
}

// N2: a 31-bit key collision between two spans' first rows reuses nothing.
// The row hash is forced to collide for every identity at its first salt;
// the registry compares identities in full, so the second span's keys are
// rehashed, its prompt reuses nothing and RunPrefill's mid-span refusal is not reached.
TEST_F(MediaPromptLlmTest, AFirstRowKeyCollisionBetweenSpansReusesNothing) {
  struct Restore {
    ~Restore() { rt::ResetMediaKeysForTest(nullptr); }
  } restore;
  rt::ResetMediaKeysForTest([](const llmp::base::Sha256Digest& d, std::uint32_t rows,
                               std::uint32_t salt, std::uint32_t row) -> std::uint32_t {
    if (salt == 0) return 4242U + row;  // every identity's salt-0 keys equal
    return 99U * salt + std::uint32_t{d[0]} * 7919U + rows * 31U + row * 13U;
  });
  media_shapes_ = true;
  Start(false, false);
  const auto prompt = Prompt(150, 3);
  std::vector<float> values(40, 6.0F), others(40, 7.0F);
  const llmp::base::Sha256Digest d1{1}, d2{2};
  EXPECT_EQ(rt::Llm::MediaKey(d1, 40, 0), rt::Llm::MediaKey(d1, 40, 0));
  EXPECT_NE(rt::Llm::MediaKey(d1, 40, 0), rt::Llm::MediaKey(d2, 40, 0));
  rt::Llm::Branch& a = BranchAt(0);
  Open({&a});
  const std::array first_media{
      rt::Llm::PromptMedia{.first = 110, .rows = 40, .values = values, .digest = d1}};
  auto first = a.BeginMediaPrompt(prompt, first_media);
  ASSERT_TRUE(first.has_value()) << first.error();
  RunAlone(**first);
  std::vector<std::int32_t> next(prompt.begin(), prompt.end());
  for (const std::int32_t t : Prompt(20, 11)) next.push_back(t);
  const std::array other_media{
      rt::Llm::PromptMedia{.first = 110, .rows = 40, .values = others, .digest = d2}};
  auto second = a.BeginMediaPrompt(next, other_media);
  ASSERT_TRUE(second.has_value()) << second.error();
  const Ran ran = RunAlone(**second);
  EXPECT_EQ(ran.reused, 0U);
  EXPECT_NE(a.history()[110], rt::Llm::MediaKey(d1, 40, 0));
  EXPECT_EQ(a.history()[110], rt::Llm::MediaKey(d2, 40, 0));
  Close();
}

// Wide chunks take up to chunk_rows_ without splitting off a tail chunk
// (attention masks pad to 16/32 rows): 600 text rows, a 1,025-row span and
// 6 tail rows at 2,048 rows a chunk run as a single 1,631-row chunk with
// the span kept intact.
TEST_F(MediaPromptLlmTest, ATiledChunkNeverSplitsASpan) {
  media_shapes_ = true;
  context_rows_ = 4096;
  chunk_rows_ = 2048;
  Start(false, false);
  const auto prompt = Prompt(1631, 3);
  std::vector<float> values(1025, 9.0F);
  values.back() = 21.0F;
  const std::array media{
      rt::Llm::PromptMedia{.first = 600, .rows = 1025, .values = values, .digest = {5}}};
  rt::Llm::Branch& a = BranchAt(0);
  Open({&a});
  auto session = a.BeginMediaPrompt(prompt, media);
  ASSERT_TRUE(session.has_value()) << session.error();
  std::vector<std::uint32_t> chunks;
  while (!(*session)->done()) {
    const auto unit = (*session)->NextUnit();
    ASSERT_TRUE(unit.has_value()) << unit.error();
    if (unit->phase == rt::Llm::PromptSession::Phase::kChunk) chunks.push_back(unit->rows);
    auto advanced = (*session)->Advance();
    ASSERT_TRUE(advanced) << Why(advanced);
  }
  EXPECT_EQ(chunks, (std::vector<std::uint32_t>{1631}));
  ASSERT_TRUE((*session)->Finish());
  Close();
}

// When a smaller chunk cap would cut a bidirectional span, PlanRows ends
// the chunk before the span and takes the span whole in the next chunk:
// 600 text rows, a 1,025-row span and 6 tail rows at 1,200 rows a chunk
// run as 600 and 1,031.
TEST_F(MediaPromptLlmTest, AChunkCapNeverSplitsASpan) {
  media_shapes_ = true;
  context_rows_ = 4096;
  chunk_rows_ = 1200;
  Start(false, false);
  const auto prompt = Prompt(1631, 3);
  std::vector<float> values(1025, 9.0F);
  values.back() = 21.0F;
  const std::array media{
      rt::Llm::PromptMedia{.first = 600, .rows = 1025, .values = values, .digest = {5}}};
  rt::Llm::Branch& a = BranchAt(0);
  Open({&a});
  auto session = a.BeginMediaPrompt(prompt, media);
  ASSERT_TRUE(session.has_value()) << session.error();
  std::vector<std::uint32_t> chunks;
  while (!(*session)->done()) {
    const auto unit = (*session)->NextUnit();
    ASSERT_TRUE(unit.has_value()) << unit.error();
    if (unit->phase == rt::Llm::PromptSession::Phase::kChunk) chunks.push_back(unit->rows);
    auto advanced = (*session)->Advance();
    ASSERT_TRUE(advanced) << Why(advanced);
  }
  EXPECT_EQ(chunks, (std::vector<std::uint32_t>{600, 1031}));
  ASSERT_TRUE((*session)->Finish());
  Close();
}

TEST_F(MediaPromptLlmTest, MediaAndTokenPromptsJoinOneWave) {
  media_shapes_ = true;
  Start(false, false);
  const auto prompt = Prompt(64, 5);
  std::vector<float> values(16, 7.0F);
  const std::array media{
      rt::Llm::PromptMedia{.first = 48, .rows = 16, .values = values, .digest = {9}}};
  rt::Llm::Branch& a = BranchAt(0);
  rt::Llm::Branch& b = BranchAt(1);
  Open({&a, &b});
  auto image = a.BeginMediaPrompt(prompt, media);
  ASSERT_TRUE(image.has_value()) << image.error();
  auto text = b.BeginPrompt(prompt);
  ASSERT_TRUE(text.has_value()) << text.error();
  for (auto* s : {image->get(), text->get()})
    while (!s->done() && s->NextUnit() &&
           s->NextUnit()->phase != rt::Llm::PromptSession::Phase::kChunk)
      ASSERT_TRUE(s->Advance());
  EXPECT_TRUE((*image)->CanJoin(**text));
  const auto joined = llm_->counts().joined_prefill_steps;
  const std::array<rt::PrefillGoOn, 2> go_on{};
  const std::array<rt::Llm::PromptSession*, 2> both = {image->get(), text->get()};
  auto ran = llm_->RunPromptWave(both, go_on);
  ASSERT_TRUE(ran) << Why(ran);
  EXPECT_EQ(llm_->counts().joined_prefill_steps, joined + 1);
  ASSERT_TRUE((*image)->done());
  ASSERT_TRUE((*text)->done());
  // Each owner's head: the image's its value's token, the text's its own.
  EXPECT_EQ(Argmax((*image)->last()), ts::FakeLogit(7, 63, kWidth));
  EXPECT_EQ(Argmax((*text)->last()), ts::FakeLogit(prompt.back(), 63, kWidth));
  for (auto* s : {image->get(), text->get()}) ASSERT_TRUE(s->Finish());
  Close();
}

// SpeedPolicy-1: probes at a width with plain preferred. Two joined requests
// at width 2 whose draft-verify wave costs more plain waves than it keeps
// tokens run plain after the policy's explore waves; a probe pair follows
// every probe_every plain waves.
class SpeedPolicyProbeTest : public LlmFixture {
 protected:
  using Wave = llmp::execution::AdaptiveWaveMode;
  static constexpr std::uint32_t kWidth2 = 2;

  void StartPlainPreferred(double cost) {
    Wave::Costs costs{};
    costs[kWidth2] = cost;
    wave_mode_.emplace(costs);
    // Keep wall-clock calibration under CPU load from replacing the synthetic
    // fake-backend cost with host jitter.
    entry_.overrides["wave_costs"] = std::vector<double>{0.0, cost};
    Start(/*drafters=*/true, /*speculate=*/true);
  }
  const Wave& Policy() const { return rt::LlmTestAccess::WaveMode(*llm_); }

  // Two requests of a turn, prompts of 32 tokens, generating max_tokens[i].
  struct Pair {
    std::array<std::vector<std::int32_t>, 2> prompts;
    std::array<rt::Generation, 2> outputs;
    std::array<rt::GenerateOptions, 2> options;
    std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> sessions;
  };
  void Begin(Pair& pair, std::int32_t seed, std::array<std::uint32_t, 2> max_tokens) {
    Open({&BranchAt(0), &BranchAt(1)});
    for (std::size_t i = 0; i < 2; ++i) {
      pair.prompts[i] = Prompt(32, seed + static_cast<std::int32_t>(i) * 12);
      std::vector<float> head;
      std::uint32_t reused = 0;
      ASSERT_TRUE(BranchAt(i).PreparePrompt(pair.prompts[i], 0, head, reused));
      pair.options[i].max_tokens = max_tokens[i];
      pair.options[i].stop = false;
      auto begun = BranchAt(i).BeginGeneration(head, pair.options[i], pair.outputs[i]);
      ASSERT_TRUE(begun) << Failed(begun).value_or("");
      pair.sessions[i].reset(begun->release());
    }
  }
  // One wave of the pair's unfinished sessions; false once none is left.
  bool Step(Pair& pair) {
    std::vector<rt::Llm::GenerationSession*> active;
    for (auto& session : pair.sessions)
      if (!session->done()) active.push_back(session.get());
    if (active.empty()) return false;
    EXPECT_TRUE(llm_->RunGenerationWave(active));
    return true;
  }
  void End(Pair& pair) {
    for (auto& session : pair.sessions) {
      if (!session->done()) session->Cancel();
      EXPECT_TRUE(session->Finish());
    }
    Close();
  }
};

// A probe runs at a shape whose draft-verify graphs exist (the run's three
// leading draft-verify waves ran beside its plain shape: AdaptiveWaveMode::
// ShapeKnown; the probe runs within the pair's 4 waves below), and a pair there that still planned
// or captured a graph (the drafter's catch-up shape after a plain run, new to each probe here) is
// charged: that is what each probe costs, not a turn's warm-up.
TEST_F(SpeedPolicyProbeTest, ProbePairAtAKnownShapeThatPlannedAGraphIsCharged) {
  StartPlainPreferred(6.0);
  Pair pair;
  Begin(pair, 5, {900, 900});
  // Three draft-verify waves, then plain (the cost exceeds what a verify keeps).
  unsigned waves = 0;
  while (Policy().seen(kWidth2) < 3 && waves++ < 16) ASSERT_TRUE(Step(pair));
  ASSERT_EQ(Policy().Choose(kWidth2), Wave::Mode::kPlain);
  EXPECT_EQ(Policy().charged_pairs(kWidth2), 0U);
  // Plain waves until the probe pair is due (64 of them).
  waves = 0;
  while (!Policy().probing(kWidth2) && waves++ < 200) ASSERT_TRUE(Step(pair));
  ASSERT_TRUE(Policy().probing(kWidth2));
  ASSERT_GT(rt::LlmTestAccess::PlainWaveSeconds(*llm_, kWidth2), 0.0);  // charged against
  const auto unsteady = rt::LlmTestAccess::UnsteadyWaves(*llm_, kWidth2);
  const auto speculative = llm_->counts().speculative_units;
  waves = 0;
  while (Policy().probing(kWidth2) && waves++ < 4) ASSERT_TRUE(Step(pair));
  EXPECT_FALSE(Policy().probing(kWidth2));
  EXPECT_EQ(waves, 2U);  // the pair
  EXPECT_GT(llm_->counts().speculative_units, speculative);
  EXPECT_GT(rt::LlmTestAccess::UnsteadyWaves(*llm_, kWidth2), unsteady);
  // The pair, its unsteady wave included, ended charged (whatever its value:
  // the time is the machine's).
  EXPECT_EQ(Policy().charged_pairs(kWidth2), 1U);
  End(pair);
}

// A probe waits for a wave whose every member can fill its verify: while a
// member's reply ends inside a verify (left < verify rows) the wave runs
// plain (no draft-verify wave, nothing counted) and the probe stays due; the
// next run's wave at a known shape whose members all have a verify's rows
// left takes it.
TEST_F(SpeedPolicyProbeTest, ProbeWaitsForWavesWhoseRepliesCanFillAVerify) {
  StartPlainPreferred(6.0);
  {
    Pair pair;
    Begin(pair, 5, {900, 900});
    unsigned waves = 0;
    while (!Policy().probing(kWidth2) && waves++ < 300) ASSERT_TRUE(Step(pair));
    ASSERT_TRUE(Policy().probing(kWidth2));
    End(pair);
  }
  const auto speculative = llm_->counts().speculative_units;
  {
    // One reply ends within a verify's rows (kVerifyRows = 8) from the start.
    Pair pair;
    Begin(pair, 40, {4, 40});
    unsigned together = 0;
    while (!pair.sessions[0]->done() && !pair.sessions[1]->done()) {
      ASSERT_TRUE(Step(pair));
      ++together;
      ASSERT_LT(together, 16U);
    }
    EXPECT_GE(together, 2U);
    EXPECT_EQ(llm_->counts().speculative_units, speculative);
    EXPECT_TRUE(Policy().probing(kWidth2));
    End(pair);
  }
  {
    Pair pair;
    Begin(pair, 70, {40, 40});
    // A new run's first wave is plain (its shape is not known before a
    // plain wave names it); the probe follows at the known shape.
    ASSERT_TRUE(Step(pair));
    EXPECT_EQ(llm_->counts().speculative_units, speculative);
    EXPECT_TRUE(Policy().probing(kWidth2));
    ASSERT_TRUE(Step(pair));
    EXPECT_GT(llm_->counts().speculative_units, speculative);  // the probe's first wave
    ASSERT_TRUE(Step(pair));
    EXPECT_FALSE(Policy().probing(kWidth2));
    End(pair);
  }
}

// Track 2DS conditional decode prelaunch must actually fire through Llm on
// normal greedy serving even when the runner retains head rows (so
// policy.readback is installed for tool-constrained requests on the same Llm).
TEST_F(EngineLlmTest, ConditionalDecodePrelaunchFiresThroughLlmOnNormalGreedyServing) {
  native_outputs_ = true;
  retained_rows_ = true;
  slot_count_ = 2;
  Start(/*drafters=*/false, /*speculate=*/false);
  ASSERT_TRUE(llm_->runner().retains_head_rows());
  Open({&BranchAt(0), &BranchAt(1)});
  const std::vector<std::int32_t> prompt{1, 2, 3, 4};

  // Branch 0: reference greedy run with keep_logits=true (no pipelining).
  rt::Generation ref_out;
  {
    std::vector<float> head;
    std::uint32_t reused = 0;
    ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt, 0, head, reused));
    rt::GenerateOptions opts;
    opts.max_tokens = 8;
    opts.stop = false;
    opts.keep_logits = true;
    auto session = BranchAt(0).BeginGeneration(head, opts, ref_out);
    ASSERT_TRUE(session) << Failed(session).value_or("");
    while (!(*session)->done()) {
      std::array<rt::Llm::GenerationSession*, 1> active{session->get()};
      ASSERT_TRUE(llm_->RunGenerationWave(active));
    }
    ASSERT_TRUE((*session)->Finish());
  }
  const std::uint64_t hits_before = llm_->runner().pipelined_hits();

  // Branch 1: ordinary greedy serving (no keep_logits, no tool_sampling).
  rt::Generation pipe_out;
  {
    std::vector<float> head;
    std::uint32_t reused = 0;
    ASSERT_TRUE(BranchAt(1).PreparePrompt(prompt, 0, head, reused));
    rt::GenerateOptions opts;
    opts.max_tokens = 8;
    opts.stop = false;
    auto session = BranchAt(1).BeginGeneration(head, opts, pipe_out);
    ASSERT_TRUE(session) << Failed(session).value_or("");
    while (!(*session)->done()) {
      std::array<rt::Llm::GenerationSession*, 1> active{session->get()};
      ASSERT_TRUE(llm_->RunGenerationWave(active));
    }
    ASSERT_TRUE((*session)->Finish());
  }
  EXPECT_EQ(pipe_out.tokens, ref_out.tokens);
  EXPECT_GT(llm_->runner().pipelined_hits(), hits_before);
  Close();
}

// High #1: On an attention-only layout, cancelling/disconnecting one peer of a
// pipelined C2 decode wave must drop the unclaimed pipelined step cleanly
// without quarantining the healthy peer's slot.
TEST_F(EngineLlmTest, PipelinedDecodeConcurrentPeerCancelPreservesHealthyPeer) {
  native_outputs_ = true;
  slot_count_ = 2;
  Start(/*drafters=*/false, /*speculate=*/false);
  Open({&BranchAt(0), &BranchAt(1)});
  const std::vector<std::int32_t> prompt0{1, 2, 3, 4};
  const std::vector<std::int32_t> prompt1{5, 6, 7, 8};

  // Reference tokens for prompt1 (single-branch, keep_logits=true so no pipelining).
  rt::Generation ref_out;
  {
    std::vector<float> head;
    std::uint32_t reused = 0;
    ASSERT_TRUE(BranchAt(1).PreparePrompt(prompt1, 0, head, reused));
    rt::GenerateOptions opts;
    opts.max_tokens = 10;
    opts.stop = false;
    opts.keep_logits = true;
    auto session = BranchAt(1).BeginGeneration(head, opts, ref_out);
    ASSERT_TRUE(session) << Failed(session).value_or("");
    while (!(*session)->done()) {
      std::array<rt::Llm::GenerationSession*, 1> active{session->get()};
      ASSERT_TRUE(llm_->RunGenerationWave(active));
    }
    ASSERT_TRUE((*session)->Finish());
  }

  // Now run C2 concurrent decode on branches 0 and 1.
  std::vector<float> head0;
  std::vector<float> head1;
  std::uint32_t reused0 = 0;
  std::uint32_t reused1 = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt0, 0, head0, reused0));
  ASSERT_TRUE(BranchAt(1).PreparePrompt(prompt1, 0, head1, reused1));
  rt::GenerateOptions opts;
  opts.max_tokens = 10;
  opts.stop = false;
  rt::Generation out0;
  rt::Generation out1;
  auto s0 = BranchAt(0).BeginGeneration(head0, opts, out0);
  auto s1 = BranchAt(1).BeginGeneration(head1, opts, out1);
  ASSERT_TRUE(s0) << Failed(s0).value_or("");
  ASSERT_TRUE(s1) << Failed(s1).value_or("");

  const std::uint64_t hits_before = llm_->runner().pipelined_hits();
  for (int step = 0; step < 5; ++step) {
    std::array<rt::Llm::GenerationSession*, 2> wave{s0->get(), s1->get()};
    ASSERT_TRUE(llm_->RunGenerationWave(wave));
  }
  EXPECT_GT(llm_->runner().pipelined_hits(), hits_before);
  EXPECT_TRUE(llm_->runner().HasPendingPipeline());

  // Peer 0 disconnects mid-wave.
  (*s0)->Cancel();
  ASSERT_TRUE((*s0)->Finish());
  EXPECT_FALSE(llm_->runner().slots().live(0, 0).quarantined());
  EXPECT_FALSE(llm_->runner().slots().live(1, 0).quarantined());

  // Peer 1 must finish cleanly without quarantine or 500.
  while (!(*s1)->done()) {
    std::array<rt::Llm::GenerationSession*, 1> wave{s1->get()};
    ASSERT_TRUE(llm_->RunGenerationWave(wave));
  }
  ASSERT_TRUE((*s1)->Finish());
  EXPECT_EQ(out1.tokens, ref_out.tokens);
  EXPECT_FALSE(llm_->runner().slots().live(1, 0).quarantined());
  Close();
}

// High #1: Cancelling a single pipelined request on an attention-only layout
// drops the unclaimed step cleanly without quarantining the slot, preserving
// prefix reuse.
TEST_F(EngineLlmTest, PipelinedDecodeSingleCancelPreservesPrefix) {
  native_outputs_ = true;
  slot_count_ = 1;
  Start(/*drafters=*/false, /*speculate=*/false);
  Open({&BranchAt(0)});
  const std::vector<std::int32_t> prompt{1, 2, 3, 4};

  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt, 0, head, reused));
  rt::GenerateOptions opts;
  opts.max_tokens = 10;
  opts.stop = false;
  rt::Generation out;
  auto session = BranchAt(0).BeginGeneration(head, opts, out);
  ASSERT_TRUE(session) << Failed(session).value_or("");

  const std::uint64_t hits_before = llm_->runner().pipelined_hits();
  for (int step = 0; step < 5; ++step) {
    std::array<rt::Llm::GenerationSession*, 1> wave{session->get()};
    ASSERT_TRUE(llm_->RunGenerationWave(wave));
  }
  EXPECT_GT(llm_->runner().pipelined_hits(), hits_before);
  EXPECT_TRUE(llm_->runner().HasPendingPipeline());

  (*session)->Cancel();
  ASSERT_TRUE((*session)->Finish());
  EXPECT_FALSE(llm_->runner().slots().live(0, 0).quarantined());

  // Committed prefix (prompt + generated tokens already fed into KV) must still be reusable.
  std::vector<std::int32_t> next_prompt = prompt;
  next_prompt.insert(next_prompt.end(), out.tokens.begin(), out.tokens.end());
  next_prompt.push_back(42);
  std::uint32_t reused_after = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(next_prompt, 0, head, reused_after));
  EXPECT_EQ(reused_after, static_cast<std::uint32_t>(prompt.size() + out.tokens.size() - 1));
  Close();
}

TEST(AdaptiveDraftPriorPersistenceTest, RoundTripSeedsNewSlotWarm) {
  const auto dir = std::filesystem::temp_directory_path() / "llmp_adaptive_prior_roundtrip_test";
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  const rt::AdaptiveDraftPriorKey key{.model_id = "test-model-sha", .drafter_kind = "history"};

  EXPECT_FALSE(rt::LoadAdaptiveDraftPrior(dir, key).has_value());

  en::AdaptiveDraftController trained({.max_depth = 8, .min_depth = 0, .initial_depth = 3});
  for (int step = 0; step < 6; ++step) {
    const std::uint32_t g = trained.Choose();
    trained.Observe(g, g, /*complete=*/true);
  }
  EXPECT_EQ(trained.current_depth(), 8U);

  en::AdaptiveDraftPrior saved{};
  ASSERT_TRUE(trained.FoldIntoPrior(saved));
  ASSERT_TRUE(rt::SaveAdaptiveDraftPrior(dir, key, saved).has_value());

  const auto loaded = rt::LoadAdaptiveDraftPrior(dir, key);
  ASSERT_TRUE(loaded.has_value());
  EXPECT_EQ(loaded->initial_depth, 8U);
  EXPECT_NEAR(loaded->acceptance_ema, saved.acceptance_ema, 1e-5);
  EXPECT_EQ(loaded->samples, saved.samples);

  en::AdaptiveDraftController fresh({.max_depth = 8, .min_depth = 0, .initial_depth = 3});
  fresh.SeedFromPrior(*loaded);
  EXPECT_EQ(fresh.Choose(), 8U);

  EXPECT_FALSE(
      rt::LoadAdaptiveDraftPrior(dir, {.model_id = "test-model-sha", .drafter_kind = "mtp"})
          .has_value());

  std::filesystem::remove_all(dir, ec);
}

TEST_F(EngineLlmTest, CrossHistoryTurnOneHitAndPrincipalIsolation) {
  slot_count_ = 3;
  StartHistoryOnly();
  llmp::execution::CrossHistoryPool pool;
  llm_->set_cross_history_pool(&pool);

  // Branch 0 completes a turn in the default local scope and publishes its
  // committed tokens (including CycleAfter(10, 24)) into CrossHistoryPool.
  const std::vector<std::int32_t> prompt0{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  Open({&BranchAt(0), &BranchAt(1), &BranchAt(2)});
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt0, 0, head, reused));
  rt::GenerateOptions opts0;
  opts0.max_tokens = 24;
  opts0.stop = false;
  rt::Generation out0;
  ASSERT_TRUE(BranchAt(0).Generate(head, opts0, out0));
  EXPECT_EQ(out0.tokens, CycleAfter(prompt0.size(), 24));

  // Branch 1 is a fresh conversation whose prompt has NO internal n-gram
  // repetition, but its suffix matches Branch 0's published cycle tokens.
  // Verify it gets an immediate turn-1 cross-conversation hit!
  const std::vector<std::int32_t> prompt1{50, 51, 52, 53, 54, 12, 13, 10, 11, 12};
  const auto cross_hit = rt::LlmTestAccess::HistoryProposalsMatch(*llm_, BranchAt(1), prompt1, {}, 4);
  EXPECT_EQ(cross_hit.source, llmp::execution::ProposalSource::kCrossHistory);
  EXPECT_GE(cross_hit.match_len, 5U);
  ASSERT_FALSE(cross_hit.tokens.empty());
  EXPECT_EQ(cross_hit.tokens[0], 13);

  const auto spec_before = llm_->counts().speculative_units;
  const auto acc_before = llm_->counts().accepted;
  ASSERT_TRUE(BranchAt(1).PreparePrompt(prompt1, 0, head, reused));
  rt::GenerateOptions opts1;
  opts1.max_tokens = 8;
  opts1.stop = false;
  rt::Generation out1;
  ASSERT_TRUE(BranchAt(1).Generate(head, opts1, out1));
  EXPECT_EQ(out1.tokens, CycleAfter(prompt1.size(), 8));
  EXPECT_GT(llm_->counts().speculative_units, spec_before);
  EXPECT_GT(llm_->counts().accepted, acc_before);

  // Principal isolation: distinct API keys produce distinct keyed scopes and
  // NEVER see each other's tokens.
  const std::string scope_a = rt::Llm::PrincipalScopeForApiKey("api-key-alpha");
  const std::string scope_b = rt::Llm::PrincipalScopeForApiKey("api-key-beta");
  EXPECT_FALSE(scope_a.empty());
  EXPECT_FALSE(scope_b.empty());
  EXPECT_NE(scope_a, scope_b);
  EXPECT_EQ(scope_a, rt::Llm::PrincipalScopeForApiKey("api-key-alpha"));
  EXPECT_TRUE(rt::Llm::PrincipalScopeForApiKey("").empty());

  const std::vector<std::int32_t> secret_span{21, 22, 23, 24, 25, 26, 27, 28, 29, 30};
  BranchAt(0).set_principal_scope(scope_a);
  pool.AppendSegment(rt::LlmTestAccess::KeyFor(*llm_, BranchAt(0)), BranchAt(0).conv_id(),
                     secret_span);

  // Same principal on a different branch sees the span.
  BranchAt(1).set_principal_scope(scope_a);
  const std::vector<std::int32_t> query_secret{21, 22, 23, 24, 25, 26};
  const auto hit_a =
      rt::LlmTestAccess::HistoryProposalsMatch(*llm_, BranchAt(1), query_secret, {}, 4);
  EXPECT_EQ(hit_a.source, llmp::execution::ProposalSource::kCrossHistory);
  EXPECT_EQ(hit_a.tokens, (std::vector<std::int32_t>{27, 28, 29, 30}));

  // Different principal NEVER sees scope A's tokens.
  BranchAt(2).set_principal_scope(scope_b);
  const auto hit_b =
      rt::LlmTestAccess::HistoryProposalsMatch(*llm_, BranchAt(2), query_secret, {}, 4);
  EXPECT_TRUE(hit_b.tokens.empty());

  Close();
  llm_->set_cross_history_pool(nullptr);
}

TEST_F(EngineLlmTest, CrossHistoryLongestSuffixTieBreakAndMediaGuard) {
  slot_count_ = 2;
  StartHistoryOnly();
  llmp::execution::CrossHistoryPool pool;
  llm_->set_cross_history_pool(&pool);

  // Longest-suffix tie-break: own history has an ambiguous 4-gram {20,21,22,23}
  // followed by two different tokens (30 vs 31), while CrossHistoryPool has an
  // unambiguous 10-token suffix match ending in {20,21,22,23} -> {40,41,42}.
  const std::vector<std::int32_t> cross_span{14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 40, 41, 42};
  pool.AppendSegment(rt::LlmTestAccess::KeyFor(*llm_, BranchAt(0)), BranchAt(0).conv_id(),
                     cross_span);

  const std::vector<std::int32_t> own_history{
      20, 21, 22, 23, 30,  // occurrence 1 -> 30
      20, 21, 22, 23, 31,  // occurrence 2 -> 31 (makes n=4 ambiguous!)
      14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
  };
  const auto tie_broken =
      rt::LlmTestAccess::HistoryProposalsMatch(*llm_, BranchAt(1), own_history, {}, 3);
  EXPECT_EQ(tie_broken.source, llmp::execution::ProposalSource::kCrossHistory);
  EXPECT_EQ(tie_broken.match_len, 10U);
  EXPECT_EQ(tie_broken.tokens, (std::vector<std::int32_t>{40, 41, 42}));

  // Media-token guard: excluded placeholder tokens are never matched across or
  // proposed by either own HistoryIndex or CrossHistoryPool.
  constexpr std::int32_t kMediaPad = 29;
  llm_->AddExcludedHistoryTokens(std::span(&kMediaPad, 1));
  const std::vector<std::int32_t> media_span{1, 2, 3, 4, kMediaPad, 5, 6, 7, 8};
  pool.AppendSegment(rt::LlmTestAccess::KeyFor(*llm_, BranchAt(0)), BranchAt(0).conv_id(),
                     media_span, llm_->excluded_history_tokens());

  // Querying across the media token must not match.
  const std::vector<std::int32_t> media_query{1, 2, 3, 4, kMediaPad};
  const auto across_media =
      rt::LlmTestAccess::HistoryProposalsMatch(*llm_, BranchAt(1), media_query, {}, 4);
  EXPECT_TRUE(across_media.tokens.empty());

  // Querying right before the media token must never propose kMediaPad.
  const std::vector<std::int32_t> before_media{1, 2, 3, 4};
  const auto propose_media =
      rt::LlmTestAccess::HistoryProposalsMatch(*llm_, BranchAt(1), before_media, {}, 4);
  EXPECT_TRUE(propose_media.tokens.empty());

  llm_->set_cross_history_pool(nullptr);
}

TEST_F(EngineLlmTest, CrossHistoryBranchReuseNeverLeaksAcrossPrincipals) {
  slot_count_ = 2;
  StartHistoryOnly();
  llmp::execution::CrossHistoryPool pool;
  llm_->set_cross_history_pool(&pool);
  Open({&BranchAt(0), &BranchAt(1)});

  const std::string scope_a = rt::Llm::PrincipalScopeForApiKey("tenant-alpha");
  const std::string scope_b = rt::Llm::PrincipalScopeForApiKey("tenant-beta");
  const std::vector<std::int32_t> prompt_a{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  const std::vector<std::int32_t> prompt_b{11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
  const std::vector<std::int32_t> prompt_b2{21, 22, 23, 24, 25, 26, 27, 28, 29, 30};

  // Turn 1: Principal A runs on Branch 0.
  BranchAt(0).set_principal_scope(scope_a);
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt_a, 0, head, reused));
  rt::GenerateOptions opts_a;
  opts_a.max_tokens = 2;
  opts_a.stop = false;
  opts_a.principal_scope = scope_a;
  rt::Generation out_a;
  ASSERT_TRUE(BranchAt(0).Generate(head, opts_a, out_a));

  // Turn 2: Principal B reuses Branch 0 WITHOUT calling set_principal_scope
  // before PreparePrompt (only passes options.principal_scope to Generate).
  // Principal B's prompt must NEVER be published under Principal A's scope!
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt_b, 0, head, reused));
  rt::GenerateOptions opts_b;
  opts_b.max_tokens = 2;
  opts_b.stop = false;
  opts_b.principal_scope = scope_b;
  rt::Generation out_b;
  ASSERT_TRUE(BranchAt(0).Generate(head, opts_b, out_b));

  // Turn 3: Principal A reuses Branch 0 WITH set_principal_scope before
  // PreparePrompt (the HTTP ChatWork path). Principal B's retained history on
  // Branch 0 must NEVER be published under Principal A's scope!
  BranchAt(0).set_principal_scope(scope_a);
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt_b2, 0, head, reused));
  rt::Generation out_a2;
  ASSERT_TRUE(BranchAt(0).Generate(head, opts_a, out_a2));

  // Check from Branch 1 under scope_a: must NOT see prompt_b!
  BranchAt(1).set_principal_scope(scope_a);
  const std::vector<std::int32_t> query_b{11, 12, 13, 14, 15, 16};
  const auto leak_b_to_a =
      rt::LlmTestAccess::HistoryProposalsMatch(*llm_, BranchAt(1), query_b, {}, 4);
  EXPECT_TRUE(leak_b_to_a.tokens.empty());

  // Check from Branch 1 under scope_b: must NOT see prompt_a or prompt_b2!
  BranchAt(1).set_principal_scope(scope_b);
  const std::vector<std::int32_t> query_a{1, 2, 3, 4, 5, 6};
  const auto leak_a_to_b =
      rt::LlmTestAccess::HistoryProposalsMatch(*llm_, BranchAt(1), query_a, {}, 4);
  EXPECT_TRUE(leak_a_to_b.tokens.empty());
  const std::vector<std::int32_t> query_b2{21, 22, 23, 24, 25, 26};
  const auto leak_b2_to_b =
      rt::LlmTestAccess::HistoryProposalsMatch(*llm_, BranchAt(1), query_b2, {}, 4);
  EXPECT_TRUE(leak_b2_to_b.tokens.empty());

  // Sanity: scope_b DOES see its own prompt_b!
  const auto own_b =
      rt::LlmTestAccess::HistoryProposalsMatch(*llm_, BranchAt(1), query_b, {}, 4);
  EXPECT_EQ(own_b.source, llmp::execution::ProposalSource::kCrossHistory);
  EXPECT_EQ(own_b.tokens, (std::vector<std::int32_t>{17, 18, 19, 20}));

  Close();
  llm_->set_cross_history_pool(nullptr);
}

TEST_F(EngineLlmTest, VerifyWidthSelectorCostsPersistAcrossModelRestart) {
  auto make_adaptive = [this]() {
    auto base_build = Build(/*drafters=*/true);
    return [base = std::move(base_build)](
               const rt::ModelSettings& settings) -> std::expected<rt::LlmBuildParts, std::string> {
      auto parts = base(settings);
      if (!parts) return parts;
      parts->mode.drafters.resize(1);
      parts->mode.drafters[0].max_depth = 7;
      parts->mode.drafters[0].adaptive_verify = true;
      return parts;
    };
  };
  const auto start_adaptive = [&]() {
    node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
        .compute_streams = compute_streams_, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
    ASSERT_TRUE(node_->Open());
    const std::uint64_t fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();
    llm_ = std::make_unique<rt::Llm>(*node_, entry_, Settings(/*speculate=*/true), roles_, 0,
                                     make_adaptive());
    ASSERT_TRUE(llm_->Setup());
    ASSERT_TRUE(
        node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
    ASSERT_TRUE(node_->Start(Bytes(fixed + (128 * kExtent))));
    ASSERT_TRUE(llm_->Register());
    node_->Run();
    ASSERT_TRUE(llm_->Bind());
  };
  start_adaptive();
  auto* spec = rt::LlmTestAccess::Speculative(*llm_);
  ASSERT_NE(spec, nullptr);
  // Calibrate (C=1, band=0) on the live VerifyWidthSelector.
  spec->ObserveVerifyCost(1U, 128U, 0U, 11.0);
  spec->ObserveVerifyCost(1U, 128U, 1U, 17.0);
  spec->ObserveVerifyCost(1U, 128U, 3U, 21.0);
  spec->ObserveVerifyCost(1U, 128U, 7U, 29.0);
  const auto before = spec->verify_width().CostModel(1U, 0U);
  ASSERT_TRUE(before.calibrated);
  ASSERT_TRUE(before.plain_calibrated);
  rt::LlmTestAccess::PersistRuntimeTuning(*llm_);

  // Tear down and restart Llm with the same state directory (simulating model swap).
  Stop();
  start_adaptive();
  auto* spec2 = rt::LlmTestAccess::Speculative(*llm_);
  ASSERT_NE(spec2, nullptr);
  const auto after = spec2->verify_width().CostModel(1U, 0U);
  EXPECT_TRUE(after.calibrated);
  EXPECT_TRUE(after.plain_calibrated);
  EXPECT_NEAR(after.plain_ms, 11.0, 1e-4);
  EXPECT_NEAR(after.c0, 15.0, 1e-4);
  EXPECT_NEAR(after.c1, 2.0, 1e-4);
}

TEST_F(EngineLlmTest, CrossHistoryLivePublishAfterPrefillBeforeGenerationFinishes) {
  slot_count_ = 2;
  StartHistoryOnly();
  llmp::execution::CrossHistoryPool pool;
  llm_->set_cross_history_pool(&pool);

  const std::string scope = "live-publish-scope";
  Open({&BranchAt(0), &BranchAt(1)});
  BranchAt(0).set_principal_scope(scope);
  BranchAt(1).set_principal_scope(scope);

  const std::vector<std::int32_t> prompt_a{41, 42, 43, 44, 45, 46, 47, 48, 49, 50};
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt_a, 0, head, reused));

  // Verify live cross-history hit on Branch 1 while Branch 0 is STILL
  // mid-generation (inside on_tokens, before Finish() runs).
  bool checked_mid_flight = false;
  rt::GenerateOptions opts;
  opts.max_tokens = 8;
  opts.stop = false;
  opts.principal_scope = scope;
  opts.on_tokens = [&](std::span<const std::int32_t>) -> bool {
    if (!checked_mid_flight) {
      checked_mid_flight = true;
      const std::vector<std::int32_t> query{41, 42, 43, 44, 45, 46};
      const auto hit =
          rt::LlmTestAccess::HistoryProposalsMatch(*llm_, BranchAt(1), query, {}, 4);
      EXPECT_EQ(hit.source, llmp::execution::ProposalSource::kCrossHistory);
      EXPECT_EQ(hit.tokens, (std::vector<std::int32_t>{47, 48, 49, 50}));
    }
    return true;
  };
  rt::Generation out;
  ASSERT_TRUE(BranchAt(0).Generate(head, opts, out));
  EXPECT_TRUE(checked_mid_flight);

  Close();
  llm_->set_cross_history_pool(nullptr);
}

TEST_F(EngineLlmTest, HybridMtpDrafterVerifyRowsAndJudgedDraftsClampFiller) {
  wave_mode_ = llmp::execution::AdaptiveWaveMode{};
  auto base_build = Build(/*drafters=*/true);
  auto hybrid_build =
      [base = std::move(base_build)](
          const rt::ModelSettings& settings) -> std::expected<rt::LlmBuildParts, std::string> {
    auto parts = base(settings);
    if (!parts) return parts;
    parts->mode.drafters.resize(1);
    parts->mode.drafters[0].max_depth = 3;
    parts->mode.history_depth = 15;
    parts->mode.adaptive_history = true;
    parts->config.max_verify_rows = 16;
    parts->config.setup_shapes.push_back(
        Wide(0, pl::Phase::kVerify, 16, 256, /*context=*/512, /*slots=*/2));
    return parts;
  };
  node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
      .compute_streams = compute_streams_, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node_->Open());
  const std::uint64_t fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();
  llm_ = std::make_unique<rt::Llm>(*node_, entry_, Settings(/*speculate=*/true), roles_, 0,
                                   std::move(hybrid_build));
  ASSERT_TRUE(llm_->Setup());
  ASSERT_TRUE(
      node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
  ASSERT_TRUE(node_->Start(Bytes(fixed + (128 * kExtent))));
  ASSERT_TRUE(llm_->Register());
  node_->Run();
  ASSERT_TRUE(llm_->Bind());

  // Hybrid MTP (max_depth = 3, history_depth = 15): verify_rows_ == 16 while
  // drafter_verify_rows_ == 4, keeping high_kept_shallow active!
  EXPECT_EQ(llm_->verify_rows(), 16U);
  EXPECT_EQ(llm_->drafter_verify_rows(), 4U);

  // JudgedDrafts clamps padded filler rows for both pure-history and hybrid waves.
  rt::LlmTestAccess::SetHybridProposalStateForTest(*llm_, 0U, /*draft_count=*/0U,
                                                   /*history_given=*/12U);
  EXPECT_EQ(rt::LlmTestAccess::JudgedDrafts(*llm_, 0U, 16U), 12U);

  rt::LlmTestAccess::SetHybridProposalStateForTest(*llm_, 0U, /*draft_count=*/3U,
                                                   /*history_given=*/4U);
  EXPECT_EQ(rt::LlmTestAccess::JudgedDrafts(*llm_, 0U, 16U), 7U);

  rt::LlmTestAccess::SetHybridProposalStateForTest(*llm_, 0U, /*draft_count=*/0U,
                                                   /*history_given=*/0U);
  EXPECT_EQ(rt::LlmTestAccess::JudgedDrafts(*llm_, 0U, 4U), 3U);

  // Run enough speculative waves to exceed CalibrationSamples::kFewSamples:
  // with drafter_verify_rows_ == 4 (<= 4) and high acceptance (kept >= 1.8),
  // high_kept_shallow must suppress spurious plain-wave exploration!
  Open({&BranchAt(0)});
  const std::vector<std::int32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt, 0, head, reused));
  rt::GenerateOptions opts;
  opts.max_tokens = 40;
  opts.stop = false;
  rt::Generation out;
  ASSERT_TRUE(BranchAt(0).Generate(head, opts, out));
  EXPECT_EQ(out.tokens.size(), 40U);
  EXPECT_EQ(rt::LlmTestAccess::PlainWaveSeconds(*llm_, 1U), 0.0);
  EXPECT_GT(llm_->counts().speculative_units, 0U);
  Close();
}

TEST_F(EngineLlmTest, VerifyBucketCostsPersistAcrossModelRestart) {
  StartHistoryOnly();
  auto* spec = rt::LlmTestAccess::Speculative(*llm_);
  ASSERT_NE(spec, nullptr);
  spec->ObserveVerifyOnlyCost(1U, 128U, 0U, 30.0);
  spec->ObserveVerifyOnlyCost(1U, 128U, 3U, 126.0);
  spec->ObserveVerifyOnlyCost(1U, 128U, 7U, 252.0);
  spec->ObserveVerifyOnlyCost(1U, 128U, 15U, 483.0);
  ASSERT_TRUE(spec->verify_buckets().IsObserved(1U, 0U, 2U));
  rt::LlmTestAccess::PersistRuntimeTuning(*llm_);

  Stop();
  StartHistoryOnly();
  auto* spec2 = rt::LlmTestAccess::Speculative(*llm_);
  ASSERT_NE(spec2, nullptr);
  EXPECT_TRUE(spec2->verify_buckets().IsObserved(1U, 0U, 0U));
  EXPECT_TRUE(spec2->verify_buckets().IsObserved(1U, 0U, 2U));
  EXPECT_TRUE(spec2->verify_buckets().IsObserved(1U, 0U, 3U));
  EXPECT_TRUE(spec2->verify_buckets().IsObserved(1U, 0U, 4U));
  EXPECT_NEAR(spec2->verify_buckets().EstimateMs(1U, 0U, 2U), 126.0, 1e-4);
  EXPECT_NEAR(spec2->verify_buckets().EstimateMs(1U, 0U, 3U), 252.0, 1e-4);
  EXPECT_NEAR(spec2->verify_buckets().EstimateMs(1U, 0U, 4U), 483.0, 1e-4);
}

TEST_F(EngineLlmTest, PrewarmLongContextCoversDecode8kReadBucketAndVerifyWidths) {
  context_rows_ = 16384;
  auto base_build = Build(/*drafters=*/true);
  auto long_build =
      [base = std::move(base_build)](
          const rt::ModelSettings& settings) -> std::expected<rt::LlmBuildParts, std::string> {
    auto parts = base(settings);
    if (!parts) return parts;
    parts->mode.drafters.resize(1);
    parts->mode.drafters[0].max_depth = 3;
    parts->mode.drafters[0].adaptive_verify = true;
    parts->mode.history_depth = 15;
    parts->mode.adaptive_history = true;
    parts->config.max_verify_rows = 16;
    parts->config.slots.read_buckets = 4;
    for (auto& st : parts->config.slots.stages) {
      st.layout.context = 16384;
    }
    parts->config.setup_shapes.clear();
    parts->config.setup_shapes.push_back(
        Wide(0, pl::Phase::kVerify, 16, 256, /*context=*/16384, /*slots=*/1));
    return parts;
  };
  auto settings = Settings(/*speculate=*/true);
  settings.context.value = 16384;
  settings.max_slots.value = 1;
  node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
      .compute_streams = compute_streams_, .slots = 1, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node_->Open());
  const std::uint64_t fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();
  llm_ = std::make_unique<rt::Llm>(*node_, entry_, settings, roles_, 0, std::move(long_build));
  ASSERT_TRUE(llm_->Setup());
  ASSERT_TRUE(
      node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
  ASSERT_TRUE(node_->Start(Bytes(fixed + (512 * kExtent))));
  ASSERT_TRUE(llm_->Register());
  node_->Run();
  ASSERT_TRUE(llm_->Bind());

  ASSERT_TRUE(llm_->Prewarm());

  // decode_8k runs at past in (8192, 8192 + 256], which with align=256 and
  // read_buckets=4 maps to read_cells == 10240 for both stage 0 and stage 1.
  bool saw_decode_10k = false;
  bool saw_draft_10k = false;
  bool saw_draft_8k = false;
  std::set<std::uint32_t> verify_10k_rows;
  auto* runner = rt::LlmTestAccess::Runner(*llm_);
  ASSERT_NE(runner, nullptr);
  runner->plans().ForEach([&](const en::ModelRunner::Plans::Entry& entry) {
    const pl::StepShape& s = entry.key.shape;
    if (s.segments.size() != 1U) return;
    const std::uint32_t rc = s.segments[0].read_cells;
    if (s.stage == 0 && s.phase == pl::Phase::kDecode && rc == 10240U) saw_decode_10k = true;
    if (s.stage == 1 && s.phase == pl::Phase::kDraft) {
      if (rc == 10240U) saw_draft_10k = true;
      if (rc == 8192U) saw_draft_8k = true;
    }
    if (s.stage == 0 && s.phase == pl::Phase::kVerify && rc == 10240U) {
      verify_10k_rows.insert(s.segments[0].rows);
    }
  });
  EXPECT_TRUE(saw_decode_10k);
  EXPECT_TRUE(saw_draft_10k);
  // Wave 4F-1 also prewarms the below-8K bucket (below_past = 8192 - 256 -> 8192)
  // when align0 < 8192 so ~8K prompts avoid cold lowering on both sides of 8192.
  EXPECT_TRUE(saw_draft_8k);
  for (const std::uint32_t r : {1U, 2U, 3U, 4U, 8U, 16U}) {
    EXPECT_TRUE(verify_10k_rows.contains(r)) << "missing 10240-bucket kVerify rows=" << r;
  }
}

TEST_F(EngineLlmTest, WidthZeroSpeculativeSamplingKeyAndRefusalPrefixConsistency) {
  slot_count_ = 1;
  auto make_spec_build = [this]() {
    auto base_build = Build(/*drafters=*/true);
    return [base = std::move(base_build)](
               const rt::ModelSettings& settings) -> std::expected<rt::LlmBuildParts, std::string> {
      auto parts = base(settings);
      if (!parts) return parts;
      parts->mode.drafters.resize(1);
      parts->mode.drafters[0].adaptive_verify = true;
      parts->mode.history_depth = 0;
      parts->mode.adaptive_history = false;
      return parts;
    };
  };

  const auto prompt = Prompt(16, 3);
  const llmp::execution::SamplingParams sampling_params{
      .temperature = 1.0F, .top_k = 8, .top_p = 1.0F, .min_p = 0.0F};

  // 1. Plain decode reference (speculate = false) with host sampling.
  rt::Generation plain_out;
  {
    Start(/*drafters=*/false, /*speculate=*/false);
    source_->options().transform_logits = [](pl::Phase, std::int32_t, std::int32_t,
                                             std::span<float> row) {
      std::ranges::fill(row, -100.0F);
      for (std::size_t t = 1; t <= 6 && t < row.size(); ++t) row[t] = 1.0F;
    };
    Open({&BranchAt(0)});
    ASSERT_TRUE(BranchAt(0).Clear().has_value());
    std::vector<float> head;
    std::uint32_t reused = 0;
    ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt, 0, head, reused, {}, nullptr, /*fresh=*/true));
    rt::GenerateOptions options;
    options.max_tokens = 20;
    options.stop = false;
    options.keep_logits = true;  // forces host-side sampling
    options.seed = 4242;
    options.sampling = sampling_params;
    ASSERT_TRUE(BranchAt(0).Generate(head, options, plain_out));
    ASSERT_EQ(plain_out.tokens.size(), 20U);
    Stop();
  }

  // 2. Adaptive-verify speculative decode where the drafter always disagrees
  // (proposing token 7, which has logit -100 in target), driving VerifyWidthSelector
  // to width == 0 (plain_decode_wave). Sampled tokens must match plain decode
  // bit-for-bit across every step including width-0 steps.
  {
    auto settings = Settings(/*speculate=*/true);
    settings.max_slots.value = 1;
    node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
        .compute_streams = compute_streams_, .slots = 1, .copy_lane = true, .slot_bytes = kExtent});
    ASSERT_TRUE(node_->Open());
    const std::uint64_t fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();
    llm_ = std::make_unique<rt::Llm>(*node_, entry_, settings, roles_, 0, make_spec_build());
    auto set = llm_->Setup();
    ASSERT_TRUE(set) << Why(set);
    ASSERT_TRUE(
        node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
    ASSERT_TRUE(node_->Start(Bytes(fixed + (128 * kExtent))));
    ASSERT_TRUE(llm_->Register());
    node_->Run();
    ASSERT_TRUE(llm_->Bind());

    bool saw_width_zero_decode = false;
    std::optional<std::int32_t> inject_nan_at_pos;
    source_->options().transform_logits = [&](pl::Phase phase, std::int32_t, std::int32_t pos,
                                              std::span<float> row) {
      std::ranges::fill(row, -100.0F);
      if (phase == pl::Phase::kDraft) {
        if (row.size() > 7) row[7] = 20.0F;
        return;
      }
      if (phase == pl::Phase::kDecode) {
        saw_width_zero_decode = true;
        if (inject_nan_at_pos && pos == *inject_nan_at_pos) {
          row[0] = std::numeric_limits<float>::quiet_NaN();
          return;
        }
      }
      for (std::size_t t = 1; t <= 6 && t < row.size(); ++t) row[t] = 1.0F;
    };

    Open({&BranchAt(0)});
    ASSERT_TRUE(BranchAt(0).Clear().has_value());
    std::vector<float> head;
    std::uint32_t reused = 0;
    ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt, 0, head, reused, {}, nullptr, /*fresh=*/true));
    rt::GenerateOptions options;
    options.max_tokens = 20;
    options.stop = false;
    options.keep_logits = true;  // forces host-side judge sampling
    options.seed = 4242;
    options.sampling = sampling_params;
    rt::Generation spec_out;
    ASSERT_TRUE(BranchAt(0).Generate(head, options, spec_out));
    EXPECT_TRUE(saw_width_zero_decode);
    EXPECT_EQ(spec_out.tokens, plain_out.tokens);

    // 3. Now trigger a judge refusal (NaN logits) on a width-0 plain_decode_wave
    // step. Because RunWave(..., advance=true) already consumed the anchor into
    // KV/state, session cleanup must publish the history through the consumed
    // anchor so branch history length equals runner slot position (no stale prefix).
    auto* runner = rt::LlmTestAccess::Runner(*llm_);
    ASSERT_NE(runner, nullptr);
    const std::uint32_t next_pos = runner->slots().positions(0);
    inject_nan_at_pos = static_cast<std::int32_t>(next_pos);
    saw_width_zero_decode = false;
    rt::Generation failed_out;
    const auto status = BranchAt(0).Generate(head, options, failed_out);
    EXPECT_FALSE(status.has_value());
    EXPECT_TRUE(saw_width_zero_decode);
    EXPECT_EQ(runner->slots().positions(0), next_pos + 1U);
    EXPECT_EQ(BranchAt(0).history().size(), runner->slots().positions(0));
  }
}

TEST_F(EngineLlmTest, PrewarmOrdersAllGreedyVerifyPlansBeforeSampledAndIncludesBlockCompactCap) {
  slot_count_ = 4;
  native_outputs_ = true;
  retained_rows_ = true;
  device_sampling_ = true;

  node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
      .compute_streams = compute_streams_, .slots = 4, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node_->Open());
  const std::uint64_t fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();

  auto build =
      [this](const rt::ModelSettings& settings) -> std::expected<rt::LlmBuildParts, std::string> {
    auto parts = Build(/*drafters=*/true)(settings);
    if (!parts) return parts;
    for (auto& d : parts->mode.drafters) {
      d.shape = en::DrafterSpec::Shape::kBlock;
      d.adaptive_verify = true;
      d.max_depth = 7;
    }
    return parts;
  };
  llm_ = std::make_unique<rt::Llm>(*node_, entry_, Settings(true), roles_, 0, std::move(build));
  ASSERT_TRUE(llm_->Setup());
  ASSERT_TRUE(
      node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
  ASSERT_TRUE(node_->Start(Bytes(fixed + (512 * kExtent))));
  ASSERT_TRUE(llm_->Register());
  node_->Run();
  ASSERT_TRUE(llm_->Bind());

  const std::size_t built_before = source_->built().size();
  ASSERT_TRUE(llm_->Prewarm());
  const auto prewarm_built = std::span(source_->built()).subspan(built_before);

  std::optional<std::size_t> first_sampled_verify_idx;
  bool saw_c2_cap_rows8 = false;
  bool saw_c4_cap_rows8 = false;
  for (std::size_t i = 0; i < prewarm_built.size(); ++i) {
    const auto& shape = prewarm_built[i].shape;
    if (shape.phase != pl::Phase::kVerify || shape.segments.empty()) continue;
    const bool any_sampled =
        std::ranges::any_of(shape.segments, [](const auto& seg) { return seg.sampled; });
    if (any_sampled) {
      if (!first_sampled_verify_idx.has_value()) {
        first_sampled_verify_idx = i;
      }
    } else {
      // Every greedy kVerify shape must appear before ANY sampled kVerify shape.
      EXPECT_FALSE(first_sampled_verify_idx.has_value())
          << "greedy kVerify built at index " << i << " after sampled kVerify at "
          << *first_sampled_verify_idx;
      const bool uniform_rows8 =
          std::ranges::all_of(shape.segments, [](const auto& seg) { return seg.rows == 8U; });
      if (uniform_rows8 && shape.segments.size() == 2U) saw_c2_cap_rows8 = true;
      if (uniform_rows8 && shape.segments.size() == 4U) saw_c4_cap_rows8 = true;
    }
  }
  EXPECT_TRUE(first_sampled_verify_idx.has_value());
  EXPECT_TRUE(saw_c2_cap_rows8);
  EXPECT_TRUE(saw_c4_cap_rows8);
}

TEST_F(EngineLlmTest, PrewarmDeepBlockDrafterIncludesCompactCapAcrossWavesAndLongContext) {
  slot_count_ = 4;
  context_rows_ = 16384;
  native_outputs_ = true;
  retained_rows_ = true;
  device_sampling_ = true;

  node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
      .compute_streams = compute_streams_, .slots = 4, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node_->Open());
  const std::uint64_t fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();

  auto build =
      [this](const rt::ModelSettings& settings) -> std::expected<rt::LlmBuildParts, std::string> {
    auto parts = Build(/*drafters=*/true)(settings);
    if (!parts) return parts;
    parts->config.max_verify_rows = 16;
    for (auto& shape : parts->config.setup_shapes) {
      if (shape.phase == pl::Phase::kVerify && shape.stage == 0U && !shape.segments.empty()) {
        const bool g = shape.segments.front().greedy;
        const bool samp = shape.segments.front().sampled;
        shape = Wide(0, pl::Phase::kVerify, 16, 256, context_rows_, slot_count_);
        for (auto& seg : shape.segments) {
          seg.greedy = g;
          seg.sampled = samp;
        }
      }
    }
    for (auto& d : parts->mode.drafters) {
      d.shape = en::DrafterSpec::Shape::kBlock;
      d.adaptive = false;
      d.adaptive_verify = true;
      d.max_depth = 15;
    }
    return parts;
  };
  llm_ = std::make_unique<rt::Llm>(*node_, entry_, Settings(true), roles_, 0, std::move(build));
  auto setup = llm_->Setup();
  ASSERT_TRUE(setup) << Why(setup);
  ASSERT_TRUE(
      node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
  ASSERT_TRUE(node_->Start(Bytes(fixed + (512 * kExtent))));
  ASSERT_TRUE(llm_->Register());
  node_->Run();
  ASSERT_TRUE(llm_->Bind());

  const std::size_t built_before = source_->built().size();
  ASSERT_TRUE(llm_->Prewarm());
  const auto prewarm_built = std::span(source_->built()).subspan(built_before);

  std::optional<std::size_t> first_sampled_verify_idx;
  bool saw_c1_rows16 = false;
  bool saw_c1_rows8 = false;
  bool saw_c1_rows6 = false;
  bool saw_c1_draft_b5 = false;
  bool saw_c2_rows8 = false;
  bool saw_c3_verify = false;
  bool saw_c3_draft = false;
  bool saw_c4_rows8 = false;
  bool saw_8k_rows8 = false;
  bool saw_8k_rows6 = false;
  for (std::size_t i = 0; i < prewarm_built.size(); ++i) {
    const auto& shape = prewarm_built[i].shape;
    if (shape.segments.empty()) continue;
    if (shape.phase == pl::Phase::kDraft) {
      if (shape.segments.size() == 1U && shape.segments[0].outputs == 5U) saw_c1_draft_b5 = true;
      if (shape.segments.size() == 3U) saw_c3_draft = true;
      continue;
    }
    if (shape.phase != pl::Phase::kVerify) continue;
    const bool any_sampled =
        std::ranges::any_of(shape.segments, [](const auto& seg) { return seg.sampled; });
    if (any_sampled) {
      if (!first_sampled_verify_idx.has_value()) {
        first_sampled_verify_idx = i;
      }
      continue;
    }
    EXPECT_FALSE(first_sampled_verify_idx.has_value());
    const bool uniform_rows8 =
        std::ranges::all_of(shape.segments, [](const auto& seg) { return seg.rows == 8U; });
    if (shape.segments.size() == 1U && shape.segments[0].rows == 16U) saw_c1_rows16 = true;
    if (shape.segments.size() == 1U && shape.segments[0].rows == 6U) {
      saw_c1_rows6 = true;
      if (shape.segments[0].past >= 8192U) saw_8k_rows6 = true;
    }
    if (shape.segments.size() == 1U && shape.segments[0].rows == 8U) {
      saw_c1_rows8 = true;
      if (shape.segments[0].past >= 8192U) saw_8k_rows8 = true;
    }
    if (uniform_rows8 && shape.segments.size() == 2U) saw_c2_rows8 = true;
    if (shape.segments.size() == 3U) saw_c3_verify = true;
    if (uniform_rows8 && shape.segments.size() == 4U) saw_c4_rows8 = true;
  }
  EXPECT_TRUE(first_sampled_verify_idx.has_value());
  EXPECT_TRUE(saw_c1_rows16);
  EXPECT_TRUE(saw_c1_rows8);
  EXPECT_TRUE(saw_c1_rows6);
  EXPECT_TRUE(saw_c1_draft_b5);
  EXPECT_TRUE(saw_c2_rows8);
  EXPECT_TRUE(saw_c3_verify);
  EXPECT_TRUE(saw_c3_draft);
  EXPECT_TRUE(saw_c4_rows8);
  EXPECT_TRUE(saw_8k_rows8);
  EXPECT_TRUE(saw_8k_rows6);
}

TEST_F(EngineLlmTest, PrewarmMoeBlockDrafterCoversDrainCombosAndDropsUnusedBuckets) {
  slot_count_ = 4;
  context_rows_ = 16384;
  native_outputs_ = true;
  retained_rows_ = true;
  device_sampling_ = false;

  node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
      .compute_streams = compute_streams_, .slots = 4, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node_->Open());
  const std::uint64_t fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();

  auto build =
      [this](const rt::ModelSettings& settings) -> std::expected<rt::LlmBuildParts, std::string> {
    auto parts = Build(/*drafters=*/true)(settings);
    if (!parts) return parts;
    parts->config.max_verify_rows = 8;
    parts->mode.is_moe = true;
    for (auto& shape : parts->config.setup_shapes) {
      if (shape.phase == pl::Phase::kVerify && shape.stage == 0U && !shape.segments.empty()) {
        const bool g = shape.segments.front().greedy;
        const bool samp = shape.segments.front().sampled;
        shape = Wide(0, pl::Phase::kVerify, 8, 256, context_rows_, slot_count_);
        for (auto& seg : shape.segments) {
          seg.greedy = g;
          seg.sampled = samp;
        }
      }
    }
    for (auto& d : parts->mode.drafters) {
      d.shape = en::DrafterSpec::Shape::kBlock;
      d.adaptive = false;
      d.adaptive_verify = true;
      d.max_depth = 7;
    }
    return parts;
  };
  llm_ = std::make_unique<rt::Llm>(*node_, entry_, Settings(true), roles_, 0, std::move(build));
  auto setup = llm_->Setup();
  ASSERT_TRUE(setup) << Why(setup);
  ASSERT_TRUE(
      node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
  ASSERT_TRUE(node_->Start(Bytes(fixed + (512 * kExtent))));
  ASSERT_TRUE(llm_->Register());
  node_->Run();
  ASSERT_TRUE(llm_->Bind());

  const std::size_t built_before = source_->built().size();
  ASSERT_TRUE(llm_->Prewarm());
  const auto prewarm_built = std::span(source_->built()).subspan(built_before);

  bool saw_noncontig_c2_verify = false;
  bool saw_noncontig_c2_draft = false;
  bool saw_noncontig_c2_verify_b3 = false;
  bool saw_noncontig_c3_verify = false;
  bool saw_noncontig_c3_draft = false;
  bool saw_slot3_c1_draft_b5 = false;
  bool saw_slot3_c1_verify_b5 = false;
  bool saw_c4_verify_b3 = false;
  for (const auto& built : prewarm_built) {
    const auto& shape = built.shape;
    if (shape.segments.empty()) continue;
    const std::size_t w = shape.segments.size();
    if (shape.phase == pl::Phase::kDraft) {
      const std::uint32_t b = shape.segments[0].outputs;
      if (w == 1U) {
        EXPECT_LE(b, shape.segments[0].past >= 8192U ? 3U : 5U);
        if (shape.segments[0].slot == 3U && b == 5U && shape.segments[0].past < 8192U) {
          saw_slot3_c1_draft_b5 = true;
        }
      } else if (w == 2U) {
        EXPECT_LE(b, 3U);
        if (shape.segments[0].slot == 1U && shape.segments[1].slot == 3U && b == 3U) {
          saw_noncontig_c2_draft = true;
        }
      } else if (w == 3U) {
        EXPECT_LE(b, 2U);
        if (shape.segments[0].slot == 0U && shape.segments[1].slot == 2U &&
            shape.segments[2].slot == 3U && b == 2U) {
          saw_noncontig_c3_draft = true;
        }
      } else if (w == 4U) {
        EXPECT_LE(b, 3U);
      }
    } else if (shape.phase == pl::Phase::kVerify) {
      const std::uint32_t rows = shape.segments[0].rows;
      if (w == 1U) {
        EXPECT_LE(rows, shape.segments[0].past >= 8192U ? 4U : 6U);
        if (shape.segments[0].slot == 3U && rows == 6U && shape.segments[0].past < 8192U) {
          saw_slot3_c1_verify_b5 = true;
        }
      } else if (w == 2U) {
        EXPECT_LE(rows, 4U);
        if (shape.segments[0].slot == 1U && shape.segments[1].slot == 3U && rows == 3U) {
          saw_noncontig_c2_verify = true;
        }
        if (shape.segments[0].slot == 1U && shape.segments[1].slot == 3U && rows == 4U) {
          saw_noncontig_c2_verify_b3 = true;
        }
      } else if (w == 3U) {
        EXPECT_LE(rows, 3U);
        if (shape.segments[0].slot == 0U && shape.segments[1].slot == 2U &&
            shape.segments[2].slot == 3U && rows == 3U) {
          saw_noncontig_c3_verify = true;
        }
      } else if (w == 4U) {
        EXPECT_LE(rows, 4U);
        if (rows == 4U) saw_c4_verify_b3 = true;
      }
    }
  }
  EXPECT_TRUE(saw_slot3_c1_draft_b5);
  EXPECT_TRUE(saw_slot3_c1_verify_b5);
  EXPECT_TRUE(saw_noncontig_c2_draft);
  EXPECT_TRUE(saw_noncontig_c2_verify);
  EXPECT_TRUE(saw_noncontig_c2_verify_b3);
  EXPECT_TRUE(saw_noncontig_c3_draft);
  EXPECT_TRUE(saw_noncontig_c3_verify);
  EXPECT_TRUE(saw_c4_verify_b3);
}

TEST_F(EngineLlmTest, PrewarmMoeBlockDrafterKeepsC1HistoryVerifyAcrossAllSlots) {
  slot_count_ = 4;
  context_rows_ = 16384;
  native_outputs_ = true;
  retained_rows_ = true;
  device_sampling_ = false;

  node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
      .compute_streams = compute_streams_, .slots = 4, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node_->Open());
  const std::uint64_t fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();

  auto build =
      [this](const rt::ModelSettings& settings) -> std::expected<rt::LlmBuildParts, std::string> {
    auto parts = Build(/*drafters=*/true)(settings);
    if (!parts) return parts;
    parts->config.max_verify_rows = 16;
    parts->mode.is_moe = true;
    parts->mode.history_depth = 15;
    for (auto& shape : parts->config.setup_shapes) {
      if (shape.phase == pl::Phase::kVerify && shape.stage == 0U && !shape.segments.empty()) {
        const bool g = shape.segments.front().greedy;
        const bool samp = shape.segments.front().sampled;
        shape = Wide(0, pl::Phase::kVerify, 16, 256, context_rows_, slot_count_);
        for (auto& seg : shape.segments) {
          seg.greedy = g;
          seg.sampled = samp;
        }
      }
    }
    for (auto& d : parts->mode.drafters) {
      d.shape = en::DrafterSpec::Shape::kBlock;
      d.adaptive = false;
      d.adaptive_verify = true;
      d.max_depth = 7;
    }
    return parts;
  };
  llm_ = std::make_unique<rt::Llm>(*node_, entry_, Settings(true), roles_, 0, std::move(build));
  auto setup = llm_->Setup();
  ASSERT_TRUE(setup) << Why(setup);
  ASSERT_TRUE(
      node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
  ASSERT_TRUE(node_->Start(Bytes(fixed + (512 * kExtent))));
  ASSERT_TRUE(llm_->Register());
  node_->Run();
  ASSERT_TRUE(llm_->Bind());

  const std::size_t built_before = source_->built().size();
  ASSERT_TRUE(llm_->Prewarm());
  const auto prewarm_built = std::span(source_->built()).subspan(built_before);

  bool saw_slot0_short_rows16 = false;
  bool saw_slot0_8k_rows16 = false;
  bool saw_slot3_short_rows16 = false;
  bool saw_slot3_8k_rows8 = false;
  bool saw_slot3_8k_rows16 = false;
  for (const auto& built : prewarm_built) {
    const auto& shape = built.shape;
    if (shape.phase != pl::Phase::kVerify || shape.segments.size() != 1U) continue;
    const auto& seg = shape.segments[0];
    if (seg.slot == 0U && seg.rows == 16U && seg.past < 8192U) saw_slot0_short_rows16 = true;
    if (seg.slot == 0U && seg.rows == 16U && seg.past >= 8192U) saw_slot0_8k_rows16 = true;
    if (seg.slot == 3U && seg.rows == 16U && seg.past < 8192U) saw_slot3_short_rows16 = true;
    if (seg.slot == 3U && seg.rows == 8U && seg.past >= 8192U) saw_slot3_8k_rows8 = true;
    if (seg.slot == 3U && seg.rows == 16U && seg.past >= 8192U) saw_slot3_8k_rows16 = true;
  }
  EXPECT_TRUE(saw_slot0_short_rows16);
  EXPECT_TRUE(saw_slot0_8k_rows16);
  EXPECT_TRUE(saw_slot3_short_rows16);
  EXPECT_TRUE(saw_slot3_8k_rows8);
  EXPECT_TRUE(saw_slot3_8k_rows16);
}

TEST_F(EngineLlmTest, CrossHistoryLivePublishFiresAt32GeneratedTokens) {
  slot_count_ = 2;
  StartHistoryOnly();
  llmp::execution::CrossHistoryPool pool;
  llm_->set_cross_history_pool(&pool);

  const std::string scope = "live-publish-stride-32";
  Open({&BranchAt(0), &BranchAt(1)});
  BranchAt(0).set_principal_scope(scope);
  BranchAt(1).set_principal_scope(scope);

  const std::vector<std::int32_t> prompt_a{41, 42, 43, 44, 45, 46};
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(BranchAt(0).PreparePrompt(prompt_a, 0, head, reused));

  std::vector<std::int32_t> generated;
  bool checked_before_stride = false;
  bool saw_hit_before_stride = false;
  bool saw_live_generated_hit = false;
  rt::GenerateOptions opts;
  opts.max_tokens = 48;
  opts.stop = false;
  opts.principal_scope = scope;
  opts.on_tokens = [&](std::span<const std::int32_t> chunk) -> bool {
    generated.insert(generated.end(), chunk.begin(), chunk.end());
    if (!checked_before_stride && generated.size() >= 16U && generated.size() < 32U) {
      checked_before_stride = true;
      for (std::size_t off = 0; off + 10U <= generated.size(); ++off) {
        const std::vector<std::int32_t> query(
            generated.begin() + static_cast<std::ptrdiff_t>(off),
            generated.begin() + static_cast<std::ptrdiff_t>(off + 6));
        const auto hit = rt::LlmTestAccess::HistoryProposalsMatch(*llm_, BranchAt(1), {}, query, 4);
        if (hit.source == llmp::execution::ProposalSource::kCrossHistory && !hit.tokens.empty()) {
          saw_hit_before_stride = true;
          break;
        }
      }
    }
    if (!saw_live_generated_hit && generated.size() >= 36U) {
      // Tokens generated before stride 32 must already be published live into
      // CrossHistoryPool (kLiveCrossPublishStride = 32) before Finish() runs.
      // Scan across the published prefix to avoid any boundary/stop token.
      for (std::size_t off = 0; off + 10U <= 32U; ++off) {
        const std::vector<std::int32_t> query(
            generated.begin() + static_cast<std::ptrdiff_t>(off),
            generated.begin() + static_cast<std::ptrdiff_t>(off + 6));
        const auto hit = rt::LlmTestAccess::HistoryProposalsMatch(*llm_, BranchAt(1), {}, query, 4);
        if (hit.source == llmp::execution::ProposalSource::kCrossHistory && !hit.tokens.empty()) {
          saw_live_generated_hit = true;
          break;
        }
      }
    }
    return true;
  };
  rt::Generation out;
  ASSERT_TRUE(BranchAt(0).Generate(head, opts, out));
  EXPECT_TRUE(checked_before_stride);
  EXPECT_FALSE(saw_hit_before_stride);
  EXPECT_TRUE(saw_live_generated_hit);

  Close();
  llm_->set_cross_history_pool(nullptr);
}

}  // namespace
