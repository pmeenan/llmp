// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/turn_reuse.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "chat/chat.h"
#include "chat/jinja.h"
#include "runtime/prefill.h"
#include "runtime/prefix_key.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/unicode.h"
#include "tokenizer_fixtures.h"

namespace {
namespace rt = llmp::runtime;
namespace ch = llmp::chat;
namespace tok = llmp::tokenizer;
using Clock = std::chrono::steady_clock;

TEST(TurnReuseTest, CheckpointBudgetCountsHeldFilesAndCannotWrap) {
  EXPECT_TRUE(rt::TurnCheckpointFits(100, 20, 50, 30));
  EXPECT_FALSE(rt::TurnCheckpointFits(100, 20, 50, 31));
  EXPECT_FALSE(rt::TurnCheckpointFits(0, 0, 0, 4096));
  EXPECT_FALSE(rt::TurnCheckpointFits(100, 101, 0, 0));
  const auto most = std::numeric_limits<std::uint64_t>::max();
  EXPECT_TRUE(rt::TurnCheckpointFits(most, most - 2, 1, 1));
  EXPECT_FALSE(rt::TurnCheckpointFits(most, most - 2, 1, 2));
  EXPECT_FALSE(rt::TurnCheckpointFits(most, most, most, 2));
  EXPECT_FALSE(rt::TurnCheckpointFits(100, 0, most, most));
}

TEST(TurnReuseTest, CheckpointDeletionCountsStateSpilledByItsKeptRecordUpdate) {
  std::uint64_t spilled = 0, checkpoints = 80;
  std::size_t attempts = 0;
  const bool fits = rt::TrimTurnCheckpointBudget(
      100, 30, [&] { return spilled; }, [&] { return checkpoints; },
      [&] {
        if (++attempts != 1) return false;  // the remaining files are held
        checkpoints -= 20;
        // Rewriting the kept record needs token storage. Its synchronous
        // reclaim spills another conversation before deletion returns.
        spilled += 30;
        return true;
      });
  EXPECT_FALSE(fits);  // 30 spilled + 60 held checkpoints + 30 incoming
  EXPECT_EQ(attempts, 2U);
}

TEST(TurnReuseTest, CheckpointDeletionCountsFilesRemovedByANestedTrim) {
  std::uint64_t checkpoints = 80;
  std::size_t attempts = 0;
  const bool fits = rt::TrimTurnCheckpointBudget(
      100, 70, [] { return 0; }, [&] { return checkpoints; },
      [&] {
        ++attempts;
        if (attempts != 1) return false;
        checkpoints -= 20;
        // A nested reclaim also removes other optional checkpoint files.
        checkpoints -= 40;
        return true;
      });
  EXPECT_TRUE(fits);
  EXPECT_EQ(attempts, 1U);  // no unnecessary second deletion/refusal
  EXPECT_EQ(checkpoints, 20U);
}

TEST(TurnReuseTest, SelectsTheNearestCheckpointInsideTheExactCommonPrefix) {
  const std::array<std::int32_t, 6> old = {1, 2, 3, 4, 5, 6};
  const std::array<std::int32_t, 6> changed = {1, 2, 3, 9, 5, 6};
  EXPECT_EQ(rt::CommonPrefix(old, changed), 3);
  const auto now = Clock::now();
  const std::array<rt::TurnBoundary, 2> boundaries = {
      rt::TurnBoundary{.position = 2, .created = now},
      rt::TurnBoundary{.position = 5, .created = now}};
  EXPECT_EQ(rt::MatchingTurnBoundary(boundaries, 3, changed.size(), now), 0);
  EXPECT_EQ(rt::MatchingTurnBoundary(boundaries, 6, old.size(), now), 1);
  EXPECT_FALSE(rt::MatchingTurnBoundary(boundaries, 1, changed.size(), now));
}

TEST(TurnReuseTest, DefaultRetentionKeepsAnIdleWeekendButExpiresAtSevenDays) {
  const auto created = Clock::time_point{} + std::chrono::hours(1);
  const std::array boundaries = {rt::TurnBoundary{.position = 2, .created = created}};
  EXPECT_EQ(rt::MatchingTurnBoundary(boundaries, 3, 4, created + std::chrono::hours(72)), 0);
  EXPECT_EQ(rt::MatchingTurnBoundary(
                boundaries, 3, 4, created + std::chrono::hours(168) - std::chrono::nanoseconds(1)),
            0);
  // Looking up a checkpoint does not renew its lifetime.
  EXPECT_FALSE(rt::MatchingTurnBoundary(boundaries, 3, 4, created + std::chrono::hours(168)));
  EXPECT_FALSE(rt::MatchingTurnBoundary(boundaries, 3, 4, created + std::chrono::hours(169)));
}

TEST(TurnReuseTest, ExpiredBoundariesAndPromptEndsCannotSupplyMissingLogits) {
  const auto now = Clock::now();
  const std::array<rt::TurnBoundary, 2> boundaries = {
      rt::TurnBoundary{.position = 2, .created = now - rt::kTurnCheckpointRetention},
      rt::TurnBoundary{.position = 5, .created = now}};
  EXPECT_FALSE(rt::MatchingTurnBoundary(boundaries, 6, 5, now));
  EXPECT_EQ(rt::MatchingTurnBoundary(boundaries, 6, 6, now), 1);
  auto recent = boundaries;
  recent[0].created += std::chrono::nanoseconds(1);
  EXPECT_EQ(rt::MatchingTurnBoundary(recent, 6, 5, now), 0);
  recent[0].created = now + std::chrono::nanoseconds(1);
  EXPECT_FALSE(rt::MatchingTurnBoundary(recent, 3, 6, now));
}

TEST(TurnReuseTest, StableRendererBoundarySurvivesRemovalOfAssistantReasoning) {
  for (const auto render : {ch::RenderDeepSeekV4, ch::RenderDeepSeekV4ChatV2, ch::RenderQwen38}) {
    ch::Conversation first;
    first.enable_thinking = true;
    first.messages.push_back({.role = ch::Role::kUser,
                              .content = "Inspect this code.",
                              .reasoning_content = {},
                              .tool_calls = {}});
    auto before = render(first);
    ASSERT_TRUE(before);
    std::size_t stable = 0;
    for (const ch::Boundary& boundary : before->boundaries) {
      if (boundary.kind == ch::BoundaryKind::kGenerationPrompt) {
        stable = boundary.offset;
      }
    }
    ASSERT_GT(stable, 0);
    ASSERT_LT(stable, before->text.size());
    bool marked = false;
    for (const auto& special : before->specials) {
      marked = marked || special.offset == stable;
    }
    EXPECT_TRUE(marked);
    auto second = first;
    second.messages.push_back({.role = ch::Role::kAssistant,
                               .content = "The function is correct.",
                               .reasoning_content = {},
                               .tool_calls = {}});
    second.messages.push_back({.role = ch::Role::kUser,
                               .content = "Now add error handling.",
                               .reasoning_content = {},
                               .tool_calls = {}});
    auto after = render(second);
    ASSERT_TRUE(after);
    EXPECT_EQ(before->text.substr(0, stable), after->text.substr(0, stable));
    // The assistant's empty reasoning acquires a closing marker; Qwen's
    // adjacent newlines may also merge into another token at this opening.
    EXPECT_EQ(before->text.substr(stable).find("</think>"), std::string::npos);
    EXPECT_NE(after->text.substr(stable).find("</think>"), std::string::npos);
  }
}

ch::TokenFacts DeepSeekFacts() {
  ch::TokenFacts f;
  f.bos = "<｜begin▁of▁sentence｜>";
  f.eos = "<｜end▁of▁sentence｜>";
  f.control = {"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>"};
  return f;
}

ch::TokenFacts QwenFacts() {
  ch::TokenFacts f;
  f.eos = "<|im_end|>";
  f.control = {"<|im_start|>", "<|im_end|>", "<|endoftext|>"};
  return f;
}

ch::TokenFacts GemmaFacts() {
  ch::TokenFacts f;
  f.bos = "<bos>";
  f.eos = "<eos>";
  f.control = {"<pad>",
               "<eos>",
               "<bos>",
               "<|tool>",
               "<tool|>",
               "<|tool_call>",
               "<tool_call|>",
               "<|tool_response>",
               "<tool_response|>",
               R"(<|"|>)",
               "<|think|>",
               "<|channel>",
               "<channel|>",
               "<|turn>",
               "<turn|>",
               "<|image|>",
               "<start_of_turn>",
               "<end_of_turn>"};
  return f;
}

std::string TemplateText(std::string_view name) {
  std::string dir = llmp::test_support::DataDir();
  if (dir.empty()) {
    for (const auto& d : {"tests/unit/data", "../tests/unit/data", "../../tests/unit/data"}) {
      if (std::filesystem::exists(d)) {
        dir = d;
        break;
      }
    }
  }
  auto text = llmp::test_support::ReadFile(dir + "/chat/templates/" + std::string(name) + ".jinja");
  if (!text) {
    llmp::test_support::BadFixture(name);
  }
  return *text;
}

tok::Tokenizer BuildTestTokenizer() {
  tok::TokenizerSpec spec;
  char32_t next = 256;
  for (unsigned b = 0; b < 256; ++b) {
    const bool printable = (b >= 0x21 && b <= 0x7e) || (b >= 0xa1 && b <= 0xac) || b >= 0xae;
    std::string text;
    tok::unicode::AppendUtf8(printable ? static_cast<char32_t>(b) : next++, text);
    spec.tokens.push_back(text);
    spec.kinds.push_back(tok::TokenKind::kNormal);
  }
  const std::vector<std::string> control_tokens = {"<|im_start|>",
                                                   "<|im_end|>",
                                                   "<|endoftext|>",
                                                   "<think>",
                                                   "</think>",
                                                   "<tool_call>",
                                                   "</tool_call>",
                                                   "<tool_response>",
                                                   "</tool_response>",
                                                   "｜DSML｜",
                                                   "<｜begin▁of▁sentence｜>",
                                                   "<｜end▁of▁sentence｜>",
                                                   "<｜User｜>",
                                                   "<｜Assistant｜>",
                                                   "<pad>",
                                                   "<eos>",
                                                   "<bos>",
                                                   "<start_of_turn>",
                                                   "<end_of_turn>",
                                                   "<|turn>",
                                                   "<turn|>",
                                                   "<|think|>",
                                                   "<|channel>",
                                                   "<channel|>",
                                                   "<|tool>",
                                                   "<tool|>",
                                                   "<|tool_call>",
                                                   "<tool_call|>",
                                                   "<|tool_response>",
                                                   "<tool_response|>",
                                                   R"(<|"|>)"};
  for (const auto& ct : control_tokens) {
    spec.tokens.push_back(ct);
    spec.kinds.push_back(tok::TokenKind::kControl);
  }
  spec.split_expressions = {R"([\p{L}\P{L}]+)"};
  auto t = tok::Tokenizer::Create(std::move(spec));
  EXPECT_TRUE(t.has_value());
  return std::move(*t);
}

TEST(TurnReuseTest, PrefixKeysDomainSeparationAndChainedBlocks) {
  rt::PrefixDomain domain_a{
      .artifact_id = "art-1",
      .plan_id = "plan-1",
      .caller_scope = "user-1",
      .conditioning = {{.position = 10, .digest = "cond-1"}},
  };

  rt::PrefixDomain domain_art = domain_a;
  domain_art.artifact_id = "art-2";

  rt::PrefixDomain domain_plan = domain_a;
  domain_plan.plan_id = "plan-2";

  rt::PrefixDomain domain_scope = domain_a;
  domain_scope.caller_scope = "user-2";

  rt::PrefixDomain domain_cond_pos = domain_a;
  domain_cond_pos.conditioning[0].position = 20;

  rt::PrefixDomain domain_cond_dig = domain_a;
  domain_cond_dig.conditioning[0].digest = "cond-2";

  const auto da = rt::ComputePrefixDomainDigest(domain_a);
  EXPECT_NE(da, rt::ComputePrefixDomainDigest(domain_art));
  EXPECT_NE(da, rt::ComputePrefixDomainDigest(domain_plan));
  EXPECT_NE(da, rt::ComputePrefixDomainDigest(domain_scope));
  EXPECT_EQ(da, rt::ComputePrefixDomainDigest(domain_cond_pos));
  EXPECT_EQ(da, rt::ComputePrefixDomainDigest(domain_cond_dig));

  std::vector<std::int32_t> tokens(150);
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    tokens[i] = static_cast<std::int32_t>(1000 + i);
  }

  const auto chain_a = rt::ComputePrefixBlockChain(domain_a, tokens);
  ASSERT_EQ(chain_a.size(), 2U);

  const auto chain_art = rt::ComputePrefixBlockChain(domain_art, tokens);
  EXPECT_NE(chain_a[0], chain_art[0]);
  EXPECT_NE(chain_a[1], chain_art[1]);

  const auto chain_plan = rt::ComputePrefixBlockChain(domain_plan, tokens);
  EXPECT_NE(chain_a[0], chain_plan[0]);
  EXPECT_NE(chain_a[1], chain_plan[1]);

  const auto chain_scope = rt::ComputePrefixBlockChain(domain_scope, tokens);
  EXPECT_NE(chain_a[0], chain_scope[0]);
  EXPECT_NE(chain_a[1], chain_scope[1]);

  const auto chain_cond_pos = rt::ComputePrefixBlockChain(domain_cond_pos, tokens);
  EXPECT_NE(chain_a[0], chain_cond_pos[0]);
  EXPECT_NE(chain_a[1], chain_cond_pos[1]);

  const auto chain_cond_dig = rt::ComputePrefixBlockChain(domain_cond_dig, tokens);
  EXPECT_NE(chain_a[0], chain_cond_dig[0]);
  EXPECT_NE(chain_a[1], chain_cond_dig[1]);

  rt::PrefixDomain domain_cond_b1 = domain_a;
  domain_cond_b1.conditioning[0].position = 70;
  const auto chain_cond_b1 = rt::ComputePrefixBlockChain(domain_cond_b1, tokens);
  EXPECT_NE(chain_a[0], chain_cond_b1[0]);

  rt::PrefixDomain domain_none = domain_a;
  domain_none.conditioning.clear();
  const auto chain_none = rt::ComputePrefixBlockChain(domain_none, tokens);
  EXPECT_EQ(chain_none[0], chain_cond_b1[0]);
  EXPECT_NE(chain_none[1], chain_cond_b1[1]);

  const auto k64 = rt::ComputePrefixEndpointKey(domain_a, tokens, 64);
  EXPECT_EQ(k64.token_count, 64U);
  EXPECT_EQ(k64.block_index, 0U);
  EXPECT_EQ(k64.tail_count, 0U);
  EXPECT_EQ(k64.domain_digest, da);
  EXPECT_EQ(k64.parent_digest, da);
  EXPECT_EQ(k64.endpoint_digest, chain_a[0]);

  const auto k128 = rt::ComputePrefixEndpointKey(domain_a, tokens, 128);
  EXPECT_EQ(k128.token_count, 128U);
  EXPECT_EQ(k128.block_index, 1U);
  EXPECT_EQ(k128.tail_count, 0U);
  EXPECT_EQ(k128.domain_digest, da);
  EXPECT_EQ(k128.parent_digest, chain_a[0]);
  EXPECT_EQ(k128.endpoint_digest, chain_a[1]);

  const auto k95 = rt::ComputePrefixEndpointKey(domain_a, tokens, 95);
  EXPECT_EQ(k95.token_count, 95U);
  EXPECT_EQ(k95.block_index, 1U);
  EXPECT_EQ(k95.tail_count, 31U);
  EXPECT_EQ(k95.domain_digest, da);
  EXPECT_EQ(k95.parent_digest, chain_a[0]);
  EXPECT_TRUE(std::equal(tokens.begin() + 64, tokens.begin() + 95, k95.tail_tokens.begin()));
  for (std::size_t i = 31; i < rt::kPrefixBlockTokens; ++i) {
    EXPECT_EQ(k95.tail_tokens[i], 0);
  }
  EXPECT_NE(k95.endpoint_digest, chain_a[0]);
  EXPECT_NE(k95.endpoint_digest, chain_a[1]);

  const auto k25 = rt::ComputePrefixEndpointKey(domain_a, tokens, 25);
  EXPECT_EQ(k25.token_count, 25U);
  EXPECT_EQ(k25.block_index, 0U);
  EXPECT_EQ(k25.tail_count, 25U);
  EXPECT_EQ(k25.domain_digest, da);
  EXPECT_EQ(k25.parent_digest, da);
  EXPECT_TRUE(std::equal(tokens.begin(), tokens.begin() + 25, k25.tail_tokens.begin()));

  auto tokens_tail_mod = tokens;
  tokens_tail_mod[70] += 1;
  const auto k95_tail_mod = rt::ComputePrefixEndpointKey(domain_a, tokens_tail_mod, 95);
  EXPECT_NE(k95.endpoint_digest, k95_tail_mod.endpoint_digest);

  auto tokens_after_mod = tokens;
  tokens_after_mod[110] += 1;
  const auto k95_after_mod = rt::ComputePrefixEndpointKey(domain_a, tokens_after_mod, 95);
  EXPECT_EQ(k95, k95_after_mod);
}

TEST(TurnReuseTest, PrefixBucketTableOneProbePerBlockAndIndependentRetention) {
  rt::PrefixDomain domain{
      .artifact_id = "art-table",
      .plan_id = "plan-table",
      .caller_scope = "scope-1",
      .conditioning = {},
  };

  std::vector<std::int32_t> tokens(256);
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    tokens[i] = static_cast<std::int32_t>(500 + i);
  }

  const auto k64 = rt::ComputePrefixEndpointKey(domain, tokens, 64);
  const auto k95 = rt::ComputePrefixEndpointKey(domain, tokens, 95);
  const auto k128 = rt::ComputePrefixEndpointKey(domain, tokens, 128);
  const auto k150 = rt::ComputePrefixEndpointKey(domain, tokens, 150);
  const auto k192 = rt::ComputePrefixEndpointKey(domain, tokens, 192);

  rt::PrefixBucketTable table;
  const auto now = Clock::now();
  table.Insert(k64, 1001, now);
  table.Insert(k95, 1002, now);
  table.Insert(k128, 1003, now);
  table.Insert(k150, 1004, now);
  table.Insert(k192, 1005, now);
  EXPECT_EQ(table.Size(), 5U);

  // Lookup with prompt of length 160: max tokens = 159. Longest match is k150 (mid-block)
  {
    auto prompt = std::span(tokens).first(160);
    auto hit = table.LookupLongest(domain, prompt, now);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->key.token_count, 150U);
    EXPECT_EQ(hit->handle, 1004U);
    EXPECT_EQ(hit->reuses, 1U);
    const std::size_t max_probes = (prompt.size() + 63) / 64 + 1;
    EXPECT_LE(hit->bucket_probes, max_probes);
    EXPECT_EQ(hit->bucket_probes, 1U);
  }

  // Lookup again with prompt of length 160 at now + 10s: hit refreshes reuses and last_used
  const auto hit_time = now + std::chrono::seconds(10);
  {
    auto prompt = std::span(tokens).first(160);
    auto hit = table.LookupLongest(domain, prompt, hit_time);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->handle, 1004U);
    EXPECT_EQ(hit->reuses, 2U);
  }

  // Lookup with prompt of length 130: max tokens = 129. Longest match is k128 (full block)
  {
    auto prompt = std::span(tokens).first(130);
    auto hit = table.LookupLongest(domain, prompt, now);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->key.token_count, 128U);
    EXPECT_EQ(hit->handle, 1003U);
    EXPECT_LE(hit->bucket_probes, (prompt.size() + 63) / 64 + 1);
  }

  // Lookup with prompt of length 70: max tokens = 69. Longest match is k64
  {
    auto prompt = std::span(tokens).first(70);
    auto hit = table.LookupLongest(domain, prompt, now);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->key.token_count, 64U);
    EXPECT_EQ(hit->handle, 1001U);
  }

  // Lookup with prompt of length 200: max tokens = 199. Longest match is k192
  {
    auto prompt = std::span(tokens).first(200);
    auto hit = table.LookupLongest(domain, prompt, now);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->key.token_count, 192U);
    EXPECT_EQ(hit->handle, 1005U);
  }

  // Test independent retention:
  // k128 is still valid right before the 168h retention window ends
  const auto before_expire = now + rt::kTurnCheckpointRetention - std::chrono::seconds(1);
  {
    auto hit = table.LookupLongest(domain, std::span(tokens).first(130), before_expire);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->key.token_count, 128U);
  }

  // At now + 168h + 1s:
  // k64 has expired (last used at now).
  // But k150 was refreshed at now + 10s, so it is STILL valid!
  const auto after_k64_expire = now + rt::kTurnCheckpointRetention + std::chrono::seconds(1);
  {
    auto hit_k64 = table.LookupLongest(domain, std::span(tokens).first(70), after_k64_expire);
    EXPECT_FALSE(hit_k64.has_value());

    auto hit_k150 = table.LookupLongest(domain, std::span(tokens).first(160), after_k64_expire);
    ASSERT_TRUE(hit_k150.has_value());
    EXPECT_EQ(hit_k150->key.token_count, 150U);
  }

  // At after_k64_expire + 168h + 1s: k150 has expired too
  const auto after_k150_expire =
      after_k64_expire + rt::kTurnCheckpointRetention + std::chrono::seconds(1);
  {
    auto hit_k150 = table.LookupLongest(domain, std::span(tokens).first(160), after_k150_expire);
    EXPECT_FALSE(hit_k150.has_value());
  }
}

TEST(TurnReuseTest, SharedPrefixTransfersDeduplicatesConcurrentWaiters) {
  rt::SharedPrefixTransfers transfers;
  EXPECT_EQ(transfers.ActiveTransfers(), 0U);

  const llmp::base::Xxh3Digest d1 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  const llmp::base::Xxh3Digest d2 = {9, 9, 9, 9, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};

  auto a1 = transfers.Acquire(d1);
  EXPECT_TRUE(a1.is_leader);
  EXPECT_GT(a1.ticket_id, 0U);
  EXPECT_EQ(transfers.ActiveTransfers(), 1U);
  EXPECT_EQ(transfers.WaitersOn(a1.ticket_id), 0U);

  auto a2 = transfers.Acquire(d1);
  EXPECT_FALSE(a2.is_leader);
  EXPECT_EQ(a2.ticket_id, a1.ticket_id);
  EXPECT_EQ(transfers.ActiveTransfers(), 1U);
  EXPECT_EQ(transfers.WaitersOn(a1.ticket_id), 1U);

  auto a3 = transfers.Acquire(d1);
  EXPECT_FALSE(a3.is_leader);
  EXPECT_EQ(a3.ticket_id, a1.ticket_id);
  EXPECT_EQ(transfers.ActiveTransfers(), 1U);
  EXPECT_EQ(transfers.WaitersOn(a1.ticket_id), 2U);

  auto b1 = transfers.Acquire(d2);
  EXPECT_TRUE(b1.is_leader);
  EXPECT_NE(b1.ticket_id, a1.ticket_id);
  EXPECT_EQ(transfers.ActiveTransfers(), 2U);

  EXPECT_TRUE(transfers.Complete(a1.ticket_id, true));
  EXPECT_EQ(transfers.ActiveTransfers(), 1U);
  EXPECT_EQ(transfers.WaitersOn(a1.ticket_id), 2U);

  // Waiters join and receive completion result, cleaning up the ticket
  EXPECT_TRUE(transfers.Join(a2.ticket_id));
  EXPECT_EQ(transfers.WaitersOn(a1.ticket_id), 1U);
  EXPECT_TRUE(transfers.Join(a3.ticket_id));
  EXPECT_EQ(transfers.WaitersOn(a1.ticket_id), 0U);
  EXPECT_FALSE(transfers.Join(a1.ticket_id));

  auto a4 = transfers.Acquire(d1);
  EXPECT_TRUE(a4.is_leader);
  EXPECT_NE(a4.ticket_id, a1.ticket_id);
  EXPECT_EQ(transfers.ActiveTransfers(), 2U);

  EXPECT_TRUE(transfers.Complete(b1.ticket_id, true));
  EXPECT_TRUE(transfers.Complete(a4.ticket_id, false));
  EXPECT_EQ(transfers.ActiveTransfers(), 0U);

  EXPECT_FALSE(transfers.Complete(99999, false));
  EXPECT_FALSE(transfers.Join(99999));
}

TEST(TurnReuseTest, DiscoverMessagePrefixAndReplyDivergenceBoundaries) {
  const tok::Tokenizer tokenizer = BuildTestTokenizer();

  const struct TemplateCase {
    std::string name;
    ch::TokenFacts facts;
  } cases[] = {
      {"qwen3.8", QwenFacts()},
      {"deepseek-v4-0731", DeepSeekFacts()},
      {"gemma-4", GemmaFacts()},
  };

  const rt::PrefixDomain domain{
      .artifact_id = "test-art-boundary",
      .plan_id = "test-plan-boundary",
      .caller_scope = "user-boundary",
      .conditioning = {},
  };

  for (const auto& c : cases) {
    auto chat_template = ch::ChatTemplate::ForText(TemplateText(c.name), c.facts);
    ASSERT_TRUE(chat_template.has_value()) << chat_template.error();
    ASSERT_EQ(chat_template->how(), ch::ChatTemplate::How::kNativeByHash) << c.name;

    ch::Conversation conv;
    conv.messages.push_back({.role = ch::Role::kUser, .content = "Hello there!"});
    conv.messages.push_back(
        {.role = ch::Role::kAssistant, .content = "Greetings! How may I help?"});
    conv.messages.push_back({.role = ch::Role::kUser, .content = "What is 2 + 2?"});
    conv.messages.push_back({.role = ch::Role::kAssistant, .content = "2 + 2 is 4."});
    conv.messages.push_back({.role = ch::Role::kUser, .content = "Thank you!"});

    conv.add_generation_prompt = true;
    auto full_rendered = chat_template->Render(conv);
    ASSERT_TRUE(full_rendered.has_value()) << full_rendered.error().ToString();

    std::vector<tok::TokenId> full_tokens;
    auto enc =
        tokenizer.EncodeMarked(full_rendered->text, full_rendered->specials, {}, full_tokens);
    ASSERT_TRUE(enc.has_value()) << enc.error().ToString();
    ASSERT_GT(full_tokens.size(), 10U);

    auto boundaries =
        rt::DiscoverMessagePrefixBoundaries(domain, conv, *chat_template, tokenizer, full_tokens);
    ASSERT_TRUE(boundaries.has_value()) << boundaries.error();
    EXPECT_FALSE(boundaries->empty()) << c.name;

    for (const auto& b : *boundaries) {
      EXPECT_GT(b.token_count, 0U);
      EXPECT_LT(b.token_count, full_tokens.size());
      EXPECT_LE(b.message_count, conv.messages.size());
      EXPECT_EQ(rt::CommonPrefix(std::span(full_tokens).first(b.token_count), full_tokens),
                b.token_count);
      EXPECT_EQ(b.key.token_count, b.token_count);
    }

    ch::Conversation turn1;
    turn1.messages.push_back({.role = ch::Role::kUser, .content = "Hello there!"});
    turn1.messages.push_back(
        {.role = ch::Role::kAssistant, .content = "Greetings! How may I help?"});
    turn1.add_generation_prompt = false;

    auto turn1_rendered = chat_template->Render(turn1);
    ASSERT_TRUE(turn1_rendered.has_value()) << turn1_rendered.error().ToString();
    std::vector<tok::TokenId> turn1_tokens;
    ASSERT_TRUE(
        tokenizer.EncodeMarked(turn1_rendered->text, turn1_rendered->specials, {}, turn1_tokens)
            .has_value());

    auto div_exact =
        rt::DiscoverReplyDivergenceBoundary(turn1, *chat_template, tokenizer, turn1_tokens);
    ASSERT_TRUE(div_exact.has_value()) << div_exact.error();
    EXPECT_EQ(div_exact->open_turn_tokens, turn1_tokens.size());
    EXPECT_FALSE(div_exact->diverges_from_open_turn) << c.name;
    EXPECT_EQ(div_exact->next_turn_stable_tokens, turn1_tokens.size());

    std::vector<tok::TokenId> divergent_tokens = turn1_tokens;
    divergent_tokens.push_back(99999);
    auto div_mismatch =
        rt::DiscoverReplyDivergenceBoundary(turn1, *chat_template, tokenizer, divergent_tokens);
    ASSERT_TRUE(div_mismatch.has_value()) << div_mismatch.error();
    EXPECT_EQ(div_mismatch->open_turn_tokens, divergent_tokens.size());
    EXPECT_TRUE(div_mismatch->diverges_from_open_turn) << c.name;
    EXPECT_EQ(div_mismatch->next_turn_stable_tokens, turn1_tokens.size());
  }
}

TEST(TurnReuseTest, PredictAndVerifyPrefillHitLaunchesMatchesRunPrefillChunks) {
  const auto run_chunks = [](std::uint32_t from, std::uint32_t end, std::uint32_t rows) {
    std::uint32_t count = 0;
    const auto chunk = [&](std::uint32_t, std::uint32_t) -> std::expected<void, std::string> {
      ++count;
      return {};
    };
    auto r = rt::RunPrefillChunks(from, end, rows, chunk, {});
    EXPECT_TRUE(r.has_value());
    return count;
  };

  {
    const std::uint32_t chunk_rows = 512;
    const std::uint32_t from = 0;
    const std::uint32_t end = 1300;
    const std::uint32_t actual = run_chunks(from, end, chunk_rows);
    const std::uint32_t predicted = rt::PredictPrefillLaunches(from, end, chunk_rows);
    EXPECT_EQ(predicted, actual);
    EXPECT_EQ(predicted, 3U);

    auto check = rt::VerifyPrefillHitLaunches(end, from, chunk_rows, actual);
    EXPECT_TRUE(check.matched);
    EXPECT_EQ(check.predicted_launches, actual);
    EXPECT_EQ(check.observed_launches, actual);
  }

  {
    const std::uint32_t chunk_rows = 2048;
    const std::uint32_t from = 0;
    const std::uint32_t end = 1500;
    const std::uint32_t actual = run_chunks(from, end, chunk_rows);
    const std::uint32_t predicted = rt::PredictPrefillLaunches(from, end, chunk_rows);
    EXPECT_EQ(predicted, actual);
    EXPECT_EQ(predicted, 2U);

    auto check = rt::VerifyPrefillHitLaunches(end, from, chunk_rows, actual);
    EXPECT_TRUE(check.matched);
  }

  {
    const std::uint32_t chunk_rows = 2048;
    const std::uint32_t from = 3;
    const std::uint32_t end = 4100;
    const std::uint32_t actual = run_chunks(from, end, chunk_rows);
    const std::uint32_t predicted = rt::PredictPrefillLaunches(from, end, chunk_rows);
    EXPECT_EQ(predicted, actual);
    EXPECT_EQ(predicted, 3U);

    auto check = rt::VerifyPrefillHitLaunches(end, from, chunk_rows, actual);
    EXPECT_TRUE(check.matched);
  }

  {
    const std::uint32_t prompt_tokens = 2500;
    const std::uint32_t reused_tokens = 1000;
    const std::uint32_t chunk_rows = 1024;
    const std::uint32_t actual = run_chunks(reused_tokens, prompt_tokens, chunk_rows);
    const std::uint32_t predicted =
        rt::PredictPrefillLaunches(reused_tokens, prompt_tokens, chunk_rows);
    EXPECT_EQ(predicted, actual);

    auto check = rt::VerifyPrefillHitLaunches(prompt_tokens, reused_tokens, chunk_rows, actual);
    EXPECT_TRUE(check.matched);
    EXPECT_EQ(check.predicted_launches, actual);
  }

  {
    const std::uint32_t prompt_tokens = 1000;
    const std::uint32_t reused_tokens = 1000;
    const std::uint32_t chunk_rows = 512;
    const std::uint32_t predicted =
        rt::PredictPrefillLaunches(reused_tokens, prompt_tokens, chunk_rows);
    EXPECT_EQ(predicted, 0U);

    auto check = rt::VerifyPrefillHitLaunches(prompt_tokens, reused_tokens, chunk_rows, 0);
    EXPECT_TRUE(check.matched);
    EXPECT_EQ(check.predicted_launches, 0U);
  }

  {
    auto check = rt::VerifyPrefillHitLaunches(1300, 0, 512, 99);
    EXPECT_FALSE(check.matched);
    EXPECT_EQ(check.predicted_launches, 3U);
    EXPECT_EQ(check.observed_launches, 99U);
  }
}

TEST(TurnReuseTest, AgentSystemAndToolPromptsByteStabilityAndPrefixBoundaries) {
  const tok::Tokenizer tokenizer = BuildTestTokenizer();

  const struct TemplateCase {
    std::string name;
    ch::TokenFacts facts;
  } template_cases[] = {
      {"qwen3.8", QwenFacts()},
      {"deepseek-v4-0731", DeepSeekFacts()},
      {"gemma-4", GemmaFacts()},
  };

  struct AgentFixture {
    std::string agent_name;
    std::string system_base;
    std::vector<std::string> tools_json;
  };

  const AgentFixture agents[] = {
      {
          .agent_name = "OpenCode-v1.19.3",
          .system_base =
              "You are OpenCode, an expert AI software engineer designed to assist users with "
              "writing, "
              "modifying, debugging, and reviewing large codebases. Always prefer using the "
              "provided tools "
              "to inspect project structure and files before making changes. Provide clear, "
              "minimal diffs. "
              "Do not remove unrelated comments or documentation. Follow architectural constraints "
              "carefully.\n"
              "Guidelines for tool invocation:\n"
              "1. Inspect files with read_file before applying changes with edit_file.\n"
              "2. Run test suites using bash with hostlock if heavy compute is involved.\n"
              "3. Confirm boundaries, error codes, and formatting standards.\n",
          .tools_json =
              {
                  R"({"type":"function","function":{"name":"read_file","description":"Read contents of a file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}})",
                  R"({"type":"function","function":{"name":"write_file","description":"Write contents to a file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}})",
                  R"({"type":"function","function":{"name":"edit_file","description":"Replace target with replacement in file","parameters":{"type":"object","properties":{"path":{"type":"string"},"target":{"type":"string"},"replacement":{"type":"string"}},"required":["path","target","replacement"]}}})",
                  R"({"type":"function","function":{"name":"bash","description":"Execute bash command","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}})",
                  R"({"type":"function","function":{"name":"file_search","description":"Find files matching glob pattern","parameters":{"type":"object","properties":{"pattern":{"type":"string"}},"required":["pattern"]}}})",
                  R"({"type":"function","function":{"name":"grep_search","description":"Search regex inside workspace files","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}})",
              },
      },
      {
          .agent_name = "Claude-Code-StrippedBilling",
          // Claude Code system prompt with block-0 billing header stripped (as specified in
          // prospective protocol)
          .system_base =
              "You are Claude Code, Anthropic's official CLI tool for software engineering tasks. "
              "You excel at analyzing source code, refactoring complex modules, and writing "
              "rigorous unit tests. "
              "Never hallucinate file paths or test results. Always verify outputs using the "
              "provided toolset.\n"
              "Instructions for CLI tool execution:\n"
              "- Use View to inspect existing files before editing.\n"
              "- Use Edit to perform targeted string replacements.\n"
              "- Use Bash to run git commands, build scripts, and test runners.\n"
              "- Adhere to project linting, typing, and safety guidelines.\n",
          .tools_json =
              {
                  R"({"type":"function","function":{"name":"View","description":"View file content or directory list","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}})",
                  R"({"type":"function","function":{"name":"Edit","description":"Edit a section of a file","parameters":{"type":"object","properties":{"path":{"type":"string"},"old_str":{"type":"string"},"new_str":{"type":"string"}},"required":["path","old_str","new_str"]}}})",
                  R"({"type":"function","function":{"name":"Bash","description":"Run shell commands","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}})",
                  R"({"type":"function","function":{"name":"Glob","description":"Find files by glob pattern","parameters":{"type":"object","properties":{"pattern":{"type":"string"}},"required":["pattern"]}}})",
                  R"({"type":"function","function":{"name":"Grep","description":"Grep for pattern in directory","parameters":{"type":"object","properties":{"pattern":{"type":"string"}},"required":["pattern"]}}})",
              },
      },
      {
          .agent_name = "Codex-Assistant",
          .system_base =
              "You are OpenAI Codex, a helpful coding assistant specialized in repository "
              "navigation and automated programming. "
              "You analyze problems step-by-step, review dependencies, generate optimal "
              "algorithms, and verify edge cases. "
              "Tool calling rules:\n"
              "- All tool invocations must adhere strictly to valid JSON parameter schemas.\n"
              "- Check compiler diagnostics after making source edits.\n"
              "- Maintain consistent style with existing codebase.\n",
          .tools_json =
              {
                  R"({"type":"function","function":{"name":"exec_command","description":"Execute command in terminal","parameters":{"type":"object","properties":{"cmd":{"type":"string"}},"required":["cmd"]}}})",
                  R"({"type":"function","function":{"name":"patch","description":"Apply unified git diff patch","parameters":{"type":"object","properties":{"patch_str":{"type":"string"}},"required":["patch_str"]}}})",
                  R"({"type":"function","function":{"name":"inspect_symbol","description":"Inspect declaration and usages of symbol","parameters":{"type":"object","properties":{"symbol":{"type":"string"}},"required":["symbol"]}}})",
              },
      },
  };

  const std::string env_same =
      "<env>\nWorking directory: /home/user/project\nDate: 2026-10-31\n</env>";
  const std::string env_diff_dir =
      "<env>\nWorking directory: /home/user/other-workspace\nDate: 2026-10-31\n</env>";
  const std::string env_diff_date =
      "<env>\nWorking directory: /home/user/project\nDate: 2026-11-01\n</env>";

  const rt::PrefixDomain domain{
      .artifact_id = "test-art-agent",
      .plan_id = "test-plan-agent",
      .caller_scope = "user-workspace",
      .conditioning = {},
  };

  for (const auto& agent : agents) {
    // Parse tool schemas into documents kept in scope
    std::vector<llmp::base::json::Document> tool_docs;
    for (const auto& tj : agent.tools_json) {
      auto doc = llmp::base::json::Parse(tj);
      ASSERT_TRUE(doc.has_value()) << doc.error().ToString();
      tool_docs.push_back(std::move(*doc));
    }

    for (const auto& tc : template_cases) {
      auto chat_template = ch::ChatTemplate::ForText(TemplateText(tc.name), tc.facts);
      ASSERT_TRUE(chat_template.has_value()) << chat_template.error();

      // Conversation 1: same workspace / same day
      ch::Conversation conv1;
      conv1.messages.push_back(
          {.role = ch::Role::kSystem, .content = agent.system_base + "\n" + env_same});
      for (const auto& td : tool_docs) {
        conv1.tools.push_back(td.root());
      }
      conv1.messages.push_back({.role = ch::Role::kUser, .content = "Can you inspect git status?"});
      conv1.add_generation_prompt = true;

      // Conversation 2: same workspace / same day, different user query
      ch::Conversation conv2;
      conv2.messages.push_back(
          {.role = ch::Role::kSystem, .content = agent.system_base + "\n" + env_same});
      for (const auto& td : tool_docs) {
        conv2.tools.push_back(td.root());
      }
      conv2.messages.push_back(
          {.role = ch::Role::kUser, .content = "Please run tests and summarize output."});
      conv2.add_generation_prompt = true;

      auto r1 = chat_template->Render(conv1);
      ASSERT_TRUE(r1.has_value()) << r1.error().ToString();
      auto r2 = chat_template->Render(conv2);
      ASSERT_TRUE(r2.has_value()) << r2.error().ToString();

      // Verify multi-kilobyte rendered length
      EXPECT_GE(r1->text.size(), 1000U) << agent.agent_name << " " << tc.name;

      // Verify declared BoundaryKind::kPrefixEnd
      std::size_t prefix_offset = 0;
      for (const auto& b : r1->boundaries) {
        if (b.kind == ch::BoundaryKind::kPrefixEnd) {
          prefix_offset = b.offset;
          break;
        }
      }
      EXPECT_GT(prefix_offset, 0U) << agent.agent_name << " " << tc.name;
      EXPECT_EQ(r1->text.substr(0, prefix_offset), r2->text.substr(0, prefix_offset));

      // Tokenize full conversations
      std::vector<tok::TokenId> tokens1, tokens2;
      ASSERT_TRUE(tokenizer.EncodeMarked(r1->text, r1->specials, {}, tokens1).has_value());
      ASSERT_TRUE(tokenizer.EncodeMarked(r2->text, r2->specials, {}, tokens2).has_value());

      // Tokenize prefix text
      std::vector<tok::SpecialSpan> prefix_specials;
      for (const auto& sp : r1->specials) {
        if (sp.offset + sp.length <= prefix_offset) {
          prefix_specials.push_back(sp);
        }
      }
      std::vector<tok::TokenId> prefix_tokens;
      ASSERT_TRUE(
          tokenizer
              .EncodeMarked(r1->text.substr(0, prefix_offset), prefix_specials, {}, prefix_tokens)
              .has_value());
      ASSERT_GT(prefix_tokens.size(), 0U);
      ASSERT_LT(prefix_tokens.size(), tokens1.size());
      ASSERT_LT(prefix_tokens.size(), tokens2.size());

      // 100% token prefix stability across conversations in same workspace/day
      EXPECT_GE(rt::CommonPrefix(tokens1, tokens2), prefix_tokens.size())
          << agent.agent_name << " " << tc.name;

      // 100% byte-stable digest (ComputePrefixEndpointKey)
      const auto key1 = rt::ComputePrefixEndpointKey(domain, tokens1, prefix_tokens.size());
      const auto key2 = rt::ComputePrefixEndpointKey(domain, tokens2, prefix_tokens.size());
      EXPECT_EQ(key1, key2) << agent.agent_name << " " << tc.name;
      EXPECT_EQ(key1.endpoint_digest, key2.endpoint_digest);

      // PrefixBucketTable::LookupLongest hits with <= ceil(L/64) + 1 probes
      rt::PrefixBucketTable table;
      const auto now = std::chrono::steady_clock::now();
      table.Insert(key1, 100, now);

      auto hit = table.LookupLongest(domain, tokens2, now);
      ASSERT_TRUE(hit.has_value());
      EXPECT_EQ(hit->handle, 100U);
      EXPECT_EQ(hit->key.token_count, prefix_tokens.size());
      const std::size_t max_probes =
          (tokens2.size() + rt::kPrefixBlockTokens - 1) / rt::kPrefixBlockTokens + 1;
      EXPECT_LE(hit->bucket_probes, max_probes);

      // Prefill chunk launch savings
      const std::uint32_t chunk_rows = 512;
      const std::uint32_t full_chunks =
          rt::PredictPrefillLaunches(0, static_cast<std::uint32_t>(tokens2.size()), chunk_rows);
      const std::uint32_t hit_chunks =
          rt::PredictPrefillLaunches(static_cast<std::uint32_t>(prefix_tokens.size()),
                                     static_cast<std::uint32_t>(tokens2.size()), chunk_rows);
      EXPECT_LE(hit_chunks, full_chunks);

      // Cross-folder divergence: document exact divergence point
      ch::Conversation conv_diff_dir = conv1;
      conv_diff_dir.messages[0].content = agent.system_base + "\n" + env_diff_dir;
      auto r_diff_dir = chat_template->Render(conv_diff_dir);
      ASSERT_TRUE(r_diff_dir.has_value());
      std::vector<tok::TokenId> tokens_diff_dir;
      ASSERT_TRUE(
          tokenizer.EncodeMarked(r_diff_dir->text, r_diff_dir->specials, {}, tokens_diff_dir)
              .has_value());
      const std::size_t div_dir = rt::CommonPrefix(tokens1, tokens_diff_dir);
      EXPECT_GT(div_dir, 0U);
      EXPECT_LT(div_dir, prefix_tokens.size())
          << "Cross-folder variation must diverge inside prefix: " << agent.agent_name << " "
          << tc.name;

      // Cross-date divergence: document exact divergence point
      ch::Conversation conv_diff_date = conv1;
      conv_diff_date.messages[0].content = agent.system_base + "\n" + env_diff_date;
      auto r_diff_date = chat_template->Render(conv_diff_date);
      ASSERT_TRUE(r_diff_date.has_value());
      std::vector<tok::TokenId> tokens_diff_date;
      ASSERT_TRUE(
          tokenizer.EncodeMarked(r_diff_date->text, r_diff_date->specials, {}, tokens_diff_date)
              .has_value());
      const std::size_t div_date = rt::CommonPrefix(tokens1, tokens_diff_date);
      EXPECT_GT(div_date, 0U);
      EXPECT_LT(div_date, prefix_tokens.size())
          << "Cross-date variation must diverge inside prefix: " << agent.agent_name << " "
          << tc.name;
    }
  }
}

}  // namespace
