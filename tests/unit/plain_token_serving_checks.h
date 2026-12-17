// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "base/sha256.h"
#include "runtime/serving.h"
#include "v1_frozen.h"

namespace llmp::test {
inline std::expected<base::Sha256Digest, std::string> PromptStateHash(runtime::Server& server,
                                                                      runtime::Llm& model,
                                                                      std::uint32_t owner) {
  auto& node = server.node();
  auto& slots = model.runner().slots();
  constexpr std::uint64_t part_bytes = 1ULL << 20U;
  std::vector<catalog::ExtentId> staging;
  auto buffer = node.Pinned(part_bytes, 0, staging);
  if (!buffer) return std::unexpected(buffer.error());
  base::Sha256 hash;
  for (std::size_t stage = 0; stage < slots.stages(); ++stage) {
    for (const auto& range : slots.live(owner, stage).used_ranges()) {
      const std::array<std::uint64_t, 3> coordinates{stage, range.offset, range.bytes};
      hash.Update(std::as_bytes(std::span(coordinates)));
      for (std::uint64_t at = 0; at < range.bytes; at += part_bytes) {
        const engine::LiveState::Range part{.region = stage,
                                            .offset = range.offset + at,
                                            .bytes = std::min(part_bytes, range.bytes - at)};
        auto retired = engine::LiveState::CopyRetirement::kUnproven;
        const auto copied = slots.CopyState(owner, *buffer, std::span(&part, 1), true, &retired);
        if (retired == engine::LiveState::CopyRetirement::kUnproven) {
          node.KeepPinned(*buffer);
          return std::unexpected(copied ? "state copy did not retire" : copied.error());
        }
        if (!copied) {
          (void)node.FreePinned(*buffer);
          return std::unexpected(copied.error());
        }
        hash.Update(std::span(static_cast<const std::byte*>(*buffer), part.bytes));
      }
    }
  }
  if (auto freed = node.FreePinned(*buffer); !freed) return std::unexpected(freed.error());
  return hash.Finish();
}

// The complete prompt frontier, including retained feature/carry state, then
// endogenous generation and a full-head continuation from its pending anchor.
// The caller observes every initialized stage, not just target KV. The two
// requests are compared bit for bit, so the caller fixes their composition:
// history drafts that let the second match the first's published history
// verify it in multi-row steps, which differ in bits from the first's plain
// decode without exact_verify (D-092; RE-105).
template <class StateHash, class TokenCount>
runtime::Status CheckPromptPublication(runtime::Server& server, runtime::Llm& model,
                                       std::uint32_t vocab, StateHash state_hash,
                                       TokenCount token_count) {
  namespace rt = runtime;
  auto& branch = **model.branch(0);
  const std::array<rt::Llm::Branch*, 1> active{&branch};
  if (auto selected = server.SelectRequestBranches(model, active); !selected) return selected;
  auto payment = server.node().PrepayHost(16ULL << 20U);
  if (!payment) return std::unexpected(payment.error());
  std::vector<std::int32_t> tokens(19);
  for (std::size_t i = 0; i < tokens.size(); ++i) tokens[i] = 100 + (i * 13) % 200;
  using State = typename decltype(state_hash(0))::value_type;
  std::array<State, 3> expected_state;
  std::vector<std::int32_t> expected_tokens, expected_history;
  rt::Generation expected_counts;  // the host-headed request's drafts and steps
  std::vector<float> expected_head;
  for (const bool device : {false, true}) {
    if (auto cleared = branch.Clear(); !cleared) return cleared;
    rt::GenerateOptions options;
    options.max_tokens = 4;
    options.stop = false;
    rt::Generation out;
    auto opened = branch.BeginPrompt(tokens);
    if (!opened) return std::unexpected(opened.error());
    struct Sessions {
      std::unique_ptr<rt::Llm::PromptSession> prompt;
      std::unique_ptr<rt::Llm::GenerationSession> generation;
      ~Sessions() {
        if (generation) {
          if (!generation->done()) generation->Cancel();
          (void)generation->Finish();
        }
        if (prompt) {
          prompt->Cancel();
          (void)prompt->Finish();
        }
      }
    } sessions{.prompt = std::move(*opened), .generation = {}};
    if (device) sessions.prompt->SetGenerationOutput(options);
    const auto before = token_count();
    while (!sessions.prompt->done())
      if (auto step = sessions.prompt->Advance(); !step) return step;
    if (sessions.prompt->has_device_token() != device ||
        token_count() - before != (device ? 1U : 0U) ||
        sessions.prompt->last().size() != (device ? 0U : vocab))
      return std::unexpected("prompt publication contract was not selected");
    auto prompt_state = state_hash(0);
    if (!prompt_state) return std::unexpected(prompt_state.error());
    if (device && *prompt_state != expected_state[0])
      return std::unexpected("prompt publication changed complete initialized state");
    if (!device) expected_state[0] = *prompt_state;
    auto generation = sessions.prompt->BeginGeneration(options, out);
    if (!generation) return std::unexpected(generation.error());
    sessions.generation = std::move(*generation);
    while (!sessions.generation->done())
      if (auto step = sessions.generation->RunScalarStep(); !step) return step;
    if (auto finished = sessions.generation->Finish(); !finished) return finished;
    auto generated_state = state_hash(0);
    if (!generated_state) return std::unexpected(generated_state.error());
    if (device && (out.tokens != expected_tokens || branch.history() != expected_history ||
                   *generated_state != expected_state[1]))
      return std::unexpected(std::format(
          "prompt token changed endogenous generation or pending state: tokens {} vs host-head "
          "{}, history {}, state {}; drafted {} vs {}, accepted {} vs {}, steps {} vs {}",
          test_support::JoinTokens(out.tokens), test_support::JoinTokens(expected_tokens),
          branch.history() == expected_history ? "same" : "differs",
          *generated_state == expected_state[1] ? "same" : "differs", out.drafted,
          expected_counts.drafted, out.accepted, expected_counts.accepted, out.steps,
          expected_counts.steps));
    if (!device) {
      expected_counts.drafted = out.drafted;
      expected_counts.accepted = out.accepted;
      expected_counts.steps = out.steps;
      expected_tokens = out.tokens;
      expected_history = branch.history();
      expected_state[1] = *generated_state;
    }
    auto continuation = branch.history();
    continuation.push_back(out.tokens.back());
    std::vector<float> head;
    std::uint32_t reused = 0;
    if (auto continued = branch.PreparePrompt(continuation, 0, head, reused); !continued)
      return continued;
    if (head.size() != vocab ||
        !std::ranges::all_of(head, [](float v) { return std::isfinite(v); }))
      return std::unexpected("complete finite continuation head is missing");
    auto continued_state = state_hash(0);
    if (!continued_state) return std::unexpected(continued_state.error());
    if (device && (head != expected_head || *continued_state != expected_state[2]))
      return std::unexpected("prompt publication changed continuation head or state");
    if (!device) {
      expected_head = std::move(head);
      expected_state[2] = *continued_state;
    }
  }
  return {};
}

enum class PlainServingMode { kAllPlain, kScalarSpeculative };

// Actual adapter oracle shared by the small-family and paged-LLM fixtures.
// StateHash observes every initialized range; TokenCount comes from the runner,
// rather than the requested serving option. All host observations are funded.
template <class StateHash, class TokenCount>
runtime::Status CheckPlainServing(runtime::Server& server, runtime::Llm& model, std::uint32_t vocab,
                                  StateHash state_hash, TokenCount token_count,
                                  PlainServingMode mode = PlainServingMode::kAllPlain) {
  namespace rt = runtime;
  struct HostCopies {
    engine::PagedNode& node;
    bool funded;
    explicit HostCopies(engine::PagedNode& n)
        : node(n), funded(n.ChargeHost(64ULL << 20U, false)) {}
    ~HostCopies() {
      if (funded) node.UnchargeHost(64ULL << 20U);
    }
  } copies(server.node());
  if (!copies.funded) return std::unexpected("plain serving observation funding refused");
  const auto branch = [&](std::uint32_t id) -> rt::Llm::Branch& { return **model.branch(id); };
  const auto select = [&]() {
    const std::array<rt::Llm::Branch*, 2> branches{&branch(0), &branch(1)};
    return server.SelectRequestBranches(model, branches);
  };
  constexpr std::array<std::int32_t, 7> seed{2, 818, 5279, 529, 7001, 563, 42};
  const auto finite = [&](const std::vector<float>& row) {
    return row.size() == vocab &&
           std::ranges::all_of(row, [](float v) { return std::isfinite(v); });
  };
  for (const auto width : {1U, 2U}) {
    std::array<std::vector<std::int32_t>, 2> expected_tokens, expected_history;
    std::array<std::vector<float>, 2> expected_heads;
    std::array<base::Sha256Digest, 2> expected_state{}, expected_continued{};
    for (const bool rows : {true, false}) {
      if (auto r = select(); !r) return r;
      std::array<std::vector<float>, 2> last;
      std::array<rt::GenerateOptions, 2> options;
      std::array<rt::Generation, 2> outputs;
      std::array<std::unique_ptr<rt::Llm::PromptSession>, 2> prompts;
      struct PromptCleanup {
        decltype(prompts)& owned;
        ~PromptCleanup() {
          for (auto& p : owned)
            if (p) {
              p->Cancel();
              (void)p->Finish();
            }
        }
      } prompt_cleanup{prompts};
      const auto before = token_count();
      std::uint64_t expected_device_count = rows ? 0U : width;
      for (std::uint32_t id = 0; id < 2; ++id) {
        if (auto r = branch(id).Clear(); !r) return r;
        options[id].max_tokens = width == 2 && id == 1 ? 3 : 4;
        options[id].stop = false;
        options[id].keep_logits = rows;
        auto begun = branch(id).BeginPrompt(std::span(seed).first(6 + id));
        if (!begun) return std::unexpected(begun.error());
        prompts[id] = std::move(*begun);
        // The idle peer keeps the ordinary full-head API; active owners
        // explicitly carry the same generation intent as the service.
        if (id < width) prompts[id]->SetGenerationOutput(options[id]);
        while (!prompts[id]->done())
          if (auto r = prompts[id]->Advance(); !r) return r;
        if (prompts[id]->has_device_token() != (!rows && id < width))
          return std::unexpected("prompt first-token publication mode differs");
        last[id] = prompts[id]->last();
        if (rows && !finite(last[id])) return std::unexpected("prompt full head is incomplete");
        if (id >= width)
          if (auto r = prompts[id]->Finish(); !r) return r;
      }
      auto peer = state_hash(1);
      if (!peer) return std::unexpected(peer.error());
      struct Sessions {
        std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> owned;
        ~Sessions() {
          for (auto& s : owned)
            if (s) {
              s->Cancel();
              const auto r = s->Finish();
              EXPECT_TRUE(r) << (r ? "" : r.error());
            }
        }
      } sessions;
      for (std::uint32_t id = 0; id < width; ++id) {
        auto opened = prompts[id]->BeginGeneration(options[id], outputs[id]);
        if (!opened) return std::unexpected(opened.error());
        sessions.owned[id] = std::move(*opened);
      }
      bool departed = false;
      while (!sessions.owned[0]->done()) {
        std::array<rt::Llm::GenerationSession*, 2> active{};
        std::size_t count = 0;
        std::size_t scalar_remaining = 0;
        for (std::uint32_t id = 0; id < width; ++id) {
          if (!sessions.owned[id]->done()) {
            active[count++] = sessions.owned[id].get();
            scalar_remaining = options[id].max_tokens - outputs[id].tokens.size();
          }
        }
        // Joined waves are forced plain. A speculative scalar wave selects
        // on the device only when one token remains, independently of how
        // many drafts earlier waves happened to accept.
        if (!rows && (mode == PlainServingMode::kAllPlain || count > 1 || scalar_remaining == 1))
          expected_device_count += count;
        const bool scalar_after_departure = width == 2 && count == 1;
        auto saved_peer = state_hash(1);
        if (!saved_peer) return std::unexpected(saved_peer.error());
        if (auto r = model.RunGenerationWave(std::span(active).first(count)); !r) return r;
        if (scalar_after_departure) {
          departed = true;
          auto untouched = state_hash(1);
          if (!untouched || *untouched != *saved_peer)
            return std::unexpected("departed owner changed during scalar continuation");
        }
      }
      if (width == 2 && !departed) return std::unexpected("joined owner departure not exercised");
      for (std::uint32_t id = 0; id < width; ++id) {
        if (!sessions.owned[id]->done()) return std::unexpected("joined owner did not finish");
        if (auto r = sessions.owned[id]->Finish(); !r) return r;
        sessions.owned[id].reset();
        const auto expected_count = options[id].max_tokens;
        if (outputs[id].tokens.size() != expected_count ||
            outputs[id].logits.size() != (rows ? expected_count : 0U))
          return std::unexpected("actual plain output mode not selected");
        if (rows)
          for (const auto& row : outputs[id].logits)
            if (!finite(row)) return std::unexpected("complete finite row baseline required");
        auto state = state_hash(id);
        if (!state) return std::unexpected(state.error());
        if (rows) {
          expected_tokens[id] = outputs[id].tokens;
          expected_history[id] = branch(id).history();
          expected_state[id] = *state;
        } else if (outputs[id].tokens != expected_tokens[id] ||
                   branch(id).history() != expected_history[id] || *state != expected_state[id])
          return std::unexpected("row/token complete state or history differs");
      }
      if (token_count() - before != expected_device_count)
        return std::unexpected(std::format(
            "actual device-token selection count {} differs from expected {} (width {}, rows {})",
            token_count() - before, expected_device_count, width, rows));
      if (width == 1) {
        const auto untouched = state_hash(1);
        if (!untouched || *untouched != *peer) return std::unexpected("scalar changed its peer");
      }
      // A completed joined device generation survives a real idle spill;
      // the following actual row restores it and consumes its pending anchor.
      if (!rows && width == 2) {
        const auto retired = server.RetireRequestBranches(model, true);
        if (!retired.result) return retired.result;
        if (!retired.references_retired) return std::unexpected("request references not retired");
        if (auto r = model.SpillIdle(branch(0)); !r) return r;
        if (!branch(0).spilled()) return std::unexpected("idle state did not spill");
        if (auto r = select(); !r) return r;
      }
      for (std::uint32_t id = 0; id < width; ++id) {
        auto history = branch(id).history();
        const auto stable = static_cast<std::uint32_t>(history.size());
        history.push_back(outputs[id].tokens.back());
        std::uint32_t reused = 0;
        std::vector<float> continued;
        if (auto r = branch(id).PreparePrompt(history, stable, continued, reused); !r) return r;
        if (reused != stable || !finite(continued))
          return std::unexpected("actual complete continuation or reuse missing");
        auto state = state_hash(id);
        if (!state) return std::unexpected(state.error());
        if (rows) {
          expected_heads[id] = std::move(continued);
          expected_continued[id] = *state;
        } else if (continued != expected_heads[id] || *state != expected_continued[id])
          return std::unexpected("restored token continuation differs from row baseline");
      }
    }
  }
  // A joined request for scores keeps the whole homogeneous wave on its row
  // path even when its peer could use tokens. A sampler the device samples
  // (T6a-2, Llm::samples_on_device) shares its greedy peer's device step
  // instead: one device token each.
  for (const bool sampling : {false, true}) {
    std::array<std::vector<float>, 2> last;
    std::array<rt::GenerateOptions, 2> options;
    std::array<rt::Generation, 2> outputs;
    std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> sessions;
    struct Cleanup {
      decltype(sessions)& owned;
      ~Cleanup() {
        for (auto& s : owned)
          if (s) {
            s->Cancel();
            const auto r = s->Finish();
            EXPECT_TRUE(r) << (r ? "" : r.error());
          }
      }
    } cleanup{sessions};
    for (std::uint32_t id = 0; id < 2; ++id) {
      if (auto r = branch(id).Clear(); !r) return r;
      if (auto r = branch(id).Prefill(std::span(seed).first(6 + id), last[id]); !r) return r;
      options[id].max_tokens = 2;
      options[id].stop = false;
    }
    if (sampling)
      options[0].sampling = execution::SamplingParams{.temperature = 0.7F, .top_k = 16};
    else
      options[0].keep_logits = true;
    const auto before = token_count();
    const auto sampled_before = model.counts().sampled_tokens;
    for (std::uint32_t id = 0; id < 2; ++id) {
      auto opened = branch(id).BeginGeneration(last[id], options[id], outputs[id]);
      if (!opened) return std::unexpected(opened.error());
      sessions[id] = std::move(*opened);
    }
    const std::array<rt::Llm::GenerationSession*, 2> active{sessions[0].get(), sessions[1].get()};
    if (auto r = model.RunGenerationWave(active); !r) return r;
    const auto sampled = model.counts().sampled_tokens - sampled_before;
    const std::uint64_t device = sampling && model.samples_on_device() ? 1U : 0U;
    if (sampled != device || token_count() - before != device)
      return std::unexpected(
          std::format("mixed wave selected {} greedy and {} sampled device tokens, not {} each",
                      token_count() - before, sampled, device));
    for (auto& s : sessions) {
      if (!s->done()) return std::unexpected("mixed wave did not finish");
      if (auto r = s->Finish(); !r) return r;
      s.reset();
    }
    if (outputs[0].tokens.size() != 2 || outputs[1].tokens.size() != 2 ||
        (!sampling && outputs[0].logits.size() != 2))
      return std::unexpected("mixed row outputs incomplete");
  }
  return {};
}
}  // namespace llmp::test
