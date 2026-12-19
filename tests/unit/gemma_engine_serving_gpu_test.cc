// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Gemma 2 and Gemma 3 served by the shared engine (D-107; runtime/
// serving.h over the component step source) on the approved artifacts
// (label `models`), through the runtime's server as the service drives it:
//
// - plain generation's device tokens and logit rows agree, alone and
//   joined, through an idle spill and a restored continuation (the
//   plain-token oracle, plain_token_serving_checks.h);
// - a lone prompt's head, sixteen greedy tokens with their logit rows, a
//   continuation's head and two owners' joined prompt heads are the same
//   from one server to the next (run-to-run exactness);
// - its state: a snapshot taken and restored, an idle spill and its
//   restore, a turn checkpoint's restore, and the conversation kept across
//   a restart with its turn checkpoint, each exactly the state and
//   continuation it left;
// - two owners' joined prompts of unequal lengths across the local ring's
//   wrap, built ahead, with the state prepared ahead: heads and states
//   exact from one server to the next, and through a spill, a kept
//   restart and a restore, with the continuation's head;
// - Gemma 3 at an admitted 8,448 context: an 8,192-token prompt in 128-row
//   chunks and its continuation, exact through a spill and restore;
// - the server's swap transactions on these models: the diagnostic budget
//   cap's admission, a partial cached switch that retains the other
//   model's weights, a failed partial load that preserves caches and
//   recreates the saved record, and a state preparation the server must
//   stop on rather than destroy (Gemma 3).
//
// What the retired M3 classes' controls covered beyond these now lives in
// the shared pieces' own tests: the slot lifecycle's restore, adoption,
// selection and quarantine rules (slot_lifecycle_test), the runner's waves,
// lookahead and capture (model_runner_test, engine_llm_test) and the
// kept-record versions (kept_state_test, engine_llm_test).

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <optional>
#include <print>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "engine/live_state.h"
#include "engine/paged_node.h"
#include "execution/sampling.h"
#include "plain_token_serving_checks.h"
#include "platform/crash_policy.h"
#include "memory/reclaim.h"
#include "runtime/memory_guard.h"
#include "runtime/runtime.h"
#include "runtime/serving.h"
#include "support/golden.h"
#include "tokenizer_fixtures.h"
#include "v1_frozen.h"

namespace llmp::runtime {
// The spill budget, set in whole GiB by configuration, made small enough
// for a test's few-MiB conversations (M6 P4's admission checks).
struct ServerTestAccess {
  static std::uint64_t& spill_budget(Server& s) { return s.spill_budget_; }
};
}  // namespace llmp::runtime

namespace {

namespace rt = llmp::runtime;
namespace en = llmp::engine;
namespace cfg = llmp::config;
namespace fs = std::filesystem;

// The published v1 artifacts (tests/support/v1_frozen.h: the store's
// v1-ids.json names them), all in one store; empty when absent.
std::string Published(std::string_view name) {
  return llmp::test_support::V1IdNamed(name).value_or("");
}

bool Same(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

bool Finite(const std::vector<float>& row, std::size_t width) {
  return row.size() == width && std::ranges::all_of(row, [](float v) { return std::isfinite(v); });
}

// The prompt of `owner`, `rows` tokens long (a repeated seed, as the
// serving fixtures use).
std::vector<std::int32_t> Tokens(std::uint32_t owner, std::size_t rows, std::size_t salt = 0) {
  constexpr std::array<std::int32_t, 6> seed{2, 818, 5279, 529, 7001, 563};
  std::vector<std::int32_t> out(rows);
  for (std::size_t i = 0; i < rows; ++i) {
    out[i] = seed[(i + (owner * 3) + (i / 7) + salt) % seed.size()];
  }
  return out;
}

class GemmaEngineServingGpu : public ::testing::TestWithParam<std::uint32_t> {
 protected:
  // The parent's scratch, for a death test's re-executed child.
  static constexpr const char* kDeathScratch = "LLMP_GEMMA_DEATH_TEST_SCRATCH";
  struct Lifetime {
    cfg::NodeConfig config;
    cfg::RuntimeRoles roles;
    rt::ServingOptions options;
    std::unique_ptr<rt::Server> server;
  };
  std::unique_ptr<Lifetime> life = std::make_unique<Lifetime>();
  rt::Llm* model = nullptr;
  fs::path scratch;
  std::FILE* log = nullptr;
  bool retirement_failed = false;
  // The server's log to the process's own stderr (a death test matches it),
  // or to a file the test reads back.
  bool log_to_stderr = false;
  rt::SwapParts first_activation;

  // The published v1 Gemma 2, Gemma 3 and Gemma 4 26B-A4B artifacts.
  std::string gemma2 = Published("gemma2"), gemma3 = Published("gemma3"),
              gemma4 = Published("gemma26");
  std::uint32_t Vocab() const { return GetParam() == 2 ? 256000U : 262208U; }
  // A ring cell count that two owners' prompts pass: the local layers'
  // ring (window and chunk, padded to 256 cells).
  std::uint32_t Ring() const { return GetParam() == 2 ? 4352U : 1280U; }
  // Whether the store holds the published v1 artifact `id` (v1-ids.json's
  // `name`). Cases skip first on an artifact the store does not hold
  // (LLMP_SKIP_UNLESS_PUBLISHED); this fails the case on anything less than a
  // published ID with its directory.
  static ::testing::AssertionResult Held(std::string_view name, const std::string& id) {
    const fs::path store = llmp::test_support::V1Store();
    std::error_code error;
    if (!id.empty() && fs::is_directory(store / id, error)) return ::testing::AssertionSuccess();
    return ::testing::AssertionFailure()
           << "no published v1 " << name << (id.empty() ? "" : " " + id) << " in " << store;
  }

  void SetUp() override {
    const fs::path installed = llmp::test_support::V1Store();
    std::error_code error;
    LLMP_SKIP_UNLESS_PUBLISHED(GetParam() == 2 ? "gemma2" : "gemma3");
    ASSERT_TRUE(GetParam() == 2 ? Held("gemma2", gemma2) : Held("gemma3", gemma3));
    // Spill files need direct I/O: scratch in the build tree.
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    fs::create_directories(root, error);
    // A death test's child (re-executed: the threadsafe style) works in its
    // parent's scratch, which the parent removes; it never returns to
    // TearDown.
    const char* parents = std::getenv(kDeathScratch);  // NOLINT(concurrency-mt-unsafe)
    if (parents != nullptr) {
      scratch = parents;
    } else {
      std::string name = (root / "gemma-engine-XXXXXX").string();
      ASSERT_NE(mkdtemp(name.data()), nullptr);
      scratch = name;
    }
    life->roles.installed = installed;
    life->roles.spill = scratch / "spill";
    life->roles.state = scratch / "state";
    for (const auto& path : {life->roles.spill, life->roles.state}) {
      if (parents != nullptr) continue;
      ASSERT_TRUE(fs::create_directory(path));
      ASSERT_EQ(chmod(path.c_str(), 0700), 0);
    }
    cfg::ModelEntry entry;
    entry.name = "gemma";
    entry.artifact = GetParam() == 2 ? gemma2 : gemma3;
    entry.overrides["context"] = std::int64_t{GetParam() == 2 ? 8192 : 4096};
    entry.overrides["prefill_chunk"] = std::int64_t{128};
    entry.overrides["max_slots"] = std::int64_t{2};
    // These tests compare requests and servers bit for bit: plain decode
    // throughout. History-copy drafts (on by default for GGUF Gemma 3 since
    // c6f1a75f3, Gemma 2 since abfdd3e84) propose from a request's own
    // history (these prompts repeat a seed) and from earlier requests' (the
    // cross-history pool, 46885f974), so one request may decode plain and
    // the next verify multi-row steps, which differ in bits without
    // exact_verify (RE-105).
    entry.overrides["history_rows"] = std::int64_t{0};
    life->config.models.push_back(entry);
    log = std::tmpfile();
    ASSERT_NE(log, nullptr);
  }

  // A server with the family on the engine, `owners` request slots
  // selected.
  rt::Status Start(std::size_t owners = 2) {
    life->server = std::make_unique<rt::Server>(life->config, life->roles, life->options,
                                                log_to_stderr ? stderr : log);
    if (auto r = life->server->Start(true); !r) return r;
    model = dynamic_cast<rt::Llm*>(life->server->Find("gemma"));
    if (model == nullptr) return std::unexpected("configured Gemma model missing");
    if (dynamic_cast<rt::Llm*>(model) == nullptr) {
      return std::unexpected("the family is not on the component engine");
    }
    first_activation = {};
    if (auto r = life->server->Activate(*model, first_activation); !r) return r;
    return Select(owners);
  }
  rt::Status Select(std::size_t count) {
    std::array<rt::Llm::Branch*, 2> branches{};
    for (std::size_t id = 0; id < count; ++id) {
      auto branch = model->branch(static_cast<std::uint32_t>(id));
      if (!branch) return std::unexpected(branch.error());
      branches[id] = *branch;
    }
    return life->server->SelectRequestBranches(*model, std::span(branches).first(count));
  }
  rt::Status Retire() {
    if (retirement_failed) return std::unexpected("prior server retirement unproven");
    if (!life->server) return {};
    const auto r = life->server->TearDown();
    retirement_failed = !r;
    if (r) {
      life->server.reset();
      model = nullptr;
    }
    return r;
  }
  void TearDown() override {
    const auto r = Retire();
    EXPECT_TRUE(r) << (r ? "" : r.error());
    if (!r) {
      std::ignore = life.release();
      return;
    }
    if (log != nullptr) (void)std::fclose(log);
    if (!scratch.empty()) fs::remove_all(scratch);
  }
  // The next arm starts with no kept metadata or spill backing. It keeps the
  // startup kernel tuning, as a restart on this machine does: a fresh race
  // picks kernels by wall time, and a flipped near tie changes their bits,
  // so two servers are one composition only with one tuning (rule 11).
  void ClearStorage() {
    const fs::path kernels = life->roles.state / "tuning/kernels", aside = scratch / "kernels";
    std::error_code error;
    fs::rename(kernels, aside, error);  // absent when nothing was raced
    for (const auto& path : {life->roles.spill, life->roles.state}) {
      fs::remove_all(path);
      ASSERT_TRUE(fs::create_directory(path));
      ASSERT_EQ(chmod(path.c_str(), 0700), 0);
    }
    if (!error) {
      ASSERT_TRUE(fs::create_directory(kernels.parent_path()));
      ASSERT_EQ(chmod(kernels.parent_path().c_str(), 0700), 0);
      fs::rename(aside, kernels, error);
      ASSERT_FALSE(error) << error.message();
    }
  }
  std::string Log() const {
    std::string text;
    (void)std::fflush(log);
    std::rewind(log);
    std::array<char, 4096> buffer{};
    for (std::size_t n = 0; (n = std::fread(buffer.data(), 1, buffer.size(), log)) > 0;) {
      text.append(buffer.data(), n);
    }
    return text;
  }
  rt::Llm::Branch& Branch(std::uint32_t id) { return **model->branch(id); }
  rt::Llm& Engine() { return dynamic_cast<rt::Llm&>(*model); }

  // Every stage's used state of `slot`, hashed (the engine's slots).
  std::expected<llmp::base::Sha256Digest, std::string> StateHash(std::uint32_t slot) {
    en::SlotLifecycle& slots = Engine().runner().slots();
    auto& node = life->server->node();
    constexpr std::uint64_t kPart = 1ULL << 20U;
    std::vector<llmp::catalog::ExtentId> staging;
    auto buffer = node.Pinned(kPart, 0, staging);
    if (!buffer) return std::unexpected(buffer.error());
    llmp::base::Sha256 hash;
    std::uint64_t bytes = 0;
    for (std::size_t stage = 0; stage < slots.stages(); ++stage) {
      for (const en::LiveState::Range& range : slots.live(slot, stage).used_ranges()) {
        for (std::uint64_t at = 0; at < range.bytes; at += kPart) {
          const en::LiveState::Range part{.region = stage,
                                          .offset = range.offset + at,
                                          .bytes = std::min(kPart, range.bytes - at)};
          en::LiveState::CopyRetirement retired = en::LiveState::CopyRetirement::kUnproven;
          const auto copied = slots.CopyState(slot, *buffer, std::span(&part, 1), true, &retired);
          if (retired == en::LiveState::CopyRetirement::kUnproven) node.KeepPinned(*buffer);
          if (!copied) {
            if (retired == en::LiveState::CopyRetirement::kProven) (void)node.FreePinned(*buffer);
            return std::unexpected(copied.error());
          }
          hash.Update(std::span(static_cast<const std::byte*>(*buffer), part.bytes));
          bytes += part.bytes;
        }
      }
    }
    if (auto r = node.FreePinned(*buffer); !r) return std::unexpected(r.error());
    if (bytes == 0) return std::unexpected("no state");
    return hash.Finish();
  }

  // Two owners' prompts of `rows` tokens in joined prompt waves (as the
  // service's driver runs them, the second owner first as independent
  // clients may arrive): each owner's head.
  rt::Status JoinedPrompts(std::array<std::uint32_t, 2> rows,
                           std::array<std::vector<float>, 2>& heads) {
    std::array<std::vector<std::int32_t>, 2> tokens{Tokens(0, rows[0]), Tokens(1, rows[1])};
    struct Sessions {
      std::array<std::unique_ptr<rt::Llm::PromptSession>, 2> owned;
      ~Sessions() {
        for (auto& session : owned) {
          if (session) {
            session->Cancel();
            const auto r = session->Finish();
            EXPECT_TRUE(r) << (r ? "" : r.error());
          }
        }
      }
    } sessions;
    for (std::uint32_t id = 0; id < 2; ++id) {
      if (auto r = Branch(id).Clear(); !r) return r;
      auto begun = Branch(id).BeginPrompt(tokens[id]);
      if (!begun) return std::unexpected(begun.error());
      sessions.owned[id] = std::move(*begun);
      if (auto r = sessions.owned[id]->Advance(); !r) return r;
    }
    while (!sessions.owned[0]->done() || !sessions.owned[1]->done()) {
      std::array<rt::Llm::PromptSession*, 2> active{};
      std::size_t count = 0;
      for (const auto id : {1U, 0U}) {
        if (!sessions.owned[id]->done() &&
            (count == 0 || active[0]->CanJoin(*sessions.owned[id]))) {
          active[count++] = sessions.owned[id].get();
        }
      }
      const std::array<rt::PrefillGoOn, 2> callbacks{};
      if (auto r = model->RunPromptWave(std::span(active).first(count),
                                        std::span(callbacks).first(count));
          !r) {
        return r;
      }
      for (const auto* session : std::span(active).first(count)) {
        if (!session->last_unit_result()) return session->last_unit_result();
      }
    }
    for (std::uint32_t id = 0; id < 2; ++id) {
      heads[id] = sessions.owned[id]->last();
      if (Branch(id).history() != tokens[id]) return std::unexpected("a joined history differs");
      if (auto r = sessions.owned[id]->Finish(); !r) return r;
      sessions.owned[id].reset();
    }
    return {};
  }

  // A lone owner's prompt, sixteen greedy tokens with their rows, and the
  // continuation's head.
  struct Lone {
    std::vector<float> head;
    rt::Generation generation;
    std::vector<float> continued;
  };
  rt::Status LonePrompt(Lone& out) {
    if (auto r = Select(1); !r) return r;
    if (auto r = Branch(0).Clear(); !r) return r;
    const auto tokens = Tokens(0, 1285);
    if (auto r = Branch(0).Prefill(tokens, out.head); !r) return r;
    rt::GenerateOptions options;
    options.max_tokens = 16;
    options.stop = false;
    options.keep_logits = true;
    if (auto r = Branch(0).Generate(out.head, options, out.generation); !r) return r;
    if (out.generation.tokens.size() != 16) return std::unexpected("short generation");
    const std::array<std::int32_t, 1> anchor{out.generation.tokens.back()};
    if (auto r = Branch(0).Prefill(anchor, out.continued); !r) return r;
    return Select(2);
  }

  // A restore of `branch`'s spilled history, run as the server's driver
  // does (a prompt that reuses all of it).
  static rt::Status RestoreBranch(rt::Llm::Branch& branch,
                                  const std::vector<std::int32_t>& tokens) {
    auto restoring = branch.BeginPrompt(tokens, 0, false, true);
    if (!restoring) return std::unexpected(restoring.error());
    rt::Status run;
    while (!(*restoring)->done() && (run = (*restoring)->Advance())) {
    }
    if (!run) (*restoring)->Cancel();
    const auto finished = (*restoring)->Finish();
    if (!run) return run;
    if (!finished) return finished;
    if ((*restoring)->reused() != tokens.size()) return std::unexpected("a restore reused less");
    return {};
  }

  // Two owners' prompts passing the local ring, hashed, and the
  // continuation heads they give.
  struct Wrapped {
    std::array<std::vector<float>, 2> heads, next;
    std::array<llmp::base::Sha256Digest, 2> state{};
    std::array<std::vector<std::int32_t>, 2> history;
  };
  std::array<std::uint32_t, 2> WrapRows() const { return {Ring() + 256U, Ring() + 384U}; }
  rt::Status WrappedPrompts(Wrapped& out) {
    if (auto r = JoinedPrompts(WrapRows(), out.heads); !r) return r;
    const auto& runner = Engine().runner();
    // The joined prompts were built ahead and the state prepared ahead, and
    // nothing is left pending.
    if (runner.lookahead_stats().built == 0 || runner.lookahead_stats().captured_ahead == 0) {
      return std::unexpected("no step was built and captured ahead");
    }
    if (runner.coverage().violations != 0) return std::unexpected("uncovered memory");
    if (life->server->node().has_pending_state_preparation()) {
      return std::unexpected("a state preparation is still linked");
    }
    for (std::uint32_t id = 0; id < 2; ++id) {
      if (!Finite(out.heads[id], Vocab())) return std::unexpected("a head is incomplete");
      if (Engine().runner().slots().positions(id) != WrapRows()[id]) {
        return std::unexpected("a completed cursor differs");
      }
      out.history[id] = Branch(id).history();
      auto hashed = StateHash(id);
      if (!hashed) return std::unexpected(hashed.error());
      out.state[id] = *hashed;
    }
    return {};
  }
};

// The tests of Gemma 3 alone, in a suite of their own.
class GemmaEngineGemma3Gpu : public GemmaEngineServingGpu {};

class GemmaEngineNativeV1Gpu : public GemmaEngineServingGpu {};

TEST_P(GemmaEngineNativeV1Gpu, PublishedGemma2HeadsTokensStateAndSpillContinuationAreFrozen) {
  // The published v1 artifact against the frozen digests, which hold what
  // the pinned v0 import produced bit for bit before serving became v1-only
  // (D-118). This test never imports or rewrites model payloads.
  struct Result {
    std::array<std::vector<float>, 2> heads, continued;
    std::array<rt::Generation, 2> generated;
    std::array<std::vector<std::int32_t>, 2> histories;
    std::array<llmp::base::Sha256Digest, 2> state, resumed;
  };
  // Two owners * (two heads + four logit rows) = 12 rows. Pay 32 MiB while
  // retained, including their small metadata, inside the same 16 GiB
  // execution cap. Payload/state copies have normal node charges.
  static_assert(12ULL * 256000 * sizeof(float) + (2ULL << 20U) <= (32ULL << 20U));
  life->options.diagnostic_startup_host_bytes = 32ULL << 20U;
  life->options.diagnostic_budget_cap_bytes = 16ULL << 30U;
  Result result;
  const auto started = Start();
  ASSERT_TRUE(started) << (started ? "" : started.error());
  ASSERT_TRUE(JoinedPrompts({7, 11}, result.heads));
  rt::GenerateOptions options;
  options.max_tokens = 4;
  options.stop = false;
  options.keep_logits = true;
  for (std::uint32_t owner = 0; owner < 2; ++owner) {
    const auto generated =
        Branch(owner).Generate(result.heads[owner], options, result.generated[owner]);
    ASSERT_TRUE(generated) << (generated ? "" : generated.error());
    ASSERT_EQ(result.generated[owner].tokens.size(), 4U);
    ASSERT_EQ(result.generated[owner].logits.size(), 4U);
    result.histories[owner] = Branch(owner).history();
    auto state = StateHash(owner);
    ASSERT_TRUE(state) << (state ? "" : state.error());
    result.state[owner] = *state;
  }
  ASSERT_TRUE(life->server->EndRequestBranches(*model));
  for (std::uint32_t owner = 0; owner < 2; ++owner) ASSERT_TRUE(model->SpillIdle(Branch(owner)));
  ASSERT_TRUE(Select(2));
  for (std::uint32_t owner = 0; owner < 2; ++owner) {
    auto prompt = result.histories[owner];
    prompt.push_back(result.generated[owner].tokens.back());
    std::uint32_t reused = 0;
    const auto resumed = Branch(owner).PreparePrompt(prompt, 0, result.continued[owner], reused);
    ASSERT_TRUE(resumed) << (resumed ? "" : resumed.error());
    EXPECT_EQ(reused + 1, prompt.size());
    auto state = StateHash(owner);
    ASSERT_TRUE(state) << (state ? "" : state.error());
    result.resumed[owner] = *state;
  }
  EXPECT_EQ(Engine().runner().coverage().violations, 0U);
  ASSERT_TRUE(life->server->EndRequestBranches(*model));
  llmp::test_support::FrozenDigests frozen("gemma_Gemma2");
  for (std::uint32_t owner = 0; owner < 2; ++owner) {
    ASSERT_TRUE(Finite(result.heads[owner], Vocab()));
    ASSERT_TRUE(Finite(result.continued[owner], Vocab()));
    for (const auto& row : result.generated[owner].logits) ASSERT_TRUE(Finite(row, Vocab()));
    const auto o = std::to_string(owner);
    using llmp::test_support::HexOfFloats;
    using llmp::test_support::HexOfInts;
    using llmp::test_support::HexOfRows;
    frozen.Expect("heads." + o, HexOfFloats(result.heads[owner]));
    frozen.Expect("tokens." + o, llmp::test_support::JoinTokens(result.generated[owner].tokens));
    frozen.Expect("logits." + o, HexOfRows(result.generated[owner].logits));
    frozen.Expect("history." + o, HexOfInts(result.histories[owner]));
    frozen.Expect("state." + o, llmp::base::ToHex(result.state[owner]));
    frozen.Expect("continued." + o, HexOfFloats(result.continued[owner]));
    frozen.Expect("resumed." + o, llmp::base::ToHex(result.resumed[owner]));
  }
}

TEST_P(GemmaEngineNativeV1Gpu, MixedCausalAndMixedOutputsMatchSeparateBaselineAndMeasureTiming) {
  struct CausalObserved {
    std::vector<std::int32_t> tokens;
    std::vector<std::vector<float>> decode_rows;
    std::vector<float> prefill_head;
    std::array<std::vector<std::int32_t>, 2> histories;
    std::array<llmp::base::Sha256Digest, 2> state{};
  };
  struct PlainObserved {
    std::array<std::vector<std::int32_t>, 2> tokens;
    std::vector<std::vector<float>> sampled_rows;
    std::array<std::vector<std::int32_t>, 2> histories;
    std::array<llmp::base::Sha256Digest, 2> state{};
  };
  struct SameMCausalObserved {
    std::int32_t decoded_token = -1;
    std::vector<float> decode_row;
    std::vector<float> prefill_head;
    std::array<llmp::base::Sha256Digest, 2> state{};
  };
  std::array<std::array<CausalObserved, 2>, 2> causal_arms;
  SameMCausalObserved same_m_prompt_baseline;
  std::array<SameMCausalObserved, 2> same_m_causal_modes;
  std::array<PlainObserved, 2> plain_arms;
  double separate_causal_us = 0.0, mixed_causal_us = 0.0;
  double separate_workload_us = 0.0, mixed_workload_us = 0.0;
  double homog_decode_us = 0.0, separate_decode_us = 0.0, mixed_decode_us = 0.0;

  const auto prompt0 = Tokens(0, 64);
  const auto prompt1_63 = Tokens(1, 63);
  const auto prompt1 = Tokens(1, 200);

  for (std::size_t arm = 0; arm < 2; ++arm) {
    const bool mixed = arm == 1;
    life->options = {};
    life->options.diagnostic_mixed_causal = mixed;
    life->options.diagnostic_mixed_outputs = mixed;
    const auto started = Start(2);
    ASSERT_TRUE(started) << (started ? "" : started.error());
    EXPECT_EQ(model->supports_causal_waves(), mixed);

    // 1a. Same-M (M = 64) bit-for-bit GPU control: Owner 1 prefilling 63 rows at past=0 +
    // Owner 0 stepping 1 row at past=64 via RunPromptWave (arm 0) vs RunCausalWave (arm 1).
    if (!mixed) {
      ASSERT_TRUE(Branch(0).Clear());
      ASSERT_TRUE(Branch(1).Clear());
      std::vector<float> head0;
      ASSERT_TRUE(Branch(0).Prefill(prompt0, head0));
      ASSERT_TRUE(Finite(head0, Vocab()));
      const auto t0 =
          static_cast<std::int32_t>(std::distance(head0.begin(), std::ranges::max_element(head0)));
      auto prompt0_cont = prompt0;
      prompt0_cont.push_back(t0);
      auto ps0 = Branch(0).BeginPrompt(prompt0_cont, 0, false, true);
      ASSERT_TRUE(ps0) << (ps0 ? "" : ps0.error());
      ASSERT_TRUE((*ps0)->Advance());
      EXPECT_EQ((*ps0)->reused(), 64U);
      auto ps1 = Branch(1).BeginPrompt(prompt1_63);
      ASSERT_TRUE(ps1) << (ps1 ? "" : ps1.error());
      ASSERT_TRUE((*ps1)->Advance());
      const std::array<rt::Llm::PromptSession*, 2> prompts{ps1->get(), ps0->get()};
      const std::array<rt::PrefillGoOn, 2> callbacks{};
      ASSERT_TRUE(model->RunPromptWave(prompts, callbacks));
      ASSERT_TRUE((*ps1)->last_unit_result());
      ASSERT_TRUE((*ps0)->last_unit_result());
      ASSERT_TRUE((*ps1)->done());
      ASSERT_TRUE((*ps0)->done());
      same_m_prompt_baseline.prefill_head = (*ps1)->last();
      same_m_prompt_baseline.decode_row = (*ps0)->last();
      same_m_prompt_baseline.decoded_token = static_cast<std::int32_t>(
          std::distance(same_m_prompt_baseline.decode_row.begin(),
                        std::ranges::max_element(same_m_prompt_baseline.decode_row)));
      ASSERT_TRUE((*ps1)->Finish());
      ASSERT_TRUE((*ps0)->Finish());
      ps1->reset();
      ps0->reset();
      for (std::uint32_t slot = 0; slot < 2; ++slot) {
        auto sh = StateHash(slot);
        ASSERT_TRUE(sh) << sh.error();
        same_m_prompt_baseline.state[slot] = *sh;
      }
    } else {
      for (std::size_t mode = 0; mode < 2; ++mode) {
        const bool device_decode = mode == 1;
        ASSERT_TRUE(Branch(0).Clear());
        ASSERT_TRUE(Branch(1).Clear());
        std::vector<float> head0;
        ASSERT_TRUE(Branch(0).Prefill(prompt0, head0));
        ASSERT_TRUE(Finite(head0, Vocab()));
        rt::GenerateOptions gen_opts;
        gen_opts.max_tokens = 2;
        gen_opts.stop = false;
        gen_opts.keep_logits = !device_decode;
        rt::Generation gen_out;
        auto gs0 = Branch(0).BeginGeneration(head0, gen_opts, gen_out);
        ASSERT_TRUE(gs0) << (gs0 ? "" : gs0.error());
        auto ps1 = Branch(1).BeginPrompt(prompt1_63);
        ASSERT_TRUE(ps1) << (ps1 ? "" : ps1.error());
        ASSERT_TRUE((*ps1)->Advance());
        const std::array<rt::Llm::PromptSession*, 1> prompts{ps1->get()};
        const std::array<rt::PrefillGoOn, 1> callbacks{};
        const std::array<rt::Llm::GenerationSession*, 1> generations{gs0->get()};
        ASSERT_TRUE(model->RunCausalWave(prompts, callbacks, generations));
        ASSERT_TRUE((*ps1)->last_unit_result());
        ASSERT_TRUE((*ps1)->done());
        ASSERT_TRUE((*gs0)->done());
        same_m_causal_modes[mode].prefill_head = (*ps1)->last();
        ASSERT_TRUE((*ps1)->Finish());
        ASSERT_TRUE((*gs0)->Finish());
        ps1->reset();
        gs0->reset();
        ASSERT_EQ(gen_out.tokens.size(), 2U);
        same_m_causal_modes[mode].decoded_token = gen_out.tokens[1];
        if (!device_decode) {
          ASSERT_EQ(gen_out.logits.size(), 2U);
          same_m_causal_modes[mode].decode_row = std::move(gen_out.logits[1]);
        }
        for (std::uint32_t slot = 0; slot < 2; ++slot) {
          auto sh = StateHash(slot);
          ASSERT_TRUE(sh) << sh.error();
          same_m_causal_modes[mode].state[slot] = *sh;
        }
      }
    }

    // 1b. Mixed prefill + decode multi-chunk equivalence (Mode 0: logit rows; Mode 1: device-greedy
    // token).
    for (std::size_t mode = 0; mode < 2; ++mode) {
      const bool device_decode = mode == 1;
      ASSERT_TRUE(Branch(0).Clear());
      ASSERT_TRUE(Branch(1).Clear());
      std::vector<float> head0;
      ASSERT_TRUE(Branch(0).Prefill(prompt0, head0));
      ASSERT_TRUE(Finite(head0, Vocab()));

      rt::GenerateOptions gen_opts;
      gen_opts.max_tokens = 3;
      gen_opts.stop = false;
      gen_opts.keep_logits = !device_decode;
      rt::Generation gen_out;
      auto gen_session = Branch(0).BeginGeneration(head0, gen_opts, gen_out);
      ASSERT_TRUE(gen_session) << (gen_session ? "" : gen_session.error());
      auto prompt_session = Branch(1).BeginPrompt(prompt1);
      ASSERT_TRUE(prompt_session) << (prompt_session ? "" : prompt_session.error());
      ASSERT_TRUE((*prompt_session)->Advance());

      const auto before = Engine().counts();
      const std::array<rt::Llm::PromptSession*, 1> prompts{prompt_session->get()};
      const std::array<rt::PrefillGoOn, 1> callbacks{};
      const std::array<rt::Llm::GenerationSession*, 1> generations{gen_session->get()};
      if (!mixed) {
        EXPECT_FALSE(model->RunCausalWave(prompts, callbacks, generations));
      }
      for (unsigned step = 0; step < 2; ++step) {
        ASSERT_FALSE((*prompt_session)->done());
        ASSERT_FALSE((*gen_session)->done());
        if (mixed) {
          const auto ran = model->RunCausalWave(prompts, callbacks, generations);
          ASSERT_TRUE(ran) << (ran ? "" : ran.error());
        } else {
          ASSERT_TRUE(model->RunPromptWave(prompts, callbacks));
          ASSERT_TRUE(model->RunGenerationWave(generations));
        }
        ASSERT_TRUE((*prompt_session)->last_unit_result());
      }
      const auto after = Engine().counts();
      if (mixed) {
        EXPECT_EQ(after.joined_causal_steps - before.joined_causal_steps, 2U);
        EXPECT_EQ(after.joined_causal_rows - before.joined_causal_rows, 202U);
        EXPECT_EQ(after.greedy_tokens - before.greedy_tokens, device_decode ? 2U : 0U);
      } else {
        EXPECT_EQ(after.joined_causal_steps - before.joined_causal_steps, 0U);
        EXPECT_EQ(after.joined_causal_rows - before.joined_causal_rows, 0U);
      }
      ASSERT_TRUE((*prompt_session)->done());
      ASSERT_TRUE((*gen_session)->done());
      CausalObserved& obs = causal_arms[arm][mode];
      obs.prefill_head = (*prompt_session)->last();
      ASSERT_TRUE(Finite(obs.prefill_head, Vocab()));
      ASSERT_TRUE((*prompt_session)->Finish());
      ASSERT_TRUE((*gen_session)->Finish());
      prompt_session->reset();
      gen_session->reset();

      ASSERT_EQ(gen_out.tokens.size(), 3U);
      ASSERT_EQ(gen_out.logits.size(), device_decode ? 0U : 3U);
      for (const auto& row : gen_out.logits) ASSERT_TRUE(Finite(row, Vocab()));
      obs.tokens = std::move(gen_out.tokens);
      obs.decode_rows = std::move(gen_out.logits);
      obs.histories[0] = Branch(0).history();
      obs.histories[1] = Branch(1).history();
      for (std::uint32_t slot = 0; slot < 2; ++slot) {
        auto sh = StateHash(slot);
        ASSERT_TRUE(sh) << sh.error();
        obs.state[slot] = *sh;
      }
    }

    // Matched timing loop for prefill (128 + 72 rows) + decode (1 + 1 rows).
    constexpr unsigned kWarmup = 2, kTimed = 8;
    double elapsed_us = 0.0;
    for (unsigned iter = 0; iter < kWarmup + kTimed; ++iter) {
      ASSERT_TRUE(Branch(0).Clear());
      ASSERT_TRUE(Branch(1).Clear());
      std::vector<float> head0;
      ASSERT_TRUE(Branch(0).Prefill(prompt0, head0));
      rt::GenerateOptions gen_opts;
      gen_opts.max_tokens = 3;
      gen_opts.stop = false;
      gen_opts.keep_logits = false;
      rt::Generation gen_out;
      auto gen_session = Branch(0).BeginGeneration(head0, gen_opts, gen_out);
      ASSERT_TRUE(gen_session);
      auto prompt_session = Branch(1).BeginPrompt(prompt1);
      ASSERT_TRUE(prompt_session);
      ASSERT_TRUE((*prompt_session)->Advance());
      const std::array<rt::Llm::PromptSession*, 1> prompts{prompt_session->get()};
      const std::array<rt::PrefillGoOn, 1> callbacks{};
      const std::array<rt::Llm::GenerationSession*, 1> generations{gen_session->get()};
      const auto t0 = std::chrono::steady_clock::now();
      for (unsigned step = 0; step < 2; ++step) {
        if (mixed) {
          ASSERT_TRUE(model->RunCausalWave(prompts, callbacks, generations));
        } else {
          ASSERT_TRUE(model->RunPromptWave(prompts, callbacks));
          ASSERT_TRUE(model->RunGenerationWave(generations));
        }
      }
      const auto t1 = std::chrono::steady_clock::now();
      if (iter >= kWarmup) {
        elapsed_us += std::chrono::duration<double, std::micro>(t1 - t0).count() / 2.0;
      }
      ASSERT_TRUE((*prompt_session)->Finish());
      ASSERT_TRUE((*gen_session)->Finish());
    }
    if (mixed) {
      mixed_causal_us = elapsed_us / kTimed;
    } else {
      separate_causal_us = elapsed_us / kTimed;
    }

    // Timed whole cooperative workload (Owner 0 at generation start, Owner 1 prefilling 200 tokens
    // in 2 chunks, both completing 9 tokens of generation).
    double workload_us = 0.0;
    for (unsigned iter = 0; iter < kWarmup + kTimed; ++iter) {
      ASSERT_TRUE(Branch(0).Clear());
      ASSERT_TRUE(Branch(1).Clear());
      std::vector<float> head0;
      ASSERT_TRUE(Branch(0).Prefill(prompt0, head0));
      rt::GenerateOptions gen_opts;
      gen_opts.max_tokens = 9;
      gen_opts.stop = false;
      gen_opts.keep_logits = false;
      std::array<rt::Generation, 2> gen_out;
      std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> gen_sessions;
      auto opened0 = Branch(0).BeginGeneration(head0, gen_opts, gen_out[0]);
      ASSERT_TRUE(opened0);
      gen_sessions[0] = std::move(*opened0);
      auto prompt_session = Branch(1).BeginPrompt(prompt1);
      ASSERT_TRUE(prompt_session);
      ASSERT_TRUE((*prompt_session)->Advance());
      const std::array<rt::Llm::PromptSession*, 1> prompts{prompt_session->get()};
      const std::array<rt::PrefillGoOn, 1> callbacks{};
      const std::array<rt::Llm::GenerationSession*, 1> gen0{gen_sessions[0].get()};
      const auto t0 = std::chrono::steady_clock::now();
      for (unsigned step = 0; step < 2; ++step) {
        if (mixed) {
          ASSERT_TRUE(model->RunCausalWave(prompts, callbacks, gen0));
        } else {
          ASSERT_TRUE(model->RunPromptWave(prompts, callbacks));
        }
      }
      while (!(*prompt_session)->done()) {
        ASSERT_TRUE((*prompt_session)->Advance());
      }
      std::vector<float> head1 = (*prompt_session)->last();
      ASSERT_TRUE((*prompt_session)->Finish());
      prompt_session->reset();
      auto opened1 = Branch(1).BeginGeneration(head1, gen_opts, gen_out[1]);
      ASSERT_TRUE(opened1);
      gen_sessions[1] = std::move(*opened1);
      while (!gen_sessions[0]->done() || !gen_sessions[1]->done()) {
        std::array<rt::Llm::GenerationSession*, 2> active{};
        std::size_t count = 0;
        for (std::size_t id = 0; id < 2; ++id) {
          if (!gen_sessions[id]->done()) active[count++] = gen_sessions[id].get();
        }
        ASSERT_TRUE(model->RunGenerationWave(std::span(active).first(count)));
      }
      const auto t1 = std::chrono::steady_clock::now();
      if (iter >= kWarmup) {
        workload_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
      }
      for (std::size_t id = 0; id < 2; ++id) {
        ASSERT_TRUE(gen_sessions[id]->Finish());
        gen_sessions[id].reset();
      }
    }
    if (mixed) {
      mixed_workload_us = workload_us / kTimed;
    } else {
      separate_workload_us = workload_us / kTimed;
    }

    // 2. Mixed greedy + sampled plain decode equivalence and timing.
    {
      ASSERT_TRUE(Branch(0).Clear());
      ASSERT_TRUE(Branch(1).Clear());
      std::array<std::vector<float>, 2> heads;
      ASSERT_TRUE(Branch(0).Prefill(Tokens(0, 64), heads[0]));
      ASSERT_TRUE(Branch(1).Prefill(Tokens(1, 64), heads[1]));
      std::array<rt::GenerateOptions, 2> opts;
      opts[0].max_tokens = 9;
      opts[0].stop = false;
      opts[0].keep_logits = false;
      opts[1].max_tokens = 9;
      opts[1].stop = false;
      opts[1].keep_logits = true;
      opts[1].seed = 4242;
      opts[1].sampling = llmp::execution::SamplingParams{.temperature = 0.7F, .top_k = 16};
      std::array<rt::Generation, 2> out;
      std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> sessions;
      for (std::uint32_t id = 0; id < 2; ++id) {
        auto opened = Branch(id).BeginGeneration(heads[id], opts[id], out[id]);
        ASSERT_TRUE(opened) << (opened ? "" : opened.error());
        sessions[id] = std::move(*opened);
      }
      const auto before = Engine().counts();
      const std::array<rt::Llm::GenerationSession*, 2> both{sessions[0].get(), sessions[1].get()};
      for (unsigned step = 0; step < 8; ++step) {
        ASSERT_TRUE(model->RunGenerationWave(both));
      }
      const auto after = Engine().counts();
      EXPECT_EQ(after.joined_waves - before.joined_waves, 8U);
      EXPECT_EQ(after.greedy_tokens - before.greedy_tokens, mixed ? 8U : 0U);
      for (std::uint32_t id = 0; id < 2; ++id) {
        ASSERT_TRUE(sessions[id]->done());
        ASSERT_TRUE(sessions[id]->Finish());
        sessions[id].reset();
      }
      ASSERT_EQ(out[0].tokens.size(), 9U);
      ASSERT_EQ(out[1].tokens.size(), 9U);
      ASSERT_EQ(out[0].logits.size(), 0U);
      ASSERT_EQ(out[1].logits.size(), 9U);
      PlainObserved& obs = plain_arms[arm];
      obs.tokens[0] = std::move(out[0].tokens);
      obs.tokens[1] = std::move(out[1].tokens);
      obs.sampled_rows = std::move(out[1].logits);
      obs.histories[0] = Branch(0).history();
      obs.histories[1] = Branch(1).history();
      for (std::uint32_t slot = 0; slot < 2; ++slot) {
        auto sh = StateHash(slot);
        ASSERT_TRUE(sh) << sh.error();
        obs.state[slot] = *sh;
      }

      // Timed plain decode waves (joined homogeneous/mixed, and separate 1-slot in arm 0).
      for (const bool separate_slots : {false, true}) {
        if (separate_slots && mixed) continue;
        double wave_us = 0.0;
        for (unsigned iter = 0; iter < kWarmup + kTimed; ++iter) {
          ASSERT_TRUE(Branch(0).Clear());
          ASSERT_TRUE(Branch(1).Clear());
          ASSERT_TRUE(Branch(0).Prefill(Tokens(0, 64), heads[0]));
          ASSERT_TRUE(Branch(1).Prefill(Tokens(1, 64), heads[1]));
          opts[1].keep_logits = false;
          std::array<rt::Generation, 2> timed_out;
          for (std::uint32_t id = 0; id < 2; ++id) {
            auto opened = Branch(id).BeginGeneration(heads[id], opts[id], timed_out[id]);
            ASSERT_TRUE(opened);
            sessions[id] = std::move(*opened);
          }
          const std::array<rt::Llm::GenerationSession*, 2> active{sessions[0].get(),
                                                                  sessions[1].get()};
          const std::array<rt::Llm::GenerationSession*, 1> s0{sessions[0].get()};
          const std::array<rt::Llm::GenerationSession*, 1> s1{sessions[1].get()};
          const auto t0 = std::chrono::steady_clock::now();
          for (unsigned step = 0; step < 8; ++step) {
            if (separate_slots) {
              ASSERT_TRUE(model->RunGenerationWave(s0));
              ASSERT_TRUE(model->RunGenerationWave(s1));
            } else {
              ASSERT_TRUE(model->RunGenerationWave(active));
            }
          }
          const auto t1 = std::chrono::steady_clock::now();
          if (iter >= kWarmup) {
            wave_us += std::chrono::duration<double, std::micro>(t1 - t0).count() / 8.0;
          }
          for (std::uint32_t id = 0; id < 2; ++id) {
            ASSERT_TRUE(sessions[id]->Finish());
            sessions[id].reset();
          }
        }
        if (separate_slots) {
          separate_decode_us = wave_us / kTimed;
        } else if (mixed) {
          mixed_decode_us = wave_us / kTimed;
        } else {
          homog_decode_us = wave_us / kTimed;
        }
      }
    }

    EXPECT_EQ(Engine().runner().coverage().violations, 0U);
    ASSERT_TRUE(Retire());
    ASSERT_NO_FATAL_FAILURE(ClearStorage());
  }

  const auto argmax = [](std::span<const float> row) {
    return static_cast<std::int32_t>(std::distance(row.begin(), std::ranges::max_element(row)));
  };
  const auto max_abs_diff = [](std::span<const float> a, std::span<const float> b) {
    float d = 0.0F;
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
      const float diff = std::abs(a[i] - b[i]);
      if (!std::isfinite(diff)) return std::nanf("");
      d = std::max(d, diff);
    }
    return d;
  };
  for (std::size_t mode = 0; mode < 2; ++mode) {
    SCOPED_TRACE(std::format("same-M causal mode {}", mode));
    EXPECT_EQ(same_m_causal_modes[mode].decoded_token, same_m_prompt_baseline.decoded_token);
    EXPECT_TRUE(Same(same_m_causal_modes[mode].prefill_head, same_m_prompt_baseline.prefill_head));
    if (mode == 0) {
      EXPECT_TRUE(Same(same_m_causal_modes[mode].decode_row, same_m_prompt_baseline.decode_row));
    }
    EXPECT_EQ(same_m_causal_modes[mode].state, same_m_prompt_baseline.state);
  }
  for (std::size_t arm = 0; arm < 2; ++arm) {
    SCOPED_TRACE(std::format("causal arm {}", arm));
    // Within the same batch geometry, logit-row decode and device-greedy decode
    // produce bit-for-bit identical tokens, prefill heads, histories, and KV state.
    EXPECT_EQ(causal_arms[arm][0].tokens, causal_arms[arm][1].tokens);
    EXPECT_TRUE(Same(causal_arms[arm][0].prefill_head, causal_arms[arm][1].prefill_head));
    EXPECT_EQ(causal_arms[arm][0].histories, causal_arms[arm][1].histories);
    EXPECT_EQ(causal_arms[arm][0].state, causal_arms[arm][1].state);
  }
  for (std::size_t mode = 0; mode < 2; ++mode) {
    SCOPED_TRACE(std::format("causal mode {}", mode));
    EXPECT_EQ(causal_arms[0][mode].tokens, causal_arms[1][mode].tokens);
    EXPECT_EQ(argmax(causal_arms[0][mode].prefill_head), argmax(causal_arms[1][mode].prefill_head));
    EXPECT_LT(max_abs_diff(causal_arms[0][mode].prefill_head, causal_arms[1][mode].prefill_head),
              1.0F);
    ASSERT_EQ(causal_arms[0][mode].decode_rows.size(), causal_arms[1][mode].decode_rows.size());
    if (!causal_arms[0][mode].decode_rows.empty()) {
      EXPECT_TRUE(Same(causal_arms[0][mode].decode_rows[0], causal_arms[1][mode].decode_rows[0]));
      for (std::size_t r = 1; r < causal_arms[0][mode].decode_rows.size(); ++r) {
        EXPECT_EQ(argmax(causal_arms[0][mode].decode_rows[r]),
                  argmax(causal_arms[1][mode].decode_rows[r]))
            << "row " << r;
        EXPECT_LT(
            max_abs_diff(causal_arms[0][mode].decode_rows[r], causal_arms[1][mode].decode_rows[r]),
            1.0F)
            << "row " << r;
      }
    }
    EXPECT_EQ(causal_arms[0][mode].histories, causal_arms[1][mode].histories);
  }

  EXPECT_EQ(plain_arms[0].tokens, plain_arms[1].tokens);
  ASSERT_EQ(plain_arms[0].sampled_rows.size(), plain_arms[1].sampled_rows.size());
  for (std::size_t r = 0; r < plain_arms[0].sampled_rows.size(); ++r) {
    EXPECT_TRUE(Same(plain_arms[0].sampled_rows[r], plain_arms[1].sampled_rows[r])) << "row " << r;
  }
  EXPECT_EQ(plain_arms[0].histories, plain_arms[1].histories);
  EXPECT_EQ(plain_arms[0].state, plain_arms[1].state);

  std::println(
      "MIXED_EVAL_GEMMA2 separate_causal_us={:.1f} mixed_causal_us={:.1f} "
      "separate_workload_us={:.1f} mixed_workload_us={:.1f} "
      "homog_decode_us={:.1f} separate_decode_us={:.1f} mixed_decode_us={:.1f}",
      separate_causal_us, mixed_causal_us, separate_workload_us, mixed_workload_us, homog_decode_us,
      separate_decode_us, mixed_decode_us);
}

// A greedy and a sampled owner verified in one speculative wave, the greedy
// owner's result a row (homogeneous, the serving default) or a device token
// (mixed, Batching::mixed_greedy). The arms do not run the same arithmetic:
// the speculative policy drafts, pads and snaps a device-greedy owner's verify
// otherwise than a row owner's, and picks verify widths from measured step
// times, so the joined verify's rows (both owners') differ once the
// compositions part, and Gemma 4 26B-A4B is as sensitive to that order as
// llama.cpp is to its own ubatch size (m35-vq-verify-equivalence's golden:
// 17% argmax changes, 8% hard). So each arm is held, on its own, to a
// reference instead of to the other: every emitted token's context prefilled
// through llmpalooza's own single-owner path (an internal consistency
// reference, not an independent one), its head the row the verify stands for.
// The rates and bounds come from the independent llama.cpp golden
// (batch_sensitivity.json, gemma26 below the window, under bounds-v2.json's
// rule); independent quality coverage stays with the golden tests
// (verify_equivalence_gpu_test). Per arm, 24 rows an owner: the greedy owner's
// argmax and hard changes, and the sampled owner's kept rows' argmax and hard
// changes and mean KL, against the reference. Exact where it is owed: each
// owner's committed history is its prompt and its own tokens (no
// cross-request leak), a sampled token is among its own row's top-k, and the
// verify plan holds the expected per-owner kinds.
TEST_P(GemmaEngineNativeV1Gpu,
       MixedGreedyAndSampledSpeculativeVerifyMeetsReferenceAndMeasuresTiming) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma26", "gemma26-assistant");
  const std::string target = Published("gemma26");
  const std::string assistant = Published("gemma26-assistant");
  ASSERT_TRUE(Held("gemma26", target));
  ASSERT_TRUE(Held("gemma26-assistant", assistant));
  namespace golden = llmp::test_support::golden;
  constexpr std::string_view kExperiment = "m35-vq-verify-equivalence";
  // The bounds are the source tree's, not a golden output: read as a file.
  const fs::path bounds_path = golden::DefaultPaths().experiments / kExperiment / "bounds-v2.json";
  std::ifstream bounds_in(bounds_path, std::ios::binary);
  const std::string bounds_text((std::istreambuf_iterator<char>(bounds_in)),
                                std::istreambuf_iterator<char>());
  auto bounds_doc = llmp::base::json::Parse(bounds_text);
  ASSERT_TRUE(bounds_doc) << bounds_path << " does not parse";
  auto golden_doc = golden::LoadJson(kExperiment, "batch_sensitivity.json");
  ASSERT_TRUE(golden_doc) << golden_doc.error();
  const auto number = [](const llmp::base::json::Value& v,
                         std::initializer_list<std::string_view> path) {
    std::optional<llmp::base::json::Value> at = v;
    for (const std::string_view key : path) at = at ? at->find(key) : std::nullopt;
    const auto x = at ? at->float64() : std::nullopt;
    EXPECT_TRUE(x.has_value()) << "no number at " << *(path.end() - 1);
    return x.value_or(0.0);
  };
  const llmp::base::json::Value bounds = bounds_doc->root(), truth_ref = golden_doc->root();
  const auto ref = [&](std::string_view key) {
    return number(truth_ref, {"models", "gemma26", "regions", "below_window", key});
  };
  const double near_tie = number(bounds, {"near_tie"});
  ASSERT_EQ(near_tie, number(truth_ref, {"settings", "near_tie"}));
  ASSERT_GT(ref("rows"), 0.0);
  const double window_end = ref("end");
  // gemma26's vocabulary (Vocab() is the fixture's, gemma2's or gemma3's).
  constexpr std::size_t kGemma26Vocab = 262144;

  struct VerifyObserved {
    std::array<std::vector<std::int32_t>, 2> tokens;
    std::array<std::uint64_t, 2> drafted{}, accepted{};
    std::vector<std::vector<float>> sampled_rows;
  };
  std::array<VerifyObserved, 2> arms;
  // Against the reference, per arm: each owner's rows, argmax changes and
  // hard changes (batch_sensitivity.cc's definitions), and the sampled
  // owner's KL sum.
  struct Agreement {
    std::array<std::uint32_t, 2> rows{}, differs{}, hard{};
    std::array<double, 2> largest{};
    double sampled_kl = 0.0;
  };
  std::array<Agreement, 2> agreement;
  double homog_verify_us = 0.0, separate_verify_us = 0.0, mixed_verify_us = 0.0;

  std::array<std::vector<std::int32_t>, 2> prompts;
  constexpr std::array<std::int32_t, 6> seed{2, 818, 5279, 529, 7001, 563};
  for (int i = 0; i < 24; ++i) prompts[0].insert(prompts[0].end(), seed.begin(), seed.end());
  for (int i = 0; i < 25; ++i) prompts[1].insert(prompts[1].end(), seed.begin(), seed.end());

  for (std::size_t arm = 0; arm < 2; ++arm) {
    const bool mixed = arm == 1;
    life->config.models.clear();
    cfg::ModelEntry entry;
    entry.name = "gemma";
    entry.artifact = target;
    entry.drafter = assistant;
    entry.overrides["context"] = std::int64_t{4096};
    entry.overrides["prefill_chunk"] = std::int64_t{256};
    entry.overrides["max_slots"] = std::int64_t{2};
    entry.overrides["wave_form"] = std::string("speculative");
    life->config.models.push_back(entry);
    life->options = {};
    life->options.diagnostic_mixed_outputs = mixed;

    const auto started = Start(2);
    ASSERT_TRUE(started) << (started ? "" : started.error());
    ASSERT_TRUE(model->speculative());

    std::array<std::vector<float>, 2> heads;
    for (std::uint32_t id = 0; id < 2; ++id) {
      ASSERT_TRUE(Branch(id).Clear());
      ASSERT_TRUE(Branch(id).Prefill(prompts[id], heads[id]));
      ASSERT_TRUE(Finite(heads[id], 262144U));
    }

    std::array<rt::GenerateOptions, 2> opts;
    opts[0].max_tokens = 24;
    opts[0].stop = false;
    opts[0].keep_logits = false;
    opts[1].max_tokens = 24;
    opts[1].stop = false;
    opts[1].keep_logits = true;
    opts[1].seed = 4242;
    opts[1].sampling = llmp::execution::SamplingParams{.temperature = 0.7F, .top_k = 16};
    std::array<rt::Generation, 2> out;
    std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> sessions;
    for (std::uint32_t id = 0; id < 2; ++id) {
      auto opened = Branch(id).BeginGeneration(heads[id], opts[id], out[id]);
      ASSERT_TRUE(opened) << (opened ? "" : opened.error());
      sessions[id] = std::move(*opened);
    }

    const auto before = Engine().counts();
    for (unsigned wave = 0; wave < 32 && (!sessions[0]->done() || !sessions[1]->done()); ++wave) {
      std::array<rt::Llm::GenerationSession*, 2> active{};
      std::size_t count = 0;
      for (auto& s : sessions) {
        if (!s->done()) active[count++] = s.get();
      }
      ASSERT_TRUE(model->RunGenerationWave(std::span(active).first(count)));
    }
    const auto after = Engine().counts();
    EXPECT_GT(after.joined_waves, before.joined_waves);
    EXPECT_GT(after.speculative_units, before.speculative_units);
    EXPECT_GT(after.drafted, before.drafted);

    bool saw_expected_verify_shape = false;
    Engine().runner().plans().ForEach([&](const auto& plan) {
      const auto& shape = plan.key.shape;
      if (shape.stage == 0 && shape.phase == llmp::planner::Phase::kVerify &&
          shape.segments.size() == 2) {
        if (shape.segments[0].greedy == mixed && !shape.segments[1].greedy) {
          saw_expected_verify_shape = true;
        }
      }
    });
    EXPECT_TRUE(saw_expected_verify_shape) << "arm=" << arm;

    for (std::uint32_t id = 0; id < 2; ++id) {
      ASSERT_TRUE(sessions[id]->done());
      ASSERT_TRUE(sessions[id]->Finish());
      sessions[id].reset();
    }
    ASSERT_EQ(out[0].tokens.size(), 24U);
    ASSERT_EQ(out[1].tokens.size(), 24U);
    ASSERT_EQ(out[0].logits.size(), 0U);
    ASSERT_EQ(out[1].logits.size(), 24U);
    VerifyObserved& obs = arms[arm];
    obs.tokens[0] = std::move(out[0].tokens);
    obs.tokens[1] = std::move(out[1].tokens);
    obs.drafted = {out[0].drafted, out[1].drafted};
    obs.accepted = {out[0].accepted, out[1].accepted};
    obs.sampled_rows = std::move(out[1].logits);
    // Exact: each owner's committed history is its own prompt and tokens, no
    // other owner's and no rejected draft. The history holds the tokens the
    // state holds, so the last emitted token is there only when the final
    // verify fed it (an accepted draft); a token drawn from the last row is
    // pending, not yet in the state.
    for (std::uint32_t id = 0; id < 2; ++id) {
      std::vector<std::int32_t> committed = prompts[id];
      committed.insert(committed.end(), obs.tokens[id].begin(), obs.tokens[id].end());
      const std::vector<std::int32_t>& history = Branch(id).history();
      EXPECT_TRUE(history.size() + 1 >= committed.size() && history.size() <= committed.size() &&
                  std::ranges::equal(history, std::span(committed).first(history.size())))
          << "arm " << arm << " owner " << id << ": " << history.size() << " of "
          << committed.size() << " tokens";
    }

    // The reference: each emitted token's context prefilled for one owner alone.
    Agreement& agree = agreement[arm];
    for (std::uint32_t id = 0; id < 2; ++id) {
      for (std::size_t i = 0; i < obs.tokens[id].size(); ++i) {
        SCOPED_TRACE(std::format("arm {} owner {} token {}", arm, id, i));
        std::vector<std::int32_t> context = prompts[id];
        context.insert(context.end(), obs.tokens[id].begin(),
                       obs.tokens[id].begin() + static_cast<std::ptrdiff_t>(i));
        ASSERT_LT(static_cast<double>(context.size()), window_end);
        std::vector<float> truth;
        ASSERT_TRUE(Branch(0).Clear());
        ASSERT_TRUE(Branch(0).Prefill(context, truth));
        ASSERT_TRUE(Finite(truth, kGemma26Vocab));
        const auto token = static_cast<std::size_t>(obs.tokens[id][i]);
        ASSERT_LT(token, truth.size());
        const auto best =
            static_cast<std::size_t>(std::distance(truth.begin(), std::ranges::max_element(truth)));
        float second = -INFINITY;
        for (std::size_t j = 0; j < truth.size(); ++j) {
          if (j != best) second = std::max(second, truth[j]);
        }
        const double margin = double{truth[best]} - double{second};
        // The owner's choice: the greedy token, or the sampled owner's kept
        // row's argmax. An argmax change differs from the reference's; a
        // hard one where the reference's top-1 margin is above the near tie.
        const std::vector<float>* row = id == 1 ? &obs.sampled_rows[i] : nullptr;
        if (row != nullptr) ASSERT_TRUE(Finite(*row, truth.size()));
        const std::size_t choice =
            row == nullptr
                ? token
                : static_cast<std::size_t>(std::ranges::max_element(*row) - row->begin());
        ++agree.rows[id];
        if (choice != best) {
          ++agree.differs[id];
          if (margin > near_tie) {
            ++agree.hard[id];
            agree.largest[id] = std::max(agree.largest[id], margin);
          }
        }
        if (row == nullptr) continue;
        // Exact: a top-k draw (and a speculative verify's accept or residual
        // draw) never leaves its own row's top k.
        const auto above = std::ranges::count_if(*row, [&](float v) { return v > (*row)[token]; });
        EXPECT_LT(above, static_cast<std::ptrdiff_t>(opts[1].sampling->top_k)) << "token " << token;
        // KL(truth || row), as batch_sensitivity.cc scores a multi-row ubatch.
        const auto log_sum_exp = [](std::span<const float> v) {
          const double m = *std::ranges::max_element(v);
          double s = 0.0;
          for (const float x : v) s += std::exp(double{x} - m);
          return m + std::log(s);
        };
        const double lt = log_sum_exp(truth), lr = log_sum_exp(*row);
        double kl = 0.0;
        for (std::size_t j = 0; j < truth.size(); ++j) {
          const double pt = double{truth[j]} - lt;
          kl += std::exp(pt) * (pt - (double{(*row)[j]} - lr));
        }
        agree.sampled_kl += kl;
      }
    }

    // Matched timing loop: 4 speculative draft/verify rounds per iteration.
    constexpr unsigned kWarmup = 2, kTimed = 6;
    for (const bool separate_slots : {false, true}) {
      if (separate_slots && mixed) continue;
      double wave_us = 0.0;
      for (unsigned iter = 0; iter < kWarmup + kTimed; ++iter) {
        for (std::uint32_t id = 0; id < 2; ++id) {
          ASSERT_TRUE(Branch(id).Clear());
          ASSERT_TRUE(Branch(id).Prefill(prompts[id], heads[id]));
        }
        opts[0].max_tokens = 64;
        opts[1].max_tokens = 64;
        opts[1].keep_logits = false;
        std::array<rt::Generation, 2> timed_out;
        for (std::uint32_t id = 0; id < 2; ++id) {
          auto opened = Branch(id).BeginGeneration(heads[id], opts[id], timed_out[id]);
          ASSERT_TRUE(opened);
          sessions[id] = std::move(*opened);
        }
        const std::array<rt::Llm::GenerationSession*, 2> active{sessions[0].get(),
                                                                sessions[1].get()};
        const std::array<rt::Llm::GenerationSession*, 1> s0{sessions[0].get()};
        const std::array<rt::Llm::GenerationSession*, 1> s1{sessions[1].get()};
        const auto t0 = std::chrono::steady_clock::now();
        for (unsigned step = 0; step < 4; ++step) {
          if (separate_slots) {
            ASSERT_TRUE(model->RunGenerationWave(s0));
            ASSERT_TRUE(model->RunGenerationWave(s1));
          } else {
            ASSERT_TRUE(model->RunGenerationWave(active));
          }
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (iter >= kWarmup) {
          wave_us += std::chrono::duration<double, std::micro>(t1 - t0).count() / 4.0;
        }
        for (std::uint32_t id = 0; id < 2; ++id) {
          sessions[id]->Cancel();
          ASSERT_TRUE(sessions[id]->Finish());
          sessions[id].reset();
        }
      }
      if (separate_slots) {
        separate_verify_us = wave_us / kTimed;
      } else if (mixed) {
        mixed_verify_us = wave_us / kTimed;
      } else {
        homog_verify_us = wave_us / kTimed;
      }
    }

    EXPECT_EQ(Engine().runner().coverage().violations, 0U);
    ASSERT_TRUE(Retire());
    ASSERT_NO_FATAL_FAILURE(ClearStorage());
  }

  // bounds-v2.json's parity rule, per arm, with the golden's below-window
  // statistics as rates over that arm's rows (no spread term: below the
  // window the golden's two cache geometries agree). hard_extra stays an
  // absolute small-sample slack (it was +2 on the golden's 1,024 rows), not a
  // rate.
  const double hard_rate = ref("hard") / ref("rows");
  const double differs_rate = ref("argmax_differs") / ref("rows") +
                              number(bounds, {"parity", "argmax_differs_extra_fraction"});
  const double hard_extra = number(bounds, {"parity", "hard_extra"});
  const double kl_bound =
      ref("mean_kl") * (1.0 + number(bounds, {"parity", "mean_kl_ratio_extra"}));
  for (std::size_t arm = 0; arm < 2; ++arm) {
    SCOPED_TRACE(std::format("arm {}", arm));
    const Agreement& a = agreement[arm];
    for (std::size_t id = 0; id < 2; ++id) {
      SCOPED_TRACE(std::format("owner {}", id));
      ASSERT_EQ(a.rows[id], 24U);
      const double n = a.rows[id];
      EXPECT_LE(static_cast<double>(a.differs[id]), differs_rate * n);
      EXPECT_LE(static_cast<double>(a.hard[id]), hard_rate * n + hard_extra)
          << "largest margin " << a.largest[id];
    }
    const double mean_kl = a.sampled_kl / a.rows[1];
    EXPECT_LE(mean_kl, kl_bound);
    std::println(
        "MIXED_EVAL_VERIFY arm={} drafted={},{} accepted={},{} greedy differs={}/{} (bound "
        "{:.2f}) hard={} (bound {:.2f}, largest margin {:.3f}) sampled differs={}/{} (bound "
        "{:.2f}) hard={} (bound {:.2f}, largest margin {:.3f}) mean_kl={:.4f} (bound {:.4f})",
        arm, arms[arm].drafted[0], arms[arm].drafted[1], arms[arm].accepted[0],
        arms[arm].accepted[1], a.differs[0], a.rows[0], differs_rate * a.rows[0], a.hard[0],
        hard_rate * a.rows[0] + hard_extra, a.largest[0], a.differs[1], a.rows[1],
        differs_rate * a.rows[1], a.hard[1], hard_rate * a.rows[1] + hard_extra, a.largest[1],
        mean_kl, kl_bound);
  }
  std::println(
      "MIXED_EVAL_VERIFY homog_verify_us={:.1f} separate_verify_us={:.1f} mixed_verify_us={:.1f}",
      homog_verify_us, separate_verify_us, mixed_verify_us);
}

// A bounded public-alias opt-in screen. Cross-encoding quality is paired
// NLL on identical native-tokenized text; exact state/heads are required only
// when restoring the same lossy source. No original-weight or speed claim.
// Run once per lossy encoding (Q8_0, and Q4_0 since KVQ4).
class GemmaEngineQ8CacheGpu : public GemmaEngineServingGpu {
 protected:
  void AliasTeacherScores(std::string_view lossy, llmp::format::Encoding encoding,
                          std::uint64_t cell_bytes, std::uint64_t block_bytes);
};

TEST_P(GemmaEngineQ8CacheGpu, AliasTeacherScoresCheckpointSpillAndKeptContinuation) {
  AliasTeacherScores("q8_0", llmp::format::Encoding::kQ8_0, 1088U, 34U);
}

// Q4_0 at head size 256 refuses at configuration until KVQ4's gate covers
// that path (KVQ4-2 gated D64 and D128, docs/experiments/m35-kvq4); when it
// does, this runs AliasTeacherScores("q4_0", kQ4_0, 576 (32 blocks of 18
// bytes a 1,024-value cell), 18) again.
TEST_P(GemmaEngineQ8CacheGpu, Q4AliasRefusesAtConfiguration) {
  ASSERT_EQ(GetParam(), 2U);
  life->config.models.front().overrides["kv_cache_encoding"] = std::string("q4_0");
  const auto started = Start(1);
  ASSERT_FALSE(started);
  EXPECT_NE(started.error().find("head size 256"), std::string::npos) << started.error();
}

void GemmaEngineQ8CacheGpu::AliasTeacherScores(std::string_view lossy,
                                               llmp::format::Encoding encoding,
                                               std::uint64_t cell_bytes,
                                               std::uint64_t block_bytes) {
  ASSERT_EQ(GetParam(), 2U);  // Installed D256/positive-softcap artifact.
  constexpr std::string_view text =
      "A tensor's encoding is its numeric content: codes, scales, their formats and block "
      "geometry. Its layout is the byte arrangement: block interleave, scale placement, tile "
      "swizzle, alignment. The artifact names encodings independently of any kernel library "
      "and records layouts separately; a model may mix encodings tensor by tensor. Resident "
      "weights never grow beyond their source encoding. Decode never expands into device "
      "memory. A decode-shaped product reads each weight once.";
  static_assert(text.size() < 1024);
  // Existing source/graph hard-cap inventory plus <=32 MiB observations:
  // paired <=255 losses/IDs, tokenizer workspace, six full heads and JSON.
  // The former server retains that allowance until its replacement admits
  // the same payment. No completed GPU allocation survives successful Stop.
  life->options.diagnostic_startup_host_bytes = (4096ULL + 32) << 20U;
  life->options.diagnostic_budget_cap_bytes = 16ULL << 30U;
  life->options.keep_conversations = true;
  auto& entry = life->config.models.front();
  entry.overrides["context"] = std::int64_t{512};
  entry.overrides["prefill_chunk"] = std::int64_t{8};
  entry.overrides["max_slots"] = std::int64_t{1};
  std::unique_ptr<rt::Server> retired_server;
  std::array<std::vector<double>, 2> losses;
  std::array<std::uint64_t, 2> logical{}, reserved{};
  std::array<std::string, 2> layout_ids;
  std::vector<std::int32_t> ids;
  std::vector<float> last, continued, restored_head;
  llmp::base::Sha256 text_hash;
  text_hash.Update(text);
  RecordProperty("text_sha256", llmp::base::ToHex(text_hash.Finish()));
  const auto stop_with_payment = [&]() -> rt::Status {
    const auto stopped = life->server->TearDown();
    retirement_failed = !stopped;
    if (!stopped) return stopped;
    retired_server = std::move(life->server);
    model = nullptr;
    return {};
  };
  for (std::size_t arm = 0; arm < 2; ++arm) {
    entry.overrides["kv_cache_encoding"] = std::string(arm == 0 ? "f16" : lossy);
    const auto started = Start(1);
    ASSERT_TRUE(started) << (started ? "" : started.error());
    retired_server.reset();
    ASSERT_EQ(model->settings().kv_cache_encoding.value,
              arm == 0 ? std::string_view("f16") : lossy);
    const auto& layout = Engine().runner().slots().layout(0);
    ASSERT_EQ(layout.context, 512U);
    ASSERT_EQ(layout.items.size(), 52U);
    ASSERT_TRUE(layout.borrowed.empty());
    for (const auto& item : layout.items) {
      ASSERT_EQ(item.contract.encoding, arm == 0 ? llmp::format::Encoding::kF16 : encoding);
      ASSERT_EQ(item.contract.cell_bytes, arm == 0 ? 2048U : cell_bytes);
      logical[arm] += item.bytes;
    }
    reserved[arm] = layout.bytes;
    layout_ids[arm] = Engine().runner().slots().kept_layout_id();
    auto encoded = model->EncodeText(text);
    ASSERT_TRUE(encoded) << (encoded ? "" : encoded.error());
    ASSERT_GT(encoded->tokens.size(), 40U);
    ASSERT_LE(encoded->tokens.size(), 256U);
    if (arm == 0) ids = encoded->tokens;
    ASSERT_EQ(encoded->tokens, ids);
    losses[arm].reserve(ids.size() - 1);
    std::size_t at = 1;
    bool valid_rows = true;
    const auto scored =
        Branch(0).ScorePrompt(ids, last, [&](std::int32_t id, std::span<const float> row) {
          if (at >= ids.size() || id != ids[at] || row.size() != Vocab() ||
              !std::ranges::all_of(row, [](float v) { return std::isfinite(v); })) {
            valid_rows = false;
            return false;
          }
          const auto score = llmp::execution::ScoreToken(row, id, 0);
          if (!score || !std::isfinite(score->logprob)) {
            valid_rows = false;
            return false;
          }
          losses[arm].push_back(-score->logprob);
          ++at;
          return true;
        });
    ASSERT_TRUE(scored) << (scored ? "" : scored.error());
    ASSERT_TRUE(valid_rows);
    ASSERT_EQ(at, ids.size());
    ASSERT_EQ(losses[arm].size(), ids.size() - 1);
    ASSERT_TRUE(Finite(last, Vocab()));
    ASSERT_EQ(Engine().runner().coverage().violations, 0U);
    if (arm == 0) {
      ASSERT_TRUE(life->server->EndRequestBranches(*model));
      ASSERT_TRUE(stop_with_payment());
      ClearStorage();
    }
  }
  ASSERT_NE(layout_ids[0], layout_ids[1]);
  ASSERT_EQ(logical[1] * 64, logical[0] * block_bytes);
  // State controls start from a completed scorer, then a fresh same-Q8
  // request. No live scorer cursor is rewound.
  ASSERT_TRUE(Branch(0).Clear());
  const std::vector<std::int32_t> first(ids.begin(), ids.begin() + 36);
  auto other = first;
  std::copy_n(ids.begin() + 36, 4, other.begin() + 32);
  std::uint32_t reused = 0;
  ASSERT_TRUE(Branch(0).PreparePrompt(first, 32, last, reused));
  ASSERT_EQ(Branch(0).turn_checkpoints(), 1U);
  ASSERT_TRUE(Finite(last, Vocab()));
  const auto state = StateHash(0);
  ASSERT_TRUE(state) << (state ? "" : state.error());
  ASSERT_TRUE(Branch(0).PreparePrompt(other, 32, restored_head, reused));
  ASSERT_EQ(reused, 32U);
  ASSERT_TRUE(Branch(0).PreparePrompt(first, 32, restored_head, reused));
  ASSERT_EQ(reused, 32U);
  ASSERT_TRUE(Same(last, restored_head));
  const auto checkpoint_state = StateHash(0);
  ASSERT_TRUE(checkpoint_state);
  ASSERT_EQ(*checkpoint_state, *state);
  const std::array<std::int32_t, 1> anchor{ids[40]};
  ASSERT_TRUE(Branch(0).Prefill(anchor, continued));
  ASSERT_TRUE(Finite(continued, Vocab()));
  ASSERT_TRUE(Branch(0).PreparePrompt(first, 32, restored_head, reused));
  ASSERT_EQ(reused, 32U);
  const auto before_spill = StateHash(0);
  ASSERT_TRUE(before_spill);
  ASSERT_EQ(*before_spill, *state);
  auto retired = life->server->RetireRequestBranches(*model, true);
  ASSERT_TRUE(retired.result);
  ASSERT_TRUE(retired.references_retired);
  ASSERT_TRUE(model->SpillIdle(Branch(0)));
  ASSERT_TRUE(Branch(0).spilled());
  ASSERT_TRUE(Select(1));
  ASSERT_TRUE(RestoreBranch(Branch(0), first));
  const auto spilled_state = StateHash(0);
  ASSERT_TRUE(spilled_state);
  ASSERT_EQ(*spilled_state, *state);
  ASSERT_TRUE(Branch(0).Prefill(anchor, restored_head));
  ASSERT_TRUE(Same(continued, restored_head));
  ASSERT_TRUE(Branch(0).PreparePrompt(first, 32, restored_head, reused));
  ASSERT_EQ(reused, 32U);
  retired = life->server->RetireRequestBranches(*model, true);
  ASSERT_TRUE(retired.result);
  ASSERT_TRUE(retired.references_retired);
  ASSERT_TRUE(model->SpillIdle(Branch(0)));
  life->server->Persist(rt::Clock::now() + std::chrono::seconds(30), {});
  ASSERT_TRUE(stop_with_payment());
  const auto restarted = Start(1);
  ASSERT_TRUE(restarted) << (restarted ? "" : restarted.error());
  retired_server.reset();
  ASSERT_EQ(Engine().runner().slots().kept_layout_id(), layout_ids[1]);
  ASSERT_EQ(Branch(0).history(), first);
  ASSERT_TRUE(RestoreBranch(Branch(0), first));
  const auto kept_state = StateHash(0);
  ASSERT_TRUE(kept_state);
  ASSERT_EQ(*kept_state, *state);
  ASSERT_TRUE(Branch(0).Prefill(anchor, restored_head));
  ASSERT_TRUE(Same(continued, restored_head));
  ASSERT_EQ(Engine().runner().coverage().violations, 0U);
  llmp::base::Sha256 token_hash;
  token_hash.Update(std::as_bytes(std::span(ids)));
  RecordProperty("ids_sha256", llmp::base::ToHex(token_hash.Finish()));
  RecordProperty("targets", static_cast<int>(ids.size() - 1));
  RecordProperty("state_prefix", 36);
  RecordProperty("state_restores", 3);
  RecordProperty("continuation_heads", 2);
  RecordProperty("cache_head_dim", 256);
  std::string report = "[";
  for (std::size_t arm = 0; arm < 2; ++arm) {
    if (arm != 0) report += ',';
    report += std::format(
        "{{\"encoding\":\"{}\",\"logical_bytes\":{},\"reserved_bytes\":{},"
        "\"losses\":[",
        arm == 0 ? std::string_view("f16") : lossy, logical[arm], reserved[arm]);
    for (std::size_t i = 0; i < losses[arm].size(); ++i) {
      if (i != 0) report += ',';
      report += std::format("{:.17g}", losses[arm][i]);
    }
    report += "]}";
  }
  report += ']';
  ASSERT_LT(report.size(), 64U << 10U);
  RecordProperty("paired_quality", report);
  ASSERT_TRUE(life->server->EndRequestBranches(*model));
}

TEST_P(GemmaEngineServingGpu, PlainTokensAndRowsAgreeOnTheEngine) {
  const auto started = Start();
  ASSERT_TRUE(started) << (started ? "" : started.error());
  EXPECT_EQ(model->logit_width(), Vocab());
  const auto r = llmp::test::CheckPlainServing(
      *life->server, *model, Vocab(), [&](std::uint32_t id) { return StateHash(id); },
      [&] { return Engine().counts().greedy_tokens; });
  ASSERT_TRUE(r) << (r ? "" : r.error());
  EXPECT_EQ(Engine().runner().coverage().violations, 0U);
}

TEST_P(GemmaEngineServingGpu, HeadsTokensAndRowsAreTheSameFromOneServerToTheNext) {
  Lone want, got;
  std::array<std::vector<float>, 2> want_joined, got_joined;
  for (const bool second : {false, true}) {
    const auto started = Start();
    ASSERT_TRUE(started) << (started ? "" : started.error());
    Lone& lone = second ? got : want;
    auto& joined = second ? got_joined : want_joined;
    const auto ran = LonePrompt(lone);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
    const auto waves = JoinedPrompts({1285, 1413}, joined);
    ASSERT_TRUE(waves) << (waves ? "" : waves.error());
    std::println("GEMMA_ENGINE_CLASS family={} extra={}", GetParam(), model->extra());
    ASSERT_TRUE(Retire());
  }
  ASSERT_TRUE(Finite(want.head, Vocab()));
  EXPECT_TRUE(Same(got.head, want.head));
  EXPECT_EQ(got.generation.tokens, want.generation.tokens);
  // The sixteen greedy tokens of this prompt, as the M3 classes gave them
  // (the migration's gate held the engine's heads and tokens bit for bit to
  // theirs): the repeated seed's own pattern.
  const std::vector<std::int32_t> expected =
      GetParam() == 2
          ? std::vector<std::int32_t>(16, 235256)
          : std::vector<std::int32_t>{236743, 107,    818, 236743, 107,    818, 236743, 107,
                                      818,    236743, 107, 818,    236743, 107, 818,    236743};
  EXPECT_EQ(want.generation.tokens, expected);
  ASSERT_EQ(got.generation.logits.size(), want.generation.logits.size());
  for (std::size_t i = 0; i < want.generation.logits.size(); ++i) {
    ASSERT_TRUE(Finite(want.generation.logits[i], Vocab())) << "row " << i;
    EXPECT_TRUE(Same(got.generation.logits[i], want.generation.logits[i])) << "row " << i;
  }
  EXPECT_TRUE(Finite(want.continued, Vocab()));
  EXPECT_TRUE(Same(got.continued, want.continued));
  for (std::size_t id = 0; id < 2; ++id) {
    ASSERT_TRUE(Finite(want_joined[id], Vocab()));
    EXPECT_TRUE(Same(got_joined[id], want_joined[id])) << "owner " << id;
  }
}
TEST_P(GemmaEngineServingGpu, SnapshotSpillCheckpointAndRestartKeepTheState) {
  life->options.keep_conversations = true;
  ASSERT_TRUE(Start());
  // Owner 0: a prompt whose first 1,280 tokens are its turn's stable
  // prefix (a turn checkpoint there), then its continuation's head from a
  // snapshot taken and restored around it.
  const auto prefix = Tokens(0, 1280);
  auto first = prefix;
  const auto tail_a = Tokens(0, 9, 1), tail_c = Tokens(0, 7, 2);
  first.insert(first.end(), tail_a.begin(), tail_a.end());
  auto other = prefix;
  other.insert(other.end(), tail_c.begin(), tail_c.end());
  std::vector<float> last;
  std::uint32_t reused = 0;
  ASSERT_TRUE(Branch(0).PreparePrompt(first, 1280, last, reused));
  ASSERT_EQ(Branch(0).turn_checkpoints(), 1U);
  // The other prompt from the checkpoint, then the first again.
  std::vector<float> expected_other;
  ASSERT_TRUE(Branch(0).PreparePrompt(other, 1280, expected_other, reused));
  EXPECT_EQ(reused, 1280U);
  ASSERT_TRUE(Finite(expected_other, Vocab()));
  ASSERT_TRUE(Branch(0).PreparePrompt(first, 1280, last, reused));
  EXPECT_EQ(reused, 1280U);
  {
    // The same prompt prefilled from nothing: the same head.
    ASSERT_TRUE(Select(2));
    std::vector<float> fresh;
    ASSERT_TRUE(Branch(1).Prefill(other, fresh));
    EXPECT_TRUE(Same(fresh, expected_other));
    ASSERT_TRUE(Branch(1).Clear());
  }
  const auto state = StateHash(0);
  ASSERT_TRUE(state) << state.error();
  constexpr std::array<std::int32_t, 1> anchor{563};
  std::vector<float> expected_next;
  {
    ASSERT_TRUE(life->server->SaveSnapshot(*model));
    ASSERT_TRUE(Branch(0).Prefill(anchor, expected_next));
    ASSERT_TRUE(Finite(expected_next, Vocab()));
    ASSERT_TRUE(life->server->RestoreSnapshot(*model));
  }
  EXPECT_EQ(Branch(0).history(), first);
  const auto restored = StateHash(0);
  ASSERT_TRUE(restored) << restored.error();
  EXPECT_EQ(*restored, *state);
  // A diagnostic snapshot's restore drops the turn checkpoints
  // (Llm::RestoreState); the other prompt makes its prefix's again, and
  // the first prompt from it is the state it was.
  EXPECT_EQ(Branch(0).turn_checkpoints(), 0U);
  {
    std::vector<float> again;
    ASSERT_TRUE(Branch(0).PreparePrompt(other, 1280, again, reused));
    EXPECT_TRUE(Same(again, expected_other));
    ASSERT_EQ(Branch(0).turn_checkpoints(), 1U);
    ASSERT_TRUE(Branch(0).PreparePrompt(first, 1280, last, reused));
    EXPECT_EQ(reused, 1280U);
    const auto back = StateHash(0);
    ASSERT_TRUE(back) << back.error();
    EXPECT_EQ(*back, *state);
  }
  // An idle spill and its restore.
  {
    const auto retired = life->server->RetireRequestBranches(*model, true);
    ASSERT_TRUE(retired.result);
    ASSERT_TRUE(model->SpillIdle(Branch(0)));
    EXPECT_TRUE(Branch(0).spilled());
    ASSERT_TRUE(Select(2));
    auto restoring = Branch(0).BeginPrompt(first, 0, false, true);
    ASSERT_TRUE(restoring);
    rt::Status run;
    while (!(*restoring)->done() && (run = (*restoring)->Advance())) {
    }
    ASSERT_TRUE(run) << (run ? "" : run.error());
    ASSERT_TRUE((*restoring)->Finish());
    EXPECT_EQ((*restoring)->reused(), first.size());
    restoring->reset();
    const auto back = StateHash(0);
    ASSERT_TRUE(back) << back.error();
    EXPECT_EQ(*back, *state);
  }
  // Kept across a restart, the turn checkpoint too.
  {
    const auto retired = life->server->RetireRequestBranches(*model, true);
    ASSERT_TRUE(retired.result);
    ASSERT_TRUE(model->SpillIdle(Branch(0)));
    life->server->Persist(rt::Clock::now() + std::chrono::seconds(30), {});
    ASSERT_TRUE(Retire());
  }
  ASSERT_TRUE(Start());
  ASSERT_EQ(Branch(0).history(), first);
  EXPECT_EQ(Branch(0).turn_checkpoints(), 1U) << Log();
  {
    auto restoring = Branch(0).BeginPrompt(first, 0, false, true);
    ASSERT_TRUE(restoring);
    rt::Status run;
    while (!(*restoring)->done() && (run = (*restoring)->Advance())) {
    }
    ASSERT_TRUE(run) << (run ? "" : run.error());
    ASSERT_TRUE((*restoring)->Finish());
    EXPECT_EQ((*restoring)->reused(), first.size());
  }
  const auto kept = StateHash(0);
  ASSERT_TRUE(kept) << kept.error();
  EXPECT_EQ(*kept, *state);
  std::vector<float> next;
  ASSERT_TRUE(Branch(0).Prefill(anchor, next));
  EXPECT_TRUE(Same(next, expected_next));
  // The kept turn checkpoint restores the other prompt's prefix.
  std::vector<float> from_kept;
  ASSERT_TRUE(Branch(0).PreparePrompt(other, 1280, from_kept, reused));
  EXPECT_EQ(reused, 1280U);
  EXPECT_TRUE(Same(from_kept, expected_other));
  const std::string text = Log();
  EXPECT_EQ(text.find("kept conversation was refused"), std::string::npos) << text;
  std::println("GEMMA_ENGINE_STATE family={} snapshot=1 spill=1 checkpoint=1 kept=1 extra={}",
               GetParam(), model->extra());
}

TEST_P(GemmaEngineServingGpu, JoinedPromptsPastTheRingKeepHeadsStateAndRestartExactly) {
  life->options.keep_conversations = true;
  constexpr std::array<std::int32_t, 1> anchor{563};
  Wrapped want, got;
  // The uninterrupted owners: the prompts, then their continuations' heads.
  ASSERT_TRUE(Start());
  {
    const auto r = WrappedPrompts(want);
    ASSERT_TRUE(r) << (r ? "" : r.error());
    for (std::uint32_t id = 0; id < 2; ++id) {
      ASSERT_TRUE(Branch(id).Prefill(anchor, want.next[id]));
      ASSERT_TRUE(Finite(want.next[id], Vocab()));
    }
  }
  ASSERT_TRUE(Retire());
  ASSERT_NO_FATAL_FAILURE(ClearStorage());
  // The same prompts on a new server, then spilled, kept, restarted and
  // restored.
  ASSERT_TRUE(Start());
  {
    const auto r = WrappedPrompts(got);
    ASSERT_TRUE(r) << (r ? "" : r.error());
  }
  for (std::uint32_t id = 0; id < 2; ++id) {
    EXPECT_TRUE(Same(got.heads[id], want.heads[id])) << "owner " << id;
    EXPECT_EQ(got.state[id], want.state[id]) << "owner " << id;
  }
  {
    const auto retired = life->server->RetireRequestBranches(*model, true);
    ASSERT_TRUE(retired.result);
    ASSERT_TRUE(retired.references_retired);
    for (std::uint32_t id = 0; id < 2; ++id) {
      ASSERT_TRUE(model->SpillIdle(Branch(id)));
      EXPECT_TRUE(Branch(id).spilled());
    }
    life->server->Persist(rt::Clock::now() + std::chrono::seconds(30), {});
    ASSERT_TRUE(Retire());
  }
  ASSERT_TRUE(Start());
  for (std::uint32_t id = 0; id < 2; ++id) {
    ASSERT_EQ(Branch(id).history(), got.history[id]);
    const auto restored = RestoreBranch(Branch(id), got.history[id]);
    ASSERT_TRUE(restored) << (restored ? "" : restored.error());
    const auto state = StateHash(id);
    ASSERT_TRUE(state) << state.error();
    EXPECT_EQ(*state, want.state[id]) << "owner " << id;
    std::vector<float> next;
    ASSERT_TRUE(Branch(id).Prefill(anchor, next));
    EXPECT_TRUE(Same(next, want.next[id])) << "owner " << id;
  }
  EXPECT_EQ(Engine().runner().coverage().violations, 0U);
  const std::string text = Log();
  EXPECT_EQ(text.find("kept conversation was refused"), std::string::npos) << text;
  std::println("GEMMA_ENGINE_RING family={} rows={},{} state_exact=1 head_exact=1 restart_exact=1",
               GetParam(), WrapRows()[0], WrapRows()[1]);
}

// Gemma 3 at an admitted 8,448 context: an 8,192-token prompt in 128-row
// chunks (the public chunk), its continuation, and both through a spill and
// a restore, the same from one server to the next.
TEST_P(GemmaEngineGemma3Gpu, Admitted8448ContextKeepsAPromptItsContinuationAndASpillExact) {
  // BOS, then a fixed spread of vocabulary IDs: every comparison is with this
  // test's own first server, so the prompt needs depth, not text.
  std::vector<std::int32_t> prompt(8192, 2);
  for (std::uint32_t i = 1; i < prompt.size(); ++i)
    prompt[i] = static_cast<std::int32_t>(1000U + (i * 2654435761U) % 200000U);
  auto continued = prompt;
  continued.push_back(496);
  life->config.models.front().overrides["context"] = std::int64_t{8448};
  life->config.models.front().overrides["max_slots"] = std::int64_t{1};
  constexpr std::array<std::int32_t, 1> anchor{563};
  std::vector<float> want_head, want_next, want_after;
  llmp::base::Sha256Digest want_state{}, want_next_state{};
  for (const bool second : {false, true}) {
    ASSERT_TRUE(Start(1));
    ASSERT_FALSE(model->branch(1));
    auto& branch = Branch(0);
    std::vector<float> warm;
    ASSERT_TRUE(branch.Prefill(std::span(prompt).first(3), warm));
    ASSERT_TRUE(branch.Clear());
    model->DropPlans();
    auto begun = branch.BeginPrompt(prompt);
    ASSERT_TRUE(begun);
    rt::Status run;
    std::uint32_t chunks = 0;
    while (!(*begun)->done()) {
      const auto prior = Engine().runner().slots().positions(0);
      run = (*begun)->Advance();
      if (!run) break;
      const auto current = Engine().runner().slots().positions(0);
      EXPECT_EQ(current, branch.history().size());
      EXPECT_LE(current, 8192U);
      EXPECT_LE(current - prior, 128U);
      chunks += current > prior;
    }
    if (!run) (*begun)->Cancel();
    const auto finished = (*begun)->Finish();
    ASSERT_TRUE(run) << (run ? "" : run.error());
    ASSERT_TRUE(finished) << (finished ? "" : finished.error());
    EXPECT_EQ(chunks, 64U);
    const auto head = (*begun)->last();
    begun->reset();
    ASSERT_TRUE(Finite(head, 262208U));
    EXPECT_EQ(branch.history(), prompt);
    EXPECT_EQ(Engine().runner().slots().positions(0), 8192U);
    const auto state = StateHash(0);
    ASSERT_TRUE(state) << state.error();
    EXPECT_FALSE(life->server->node().has_pending_state_preparation());
    EXPECT_EQ(Engine().counts().joined_prefill_steps, 0U);
    std::vector<float> next;
    ASSERT_TRUE(branch.Prefill(std::span(continued).last(1), next));
    ASSERT_TRUE(Finite(next, 262208U));
    EXPECT_EQ(branch.history(), continued);
    EXPECT_EQ(Engine().runner().slots().positions(0), 8193U);
    const auto next_state = StateHash(0);
    ASSERT_TRUE(next_state) << next_state.error();
    // An idle spill and its restore keep the continued state exactly, and
    // the conversation goes on from it.
    {
      const auto retired = life->server->RetireRequestBranches(*model, true);
      ASSERT_TRUE(retired.result);
      ASSERT_TRUE(model->SpillIdle(branch));
      EXPECT_TRUE(branch.spilled());
      ASSERT_TRUE(Select(1));
      const auto restored = RestoreBranch(branch, continued);
      ASSERT_TRUE(restored) << (restored ? "" : restored.error());
      const auto back = StateHash(0);
      ASSERT_TRUE(back) << back.error();
      EXPECT_EQ(*back, *next_state);
    }
    std::vector<float> after;
    ASSERT_TRUE(branch.Prefill(anchor, after));
    ASSERT_TRUE(Finite(after, 262208U));
    EXPECT_EQ(Engine().runner().coverage().violations, 0U);
    if (!second) {
      want_head = head;
      want_state = *state;
      want_next = next;
      want_next_state = *next_state;
      want_after = after;
    } else {
      EXPECT_TRUE(Same(head, want_head));
      EXPECT_EQ(*state, want_state);
      EXPECT_TRUE(Same(next, want_next));
      EXPECT_EQ(*next_state, want_next_state);
      EXPECT_TRUE(Same(after, want_after));
      std::println(
          "GEMMA3_ADMITTED_8448 context=8448 owners=1 prompt=8192 continuation=8193 chunks={} "
          "state_exact=1 head_exact=1 continuation_exact=1 spill_exact=1",
          chunks);
    }
    ASSERT_TRUE(Retire());
  }
}

TEST_P(GemmaEngineServingGpu, DiagnosticBudgetCapLeavesDefaultsAndChecksActualAdmission) {
  EXPECT_FALSE(life->options.diagnostic_budget_cap_bytes);
  ASSERT_TRUE(Start());
  EXPECT_EQ(life->server->budget(), life->server->dynamic_budget());
  EXPECT_FALSE(first_activation.diagnostic.enabled);
  EXPECT_FALSE(life->server->node().backing_create_stats().timing.enabled);
  const std::array<std::int32_t, 6> prompt{2, 818, 5279, 529, 7001, 563};
  std::vector<float> expected;
  ASSERT_TRUE((*model->branch(0))->Prefill(prompt, expected));
  ASSERT_FALSE(expected.empty());
  ASSERT_TRUE(Retire());

  constexpr std::uint64_t kCap = std::uint64_t{16} << 30U;
  life->options.diagnostic_budget_cap_bytes = kCap;
  ASSERT_TRUE(Start());
  EXPECT_EQ(life->server->budget(), kCap);
  EXPECT_GE(life->server->dynamic_budget(), kCap);
  ASSERT_TRUE(first_activation.diagnostic.enabled);
  // A first load runs the swap's transaction too (M6 P2), with no outgoing
  // model: its eviction half is whatever inactive weights the room selected.
  EXPECT_TRUE(first_activation.diagnostic.eviction_split_available);
  EXPECT_GT(first_activation.diagnostic.ready.room_seconds,
            first_activation.diagnostic.requested.room_seconds);
  const auto& diagnostic = first_activation.diagnostic;
  EXPECT_FALSE(diagnostic.creates_loaded.timing.enabled);
  EXPECT_EQ(diagnostic.creates_loaded.timing.ordinary.completed +
                diagnostic.creates_loaded.timing.reserve.completed +
                diagnostic.creates_loaded.timing.park.completed,
            0U);
  EXPECT_EQ(diagnostic.creates_loaded.timing.ordinary.total_ns +
                diagnostic.creates_loaded.timing.reserve.total_ns +
                diagnostic.creates_loaded.timing.park.total_ns,
            0U);
  EXPECT_GT(diagnostic.creates_loaded.startup_pool_creates, 0U);
  // The first load took only handles the start made (no load created its
  // own); the pool's background refills toward its target within the
  // budget's headroom are D-124's (as amended 2026-10-25) and fail none.
  EXPECT_EQ(diagnostic.creates_loaded.ordinary_attempts, 0U);
  EXPECT_GE(diagnostic.creates_ready.reserve_attempts, diagnostic.creates_loaded.reserve_attempts);
  EXPECT_EQ(diagnostic.creates_ready.reserve_failures, 0U);
  EXPECT_EQ(diagnostic.creates_ready.ordinary_failures, 0U);
  std::vector<float> actual;
  ASSERT_TRUE((*model->branch(0))->Prefill(prompt, actual));
  ASSERT_EQ(actual.size(), expected.size());
  EXPECT_EQ(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)), 0);
  ASSERT_TRUE(Retire());

  // A cap below the startup payment refuses before anything is set up (the
  // default automatic startup pays its parser loan under the cap first).
  life->options.diagnostic_budget_cap_bytes = 1;
  const auto too_small = Start();
  EXPECT_FALSE(too_small);
  if (!too_small)
    EXPECT_NE(too_small.error().find("startup host allowance"), std::string::npos)
        << too_small.error();
  ASSERT_TRUE(Retire());
  // A cap above the startup payment but below the fixed memory and the
  // largest weights (over 3 GiB): the footprint check at the budget refuses.
  // (Under the automatic payment the parser loan, an inventory of about 9
  // GB, must fit the cap first, which is then above this model's
  // footprint; the fixed prepayment's 32 MiB leaves the check reachable.)
  life->options.diagnostic_startup_host_bytes = 32ULL << 20U;
  life->options.diagnostic_budget_cap_bytes = std::uint64_t{2} << 30U;
  const auto footprint = Start();
  EXPECT_FALSE(footprint);
  if (!footprint)
    EXPECT_NE(footprint.error().find("required startup footprint"), std::string::npos)
        << footprint.error();
  ASSERT_TRUE(Retire());
  life->options.diagnostic_startup_host_bytes = 0;
  // Automatic startup holds a cap past the ordinary dynamic budget to it.
  life->options.diagnostic_budget_cap_bytes = ~std::uint64_t{0};
  ASSERT_TRUE(Start());
  EXPECT_EQ(life->server->budget(), life->server->dynamic_budget() / (2ULL << 20U) * (2ULL << 20U));
  ASSERT_TRUE(Retire());
  // The fixed prepayment refuses it.
  life->options.diagnostic_startup_host_bytes = 32ULL << 20U;
  const auto too_large = Start();
  EXPECT_FALSE(too_large);
  if (!too_large)
    EXPECT_NE(too_large.error().find("ordinary dynamic budget"), std::string::npos)
        << too_large.error();
}

// Small real adapters exercise Server's shared transaction, not a second
// synthetic approximation of its request and restart-record behavior.
TEST_P(GemmaEngineServingGpu, PartialCachedSwitchReleasesRequestAndRetainsOtherWeights) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2", "gemma3");
  ASSERT_TRUE(Held("gemma2", gemma2));
  ASSERT_TRUE(Held("gemma3", gemma3));
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(other);
  life->options.diagnostic_budget_cap_bytes = std::uint64_t{16} << 30U;
  const auto started = Start();
  ASSERT_TRUE(started) << started.error();
  ASSERT_TRUE(first_activation.diagnostic.eviction_split_available);  // empty-victim Swap
  auto* peer = dynamic_cast<rt::Llm*>(life->server->Find("other"));
  ASSERT_NE(peer, nullptr);
  const std::array<std::int32_t, 6> prompt{2, 818, 5279, 529, 7001, 563};
  std::vector<float> expected;
  ASSERT_TRUE((*model->branch(0))->Prefill(prompt, expected));
  const auto first_weight_tick = model->weight_tick();
  std::uint64_t incoming_bytes = 0;
  ASSERT_TRUE(life->server->node().Call(
      [&]() -> rt::Status {
        for (const auto extent : peer->weights())
          incoming_bytes +=
              life->server->node().catalog().Describe(extent)->descriptor.size.value();
        return {};
      },
      "binding the zero-victim fixture's actual missing weight size"));
  const auto free = life->server->node().FreeBytes();
  ASSERT_TRUE(free);
  ASSERT_GE(*free, incoming_bytes);
  rt::SwapParts outgoing;
  ASSERT_TRUE(life->server->Activate(*peer, outgoing));
  ASSERT_TRUE(outgoing.diagnostic.eviction_split_available);
  EXPECT_LE(outgoing.diagnostic.requested_ns, outgoing.diagnostic.scheduler_started_ns);
  EXPECT_LE(outgoing.diagnostic.scheduler_started_ns, outgoing.diagnostic.scheduler_evicted_ns);
  EXPECT_LE(outgoing.diagnostic.scheduler_evicted_ns, outgoing.diagnostic.scheduler_loaded_ns);
  EXPECT_FALSE(outgoing.diagnostic.creates_loaded.timing.enabled);
  EXPECT_EQ(outgoing.diagnostic.creates_loaded.timing.create_serial, 0U);
  EXPECT_EQ(outgoing.diagnostic.creates_loaded.timing.park.completed, 0U);
  EXPECT_EQ(outgoing.diagnostic.creates_loaded.timing.park.total_ns, 0U);
  EXPECT_EQ(outgoing.diagnostic.creates_loaded.timing.park_metadata.completed +
                outgoing.diagnostic.creates_loaded.timing.park_stash.completed +
                outgoing.diagnostic.creates_loaded.timing.park_publication.completed,
            0U);
  EXPECT_GT(outgoing.diagnostic.eviction_prepare_seconds, 0);
  EXPECT_GE(outgoing.diagnostic.eviction_retire_seconds, 0);
  EXPECT_NEAR(
      outgoing.diagnostic.eviction_prepare_seconds + outgoing.diagnostic.eviction_retire_seconds,
      outgoing.evict, 1e-9);
  ASSERT_FALSE(life->server->node().InRequest(model->paged().stream()));
  EXPECT_GT(model->weight_tick(), first_weight_tick);
  EXPECT_EQ(outgoing.evicted_weight_bytes, 0U);
  EXPECT_GT(outgoing.retained_outgoing_weight_bytes, 0U);
  ASSERT_TRUE(life->server->FinishSwap(outgoing));
  const std::array<rt::Llm::Branch*, 1> one{*peer->branch(0)};
  ASSERT_TRUE(life->server->SelectRequestBranches(*peer, one));
  std::vector<float> peer_head;
  ASSERT_TRUE(one[0]->Prefill(prompt, peer_head));
  rt::SwapParts incoming;
  ASSERT_TRUE(life->server->Activate(*model, incoming));
  ASSERT_TRUE(incoming.diagnostic.eviction_split_available);
  EXPECT_NEAR(
      incoming.diagnostic.eviction_prepare_seconds + incoming.diagnostic.eviction_retire_seconds,
      incoming.evict, 1e-9);
  ASSERT_FALSE(life->server->node().InRequest(peer->paged().stream()));
  EXPECT_EQ(incoming.evicted_weight_bytes, 0U);
  EXPECT_GT(incoming.retained_incoming_weight_bytes, 0U);
  EXPECT_GT(incoming.retained_outgoing_weight_bytes, 0U);
  ASSERT_TRUE(life->server->FinishSwap(incoming));
  const std::array<rt::Llm::Branch*, 1> resumed{*model->branch(0)};
  ASSERT_TRUE(life->server->SelectRequestBranches(*model, resumed));
  ASSERT_TRUE(resumed[0]->Clear());
  std::vector<float> actual;
  ASSERT_TRUE(resumed[0]->Prefill(prompt, actual));
  ASSERT_EQ(actual.size(), expected.size());
  EXPECT_EQ(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)), 0);
  EXPECT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
  model->DropPlans();
  peer->DropPlans();
  auto protected_kept = model->kept_state();
  const auto peer_kept = peer->kept_state();
  protected_kept.insert(protected_kept.end(), peer_kept.begin(), peer_kept.end());
  EXPECT_EQ(life->server->Reclaim(2U << 20U, false, "optional cache eligibility control", nullptr,
                                  std::nullopt, false, nullptr, 0, protected_kept, nullptr, false),
            0U);
  // The same catalog population is eligible for a genuine load need.
  EXPECT_EQ(life->server->Reclaim(2U << 20U, false, "materialization eligibility control", nullptr,
                                  std::nullopt, false, nullptr, 0, protected_kept),
            2U << 20U);
}

// M6 P4: placements that fit together stay resident together. With room
// for three models, each activation only loads the incoming one: the models
// beside it stay active with their conversation state resident (nothing
// written back, no weight evicted), and switching back reads nothing. The
// first model's state and its output are the same after the round trip.
TEST_P(GemmaEngineServingGpu, CoResidentPlacementsSwitchWithoutPagingAndKeepState) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2", "gemma3");
  ASSERT_TRUE(Held("gemma2", gemma2));
  ASSERT_TRUE(Held("gemma3", gemma3));
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(other);
  auto third = life->config.models.front();
  third.name = "third";
  third.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(third);
  const auto started = Start();
  ASSERT_TRUE(started) << started.error();
  auto* peer = dynamic_cast<rt::Llm*>(life->server->Find("other"));
  auto* last = dynamic_cast<rt::Llm*>(life->server->Find("third"));
  ASSERT_NE(peer, nullptr);
  ASSERT_NE(last, nullptr);
  const std::array<std::int32_t, 6> prompt{2, 818, 5279, 529, 7001, 563};
  std::vector<float> expected;
  rt::Llm::Branch& kept = **model->branch(0);
  ASSERT_TRUE(kept.Prefill(prompt, expected));
  const std::uint64_t held = model->ResidentStateBytes(kept);
  ASSERT_GT(held, 0U);
  rt::SwapParts in_b;
  ASSERT_TRUE(life->server->Activate(*peer, in_b));
  ASSERT_TRUE(life->server->FinishSwap(in_b));
  EXPECT_FALSE(in_b.with_state);
  EXPECT_EQ(in_b.spilled_bytes, 0U);
  EXPECT_EQ(in_b.evicted_weight_bytes, 0U);
  EXPECT_FALSE(life->server->node().InRequest(model->paged().stream()));
  rt::SwapParts in_c;
  ASSERT_TRUE(life->server->Activate(*last, in_c));
  ASSERT_TRUE(life->server->FinishSwap(in_c));
  EXPECT_EQ(in_c.evicted_weight_bytes, 0U);
  ASSERT_EQ(life->server->active_models().size(), 3U);
  EXPECT_EQ(life->server->resident(), last);
  for (const rt::Served* m : {static_cast<rt::Served*>(model), static_cast<rt::Served*>(peer)}) {
    EXPECT_TRUE(m->residency().active) << m->name();
    EXPECT_FALSE(m->residency().written_back) << m->name();
  }
  EXPECT_EQ(model->ResidentStateBytes(kept), held);
  // Back to the first: nothing to read, nothing to restore.
  rt::SwapParts back;
  ASSERT_TRUE(life->server->Activate(*model, back));
  ASSERT_TRUE(life->server->FinishSwap(back));
  EXPECT_EQ(back.read_bytes, 0U);
  EXPECT_EQ(back.reloaded_bytes, 0U);
  EXPECT_EQ(back.evicted_weight_bytes, 0U);
  EXPECT_EQ(life->server->resident(), model);
  EXPECT_EQ(life->server->active_models().size(), 3U);
  EXPECT_EQ(model->ResidentStateBytes(kept), held);
  EXPECT_EQ(kept.history().size(), prompt.size());
  const std::array<rt::Llm::Branch*, 1> resumed{&kept};
  ASSERT_TRUE(life->server->SelectRequestBranches(*model, resumed));
  ASSERT_TRUE(kept.Clear());
  std::vector<float> actual;
  ASSERT_TRUE(kept.Prefill(prompt, actual));
  ASSERT_EQ(actual.size(), expected.size());
  EXPECT_EQ(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)), 0);
  EXPECT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
  // Every active model's idle conversation is in the reclaim order: under
  // pressure the first one's (no longer running) spills like any other.
  rt::SwapParts away;
  ASSERT_TRUE(life->server->Activate(*peer, away));
  ASSERT_TRUE(life->server->FinishSwap(away));
  for (rt::Llm* m : {model, peer, last}) m->DropPlans();
  EXPECT_GE(life->server->Reclaim(held, true, "co-resident idle state", peer, std::nullopt, false,
                                  nullptr, 0, {}, nullptr, /*allow_weights=*/false),
            held);
  EXPECT_EQ(model->ResidentStateBytes(kept), 0U);
  EXPECT_TRUE(model->residency().active);
  // A release of the working set names every model that went out: the
  // running one first, then the others in configuration order.
  const auto released = life->server->ReleaseWorkingSet("co-resident test");
  ASSERT_TRUE(released) << released.error();
  EXPECT_EQ(released->evicted_model, "other");
  EXPECT_EQ(released->evicted_models, (std::vector<std::string>{"other", "gemma", "third"}));
  EXPECT_TRUE(life->server->active_models().empty());
  for (const rt::Served* m : {static_cast<rt::Served*>(model), static_cast<rt::Served*>(peer),
                              static_cast<rt::Served*>(last)})
    EXPECT_FALSE(m->residency().active) << m->name();
}

// M6 P4: a room ask (Server::RelieveRoom, a scoring batch's) spills idle
// conversations of every active model, not only the first one's; and when
// an incoming placement does not fit beside the active models, the swap
// sends every one of them out (their state written back, their records
// inactive), and a return restores each one's conversation.
TEST_P(GemmaEngineServingGpu, CoResidentsShareRoomAsksAndGoOutTogether) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2", "gemma3");
  ASSERT_TRUE(Held("gemma2", gemma2));
  ASSERT_TRUE(Held("gemma3", gemma3));
  // Its six-token conversations are worth writing (the spill write
  // budget's value gate, D-055 as amended 2026-12-17): spilled and written
  // back, not dropped.
  life->config.models.front().overrides["recompute_ms_per_token"] = 1000.0;
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(other);
  auto third = life->config.models.front();
  third.name = "third";
  third.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(third);
  const std::array<std::int32_t, 6> prompt{2, 818, 5279, 529, 7001, 563};
  const auto occupancy = [&] {
    std::uint64_t bytes = 0;
    EXPECT_TRUE(life->server->node().Call(
        [&]() -> rt::Status {
          bytes = life->server->node()
                      .catalog()
                      .OccupancyOf(life->server->node().domain())
                      .Total()
                      .value();
          return {};
        },
        "measuring occupancy"));
    return bytes;
  };
  const auto prefill = [&](rt::Llm& l, std::vector<float>& out) {
    rt::Llm::Branch& b = **l.branch(0);
    const std::array<rt::Llm::Branch*, 1> on{&b};
    ASSERT_TRUE(life->server->SelectRequestBranches(l, on));
    ASSERT_TRUE(b.Clear());
    ASSERT_TRUE(b.Prefill(prompt, out));
    ASSERT_TRUE(life->server->RetireRequestBranches(l, true).references_retired);
  };
  ASSERT_TRUE(Start());
  auto* peer = dynamic_cast<rt::Llm*>(life->server->Find("other"));
  auto* last = dynamic_cast<rt::Llm*>(life->server->Find("third"));
  ASSERT_NE(peer, nullptr);
  ASSERT_NE(last, nullptr);
  std::uint64_t third_bytes = 0;
  ASSERT_TRUE(life->server->node().Call(
      [&]() -> rt::Status {
        for (const auto extent : last->weights())
          third_bytes += life->server->node().catalog().Describe(extent)->descriptor.size.value();
        return {};
      },
      "summing the third model's weights"));
  ASSERT_GT(third_bytes, 0U);
  std::vector<float> a_head;
  std::vector<float> b_head;
  prefill(*model, a_head);
  rt::SwapParts in_b;
  ASSERT_TRUE(life->server->Activate(*peer, in_b));
  ASSERT_TRUE(life->server->FinishSwap(in_b));
  ASSERT_EQ(life->server->active_models().size(), 2U);
  prefill(*peer, b_head);
  rt::Llm::Branch& a_branch = **model->branch(0);
  rt::Llm::Branch& b_branch = **peer->branch(0);
  const std::uint64_t a_held = model->ResidentStateBytes(a_branch);
  const std::uint64_t b_held = peer->ResidentStateBytes(b_branch);
  ASSERT_GT(a_held, 0U);
  ASSERT_GT(b_held, 0U);

  // A room ask larger than either conversation alone: both spill (the
  // first active model, not running, and the running one).
  EXPECT_GE(life->server->RelieveRoom(std::max(a_held, b_held) + 1, "a co-resident room ask"),
            std::max(a_held, b_held) + 1);
  EXPECT_TRUE(a_branch.spilled());
  EXPECT_TRUE(b_branch.spilled());
  prefill(*peer, b_head);  // B's conversation resident again
  const std::uint64_t b_again = peer->ResidentStateBytes(b_branch);
  ASSERT_GT(b_again, 0U);

  // The third does not fit beside them (the budget now holds what they
  // hold and half the third's weights): both go out, written back.
  constexpr std::uint64_t kTwoMiB = std::uint64_t{2} << 20U;
  ASSERT_TRUE(life->server->node().SetBudget(
      llmp::base::Bytes((occupancy() + (third_bytes / 2)) / kTwoMiB * kTwoMiB)));
  rt::SwapParts in_c;
  ASSERT_TRUE(life->server->Activate(*last, in_c));
  ASSERT_TRUE(life->server->FinishSwap(in_c));
  EXPECT_TRUE(in_c.with_state);  // B's write-back, as the outgoing model's
  EXPECT_EQ(life->server->resident(), last);
  ASSERT_EQ(life->server->active_models().size(), 1U);
  for (rt::Llm* m : {model, peer}) {
    EXPECT_FALSE(m->residency().active) << m->name();
    EXPECT_TRUE(m->residency().written_back) << m->name();
  }
  EXPECT_EQ(b_branch.history().size(), prompt.size());
  // B's conversation comes back whole.
  rt::SwapParts back;
  ASSERT_TRUE(life->server->Activate(*peer, back));
  ASSERT_TRUE(life->server->FinishSwap(back));
  EXPECT_EQ(life->server->resident(), peer);
  EXPECT_FALSE(peer->residency().written_back);
  EXPECT_EQ(b_branch.history().size(), prompt.size());
  EXPECT_EQ(peer->ResidentStateBytes(b_branch), b_again);
}

// M6 P4: weight-file descriptors are a real resource. Under a reserve that
// holds two models' files, a third co-resident activation closes the files
// of the least recently activated model that does not run; it stays active
// with its weights and state, and its return opens them again (closing the
// next one's) with nothing read and its state unchanged.
TEST_P(GemmaEngineServingGpu, CoResidentWeightFilesStayWithinTheReserve) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2", "gemma3");
  ASSERT_TRUE(Held("gemma2", gemma2));
  ASSERT_TRUE(Held("gemma3", gemma3));
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(other);
  auto third = life->config.models.front();
  third.name = "third";
  third.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(third);
  ASSERT_TRUE(Start());
  const auto files = [&](int owner) { return life->server->node().weight_files(owner); };
  const auto open = [&](int owner) { return life->server->node().open_weight_files(owner); };
  const std::size_t a_files = files(0);
  const std::size_t b_files = files(1);
  ASSERT_GT(a_files, 0U);
  ASSERT_GT(b_files, 0U);
  ASSERT_EQ(files(2), a_files);  // the third is the first's artifact
  ASSERT_TRUE(Retire());
  life->options.diagnostic_weight_file_reserve = a_files + b_files;
  ASSERT_TRUE(Start());
  auto* peer = dynamic_cast<rt::Llm*>(life->server->Find("other"));
  auto* last = dynamic_cast<rt::Llm*>(life->server->Find("third"));
  ASSERT_NE(peer, nullptr);
  ASSERT_NE(last, nullptr);
  const std::array<std::int32_t, 6> prompt{2, 818, 5279, 529, 7001, 563};
  rt::Llm::Branch& kept = **model->branch(0);
  {
    const std::array<rt::Llm::Branch*, 1> on{&kept};
    ASSERT_TRUE(life->server->SelectRequestBranches(*model, on));
    std::vector<float> head;
    ASSERT_TRUE(kept.Prefill(prompt, head));
    ASSERT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
  }
  const auto before = StateHash(0);
  ASSERT_TRUE(before) << before.error();
  rt::SwapParts in_b;
  ASSERT_TRUE(life->server->Activate(*peer, in_b));
  ASSERT_TRUE(life->server->FinishSwap(in_b));
  EXPECT_EQ(open(0), a_files);
  EXPECT_EQ(open(1), b_files);
  rt::SwapParts in_c;
  ASSERT_TRUE(life->server->Activate(*last, in_c));
  ASSERT_TRUE(life->server->FinishSwap(in_c));
  ASSERT_EQ(life->server->active_models().size(), 3U);
  EXPECT_EQ(open(0), 0U);  // the least recently activated gave its files up
  EXPECT_EQ(open(1), b_files);
  EXPECT_EQ(open(2), a_files);
  EXPECT_LE(life->server->node().open_weight_files(), a_files + b_files);
  EXPECT_TRUE(model->residency().active);
  EXPECT_FALSE(model->residency().written_back);
  rt::SwapParts back;
  ASSERT_TRUE(life->server->Activate(*model, back));
  ASSERT_TRUE(life->server->FinishSwap(back));
  EXPECT_EQ(back.read_bytes, 0U);
  EXPECT_EQ(open(0), a_files);
  EXPECT_EQ(open(1), 0U);  // now the least recently activated not running
  EXPECT_EQ(open(2), a_files);
  ASSERT_EQ(life->server->active_models().size(), 3U);
  const auto after = StateHash(0);
  ASSERT_TRUE(after) << after.error();
  EXPECT_EQ(*after, *before);
}

// M6 P4: a request parked on a co-resident model that does not run (its
// branch held, not idle) keeps nothing from the running model that a swap
// would have given it: under the running model's pressure its model goes
// out as a swap sends it (state written back, record inactive, files
// closed), and its next activation restores the state exactly.
TEST_P(GemmaEngineServingGpu, AParkedCoResidentRequestGivesItsStateBackAsASwapWould) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2", "gemma3");
  ASSERT_TRUE(Held("gemma2", gemma2));
  ASSERT_TRUE(Held("gemma3", gemma3));
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(other);
  // Its six-token state is worth writing back (the spill write budget's
  // value gate, D-055 as amended 2026-12-17), which is charged to it.
  life->config.models.front().overrides["recompute_ms_per_token"] = 1000.0;
  ASSERT_TRUE(Start());
  auto* peer = dynamic_cast<rt::Llm*>(life->server->Find("other"));
  ASSERT_NE(peer, nullptr);
  const std::array<std::int32_t, 6> prompt{2, 818, 5279, 529, 7001, 563};
  rt::Llm::Branch& parked = **model->branch(0);
  const std::array<rt::Llm::Branch*, 1> on{&parked};
  rt::GenerateOptions options;
  options.max_tokens = 6;
  options.stop = false;
  // The reference: the same greedy generation, never set aside.
  rt::Generation reference;
  {
    ASSERT_TRUE(life->server->SelectRequestBranches(*model, on));
    std::vector<float> head;
    ASSERT_TRUE(parked.Prefill(prompt, head));
    auto session = parked.BeginGeneration(head, options, reference);
    ASSERT_TRUE(session) << session.error();
    const std::array<rt::Llm::GenerationSession*, 1> waves{session->get()};
    while (!(*session)->done()) ASSERT_TRUE(model->RunGenerationWave(waves));
    ASSERT_TRUE((*session)->Finish());
    ASSERT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
  }
  ASSERT_TRUE(life->server->SelectRequestBranches(*model, on));
  ASSERT_TRUE(parked.Clear());
  std::vector<float> head;
  ASSERT_TRUE(parked.Prefill(prompt, head));
  rt::Generation out;
  auto session = parked.BeginGeneration(head, options, out);
  ASSERT_TRUE(session) << session.error();
  const std::array<rt::Llm::GenerationSession*, 1> waves{session->get()};
  ASSERT_TRUE(model->RunGenerationWave(waves));
  ASSERT_FALSE((*session)->done());
  const std::uint64_t held = model->ResidentStateBytes(parked);
  ASSERT_GT(held, 0U);
  // Set aside for the other model (its request parked, not retired).
  rt::SwapParts in_b;
  ASSERT_TRUE(life->server->Activate(*peer, in_b));
  ASSERT_TRUE(life->server->FinishSwap(in_b));
  ASSERT_EQ(life->server->active_models().size(), 2U);
  ASSERT_FALSE(model->BranchIdle(parked));
  // The running model's growth needs the parked request's room.
  const std::uint64_t writes = model->SpillWriteBytes(parked);
  ASSERT_GT(writes, 0U);
  const std::uint64_t written = life->server->spill_writes().written_bytes();
  for (rt::Llm* m : {model, peer}) m->DropPlans();
  EXPECT_GE(life->server->Reclaim(held, true, "the running model's growth", peer, std::nullopt,
                                  false, nullptr, 0, {}, nullptr, /*allow_weights=*/false),
            held);
  EXPECT_FALSE(model->residency().active);
  EXPECT_TRUE(model->residency().written_back);
  EXPECT_EQ(life->server->active_models().size(), 1U);
  EXPECT_EQ(life->server->resident(), peer);
  EXPECT_EQ(life->server->node().open_weight_files(0), 0U);
  EXPECT_EQ(life->server->spill_writes().written_bytes(), written + writes);
  // Memory is node-wide: the reclaim marked the running model's residency.
  EXPECT_TRUE(peer->residency().pressure);
  EXPECT_FALSE(model->residency().pressure);
  // Its request resumes: its model's activation restores the state, and
  // the generation ends as the one never set aside did.
  rt::SwapParts back;
  ASSERT_TRUE(life->server->Activate(*model, back));
  ASSERT_TRUE(life->server->FinishSwap(back));
  EXPECT_GT(back.read_bytes, 0U);
  EXPECT_FALSE(model->residency().written_back);
  ASSERT_TRUE(life->server->SelectRequestBranches(*model, on));
  while (!(*session)->done()) ASSERT_TRUE(model->RunGenerationWave(waves));
  ASSERT_TRUE((*session)->Finish());
  session->reset();
  EXPECT_EQ(out.tokens, reference.tokens);
  EXPECT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
}

// M6 P4: a parked co-resident model's write-back that fails part way keeps
// the model active: what went out comes back at once (only the real drop
// counts), and its request resumes as if never set aside.
TEST_P(GemmaEngineServingGpu, AFailedParkedWriteBackKeepsItsModelActiveAndResumes) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2", "gemma3");
  ASSERT_TRUE(Held("gemma2", gemma2));
  ASSERT_TRUE(Held("gemma3", gemma3));
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(other);
  ASSERT_TRUE(Start());
  auto* peer = dynamic_cast<rt::Llm*>(life->server->Find("other"));
  ASSERT_NE(peer, nullptr);
  const std::array<std::int32_t, 6> prompt{2, 818, 5279, 529, 7001, 563};
  rt::Llm::Branch& parked = **model->branch(0);
  const std::array<rt::Llm::Branch*, 1> on{&parked};
  rt::GenerateOptions options;
  options.max_tokens = 6;
  options.stop = false;
  rt::Generation reference;
  {
    ASSERT_TRUE(life->server->SelectRequestBranches(*model, on));
    std::vector<float> head;
    ASSERT_TRUE(parked.Prefill(prompt, head));
    auto session = parked.BeginGeneration(head, options, reference);
    ASSERT_TRUE(session) << session.error();
    const std::array<rt::Llm::GenerationSession*, 1> waves{session->get()};
    while (!(*session)->done()) ASSERT_TRUE(model->RunGenerationWave(waves));
    ASSERT_TRUE((*session)->Finish());
    ASSERT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
  }
  ASSERT_TRUE(life->server->SelectRequestBranches(*model, on));
  ASSERT_TRUE(parked.Clear());
  std::vector<float> head;
  ASSERT_TRUE(parked.Prefill(prompt, head));
  rt::Generation out;
  auto session = parked.BeginGeneration(head, options, out);
  ASSERT_TRUE(session) << session.error();
  const std::array<rt::Llm::GenerationSession*, 1> waves{session->get()};
  ASSERT_TRUE(model->RunGenerationWave(waves));
  ASSERT_FALSE((*session)->done());
  const std::uint64_t held = model->ResidentStateBytes(parked);
  ASSERT_GT(held, 0U);
  rt::SwapParts in_b;
  ASSERT_TRUE(life->server->Activate(*peer, in_b));
  ASSERT_TRUE(life->server->FinishSwap(in_b));
  ASSERT_FALSE(model->BranchIdle(parked));
  // The last of its resident state extents cannot be written: the ones
  // before it are.
  auto& node = life->server->node();
  const auto resident_state = [&] {
    std::vector<llmp::catalog::ExtentId> out_ids;
    EXPECT_TRUE(node.Call(
        [&]() -> rt::Status {
          for (const auto extent : model->state()) {
            const auto view = node.catalog().Describe(extent);
            if (view && view->state == llmp::catalog::ExtentState::kResident)
              out_ids.push_back(extent);
          }
          return {};
        },
        "listing resident state"));
    return out_ids;
  };
  const auto before_ids = resident_state();
  ASSERT_GE(before_ids.size(), 2U);
  const auto failing = before_ids.back();
  llmp::scheduler::PageSource original;
  ASSERT_TRUE(node.Call(
      [&]() -> rt::Status {
        original = *node.scheduler().SourceOf(failing);
        auto bad = original;
        bad.read.offset = std::uint64_t{1} << 60U;  // a clean write failure
        if (!node.scheduler().SetSource(failing, bad))
          return std::unexpected("the failing write-back place was refused");
        return {};
      },
      "injecting a parked write-back failure"));
  for (rt::Llm* m : {model, peer}) m->DropPlans();
  (void)life->server->Reclaim(held, true, "the running model's growth", peer, std::nullopt, false,
                              nullptr, 0, {}, nullptr, /*allow_weights=*/false);
  ASSERT_TRUE(node.Call(
      [&]() -> rt::Status {
        if (!node.scheduler().SetSource(failing, original))
          return std::unexpected("the write-back place was not repaired");
        return {};
      },
      "repairing the write-back place"));
  EXPECT_TRUE(model->residency().active);
  EXPECT_FALSE(model->residency().written_back);
  EXPECT_EQ(resident_state(), before_ids);  // what went out came back
  EXPECT_EQ(model->ResidentStateBytes(parked), held);
  rt::SwapParts back;
  ASSERT_TRUE(life->server->Activate(*model, back));
  ASSERT_TRUE(life->server->FinishSwap(back));
  ASSERT_TRUE(life->server->SelectRequestBranches(*model, on));
  while (!(*session)->done()) ASSERT_TRUE(model->RunGenerationWave(waves));
  ASSERT_TRUE((*session)->Finish());
  session->reset();
  EXPECT_EQ(out.tokens, reference.tokens);
  EXPECT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
}

// M6 P4: the spill budget admits every co-resident write-back together, on
// both ways out: a time-slicing swap and the first load after a recovery
// left a co-resident model active. Refused, nothing moves (the parked
// model stays active, its state resident), and once the budget allows it
// the parked request resumes as if never set aside.
TEST_P(GemmaEngineServingGpu, CoResidentWriteBacksAreAdmittedBeforeAnythingMoves) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2", "gemma3");
  ASSERT_TRUE(Held("gemma2", gemma2));
  ASSERT_TRUE(Held("gemma3", gemma3));
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(other);
  auto third = life->config.models.front();
  third.name = "third";
  third.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(third);
  ASSERT_TRUE(Start());
  auto* peer = dynamic_cast<rt::Llm*>(life->server->Find("other"));
  auto* last = dynamic_cast<rt::Llm*>(life->server->Find("third"));
  ASSERT_NE(peer, nullptr);
  ASSERT_NE(last, nullptr);
  auto& node = life->server->node();
  std::uint64_t third_bytes = 0;
  ASSERT_TRUE(node.Call(
      [&]() -> rt::Status {
        for (const auto extent : last->weights())
          third_bytes += node.catalog().Describe(extent)->descriptor.size.value();
        return {};
      },
      "summing the third model's weights"));
  const std::array<std::int32_t, 6> prompt{2, 818, 5279, 529, 7001, 563};
  rt::Llm::Branch& parked = **model->branch(0);
  const std::array<rt::Llm::Branch*, 1> on{&parked};
  rt::GenerateOptions options;
  options.max_tokens = 6;
  options.stop = false;
  rt::Generation reference;
  {
    ASSERT_TRUE(life->server->SelectRequestBranches(*model, on));
    std::vector<float> head;
    ASSERT_TRUE(parked.Prefill(prompt, head));
    auto session = parked.BeginGeneration(head, options, reference);
    ASSERT_TRUE(session) << session.error();
    const std::array<rt::Llm::GenerationSession*, 1> waves{session->get()};
    while (!(*session)->done()) ASSERT_TRUE(model->RunGenerationWave(waves));
    ASSERT_TRUE((*session)->Finish());
    ASSERT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
  }
  ASSERT_TRUE(life->server->SelectRequestBranches(*model, on));
  ASSERT_TRUE(parked.Clear());
  std::vector<float> head;
  ASSERT_TRUE(parked.Prefill(prompt, head));
  rt::Generation out;
  auto session = parked.BeginGeneration(head, options, out);
  ASSERT_TRUE(session) << session.error();
  const std::array<rt::Llm::GenerationSession*, 1> waves{session->get()};
  ASSERT_TRUE(model->RunGenerationWave(waves));
  ASSERT_FALSE((*session)->done());
  const std::uint64_t held = model->ResidentStateBytes(parked);
  ASSERT_GT(held, 1U);
  rt::SwapParts in_b;
  ASSERT_TRUE(life->server->Activate(*peer, in_b));
  ASSERT_TRUE(life->server->FinishSwap(in_b));
  ASSERT_EQ(life->server->active_models().size(), 2U);
  // The parked conversation cannot be deleted for room: a budget below it
  // refuses its write-back.
  std::uint64_t& budget = rt::ServerTestAccess::spill_budget(*life->server);
  const std::uint64_t configured = budget;
  budget = held / 2;
  const auto still = [&](std::string_view where) {
    EXPECT_TRUE(model->residency().active) << where;
    EXPECT_FALSE(model->residency().written_back) << where;
    EXPECT_EQ(model->ResidentStateBytes(parked), held) << where;
    EXPECT_FALSE(last->residency().active) << where;
  };
  // A time-slicing swap: the third does not fit beside them.
  const llmp::base::Bytes node_budget = node.budget();
  constexpr std::uint64_t kTwoMiB = std::uint64_t{2} << 20U;
  std::uint64_t occupied = 0;
  ASSERT_TRUE(node.Call(
      [&]() -> rt::Status {
        occupied = node.catalog().OccupancyOf(node.domain()).Total().value();
        return {};
      },
      "measuring occupancy"));
  ASSERT_TRUE(node.SetBudget(llmp::base::Bytes((occupied + (third_bytes / 2)) / kTwoMiB * kTwoMiB)));
  rt::SwapParts refused;
  const auto swapped = life->server->Activate(*last, refused);
  ASSERT_FALSE(swapped);
  EXPECT_NE(swapped.error().find("spill budget"), std::string::npos) << swapped.error();
  still("after the refused swap");
  EXPECT_TRUE(peer->residency().active);
  EXPECT_EQ(life->server->resident(), peer);
  ASSERT_TRUE(node.SetBudget(node_budget));
  // A recovery of the running model leaves the parked one active: the next
  // first load admits its write-back the same way.
  ASSERT_TRUE(life->server->FenceModel(*peer));
  ASSERT_TRUE(life->server->RecoverModel(*peer));
  EXPECT_EQ(life->server->resident(), nullptr);
  rt::SwapParts first;
  const auto loaded = life->server->Activate(*last, first);
  ASSERT_FALSE(loaded);
  EXPECT_NE(loaded.error().find("spill budget"), std::string::npos) << loaded.error();
  still("after the refused first load");
  // Room on disk again: the parked request resumes.
  budget = configured;
  rt::SwapParts back;
  ASSERT_TRUE(life->server->Activate(*model, back));
  ASSERT_TRUE(life->server->FinishSwap(back));
  ASSERT_TRUE(life->server->SelectRequestBranches(*model, on));
  while (!(*session)->done()) ASSERT_TRUE(model->RunGenerationWave(waves));
  ASSERT_TRUE((*session)->Finish());
  session->reset();
  EXPECT_EQ(out.tokens, reference.tokens);
  EXPECT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
}

// D-055 as amended 2026-12-17: `spill_write_gib_per_day = 0` stops every
// spill write, a paused request's too. A switch whose write-back the budget
// refuses drops the paused request's state (nothing written), and the
// request prefills its tokens again when it resumes (reusing nothing): its
// continuation is the uninterrupted run's (greedy tokens).
TEST_P(GemmaEngineServingGpu, AZeroWriteBudgetDropsAPausedRequestsStateAndItResumesByPrefill) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2", "gemma3");
  ASSERT_TRUE(Held("gemma2", gemma2));
  ASSERT_TRUE(Held("gemma3", gemma3));
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(other);
  life->config.memory.spill_write_gib_per_day = cfg::Setting<std::uint64_t>(0, true);
  life->options.single_resident_control = true;  // the switch a swap (M6 P4)
  const auto started = Start(1);
  ASSERT_TRUE(started) << started.error();
  ASSERT_FALSE(life->server->spill_writes().enabled());
  auto* peer = dynamic_cast<rt::Llm*>(life->server->Find("other"));
  ASSERT_NE(peer, nullptr);
  rt::Llm::Branch& branch = **model->branch(0);
  const std::vector<std::int32_t> prompt{2, 818, 5279, 529, 7001, 563, 1105, 674, 3165, 235265};
  rt::GenerateOptions options;
  options.max_tokens = 8;
  options.stop = false;
  // The uninterrupted run.
  std::vector<float> last;
  ASSERT_TRUE(branch.Prefill(prompt, last));
  rt::Generation expected;
  ASSERT_TRUE(branch.Generate(last, options, expected));
  ASSERT_EQ(expected.tokens.size(), 8U);
  // The same request, paused after its first wave for a switch.
  ASSERT_TRUE(branch.Clear());
  ASSERT_TRUE(branch.Prefill(prompt, last));
  rt::Generation output;
  auto paused = branch.BeginGeneration(last, options, output);
  ASSERT_TRUE(paused) << paused.error();
  const std::array<rt::Llm::GenerationSession*, 1> one{paused->get()};
  const auto ran = model->RunGenerationWave(one);
  (*paused)->Cancel();
  const auto ended = (*paused)->Finish();
  paused->reset();
  ASSERT_TRUE(ran) << ran.error();
  ASSERT_TRUE(ended) << ended.error();
  const std::vector<std::int32_t> held = branch.history();
  ASSERT_GT(held.size(), prompt.size());
  ASSERT_GT(model->ResidentStateBytes(branch), 0U);
  ASSERT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
  branch.HoldContinuation();
  const std::uint64_t written = life->server->spill_writes().written_bytes();
  const auto exercised = [&]() -> rt::Status {
    rt::SwapParts out;
    if (auto r = life->server->Activate(*peer, out); !r) return r;
    if (auto r = life->server->FinishSwap(out); !r) return r;
    // Dropped, not written: nothing of it is left to restore.
    if (life->server->spill_writes().written_bytes() != written)
      return std::unexpected("the switch wrote spill bytes past a zero budget");
    if (!branch.history().empty() || branch.spilled() || model->ResidentStateBytes(branch) != 0)
      return std::unexpected("the paused request's state was kept");
    if (model->residency().written_back)
      return std::unexpected("a model with nothing on disk is recorded as written back");
    rt::SwapParts back;
    if (auto r = life->server->Activate(*model, back); !r) return r;
    if (auto r = life->server->FinishSwap(back); !r) return r;
    if (auto r = Select(1); !r) return r;
    auto session = branch.BeginPrompt(held, 0, false, true);
    if (!session) return std::unexpected(session.error());
    auto prefilled = [&]() -> rt::Status {
      while (!(*session)->done())
        if (auto r = (*session)->Advance({}, true); !r) return r;
      return {};
    }();
    if (prefilled && (*session)->reused() != 0) prefilled = std::unexpected("it reused state");
    if (!prefilled) (*session)->Cancel();
    const auto finished = (*session)->Finish();
    if (!prefilled) return prefilled;
    if (!finished) return finished;
    auto resumed = branch.ResumeGeneration((*session)->last(), options, output);
    if (!resumed) return std::unexpected(resumed.error());
    const std::array<rt::Llm::GenerationSession*, 1> active{resumed->get()};
    auto continued = [&]() -> rt::Status {
      while (!(*resumed)->done())
        if (auto r = model->RunGenerationWave(active); !r) return r;
      return {};
    }();
    if (!continued) (*resumed)->Cancel();
    const auto closed = (*resumed)->Finish();
    return continued ? closed : continued;
  }();
  branch.ReleaseContinuation();
  ASSERT_TRUE(exercised) << (exercised ? "" : exercised.error());
  EXPECT_EQ(output.tokens, expected.tokens);
  EXPECT_NE(Log().find("1 paused requests' state dropped"), std::string::npos);
  ASSERT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
  EXPECT_EQ(life->server->spill_writes().written_bytes(), written);
}

// Every write-back is on the spill write budget, an eviction's too
// (Server::EvictPaged: a hung model's recovery, which may find a paused
// request's state, a first load after a failed undo, the working set's
// release). With `spill_write_gib_per_day = 0` it writes nothing: a paused
// request's state is dropped (it prefills again when it resumes).
TEST_P(GemmaEngineServingGpu, AZeroWriteBudgetDropsAPausedRequestsStateAnEvictionWouldWriteBack) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2", "gemma3");
  ASSERT_TRUE(Held("gemma2", gemma2));
  ASSERT_TRUE(Held("gemma3", gemma3));
  life->config.memory.spill_write_gib_per_day = cfg::Setting<std::uint64_t>(0, true);
  const auto started = Start(1);
  ASSERT_TRUE(started) << started.error();
  ASSERT_FALSE(life->server->spill_writes().enabled());
  rt::Llm::Branch& branch = **model->branch(0);
  const std::vector<std::int32_t> prompt{2, 818, 5279, 529, 7001, 563, 1105, 674, 3165, 235265};
  std::vector<float> last;
  ASSERT_TRUE(branch.Prefill(prompt, last));
  ASSERT_GT(model->ResidentStateBytes(branch), 0U);
  ASSERT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
  branch.HoldContinuation();
  const auto released = life->server->EvictPaged(*model, /*weights=*/false);  // state only
  const bool kept = !branch.history().empty() || branch.spilled();
  branch.ReleaseContinuation();
  ASSERT_TRUE(released) << (released ? "" : released.error()) << "\n" << Log();
  EXPECT_EQ(life->server->spill_writes().written_bytes(), 0U);
  EXPECT_FALSE(kept) << "the paused request's state was written back past a zero budget";
  EXPECT_NE(Log().find("1 paused requests' state dropped"), std::string::npos) << Log();
}

// The same eviction within the budget writes the paused request's state
// back, charged and counted once (llmp_spill_write_bytes_total).
TEST_P(GemmaEngineServingGpu, AnEvictionsWriteBackIsChargedAndCountedOnce) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2", "gemma3");
  ASSERT_TRUE(Held("gemma2", gemma2));
  ASSERT_TRUE(Held("gemma3", gemma3));
  // Its ten-token conversation is worth writing back (the value gate).
  life->config.models.front().overrides["recompute_ms_per_token"] = 1000.0;
  const auto started = Start(1);
  ASSERT_TRUE(started) << started.error();
  ASSERT_TRUE(life->server->spill_writes().enabled());
  rt::Llm::Branch& branch = **model->branch(0);
  const std::vector<std::int32_t> prompt{2, 818, 5279, 529, 7001, 563, 1105, 674, 3165, 235265};
  std::vector<float> last;
  ASSERT_TRUE(branch.Prefill(prompt, last));
  ASSERT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
  const std::uint64_t bytes = model->SpillWriteBytes(branch);
  ASSERT_GT(bytes, 0U);
  const std::uint64_t written = life->server->spill_writes().written_bytes();
  branch.HoldContinuation();
  const auto released = life->server->EvictPaged(*model, /*weights=*/false);  // state only
  const std::vector<std::int32_t> history = branch.history();
  branch.ReleaseContinuation();
  ASSERT_TRUE(released) << (released ? "" : released.error()) << "\n" << Log();
  EXPECT_EQ(history, prompt);
  EXPECT_EQ(life->server->spill_writes().written_bytes(), written + bytes) << Log();
}

// An eviction writes only what changed since the state's spill files last
// held it (as a swap's incremental write-back): state a swap restored and
// nothing changed since is released without writing, charged nothing, so
// even a zero budget keeps it (no write to refuse).
TEST_P(GemmaEngineServingGpu, AnEvictionOfRestoredUnchangedStateWritesNothing) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2", "gemma3");
  ASSERT_TRUE(Held("gemma2", gemma2));
  ASSERT_TRUE(Held("gemma3", gemma3));
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  life->config.models.front().overrides["recompute_ms_per_token"] = 1000.0;
  life->config.models.push_back(other);
  life->options.single_resident_control = true;  // the switches swaps (M6 P4)
  const auto started = Start(1);
  ASSERT_TRUE(started) << started.error();
  auto* peer = dynamic_cast<rt::Llm*>(life->server->Find("other"));
  ASSERT_NE(peer, nullptr);
  rt::Llm::Branch& branch = **model->branch(0);
  const std::vector<std::int32_t> prompt{2, 818, 5279, 529, 7001, 563, 1105, 674, 3165, 235265};
  std::vector<float> last;
  ASSERT_TRUE(branch.Prefill(prompt, last));
  ASSERT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
  // Written back by a switch away (the counter sees the write), restored
  // by the switch back.
  const std::uint64_t before = life->server->node().counting().write_submitted_bytes.load();
  rt::SwapParts out;
  ASSERT_TRUE(life->server->Activate(*peer, out)) << Log();
  ASSERT_TRUE(life->server->FinishSwap(out)) << Log();
  ASSERT_GT(life->server->spill_writes().written_bytes(), 0U);
  ASSERT_GT(life->server->node().counting().write_submitted_bytes.load(), before);
  rt::SwapParts back;
  ASSERT_TRUE(life->server->Activate(*model, back)) << Log();
  ASSERT_TRUE(life->server->FinishSwap(back)) << Log();
  ASSERT_GT(model->ResidentStateBytes(branch), 0U);
  EXPECT_EQ(model->SpillWriteBytes(branch), 0U);
  // Writes disabled from here: nothing is left to write, so nothing drops.
  life->server->spill_writes() =
      llmp::memory::SpillWriteBudget({}, std::chrono::steady_clock::now());
  const std::uint64_t written = life->server->spill_writes().written_bytes();
  const std::uint64_t submitted = life->server->node().counting().write_submitted_bytes.load();
  const auto evicted = life->server->EvictPaged(*model, /*weights=*/false);  // state only
  ASSERT_TRUE(evicted) << (evicted ? "" : evicted.error()) << "\n" << Log();
  EXPECT_EQ(life->server->node().counting().write_submitted_bytes.load(), submitted);
  EXPECT_EQ(life->server->spill_writes().written_bytes(), written);
  EXPECT_EQ(branch.history(), prompt);
}

// D-055 as amended 2026-12-17: a swap's spill budget preflight leaves out
// what the spill write budget will drop (Server::PlannedDrops feeds
// SpillView::dropping), so a paused request whose write-back the budget
// refuses never blocks the switch, even past a spill budget smaller than
// its state (dropped, it holds nothing on disk). The drop waits for the
// swap's room: a swap refused for room keeps the paused state resident.
TEST_P(GemmaEngineServingGpu, APlannedDropPassesTheSpillPreflightAndWaitsForTheRoom) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2", "gemma3");
  ASSERT_TRUE(Held("gemma2", gemma2));
  ASSERT_TRUE(Held("gemma3", gemma3));
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(other);
  life->config.memory.spill_write_gib_per_day = cfg::Setting<std::uint64_t>(0, true);
  life->options.single_resident_control = true;  // every switch a swap
  const auto started = Start(1);
  ASSERT_TRUE(started) << started.error();
  auto* peer = dynamic_cast<rt::Llm*>(life->server->Find("other"));
  ASSERT_NE(peer, nullptr);
  auto& node = life->server->node();
  const auto weight_bytes = [&](const rt::Served& m) {
    std::uint64_t bytes = 0;
    EXPECT_TRUE(node.Call(
        [&]() -> rt::Status {
          for (const auto extent : m.weights())
            bytes += node.catalog().Describe(extent)->descriptor.size.value();
          return {};
        },
        "summing a model's weights"));
    return bytes;
  };
  // The paused request on the smaller model: the larger then cannot fit in
  // a budget that holds only what is resident.
  rt::Llm* small = weight_bytes(*model) <= weight_bytes(*peer) ? model : peer;
  rt::Llm* large = small == model ? peer : model;
  if (life->server->resident() != small) {
    rt::SwapParts to_small;
    ASSERT_TRUE(life->server->Activate(*small, to_small)) << Log();
    ASSERT_TRUE(life->server->FinishSwap(to_small)) << Log();
  }
  rt::Llm::Branch& branch = **small->branch(0);
  const std::array<rt::Llm::Branch*, 1> on{&branch};
  ASSERT_TRUE(life->server->SelectRequestBranches(*small, on));
  ASSERT_TRUE(branch.Clear());
  const std::vector<std::int32_t> prompt{2, 818, 5279, 529, 7001, 563, 1105, 674, 3165, 235265};
  std::vector<float> last;
  ASSERT_TRUE(branch.Prefill(prompt, last));
  ASSERT_TRUE(life->server->RetireRequestBranches(*small, true).references_retired);
  const std::uint64_t held = small->ResidentStateBytes(branch);
  ASSERT_GT(held, 1U);
  ASSERT_GT(weight_bytes(*large), weight_bytes(*small) + held + (std::uint64_t{64} << 20U));
  // A spill budget below the paused state, which no deletion can make
  // room for: only leaving out the planned drop lets the swap through.
  rt::ServerTestAccess::spill_budget(*life->server) = held / 2;
  branch.HoldContinuation();
  // Refused for room: the larger model's weights an earlier switch left
  // resident go first, and the budget holds only what is resident now.
  std::vector<llmp::catalog::ExtentId> retained;
  std::uint64_t occupied = 0;
  ASSERT_TRUE(node.Call(
      [&]() -> rt::Status {
        for (const auto extent : large->weights())
          if (node.catalog().Describe(extent)->state == llmp::catalog::ExtentState::kResident)
            retained.push_back(extent);
        return {};
      },
      "listing the larger model's retained weights"));
  if (!retained.empty()) ASSERT_TRUE(node.Evict(std::move(retained)));
  ASSERT_TRUE(node.Call(
      [&]() -> rt::Status {
        occupied = node.catalog().OccupancyOf(node.domain()).Total().value();
        return {};
      },
      "reading the occupancy"));
  const llmp::base::Bytes node_budget = node.budget();
  ASSERT_TRUE(node.SetBudget(llmp::base::Bytes((occupied + (2 * en::kPagedExtent) - 1) /
                                               en::kPagedExtent * en::kPagedExtent)));
  rt::SwapParts refused;
  const auto denied = life->server->Activate(*large, refused);
  const bool kept = small->ResidentStateBytes(branch) == held && branch.history() == prompt;
  ASSERT_TRUE(node.SetBudget(node_budget));
  EXPECT_FALSE(denied) << "the swap found room beside the staging";
  EXPECT_TRUE(kept) << "the paused state was dropped for a swap refused for room";
  EXPECT_EQ(life->server->resident(), small);
  // With room: the preflight passes, and the state is dropped, not written.
  rt::SwapParts out;
  const auto moved = life->server->Activate(*large, out);
  const auto finished = moved ? life->server->FinishSwap(out) : moved;
  const bool dropped =
      branch.history().empty() && !branch.spilled() && small->ResidentStateBytes(branch) == 0;
  branch.ReleaseContinuation();
  ASSERT_TRUE(moved) << (moved ? "" : moved.error()) << "\n" << Log();
  ASSERT_TRUE(finished) << (finished ? "" : finished.error());
  EXPECT_TRUE(dropped);
  EXPECT_EQ(life->server->spill_writes().written_bytes(), 0U);
  EXPECT_NE(Log().find("1 paused requests' state dropped"), std::string::npos) << Log();
}

// A swap's write-back is charged before its spill budget deletions (the
// least recently used spilled conversations, the outgoing model's own
// among them): what they delete of the outgoing model's is not written,
// and its charge goes back (Server::RefundDeleted), so the bucket and
// `llmp_spill_write_bytes_total` (written_bytes) count only what was.
TEST_P(GemmaEngineServingGpu, ASwapsWriteBackChargeOfADeletedConversationIsGivenBack) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2", "gemma3");
  ASSERT_TRUE(Held("gemma2", gemma2));
  ASSERT_TRUE(Held("gemma3", gemma3));
  // Both conversations are worth writing back (the value gate).
  life->config.models.front().overrides["recompute_ms_per_token"] = 1000.0;
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(other);
  life->options.single_resident_control = true;  // every switch a swap
  const auto started = Start(2);
  ASSERT_TRUE(started) << started.error();
  auto* peer = dynamic_cast<rt::Llm*>(life->server->Find("other"));
  ASSERT_NE(peer, nullptr);
  rt::Llm::Branch& older = **model->branch(1);
  rt::Llm::Branch& paused = **model->branch(0);
  std::vector<float> last;
  ASSERT_TRUE(older.Prefill(Tokens(1, 40), last));
  ASSERT_TRUE(paused.Prefill(Tokens(0, 40), last));
  ASSERT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
  const std::uint64_t older_held = model->ResidentStateBytes(older);
  const std::uint64_t paused_held = model->ResidentStateBytes(paused);
  const std::uint64_t older_writes = model->SpillWriteBytes(older);
  const std::uint64_t paused_writes = model->SpillWriteBytes(paused);
  ASSERT_GT(older_writes, 0U);
  ASSERT_GT(paused_writes, 0U);
  // Room on disk for the paused request's state, not both: the older one
  // is deleted for it, after both were charged.
  rt::ServerTestAccess::spill_budget(*life->server) = paused_held + (older_held / 2);
  // A large bucket refilling at a byte a second: its level shows every
  // charge and refund.
  constexpr std::uint64_t kBurst = std::uint64_t{1} << 40U;
  life->server->spill_writes() = llmp::memory::SpillWriteBudget(
      {.burst_bytes = kBurst, .refill_bytes_per_second = 1.0}, std::chrono::steady_clock::now());
  paused.HoldContinuation();
  rt::SwapParts out;
  const auto moved = life->server->Activate(*peer, out);
  const auto finished = moved ? life->server->FinishSwap(out) : moved;
  const std::vector<std::int32_t> kept = paused.history();
  const bool deleted = older.history().empty() && model->StateBytes(older) == 0;
  paused.ReleaseContinuation();
  ASSERT_TRUE(moved) << (moved ? "" : moved.error()) << "\n" << Log();
  ASSERT_TRUE(finished) << (finished ? "" : finished.error());
  EXPECT_EQ(kept, Tokens(0, 40));
  EXPECT_TRUE(deleted) << "the older conversation was not deleted for the swap";
  EXPECT_EQ(life->server->spill_writes().written_bytes(), paused_writes);
  const std::uint64_t level =
      life->server->spill_writes().Available(std::chrono::steady_clock::now());
  EXPECT_GE(level, kBurst - paused_writes);
  EXPECT_LT(level, kBurst - paused_writes + (older_writes / 2)) << "refunded too much";
}

// Memory pressure (D-055 as amended 2026-12-17), through a real server: a
// conversation not kept across a restart checkpoints no turn boundary
// until persistable state is reclaimed; a reclaim of any active model's
// idle state marks every active (co-resident) model; the next boundary
// then checkpoints; and a residency's end clears it (the next starts
// without it).
TEST_P(GemmaEngineServingGpu, TurnCheckpointsWaitForMemoryPressureOfTheResidency) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2", "gemma3");
  ASSERT_TRUE(Held("gemma2", gemma2));
  ASSERT_TRUE(Held("gemma3", gemma3));
  // Worth checkpointing and spilling (the value gate).
  life->config.models.front().overrides["recompute_ms_per_token"] = 1000.0;
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(other);
  const auto started = Start(2);
  ASSERT_TRUE(started) << started.error();
  auto* peer = dynamic_cast<rt::Llm*>(life->server->Find("other"));
  ASSERT_NE(peer, nullptr);
  rt::Llm::Branch& idle = **model->branch(1);
  rt::Llm::Branch& turn = **model->branch(0);
  std::vector<float> last;
  ASSERT_TRUE(idle.Prefill(Tokens(1, 40), last));
  const std::vector<std::int32_t> first = Tokens(0, 36);
  std::uint32_t reused = 0;
  ASSERT_TRUE(turn.PreparePrompt(first, 32, last, reused));
  EXPECT_EQ(turn.turn_checkpoints(), 0U) << "a checkpoint before any reclaim";
  EXPECT_FALSE(model->residency().pressure);
  ASSERT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
  // A co-resident activation reclaims no conversation: still none.
  rt::SwapParts in_b;
  ASSERT_TRUE(life->server->Activate(*peer, in_b)) << Log();
  ASSERT_TRUE(life->server->FinishSwap(in_b));
  ASSERT_EQ(life->server->active_models().size(), 2U);
  EXPECT_FALSE(model->residency().pressure);
  EXPECT_FALSE(peer->residency().pressure);
  // The running model's growth spills the first model's idle conversation:
  // every active model is under pressure from here.
  const std::uint64_t held = model->ResidentStateBytes(idle);
  ASSERT_GT(held, 0U);
  for (rt::Llm* m : {model, peer}) m->DropPlans();
  EXPECT_GE(life->server->Reclaim(held, true, "the running model's growth", peer, std::nullopt,
                                  false, nullptr, 0, {}, nullptr, /*allow_weights=*/false),
            held);
  EXPECT_TRUE(model->residency().pressure);
  EXPECT_TRUE(peer->residency().pressure);
  // Back to the first model (still active: its residency goes on), whose
  // next boundary checkpoints.
  rt::SwapParts back;
  ASSERT_TRUE(life->server->Activate(*model, back)) << Log();
  ASSERT_TRUE(life->server->FinishSwap(back));
  EXPECT_TRUE(model->residency().pressure);
  const std::array<rt::Llm::Branch*, 1> on{&turn};
  ASSERT_TRUE(life->server->SelectRequestBranches(*model, on));
  ASSERT_TRUE(turn.Clear());
  ASSERT_TRUE(turn.PreparePrompt(first, 32, last, reused));
  EXPECT_EQ(turn.turn_checkpoints(), 1U) << Log();
  ASSERT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
  // The residencies end (the working set released): the pressure with
  // them, and the next residency starts without it.
  const auto released = life->server->ReleaseWorkingSet("pressure test");
  ASSERT_TRUE(released) << released.error();
  EXPECT_FALSE(model->residency().pressure);
  EXPECT_FALSE(peer->residency().pressure);
  rt::SwapParts again;
  ASSERT_TRUE(life->server->Activate(*model, again)) << Log();
  ASSERT_TRUE(life->server->FinishSwap(again));
  EXPECT_FALSE(model->residency().pressure);
}

// M6 P4 with the spill write budget: a parked co-resident model's
// write-back is charged like a swap's. With `spill_write_gib_per_day = 0`
// it would have to drop the parked request's state under its open session,
// which never happens: the model is no reclaim candidate (nothing written,
// nothing dropped, it stays active), and its request ends as if never set
// aside.
TEST_P(GemmaEngineServingGpu, AZeroWriteBudgetNeverTakesAParkedCoResidentsLiveState) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2", "gemma3");
  ASSERT_TRUE(Held("gemma2", gemma2));
  ASSERT_TRUE(Held("gemma3", gemma3));
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(other);
  life->config.memory.spill_write_gib_per_day = cfg::Setting<std::uint64_t>(0, true);
  ASSERT_TRUE(Start());
  auto* peer = dynamic_cast<rt::Llm*>(life->server->Find("other"));
  ASSERT_NE(peer, nullptr);
  const std::array<std::int32_t, 6> prompt{2, 818, 5279, 529, 7001, 563};
  rt::Llm::Branch& parked = **model->branch(0);
  const std::array<rt::Llm::Branch*, 1> on{&parked};
  rt::GenerateOptions options;
  options.max_tokens = 6;
  options.stop = false;
  rt::Generation reference;
  {
    ASSERT_TRUE(life->server->SelectRequestBranches(*model, on));
    std::vector<float> head;
    ASSERT_TRUE(parked.Prefill(prompt, head));
    auto session = parked.BeginGeneration(head, options, reference);
    ASSERT_TRUE(session) << session.error();
    const std::array<rt::Llm::GenerationSession*, 1> waves{session->get()};
    while (!(*session)->done()) ASSERT_TRUE(model->RunGenerationWave(waves));
    ASSERT_TRUE((*session)->Finish());
    ASSERT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
  }
  ASSERT_TRUE(life->server->SelectRequestBranches(*model, on));
  ASSERT_TRUE(parked.Clear());
  std::vector<float> head;
  ASSERT_TRUE(parked.Prefill(prompt, head));
  rt::Generation out;
  auto session = parked.BeginGeneration(head, options, out);
  ASSERT_TRUE(session) << session.error();
  const std::array<rt::Llm::GenerationSession*, 1> waves{session->get()};
  ASSERT_TRUE(model->RunGenerationWave(waves));
  ASSERT_FALSE((*session)->done());
  const std::uint64_t held = model->ResidentStateBytes(parked);
  ASSERT_GT(held, 0U);
  rt::SwapParts in_b;
  ASSERT_TRUE(life->server->Activate(*peer, in_b));
  ASSERT_TRUE(life->server->FinishSwap(in_b));
  ASSERT_EQ(life->server->active_models().size(), 2U);
  ASSERT_FALSE(model->BranchIdle(parked));
  for (rt::Llm* m : {model, peer}) m->DropPlans();
  (void)life->server->Reclaim(held, true, "the running model's growth", peer, std::nullopt, false,
                              nullptr, 0, {}, nullptr, /*allow_weights=*/false);
  EXPECT_TRUE(model->residency().active);
  EXPECT_FALSE(model->residency().written_back);
  EXPECT_EQ(model->ResidentStateBytes(parked), held);
  EXPECT_EQ(life->server->spill_writes().written_bytes(), 0U);
  // Its request resumes where it was (nothing to restore).
  rt::SwapParts back;
  ASSERT_TRUE(life->server->Activate(*model, back));
  ASSERT_TRUE(life->server->FinishSwap(back));
  EXPECT_EQ(back.read_bytes, 0U);
  ASSERT_TRUE(life->server->SelectRequestBranches(*model, on));
  while (!(*session)->done()) ASSERT_TRUE(model->RunGenerationWave(waves));
  ASSERT_TRUE((*session)->Finish());
  session->reset();
  EXPECT_EQ(out.tokens, reference.tokens);
  EXPECT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
}

// M6 P2: partial eviction is the default. Under a capacity that holds the
// outgoing model and only part of the incoming one beside it, A->B displaces
// only the selected part of A's weights (its displacement record and the
// catalog agree), B->A reloads only what was displaced, and A's output after
// the round trip equals its output before it at the same composition.
TEST_P(GemmaEngineServingGpu, PartialSwitchDisplacesOnlySelectedWeightsAndReturnsExact) {
  if (gemma2.empty() || gemma3.empty()) {
    GTEST_FAIL() << "no published v1 Gemma2 and Gemma3 in " << life->roles.installed;
  }
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(other);
  // Size the capacity from an uncapped start: A's actual occupancy, plus B's
  // weights less half of A's, so B fits only by displacing part of A.
  ASSERT_TRUE(Start());
  const auto weight_bytes = [&](const rt::Served& served) {
    std::uint64_t bytes = 0;
    EXPECT_TRUE(life->server->node().Call(
        [&]() -> rt::Status {
          for (const auto extent : served.weights())
            bytes += life->server->node().catalog().Describe(extent)->descriptor.size.value();
          return {};
        },
        "summing a model's weight bytes"));
    return bytes;
  };
  const std::uint64_t a_bytes = weight_bytes(*model);
  const std::uint64_t b_bytes = weight_bytes(*life->server->Find("other"));
  std::uint64_t occupancy = 0;
  ASSERT_TRUE(life->server->node().Call(
      [&]() -> rt::Status {
        occupancy = life->server->node()
                        .catalog()
                        .OccupancyOf(life->server->node().domain())
                        .Total()
                        .value();
        return {};
      },
      "measuring the outgoing model's occupancy"));
  ASSERT_GT(a_bytes, 0U);
  ASSERT_TRUE(Retire());
  constexpr std::uint64_t kTwoMiB = std::uint64_t{2} << 20U;
  // The fixed 32 MiB startup prepayment: the automatic parser loan (about
  // 9 GB) would not fit under a cap this small.
  life->options.diagnostic_startup_host_bytes = 32ULL << 20U;
  life->options.diagnostic_budget_cap_bytes =
      (occupancy + b_bytes - (a_bytes / 2)) / kTwoMiB * kTwoMiB;
  const auto started = Start();
  ASSERT_TRUE(started) << started.error();
  auto* peer = dynamic_cast<rt::Llm*>(life->server->Find("other"));
  ASSERT_NE(peer, nullptr);
  const std::array<std::int32_t, 6> prompt{2, 818, 5279, 529, 7001, 563};
  std::vector<float> expected;
  ASSERT_TRUE((*model->branch(0))->Prefill(prompt, expected));

  const auto states = [&](const rt::Served& served) {
    std::vector<llmp::catalog::ExtentState> out;
    EXPECT_TRUE(life->server->node().Call(
        [&]() -> rt::Status {
          for (const auto extent : served.weights())
            out.push_back(life->server->node().catalog().Describe(extent)->state);
          return {};
        },
        "listing weight states"));
    return out;
  };
  // The runner's count of plans and graphs the reclaim order took.
  const auto reclaimed = [](const rt::Llm& l) {
    const std::string extra = l.extra();
    std::uint64_t total = 0;
    for (const std::string_view key : {R"("reclaimed_plans":)", R"("reclaimed_graphs":)"}) {
      const auto at = extra.find(key);
      EXPECT_NE(at, std::string::npos) << key;
      std::uint64_t count = 0;
      if (at != std::string::npos)
        std::from_chars(extra.data() + at + key.size(), extra.data() + extra.size(), count);
      total += count;
    }
    return total;
  };
  const std::uint64_t plans_reclaimed = reclaimed(*model) + reclaimed(*peer);
  const std::uint64_t reclaims_before = llmp::memory::ReclaimsTaken();
  rt::SwapParts there;
  ASSERT_TRUE(life->server->Activate(*peer, there));
  ASSERT_TRUE(life->server->FinishSwap(there));
  // One model's weights taken in a switch count one reclaim, not one per
  // extent (hundreds here), however many batches its prewarm adds.
  const std::uint64_t reclaims = llmp::memory::ReclaimsTaken() - reclaims_before;
  std::println("PARTIAL_SWITCH_RECLAIMS {}", reclaims);
  // B does not fit beside A (M6 P4): the switch time-slices, A goes out.
  EXPECT_FALSE(model->residency().active);
  EXPECT_TRUE(peer->residency().active);
  EXPECT_EQ(life->server->active_models().size(), 1U);
  EXPECT_LE(reclaims, 4U);
  // Only A's selected weights went: the record names A alone, with the
  // count and bytes the catalog shows missing, and the rest stays cached.
  const auto a_states = states(*model);
  const auto a_missing = static_cast<std::uint64_t>(std::ranges::count_if(
      a_states, [](auto s) { return s != llmp::catalog::ExtentState::kResident; }));
  ASSERT_EQ(there.displaced.size(), 1U);
  EXPECT_EQ(there.displaced.front().model, "gemma");
  EXPECT_EQ(there.displaced.front().extents, a_missing);
  EXPECT_EQ(there.displaced.front().bytes, there.evicted_weight_bytes);
  EXPECT_GT(a_missing, 0U);
  EXPECT_LT(a_missing, a_states.size());
  EXPECT_GT(there.retained_outgoing_weight_bytes, 0U);
  ASSERT_GT(a_missing, 8U);
  // Measured at commit, after the prewarm: retained and displaced add up
  // to all of A's weights, resident at the request.
  EXPECT_EQ(there.retained_outgoing_weight_bytes + there.displaced.front().bytes, a_bytes);
  EXPECT_GE(there.reloaded_bytes, b_bytes);  // B's whole closure was cold
  for (const auto s : states(*peer)) EXPECT_EQ(s, llmp::catalog::ExtentState::kResident);
  // The switch took no plan or graph while idle weights covered its room.
  EXPECT_EQ(reclaimed(*model) + reclaimed(*peer), plans_reclaimed);

  // A sat idle through many reclaims while B served (a reuse chance halved
  // 64 times): the room for A's return still takes none of A's own plans
  // and graphs. (The restamp of the incoming model's plans is one reason;
  // on this pair B's weights cover the room without it too, so this does
  // not isolate it.)
  for (int i = 0; i < 64; ++i) llmp::memory::RaiseReclaimInflation(0.0);
  {
    const std::array<rt::Llm::Branch*, 1> on_b{*peer->branch(0)};
    ASSERT_TRUE(life->server->SelectRequestBranches(*peer, on_b));
    ASSERT_TRUE(on_b[0]->Clear());
    std::vector<float> b_head;
    ASSERT_TRUE(on_b[0]->Prefill(prompt, b_head));
    EXPECT_TRUE(life->server->RetireRequestBranches(*peer, true).references_retired);
  }
  // (B's prefill may itself take A's aged plans or more of its weights.)
  const std::uint64_t a_reclaimed = reclaimed(*model);
  std::uint64_t a_resident = 0;
  ASSERT_TRUE(life->server->node().Call(
      [&]() -> rt::Status {
        for (const auto extent : model->weights()) {
          const auto view = life->server->node().catalog().Describe(extent);
          if (view->state == llmp::catalog::ExtentState::kResident)
            a_resident += view->descriptor.size.value();
        }
        return {};
      },
      "summing A's resident weights"));

  rt::SwapParts back;
  ASSERT_TRUE(life->server->Activate(*model, back));
  ASSERT_TRUE(life->server->FinishSwap(back));
  EXPECT_EQ(reclaimed(*model), a_reclaimed);
  const std::uint64_t plans_after_back = reclaimed(*model) + reclaimed(*peer);
  // The return reloads only what A lost: its retained part counts as cached.
  EXPECT_EQ(back.retained_incoming_weight_bytes, a_resident);
  for (const auto s : states(*model)) EXPECT_EQ(s, llmp::catalog::ExtentState::kResident);
  std::uint64_t displaced_b = 0;
  for (const auto& d : back.displaced) {
    EXPECT_EQ(d.model, "other");
    displaced_b += d.bytes;
  }
  EXPECT_EQ(displaced_b, back.evicted_weight_bytes);
  // More round trips take no plan or graph either while weights cover the
  // room (this pair is too small to show the per-extent aging the gate
  // measured; memory_test's weight-batch case covers the count itself).
  for (int round = 0; round < 3; ++round) {
    rt::SwapParts out_again, in_again;
    ASSERT_TRUE(life->server->Activate(*peer, out_again));
    ASSERT_TRUE(life->server->FinishSwap(out_again));
    ASSERT_TRUE(life->server->Activate(*model, in_again));
    ASSERT_TRUE(life->server->FinishSwap(in_again));
  }
  EXPECT_EQ(reclaimed(*model) + reclaimed(*peer), plans_after_back);

  const std::array<rt::Llm::Branch*, 1> resumed{*model->branch(0)};
  ASSERT_TRUE(life->server->SelectRequestBranches(*model, resumed));
  ASSERT_TRUE(resumed[0]->Clear());
  std::vector<float> actual;
  ASSERT_TRUE(resumed[0]->Prefill(prompt, actual));
  ASSERT_EQ(actual.size(), expected.size());
  EXPECT_EQ(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)), 0);
  EXPECT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
}

// M6 P2 (F19): the room for a model's activation counts its own plans and
// graphs as used now. A returns after sitting idle through many reclaims
// while B served, so its plans' own stamps halve their chance of reuse
// 64 times and would make them nearly free to take; B's weights were used
// at B's last request. The room for A's return takes B's weights, not the
// plans A's prewarm and first output are about to run again.
TEST_P(GemmaEngineServingGpu, AReturningModelsAgedPlansStayWhileOtherWeightsCoverItsRoom) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2", "gemma3");
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(other);
  // The capacity as PartialSwitchDisplacesOnlySelectedWeightsAndReturnsExact
  // sizes it: B fits only by displacing part of A, and A's return only by
  // displacing part of B.
  ASSERT_TRUE(Start());
  const auto weight_bytes = [&](const rt::Served& served) {
    std::uint64_t bytes = 0;
    EXPECT_TRUE(life->server->node().Call(
        [&]() -> rt::Status {
          for (const auto extent : served.weights())
            bytes += life->server->node().catalog().Describe(extent)->descriptor.size.value();
          return {};
        },
        "summing a model's weight bytes"));
    return bytes;
  };
  const std::uint64_t a_bytes = weight_bytes(*model);
  const std::uint64_t b_bytes = weight_bytes(*life->server->Find("other"));
  std::uint64_t occupancy = 0;
  ASSERT_TRUE(life->server->node().Call(
      [&]() -> rt::Status {
        occupancy = life->server->node()
                        .catalog()
                        .OccupancyOf(life->server->node().domain())
                        .Total()
                        .value();
        return {};
      },
      "measuring the outgoing model's occupancy"));
  ASSERT_GT(a_bytes, 0U);
  ASSERT_TRUE(Retire());
  constexpr std::uint64_t kTwoMiB = std::uint64_t{2} << 20U;
  // The fixed 32 MiB startup prepayment: the automatic parser loan (about
  // 9 GB) would not fit under a cap this small.
  life->options.diagnostic_startup_host_bytes = 32ULL << 20U;
  life->options.diagnostic_budget_cap_bytes =
      (occupancy + b_bytes - (a_bytes / 2)) / kTwoMiB * kTwoMiB;
  const auto started = Start();
  ASSERT_TRUE(started) << started.error();
  auto* peer = dynamic_cast<rt::Llm*>(life->server->Find("other"));
  ASSERT_NE(peer, nullptr);
  // A runner report's unsigned field.
  const auto field = [](const rt::Llm& l, std::string_view name) {
    const std::string extra = l.extra();
    const std::string key = std::format(R"("{}":)", name);
    const auto at = extra.find(key);
    EXPECT_NE(at, std::string::npos) << key;
    std::uint64_t value = 0;
    if (at != std::string::npos)
      std::from_chars(extra.data() + at + key.size(), extra.data() + extra.size(), value);
    return value;
  };
  const auto reclaimed = [&](const rt::Llm& l) {
    return field(l, "reclaimed_plans") + field(l, "reclaimed_graphs");
  };
  const auto prefill = [&](rt::Llm& l, std::size_t tokens) {
    std::vector<std::int32_t> prompt(tokens, 818);
    prompt.front() = 2;
    const std::array<rt::Llm::Branch*, 1> on{*l.branch(0)};
    ASSERT_TRUE(life->server->SelectRequestBranches(l, on));
    ASSERT_TRUE(on[0]->Clear());
    std::vector<float> head;
    ASSERT_TRUE(on[0]->Prefill(prompt, head));
    // Its weights' use is recorded here, at the request's end.
    EXPECT_TRUE(life->server->RetireRequestBranches(l, true).references_retired);
  };
  // A plans more shapes than its floor (the newest plans one step holds at
  // once, kept whatever their age) keeps: those past it are what an aged
  // stamp would expose. The floor keeps the plan that crosses it too, so A
  // plans until two average plans lie past it.
  const auto past_floor = [&] {
    const std::uint64_t plans = field(*model, "plans");
    const std::uint64_t host = field(*model, "plan_host_bytes");
    const std::uint64_t kept = field(*model, "plan_floor");
    return plans != 0 && host > kept && host - kept >= 2 * (host / plans);
  };
  for (const std::size_t tokens :
       {6U, 40U, 96U, 200U, 450U, 900U, 1300U, 1700U, 2100U, 2500U, 2900U, 3300U, 3700U}) {
    prefill(*model, tokens);
    if (past_floor()) break;
  }
  ASSERT_TRUE(past_floor()) << model->extra();
  const std::uint64_t a_plans = field(*model, "plans");

  rt::SwapParts there;
  ASSERT_TRUE(life->server->Activate(*peer, there));
  ASSERT_TRUE(life->server->FinishSwap(there));
  ASSERT_FALSE(model->residency().active);
  prefill(*peer, 6);  // what B's requests need, made room for now
  // A sits idle through many reclaims while B serves, and B's last request
  // (which needs no more room) records its weights' use after them.
  for (int i = 0; i < 64; ++i) llmp::memory::RaiseReclaimInflation(0.0);
  const std::uint64_t reclaims = llmp::memory::ReclaimsTaken();
  prefill(*peer, 6);
  ASSERT_EQ(llmp::memory::ReclaimsTaken(), reclaims);
  const std::uint64_t a_reclaimed = reclaimed(*model);
  ASSERT_EQ(field(*model, "plans"), a_plans);

  rt::SwapParts back;
  ASSERT_TRUE(life->server->Activate(*model, back));
  ASSERT_TRUE(life->server->FinishSwap(back));
  EXPECT_GT(back.evicted_weight_bytes, 0U);  // the room was made, from B's weights
  EXPECT_EQ(reclaimed(*model), a_reclaimed);
  EXPECT_EQ(field(*model, "plans"), a_plans);
}

// The whole-model control (D-036, D-055): a switch takes every one of the
// outgoing model's weights through the same swap transaction, records them
// as displaced, and the return reloads them all, exactly.
TEST_P(GemmaEngineServingGpu, WholeModelControlDisplacesEveryWeightAndReturnsExact) {
  if (gemma2.empty() || gemma3.empty()) {
    GTEST_FAIL() << "no published v1 Gemma2 and Gemma3 in " << life->roles.installed;
  }
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(other);
  life->options.whole_model_control = true;
  const auto started = Start();
  ASSERT_TRUE(started) << started.error();
  auto* peer = dynamic_cast<rt::Llm*>(life->server->Find("other"));
  ASSERT_NE(peer, nullptr);
  const std::array<std::int32_t, 6> prompt{2, 818, 5279, 529, 7001, 563};
  std::vector<float> expected;
  ASSERT_TRUE((*model->branch(0))->Prefill(prompt, expected));
  const auto resident = [&](const rt::Served& served, std::uint64_t& bytes) {
    std::uint64_t count = 0;
    bytes = 0;
    EXPECT_TRUE(life->server->node().Call(
        [&]() -> rt::Status {
          for (const auto extent : served.weights()) {
            const auto view = life->server->node().catalog().Describe(extent);
            if (view->state == llmp::catalog::ExtentState::kResident) {
              ++count;
              bytes += view->descriptor.size.value();
            }
          }
          return {};
        },
        "counting resident weights"));
    return count;
  };
  std::uint64_t a_bytes = 0;
  const std::uint64_t a_extents = resident(*model, a_bytes);
  ASSERT_EQ(a_extents, model->weights().size());

  rt::SwapParts there;
  ASSERT_TRUE(life->server->Activate(*peer, there));
  ASSERT_TRUE(life->server->FinishSwap(there));
  std::uint64_t left = 0;
  EXPECT_EQ(resident(*model, left), 0U);
  ASSERT_EQ(there.displaced.size(), 1U);
  EXPECT_EQ(there.displaced.front().model, "gemma");
  EXPECT_EQ(there.displaced.front().extents, a_extents);
  EXPECT_EQ(there.displaced.front().bytes, a_bytes);
  EXPECT_EQ(there.evicted_weight_bytes, a_bytes);
  EXPECT_EQ(there.retained_outgoing_weight_bytes, 0U);

  rt::SwapParts back;
  ASSERT_TRUE(life->server->Activate(*model, back));
  ASSERT_TRUE(life->server->FinishSwap(back));
  EXPECT_EQ(back.retained_incoming_weight_bytes, 0U);
  EXPECT_GE(back.reloaded_bytes, a_bytes);
  std::uint64_t b_left = 0;
  EXPECT_EQ(resident(*peer, b_left), 0U);
  std::uint64_t a_back = 0;
  EXPECT_EQ(resident(*model, a_back), a_extents);

  const std::array<rt::Llm::Branch*, 1> resumed{*model->branch(0)};
  ASSERT_TRUE(life->server->SelectRequestBranches(*model, resumed));
  ASSERT_TRUE(resumed[0]->Clear());
  std::vector<float> actual;
  ASSERT_TRUE(resumed[0]->Prefill(prompt, actual));
  ASSERT_EQ(actual.size(), expected.size());
  EXPECT_EQ(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)), 0);
  EXPECT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
}

// D-146 (R3e1): a fork's state survives an A->B->A activation. Owner 1
// forks owner 0's idle state (mapping the global layers' whole extents
// below the cut); the swap away makes each branch's mapped blocks its own
// before its write-back, and back again owner 1 continues its own history
// exactly as owner 0 continues the same tokens.
TEST_P(GemmaEngineServingGpu, AForkSurvivesASwapAwayAndBack) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2", "gemma3");
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(other);
  // A time-sliced swap, the write-back path: placements that fit together
  // would stay co-resident (P4a) and write nothing back.
  life->options.single_resident_control = true;
  const auto started = Start();
  ASSERT_TRUE(started) << started.error();
  auto* peer_model = dynamic_cast<rt::Llm*>(life->server->Find("other"));
  ASSERT_NE(peer_model, nullptr);
  const auto tokens = [](std::size_t count, std::uint32_t seed) {
    std::vector<std::int32_t> out(count);
    for (std::size_t p = 0; p < count; ++p)
      out[p] = static_cast<std::int32_t>(100 + ((p * 7919U + 13U + seed * 31U) % 50000U));
    return out;
  };
  const std::size_t cut = GetParam() == 2 ? 1500 : 1200;
  const auto peer = tokens(cut, 0);
  auto forked = peer;
  const auto suffix = tokens(9, 3);
  forked.insert(forked.end(), suffix.begin(), suffix.end());
  auto continued = forked;
  const auto more = tokens(11, 5);
  continued.insert(continued.end(), more.begin(), more.end());
  // Each turn's cohort is its owner alone, as the server selects it: the
  // other owner is idle, a fork's source.
  const auto prompt = [&](std::uint32_t owner, std::span<const std::int32_t> prompt_tokens,
                          std::vector<float>& head, std::uint32_t& reused) -> rt::Status {
    const std::array<rt::Llm::Branch*, 1> alone{*model->branch(owner)};
    if (auto selected = life->server->SelectRequestBranches(*model, alone); !selected)
      return selected;
    if (auto ran = alone[0]->PreparePrompt(prompt_tokens, 0, head, reused); !ran) return ran;
    return life->server->EndRequestBranches(*model);
  };
  ASSERT_TRUE((*model->branch(0))->Clear());
  ASSERT_TRUE((*model->branch(1))->Clear());
  std::vector<float> head;
  std::uint32_t reused = 0;
  ASSERT_TRUE(prompt(0, peer, head, reused));
  std::vector<float> head_fork;
  {
    auto ran = prompt(1, forked, head_fork, reused);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  }
  EXPECT_EQ(reused, cut) << "the peer's pages";
  const auto mapped = [&] {
    const auto& slots = model->runner().slots();
    std::size_t n = 0;
    for (const auto id : slots.live(1, 0).extents()) n += slots.live(1, 0).Maps(id) ? 1 : 0;
    return n;
  };
  if (GetParam() == 2) EXPECT_GT(mapped(), 0U) << "the global layers' first extents";
  std::vector<float> head_own;
  ASSERT_TRUE(prompt(0, forked, head_own, reused));
  EXPECT_EQ(reused, cut) << "its live history";
  EXPECT_TRUE(head_fork == head_own) << "the forked head";

  rt::SwapParts there;
  {
    auto swapped = life->server->Activate(*peer_model, there);
    ASSERT_TRUE(swapped) << (swapped ? "" : swapped.error());
    ASSERT_TRUE(life->server->FinishSwap(there));
  }
  rt::SwapParts back;
  {
    auto swapped = life->server->Activate(*model, back);
    ASSERT_TRUE(swapped) << (swapped ? "" : swapped.error());
    ASSERT_TRUE(life->server->FinishSwap(back));
  }
  EXPECT_EQ(mapped(), 0U) << "made its own before the write-back";

  std::vector<float> head_fork_back;
  {
    auto ran = prompt(1, continued, head_fork_back, reused);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  }
  EXPECT_EQ(reused, forked.size()) << "the fork's own history, back from the swap";
  std::vector<float> head_own_back;
  {
    auto ran = prompt(0, continued, head_own_back, reused);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  }
  EXPECT_EQ(reused, forked.size());
  ASSERT_FALSE(head_fork_back.empty());
  EXPECT_TRUE(head_fork_back == head_own_back) << "the fork continues exactly";
}

// The whole-model control under pressure: all of the outgoing model's
// weights, credited to the swap, fall just short, so the room takes its plans
// and graphs too; the credited weights are never offered to the order again
// (selected twice, the next round would drop them and refuse the room).
TEST_P(GemmaEngineServingGpu, WholeModelControlTakesPlansWhenItsWeightsFallShort) {
  if (gemma2.empty() || gemma3.empty()) {
    GTEST_FAIL() << "no published v1 Gemma2 and Gemma3 in " << life->roles.installed;
  }
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  life->config.models.push_back(other);
  life->options.whole_model_control = true;
  // A small budget, so the filler below pins little host memory.
  life->options.diagnostic_startup_host_bytes = 32ULL << 20U;
  life->options.diagnostic_budget_cap_bytes = std::uint64_t{20} << 30U;
  const auto started = Start();
  ASSERT_TRUE(started) << started.error();
  auto& node = life->server->node();
  auto* peer = dynamic_cast<rt::Llm*>(life->server->Find("other"));
  ASSERT_NE(peer, nullptr);
  const auto bytes_of = [&](const rt::Served& served, bool missing) {
    std::uint64_t bytes = 0;
    EXPECT_TRUE(node.Call(
        [&]() -> rt::Status {
          for (const auto& [extent, generation] : served.everything().extents) {
            const auto view = node.catalog().Describe(extent);
            if (!missing || view->state != llmp::catalog::ExtentState::kResident)
              bytes += view->descriptor.size.value();
          }
          return {};
        },
        "summing a closure"));
    return bytes;
  };
  const auto weight_bytes = [&](const rt::Served& served) {
    std::uint64_t bytes = 0;
    EXPECT_TRUE(node.Call(
        [&]() -> rt::Status {
          for (const auto extent : served.weights())
            bytes += node.catalog().Describe(extent)->descriptor.size.value();
          return {};
        },
        "summing weights"));
    return bytes;
  };
  // From the model with fewer weights to the one with more, so evicting all
  // of the first cannot cover the second; each has run once (plans built).
  rt::Llm* small = weight_bytes(*model) < weight_bytes(*peer) ? model : peer;
  rt::Llm* large = small == model ? peer : model;
  // Each switch's prewarm, deferred to idle time (the default since M6
  // P5b2), runs as the driver's idle time between requests would: both
  // models' plans are built, so what they hold together passes the node's
  // host floor and the small model's plans and graphs give room back (below
  // the floor they give none, RE-155, and the room is rightly refused).
  rt::SwapParts swap;
  for (rt::Llm* next : {static_cast<rt::Llm*>(peer), model, small}) {
    if (life->server->resident() != next) {
      ASSERT_TRUE(life->server->Activate(*next, swap));
      ASSERT_TRUE(life->server->FinishSwap(swap));
    }
    life->server->RunDeferredPrewarm([] { return false; });
    ASSERT_FALSE(life->server->prewarm_deferred());
  }
  const auto reclaimed = [](const rt::Llm& l) {
    const std::string extra = l.extra();
    std::uint64_t total = 0;
    for (const std::string_view key : {R"("reclaimed_plans":)", R"("reclaimed_graphs":)"}) {
      const auto at = extra.find(key);
      EXPECT_NE(at, std::string::npos) << key;
      std::uint64_t count = 0;
      if (at != std::string::npos)
        std::from_chars(extra.data() + at + key.size(), extra.data() + extra.size(), count);
      total += count;
    }
    return total;
  };
  const std::uint64_t small_weights = weight_bytes(*small);
  const std::uint64_t large_missing = bytes_of(*large, /*missing=*/true);
  ASSERT_GT(large_missing, small_weights + (8ULL << 20U));
  std::uint64_t occupied = 0;
  ASSERT_TRUE(node.Call(
      [&]() -> rt::Status {
        occupied = node.catalog().OccupancyOf(node.domain()).Total().value();
        return {};
      },
      "reading the occupancy"));
  // Free room after the filler: the large model's missing bytes less all of
  // the small model's weights, short by 4 MiB.
  constexpr std::uint64_t kShort = std::uint64_t{4} << 20U;
  const std::uint64_t free_room = large_missing - small_weights - kShort;
  ASSERT_GT(node.budget().value(), occupied + free_room);
  std::vector<llmp::catalog::ExtentId> staging;
  auto filler = node.Pinned(node.budget().value() - occupied - free_room, 0, staging);
  ASSERT_TRUE(filler) << (filler ? "" : filler.error());
  const std::uint64_t small_reclaimed = reclaimed(*small);
  const auto switched = life->server->Activate(*large, swap);
  ASSERT_TRUE(switched) << (switched ? "" : switched.error());
  ASSERT_TRUE(life->server->FinishSwap(swap));
  EXPECT_EQ(life->server->resident(), large);
  EXPECT_GT(reclaimed(*small), small_reclaimed);
  std::uint64_t displaced_small = 0;
  for (const auto& d : swap.displaced)
    if (d.model == small->name()) displaced_small += d.bytes;
  EXPECT_EQ(displaced_small, small_weights);
  ASSERT_TRUE(node.FreePinned(*filler));
}

TEST_P(GemmaEngineServingGpu, FailedPartialLoadPreservesCachesAndRecreatesSavedRecord) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2", "gemma3", "gemma26");
  ASSERT_TRUE(Held("gemma2", gemma2));
  ASSERT_TRUE(Held("gemma3", gemma3));
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  // Its six-token conversation is worth writing back (the spill write
  // budget's value gate, D-055 as amended 2026-12-17): at the default
  // recompute cost, recomputing it costs less than writing and restoring
  // it, so the swap would drop it and keep no record.
  other.overrides["recompute_ms_per_token"] = 1000.0;
  life->config.models.push_back(other);
  auto inactive_entry = other;
  inactive_entry.name = "inactive";
  ASSERT_TRUE(Held("gemma26", gemma4));
  inactive_entry.artifact = gemma4;
  life->config.models.push_back(inactive_entry);
  life->options.keep_conversations = true;
  life->config.memory.keep_across_restart = true;
  // The swap's failure path (time-slicing): its switches write back the
  // outgoing conversations, which M6 P4 would keep resident beside it.
  life->options.single_resident_control = true;
  ASSERT_TRUE(Start());
  auto* peer = dynamic_cast<rt::Llm*>(life->server->Find("other"));
  ASSERT_NE(peer, nullptr);
  ASSERT_TRUE(peer->keeps());
  const std::array<std::int32_t, 6> prompt{2, 818, 5279, 529, 7001, 563};
  std::vector<float> expected;
  ASSERT_TRUE((*model->branch(0))->Prefill(prompt, expected));
  rt::SwapParts swap;
  auto* inactive = life->server->Find("inactive");
  ASSERT_NE(inactive, nullptr);
  ASSERT_TRUE(life->server->Activate(*inactive, swap));
  ASSERT_TRUE(life->server->FinishSwap(swap));
  ASSERT_TRUE(life->server->Activate(*peer, swap));
  ASSERT_TRUE(life->server->FinishSwap(swap));
  const std::array<rt::Llm::Branch*, 1> selected{*peer->branch(0)};
  ASSERT_TRUE(life->server->SelectRequestBranches(*peer, selected));
  std::vector<float> peer_head;
  ASSERT_TRUE(selected[0]->Prefill(prompt, peer_head));
  ASSERT_TRUE(life->server->Activate(*model, swap));
  ASSERT_TRUE(life->server->FinishSwap(swap));
  ASSERT_TRUE(life->server->DrainKept(rt::Clock::now() + std::chrono::seconds(10)));
  std::filesystem::path record;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(life->roles.spill))
    if (entry.path().filename() == "slot-0.record" &&
        entry.path().parent_path().filename() == *other.artifact)
      record = entry.path();
  ASSERT_FALSE(record.empty());
  const auto read = [&]() {
    std::ifstream file(record, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
  };
  const auto before_record = read();
  ASSERT_FALSE(before_record.empty());
  const auto weights = peer->weights();
  ASSERT_GT(weights.size(), 1U);
  std::vector<llmp::catalog::ExtentId> inactive_cached;
  ASSERT_TRUE(life->server->node().Call(
      [&]() -> rt::Status {
        for (const auto extent : inactive->weights())
          if (life->server->node().catalog().Describe(extent)->state ==
              llmp::catalog::ExtentState::kResident)
            inactive_cached.push_back(extent);
        return {};
      },
      "snapshotting unrelated retained cache before the failed switch"));
  ASSERT_FALSE(inactive_cached.empty());
  const auto missing = weights.back();
  ASSERT_TRUE(life->server->node().Evict({missing}));
  llmp::scheduler::PageSource original;
  ASSERT_TRUE(life->server->node().Call(
      [&]() -> rt::Status {
        original = *life->server->node().scheduler().SourceOf(missing);
        auto bad = original;
        bad.read.offset = std::uint64_t{1} << 60U;  // a clean short-read failure
        if (!life->server->node().scheduler().SetSource(missing, bad))
          return std::unexpected("the test read failure source was refused");
        return {};
      },
      "injecting one missing weight read failure"));
  const auto failed = life->server->Activate(*peer, swap);
  EXPECT_FALSE(failed);
  EXPECT_EQ(life->server->resident(), model);
  // A failed switch reloaded nothing: its record reports no reload.
  EXPECT_EQ(swap.reloaded_extents, 0U);
  EXPECT_EQ(swap.reloaded_bytes, 0U);
  ASSERT_TRUE(life->server->node().Call(
      [&]() -> rt::Status {
        for (std::size_t i = 0; i + 1 < weights.size(); ++i)
          EXPECT_EQ(life->server->node().catalog().Describe(weights[i])->state,
                    llmp::catalog::ExtentState::kResident);
        for (const auto extent : model->weights())
          EXPECT_EQ(life->server->node().catalog().Describe(extent)->state,
                    llmp::catalog::ExtentState::kResident);
        for (const auto extent : inactive_cached)
          EXPECT_EQ(life->server->node().catalog().Describe(extent)->state,
                    llmp::catalog::ExtentState::kResident);
        if (!life->server->node().scheduler().SetSource(missing, original))
          return std::unexpected("the original weight source could not be restored");
        return {};
      },
      "checking rollback cache preservation and repairing the injected source"));
  ASSERT_TRUE(life->server->DrainKept(rt::Clock::now() + std::chrono::seconds(10)));
  EXPECT_EQ(read(), before_record);  // Unkeep was followed by proven saved generations.
  const std::array<rt::Llm::Branch*, 1> resumed{*model->branch(0)};
  ASSERT_TRUE(life->server->SelectRequestBranches(*model, resumed));
  ASSERT_TRUE(resumed[0]->Clear());
  std::vector<float> actual;
  ASSERT_TRUE(resumed[0]->Prefill(prompt, actual));
  ASSERT_EQ(actual.size(), expected.size());
  EXPECT_EQ(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)), 0);
  EXPECT_TRUE(life->server->RetireRequestBranches(*model, true).references_retired);
  // A later successful return uses the repaired missing source and retained cache.
  ASSERT_TRUE(life->server->Activate(*peer, swap));
  EXPECT_GT(swap.retained_incoming_weight_bytes, 0U);
  ASSERT_TRUE(life->server->FinishSwap(swap));
  ASSERT_TRUE(life->server->Activate(*model, swap));
  ASSERT_TRUE(life->server->FinishSwap(swap));
  ASSERT_TRUE(life->server->DrainKept(rt::Clock::now() + std::chrono::seconds(10)));
  const auto before_late_record = read();
  ASSERT_FALSE(before_late_record.empty());
  const auto unpinned = weights.front();
  ASSERT_TRUE(life->server->node().Call(
      [&]() -> rt::Status {
        life->server->node().scheduler().UnpinPlaces(std::span(&unpinned, 1));
        if (life->server->node().scheduler().PlacePinned(unpinned))
          return std::unexpected("the test weight still has another place pin");
        return {};
      },
      "injecting a completed-transfer readiness failure"));
  const auto late_failed = life->server->Activate(*peer, swap);
  EXPECT_FALSE(late_failed);
  EXPECT_EQ(life->server->resident(), model);
  ASSERT_TRUE(life->server->node().Call(
      [&]() -> rt::Status {
        if (!life->server->node().scheduler().PinPlaces(std::span(&unpinned, 1)))
          return std::unexpected("the readiness test's place pin could not be restored");
        return {};
      },
      "repairing the readiness-only failure"));
  ASSERT_TRUE(life->server->DrainKept(rt::Clock::now() + std::chrono::seconds(10)));
  EXPECT_EQ(read(), before_late_record);
  const auto outgoing_record =
      record.parent_path().parent_path() / *life->config.models.front().artifact / "slot-0.record";
  EXPECT_FALSE(std::filesystem::exists(outgoing_record));  // outgoing is live again
  ASSERT_TRUE(life->server->Activate(*peer, swap));
  EXPECT_GT(swap.restore, 0);  // incoming's spilled membership survived late rollback
  ASSERT_TRUE(life->server->FinishSwap(swap));
  ASSERT_TRUE(life->server->Activate(*model, swap));
  ASSERT_TRUE(life->server->FinishSwap(swap));
  const auto hash_state = [&]() { return StateHash(0); };
  const auto saved_hash = hash_state();
  ASSERT_TRUE(saved_hash);
  // Two independent failures: the incoming readiness check, followed by
  // a missing outgoing weight's short read during undo. No request runs
  // against either state between their completed spill and restoration.
  const auto outgoing_missing = model->weights().back();
  ASSERT_TRUE(life->server->node().Evict({outgoing_missing}));
  llmp::scheduler::PageSource outgoing_source;
  ASSERT_TRUE(life->server->node().Call(
      [&]() -> rt::Status {
        outgoing_source = *life->server->node().scheduler().SourceOf(outgoing_missing);
        auto bad = outgoing_source;
        bad.read.offset = std::uint64_t{1} << 60U;
        if (!life->server->node().scheduler().SetSource(outgoing_missing, bad))
          return std::unexpected("the undo read failure source was refused");
        life->server->node().scheduler().UnpinPlaces(std::span(&unpinned, 1));
        return {};
      },
      "injecting independent late readiness and undo-read failures"));
  const auto twice_failed = life->server->Activate(*peer, swap);
  EXPECT_FALSE(twice_failed);
  EXPECT_EQ(life->server->resident(), nullptr);
  ASSERT_TRUE(life->server->node().Call(
      [&]() -> rt::Status {
        if (!life->server->node().scheduler().SetSource(outgoing_missing, outgoing_source) ||
            !life->server->node().scheduler().PinPlaces(std::span(&unpinned, 1)))
          return std::unexpected("the double-failure sources could not be repaired");
        return {};
      },
      "repairing both completed failure controls"));
  ASSERT_TRUE(life->server->DrainKept(rt::Clock::now() + std::chrono::seconds(10)));
  EXPECT_TRUE(std::filesystem::exists(outgoing_record));
  EXPECT_FALSE(read().empty());
  ASSERT_TRUE(life->server->Activate(*model, swap));
  EXPECT_GT(swap.restore, 0);
  ASSERT_TRUE(life->server->FinishSwap(swap));
  const auto restored_hash = hash_state();
  ASSERT_TRUE(restored_hash);
  EXPECT_EQ(*restored_hash, *saved_hash);
}

// The shared workspace pages with the active model (runtime-serving.md,
// "Registration and the swap"): after every activation exactly the active
// model's prefix of it is resident; a swap refused for room moves none of
// it; and a swap whose page-in fails is undone with the outgoing model's
// prefix back and nothing of the incoming model's tail left resident.
TEST_P(GemmaEngineServingGpu, TheWorkspaceFollowsTheActiveModelThroughRefusalAndUndo) {
  LLMP_SKIP_UNLESS_PUBLISHED("gemma2", "gemma3");
  ASSERT_TRUE(Held("gemma2", gemma2));
  ASSERT_TRUE(Held("gemma3", gemma3));
  auto other = life->config.models.front();
  other.name = "other";
  other.artifact = GetParam() == 2 ? gemma3 : gemma2;
  other.overrides["context"] = std::int64_t{4096};
  other.overrides["max_slots"] = std::int64_t{1};  // narrower waves: a workspace of another size
  life->config.models.push_back(other);
  // Two small models fit a resident workspace; this test is the paged one's.
  life->options.pageable_workspace = true;
  // An ordinary start sizes the cap below: what the node holds fixed and the
  // larger active footprint, so a few GiB of staging fill the free room.
  if (const auto started = Start(); !started) FAIL() << started.error() << "\n" << Log();
  auto& first_node = life->server->node();
  EXPECT_TRUE(first_node.workspace_pageable());
  std::uint64_t largest = 0;
  for (const char* name : {"gemma", "other"}) {
    const auto* m = life->server->Find(name);
    ASSERT_NE(m, nullptr);
    largest = std::max(largest, rt::ActiveFootprint(m->weights().size() * en::kPagedExtent,
                                                    m->activations_needed(), m->pool_needed()));
  }
  const std::uint64_t fixed = life->server->fixed_bytes();
  ASSERT_TRUE(Retire());
  // At least the startup parser loan (with room for what precedes it),
  // which the cap bounds too.
  const auto loan = rt::StartupBootstrapBytes(life->config.models.size(), 1U << 20U);
  ASSERT_TRUE(loan);
  life->options.diagnostic_budget_cap_bytes =
      std::max(fixed + largest + (en::kHandleReserve * en::kPagedExtent), *loan + fixed) +
      (std::uint64_t{1} << 30U);
  // The swap's workspace (time-slicing): the smaller model fits in the
  // cap's slack beside the larger, which M6 P4 would keep co-resident with
  // both prefixes resident.
  life->options.single_resident_control = true;
  if (const auto capped = Start(); !capped) FAIL() << capped.error() << "\n" << Log();
  auto& node = life->server->node();
  rt::Served* gemma = life->server->Find("gemma");
  rt::Served* peer = life->server->Find("other");
  ASSERT_NE(gemma, nullptr);
  ASSERT_NE(peer, nullptr);
  const auto footprint = [](const rt::Served& m) {
    return rt::ActiveFootprint(m.weights().size() * en::kPagedExtent, m.activations_needed(),
                               m.pool_needed());
  };
  rt::Served* small = footprint(*gemma) < footprint(*peer) ? gemma : peer;
  rt::Served* large = small == gemma ? peer : gemma;
  const std::vector<llmp::catalog::ExtentId> workspace = node.workspace_extents();
  const std::set<llmp::catalog::ExtentId> all(workspace.begin(), workspace.end());
  const auto prefix = [&](const rt::Served& m) {
    std::set<llmp::catalog::ExtentId> named;
    for (const auto& [extent, generation] : m.everything().extents)
      if (all.contains(extent)) named.insert(extent);
    return named;
  };
  const auto resident = [&]() {
    std::set<llmp::catalog::ExtentId> found;
    EXPECT_TRUE(node.Call(
        [&]() -> rt::Status {
          for (const auto extent : workspace)
            if (node.catalog().Describe(extent)->state == llmp::catalog::ExtentState::kResident)
              found.insert(extent);
          return {};
        },
        "listing the resident workspace"));
    return found;
  };
  const auto small_prefix = prefix(*small), large_prefix = prefix(*large);
  ASSERT_FALSE(small_prefix.empty());
  EXPECT_NE(small_prefix, large_prefix);
  EXPECT_EQ(resident(), prefix(*gemma));  // the first activation
  rt::SwapParts swap;
  for (rt::Served* next : {small, large, small}) {
    if (life->server->resident() != next) {
      ASSERT_TRUE(life->server->Activate(*next, swap));
      ASSERT_TRUE(life->server->FinishSwap(swap));
    }
    EXPECT_EQ(resident(), prefix(*next)) << next->name();
  }
  // Refused for room: the free room held by staging, the larger footprint
  // does not fit beside it; nothing of the workspace moves. Its weights the
  // earlier switches retained (partial eviction) go first, or only the
  // missing ones would need room and it could fit.
  std::vector<llmp::catalog::ExtentId> retained;
  ASSERT_TRUE(node.Call(
      [&]() -> rt::Status {
        for (const auto extent : large->weights())
          if (node.catalog().Describe(extent)->state == llmp::catalog::ExtentState::kResident)
            retained.push_back(extent);
        return {};
      },
      "listing the larger model's retained weights"));
  if (!retained.empty()) ASSERT_TRUE(node.Evict(std::move(retained)));
  std::uint64_t occupied = 0;
  ASSERT_TRUE(node.Call(
      [&]() -> rt::Status {
        occupied = node.catalog().OccupancyOf(node.domain()).Total().value();
        return {};
      },
      "reading the occupancy"));
  ASSERT_LT(occupied + en::kPagedExtent, node.budget().value());
  std::vector<llmp::catalog::ExtentId> staging;
  auto filler = node.Pinned(node.budget().value() - occupied - en::kPagedExtent, 0, staging);
  ASSERT_TRUE(filler) << (filler ? "" : filler.error());
  EXPECT_FALSE(life->server->Activate(*large, swap));
  EXPECT_EQ(life->server->resident(), small);
  EXPECT_EQ(resident(), small_prefix);
  ASSERT_TRUE(node.FreePinned(*filler));
  // A failed page-in of the incoming model: undone, the outgoing prefix back.
  const auto missing = large->weights().back();
  llmp::scheduler::PageSource original;
  ASSERT_TRUE(node.Call(
      [&]() -> rt::Status {
        original = *node.scheduler().SourceOf(missing);
        auto bad = original;
        bad.read.offset = std::uint64_t{1} << 60U;  // a clean short-read failure
        if (!node.scheduler().SetSource(missing, bad))
          return std::unexpected("the test read failure source was refused");
        return {};
      },
      "injecting one incoming weight read failure"));
  EXPECT_FALSE(life->server->Activate(*large, swap));
  EXPECT_EQ(life->server->resident(), small);
  EXPECT_EQ(resident(), small_prefix);
  ASSERT_TRUE(node.Call(
      [&]() -> rt::Status {
        if (!node.scheduler().SetSource(missing, original))
          return std::unexpected("the original weight source could not be restored");
        return {};
      },
      "repairing the injected source"));
  ASSERT_TRUE(life->server->Activate(*large, swap));
  ASSERT_TRUE(life->server->FinishSwap(swap));
  EXPECT_EQ(resident(), large_prefix);
}

TEST_P(GemmaEngineGemma3Gpu, UnprovenPreparationStopsServerBeforeOwnerDestruction) {
  // The child is a fresh process (the threadsafe style re-executes the
  // binary for this case alone), so it runs whatever ran before it in this
  // one: a forked child ("fast") inherits the parent's CUDA context and
  // node threads from earlier cases, which a fork does not carry, and fails
  // before the guard it tests. Parent SetUp only creates paths and
  // configuration; CUDA/node threads are first created inside the child,
  // in the parent's scratch (RE-123). No production fault hook is involved.
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  ASSERT_EQ(setenv(kDeathScratch, scratch.c_str(), 1), 0);  // NOLINT(concurrency-mt-unsafe)
  EXPECT_EXIT(
      ([&] {
        if (!llmp::platform::InstallCrashPolicy("prepared-owner-control")) std::_Exit(61);
        log_to_stderr = true;
        if (!Start()) std::_Exit(62);
        auto& node = life->server->node();
        en::PagedModel& runner = model->paged();
        // An independently owned state uses the actual node registry without
        // exposing a runner's private state or adding a production fault hook.
        // It and the Server remain alive until the guard terminates this child.
        auto owned_state = std::make_unique<en::LiveState>("unknown-owner-control");
        auto& state = *owned_state;
        // Its reservation goes through the backing lane (never from inside a
        // Call: the lane may be refilling its handle reserve meanwhile), its
        // spill source on the scheduler's thread.
        if (!state.AddGrowing(node, "unknown owner", en::kPagedExtent, 0) ||
            !node.Call([&]() -> en::Status { return state.RegisterSpill(node, scratch); },
                       "register independent preparation owner"))
          std::_Exit(71);
        const std::array ranges = {en::LiveState::Range{0, 0, 16}};
        if (!state.Prepare(node, ranges).value_or(false) || !node.has_pending_state_preparation())
          std::_Exit(63);
        const auto charge = node.host_counted();
        const auto id = state.reserved_extents()[0];
        bool resident = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!resident && std::chrono::steady_clock::now() < deadline) {
          if (!node.Call(
                  [&]() -> en::Status {
                    resident =
                        node.catalog().Describe(id)->state == llmp::catalog::ExtentState::kResident;
                    return {};
                  },
                  "waiting for prepared owner"))
            std::_Exit(64);
          if (!resident) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!resident) std::_Exit(65);
        // Synthetic unknown CATALOG outcome, with mapped backing retained.
        // No provider/service eviction is issued or claimed to have retired.
        if (!node.Call(
                [&]() -> en::Status {
                  if (!node.catalog().InvalidateContents(id)) return std::unexpected("invalidate");
                  auto eviction = node.catalog().BeginEvict(id);
                  if (!eviction || !node.catalog().QuarantineEviction(*eviction))
                    return std::unexpected("unknown eviction");
                  return {};
                },
                "retain synthetic unknown prepared backing"))
          std::_Exit(66);
        if (state.FinishPreparation() || !state.preparing() ||
            !node.has_pending_state_preparation() || node.host_counted() != charge ||
            !state.extents().empty())
          std::_Exit(67);
        const std::array<en::PagedModel*, 1> models = {&runner};
        if (node.TearDown(models) || !state.preparing() || !node.has_pending_state_preparation() ||
            node.host_counted() != charge || !node.threaded())
          std::_Exit(68);
        bool owned = false;
        if (!node.Call(
                [&]() -> en::Status {
                  const auto view = node.catalog().Describe(id);
                  owned = view && view->state == llmp::catalog::ExtentState::kQuarantined &&
                          node.memory()
                              .MappedAt(node.scheduler().SourceOf(id)->backing->reservation,
                                        node.scheduler().SourceOf(id)->backing->offset)
                              .has_value();
                  return {};
                },
                "prove unknown prepared backing remains owned") ||
            !owned)
          std::_Exit(69);
        // Actual Server guard must stop before returning to any destructor.
        (void)life->server->TearDown();
        std::_Exit(70);
      }()),
      ::testing::ExitedWithCode(llmp::runtime::kExitFailure),
      "unproven service retirement; exiting before owner destruction:");
  ASSERT_EQ(unsetenv(kDeathScratch), 0);  // NOLINT(concurrency-mt-unsafe)
}

INSTANTIATE_TEST_SUITE_P(Q8Cache, GemmaEngineQ8CacheGpu, ::testing::Values(2U),
                         [](const ::testing::TestParamInfo<std::uint32_t>& info) {
                           return std::format("gemma{}", info.param);
                         });

INSTANTIATE_TEST_SUITE_P(NativeV1, GemmaEngineNativeV1Gpu, ::testing::Values(2U),
                         [](const ::testing::TestParamInfo<std::uint32_t>& info) {
                           return std::format("gemma{}", info.param);
                         });

INSTANTIATE_TEST_SUITE_P(Gemma3, GemmaEngineGemma3Gpu, ::testing::Values(3U),
                         [](const ::testing::TestParamInfo<std::uint32_t>& info) {
                           return std::format("gemma{}", info.param);
                         });

INSTANTIATE_TEST_SUITE_P(Families, GemmaEngineServingGpu, ::testing::Values(2U, 3U),
                         [](const ::testing::TestParamInfo<std::uint32_t>& info) {
                           return std::format("gemma{}", info.param);
                         });

}  // namespace
