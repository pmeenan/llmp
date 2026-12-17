// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Drafterless history-copy speculation (`history_rows`) on the published v1
// Gemmas (label `models`; docs/experiments/m35-history-copy-drafts, section
// 10, criterion E2 of prereg-gemma-quality.json): the exact invariants that
// hold whatever the multi-row verify's arithmetic.
//
// A greedy owner whose prompt repeats a passage, so its own history proposes
// drafts, generates beside a sampled peer, with every wave's form forced:
// `wave_form = "speculative"` (draft-verify waves) and, as its own case,
// `"plain"` (one-row decode waves beside the peer's). In `auto`, a wave with
// a sampling member chooses its form by costs measured in service
// (SpeedPolicy-1, execution/adaptive_wave_mode.h), so its form follows the
// clock and the exact invariants below would not be at a fixed composition
// (RE-080). In draft-verify waves the sampled peer may also speculate on its
// own history copies (SampSpec-1; Gemma 4's peers do), so its verify rows
// follow its content, and so does each wave's kind: a wave where either unit
// proposes is a verify, and the other unit rides it with its anchor alone
// (`RunPreparedGenerationWave`). Plan forms are keyed by a wave's total rows
// and engine GEMMs are not batch-invariant (plan.md I2), so the owner's
// arithmetic follows the wave's kind and composition, a composition channel,
// not a leak (RE-087; owner ruling 2026-11-20). What is claimed, and held:
// - content independence at a fixed wave kind and composition: while every
//   wave so far had the same rows from each unit (each unit's drafts, so
//   verify or plain), the greedy owner's tokens and logits rows are
//   bit-identical when the peer's prompt content and seed change at the same
//   length; after the first wave whose composition differs, nothing is
//   claimed (plain waves never differ, so there it is the whole output);
// - reproducibility at a fixed composition: the same pair run again gives
//   bit-identical tokens and rows for both owners while its waves repeat the
//   first run's composition (plain waves always do, so all of it): history
//   drafts size their verify steps from measured costs, a timed choice
//   (RE-107), so a speculative run's composition can differ from a wave on;
// each run on a fresh server (fresh state directory, no startup kernel race),
// so every run starts from the same state: a server carries what it learns
// between conversations (the persisted adaptive draft prior seeds the next
// conversation's history depth, and the kernel race's winners differ between
// starts, RE-107), which changes later runs' wave compositions from the first;
// both with the rows kept (the host-choice path) and, for the tokens, with
// none kept (the device-verify path the chat route serves). Full invariance
// across compositions is I2's per-alias batch-invariant mode, off by default.
//
// The token IDs are slice VQ's (docs/experiments/m35-vq-verify-equivalence,
// golden/batch_sensitivity.json: docs/vision.md by Gemma 3's GGUF tokenizer;
// the three models share the vocabulary).

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <vector>

#include "base/json.h"
#include "execution/sampling.h"
#include "runtime/serving.h"
#include "support/golden.h"
#include "v1_frozen.h"

namespace rt = llmp::runtime;
namespace cfg = llmp::config;
namespace golden = llmp::test_support::golden;

namespace {

constexpr std::uint32_t kHistoryRows = 7;
constexpr std::uint32_t kGreedyTokens = 48;
constexpr std::uint32_t kPeerTokens = 64;  // never ends before the greedy owner

struct Owners {
  std::array<std::vector<std::int32_t>, 2> tokens;
  std::array<std::vector<std::vector<float>>, 2> rows;
  std::uint64_t drafted = 0, accepted = 0, peer_drafted = 0;
  // Each wave's composition: the rows each unit drafted in it (a wave where
  // either drafted is a verify), and each unit's tokens after it.
  std::vector<std::array<std::uint64_t, 2>> waves;
  std::array<std::vector<std::size_t>, 2> unit_tokens;
};

// Whether every wave of `a` and `b` had the same composition.
bool SameWaves(const Owners& a, const Owners& b) { return a.waves == b.waves; }

// Unit `unit`'s tokens committed before the first wave whose composition
// differs between `a` and `b` (all of them when none differs): the span
// content independence and reproducibility are claimed over.
std::size_t SameCompositionTokens(const Owners& a, const Owners& b, std::size_t unit = 0) {
  const std::size_t n = std::min(a.waves.size(), b.waves.size());
  std::size_t w = 0;
  while (w < n && a.waves[w] == b.waves[w]) ++w;
  if (SameWaves(a, b)) return a.tokens[unit].size();
  return w == 0 ? 1 : std::min(a.unit_tokens[unit][w - 1], b.unit_tokens[unit][w - 1]);
}

bool SameRows(const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (a[i].size() != b[i].size() ||
        std::memcmp(a[i].data(), b[i].data(), a[i].size() * sizeof(float)) != 0)
      return false;
  return true;
}

class HistoryRowsGemmaGpu : public ::testing::TestWithParam<const char*> {
 protected:
  // The forced form of every wave of two (RE-080).
  virtual const char* WaveForm() const { return "speculative"; }
  void SetUp() override {
    const std::filesystem::path installed = llmp::test_support::V1Store();
    const auto artifact = llmp::test_support::V1IdNamed(GetParam());
    if (!artifact) GTEST_FAIL() << "no published v1 " << GetParam() << " in " << installed;
    LLMP_SKIP_UNLESS_PUBLISHED(*artifact);
    auto doc = golden::LoadJson("m35-vq-verify-equivalence", "batch_sensitivity.json");
    ASSERT_TRUE(doc) << doc.error();
    const auto ids = doc->root().find("ids");
    ASSERT_TRUE(ids.has_value());
    for (std::size_t i = 0; i < ids->size(); ++i)
      passage.push_back(static_cast<std::int32_t>(ids->at(i).int64().value_or(-1)));
    ASSERT_GE(passage.size(), 1024U);
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const std::filesystem::path root = base != nullptr ? base : ::testing::TempDir();
    std::error_code error;
    std::filesystem::create_directories(root, error);
    std::string name = (root / "history-rows-XXXXXX").string();
    ASSERT_NE(mkdtemp(name.data()), nullptr);
    scratch = name;
    roles.installed = installed;
    options.autotune = false;  // the kernel choice fixed between starts (RE-107)
    cfg::ModelEntry entry;
    entry.name = "gemma";
    entry.artifact = *artifact;
    entry.overrides["context"] = std::int64_t{4096};
    entry.overrides["max_slots"] = std::int64_t{2};
    entry.overrides["history_rows"] = std::int64_t{kHistoryRows};
    entry.overrides["wave_form"] = std::string(WaveForm());  // a fixed composition
    config.models.push_back(entry);
  }
  void TearDown() override {
    if (Retire() && !scratch.empty()) std::filesystem::remove_all(scratch);
  }
  // Retires the running server; false (and the server kept until exit) when
  // its retirement is unproven.
  bool Retire() {
    model = nullptr;
    if (!server) return true;
    const auto retired = server->TearDown();
    EXPECT_TRUE(retired) << (retired ? "" : retired.error());
    if (!retired) {
      // Unproven retirement: keep what the server borrows until exit.
      std::ignore = server.release();
      return false;
    }
    server.reset();
    return true;
  }
  // A fresh server with fresh spill and state directories: nothing a previous
  // run learned or persisted.
  void Restart() {
    ASSERT_TRUE(Retire());
    const std::filesystem::path run = scratch / std::to_string(starts++);
    roles.spill = run / "spill";
    roles.state = run / "state";
    std::filesystem::create_directories(roles.spill);
    std::filesystem::create_directories(roles.state);
    ASSERT_EQ(chmod(run.c_str(), 0700), 0);
    ASSERT_EQ(chmod(roles.spill.c_str(), 0700), 0);
    ASSERT_EQ(chmod(roles.state.c_str(), 0700), 0);
    server = std::make_unique<rt::Server>(config, roles, options, stderr);
    auto r = server->Start(true);
    ASSERT_TRUE(r) << r.error();
    model = dynamic_cast<rt::Llm*>(server->Find("gemma"));
    ASSERT_NE(model, nullptr);
    rt::SwapParts parts;
    r = server->Activate(*model, parts);
    ASSERT_TRUE(r) << r.error();
    ASSERT_EQ(model->settings().history_rows.value, kHistoryRows);
  }
  rt::Llm::Branch& Branch(std::uint32_t i) { return **model->branch(i); }

  // Three complete copies establish the repeated continuation before the final
  // partial copy, so the generated anchor can expose a real history-copy opportunity.
  std::vector<std::int32_t> Greedy() const {
    std::vector<std::int32_t> p;
    p.reserve(750);
    for (unsigned copy = 0; copy < 3; ++copy)
      p.insert(p.end(), passage.begin(), passage.begin() + 200);
    p.insert(p.end(), passage.begin(), passage.begin() + 150);
    return p;
  }
  // The peer's: 200 passage tokens from `at`.
  std::vector<std::int32_t> Peer(std::size_t at) const {
    return {passage.begin() + static_cast<std::ptrdiff_t>(at),
            passage.begin() + static_cast<std::ptrdiff_t>(at + 200)};
  }

  rt::Status Run(const std::vector<std::int32_t>& peer, std::uint64_t seed, bool rows,
                 Owners& out) {
    std::array<rt::Llm::Branch*, 2> active{&Branch(0), &Branch(1)};
    if (auto r = server->SelectRequestBranches(*model, active); !r) return r;
    const std::array<std::vector<std::int32_t>, 2> prompts{Greedy(), peer};
    std::array<rt::GenerateOptions, 2> generate;
    generate[0].max_tokens = kGreedyTokens;
    generate[1].max_tokens = kPeerTokens;
    generate[1].sampling = llmp::execution::SamplingParams{.temperature = 1.0F};
    generate[1].seed = seed;
    std::array<rt::Generation, 2> output;
    struct Sessions {
      std::array<std::unique_ptr<rt::Llm::PromptSession>, 2> prompt;
      std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> generation;
      ~Sessions() {
        for (auto& g : generation)
          if (g) {
            if (!g->done()) g->Cancel();
            std::ignore = g->Finish();
          }
        for (auto& p : prompt)
          if (p) {
            p->Cancel();
            std::ignore = p->Finish();
          }
      }
    } sessions;
    for (std::uint32_t id = 0; id < 2; ++id) {
      generate[id].stop = false;
      generate[id].keep_logits = rows;
      if (auto r = Branch(id).Clear(); !r) return r;
      auto begun = Branch(id).BeginPrompt(prompts[id]);
      if (!begun) return std::unexpected(begun.error());
      sessions.prompt[id] = std::move(*begun);
      sessions.prompt[id]->SetGenerationOutput(generate[id]);
      while (!sessions.prompt[id]->done())
        if (auto r = sessions.prompt[id]->Advance(); !r) return r;
    }
    for (std::uint32_t id = 0; id < 2; ++id) {
      auto opened = sessions.prompt[id]->BeginGeneration(generate[id], output[id]);
      if (!opened) return std::unexpected(opened.error());
      sessions.generation[id] = std::move(*opened);
    }
    while (!sessions.generation[0]->done()) {
      if (sessions.generation[1]->done())
        return std::unexpected("the sampled peer ended before the greedy owner");
      std::array<rt::Llm::GenerationSession*, 2> work{sessions.generation[0].get(),
                                                      sessions.generation[1].get()};
      const std::array<std::uint64_t, 2> before{output[0].drafted, output[1].drafted};
      if (auto r = model->RunGenerationWave(work); !r) return r;
      out.waves.push_back({output[0].drafted - before[0], output[1].drafted - before[1]});
      for (std::size_t id = 0; id < 2; ++id)
        out.unit_tokens[id].push_back(output[id].tokens.size());
    }
    sessions.generation[1]->Cancel();
    for (std::uint32_t id = 0; id < 2; ++id) {
      if (auto r = sessions.generation[id]->Finish(); !r) return r;
      sessions.generation[id].reset();
      out.tokens[id] = output[id].tokens;
      out.rows[id] = output[id].logits;
    }
    out.drafted = output[0].drafted;
    out.peer_drafted = output[1].drafted;
    out.accepted = output[0].accepted;
    if (out.tokens[0].size() != kGreedyTokens)
      return std::unexpected("the greedy owner did not generate its tokens");
    if (rows && out.rows[0].size() != kGreedyTokens)
      return std::unexpected("the greedy owner's rows were not kept");
    return {};
  }

  // The exact invariants, in the forced form's waves.
  void ExpectInvariants() {
    const bool speculative = std::string_view(WaveForm()) == "speculative";
    for (const bool rows : {true, false}) {
      SCOPED_TRACE(rows ? "rows kept" : "tokens only");
      Owners a, b, again;
      for (auto [owners, at, seed] :
           {std::tuple{&a, 400U, 11U}, std::tuple{&b, 700U, 12U}, std::tuple{&again, 400U, 11U}}) {
        Restart();
        ASSERT_FALSE(HasFatalFailure());
        const auto ran = Run(Peer(at), seed, rows, *owners);
        ASSERT_TRUE(ran) << ran.error();
      }
      if (speculative) {
        // The history copies speculated, and some drafts were kept.
        EXPECT_GT(a.drafted, 0U);
        EXPECT_GT(a.accepted, 0U);
        RecordProperty(rows ? "peer_drafted_rows" : "peer_drafted_tokens",
                       static_cast<int>(a.peer_drafted));
      } else {
        // Plain waves draft nothing, for either owner.
        EXPECT_EQ(a.drafted + b.drafted + again.drafted, 0U);
        EXPECT_EQ(a.peer_drafted + b.peer_drafted + again.peer_drafted, 0U);
      }
      // The peer differed in content.
      EXPECT_NE(a.tokens[1], b.tokens[1]);
      // Content independence at a fixed wave kind and composition: the owner's
      // output up to the first wave whose composition differs (the prefill's
      // token at least; plain waves never differ, so all of it).
      const std::size_t same = SameCompositionTokens(a, b);
      if (!speculative) EXPECT_EQ(same, a.tokens[0].size());
      ASSERT_GE(same, 1U);
      ASSERT_LE(same, std::min(a.tokens[0].size(), b.tokens[0].size()));
      const auto prefix = [](const auto& v, std::size_t n) {
        return std::vector(v.begin(),
                           v.begin() + static_cast<std::ptrdiff_t>(std::min(n, v.size())));
      };
      EXPECT_EQ(prefix(a.tokens[0], same), prefix(b.tokens[0], same));
      if (rows) EXPECT_TRUE(SameRows(prefix(a.rows[0], same), prefix(b.rows[0], same)));
      RecordProperty(rows ? "same_composition_rows" : "same_composition_tokens",
                     static_cast<int>(same));
      // Bit-reproducible at a fixed composition, for both owners: all of it
      // when every wave repeats its composition, else up to the first wave
      // that differs. Fresh servers start from the same state, but history
      // drafts size their verify steps from measured costs (RE-107), so a
      // run's composition can differ from a wave on.
      if (!speculative) EXPECT_TRUE(SameWaves(a, again));
      RecordProperty(rows ? "repeated_waves_rows" : "repeated_waves_tokens",
                     SameWaves(a, again) ? 1 : 0);
      for (std::size_t unit = 0; unit < 2; ++unit) {
        SCOPED_TRACE(unit == 0 ? "greedy owner" : "sampled peer");
        if (SameWaves(a, again)) {
          EXPECT_EQ(a.tokens[unit], again.tokens[unit]);
          EXPECT_TRUE(SameRows(a.rows[unit], again.rows[unit]));
          continue;
        }
        const std::size_t kept = SameCompositionTokens(a, again, unit);
        ASSERT_GE(kept, 1U);
        ASSERT_LE(kept, std::min(a.tokens[unit].size(), again.tokens[unit].size()));
        EXPECT_EQ(prefix(a.tokens[unit], kept), prefix(again.tokens[unit], kept));
        EXPECT_TRUE(SameRows(prefix(a.rows[unit], kept), prefix(again.rows[unit], kept)));
      }
      if (rows)
        for (const auto& row : a.rows[0])
          EXPECT_TRUE(std::ranges::all_of(row, [](float v) { return std::isfinite(v); }));
      RecordProperty(rows ? "drafted_rows" : "drafted_tokens", static_cast<int>(a.drafted));
      RecordProperty(rows ? "accepted_rows" : "accepted_tokens", static_cast<int>(a.accepted));
    }
  }

  std::vector<std::int32_t> passage;
  std::filesystem::path scratch;
  cfg::NodeConfig config;
  cfg::RuntimeRoles roles;
  rt::ServingOptions options;
  std::unique_ptr<rt::Server> server;
  rt::Llm* model = nullptr;
  int starts = 0;
};

TEST_P(HistoryRowsGemmaGpu, AGreedyOwnersOutputIsIndependentOfItsPeerAndReproducible) {
  ExpectInvariants();
}

// The same invariants in plain waves: each owner decodes one row a wave beside
// the peer's (the vector attention's path); none verifies drafts.
class HistoryRowsGemmaPlainGpu : public HistoryRowsGemmaGpu {
 protected:
  const char* WaveForm() const override { return "plain"; }
};

TEST_P(HistoryRowsGemmaPlainGpu, AGreedyOwnersOutputIsIndependentOfItsPeerAndReproducible) {
  ExpectInvariants();
}

INSTANTIATE_TEST_SUITE_P(Published, HistoryRowsGemmaGpu,
                         ::testing::Values("gemma3", "gemma26", "gemma31"),
                         [](const auto& info) { return std::string(info.param); });

INSTANTIATE_TEST_SUITE_P(Published, HistoryRowsGemmaPlainGpu,
                         ::testing::Values("gemma3", "gemma26", "gemma31"),
                         [](const auto& info) { return std::string(info.param); });

}  // namespace
