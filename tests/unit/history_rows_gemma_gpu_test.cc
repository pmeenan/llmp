// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Drafterless history-copy speculation (`history_rows`) on the published v1
// Gemmas (label `models`; docs/experiments/m35-history-copy-drafts, section
// 10, criterion E2 of prereg-gemma-quality.json): the exact invariants that
// hold whatever the multi-row verify's arithmetic.
//
// A greedy owner whose prompt repeats a passage, so its own history proposes
// drafts, generates beside a sampled peer. A sampled request never proposes,
// so every wave's composition (which units verify how many rows) is the
// greedy owner's alone. Then:
// - content independence: the greedy owner's tokens and every logits row are
//   bit-identical when the peer's prompt content and seed change at the same
//   length;
// - reproducibility: the same pair run again gives bit-identical tokens and
//   rows for both owners;
// both with the rows kept (the host-choice path) and, for the tokens, with
// none kept (the device-verify path the chat route serves).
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
  std::uint64_t drafted = 0, accepted = 0;
};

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
  void SetUp() override {
    const std::filesystem::path installed = llmp::test_support::V1Store();
    const auto artifact = llmp::test_support::V1IdNamed(GetParam());
    if (!artifact) GTEST_FAIL() << "no published v1 " << GetParam() << " in " << installed;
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
    roles.spill = scratch / "spill";
    roles.state = scratch / "state";
    std::filesystem::create_directory(roles.spill);
    std::filesystem::create_directory(roles.state);
    ASSERT_EQ(chmod(roles.spill.c_str(), 0700), 0);
    ASSERT_EQ(chmod(roles.state.c_str(), 0700), 0);
    cfg::ModelEntry entry;
    entry.name = "gemma";
    entry.artifact = *artifact;
    entry.overrides["context"] = std::int64_t{4096};
    entry.overrides["max_slots"] = std::int64_t{2};
    entry.overrides["history_rows"] = std::int64_t{kHistoryRows};
    config.models.push_back(entry);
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
  void TearDown() override {
    if (server) {
      const auto retired = server->TearDown();
      EXPECT_TRUE(retired) << (retired ? "" : retired.error());
      if (!retired) {
        // Unproven retirement: keep what the server borrows until exit.
        std::ignore = server.release();
        return;
      }
    }
    if (!scratch.empty()) std::filesystem::remove_all(scratch);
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
      if (auto r = model->RunGenerationWave(work); !r) return r;
    }
    sessions.generation[1]->Cancel();
    for (std::uint32_t id = 0; id < 2; ++id) {
      if (auto r = sessions.generation[id]->Finish(); !r) return r;
      sessions.generation[id].reset();
      out.tokens[id] = output[id].tokens;
      out.rows[id] = output[id].logits;
    }
    out.drafted = output[0].drafted;
    out.accepted = output[0].accepted;
    if (out.tokens[0].size() != kGreedyTokens)
      return std::unexpected("the greedy owner did not generate its tokens");
    if (rows && out.rows[0].size() != kGreedyTokens)
      return std::unexpected("the greedy owner's rows were not kept");
    return {};
  }

  std::vector<std::int32_t> passage;
  std::filesystem::path scratch;
  cfg::NodeConfig config;
  cfg::RuntimeRoles roles;
  rt::ServingOptions options;
  std::unique_ptr<rt::Server> server;
  rt::Llm* model = nullptr;
};

TEST_P(HistoryRowsGemmaGpu, AGreedyOwnersOutputIsIndependentOfItsPeerAndReproducible) {
  for (const bool rows : {true, false}) {
    SCOPED_TRACE(rows ? "rows kept" : "tokens only");
    Owners a, b, again;
    for (auto [owners, at, seed] :
         {std::tuple{&a, 400U, 11U}, std::tuple{&b, 700U, 12U}, std::tuple{&again, 400U, 11U}}) {
      const auto ran = Run(Peer(at), seed, rows, *owners);
      ASSERT_TRUE(ran) << ran.error();
    }
    // The history copies speculated, and some drafts were kept.
    EXPECT_GT(a.drafted, 0U);
    EXPECT_GT(a.accepted, 0U);
    // The peer differed in content.
    EXPECT_NE(a.tokens[1], b.tokens[1]);
    // Content independence at a fixed composition.
    EXPECT_EQ(a.tokens[0], b.tokens[0]);
    EXPECT_TRUE(SameRows(a.rows[0], b.rows[0]));
    // Bit-reproducible at a fixed composition, for both owners.
    EXPECT_EQ(a.tokens[0], again.tokens[0]);
    EXPECT_EQ(a.tokens[1], again.tokens[1]);
    EXPECT_TRUE(SameRows(a.rows[0], again.rows[0]));
    EXPECT_TRUE(SameRows(a.rows[1], again.rows[1]));
    if (rows)
      for (const auto& row : a.rows[0])
        EXPECT_TRUE(std::ranges::all_of(row, [](float v) { return std::isfinite(v); }));
    RecordProperty(rows ? "drafted_rows" : "drafted_tokens", static_cast<int>(a.drafted));
    RecordProperty(rows ? "accepted_rows" : "accepted_tokens", static_cast<int>(a.accepted));
  }
}

INSTANTIATE_TEST_SUITE_P(Published, HistoryRowsGemmaGpu,
                         ::testing::Values("gemma3", "gemma26", "gemma31"),
                         [](const auto& info) { return std::string(info.param); });

}  // namespace
