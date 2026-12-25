// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Dense decoder models (Llama 3.2 1B Instruct Q8_0 and Q4_K_M, Qwen2.5 0.5B
// Instruct FP16 GGUF and EXL3 4.0 bpw) served through the runtime's server
// over the shared component engine (runtime/serving.h) under the default
// serving recipe (spec/mapping.h kDefaultServingRecipe):
// - admission and default settings (prefill_chunk = 4,096);
// - multi-row prompt scoring through BeginScoringPrompt and RunPromptWave,
//   verifying published row indices advance per row;
// - prompt prefill and greedy generation (two-owner joined decode waves for
//   Llama 3.2 1B, one/two/four-owner waves for Qwen2 FP16 and both EXL3 rates);
// - idle state spill, zero-step restore, bit-identical state image before
//   spill and after restore, and continuation without recomputing history.

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "engine/live_state.h"
#include "engine/paged_node.h"
#include "grammar/compiler.h"
#include "grammar/tokenizer_adapter.h"
#include "model/state_contract.h"
#include "plain_token_serving_checks.h"
#include "runtime/grammar_constraint.h"
#include "runtime/serving.h"
#include "support/golden.h"
#include "v1_frozen.h"

namespace {
namespace fs = std::filesystem;
namespace cfg = llmp::config;
namespace en = llmp::engine;
namespace rt = llmp::runtime;

constexpr std::uint64_t kSpillCacheBytes = 4ULL << 30U;
// At most this budget, and within the node's measured one (D-102).
constexpr std::uint64_t kExecutionCap = 32ULL << 30U;

struct Profile {
  const char* name;
  const char* v1_name;
  std::uint32_t vocab;
  std::uint32_t slots;
  bool joined_decode;
  // The rows device choices read below a wider head: its tokenizer's (RE-050).
  std::uint32_t choices = 0;
};

constexpr std::array<Profile, 13> kProfiles{{
    {"Llama32_1B_Q8_0", "llama32-1b-q8_0", 128256, 2, true, 0},
    {"Llama32_1B_Q4_K_M", "llama32-1b-q4_k_m", 128256, 2, true, 0},
    {"Qwen2_FP16_C1", "qwen2-fp16", 151936, 1, false, 0},
    {"Qwen2_FP16_C2", "qwen2-fp16", 151936, 2, true, 0},
    {"Qwen2_FP16_C4", "qwen2-fp16", 151936, 4, true, 0},
    {"Qwen2_EXL3_4_0_C1", "qwen2-exl3-4.0", 151936, 1, false, 151665},
    {"Qwen2_EXL3_4_0_C2", "qwen2-exl3-4.0", 151936, 2, true, 151665},
    {"Qwen2_EXL3_4_0_C4", "qwen2-exl3-4.0", 151936, 4, true, 151665},
    {"Qwen2_EXL3_4_5_C1", "qwen2-exl3-4.5", 151936, 1, false, 151665},
    {"Qwen2_EXL3_4_5_C2", "qwen2-exl3-4.5", 151936, 2, true, 151665},
    {"Qwen2_EXL3_4_5_C4", "qwen2-exl3-4.5", 151936, 4, true, 151665},
    // F9a: LongRoPE with a fused QKV and gate-up (Phi-3.5), and a parallel centred-LayerNorm block
    // with NoPE global layers (Command-R 7B); one slot, so no joined decode (no spread is
    // recorded).
    {"Phi35_Q8_0", "phi35-q8_0", 32064, 1, false, 0},
    {"CommandR7B_Q8_0", "commandr7b-q8_0", 256000, 1, false, 0},
}};

// D3a: the generic dense mapping does not promise owner_row_invariant, so
// the two Llama formats hold their joined arm within twice llama.cpp v0.9.0's
// own spread on the same axis: the same two prompts run alone and then in
// one ubatch, then three greedy steps (docs/experiments/m6-dense-joined-spread,
// prereg.json; the rule of prereg-d3a-regate.json with the reference re-taken
// on the axis Track 2T's joined prompt step crosses). Other profiles keep
// token equality. Both rules retain the same spread and near-tie factors.
struct JoinedSpread {
  std::string_view profile;
  std::string_view model;
};
constexpr std::array<JoinedSpread, 2> kJoinedSpreads{{
    {"Llama32_1B_Q4_K_M", "llama1b"},
    {"Llama32_1B_Q8_0", "llama1b-q8"},
}};
constexpr double kSpreadFactor = 2.0;
constexpr double kNearTie = 0.5;

std::vector<std::int32_t> Tokens(std::uint32_t owner, std::size_t rows) {
  constexpr std::array<std::int32_t, 6> seed{2, 818, 5279, 529, 7001, 563};
  std::vector<std::int32_t> out(rows);
  for (std::size_t i = 0; i < rows; ++i) out[i] = seed[(i + owner + i / 7) % seed.size()];
  return out;
}

std::vector<double> LogSoftmax(std::span<const float> row) {
  const double top = *std::ranges::max_element(row);
  double total = 0.0;
  for (const float x : row) total += std::exp(static_cast<double>(x) - top);
  const double shift = top + std::log(total);
  std::vector<double> out(row.size());
  for (std::size_t j = 0; j < row.size(); ++j) out[j] = static_cast<double>(row[j]) - shift;
  return out;
}

// The joined generation against the solo one under the rule above.
// `ran` holds the prompts both arms ran (DenseDecoderServingGpu::ServedPrompts).
void ExpectJoinedWithinReferenceSpread(const rt::Generation& joined, const rt::Generation& solo,
                                       std::uint32_t owner, const JoinedSpread& spread,
                                       std::span<const std::vector<std::int32_t>> ran) {
  namespace json = llmp::base::json;
  auto golden =
      llmp::test_support::golden::LoadJson("m6-dense-joined-spread", "llama1b_joined.json");
  ASSERT_TRUE(golden) << golden.error();
  // The reference's axis is this test's: the prompts it ran and its steps.
  const auto prompts = golden->root().find("prompts");
  ASSERT_TRUE(prompts.has_value());
  ASSERT_EQ(prompts->size(), ran.size());
  for (std::size_t o = 0; o < ran.size(); ++o) {
    const json::Value prompt = prompts->at(o);
    ASSERT_EQ(prompt.size(), ran[o].size()) << "prompt " << o;
    for (std::size_t i = 0; i < ran[o].size(); ++i)
      ASSERT_EQ(prompt.at(i).int64(), ran[o][i]) << "prompt " << o << " ID " << i;
  }
  const auto settings = golden->root().find("settings");
  ASSERT_TRUE(settings.has_value());
  const auto steps = settings->find("steps");
  ASSERT_TRUE(steps.has_value());
  ASSERT_EQ(steps->int64(), static_cast<std::int64_t>(solo.tokens.size()) - 1);
  const auto models = golden->root().find("models");
  ASSERT_TRUE(models.has_value());
  const auto model = models->find(spread.model);
  ASSERT_TRUE(model.has_value());
  const auto sequences = model->find("sequences");
  ASSERT_TRUE(sequences.has_value());
  ASSERT_EQ(sequences->size(), 2U);
  // Pooled over both sequences' compared rows.
  double ref_kl = 0.0;
  double ref_max = 0.0;
  std::size_t ref_rows = 0;
  for (std::size_t s = 0; s < sequences->size(); ++s) {
    const auto rows = sequences->at(s).find("rows");
    ASSERT_TRUE(rows.has_value());
    for (std::size_t i = 0; i < rows->size(); ++i) {
      const json::Value row = rows->at(i);
      const auto kl = row.find("kl");
      const auto max_abs = row.find("max_abs");
      ASSERT_TRUE(kl.has_value() && max_abs.has_value());
      ref_kl += kl->float64().value_or(NAN);
      ref_max = std::max(ref_max, max_abs->float64().value_or(NAN));
      ++ref_rows;
    }
  }
  ASSERT_GT(ref_rows, 0U);
  ref_kl /= static_cast<double>(ref_rows);
  ASSERT_TRUE(std::isfinite(ref_kl) && std::isfinite(ref_max));
  ASSERT_EQ(joined.tokens.size(), solo.tokens.size());
  ASSERT_EQ(joined.logits.size(), joined.tokens.size());
  ASSERT_EQ(solo.logits.size(), solo.tokens.size());
  double kl = 0.0;
  double worst = 0.0;
  std::size_t rows = 0;
  for (std::size_t i = 0; i < joined.tokens.size(); ++i) {
    // Row i chose token i from the same history while tokens 0..i-1 agree.
    const auto& a = solo.logits[i];
    const auto& b = joined.logits[i];
    ASSERT_EQ(a.size(), b.size());
    const auto p = LogSoftmax(a);
    const auto q = LogSoftmax(b);
    double row_kl = 0.0;
    for (std::size_t v = 0; v < a.size(); ++v) {
      row_kl += std::exp(p[v]) * (p[v] - q[v]);
      worst = std::max(worst, std::fabs(static_cast<double>(a[v]) - b[v]));
    }
    kl += row_kl;
    ++rows;
    if (joined.tokens[i] != solo.tokens[i]) {
      const auto s = static_cast<std::size_t>(solo.tokens[i]);
      const auto j = static_cast<std::size_t>(joined.tokens[i]);
      std::printf("owner %u row %zu: solo %d joined %d, gaps %.4f (solo row) and %.4f (joined)\n",
                  owner, i, solo.tokens[i], joined.tokens[i], a[s] - a[j], b[j] - b[s]);
      EXPECT_LE(a[s] - a[j], kNearTie) << "owner " << owner << " row " << i;
      EXPECT_LE(b[j] - b[s], kNearTie) << "owner " << owner << " row " << i;
      break;
    }
  }
  kl /= static_cast<double>(rows);
  std::printf(
      "owner %u: %zu rows, mean KL(solo || joined) %.6g (bound %.6g), max |logit "
      "difference| %.4f (bound %.4f); reference mean row KL %.6g, largest %.4f\n",
      owner, rows, kl, kSpreadFactor * ref_kl, worst, kSpreadFactor * ref_max, ref_kl, ref_max);
  EXPECT_LE(kl, kSpreadFactor * ref_kl) << "owner " << owner;
  EXPECT_LE(worst, kSpreadFactor * ref_max) << "owner " << owner;
}

bool Finite(std::span<const float> row, std::size_t width) {
  return row.size() == width && std::ranges::all_of(row, [](float v) { return std::isfinite(v); });
}

class DenseDecoderServingGpu : public ::testing::TestWithParam<std::size_t> {
 protected:
  struct State {
    std::vector<std::array<std::uint64_t, 3>> ranges;
    llmp::base::Sha256Digest digest{};
    std::uint64_t bytes = 0;
    std::uint32_t positions = 0;
    bool operator==(const State&) const = default;
  };
  struct Result {
    std::array<std::vector<float>, 4> heads, continued;
    std::array<rt::Generation, 4> generated;
    std::array<std::vector<std::int32_t>, 4> histories, continued_histories;
    std::array<State, 4> state, restored, resumed;
  };
  struct CloseFile {
    void operator()(std::FILE* file) const {
      if (file != nullptr) (void)std::fclose(file);
    }
  };
  struct Lifetime {
    cfg::NodeConfig config;
    cfg::RuntimeRoles roles;
    rt::ServingOptions options;
    std::unique_ptr<std::FILE, CloseFile> log;
    fs::path scratch, native_store;
    std::string native_id;
    std::unique_ptr<rt::Server> server;
    Result result;
    std::array<rt::Generation, 4> solo;
    std::array<std::vector<float>, 4> solo_heads;
    rt::GenerateOptions generate;
    std::array<std::vector<std::int32_t>, 4> prompts;
    std::array<std::unique_ptr<rt::Llm::PromptSession>, 4> sessions;
    std::array<std::unique_ptr<rt::Llm::GenerationSession>, 4> generations;
    std::array<std::vector<std::int32_t>, 4> continuation;
  };
  std::unique_ptr<Lifetime> life = std::make_unique<Lifetime>();
  rt::Llm* model = nullptr;
  bool uncertain = false;
  const Profile& profile() const { return kProfiles.at(GetParam()); }
  virtual std::int64_t Context() const { return 4096; }
  rt::Llm::Branch& Branch(std::uint32_t id) { return **model->branch(id); }
  rt::Llm& Engine() { return dynamic_cast<rt::Llm&>(*model); }

  void SetUp() override {
    const auto id = llmp::test_support::V1IdNamed(profile().v1_name);
    if (!id) {
      GTEST_FAIL() << "no published v1 " << profile().v1_name << " in "
                   << llmp::test_support::V1Store();
    }
    LLMP_SKIP_UNLESS_PUBLISHED(profile().v1_name);
    life->native_id = *id;
    ASSERT_EQ(life->native_id.size(), 64U);
    life->native_store = llmp::test_support::V1Store();
    std::error_code error;
    // Absent from the store fails, never skips: the host that runs the group
    // holds its artifacts (tests/unit/model_groups.json).
    ASSERT_TRUE(fs::is_directory(life->native_store / life->native_id, error))
        << "no published v1 " << profile().v1_name << " " << life->native_id << " in "
        << life->native_store;
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    fs::create_directories(root, error);
    ASSERT_FALSE(error);
    std::string name = (root / "dense-decoder-v1-XXXXXX").string();
    ASSERT_NE(mkdtemp(name.data()), nullptr);
    life->scratch = name;
    life->roles.spill = life->scratch / "spill";
    life->roles.state = life->scratch / "state";
    for (const auto& path : {life->roles.spill, life->roles.state}) {
      fs::remove_all(path);
      ASSERT_TRUE(fs::create_directory(path));
      ASSERT_EQ(chmod(path.c_str(), 0700), 0);
    }
    cfg::ModelEntry entry;
    entry.name = "dense";
    entry.overrides["context"] = Context();
    entry.overrides["max_slots"] = static_cast<std::int64_t>(profile().slots);
    // These controls count exactly one token a wave; history-copy speculation
    // (the dense recipe's default, docs/experiments/m35-history-copy-drafts) is
    // measured by its own experiment.
    entry.overrides["history_rows"] = std::int64_t{0};
    life->config.models.push_back(std::move(entry));
    life->options.diagnostic_budget_cap_bytes = kExecutionCap;
    // Both arms run these prompts: SoloControls alone, Prompts joined.
    for (std::uint32_t owner = 0; owner < profile().slots; ++owner)
      life->prompts[owner] = Tokens(owner, 7 + owner);
    life->generate.max_tokens = 4;
    life->generate.stop = false;
    life->generate.keep_logits = true;
    life->log.reset(std::tmpfile());
    ASSERT_NE(life->log, nullptr);
  }

  rt::Status FinishSessions() {
    for (auto& session : life->sessions) {
      if (!session) continue;
      if (!session->done()) session->Cancel();
      if (auto finished = session->Finish(); !finished) {
        uncertain = true;
        return finished;
      }
      session.reset();
    }
    for (auto& session : life->generations) {
      if (!session) continue;
      if (!session->done()) session->Cancel();
      if (auto finished = session->Finish(); !finished) {
        uncertain = true;
        return finished;
      }
      session.reset();
    }
    return {};
  }

  void TearDown() override {
    if (!uncertain) {
      const auto finished = FinishSessions();
      EXPECT_TRUE(finished) << (finished ? "" : finished.error());
    }
    if (!uncertain && life->server) {
      const auto retired = life->server->TearDown();
      EXPECT_TRUE(retired) << (retired ? "" : retired.error());
      uncertain = !retired;
    }
    if (uncertain) {
      std::ignore = life.release();
      return;
    }
    const fs::path scratch = life->scratch;
    life.reset();
    if (!scratch.empty()) fs::remove_all(scratch);
  }

  rt::Status Select() {
    std::array<rt::Llm::Branch*, 4> branches{};
    for (std::uint32_t owner = 0; owner < profile().slots; ++owner) {
      auto branch = model->branch(owner);
      if (!branch) return std::unexpected(branch.error());
      branches[owner] = *branch;
    }
    return life->server->SelectRequestBranches(*model, std::span(branches).first(profile().slots));
  }

  rt::Status Start(std::uint32_t chunk = 4096) {
    if (chunk != 4096) life->config.models.front().overrides["prefill_chunk"] = std::int64_t{chunk};
    life->roles.installed = life->native_store;
    life->config.models.front().artifact = life->native_id;
    life->server =
        std::make_unique<rt::Server>(life->config, life->roles, life->options, life->log.get());
    if (auto started = life->server->Start(true); !started) return started;
    model = dynamic_cast<rt::Llm*>(life->server->Find("dense"));
    if (model == nullptr || dynamic_cast<rt::Llm*>(model) == nullptr)
      return std::unexpected("published artifact did not use the common Llm");
    if (model->logit_width() != profile().vocab ||
        model->choice_vocabulary() != profile().choices ||
        model->settings().prefill_chunk.value != chunk ||
        model->settings().context.value != static_cast<std::uint64_t>(Context()) ||
        model->settings().max_slots.value != profile().slots)
      return std::unexpected("published artifact did not receive kDefaultServingRecipe settings");
    rt::SwapParts activation;
    if (auto active = life->server->Activate(*model, activation); !active) return active;
    const auto state_bound = model->StateBytesThrough(4096);
    if (!state_bound || *state_bound == 0 || *state_bound > kSpillCacheBytes / profile().slots)
      return std::unexpected("slots exceed the prepaid spill-cache envelope");
    return Select();
  }

  std::uint64_t ExecutedSteps() {
    const auto& stats = Engine().runner().graph_stats();
    return stats.eager + stats.captured + stats.replayed;
  }

  rt::Status CheckMultiRowScoring() {
    if (auto cleared = Branch(0).Clear(); !cleared) return cleared;
    const auto prompt = Tokens(0, 12);
    std::vector<std::uint32_t> published_positions;
    std::vector<std::int32_t> scored_ids;
    std::vector<llmp::execution::TokenScores> host_scores;
    auto begun = Branch(0).BeginScoringPrompt(
        prompt,
        [&](std::int32_t id, std::span<const float> row) {
          if (!Finite(row, profile().vocab)) return false;
          // The route's host scores read the tokenizer's choices below a
          // wider head (completion_tokens.cc, RE-050), as the device does.
          auto scored = llmp::execution::ScoreToken(
              llmp::execution::VocabularyRow(
                  row, profile().choices != 0 ? profile().choices : profile().vocab),
              id, kDeviceTop);
          if (!scored) return false;
          host_scores.push_back(std::move(*scored));
          published_positions.push_back(life->sessions[0]->run().published);
          scored_ids.push_back(id);
          return true;
        },
        false);
    if (!begun) return std::unexpected(begun.error());
    life->sessions[0] = std::move(*begun);
    while (!life->sessions[0]->done()) {
      if (auto advanced = life->sessions[0]->Advance(); !advanced) {
        uncertain = true;
        return advanced;
      }
    }
    if (published_positions.size() != prompt.size() - 1)
      return std::unexpected("multi-row scoring did not publish every target row");
    for (std::size_t i = 0; i < published_positions.size(); ++i) {
      if (published_positions[i] != i + 1 || scored_ids[i] != prompt[i + 1])
        return std::unexpected("multi-row scoring published wrong row index or token id");
    }
    if (!Finite(life->sessions[0]->last(), profile().vocab))
      return std::unexpected("multi-row scoring frontier logits are not finite");
    if (auto finished = FinishSessions(); !finished) return finished;
    // Every canary's head is device-sampled (none is padded beyond its choices).
    if (!Engine().samples_on_device()) return std::unexpected("the device sampler is off");
    // T6a-3: the same rows scored on the device (prereg-scores.json's
    // prompt bound: 3e-5 of the host's double ScoreToken, top IDs in order
    // but where adjacent host scores are within it).
    if (auto cleared = Branch(0).Clear(); !cleared) return cleared;
    std::vector<llmp::execution::TokenScores> device_scores;
    std::vector<std::int32_t> device_ids;
    auto device = Branch(0).BeginScoringPrompt(
        prompt, [](std::int32_t, std::span<const float>) { return false; }, false);
    if (!device) return std::unexpected(device.error());
    life->sessions[0] = std::move(*device);
    life->sessions[0]->ScoreOnDevice(
        [&](std::int32_t id, const llmp::execution::TokenScores& scores) {
          device_ids.push_back(id);
          device_scores.push_back(scores);
          return true;
        },
        kDeviceTop, false);
    while (!life->sessions[0]->done()) {
      if (auto advanced = life->sessions[0]->Advance(); !advanced) {
        uncertain = true;
        return advanced;
      }
    }
    if (auto finished = FinishSessions(); !finished) return finished;
    if (device_ids != scored_ids || device_scores.size() != host_scores.size())
      return std::unexpected("device scoring published other rows than the host's");
    constexpr double kBound = 3e-5;
    for (std::size_t i = 0; i < host_scores.size(); ++i) {
      const auto& h = host_scores[i];
      const auto& d = device_scores[i];
      if (std::abs(h.logprob - d.logprob) > kBound || h.top.size() != d.top.size())
        return std::unexpected(
            std::format("device score row {}: {} against the host's {}", i, d.logprob, h.logprob));
      for (std::size_t j = 0; j < h.top.size(); ++j) {
        const bool near_tie =
            (j > 0 && std::abs(h.top[j].logprob - h.top[j - 1].logprob) <= kBound) ||
            (j + 1 < h.top.size() && std::abs(h.top[j].logprob - h.top[j + 1].logprob) <= kBound);
        const auto same =
            std::ranges::find_if(h.top, [&](const auto& entry) { return entry.id == d.top[j].id; });
        if ((h.top[j].id != d.top[j].id && !near_tie) ||
            (same != h.top.end() && std::abs(same->logprob - d.top[j].logprob) > kBound))
          return std::unexpected(std::format("device top {} of row {}: {} ({}) against {} ({})", j,
                                             i, d.top[j].id, d.top[j].logprob, h.top[j].id,
                                             h.top[j].logprob));
      }
    }
    return {};
  }
  static constexpr std::uint32_t kDeviceTop = 5;

  rt::Status Prompts(Result& out) {
    const std::uint32_t slots = profile().slots;
    for (std::uint32_t owner = 0; owner < slots; ++owner) {
      if (auto cleared = Branch(owner).Clear(); !cleared) return cleared;
      auto begun = Branch(owner).BeginPrompt(life->prompts[owner]);
      if (!begun) return std::unexpected(begun.error());
      life->sessions[owner] = std::move(*begun);
      if (auto advanced = life->sessions[owner]->Advance(); !advanced) {
        uncertain = true;
        return advanced;
      }
    }
    while (std::ranges::any_of(std::span(life->sessions).first(slots),
                               [](const auto& s) { return !s->done(); })) {
      std::array<rt::Llm::PromptSession*, 4> active{};
      std::size_t count = 0;
      for (std::uint32_t owner = slots; owner > 0; --owner) {
        auto* session = life->sessions[owner - 1].get();
        if (!session->done() && (count == 0 || active[0]->CanJoin(*session)))
          active[count++] = session;
      }
      const std::array<rt::PrefillGoOn, 4> callbacks{};
      if (auto run = model->RunPromptWave(std::span(active).first(count),
                                          std::span(callbacks).first(count));
          !run) {
        uncertain = true;
        return run;
      }
      for (const auto* session : std::span(active).first(count))
        if (!session->last_unit_result()) {
          uncertain = true;
          return session->last_unit_result();
        }
    }
    for (std::uint32_t owner = 0; owner < slots; ++owner) {
      out.heads[owner] = life->sessions[owner]->last();
      if (Branch(owner).history() != life->prompts[owner])
        return std::unexpected("prefill history differs");
    }
    return FinishSessions();
  }

  rt::Status SoloControls() {
    for (std::uint32_t owner = 0; owner < profile().slots; ++owner) {
      if (auto cleared = Branch(owner).Clear(); !cleared) return cleared;
      auto begun = Branch(owner).BeginPrompt(life->prompts[owner]);
      if (!begun) return std::unexpected(begun.error());
      life->sessions[owner] = std::move(*begun);
      while (!life->sessions[owner]->done()) {
        if (auto run = life->sessions[owner]->Advance(); !run) {
          uncertain = true;
          return run;
        }
      }
      life->solo_heads[owner] = life->sessions[owner]->last();
      if (auto finished = FinishSessions(); !finished) return finished;
      auto generated =
          Branch(owner).Generate(life->solo_heads[owner], life->generate, life->solo[owner]);
      if (!generated) {
        uncertain = true;
        return generated;
      }
    }
    return {};
  }

  rt::Status GenerateWaves(Result& out) {
    const std::uint32_t slots = profile().slots;
    if (profile().joined_decode &&
        (!model->supports_generation_waves() || model->generation_wave_capacity() != slots))
      return std::unexpected("expected joined generation wave capacity");
    const auto before = Engine().counts();
    const auto executed = ExecutedSteps();
    for (std::uint32_t owner = 0; owner < slots; ++owner) {
      auto begun =
          Branch(owner).BeginGeneration(out.heads[owner], life->generate, out.generated[owner]);
      if (!begun) return std::unexpected(begun.error());
      life->generations[owner] = std::move(*begun);
    }
    uncertain = true;
    for (std::uint32_t wave = 0; wave < 3; ++wave) {
      std::array<rt::Llm::GenerationSession*, 4> active{};
      for (std::uint32_t i = 0; i < slots; ++i) {
        if (life->generations[i]->done())
          return std::unexpected("generation ended before three steps");
        active[i] = life->generations[slots - 1 - i].get();
      }
      if (auto run = model->RunGenerationWave(std::span(active).first(slots)); !run) return run;
      for (std::uint32_t owner = 0; owner < slots; ++owner)
        if (out.generated[owner].tokens.size() != wave + 2 ||
            out.generated[owner].steps != wave + 1)
          return std::unexpected("generation wave did not complete exact unit");
    }
    for (std::uint32_t owner = 0; owner < slots; ++owner)
      if (!life->generations[owner]->done())
        return std::unexpected("generation exceeded four tokens");
    const auto after = Engine().counts();
    if (profile().joined_decode &&
        (after.joined_waves != before.joined_waves + 3 ||
         after.joined_units != before.joined_units + 3 * slots || ExecutedSteps() != executed + 3))
      return std::unexpected("requests were not three actual joined decode steps");
    if (auto finished = FinishSessions(); !finished) return finished;
    uncertain = false;
    return {};
  }

  rt::Status Continue(std::uint32_t owner, Result& out) {
    auto& prompt = life->continuation[owner];
    prompt = out.histories[owner];
    prompt.push_back(out.generated[owner].tokens.back());
    auto begun = Branch(owner).BeginPrompt(prompt);
    if (!begun) return std::unexpected(begun.error());
    auto& session = life->sessions[owner];
    session = std::move(*begun);
    while (!session->done()) {
      if (auto run = session->Advance(); !run) {
        uncertain = true;
        return run;
      }
    }
    if (session->reused() != out.histories[owner].size())
      return std::unexpected("continuation recomputed history");
    out.continued[owner] = session->last();
    return FinishSessions();
  }

  std::expected<State, std::string> StateImage(std::uint32_t owner) {
    auto& slots = Engine().runner().slots();
    auto& node = life->server->node();
    State state;
    state.positions = slots.positions(owner);
    for (std::size_t stage = 0; stage < slots.stages(); ++stage) {
      for (const auto& range : slots.live(owner, stage).used_ranges()) {
        if (state.ranges.size() == 1024 || range.bytes > kSpillCacheBytes - state.bytes)
          return std::unexpected("initialized state exceeds the fixed observation domain");
        state.ranges.push_back({stage, range.offset, range.bytes});
        state.bytes += range.bytes;
      }
    }
    if (state.bytes == 0) return std::unexpected("no initialized state");
    constexpr std::uint64_t kPart = 1ULL << 20U;
    std::vector<llmp::catalog::ExtentId> staging;
    auto buffer = node.Pinned(kPart, 0, staging);
    if (!buffer) return std::unexpected(buffer.error());
    llmp::base::Sha256 hash;
    for (const auto& range : state.ranges) {
      for (std::uint64_t at = 0; at < range[2]; at += kPart) {
        const en::LiveState::Range part{
            .region = range[0], .offset = range[1] + at, .bytes = std::min(kPart, range[2] - at)};
        en::LiveState::CopyRetirement retired = en::LiveState::CopyRetirement::kUnproven;
        const auto copied = slots.CopyState(owner, *buffer, std::span(&part, 1), true, &retired);
        if (retired == en::LiveState::CopyRetirement::kUnproven) {
          node.KeepPinned(*buffer);
          uncertain = true;
          return std::unexpected(copied ? "state copy retirement is unproven" : copied.error());
        }
        if (!copied) {
          (void)node.FreePinned(*buffer);
          return std::unexpected(copied.error());
        }
        hash.Update(std::span(static_cast<const std::byte*>(*buffer), part.bytes));
      }
    }
    if (auto freed = node.FreePinned(*buffer); !freed) return std::unexpected(freed.error());
    state.digest = hash.Finish();
    return state;
  }

  rt::Status Restore(std::uint32_t owner, const std::vector<std::int32_t>& history) {
    const auto before = model->graphs();
    auto begun = Branch(owner).BeginPrompt(history, 0, false, true);
    if (!begun) return std::unexpected(begun.error());
    auto& session = life->sessions[owner];
    session = std::move(*begun);
    while (!session->done()) {
      if (auto run = session->Advance(); !run) {
        uncertain = true;
        return run;
      }
    }
    if (session->reused() != history.size())
      return std::unexpected("restore recomputed prompt tokens");
    if (auto finished = FinishSessions(); !finished) return finished;
    const auto after = model->graphs();
    if (after.eager != before.eager || after.captured != before.captured ||
        after.replayed != before.replayed)
      return std::unexpected("restore executed a model step");
    if (Branch(owner).spilled() || Branch(owner).history() != history)
      return std::unexpected("restore changed history or left spilled state");
    return {};
  }
};

class DenseLookaheadGpu : public DenseDecoderServingGpu {};
TEST_P(DenseLookaheadGpu, MultiChunkPrefillLowersDuringDriverSubmission) {
  const auto started = Start(128);
  ASSERT_TRUE(started) << started.error();
  auto& node = life->server->node();
  const auto before = node.submission_lookaheads();
  const auto built = Engine().runner().lookahead_stats().built;
  const auto prompt = Tokens(0, 301);
  auto begun = Branch(0).BeginPrompt(prompt);
  ASSERT_TRUE(begun) << begun.error();
  auto& session = life->sessions[0];
  session = std::move(*begun);
  while (!session->done()) {
    const auto run = session->Advance();
    ASSERT_TRUE(run) << run.error();
  }
  EXPECT_EQ(Engine().runner().slots().positions(0), prompt.size());
  EXPECT_TRUE(Finite(session->last(), profile().vocab));
  EXPECT_GT(node.submission_lookaheads(), before);
  EXPECT_GT(Engine().runner().lookahead_stats().built, built);
  EXPECT_TRUE(FinishSessions());
}
INSTANTIATE_TEST_SUITE_P(Formats, DenseLookaheadGpu, ::testing::Values(5U),
                         [](const auto& info) { return kProfiles[info.param].name; });

class DensePromptPublicationGpu : public DenseDecoderServingGpu {};
TEST_P(DensePromptPublicationGpu, PromptDeviceTokenPreservesStateAndContinuation) {
  const auto started = Start();
  ASSERT_TRUE(started) << (started ? "" : started.error());
  const auto checked = llmp::test::CheckPromptPublication(
      *life->server, *model, profile().vocab, [&](std::uint32_t slot) { return StateImage(slot); },
      [&] { return model->counts().greedy_tokens; });
  ASSERT_TRUE(checked) << (checked ? "" : checked.error());
}
INSTANTIATE_TEST_SUITE_P(Formats, DensePromptPublicationGpu, ::testing::Values(0U, 1U, 2U, 5U, 8U),
                         [](const auto& info) { return kProfiles[info.param].name; });

TEST_P(DenseDecoderServingGpu, ServesPromptsScoringWavesSpillAndRestoreOnSharedEngine) {
  const auto started = Start();
  ASSERT_TRUE(started) << (started ? "" : started.error());
  const auto scored = CheckMultiRowScoring();
  ASSERT_TRUE(scored) << (scored ? "" : scored.error());
  const auto controlled = SoloControls();
  ASSERT_TRUE(controlled) << (controlled ? "" : controlled.error());
  auto& out = life->result;
  const std::uint32_t slots = profile().slots;
  const auto spread =
      std::ranges::find(kJoinedSpreads, std::string_view(profile().name), &JoinedSpread::profile);
  const auto counted = Engine().counts();
  const auto executed = ExecutedSteps();
  const auto prompted = Prompts(out);
  ASSERT_TRUE(prompted) << (prompted ? "" : prompted.error());
  if (spread != kJoinedSpreads.end()) {
    // The reference joins both prompts in one step: so must the arm held to it.
    std::uint64_t rows = 0;
    for (const auto& prompt : std::span(life->prompts).first(slots)) rows += prompt.size();
    const auto after = Engine().counts();
    EXPECT_EQ(ExecutedSteps(), executed + 1) << "the prompts did not run as one step";
    EXPECT_EQ(after.joined_prefill_steps, counted.joined_prefill_steps + 1);
    EXPECT_EQ(after.joined_prefill_rows, counted.joined_prefill_rows + rows);
  }
  const auto generated = GenerateWaves(out);
  ASSERT_TRUE(generated) << (generated ? "" : generated.error());
  std::uint64_t spill_bytes = 0;
  for (std::uint32_t owner = 0; owner < slots; ++owner) {
    if (spread != kJoinedSpreads.end()) {
      ExpectJoinedWithinReferenceSpread(out.generated[owner], life->solo[owner], owner, *spread,
                                        std::span(life->prompts).first(slots));
    } else {
      EXPECT_EQ(out.generated[owner].tokens, life->solo[owner].tokens) << "owner " << owner;
    }
    ASSERT_EQ(out.generated[owner].tokens.size(), 4U);
    ASSERT_EQ(out.generated[owner].logits.size(), 4U);
    ASSERT_EQ(out.generated[owner].steps, 3U);
    out.histories[owner] = Branch(owner).history();
    auto state = StateImage(owner);
    ASSERT_TRUE(state) << (state ? "" : state.error());
    out.state[owner] = std::move(*state);
    const auto bytes = model->StateBytes(Branch(owner));
    ASSERT_LE(bytes, kSpillCacheBytes - spill_bytes);
    ASSERT_GE(bytes, out.state[owner].bytes);
    spill_bytes += bytes;
  }
  ASSERT_TRUE(life->server->EndRequestBranches(*model));
  for (std::uint32_t owner = 0; owner < slots; ++owner) {
    const auto spilled = model->SpillIdle(Branch(owner));
    ASSERT_TRUE(spilled) << (spilled ? "" : spilled.error());
    ASSERT_TRUE(Branch(owner).spilled());
  }
  ASSERT_TRUE(Select());
  for (std::uint32_t owner = 0; owner < slots; ++owner) {
    const auto restored = Restore(owner, out.histories[owner]);
    ASSERT_TRUE(restored) << (restored ? "" : restored.error());
    auto state = StateImage(owner);
    ASSERT_TRUE(state) << (state ? "" : state.error());
    out.restored[owner] = std::move(*state);
    ASSERT_EQ(out.restored[owner], out.state[owner]);
    const auto continued = Continue(owner, out);
    ASSERT_TRUE(continued) << (continued ? "" : continued.error());
    out.continued_histories[owner] = Branch(owner).history();
    auto expected = out.histories[owner];
    expected.push_back(out.generated[owner].tokens.back());
    ASSERT_EQ(out.continued_histories[owner], expected);
    state = StateImage(owner);
    ASSERT_TRUE(state) << (state ? "" : state.error());
    out.resumed[owner] = std::move(*state);
  }
  EXPECT_EQ(Engine().runner().coverage().violations, 0U);
  ASSERT_TRUE(life->server->EndRequestBranches(*model));
  for (std::uint32_t owner = 0; owner < slots; ++owner) {
    ASSERT_TRUE(Finite(out.heads[owner], profile().vocab));
    ASSERT_TRUE(Finite(out.continued[owner], profile().vocab));
    for (const auto& row : out.generated[owner].logits) ASSERT_TRUE(Finite(row, profile().vocab));
  }
}

// J1c: plans across slots (engine/plan_share.h). Every owner runs the same
// prompt and greedy generation alone, owner 0 again last (its program bound
// back, its own recordings replayed), then the owners in joined pairs, first
// with one program bound to each assignment, then with every assignment
// lowered afresh: the heads, tokens and logits are bit-identical, and so
// are the lone owners' to one another (a fixed composition). Last, each
// owner holds a prompt of its own and their lone decode steps take turns,
// so the one decode program is bound to another owner's slot at every
// step while the others' states differ: what reads or writes a slot that
// is not its own differs from the fresh lowerings' run.
class DensePlansAcrossSlotsGpu : public DenseDecoderServingGpu {
 protected:
  struct Run {
    std::array<std::vector<float>, 5> heads;
    std::array<rt::Generation, 5> lone;
    std::array<rt::Generation, 4> joined;
    std::array<std::vector<float>, 4> own_heads;
    std::array<rt::Generation, 4> turns;
  };
  rt::Status Prompt(std::uint32_t owner, std::vector<float>& head, std::uint32_t tokens = 0) {
    if (auto cleared = Branch(owner).Clear(); !cleared) return cleared;
    auto begun = Branch(owner).BeginPrompt(Tokens(tokens, 9));
    if (!begun) return std::unexpected(begun.error());
    life->sessions[owner] = std::move(*begun);
    while (!life->sessions[owner]->done())
      if (auto advanced = life->sessions[owner]->Advance(); !advanced) {
        uncertain = true;
        return advanced;
      }
    head = life->sessions[owner]->last();
    return FinishSessions();
  }
  rt::Status Once(Run& out) {
    const std::uint32_t slots = profile().slots;
    for (std::uint32_t i = 0; i <= slots; ++i) {
      const std::uint32_t owner = i == slots ? 0 : i;
      if (auto prompted = Prompt(owner, out.heads[i]); !prompted) return prompted;
      if (auto generated = Branch(owner).Generate(out.heads[i], life->generate, out.lone[i]);
          !generated) {
        uncertain = true;
        return generated;
      }
    }
    for (std::uint32_t pair = 0; pair + 1 < slots; pair += 2) {
      std::array<std::vector<float>, 2> heads;
      for (std::uint32_t k = 0; k < 2; ++k)
        if (auto prompted = Prompt(pair + k, heads[k]); !prompted) return prompted;
      for (std::uint32_t k = 0; k < 2; ++k) {
        auto begun =
            Branch(pair + k).BeginGeneration(heads[k], life->generate, out.joined[pair + k]);
        if (!begun) return std::unexpected(begun.error());
        life->generations[pair + k] = std::move(*begun);
      }
      uncertain = true;
      while (!life->generations[pair]->done() || !life->generations[pair + 1]->done()) {
        std::array<rt::Llm::GenerationSession*, 2> active{};
        std::size_t count = 0;
        for (std::uint32_t k = 2; k > 0; --k)
          if (!life->generations[pair + k - 1]->done())
            active[count++] = life->generations[pair + k - 1].get();
        if (auto run = model->RunGenerationWave(std::span(active).first(count)); !run) return run;
      }
      uncertain = false;
      if (auto finished = FinishSessions(); !finished) return finished;
    }
    for (std::uint32_t owner = 0; owner < slots; ++owner)
      if (auto prompted = Prompt(owner, out.own_heads[owner], owner + 1); !prompted)
        return prompted;
    for (std::uint32_t owner = 0; owner < slots; ++owner) {
      auto begun =
          Branch(owner).BeginGeneration(out.own_heads[owner], life->generate, out.turns[owner]);
      if (!begun) return std::unexpected(begun.error());
      life->generations[owner] = std::move(*begun);
    }
    uncertain = true;
    for (bool any = true; any;) {
      any = false;
      for (std::uint32_t owner = 0; owner < slots; ++owner) {
        if (life->generations[owner]->done()) continue;
        any = true;
        const std::array one{life->generations[owner].get()};
        if (auto run = model->RunGenerationWave(one); !run) return run;
      }
    }
    uncertain = false;
    return FinishSessions();
  }
};

TEST_P(DensePlansAcrossSlotsGpu, OneProgramBoundToEachSlotRunsWhatFreshLoweringsRun) {
  const auto started = Start();
  ASSERT_TRUE(started) << (started ? "" : started.error());
  auto& runner = Engine().runner();
  const std::uint32_t slots = profile().slots;
  ASSERT_GE(slots, 2U);
  Run shared, fresh;
  const auto ran = Once(shared);
  ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  const auto sharing = runner.share_stats();
  std::printf(
      "shared plans: lowered %llu, shared %llu, refused %llu, rebinds %llu; %.4f s "
      "lowering kept programs, %.4f s sharing, %.4f s rebinding\n",
      static_cast<unsigned long long>(sharing.lowered),
      static_cast<unsigned long long>(sharing.shared),
      static_cast<unsigned long long>(sharing.refused),
      static_cast<unsigned long long>(sharing.rebinds), sharing.lowered_seconds,
      sharing.shared_seconds, sharing.rebind_seconds);
  EXPECT_GT(sharing.shared, 0U);
  EXPECT_GT(sharing.rebinds, 0U);
  EXPECT_EQ(sharing.refused, 0U);
  runner.set_share_plans(false);
  runner.DropPlans();
  const auto again = Once(fresh);
  ASSERT_TRUE(again) << (again ? "" : again.error());
  EXPECT_EQ(runner.share_stats().shared, sharing.shared);
  EXPECT_EQ(runner.coverage().violations, 0U);
  for (std::uint32_t i = 0; i <= slots; ++i) {
    SCOPED_TRACE(std::format("lone run {}", i));
    EXPECT_TRUE(shared.heads[i] == fresh.heads[i]);
    EXPECT_EQ(shared.lone[i].tokens, fresh.lone[i].tokens);
    EXPECT_TRUE(shared.lone[i].logits == fresh.lone[i].logits);
    EXPECT_TRUE(shared.heads[i] == shared.heads[0]);
    EXPECT_TRUE(shared.lone[i].logits == shared.lone[0].logits);
    ASSERT_EQ(shared.lone[i].logits.size(), life->generate.max_tokens);
  }
  for (std::uint32_t owner = 0; owner < slots - (slots % 2); ++owner) {
    SCOPED_TRACE(std::format("joined owner {}", owner));
    EXPECT_EQ(shared.joined[owner].tokens, fresh.joined[owner].tokens);
    EXPECT_TRUE(shared.joined[owner].logits == fresh.joined[owner].logits);
    EXPECT_TRUE(shared.joined[owner].logits == shared.joined[owner % 2].logits);
    ASSERT_EQ(shared.joined[owner].logits.size(), life->generate.max_tokens);
  }
  for (std::uint32_t owner = 0; owner < slots; ++owner) {
    SCOPED_TRACE(std::format("owner {} in turns", owner));
    EXPECT_TRUE(shared.own_heads[owner] == fresh.own_heads[owner]);
    EXPECT_EQ(shared.turns[owner].tokens, fresh.turns[owner].tokens);
    EXPECT_TRUE(shared.turns[owner].logits == fresh.turns[owner].logits);
    ASSERT_EQ(shared.turns[owner].logits.size(), life->generate.max_tokens);
    // Their own prompts: what a slot left behind cannot pass for its owner's.
    if (owner != 0) EXPECT_FALSE(shared.own_heads[owner] == shared.own_heads[0]);
  }
}
// D-146 (R3e1): an idle peer's pages forked over state blocks, exact against
// the state it was forked from. At a 32K context each K or V tensor of
// Qwen2.5 0.5B lies on its own extents (8,192 positions an extent), so a
// 9,000-token peer shares one extent of each of its 48 tensors and the fork
// copies the rest. The FP16 artifact admits at most 8,192 positions (its
// stored spec and runner): one extent a tensor, never whole below a fork's
// count, so its 7,000-token fork maps nothing and copies everything (the
// copy path, exact the same way). Owner 1 forks owner 0's prompt and
// continues it with a suffix; owner 0 then continues its own live state
// with the same suffix, one owner at a time (a fixed composition): heads,
// tokens and logits are bit-identical. Then the fork's latency and private
// memory against a fork that copies everything device to device
// (LLMP_FORK_ROUNDS rounds, 3 by default; the timing job runs more),
// printed, not judged here.
class DenseForkGpu : public DenseDecoderServingGpu {
 protected:
  bool Short() const { return std::string_view(profile().v1_name) == "qwen2-fp16"; }
  std::int64_t Context() const override { return Short() ? 8192 : 32768; }
  std::size_t Peer() const { return Short() ? 7000 : 9000; }
  std::size_t Blocks() const { return Short() ? 0 : 48; }
  // The server's log's tail (what a refused fork said).
  std::string LogTail() {
    std::FILE* f = life->log.get();
    std::string out;
    if (f == nullptr) return out;
    std::fflush(f);
    std::rewind(f);
    std::array<char, 4096> buf{};
    for (std::size_t n; (n = std::fread(buf.data(), 1, buf.size(), f)) > 0;)
      out.append(buf.data(), n);
    std::fseek(f, 0, SEEK_END);
    return out.size() > 4000 ? out.substr(out.size() - 4000) : out;
  }
  rt::Status Prompt(std::uint32_t owner, std::span<const std::int32_t> tokens,
                    std::vector<float>& head, std::uint32_t& reused) {
    // The turn's cohort is this owner alone, as the server selects it
    // first: a peer in the request is leased, not idle.
    std::array<rt::Llm::Branch*, 1> alone{&Branch(owner)};
    if (auto selected = life->server->SelectRequestBranches(*model, alone); !selected)
      return selected;
    auto begun = Branch(owner).BeginPrompt(tokens);
    if (!begun) return std::unexpected(begun.error());
    life->sessions[owner] = std::move(*begun);
    while (!life->sessions[owner]->done())
      if (auto advanced = life->sessions[owner]->Advance(); !advanced) {
        uncertain = true;
        return advanced;
      }
    head = life->sessions[owner]->last();
    reused = life->sessions[owner]->reused();
    return FinishSessions();
  }
};

TEST_P(DenseForkGpu, AForkedPeerContinuesExactlyAsItsSource) {
  const auto started = Start();
  ASSERT_TRUE(started) << (started ? "" : started.error());
  const auto peer = Tokens(0, Peer());
  auto forked = peer;
  const auto suffix = Tokens(3, 37);
  forked.insert(forked.end(), suffix.begin(), suffix.end());
  std::vector<float> head;
  std::uint32_t reused = 0;
  {
    auto cleared = Branch(0).Clear();
    ASSERT_TRUE(cleared) << (cleared ? "" : cleared.error());
  }
  {
    auto cleared = Branch(1).Clear();
    ASSERT_TRUE(cleared) << (cleared ? "" : cleared.error());
  }
  {
    auto ran = Prompt(0, peer, head, reused);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  }
  {
    auto ran = life->server->EndRequestBranches(*model);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  }

  std::vector<float> head_fork;
  {
    auto ran = Prompt(1, forked, head_fork, reused);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  }
  EXPECT_EQ(reused, Peer()) << "the peer's pages:\n" << LogTail();
  const auto& slots = Engine().runner().slots();
  std::size_t mapped = 0;
  for (const auto id : slots.live(1, 0).extents()) mapped += slots.live(1, 0).Maps(id) ? 1 : 0;
  EXPECT_EQ(mapped, Blocks()) << "one extent of each K and V tensor, if whole below";
  {
    auto ran = life->server->EndRequestBranches(*model);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  }

  // R3e2b: a rewind of the forked source below its fork point (a restore
  // that keeps what is shareable at its count), refused for room once it
  // moved off the fork's blocks (the budget filled with pinned staging, so
  // its self-fork's copies find none), moves back: its region and bytes as
  // they were, a refusal to retry, the fork's mapping untouched; its live
  // history then continues below exactly as the fork does.
  if (Blocks() != 0) {
    auto& lifecycle = Engine().runner().slots();
    auto& node = life->server->node();
    std::array<rt::Llm::Branch*, 2> both{&Branch(0), &Branch(1)};
    auto selected = life->server->SelectRequestBranches(*model, both);
    ASSERT_TRUE(selected) << (selected ? "" : selected.error());
    const auto source = StateImage(0);
    ASSERT_TRUE(source) << (source ? "" : source.error());
    const auto fork_image = StateImage(1);
    ASSERT_TRUE(fork_image) << (fork_image ? "" : fork_image.error());
    // The checkpoint's footprint at `rewind`: the whole extents its used
    // ranges touch, in (stage, offset) order.
    const auto rewind = static_cast<std::uint32_t>(Peer() - 1);
    constexpr std::uint64_t kExtent = en::kPagedExtent;
    std::vector<en::LiveState::Range> footprint;
    for (std::size_t s = 0; s < lifecycle.stages(); ++s) {
      const auto& layout = lifecycle.layout(s);
      auto used = llmp::model::UsedThrough(layout, std::min(rewind, layout.context));
      ASSERT_TRUE(used) << (used ? "" : used.error());
      std::vector<std::uint64_t> extents;
      for (const auto& r : *used) {
        if (r.bytes == 0) continue;
        for (std::uint64_t e = r.offset / kExtent; e <= (r.offset + r.bytes - 1) / kExtent; ++e) {
          extents.push_back(e);
        }
      }
      std::ranges::sort(extents);
      const auto [first, last] = std::ranges::unique(extents);
      extents.erase(first, last);
      for (const std::uint64_t e : extents) {
        footprint.push_back({.region = s,
                             .offset = e * kExtent,
                             .bytes = std::min(kExtent, layout.bytes - (e * kExtent))});
      }
    }
    const std::uint64_t base = lifecycle.live(0, 0).base(0);
    std::uint64_t occupied = 0;
    auto measured = node.Call(
        [&]() -> en::Status {
          occupied = node.catalog().OccupancyOf(node.domain()).Total().value();
          return {};
        },
        "the test's occupancy");
    ASSERT_TRUE(measured) << (measured ? "" : measured.error());
    const std::uint64_t budget = node.budget().value();
    ASSERT_GT(budget, occupied);
    std::vector<llmp::catalog::ExtentId> staging;
    std::vector<void*> pads;
    {
      auto pad = node.Pinned(budget - occupied, 0, staging);
      ASSERT_TRUE(pad) << (pad ? "" : pad.error());
      pads.push_back(*pad);
    }
    // And what the reclaim order would give the self-fork's growth back
    // (plans and graphs charged inside the budget, F63): pinned until a pin
    // is refused for room. Both branches are in the request: their state
    // is never a victim.
    for (std::uint64_t taken = 0; taken < budget; taken += kExtent) {
      bool over_budget = false;
      auto more = node.Pinned(kExtent, 0, staging, &over_budget);
      if (!more) {
        ASSERT_TRUE(over_budget) << more.error();
        break;
      }
      pads.push_back(*more);
    }
    auto prepared = lifecycle.PrepareRestore(0, rewind, footprint, lifecycle.kept_layout_id());
    for (void* pad : pads) ASSERT_TRUE(node.FreePinned(pad));
    ASSERT_FALSE(prepared) << "no room for the self-fork's copies beside the old state\n"
                           << LogTail();
    EXPECT_TRUE(lifecycle.state_refused(0)) << "a refusal to retry";
    EXPECT_TRUE(lifecycle.usable(0)) << "not lost";
    EXPECT_EQ(lifecycle.live(0, 0).base(0), base) << "back in its old region";
    EXPECT_TRUE(lifecycle.live(1, 0).aliased()) << "the fork still maps the blocks";
    const auto again = StateImage(0);
    ASSERT_TRUE(again) << (again ? "" : again.error());
    EXPECT_TRUE(*again == *source) << "the source's state as it was";
    const auto fork_again = StateImage(1);
    ASSERT_TRUE(fork_again) << (fork_again ? "" : fork_again.error());
    EXPECT_TRUE(*fork_again == *fork_image) << "the fork's state untouched";
    auto ended = life->server->EndRequestBranches(*model);
    ASSERT_TRUE(ended) << (ended ? "" : ended.error());
  }

  std::vector<float> head_own;
  {
    auto ran = Prompt(0, forked, head_own, reused);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  }
  EXPECT_EQ(reused, Peer()) << "its live history";
  rt::Generation own_out;
  {
    auto ran = Branch(0).Generate(head_own, life->generate, own_out);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  }
  {
    auto ran = FinishSessions();
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  }
  {
    auto ran = life->server->EndRequestBranches(*model);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  }
  // R3e2: the source clears while the fork maps its blocks: it moves to
  // another region (its plans rebound) and runs another conversation
  // there, which must not touch the blocks the fork still reads (the fork
  // copies them, R3e1, only where the move is refused).
  const auto& lifecycle_view = Engine().runner().slots();
  const std::uint64_t source_base = lifecycle_view.live(0, 0).base(0);
  const auto released = lifecycle_view.release_stats();
  {
    auto cleared = Branch(0).Clear();
    ASSERT_TRUE(cleared) << (cleared ? "" : cleared.error());
  }
  const auto other_tokens = Tokens(5, Peer());
  std::vector<float> moved_head;
  {
    auto ran = Prompt(0, other_tokens, moved_head, reused);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
    ran = life->server->EndRequestBranches(*model);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  }
  if (Blocks() != 0) {
    const auto& now = lifecycle_view.release_stats();
    EXPECT_EQ(now.moved, released.moved + 1) << "the source moved off";
    EXPECT_EQ(now.copied, released.copied);
    EXPECT_NE(lifecycle_view.live(0, 0).base(0), source_base) << "another region";
    EXPECT_TRUE(lifecycle_view.live(1, 0).aliased()) << "the fork maps the blocks, uncopied";
  }
  rt::Generation fork_out;
  {
    std::array<rt::Llm::Branch*, 1> alone{&Branch(1)};
    auto selected = life->server->SelectRequestBranches(*model, alone);
    ASSERT_TRUE(selected) << (selected ? "" : selected.error());
    auto ran = Branch(1).Generate(head_fork, life->generate, fork_out);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  }
  {
    auto ran = FinishSessions();
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  }
  {
    auto ran = life->server->EndRequestBranches(*model);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  }
  EXPECT_TRUE(head_fork == head_own) << "the forked head";
  EXPECT_EQ(fork_out.tokens, own_out.tokens);
  EXPECT_TRUE(fork_out.logits == own_out.logits) << "the forked turn's logits";
  // The moved source's conversation ran on plans rebound to its new
  // region: its head is what a slot that never moved computes for the same
  // prompt (one owner, a fixed composition: bit-identical). The source is
  // cleared first, so the prompt is computed, not forked from it.
  for (const std::uint32_t owner : {0U, 1U}) {
    std::array<rt::Llm::Branch*, 1> alone{&Branch(owner)};
    auto selected = life->server->SelectRequestBranches(*model, alone);
    ASSERT_TRUE(selected) << (selected ? "" : selected.error());
    auto cleared = Branch(owner).Clear();
    ASSERT_TRUE(cleared) << (cleared ? "" : cleared.error());
    auto ended = life->server->EndRequestBranches(*model);
    ASSERT_TRUE(ended) << (ended ? "" : ended.error());
  }
  {
    std::vector<float> fresh_head;
    auto ran = Prompt(1, other_tokens, fresh_head, reused);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
    ran = life->server->EndRequestBranches(*model);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
    EXPECT_EQ(reused, 0U) << "computed, not forked";
    EXPECT_TRUE(fresh_head == moved_head) << "the moved source's head";
  }

  // Latency and memory: owner 1 forks owner 0's settled state again and
  // again, sharing its blocks or (counts 0) copying all of it.
  {
    std::array<rt::Llm::Branch*, 1> owner{&Branch(0)};
    auto selected = life->server->SelectRequestBranches(*model, owner);
    ASSERT_TRUE(selected) << (selected ? "" : selected.error());
    auto cleared = Branch(0).Clear();
    ASSERT_TRUE(cleared) << (cleared ? "" : cleared.error());
  }
  {
    auto ran = Prompt(0, peer, head, reused);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  }
  {
    auto ran = life->server->EndRequestBranches(*model);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  }
  auto& lifecycle = Engine().runner().slots();
  std::array<rt::Llm::Branch*, 1> alone{&Branch(1)};
  const char* env = std::getenv("LLMP_FORK_ROUNDS");  // NOLINT(concurrency-mt-unsafe)
  const int rounds = env != nullptr ? std::max(1, std::atoi(env)) : 3;
  // Every round's time, in round order (the whole distribution, not only
  // its median).
  const auto every = [](const std::vector<double>& ms) {
    std::string out;
    for (const double m : ms) out += std::format(" {:.2f}", m);
    return out;
  };
  for (const bool share : {true, false}) {
    std::vector<double> ms;
    std::uint64_t private_bytes = 0;
    for (int round = 0; round < rounds; ++round) {
      // Owner 1's request alone (the source idle, as a fork finds it),
      // emptied first so the fork's own work is what is timed.
      {
        auto selected = life->server->SelectRequestBranches(*model, alone);
        ASSERT_TRUE(selected) << (selected ? "" : selected.error());
        auto cleared = Branch(1).Clear();
        ASSERT_TRUE(cleared) << (cleared ? "" : cleared.error());
      }
      const std::array<std::uint32_t, 1> settled = {share ? static_cast<std::uint32_t>(Peer())
                                                          : 0U};
      const auto t0 = std::chrono::steady_clock::now();
      auto done = lifecycle.Fork(1, 0, settled);
      const auto t1 = std::chrono::steady_clock::now();
      ASSERT_TRUE(done) << (done ? "" : done.error());
      ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      private_bytes = 0;
      for (const auto& r : lifecycle.live(1, 0).used_ranges()) private_bytes += r.bytes;
      std::size_t maps = 0;
      for (const auto id : lifecycle.live(1, 0).extents()) maps += lifecycle.live(1, 0).Maps(id);
      private_bytes -= std::min<std::uint64_t>(private_bytes, maps * llmp::engine::kPagedExtent);
      auto ended = life->server->EndRequestBranches(*model);
      ASSERT_TRUE(ended) << (ended ? "" : ended.error());
    }
    const std::string rounds_ms = every(ms);
    std::ranges::sort(ms);
    std::printf(
        "fork %s %s: median %.3f ms (min %.3f, max %.3f, %d rounds), private %.1f MiB; rounds "
        "ms:%s\n",
        profile().name, share ? "shared" : "copied", ms[ms.size() / 2], ms.front(), ms.back(),
        rounds, static_cast<double>(private_bytes) / (1 << 20), rounds_ms.c_str());
  }
  // A source cleared while a fork maps its blocks (R3e2: the source moves
  // to another region; R3e1: the fork copies them first), then the
  // source's next step there (a 16-token prompt, its plans planned again
  // after a move). Printed, not judged here.
  {
    std::vector<double> clear_ms;
    std::vector<double> next_ms;
    const auto probe = Tokens(6, 16);
    std::array<rt::Llm::Branch*, 1> source{&Branch(0)};
    const auto& runner = Engine().runner();
    double lowered_s = 0;
    double rebind_s = 0;
    double capture_s = 0;
    std::uint64_t lowered = 0;
    std::uint64_t captured = 0;
    const auto choices = lifecycle.release_stats();
    for (int round = 0; round < rounds; ++round) {
      {
        auto selected = life->server->SelectRequestBranches(*model, alone);
        ASSERT_TRUE(selected) << (selected ? "" : selected.error());
        auto emptied = Branch(1).Clear();
        ASSERT_TRUE(emptied) << (emptied ? "" : emptied.error());
        const std::array<std::uint32_t, 1> settled = {static_cast<std::uint32_t>(Peer())};
        auto done = lifecycle.Fork(1, 0, settled);
        ASSERT_TRUE(done) << (done ? "" : done.error());
        auto ended = life->server->EndRequestBranches(*model);
        ASSERT_TRUE(ended) << (ended ? "" : ended.error());
      }
      {
        auto selected = life->server->SelectRequestBranches(*model, source);
        ASSERT_TRUE(selected) << (selected ? "" : selected.error());
        const auto t0 = std::chrono::steady_clock::now();
        auto emptied = Branch(0).Clear();
        const auto t1 = std::chrono::steady_clock::now();
        ASSERT_TRUE(emptied) << (emptied ? "" : emptied.error());
        clear_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        auto ended = life->server->EndRequestBranches(*model);
        ASSERT_TRUE(ended) << (ended ? "" : ended.error());
      }
      {
        const auto share = runner.share_stats();
        const auto graphs = runner.graph_stats();
        const auto t0 = std::chrono::steady_clock::now();
        auto ran = Prompt(0, probe, head, reused);
        const auto t1 = std::chrono::steady_clock::now();
        ASSERT_TRUE(ran) << (ran ? "" : ran.error());
        next_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        lowered += runner.share_stats().lowered - share.lowered;
        lowered_s += runner.share_stats().lowered_seconds - share.lowered_seconds;
        rebind_s += runner.share_stats().rebind_seconds - share.rebind_seconds;
        captured += runner.graph_stats().captured - graphs.captured;
        capture_s += (runner.graph_stats().capture_seconds - graphs.capture_seconds) +
                     (runner.graph_stats().instantiate_seconds - graphs.instantiate_seconds);
        ran = life->server->EndRequestBranches(*model);
        ASSERT_TRUE(ran) << (ran ? "" : ran.error());
      }
      // The source's history again for the next round's fork.
      {
        auto cleared = Branch(0).Clear();
        ASSERT_TRUE(cleared) << (cleared ? "" : cleared.error());
      }
      auto ran = Prompt(0, peer, head, reused);
      ASSERT_TRUE(ran) << (ran ? "" : ran.error());
      ran = life->server->EndRequestBranches(*model);
      ASSERT_TRUE(ran) << (ran ? "" : ran.error());
    }
    const std::string clear_rounds = every(clear_ms);
    const std::string next_rounds = every(next_ms);
    std::ranges::sort(clear_ms);
    std::ranges::sort(next_ms);
    std::printf(
        "clear of a forked source %s: median %.3f ms (min %.3f, max %.3f); its next 16-token "
        "prompt median %.3f ms (min %.3f, max %.3f), %d rounds; rounds ms: clear%s; next%s\n",
        profile().name, clear_ms[clear_ms.size() / 2], clear_ms.front(), clear_ms.back(),
        next_ms[next_ms.size() / 2], next_ms.front(), next_ms.back(), rounds, clear_rounds.c_str(),
        next_rounds.c_str());
    std::printf(
        "clear of a forked source %s: its next prompts lowered %llu programs (%.3f ms), rebound "
        "%.3f ms, captured %llu graphs (%.3f ms), over %d rounds; moved %llu, copied %llu\n",
        profile().name, static_cast<unsigned long long>(lowered), lowered_s * 1e3, rebind_s * 1e3,
        static_cast<unsigned long long>(captured), capture_s * 1e3, rounds,
        static_cast<unsigned long long>(lifecycle.release_stats().moved - choices.moved),
        static_cast<unsigned long long>(lifecycle.release_stats().copied - choices.copied));
    if (Blocks() != 0) {
      EXPECT_EQ(lifecycle.release_stats().moved - choices.moved, static_cast<std::uint64_t>(rounds))
          << "every clear moves";
      EXPECT_EQ(lifecycle.release_stats().copied - choices.copied, 0U);
    }
  }
  auto selected = life->server->SelectRequestBranches(*model, alone);
  ASSERT_TRUE(selected) << (selected ? "" : selected.error());
  auto cleared = Branch(1).Clear();
  EXPECT_TRUE(cleared) << (cleared ? "" : cleared.error());
  auto ended = life->server->EndRequestBranches(*model);
  EXPECT_TRUE(ended) << (ended ? "" : ended.error());
}
// M6 R5b2a on real state: a forked source's spill is sized by the blocks
// only it holds. The fork's places keep the blocks it maps, so the source's
// spill neither writes nor frees them, and its resident bytes no longer
// count as enough room alone; the spill then frees and writes exactly what
// was sized.
TEST_P(DenseForkGpu, ASpillIsSizedByTheBlocksOnlyItHolds) {
  const auto started = Start();
  ASSERT_TRUE(started) << (started ? "" : started.error());
  const auto peer = Tokens(0, Peer());
  auto forked = peer;
  const auto suffix = Tokens(3, 37);
  forked.insert(forked.end(), suffix.begin(), suffix.end());
  std::vector<float> head;
  std::uint32_t reused = 0;
  for (std::uint32_t owner : {0U, 1U}) {
    auto cleared = Branch(owner).Clear();
    ASSERT_TRUE(cleared) << (cleared ? "" : cleared.error());
  }
  {
    auto ran = Prompt(0, peer, head, reused);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
    ran = life->server->EndRequestBranches(*model);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  }
  const auto alone = model->SpillSizesOf(Branch(0));
  EXPECT_GT(alone.frees, 0U);
  EXPECT_EQ(alone.restores, alone.frees);
  EXPECT_EQ(alone.writes, model->SpillWriteBytes(Branch(0))) << "nothing on disk yet";
  {
    auto ran = Prompt(1, forked, head, reused);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
    ran = life->server->EndRequestBranches(*model);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error());
  }
  ASSERT_EQ(reused, Peer()) << "the peer's pages:\n" << LogTail();
  const auto& slots = Engine().runner().slots();
  std::uint64_t mapped = 0;
  for (std::size_t s = 0; s < slots.stages(); ++s) {
    for (const auto id : slots.live(1, s).extents()) {
      mapped += slots.live(1, s).Maps(id) ? llmp::engine::kPagedExtent : 0;
    }
  }
  EXPECT_EQ(mapped, Blocks() * llmp::engine::kPagedExtent);
  const auto source = model->SpillSizesOf(Branch(0));
  EXPECT_EQ(source.frees, alone.frees - mapped) << "the fork's places keep its mapped blocks";
  EXPECT_EQ(source.writes, alone.writes - mapped);
  const auto fork = model->SpillSizesOf(Branch(1));
  EXPECT_EQ(fork.restores, fork.frees + mapped) << "mapped blocks are copied, freeing nothing";
  if (mapped != 0) {
    // The decision this changes: a room of the source's resident bytes was
    // covered by the source alone; now only with the fork's own blocks.
    const std::uint64_t resident = model->ResidentStateBytes(Branch(0));
    EXPECT_LT(source.frees, resident);
    const auto chosen =
        rt::RoomVictims(*model, 0, resident, {.spill_rate = 1e9, .restore_rate = 1e9},
                        [](std::uint64_t) { return true; });
    EXPECT_FALSE(chosen.size() == 1 && chosen[0] == &Branch(0))
        << "the source alone frees less than its resident bytes";
  }
  // The source's spill is charged and frees what was sized (the write
  // budget's gate itself is the Gemma and retention suites'; here it
  // admits, recording what it was asked).
  std::uint64_t charged = 0;
  std::uint64_t restore = 0;
  model->set_spill_writes(
      {.charge =
           [&](const rt::Llm::Branch&, std::uint64_t bytes, std::uint64_t reads) {
             charged = bytes;
             restore = reads;
             return true;
           },
       .admits = {},
       .wrote = {},
       .pressure = {}});
  const auto before = rt::CatalogOccupancy(*model->paged_node());
  ASSERT_TRUE(before);
  const std::uint64_t spilled = model->spill_stats().spilled_bytes;
  {
    auto done = model->SpillIdle(Branch(0));
    ASSERT_TRUE(done) << (done ? "" : done.error());
  }
  ASSERT_TRUE(Branch(0).spilled());
  const auto after = rt::CatalogOccupancy(*model->paged_node());
  ASSERT_TRUE(after);
  EXPECT_EQ(*before - *after, source.frees);
  EXPECT_EQ(slots.spilled_bytes(0), source.file) << "what the spill budget counts";
  EXPECT_EQ(charged, source.writes);
  EXPECT_EQ(restore, source.restores);
  EXPECT_EQ(model->spill_stats().spilled_bytes - spilled, source.writes);
  EXPECT_TRUE(slots.live(1, 0).aliased() || mapped == 0) << "the fork still maps its blocks";
  std::array<rt::Llm::Branch*, 1> fork_alone{&Branch(1)};
  auto selected = life->server->SelectRequestBranches(*model, fork_alone);
  ASSERT_TRUE(selected) << (selected ? "" : selected.error());
  auto cleared = Branch(1).Clear();
  EXPECT_TRUE(cleared) << (cleared ? "" : cleared.error());
  auto ended = life->server->EndRequestBranches(*model);
  EXPECT_TRUE(ended) << (ended ? "" : ended.error());
}

INSTANTIATE_TEST_SUITE_P(Owners, DenseForkGpu, ::testing::Values(4U, 7U),
                         [](const auto& info) { return kProfiles[info.param].name; });

// Plain GGML products (Qwen2 FP16, four owners) and EXL3's selected calls,
// whose bound launches a rebind binds again (Qwen2 EXL3 4.0, four owners).
INSTANTIATE_TEST_SUITE_P(Owners, DensePlansAcrossSlotsGpu, ::testing::Values(4U, 7U),
                         [](const auto& info) { return kProfiles[info.param].name; });

INSTANTIATE_TEST_SUITE_P(Canaries, DenseDecoderServingGpu,
                         ::testing::Range(std::size_t{0}, kProfiles.size()),
                         [](const auto& info) { return kProfiles.at(info.param).name; });

// P0-1: Real-GPU multi-token xgrammar json_schema constrained generation with
// default device_greedy and keep_logits = false (verifying Token 2+ host logits
// and overlapped CPU bitmask preparation).
TEST(DenseGrammarServingGpu, JsonSchemaMultiTokenConstrainedGeneration) {
  const fs::path store = llmp::test_support::V1Store();
  std::string chosen_name;
  std::string chosen_id;
  std::error_code ec;
  for (const char* candidate :
       {"qwen2-fp16", "gemma4-e2b-q8_0", "gemma4-12b-q8_0", "llama32-1b-q8_0"}) {
    if (const auto id = llmp::test_support::V1IdNamed(candidate);
        id && fs::is_directory(store / *id, ec)) {
      chosen_name = candidate;
      chosen_id = *id;
      break;
    }
  }
  if (chosen_id.empty()) {
    GTEST_SKIP() << llmp::test_support::AbsentPublishedOf("qwen2-fp16", "gemma4-e2b-q8_0",
                                                          "gemma4-12b-q8_0", "llama32-1b-q8_0");
  }

  const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const fs::path root_dir = base != nullptr ? base : ::testing::TempDir();
  fs::create_directories(root_dir, ec);
  ASSERT_FALSE(ec);
  std::string scratch_tmpl = (root_dir / "dense-grammar-v1-XXXXXX").string();
  ASSERT_NE(mkdtemp(scratch_tmpl.data()), nullptr);
  const fs::path scratch = scratch_tmpl;
  struct ScratchCleanup {
    fs::path dir;
    ~ScratchCleanup() {
      std::error_code ignore;
      if (!dir.empty()) fs::remove_all(dir, ignore);
    }
  } cleanup{scratch};

  cfg::RuntimeRoles roles;
  roles.installed = store;
  roles.spill = scratch / "spill";
  roles.state = scratch / "state";
  for (const auto& path : {roles.spill, roles.state}) {
    ASSERT_TRUE(fs::create_directory(path));
    ASSERT_EQ(chmod(path.c_str(), 0700), 0);
  }

  cfg::NodeConfig config;
  cfg::ModelEntry entry;
  entry.name = "grammar-canary";
  entry.artifact = chosen_id;
  entry.overrides["context"] = std::int64_t{4096};
  entry.overrides["max_slots"] = std::int64_t{1};
  config.models.push_back(std::move(entry));

  rt::ServingOptions options;
  options.diagnostic_budget_cap_bytes = kExecutionCap;
  std::unique_ptr<std::FILE, decltype([](std::FILE* f) {
                    if (f != nullptr) (void)std::fclose(f);
                  })>
      log(std::tmpfile());
  ASSERT_NE(log, nullptr);

  rt::Server server(config, roles, options, log.get());
  auto started = server.Start(true);
  ASSERT_TRUE(started.has_value()) << started.error();
  struct ServerGuard {
    rt::Server* s = nullptr;
    ~ServerGuard() {
      if (s != nullptr) {
        auto retired = s->TearDown();
        EXPECT_TRUE(retired.has_value()) << (retired ? "" : retired.error());
      }
    }
  } server_guard{&server};

  auto* model = dynamic_cast<rt::Llm*>(server.Find("grammar-canary"));
  ASSERT_NE(model, nullptr);
  rt::SwapParts activation;
  auto activated = server.Activate(*model, activation);
  ASSERT_TRUE(activated.has_value()) << activated.error();

  auto branch_res = model->branch(0);
  ASSERT_TRUE(branch_res.has_value()) << branch_res.error();
  rt::Llm::Branch& branch = **branch_res;
  std::array<rt::Llm::Branch*, 1> selected{&branch};
  auto sel = server.SelectRequestBranches(*model, selected);
  ASSERT_TRUE(sel.has_value()) << sel.error();

  const auto& tok = model->tokenizer();
  const auto stops = model->StopTokens();
  const auto extra = model->ChatStops();
  std::vector<llmp::tokenizer::TokenId> stop_ids(stops.begin(), stops.end());
  stop_ids.insert(stop_ids.end(), extra.begin(), extra.end());

  auto vocab = llmp::grammar::VocabularyAdapter::FromTokenizer(tok, stop_ids);
  ASSERT_TRUE(vocab.has_value()) << vocab.error().message;

  const llmp::grammar::GrammarSpec spec{
      .kind = llmp::grammar::GrammarKind::kJsonSchema,
      .schema_json = R"({
        "type": "object",
        "properties": {
          "answer": {"type": "string"},
          "count": {"type": "integer"}
        },
        "required": ["answer", "count"],
        "additionalProperties": false
      })",
      .strict_mode = true,
      .any_whitespace = false,
  };
  auto compiled = rt::SharedGrammarCompiler().CompileAsync(*vocab, spec).Wait();
  ASSERT_TRUE(compiled.has_value()) << compiled.error().message;
  auto constraint = rt::GrammarConstraint::Create(*compiled);
  ASSERT_TRUE(constraint.has_value()) << constraint.error();
  auto shared_constraint = std::make_shared<rt::GrammarConstraint>(std::move(*constraint));

  std::vector<std::int32_t> prompt_tokens;
  const auto enc = tok.Encode(
      "Output ONLY a JSON object with fields \"answer\" (string: sky color) and \"count\" "
      "(integer: planets in solar system):\n",
      llmp::tokenizer::EncodeOptions{}, prompt_tokens);
  ASSERT_TRUE(enc.has_value()) << enc.error().reason;
  ASSERT_FALSE(prompt_tokens.empty());

  // Critical: keep_logits = false, on_logits = nullptr, greedy (default serving
  // mode on GPU) AND SetGenerationOutput() before prefill (exact HTTP cohort
  // path). Before P0-1, SetGenerationOutput enabled device_first_ for greedy
  // grammar requests and Token 2+ ran device_greedy without host logits.
  rt::GenerateOptions gen_opts;
  gen_opts.max_tokens = 64;
  gen_opts.stop = true;
  gen_opts.keep_logits = false;
  gen_opts.grammar_constraint = shared_constraint;

  auto prompt_session = branch.BeginPrompt(prompt_tokens);
  ASSERT_TRUE(prompt_session.has_value()) << prompt_session.error();
  (*prompt_session)->SetGenerationOutput(gen_opts);
  while (!(*prompt_session)->done()) {
    auto adv = (*prompt_session)->Advance();
    ASSERT_TRUE(adv.has_value()) << adv.error();
  }

  rt::Generation out;
  auto gen_session = (*prompt_session)->BeginGeneration(gen_opts, out);
  ASSERT_TRUE(gen_session.has_value()) << gen_session.error();
  while (!(*gen_session)->done()) {
    auto step_status = (*gen_session)->RunScalarStep();
    ASSERT_TRUE(step_status.has_value()) << step_status.error();
  }
  auto gen_status = (*gen_session)->Finish();
  ASSERT_TRUE(gen_status.has_value()) << gen_status.error();
  EXPECT_FALSE(shared_constraint->refused());
  EXPECT_GE(out.tokens.size(), 10U) << "expected multi-token JSON generation (10+ tokens)";

  std::span<const std::int32_t> content_tokens = out.tokens;
  if (out.stopped && !content_tokens.empty()) {
    const std::int32_t last_tok = content_tokens.back();
    if (std::ranges::find(stop_ids, last_tok) != stop_ids.end()) {
      content_tokens = content_tokens.first(content_tokens.size() - 1);
    }
  }
  std::string decoded;
  const auto dec = tok.Decode(content_tokens, llmp::tokenizer::DecodeOptions{}, decoded);
  ASSERT_TRUE(dec.has_value()) << dec.error().reason;
  std::printf("DenseGrammarServingGpu (%s) decoded (%zu tokens): %s\n", chosen_name.c_str(),
              out.tokens.size(), decoded.c_str());

  auto parsed = llmp::base::json::Parse(decoded);
  ASSERT_TRUE(parsed.has_value()) << "invalid JSON: " << decoded;
  const auto root = parsed->root();
  ASSERT_TRUE(root.is_object()) << "expected JSON object: " << decoded;
  EXPECT_EQ(root.size(), 2U) << "unexpected extra keys: " << decoded;
  const auto answer = root.find("answer");
  ASSERT_TRUE(answer.has_value()) << decoded;
  EXPECT_TRUE(answer->is_string()) << decoded;
  const auto count = root.find("count");
  ASSERT_TRUE(count.has_value()) << decoded;
  EXPECT_TRUE(count->is_integer()) << decoded;
}
}  // namespace
