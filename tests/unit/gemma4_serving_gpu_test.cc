// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The production adapter and driver over the approved native artifacts:
// since M3.6 (slice G2c) Gemma 4 serves on the shared engine
// (runtime/serving.h), so these controls, taken on the M3 class, now hold
// for it (the M3 class's own internals, its preparation diagnostic and its
// kept tags' profile prefix, are gone from them).
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "engine/paged_node.h"
#include "engine/slot_lifecycle.h"
#include "execution/step_shape.h"
#include "plain_token_serving_checks.h"
#include "runtime/serving.h"
#include "tokenizer_fixtures.h"
#include "v1_frozen.h"

namespace rt = llmp::runtime;
namespace en = llmp::engine;
namespace cfg = llmp::config;

namespace {
// A published v1 artifact's ID by the store's v1-ids.json name, empty when
// absent (tests/support/v1_frozen.h).
std::string Published(const char* name) { return llmp::test_support::V1IdNamed(name).value_or(""); }
// The model's and the other profile's targets.
const char* TargetName(std::uint32_t profile) { return profile == 26 ? "gemma26" : "gemma31"; }
const char* OtherName(std::uint32_t profile) { return profile == 26 ? "gemma31" : "gemma26"; }

// One row of llama.cpp's teacher-forced scores of the fixture prompt
// (tests/unit/data/gemma4/likelihood_rows.json, written by
// LLMP_LL_REFERENCE=v0.9.0 tools/reference/gemma4_likelihood_golden.sh since
// D3a, prereg-d3a-regate.json): the target, its log-probability's range over
// the batch geometries and their argmaxes.
struct TruthRow {
  std::int32_t target = 0;
  double min = 0, max = 0;
  std::vector<std::int32_t> argmax;
};
std::expected<std::vector<TruthRow>, std::string> LikelihoodTruth(std::string_view model) {
  const char* data = std::getenv("LLMP_TEST_DATA");  // NOLINT(concurrency-mt-unsafe)
  const std::string path =
      std::string(data != nullptr ? data : "data") + "/gemma4/likelihood_rows.json";
  std::ifstream file(path);
  if (!file) return std::unexpected("no likelihood golden at " + path);
  const std::string text(std::istreambuf_iterator<char>{file}, {});
  auto doc = llmp::base::json::Parse(text);
  if (!doc) return std::unexpected(path + " is not JSON");
  const auto models = doc->root().find("models");
  const auto entry = models ? models->find(model) : std::nullopt;
  const auto rows = entry ? entry->find("rows") : std::nullopt;
  if (!rows) return std::unexpected(path + " has no rows for " + std::string(model));
  std::vector<TruthRow> out;
  for (std::size_t i = 0; i < rows->size(); ++i) {
    const auto row = rows->at(i);
    const auto target = row.find("target");
    const auto lo = row.find("min");
    const auto hi = row.find("max");
    const auto argmax = row.find("argmax");
    if (!target || !lo || !hi || !argmax || !target->int64() || !lo->float64() || !hi->float64() ||
        argmax->size() == 0)
      return std::unexpected(path + ": a malformed row");
    TruthRow t{.target = static_cast<std::int32_t>(*target->int64()),
               .min = *lo->float64(),
               .max = *hi->float64(),
               .argmax = {}};
    for (std::size_t j = 0; j < argmax->size(); ++j) {
      const auto id = argmax->at(j).int64();
      if (!id) return std::unexpected(path + ": a malformed argmax");
      t.argmax.push_back(static_cast<std::int32_t>(*id));
    }
    out.push_back(std::move(t));
  }
  return out;
}
}  // namespace

class Gemma4ServingGpu : public ::testing::TestWithParam<std::uint32_t> {
 protected:
  // The approved 8K/C4 envelope (context 8,192, four slots, the served
  // prompt chunk) instead of the 4K fixture with twelve slots.
  virtual bool Envelope() const { return false; }
  // The served context and slots, and the prompt chunk set (0: the served
  // rule's own): the fixtures above unless a derived one names others. The
  // envelope's is the rule's own 4,096 rows for both profiles (the engine's
  // default since M3.7), set so that a long prompt's live doubling
  // (MaybeAdmitDoubledPrefillChunk, never past a set chunk) cannot change
  // the chunks between the runs a check compares.
  virtual std::uint32_t Context() const { return Envelope() ? 8192 : 4096; }
  virtual std::uint32_t Slots() const { return Envelope() ? 4 : 12; }
  virtual std::uint32_t Chunk() const { return Envelope() ? 4096 : 16; }
  // The artifact's v1-ids.json name (defaults to the 26B/31B parameter).
  virtual const char* ArtifactName() const { return TargetName(GetParam()); }
  // The profile's assistant, as the model's `drafter`.
  virtual bool Assistant() const { return false; }
  void SetUp() override {
    const std::filesystem::path installed = llmp::test_support::V1Store();
    const std::string artifact = Published(ArtifactName());
    LLMP_SKIP_UNLESS_PUBLISHED(ArtifactName());
    if (artifact.empty()) GTEST_FAIL() << "no published v1 Gemma 4 in " << installed;
    // Spill files need direct I/O: scratch in the build tree.
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const std::filesystem::path root = base != nullptr ? base : ::testing::TempDir();
    std::error_code error;
    std::filesystem::create_directories(root, error);
    std::string name = (root / "gemma-serving-XXXXXX").string();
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
    entry.artifact = artifact;
    if (Assistant()) {
      const std::string assistant =
          Published(GetParam() == 26 ? "gemma26-assistant" : "gemma31-assistant");
      LLMP_SKIP_UNLESS_PUBLISHED(GetParam() == 26 ? "gemma26-assistant" : "gemma31-assistant");
      if (assistant.empty()) GTEST_FAIL() << "no published v1 Gemma 4 assistant in " << installed;
      entry.drafter = assistant;
    }
    entry.overrides["context"] = std::int64_t{Context()};
    if (Chunk() != 0) entry.overrides["prefill_chunk"] = std::int64_t{Chunk()};
    entry.overrides["max_slots"] = std::int64_t{Slots()};
    // These controls count one token a wave and size one-row staging;
    // drafterless history-copy speculation (the recipe's default since slice
    // S3g, docs/experiments/m35-history-copy-drafts section 10) is covered by
    // HistoryRowsGemmaGpu. Beside the assistant, history drafts join its
    // drafts by default (hybrid, fc7906866) from a process-wide pool, so a
    // repeated request would verify the first one's history: off, so that
    // the assistant's checks compare requests bit for bit (RE-105, RE-114).
    entry.overrides["history_rows"] = std::int64_t{0};
    // The assistant's depths 2..7 choose each wave's verify width from
    // measured step costs (VerifyWidthSelector, 53c8623d7), which a repeated
    // request does not reproduce: one draft row a wave (a 2-row verify),
    // whose composition is fixed (RE-114).
    if (Assistant()) entry.overrides["draft_rows"] = std::int64_t{1};
    config.models.push_back(entry);
    options.keep_conversations = true;
    options.debug_plans = Assistant();
    ASSERT_TRUE(Start());
  }
  bool Start() {
    ++starts;
    server = std::make_unique<rt::Server>(config, roles, options, stderr);
    auto r = server->Start(true);
    if (!r) {
      ADD_FAILURE() << r.error();
      return false;
    }
    model = dynamic_cast<rt::Llm*>(server->Find("gemma"));
    if (model == nullptr) {
      ADD_FAILURE() << "configured Gemma model missing";
      return false;
    }
    rt::SwapParts parts;
    r = server->Activate(*model, parts);
    if (!r) {
      ADD_FAILURE() << r.error();
      return false;
    }
    return true;
  }
  rt::Status RetireServer() {
    // Server teardown is one-shot: a repeated no-op success cannot prove
    // completion after an earlier failed fence. Keep that failure sticky.
    if (retirement_failed) return std::unexpected("server retirement was previously unproven");
    if (!server) return {};
    auto retired = server->TearDown();
    retirement_failed = !retired;
    return retired;
  }
  void TearDown() override {
    if (server) {
      const auto retired = RetireServer();
      EXPECT_TRUE(retired) << (retired ? "" : retired.error());
      if (!retired) {
        // A failed teardown is not retirement proof. Retain node/catalog,
        // contexts, borrowed configuration and state files until process exit.
        std::ignore = lifetime.release();
        return;
      }
    }
    if (!scratch.empty()) std::filesystem::remove_all(scratch);
  }
  // The test's own host copies, charged to the current server's node. The
  // charge ends before that server does: returned after a restart, it would
  // write the destroyed node's memory, which the next server's allocations
  // may hold by then. One that outlives its server fails the test instead.
  struct HostCopies {
    HostCopies(Gemma4ServingGpu& fixture, std::uint64_t capacity)
        : owner(fixture),
          start(fixture.starts),
          node(fixture.server->node()),
          bytes(capacity),
          funded(node.ChargeHost(capacity, false)) {}
    ~HostCopies() {
      if (!funded) return;
      if (owner.starts != start || !owner.server) {
        ADD_FAILURE() << "a test host charge outlived the server it was charged to";
        return;
      }
      node.UnchargeHost(bytes);
    }
    HostCopies(const HostCopies&) = delete;
    HostCopies& operator=(const HostCopies&) = delete;
    Gemma4ServingGpu& owner;
    std::uint64_t start;
    en::PagedNode& node;
    std::uint64_t bytes;
    bool funded;
  };
  // The kept layout identity a server of the other profile reports on these
  // settings (its own scratch roles; started and retired here, with no
  // server of this profile running).
  std::string OtherProfileLayout() {
    const std::string artifact = Published(OtherName(GetParam()));
    if (artifact.empty()) {
      ADD_FAILURE() << "no published v1 " << OtherName(GetParam());
      return {};
    }
    auto bundle = std::make_unique<Lifetime>();
    Lifetime& other = *bundle;
    other.config = config;
    other.config.models[0].artifact = artifact;
    other.roles = roles;
    other.roles.spill = scratch / "other-spill";
    other.roles.state = scratch / "other-state";
    std::filesystem::create_directory(other.roles.spill);
    std::filesystem::create_directory(other.roles.state);
    if (chmod(other.roles.spill.c_str(), 0700) != 0 ||
        chmod(other.roles.state.c_str(), 0700) != 0) {
      ADD_FAILURE() << "no scratch roles for the other profile";
      return {};
    }
    other.options.keep_conversations = false;
    other.server = std::make_unique<rt::Server>(other.config, other.roles, other.options, stderr);
    std::string layout;
    auto r = other.server->Start(true);
    if (!r) {
      ADD_FAILURE() << r.error();
    } else if (auto* llm = dynamic_cast<rt::Llm*>(other.server->Find("gemma")); llm == nullptr) {
      ADD_FAILURE() << "the other profile's model is missing";
    } else {
      rt::SwapParts parts;
      if (auto activated = other.server->Activate(*llm, parts); !activated) {
        ADD_FAILURE() << activated.error();
      } else {
        layout = llm->KeptLayout();
      }
    }
    const auto retired = other.server->TearDown();
    EXPECT_TRUE(retired) << (retired ? "" : retired.error());
    // An unproven retirement keeps the bundle the server borrows.
    if (!retired) std::ignore = bundle.release();
    return layout;
  }
  rt::Llm::Branch& Branch(std::uint32_t i) { return **model->branch(i); }
  rt::Status Select(std::uint32_t count) {
    std::array<rt::Llm::Branch*, 12> active{};
    for (std::uint32_t i = 0; i < count; ++i) active[i] = &Branch(i);
    return server->SelectRequestBranches(*model, std::span(active).first(count));
  }
  std::filesystem::path scratch;
  struct Lifetime {
    cfg::NodeConfig config;
    cfg::RuntimeRoles roles;
    rt::ServingOptions options;
    std::unique_ptr<rt::Server> server;
  };
  // Server borrows these objects. Allocate them together before construction
  // and retain the complete stable bundle if retirement is unproven.
  std::unique_ptr<Lifetime> lifetime = std::make_unique<Lifetime>();
  cfg::NodeConfig& config = lifetime->config;
  cfg::RuntimeRoles& roles = lifetime->roles;
  rt::ServingOptions& options = lifetime->options;
  std::unique_ptr<rt::Server>& server = lifetime->server;
  bool retirement_failed = false;
  std::uint64_t starts = 0;  // servers started (HostCopies)
  rt::Llm* model = nullptr;
  const std::array<std::int32_t, 6> prompt{2, 818, 5279, 529, 7001, 563};
};

// Four owners at the approved 8K/C4 envelope, their prompts advanced a chunk
// at a time in turn while the selection shrinks as each departs (prompt
// waves are one owner's; the others stay live and idle).
class Gemma4EnvelopeServingGpu : public Gemma4ServingGpu {
 protected:
  bool Envelope() const override { return true; }
  // The joined-prompt quality and exact checks over one golden's rows
  // (`golden` under LLMP_TEST_DATA/gemma4/; defined with the gate below).
  void ScoreJoinedPrompts(std::string_view golden);
  struct Run {
    std::array<std::vector<float>, 4> heads;
    std::array<std::vector<std::int32_t>, 4> continuation;
    std::array<std::uint64_t, 4> units{}, rows{};
    bool continued_after_departure = false;
  };
  // Every prompt through its chunks: `interleaved` takes one chunk of each
  // live owner in turn, otherwise each owner's whole prompt in turn. Then
  // the four owners' joined generation from their heads.
  void RunFourOwners(std::span<const std::vector<std::int32_t>, 4> tokens, bool interleaved,
                     Run& run) {
    struct Sessions {
      std::array<std::unique_ptr<rt::Llm::PromptSession>, 4> owned;
      ~Sessions() {
        for (auto& session : owned)
          if (session) {
            session->Cancel();
            const auto r = session->Finish();
            EXPECT_TRUE(r) << (r ? "" : r.error());
          }
      }
    } sessions;
    ASSERT_TRUE(Select(4));
    for (std::uint32_t id = 0; id < 4; ++id) ASSERT_TRUE(Branch(id).Clear());
    for (std::uint32_t id = 0; id < 4; ++id) {
      auto begun = Branch(id).BeginPrompt(tokens[id]);
      ASSERT_TRUE(begun) << (begun ? "" : begun.error());
      sessions.owned[id] = std::move(*begun);
      const auto settled = sessions.owned[id]->Advance();
      ASSERT_TRUE(settled) << (settled ? "" : settled.error());
    }
    std::uint32_t remaining = 4;
    const auto step = [&](std::uint32_t id) {
      std::array<rt::Llm::Branch*, 4> selected{};
      std::size_t count = 0;
      for (std::uint32_t peer = 0; peer < 4; ++peer)
        if (sessions.owned[peer]) selected[count++] = &Branch(peer);
      ASSERT_TRUE(server->SelectRequestBranches(*model, std::span(selected).first(count)));
      auto unit = sessions.owned[id]->NextUnit();
      ASSERT_TRUE(unit) << (unit ? "" : unit.error());
      ASSERT_EQ(unit->phase, rt::Llm::PromptSession::Phase::kChunk);
      EXPECT_LE(unit->rows, model->settings().prefill_chunk.value);
      rt::Llm::PromptSession* session = sessions.owned[id].get();
      const std::array<rt::PrefillGoOn, 1> callbacks{};
      const auto ran = model->RunPromptWave(std::span(&session, 1), callbacks);
      ASSERT_TRUE(ran) << (ran ? "" : ran.error());
      ASSERT_TRUE(session->last_unit_result());
      ++run.units[id];
      run.rows[id] += unit->rows;
      run.continued_after_departure |= remaining < 4;
      if (!session->done()) return;
      run.heads[id] = session->last();
      ASSERT_EQ(run.heads[id].size(), 262144U);
      ASSERT_TRUE(std::ranges::all_of(run.heads[id], [](float v) { return std::isfinite(v); }));
      EXPECT_EQ(Branch(id).history(), tokens[id]);
      ASSERT_TRUE(session->Finish());
      sessions.owned[id].reset();
      --remaining;
    };
    if (interleaved) {
      while (remaining != 0) {
        for (std::uint32_t id = 0; id < 4; ++id) {
          if (!sessions.owned[id]) continue;
          step(id);
          if (::testing::Test::HasFatalFailure()) return;
        }
      }
    } else {
      for (std::uint32_t id = 0; id < 4; ++id) {
        while (sessions.owned[id]) {
          step(id);
          if (::testing::Test::HasFatalFailure()) return;
        }
      }
    }
    // All prompt work has ended; the departed owners continue together.
    ASSERT_TRUE(Select(4));
    for (std::uint32_t id = 0; id < 4; ++id) {
      EXPECT_EQ(Branch(id).history(), tokens[id]);
      EXPECT_EQ(run.rows[id], tokens[id].size());
    }
    std::array<rt::GenerateOptions, 4> generate;
    std::array<rt::Generation, 4> output;
    std::array<std::unique_ptr<rt::Llm::GenerationSession>, 4> session;
    std::array<rt::Llm::GenerationSession*, 4> work{};
    const auto continued = [&]() -> rt::Status {
      for (std::uint32_t id = 0; id < 4; ++id) {
        generate[id].max_tokens = 5;
        generate[id].stop = false;
        auto began = Branch(id).BeginGeneration(run.heads[id], generate[id], output[id]);
        if (!began) return std::unexpected(began.error());
        session[id] = std::move(*began);
        work[id] = session[id].get();
      }
      for (std::uint32_t step = 0; step < 4; ++step)
        if (auto r = model->RunGenerationWave(work); !r) return r;
      return {};
    }();
    for (std::uint32_t id = 0; id < 4; ++id) {
      if (!session[id]) continue;
      session[id]->Cancel();
      EXPECT_TRUE(session[id]->Finish());
      session[id].reset();
      run.continuation[id] = output[id].tokens;
    }
    ASSERT_TRUE(continued) << (continued ? "" : continued.error());
    // Unequal cache widths must retain the admitted four-owner decode.
    // Passing continuation by silently recomposing four singleton plans is
    // insufficient: exact selected-shape workspace admission pays its padding.
    auto* engine = dynamic_cast<rt::Llm*>(model);
    ASSERT_NE(engine, nullptr);
    // The first joined decode's reads: each owner's end (its prompt and the
    // decode row) in its read class (the step's alignment and the slots' read
    // buckets, execution::ReadCellsFor), the widest one's for every owner
    // under a common read.
    const bool common_read = engine->batching_caps().common_read;
    const auto& slots = engine->runner().slots();
    std::uint64_t widest = 0;
    for (const auto& owner : tokens) widest = std::max<std::uint64_t>(widest, owner.size() + 1);
    bool joined_decode = false;
    engine->runner().plans().ForEach([&](const auto& plan) {
      const auto& shape = plan.key.shape;
      if (shape.phase != llmp::planner::Phase::kDecode || shape.segments.size() != 4) return;
      const auto read = [&](std::uint64_t end) {
        return llmp::execution::ReadCellsFor(end, shape.read_align, slots.read_buckets(),
                                             slots.context(0));
      };
      bool matching = true;
      for (std::size_t owner = 0; owner < tokens.size(); ++owner) {
        const auto cells = read(common_read ? widest : tokens[owner].size() + 1);
        matching &=
            shape.segments[owner].slot == owner && shape.segments[owner].read_cells == cells;
      }
      if (matching) {
        joined_decode = true;
        EXPECT_LE(plan.planned->program->scratch_bytes(), engine->runner().activation_bytes());
      }
    });
    EXPECT_TRUE(joined_decode);
  }
};

TEST_P(Gemma4EnvelopeServingGpu,
       FourOwnersInterleavedPromptsAndDeparturesKeepHeadsAndContinuations) {
  ASSERT_EQ(model->settings().context.value, 8192U);
  ASSERT_EQ(model->settings().prefill_chunk.value, 4096U);
  ASSERT_EQ(model->settings().max_slots.value, 4U);
  ASSERT_EQ(model->branches(), 4U);
  ASSERT_EQ(model->generation_wave_capacity(), 4U);
  // Prompts of different lengths, so owners 0 and 1 depart after the first
  // 4,096-row chunk while owners 2 and 3 continue into the second, with the
  // longest past the sliding layers' ring.
  constexpr std::array<std::uint32_t, 4> lengths{1300, 2900, 4600, 6300};
  std::array<std::vector<std::int32_t>, 4> tokens;
  for (std::uint32_t id = 0; id < 4; ++id) {
    tokens[id].resize(lengths[id]);
    for (std::size_t i = 0; i < tokens[id].size(); ++i)
      tokens[id][i] = prompt[(i + id * 3 + i / 7) % prompt.size()];
  }
  // Eight retained full heads and bounded token metadata.
  HostCopies copies(*this, 8ULL * 262144 * sizeof(float) + (512U << 10U));
  ASSERT_TRUE(copies.funded);
  Run turns;
  RunFourOwners(tokens, true, turns);
  if (HasFatalFailure()) return;
  EXPECT_TRUE(turns.continued_after_departure);
  Run alone;
  RunFourOwners(tokens, false, alone);
  if (HasFatalFailure()) return;
  for (std::uint32_t id = 0; id < 4; ++id) {
    // The same chunks, the same rows, whatever the peers did between them.
    EXPECT_EQ(turns.units[id], alone.units[id]);
    EXPECT_EQ(turns.units[id], (lengths[id] + model->settings().prefill_chunk.value - 1) /
                                   model->settings().prefill_chunk.value);
    EXPECT_EQ(turns.rows[id], lengths[id]);
    EXPECT_EQ(alone.rows[id], lengths[id]);
    ASSERT_EQ(turns.heads[id].size(), alone.heads[id].size());
    EXPECT_EQ(std::memcmp(turns.heads[id].data(), alone.heads[id].data(),
                          turns.heads[id].size() * sizeof(float)),
              0)
        << "owner " << id << ": another head";
    EXPECT_EQ(turns.continuation[id].size(), 5U);
    EXPECT_EQ(turns.continuation[id], alone.continuation[id]) << "owner " << id;
  }
  EXPECT_TRUE(model->violations().empty());
  const auto retired = server->RetireRequestBranches(*model, true);
  ASSERT_TRUE(retired.result);
  ASSERT_TRUE(retired.references_retired);
  std::println(
      "GEMMA4_FOUR_OWNER_PROMPTS profile={} context8192 slots4 chunk={} units={},{},{},{} "
      "exact_heads_continuations owner_departure",
      GetParam(), model->settings().prefill_chunk.value, turns.units[0], turns.units[1],
      turns.units[2], turns.units[3]);
}

// Slice J2 (docs/experiments/m35-j2-gemma4-joined, prereg-j2.json): the
// envelope rule joins prompt chunks in prefill. Quality against llama.cpp on
// the source GGUFs, not agreement with native's own solo prefill (AGENTS.md
// rule 11): at each of 40 positions p of two documents (A and B), the last
// row of the document's first p IDs, prefilled from an empty history alone,
// beside one peer of its length and beside three, is scored against
// llama.cpp's n_ubatch 1 row (the truth). Paired over the same rows, each
// joined arm's statistic minus the solo arm's stays within the reference's
// own deviation from its truth over its other batch geometries (n_ubatch 2
// to 2,048) plus twice a paired bootstrap's standard deviation
// (prereg-j2-v2.json; tests/unit/data/gemma4/joined_rows.json from
// tools/reference/gemma4_joined_golden.sh). v1's absolute bounds are printed. Exact: every
// composition's waves joined, a joined composition rerun is bit-equal, and A's row beside B equals
// A's row beside other content of B's length (no cross-request contamination).
namespace {
struct JoinedTruthRow {
  std::uint32_t position = 0;
  std::int32_t target = 0;
  double target_logprob = 0;
  std::vector<std::pair<std::int32_t, double>> top;
};
struct JoinedTruth {
  std::array<std::vector<std::int32_t>, 2> documents;
  std::array<std::vector<JoinedTruthRow>, 2> rows;
  double near_tie = 0;
  std::size_t topk = 0;
  double mean_nll = 0, p99_nll = 0, mean_topk = 0, p99_topk = 0, hard = 0;
};
std::expected<JoinedTruth, std::string> LoadJoinedTruth(std::string_view golden,
                                                        std::string_view model) {
  const char* data = std::getenv("LLMP_TEST_DATA");  // NOLINT(concurrency-mt-unsafe)
  const std::string path =
      std::string(data != nullptr ? data : "data") + "/gemma4/" + std::string(golden);
  std::ifstream file(path);
  if (!file) return std::unexpected("no joined-prompt golden at " + path);
  const std::string text(std::istreambuf_iterator<char>{file}, {});
  std::printf("golden %s sha256 %s\n", path.c_str(),
              llmp::base::ToHex(llmp::base::Sha256().Update(text).Finish()).c_str());
  auto doc = llmp::base::json::Parse(text);
  if (!doc) return std::unexpected(path + " is not JSON");
  const auto root = doc->root();
  const auto num = [](const auto& v) -> std::optional<double> {
    if (!v) return std::nullopt;
    return v->float64();
  };
  JoinedTruth out;
  const auto tie = num(root.find("near_tie"));
  const auto topk = num(root.find("topk"));
  const auto documents = root.find("documents");
  const auto models = root.find("models");
  const auto entry = models ? models->find(model) : std::nullopt;
  const auto rows = entry ? entry->find("rows") : std::nullopt;
  const auto bounds = entry ? entry->find("bounds") : std::nullopt;
  if (!tie || !topk || !documents || !rows || !bounds)
    return std::unexpected(path + " lacks a field for " + std::string(model));
  out.near_tie = *tie;
  out.topk = static_cast<std::size_t>(*topk);
  for (const auto [key, value] :
       {std::pair{"mean_nll", &out.mean_nll}, std::pair{"p99_nll", &out.p99_nll},
        std::pair{"mean_topk", &out.mean_topk}, std::pair{"p99_topk", &out.p99_topk},
        std::pair{"hard", &out.hard}}) {
    const auto v = num(bounds->find(key));
    if (!v) return std::unexpected(path + ": a malformed bound");
    *value = *v;
  }
  for (std::size_t d = 0; d < 2; ++d) {
    const char* name = d == 0 ? "A" : "B";
    const auto ids = documents->find(name);
    const auto list = rows->find(name);
    if (!ids || !list) return std::unexpected(path + ": no document " + name);
    for (std::size_t i = 0; i < ids->size(); ++i) {
      const auto id = ids->at(i).int64();
      if (!id) return std::unexpected(path + ": a malformed ID");
      out.documents[d].push_back(static_cast<std::int32_t>(*id));
    }
    for (std::size_t i = 0; i < list->size(); ++i) {
      const auto row = list->at(i);
      const auto position = row.find("position");
      const auto target = row.find("target");
      const auto lp = num(row.find("target_logprob"));
      const auto top = row.find("top");
      if (!position || !target || !lp || !top || !position->int64() || !target->int64())
        return std::unexpected(path + ": a malformed row");
      JoinedTruthRow t{.position = static_cast<std::uint32_t>(*position->int64()),
                       .target = static_cast<std::int32_t>(*target->int64()),
                       .target_logprob = *lp,
                       .top = {}};
      for (std::size_t j = 0; j < top->size(); ++j) {
        const auto pair = top->at(j);
        const auto tid = pair.at(0).int64();
        const auto tlp = pair.at(1).float64();
        if (!tid || !tlp) return std::unexpected(path + ": a malformed top entry");
        t.top.emplace_back(static_cast<std::int32_t>(*tid), *tlp);
      }
      if (t.top.size() < out.topk || t.position >= out.documents[d].size() ||
          out.documents[d][t.position] != t.target)
        return std::unexpected(path + ": a row inconsistent with its document");
      out.rows[d].push_back(std::move(t));
    }
  }
  return out;
}

// One arm's rows against the truth (gemma4_joined_golden.py's statistics).
struct JoinedScore {
  std::vector<double> nll, topk, hard_rows;
  std::uint32_t hard = 0;
  void Add(const JoinedTruth& truth, const JoinedTruthRow& want, std::span<const float> row) {
    double top = -INFINITY;
    std::int32_t argmax = 0;
    for (std::size_t v = 0; v < row.size(); ++v)
      if (row[v] > top) {
        top = row[v];
        argmax = static_cast<std::int32_t>(v);
      }
    double total = 0;
    for (const float l : row) total += std::exp(double{l} - top);
    const double shift = top + std::log(total);
    const auto lp = [&](std::int32_t t) {
      return double{row[static_cast<std::size_t>(t)]} - shift;
    };
    nll.push_back(std::abs(lp(want.target) - want.target_logprob));
    double worst = 0;
    for (std::size_t j = 0; j < truth.topk; ++j) {
      const double d = std::abs(lp(want.top[j].first) - want.top[j].second);
      if (!std::isfinite(d)) {
        worst = std::nan("");
        break;
      }
      worst = std::max(worst, d);
    }
    topk.push_back(worst);
    const std::int32_t ref = want.top.front().first;
    if (argmax != ref) {
      const auto at =
          std::ranges::find_if(want.top, [&](const auto& e) { return e.first == argmax; });
      const bool tie = at != want.top.end() &&
                       want.top.front().second - at->second <= truth.near_tie &&
                       lp(argmax) - lp(ref) <= truth.near_tie;
      if (!tie) ++hard;
      hard_rows.push_back(tie ? 0.0 : 1.0);
    } else {
      hard_rows.push_back(0.0);
    }
  }
  static double P99(std::vector<double> v) {
    std::ranges::sort(v);
    const auto i = static_cast<std::size_t>(std::llround(0.99 * static_cast<double>(v.size() - 1)));
    return v[std::min(i, v.size() - 1)];
  }
  static double Mean(const std::vector<double>& v) {
    double s = 0;
    for (const double x : v) s += x / static_cast<double>(v.size());
    return s;
  }
  // Prints the arm's statistics against v1's bounds (prereg-j2.json; withdrawn
  // by prereg-j2-v2.json, so printed only).
  void Report(std::string_view arm, const JoinedTruth& truth) const {
    ASSERT_FALSE(nll.empty()) << arm;
    const double mean_nll = Mean(nll), p99_nll = P99(nll), mean_topk = Mean(topk),
                 p99_topk = P99(topk);
    std::printf(
        "GEMMA4_JOINED_QUALITY %.*s: %zu rows, |nll| mean %.6g p99 %.6g, top-%zu mean %.6g p99 "
        "%.6g, hard %u (v1 bounds %.6g %.6g %.6g %.6g %.0f, printed)\n",
        static_cast<int>(arm.size()), arm.data(), nll.size(), mean_nll, p99_nll, truth.topk,
        mean_topk, p99_topk, hard, truth.mean_nll, truth.p99_nll, truth.mean_topk, truth.p99_topk,
        truth.hard);
  }
  // The five statistics over the rows `pick` names (v1's definitions; hard
  // as a count).
  std::array<double, 5> Over(std::span<const std::size_t> pick) const {
    std::vector<double> n, t;
    double h = 0;
    for (const std::size_t i : pick) {
      n.push_back(nll[i]);
      t.push_back(topk[i]);
      h += hard_rows[i];
    }
    return {Mean(n), P99(n), Mean(t), P99(t), h};
  }
};

// prereg-j2-v2.json's rule: paired over the same rows, X's statistic minus
// the solo arm's stays within the reference's own envelope (the golden's
// bound: its largest deviation from its truth over its other batch
// geometries) plus twice the paired bootstrap's standard deviation.
void GateAgainstSolo(std::string_view arm, const JoinedScore& x, const JoinedScore& solo,
                     const JoinedTruth& truth) {
  ASSERT_EQ(x.nll.size(), solo.nll.size()) << arm;
  ASSERT_EQ(x.hard_rows.size(), x.nll.size()) << arm;
  ASSERT_EQ(solo.hard_rows.size(), solo.nll.size()) << arm;
  const std::size_t n = x.nll.size();
  std::vector<std::size_t> all(n);
  for (std::size_t i = 0; i < n; ++i) all[i] = i;
  const auto point_x = x.Over(all), point_solo = solo.Over(all);
  std::mt19937_64 random(20261106);
  std::uniform_int_distribution<std::size_t> draw(0, n - 1);
  std::array<double, 5> sum{}, square{};
  constexpr int kResamples = 10000;
  std::vector<std::size_t> pick(n);
  for (int r = 0; r < kResamples; ++r) {
    for (auto& i : pick) i = draw(random);
    const auto a = x.Over(pick), b = solo.Over(pick);
    for (std::size_t s = 0; s < 5; ++s) {
      const double d = a[s] - b[s];
      sum[s] += d;
      square[s] += d * d;
    }
  }
  const std::array<double, 5> envelope{truth.mean_nll, truth.p99_nll, truth.mean_topk,
                                       truth.p99_topk, truth.hard};
  constexpr std::array<const char*, 5> names{"mean_nll", "p99_nll", "mean_topk", "p99_topk",
                                             "hard"};
  for (std::size_t s = 0; s < 5; ++s) {
    const double mean = sum[s] / kResamples;
    const double sigma = std::sqrt(std::max(0.0, (square[s] / kResamples) - (mean * mean)));
    const double diff = point_x[s] - point_solo[s];
    const double bound = envelope[s] + (2 * sigma);
    std::printf("GEMMA4_JOINED_V2 %.*s %s: %.6g - %.6g = %.6g <= %.6g + 2 x %.6g = %.6g %s\n",
                static_cast<int>(arm.size()), arm.data(), names[s], point_x[s], point_solo[s], diff,
                envelope[s], sigma, bound, diff <= bound ? "pass" : "FAIL");
    EXPECT_LE(diff, bound) << arm << " " << names[s];
  }
}
}  // namespace

void Gemma4EnvelopeServingGpu::ScoreJoinedPrompts(std::string_view golden) {
  ASSERT_EQ(model->settings().context.value, Context());
  ASSERT_EQ(model->settings().max_slots.value, Slots());
  ASSERT_GT(model->prefill_wave_capacity(), 1U) << "the serving rule prefills prompts alone";
  auto truth = LoadJoinedTruth(golden, TargetName(GetParam()));
  ASSERT_TRUE(truth) << truth.error();
  const auto& docs = truth->documents;
  // Other content of each length: C to H, IDs of the passage's own range
  // (C and D J2's; E to H only beside seven peers, slice J3).
  std::array<std::vector<std::int32_t>, 6> other;
  constexpr std::array<std::size_t, 6> kStride{37, 53, 41, 59, 43, 61};
  for (std::size_t k = 0; k < other.size(); ++k) {
    other[k].resize(docs[0].size());
    other[k][0] = 2;
    const auto& from = docs[(k + 1) % 2];
    for (std::size_t i = 1; i < other[k].size(); ++i)
      other[k][i] = from[(i * kStride[k] + 11 + (k / 2) * 7) % from.size()];
  }
  const bool eight = Slots() >= 8;
  HostCopies copies(*this, (eight ? 24ULL : 8ULL) * 262144 * sizeof(float));
  ASSERT_TRUE(copies.funded);
  // The prompts (each of `length` IDs) prefilled from empty histories, one
  // a branch, in prompt waves of every session whose unit joins the first's;
  // returns each prompt's last row. `joined` counts the joined prompt steps.
  std::uint64_t joined = 0;
  const auto prefill = [&](std::span<const std::vector<std::int32_t>* const> prompts,
                           std::uint32_t length) {
    std::vector<std::vector<float>> last(prompts.size());
    const auto before = model->counts().joined_prefill_steps;
    EXPECT_TRUE(Select(static_cast<std::uint32_t>(prompts.size())));
    std::vector<std::unique_ptr<rt::Llm::PromptSession>> owned(prompts.size());
    for (std::size_t i = 0; i < prompts.size(); ++i) {
      EXPECT_TRUE(Branch(static_cast<std::uint32_t>(i)).Clear());
      auto begun = Branch(static_cast<std::uint32_t>(i))
                       .BeginPrompt(std::span(*prompts[i]).first(length), 0, true);
      EXPECT_TRUE(begun) << (begun ? "" : begun.error());
      if (!begun) return last;
      owned[i] = std::move(*begun);
    }
    for (;;) {
      std::vector<rt::Llm::PromptSession*> active;
      for (auto& s : owned)
        if (!s->done()) active.push_back(s.get());
      if (active.empty()) break;
      bool settled = false;
      for (auto* s : active)
        if (auto unit = s->NextUnit();
            unit && unit->phase != rt::Llm::PromptSession::Phase::kChunk) {
          const auto advanced = s->Advance();
          EXPECT_TRUE(advanced) << (advanced ? "" : advanced.error());
          if (!advanced) return last;
          settled = true;
          break;
        }
      if (settled) continue;
      std::vector<rt::Llm::PromptSession*> wave{active.front()};
      for (std::size_t i = 1; i < active.size(); ++i)
        if (active.front()->CanJoin(*active[i])) wave.push_back(active[i]);
      std::vector<rt::PrefillGoOn> go_on(wave.size());
      const auto ran = model->RunPromptWave(wave, go_on);
      EXPECT_TRUE(ran) << (ran ? "" : ran.error());
      if (!ran) return last;
      for (auto* s : wave) EXPECT_TRUE(s->last_unit_result());
    }
    for (std::size_t i = 0; i < prompts.size(); ++i) {
      last[i] = owned[i]->last();
      EXPECT_EQ(last[i].size(), 262144U);
      EXPECT_TRUE(owned[i]->Finish());
    }
    joined = model->counts().joined_prefill_steps - before;
    return last;
  };
  const std::vector<std::int32_t>* const a = &docs[0];
  const std::vector<std::int32_t>* const b = &docs[1];
  const std::vector<std::int32_t>* const c = &other[0];
  const std::vector<std::int32_t>* const d = &other[1];
  JoinedScore alone, joined2, joined4, joined8;
  std::size_t leaks = 0, unrepeated = 0, unjoined = 0;
  double worst_leak = 0, worst_shift = 0;
  for (std::size_t i = 0; i < truth->rows[0].size(); ++i) {
    const auto& want_a = truth->rows[0][i];
    const auto& want_b = truth->rows[1][i];
    ASSERT_EQ(want_a.position, want_b.position);
    const std::uint32_t p = want_a.position;
    for (std::size_t k = 0; k < 2; ++k) {
      const std::array one{k == 0 ? a : b};
      const auto solo = prefill(one, p);
      if (HasFailure()) return;
      alone.Add(*truth, k == 0 ? want_a : want_b, solo[0]);
      EXPECT_EQ(joined, 0U) << "a lone prompt joined";
    }
    const std::array pair{a, b};
    const auto beside_b = prefill(pair, p);
    if (HasFailure()) return;
    unjoined += joined == 0 ? 1 : 0;
    joined2.Add(*truth, want_a, beside_b[0]);
    joined2.Add(*truth, want_b, beside_b[1]);
    const std::array pair_c{a, c};
    const auto beside_c = prefill(pair_c, p);
    if (HasFailure()) return;
    unjoined += joined == 0 ? 1 : 0;
    if (beside_c[0] != beside_b[0]) {
      ++leaks;
      for (std::size_t v = 0; v < beside_b[0].size(); ++v)
        worst_leak =
            std::max(worst_leak, std::abs(double{beside_b[0][v]} - double{beside_c[0][v]}));
    }
    const auto again = prefill(pair, p);
    if (HasFailure()) return;
    if (again != beside_b) ++unrepeated;
    const std::array four{a, b, c, d};
    const auto beside_three = prefill(four, p);
    if (HasFailure()) return;
    unjoined += joined == 0 ? 1 : 0;
    joined4.Add(*truth, want_a, beside_three[0]);
    joined4.Add(*truth, want_b, beside_three[1]);
    for (std::size_t v = 0; v < beside_b[0].size(); ++v)
      worst_shift =
          std::max(worst_shift, std::abs(double{beside_b[0][v]} - double{beside_three[0][v]}));
    if (eight) {
      const auto& e = other[2];
      const auto& f = other[3];
      const auto& g = other[4];
      const auto& h = other[5];
      const std::array eight_prompts{a, b, c, d, &e, &f, &g, &h};
      const auto beside_seven = prefill(eight_prompts, p);
      if (HasFailure()) return;
      unjoined += joined == 0 ? 1 : 0;
      joined8.Add(*truth, want_a, beside_seven[0]);
      joined8.Add(*truth, want_b, beside_seven[1]);
    }
  }
  alone.Report("alone", *truth);
  joined2.Report("beside one peer", *truth);
  joined4.Report("beside three peers", *truth);
  GateAgainstSolo("beside one peer", joined2, alone, *truth);
  GateAgainstSolo("beside three peers", joined4, alone, *truth);
  if (eight) {
    joined8.Report("beside seven peers", *truth);
    GateAgainstSolo("beside seven peers", joined8, alone, *truth);
  }
  std::printf(
      "GEMMA4_JOINED_EXACT profile=%u positions=%zu unjoined=%zu unrepeated=%zu "
      "content_dependent=%zu worst_content_difference=%.6g; beside one vs three peers (printed, "
      "not gated): worst logit difference %.6g\n",
      GetParam(), truth->rows[0].size(), unjoined, unrepeated, leaks, worst_leak, worst_shift);
  EXPECT_EQ(unjoined, 0U) << "a composition's prompts never joined a prefill step";
  EXPECT_EQ(unrepeated, 0U) << "one joined composition answered two ways";
  EXPECT_EQ(leaks, 0U) << "a prompt's row depends on its peer's content";
  EXPECT_TRUE(model->violations().empty());
  EXPECT_TRUE(server->RetireRequestBranches(*model, true).references_retired);
}

TEST_P(Gemma4EnvelopeServingGpu, JoinedPromptsScoreWithinLlamaCppAndLeakNothing) {
  ScoreJoinedPrompts("joined_rows.json");
}

// The same gate on the short prompts J2's rows leave out (3 to 81 IDs, among
// them the two 7-ID prompts GemmaNativeV1ServingGpu joins into one 14-row
// step): docs/experiments/m35-j2-gemma4-joined/prereg-j2-short.json, golden
// tests/unit/data/gemma4/joined_short_rows.json from
// tools/reference/gemma4_joined_golden.sh run-short and summarize-short.
TEST_P(Gemma4EnvelopeServingGpu, JoinedShortPromptsScoreWithinLlamaCppAndLeakNothing) {
  ScoreJoinedPrompts("joined_short_rows.json");
}

INSTANTIATE_TEST_SUITE_P(ApprovedProfiles, Gemma4EnvelopeServingGpu, ::testing::Values(26U, 31U),
                         [](const auto& info) { return "Gemma" + std::to_string(info.param); });

// Slice J3 (docs/experiments/m35-j3-gemma4-wide, prereg-j3.json): past the
// bounded recipes' domains (context 32,768 and eight slots, the served
// rule's own prompt chunk) owners join. J2's prompt gates there, with an arm
// of eight owners.
class Gemma4WideServingGpu : public Gemma4EnvelopeServingGpu {
 protected:
  std::uint32_t Context() const override { return 32768; }
  std::uint32_t Slots() const override { return 8; }
  std::uint32_t Chunk() const override { return 0; }
};

TEST_P(Gemma4WideServingGpu, JoinedPromptsScoreWithinLlamaCppAndLeakNothing) {
  ScoreJoinedPrompts("joined_rows.json");
}
TEST_P(Gemma4WideServingGpu, JoinedShortPromptsScoreWithinLlamaCppAndLeakNothing) {
  ScoreJoinedPrompts("joined_short_rows.json");
}

INSTANTIATE_TEST_SUITE_P(ApprovedProfiles, Gemma4WideServingGpu, ::testing::Values(26U, 31U),
                         [](const auto& info) { return "Gemma" + std::to_string(info.param); });

// Slice J3's decode gate (prereg-j3.json, rule Q2): eight owners, their
// histories BOS, 2,000 to 19,500 IDs of the other golden document's text
// cycled, and then 640 IDs of golden document A or B, teacher-force the document's next 33 IDs,
// every owner alone and then all eight joined in one generation wave a step (the joined decode at
// long, unequal reads past the 8,192 envelope). The truth is the document's own next ID: each
// decode row's target NLL, paired over the same 256 rows, joined against alone, within the
// joined-prompt golden's own batch-axis movement (its bounds, from llama.cpp's geometries against
// its n_ubatch 1). Exact: owner 0's rows are bit-equal whichever content its
// peers hold at the same lengths. The prompt chunk is the bounded recipe's
// (it sets only how fast the histories fill).
class Gemma4WideDecodeServingGpu : public Gemma4ServingGpu {
 protected:
  std::uint32_t Context() const override { return 32768; }
  std::uint32_t Slots() const override { return 8; }
  std::uint32_t Chunk() const override { return GetParam() == 26 ? 1024 : 256; }
};

TEST_P(Gemma4WideDecodeServingGpu, JoinedDecodesAtLongReadsScoreAsAloneAndLeakNothing) {
  constexpr std::uint32_t kOwners = 8, kTail = 640, kTokens = 33;
  ASSERT_EQ(model->settings().context.value, 32768U);
  ASSERT_EQ(model->settings().max_slots.value, kOwners);
  // The serving rule joins owners (owners_alone would make it one).
  ASSERT_EQ(model->prefill_wave_capacity(), kOwners);
  ASSERT_EQ(model->generation_wave_capacity(), kOwners);
  auto truth = LoadJoinedTruth("joined_rows.json", TargetName(GetParam()));
  ASSERT_TRUE(truth) << truth.error();
  const auto& docs = truth->documents;
  ASSERT_GE(docs[0].size(), kTail + kTokens);
  ASSERT_GE(docs[1].size(), kTail + kTokens);
  // Each owner's prompt for a peer-content variant: BOS, filler, then its
  // document's first kTail IDs; its teacher, the document's next kTokens.
  std::array<std::vector<std::int32_t>, kOwners> teacher;
  const auto prompt = [&](std::uint32_t owner, std::uint32_t variant) {
    const auto& doc = docs[owner % 2];
    // The other document's running text, cycled from an offset of the
    // owner's and variant's (prereg-j3-v2.json: language, not a stride
    // pattern, so the scored tail reads as text; never the scored span).
    const auto& from = docs[(owner + 1) % 2];
    const std::uint32_t filler = 2000 + (2500 * owner);
    std::vector<std::int32_t> out;
    out.reserve(1 + filler + kTail);
    out.push_back(2);
    const std::size_t offset = 1 + (97 * owner) + (389 * variant);
    for (std::size_t i = 0; i < filler; ++i) {
      const std::size_t at = (offset + i) % (from.size() - 1);
      out.push_back(from[1 + at]);
    }
    out.insert(out.end(), doc.begin(), doc.begin() + kTail);
    return out;
  };
  for (std::uint32_t o = 0; o < kOwners; ++o)
    teacher[o].assign(docs[o % 2].begin() + kTail, docs[o % 2].begin() + kTail + kTokens);
  struct Row {
    double target_lp = 0, margin = 0;
    std::int32_t argmax = 0;
    std::string digest;
  };
  using Rows = std::array<std::vector<Row>, kOwners>;
  // Every owner prefilled alone (Branch::Prefill), then its teacher-forced
  // decode, alone (`together` false) or in one wave of all eight.
  const auto run = [&](std::uint32_t variant, bool together, Rows& rows) -> rt::Status {
    if (auto r = Select(kOwners); !r) return r;
    std::array<std::vector<float>, kOwners> last;
    for (std::uint32_t o = 0; o < kOwners; ++o) {
      if (auto r = Branch(o).Clear(); !r) return r;
      // Owner 0's prompt never varies; its peers' content does.
      if (auto r = Branch(o).Prefill(prompt(o, o == 0 ? 0 : variant), last[o]); !r) return r;
      rows[o].clear();
    }
    std::array<rt::GenerateOptions, kOwners> options;
    std::array<rt::Generation, kOwners> output;
    for (std::uint32_t o = 0; o < kOwners; ++o) {
      options[o].max_tokens = kTokens;
      options[o].stop = false;
      options[o].teacher = teacher[o];
      // Row k chose token k: its teacher's token's log probability, its
      // argmax and top-1 margin, and its digest (the exact check).
      options[o].on_logits = [&rows, &teacher, o](std::int32_t, std::span<const float> row) {
        double top = -INFINITY, second = -INFINITY;
        std::int32_t argmax = 0;
        for (std::size_t v = 0; v < row.size(); ++v) {
          const double l = row[v];
          if (l > top) {
            second = top;
            top = l;
            argmax = static_cast<std::int32_t>(v);
          } else if (l > second) {
            second = l;
          }
        }
        double total = 0;
        for (const float l : row) total += std::exp(double{l} - top);
        const double shift = top + std::log(total);
        const std::size_t k = rows[o].size();
        if (k >= teacher[o].size()) return false;
        rows[o].push_back(
            {.target_lp = double{row[static_cast<std::size_t>(teacher[o][k])]} - shift,
             .margin = top - second,
             .argmax = argmax,
             .digest =
                 llmp::base::ToHex(llmp::base::Sha256().Update(std::as_bytes(row)).Finish())});
        return true;
      };
    }
    const auto waves = [&](std::span<const std::uint32_t> owners) -> rt::Status {
      std::array<std::unique_ptr<rt::Llm::GenerationSession>, kOwners> session;
      std::array<rt::Llm::GenerationSession*, kOwners> work{};
      rt::Status status = [&]() -> rt::Status {
        for (std::size_t i = 0; i < owners.size(); ++i) {
          const auto o = owners[i];
          auto began = Branch(o).BeginGeneration(last[o], options[o], output[o]);
          if (!began) return std::unexpected(began.error());
          session[i] = std::move(*began);
          work[i] = session[i].get();
        }
        for (std::uint32_t step = 0; step + 1 < kTokens; ++step)
          if (auto r = model->RunGenerationWave(std::span(work).first(owners.size())); !r) return r;
        return {};
      }();
      for (std::size_t i = 0; i < owners.size(); ++i) {
        if (!session[i]) continue;
        session[i]->Cancel();
        if (auto r = session[i]->Finish(); !r && status) status = r;
        session[i].reset();
      }
      return status;
    };
    if (together) {
      std::array<std::uint32_t, kOwners> all{};
      for (std::uint32_t o = 0; o < kOwners; ++o) all[o] = o;
      if (auto r = waves(all); !r) return r;
    } else {
      for (std::uint32_t o = 0; o < kOwners; ++o) {
        const std::array one{o};
        if (auto r = waves(one); !r) return r;
      }
    }
    for (std::uint32_t o = 0; o < kOwners; ++o) {
      if (output[o].tokens != teacher[o])
        return std::unexpected(std::format("owner {} did not take its teacher's tokens", o));
      if (rows[o].size() != kTokens)
        return std::unexpected(std::format("owner {} scored {} rows", o, rows[o].size()));
    }
    return {};
  };
  Rows alone, joined, swapped;
  const auto waves_before = model->counts().joined_waves;
  ASSERT_TRUE(run(0, false, alone));
  EXPECT_EQ(model->counts().joined_waves, waves_before) << "a lone decode joined";
  ASSERT_TRUE(run(0, true, joined));
  EXPECT_EQ(model->counts().joined_waves, waves_before + kTokens - 1);
  ASSERT_TRUE(run(1, true, swapped));
  // Row 0 is the prefill's (the same alone and joined); rows 1 to 32 decode.
  std::vector<double> nll_alone, nll_joined, moved;
  std::size_t hard = 0, leaks = 0;
  for (std::uint32_t o = 0; o < kOwners; ++o) {
    EXPECT_EQ(alone[o][0].digest, joined[o][0].digest) << "owner " << o << "'s prefill row";
    for (std::uint32_t k = 1; k < kTokens; ++k) {
      const Row& a = alone[o][k];
      const Row& j = joined[o][k];
      nll_alone.push_back(-a.target_lp);
      nll_joined.push_back(-j.target_lp);
      moved.push_back(std::abs(j.target_lp - a.target_lp));
      if (j.argmax != a.argmax && a.margin > truth->near_tie) ++hard;
    }
  }
  for (std::uint32_t k = 0; k < kTokens; ++k)
    if (joined[0][k].digest != swapped[0][k].digest) ++leaks;
  const std::size_t n = moved.size();
  const auto mean = [](const std::vector<double>& v) {
    double s = 0;
    for (const double x : v) s += x / static_cast<double>(v.size());
    return s;
  };
  const auto p99 = [](std::vector<double> v) {
    std::ranges::sort(v);
    return v[static_cast<std::size_t>(std::llround(0.99 * static_cast<double>(v.size() - 1)))];
  };
  // Q2a: the target NLL's paired shift within the golden's mean bound plus
  // twice its paired bootstrap's standard deviation (10,000 resamples).
  std::vector<double> shift(n);
  for (std::size_t i = 0; i < n; ++i) shift[i] = nll_joined[i] - nll_alone[i];
  std::mt19937_64 random(20261114);
  std::uniform_int_distribution<std::size_t> draw(0, n - 1);
  double sum = 0, square = 0;
  constexpr int kResamples = 10000;
  for (int r = 0; r < kResamples; ++r) {
    double s = 0;
    for (std::size_t i = 0; i < n; ++i) s += shift[draw(random)];
    s /= static_cast<double>(n);
    sum += s;
    square += s * s;
  }
  const double boot = sum / kResamples;
  const double sigma = std::sqrt(std::max(0.0, (square / kResamples) - (boot * boot)));
  const double point = mean(shift);
  const double hard_bound = truth->hard * static_cast<double>(n) / 80.0;
  std::printf(
      "GEMMA4_WIDE_DECODE profile=%u rows=%zu nll alone %.6g joined %.6g; shift %.6g <= %.6g + "
      "2 x %.6g = %.6g %s; |moved| mean %.6g <= %.6g %s, p99 %.6g <= %.6g %s; hard %zu <= %.4g "
      "%s; content_dependent=%zu\n",
      GetParam(), n, mean(nll_alone), mean(nll_joined), point, truth->mean_nll, sigma,
      truth->mean_nll + (2 * sigma), point <= truth->mean_nll + (2 * sigma) ? "pass" : "FAIL",
      mean(moved), truth->mean_nll, mean(moved) <= truth->mean_nll ? "pass" : "FAIL", p99(moved),
      truth->p99_nll, p99(moved) <= truth->p99_nll ? "pass" : "FAIL", hard, hard_bound,
      static_cast<double>(hard) <= hard_bound ? "pass" : "FAIL", leaks);
  EXPECT_LE(point, truth->mean_nll + (2 * sigma));
  EXPECT_LE(mean(moved), truth->mean_nll);
  EXPECT_LE(p99(moved), truth->p99_nll);
  EXPECT_LE(static_cast<double>(hard), hard_bound);
  EXPECT_EQ(leaks, 0U) << "owner 0's decode rows depend on its peers' content";
  EXPECT_TRUE(model->violations().empty());
  EXPECT_TRUE(server->RetireRequestBranches(*model, true).references_retired);
}

INSTANTIATE_TEST_SUITE_P(ApprovedProfiles, Gemma4WideDecodeServingGpu, ::testing::Values(26U, 31U),
                         [](const auto& info) { return "Gemma" + std::to_string(info.param); });

// The profile's assistant served as the model's drafter at the envelope: it
// drafts from the target's cache and final-norm features, the target
// verifies, and the drafts it keeps agree with the target's own greedy choice,
// so a wrong assistant (weights, features, borrowed cache or positions)
// keeps none. The generation's tokens are the target's greedy choices; the
// quality of every draft is the verify's.
class Gemma4AssistantServingGpu : public Gemma4EnvelopeServingGpu {
 protected:
  bool Assistant() const override { return true; }
};

TEST_P(Gemma4AssistantServingGpu, PromptDeviceTokenPreservesStateAndContinuation) {
  const auto checked = llmp::test::CheckPromptPublication(
      *server, *model, 262144,
      [&](std::uint32_t slot) { return llmp::test::PromptStateHash(*server, *model, slot); },
      [&] { return model->counts().greedy_tokens; });
  ASSERT_TRUE(checked) << (checked ? "" : checked.error());
}

TEST_P(Gemma4AssistantServingGpu, DraftsFromTheTargetsStateAreVerifiedAndKept) {
  ASSERT_TRUE(model->speculative());
  ASSERT_TRUE(Select(1));
  // A repeating prompt, whose greedy continuation the assistant can follow.
  std::vector<std::int32_t> tokens;
  for (int i = 0; i < 24; ++i) tokens.insert(tokens.end(), prompt.begin(), prompt.end());
  std::vector<float> last;
  ASSERT_TRUE(Branch(0).Prefill(tokens, last));
  rt::GenerateOptions options;
  options.max_tokens = 48;
  options.stop = false;
  rt::Generation speculative;
  ASSERT_TRUE(Branch(0).Generate(last, options, speculative));
  ASSERT_EQ(speculative.tokens.size(), 48U);
  EXPECT_GT(speculative.drafted, 0U);
  EXPECT_GT(speculative.accepted, 0U);
  EXPECT_LE(speculative.accepted, speculative.drafted);
  EXPECT_LT(speculative.steps, 48U);  // verifies of several rows each
  const auto& engine = dynamic_cast<const rt::Llm&>(*model);
  EXPECT_GT(engine.counts().speculative_units, 0U);
  EXPECT_EQ(engine.counts().discarded, 0U);
  EXPECT_TRUE(model->violations().empty());
  // The same prompt again, from a clear slot: the same drafts and tokens.
  ASSERT_TRUE(Branch(0).Clear());
  ASSERT_TRUE(Branch(0).Prefill(tokens, last));
  rt::Generation again;
  ASSERT_TRUE(Branch(0).Generate(last, options, again));
  EXPECT_EQ(again.tokens, speculative.tokens);
  EXPECT_EQ(again.drafted, speculative.drafted);
  EXPECT_EQ(again.accepted, speculative.accepted);
  std::println("GEMMA4_ASSISTANT profile={} drafted={} accepted={} steps={} tokens=48", GetParam(),
               speculative.drafted, speculative.accepted, speculative.steps);
}

INSTANTIATE_TEST_SUITE_P(ApprovedProfiles, Gemma4AssistantServingGpu, ::testing::Values(26U, 31U),
                         [](const auto& info) { return "Gemma" + std::to_string(info.param); });

TEST_P(Gemma4ServingGpu, PinnedPublicationCapacityMatchesServingSlotsNotInputChunkRows) {
  const auto row_bytes = std::uint64_t{262144} * sizeof(float);
  std::uint64_t staging = 0;
  bool output = false;
  for (const auto& [extent, generation] : model->everything().extents) {
    (void)generation;
    auto view = server->node().catalog().Describe(extent);
    ASSERT_TRUE(view);
    if (view->descriptor.memory_class != llmp::catalog::MemoryClass::kStaging) continue;
    EXPECT_EQ(view->state, llmp::catalog::ExtentState::kResident);
    EXPECT_EQ(view->descriptor.recovery, llmp::catalog::Recovery::kPinned);
    staging += view->descriptor.size.value();
    output |= view->descriptor.size.value() == 12 * row_bytes;
  }
  // Outside the bounded envelope (twelve slots) owners join since slice J3:
  // the runner's pinned output staging holds a row a slot (one joined
  // decode step's outputs) and the setup's margin, not a row an input chunk
  // row (16 here); no single extent is twelve rows.
  EXPECT_FALSE(output);
  EXPECT_GE(staging, 12 * row_bytes);
  EXPECT_LT(staging, 16 * row_bytes);
}
// Cohorts of 1 to 12 owners, each owner's seeded sampling replayed. Since
// slice J3 the owners join outside the bounded envelope: a joined decode
// step's arithmetic differs from a lone one's within the model's batch
// sensitivity (Gemma4WideDecodeServingGpu gates its quality), so a seeded
// draw near a boundary may part from the lone run's. What must hold exactly:
// a lone owner replays its lone tokens, and every composition replays its
// own tokens bit for bit.
TEST_P(Gemma4ServingGpu, IndependentScalarCohortsOneTwoFourEightTwelveReplaySeededTokens) {
  EXPECT_EQ(model->generation_wave_capacity(), 12U);
  EXPECT_EQ(model->branches(), 12U);
  EXPECT_GE(server->host_input_bytes(),
            12ULL * 262144 * (2 * sizeof(float) + 2 * sizeof(llmp::execution::SamplingCandidate)));
  HostCopies copies(*this, 13ULL * 262144 * sizeof(float));
  ASSERT_TRUE(copies.funded);
  std::array<rt::GenerateOptions, 12> generate;
  for (std::uint32_t i = 0; i < 12; ++i) {
    generate[i].max_tokens = 4;
    generate[i].stop = false;
    generate[i].sampling = llmp::execution::SamplingParams{.temperature = 0.7F, .top_k = 16};
    generate[i].seed = 2718 + i;
  }
  std::array<std::vector<std::int32_t>, 12> expected, replay;
  std::array<std::vector<float>, 12> frontiers;
  for (const auto count : {1U, 2U, 4U, 8U, 12U}) {
    ASSERT_TRUE(Select(count));
    for (std::uint32_t i = 0; i < count; ++i) {
      ASSERT_TRUE(Branch(i).Clear());
      std::vector<float> last;
      ASSERT_TRUE(Branch(i).Prefill(prompt, last));
      ASSERT_EQ(last.size(), 262144U);
      frontiers[i] = last;
      rt::Generation out;
      auto r = Branch(i).Generate(last, generate[i], out);
      ASSERT_TRUE(r) << (r ? "" : r.error());
      expected[i] = out.tokens;
    }
    for (int pass = 0; pass < 2; ++pass) {
      std::array<rt::Generation, 12> output;
      std::array<std::unique_ptr<rt::Llm::GenerationSession>, 12> session;
      std::array<rt::Llm::GenerationSession*, 12> work{};
      auto exercised = [&]() -> rt::Status {
        for (std::uint32_t i = 0; i < count; ++i) {
          if (auto r = Branch(i).Clear(); !r) return r;
          std::vector<float> last;
          if (auto r = Branch(i).Prefill(prompt, last); !r) return r;
          EXPECT_EQ(last, frontiers[i]);
          auto began = Branch(i).BeginGeneration(last, generate[i], output[i]);
          if (!began) return std::unexpected(began.error());
          session[i] = std::move(*began);
          work[i] = session[i].get();
        }
        for (std::uint32_t step = 0; step < 3; ++step)
          if (auto r = model->RunGenerationWave(std::span(work).first(count)); !r) return r;
        return {};
      }();
      for (std::uint32_t i = 0; i < count; ++i) {
        if (!session[i]) continue;
        session[i]->Cancel();
        EXPECT_TRUE(session[i]->Finish());
        session[i].reset();
        if (pass == 0) {
          replay[i] = output[i].tokens;
          if (count == 1) EXPECT_EQ(output[i].tokens, expected[i]) << "a lone owner";
        } else {
          EXPECT_EQ(output[i].tokens, replay[i]) << count << " owners, owner " << i;
        }
        EXPECT_EQ(Branch(i).history().size(), prompt.size() + 3);
      }
      ASSERT_TRUE(exercised) << (exercised ? "" : exercised.error());
    }
    const auto retired = server->RetireRequestBranches(*model, true);
    ASSERT_TRUE(retired.result);
    ASSERT_TRUE(retired.references_retired);
  }
  EXPECT_GT(model->graphs().replayed, 0U);
  EXPECT_TRUE(model->violations().empty());
}
TEST_P(Gemma4ServingGpu, OwnedSnapshotTurnRollbackSpillAndRestartContinueExactly) {
  ASSERT_TRUE(Select(2));
  std::vector<float> first, peer;
  ASSERT_TRUE(Branch(0).Prefill(prompt, first));
  ASSERT_TRUE(Branch(1).Prefill(prompt, peer));
  ASSERT_TRUE(server->SaveSnapshot(*model));
  rt::GenerateOptions gen;
  gen.max_tokens = 4;
  gen.stop = false;
  // With rows, the host chooses each greedy token; without (from here on),
  // the device does (Llm::DeviceGreedy), to the same tokens.
  std::optional<HostCopies> copies;
  copies.emplace(*this, 4ULL * 262144 * sizeof(float));
  ASSERT_TRUE(copies->funded);
  auto rows = gen;
  rows.keep_logits = true;
  rt::Generation expected, restored;
  ASSERT_TRUE(Branch(0).Generate(first, rows, expected));
  ASSERT_EQ(expected.logits.size(), 4U);
  for (std::size_t i = 0; i < 4; ++i) {
    const auto& row = expected.logits[i];
    EXPECT_EQ(expected.tokens[i], std::max_element(row.begin(), row.end()) - row.begin());
  }
  ASSERT_TRUE(server->RestoreSnapshot(*model));
  const auto& engine = dynamic_cast<const rt::Llm&>(*model);
  const std::uint64_t greedy_before = engine.counts().greedy_tokens;
  ASSERT_TRUE(Branch(0).Generate(first, gen, restored));
  EXPECT_EQ(expected.tokens, restored.tokens);
  // The first is the prompt row's.
  EXPECT_EQ(engine.counts().greedy_tokens - greedy_before, 3U);
  // Peer state survives destination rollback.
  rt::Generation peer_out;
  ASSERT_TRUE(Branch(1).Generate(peer, gen, peer_out));
  EXPECT_EQ(expected.tokens, peer_out.tokens);
  // A prompt checkpoint replaces a later occupied state using its owned
  // logical boundary, not the initialized extent byte count.
  ASSERT_TRUE(Branch(0).Clear());
  std::vector<std::int32_t> conversation(prompt.begin(), prompt.end());
  conversation.push_back(563);
  std::uint32_t reused = 0;
  ASSERT_TRUE(Branch(0).PreparePrompt(conversation, 6, first, reused, {}, nullptr, true));
  EXPECT_EQ(Branch(0).turn_checkpoints(), 1U);
  rt::Generation later;
  ASSERT_TRUE(Branch(0).Generate(first, gen, later));
  std::vector<float> rollback;
  ASSERT_TRUE(Branch(0).PreparePrompt(conversation, 6, rollback, reused));
  EXPECT_EQ(reused, 6U);
  // End leases, spill and keep the exact settled ledger/history.
  auto retired = server->RetireRequestBranches(*model, true);
  ASSERT_TRUE(retired.result);
  ASSERT_TRUE(retired.references_retired);
  ASSERT_TRUE(model->SpillIdle(Branch(0)));
  EXPECT_TRUE(Branch(0).spilled());
  const auto history = Branch(0).history();
  server->Persist(rt::Clock::now() + std::chrono::seconds(30), {});
  // The rows the copies' charge funds go with it, before its server does.
  expected.logits = {};
  copies.reset();
  ASSERT_TRUE(RetireServer());
  server.reset();
  const auto record_path =
      roles.spill / "conversations" / *config.models[0].artifact / rt::kept::RecordFileName(0);
  std::ifstream saved(record_path);
  const std::string text{std::istreambuf_iterator<char>(saved), {}};
  auto record = rt::kept::Decode(text);
  ASSERT_TRUE(record);
  ASSERT_EQ(record->checkpoints.size(), 1U);
  EXPECT_EQ(record->checkpoints[0].position, 6U);
  EXPECT_EQ(record->checkpoints[0].cursor, 6U);
  // Its well-formed, redigested metadata fits the same 256-cell padded
  // state bytes, but contradicts the owned logical checkpoint boundary.
  record->checkpoints[0].cursor = 5;
  std::ofstream(record_path) << rt::kept::Encode(*record);
  const auto peer_record_path = record_path.parent_path() / rt::kept::RecordFileName(1);
  std::ifstream peer_saved(peer_record_path);
  const std::string peer_text{std::istreambuf_iterator<char>(peer_saved), {}};
  auto peer_record = rt::kept::Decode(peer_text);
  ASSERT_TRUE(peer_record);
  ASSERT_EQ(peer_record->cursor, peer_record->tokens.size());
  --peer_record->cursor;
  // A plain Gemma kept conversation also has no speculative pending row.
  std::ofstream(peer_record_path) << rt::kept::Encode(*peer_record);
  ASSERT_TRUE(Start());
  EXPECT_TRUE(Branch(1).history().empty());
  EXPECT_FALSE(Branch(1).spilled());
  EXPECT_EQ(Branch(0).history(), history);
  EXPECT_EQ(Branch(0).turn_checkpoints(), 0U);
  ASSERT_TRUE(Select(1));
  std::vector<float> ignored;
  auto began = Branch(0).BeginPrompt(history, 0, false, true);
  ASSERT_TRUE(began);
  auto r = (*began)->Advance();
  while (r && !(*began)->done()) r = (*began)->Advance();
  const auto finished = (*began)->Finish();
  ASSERT_TRUE(r) << (r ? "" : r.error());
  ASSERT_TRUE(finished);
  EXPECT_EQ(Branch(0).history(), history);
  EXPECT_FALSE(Branch(0).spilled());
  EXPECT_TRUE(server->RetireRequestBranches(*model, true).references_retired);
}
TEST_P(Gemma4ServingGpu, LiteralTeacherForcingAndChatRefusalsUseTheTargetRoute) {
  auto literal = model->EncodeText("Hello, café. 世界");
  ASSERT_TRUE(literal);
  EXPECT_EQ(literal->tokens.front(), 2);
  ASSERT_TRUE(Select(1));
  std::vector<float> last;
  std::size_t at = 1;
  auto scored = Branch(0).ScorePrompt(literal->tokens, last,
                                      [&](std::int32_t id, std::span<const float> row) {
                                        EXPECT_EQ(id, literal->tokens[at++]);
                                        EXPECT_EQ(row.size(), 262144U);
                                        return true;
                                      });
  ASSERT_TRUE(scored) << (scored ? "" : scored.error());
  EXPECT_EQ(at, literal->tokens.size());
  llmp::chat::Conversation c;
  c.messages.push_back({.role = llmp::chat::Role::kUser,
                        .content = "Hello",
                        .reasoning_content = {},
                        .tool_calls = {}});
  model->Defaults(c);
  const auto plain = model->RenderChat(c);
  ASSERT_TRUE(plain) << plain.error();
  c.enable_thinking = true;
  EXPECT_FALSE(model->RenderChat(c));
  c.enable_thinking = false;
  // Declared tools render through the template since Chat Completions tool
  // intake (c7b1b142): the tool's declaration joins the prompt.
  auto tool = llmp::base::json::Parse(R"({"type":"function","function":{"name":"test"}})");
  ASSERT_TRUE(tool);
  c.tools.push_back(tool->root());
  const auto declared = model->RenderChat(c);
  ASSERT_TRUE(declared) << declared.error();
  EXPECT_GT(declared->size(), plain->size());
  EXPECT_NE(model->Detokenize(*declared).find("declaration:test"), std::string::npos);
  EXPECT_TRUE(server->RetireRequestBranches(*model, true).references_retired);
}

TEST_P(Gemma4ServingGpu, ActualPinnedTemplateNativeInterpreterAndRendererAgree) {
  auto artifact = llmp::artifact::Artifact::Open(roles.installed / *config.models[0].artifact);
  ASSERT_TRUE(artifact);
  auto assets = rt::ReadChatAssets(*artifact, config.models[0]);
  ASSERT_TRUE(assets);
  ASSERT_TRUE(assets->chat_template);
  const auto& text = *assets->chat_template;
  auto fixture = llmp::test_support::LoadJson("chat/gemma-26-serving.json");
  const auto root = fixture.root();
  EXPECT_EQ(llmp::base::ToHex(llmp::base::Sha256{}.Update(text).Finish()),
            llmp::test_support::Get(root, "template_sha256").string());
  const auto facts = llmp::chat::TokenFacts::From(model->tokenizer());
  auto native = llmp::chat::ChatTemplate::ForText(text, facts);
  ASSERT_TRUE(native);
  EXPECT_EQ(native->name(), "gemma-4-unsloth");
  EXPECT_EQ(native->how(), llmp::chat::ChatTemplate::How::kNativeByProbe);
  auto program = llmp::chat::jinja::Template::Parse(text);
  ASSERT_TRUE(program);
  const auto cases = llmp::test_support::Get(root, "cases");
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const auto c = cases.at(i);
    SCOPED_TRACE(llmp::test_support::Get(c, "name").string());
    std::deque<llmp::base::json::Document> arguments;
    const auto conversation = llmp::test_support::ConversationFrom(c, &arguments);
    const auto a = native->Render(conversation);
    const auto b = llmp::chat::RenderInterpreted(*program, conversation, facts, std::nullopt);
    // Tool results that follow no assistant call (or outnumber its calls)
    // render upstream, but the shared history contract refuses them for
    // serving, as OpenAI's API does (docs/tool-calls.md). Direct
    // interpretation keeps the pinned source's semantics: when it renders
    // one, it renders the source's bytes.
    const std::string_view name = llmp::test_support::Get(c, "name").string();
    if (name == "orphan-tool" || name == "tool-first" || name == "g3-system-ws" ||
        name == "bools-nulls") {
      EXPECT_FALSE(a);
      if (const auto expected = c.find("sha256"); b && expected)
        EXPECT_EQ(llmp::base::ToHex(llmp::base::Sha256{}.Update(b->text).Finish()),
                  expected->string());
      continue;
    }
    if (name == "chain-tools") {
      // The raw fixture is the source baseline, with Gemma's empty-ID
      // last-match bug; serving renders the resolved association instead
      // (chat_template_test's ServedGemmaRenderingsEqualTransformers).
      ASSERT_TRUE(a) << (a ? "" : a.error().ToString());
      ASSERT_TRUE(b) << (b ? "" : b.error().ToString());
      EXPECT_EQ(llmp::base::ToHex(llmp::base::Sha256{}.Update(b->text).Finish()),
                llmp::test_support::Get(c, "sha256").string());
      std::string resolved = b->text;
      const auto first = resolved.find("response:g{value:");
      ASSERT_NE(first, std::string::npos);
      resolved.replace(first, std::string_view("response:g").size(), "response:f");
      EXPECT_EQ(a->text, resolved);
      auto projected = llmp::chat::ProjectContent(conversation);
      ASSERT_TRUE(projected);
      auto interpreted =
          llmp::chat::RenderInterpreted(*program, *projected, facts, std::nullopt, {}, true);
      ASSERT_TRUE(interpreted) << interpreted.error().ToString();
      EXPECT_EQ(interpreted->text, a->text);
      continue;
    }
    if (const auto expected = c.find("sha256")) {
      ASSERT_TRUE(a) << (a ? "" : a.error().ToString());
      ASSERT_TRUE(b) << (b ? "" : b.error().ToString());
      EXPECT_EQ(a->text, b->text);
      std::vector<llmp::tokenizer::TokenId> native_ids, interpreted_ids;
      EXPECT_TRUE(model->tokenizer().EncodeMarked(a->text, a->specials, {}, native_ids));
      EXPECT_TRUE(model->tokenizer().EncodeMarked(b->text, b->specials, {}, interpreted_ids));
      EXPECT_EQ(native_ids, interpreted_ids);
      EXPECT_FALSE(native_ids.empty());
      if (!native_ids.empty()) EXPECT_EQ(native_ids.front(), 2);
      EXPECT_EQ(llmp::base::ToHex(llmp::base::Sha256{}.Update(a->text).Finish()),
                expected->string());
    } else {
      EXPECT_FALSE(a);
      EXPECT_FALSE(b);
    }
  }
}

TEST_P(Gemma4ServingGpu, MaximumLiteralScoringRowsInterleaveAndResumeWithoutRepeatingScores) {
  ASSERT_TRUE(Select(2));
  rt::GenerateOptions gen;
  gen.max_tokens = 4;
  gen.stop = false;
  gen.seed = 991;
  gen.sampling = llmp::execution::SamplingParams{.temperature = 0.7F, .top_k = 16};
  std::vector<float> last;
  ASSERT_TRUE(Branch(1).Prefill(prompt, last));
  rt::Generation expected;
  ASSERT_TRUE(Branch(1).Generate(last, gen, expected));
  ASSERT_TRUE(Branch(1).Clear());
  ASSERT_TRUE(Branch(1).Prefill(prompt, last));
  rt::Generation output;
  auto peer = Branch(1).BeginGeneration(last, gen, output);
  ASSERT_TRUE(peer);
  std::vector<std::int32_t> tokens(128);
  for (std::size_t i = 0; i < tokens.size(); ++i) tokens[i] = prompt[i % prompt.size()];
  std::size_t at = 1;
  const auto score = [&](std::int32_t id, std::span<const float> row) {
    EXPECT_EQ(id, tokens[at++]);
    EXPECT_EQ(row.size(), 262144U);
    EXPECT_TRUE(llmp::execution::ScoreToken(row, id, 16));
    return true;
  };
  auto scorer = Branch(0).BeginScoringPrompt(tokens, score);
  ASSERT_TRUE(scorer);
  auto exercised = [&]() -> rt::Status {
    while (Branch(0).history().size() < 64) {
      if (auto r = (*scorer)->Advance({}, true); !r) return r;
      if (!(*peer)->done() && Branch(0).history().size() % 16 == 0) {
        const std::array<rt::Llm::GenerationSession*, 1> one{peer->get()};
        if (auto r = model->RunGenerationWave(one); !r) return r;
      }
    }
    (*scorer)->Cancel();
    if (auto r = (*scorer)->Finish(); !r) return r;
    scorer->reset();
    auto resumed = Branch(0).BeginScoringPrompt(tokens, score, true);
    if (!resumed) return std::unexpected(resumed.error());
    *scorer = std::move(*resumed);
    while (!(*scorer)->done())
      if (auto r = (*scorer)->Advance({}, true); !r) return r;
    return {};
  }();
  if (*scorer) {
    (*scorer)->Cancel();
    EXPECT_TRUE((*scorer)->Finish());
  }
  (*peer)->Cancel();
  EXPECT_TRUE((*peer)->Finish());
  EXPECT_TRUE(exercised) << (exercised ? "" : exercised.error());
  EXPECT_EQ(at, tokens.size());
  EXPECT_EQ(Branch(0).history(), tokens);
  EXPECT_EQ(output.tokens, expected.tokens);
  EXPECT_TRUE(server->RetireRequestBranches(*model, true).references_retired);
}

TEST_P(Gemma4ServingGpu, SeededStreamResumesAfterStateSpillWhilePeerContinues) {
  ASSERT_TRUE(Select(2));
  rt::GenerateOptions options;
  options.max_tokens = 6;
  options.stop = false;
  options.seed = 881;
  options.sampling = llmp::execution::SamplingParams{.temperature = 0.7F, .top_k = 16};
  std::vector<float> last;
  ASSERT_TRUE(Branch(0).Prefill(prompt, last));
  rt::Generation expected;
  ASSERT_TRUE(Branch(0).Generate(last, options, expected));
  ASSERT_TRUE(Branch(0).Clear());
  ASSERT_TRUE(Branch(0).Prefill(prompt, last));
  rt::Generation out;
  std::vector<std::int32_t> visible;
  auto streamed = options;
  streamed.on_tokens = [&](std::span<const std::int32_t> ids) {
    visible.insert(visible.end(), ids.begin(), ids.end());
    return true;
  };
  auto paused = Branch(0).BeginGeneration(last, streamed, out);
  ASSERT_TRUE(paused);
  const std::array<rt::Llm::GenerationSession*, 1> one{paused->get()};
  const auto first = model->RunGenerationWave(one);
  (*paused)->Cancel();
  const auto settled = (*paused)->Finish();
  paused->reset();
  ASSERT_TRUE(first);
  ASSERT_TRUE(settled);
  const auto held = Branch(0).history();
  Branch(0).HoldContinuation();
  auto exercised = [&]() -> rt::Status {
    if (auto r = server->RetireRequestBranches(*model, true); !r.result) return r.result;
    if (auto r = model->SpillSetAside(Branch(0)); !r) return r;
    EXPECT_TRUE(Branch(0).spilled());
    if (auto r = Select(2); !r) return r;
    // A different owner progresses while the continuation's KV is absent.
    std::vector<float> peer_last;
    if (auto r = Branch(1).Prefill(prompt, peer_last); !r) return r;
    rt::Generation peer;
    if (auto r = Branch(1).Generate(peer_last, options, peer); !r) return r;
    EXPECT_EQ(peer.tokens, expected.tokens);
    auto restored = Branch(0).BeginPrompt(held, 0, false, true);
    if (!restored) return std::unexpected(restored.error());
    auto result = [&]() -> rt::Status {
      while (!(*restored)->done())
        if (auto r = (*restored)->Advance({}, true); !r) return r;
      return {};
    }();
    if (!result) (*restored)->Cancel();
    const auto finished = (*restored)->Finish();
    if (!result) return result;
    if (!finished) return finished;
    EXPECT_TRUE((*restored)->last().empty());
    auto resumed = Branch(0).ResumeGeneration((*restored)->last(), streamed, out);
    if (!resumed) return std::unexpected(resumed.error());
    const std::array<rt::Llm::GenerationSession*, 1> again{resumed->get()};
    auto continued = [&]() -> rt::Status {
      while (!(*resumed)->done())
        if (auto r = model->RunGenerationWave(again); !r) return r;
      return {};
    }();
    if (!continued) (*resumed)->Cancel();
    const auto ended = (*resumed)->Finish();
    return continued ? ended : continued;
  }();
  Branch(0).ReleaseContinuation();
  EXPECT_TRUE(exercised) << (exercised ? "" : exercised.error());
  EXPECT_EQ(out.tokens, expected.tokens);
  EXPECT_EQ(visible, expected.tokens);
  EXPECT_TRUE(server->RetireRequestBranches(*model, true).references_retired);
}

TEST_P(Gemma4ServingGpu, LargeTopKSamplingCapacityIsFundedAndRetiresOnEveryClose) {
  ASSERT_TRUE(Select(2));
  std::vector<float> last;
  ASSERT_TRUE(Branch(0).Prefill(prompt, last));
  for (const auto top_k : {200000U, 262143U}) {
    ASSERT_TRUE(Branch(0).Clear());
    ASSERT_TRUE(Branch(0).Prefill(prompt, last));
    rt::GenerateOptions options;
    options.max_tokens = 2;
    options.stop = false;
    options.sampling = llmp::execution::SamplingParams{.temperature = 0.7F, .top_k = top_k};
    options.seed = 456;
    rt::Generation out;
    auto opened = Branch(0).BeginGeneration(last, options, out);
    ASSERT_TRUE(opened);
    const auto bytes = 2ULL * 262144 * sizeof(llmp::execution::SamplingCandidate);
    EXPECT_EQ(Branch(0).sampling_scratch_bytes(), bytes);
    const std::array<rt::Llm::GenerationSession*, 1> one{opened->get()};
    const auto ran = model->RunGenerationWave(one);
    (*opened)->Cancel();
    const auto finished = (*opened)->Finish();
    EXPECT_TRUE(ran);
    EXPECT_TRUE(finished);
    EXPECT_EQ(Branch(0).sampling_scratch_bytes(), 0U);
    EXPECT_EQ(Branch(1).sampling_scratch_bytes(), 0U);
    // Cancellation after first sampling retires the same fixed capacity.
    ASSERT_TRUE(Branch(0).Clear());
    ASSERT_TRUE(Branch(0).Prefill(prompt, last));
    auto cancelled = Branch(0).BeginGeneration(last, options, out);
    ASSERT_TRUE(cancelled);
    EXPECT_EQ(Branch(0).sampling_scratch_bytes(), bytes);
    (*cancelled)->Cancel();
    EXPECT_TRUE((*cancelled)->Finish());
    EXPECT_EQ(Branch(0).sampling_scratch_bytes(), 0U);
    // Invalid first-row arithmetic is rejected after prepare reserved its
    // capacity; failed Begin must retire it without changing the KV ledger.
    auto bad = last;
    bad[0] = std::numeric_limits<float>::quiet_NaN();
    const auto history = Branch(0).history();
    EXPECT_FALSE(Branch(0).BeginGeneration(bad, options, out));
    EXPECT_EQ(Branch(0).sampling_scratch_bytes(), 0U);
    EXPECT_EQ(Branch(0).history(), history);
  }
  EXPECT_GE(server->host_input_bytes(),
            12ULL * 262144 * (2 * sizeof(float) + 2 * sizeof(llmp::execution::SamplingCandidate)));
  EXPECT_TRUE(server->RetireRequestBranches(*model, true).references_retired);
}

TEST_P(Gemma4ServingGpu, CompleteLikelihoodRowsScoreWithinLlamaCppAndStopAtPrefix) {
  ASSERT_TRUE(Select(2));
  HostCopies copies(*this, 6ULL * 262144 * sizeof(float));
  ASSERT_TRUE(copies.funded);
  std::array<std::vector<float>, 6> rows;
  for (std::size_t i = 0; i < prompt.size(); ++i)
    ASSERT_TRUE(Branch(1).Prefill(std::span(prompt).subspan(i, 1), rows[i]));
  const auto peer_history = Branch(1).history();
  const auto peer_bytes = model->ResidentStateBytes(Branch(1));
  // Quality against llama.cpp on the source GGUF, not agreement between
  // native's two paths (AGENTS.md rule 11; slice X2): each row, scored in
  // the chunk and as a one-token frontier, within the reference's range
  // over its batch geometries (n_ubatch 1-6, the axis crossed here) widened
  // by kMargin, its top 16 holding one geometry's argmax
  // (docs/experiments/m35-x2-likelihood-rows/prereg.json; the golden from
  // tools/reference/gemma4_likelihood_golden.sh).
  constexpr double kMargin = 0.65;
  const auto truth = LikelihoodTruth(TargetName(GetParam()));
  ASSERT_TRUE(truth) << truth.error();
  ASSERT_EQ(truth->size(), prompt.size() - 1);
  const auto within_truth = [&](std::size_t r, std::span<const float> logits, const char* path) {
    const auto scored = llmp::execution::ScoreToken(logits, prompt[r + 1], 16);
    ASSERT_TRUE(scored);
    const TruthRow& t = (*truth)[r];
    ASSERT_EQ(t.target, prompt[r + 1]);
    EXPECT_GE(scored->logprob, t.min - kMargin) << path << " row " << r;
    EXPECT_LE(scored->logprob, t.max + kMargin) << path << " row " << r;
    EXPECT_TRUE(std::ranges::any_of(
        scored->top,
        [&](const auto& c) { return std::ranges::find(t.argmax, c.id) != t.argmax.end(); }))
        << path << " row " << r;
  };
  for (std::size_t r = 0; r + 1 < prompt.size(); ++r)
    within_truth(r, rows[r], "one-token frontier");
  std::size_t at = 1;
  bool stop_at_three = true;
  const auto check_row = [&](std::int32_t id, std::span<const float> row) {
    EXPECT_EQ(id, prompt[at]);
    EXPECT_EQ(row.size(), rows[at - 1].size());
    within_truth(at - 1, row, "scored row");
    return ++at < 4 || !stop_at_three;
  };
  rt::PrefillRun run;
  std::vector<float> stopped;
  const auto score = Branch(0).ScorePrompt(prompt, stopped, check_row, {}, &run);
  ASSERT_TRUE(score);
  EXPECT_EQ(at, 4U);
  EXPECT_EQ(run.published, 3U);
  EXPECT_EQ(run.end, prompt.size());
  EXPECT_TRUE(run.stopped);
  EXPECT_TRUE(stopped.empty());
  EXPECT_EQ(Branch(0).history(), peer_history);
  stop_at_three = false;
  auto resumed = Branch(0).BeginScoringPrompt(prompt, check_row, true);
  ASSERT_TRUE(resumed);
  while (!(*resumed)->done()) ASSERT_TRUE((*resumed)->Advance());
  ASSERT_TRUE((*resumed)->Finish());
  EXPECT_EQ(at, prompt.size());
  EXPECT_EQ((*resumed)->run().published, prompt.size() - 1);
  EXPECT_EQ((*resumed)->run().chunks, 0U);
  EXPECT_FALSE((*resumed)->last().empty());
  EXPECT_EQ(Branch(0).history(), peer_history);
  EXPECT_EQ(Branch(1).history(), peer_history);
  EXPECT_EQ(model->ResidentStateBytes(Branch(1)), peer_bytes);
  std::vector<float> full_last;
  ASSERT_TRUE(Branch(1).Clear());
  ASSERT_TRUE(Branch(1).Prefill(prompt, full_last));
  const auto actual_last = llmp::execution::ScoreToken((*resumed)->last(), prompt.back(), 16);
  const auto expected_last = llmp::execution::ScoreToken(full_last, prompt.back(), 16);
  ASSERT_TRUE(actual_last);
  ASSERT_TRUE(expected_last);
  ASSERT_FALSE(actual_last->top.empty());
  ASSERT_FALSE(expected_last->top.empty());
  EXPECT_EQ(actual_last->top[0].id, expected_last->top[0].id);
  EXPECT_NEAR(actual_last->logprob, expected_last->logprob, 0.05);
  EXPECT_TRUE(server->RetireRequestBranches(*model, true).references_retired);
}

TEST_P(Gemma4ServingGpu, CallbackStopPublishesCompletedPeerAndReleasesEachSampler) {
  ASSERT_TRUE(Select(2));
  rt::GenerateOptions options;
  options.max_tokens = 4;
  options.stop = false;
  options.seed = 883;
  options.sampling = llmp::execution::SamplingParams{.temperature = 0.7F, .top_k = 16};
  std::vector<float> baseline;
  ASSERT_TRUE(Branch(1).Prefill(prompt, baseline));
  rt::Generation expected;
  ASSERT_TRUE(Branch(1).Generate(baseline, options, expected));
  ASSERT_TRUE(Branch(1).Clear());
  // The schedule (a joined first wave, since slice J3 at twelve slots, then
  // the peer alone), run twice: the second run's tokens equal the first's
  // bit for bit (an exact check at a fixed composition), and the peer's
  // first token, from its prefill, equals the lone run's.
  std::array<std::array<rt::Generation, 2>, 2> outputs;
  std::array<std::vector<std::int32_t>, 2> seen;
  for (std::size_t run = 0; run < 2; ++run) {
    for (std::uint32_t slot = 0; slot < 2; ++slot) ASSERT_TRUE(Branch(slot).Clear());
    auto& output = outputs[run];
    auto& visible = seen[run];
    std::array<std::vector<float>, 2> last;
    std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> sessions;
    auto stopping = options;
    stopping.on_tokens = [&](std::span<const std::int32_t> ids) {
      visible.insert(visible.end(), ids.begin(), ids.end());
      return visible.size() < 2;
    };
    const auto exercised = [&]() -> rt::Status {
      for (std::uint32_t slot = 0; slot < 2; ++slot) {
        if (auto r = Branch(slot).Prefill(prompt, last[slot]); !r) return r;
        auto began =
            Branch(slot).BeginGeneration(last[slot], slot == 0 ? stopping : options, output[slot]);
        if (!began) return std::unexpected(began.error());
        sessions[slot] = std::move(*began);
      }
      std::array<rt::Llm::GenerationSession*, 2> work{sessions[0].get(), sessions[1].get()};
      if (auto r = model->RunGenerationWave(work); !r) return r;
      EXPECT_TRUE(sessions[0]->done());
      EXPECT_EQ(output[0].tokens.size(), 2U);
      // History publishes only when this completed session is finished.
      EXPECT_EQ(Branch(0).history().size(), prompt.size());
      const std::array<rt::Llm::GenerationSession*, 1> peer{sessions[1].get()};
      while (!sessions[1]->done())
        if (auto r = model->RunGenerationWave(peer); !r) return r;
      return {};
    }();
    for (auto& session : sessions)
      if (session) {
        session->Cancel();
        EXPECT_TRUE(session->Finish());
      }
    EXPECT_TRUE(exercised) << (exercised ? "" : exercised.error());
    EXPECT_EQ(Branch(0).history().size(), prompt.size() + 1);
    EXPECT_EQ(visible, output[0].tokens);
    ASSERT_EQ(output[1].tokens.size(), expected.tokens.size());
    EXPECT_EQ(output[1].tokens.front(), expected.tokens.front());
    EXPECT_EQ(Branch(0).sampling_scratch_bytes(), 0U);
    EXPECT_EQ(Branch(1).sampling_scratch_bytes(), 0U);
  }
  EXPECT_EQ(outputs[1][0].tokens, outputs[0][0].tokens);
  EXPECT_EQ(outputs[1][1].tokens, outputs[0][1].tokens);
  EXPECT_TRUE(server->RetireRequestBranches(*model, true).references_retired);
}

TEST_P(Gemma4ServingGpu, CrossVariantKeptTagIsRejectedBeforeAdoptionWhilePeerRestores) {
  LLMP_SKIP_UNLESS_PUBLISHED(OtherName(GetParam()));
  ASSERT_TRUE(Select(2));
  std::vector<float> first, peer;
  ASSERT_TRUE(Branch(0).Prefill(prompt, first));
  ASSERT_TRUE(Branch(1).Prefill(prompt, peer));
  rt::GenerateOptions options;
  options.max_tokens = 4;
  options.stop = false;
  rt::Generation expected;
  ASSERT_TRUE(Branch(1).Generate(peer, options, expected));
  ASSERT_TRUE(Branch(1).Clear());
  ASSERT_TRUE(Branch(1).Prefill(prompt, peer));
  const auto peer_history = Branch(1).history();
  const auto layout = model->KeptLayout();
  ASSERT_FALSE(layout.empty());
  const auto retired = server->RetireRequestBranches(*model, true);
  ASSERT_TRUE(retired.result);
  ASSERT_TRUE(retired.references_retired);
  ASSERT_TRUE(model->SpillIdle(Branch(0)));
  ASSERT_TRUE(model->SpillIdle(Branch(1)));
  server->Persist(rt::Clock::now() + std::chrono::seconds(30), {});
  ASSERT_TRUE(RetireServer());
  server.reset();
  const auto path =
      roles.spill / "conversations" / *config.models[0].artifact / rt::kept::RecordFileName(0);
  std::ifstream input(path);
  auto record = rt::kept::Decode(std::string{std::istreambuf_iterator<char>(input), {}});
  ASSERT_TRUE(record);
  ASSERT_EQ(record->identity.layout, layout);
  // The other profile's real kept identity, taken from a server of its own
  // started on the same settings.
  const auto other = OtherProfileLayout();
  ASSERT_FALSE(other.empty());
  ASSERT_NE(other, layout);
  record->identity.layout = other;
  std::ofstream(path) << rt::kept::Encode(*record);
  ASSERT_TRUE(Start());
  EXPECT_TRUE(Branch(0).history().empty());
  EXPECT_FALSE(Branch(0).spilled());
  EXPECT_EQ(Branch(1).history(), peer_history);
  EXPECT_EQ(model->KeptLayout(), layout);
  ASSERT_TRUE(Select(2));
  auto restoring = Branch(1).BeginPrompt(peer_history, 0, false, true);
  ASSERT_TRUE(restoring);
  const auto restored = [&]() -> rt::Status {
    while (!(*restoring)->done())
      if (auto r = (*restoring)->Advance(); !r) return r;
    return {};
  }();
  if (!restored) (*restoring)->Cancel();
  const auto finished = (*restoring)->Finish();
  EXPECT_EQ((*restoring)->reused(), peer_history.size());
  restoring->reset();
  ASSERT_TRUE(restored) << (restored ? "" : restored.error());
  ASSERT_TRUE(finished) << (finished ? "" : finished.error());
  rt::Generation actual;
  ASSERT_TRUE(Branch(1).Generate(peer, options, actual));
  EXPECT_EQ(actual.tokens, expected.tokens);
  EXPECT_TRUE(server->RetireRequestBranches(*model, true).references_retired);
}

TEST_P(Gemma4ServingGpu, CapacityRefusalPreservesCompletedPrefixAndPeerProgress) {
  ASSERT_TRUE(Select(2));
  // The profiles have different KV row widths: these completed boundaries
  // each require new state extents for the next scalar decode.
  const std::uint32_t boundary = GetParam() == 26 ? 512 : 256;
  std::vector<std::int32_t> long_prompt(boundary);
  const auto through = model->StateBytesThrough(boundary);
  const auto past = model->StateBytesThrough(boundary + 1);
  ASSERT_TRUE(through && past);
  ASSERT_GT(*past, *through + (16U << 20U));
  for (std::size_t i = 0; i < long_prompt.size(); ++i) long_prompt[i] = prompt[i % prompt.size()];
  std::array<std::vector<float>, 2> last;
  ASSERT_TRUE(Branch(0).Prefill(long_prompt, last[0]));
  ASSERT_TRUE(Branch(1).Prefill(prompt, last[1]));
  rt::GenerateOptions options;
  options.max_tokens = 3;
  options.stop = false;
  options.seed = 909;
  options.sampling = llmp::execution::SamplingParams{.temperature = 0.7F, .top_k = 16};
  rt::Generation peer_expected;
  ASSERT_TRUE(Branch(1).Generate(last[1], options, peer_expected));
  ASSERT_TRUE(Branch(1).Clear());
  ASSERT_TRUE(Branch(1).Prefill(prompt, last[1]));
  const auto bytes = model->ResidentStateBytes(Branch(0));
  std::array<rt::Generation, 2> output;
  std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> sessions;
  const auto exercised = [&]() -> rt::Status {
    for (std::uint32_t slot = 0; slot < 2; ++slot) {
      auto began = Branch(slot).BeginGeneration(last[slot], options, output[slot]);
      if (!began) return std::unexpected(began.error());
      sessions[slot] = std::move(*began);
    }
    std::array<rt::Llm::GenerationSession*, 2> work{sessions[0].get(), sessions[1].get()};
    std::vector<llmp::memory::ReclaimCandidate> candidates;
    model->ReclaimCandidates(0, true, candidates);
    for (const auto& c : candidates) {
      if (c.kind == llmp::memory::ReclaimKind::kGraph) {
        model->Reclaim(c.kind, c.id);
      }
    }
    // Host charges first fill the plan floor the fixed memory already
    // holds (PagedNode::SetHostFloor) and only then the budget: a charge of
    // the free bytes leaves the floor's unused part free (about 130 MiB on
    // GB10, room for the growth). Charge until at most 16 MiB stay free.
    constexpr std::uint64_t kLeft = 16U << 20U;
    std::uint64_t pressure = 0;
    for (int round = 0; round < 4; ++round) {
      const auto available = server->node().FreeBytes();
      if (!available) {
        server->node().UnchargeHost(pressure);
        return std::unexpected(available.error());
      }
      if (*available <= kLeft) break;
      if (!server->node().ChargeHost(*available - kLeft, false)) {
        server->node().UnchargeHost(pressure);
        return std::unexpected("test pressure refused");
      }
      pressure += *available - kLeft;
    }
    if (const auto left = server->node().FreeBytes(); !left || *left > kLeft) {
      server->node().UnchargeHost(pressure);
      return std::unexpected("test pressure left more than 16 MiB free");
    }
    const auto pressured = model->RunGenerationWave(work, true);
    server->node().UnchargeHost(pressure);
    if (!pressured) return pressured;
    EXPECT_TRUE(sessions[0]->refused());
    EXPECT_FALSE(sessions[0]->done());
    EXPECT_EQ(Branch(0).history(), long_prompt);
    EXPECT_EQ(model->ResidentStateBytes(Branch(0)), bytes);
    EXPECT_EQ(output[1].tokens.size(), 2U);
    while (!sessions[0]->done() || !sessions[1]->done()) {
      std::array<rt::Llm::GenerationSession*, 2> active{};
      std::size_t count = 0;
      for (const auto& session : sessions)
        if (!session->done()) active[count++] = session.get();
      if (auto r = model->RunGenerationWave(std::span(active).first(count), true); !r) return r;
    }
    return {};
  }();
  for (auto& session : sessions)
    if (session) {
      session->Cancel();
      EXPECT_TRUE(session->Finish());
    }
  EXPECT_TRUE(exercised) << (exercised ? "" : exercised.error());
  // The same schedule replayed without pressure (the peer's first step
  // alone, then both joined, as the refusal left it) gives both owners'
  // tokens bit for bit. Since slice J3 the owners join here (twelve slots),
  // so a joined step's seeded draw is compared with the same composition's,
  // not a lone run's (rule 11: an exact check at a fixed composition).
  std::array<rt::Generation, 2> replayed;
  {
    std::array<std::unique_ptr<rt::Llm::GenerationSession>, 2> again;
    const auto replay = [&]() -> rt::Status {
      for (std::uint32_t slot = 0; slot < 2; ++slot) {
        if (auto r = Branch(slot).Clear(); !r) return r;
        if (auto r = Branch(slot).Prefill(slot == 0 ? std::span<const std::int32_t>(long_prompt)
                                                    : std::span<const std::int32_t>(prompt),
                                          last[slot]);
            !r)
          return r;
      }
      for (std::uint32_t slot = 0; slot < 2; ++slot) {
        auto began = Branch(slot).BeginGeneration(last[slot], options, replayed[slot]);
        if (!began) return std::unexpected(began.error());
        again[slot] = std::move(*began);
      }
      std::array<rt::Llm::GenerationSession*, 1> peer{again[1].get()};
      if (auto r = model->RunGenerationWave(peer, true); !r) return r;
      while (!again[0]->done() || !again[1]->done()) {
        std::array<rt::Llm::GenerationSession*, 2> active{};
        std::size_t count = 0;
        for (const auto& session : again)
          if (!session->done()) active[count++] = session.get();
        if (auto r = model->RunGenerationWave(std::span(active).first(count), true); !r) return r;
      }
      return {};
    }();
    for (auto& session : again)
      if (session) {
        session->Cancel();
        EXPECT_TRUE(session->Finish());
      }
    EXPECT_TRUE(replay) << (replay ? "" : replay.error());
  }
  EXPECT_EQ(output[1].tokens, replayed[1].tokens);
  EXPECT_EQ(output[0].tokens, replayed[0].tokens);
  // The peer's first two tokens come from lone steps in both runs.
  ASSERT_GE(output[1].tokens.size(), 2U);
  ASSERT_GE(peer_expected.tokens.size(), 2U);
  EXPECT_TRUE(std::ranges::equal(std::span(output[1].tokens).first(2),
                                 std::span(peer_expected.tokens).first(2)));
  EXPECT_EQ(Branch(0).sampling_scratch_bytes(), 0U);
  EXPECT_EQ(Branch(1).sampling_scratch_bytes(), 0U);
  EXPECT_TRUE(server->RetireRequestBranches(*model, true).references_retired);
}

TEST_P(Gemma4ServingGpu, PausedGenerationSurvivesOppositeProfileSwitchAndOwnedOutput) {
  LLMP_SKIP_UNLESS_PUBLISHED(OtherName(GetParam()));
  auto opposite = config.models[0];
  opposite.name = "other";
  opposite.artifact = Published(OtherName(GetParam()));
  if (opposite.artifact->empty()) GTEST_FAIL() << "no published v1 " << OtherName(GetParam());
  ASSERT_TRUE(RetireServer());
  server.reset();
  opposite.overrides["max_slots"] = std::int64_t{2};
  config.models.push_back(opposite);
  ASSERT_TRUE(Start());
  auto* other = dynamic_cast<rt::Llm*>(server->Find("other"));
  ASSERT_NE(other, nullptr);
  EXPECT_NE(model->KeptLayout(), other->KeptLayout());
  ASSERT_TRUE(Select(1));
  rt::GenerateOptions options;
  options.max_tokens = 6;
  options.stop = false;
  options.seed = 1909;
  options.sampling = llmp::execution::SamplingParams{.temperature = 0.7F, .top_k = 16};
  std::vector<float> last;
  ASSERT_TRUE(Branch(0).Prefill(prompt, last));
  rt::Generation expected;
  ASSERT_TRUE(Branch(0).Generate(last, options, expected));
  ASSERT_TRUE(Branch(0).Clear());
  ASSERT_TRUE(Branch(0).Prefill(prompt, last));
  rt::Generation output;
  std::vector<std::int32_t> visible;
  auto streamed = options;
  streamed.on_tokens = [&](std::span<const std::int32_t> tokens) {
    visible.insert(visible.end(), tokens.begin(), tokens.end());
    return true;
  };
  auto paused = Branch(0).BeginGeneration(last, streamed, output);
  ASSERT_TRUE(paused);
  const std::array<rt::Llm::GenerationSession*, 1> one{paused->get()};
  const auto ran = model->RunGenerationWave(one);
  (*paused)->Cancel();
  const auto ended = (*paused)->Finish();
  paused->reset();
  ASSERT_TRUE(ran);
  ASSERT_TRUE(ended);
  const auto held = Branch(0).history();
  Branch(0).HoldContinuation();
  const auto exercised = [&]() -> rt::Status {
    const auto retired = server->RetireRequestBranches(*model, true);
    if (!retired.result) return retired.result;
    if (!retired.references_retired) return std::unexpected("references remain unproven");
    rt::SwapParts outgoing;
    if (auto r = server->Activate(*other, outgoing); !r) return r;
    if (auto r = server->FinishSwap(outgoing); !r) return r;
    auto other_branch = other->branch(0);
    if (!other_branch) return std::unexpected(other_branch.error());
    const std::array<rt::Llm::Branch*, 1> selected{*other_branch};
    if (auto r = server->SelectRequestBranches(*other, selected); !r) return r;
    std::vector<float> other_last;
    if (auto r = (*other_branch)->Prefill(prompt, other_last); !r) return r;
    rt::Generation other_output;
    if (auto r = (*other_branch)->Generate(other_last, options, other_output); !r) return r;
    const auto other_retired = server->RetireRequestBranches(*other, true);
    if (!other_retired.result) return other_retired.result;
    if (!other_retired.references_retired) return std::unexpected("opposite references unproven");
    rt::SwapParts incoming;
    if (auto r = server->Activate(*model, incoming); !r) return r;
    if (auto r = server->FinishSwap(incoming); !r) return r;
    if (auto r = Select(1); !r) return r;
    auto prompt_session = Branch(0).BeginPrompt(held, 0, false, true);
    if (!prompt_session) return std::unexpected(prompt_session.error());
    auto restored = [&]() -> rt::Status {
      while (!(*prompt_session)->done())
        if (auto r = (*prompt_session)->Advance({}, true); !r) return r;
      return {};
    }();
    if (!restored) (*prompt_session)->Cancel();
    const auto finished = (*prompt_session)->Finish();
    if (!restored) return restored;
    if (!finished) return finished;
    auto resumed = Branch(0).ResumeGeneration((*prompt_session)->last(), streamed, output);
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
  Branch(0).ReleaseContinuation();
  EXPECT_TRUE(exercised) << (exercised ? "" : exercised.error());
  EXPECT_EQ(output.tokens, expected.tokens);
  EXPECT_EQ(visible, expected.tokens);
  EXPECT_TRUE(server->RetireRequestBranches(*model, true).references_retired);
}

INSTANTIATE_TEST_SUITE_P(ApprovedProfiles, Gemma4ServingGpu, ::testing::Values(26U, 31U),
                         [](const auto& info) { return "Gemma" + std::to_string(info.param); });

// Slice J3 (per-layer unbounded rule): Gemma 4 E4B and E2B join owners outside
// the 8,192-context / 4-slot bounded envelope in both prefill and decode while
// keeping their 512-row prompt chunk and leaking nothing across joined owners.
class Gemma4PerLayerWideServingGpu : public Gemma4ServingGpu {
 protected:
  const char* ArtifactName() const override {
    return GetParam() == 2 ? "gemma4-e2b-q8_0" : "gemma4-e4b-q8_0";
  }
  std::uint32_t Context() const override { return 16384; }
  std::uint32_t Slots() const override { return 6; }
  std::uint32_t Chunk() const override { return 0; }
};

TEST_P(Gemma4PerLayerWideServingGpu, JoinsOwnersBeyondEightKAndFourSlots) {
  constexpr std::uint32_t kOwners = 6, kTokens = 16;
  ASSERT_EQ(model->settings().context.value, 16384U);
  ASSERT_EQ(model->settings().max_slots.value, kOwners);
  ASSERT_EQ(model->settings().prefill_chunk.value, 512U);
  // The unbounded per-layer rule joins owners (owners_alone would make it 1).
  ASSERT_EQ(model->prefill_wave_capacity(), kOwners);
  ASSERT_EQ(model->generation_wave_capacity(), kOwners);

  const auto run = [&](std::uint32_t variant, std::string& owner0_prefill_digest,
                       std::vector<std::int32_t>& owner0_tokens,
                       std::vector<std::string>& owner0_digests) -> rt::Status {
    if (auto r = Select(kOwners); !r) return r;
    std::array<std::vector<std::int32_t>, kOwners> prompts;
    std::array<std::unique_ptr<rt::Llm::PromptSession>, kOwners> prompt_sessions;
    for (std::uint32_t o = 0; o < kOwners; ++o) {
      if (auto r = Branch(o).Clear(); !r) return r;
      const std::uint32_t len = 24 + (o * 8);
      prompts[o].reserve(len);
      prompts[o].push_back(2);  // BOS
      const std::int32_t base =
          o == 0 ? 100 : static_cast<std::int32_t>(500 + (variant * 200) + (o * 31));
      for (std::uint32_t i = 1; i < len; ++i)
        prompts[o].push_back(base + static_cast<std::int32_t>(i));
      auto began = Branch(o).BeginPrompt(prompts[o]);
      if (!began) return std::unexpected(began.error());
      prompt_sessions[o] = std::move(*began);
    }
    // Join all six owners in one prefill wave via RunPromptWave.
    rt::Status prefill_status = [&]() -> rt::Status {
      bool saw_six_owner_wave = false;
      for (;;) {
        std::vector<rt::Llm::PromptSession*> active;
        for (auto& s : prompt_sessions)
          if (!s->done()) active.push_back(s.get());
        if (active.empty()) break;
        bool settled = false;
        for (auto* s : active) {
          auto unit = s->NextUnit();
          if (!unit) return std::unexpected(unit.error());
          if (unit->phase != rt::Llm::PromptSession::Phase::kChunk) {
            if (auto r = s->Advance(); !r) return r;
            settled = true;
            break;
          }
        }
        if (settled) continue;
        std::vector<rt::Llm::PromptSession*> wave{active.front()};
        for (std::size_t i = 1; i < active.size(); ++i)
          if (active.front()->CanJoin(*active[i])) wave.push_back(active[i]);
        if (wave.size() == kOwners) saw_six_owner_wave = true;
        std::vector<rt::PrefillGoOn> go_on(wave.size());
        if (auto r = model->RunPromptWave(wave, go_on); !r) return r;
        for (auto* s : wave)
          if (!s->last_unit_result()) return std::unexpected(s->last_unit_result().error());
      }
      if (!saw_six_owner_wave) {
        return std::unexpected("expected a 6-owner joined prefill wave");
      }
      return {};
    }();
    std::array<std::vector<float>, kOwners> last;
    for (std::uint32_t o = 0; o < kOwners; ++o) {
      if (!prompt_sessions[o]) continue;
      if (prefill_status) last[o] = prompt_sessions[o]->last();
      if (auto r = prompt_sessions[o]->Finish(); !r && prefill_status) prefill_status = r;
      prompt_sessions[o].reset();
    }
    if (!prefill_status) return prefill_status;
    owner0_prefill_digest =
        llmp::base::ToHex(llmp::base::Sha256().Update(std::as_bytes(std::span(last[0]))).Finish());

    std::array<rt::GenerateOptions, kOwners> options;
    std::array<rt::Generation, kOwners> output;
    owner0_digests.clear();
    for (std::uint32_t o = 0; o < kOwners; ++o) {
      options[o].max_tokens = kTokens;
      options[o].stop = false;
      if (o == 0) {
        options[o].on_logits = [&owner0_digests](std::int32_t, std::span<const float> row) {
          owner0_digests.push_back(
              llmp::base::ToHex(llmp::base::Sha256().Update(std::as_bytes(row)).Finish()));
          return true;
        };
      }
    }
    std::array<std::unique_ptr<rt::Llm::GenerationSession>, kOwners> session;
    std::array<rt::Llm::GenerationSession*, kOwners> work{};
    rt::Status status = [&]() -> rt::Status {
      for (std::uint32_t o = 0; o < kOwners; ++o) {
        auto began = Branch(o).BeginGeneration(last[o], options[o], output[o]);
        if (!began) return std::unexpected(began.error());
        session[o] = std::move(*began);
        work[o] = session[o].get();
      }
      for (std::uint32_t step = 0; step + 1 < kTokens; ++step)
        if (auto r = model->RunGenerationWave(work); !r) return r;
      return {};
    }();
    for (std::uint32_t o = 0; o < kOwners; ++o) {
      if (!session[o]) continue;
      session[o]->Cancel();
      if (auto r = session[o]->Finish(); !r && status) status = r;
      session[o].reset();
    }
    if (!status) return status;
    for (std::uint32_t o = 0; o < kOwners; ++o) {
      if (output[o].tokens.size() != kTokens) {
        return std::unexpected(std::format("owner {} produced {} tokens, want {}", o,
                                           output[o].tokens.size(), kTokens));
      }
    }
    owner0_tokens = output[0].tokens;
    return {};
  };

  std::string prefill_a, prefill_b;
  std::vector<std::int32_t> tokens_a, tokens_b;
  std::vector<std::string> digests_a, digests_b;
  ASSERT_TRUE(run(0, prefill_a, tokens_a, digests_a));
  ASSERT_TRUE(run(1, prefill_b, tokens_b, digests_b));
  EXPECT_EQ(prefill_a, prefill_b);
  EXPECT_EQ(tokens_a.size(), kTokens);
  EXPECT_EQ(tokens_a, tokens_b);
  EXPECT_EQ(digests_a, digests_b);

  // Confirm that genuine 6-owner joined prefill and decode plans executed
  // (not silent singleton fallback).
  auto* engine = dynamic_cast<rt::Llm*>(model);
  ASSERT_NE(engine, nullptr);
  bool joined_prefill = false, joined_decode = false;
  engine->runner().plans().ForEach([&](const auto& plan) {
    const auto& shape = plan.key.shape;
    if (shape.segments.size() != kOwners) return;
    if (shape.phase == llmp::planner::Phase::kPrefill) joined_prefill = true;
    if (shape.phase == llmp::planner::Phase::kDecode) joined_decode = true;
  });
  EXPECT_TRUE(joined_prefill);
  EXPECT_TRUE(joined_decode);
}

INSTANTIATE_TEST_SUITE_P(PerLayerWide, Gemma4PerLayerWideServingGpu, ::testing::Values(4U, 2U),
                         [](const auto& info) {
                           return info.param == 2 ? std::string("Gemma4E2B")
                                                  : std::string("Gemma4E4B");
                         });
