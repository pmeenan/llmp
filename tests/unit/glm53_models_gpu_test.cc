// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GLM-5.3-Flash EXL3 (`glm5_next`) and DFlash2 drafter served on the shared
// component engine (label `models`, `models-large` via model_groups.json):
//
// - Plain target load (Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw, FP8 KV): verifies
//   0 missing numerical qualifications and 0 unqualified numerical candidates,
//   finite logits across the full 154,880 vocabulary, and greedy generation
//   sanity.
// - DFlash2 speculative decode (incoai/GLM-5.3-Flash-DFlash2): verifies
//   0 / 0 missing/unqualified numerical qualifications, active block drafting,
//   and greedy token parity against plain decode.
//
// Skips cleanly with GTEST_SKIP() when the staged GLM-5.3 v1 artifacts are
// absent from the configured artifact store.

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "base/json.h"
#include "runtime/serving.h"
#include "tokenizer/tokenizer.h"
#include "v1_frozen.h"

namespace {

namespace rt = llmp::runtime;
namespace cfg = llmp::config;
namespace fs = std::filesystem;

constexpr std::string_view kDefaultTargetId =
    "33ab64b14f1b30b874836a58ab29a0024327d6eaf878f225372d33c52a00f476";
constexpr std::string_view kDefaultDrafterPrefix = "6bcdc19a";
constexpr std::uint32_t kVocab = 154880;
constexpr std::uint32_t kContext = 16384;
constexpr std::uint32_t kPrefillChunk = 8192;
constexpr std::uint32_t kGreedySteps = 16;

// Deterministic natural-language prompt tokenized by the GLM-5.3 artifact's own
// tokenizer so greedy continuations are well-conditioned rather than arbitrary IDs.
constexpr std::string_view kPromptText =
    "The Euclidean algorithm computes the greatest common divisor of two positive integers in "
    "C++23 as follows:\n\n```cpp\n";

fs::path ArtifactStore() {
  if (const char* env = std::getenv("LLMP_TEST_GLM53_STORE");  // NOLINT(concurrency-mt-unsafe)
      env != nullptr && env[0] != '\0')
    return fs::path(env);
  return fs::path(llmp::test_support::V1Store());
}

std::string TargetId() {
  if (const char* env = std::getenv("LLMP_TEST_GLM53_TARGET");  // NOLINT(concurrency-mt-unsafe)
      env != nullptr && env[0] != '\0')
    return std::string(env);
  return std::string(kDefaultTargetId);
}

std::optional<std::string> FindDrafterId(const fs::path& store) {
  if (const char* env = std::getenv("LLMP_TEST_GLM53_DRAFTER");  // NOLINT(concurrency-mt-unsafe)
      env != nullptr && env[0] != '\0') {
    std::error_code ec;
    if (fs::is_directory(store / env, ec)) return std::string(env);
    return std::nullopt;
  }
  std::error_code ec;
  if (!fs::is_directory(store, ec)) return std::nullopt;
  std::vector<std::string> matches;
  for (const auto& entry : fs::directory_iterator(store, ec)) {
    if (!entry.is_directory(ec)) continue;
    const std::string name = entry.path().filename().string();
    if (name.size() == 64 && name.starts_with(kDefaultDrafterPrefix)) matches.push_back(name);
  }
  if (matches.empty()) return std::nullopt;
  std::ranges::sort(matches);
  return matches.front();
}

bool FiniteLogits(const std::vector<float>& row, std::size_t width = kVocab) {
  return row.size() == width && std::ranges::all_of(row, [](float v) { return std::isfinite(v); });
}

class Glm53ModelsGpu : public ::testing::Test {
 protected:
  struct Lifetime {
    cfg::NodeConfig config;
    cfg::RuntimeRoles roles;
    rt::ServingOptions options;
    std::unique_ptr<rt::Server> server;
  };

  std::unique_ptr<Lifetime> life = std::make_unique<Lifetime>();
  rt::Llm* model = nullptr;
  fs::path store;
  std::string target_id;
  fs::path scratch;
  std::FILE* log = nullptr;
  bool retirement_failed = false;

  void SetUp() override {
    store = ArtifactStore();
    target_id = TargetId();
    std::error_code ec;
    if (!fs::is_directory(store / target_id, ec)) {
      GTEST_SKIP() << "model absent: published v1 GLM-5.3-Flash EXL3 artifact " << target_id
                   << " absent from " << store;
    }
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    fs::create_directories(root, ec);
    ASSERT_FALSE(ec);
    std::string tmpl = (root / "glm53-models-XXXXXX").string();
    ASSERT_NE(mkdtemp(tmpl.data()), nullptr);
    scratch = tmpl;
    life->roles.installed = store;
    life->roles.spill = scratch / "spill";
    life->roles.state = scratch / "state";
    for (const auto& path : {life->roles.spill, life->roles.state}) {
      ASSERT_TRUE(fs::create_directory(path));
      ASSERT_EQ(chmod(path.c_str(), 0700), 0);
    }
    log = std::tmpfile();
    ASSERT_NE(log, nullptr);
  }

  rt::Status StartServer(std::optional<std::string_view> drafter_id) {
    life->config.models.clear();
    cfg::ModelEntry entry;
    entry.name = "glm53";
    entry.artifact = target_id;
    if (drafter_id) entry.drafter = std::string(*drafter_id);
    entry.overrides["context"] = std::int64_t{kContext};
    entry.overrides["prefill_chunk"] = std::int64_t{kPrefillChunk};
    entry.overrides["max_slots"] = std::int64_t{1};
    entry.overrides["kv_cache_encoding"] = std::string("fp8");
    life->config.models.push_back(std::move(entry));
    life->options = {};
    life->server = std::make_unique<rt::Server>(life->config, life->roles, life->options, log);
    if (auto r = life->server->Start(true); !r) return r;
    model = dynamic_cast<rt::Llm*>(life->server->Find("glm53"));
    if (model == nullptr) return std::unexpected("configured GLM-5.3 model missing");
    rt::SwapParts parts;
    if (auto r = life->server->Activate(*model, parts); !r) return r;
    auto branch = model->branch(0);
    if (!branch) return std::unexpected(branch.error());
    std::array<rt::Llm::Branch*, 1> branches{*branch};
    return life->server->SelectRequestBranches(*model, branches);
  }

  void VerifyZeroMissingQualifications() const {
    ASSERT_NE(model, nullptr);
    const std::string report_text = model->plan_report();
    ASSERT_FALSE(report_text.empty());
    auto report = llmp::base::json::Parse(report_text);
    ASSERT_TRUE(report.has_value()) << report_text;
    const auto root = report->root();
    const auto missing = root.find("max_missing_numerical_qualifications");
    const auto unqualified = root.find("max_unqualified_numerical_candidates");
    ASSERT_TRUE(missing.has_value()) << report_text;
    ASSERT_TRUE(unqualified.has_value()) << report_text;
    EXPECT_EQ(missing->int64(), 0) << report_text;
    EXPECT_EQ(unqualified->int64(), 0) << report_text;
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
    if (log != nullptr) (void)std::fclose(log);
    if (!scratch.empty()) {
      std::error_code ec;
      fs::remove_all(scratch, ec);
    }
  }
};

TEST_F(Glm53ModelsGpu, PlainLoadZeroMissingQualificationsAndGreedySanity) {
  auto started = StartServer(std::nullopt);
  ASSERT_TRUE(started) << started.error();
  auto branch = model->branch(0);
  ASSERT_TRUE(branch) << branch.error();

  std::vector<std::int32_t> prompt_tokens;
  auto encoded = model->tokenizer().Encode(kPromptText, {}, prompt_tokens);
  ASSERT_TRUE(encoded) << encoded.error().ToString();
  ASSERT_FALSE(prompt_tokens.empty());

  std::vector<float> last;
  std::uint32_t reused = 0;
  auto prefilled = (*branch)->PreparePrompt(prompt_tokens, 0, last, reused);
  ASSERT_TRUE(prefilled) << prefilled.error();
  EXPECT_TRUE(FiniteLogits(last)) << "last logit row size=" << last.size();

  rt::GenerateOptions gen_opts;
  gen_opts.max_tokens = kGreedySteps;
  gen_opts.stop = false;
  rt::Generation out;
  auto generated = (*branch)->Generate(last, gen_opts, out);
  ASSERT_TRUE(generated) << generated.error();
  ASSERT_EQ(out.tokens.size(), kGreedySteps);
  for (const std::int32_t tok : out.tokens) {
    EXPECT_GE(tok, 0);
    EXPECT_LT(tok, static_cast<std::int32_t>(kVocab));
  }
  VerifyZeroMissingQualifications();
}

TEST_F(Glm53ModelsGpu, DFlash2LoadZeroMissingQualificationsAndGreedyParity) {
  const auto drafter_id = FindDrafterId(store);
  if (!drafter_id) {
    GTEST_SKIP() << "model absent: published v1 GLM-5.3 DFlash2 artifact (" << kDefaultDrafterPrefix
                 << "*) absent from " << store;
  }

  // Arm A: plain greedy decode baseline.
  std::vector<std::int32_t> prompt_tokens;
  std::vector<std::int32_t> plain_tokens;
  {
    auto started = StartServer(std::nullopt);
    ASSERT_TRUE(started) << started.error();
    auto encoded = model->tokenizer().Encode(kPromptText, {}, prompt_tokens);
    ASSERT_TRUE(encoded) << encoded.error().ToString();
    ASSERT_FALSE(prompt_tokens.empty());
    auto branch = model->branch(0);
    ASSERT_TRUE(branch) << branch.error();
    std::vector<float> last;
    std::uint32_t reused = 0;
    auto prefilled = (*branch)->PreparePrompt(prompt_tokens, 0, last, reused);
    ASSERT_TRUE(prefilled) << prefilled.error();
    rt::GenerateOptions gen_opts;
    gen_opts.max_tokens = kGreedySteps;
    gen_opts.stop = false;
    rt::Generation out;
    auto generated = (*branch)->Generate(last, gen_opts, out);
    ASSERT_TRUE(generated) << generated.error();
    ASSERT_EQ(out.tokens.size(), kGreedySteps);
    VerifyZeroMissingQualifications();
    plain_tokens = std::move(out.tokens);
    auto retired = Retire();
    ASSERT_TRUE(retired) << retired.error();
  }

  // Arm B: DFlash2 speculative decode on the same prompt.
  {
    auto started = StartServer(*drafter_id);
    ASSERT_TRUE(started) << started.error();
    auto branch = model->branch(0);
    ASSERT_TRUE(branch) << branch.error();
    std::vector<float> last;
    std::uint32_t reused = 0;
    auto prefilled = (*branch)->PreparePrompt(prompt_tokens, 0, last, reused);
    ASSERT_TRUE(prefilled) << prefilled.error();
    EXPECT_TRUE(FiniteLogits(last)) << "last logit row size=" << last.size();
    rt::GenerateOptions gen_opts;
    gen_opts.max_tokens = kGreedySteps;
    gen_opts.stop = false;
    rt::Generation out;
    auto generated = (*branch)->Generate(last, gen_opts, out);
    ASSERT_TRUE(generated) << generated.error();
    ASSERT_EQ(out.tokens.size(), kGreedySteps);
    EXPECT_GT(out.drafted, 0U) << "DFlash2 drafter did not propose any tokens";
    EXPECT_EQ(out.tokens, plain_tokens) << "DFlash2 speculative greedy decode diverged from plain";
    VerifyZeroMissingQualifications();
  }
}

}  // namespace
