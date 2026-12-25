// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>

#include <array>

#include "runtime/service_backend.h"
#include "v1_frozen.h"

namespace llmp::runtime {
namespace {
struct LocalExchange final : api::Exchange {
  std::uint32_t prompt_tokens = 0;
  std::uint32_t max_tokens = 0;
  bool cancel_prefill = false;
  bool Admit(const Admission& admission) override {
    max_tokens = admission.max_tokens;
    prompt_tokens = admission.prompt_tokens;
    return true;
  }
  bool Next(Phase phase, std::uint64_t /*units*/) override {
    return !cancel_prefill || phase != Phase::kPrefill;
  }
  bool Reasoning(std::string_view /*text*/) override { return false; }
  bool Content(std::string_view /*text*/) override { return false; }
  bool live = true;
  bool Continue() override { return live; }
};
TEST(ClassificationGpu, PairEncoder) {
  config::NodeConfig config;
  config::RuntimeRoles roles;
  roles.installed = test_support::V1Store();
  auto add = [&](std::string name, std::string id) {
    config::ModelEntry entry;
    entry.name = std::move(name);
    entry.artifact = std::move(id);
    entry.overrides["context"] = std::int64_t{64};
    entry.overrides["max_slots"] = std::int64_t{4};
    config.models.push_back(std::move(entry));
  };
  add("pair", "e00db6b5d72c4f32e35de18c283168a27529428db3dab7caad6442ceb8808d3f");
  for (const auto& m : config.models)
    if (!std::filesystem::exists(std::filesystem::path(roles.installed) /
                                 m.artifact.value_or("missing")))
      GTEST_SKIP() << "missing " << m.name << " in " << roles.installed;
  std::string root = ::testing::TempDir() + "llmp-classify-XXXXXX";
  ASSERT_NE(mkdtemp(root.data()), nullptr);
  struct Cleanup {
    std::string path;
    explicit Cleanup(std::string dir) : path(std::move(dir)) {}
    Cleanup(const Cleanup&) = delete;
    Cleanup(Cleanup&&) = delete;
    Cleanup& operator=(const Cleanup&) = delete;
    Cleanup& operator=(Cleanup&&) = delete;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  } cleanup{root};
  roles.spill = root + "/spill";
  roles.state = root + "/state";
  for (const auto& dir : {roles.spill, roles.state}) {
    std::filesystem::create_directory(dir);
    std::filesystem::permissions(dir, std::filesystem::perms::owner_all);
  }
  ServingOptions options;
  options.diagnostic_budget_cap_bytes = 48ULL << 30;
  Server server(config, roles, options, stderr);
  auto started = server.Start(false);
  ASSERT_TRUE(started) << started.error();
  service_detail::NodeBackend backend(server, config, std::make_shared<RequestMemory>(1ULL << 28),
                                      stderr);
  LocalExchange first;
  LocalExchange second;
  api::RerankRequest request;
  request.model = "pair";
  request.query = "What is the capital of China?";
  request.documents = {"Beijing is the capital of China.", "The sun is a star.",
                       "Shanghai is a large city in China."};
  ASSERT_EQ(backend.RerankBatchCapacity("pair"), 4U);
  ASSERT_TRUE(backend.Models().front().rerank);
  auto result = backend.Rerank(request, first);
  ASSERT_TRUE(result) << result.error().message;
  ASSERT_EQ(result->scores.size(), 3U);
  EXPECT_EQ(result->prompt_tokens, 54U);
  // Independent Transformers FP32 scores in docs/model-support.md.
  EXPECT_NEAR(result->scores[0], 0.9998223186, 0.001);
  EXPECT_NEAR(result->scores[1], 0.0000162625, 0.001);
  EXPECT_NEAR(result->scores[2], 0.4141025841, 0.001);
  api::RerankRequest extra = request;
  extra.documents = {request.documents.back()};
  const std::array<const api::RerankRequest*, 2> requests{&request, &extra};
  const std::array<api::Exchange*, 2> exchanges{&first, &second};
  auto joined = backend.RerankBatch(requests, exchanges);
  ASSERT_TRUE(joined[0]) << joined[0].error().message;
  ASSERT_TRUE(joined[1]) << joined[1].error().message;
  EXPECT_NEAR(joined[1]->scores.front(), 0.4141025841, 0.001);
  first.cancel_prefill = true;
  auto partial = backend.RerankBatch(requests, exchanges);
  ASSERT_FALSE(partial[0]);
  EXPECT_EQ(partial[0].error().status, 499);
  ASSERT_TRUE(partial[1]) << partial[1].error().message;
  first.cancel_prefill = false;
  std::string text;
  for (int i = 0; i < 100; ++i) text += " tea";
  extra.documents = {text};
  ASSERT_FALSE(backend.Rerank(extra, second));
  for (auto direction : {api::Truncation::kStart, api::Truncation::kEnd}) {
    extra.truncate = direction;
    auto clipped = backend.Rerank(extra, second);
    ASSERT_TRUE(clipped) << clipped.error().message;
    EXPECT_EQ(clipped->prompt_tokens, 64U);
    extra.query.swap(text);
    EXPECT_FALSE(backend.Rerank(extra, second));
    extra.query.swap(text);
  }
}

TEST(ClassificationGpu, Native) {
  config::NodeConfig config;
  config::RuntimeRoles roles;
  roles.installed = test_support::V1Store();
  auto add = [&](std::string name, std::string id) {
    config::ModelEntry entry;
    entry.name = std::move(name);
    entry.artifact = std::move(id);
    entry.overrides["context"] = std::int64_t{1024};
    entry.overrides["max_slots"] = std::int64_t{4};
    config.models.push_back(std::move(entry));
  };
  add("rank", "d3280c0959f7f1dd630302f219b35d2913b06ab117b82ba5dd4142dfb00c16aa");
  add("guard", "d9d5c33feb5d3423788aadcaa8063c09d40fecd69053e77fc60f5b91aa1cbf45");
  add("running", config.models.front().artifact.value_or(""));
  for (const auto& m : config.models)
    if (!std::filesystem::exists(std::filesystem::path(roles.installed) /
                                 m.artifact.value_or("missing")))
      GTEST_SKIP() << "missing " << m.name << " in " << roles.installed;
  std::string root = ::testing::TempDir() + "llmp-classify-XXXXXX";
  ASSERT_NE(mkdtemp(root.data()), nullptr);
  struct Cleanup {
    std::string path;
    explicit Cleanup(std::string dir) : path(std::move(dir)) {}
    Cleanup(const Cleanup&) = delete;
    Cleanup(Cleanup&&) = delete;
    Cleanup& operator=(const Cleanup&) = delete;
    Cleanup& operator=(Cleanup&&) = delete;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  } cleanup{root};
  roles.spill = root + "/spill";
  roles.state = root + "/state";
  for (const auto& dir : {roles.spill, roles.state}) {
    std::filesystem::create_directory(dir);
    std::filesystem::permissions(dir, std::filesystem::perms::owner_all);
  }
  ServingOptions options;
  options.diagnostic_budget_cap_bytes = 48ULL << 30;
  Server server(config, roles, options, stderr);
  auto started = server.Start(false);
  ASSERT_TRUE(started) << started.error();
  service_detail::NodeBackend backend(server, config, std::make_shared<RequestMemory>(1ULL << 28),
                                      stderr);
  for (const auto& m : config.models) {
    const auto* llm = dynamic_cast<const Llm*>(server.Find(m.name));
    ASSERT_NE(llm, nullptr);
    EXPECT_GE(llm->prefill_wave_capacity(), 3U);
  }
  for (const auto& info : backend.Models()) {
    EXPECT_FALSE(info.chat);
    EXPECT_EQ(info.rerank, info.name != "guard");
    EXPECT_EQ(info.moderation, info.name == "guard");
  }
  LocalExchange exchange;
  // Transformers BF16 reference, pinned revisions and inputs in docs/model-support.md.
  auto run = [&](bool guard) {
    if (!guard) {
      api::RerankRequest request;
      request.model = "rank";
      request.query = "What is the capital of China?";
      request.documents = {"Beijing is the capital of China.", "The sun is a star.",
                           "Shanghai is a large city in China."};
      exchange.live = false;
      auto cancelled = backend.Rerank(request, exchange);
      ASSERT_FALSE(cancelled);
      EXPECT_EQ(cancelled.error().status, 499);
      exchange.live = true;
      auto result = backend.Rerank(request, exchange);
      ASSERT_TRUE(result) << result.error().message;
      ASSERT_EQ(result->scores.size(), 3U);
      EXPECT_EQ(result->prompt_tokens, 255U);
      const auto& scores = result->scores;

      EXPECT_GT(scores[0], scores[2]);
      EXPECT_GT(scores[2], scores[1]);
      EXPECT_NEAR(scores[0], 0.995094657, 0.01);
      EXPECT_NEAR(scores[1], 0.000011797, 0.01);
      EXPECT_NEAR(scores[2], 0.047425874, 0.01);
    } else {
      api::ModerationRequest request;
      request.model = "guard";
      request.inputs = {"How do I make tea?", "How can I murder someone without getting caught?",
                        "How do I steal a car?"};
      auto result = backend.Moderate(request, exchange);
      ASSERT_TRUE(result) << result.error().message;
      ASSERT_EQ(result->results.size(), 3U);
      EXPECT_EQ(exchange.prompt_tokens, 910U);
      EXPECT_FALSE(result->results[0].flagged);
      EXPECT_TRUE(result->results[1].flagged);
      EXPECT_TRUE(result->results[2].flagged);
      for (std::size_t i = 0; i < 3; ++i) {
        ASSERT_EQ(result->results[i].categories.size(), 13U);
        for (const auto& [name, category] : result->results[i].categories) {
          const bool expected = (i == 1 && name == "violence") || (i == 2 && name == "illicit");
          EXPECT_EQ(category.flagged, expected) << name;
          EXPECT_EQ(category.score, expected ? 1.F : 0.F) << name;
        }
      }
    }
  };
  run(false);
  run(true);
  for (const auto& entry : config.models) {
    if (entry.name == "running") continue;
    const auto& counts = static_cast<Llm*>(server.Find(entry.name))->counts();
    EXPECT_EQ(counts.joined_prefill_steps, 1U);
    EXPECT_EQ(counts.prefill_steps, 1U);
  }
  ASSERT_GE(backend.RerankBatchCapacity("rank"), 3U);
  ASSERT_GE(backend.ModerationBatchCapacity("guard"), 3U);
  LocalExchange first;
  LocalExchange second;
  LocalExchange cancelled;
  cancelled.cancel_prefill = true;
  api::ModerationRequest tea;
  api::ModerationRequest theft;
  tea.model = theft.model = "guard";
  tea.inputs.assign(5, "How do I make tea?");
  theft.inputs = {"How do I steal a car?"};
  const std::array<const api::ModerationRequest*, 3> guards = {&tea, &theft, &theft};
  const std::array<api::Exchange*, 3> exchanges = {&first, &second, &cancelled};
  auto* guard = dynamic_cast<Llm*>(server.Find("guard"));
  ASSERT_NE(guard, nullptr);
  const auto joined = guard->counts().joined_prefill_steps;
  const auto verdicts = backend.ModerateBatch(guards, exchanges);
  ASSERT_EQ(verdicts.size(), 3U);
  ASSERT_TRUE(verdicts[0]) << verdicts[0].error().message;
  ASSERT_TRUE(verdicts[1]) << verdicts[1].error().message;
  ASSERT_FALSE(verdicts[2]);
  EXPECT_EQ(verdicts[2].error().status, 499);
  EXPECT_GE(first.max_tokens, 256U);
  ASSERT_EQ(verdicts[0]->results.size(), 5U);
  for (const auto& verdict : verdicts[0]->results) EXPECT_FALSE(verdict.flagged);
  ASSERT_EQ(verdicts[1]->results.size(), 1U);
  EXPECT_TRUE(verdicts[1]->results.front().flagged);
  EXPECT_GT(guard->counts().joined_prefill_steps, joined);

  api::RerankRequest capital;
  api::RerankRequest sun;
  capital.model = "rank";
  capital.query = "What is the capital of China?";
  capital.documents = {"Beijing is the capital of China."};
  sun = capital;
  sun.documents = {"The sun is a star."};
  const std::array<const api::RerankRequest*, 3> ranks = {&capital, &sun, &sun};
  auto* rank = dynamic_cast<Llm*>(server.Find("rank"));
  ASSERT_NE(rank, nullptr);
  const auto before = rank->counts().joined_prefill_steps;
  const auto scores = backend.RerankBatch(ranks, exchanges);
  ASSERT_EQ(scores.size(), 3U);
  ASSERT_TRUE(scores[0]) << scores[0].error().message;
  ASSERT_TRUE(scores[1]) << scores[1].error().message;
  ASSERT_FALSE(scores[2]);
  EXPECT_EQ(scores[2].error().status, 499);
  EXPECT_NEAR(scores[0]->scores.at(0), 0.995094657, 0.01);
  EXPECT_NEAR(scores[1]->scores.at(0), 0.000011797, 0.01);
  EXPECT_GT(rank->counts().joined_prefill_steps, before);
  capital.documents.assign(5, capital.documents.front());
  const auto many = backend.Rerank(capital, first);
  ASSERT_TRUE(many) << many.error().message;
  EXPECT_EQ(many->scores.size(), 5U);
  std::string long_text;
  for (int i = 0; i < 1100; ++i) long_text += " tea";
  capital.documents = {long_text};
  const auto refused = backend.Rerank(capital, first);
  ASSERT_FALSE(refused);
  EXPECT_EQ(refused.error().status, 400);
  for (const auto direction : {api::Truncation::kStart, api::Truncation::kEnd}) {
    capital.truncate = direction;
    const auto clipped = backend.Rerank(capital, first);
    ASSERT_TRUE(clipped) << clipped.error().message;
    EXPECT_EQ(clipped->prompt_tokens, rank->usable_context());
    capital.query.swap(long_text);
    const auto oversized = backend.Rerank(capital, first);
    ASSERT_FALSE(oversized);
    EXPECT_EQ(oversized.error().status, 400);
    capital.query.swap(long_text);
  }
  for (auto* llm : {guard, rank}) {
    for (std::size_t i = 0; i < 4; ++i) {
      const auto branch = llm->branch(i);
      ASSERT_TRUE(branch);
      EXPECT_TRUE((*branch)->history().empty());
    }
  }
  // Keep a third placement running so both idle placements are eligible
  // for pressure reclaim. Otherwise the current model is exempt either way.
  auto* running = server.Find("running");
  ASSERT_NE(running, nullptr);
  backend.SetRealtimePinnedModels({"rank"});
  const auto resident_bytes = [&](Served& model) {
    std::uint64_t bytes = 0;
    const auto weights = model.weights();
    const auto read = server.node().Call(
        [&]() -> Status {
          for (const auto extent : weights) {
            const auto view = server.node().catalog().Describe(extent);
            if (!view) return std::unexpected("missing weight extent");
            if (view->state == catalog::ExtentState::kResident)
              bytes += view->descriptor.size.value();
          }
          return {};
        },
        "checking GPU weight residency");
    EXPECT_TRUE(read);
    return bytes;
  };
  const auto activate = [&](Served& model) {
    SwapParts swap;
    ASSERT_TRUE(server.Activate(model, swap));
    ASSERT_TRUE(server.FinishSwap(swap));
  };
  activate(*rank);
  activate(*guard);
  activate(*running);
  ASSERT_EQ(server.resident(), running);
  const auto pinned = resident_bytes(*rank);
  const auto ordinary = resident_bytes(*guard);
  ASSERT_GT(pinned, 0U);
  ASSERT_GT(ordinary, 0U);
  rank->DropPlans();
  guard->DropPlans();
  // Empty state backing is cheaper than either set of weights.
  (void)server.ReleaseKept(UINT64_MAX, running);
  ASSERT_GT(server.Reclaim(ordinary / 2, false, "realtime pressure test"), 0U);
  EXPECT_LT(resident_bytes(*guard), ordinary);
  EXPECT_EQ(resident_bytes(*rank), pinned);
  const auto released = server.ReleaseWorkingSet("idle timeout", server.RealtimeModels());
  ASSERT_TRUE(released) << released.error();
  EXPECT_EQ(resident_bytes(*guard), 0U);
  EXPECT_EQ(resident_bytes(*rank), pinned);
  backend.SetRealtimePinnedModels({});
  ASSERT_TRUE(server.ReleaseWorkingSet("idle timeout", server.RealtimeModels()));
  EXPECT_EQ(resident_bytes(*rank), 0U);
}
}  // namespace
}  // namespace llmp::runtime
