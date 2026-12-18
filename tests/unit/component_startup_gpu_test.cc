// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Synthetic source construction only: no checkpoint, generation or timing.
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "artifact_writer.h"
#include "base/media.h"
#include "chat_tokenizer.h"
#include "expected_error.h"
#include "runtime/component_build.h"
#include "runtime/memory_guard.h"
#include "runtime/service_backend.h"
#include "runtime/serving.h"
#include "spec/stored.h"

namespace llmp::runtime {
struct ServerTestAccess {
  static engine::PagedNode& node(Server& s) { return s.node_; }
  static std::vector<std::unique_ptr<Served>>& models(Server& s) { return s.models_; }
  static void SetResident(Server& s, Served* m) { s.SetResident(m); }
  static bool& started(Server& s) { return s.started_; }
  static bool& torn_down(Server& s) { return s.torn_down_; }
};
}  // namespace llmp::runtime

namespace {
namespace rt = llmp::runtime;
namespace sp = llmp::spec;
namespace en = llmp::engine;
namespace fs = std::filesystem;
using llmp::test_support::Failed;

class ComponentStartupGpu : public testing::Test {
 protected:
  fs::path store;
  llmp::test::V1Plan plan;
  llmp::config::ModelEntry entry;
  rt::ModelSettings settings;
  void SetUp() override {
    store = fs::path(testing::TempDir()) /
            ("llmp-component-startup-" + std::to_string(::getpid()) + "-" +
             testing::UnitTest::GetInstance()->current_test_info()->name());
    fs::remove_all(store);
    sp::Stage stage{
        .name = "target", .role = sp::StageRole::kTarget, .artifact = 0, .context = 256};
    stage.stream.width = 32;
    stage.embedding = sp::ComponentRef{.kind = "embedding.token",
                                       .version = 1,
                                       .params = {{"scale", 1.0}},
                                       .weights = {{.role = "table", .tensor = "table"}}};
    stage.layers = {{{sp::ComponentRef{.kind = "attention.dense",
                                       .version = 1,
                                       .params = {{"placement", std::string("pre")},
                                                  {"eps", 0.00001},
                                                  {"heads", std::int64_t{1}},
                                                  {"kv_heads", std::int64_t{1}},
                                                  {"key_dim", std::int64_t{32}},
                                                  {"value_dim", std::int64_t{32}},
                                                  {"scale", 0.1767766952966369},
                                                  {"window", std::int64_t{0}},
                                                  {"rotation", std::string("neox")},
                                                  {"rope_dims", std::int64_t{32}},
                                                  {"rope_base", 10000.0},
                                                  {"rope_scale", 1.0}},
                                       .weights = {{.role = "norm", .tensor = "norm"},
                                                   {.role = "q", .tensor = "table"},
                                                   {.role = "k", .tensor = "table"},
                                                   {.role = "v", .tensor = "table"},
                                                   {.role = "output", .tensor = "table"}}}}}};
    stage.heads.output = sp::ComponentRef{.kind = "head.linear",
                                          .version = 1,
                                          .params = {{"rows", std::int64_t{32}}},
                                          .weights = {{.role = "weight", .tensor = "head"}}};
    sp::ModelSpec model{.pipeline = sp::PipelineKind::kLlm, .stages = {stage}};
    sp::Canonicalize(model);
    plan.architecture = "qwen2";
    plan.spec = sp::ToJson(model);
    plan.groups = {{.kind = llmp::artifact::GroupKind::kGlobal,
                    .resources = {{.name = "table",
                                   .aliases = {"head"},
                                   .format = {.encoding = llmp::format::Encoding::kF32,
                                              .layout = llmp::format::Layout::kDense,
                                              .shape = {.ne = {32, 32, 1, 1}, .rank = 2}}},
                                  {.name = "norm",
                                   .format = {.encoding = llmp::format::Encoding::kF32,
                                              .layout = llmp::format::Layout::kDense,
                                              .shape = {.ne = {32, 1, 1, 1}, .rank = 1}}}}}};
    const auto path = llmp::test::Publish(store, llmp::test::Render(plan));
    entry.name = "prepared";
    entry.artifact = path.filename().string();
    settings.name = entry.name;
    settings.architecture = "qwen2";
    settings.container = plan.container;
    settings.context.value = 64;
    settings.max_slots.value = 1;
    settings.prefill_chunk.value = 32;
    settings.wave_read_align.value = 256;
    settings.kv_cache_encoding.value = "f16";
  }
  void TearDown() override { fs::remove_all(store); }
};

TEST_F(ComponentStartupGpu, FailedPreparationRetriesAndFactoryCopiesReusePaidArtifacts) {
  en::PagedNode node({.compute_streams = 1, .slots = 1, .slot_bytes = en::kPagedExtent});
  ASSERT_TRUE(node.Open());
  const auto baseline = node.catalog().OccupancyOf(node.domain()).Total().value();
  const auto root = store / *entry.artifact;
  fs::rename(root, store / "temporarily-unavailable");
  std::shared_ptr<const llmp::artifact::Artifact> retained_view;
  std::weak_ptr<const llmp::artifact::Artifact> lifetime;
  {
    auto factory = rt::ComponentLlmBuild(node, store, entry, 0);
    EXPECT_FALSE(factory(settings));  // transient I/O failure must not be memoized
    EXPECT_EQ(node.catalog().OccupancyOf(node.domain()).Total().value(), baseline);
    fs::rename(store / "temporarily-unavailable", root);
    auto invalid = settings;
    invalid.context.value = 257;
    const auto failed_build = factory(invalid);  // admitted preparation, then envelope refusal
    ASSERT_FALSE(failed_build);
    EXPECT_NE(failed_build.error().find("resolved context exceeds"), std::string::npos);
    const auto retained = node.catalog().OccupancyOf(node.domain()).Total().value();
    EXPECT_GT(retained, baseline);
    for (int retry = 0; retry < 3; ++retry) {
      EXPECT_FALSE(factory(invalid));
      EXPECT_EQ(node.catalog().OccupancyOf(node.domain()).Total().value(), retained);
    }
    // Force every subsequent Artifact::Open to fail while retained descriptors
    // and payload shard paths stay valid. A factory copy must share preparation.
    ASSERT_TRUE(fs::remove(root / "manifest.json"));
    auto another = factory;
    auto first = factory(settings);
    ASSERT_TRUE(first) << Failed(first).value_or("");
    const auto one_live = node.catalog().OccupancyOf(node.domain()).Total().value();
    auto second = another(settings);
    ASSERT_TRUE(second) << Failed(second).value_or("");
    EXPECT_GT(node.catalog().OccupancyOf(node.domain()).Total().value(), one_live);
    EXPECT_NE(first->source.get(), second->source.get());
    EXPECT_NE(first->keep.get(), second->keep.get());
    retained_view = first->target_artifact;
    lifetime = retained_view;
    ASSERT_TRUE(first->target_artifact);
    EXPECT_EQ(first->target_artifact.get(), second->target_artifact.get());
    EXPECT_EQ(&first->config.weights.front().weights->artifact(), first->target_artifact.get());
    EXPECT_EQ(&second->config.weights.front().weights->artifact(), first->target_artifact.get());
    const auto two_live = node.catalog().OccupancyOf(node.domain()).Total().value();
    first = std::unexpected(std::string("released fixture build"));
    auto replacement = factory(settings);
    ASSERT_TRUE(replacement) << Failed(replacement).value_or("");
    EXPECT_EQ(node.catalog().OccupancyOf(node.domain()).Total().value(), two_live);
    auto wrong_kv = settings;
    wrong_kv.kv_cache_encoding.value = "unsupported";
    EXPECT_FALSE(another(wrong_kv));  // preparation supplies no backend/KV capability bypass
    auto wrong_bound = settings;
    wrong_bound.bound_spec = llmp::base::Sha256Digest{};
    EXPECT_FALSE(another(wrong_bound));
    factory = {};
    another = {};
    EXPECT_EQ(second->target_artifact->id(), *entry.artifact);  // builds retain the paid owner
  }
  // The node keeps backend/binding high-water reservations. Isolate the paid
  // prepared-artifact owner: all build/factory owners are gone, and releasing
  // this final view must refund its distinct StartupArtifactPayment.
  EXPECT_FALSE(lifetime.expired());
  const auto last_view_held = node.catalog().OccupancyOf(node.domain()).Total().value();
  retained_view.reset();
  EXPECT_TRUE(lifetime.expired());
  EXPECT_LT(node.catalog().OccupancyOf(node.domain()).Total().value(), last_view_held);
  ASSERT_TRUE(node.TearDown({}));
}
TEST_F(ComponentStartupGpu, FailedSetupRetriesWithTheSamePreparedOwner) {
  en::PagedNode node({.compute_streams = 1, .slots = 1, .slot_bytes = en::kPagedExtent});
  ASSERT_TRUE(node.Open());
  auto factory = rt::ComponentLlmBuild(node, store, entry, 0);
  std::weak_ptr<const llmp::artifact::Artifact> prepared;
  bool first = true;
  auto build =
      [&](const rt::ModelSettings& resolved) -> std::expected<rt::LlmBuildParts, std::string> {
    auto parts = factory(resolved);
    if (!parts) return std::unexpected(parts.error());
    if (first) {
      prepared = parts->target_artifact;
      parts->logit_width = 0;  // fail Setup after the real factory succeeded
      first = false;
    } else {
      EXPECT_EQ(prepared.lock().get(), parts->target_artifact.get());
    }
    return parts;
  };
  auto without_chat = entry;
  without_chat.artifact.reset();  // synthetic fixture has no tokenizer
  llmp::config::RuntimeRoles roles;
  roles.installed = store;
  rt::Llm model(node, without_chat, settings, roles, 0, build);
  auto failed = model.Setup();
  ASSERT_FALSE(failed);
  EXPECT_NE(failed.error().find("its head has no logits"), std::string::npos);
  ASSERT_TRUE(fs::remove(store / *entry.artifact / "manifest.json"));
  auto retried = model.Setup();
  EXPECT_TRUE(retried) << Failed(retried).value_or("");
  // Retirement is explicit even when a later Setup step refuses construction.
  ASSERT_TRUE(node.TearDown({}));
}

TEST_F(ComponentStartupGpu, LazyParserFundingRefusesBeforeOpenAndCanRetry) {
  en::PagedNode node({.compute_streams = 1, .slots = 1, .slot_bytes = en::kPagedExtent});
  ASSERT_TRUE(node.Open());
  const auto baseline = node.catalog().OccupancyOf(node.domain()).Total().value();
  auto bytes = rt::StartupBootstrapBytes(1);
  ASSERT_TRUE(bytes);
  const auto cap = baseline + *bytes + 2 * en::kPagedExtent;
  auto blocker = rt::StartupArtifactPayment::Admit(
      node.catalog(), node.domain(), 4 * en::kPagedExtent, cap, cap + rt::kUncountedMargin);
  ASSERT_TRUE(blocker);
  rt::ComponentBuildOptions options;
  options.automatic_startup_cap = cap;
  auto factory = rt::ComponentLlmBuild(node, store, entry, 0, std::move(options));
  fs::rename(store / *entry.artifact, store / "temporarily-unavailable");
  auto refused = factory(settings);
  ASSERT_FALSE(refused);
  EXPECT_NE(refused.error().find("startup artifacts exceed"), std::string::npos);
  blocker->reset();
  EXPECT_EQ(node.catalog().OccupancyOf(node.domain()).Total().value(), baseline);
  auto retry = factory(settings);
  ASSERT_FALSE(retry);
  // Funding now succeeds and reaches the real missing artifact; neither the
  // funding failure nor the new I/O failure is memoized or leaks its loan.
  EXPECT_NE(retry.error().find(*entry.artifact), std::string::npos);
  EXPECT_EQ(retry.error().find("startup artifacts exceed"), std::string::npos);
  EXPECT_EQ(node.catalog().OccupancyOf(node.domain()).Total().value(), baseline);
  fs::rename(store / "temporarily-unavailable", store / *entry.artifact);
  ASSERT_TRUE(node.TearDown({}));
}

TEST_F(ComponentStartupGpu, AutomaticConstructionReusesFailedAndReleasedLiveCharges) {
  en::PagedNode node({.compute_streams = 1, .slots = 1, .slot_bytes = en::kPagedExtent});
  ASSERT_TRUE(node.Open());
  auto parser = rt::StartupBootstrapBytes(1);
  ASSERT_TRUE(parser);
  rt::ComponentBuildOptions options;
  options.automatic_startup_cap = *parser + (std::uint64_t{2} << 30U);
  options.shared_compiler = std::make_shared<en::SharedCompilerAllowance>();
  auto factory = rt::ComponentLlmBuild(node, store, entry, 0, std::move(options));
  auto wrong_bound = settings;
  wrong_bound.bound_spec = llmp::base::Sha256Digest{};
  auto failed = factory(wrong_bound);  // fails after automatic construction admission
  ASSERT_FALSE(failed);
  EXPECT_NE(failed.error().find("resolved calibration spec differs"), std::string::npos);
  const auto warmed = node.catalog().OccupancyOf(node.domain()).Total().value();
  for (int retry = 0; retry < 3; ++retry) {
    EXPECT_FALSE(factory(wrong_bound));
    EXPECT_EQ(node.catalog().OccupancyOf(node.domain()).Total().value(), warmed);
  }
  auto first = factory(settings);
  ASSERT_TRUE(first) << Failed(first).value_or("");
  const auto one_live = node.catalog().OccupancyOf(node.domain()).Total().value();
  auto copy = factory;
  auto second = copy(settings);
  ASSERT_TRUE(second) << Failed(second).value_or("");
  const auto two_live = node.catalog().OccupancyOf(node.domain()).Total().value();
  EXPECT_GT(two_live, one_live);
  EXPECT_GT(first->startup_host_bytes, 0U);
  EXPECT_EQ(first->startup_host_bytes, second->startup_host_bytes);
  const auto footprint = first->startup_host_bytes;
  first = std::unexpected(std::string("released fixture build"));
  auto replacement = copy(settings);
  ASSERT_TRUE(replacement) << Failed(replacement).value_or("");
  EXPECT_EQ(replacement->startup_host_bytes, footprint);
  EXPECT_EQ(node.catalog().OccupancyOf(node.domain()).Total().value(), two_live);
  ASSERT_TRUE(node.TearDown({}));
}

TEST_F(ComponentStartupGpu, LastShardCallbackRefundsBeforeTheNodeCatalogDies) {
  auto node = std::make_unique<en::PagedNode>(
      en::NodeSettings{.compute_streams = 1, .slots = 1, .slot_bytes = en::kPagedExtent});
  ASSERT_TRUE(node->Open());
  constexpr std::uint64_t cap = std::uint64_t{1} << 30U;
  auto payment = rt::StartupArtifactPayment::Admit(node->catalog(), node->domain(), 4096, cap,
                                                   cap + rt::kUncountedMargin);
  ASSERT_TRUE(payment) << Failed(payment).value_or("");
  std::shared_ptr<rt::StartupArtifactPayment> shared(std::move(*payment));
  std::weak_ptr<rt::StartupArtifactPayment> last = shared;
  ASSERT_TRUE(node->Start(llmp::base::Bytes(cap)));
  auto opened = llmp::artifact::Artifact::Open(store / *entry.artifact);
  ASSERT_TRUE(opened);
  auto artifact = std::make_shared<const llmp::artifact::Artifact>(std::move(*opened));
  ASSERT_TRUE(
      node->AddWeightFile(0, [owner = shared, artifact]() -> std::expected<int, std::string> {
        auto shard = artifact->OpenShardForDirectRead(0);
        if (!shard) return std::unexpected(shard.error().ToString());
        return shard->release();
      }));
  artifact.reset();
  node->Run();
  shared.reset();
  EXPECT_FALSE(last.expired());
  const auto retired = node->TearDown({});  // stop/drain first, independently of destruction
  ASSERT_TRUE(retired) << Failed(retired).value_or("");
  EXPECT_FALSE(last.expired());  // registered source callback still owns its metadata
  node.reset();                  // actual StartupArtifactPayment refund checks its catalog extent
  EXPECT_TRUE(last.expired());
}
TEST_F(ComponentStartupGpu, ChatRetryBeforeRunnerAdoptionPreservesTheLastSuccessfulAssets) {
  ASSERT_TRUE(plan.spec);
  auto spec = sp::FromJson(*plan.spec);
  ASSERT_TRUE(spec);
  spec->stages[0].heads.output->params = {{"rows", std::int64_t{261}}};
  spec->stages[0].embedding->weights[0].tensor = "head";
  sp::Canonicalize(*spec);
  plan.spec = sp::ToJson(*spec);
  plan.groups[0].resources[0].aliases.clear();
  plan.groups[0].resources.push_back({.name = "head",
                                      .format = {.encoding = llmp::format::Encoding::kF32,
                                                 .layout = llmp::format::Layout::kDense,
                                                 .shape = {.ne = {32, 261, 1, 1}, .rank = 2}}});
  plan.meta = {{"tokenizer.model", llmp::test_support::chat_tokenizer::Model()},
               {"tokenizer_config.json", R"({"bos_token":"<bos>","eos_token":"<eos>"})"}};
  const auto path = llmp::test::Publish(store, llmp::test::Render(plan));
  entry.artifact = path.filename().string();
  entry.chat_template = store / "repairable-template.jinja";
  const auto write = [&](std::string_view text) { std::ofstream(*entry.chat_template) << text; };
  write("{{ messages[0].content }}");
  en::PagedNode node({.compute_streams = 1, .slots = 1, .slot_bytes = en::kPagedExtent});
  ASSERT_TRUE(node.Open());
  rt::ComponentBuildOptions options;
  options.automatic_startup_cap = std::uint64_t{32} << 30U;
  options.shared_compiler = std::make_shared<en::SharedCompilerAllowance>();
  auto factory = rt::ComponentLlmBuild(node, store, entry, 0, std::move(options));
  bool first = true;
  auto build =
      [&](const rt::ModelSettings& resolved) -> std::expected<rt::LlmBuildParts, std::string> {
    auto parts = factory(resolved);
    if (!parts) return std::unexpected(parts.error());
    if (first) {
      parts->branch_depth = 8;  // actual post-chat, pre-runner-adoption refusal
      first = false;
    }
    return parts;
  };
  llmp::config::RuntimeRoles roles;
  roles.installed = store;
  rt::Llm model(node, entry, settings, roles, 0, build);
  auto refused = model.Setup();
  ASSERT_FALSE(refused);
  ASSERT_NE(refused.error().find("conversation-owned depth"), std::string::npos) << refused.error();
  EXPECT_FALSE(model.has_paged());
  std::vector<std::int32_t> original;
  ASSERT_TRUE(model.tokenizer().Encode("a", {}, original));
  EXPECT_EQ(original, (std::vector<std::int32_t>{260}));
  const auto live_chat = model.startup_host_bytes();
  EXPECT_GT(live_chat, 0U);
  write("{% if");
  auto bad_template = model.Setup();
  ASSERT_FALSE(bad_template);
  EXPECT_NE(bad_template.error().find("interpreter does not accept"), std::string::npos);
  EXPECT_FALSE(model.has_paged());
  EXPECT_EQ(model.startup_host_bytes(), live_chat);
  std::vector<std::int32_t> still_old;
  ASSERT_TRUE(model.tokenizer().Encode("a", {}, still_old));
  EXPECT_EQ(still_old, original);
  write("{{ messages[0].content }}");
  auto retried = model.Setup();
  EXPECT_TRUE(retried) << Failed(retried).value_or("");
  EXPECT_TRUE(model.has_paged());
  ASSERT_TRUE(node.TearDown({}));
}

namespace {

class StubPagedModel final : public en::PagedModel {
 public:
  explicit StubPagedModel(std::uint32_t stream) : stream_(stream) {}
  std::uint32_t stream() const override { return stream_; }
  const llmp::catalog::Closure& fence_closure() const override { return closure_; }
  std::vector<llmp::catalog::ExtentId> managed_extents() const override { return {}; }
  en::Status Release() override { return {}; }

 private:
  std::uint32_t stream_ = 0;
  llmp::catalog::Closure closure_{};
};

class StubImage final : public rt::Image {
 public:
  explicit StubImage(std::string name, std::uint32_t stream = 0) : paged_(stream) {
    name_ = std::move(name);
  }
  en::PagedModel& paged() override { return paged_; }
  bool has_paged() const override { return true; }
  rt::Status Setup() override { return {}; }
  std::uint64_t activations_needed() const override { return 0; }
  std::uint64_t pool_needed() const override { return 0; }
  rt::Status Register() override { return {}; }
  rt::Status Bind() override { return {}; }
  std::vector<llmp::catalog::ExtentId> weights() const override { return {}; }
  const llmp::catalog::Closure& everything() const override { return paged_.fence_closure(); }
  std::uint64_t weight_read_bytes() const override { return 4096; }

  std::size_t batch_capacity() const override { return capacity; }
  bool supports_mixed_prompt_batch() const override { return allow_mixed_prompt_batch; }
  bool uses_preset_guidance() const override { return preset_guidance; }

  rt::Status PrepareRequest(const rt::ImageInput& input) override {
    prepared_wave_sizes.push_back(1);
    prepared_outputs = {input.output};
    last_seed = input.seed;
    last_width = input.width;
    last_height = input.height;
    last_steps = input.steps;
    last_output = input.output;
    return {};
  }
  rt::Status PrepareBatch(std::span<const rt::ImageInput> inputs) override {
    if (inputs.size() == 1) return PrepareRequest(inputs.front());
    prepared_wave_sizes.push_back(inputs.size());
    prepared_outputs.clear();
    for (const auto& in : inputs) {
      prepared_outputs.push_back(in.output);
      last_seed = in.seed;
      last_width = in.width;
      last_height = in.height;
      last_steps = in.steps;
      last_output = in.output;
    }
    return {};
  }
  rt::Status FirstOutput(std::string& sha) override {
    ++first_output_calls;
    sha = "first-output-sha";
    return {};
  }
  rt::Status Finish(std::string& sha) override { return Finish(sha, {}); }
  rt::Status Finish(std::string& sha, std::function<bool()> should_continue) override {
    const std::uint32_t stages = (last_steps > 1 ? last_steps - 1 : 1) + 1;
    for (std::uint32_t s = 0; s < stages; ++s) {
      if (should_continue && !should_continue()) {
        return std::unexpected("cancelled");
      }
      ++completed_finish_stages;
    }
    ++finish_calls;
    sha = "finish-output-sha";
    const std::size_t bytes = static_cast<std::size_t>(last_width ? last_width : 16) *
                              (last_height ? last_height : 16) * 4;
    std::vector<char> rgba(bytes, '\x7f');
    for (const auto& dir : prepared_outputs) {
      std::error_code ec;
      fs::create_directories(dir, ec);
      std::ofstream out(dir / "image.rgba8", std::ios::binary);
      out.write(rgba.data(), static_cast<std::streamsize>(rgba.size()));
    }
    return {};
  }
  rt::Status Abandon() override {
    ++abandon_calls;
    return {};
  }

  std::size_t capacity = 1;
  bool allow_mixed_prompt_batch = true;
  bool preset_guidance = false;
  std::vector<std::size_t> prepared_wave_sizes;
  std::vector<fs::path> prepared_outputs;
  std::optional<std::uint64_t> last_seed{};
  std::uint32_t last_width = 0;
  std::uint32_t last_height = 0;
  std::uint32_t last_steps = 0;
  fs::path last_output{};
  std::uint32_t first_output_calls = 0;
  std::uint32_t finish_calls = 0;
  std::uint32_t completed_finish_stages = 0;
  std::uint32_t abandon_calls = 0;

 private:
  StubPagedModel paged_;
};

class StubLlmServed final : public rt::Served {
 public:
  explicit StubLlmServed(std::string name, std::uint32_t stream = 0) : paged_(stream) {
    name_ = std::move(name);
  }
  bool llm() const override { return false; }
  en::PagedModel& paged() override { return paged_; }
  bool has_paged() const override { return true; }
  rt::Status Setup() override { return {}; }
  std::uint64_t activations_needed() const override { return 0; }
  std::uint64_t pool_needed() const override { return 0; }
  rt::Status Register() override { return {}; }
  rt::Status Bind() override { return {}; }
  std::vector<llmp::catalog::ExtentId> weights() const override { return {}; }
  const llmp::catalog::Closure& everything() const override { return paged_.fence_closure(); }
  std::uint64_t weight_read_bytes() const override { return 4096; }

 private:
  StubPagedModel paged_;
};

class RecordingImageExchange final : public rt::api::Exchange {
 public:
  std::uint32_t cancel_on_decode_call = 0;
  std::uint32_t admit_calls = 0;
  std::uint32_t prefill_calls = 0;
  std::uint32_t decode_calls = 0;
  std::uint64_t last_decode_units = 0;

  bool Admit(const Admission&) override {
    ++admit_calls;
    return true;
  }
  bool Next(rt::Phase phase, std::uint64_t units) override {
    if (phase == rt::Phase::kPrefill) {
      ++prefill_calls;
      return true;
    }
    if (phase == rt::Phase::kDecode) {
      ++decode_calls;
      last_decode_units = units;
      return !(cancel_on_decode_call > 0 && decode_calls >= cancel_on_decode_call);
    }
    return true;
  }
  bool Reasoning(std::string_view) override { return true; }
  bool Content(std::string_view) override { return true; }
  bool Continue() override {
    return !(cancel_on_decode_call > 0 && decode_calls >= cancel_on_decode_call);
  }
};

}  // namespace

TEST_F(ComponentStartupGpu, NodeBackendGenerateImagesValidatesControlsSeedsAndExchangeAbandon) {
  llmp::config::NodeConfig cfg;
  cfg.storage.spill = store;
  llmp::config::RuntimeRoles roles;
  roles.installed = store;
  roles.spill = store;
  roles.state = store;
  rt::ServingOptions serving_opts;
  rt::Server server(cfg, roles, serving_opts, stderr);

  auto& node = rt::ServerTestAccess::node(server);
  ASSERT_TRUE(node.Open());
  const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
  node.SetHostFloor(0);
  ASSERT_TRUE(node.Start(llmp::base::Bytes(fixed + 8 * en::kPagedExtent)));
  node.Run();
  rt::ServerTestAccess::started(server) = true;

  auto stub_image = std::make_unique<StubImage>("test-image", 0);
  StubImage* image_ptr = stub_image.get();
  rt::ServerTestAccess::models(server).push_back(std::move(stub_image));
  rt::ServerTestAccess::SetResident(server, image_ptr);

  auto memory = std::make_shared<rt::RequestMemory>(16ULL << 20U, 16ULL << 20U);
  rt::service_detail::NodeBackend backend(server, cfg, memory, stderr);

  // 1. Non-empty negative_prompt is refused with 400 unsupported_negative_prompt
  {
    rt::api::ImageGenerationRequest req;
    req.model = "test-image";
    req.prompt = "a mountain";
    req.negative_prompt = "clouds";
    req.adjusted_width = 16;
    req.adjusted_height = 16;
    req.num_inference_steps = 4;
    RecordingImageExchange ex;
    auto res = backend.GenerateImages(req, ex);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().status, 400);
    EXPECT_EQ(res.error().code, "unsupported_negative_prompt");
  }

  // 2. Explicit non-unit guidance_scale is refused with 400 unsupported_guidance_scale
  for (const float bad_scale : {0.0f, 4.0f, 7.5f}) {
    rt::api::ImageGenerationRequest req;
    req.model = "test-image";
    req.prompt = "a mountain";
    req.guidance_scale = bad_scale;
    req.has_guidance_scale = true;
    req.adjusted_width = 16;
    req.adjusted_height = 16;
    req.num_inference_steps = 4;
    RecordingImageExchange ex;
    auto res = backend.GenerateImages(req, ex);
    ASSERT_FALSE(res.has_value()) << bad_scale;
    EXPECT_EQ(res.error().status, 400);
    EXPECT_EQ(res.error().code, "unsupported_guidance_scale");
  }

  // 3. Valid seeded request forwards seed and reports per-step prefill + decode progress to
  // Exchange
  {
    rt::api::ImageGenerationRequest req;
    req.model = "test-image";
    req.prompt = "a mountain";
    req.seed = 987654321ULL;
    req.guidance_scale = 1.0f;
    req.has_guidance_scale = true;
    req.adjusted_width = 16;
    req.adjusted_height = 16;
    req.num_inference_steps = 4;
    RecordingImageExchange ex;
    auto res = backend.GenerateImages(req, ex);
    ASSERT_TRUE(res.has_value()) << res.error().message;
    ASSERT_TRUE(image_ptr->last_seed.has_value());
    EXPECT_EQ(*image_ptr->last_seed, 987654321ULL);
    EXPECT_EQ(ex.admit_calls, 1U);
    EXPECT_EQ(ex.prefill_calls, 1U);
    EXPECT_EQ(ex.decode_calls, 4U);
    EXPECT_EQ(ex.last_decode_units, 1U);
    EXPECT_EQ(image_ptr->first_output_calls, 1U);
    EXPECT_EQ(image_ptr->completed_finish_stages, 4U);
    EXPECT_EQ(image_ptr->finish_calls, 1U);
    EXPECT_EQ(image_ptr->abandon_calls, 0U);
    EXPECT_FALSE(res->b64_images.empty());
    EXPECT_FALSE(res->b64_images[0].empty());
  }

  // 4. Cancellation after a later denoising step inside Finish() aborts remaining steps and VAE
  // decode
  {
    rt::api::ImageGenerationRequest req;
    req.model = "test-image";
    req.prompt = "a mountain";
    req.adjusted_width = 16;
    req.adjusted_height = 16;
    req.num_inference_steps = 4;
    RecordingImageExchange ex;
    ex.cancel_on_decode_call = 2;  // allow 1st Finish step, cancel before 2nd Finish step
    auto res = backend.GenerateImages(req, ex);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().status, 499);
    EXPECT_EQ(res.error().code, "cancelled");
    EXPECT_EQ(ex.decode_calls, 2U);
    EXPECT_EQ(image_ptr->first_output_calls, 2U);
    EXPECT_EQ(image_ptr->completed_finish_stages, 5U);  // 4 from test 3 + 1 before cancel
    EXPECT_EQ(image_ptr->abandon_calls, 1U);
    EXPECT_EQ(image_ptr->finish_calls, 1U);
  }

  // 5. n > 1: one full denoising run per image, seeds base + i, each its
  // own prepared request (never abandoned after a completed Finish).
  {
    rt::api::ImageGenerationRequest req;
    req.model = "test-image";
    req.prompt = "a mountain";
    req.seed = 1000ULL;
    req.n = 3;
    req.adjusted_width = 16;
    req.adjusted_height = 16;
    req.num_inference_steps = 4;
    RecordingImageExchange ex;
    const auto first_before = image_ptr->first_output_calls;
    const auto finish_before = image_ptr->finish_calls;
    const auto abandon_before = image_ptr->abandon_calls;
    auto res = backend.GenerateImages(req, ex);
    ASSERT_TRUE(res.has_value()) << res.error().message;
    ASSERT_EQ(res->b64_images.size(), 3U);
    EXPECT_EQ(res->seeds, (std::vector<std::uint64_t>{1000, 1001, 1002}));
    EXPECT_EQ(res->seed, std::optional<std::uint64_t>(1000));
    EXPECT_EQ(*image_ptr->last_seed, 1002ULL);
    EXPECT_EQ(ex.admit_calls, 1U);
    EXPECT_EQ(ex.prefill_calls, 3U);
    EXPECT_EQ(image_ptr->first_output_calls - first_before, 3U);
    EXPECT_EQ(image_ptr->finish_calls - finish_before, 3U);
    EXPECT_EQ(image_ptr->abandon_calls, abandon_before);
  }

  // 6. Preset-guidance pipeline refuses even explicit guidance_scale == 1.0f.
  {
    image_ptr->preset_guidance = true;
    rt::api::ImageGenerationRequest req;
    req.model = "test-image";
    req.prompt = "a mountain";
    req.guidance_scale = 1.0f;
    req.has_guidance_scale = true;
    req.adjusted_width = 16;
    req.adjusted_height = 16;
    req.num_inference_steps = 4;
    RecordingImageExchange ex;
    auto res = backend.GenerateImages(req, ex);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().status, 400);
    EXPECT_EQ(res.error().code, "unsupported_guidance_scale");
    image_ptr->preset_guidance = false;
  }

  // 7. Pipeline without mixed-prompt batching partitions differing concurrent prompts into
  // separate waves while still batching equal prompts together.
  {
    image_ptr->capacity = 4;
    image_ptr->allow_mixed_prompt_batch = false;
    image_ptr->prepared_wave_sizes.clear();

    rt::api::ImageGenerationRequest req_short;
    req_short.model = "test-image";
    req_short.prompt = "short";
    req_short.seed = 10ULL;
    req_short.adjusted_width = 16;
    req_short.adjusted_height = 16;
    req_short.num_inference_steps = 4;

    rt::api::ImageGenerationRequest req_long = req_short;
    req_long.prompt = "a much longer second prompt with different token count";
    req_long.seed = 20ULL;

    RecordingImageExchange ex_a;
    RecordingImageExchange ex_b;
    const std::array<const rt::api::ImageGenerationRequest*, 2> diff_reqs{&req_short, &req_long};
    const std::array<rt::api::Exchange*, 2> diff_exs{&ex_a, &ex_b};
    auto diff_res = backend.GenerateImagesBatch(diff_reqs, diff_exs);
    ASSERT_EQ(diff_res.size(), 2U);
    ASSERT_TRUE(diff_res[0].has_value()) << diff_res[0].error().message;
    ASSERT_TRUE(diff_res[1].has_value()) << diff_res[1].error().message;
    EXPECT_EQ(image_ptr->prepared_wave_sizes, (std::vector<std::size_t>{1U, 1U}));

    // Equal prompts still batch into one wave of 2.
    image_ptr->prepared_wave_sizes.clear();
    rt::api::ImageGenerationRequest req_same = req_short;
    req_same.seed = 30ULL;
    RecordingImageExchange ex_c;
    RecordingImageExchange ex_d;
    const std::array<const rt::api::ImageGenerationRequest*, 2> same_reqs{&req_short, &req_same};
    const std::array<rt::api::Exchange*, 2> same_exs{&ex_c, &ex_d};
    auto same_res = backend.GenerateImagesBatch(same_reqs, same_exs);
    ASSERT_EQ(same_res.size(), 2U);
    ASSERT_TRUE(same_res[0].has_value()) << same_res[0].error().message;
    ASSERT_TRUE(same_res[1].has_value()) << same_res[1].error().message;
    EXPECT_EQ(image_ptr->prepared_wave_sizes, (std::vector<std::size_t>{2U}));

    image_ptr->capacity = 1;
    image_ptr->allow_mixed_prompt_batch = true;
  }

  rt::ServerTestAccess::models(server).clear();
  rt::ServerTestAccess::SetResident(server, nullptr);
  rt::ServerTestAccess::torn_down(server) = true;
  ASSERT_TRUE(node.TearDown({}));
}

// A scoring batch's room (Server::RelieveRoom, D3a-j): only idle
// conversations that spill exactly, never dropped, each within the spill
// budget's room, until the shortfall is covered and no further; all of it or
// nothing; a request's leased branches (its active branch and its cohort
// peers) are never taken.
TEST_F(ComponentStartupGpu, RelieveRoomSpillsOnlyIdleStateForTheShortfallAllOrNothing) {
  // The served LLM of NodeBackendRefusesUnservedDecisionAndMediaRoutes, with
  // four slots.
  ASSERT_TRUE(plan.spec);
  auto spec = sp::FromJson(*plan.spec);
  ASSERT_TRUE(spec);
  spec->stages[0].context = 1024;
  spec->stages[0].heads.output->params = {{"rows", std::int64_t{261}}};
  spec->stages[0].embedding->weights[0].tensor = "head";
  sp::Canonicalize(*spec);
  plan.spec = sp::ToJson(*spec);
  settings.context.value = 1024;
  settings.max_slots.value = 4;
  plan.groups[0].resources[0].aliases.clear();
  plan.groups[0].resources.push_back({.name = "head",
                                      .format = {.encoding = llmp::format::Encoding::kF32,
                                                 .layout = llmp::format::Layout::kDense,
                                                 .shape = {.ne = {32, 261, 1, 1}, .rank = 2}}});
  plan.meta = {{"tokenizer.model", llmp::test_support::chat_tokenizer::Model()},
               {"tokenizer_config.json", R"({"bos_token":"<bos>","eos_token":"<eos>"})"}};
  const auto published = llmp::test::Publish(store, llmp::test::Render(plan));
  entry.artifact = published.filename().string();
  entry.chat_template = store / "relieve-template.jinja";
  std::ofstream(*entry.chat_template) << "{{ messages[0].content }}";
  const auto run = [&](std::uint32_t spill_gib,
                       const std::function<void(rt::Server&, rt::Llm&, en::PagedNode&)>& body) {
    llmp::config::NodeConfig cfg;
    cfg.storage.spill = store;
    cfg.memory.spill_budget_gib = spill_gib;
    llmp::config::RuntimeRoles roles;
    roles.installed = store;
    roles.spill = store;
    roles.state = store;
    rt::ServingOptions serving_opts;
    rt::Server server(cfg, roles, serving_opts, stderr);
    auto& node = rt::ServerTestAccess::node(server);
    ASSERT_TRUE(node.Open());
    rt::ComponentBuildOptions build_opts;
    build_opts.automatic_startup_cap = std::uint64_t{32} << 30U;
    build_opts.shared_compiler = std::make_shared<en::SharedCompilerAllowance>();
    auto factory = rt::ComponentLlmBuild(node, store, entry, 0, std::move(build_opts));
    auto model = std::make_unique<rt::Llm>(node, entry, settings, roles, 0, factory);
    ASSERT_TRUE(model->Setup()) << Failed(model->Setup()).value_or("");
    const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
    node.SetHostFloor(0);
    ASSERT_TRUE(node.MapWorkspace(model->activations_needed(),
                                  std::max(model->pool_needed(), en::kPagedExtent)));
    ASSERT_TRUE(node.Start(llmp::base::Bytes(fixed + 64 * en::kPagedExtent)));
    ASSERT_TRUE(model->Register());
    ASSERT_TRUE(model->Bind());
    node.Run();
    rt::Llm* llm = model.get();
    rt::ServerTestAccess::models(server).push_back(std::move(model));
    rt::ServerTestAccess::SetResident(server, llm);
    rt::ServerTestAccess::started(server) = true;
    // Three idle conversations (branches 1-3), each its own request's.
    for (std::size_t i = 1; i <= 3; ++i) {
      auto branch = llm->branch(i);
      ASSERT_TRUE(branch);
      ASSERT_TRUE(node.BeginRequest(llm->paged().stream(), llm->request_closure(), "a turn"));
      std::array<rt::Llm::Branch*, 1> one{*branch};
      ASSERT_TRUE(llm->SelectBranches(one));
      std::vector<std::int32_t> tokens;
      for (std::int32_t k = 0; k < 40; ++k)
        tokens.push_back((k * 7 + static_cast<std::int32_t>(i)) % 31);
      std::vector<float> last;
      const auto filled = (*branch)->Prefill(tokens, last);
      ASSERT_TRUE(filled) << Failed(filled).value_or("");
      ASSERT_TRUE(node.EndRequest(llm->paged().stream()));
    }
    body(server, *llm, node);
    en::PagedModel* paged = &llm->paged();
    rt::ServerTestAccess::SetResident(server, nullptr);
    rt::ServerTestAccess::torn_down(server) = true;
    ASSERT_TRUE(node.TearDown({&paged, 1}));
    rt::ServerTestAccess::models(server).clear();
  };
  const auto spilled = [](rt::Llm& llm) {
    std::vector<bool> out;
    for (std::size_t i = 0; i < llm.branches(); ++i) out.push_back((*llm.branch(i))->spilled());
    return out;
  };
  // What a conversation's spill frees, as a room ask counts it (M6 R5b2a):
  // its whole catalog extents, never its used bytes alone.
  const auto resident = [](rt::Llm& llm, std::size_t i) {
    return llm.SpillSizesOf(**llm.branch(i)).frees;
  };
  // Idle state much larger than the shortfall: one conversation spilled.
  run(1, [&](rt::Server& server, rt::Llm& llm, en::PagedNode&) {
    const auto one = resident(llm, 1);
    ASSERT_GT(one, 0U);
    EXPECT_GE(server.RelieveRoom(1, "a test's head rows"), 1U);
    const auto now = spilled(llm);
    EXPECT_EQ(std::ranges::count(now, true), 1);
    // All or nothing: more than the rest can cover takes nothing.
    EXPECT_EQ(server.RelieveRoom(3 * one, "a test's head rows"), 0U);
    EXPECT_EQ(spilled(llm), now);
    // Spilled, not cleared: each conversation keeps its history.
    for (std::size_t i = 1; i <= 3; ++i) EXPECT_EQ((*llm.branch(i))->history().size(), 40U);
  });
  // No spill budget: nothing is dropped instead.
  run(0, [&](rt::Server& server, rt::Llm& llm, en::PagedNode&) {
    std::array<std::uint64_t, 4> before{};
    for (std::size_t i = 1; i <= 3; ++i) before[i] = resident(llm, i);
    EXPECT_EQ(server.RelieveRoom(1, "a test's head rows"), 0U);
    for (std::size_t i = 1; i <= 3; ++i) {
      EXPECT_FALSE((*llm.branch(i))->spilled());
      EXPECT_EQ(resident(llm, i), before[i]);
      EXPECT_EQ((*llm.branch(i))->history().size(), 40U);
    }
  });
  // A request's leased branches (its active branch 0, its cohort peers 1
  // and 2) are never taken; idle branch 3 is, and nothing more.
  run(1, [&](rt::Server& server, rt::Llm& llm, en::PagedNode& node) {
    ASSERT_TRUE(node.BeginRequest(llm.paged().stream(), llm.request_closure(), "a cohort"));
    std::array<rt::Llm::Branch*, 3> cohort{*llm.branch(0), *llm.branch(1), *llm.branch(2)};
    ASSERT_TRUE(llm.SelectBranches(cohort));
    const auto three = resident(llm, 3);
    EXPECT_EQ(server.RelieveRoom(2 * three, "a test's head rows"), 0U);  // only one idle
    EXPECT_EQ(std::ranges::count(spilled(llm), true), 0);
    EXPECT_GE(server.RelieveRoom(three, "a test's head rows"), three);
    const auto now = spilled(llm);
    EXPECT_FALSE(now[0]);
    EXPECT_FALSE(now[1]);
    EXPECT_FALSE(now[2]);
    EXPECT_TRUE(now[3]);
    ASSERT_TRUE(node.EndRequest(llm.paged().stream()));
  });
  // More than the budget occupied (a shared-mode shrink, a lowered budget):
  // the excess is asked for with the shortfall, and only what is freed past
  // it is room; what the ask reports is free, all of it or nothing. `lower`
  // sets the budget `over` below what is occupied (`now`: what it is over).
  const auto lower = [](en::PagedNode& node, std::uint64_t over, std::uint64_t& now) {
    const auto occupied = rt::CatalogOccupancy(node);
    ASSERT_TRUE(occupied);
    ASSERT_GT(*occupied, over);
    const auto applied = node.SetBudget(llmp::base::Bytes(*occupied - over));
    ASSERT_TRUE(applied) << Failed(applied).value_or("");
    ASSERT_LT(applied->value(), *occupied);
    now = *occupied - applied->value();
  };
  run(1, [&](rt::Server& server, rt::Llm& llm, en::PagedNode& node) {
    const auto one = resident(llm, 1);
    ASSERT_GT(one, 1U);
    // One and a half conversations over: the shortfall takes two spills.
    std::uint64_t over = 0;
    ASSERT_NO_FATAL_FAILURE(lower(node, one + one / 2, over));
    ASSERT_GE(over, one);
    ASSERT_LT(over, 2 * one);
    const auto made = server.RelieveRoom(1, "a test's head rows");
    EXPECT_GE(made, 1U);
    EXPECT_EQ(std::ranges::count(spilled(llm), true), 2);
    const auto free = node.FreeBytes();
    ASSERT_TRUE(free);
    EXPECT_GE(*free, made) << "the ask reported room the budget does not leave";
  });
  run(1, [&](rt::Server& server, rt::Llm& llm, en::PagedNode& node) {
    // More over than every idle conversation holds: nothing is spilled.
    std::uint64_t over = 0;
    ASSERT_NO_FATAL_FAILURE(lower(node, 4 * resident(llm, 1), over));
    ASSERT_GE(over, 3 * resident(llm, 1));
    EXPECT_EQ(server.RelieveRoom(1, "a test's head rows"), 0U);
    EXPECT_EQ(std::ranges::count(spilled(llm), true), 0);
  });
}

// No decision, speech, transcription or video pipeline is served yet: on a
// served LLM each route refuses with 400 before admission or any decode, an
// unknown model is 404, nothing stays charged, and the model list advertises
// none of them.
TEST_F(ComponentStartupGpu, NodeBackendRefusesUnservedDecisionAndMediaRoutes) {
  ASSERT_TRUE(plan.spec);
  auto spec = sp::FromJson(*plan.spec);
  ASSERT_TRUE(spec);
  spec->stages[0].context = 1024;
  spec->stages[0].heads.output->params = {{"rows", std::int64_t{261}}};
  spec->stages[0].embedding->weights[0].tensor = "head";
  sp::Canonicalize(*spec);
  plan.spec = sp::ToJson(*spec);
  settings.context.value = 1024;
  plan.groups[0].resources[0].aliases.clear();
  plan.groups[0].resources.push_back({.name = "head",
                                      .format = {.encoding = llmp::format::Encoding::kF32,
                                                 .layout = llmp::format::Layout::kDense,
                                                 .shape = {.ne = {32, 261, 1, 1}, .rank = 2}}});
  plan.meta = {{"tokenizer.model", llmp::test_support::chat_tokenizer::Model()},
               {"tokenizer_config.json", R"({"bos_token":"<bos>","eos_token":"<eos>"})"}};
  const auto path = llmp::test::Publish(store, llmp::test::Render(plan));
  entry.artifact = path.filename().string();
  entry.chat_template = store / "decide-template.jinja";
  std::ofstream(*entry.chat_template) << "{{ messages[0].content }}";

  llmp::config::NodeConfig cfg;
  cfg.storage.spill = store;
  llmp::config::RuntimeRoles roles;
  roles.installed = store;
  roles.spill = store;
  roles.state = store;
  rt::ServingOptions serving_opts;
  rt::Server server(cfg, roles, serving_opts, stderr);

  auto& node = rt::ServerTestAccess::node(server);
  ASSERT_TRUE(node.Open());
  rt::ComponentBuildOptions build_opts;
  build_opts.automatic_startup_cap = std::uint64_t{32} << 30U;
  build_opts.shared_compiler = std::make_shared<en::SharedCompilerAllowance>();
  auto factory = rt::ComponentLlmBuild(node, store, entry, 0, std::move(build_opts));
  auto model = std::make_unique<rt::Llm>(node, entry, settings, roles, 0, factory);
  ASSERT_TRUE(model->Setup()) << Failed(model->Setup()).value_or("");

  const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
  node.SetHostFloor(0);
  ASSERT_TRUE(node.MapWorkspace(model->activations_needed(),
                                std::max(model->pool_needed(), en::kPagedExtent)));
  ASSERT_TRUE(node.Start(llmp::base::Bytes(fixed + 32 * en::kPagedExtent)));
  ASSERT_TRUE(model->Register());
  ASSERT_TRUE(model->Bind());
  node.Run();
  rt::Llm* llm_ptr = model.get();
  rt::ServerTestAccess::models(server).push_back(std::move(model));
  rt::ServerTestAccess::SetResident(server, llm_ptr);
  rt::ServerTestAccess::started(server) = true;

  auto funded = std::make_shared<rt::RequestMemory>(4ULL << 20U, 4ULL << 20U);
  rt::service_detail::NodeBackend backend(server, cfg, funded, stderr);
  const auto refused = [&](const auto& res, int status, std::string_view code) {
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().status, status);
    EXPECT_EQ(res.error().code, code);
  };

  rt::api::SystemOneRequest decide_req;
  decide_req.model = entry.name;
  decide_req.state = "a";
  rt::api::SystemOneQuestion q1;
  q1.id = "q1";
  q1.type = rt::api::SystemOneQuestionType::kNoul;
  q1.prompt = "a";
  decide_req.questions = {q1};

  rt::api::AudioSpeechRequest speech_req;
  speech_req.model = entry.name;
  speech_req.input = "hello world";

  rt::api::AudioTranscriptionRequest trans_req;
  trans_req.model = entry.name;
  std::vector<float> test_pcm(1600, 0.1f);
  auto wav = llmp::base::EncodeWavPcm16(test_pcm, 16000, 1);
  ASSERT_TRUE(wav.has_value()) << wav.error();
  trans_req.audio = std::make_shared<const std::vector<std::uint8_t>>(std::move(*wav));

  rt::api::VideoJobRequest video_req;
  video_req.model = entry.name;
  video_req.prompt = "sunset over ocean";
  video_req.num_frames = 4;
  video_req.num_inference_steps = 2;

  RecordingImageExchange ex;
  refused(backend.Decide(decide_req, ex), 400, "invalid_model_type");
  refused(backend.SynthesizeSpeech(speech_req, ex), 400, "invalid_model_type");
  // A voice-cloning reference to a model that is no speech pipeline is the
  // model's refusal, not the reference's (C7).
  speech_req.reference_audio = std::vector<std::uint8_t>(16);
  refused(backend.SynthesizeSpeech(speech_req, ex), 400, "invalid_model_type");
  speech_req.reference_audio.reset();
  refused(backend.TranscribeAudio(trans_req, ex), 400, "invalid_model_type");
  refused(backend.GenerateVideo(video_req, ex), 400, "invalid_model_type");
  EXPECT_EQ(ex.admit_calls, 0U);
  EXPECT_EQ(ex.prefill_calls, 0U);
  EXPECT_EQ(ex.decode_calls, 0U);

  decide_req.model = speech_req.model = trans_req.model = video_req.model = "absent";
  refused(backend.Decide(decide_req, ex), 404, "model_not_found");
  refused(backend.SynthesizeSpeech(speech_req, ex), 404, "model_not_found");
  refused(backend.TranscribeAudio(trans_req, ex), 404, "model_not_found");
  refused(backend.GenerateVideo(video_req, ex), 404, "model_not_found");
  EXPECT_EQ(funded->used(), 0U);

  cfg.models = {entry};
  rt::service_detail::NodeBackend listing(server, cfg, funded, stderr);
  const auto models = listing.Models();
  ASSERT_EQ(models.size(), 1U);
  EXPECT_TRUE(models[0].chat);
  EXPECT_FALSE(models[0].audio);
  EXPECT_FALSE(models[0].speech);
  EXPECT_FALSE(models[0].transcription);
  EXPECT_FALSE(models[0].video);
  EXPECT_FALSE(models[0].vision);

  en::PagedModel* paged_model = &llm_ptr->paged();
  rt::ServerTestAccess::SetResident(server, nullptr);
  rt::ServerTestAccess::torn_down(server) = true;
  ASSERT_TRUE(node.TearDown({&paged_model, 1}));
  rt::ServerTestAccess::models(server).clear();
}

}  // namespace
