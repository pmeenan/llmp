// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Synthetic source construction only: no checkpoint, generation or timing.
#include <gtest/gtest.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

#include "artifact_writer.h"
#include "chat_tokenizer.h"
#include "expected_error.h"
#include "model/clef_pipeline.h"
#include "runtime/component_build.h"
#include "runtime/memory_guard.h"
#include "runtime/service_backend.h"
#include "runtime/serving.h"
#include "spec/stored.h"

namespace llmp::runtime {
struct ServerTestAccess {
  static engine::PagedNode& node(Server& s) { return s.node_; }
  static std::vector<std::unique_ptr<Served>>& models(Server& s) { return s.models_; }
  static Served*& resident(Server& s) { return s.resident_; }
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

  rt::Status PrepareRequest(const rt::ImageInput& input) override {
    last_seed = input.seed;
    last_width = input.width;
    last_height = input.height;
    last_steps = input.steps;
    last_output = input.output;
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
    std::error_code ec;
    fs::create_directories(last_output, ec);
    const std::size_t bytes = static_cast<std::size_t>(last_width ? last_width : 16) *
                              (last_height ? last_height : 16) * 4;
    std::vector<char> rgba(bytes, '\x7f');
    std::ofstream out(last_output / "image.rgba8", std::ios::binary);
    out.write(rgba.data(), static_cast<std::streamsize>(rgba.size()));
    return {};
  }
  rt::Status Abandon() override {
    ++abandon_calls;
    return {};
  }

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
  rt::ServerTestAccess::resident(server) = image_ptr;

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

  rt::ServerTestAccess::models(server).clear();
  rt::ServerTestAccess::resident(server) = nullptr;
  rt::ServerTestAccess::torn_down(server) = true;
  ASSERT_TRUE(node.TearDown({}));
}

TEST_F(ComponentStartupGpu, NodeBackendDecideChargesClefEvaluationWorkspaceBytes) {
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

  rt::Llm::ClefDecisionHead clef_head;
  clef_head.config.hidden_size = 8;
  clef_head.config.width = 8;
  clef_head.config.routing_layers = 1;
  clef_head.config.layers = 1;
  clef_head.config.heads = 2;
  clef_head.config.feedforward = 16;
  clef_head.vocab_size = 261;
  clef_head.output_embedding_table.assign(261 * 8, 0.1f);
  clef_head.weights.hidden_norm_weight.assign(8, 1.0f);
  clef_head.weights.hidden_norm_bias.assign(8, 0.0f);
  clef_head.weights.memory_projection_weight.assign(8 * 8, 0.1f);
  clef_head.weights.question_projection_weight.assign(8 * 8, 0.1f);
  clef_head.weights.option_question_projection_weight.assign(8 * 8, 0.1f);
  clef_head.weights.global_projection_weight.assign(8 * 8, 0.1f);
  clef_head.weights.option_context_projection_weight.assign(8 * 8, 0.1f);
  clef_head.weights.option_lexical_projection_weight.assign(8 * 8, 0.1f);
  clef_head.weights.type_embedding_weight.assign(3 * 8, 0.05f);
  clef_head.weights.evidence_layers.resize(1);
  clef_head.weights.evidence_layers[0].query_norm_weight.assign(8, 1.0f);
  clef_head.weights.evidence_layers[0].query_norm_bias.assign(8, 0.0f);
  clef_head.weights.evidence_layers[0].memory_norm_weight.assign(8, 1.0f);
  clef_head.weights.evidence_layers[0].memory_norm_bias.assign(8, 0.0f);
  clef_head.weights.evidence_layers[0].attention_in_proj_weight.assign(24 * 8, 0.05f);
  clef_head.weights.evidence_layers[0].attention_in_proj_bias.assign(24, 0.0f);
  clef_head.weights.evidence_layers[0].attention_out_proj_weight.assign(8 * 8, 0.05f);
  clef_head.weights.evidence_layers[0].attention_out_proj_bias.assign(8, 0.0f);
  clef_head.weights.evidence_layers[0].feedforward_norm_weight.assign(8, 1.0f);
  clef_head.weights.evidence_layers[0].feedforward_norm_bias.assign(8, 0.0f);
  clef_head.weights.evidence_layers[0].feedforward_0_weight.assign(16 * 8, 0.05f);
  clef_head.weights.evidence_layers[0].feedforward_0_bias.assign(16, 0.0f);
  clef_head.weights.evidence_layers[0].feedforward_3_weight.assign(8 * 16, 0.05f);
  clef_head.weights.evidence_layers[0].feedforward_3_bias.assign(8, 0.0f);
  clef_head.weights.option_summary_norm_weight.assign(8, 1.0f);
  clef_head.weights.option_summary_norm_bias.assign(8, 0.0f);
  clef_head.weights.layers.resize(1);
  clef_head.weights.layers[0].norm1_weight.assign(8, 1.0f);
  clef_head.weights.layers[0].norm1_bias.assign(8, 0.0f);
  clef_head.weights.layers[0].self_attn_in_proj_weight.assign(24 * 8, 0.05f);
  clef_head.weights.layers[0].self_attn_in_proj_bias.assign(24, 0.0f);
  clef_head.weights.layers[0].self_attn_out_proj_weight.assign(8 * 8, 0.05f);
  clef_head.weights.layers[0].self_attn_out_proj_bias.assign(8, 0.0f);
  clef_head.weights.layers[0].norm2_weight.assign(8, 1.0f);
  clef_head.weights.layers[0].norm2_bias.assign(8, 0.0f);
  clef_head.weights.layers[0].multihead_attn_in_proj_weight.assign(24 * 8, 0.05f);
  clef_head.weights.layers[0].multihead_attn_in_proj_bias.assign(24, 0.0f);
  clef_head.weights.layers[0].multihead_attn_out_proj_weight.assign(8 * 8, 0.05f);
  clef_head.weights.layers[0].multihead_attn_out_proj_bias.assign(8, 0.0f);
  clef_head.weights.layers[0].norm3_weight.assign(8, 1.0f);
  clef_head.weights.layers[0].norm3_bias.assign(8, 0.0f);
  clef_head.weights.layers[0].linear1_weight.assign(16 * 8, 0.05f);
  clef_head.weights.layers[0].linear1_bias.assign(16, 0.0f);
  clef_head.weights.layers[0].linear2_weight.assign(8 * 16, 0.05f);
  clef_head.weights.layers[0].linear2_bias.assign(8, 0.0f);
  clef_head.weights.field_norm_weight.assign(8, 1.0f);
  clef_head.weights.field_norm_bias.assign(8, 0.0f);
  clef_head.weights.option_norm_weight.assign(8, 1.0f);
  clef_head.weights.option_norm_bias.assign(8, 0.0f);
  clef_head.weights.residual_scorer_0_weight.assign(8 * 32, 0.05f);
  clef_head.weights.residual_scorer_0_bias.assign(8, 0.0f);
  clef_head.weights.residual_scorer_3_weight.assign(8, 0.1f);
  clef_head.weights.residual_scorer_3_bias.assign(1, 0.0f);
  clef_head.weights.prior_logit_scale = 0.0f;
  clef_head.weights.joint_logit_scale = 0.0f;
  clef_head.weights.residual_gate = 0.5f;
  clef_head.extract_hidden_states =
      [](std::span<const std::int32_t> tokens) -> std::expected<std::vector<float>, std::string> {
    return std::vector<float>(tokens.size() * 8, 0.25f);
  };
  model->SetClefDecisionHead(std::move(clef_head));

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
  rt::ServerTestAccess::resident(server) = llm_ptr;
  rt::ServerTestAccess::started(server) = true;

  rt::api::SystemOneRequest req;
  req.model = entry.name;
  req.state = "a";
  rt::api::SystemOneQuestion q1;
  q1.id = "q1";
  q1.type = rt::api::SystemOneQuestionType::kNoul;
  q1.prompt = "a";
  req.questions = {q1};

  // 1. Sufficient RequestMemory succeeds end-to-end
  {
    auto funded = std::make_shared<rt::RequestMemory>(1ULL << 20U, 1ULL << 20U);
    rt::service_detail::NodeBackend backend(server, cfg, funded, stderr);
    RecordingImageExchange ex;
    auto res = backend.Decide(req, ex);
    ASSERT_TRUE(res.has_value()) << res.error().message;
    EXPECT_EQ(res->answers.size(), 1U);
    EXPECT_EQ(funded->used(), 0U);
  }

  // 2. Underfunded preparation memory is refused before Clef question/prompt encoding
  {
    auto underfunded_prep = std::make_shared<rt::RequestMemory>(512, 512);
    rt::service_detail::NodeBackend backend(server, cfg, underfunded_prep, stderr);
    RecordingImageExchange ex;
    auto res = backend.Decide(req, ex);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().status, 413);
    EXPECT_EQ(res.error().code, "request_too_large");
    EXPECT_NE(res.error().message.find("decision prompt preparation"), std::string::npos)
        << res.error().message;
    EXPECT_EQ(underfunded_prep->used(), 0U);
  }

  // 3. Enough for preparation + PromptTokens::Hold + hidden_bytes (~20 KiB), but less than
  // hidden_bytes + ClefEvaluationWorkspaceBytes (~70 KiB): refused at workspace admission!
  {
    auto underfunded_ws = std::make_shared<rt::RequestMemory>(32768, 32768);
    rt::service_detail::NodeBackend backend(server, cfg, underfunded_ws, stderr);
    RecordingImageExchange ex;
    auto res = backend.Decide(req, ex);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().status, 413);
    EXPECT_EQ(res.error().code, "request_too_large");
    EXPECT_NE(res.error().message.find("decision hidden states and evaluation workspace"),
              std::string::npos)
        << res.error().message;
    EXPECT_EQ(underfunded_ws->used(), 0U);
  }

  // 4. Schema or state exceeding usable_ctx returns 400 context_length_exceeded and releases memory
  {
    auto funded = std::make_shared<rt::RequestMemory>(1ULL << 20U, 1ULL << 20U);
    rt::service_detail::NodeBackend backend(server, cfg, funded, stderr);
    RecordingImageExchange ex;
    rt::api::SystemOneRequest long_req = req;
    long_req.state = std::string(2048, 'a');
    auto res = backend.Decide(long_req, ex);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().status, 400);
    EXPECT_EQ(res.error().code, "context_length_exceeded");
    EXPECT_EQ(funded->used(), 0U);
  }

  // 5. Large instruction (~400 tokens + ~575 system/schema tokens = ~975 of 1023 usable context)
  //    succeeds end-to-end and releases all memory cleanly without reallocation overflow
  {
    auto funded = std::make_shared<rt::RequestMemory>(1ULL << 20U, 1ULL << 20U);
    rt::service_detail::NodeBackend backend(server, cfg, funded, stderr);
    RecordingImageExchange ex;
    rt::api::SystemOneRequest large_instr_req = req;
    large_instr_req.questions[0].prompt = std::string(400, 'a');
    auto res = backend.Decide(large_instr_req, ex);
    ASSERT_TRUE(res.has_value()) << res.error().message;
    EXPECT_EQ(res->answers.size(), 1U);
    EXPECT_EQ(funded->used(), 0U);
  }

  // 6. Large question ID with empty prompt/instructions accounts for all simultaneous ID copies
  //    (spec.question_id, encoded_questions.question_id, fallback instruction, and field_hdr):
  //    a 16 KiB ID exceeds a 32 KiB RequestMemory at preparation admission before allocation
  {
    auto underfunded_id = std::make_shared<rt::RequestMemory>(32768, 32768);
    rt::service_detail::NodeBackend backend(server, cfg, underfunded_id, stderr);
    RecordingImageExchange ex;
    rt::api::SystemOneRequest large_id_req = req;
    large_id_req.questions[0].id = std::string(16384, 'q');
    large_id_req.questions[0].prompt.clear();
    large_id_req.questions[0].instructions.reset();
    auto res = backend.Decide(large_id_req, ex);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().status, 413);
    EXPECT_EQ(res.error().code, "request_too_large");
    EXPECT_NE(res.error().message.find("decision prompt preparation"), std::string::npos)
        << res.error().message;
    EXPECT_EQ(underfunded_id->used(), 0U);
  }

  // 7. Quote/backslash-heavy kChoice options format into a single pre-reserved JSON buffer
  //    bounded by 4 * opt.size() + 128 temporary bytes (plus 3 * opt.size() persistent bytes):
  //    (a) a 4 KiB quote/backslash option exceeds a 32 KiB RequestMemory at preparation admission,
  //    (b) succeeds through preparation under the 4N allowance before failing context length, and
  //    (c) a quote/backslash-heavy option fitting within context succeeds end-to-end.
  {
    std::string heavy_4k;
    heavy_4k.reserve(4096);
    for (std::size_t i = 0; i < 2048; ++i) {
      heavy_4k += "\"\\";
    }
    rt::api::SystemOneRequest heavy_opt_req = req;
    heavy_opt_req.questions[0].type = rt::api::SystemOneQuestionType::kChoice;
    heavy_opt_req.questions[0].options = {heavy_4k, "ok"};

    auto underfunded_opt = std::make_shared<rt::RequestMemory>(32768, 32768);
    rt::service_detail::NodeBackend backend_under(server, cfg, underfunded_opt, stderr);
    RecordingImageExchange ex_under;
    auto res_under = backend_under.Decide(heavy_opt_req, ex_under);
    ASSERT_FALSE(res_under.has_value());
    EXPECT_EQ(res_under.error().status, 413);
    EXPECT_EQ(res_under.error().code, "request_too_large");
    EXPECT_NE(res_under.error().message.find("decision prompt preparation"), std::string::npos)
        << res_under.error().message;
    EXPECT_EQ(underfunded_opt->used(), 0U);

    auto funded_ctx = std::make_shared<rt::RequestMemory>(4ULL << 20U, 4ULL << 20U);
    rt::service_detail::NodeBackend backend_ctx(server, cfg, funded_ctx, stderr);
    RecordingImageExchange ex_ctx;
    auto res_ctx = backend_ctx.Decide(heavy_opt_req, ex_ctx);
    ASSERT_FALSE(res_ctx.has_value());
    EXPECT_EQ(res_ctx.error().status, 400);
    EXPECT_EQ(res_ctx.error().code, "context_length_exceeded");
    EXPECT_EQ(funded_ctx->used(), 0U);

    std::string heavy_short;
    heavy_short.reserve(64);
    for (std::size_t i = 0; i < 32; ++i) {
      heavy_short += "\"\\";
    }
    rt::api::SystemOneRequest short_heavy_req = req;
    short_heavy_req.questions[0].type = rt::api::SystemOneQuestionType::kChoice;
    short_heavy_req.questions[0].options = {heavy_short, "plain"};
    auto res_ok = backend_ctx.Decide(short_heavy_req, ex_ctx);
    ASSERT_TRUE(res_ok.has_value()) << res_ok.error().message;
    EXPECT_EQ(res_ok->answers.size(), 1U);
    EXPECT_EQ(funded_ctx->used(), 0U);
  }

  // 8. Bound and unbound SpeechSynthesizer, AudioTranscriber (including deferred
  //    DecodeAndWindowWav, V2-M2), and VideoGenerator callbacks on Served (V2-M4)
  {
    auto funded = std::make_shared<rt::RequestMemory>(4ULL << 20U, 4ULL << 20U);
    rt::service_detail::NodeBackend backend(server, cfg, funded, stderr);
    RecordingImageExchange ex;

    rt::api::AudioSpeechRequest speech_req;
    speech_req.model = entry.name;
    speech_req.input = "hello world";

    rt::api::AudioTranscriptionRequest trans_req;
    trans_req.model = entry.name;
    std::vector<float> test_pcm(1600, 0.1f);
    auto wav = llmp::model::EncodeWavPcm16(test_pcm, 16000, 1);
    ASSERT_TRUE(wav.has_value()) << wav.error();
    trans_req.audio_bytes = std::move(*wav);
    EXPECT_TRUE(trans_req.windows.empty());

    rt::api::VideoJobRequest video_req;
    video_req.model = entry.name;
    video_req.prompt = "sunset over ocean";
    video_req.num_frames = 4;
    video_req.num_inference_steps = 2;

    // Unbound: all three refuse with 400 invalid_model_type
    auto unbound_speech = backend.SynthesizeSpeech(speech_req, ex);
    ASSERT_FALSE(unbound_speech.has_value());
    EXPECT_EQ(unbound_speech.error().status, 400);
    EXPECT_EQ(unbound_speech.error().code, "invalid_model_type");

    auto unbound_trans = backend.TranscribeAudio(trans_req, ex);
    ASSERT_FALSE(unbound_trans.has_value());
    EXPECT_EQ(unbound_trans.error().status, 400);
    EXPECT_EQ(unbound_trans.error().code, "invalid_model_type");

    auto unbound_video = backend.GenerateVideo(video_req, ex);
    ASSERT_FALSE(unbound_video.has_value());
    EXPECT_EQ(unbound_video.error().status, 400);
    EXPECT_EQ(unbound_video.error().code, "invalid_model_type");

    // Bound: exercise ActivateFor, InRequest, step callbacks, deferred WAV decode, and error paths
    llm_ptr->SetSpeechSynthesizer(
        [](const rt::api::AudioSpeechRequest& r, const std::function<bool()>& step)
            -> std::expected<std::vector<std::uint8_t>, std::string> {
          if (!step()) return std::unexpected("step cancelled");
          if (r.input == "fail") return std::unexpected("synth failure");
          return std::vector<std::uint8_t>{0x52, 0x49, 0x46, 0x46};
        });
    llm_ptr->SetAudioTranscriber(
        [](const rt::api::AudioTranscriptionRequest& r, const std::function<bool()>& step)
            -> std::expected<rt::api::AudioTranscriptionResult, std::string> {
          if (!step()) return std::unexpected("step cancelled");
          if (r.windows.empty()) return std::unexpected("expected decoded windows");
          if (r.prompt == "fail") return std::unexpected("transcribe failure");
          rt::api::AudioTranscriptionResult res;
          res.text = "transcribed ok";
          res.language = "en";
          res.duration = r.duration_seconds;
          return res;
        });
    llm_ptr->SetVideoGenerator(
        [](const rt::api::VideoJobRequest& r, const std::function<bool()>& step)
            -> std::expected<std::vector<std::byte>, std::string> {
          if (!step()) return std::unexpected("step cancelled");
          if (r.prompt == "fail") return std::unexpected("video failure");
          return std::vector<std::byte>{std::byte{0x00}, std::byte{0x01}};
        });

    auto ok_speech = backend.SynthesizeSpeech(speech_req, ex);
    ASSERT_TRUE(ok_speech.has_value()) << ok_speech.error().message;
    EXPECT_EQ(ok_speech->size(), 4U);

    auto ok_trans = backend.TranscribeAudio(trans_req, ex);
    ASSERT_TRUE(ok_trans.has_value()) << ok_trans.error().message;
    EXPECT_EQ(ok_trans->text, "transcribed ok");

    auto ok_video = backend.GenerateVideo(video_req, ex);
    ASSERT_TRUE(ok_video.has_value()) << ok_video.error().message;
    EXPECT_EQ(ok_video->size(), 2U);

    speech_req.input = "fail";
    auto err_speech = backend.SynthesizeSpeech(speech_req, ex);
    ASSERT_FALSE(err_speech.has_value());
    EXPECT_EQ(err_speech.error().status, 500);

    trans_req.prompt = "fail";
    auto err_trans = backend.TranscribeAudio(trans_req, ex);
    ASSERT_FALSE(err_trans.has_value());
    EXPECT_EQ(err_trans.error().status, 500);

    video_req.prompt = "fail";
    auto err_video = backend.GenerateVideo(video_req, ex);
    ASSERT_FALSE(err_video.has_value());
    EXPECT_EQ(err_video.error().status, 500);
    EXPECT_EQ(funded->used(), 0U);
  }

  en::PagedModel* paged_model = &llm_ptr->paged();
  rt::ServerTestAccess::resident(server) = nullptr;
  rt::ServerTestAccess::torn_down(server) = true;
  ASSERT_TRUE(node.TearDown({&paged_model, 1}));
  rt::ServerTestAccess::models(server).clear();
}

}  // namespace
