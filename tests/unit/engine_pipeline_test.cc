// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The composite pipeline runner (runtime/engine_pipeline.h) on the fake
// device backend: a real Llm token stage (the fake step source's logits
// mode, tests/support/fake_step_source.h, whose greedy chain is exact) and
// a real StagedExecution typed stage compiled by the spatial compiler from
// stored-spec data (BindPipelineTyped), its programs the fake lowering's
// below (each owner's input mapped to its output by a fixed formula, so
// every value says which request, row and channel it came from).
//
// - A speech-shaped batch: two requests' prompts joined in prompt waves,
//   their generations in decode waves, each request's generated tokens
//   staged into its own owner of one typed invocation, the outputs
//   returned per request; the branches cleared (no retained state).
// - The hidden-state edge: the requests' hidden prompts (I2's
//   Branch::BeginHiddenPrompt, joined) write their final-norm rows into the
//   typed stage's external ports, read by its token-rows root, equal bit for
//   bit to a plain hidden prompt's rows; a token stage without hidden shapes
//   is refused at Setup.
// - A video-shaped pipeline: the request edge and two carried typed stages.
// - The runner's lifecycle as one model: both halves' weights, closures
//   and reclaim candidates, the stream's fence acknowledged by both, the
//   same layout reusing the installed graphs, the batch bound.

#include "runtime/engine_pipeline.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "artifact_writer.h"
#include "components/spatial.h"
#include "kernels/ggml/capabilities.h"
#include "llm_fixture.h"
#include "providers/fake/fake_device_execution.h"
#include "runtime/voice.h"

namespace {
using namespace llmp::test_support::llm_fixture;
namespace co = llmp::components;
namespace sp = llmp::spec;
namespace ir = llmp::ir;
namespace fm = llmp::format;

struct TypedTrace {
  std::size_t built = 0, runs = 0, owners_run = 0;
};

// Each owner's input to its output (one input and one output an owner):
// I32 IDs [rows] to F32 {1, rows, C, 1} as id * 10 + c; F32 token rows
// [W, rows] to the channel layout {1, rows, W, 1} as 2 * value (the
// transpose the token-rows input root makes).
class OwnerMap final : public kn::StepProgram {
 public:
  OwnerMap(const kn::LowerInput& input, std::shared_ptr<TypedTrace> trace)
      : trace_(std::move(trace)), measuring_(input.addresses.measuring()) {
    ++trace_->built;
    const auto& graph = input.io.graph;
    std::uint64_t at = 0;
    const auto place = [&](std::uint64_t bytes) {
      const auto here = at;
      at += (bytes + 255) / 256 * 256;
      return input.addresses.activations + here;
    };
    for (std::size_t i = 0; i < input.io.inputs.size(); ++i) {
      const auto& in = graph.tensor(input.io.inputs[i]);
      const auto& out = graph.tensor(input.io.outputs[i]);
      Owner owner;
      owner.in_ne = in.shape().ne;
      owner.out_ne = out.shape().ne;
      owner.ids = in.format.encoding == fm::Encoding::kI32;
      owner.in_bytes = 4;
      for (auto n : owner.in_ne) owner.in_bytes *= n;
      owner.out_bytes = 4;
      for (auto n : owner.out_ne) owner.out_bytes *= n;
      inputs_.push_back({.device_address = place(owner.in_bytes),
                         .bytes = owner.in_bytes,
                         .tensor = input.io.inputs[i],
                         .segment = in.segment,
                         .kind = kn::InputKind::kStepBytes});
      outputs_.push_back({.device_address = place(owner.out_bytes),
                          .bytes = owner.out_bytes,
                          .tensor = input.io.outputs[i],
                          .segment = out.segment});
      owners_.push_back(owner);
    }
    scratch_ = std::max<std::uint64_t>(at, 512);
    uses_[0] = {.address = input.addresses.activations, .bytes = scratch_};
  }
  std::uint64_t scratch_bytes() const override { return scratch_; }
  std::uint64_t host_bytes() const override { return 1024; }
  std::uint64_t launches() const override { return 1; }
  std::span<const kn::InputSlot> inputs() const override { return inputs_; }
  std::span<const kn::OutputSlot> outputs() const override { return outputs_; }
  std::span<const kn::TensorUse> tensors() const override { return uses_; }
  std::expected<void, kn::StepFailure> Bind(kn::StepLaunch&) override {
    if (measuring_)
      return std::unexpected(kn::StepFailure{kn::StepError::kRejected, "measurement"});
    bound_ = true;
    return {};
  }
  std::expected<void, kn::StepFailure> Run(kn::StepLaunch&,
                                           llmp::providers::NativeStream stream) const override {
    if (!bound_) return std::unexpected(kn::StepFailure{kn::StepError::kRejected, "unbound"});
    ++trace_->runs;
    trace_->owners_run += owners_.size();
    std::vector<std::array<std::uint64_t, 2>> pairs;
    for (std::size_t i = 0; i < owners_.size(); ++i)
      pairs.push_back({inputs_[i].device_address, outputs_[i].device_address});
    auto queued =
        llmp::providers::fake::FakeDeviceExecution::Launch(stream, [owners = owners_, pairs] {
          for (std::size_t i = 0; i < owners.size(); ++i) {
            const auto& o = owners[i];
            auto* out = reinterpret_cast<float*>(pairs[i][1]);
            if (o.ids) {
              const auto* ids = reinterpret_cast<const std::int32_t*>(pairs[i][0]);
              const auto rows = o.out_ne[1], channels = o.out_ne[2];
              for (std::uint64_t c = 0; c < channels; ++c)
                for (std::uint64_t r = 0; r < rows; ++r)
                  out[c * rows + r] = static_cast<float>(ids[r] * 10 + static_cast<int>(c));
            } else if (o.in_ne[0] == 1 && o.in_ne == o.out_ne) {
              // Already in the channel layout (a request's input, a carry).
              const auto* in = reinterpret_cast<const float*>(pairs[i][0]);
              for (std::uint64_t k = 0; k < o.out_bytes / 4; ++k) out[k] = 2 * in[k];
            } else {
              const auto* in = reinterpret_cast<const float*>(pairs[i][0]);
              const auto width = o.in_ne[0], rows = o.in_ne[1];
              for (std::uint64_t c = 0; c < width; ++c)
                for (std::uint64_t r = 0; r < rows; ++r) out[c * rows + r] = 2 * in[r * width + c];
            }
          }
        });
    if (!queued) return std::unexpected(kn::StepFailure{kn::StepError::kUnknown, "queued"});
    return {};
  }

 private:
  struct Owner {
    std::array<std::uint64_t, 4> in_ne{}, out_ne{};
    std::uint64_t in_bytes = 0, out_bytes = 0;
    bool ids = false;
  };
  std::shared_ptr<TypedTrace> trace_;
  bool measuring_, bound_ = false;
  std::uint64_t scratch_ = 0;
  std::vector<Owner> owners_;
  std::vector<kn::InputSlot> inputs_;
  std::vector<kn::OutputSlot> outputs_;
  std::array<kn::TensorUse, 1> uses_{};
};

class TypedOwner final : public kn::BackendOwner {
 public:
  TypedOwner(kn::StepBackend backend, std::shared_ptr<en::ExecutionMetadataAllowance> payment)
      : backend_(std::move(backend)), payment_(std::move(payment)) {}
  const kn::StepBackend& backend() const override { return backend_; }
  bool Charge(std::uint64_t n) const override { return payment_->Charge(n); }
  void Release(std::uint64_t n) const override { payment_->Release(n); }
  std::expected<llmp::execution::BackendDeclaration, std::string> Ready() const override {
    const auto id = llmp::base::Sha256{}.Update("pipeline-owner-map").Finish();
    return llmp::execution::BackendDeclaration{id, id, id};
  }

 private:
  const kn::StepBackend backend_;
  std::shared_ptr<en::ExecutionMetadataAllowance> payment_;
};

constexpr std::uint64_t kHeadWidth = 8, kCodecWidth = 4;

// A typed stage alone (as PipelineAdmission makes one): a codec looking up
// each generated token, or a head normalizing each tap row.
sp::ModelSpec TypedAlone(bool tap, std::uint64_t width = kHeadWidth) {
  sp::Stage stage{.name = tap ? "head" : "codec",
                  .role = tap ? sp::StageRole::kEncoder : sp::StageRole::kVae,
                  .artifact = 0};
  stage.stream.width = tap ? width : kCodecWidth;
  sp::ComponentRef component{.kind = tap ? "norm.rms" : "embedding.token", .version = 1};
  if (tap) component.params.push_back({.name = "eps", .value = 1e-6});
  component.weights.push_back(
      {.role = tap ? "weight" : "table", .tensor = tap ? "head.norm" : "codec.table"});
  stage.layers.push_back({.components = {std::move(component)}});
  sp::ModelSpec spec{.pipeline = sp::PipelineKind::kImage, .stages = {std::move(stage)}};
  sp::Canonicalize(spec);
  return spec;
}

class EnginePipelineTest : public LlmFixture {
 protected:
  void TearDown() override {
    if (node_ && pipeline_) {
      if (node_->InRequest(0)) EXPECT_TRUE(node_->EndRequest(0));
      std::vector<en::PagedModel*> models;
      if (pipeline_->has_paged()) models.push_back(&pipeline_->paged());
      auto closed = node_->TearDown(models);
      EXPECT_TRUE(closed) << Why(closed);
    }
    pipeline_.reset();
    LlmFixture::TearDown();
  }

  // The token stage and the typed stage on one stream, as Server::Make
  // registers a composition, then set up, registered and bound as the
  // server starts a model.
  void StartPipeline(sp::PipelineEdgeKind kind, rt::HiddenExportRun hidden) {
    node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
        .compute_streams = compute_streams_, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
    ASSERT_TRUE(node_->Open());
    const std::uint64_t fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();
    // A request edge is a video-shaped pipeline: no token stage, two typed
    // stages (the second carried the first's export) on one component.
    const bool video = kind == sp::PipelineEdgeKind::kRequest;
    const bool tap = kind == sp::PipelineEdgeKind::kTap || video;
    // A tap edge reads the token stage's hidden rows (the fake's rows: its
    // head's kWidth values, published as hidden, I2), measured at setup
    // unless a test refuses them.
    const std::uint64_t width = video ? kHeadWidth : kWidth;
    if (kind == sp::PipelineEdgeKind::kTap) hidden_shapes_ = hidden_prompts_;
    sp::PipelineStages stages{.kind = video ? sp::PipelineKind::kVideo
                                      : tap ? sp::PipelineKind::kDecision
                                            : sp::PipelineKind::kSpeech,
                              .execution = {sp::StageExecution::kToken, sp::StageExecution::kTyped},
                              .token = 0,
                              .typed = {1},
                              .edges = {{.from = 0,
                                         .to = 1,
                                         .kind = kind,
                                         .tap = tap && !video ? "hidden" : "",
                                         .point = sp::TapPoint::kPostFinalNorm,
                                         .layer = 0,
                                         .width = tap && !video ? width : 0}}};
    if (video) {
      stages.execution = {sp::StageExecution::kTyped, sp::StageExecution::kTyped};
      stages.token.reset();
      stages.typed = {0, 1};
      stages.edges = {{.from = 0, .to = 0, .kind = sp::PipelineEdgeKind::kRequest},
                      {.from = 0, .to = 1, .kind = sp::PipelineEdgeKind::kCarry}};
    }
    auto token = std::make_shared<std::unique_ptr<rt::Llm>>(
        video
            ? nullptr
            : std::make_unique<rt::Llm>(*node_, entry_, Settings(false), roles_, 0, Build(false)));
    auto build = [this, stages, tap, video, width, token,
                  hidden =
                      std::move(hidden)]() -> std::expected<rt::EnginePipelineParts, std::string> {
      if (!video && !*token) return std::unexpected("the token stage was taken");
      rt::EnginePipelineParts parts{.stages = stages, .token = std::move(*token)};
      parts.hidden = std::move(hidden);
      parts.typed = [this, tap, video, width](
                        const rt::ModelSettings&,
                        rt::Llm*) -> std::expected<rt::EnginePipelineTyped, std::string> {
        auto admitted = en::ExecutionMetadataAllowance::Admit(node_->catalog(), node_->domain(),
                                                              8ULL << 20, 1ULL << 30, 1ULL << 20);
        if (!admitted) return std::unexpected(admitted.error());
        auto payment = *admitted;
        if (!payment->Charge(4ULL << 20)) return std::unexpected("fixture payment");
        // The real planning descriptors (the GGML set's) choose the typed
        // graph's implementations; the fake lowering below runs them.
        auto registry =
            llmp::execution::Registry::Create(llmp::kernels::ggml::PlanningImplementations());
        if (!registry) return std::unexpected("planning registry");
        auto held =
            std::make_shared<std::optional<llmp::execution::Registry>>(std::move(*registry));
        kn::StepBackend backend{
            .registry = &**held,
            .device = {.device_class = "sm_121", .arch = 121},
            .lower = [trace = typed_trace_](const kn::LowerInput& input)
                -> std::expected<std::unique_ptr<kn::StepProgram>, std::string> {
              if (input.token) return std::unexpected("unexpected token metadata");
              return std::make_unique<OwnerMap>(input, trace);
            }};
        auto owner = std::make_shared<TypedOwner>(backend, payment);
        backend.owner = owner;
        rt::EnginePipelineTyped out;
        out.backend = std::make_shared<const kn::StepBackend>(std::move(backend));
        out.keep =
            std::make_shared<std::pair<std::shared_ptr<TypedOwner>, decltype(held)>>(owner, held);
        out.architecture = "pipeline-owner-map";
        llmp::test::V1Plan artifact;
        artifact.groups = {
            {.layer = 0,
             .resources = {{.name = tap ? "head.norm" : "codec.table",
                            .format = ir::Dense(fm::Encoding::kF32,
                                                tap ? ir::ShapeOf({width})
                                                    : ir::ShapeOf({kCodecWidth, kWidth}))}}}};
        fs::create_directories(root_ / "typed");
        auto weights = std::make_unique<en::PagedWeights>();
        if (auto opened =
                weights->Open(llmp::test::Publish(root_ / "typed", llmp::test::Render(artifact)));
            !opened)
          return std::unexpected(opened.error());
        // Its one resource's reserved address (the executor reserves it at
        // Setup, before measuring), as a component artifact's would be.
        const auto* table = weights.get();
        out.weights.push_back({std::move(weights), {en::GroupPlace::kDevice}, {}});
        auto source = std::make_shared<rt::PipelineTypedSource>();
        source->first = stages_first_;
        source->stages = {TypedAlone(tap, width)};
        source->tables = {
            {{.name = tap ? "head.norm" : "codec.table",
              .format = ir::Dense(fm::Encoding::kF32,
                                  tap ? ir::ShapeOf({width}) : ir::ShapeOf({kCodecWidth, kWidth})),
              .part = fm::PartRole::kData}}};
        if (video) {
          // Two stages of one component: one weights slot.
          source->stages.push_back(TypedAlone(true));
          source->tables.push_back(source->tables.front());
          source->weights = {0, 0};
        }
        source->address = [table](std::size_t, std::string_view) {
          return table->resource_address(0);
        };
        source->charge = [payment, charges = typed_charges_](std::uint64_t n) {
          ++*charges;
          return payment->Charge(n);
        };
        source->release = [payment](std::uint64_t n) { payment->Release(n); };
        source->identity = llmp::base::Sha256{}.Update("fake-pipeline").Finish();
        rt::BindPipelineTyped(source, out);
        const std::array<std::int32_t, 1> zero{0};
        const std::array<float, kHeadWidth> zeros{};
        const std::array owners{rt::PipelineOwner{.rows = 1,
                                                  .staged = video ? std::as_bytes(std::span(zeros))
                                                            : tap
                                                                ? std::span<const std::byte>{}
                                                                : std::as_bytes(std::span(zero))}};
        auto geometry = out.batch_geometry(
            owners, std::make_shared<std::vector<rt::PipelineOutput>>(owners.size()));
        if (!geometry) return std::unexpected(geometry.error());
        out.geometry_keep = geometry->keep;
        out.identity = geometry->identity;
        out.stages = std::move(geometry->stages);
        out.request = std::move(geometry->request);
        out.launch = []() -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
          return std::make_unique<kn::RecordingLaunch>();
        };
        return out;
      };
      return parts;
    };
    stages_first_ = stages.edges.front();
    llmp::config::ModelEntry entry;
    entry.name = "pipeline";
    auto made = rt::MakeEnginePipeline(stages.kind, *node_, entry, rt::ModelSettings{}, 0,
                                       std::move(build));
    ASSERT_TRUE(made) << Failed(made).value_or("");
    pipeline_ = std::move(*made);
    auto set = pipeline_->Setup();
    if (!set && refused_setup_) {
      *refused_setup_ = set.error();
      return;
    }
    ASSERT_TRUE(set) << Why(set);
    ASSERT_TRUE(node_->MapWorkspace(pipeline_->activations_needed(),
                                    std::max(pipeline_->pool_needed(), kExtent)));
    auto started = node_->Start(Bytes(fixed + (128 * kExtent)));
    ASSERT_TRUE(started) << Why(started);
    auto registered = pipeline_->Register();
    ASSERT_TRUE(registered) << Why(registered);
    node_->Run();
    auto bound = pipeline_->Bind();
    ASSERT_TRUE(bound) << Why(bound);
  }

  std::unique_ptr<rt::EnginePipeline> pipeline_;
  std::shared_ptr<TypedTrace> typed_trace_ = std::make_shared<TypedTrace>();
  // Whether a tap pipeline's token stage measures hidden prompt shapes, and
  // where a test that expects Setup's refusal reads it.
  bool hidden_prompts_ = true;
  std::optional<std::string>* refused_setup_ = nullptr;
  // The spatial compiler's metadata charges: graphs compiled.
  std::shared_ptr<std::uint64_t> typed_charges_ = std::make_shared<std::uint64_t>(0);
  sp::PipelineEdge stages_first_{};
};

TEST_F(EnginePipelineTest, SpeechShapedBatchJoinsTokenWavesAndOneTypedInvocation) {
  ASSERT_NO_FATAL_FAILURE(StartPipeline(sp::PipelineEdgeKind::kTokens, {}));
  auto* speech = dynamic_cast<rt::EngineSpeech*>(pipeline_.get());
  ASSERT_NE(speech, nullptr);
  EXPECT_FALSE(pipeline_->llm());
  // No speaker encoder is bound: cloning from reference audio is refused (C7).
  EXPECT_FALSE(speech->voices().CanClone());
  rt::api::AudioSpeechRequest clone;
  clone.model = "speech";
  clone.input = "hi";
  clone.reference_audio = std::vector<std::uint8_t>(16);
  const auto refused = rt::RefuseCloning(clone, "speech", &speech->voices());
  ASSERT_TRUE(refused.has_value());
  EXPECT_EQ(refused->status, 400);
  EXPECT_EQ(refused->param, "reference_audio");
  const std::array prompts{Prompt(17, 3), Prompt(23, 5)};
  std::vector<rt::PipelineInput> inputs(2);
  for (std::size_t i = 0; i < 2; ++i) {
    inputs[i].tokens = prompts[i];
    inputs[i].max_tokens = 6;
  }
  const auto runs = typed_trace_->runs;
  auto out = pipeline_->Run(inputs);
  ASSERT_TRUE(out) << Failed(out).value_or("");
  ASSERT_EQ(out->size(), 2U);
  // One typed invocation for both requests (an owner each).
  EXPECT_EQ(typed_trace_->runs, runs + 1);
  // Both prompts joined in one prefill step, both generations in waves.
  EXPECT_GE(pipeline_->token()->counts().joined_prefill_steps, 1U);
  EXPECT_GE(pipeline_->token()->counts().joined_waves, 1U);
  for (std::size_t i = 0; i < 2; ++i) {
    const auto& result = (*out)[i];
    const auto chain = Chain(prompts[i], 6);
    // Generation stops at a stop token: what it generated is a prefix.
    ASSERT_FALSE(result.tokens.empty());
    ASSERT_LE(result.tokens.size(), chain.size());
    EXPECT_TRUE(std::equal(result.tokens.begin(), result.tokens.end(), chain.begin()));
    const auto rows = result.tokens.size();
    EXPECT_EQ(result.shape, (co::SpatialShape{1, rows, kCodecWidth, 1}));
    ASSERT_EQ(result.values.size(), rows * kCodecWidth);
    for (std::size_t c = 0; c < kCodecWidth; ++c)
      for (std::size_t r = 0; r < rows; ++r)
        EXPECT_EQ(result.values[c * rows + r],
                  static_cast<float>(result.tokens[r] * 10 + static_cast<int>(c)));
    // No retained state: the branch's conversation is gone.
    EXPECT_TRUE((**pipeline_->token()->branch(i)).history().empty());
  }
  EXPECT_FALSE(node_->InRequest(0));
}

// More requests than one prefill step joins (the token stage's
// prefill_wave_capacity: its components' joined segments): the prompts run
// in several joined waves, every request completes, one typed invocation
// takes the batch, and each request's result equals its own solo run.
TEST_F(EnginePipelineTest, ABatchPastTheWaveCapacityRunsInSeveralJoinedWaves) {
  slot_count_ = 6;
  wave_capacity_ = 2;
  ASSERT_NO_FATAL_FAILURE(StartPipeline(sp::PipelineEdgeKind::kTokens, {}));
  ASSERT_EQ(pipeline_->token()->prefill_wave_capacity(), 2U);
  ASSERT_GE(pipeline_->batch_capacity(), 6U);
  std::vector<rt::PipelineInput> inputs(6);
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    inputs[i].tokens = Prompt(5 + i, static_cast<std::int32_t>(3 + 2 * i));
    inputs[i].max_tokens = 4;
  }
  const auto joined = pipeline_->token()->counts().joined_prefill_steps;
  const auto runs = typed_trace_->runs;
  auto out = pipeline_->Run(inputs);
  ASSERT_TRUE(out) << Failed(out).value_or("");
  ASSERT_EQ(out->size(), inputs.size());
  // Six prompts in waves of at most two: at least two joined waves.
  EXPECT_GE(pipeline_->token()->counts().joined_prefill_steps, joined + 2);
  EXPECT_EQ(typed_trace_->runs, runs + 1);
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    EXPECT_EQ((*out)[i].tokens, Chain(inputs[i].tokens, 4)) << "request " << i;
    const std::array solo_input{inputs[i]};
    auto solo = pipeline_->Run(solo_input);
    ASSERT_TRUE(solo) << Failed(solo).value_or("");
    EXPECT_EQ((*solo)[0].tokens, (*out)[i].tokens) << "request " << i;
    EXPECT_EQ((*solo)[0].values, (*out)[i].values) << "request " << i;
    EXPECT_EQ((*solo)[0].shape, (*out)[i].shape) << "request " << i;
  }
}

TEST_F(EnginePipelineTest, SameLayoutReusesInstalledGraphsAndANewOneReplacesThem) {
  ASSERT_NO_FATAL_FAILURE(StartPipeline(sp::PipelineEdgeKind::kTokens, {}));
  std::vector<rt::PipelineInput> inputs(1);
  inputs[0].tokens = Prompt(9, 7);
  inputs[0].max_tokens = 4;
  auto first = pipeline_->Run(inputs);
  ASSERT_TRUE(first) << Failed(first).value_or("");
  // The fake chain has no stop token: every generation runs to its bound.
  ASSERT_EQ((*first)[0].tokens.size(), 4U);
  const auto built = typed_trace_->built;
  const auto charges = *typed_charges_;
  auto again = pipeline_->Run(inputs);
  ASSERT_TRUE(again) << Failed(again).value_or("");
  EXPECT_EQ((*again)[0].values, (*first)[0].values);
  // The same rows: the installed plan ran again (nothing lowered) and no
  // spatial graph was compiled (no compiler metadata charged).
  EXPECT_EQ(typed_trace_->built, built);
  EXPECT_EQ(*typed_charges_, charges);
  // Other rows: a new geometry, compiled and lowered (and its values its own).
  inputs[0].max_tokens = 2;
  auto shorter = pipeline_->Run(inputs);
  ASSERT_TRUE(shorter) << Failed(shorter).value_or("");
  ASSERT_EQ((*shorter)[0].tokens.size(), 2U);
  EXPECT_GT(typed_trace_->built, built);
  EXPECT_GT(*typed_charges_, charges);
  EXPECT_EQ((*shorter)[0].shape, (co::SpatialShape{1, 2, kCodecWidth, 1}));
  for (std::size_t c = 0; c < kCodecWidth; ++c)
    for (std::size_t r = 0; r < 2; ++r)
      EXPECT_EQ((*shorter)[0].values[c * 2 + r],
                static_cast<float>((*shorter)[0].tokens[r] * 10 + static_cast<int>(c)));
}

// A video-shaped pipeline: no token stage, the request's own typed input
// into the first of two typed stages (one component, one weights slot), the
// second carried the first's export, owner by owner (each owner's values
// say whose they are, so a crossed carry shows).
TEST_F(EnginePipelineTest, AVideoShapedPipelineCarriesEachOwnerThroughTwoTypedStages) {
  ASSERT_NO_FATAL_FAILURE(StartPipeline(sp::PipelineEdgeKind::kRequest, {}));
  ASSERT_NE(dynamic_cast<rt::EngineVideo*>(pipeline_.get()), nullptr);
  EXPECT_EQ(pipeline_->token(), nullptr);
  EXPECT_TRUE(pipeline_->has_paged());
  const std::array<std::uint32_t, 2> rows{3, 5};
  std::vector<rt::PipelineInput> inputs(2);
  std::array<std::vector<float>, 2> values;
  for (std::size_t q = 0; q < 2; ++q) {
    for (std::size_t k = 0; k < rows[q] * kHeadWidth; ++k)
      values[q].push_back(static_cast<float>(q * 1000 + k));
    const auto bytes = std::as_bytes(std::span(values[q]));
    inputs[q].input.assign(bytes.begin(), bytes.end());
    inputs[q].input_rows = rows[q];
  }
  const auto runs = typed_trace_->runs;
  auto out = pipeline_->Run(inputs);
  ASSERT_TRUE(out) << Failed(out).value_or("");
  // Each stage ran once for both owners.
  EXPECT_EQ(typed_trace_->runs, runs + 2);
  for (std::size_t q = 0; q < 2; ++q) {
    EXPECT_TRUE((*out)[q].tokens.empty());
    EXPECT_EQ((*out)[q].shape, (co::SpatialShape{1, rows[q], kHeadWidth, 1}));
    ASSERT_EQ((*out)[q].values.size(), values[q].size());
    for (std::size_t k = 0; k < values[q].size(); ++k)
      EXPECT_EQ((*out)[q].values[k], 4 * values[q][k]) << "owner " << q << " value " << k;
  }
  // The stream's fence is the typed executor's own, and it serves again.
  auto fenced = node_->RecoverAfterFence(pipeline_->paged());
  ASSERT_TRUE(fenced) << Why(fenced);
  ASSERT_TRUE(pipeline_->RecoverInPlace());
  auto again = pipeline_->Run(inputs);
  ASSERT_TRUE(again) << Failed(again).value_or("");
  for (std::size_t q = 0; q < 2; ++q) EXPECT_EQ((*again)[q].values, (*out)[q].values);
  // An input that is not its rows' bytes is refused before any work.
  inputs[1].input_rows = 4;
  EXPECT_FALSE(pipeline_->Run(inputs));
}

TEST_F(EnginePipelineTest, ACancelledBatchKeepsNothingAndTheNextOneRuns) {
  ASSERT_NO_FATAL_FAILURE(StartPipeline(sp::PipelineEdgeKind::kTokens, {}));
  std::vector<rt::PipelineInput> inputs(2);
  inputs[0].tokens = Prompt(11, 4);
  inputs[1].tokens = Prompt(8, 6);
  for (auto& input : inputs) input.max_tokens = 8;
  // Cancelled between units, after some token work.
  int units = 0;
  auto cancelled = pipeline_->Run(inputs, [&] { return ++units < 3; });
  ASSERT_FALSE(cancelled);
  EXPECT_EQ(cancelled.error(), "cancelled");
  EXPECT_FALSE(node_->InRequest(0));
  for (std::size_t i = 0; i < 2; ++i)
    EXPECT_TRUE((**pipeline_->token()->branch(i)).history().empty());
  auto out = pipeline_->Run(inputs);
  ASSERT_TRUE(out) << Failed(out).value_or("");
  for (std::size_t i = 0; i < 2; ++i) {
    const auto chain = Chain(inputs[i].tokens, 8);
    ASSERT_FALSE((*out)[i].tokens.empty());
    EXPECT_TRUE(std::equal((*out)[i].tokens.begin(), (*out)[i].tokens.end(), chain.begin()));
  }
}

// A tap edge whose token stage measured no hidden prompt shape cannot
// export its rows: Setup refuses, before any request.
TEST_F(EnginePipelineTest, ATapEdgeRefusesATokenStageWithoutHiddenShapes) {
  hidden_prompts_ = false;
  std::optional<std::string> refused;
  refused_setup_ = &refused;
  ASSERT_NO_FATAL_FAILURE(StartPipeline(sp::PipelineEdgeKind::kTap, rt::EngineHiddenExport()));
  ASSERT_TRUE(refused);
  EXPECT_NE(refused->find("no hidden shape measured"), std::string::npos) << *refused;
}

// The real hidden-state edge on the fake backend: each request's prompt a
// hidden prompt of the token stage (Branch::BeginHiddenPrompt, joined with
// its hidden peers), its final-norm rows written by the token stage's own
// jobs into the typed stage's external port, read by the typed graph's
// token-rows root, one typed invocation for the batch. The reference is a
// plain hidden prompt of the same rows into a port of the runner's own: the
// typed input equals those rows bit for bit (the fake lowering doubles the
// transposed rows, an exact F32 operation).
TEST_F(EnginePipelineTest, TheHiddenEdgeCarriesFinalNormRowsIntoTheTypedStage) {
  hidden_port_bytes_ = kExtent;
  ASSERT_NO_FATAL_FAILURE(StartPipeline(sp::PipelineEdgeKind::kTap, rt::EngineHiddenExport()));
  ASSERT_NE(dynamic_cast<rt::EngineDecision*>(pipeline_.get()), nullptr);
  ASSERT_NE(hidden_port_, 0U);
  std::vector<rt::PipelineInput> inputs(2);
  inputs[0].tokens = Prompt(6, 3);
  inputs[1].tokens = Prompt(9, 5);
  inputs[1].rows = {{.first = 1, .rows = 2}, {.first = 6, .rows = 1}};
  const auto runs = typed_trace_->runs;
  const auto joined_steps = pipeline_->token()->counts().joined_prefill_steps;
  auto out = pipeline_->Run(inputs);
  ASSERT_TRUE(out) << Failed(out).value_or("");
  EXPECT_EQ(typed_trace_->runs, runs + 1);
  // The pipeline's own hidden prompts joined (a joined prefill step ran).
  EXPECT_GT(pipeline_->token()->counts().joined_prefill_steps, joined_steps);
  EXPECT_FALSE(node_->InRequest(0));
  // The reference: the same prompts' hidden prompts, joined, into the
  // runner's own port (fake device memory is host memory).
  auto& token = *pipeline_->token();
  std::vector<rt::Llm::Branch*> branches{*token.branch(0), *token.branch(1)};
  for (auto* branch : branches) EXPECT_TRUE(branch->history().empty());
  ASSERT_TRUE(token.SelectBranches(branches));
  ASSERT_TRUE(node_->BeginRequest(0, pipeline_->request_closure(), "the reference"));
  const std::array<std::uint64_t, 2> rows{6, 3};
  const std::uint64_t row_bytes = kWidth * sizeof(float);
  std::vector<std::unique_ptr<rt::Llm::PromptSession>> sessions;
  for (std::size_t q = 0; q < 2; ++q) {
    auto begun = branches[q]->BeginHiddenPrompt(
        inputs[q].tokens, inputs[q].rows,
        {.address = hidden_port_ + q * rows[0] * row_bytes, .bytes = rows[q] * row_bytes});
    ASSERT_TRUE(begun) << Failed(begun).value_or("");
    sessions.push_back(std::move(*begun));
  }
  // Each session's other units alone, its chunks joined with its compatible
  // hidden peers' (as the pipeline runs them).
  bool joined = false;
  while (!sessions[0]->done() || !sessions[1]->done()) {
    std::vector<rt::Llm::PromptSession*> active;
    for (auto& session : sessions) {
      if (session->done()) continue;
      auto next = session->NextUnit();
      ASSERT_TRUE(next) << Failed(next).value_or("");
      if (next->phase != rt::Llm::PromptSession::Phase::kChunk) {
        ASSERT_TRUE(session->Advance());
        continue;
      }
      if (active.empty() || active.front()->CanJoin(*session)) active.push_back(session.get());
    }
    if (active.empty()) continue;
    joined = joined || active.size() == 2;
    const std::vector<rt::PrefillGoOn> go_on(active.size());
    ASSERT_TRUE(token.RunPromptWave(active, go_on));
  }
  // The hidden prompts joined (hidden sessions join hidden peers).
  EXPECT_TRUE(joined);
  for (std::size_t q = 0; q < 2; ++q) {
    EXPECT_EQ(sessions[q]->published_rows(), rows[q]);
    ASSERT_TRUE(sessions[q]->Finish());
    ASSERT_TRUE(branches[q]->Clear());
  }
  ASSERT_TRUE(node_->EndRequest(0));
  for (std::size_t q = 0; q < 2; ++q) {
    const auto* reference = reinterpret_cast<const float*>(hidden_port_ + q * rows[0] * row_bytes);
    // The fake's rows are not all zero: the comparison below has content.
    EXPECT_TRUE(
        std::any_of(reference, reference + rows[q] * kWidth, [](float v) { return v != 0; }));
    EXPECT_EQ((*out)[q].shape, (co::SpatialShape{1, rows[q], kWidth, 1}));
    ASSERT_EQ((*out)[q].values.size(), rows[q] * kWidth);
    for (std::size_t c = 0; c < kWidth; ++c)
      for (std::size_t r = 0; r < rows[q]; ++r) {
        const float expected = 2 * reference[r * kWidth + c];
        EXPECT_EQ(std::memcmp(&(*out)[q].values[c * rows[q] + r], &expected, sizeof(float)), 0)
            << "request " << q << " row " << r << " channel " << c;
      }
  }
  // Rows out of the prompt or out of order are refused before any work.
  inputs[1].rows = {{.first = 6, .rows = 1}, {.first = 1, .rows = 2}};
  EXPECT_FALSE(pipeline_->Run(inputs));
  inputs[1].rows = {{.first = 8, .rows = 2}};
  EXPECT_FALSE(pipeline_->Run(inputs));
}

TEST_F(EnginePipelineTest, OneModelToTheNodeBothHalvesWeightsClosuresReclaimAndFence) {
  ASSERT_NO_FATAL_FAILURE(StartPipeline(sp::PipelineEdgeKind::kTokens, {}));
  std::vector<rt::PipelineInput> inputs(1);
  inputs[0].tokens = Prompt(12, 2);
  inputs[0].max_tokens = 3;
  ASSERT_TRUE(pipeline_->Run(inputs));
  // Both halves' extents in what a load holds; the token stage's weights
  // and the typed executor's among the pipeline's.
  const auto& all = pipeline_->everything();
  const auto contains = [&](const llmp::catalog::Closure& closure) {
    return std::ranges::all_of(closure.extents, [&](const auto& e) {
      return std::ranges::binary_search(all.extents, e.first, {},
                                        [](const auto& p) { return p.first; });
    });
  };
  EXPECT_TRUE(contains(pipeline_->token()->everything()));
  std::vector<llmp::memory::ReclaimCandidate> candidates;
  pipeline_->ReclaimCandidates(0, true, candidates);
  // A typed stage's candidates carry bit 62; bit 63 names a token stage's
  // own encoder candidates, which pass through (engine_pipeline.cc).
  constexpr std::uint64_t kTypedBit = std::uint64_t{1} << 62U;
  const auto typed =
      std::ranges::count_if(candidates, [](const auto& c) { return (c.id & kTypedBit) != 0; });
  const auto token =
      std::ranges::count_if(candidates, [](const auto& c) { return (c.id & kTypedBit) == 0; });
  // Both halves offer their plans.
  EXPECT_GE(typed, 1);
  EXPECT_GE(token, 1);
  // A typed plan reclaimed frees its bytes; the next batch plans again.
  for (const auto& c : candidates)
    if ((c.id & kTypedBit) != 0 && c.kind == llmp::memory::ReclaimKind::kPlan) {
      EXPECT_GT(pipeline_->Reclaim(c.kind, c.id), 0U);
      break;
    }
  const auto built = typed_trace_->built;
  auto replanned = pipeline_->Run(inputs);
  ASSERT_TRUE(replanned) << Failed(replanned).value_or("");
  EXPECT_GT(typed_trace_->built, built);
  // No live conversation state outlives a pipeline run; the cleared slot's
  // zeroed backing is exposed via kept_state() as reclaimable discarded extents
  // and reused on the next run without evicting/remapping it.
  EXPECT_TRUE(pipeline_->state().empty());
  const auto kept = pipeline_->kept_state();
  EXPECT_FALSE(kept.empty());
  ASSERT_TRUE(node_->Call(
      [&]() -> llmp::engine::Status {
        for (const auto id : kept) {
          const auto view = node_->catalog().Describe(id);
          if (!view || view->state != llmp::catalog::ExtentState::kResident || !view->discarded ||
              view->leases != 0 || view->registrations != 0)
            return std::unexpected("kept_state extent is not resident discarded unheld");
        }
        return {};
      },
      "checking kept_state after pipeline run"));
  ASSERT_TRUE(pipeline_->Run(inputs));
  EXPECT_TRUE(pipeline_->state().empty());
  EXPECT_EQ(pipeline_->kept_state(), kept);
  // Under memory pressure, kept_state() is evictable for free, and a subsequent
  // run still succeeds cleanly.
  ASSERT_TRUE(node_->Evict(kept));
  ASSERT_TRUE(pipeline_->Run(inputs));
  EXPECT_TRUE(pipeline_->state().empty());
  // The stream's fence: both halves acknowledge it (the typed executor as
  // the stream's other model root), and the pipeline serves again.
  auto fenced = node_->RecoverAfterFence(pipeline_->paged());
  ASSERT_TRUE(fenced) << Why(fenced);
  ASSERT_TRUE(pipeline_->RecoverInPlace());
  auto after = pipeline_->Run(inputs);
  ASSERT_TRUE(after) << Failed(after).value_or("");
  EXPECT_EQ((*after)[0].values, (*replanned)[0].values);
  // A batch past the token stage's slots is refused, not queued.
  std::vector<rt::PipelineInput> wide(pipeline_->batch_capacity() + 1, inputs[0]);
  EXPECT_FALSE(pipeline_->Run(wide));
  // A caller holding the stream's lease: the batch opens its own.
  ASSERT_TRUE(node_->BeginRequest(0, pipeline_->request_closure(), "a caller's lease"));
  EXPECT_FALSE(pipeline_->Run(inputs));
  ASSERT_TRUE(node_->EndRequest(0));
}

TEST_F(EnginePipelineTest, SingleTypedStageRetainsGeometriesWhenBatchCapacityExceedsOne) {
  ASSERT_NO_FATAL_FAILURE(StartPipeline(sp::PipelineEdgeKind::kTokens, {}));
  ASSERT_GT(pipeline_->batch_capacity(), 1U);

  std::vector<rt::PipelineInput> one(1);
  one[0].tokens = Prompt(12, 2);
  one[0].max_tokens = 3;

  std::vector<rt::PipelineInput> two(2);
  two[0].tokens = Prompt(12, 2);
  two[0].max_tokens = 3;
  two[1].tokens = Prompt(12, 4);
  two[1].max_tokens = 3;

  const auto built0 = typed_trace_->built;
  ASSERT_TRUE(pipeline_->Run(one));
  const auto built1 = typed_trace_->built;
  EXPECT_GT(built1, built0);

  ASSERT_TRUE(pipeline_->Run(two));
  const auto built2 = typed_trace_->built;
  EXPECT_GT(built2, built1);

  // Switching back and forth between batch-1 and batch-2 geometries must reuse
  // the retained plans instead of wiping and rebuilding on every transition.
  ASSERT_TRUE(pipeline_->Run(one));
  EXPECT_EQ(typed_trace_->built, built2);
  ASSERT_TRUE(pipeline_->Run(two));
  EXPECT_EQ(typed_trace_->built, built2);
}

TEST(EnginePipelineTypedTest, MultiPartQuantizedWeightsResolveAllParts) {
  // Typed encoder stage with an EXL3 Trellis projection weight (kCodes +
  // kInputSigns + kOutputSigns + kCodebookMarker): BindPipelineTyped must
  // accept multi-part weights and resolve each part's device address.
  constexpr std::uint64_t kDim = 256;
  fm::TensorFormat trellis{};
  trellis.encoding = fm::Encoding::kExl3Trellis;
  trellis.layout = fm::Layout::kExl3Tiles;
  trellis.params.k_bits = 4;
  trellis.params.codebook = fm::Codebook::kMul1;
  trellis.shape = ir::ShapeOf({kDim, kDim});
  llmp::spec::ComponentRef proj{
      .kind = "projection.spatial",
      .version = 1,
      .params = {{.name = "in_channels", .value = static_cast<std::int64_t>(kDim)},
                 {.name = "out_channels", .value = static_cast<std::int64_t>(kDim)}},
      .weights = {
          {.role = "weight", .tensor = "blk.0.proj.trellis", .part = fm::PartRole::kCodes},
          {.role = "weight", .tensor = "blk.0.proj.suh", .part = fm::PartRole::kInputSigns},
          {.role = "weight", .tensor = "blk.0.proj.svh", .part = fm::PartRole::kOutputSigns},
          {.role = "weight", .tensor = "blk.0.proj.mul1", .part = fm::PartRole::kCodebookMarker},
      }};
  llmp::spec::ModelSpec stage{
      .pipeline = llmp::spec::PipelineKind::kImage,
      .stages = {{.name = "encoder",
                  .role = llmp::spec::StageRole::kEncoder,
                  .stream = {.width = kDim},
                  .layers = {{.components = {proj}}}}}};

  auto source = std::make_shared<rt::PipelineTypedSource>();
  source->first = {.from = 0, .to = 0, .kind = llmp::spec::PipelineEdgeKind::kRequest};
  source->stages = {stage};
  source->tables = {{
      {.name = "blk.0.proj.trellis", .format = trellis, .part = fm::PartRole::kCodes},
      {.name = "blk.0.proj.suh", .format = trellis, .part = fm::PartRole::kInputSigns},
      {.name = "blk.0.proj.svh", .format = trellis, .part = fm::PartRole::kOutputSigns},
      {.name = "blk.0.proj.mul1", .format = trellis, .part = fm::PartRole::kCodebookMarker},
  }};
  const std::map<std::string, std::uint64_t, std::less<>> addrs{
      {"blk.0.proj.trellis", 0x10000ULL},
      {"blk.0.proj.suh", 0x20000ULL},
      {"blk.0.proj.svh", 0x30000ULL},
      {"blk.0.proj.mul1", 0x40000ULL},
  };
  source->address = [addrs](std::size_t s, std::string_view name) -> std::uint64_t {
    if (s != 0) return 0;
    const auto it = addrs.find(name);
    return it == addrs.end() ? 0 : it->second;
  };
  source->charge = [](std::uint64_t) { return true; };
  source->release = [](std::uint64_t) {};
  source->identity = llmp::base::Sha256{}.Update("exl3-typed-test").Finish();

  rt::EnginePipelineTyped typed;
  rt::BindPipelineTyped(source, typed);

  const std::vector<std::byte> zeros(kDim * sizeof(float));
  const std::array owners{rt::PipelineOwner{.rows = 1, .staged = zeros}};
  auto geometry = typed.batch_geometry(
      owners, std::make_shared<std::vector<rt::PipelineOutput>>(owners.size()));
  ASSERT_TRUE(geometry) << geometry.error();
  ASSERT_EQ(geometry->stages.size(), 1U);
  const auto& prog = geometry->stages[0];
  ASSERT_EQ(prog.graph->weights().size(), 1U);
  const auto ref = prog.graph->weights()[0].ref;
  EXPECT_EQ(prog.addresses.weight(ref, fm::PartRole::kCodes), 0x10000ULL);
  EXPECT_EQ(prog.addresses.weight(ref, fm::PartRole::kInputSigns), 0x20000ULL);
  EXPECT_EQ(prog.addresses.weight(ref, fm::PartRole::kOutputSigns), 0x30000ULL);
  EXPECT_EQ(prog.addresses.weight(ref, fm::PartRole::kCodebookMarker), 0x40000ULL);
  EXPECT_EQ(prog.addresses.weight(ref, fm::PartRole::kData), 0ULL);
}

}  // namespace
