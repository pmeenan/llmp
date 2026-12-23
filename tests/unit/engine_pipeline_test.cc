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
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "artifact_writer.h"
#include "components/spatial.h"
#include "components/step.h"
#include "engine/step_inputs.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/lower.h"
#include "kernels/ggml/measured_ranks.h"
#include "llm_fixture.h"
#include "providers/fake/fake_device_execution.h"
#include "runtime/component_admission.h"
#include "runtime/engine_decision_llm.h"
#include "runtime/engine_vision.h"
#include "runtime/service_request.h"
#include "runtime/voice.h"
#include "spec/mappings/drafters.h"
#include "spec/mappings/glm5.h"
#include "spec/spec.h"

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
  OwnerMap(const kn::LowerInput& input, std::shared_ptr<TypedTrace> trace,
           std::optional<kn::TensorUse> extra_weight = std::nullopt)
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
    uses_.push_back({.address = input.addresses.activations, .bytes = scratch_});
    if (extra_weight) uses_.push_back(*extra_weight);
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
  std::vector<kn::TensorUse> uses_;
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
        out.launch = [](llmp::providers::AddressRange)
            -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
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

TEST_F(EnginePipelineTest, OnDemandVisionEncoderEvictsWeightsOnlyAndPreservesCohortLease) {
  // FakeStepSource exposes kEmbeds as 1 F32 per row (embeds_row_bytes() == 4).
  constexpr std::uint64_t kFakeEmbedWidth = 1;
  media_shapes_ = true;
  node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
      .compute_streams = compute_streams_, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node_->Open());
  const std::uint64_t fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();

  auto encoder_build = [this]() -> std::expected<rt::VisionEncoderParts, std::string> {
    auto admitted = en::ExecutionMetadataAllowance::Admit(node_->catalog(), node_->domain(),
                                                          8ULL << 20, 1ULL << 30, 1ULL << 20);
    if (!admitted) return std::unexpected(admitted.error());
    auto payment = *admitted;
    if (!payment->Charge(4ULL << 20)) return std::unexpected("fixture payment");
    auto registry =
        llmp::execution::Registry::Create(llmp::kernels::ggml::PlanningImplementations());
    if (!registry) return std::unexpected("planning registry");
    auto held = std::make_shared<std::optional<llmp::execution::Registry>>(std::move(*registry));
    auto weight_addr = std::make_shared<std::uint64_t>(0);
    kn::StepBackend backend{
        .registry = &**held,
        .device = {.device_class = "sm_121", .arch = 121},
        .lower = [trace = typed_trace_, weight_addr](const kn::LowerInput& input)
            -> std::expected<std::unique_ptr<kn::StepProgram>, std::string> {
          if (input.token) return std::unexpected("unexpected token metadata");
          std::optional<kn::TensorUse> extra;
          if (*weight_addr != 0) {
            extra = kn::TensorUse{.address = *weight_addr,
                                  .bytes = kFakeEmbedWidth * sizeof(float),
                                  .role = ir::Role::kWeight};
          }
          return std::make_unique<OwnerMap>(input, trace, extra);
        }};
    auto owner = std::make_shared<TypedOwner>(backend, payment);
    backend.owner = owner;
    rt::EnginePipelineTyped typed;
    typed.backend = std::make_shared<const kn::StepBackend>(std::move(backend));
    typed.keep =
        std::make_shared<std::pair<std::shared_ptr<TypedOwner>, decltype(held)>>(owner, held);
    typed.architecture = "on-demand-vision-fake";
    const fm::Shape head_shape{.ne = {kFakeEmbedWidth, 1, 1, 1}, .rank = 1};
    llmp::test::V1Plan artifact;
    artifact.groups = {{.layer = 0,
                        .resources = {{.name = "head.norm",
                                       .format = ir::Dense(fm::Encoding::kF32, head_shape)}}}};
    fs::create_directories(root_ / "vis_on_demand");
    auto weights = std::make_unique<en::PagedWeights>();
    if (auto opened = weights->Open(
            llmp::test::Publish(root_ / "vis_on_demand", llmp::test::Render(artifact)));
        !opened)
      return std::unexpected(opened.error());
    const auto* table = weights.get();
    typed.weights.push_back({std::move(weights), {en::GroupPlace::kDevice}, {}});
    auto source = std::make_shared<rt::PipelineTypedSource>();
    source->first = sp::PipelineEdge{.from = 0, .to = 0, .kind = sp::PipelineEdgeKind::kRequest};
    source->stages = {TypedAlone(true, kFakeEmbedWidth)};
    source->tables = {{{.name = "head.norm",
                        .format = ir::Dense(fm::Encoding::kF32, head_shape),
                        .part = fm::PartRole::kData}}};
    source->address = [table, weight_addr](std::size_t, std::string_view) {
      const auto addr = table->resource_address(0);
      *weight_addr = addr;
      return addr;
    };
    source->charge = [payment](std::uint64_t n) { return payment->Charge(n); };
    source->release = [payment](std::uint64_t n) { payment->Release(n); };
    source->identity = llmp::base::Sha256{}.Update("fake-on-demand-vision").Finish();
    rt::BindPipelineTyped(source, typed);
    const std::array<float, kFakeEmbedWidth> zeros{};
    const std::array owners{rt::PipelineOwner{.rows = 1,
                                              .staged = std::as_bytes(std::span(zeros)),
                                              .shape = co::SpatialShape{1, 1, 1, 1}}};
    auto geometry = typed.batch_geometry(
        owners, std::make_shared<std::vector<rt::PipelineOutput>>(owners.size()));
    if (!geometry) return std::unexpected(geometry.error());
    typed.geometry_keep = geometry->keep;
    typed.identity = geometry->identity;
    typed.stages = std::move(geometry->stages);
    typed.request = std::move(geometry->request);
    typed.launch = [](llmp::providers::AddressRange)
        -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
      return std::make_unique<kn::RecordingLaunch>();
    };
    rt::VisionContract contract;
    contract.rows = 1;
    contract.width = kFakeEmbedWidth;
    contract.audio = true;  // 1-channel fake port matching kFakeEmbedWidth = 1
    contract.on_demand_encoder = true;
    contract.spans = rt::VisionSpans::kNone;
    return rt::VisionEncoderParts{.typed = std::move(typed), .contract = std::move(contract)};
  };

  auto layout = std::make_shared<rt::VisionLayout>();
  auto vision = std::make_unique<rt::VisionLlm>(
      *node_, entry_, Settings(false), roles_, 0, Build(false), rt::StartupReaderLoan{},
      std::vector<rt::VisionEncoderBuild>{encoder_build}, layout);
  auto setup = vision->Setup();
  ASSERT_TRUE(setup) << Why(setup);
  ASSERT_TRUE(
      node_->MapWorkspace(vision->activations_needed(), std::max(vision->pool_needed(), kExtent)));
  ASSERT_TRUE(node_->Start(Bytes(fixed + (128 * kExtent))));
  ASSERT_TRUE(vision->Register());
  node_->Run();
  ASSERT_TRUE(vision->Bind());

  // Encoder weight extents are NOT in activation_closure() when on_demand_encoder is true.
  const auto enc_weights = vision->encoder_weights();
  ASSERT_FALSE(enc_weights.empty());
  const auto& act = vision->activation_closure();
  for (const auto id : enc_weights) {
    EXPECT_FALSE(
        std::ranges::binary_search(act.extents, id, {}, [](const auto& p) { return p.first; }));
  }

  // Open an LLM cohort lease on the stream.
  const auto stream = vision->paged().stream();
  ASSERT_TRUE(node_->BeginRequest(stream, vision->Llm::request_closure(), "cohort"));
  ASSERT_TRUE(node_->InRequest(stream));

  rt::VisionImage img;
  img.width = 1;
  img.height = 1;
  img.pixels = 1;
  img.rows = 1;
  img.channels = 1;
  img.frames = 1;
  img.planes.assign(1, 1.0F);
  const std::array<const rt::VisionImage*, 1> batch{&img};

  // Encode under cohort lease: succeeds, evicts encoder weight extents ONLY,
  // and keeps the LLM cohort request open (InRequest == true).
  auto first = vision->Encode(batch);
  ASSERT_TRUE(first.has_value()) << first.error();
  EXPECT_TRUE(node_->InRequest(stream));
  ASSERT_TRUE(node_->Call(
      [&]() -> llmp::engine::Status {
        for (const auto id : enc_weights) {
          const auto view = node_->catalog().Describe(id);
          if (!view) return std::unexpected("missing encoder weight extent");
          if (view->state == llmp::catalog::ExtentState::kResident) {
            return std::unexpected("on-demand encoder weight extent remained resident");
          }
        }
        return {};
      },
      "checking on-demand encoder weights evicted"));

  // Repeated Encode() succeeds cleanly (StagedExecution stayed reusable).
  auto second = vision->Encode(batch);
  ASSERT_TRUE(second.has_value()) << second.error();
  EXPECT_TRUE(node_->InRequest(stream));

  EXPECT_TRUE(node_->EndRequest(stream));
  std::vector<en::PagedModel*> models{&vision->paged()};
  EXPECT_TRUE(node_->TearDown(models));
  vision.reset();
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
  llmp::spec::ModelSpec stage{.pipeline = llmp::spec::PipelineKind::kImage,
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

TEST(EnginePipelineTypedTest, DFlash2Bf16DraftHasNoMissingNumericalQualificationsUpTo32Rows) {
  namespace pl = llmp::planner;
  namespace kg = llmp::kernels::ggml;
  namespace rt = llmp::runtime;
  namespace ex = llmp::execution;
  namespace md = llmp::model;
  namespace kn = llmp::kernels;

  const auto registry =
      ex::Registry::Create(kg::PlanningImplementations(), kg::MeasuredRanks()).value();
  const pl::DeviceFacts gb10{
      .device_class = "sm_121",
      .arch = 121,
      .features = ex::FeaturesForArch(121),
      .device_model = "NVIDIA GB10",
      .multiprocessors = 48,
      .max_blocks_per_sm = 32,
      .l2_cache_bytes = 24ULL << 20U,
      .peak_bw_gbps = 273.0,
      .peak_bf16_tops = 1000.0,
      .peak_fp8_tops = 1000.0,
      .peak_int8_tops = 1000.0,
      .peak_fp4_tops = 1000.0,
  };

  // Construct minimal glm5_next EXL3 (1 KDA+Dense layer, 1 MLA+MoE layer, W=4096, KDA 64x128)
  // and 5-layer BF16 dflash2 drafter.
  constexpr std::uint64_t kWidth = 4096;
  constexpr std::uint64_t kHc = 4;
  constexpr std::uint64_t kHcMixes = (2 + kHc) * kHc;
  constexpr std::uint64_t kVocab = 154880;
  constexpr std::uint64_t kKdaHeads = 64;
  constexpr std::uint64_t kKdaDim = 128;
  constexpr std::uint64_t kKdaHd = kKdaHeads * kKdaDim;  // 8192
  constexpr std::uint64_t kConv = 4;
  constexpr std::uint64_t kMlaHeads = 20;
  constexpr std::uint64_t kQLora = 2048;
  constexpr std::uint64_t kKvLora = 512;
  constexpr std::uint64_t kQkNope = 192;
  constexpr std::uint64_t kVDim = 256;
  constexpr std::uint64_t kIdxHeads = 32;
  constexpr std::uint64_t kIdxDim = 128;
  constexpr std::uint64_t kIdxKpool = 4;
  constexpr std::uint64_t kDenseHidden = 10240;
  constexpr std::uint64_t kMoeHidden = 1024;
  constexpr std::uint64_t kExperts = 288;

  sp::Source tgt_src{.architecture = "glm5_next", .container = "exl3"};
  std::vector<sp::SourceValue> tgt_vals{
      {"block_count", std::int64_t{6}},
      {"context_length", std::int64_t{262144}},
      {"embedding_length", static_cast<std::int64_t>(kWidth)},
      {"hyper_connection.count", static_cast<std::int64_t>(kHc)},
      {"attention.layer_norm_rms_epsilon", 1e-5},
      {"hyper_connection.epsilon", 1e-6},
      {"hyper_connection.sinkhorn_iterations", std::int64_t{20}},
      {"layer_types", std::string("kmkkkk")},
      {"leading_dense_block_count", std::int64_t{1}},
      {"kda.head_count", static_cast<std::int64_t>(kKdaHeads)},
      {"kda.head_dim", static_cast<std::int64_t>(kKdaDim)},
      {"ssm.conv_kernel", static_cast<std::int64_t>(kConv)},
      {"kda.gate_lower_bound", -5.0},
      {"attention.head_count", static_cast<std::int64_t>(kMlaHeads)},
      {"attention.q_lora_rank", static_cast<std::int64_t>(kQLora)},
      {"attention.kv_lora_rank", static_cast<std::int64_t>(kKvLora)},
      {"attention.qk_nope_length", static_cast<std::int64_t>(kQkNope)},
      {"rope.dimension_count", std::int64_t{0}},
      {"attention.value_length_mla", static_cast<std::int64_t>(kVDim)},
      {"attention.mla_use_nope", true},
      {"attention.indexer.head_count", static_cast<std::int64_t>(kIdxHeads)},
      {"attention.indexer.key_length", static_cast<std::int64_t>(kIdxDim)},
      {"attention.indexer.top_k", std::int64_t{2048}},
      {"attention.indexer.kpool", static_cast<std::int64_t>(kIdxKpool)},
      {"attention.indexer.select_tail", true},
      {"feed_forward_length", static_cast<std::int64_t>(kDenseHidden)},
      {"expert_feed_forward_length", static_cast<std::int64_t>(kMoeHidden)},
      {"expert_count", static_cast<std::int64_t>(kExperts)},
      {"expert_used_count", std::int64_t{8}},
      {"expert_weights_norm", true},
      {"expert_weights_scale", 2.5},
      {"swiglu_limit", 10.0},
      {"hidden_act", std::string("silu")},
      {"scoring_func", std::string("sigmoid")},
      {"topk_method", std::string("noaux_tc")},
      {"moe_router_dtype", std::string("float32")},
      {"n_group", std::int64_t{1}},
      {"topk_group", std::int64_t{1}},
      {"n_shared_experts", std::int64_t{1}},
      {"num_nextn_predict_layers", std::int64_t{0}},
      {"attention_bias", false},
      {"tie_word_embeddings", false},
      {"mhc", true},
      {"index_kpool_compress", true},
  };
  auto add_dense = [&](sp::Source& s, std::string name, fm::Encoding enc,
                       std::vector<std::uint64_t> ne, bool experts = false) {
    fm::Shape sh{};
    sh.rank = static_cast<std::uint8_t>(ne.size());
    for (std::size_t i = 0; i < ne.size(); ++i) sh.ne[i] = ne[i];
    s.tensors.push_back({.name = std::move(name),
                         .format = fm::TensorFormat{.encoding = enc, .shape = sh},
                         .part = fm::PartRole::kData,
                         .experts = experts});
  };
  auto add_exl3 = [&](sp::Source& s, const std::string& prefix, std::uint64_t k, std::uint64_t n,
                      std::uint8_t k_bits, bool half_bit, std::uint64_t exps = 0) {
    fm::Shape sh{.ne = {k, n, exps == 0 ? 1 : exps, 1},
                 .rank = static_cast<std::uint8_t>(exps == 0 ? 2 : 3)};
    fm::TensorFormat f{
        .encoding = fm::Encoding::kExl3Trellis,
        .params = {.k_bits = k_bits, .codebook = fm::Codebook::kMul1, .half_bit = half_bit},
        .layout = fm::Layout::kExl3Tiles,
        .shape = sh};
    for (auto role : {fm::PartRole::kCodes, fm::PartRole::kInputSigns, fm::PartRole::kOutputSigns,
                      fm::PartRole::kCodebookMarker}) {
      s.tensors.push_back(
          {.name = prefix + ".weight", .format = f, .part = role, .experts = exps > 0});
    }
  };
  add_dense(tgt_src, "token_embd.weight", fm::Encoding::kBF16, {kWidth, kVocab});
  add_dense(tgt_src, "output_norm.weight", fm::Encoding::kBF16, {kWidth});
  add_dense(tgt_src, "output.weight", fm::Encoding::kBF16, {kWidth, kVocab});
  for (int l = 0; l < 6; ++l) {
    const std::string p = std::format("blk.{}.", l);
    add_dense(tgt_src, p + "hc_attn_fn.weight", fm::Encoding::kF32, {kWidth * kHc, kHcMixes});
    add_dense(tgt_src, p + "hc_attn_base.weight", fm::Encoding::kF32, {kHcMixes});
    add_dense(tgt_src, p + "hc_attn_scale.weight", fm::Encoding::kF32, {3});
    add_dense(tgt_src, p + "attn_norm.weight", fm::Encoding::kBF16, {kWidth});
    add_dense(tgt_src, p + "hc_ffn_fn.weight", fm::Encoding::kF32, {kWidth * kHc, kHcMixes});
    add_dense(tgt_src, p + "hc_ffn_base.weight", fm::Encoding::kF32, {kHcMixes});
    add_dense(tgt_src, p + "hc_ffn_scale.weight", fm::Encoding::kF32, {3});
    add_dense(tgt_src, p + "ffn_norm.weight", fm::Encoding::kBF16, {kWidth});
    if (l != 1) {
      add_exl3(tgt_src, p + "attn_qkv", kWidth, 3 * kKdaHd, 5, false);
      add_dense(tgt_src, p + "ssm_conv1d.weight", fm::Encoding::kBF16, {kConv, 1, 3 * kKdaHd});
      add_dense(tgt_src, p + "ssm_f_a.weight", fm::Encoding::kF16, {kWidth, kKdaDim});
      add_dense(tgt_src, p + "ssm_f_b.weight", fm::Encoding::kF16, {kKdaDim, kKdaHd});
      add_dense(tgt_src, p + "ssm_dt.bias", fm::Encoding::kF32, {kKdaHd});
      add_dense(tgt_src, p + "ssm_a", fm::Encoding::kF32, {kKdaHeads});
      add_dense(tgt_src, p + "ssm_beta.weight", fm::Encoding::kF16, {kWidth, kKdaHeads});
      add_dense(tgt_src, p + "ssm_g_a.weight", fm::Encoding::kF16, {kWidth, kKdaDim});
      add_dense(tgt_src, p + "ssm_g_b.weight", fm::Encoding::kF16, {kKdaDim, kKdaHd});
      add_dense(tgt_src, p + "ssm_norm.weight", fm::Encoding::kBF16, {kKdaDim});
      add_exl3(tgt_src, p + "attn_output", kKdaHd, kWidth, 5, false);
    } else {
      add_exl3(tgt_src, p + "attn_q_a", kWidth, kQLora, 5, false);
      add_dense(tgt_src, p + "attn_q_a_norm.weight", fm::Encoding::kBF16, {kQLora});
      add_exl3(tgt_src, p + "attn_q_b", kQLora, kMlaHeads * kQkNope, 5, false);
      add_exl3(tgt_src, p + "attn_kv_a_mqa", kWidth, kKvLora, 5, false);
      add_dense(tgt_src, p + "attn_kv_a_norm.weight", fm::Encoding::kBF16, {kKvLora});
      add_dense(tgt_src, p + "attn_kv_b.weight", fm::Encoding::kF16,
                {kKvLora, kMlaHeads * (kQkNope + kVDim)});
      add_exl3(tgt_src, p + "attn_output", kMlaHeads * kVDim, kWidth, 5, false);
      add_exl3(tgt_src, p + "indexer.wq_b", kQLora, kIdxHeads * kIdxDim, 6, false);
      add_dense(tgt_src, p + "indexer.wk.weight", fm::Encoding::kF16, {kWidth, kIdxDim});
      add_dense(tgt_src, p + "indexer.k_norm.weight", fm::Encoding::kF16, {kIdxDim});
      add_dense(tgt_src, p + "indexer.k_norm.bias", fm::Encoding::kF16, {kIdxDim});
      add_dense(tgt_src, p + "indexer.weights_proj.weight", fm::Encoding::kF16,
                {kWidth, kIdxHeads});
      add_dense(tgt_src, p + "indexer.kpool_gate.weight", fm::Encoding::kF16, {kWidth, kIdxDim});
      add_dense(tgt_src, p + "indexer.kpool_ape.weight", fm::Encoding::kF32, {kIdxDim, kIdxKpool});
    }
    if (l == 0) {
      add_exl3(tgt_src, p + "ffn_gate", kWidth, kDenseHidden, 5, false);
      add_exl3(tgt_src, p + "ffn_up", kWidth, kDenseHidden, 5, false);
      add_exl3(tgt_src, p + "ffn_down", kDenseHidden, kWidth, 5, false);
    } else {
      add_dense(tgt_src, p + "ffn_gate_inp.weight", fm::Encoding::kF16, {kWidth, kExperts});
      add_dense(tgt_src, p + "exp_probs_b.bias", fm::Encoding::kF32, {kExperts});
      add_exl3(tgt_src, p + "ffn_gate_shexp", kWidth, kMoeHidden, 5, false);
      add_exl3(tgt_src, p + "ffn_up_shexp", kWidth, kMoeHidden, 5, false);
      add_exl3(tgt_src, p + "ffn_down_shexp", kMoeHidden, kWidth, 5, false);
      add_exl3(tgt_src, p + "ffn_gate_exps", kWidth, kMoeHidden, 2, true, kExperts);
      add_exl3(tgt_src, p + "ffn_up_exps", kWidth, kMoeHidden, 2, true, kExperts);
      add_exl3(tgt_src, p + "ffn_down_exps", kMoeHidden, kWidth, 2, true, kExperts);
    }
  }
  const auto& glm5_map = sp::mappings::Glm5NextMapping();
  auto tgt_spec = sp::Synthesize(glm5_map, tgt_src, tgt_vals);
  ASSERT_TRUE(tgt_spec) << tgt_spec.error();

  // Build 5-layer BF16 dflash2 drafter over tgt_spec.
  sp::Source dft_src{.architecture = "dflash2", .container = "safetensors"};
  add_dense(dft_src, "fc.weight", fm::Encoding::kBF16, {5 * kWidth, kWidth});
  add_dense(dft_src, "enc.output_norm.weight", fm::Encoding::kBF16, {kWidth});
  add_dense(dft_src, "output_norm.weight", fm::Encoding::kBF16, {kWidth});
  for (int l = 0; l < 5; ++l) {
    const std::string p = std::format("blk.{}.", l);
    add_dense(dft_src, p + "attn_norm.weight", fm::Encoding::kBF16, {kWidth});
    add_dense(dft_src, p + "attn_q.weight", fm::Encoding::kBF16, {kWidth, 32ULL * 128ULL});
    add_dense(dft_src, p + "attn_k.weight", fm::Encoding::kBF16, {kWidth, 4ULL * 128ULL});
    add_dense(dft_src, p + "attn_v.weight", fm::Encoding::kBF16, {kWidth, 4ULL * 128ULL});
    add_dense(dft_src, p + "attn_output.weight", fm::Encoding::kBF16, {32ULL * 128ULL, kWidth});
    add_dense(dft_src, p + "attn_q_norm.weight", fm::Encoding::kBF16, {128});
    add_dense(dft_src, p + "attn_k_norm.weight", fm::Encoding::kBF16, {128});
    add_dense(dft_src, p + "attn_conv_base", fm::Encoding::kF32, {kWidth, 2, 2});
    add_dense(dft_src, p + "attn_conv_proj.weight", fm::Encoding::kBF16,
              {kWidth, 2ULL * 2ULL * (kWidth / 16ULL)});
    add_dense(dft_src, p + "ffn_norm.weight", fm::Encoding::kBF16, {kWidth});
    add_dense(dft_src, p + "ffn_gate.weight", fm::Encoding::kBF16, {kWidth, 12288});
    add_dense(dft_src, p + "ffn_up.weight", fm::Encoding::kBF16, {kWidth, 12288});
    add_dense(dft_src, p + "ffn_down.weight", fm::Encoding::kBF16, {12288, kWidth});
    add_dense(dft_src, p + "ffn_conv_base", fm::Encoding::kF32, {kWidth, 2, 2});
    add_dense(dft_src, p + "ffn_conv_proj.weight", fm::Encoding::kBF16,
              {kWidth, 2ULL * 2ULL * (kWidth / 16ULL)});
  }
  add_dense(dft_src, "selector_hidden.weight", fm::Encoding::kBF16, {kWidth, 8});
  add_dense(dft_src, "selector_predecessor.weight", fm::Encoding::kBF16, {8, kVocab});
  add_dense(dft_src, "selector_successor.weight", fm::Encoding::kBF16, {8, kVocab});
  const std::vector<sp::SourceValue> dft_vals{
      {"block_count", std::int64_t{5}},
      {"context_length", std::int64_t{262144}},
      {"embedding_length", static_cast<std::int64_t>(kWidth)},
      {"feed_forward_length", std::int64_t{12288}},
      {"attention.head_count", std::int64_t{32}},
      {"attention.head_count_kv", std::int64_t{4}},
      {"attention.key_length", std::int64_t{128}},
      {"attention.layer_norm_rms_epsilon", 1e-5},
      {"rope.freq_base", 10000000.0},
      {"rope.scaling.type", std::string("default")},
      {"attention.causal", true},
      {"use_sliding_window", true},
      {"tie_word_embeddings", false},
      {"attention_bias", false},
      {"hidden_act", std::string("silu")},
      {"layer_types", std::vector<std::int64_t>{1, 1, 1, 1, 1}},
      {"dflash.block_size", std::int64_t{8}},
      {"conv_kernel_size", std::int64_t{2}},
      {"conv_group_size", std::int64_t{16}},
      {"selector_top_k", std::int64_t{16}},
      {"target_layers", std::vector<std::int64_t>{0, 1, 2, 3, 4}},
      {"tokenizer.ggml.mask_token_id", std::int64_t{154856}},
      {"attention.sliding_window", std::int64_t{2048}},
  };
  const auto& dft_map = sp::mappings::Dflash2HfMapping();
  auto composed = sp::ComposeDrafter(*tgt_spec, glm5_map, dft_map, dft_src, dft_vals);
  ASSERT_TRUE(composed) << composed.error();

  auto t_layout = co::StageLayout(*composed, 0, 16384, 4);
  auto d_layout = co::StageLayout(*composed, 1, 16384, 4);
  ASSERT_TRUE(t_layout && d_layout);
  const std::array<const md::StateLayoutDerived*, 2> layouts{&*t_layout, &*d_layout};
  const std::array<std::span<const sp::SourceTensor>, 2> tables{tgt_src.tensors, dft_src.tensors};
  auto funder = std::make_shared<const kn::ConstructionFunder>([](std::uint64_t) { return true; },
                                                               [](std::uint64_t) {});

  // 1. Inspect DFlash2 BF16 at rows=8, 16, 32.
  {
    auto dft_pol_str = sp::DefaultPolicy(dft_map, dft_vals, {.context = 16384, .slots = 4}, {});
    ASSERT_TRUE(dft_pol_str) << dft_pol_str.error();
    pl::Policy pol = dft_pol_str->empty() ? pl::Policy{} : pl::ParsePolicy(*dft_pol_str).value();
    const std::array<llmp::artifact::Source, 1> orig{llmp::artifact::Source{
        .name = "model.safetensors", .bytes = llmp::base::Bytes(1000000ULL)}};
    auto num = rt::AdmittedNumerics(*composed, dft_src, orig, composed->Digest(),
                                    {.context = 16384, .slots = 4}, 1, gb10, funder);
    ASSERT_TRUE(num) << num.error();
    pol.numerical = std::move(*num);
    pol.active_stage = 1;
    const co::Bindings bindings{
        .tensors = dft_src.tensors, .state = &*d_layout, .stages = layouts, .artifacts = tables};
    const auto instances = co::InstancesOf(*composed, 1).value();
    const auto kind_of = [&](std::uint16_t comp) -> std::string_view {
      for (const auto& layer : instances.layers)
        for (const auto& inst : layer)
          if (inst.index == comp) return inst.def->kind;
      if (instances.embedding && instances.embedding->index == comp)
        return instances.embedding->def->kind;
      if (instances.output && instances.output->index == comp) return instances.output->def->kind;
      return "?";
    };
    for (const std::uint32_t rows : {8U, 16U, 24U, 32U}) {
      const pl::StepShape shape{
          .stage = 1,
          .phase = pl::Phase::kDraft,
          .segments = {{.rows = rows, .past = 64, .read_cells = 16384, .outputs = rows}}};
      auto step = co::BuildStep(*composed, 1, shape, bindings);
      ASSERT_TRUE(step) << step.error();
      std::vector<ir::TensorId> staged;
      for (const auto& inp : step->inputs) {
        if (inp.kind != co::InputKind::kCellPositions) staged.push_back(inp.tensor);
      }
      auto plan =
          pl::Plan(step->graph.Clone(), registry, gb10, pol,
                   {.staged = staged,
                    .written = &kg::WrittenBytes,
                    .within = &kg::WithinRoot,
                    .shape = &shape,
                    .root_alignment =
                        [](const ir::Graph& g, ir::TensorId r) {
                          const auto op = g.node(g.producer(r)).key.op;
                          return (op == ir::Op::kWeight || op == ir::Op::kState) ? 256ULL : 0ULL;
                        },
                    .activation_alignment = 256});
      ASSERT_TRUE(plan) << plan.error().detail;
      for (const auto& m : plan->missing_numerical) {
        ADD_FAILURE() << "rows=" << rows << " missing: change=" << static_cast<int>(m.change)
                      << " arch=" << m.device_arch << " comp=" << m.component << " ("
                      << kind_of(m.component) << ") anchor=" << ir::OpKeyName(m.anchor);
      }
      EXPECT_TRUE(plan->missing_numerical.empty())
          << "rows=" << rows << " unexpected missing_numerical=" << plan->missing_numerical.size();
    }
  }
}

TEST(LlmDecisionModelTest, RequestRulesEnforcePerReadCapsOptionsAndRejectStringCriteria) {
  llmp::spec::DecisionLmHeadConfig cfg;
  cfg.max_questions = 4;
  cfg.max_options_per_question = 4;
  cfg.max_total_options = 5;

  rt::api::SystemOneRequest two_choice;
  two_choice.questions.resize(2);
  for (std::size_t i = 0; i < 2; ++i) {
    two_choice.questions[i].id = "q" + std::to_string(i);
    two_choice.questions[i].type = rt::api::SystemOneQuestionType::kChoice;
    two_choice.questions[i].options = {"a", "b", "c"};
  }
  // state_sees_own_question enforces max_candidates_per_read PER READ (3 <= 5 passes).
  EXPECT_TRUE(rt::LlmDecisionModel::ValidateRequestRules(
                  two_choice, cfg, llmp::spec::DecisionAttentionLayout::kStateSeesOwnQuestion)
                  .has_value());
  // Shared-state layouts enforce max_candidates_per_read across all questions (6 > 5 fails).
  EXPECT_FALSE(rt::LlmDecisionModel::ValidateRequestRules(
                   two_choice, cfg, llmp::spec::DecisionAttentionLayout::kStateSeesNoQuestions)
                   .has_value());
  EXPECT_FALSE(rt::LlmDecisionModel::ValidateRequestRules(
                   two_choice, cfg, llmp::spec::DecisionAttentionLayout::kStateSeesAllQuestions)
                   .has_value());

  // max_options_per_question enforced even on state_sees_own_question.
  rt::api::SystemOneRequest too_many_opts;
  too_many_opts.questions.resize(1);
  too_many_opts.questions[0].id = "c";
  too_many_opts.questions[0].type = rt::api::SystemOneQuestionType::kChoice;
  too_many_opts.questions[0].options = {"a", "b", "c", "d", "e"};
  EXPECT_FALSE(rt::LlmDecisionModel::ValidateRequestRules(
                   too_many_opts, cfg, llmp::spec::DecisionAttentionLayout::kStateSeesOwnQuestion)
                   .has_value());

  // String-valued criteria rejected on noul and choice.
  rt::api::SystemOneRequest noul_str;
  noul_str.questions.resize(1);
  noul_str.questions[0].id = "n";
  noul_str.questions[0].type = rt::api::SystemOneQuestionType::kNoul;
  noul_str.questions[0].criteria = "bad string criteria";
  EXPECT_FALSE(rt::LlmDecisionModel::ValidateRequestRules(
                   noul_str, cfg, llmp::spec::DecisionAttentionLayout::kStateSeesNoQuestions)
                   .has_value());

  rt::api::SystemOneRequest noul_false_only;
  noul_false_only.questions.resize(1);
  noul_false_only.questions[0].id = "n";
  noul_false_only.questions[0].type = rt::api::SystemOneQuestionType::kNoul;
  noul_false_only.questions[0].false_json = R"("nope")";
  EXPECT_TRUE(rt::LlmDecisionModel::ValidateRequestRules(
                  noul_false_only, cfg, llmp::spec::DecisionAttentionLayout::kStateSeesNoQuestions)
                  .has_value());

  rt::api::SystemOneRequest choice_str;
  choice_str.questions.resize(1);
  choice_str.questions[0].id = "c";
  choice_str.questions[0].type = rt::api::SystemOneQuestionType::kChoice;
  choice_str.questions[0].options = {"a", "b"};
  choice_str.questions[0].criteria = "bad string criteria";
  EXPECT_FALSE(rt::LlmDecisionModel::ValidateRequestRules(
                   choice_str, cfg, llmp::spec::DecisionAttentionLayout::kStateSeesNoQuestions)
                   .has_value());
}

TEST(LlmDecisionModelTest, ScoreCandidateLogitsRejectsNonFiniteAndReportsZeroOutputTokens) {
  llmp::spec::DecisionLmHeadConfig cfg;
  cfg.temperature.noul = 1.0;
  cfg.temperature.choice = 1.0;
  cfg.temperature.score = 1.0;

  rt::api::SystemOneRequest req;
  req.questions.resize(1);
  req.questions[0].id = "q0";
  req.questions[0].type = rt::api::SystemOneQuestionType::kNoul;

  rt::LlmDecisionModel::PreparedRequest prep;
  prep.input_tokens = 123;
  prep.question_ids = {"q0"};
  prep.question_types = {rt::api::SystemOneQuestionType::kNoul};
  prep.candidate_ids = {{32, 33}};
  prep.option_keys = {{"false", "true"}};

  const std::array<float, 2> good_vals{0.0F, 0.0F};
  const std::array<std::span<const float>, 1> good_view{good_vals};
  auto ok = rt::LlmDecisionModel::ScoreCandidateLogits("nemotron", req, prep, cfg, 1, good_view);
  ASSERT_TRUE(ok.has_value()) << ok.error().message;
  EXPECT_EQ(ok->usage.prompt_tokens, 123U);
  EXPECT_EQ(ok->usage.completion_tokens, 0U);
  ASSERT_EQ(ok->answers.size(), 1U);
  EXPECT_NEAR(ok->answers[0].noul_probability.value_or(-1.0), 0.5, 1e-6);

  for (const float bad :
       {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity()}) {
    const std::array<float, 2> bad_vals{0.0F, bad};
    const std::array<std::span<const float>, 1> bad_view{bad_vals};
    auto res = rt::LlmDecisionModel::ScoreCandidateLogits("nemotron", req, prep, cfg, 1, bad_view);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().status, 500);
  }
}

TEST(LlmDecisionModelTest, StepInputsValidateOutputRowsPositionsAndDecisionTags) {
  llmp::planner::StepShape shape{};
  shape.segments.push_back({.slot = 0, .rows = 10, .past = 0, .read_cells = 16, .outputs = 2});

  // Valid sparse output_rows.
  std::vector<std::byte> out_buf(2 * sizeof(std::int32_t));
  const std::array<std::int32_t, 2> valid_rows{3, 9};
  const std::array<std::span<const std::int32_t>, 1> valid_out{valid_rows};
  EXPECT_TRUE(llmp::engine::step_inputs::WriteOutputRows(shape, valid_out, out_buf).has_value());
  std::array<std::int32_t, 2> read_back{};
  std::memcpy(read_back.data(), out_buf.data(), sizeof(read_back));
  EXPECT_EQ(read_back, valid_rows);

  // Out-of-bounds and wrong-length output_rows rejected.
  const std::array<std::int32_t, 2> oob_rows{3, 10};
  const std::array<std::span<const std::int32_t>, 1> oob_out{oob_rows};
  EXPECT_FALSE(llmp::engine::step_inputs::WriteOutputRows(shape, oob_out, out_buf).has_value());
  const std::array<std::int32_t, 1> short_rows{3};
  const std::array<std::span<const std::int32_t>, 1> short_out{short_rows};
  EXPECT_FALSE(llmp::engine::step_inputs::WriteOutputRows(shape, short_out, out_buf).has_value());

  // Explicit positions validation (non-monotonic allowed, negative / wrong length rejected).
  llmp::kernels::InputSlot pos_slot{};
  pos_slot.kind = llmp::kernels::InputKind::kPositions;
  pos_slot.segment = 0;
  pos_slot.sections = 1;
  pos_slot.bytes = 10 * sizeof(std::int32_t);
  std::vector<std::byte> pos_buf(pos_slot.bytes);
  const std::array<std::span<const llmp::engine::RotaryGrid>, 1> no_rot{};
  const std::array<std::span<const std::uint32_t>, 1> no_pack{};
  const std::array<std::int32_t, 10> good_pos{0, 1, 2, 3, 4, 2, 3, 2, 3, 4};
  const std::array<std::span<const std::int32_t>, 1> good_pos_span{good_pos};
  EXPECT_TRUE(llmp::engine::step_inputs::WritePositions(pos_slot, shape, no_rot, pos_buf, no_pack,
                                                        good_pos_span)
                  .has_value());
  auto neg_pos = good_pos;
  neg_pos[4] = -1;
  const std::array<std::span<const std::int32_t>, 1> neg_pos_span{neg_pos};
  EXPECT_FALSE(llmp::engine::step_inputs::WritePositions(pos_slot, shape, no_rot, pos_buf, no_pack,
                                                         neg_pos_span)
                   .has_value());

  // Decision tags padding and validation.
  const std::array<std::int32_t, 4> tags{0, -1, 0, 1};
  std::vector<std::byte> tag_buf(4 * 2 * sizeof(std::int32_t));
  EXPECT_TRUE(llmp::engine::step_inputs::WriteDecisionTags(tags, 2, tag_buf).has_value());
  std::array<std::int32_t, 8> tag_back{};
  std::memcpy(tag_back.data(), tag_buf.data(), sizeof(tag_back));
  EXPECT_EQ(tag_back[4], -1);
  EXPECT_EQ(tag_back[7], -1);
  EXPECT_FALSE(llmp::engine::step_inputs::WriteDecisionTags(tags, 3, tag_buf).has_value());
}

TEST(LlmDecisionModelTest, PadDecisionOutputsCappedByRows) {
  // When ctx - state_len < 16 or rows < next bucket, outputs must never exceed rows.
  EXPECT_EQ(rt::LlmDecisionModel::PadDecisionOutputs(1, 10), 10U);
  EXPECT_EQ(rt::LlmDecisionModel::PadDecisionOutputs(10, 10), 10U);
  EXPECT_EQ(rt::LlmDecisionModel::PadDecisionOutputs(17, 20), 20U);
  EXPECT_EQ(rt::LlmDecisionModel::PadDecisionOutputs(33, 50), 50U);
  // Normal bucket rounding when rows has headroom.
  EXPECT_EQ(rt::LlmDecisionModel::PadDecisionOutputs(1, 64), 16U);
  EXPECT_EQ(rt::LlmDecisionModel::PadDecisionOutputs(17, 64), 32U);
  EXPECT_EQ(rt::LlmDecisionModel::PadDecisionOutputs(512, 1024), 512U);
  EXPECT_EQ(rt::LlmDecisionModel::PadDecisionOutputs(600, 600), 600U);
}

TEST_F(EnginePipelineTest, DecisionLabelIdsRejectedOutsideVocab) {
  head_rows_ = 100U;
  Start(false, false);

  llmp::planner::StepShape shape{};
  shape.stage = 0;
  shape.phase = llmp::planner::Phase::kPrefill;
  shape.read_align = 256U;
  shape.segments.push_back({.slot = 0,
                            .rows = 2,
                            .past = 0,
                            .read_cells = 16,
                            .outputs = 1,
                            .want_head = true,
                            .greedy = false,
                            .decision = true,
                            .label_count = 4});

  const std::array<std::int32_t, 2> tokens{1, 2};
  const std::array<std::int32_t, 4> q_tags{0, -1, 0, 0};
  const std::array<std::int32_t, 32> cell_tags{};
  const std::array<std::int32_t, 1> out_rows{1};

  for (const auto& bad_labels : std::array<std::array<std::int32_t, 4>, 3>{{
           {0, -1, 2, 3},
           {0, 100, 2, 3},
           {0, 1, 2, 500},
       }}) {
    std::array<llmp::engine::SegmentWork, 1> work{};
    work[0].tokens = tokens;
    work[0].history = tokens;
    work[0].output_rows = out_rows;
    work[0].q_tags = q_tags;
    work[0].cell_tags = cell_tags;
    work[0].label_ids = bad_labels;
    const llmp::engine::StepRequest req{
        .shape = shape, .work = work, .advance = false, .ahead = {}};
    auto ran = llm_->runner().RunStep(req);
    ASSERT_FALSE(ran.has_value());
    EXPECT_TRUE(ran.error().clean);
    EXPECT_NE(ran.error().what.find("vocabulary range"), std::string::npos) << ran.error().what;
  }
}

std::uint32_t TestPngCrc32(std::span<const std::uint8_t> data) {
  std::uint32_t crc = 0xFFFFFFFFU;
  for (std::uint8_t b : data) {
    crc ^= b;
    for (int k = 0; k < 8; ++k) crc = (crc & 1U) ? ((crc >> 1U) ^ 0xEDB88320U) : (crc >> 1U);
  }
  return crc ^ 0xFFFFFFFFU;
}

std::uint32_t TestPngAdler32(std::span<const std::uint8_t> data) {
  std::uint32_t s1 = 1U;
  std::uint32_t s2 = 0U;
  for (std::uint8_t b : data) {
    s1 = (s1 + b) % 65521U;
    s2 = (s2 + s1) % 65521U;
  }
  return (s2 << 16U) | s1;
}

void AppendBe32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  out.push_back(static_cast<std::uint8_t>((v >> 24U) & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((v >> 16U) & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
  out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
}

void AppendPngChunk(std::vector<std::uint8_t>& png, const char type[4],
                    std::span<const std::uint8_t> payload) {
  AppendBe32(png, static_cast<std::uint32_t>(payload.size()));
  const std::size_t start = png.size();
  png.insert(png.end(), type, type + 4);
  png.insert(png.end(), payload.begin(), payload.end());
  AppendBe32(png, TestPngCrc32(std::span(png).subspan(start)));
}

std::vector<std::uint8_t> MakeUncompressedRgbPng(std::uint32_t w, std::uint32_t h) {
  std::vector<std::uint8_t> png{0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  std::vector<std::uint8_t> ihdr;
  AppendBe32(ihdr, w);
  AppendBe32(ihdr, h);
  ihdr.insert(ihdr.end(), {8, 2, 0, 0, 0});  // 8-bit RGB
  AppendPngChunk(png, "IHDR", ihdr);
  std::vector<std::uint8_t> raw;
  raw.reserve(std::size_t{h} * (1 + (std::size_t{w} * 3)));
  for (std::uint32_t y = 0; y < h; ++y) {
    raw.push_back(0);  // filter None
    for (std::uint32_t x = 0; x < w; ++x) {
      raw.push_back(static_cast<std::uint8_t>((x * 7 + y) & 0xFFU));
      raw.push_back(static_cast<std::uint8_t>((y * 11 + 3) & 0xFFU));
      raw.push_back(static_cast<std::uint8_t>((x + y * 5) & 0xFFU));
    }
  }
  std::vector<std::uint8_t> zlib{0x78, 0x01};
  std::size_t off = 0;
  while (off < raw.size()) {
    const std::size_t chunk = std::min<std::size_t>(65535U, raw.size() - off);
    const bool final_block = (off + chunk == raw.size());
    zlib.push_back(final_block ? 0x01U : 0x00U);
    const auto len = static_cast<std::uint16_t>(chunk);
    const auto nlen = static_cast<std::uint16_t>(~len);
    zlib.push_back(static_cast<std::uint8_t>(len & 0xFFU));
    zlib.push_back(static_cast<std::uint8_t>((len >> 8U) & 0xFFU));
    zlib.push_back(static_cast<std::uint8_t>(nlen & 0xFFU));
    zlib.push_back(static_cast<std::uint8_t>((nlen >> 8U) & 0xFFU));
    zlib.insert(zlib.end(), raw.begin() + static_cast<std::ptrdiff_t>(off),
                raw.begin() + static_cast<std::ptrdiff_t>(off + chunk));
    off += chunk;
  }
  AppendBe32(zlib, TestPngAdler32(raw));
  AppendPngChunk(png, "IDAT", zlib);
  AppendPngChunk(png, "IEND", {});
  return png;
}

std::string Base64Encode(std::span<const std::uint8_t> data) {
  static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((data.size() + 2) / 3) * 4);
  for (std::size_t i = 0; i < data.size(); i += 3) {
    const std::uint32_t v =
        (static_cast<std::uint32_t>(data[i]) << 16U) |
        (i + 1 < data.size() ? static_cast<std::uint32_t>(data[i + 1]) << 8U : 0U) |
        (i + 2 < data.size() ? static_cast<std::uint32_t>(data[i + 2]) : 0U);
    out.push_back(kTab[(v >> 18U) & 0x3FU]);
    out.push_back(kTab[(v >> 12U) & 0x3FU]);
    out.push_back(i + 1 < data.size() ? kTab[(v >> 6U) & 0x3FU] : '=');
    out.push_back(i + 2 < data.size() ? kTab[v & 0x3FU] : '=');
  }
  return out;
}

TEST_F(EnginePipelineTest, PixtralMultiRowPrefixKeysAndContextRefit) {
  namespace tok = llmp::tokenizer;
  namespace ch = llmp::chat;
  // Build a minimal byte-level tokenizer with Pixtral control tokens.
  tok::TokenizerSpec tok_spec{};
  tok_spec.pre_tokenizer = tok::PreTokenizer::kRawBpe;
  tok_spec.tokens.reserve(270);
  tok_spec.kinds.reserve(270);
  for (int b = 0; b < 256; ++b) {
    char buf[8];
    std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
    tok_spec.tokens.emplace_back(buf);
    tok_spec.kinds.push_back(tok::TokenKind::kByte);
  }
  tok_spec.tokens.emplace_back("\xe2\x96\x81");  // raw BPE whitespace marker '▁'
  tok_spec.kinds.push_back(tok::TokenKind::kNormal);
  const std::int32_t kImgId = 257;
  const std::int32_t kBreakId = 258;
  const std::int32_t kEndId = 259;
  tok_spec.tokens.emplace_back("[IMG]");
  tok_spec.kinds.push_back(tok::TokenKind::kControl);
  tok_spec.tokens.emplace_back("[IMG_BREAK]");
  tok_spec.kinds.push_back(tok::TokenKind::kControl);
  tok_spec.tokens.emplace_back("[IMG_END]");
  tok_spec.kinds.push_back(tok::TokenKind::kControl);
  tok_spec.bos = 0;
  tok_spec.eos = 1;
  tok_spec.add_bos = false;
  chat_assets_ =
      rt::ChatAssets{.spec = std::move(tok_spec),
                     .chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}",
                     .tekken_settings = std::nullopt,
                     .from = "test"};

  // Dynamic Pixtral-like encoder stage: patch 14, merge 2 -> align 28.
  sp::ModelSpec vis_spec{};
  vis_spec.pipeline = sp::PipelineKind::kImage;
  sp::Stage vis_stage{};
  vis_stage.role = sp::StageRole::kEncoder;
  vis_stage.stream.width = 3;
  vis_stage.stream.streams = 1;
  sp::Layer vis_layer{};
  vis_layer.components.push_back(sp::ComponentRef{
      .kind = "image.input",
      .version = 1,
      .params = {sp::Param{"align", std::int64_t{28}}, sp::Param{"height", std::int64_t{56}},
                 sp::Param{"width", std::int64_t{84}}, sp::Param{"mean_r", 0.5},
                 sp::Param{"mean_g", 0.5}, sp::Param{"mean_b", 0.5}, sp::Param{"std_r", 0.5},
                 sp::Param{"std_g", 0.5}, sp::Param{"std_b", 0.5},
                 sp::Param{"filter", std::string("bilinear")},
                 sp::Param{"pad", std::string("none")}, sp::Param{"min_pixels", std::int64_t{784}},
                 sp::Param{"max_pixels", std::int64_t{2371600}}}});
  vis_layer.components.push_back(sp::ComponentRef{
      .kind = "conv.spatial",
      .version = 1,
      .params = {sp::Param{"in_channels", std::int64_t{3}}, sp::Param{"kernel", std::int64_t{14}},
                 sp::Param{"out_channels", std::int64_t{4}},
                 sp::Param{"stride", std::int64_t{14}}}});
  vis_layer.components.push_back(sp::ComponentRef{
      .kind = "merge.spatial",
      .version = 1,
      .params = {sp::Param{"kernel", std::int64_t{2}}, sp::Param{"order", std::string("unfold")}}});
  vis_layer.components.push_back(sp::ComponentRef{
      .kind = "conv.spatial",
      .version = 1,
      .params = {sp::Param{"in_channels", std::int64_t{16}}, sp::Param{"kernel", std::int64_t{1}},
                 sp::Param{"out_channels", std::int64_t{1}},
                 sp::Param{"stride", std::int64_t{1}}}});
  vis_stage.layers.push_back(std::move(vis_layer));
  vis_spec.stages.push_back(std::move(vis_stage));
  auto shared_stage = std::make_shared<const sp::ModelSpec>(std::move(vis_spec));

  constexpr std::uint64_t kFakeEmbedWidth = 1;
  media_shapes_ = true;
  // Tight context (32 tokens): fits 3x2 (8 media tokens) for prefix-key check,
  // and forces a 168x168 (6x6 = 36 + 5 break = 41 media tokens) image to shrink!
  context_rows_ = 32;
  chunk_rows_ = 32;
  node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
      .compute_streams = compute_streams_, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
  ASSERT_TRUE(node_->Open());
  const std::uint64_t fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();

  auto encoder_build = [this,
                        shared_stage]() -> std::expected<rt::VisionEncoderParts, std::string> {
    auto admitted = en::ExecutionMetadataAllowance::Admit(node_->catalog(), node_->domain(),
                                                          8ULL << 20, 1ULL << 30, 1ULL << 20);
    if (!admitted) return std::unexpected(admitted.error());
    auto payment = *admitted;
    if (!payment->Charge(4ULL << 20)) return std::unexpected("fixture payment");
    auto registry =
        llmp::execution::Registry::Create(llmp::kernels::ggml::PlanningImplementations());
    if (!registry) return std::unexpected("planning registry");
    auto held = std::make_shared<std::optional<llmp::execution::Registry>>(std::move(*registry));
    std::uint32_t compiled_arch = 0;
    for (std::uint32_t a = 70; a <= 200; ++a) {
      if (llmp::kernels::ggml::CompiledFor(a)) {
        compiled_arch = a;
        break;
      }
    }
    kn::StepBackend backend{.registry = &**held,
                            .device = {.device_class = "generic", .arch = compiled_arch},
                            .lower = [trace = typed_trace_](const kn::LowerInput& input)
                                -> std::expected<std::unique_ptr<kn::StepProgram>, std::string> {
                              return std::make_unique<OwnerMap>(input, trace, std::nullopt);
                            }};
    auto owner = std::make_shared<TypedOwner>(backend, payment);
    backend.owner = owner;
    rt::EnginePipelineTyped typed;
    typed.backend = std::make_shared<const kn::StepBackend>(std::move(backend));
    typed.keep =
        std::make_shared<std::pair<std::shared_ptr<TypedOwner>, decltype(held)>>(owner, held);
    typed.architecture = "pixtral-rowbreak-fake";
    const fm::Shape head_shape{.ne = {kFakeEmbedWidth, 1, 1, 1}, .rank = 1};
    llmp::test::V1Plan artifact;
    artifact.groups = {{.layer = 0,
                        .resources = {{.name = "head.norm",
                                       .format = ir::Dense(fm::Encoding::kF32, head_shape)}}}};
    fs::create_directories(root_ / "vis_pixtral");
    auto weights = std::make_unique<en::PagedWeights>();
    if (auto opened =
            weights->Open(llmp::test::Publish(root_ / "vis_pixtral", llmp::test::Render(artifact)));
        !opened)
      return std::unexpected(opened.error());
    const auto* table = weights.get();
    typed.weights.push_back({std::move(weights), {en::GroupPlace::kDevice}, {}});
    auto source = std::make_shared<rt::PipelineTypedSource>();
    source->first = sp::PipelineEdge{.from = 0, .to = 0, .kind = sp::PipelineEdgeKind::kRequest};
    source->stages = {TypedAlone(true, kFakeEmbedWidth)};
    source->tables = {{{.name = "head.norm",
                        .format = ir::Dense(fm::Encoding::kF32, head_shape),
                        .part = fm::PartRole::kData}}};
    source->address = [table](std::size_t, std::string_view) { return table->resource_address(0); };
    source->charge = [payment](std::uint64_t n) { return payment->Charge(n); };
    source->release = [payment](std::uint64_t n) { payment->Release(n); };
    source->identity = llmp::base::Sha256{}.Update("fake-pixtral-vision").Finish();
    rt::BindPipelineTyped(source, typed);
    const std::array<float, kFakeEmbedWidth> zeros{};
    const std::array owners{rt::PipelineOwner{.rows = 1,
                                              .staged = std::as_bytes(std::span(zeros)),
                                              .shape = co::SpatialShape{1, 1, 1, 1}}};
    auto geometry = typed.batch_geometry(
        owners, std::make_shared<std::vector<rt::PipelineOutput>>(owners.size()));
    if (!geometry) return std::unexpected(geometry.error());
    typed.geometry_keep = geometry->keep;
    typed.identity = geometry->identity;
    typed.stages = std::move(geometry->stages);
    typed.request = std::move(geometry->request);
    typed.launch = [](llmp::providers::AddressRange)
        -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
      return std::make_unique<kn::RecordingLaunch>();
    };
    rt::VisionContract contract;
    contract.input = {.width = 84,
                      .height = 56,
                      .pad = ch::ResizePad::kNone,
                      .align = 28,
                      .min_pixels = 784,
                      .max_pixels = 2371600};
    contract.end = "[IMG_END]";
    contract.row_break = "[IMG_BREAK]";
    contract.placeholder = "[IMG]";
    contract.rows = 128;
    contract.width = kFakeEmbedWidth;
    contract.spans = rt::VisionSpans::kNone;
    contract.stage = shared_stage;
    contract.identity = llmp::base::Sha256{}.Update("pixtral-rowbreak-contract").Finish();
    return rt::VisionEncoderParts{.typed = std::move(typed), .contract = std::move(contract)};
  };

  auto layout = std::make_shared<rt::VisionLayout>();
  auto vision = std::make_unique<rt::VisionLlm>(
      *node_, entry_, Settings(false), roles_, 0, Build(false), rt::StartupReaderLoan{},
      std::vector<rt::VisionEncoderBuild>{encoder_build}, layout);
  auto setup = vision->Setup();
  ASSERT_TRUE(setup) << Why(setup);
  ASSERT_TRUE(
      node_->MapWorkspace(vision->activations_needed(), std::max(vision->pool_needed(), kExtent)));
  ASSERT_TRUE(node_->Start(Bytes(fixed + (128 * kExtent))));
  ASSERT_TRUE(vision->Register());
  node_->Run();
  ASSERT_TRUE(vision->Bind());

  struct TestExchange final : public rt::api::Exchange {
    bool Admit(const Admission&) override { return true; }
    bool Next(rt::Phase, std::uint64_t) override { return true; }
    bool Reasoning(std::string_view) override { return true; }
    bool Content(std::string_view) override { return true; }
    bool Continue() override { return true; }
  };

  // 1. Multi-row (3x2) prefix keys: KeyedPromptTokens must equal the exact
  //    per-row digests/keys that PlanChatImages/FitPlannedImages + BeginMediaPrompt emit.
  {
    const auto png3x2 = MakeUncompressedRgbPng(84, 56);
    rt::api::ChatRequest req{};
    req.max_tokens = 1;
    rt::api::Message msg{};
    msg.role = rt::api::Role::kUser;
    msg.content = std::vector<ch::MessagePart>{
        ch::ImagePart{.media_type = "image/png", .source = Base64Encode(png3x2)}};
    req.messages.push_back(std::move(msg));

    TestExchange exch{};
    rt::RequestMemory mem(32ULL << 20U);
    auto prompt = rt::service_detail::PrepareChat(*vision, req, exch, mem);
    ASSERT_TRUE(prompt.has_value()) << prompt.error().message;
    ASSERT_EQ(prompt->media_first.size(), 2U);
    EXPECT_EQ(prompt->media_first[1], prompt->media_first[0] + 4U);
    EXPECT_EQ(prompt->tokens()[prompt->media_first[0] + 3U], kBreakId);
    EXPECT_EQ(prompt->tokens()[prompt->media_first[1] + 3U], kEndId);
    EXPECT_EQ(prompt->tokens()[prompt->media_first[0]], kImgId);

    auto fit_plan = rt::service_detail::PlanChatImages(*vision, *prompt, mem);
    ASSERT_TRUE(fit_plan.has_value()) << fit_plan.error().message;
    std::vector<rt::VisionImage> images;
    std::vector<std::vector<float>> row_bufs;
    std::vector<rt::Llm::PromptMedia> media;
    ASSERT_FALSE(
        rt::service_detail::FitPlannedImages(*vision, *prompt, *fit_plan, images, row_bufs, media)
            .has_value());
    ASSERT_EQ(media.size(), 2U);
    EXPECT_NE(media[0].digest, media[1].digest);
    EXPECT_EQ(media[0].rows, 3U);
    EXPECT_EQ(media[1].rows, 3U);

    // Simulate BeginMediaPrompt's exact key writing.
    std::vector<std::int32_t> engine_keys(prompt->tokens().begin(), prompt->tokens().end());
    for (const auto& m : media) {
      rt::Llm::MediaKeysOf(m.digest, std::span(engine_keys).subspan(m.first, m.rows));
    }
    const auto service_keys =
        rt::service_detail::KeyedPromptTokens(*vision, *prompt, prompt->tokens());
    EXPECT_EQ(service_keys, engine_keys);
    EXPECT_EQ(service_keys[prompt->media_first[0] + 3U], kBreakId);
    EXPECT_NE(service_keys[prompt->media_first[0]], service_keys[prompt->media_first[1]]);
  }

  // 2. Context refit on a 168x168 (6x6 = 36 img + 5 break = 41 tokens > usable 32)
  //    image must rebuild spans cleanly to the shrunk grid with zero stale spans.
  {
    const auto png6x6 = MakeUncompressedRgbPng(168, 168);
    rt::api::ChatRequest req{};
    req.max_tokens = 1;
    rt::api::Message msg{};
    msg.role = rt::api::Role::kUser;
    msg.content = std::vector<ch::MessagePart>{
        ch::ImagePart{.media_type = "image/png", .source = Base64Encode(png6x6)}};
    req.messages.push_back(std::move(msg));

    TestExchange exch{};
    rt::RequestMemory mem(32ULL << 20U);
    auto prompt = rt::service_detail::PrepareChat(*vision, req, exch, mem);
    ASSERT_TRUE(prompt.has_value()) << prompt.error().message;
    EXPECT_LE(prompt->tokens().size(), 32U);
    ASSERT_EQ(prompt->validated_media.size(), 1U);
    auto shrunk_grid =
        rt::EncoderGridOf(*vision->image(), 168, 168, prompt->validated_media[0].fit_pixels);
    ASSERT_TRUE(shrunk_grid.has_value()) << shrunk_grid.error();
    EXPECT_LT(shrunk_grid->height, 6U);
    ASSERT_EQ(prompt->media_first.size(), shrunk_grid->height);
    for (std::uint32_t y = 0; y < shrunk_grid->height; ++y) {
      const std::uint32_t first = prompt->media_first[y];
      for (std::uint32_t x = 0; x < shrunk_grid->width; ++x) {
        EXPECT_EQ(prompt->tokens()[first + x], kImgId);
      }
      if (y + 1 < shrunk_grid->height) {
        EXPECT_EQ(prompt->tokens()[first + shrunk_grid->width], kBreakId);
        EXPECT_EQ(prompt->media_first[y + 1], first + shrunk_grid->width + 1U);
      } else {
        EXPECT_EQ(prompt->tokens()[first + shrunk_grid->width], kEndId);
      }
    }
  }

  std::vector<en::PagedModel*> models{&vision->paged()};
  EXPECT_TRUE(node_->TearDown(models));
  vision.reset();
}
}  // namespace
