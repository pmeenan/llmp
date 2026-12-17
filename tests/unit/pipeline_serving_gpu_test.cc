// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A composite pipeline served through the runtime's server
// (runtime/engine_pipeline.h) on the GPU: Qwen2.5 0.5B Instruct FP16 (the
// published v1 artifact) as a speech-shaped composition's token stage and
// a trivial typed stage, a token-table lookup over the generated tokens
// from a small artifact of its own. This is the generic runner's fixture,
// not a model claim: no speech model is qualified by it.
//
// - Server::Make registers the composition from its stored spec as the
//   speech kind's adapter (EngineSpeech), with an ordinary LLM entry of the
//   same artifact beside it.
// - Two requests run as one batch: their prompts and generations joined
//   on the token stage, then one typed invocation of two owners.
// - The token stage's tokens equal the plain LLM's greedy generation of
//   each prompt (the same artifact served as an ordinary model); the typed
//   output of each request is exactly the table's rows of its tokens (the
//   table's bytes are the test writer's, so the reference is their lookup).
// - Swapped like an LLM: pipeline, then the LLM, then the pipeline again,
//   whose outputs are unchanged.

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "artifact/artifact.h"
#include "artifact_writer.h"
#include "engine/model_runner.h"
#include "engine/paged_node.h"
#include "ir/graph.h"
#include "providers/device_runtime.h"
#include "runtime/engine_pipeline.h"
#include "runtime/model_settings.h"
#include "runtime/service_backend.h"
#include "runtime/serving.h"
#include "spec/spec.h"
#include "spec/stored.h"
#include "v1_frozen.h"

namespace {
namespace fs = std::filesystem;
namespace cfg = llmp::config;
namespace rt = llmp::runtime;
namespace sp = llmp::spec;

// The speech backend's refusals call no exchange.
class NoExchange final : public rt::api::Exchange {
 public:
  bool Admit(const Admission&) override { return true; }
  bool Next(rt::Phase, std::uint64_t) override { return true; }
  bool Reasoning(std::string_view) override { return true; }
  bool Content(std::string_view) override { return true; }
  bool Continue() override { return true; }
};

constexpr std::uint64_t kResultBytes = 64ULL << 20U;
constexpr std::uint64_t kSpillCacheBytes = 4ULL << 30U;
constexpr std::uint64_t kExecutionCap = 32ULL << 30U;
constexpr std::uint64_t kVocab = 151936;  // Qwen2.5's head rows (dense_decoder_serving_gpu_test)
constexpr std::uint64_t kWidth = 4;       // the typed table's channels
constexpr std::string_view kTable = "codec.table";
constexpr std::uint32_t kProbeRows = 12;  // the decision fixture's prompt rows

std::vector<std::int32_t> Tokens(std::uint32_t owner, std::size_t rows) {
  constexpr std::array<std::int32_t, 6> seed{2, 818, 5279, 529, 7001, 563};
  std::vector<std::int32_t> out(rows);
  for (std::size_t i = 0; i < rows; ++i) out[i] = seed[(i + owner + i / 7) % seed.size()];
  return out;
}

// The bytes the test writer fills a resource with (tests/support/
// artifact_writer.cc Fill): byte i of the tensor is salt + 7 i + 1.
std::array<std::byte, kWidth * 4> TableRow(std::int32_t id) {
  std::uint8_t salt = 0;
  for (const char c : kTable)
    salt = static_cast<std::uint8_t>((salt * 31U) + static_cast<std::uint8_t>(c));
  std::array<std::byte, kWidth * 4> row{};
  for (std::size_t k = 0; k < row.size(); ++k) {
    const std::uint64_t i = static_cast<std::uint64_t>(id) * row.size() + k;
    row[k] = static_cast<std::byte>(static_cast<std::uint8_t>(salt + (i * 7U) + 1U));
  }
  return row;
}

struct CloseFile {
  void operator()(std::FILE* file) const {
    if (file != nullptr) (void)std::fclose(file);
  }
};

class PipelineServingGpu : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto id = llmp::test_support::V1IdNamed("qwen2-fp16");
    if (!id) GTEST_FAIL() << "no published v1 qwen2-fp16 in " << llmp::test_support::V1Store();
    LLMP_SKIP_UNLESS_PUBLISHED(*id);
    qwen_ = *id;
    const fs::path published = llmp::test_support::V1Store();
    std::error_code error;
    ASSERT_TRUE(fs::is_directory(published / qwen_, error));
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    fs::create_directories(root, error);
    std::string name = (root / "pipeline-serving-XXXXXX").string();
    ASSERT_NE(mkdtemp(name.data()), nullptr);
    scratch_ = name;
    store_ = scratch_ / "store";
    roles_.installed = store_;
    roles_.spill = scratch_ / "spill";
    roles_.state = scratch_ / "state";
    for (const auto& path : {store_, roles_.spill, roles_.state}) {
      ASSERT_TRUE(fs::create_directory(path));
      ASSERT_EQ(chmod(path.c_str(), 0700), 0);
    }
    // The published LLM, linked into this store beside the fixture's own.
    fs::create_directory_symlink(published / qwen_, store_ / qwen_, error);
    ASSERT_FALSE(error) << error.message();
    auto qwen = rt::OpenInstalled(store_, qwen_);
    ASSERT_TRUE(qwen) << qwen.error();
    auto stored = sp::StoredSpec(*qwen);
    ASSERT_TRUE(stored) << stored.error();
    ASSERT_EQ(stored->stages.size(), 1U);
    // The typed stage's own artifact: one F32 [4, vocab] table.
    llmp::test::V1Plan plan;
    plan.architecture = "pipeline-test-codec";
    plan.container = "safetensors";
    plan.sources = {{"codec.safetensors", "pipeline test codec"}};
    plan.groups = {
        {.layer = 0,
         .resources = {{.name = std::string(kTable),
                        .format = llmp::ir::Dense(llmp::format::Encoding::kF32,
                                                  llmp::ir::ShapeOf({kWidth, kVocab}))}}}};
    const auto codec = llmp::test::Publish(store_, llmp::test::Render(plan));
    codec_ = codec.filename().string();
    // The composition: its components in role order (codec, talker), the
    // talker the artifact's own stored target stage, the codec a typed
    // stage reading the generated tokens.
    sp::ModelSpec spec{.pipeline = sp::PipelineKind::kSpeech, .stages = {}};
    auto talker = stored->stages.front();
    talker.name = "talker";
    talker.artifact = 1;
    spec.stages.push_back(std::move(talker));
    sp::Stage table{.name = "codec", .role = sp::StageRole::kVae, .artifact = 0};
    table.stream.width = kWidth;
    sp::ComponentRef lookup{.kind = "embedding.token", .version = 1};
    lookup.weights.push_back({.role = "table", .tensor = std::string(kTable)});
    table.layers.push_back({.components = {std::move(lookup)}});
    spec.stages.push_back(std::move(table));
    sp::Canonicalize(spec);
    ASSERT_TRUE(sp::Validate(spec)) << sp::Validate(spec).error();
    llmp::test::CompositionPlan composition;
    composition.architecture = "PipelineTestSpeech";
    composition.components = {{"codec", codec_, "pipeline-test-codec"},
                              {"talker", qwen_, qwen->model().architecture}};
    composition.spec = sp::ToJson(spec);
    composition_ = llmp::test::Publish(store_, llmp::test::Render(composition)).filename().string();
    // A decision-shaped composition: the same target with a post-final-norm
    // tap, read by a typed probe whose one component doubles every value
    // (an exact F32 operation: its output is the port's rows, doubled, in the
    // channel layout).
    sp::ModelSpec decision{.pipeline = sp::PipelineKind::kDecision, .stages = {}};
    auto backbone = stored->stages.front();
    backbone.name = "backbone";
    backbone.artifact = 1;
    backbone.taps.push_back(
        sp::FeatureTap{.name = "hidden", .layer = 0, .point = sp::TapPoint::kPostFinalNorm});
    hidden_width_ = backbone.stream.width;
    sp::Stage probe{.name = "probe", .role = sp::StageRole::kEncoder, .artifact = 0};
    probe.stream.width = hidden_width_;
    probe.reads = {{.stage = "backbone", .kind = sp::ReadKind::kTap, .name = "hidden"}};
    probe.layers.push_back(
        {.components = {
             {.kind = "affine.scalar", .version = 1, .params = {{"bias", 0.0}, {"scale", 2.0}}}}});
    decision.stages = {std::move(backbone), std::move(probe)};
    sp::Canonicalize(decision);
    ASSERT_TRUE(sp::Validate(decision)) << sp::Validate(decision).error();
    llmp::test::CompositionPlan decided;
    decided.architecture = "PipelineTestDecision";
    decided.components = {{"backbone", qwen_, qwen->model().architecture},
                          {"probe", codec_, "pipeline-test-codec"}};
    // Components in role order: backbone (0), probe (1).
    for (auto& stage : decision.stages) stage.artifact = stage.name == "backbone" ? 0 : 1;
    decided.spec = sp::ToJson(decision);
    decision_ = llmp::test::Publish(store_, llmp::test::Render(decided)).filename().string();
    cfg::ModelEntry pipeline;
    pipeline.name = "speech";
    pipeline.composition = composition_;
    cfg::ModelEntry llm;
    llm.name = "qwen";
    llm.artifact = qwen_;
    config_.models = {pipeline, llm};
    options_.diagnostic_budget_cap_bytes = kExecutionCap;
    options_.diagnostic_startup_host_bytes = kResultBytes + kSpillCacheBytes;
    log_.reset(std::tmpfile());
    ASSERT_NE(log_, nullptr);
  }
  void TearDown() override {
    if (server_) {
      const auto retired = server_->TearDown();
      EXPECT_TRUE(retired) << (retired ? "" : retired.error());
      if (!retired) {
        std::ignore = server_.release();
        return;
      }
      server_.reset();
    }
    if (!scratch_.empty()) fs::remove_all(scratch_);
  }
  std::string Log() const {
    std::string text;
    std::rewind(log_.get());
    std::array<char, 4096> buffer{};
    while (const auto n = std::fread(buffer.data(), 1, buffer.size(), log_.get()))
      text.append(buffer.data(), n);
    return text;
  }

  // The plain LLM's greedy generation of `prompt` on its first branch.
  rt::Status Reference(rt::Llm& llm, const std::vector<std::int32_t>& prompt, std::uint32_t tokens,
                       rt::Generation& out) {
    auto branch = llm.branch(0);
    if (!branch) return std::unexpected(branch.error());
    const std::array branches{*branch};
    if (auto selected = server_->SelectRequestBranches(llm, branches); !selected) return selected;
    if (auto cleared = (*branch)->Clear(); !cleared) return cleared;
    std::vector<float> last;
    std::uint32_t reused = 0;
    if (auto prepared = (*branch)->PreparePrompt(prompt, 0, last, reused); !prepared)
      return prepared;
    rt::GenerateOptions options;
    options.max_tokens = tokens;
    auto generated = (*branch)->Generate(last, options, out);
    if (auto ended = server_->EndRequestBranches(llm); !ended) return ended;
    return generated;
  }

  fs::path scratch_, store_;
  std::string qwen_, codec_, composition_, decision_;
  std::uint64_t hidden_width_ = 0;
  cfg::NodeConfig config_;
  cfg::RuntimeRoles roles_;
  rt::ServingOptions options_;
  std::unique_ptr<std::FILE, CloseFile> log_;
  std::unique_ptr<rt::Server> server_;
};

TEST_F(PipelineServingGpu, ASpeechShapedCompositionRunsBatchedAndSwapsLikeAnLlm) {
  server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
  const auto started = server_->Start(true);
  ASSERT_TRUE(started) << started.error() << "\n" << Log();
  auto* pipeline = dynamic_cast<rt::EngineSpeech*>(server_->Find("speech"));
  ASSERT_NE(pipeline, nullptr) << "the composition was not registered as the speech adapter";
  EXPECT_FALSE(pipeline->llm());
  {
    // The speech route's backend (C7): reference audio is refused as
    // unsupported while the pipeline binds no speaker encoder; without one,
    // speech is not served yet; a plain LLM is the wrong model either way.
    auto memory = std::make_shared<rt::RequestMemory>(4ULL << 20U, 4ULL << 20U);
    rt::service_detail::NodeBackend backend(*server_, config_, memory, log_.get());
    NoExchange ex;
    rt::api::AudioSpeechRequest speech;
    speech.model = "speech";
    speech.input = "hello";
    speech.reference_audio = std::vector<std::uint8_t>(16);
    auto cloned = backend.SynthesizeSpeech(speech, ex);
    ASSERT_FALSE(cloned.has_value());
    EXPECT_EQ(cloned.error().status, 400);
    EXPECT_EQ(cloned.error().code, "unsupported_parameter");
    EXPECT_EQ(cloned.error().param, "reference_audio");
    speech.reference_audio.reset();
    auto plain = backend.SynthesizeSpeech(speech, ex);
    ASSERT_FALSE(plain.has_value());
    EXPECT_EQ(plain.error().code, "invalid_model_type");
    speech.model = "qwen";
    speech.reference_audio = std::vector<std::uint8_t>(16);
    auto llm_model = backend.SynthesizeSpeech(speech, ex);
    ASSERT_FALSE(llm_model.has_value());
    EXPECT_EQ(llm_model.error().code, "invalid_model_type");
  }
  ASSERT_NE(pipeline->token(), nullptr);
  EXPECT_EQ(pipeline->stages().edges.front().kind, sp::PipelineEdgeKind::kTokens);
  auto* llm = dynamic_cast<rt::Llm*>(server_->Find("qwen"));
  ASSERT_NE(llm, nullptr);
  ASSERT_GE(pipeline->batch_capacity(), 2U);

  constexpr std::uint32_t kTokensOut = 6;
  std::vector<rt::PipelineInput> inputs(2);
  inputs[0].tokens = Tokens(0, 12);
  inputs[1].tokens = Tokens(1, 7);
  for (auto& input : inputs) input.max_tokens = kTokensOut;

  rt::SwapParts in;
  auto active = server_->Activate(*pipeline, in);
  ASSERT_TRUE(active) << active.error();
  auto first = pipeline->Run(inputs);
  ASSERT_TRUE(first) << first.error() << "\n" << Log();
  ASSERT_EQ(first->size(), 2U);
  for (std::size_t q = 0; q < 2; ++q) {
    const auto& result = (*first)[q];
    ASSERT_FALSE(result.tokens.empty());
    const auto rows = result.tokens.size();
    EXPECT_EQ(result.shape, (llmp::components::SpatialShape{1, rows, kWidth, 1}));
    ASSERT_EQ(result.values.size(), rows * kWidth);
    // Channel-major (the typed layout): value (row r, channel c) at c * rows + r.
    for (std::size_t r = 0; r < rows; ++r) {
      ASSERT_GE(result.tokens[r], 0);
      ASSERT_LT(static_cast<std::uint64_t>(result.tokens[r]), kVocab);
      const auto row = TableRow(result.tokens[r]);
      for (std::size_t c = 0; c < kWidth; ++c) {
        float expected = 0;
        std::memcpy(&expected, row.data() + c * 4, 4);
        const float actual = result.values[c * rows + r];
        if (std::isnan(expected)) {
          EXPECT_TRUE(std::isnan(actual)) << "request " << q << " row " << r << " channel " << c;
        } else {
          EXPECT_EQ(std::memcmp(&expected, &actual, 4), 0)
              << "request " << q << " row " << r << " channel " << c;
        }
      }
    }
  }

  // The plain LLM of the same artifact: each prompt's greedy tokens.
  rt::SwapParts to_llm;
  active = server_->Activate(*llm, to_llm);
  ASSERT_TRUE(active) << active.error();
  for (std::size_t q = 0; q < 2; ++q) {
    rt::Generation reference;
    auto ran = Reference(*llm, inputs[q].tokens, kTokensOut, reference);
    ASSERT_TRUE(ran) << ran.error();
    EXPECT_EQ((*first)[q].tokens, reference.tokens) << "request " << q;
  }

  // Back to the pipeline: what it serves is unchanged.
  rt::SwapParts back;
  active = server_->Activate(*pipeline, back);
  ASSERT_TRUE(active) << active.error();
  auto again = pipeline->Run(inputs);
  ASSERT_TRUE(again) << again.error();
  for (std::size_t q = 0; q < 2; ++q) {
    EXPECT_EQ((*again)[q].tokens, (*first)[q].tokens);
    EXPECT_EQ(std::memcmp((*again)[q].values.data(), (*first)[q].values.data(),
                          (*first)[q].values.size() * sizeof(float)),
              0);
  }
}

// The real hidden-state edge on the GPU: a decision-shaped composition (the
// published Qwen2.5 0.5B FP16 artifact's target with a post-final-norm tap,
// a typed probe reading it; the generic runner's fixture, not a model
// claim). Two requests batched: their hidden prompts joined, each request's
// final-norm rows written by the token stage's jobs into the probe's
// external port, one typed invocation of two owners. The reference is plain
// hidden prompts of the same prompts (Branch::BeginHiddenPrompt, joined as
// the pipeline joins them) into the same ports, read back by a job of the
// stream: the probe's input equals those rows bit for bit (its output is
// each value times 2 plus 0 in the channel layout, against the same F32
// arithmetic on the reference rows).
TEST_F(PipelineServingGpu, ADecisionShapedCompositionReadsTheTokenStagesHiddenRows) {
  cfg::ModelEntry pipeline;
  pipeline.name = "decision";
  pipeline.composition = decision_;
  config_.models = {pipeline};
  server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
  const auto started = server_->Start(true);
  ASSERT_TRUE(started) << started.error() << "\n" << Log();
  auto* decision = dynamic_cast<rt::EngineDecision*>(server_->Find("decision"));
  ASSERT_NE(decision, nullptr) << "the composition was not registered as the decision adapter";
  ASSERT_NE(decision->token(), nullptr);
  const auto& edge = decision->stages().edges.front();
  ASSERT_EQ(edge.kind, sp::PipelineEdgeKind::kTap);
  ASSERT_EQ(edge.width, hidden_width_);
  ASSERT_EQ(decision->token()->runner().hidden_row_bytes(), hidden_width_ * sizeof(float));
  ASSERT_GE(decision->batch_capacity(), 2U);
  rt::SwapParts in;
  auto active = server_->Activate(*decision, in);
  ASSERT_TRUE(active) << active.error();

  std::vector<rt::PipelineInput> inputs(2);
  inputs[0].tokens = Tokens(0, kProbeRows);
  inputs[1].tokens = Tokens(1, kProbeRows);
  auto out = decision->Run(inputs);
  ASSERT_TRUE(out) << out.error() << "\n" << Log();
  ASSERT_EQ(out->size(), 2U);

  // The reference: plain hidden prompts into the same ports.
  auto& node = server_->node();
  auto& token = *decision->token();
  std::vector<rt::Llm::Branch*> branches{*token.branch(0), *token.branch(1)};
  for (auto* branch : branches) EXPECT_TRUE(branch->history().empty());
  ASSERT_TRUE(token.SelectBranches(branches));
  const auto stream = decision->paged().stream();
  ASSERT_TRUE(node.BeginRequest(stream, decision->request_closure(), "the reference"));
  std::vector<llmp::engine::HiddenPort> ports;
  std::vector<std::unique_ptr<rt::Llm::PromptSession>> sessions;
  for (std::uint32_t q = 0; q < 2; ++q) {
    auto port = decision->external_port(q);
    ASSERT_TRUE(port) << port.error();
    ASSERT_EQ(port->bytes, std::uint64_t{kProbeRows} * hidden_width_ * sizeof(float));
    ports.push_back(*port);
    auto begun = branches[q]->BeginHiddenPrompt(inputs[q].tokens, {}, *port);
    ASSERT_TRUE(begun) << begun.error();
    sessions.push_back(std::move(*begun));
  }
  // Each session's other units alone, its chunks joined with its compatible
  // hidden peers' (as the pipeline runs them).
  while (!sessions[0]->done() || !sessions[1]->done()) {
    std::vector<rt::Llm::PromptSession*> wave;
    for (auto& session : sessions) {
      if (session->done()) continue;
      auto next = session->NextUnit();
      ASSERT_TRUE(next) << next.error();
      if (next->phase != rt::Llm::PromptSession::Phase::kChunk) {
        auto advanced = session->Advance();
        ASSERT_TRUE(advanced) << advanced.error();
        continue;
      }
      if (wave.empty() || wave.front()->CanJoin(*session)) wave.push_back(session.get());
    }
    if (wave.empty()) continue;
    const std::vector<rt::PrefillGoOn> go_on(wave.size());
    auto ran = token.RunPromptWave(wave, go_on);
    ASSERT_TRUE(ran) << ran.error();
  }
  for (std::size_t q = 0; q < 2; ++q) {
    EXPECT_EQ(sessions[q]->published_rows(), kProbeRows);
    ASSERT_TRUE(sessions[q]->Finish());
    ASSERT_TRUE(branches[q]->Clear());
  }
  ASSERT_TRUE(node.EndRequest(stream));
  std::array<std::vector<float>, 2> rows;
  for (std::size_t q = 0; q < 2; ++q) {
    rows[q].resize(ports[q].bytes / sizeof(float));
    auto* host = rows[q].data();
    const auto from = ports[q].address;
    const auto bytes = ports[q].bytes;
    auto read = node.Job(
        decision->request_closure(),
        [host, from, bytes](llmp::providers::NativeStream native) {
          return llmp::providers::CopyAsync(native, host, reinterpret_cast<const void*>(from),
                                            bytes, llmp::providers::CopyKind::kDeviceToHost)
                         .ok()
                     ? llmp::scheduler::JobResult::kQueued
                     : llmp::scheduler::JobResult::kUnknown;
        },
        "reading the reference hidden rows", stream);
    ASSERT_TRUE(read) << read.error();
  }
  for (std::size_t q = 0; q < 2; ++q) {
    const auto& result = (*out)[q];
    EXPECT_EQ(result.shape, (llmp::components::SpatialShape{1, kProbeRows, hidden_width_, 1}));
    ASSERT_EQ(result.values.size(), rows[q].size());
    EXPECT_TRUE(std::ranges::all_of(rows[q], [](float v) { return std::isfinite(v); }));
    EXPECT_TRUE(std::ranges::any_of(rows[q], [](float v) { return v != 0; }));
    std::size_t differ = 0;
    for (std::size_t c = 0; c < hidden_width_; ++c)
      for (std::size_t r = 0; r < kProbeRows; ++r) {
        const float expected = rows[q][r * hidden_width_ + c] * 2.0F + 0.0F;
        differ += std::memcmp(&result.values[c * kProbeRows + r], &expected, sizeof(float)) != 0;
      }
    EXPECT_EQ(differ, 0U) << "request " << q;
  }
}

}  // namespace
