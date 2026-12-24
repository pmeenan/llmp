// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
// Real Llm/runner/slot lifecycle on the fake device, shared by session and
// snapshot controls. Numeric effects come from FakeStepSource; failure tests
// inject at source, provider, or catalog boundaries rather than Llm overrides.
#ifndef LLMP_TESTS_SUPPORT_LLM_FIXTURE_H_
#define LLMP_TESTS_SUPPORT_LLM_FIXTURE_H_
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "base/sha256.h"
#include "engine/paged_node.h"
#include "expected_error.h"
#include "fake_step_source.h"
#include "ir/graph.h"
#include "kernels/common/lower.h"
#include "kernels/common/recording_launch.h"
#include "llm_test_access.h"
#include "model/batching.h"
#include "model/state_contract.h"
#include "planner/step_shape.h"
#include "platform/kept_files.h"
#include "runtime/serving.h"

namespace llmp::test_support::llm_fixture {

namespace en = llmp::engine;
namespace kn = llmp::kernels;
namespace md = llmp::model;
namespace pl = llmp::planner;
namespace rt = llmp::runtime;
namespace ts = llmp::test_support;
namespace fs = std::filesystem;
namespace pf = llmp::platform;
using llmp::base::Bytes;
using llmp::test_support::Failed;
using C = md::StateTensorContract;
using Layers = std::vector<std::pair<std::uint32_t, md::StateContract>>;
constexpr std::uint64_t kExtent = en::kPagedExtent;
constexpr std::uint32_t kContext = 1024;
constexpr std::uint32_t kChunk = 64;
constexpr std::uint32_t kSlots = 2;
constexpr std::uint32_t kVerifyRows = 8;
constexpr std::uint32_t kWidth = 61;  // the head's logits; tokens below it
constexpr std::int32_t kFill = 59;
constexpr std::uint16_t kMtp = 1, kBlock = 2;

inline std::string Why(const rt::Status& s) { return Failed(s).value_or(""); }

// The target: a cache truncated by a verify. The MTP-like drafter: its own
// cache and a tap of the target's features (a position ring the target
// writes). The DSpark-like drafter: a ring both it and the target write.
inline std::vector<en::StageState> StageStates(bool drafters, std::uint32_t context = kContext,
                                               std::uint32_t chunk = kChunk,
                                               std::uint64_t cell_bytes = 256,
                                               bool by_extent = false, bool snapshot = false,
                                               std::uint64_t drafter_cell_bytes = 256) {
  // By extent (D-146): what a fork may share; otherwise uniform.
  const auto lay = [&](const auto& layers) {
    return by_extent ? md::ExtentLayout(layers, context, chunk, kExtent).value()
                     : md::Layout(layers, context, chunk).value();
  };
  const Layers target = {{0,
                          {.tensors = {C{.name = "kv",
                                         .kind = md::StateKind::kKv,
                                         .cell_bytes = cell_bytes,
                                         .rollback = md::Rollback::kTruncate}}}}};
  if (snapshot) {
    Layers snap = target;
    snap[0].second.tensors.push_back(C{.name = "rec",
                                       .kind = md::StateKind::kRecurrent,
                                       .encoding = md::Encoding::kF32,
                                       .cell_bytes = 4096,
                                       .cells = md::CellRule::kFixed,
                                       .fixed_cells = 1,
                                       .rollback = md::Rollback::kSnapshot});
    return {{.name = "target", .layout = lay(snap), .read_align = 0}};
  }
  const Layers mtp = {
      {0,
       {.tensors = {C{.name = "kv", .kind = md::StateKind::kKv, .cell_bytes = drafter_cell_bytes},
                    C{.name = "streams",
                      .kind = md::StateKind::kFeatures,
                      .encoding = md::Encoding::kF32,
                      .cell_bytes = drafter_cell_bytes,
                      .cells = md::CellRule::kPositionRing,
                      .fixed_cells = std::max(64U, chunk),
                      .rollback = md::Rollback::kSnapshot,
                      .target_writes = true}}}}};
  const Layers block = {{0,
                         {.tensors = {C{.name = "ring",
                                        .kind = md::StateKind::kDrafterRing,
                                        .cell_bytes = drafter_cell_bytes,
                                        .cells = md::CellRule::kPositionRing,
                                        .fixed_cells = 256,
                                        .rollback = md::Rollback::kSnapshot,
                                        .target_writes = true}}}}};
  std::vector<en::StageState> stages = {{.name = "target", .layout = lay(target), .read_align = 0}};
  if (drafters) {
    stages.push_back({.name = "mtp", .layout = lay(mtp), .read_align = 512});
    stages.push_back({.name = "block", .layout = lay(block), .read_align = 0});
  }
  return stages;
}

inline pl::StepShape Wide(std::uint16_t stage, pl::Phase phase, std::uint32_t rows,
                          std::uint32_t align, std::uint32_t context = kContext,
                          std::uint32_t slots = kSlots) {
  pl::StepShape shape{
      .stage = stage, .phase = phase, .segments = {}, .row_invariant = false, .read_align = align};
  for (std::uint8_t s = 0; s < slots; ++s) {
    shape.segments.push_back({.slot = s,
                              .rows = rows,
                              .past = context - rows,
                              .read_cells = context,
                              .outputs = rows,
                              .group = 0,
                              .want_head = true,
                              .greedy = false});
  }
  return shape;
}

// The token a chain of greedy choices gives after `prompt`: each from the
// one before it at its position (the fake's head).
inline std::vector<std::int32_t> Chain(std::span<const std::int32_t> prompt, std::size_t n) {
  std::vector<std::int32_t> out;
  std::int32_t token = prompt.back();
  auto position = static_cast<std::int32_t>(prompt.size() - 1);
  for (std::size_t k = 0; k < n; ++k) {
    token = ts::FakeLogit(token, position++, kWidth);
    out.push_back(token);
  }
  return out;
}

inline std::vector<std::int32_t> Prompt(std::size_t n, std::int32_t seed) {
  std::vector<std::int32_t> out;
  for (std::size_t i = 0; i < n; ++i) {
    out.push_back(
        static_cast<std::int32_t>((static_cast<std::int64_t>(i) * 13 + seed) % (kWidth - 1)));
  }
  return out;
}

inline std::int32_t ArgmaxOf(std::span<const float> row) {
  return static_cast<std::int32_t>(std::ranges::max_element(row) - row.begin());
}

// The same real producer API as an admitted kernel backend, over fake device
// execution. One prepaid metadata allowance backs every private instance.
class ScoreBackend final : public kn::BackendOwner {
 public:
  explicit ScoreBackend(std::shared_ptr<en::ExecutionMetadataAllowance> allowance)
      : allowance_(std::move(allowance)) {}
  const kn::StepBackend& backend() const override { return table_; }
  std::expected<llmp::execution::BackendDeclaration, std::string> Ready() const override {
    return llmp::execution::BackendDeclaration{};
  }
  bool Charge(std::uint64_t bytes) const override { return allowance_->Charge(bytes); }
  void Release(std::uint64_t bytes) const override { allowance_->Release(bytes); }

 private:
  class View final : public kn::ResourceInstance {
   public:
    explicit View(kn::ResourceOrigin origin) : ResourceInstance(std::move(origin)) {}
    kn::StepLaunch& launch() const override { return launch_; }
    std::expected<std::unique_ptr<kn::StepProgram>, std::string> Lower(
        const kn::LowerInput&) const override {
      return std::unexpected("the fake source lowers its own private program");
    }

   private:
    mutable kn::RecordingLaunch launch_;
  };
  std::expected<std::uint64_t, kn::ResourceFailure> ResourceBytes(
      kn::ResourceWorkspace) const override {
    return sizeof(View) + 64;
  }
  std::expected<kn::ResourceInstance*, kn::ResourceFailure> MakeResources(
      kn::ResourceOrigin origin, kn::ResourceWorkspace) const override {
    return new View(std::move(origin));
  }
  std::shared_ptr<en::ExecutionMetadataAllowance> allowance_;
  kn::StepBackend table_{};
};

class LlmFixture : public ::testing::Test {
 protected:
  void SetUp() override {
    rt::Llm::SharedCrossHistoryPool().ClearAll();
    // NOLINTNEXTLINE(concurrency-mt-unsafe): test environment is immutable
    const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
    ASSERT_NE(scratch, nullptr);
    root_ = fs::path(scratch) / std::format("engine-llm-{}", ::getpid());
    fs::remove_all(root_);
    fs::create_directories(root_);
    fs::permissions(root_, fs::perms::owner_all, fs::perm_options::replace);
    roles_ = {
        .installed = root_ / "installed", .spill = root_, .state = root_ / "state", .warnings = {}};
    entry_.name = "fake";
    spec_ = llmp::base::Sha256().Update(std::string_view("an engine-backed fake")).Finish();
  }
  void TearDown() override {
    Stop();
    rt::Llm::SharedCrossHistoryPool().ClearAll();
    fs::remove_all(root_);
  }

  rt::ModelSettings Settings(bool speculate) const {
    rt::ModelSettings s;
    s.name = "fake";
    s.architecture = "fake";
    s.context.value = context_rows_;
    s.prefill_chunk.value = chunk_rows_;
    s.max_slots.value = slot_count_;
    s.speculation.value = speculate;
    s.depth_cost_ratio.value = 1.16;
    return s;
  }

  rt::LlmBuild Build(bool drafters) {
    return [this, drafters](
               const rt::ModelSettings& settings) -> std::expected<rt::LlmBuildParts, std::string> {
      EXPECT_EQ(settings.context.value, context_rows_);
      rt::LlmBuildParts parts;
      std::vector<en::StageState> stages = StageStates(
          drafters, context_rows_, drafters ? std::max(chunk_rows_, kVerifyRows) : chunk_rows_,
          cell_bytes_, extent_layouts_, snapshot_contract_, drafter_cell_bytes_);
      ts::FakeSourceOptions o;
      o.collective = collective_;
      if (drafters && recurrent_commit_) {
        stages.front() = StageStates(false, context_rows_, std::max(chunk_rows_, kVerifyRows),
                                     cell_bytes_, extent_layouts_, true)
                             .front();
        stages.front().layout.items[1].contract.rollback = md::Rollback::kCommit;
        o.commits = true;
        o.replicated_draft = replicated_draft_;
      }
      for (const auto& s : stages) o.layouts.push_back(s.layout);
      o.logits = score_width_;
      o.host_bytes = plan_host_bytes_;
      o.retained = retained_rows_;
      o.features = native_outputs_;
      o.sample = sample_;
      if (score_workspace_) {
        o.extra_inputs = [](const pl::StepShape& shape) {
          if (shape.phase != pl::Phase::kScore) return std::vector<kn::InputSlot>{};
          // Canonical token padding is real bound input/DMA storage. Its
          // resource cost is independent of the head-only initial estimate.
          return std::vector<kn::InputSlot>{{.bytes = std::uint64_t{shape.rows()} * kExtent,
                                             .segment = 0,
                                             .kind = kn::InputKind::kTokens}};
        };
      }
      if (rotary_shapes_) {
        // A four-section positions input in every program (M-RoPE's,
        // StepContext::Positions(4)): what each run stages is seen_inputs[0].
        // With block_positions_, QSA's block positions too (seen_inputs[1]).
        o.extra_inputs = [block = block_positions_,
                          context = context_rows_](const pl::StepShape& shape) {
          std::vector<kn::InputSlot> slots{{.bytes = std::uint64_t{shape.rows()} * 16,
                                            .segment = llmp::ir::kJoinedSegment,
                                            .kind = kn::InputKind::kPositions,
                                            .sections = 4}};
          if (block)
            slots.push_back({.bytes = 16,
                             .segment = 0,
                             .kind = kn::InputKind::kBlockPositions,
                             .cells = {.capacity = context, .block = 4},
                             .read = 1,
                             .sections = 4});
          return slots;
        };
      }
      o.spec = spec_;
      o.head_rows = head_rows_;
      o.execution_identity = [this] { return execution_identity_; };
      if (private_score_) {
        auto allowance = en::ExecutionMetadataAllowance::Admit(node_->catalog(), node_->domain(),
                                                               kExtent, 128 * kExtent, kExtent);
        if (!allowance) return std::unexpected(allowance.error());
        o.private_backend = std::make_shared<ScoreBackend>(std::move(*allowance));
      }
      auto source = std::make_unique<ts::FakeStepSource>(std::move(o));
      source_ = source.get();
      parts.config.slots = {.model = "ignored",
                            .slots = 1,
                            .stages = stages,
                            .spec = spec_,
                            .read_align = 256,
                            .spill_place = {},
                            .spill_directory = {},
                            .invalidate = {},
                            .drop_plans = {}};
      parts.config.setup_shapes = {Wide(0, pl::Phase::kPrefill, private_score_ ? 1U : chunk_rows_,
                                        256, context_rows_, slot_count_)};
      if (hidden_shapes_) {
        // Hidden prompt chunks (I2), measured as the runtime's
        // ComponentSetupShapes(..., hidden_prompts) measures them.
        auto hidden = Wide(0, pl::Phase::kPrefill, chunk_rows_, 256, context_rows_, slot_count_);
        for (auto& segment : hidden.segments) segment.hidden = true;
        parts.config.setup_shapes.push_back(std::move(hidden));
      }
      if (media_shapes_) {
        // Prompt chunks with injected rows and spans (I3), measured as the
        // runtime's ComponentSetupShapes(..., injected_prompts) measures them.
        auto media = Wide(0, pl::Phase::kPrefill, chunk_rows_, 256, context_rows_, slot_count_);
        for (auto& segment : media.segments) segment.embeds = segment.spans = true;
        parts.config.setup_shapes.push_back(std::move(media));
      }
      if (hidden_port_bytes_ != 0) {
        // A consumer's port: runtime memory of this runner's owner.
        parts.config.kernel_memory.push_back({.name = "hidden port", .bytes = hidden_port_bytes_});
        parts.config.prepare = [this](std::span<const std::uint64_t> bases) -> en::Status {
          if (bases.size() != 1) return std::unexpected("the hidden port is not mapped");
          hidden_port_ = bases[0];
          return {};
        };
      }
      if (device_sampling_) {
        // The device sampler's plain decode, measured as the runtime's
        // ComponentSetupShapes(..., device_sampling) measures it.
        auto sampled = Wide(0, pl::Phase::kDecode, 1, 256, context_rows_, slot_count_);
        for (auto& segment : sampled.segments) segment.greedy = segment.sampled = true;
        parts.config.setup_shapes.push_back(std::move(sampled));
        if (drafters) {
          // A sampled verify's draws (SampSpec).
          auto verify = Wide(0, pl::Phase::kVerify, kVerifyRows, 256, context_rows_, slot_count_);
          for (auto& segment : verify.segments) segment.greedy = segment.sampled = true;
          parts.config.setup_shapes.push_back(std::move(verify));
        }
      }
      if (retained_rows_) {
        const auto greedy = [](pl::StepShape shape) {
          for (auto& segment : shape.segments) segment.greedy = true;
          return shape;
        };
        parts.config.setup_shapes.push_back(
            greedy(Wide(0, pl::Phase::kDecode, 1, 256, context_rows_, slot_count_)));
        if (drafters)
          parts.config.setup_shapes.push_back(
              greedy(Wide(0, pl::Phase::kVerify, kVerifyRows, 256, context_rows_, slot_count_)));
      }
      if (drafters) {
        parts.config.setup_shapes.push_back(
            Wide(0, pl::Phase::kVerify, kVerifyRows, 256, context_rows_, slot_count_));
        parts.config.setup_shapes.push_back(
            Wide(kMtp, pl::Phase::kDraft, chunk_rows_, 512, context_rows_, slot_count_));
        parts.config.setup_shapes.push_back(
            Wide(kBlock, pl::Phase::kDraft, kVerifyRows, 256, context_rows_, slot_count_));
      }
      parts.config.launch = [](llmp::providers::AddressRange)
          -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
        return std::make_unique<kn::RecordingLaunch>();
      };
      parts.config.max_verify_rows = drafters ? kVerifyRows : 0;
      if (max_prefill_capture_rows_) {
        parts.config.max_prefill_capture_rows = *max_prefill_capture_rows_;
      }
      parts.source = std::move(source);
      parts.caps.max_segments = wave_capacity_.value_or(slot_count_);
      parts.caps.join_prefill = true;
      parts.caps.equal_prefill = equal_prefill_;
      parts.caps.mixed_heads = mixed_prefill_heads_;
      parts.caps.mixed_greedy = mixed_outputs_;
      parts.caps.mixed_causal = mixed_causal_;
      if (drafters) {
        parts.mode = {.kind = en::DecodingMode::Kind::kSpeculative,
                      .drafters = {{.stage = kMtp,
                                    .shape = en::DrafterSpec::Shape::kAutoregressive,
                                    .max_depth = 2,
                                    .catch_up = true},
                                   {.stage = kBlock,
                                    .shape = en::DrafterSpec::Shape::kBlock,
                                    .max_depth = 2,
                                    .fill = kFill}},
                      .combine = en::DecodingMode::Drafters::kCascade,
                      .row_invariant = false};
      }
      if (drafters && native_outputs_) {
        parts.mode.drafters.resize(1);
        auto& draft = parts.mode.drafters.front();
        draft.max_depth = 3;
        draft.features = true;
        draft.device_tokens = true;
        draft.draft_before_limit = true;
        draft.adaptive = true;
        parts.device_verify = true;
        parts.branch_depth = 3;
      }
      parts.wave_mode = wave_mode_;
      parts.logit_width = score_width_;
      if (chat_assets_) parts.chat_assets = *chat_assets_;
      parts.choice_vocabulary = choice_vocabulary_;
      parts.device_greedy = device_greedy_;
      parts.device_sampling = device_sampling_;
      parts.prefill = {.chunk_rows = chunk_rows_,
                       .lookahead = prefill_lookahead_,
                       .capture_ahead = prefill_lookahead_ != 0,
                       .prepare_ahead = prefill_lookahead_ != 0,
                       .state_only = true};
      parts.architecture = "fake";
      return parts;
    };
  }

  // A node and the model on it, as the server registers it: Setup, the
  // workspace, the node's start, then `before_register` (the kept
  // conversations' places, D-105), Register, the node runs, Bind.
  void Start(bool drafters, bool speculate,
             const std::function<void(rt::Llm&)>& before_register = {}) {
    node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
        .compute_streams = compute_streams_, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
    ASSERT_TRUE(node_->Open());
    const std::uint64_t fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();
    llm_ =
        std::make_unique<rt::Llm>(*node_, entry_, Settings(speculate), roles_, 0, Build(drafters));
    llm_->set_turn_checkpoints(save_checkpoints_);
    auto set = llm_->Setup();
    ASSERT_TRUE(set) << Why(set);
    ASSERT_TRUE(
        node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
    auto started = node_->Start(Bytes(fixed + (128 * kExtent)));
    ASSERT_TRUE(started) << Why(started);
    if (before_register) before_register(*llm_);
    auto registered = llm_->Register();
    ASSERT_TRUE(registered) << Why(registered);
    node_->Run();
    auto bound = llm_->Bind();
    ASSERT_TRUE(bound) << Why(bound);
  }

  // A model with no drafter that speculates from copies of its own history
  // (DecodingMode::history_depth), built from the drafterless fake with the
  // verify shapes and rows the production build adds. The head walks a cycle
  // by position, the token after position p being 10 + (p + 1) % 4.
  void StartHistoryOnly(std::uint32_t depth = 3, std::uint64_t budget_extents = 128) {
    auto build =
        [this, depth](
            const rt::ModelSettings& settings) -> std::expected<rt::LlmBuildParts, std::string> {
      auto parts = Build(/*drafters=*/false)(settings);
      if (!parts) return parts;
      parts->config.max_verify_rows = depth + 1;
      // native_outputs_: the device chooses greedy tokens (plain and verify).
      parts->device_greedy = native_outputs_;
      parts->device_verify = native_outputs_;
      parts->config.setup_shapes.push_back(
          Wide(0, pl::Phase::kVerify, depth + 1, 256, context_rows_, slot_count_));
      if (device_sampling_) {
        // A sampled verify's draws (SampSpec).
        auto verify = Wide(0, pl::Phase::kVerify, depth + 1, 256, context_rows_, slot_count_);
        for (auto& segment : verify.segments) segment.greedy = segment.sampled = true;
        parts->config.setup_shapes.push_back(std::move(verify));
      }
      parts->mode = {.kind = en::DecodingMode::Kind::kSpeculative,
                     .drafters = {},
                     .combine = en::DecodingMode::Drafters::kCascade,
                     .row_invariant = row_invariant_mode_,
                     .history_depth = depth};
      return parts;
    };
    node_ = std::make_unique<en::PagedNode>(en::NodeSettings{
        .compute_streams = compute_streams_, .slots = 2, .copy_lane = true, .slot_bytes = kExtent});
    ASSERT_TRUE(node_->Open());
    const std::uint64_t fixed = node_->catalog().OccupancyOf(node_->domain()).Total().value();
    llm_ =
        std::make_unique<rt::Llm>(*node_, entry_, Settings(/*speculate=*/false), roles_, 0, build);
    auto set = llm_->Setup();
    ASSERT_TRUE(set) << Why(set);
    ASSERT_TRUE(
        node_->MapWorkspace(llm_->activations_needed(), std::max(llm_->pool_needed(), kExtent)));
    ASSERT_TRUE(node_->Start(Bytes(fixed + (budget_extents * kExtent))));
    ASSERT_TRUE(llm_->Register());
    node_->Run();
    ASSERT_TRUE(llm_->Bind());
    source_->options().transform_logits = [](pl::Phase, std::int32_t, std::int32_t pos,
                                             std::span<float> row) {
      std::ranges::fill(row, -100.0F);
      row[static_cast<std::size_t>(10 + (pos + 1) % 4)] = 20.0F;
    };
    source_->options().transform_native_token = [](pl::Phase, std::int32_t, std::int32_t pos,
                                                   std::int32_t) { return 10 + (pos + 1) % 4; };
  }

  void Stop() {
    if (node_ == nullptr) return;
    for (std::uint32_t stream = 0; stream < compute_streams_; ++stream)
      if (node_->InRequest(stream)) EXPECT_TRUE(node_->EndRequest(stream));
    if (llm_ != nullptr) {
      std::array<en::PagedModel*, 1> models = {&llm_->paged()};
      auto closed = node_->TearDown(models);
      EXPECT_TRUE(closed) << Why(closed);
    } else {
      auto closed = node_->TearDown({});
      EXPECT_TRUE(closed) << Why(closed);
    }
    llm_.reset();
    node_.reset();
  }

  void ObserveDepth(std::size_t slot, std::uint32_t depth, std::uint32_t kept) {
    rt::LlmTestAccess::ObserveDepth(*llm_, BranchAt(slot), depth, kept);
  }
  const llmp::execution::DraftSchedule& Depth(std::size_t slot) {
    return rt::LlmTestAccess::Depth(*llm_, BranchAt(slot));
  }

  rt::Llm::Branch& BranchAt(std::size_t index) { return **llm_->branch(index); }

  void Open(std::vector<rt::Llm::Branch*> branches) {
    auto selected = llm_->SelectBranches(branches);
    ASSERT_TRUE(selected) << Why(selected);
    auto begun =
        node_->BeginRequest(llm_->paged().stream(), llm_->request_closure(), "a test turn");
    ASSERT_TRUE(begun) << Why(begun);
  }
  void Close() {
    auto ended = node_->EndRequest(llm_->paged().stream());
    EXPECT_TRUE(ended) << Why(ended);
  }

  struct Turned {
    rt::Generation out;
    std::uint32_t reused = 0;
  };
  // One turn on a branch, in a request of its own, as the chat route runs
  // one: its prompt prepared (reuse, chunks, a checkpoint at `boundary`),
  // then its reply generated.
  Turned Turn(std::size_t index, const std::vector<std::int32_t>& prompt, std::uint32_t max_tokens,
              bool keep_logits = false, std::uint32_t boundary = 0) {
    Turned t;
    rt::Llm::Branch& branch = BranchAt(index);
    Open({&branch});
    std::vector<float> last;
    auto prepared = branch.PreparePrompt(prompt, boundary, last, t.reused);
    EXPECT_TRUE(prepared) << Why(prepared);
    rt::GenerateOptions options;
    options.max_tokens = max_tokens;
    options.keep_logits = keep_logits;
    if (prepared) {
      auto generated = branch.Generate(last, options, t.out);
      EXPECT_TRUE(generated) << Why(generated);
    }
    Close();
    return t;
  }

  template <std::size_t N>
  void JoinedTurn(const std::array<std::vector<std::int32_t>, N>& prompts,
                  std::array<rt::Generation, N>& outputs, bool stagger = false) {
    std::vector<rt::Llm::Branch*> branches;
    for (std::size_t i = 0; i < N; ++i) branches.push_back(&BranchAt(i));
    Open(std::move(branches));
    const auto finish = [](rt::Llm::GenerationSession* session) {
      if (!session) return;
      if (!session->done()) session->Cancel();
      (void)session->Finish();
      delete session;
    };
    std::array<std::unique_ptr<rt::Llm::GenerationSession, decltype(finish)>, N> sessions;
    rt::GenerateOptions options;
    options.max_tokens = 16;
    options.keep_logits = true;
    for (std::size_t i = 0; i < sessions.size(); ++i) {
      std::uint32_t reused = 0;
      std::vector<float> head;
      ASSERT_TRUE(BranchAt(i).PreparePrompt(prompts[i], 0, head, reused));
      auto begun = BranchAt(i).BeginGeneration(head, options, outputs[i]);
      ASSERT_TRUE(begun) << Failed(begun).value_or("");
      sessions[i].reset(begun->release());
    }
    for (unsigned step = 0; step < 32; ++step) {
      std::vector<rt::Llm::GenerationSession*> active;
      for (auto& session : sessions)
        if (session && !session->done()) active.push_back(session.get());
      if (active.empty()) break;
      ASSERT_TRUE(llm_->RunGenerationWave(active));
      if (stagger && step + 1 < N) {
        sessions[step]->Cancel();
        EXPECT_TRUE(sessions[step]->Finish());
        sessions[step].reset();
        std::vector<rt::Llm::Branch*> remaining;
        for (std::size_t i = step + 1; i < N; ++i) remaining.push_back(&BranchAt(i));
        ASSERT_TRUE(llm_->SelectBranches(remaining));
      }
    }
    for (auto& session : sessions) {
      if (!session) continue;
      EXPECT_TRUE(session->done());
      if (!session->done()) session->Cancel();
      EXPECT_TRUE(session->Finish());
    }
    Close();
  }

  // What follows a branch's history: its next prompt continues it.
  std::vector<std::int32_t> Continue(std::size_t index, const rt::Generation& out,
                                     const std::vector<std::int32_t>& more) {
    std::vector<std::int32_t> prompt = BranchAt(index).history();
    prompt.push_back(out.tokens.back());  // the last reply token, not yet in the state
    prompt.insert(prompt.end(), more.begin(), more.end());
    return prompt;
  }

  std::vector<std::byte> NativeImage(std::uint32_t owner) const {
    std::vector<std::byte> image;
    const auto append = [&](const void* data, std::size_t bytes) {
      const auto* first = static_cast<const std::byte*>(data);
      image.insert(image.end(), first, first + bytes);
    };
    const auto& slots = llm_->runner().slots();
    const auto positions = slots.positions(owner);
    append(&positions, sizeof(positions));
    for (std::size_t stage = 0; stage < slots.stages(); ++stage) {
      const auto& live = slots.live(owner, stage);
      for (const auto& range : live.used_ranges()) {
        append(&range.region, sizeof(range.region));
        append(&range.offset, sizeof(range.offset));
        append(&range.bytes, sizeof(range.bytes));
        append(reinterpret_cast<const void*>(live.base(range.region) + range.offset), range.bytes);
      }
    }
    return image;
  }

  struct CausalSessions {
    const std::vector<std::int32_t> original = Prompt(17, 3), incoming = Prompt(5, 9);
    rt::GenerateOptions options;
    rt::Generation out;
    std::unique_ptr<rt::Llm::PromptSession> prompt;
    std::unique_ptr<rt::Llm::GenerationSession> generation;
    CausalSessions() {
      options.max_tokens = 4;
      options.stop = false;
    }
    ~CausalSessions() {
      if (prompt) {
        if (!prompt->done()) prompt->Cancel();
        (void)prompt->Finish();
      }
      if (generation) {
        if (!generation->done()) generation->Cancel();
        (void)generation->Finish();
      }
    }
  };
  std::expected<std::unique_ptr<CausalSessions>, std::string> ReadyCausal(
      bool prompt_token = false) {
    auto sessions = std::make_unique<CausalSessions>();
    std::vector<float> head;
    auto warm = BranchAt(0).Prefill(sessions->original, head);
    if (!warm) return std::unexpected(Why(warm));
    auto generation = BranchAt(0).BeginGeneration(head, sessions->options, sessions->out);
    if (!generation) return std::unexpected(Failed(generation).value_or("generation"));
    sessions->generation = std::move(*generation);
    auto prompt = BranchAt(1).BeginPrompt(sessions->incoming);
    if (!prompt) return std::unexpected(Failed(prompt).value_or("prompt"));
    sessions->prompt = std::move(*prompt);
    if (prompt_token) sessions->prompt->SetGenerationOutput(sessions->options);
    while (!sessions->prompt->done()) {
      const auto next = sessions->prompt->NextUnit();
      if (!next) return std::unexpected(Failed(next).value_or("unit"));
      if (next->phase == rt::Llm::PromptSession::Phase::kChunk) break;
      auto advanced = sessions->prompt->Advance();
      if (!advanced) return std::unexpected(Why(advanced));
    }
    return sessions;
  }

  std::uint32_t compute_streams_ = 1;
  std::uint64_t cell_bytes_ = 256;
  std::uint64_t drafter_cell_bytes_ = 256;
  // Each plan's host bytes (FakeSourceOptions::host_bytes).
  std::uint64_t plan_host_bytes_ = 4096;
  bool extent_layouts_ = false;  // StageStates' by_extent
  bool recurrent_commit_ = false;
  bool replicated_draft_ = false;
  providers::CollectiveProvider* collective_ = nullptr;
  bool snapshot_contract_ = false;  // StageStates' snapshot (KV + fixed recurrent)
  std::uint32_t context_rows_ = kContext, chunk_rows_ = kChunk, slot_count_ = kSlots;
  std::uint32_t head_rows_ = 0;
  fs::path root_;
  llmp::config::RuntimeRoles roles_;
  llmp::config::ModelEntry entry_;
  llmp::base::Sha256Digest spec_{};
  std::unique_ptr<en::PagedNode> node_;
  std::unique_ptr<rt::Llm> llm_;
  ts::FakeStepSource* source_ = nullptr;
  std::expected<std::optional<llmp::base::Sha256Digest>, std::string> execution_identity_{
      std::nullopt};
  std::optional<llmp::execution::AdaptiveWaveMode> wave_mode_;
  bool native_outputs_ = false, mixed_causal_ = false;
  bool row_invariant_mode_ = false;  // StartHistoryOnly: D-092's exact verify
  bool device_greedy_ = true;
  // Plain sampled decode on the device (LlmBuildParts::device_sampling),
  // each sampled row's record from `sample_` (FakeSourceOptions::sample).
  bool device_sampling_ = false;
  std::function<llmp::execution::SampleRecord(pl::Phase, std::int32_t, std::int32_t,
                                              std::span<const std::int32_t>, std::int32_t)>
      sample_;
  // Greedy logits heads keep their rows for a readback (FakeSourceOptions::
  // retained), measured by greedy decode (and verify) setup shapes.
  bool retained_rows_ = false;
  std::uint32_t prefill_lookahead_ = 2;
  std::optional<std::uint32_t> max_prefill_capture_rows_;
  std::optional<std::uint32_t> wave_capacity_;
  bool private_score_ = false, score_workspace_ = false, mixed_outputs_ = false;
  std::uint32_t score_width_ = kWidth;
  // The chat assets a build read and the bound of its device's choices it
  // chose by them (LlmBuildParts::chat_assets, choice_vocabulary), for
  // Setup to adopt.
  std::optional<rt::ChatAssets> chat_assets_;
  std::uint32_t choice_vocabulary_ = 0;
  bool equal_prefill_ = false, mixed_prefill_heads_ = false;
  bool save_checkpoints_ = true;  // Llm::set_turn_checkpoints at Start
  // I2: hidden prompt chunks among the setup shapes, and a port of this many
  // bytes mapped as the runner's runtime memory (its base, once prepared).
  bool hidden_shapes_ = false;
  bool media_shapes_ = false;
  // P3b-1a: every program takes four-section rotary positions.
  bool rotary_shapes_ = false;
  bool block_positions_ = false;  // with rotary_shapes_: QSA's block positions
  std::uint64_t hidden_port_bytes_ = 0, hidden_port_ = 0;
};

}  // namespace llmp::test_support::llm_fixture
#endif  // LLMP_TESTS_SUPPORT_LLM_FIXTURE_H_
