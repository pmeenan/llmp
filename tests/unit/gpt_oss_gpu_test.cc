// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// gpt-oss's new surface on the GPU through planner::Plan,
// kernels::ggml::LowerStep and BoundGraph::Run (labels `gpu`, `models`):
// - its YaRN rotation against Hugging Face transformers' own frequencies
//   (gpt_oss_rope_cases.h's golden): the unrounded correction range
//   (RopeParams::yarn_unrounded, lowered as GGML rope word 12 to the owned
//   launcher, rope_scaled.cuh) and the rounded one (upstream's launcher);
// - its D64 attention with per-head sinks over a sliding-window mask
//   (64 query heads over 8 KV heads), on the device's vector and tensor-core
//   kernels and decomposed (soft_max with sinks), against the reference
//   executor (op.h's kAttention definition).
// The harness is media_ops_gpu_test's.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "components/graph_io.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "ggml.h"
#include "gpt_oss_rope_cases.h"
#include "ir/builder.h"
#include "ir/decompose.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/common/step_program.h"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/executor.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/lower.h"
#include "kernels/ggml/tensors.h"
#include "kernels/reference/exec.h"
#include "planner/plan.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

namespace llmp {
namespace {

namespace ex = llmp::execution;
namespace kg = llmp::kernels::ggml;
namespace kn = llmp::kernels;
namespace pl = llmp::planner;
namespace go = llmp::test_gpt_oss;
using providers::FenceState;

constexpr std::uint64_t kPoolBytes = 64ULL << 20;
constexpr std::uint64_t kCublasBytes = 32ULL << 20;

struct Bindings {
  std::vector<std::pair<ir::TensorId, std::vector<float>>> values;
  std::vector<std::pair<ir::TensorId, std::vector<std::int64_t>>> ints;
};

class Gpu {
 public:
  static Gpu& Instance() {
    static Gpu gpu;
    return gpu;
  }
  providers::DeviceExecution& execution() { return *execution_; }
  kg::LaunchContext& launch() { return *launch_; }
  const ex::Registry& registry() const { return *registry_; }
  void Finish() {
    const auto fence = execution_->Record(stream_).value();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    FenceState state = FenceState::kPending;
    while ((state = execution_->Query(fence).value()) == FenceState::kPending &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    ASSERT_EQ(state, FenceState::kComplete);
    ASSERT_TRUE(execution_->Release(fence).has_value());
  }

 private:
  Gpu() {
    execution_ = std::move(providers::cuda::OpenDeviceExecution(0).value());
    stream_ = execution_->CreateStream().value();
    EXPECT_EQ(cudaMalloc(&pool_, kPoolBytes), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&cublas_memory_, kCublasBytes), cudaSuccess);
    cublas_ = std::move(
        kg::CublasHandle::Create(0, *execution_, stream_,
                                 {.base = reinterpret_cast<std::uintptr_t>(cublas_memory_),
                                  .size = base::Bytes(kCublasBytes)})
            .value());
    launch_ = std::move(kg::LaunchContext::Create(0, *execution_, stream_,
                                                  {.base = reinterpret_cast<std::uintptr_t>(pool_),
                                                   .size = base::Bytes(kPoolBytes)},
                                                  cublas_.get())
                            .value());
    registry_ = std::make_unique<ex::Registry>(ex::Registry::Create(kg::Implementations()).value());
  }
  std::unique_ptr<providers::DeviceExecution> execution_;
  providers::StreamId stream_{};
  void* pool_ = nullptr;
  void* cublas_memory_ = nullptr;
  std::unique_ptr<kg::CublasHandle> cublas_;
  std::unique_ptr<kg::LaunchContext> launch_;
  std::unique_ptr<ex::Registry> registry_;
};

struct Device {
  std::vector<void*> blocks;
  ~Device() {
    for (void* p : blocks) EXPECT_EQ(cudaFree(p), cudaSuccess);
  }
  std::uint64_t Allocate(std::size_t bytes) {
    void* p = nullptr;
    const std::size_t rounded = std::max<std::size_t>(((bytes + 255) / 256) * 256, 256);
    EXPECT_EQ(cudaMalloc(&p, rounded), cudaSuccess);
    EXPECT_EQ(cudaMemset(p, 0, rounded), cudaSuccess);
    blocks.push_back(p);
    return reinterpret_cast<std::uintptr_t>(p);
  }
};

std::vector<float> Read(const ggml_tensor* t) {
  std::vector<float> out(static_cast<std::size_t>(ggml_nelements(t)));
  EXPECT_EQ(t->type, GGML_TYPE_F32);
  EXPECT_TRUE(ggml_is_contiguous(t));
  EXPECT_EQ(cudaMemcpy(out.data(), t->data, out.size() * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess);
  return out;
}

// Plans, lowers and runs `graph` once; the selected implementations and
// the output's values.
struct Ran {
  std::set<std::string> implementations;
  std::vector<float> values;
};
std::expected<Ran, std::string> RunOnGpu(const ir::Graph& graph, const Bindings& bind,
                                         pl::Policy policy = {}) {
  auto& gpu = Gpu::Instance();
  Device mem;
  // The staged bytes: the reference executor encodes each input as a
  // binding would.
  auto exec = kn::reference::Executor::Create(graph);
  if (!exec) return std::unexpected(exec.error().detail);
  for (const auto& [id, values] : bind.values)
    if (!exec->BindValues(id, values)) return std::unexpected("bind values");
  for (const auto& [id, ints] : bind.ints)
    if (!exec->BindInts(id, ints)) return std::unexpected("bind ints");
  const std::vector<ir::TensorId> staged(graph.inputs().begin(), graph.inputs().end());
  auto plan =
      pl::Plan(graph.Clone(), gpu.registry(), {.device_class = "sm_121", .arch = 121}, policy,
               {.staged = staged,
                .written = kg::WrittenBytes,
                .within = kg::WithinRoot,
                .activation_alignment = 256,
                .alignment_staged = staged});
  if (!plan) return std::unexpected("plan: " + plan.error().detail);
  Ran ran;
  for (const auto& step : plan->steps)
    ran.implementations.insert(std::string(gpu.registry().at(step.implementation).name));
  const components::GraphBuildIO io{
      .graph = graph, .inputs = graph.inputs(), .outputs = graph.outputs(), .weights = {}};
  kn::Addresses addresses;
  addresses.weight = [](const ir::WeightRef&, format::PartRole) -> std::uint64_t { return 0; };
  addresses.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256ULL; };
  addresses.activations = 0;
  addresses.activation_bytes = 0;
  addresses.activation_alignment = 256;
  const auto choices = kg::DeviceChoicesOf(gpu.launch());
  auto measured = kg::LowerStep({*plan, io, addresses}, gpu.registry(), choices);
  if (!measured) return std::unexpected("measure: " + measured.error().detail);
  const std::uint64_t bytes =
      std::max<std::uint64_t>(std::max(plan->placement.extent, measured->extent), 256);
  addresses.activations = mem.Allocate(bytes);
  addresses.activation_bytes = bytes;
  auto lowered = kg::LowerStep({*plan, io, addresses}, gpu.registry(), choices);
  if (!lowered) return std::unexpected("lower: " + lowered.error().detail);
  for (const kn::InputSlot& slot : lowered->inputs) {
    const auto staged_bytes = exec->Bytes(slot.tensor);
    if (staged_bytes.size() != slot.bytes) return std::unexpected("an input slot's size differs");
    EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(slot.device_address), staged_bytes.data(),
                         staged_bytes.size(), cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  auto bound = kg::BoundGraph::Bind(gpu.registry(), lowered->plan);
  if (!bound) return std::unexpected("bind: " + bound.error().detail);
  if (auto run = bound->Run(gpu.launch()); !run)
    return std::unexpected("run: " + run.error().detail);
  gpu.Finish();
  if (lowered->keep.empty()) return std::unexpected("no kept output");
  ran.values = Read(lowered->keep[0]);
  return ran;
}

TEST(GptOssRopeGpuTest, YarnMatchesTransformersRoundedAndUnroundedOnTheDevice) {
  const auto g = go::LoadYarnGolden();
  ASSERT_TRUE(g) << g.error();
  const auto run = [&](bool unrounded) -> std::expected<Ran, std::string> {
    ir::Builder b;
    b.SetOwner(0);
    const auto tokens = static_cast<std::uint64_t>(go::kPositions.size());
    const auto x =
        b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({g->head_dim, 1, tokens})));
    const auto pos = b.Input(ir::Dense(format::Encoding::kI32, ir::ShapeOf({tokens})));
    b.Output(b.Rope(x, pos, {}, go::Rotation(*g, unrounded)));
    auto graph = std::move(b).Finish();
    if (!graph) return std::unexpected(graph.error().detail);
    Bindings bind;
    bind.values.emplace_back(x, go::UnitHeads(g->head_dim));
    bind.ints.emplace_back(pos,
                           std::vector<std::int64_t>(go::kPositions.begin(), go::kPositions.end()));
    return RunOnGpu(*graph, bind);
  };
  const auto unrounded = run(true);
  ASSERT_TRUE(unrounded) << unrounded.error();
  const auto rounded = run(false);
  ASSERT_TRUE(rounded) << rounded.error();
  EXPECT_TRUE(unrounded->implementations.contains("ggml.rope.neox") ||
              unrounded->implementations.contains("ggml.rope.ext"));
  const std::vector<double> want_unrounded = go::Expected(*g, g->cases[0]);
  const std::vector<double> want_rounded = go::Expected(*g, g->cases[1]);
  EXPECT_LE(go::WorstGap(unrounded->values, want_unrounded), go::kBound);
  EXPECT_LE(go::WorstGap(rounded->values, want_rounded), go::kBound);
  EXPECT_GT(go::WorstGap(unrounded->values, want_rounded), 0.1);
  EXPECT_GT(go::WorstGap(rounded->values, want_unrounded), 0.1);
}

// gpt-oss's attention: head 64, 64 query heads over 8 KV heads, a learned
// sink per head, F16 K/V over 256-padded cells and a window of 128 (the
// sliding layers') or none, at decode (1 row) and a prefill chunk (64 rows),
// as planned (the flash-attention kernels) and decomposed (the scores'
// soft_max with sinks), each against the reference executor.
TEST(GptOssAttentionGpuTest, SinksMatchTheReferenceOnTheDeviceAndDecomposed) {
  constexpr std::uint64_t kHead = 64;
  constexpr std::uint64_t kHeads = 64;
  constexpr std::uint64_t kCells = 512;
  // Written before the first run (F4, 2026-11-04): F16 K/V are exact on
  // both sides; the device's exp and its reduction order give a few 1e-4.
  constexpr double kAttentionBound = 2e-3;
  std::mt19937 random(64);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const auto values = [&](std::size_t count, float scale) {
    std::vector<float> out(count);
    for (float& v : out) v = normal(random) * scale;
    return out;
  };
  // gpt-oss's 8 query heads a KV head, and 16 (a whole multiple of 8, which
  // the tensor-core kernel's sink rule admits).
  for (const std::uint64_t kKvHeads : {8ULL, 4ULL}) {
    for (const std::uint64_t rows : {1ULL, 64ULL}) {
      for (const std::uint32_t window : {0U, 128U}) {
        SCOPED_TRACE(std::to_string(rows) + " rows, window " + std::to_string(window) + ", " +
                     std::to_string(kHeads / kKvHeads) + " heads a KV head");
        const std::uint64_t past = 300;  // cells before the first query row
        std::vector<float> mask(kCells * rows, -std::numeric_limits<float>::infinity());
        for (std::uint64_t r = 0; r < rows; ++r) {
          const std::uint64_t pos = past + r;
          for (std::uint64_t c = 0; c <= pos && c < kCells; ++c) {
            if (window == 0 || pos - c < window) mask[(r * kCells) + c] = 0.0F;
          }
        }
        const auto build = [&](Bindings& bind) {
          ir::Builder b;
          b.SetOwner(0);
          const auto q =
              b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kHead, rows, kHeads})), "q");
          const auto k = b.Input(
              ir::Dense(format::Encoding::kF16, ir::ShapeOf({kHead, kCells, kKvHeads})), "k");
          const auto v = b.Input(
              ir::Dense(format::Encoding::kF16, ir::ShapeOf({kHead, kCells, kKvHeads})), "v");
          const auto m =
              b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kCells, rows})), "mask");
          const auto sinks =
              b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kHeads})), "sinks");
          b.Output(b.Attention(q, k, v, m, sinks,
                               {.scale = 0.125F,
                                .window = window,
                                .sinks = true,
                                .accumulate = ir::Accumulate::kF32}));
          random.seed(64);
          bind.values.emplace_back(q, values(kHead * rows * kHeads, 1.0F));
          bind.values.emplace_back(k, values(kHead * kCells * kKvHeads, 1.0F));
          bind.values.emplace_back(v, values(kHead * kCells * kKvHeads, 1.0F));
          bind.values.emplace_back(m, mask);
          bind.values.emplace_back(sinks, values(kHeads, 2.0F));
          return std::move(b).Finish();
        };
        Bindings bind;
        auto graph = build(bind);
        ASSERT_TRUE(graph) << graph.error().detail;
        auto exec = kn::reference::Executor::Create(*graph);
        ASSERT_TRUE(exec);
        for (const auto& [id, vals] : bind.values) ASSERT_TRUE(exec->BindValues(id, vals));
        ASSERT_TRUE(exec->Run());
        const auto want_f = exec->Values(graph->outputs()[0]);
        ASSERT_TRUE(want_f);
        const std::vector<double> want(want_f->begin(), want_f->end());

        // Pinned: the vector kernel decodes one row, the common tensor-core
        // kernel (whose sinks are read a group at a time, RE-030) the chunk.
        // The vector kernel otherwise accepts any row count and the measured
        // ranks prefer it at 64 rows, so the policy caps it at 8 rows
        // (vector_rows) to hold the tensor-core path with sinks to the reference.
        pl::Policy policy;
        policy.vector_rows = 8;
        const auto planned = RunOnGpu(*graph, bind, policy);
        ASSERT_TRUE(planned) << planned.error();
        const std::string want_kernel =
            rows == 1 ? "ggml.flash_attn_ext.vec" : "ggml.flash_attn_ext.mma_common";
        std::string ran;
        for (const auto& name : planned->implementations) ran += " " + name;
        EXPECT_TRUE(planned->implementations.contains(want_kernel))
            << "expected " << want_kernel << ", ran" << ran;
        EXPECT_LE(go::WorstGap(planned->values, want), kAttentionBound);

        // Decomposed: the scores' soft_max carries the sinks.
        auto expanded = ir::ExpandWithMap(*graph, true);
        ASSERT_TRUE(expanded) << expanded.error().detail;
        Bindings moved;
        for (const auto& [id, vals] : bind.values) {
          moved.values.emplace_back(expanded->map[id.v], vals);
        }
        const auto flat = RunOnGpu(expanded->graph, moved);
        ASSERT_TRUE(flat) << flat.error();
        EXPECT_TRUE(flat->implementations.contains("ggml.soft_max"));
        EXPECT_LE(go::WorstGap(flat->values, want), kAttentionBound);
      }
    }
  }
}

// gpt-oss's clamped SwiGLU as the IR's own GLU kind (kSwiGluOai, the MoE
// component's swiglu_oai): planned onto ggml.swiglu_oai, against the
// reference executor's kGlu, over values that cross the limit both ways.
TEST(GptOssSwiGluOaiGpuTest, OneGluNodeMatchesTheReferenceOnTheDevice) {
  constexpr std::uint64_t kWidth = 2880;
  constexpr std::uint64_t kRows = 12;
  // Written before the first run (F4, 2026-11-04): F32 against the
  // reference's double, GGML's expf under fast math.
  constexpr double kGluBound = 1e-4;
  std::mt19937 random(7);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 6.0F);
  const auto values = [&] {
    std::vector<float> out(kWidth * kRows);
    for (float& v : out) v = normal(random);
    return out;
  };
  ir::Builder b;
  b.SetOwner(0);
  const auto g = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kWidth, kRows})), "g");
  const auto u = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kWidth, kRows})), "u");
  b.Output(b.Glu(g, u, {.kind = ir::GluKind::kSwiGluOai, .limit = 7.0F}));
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  Bindings bind;
  bind.values.emplace_back(g, values());
  bind.values.emplace_back(u, values());
  auto exec = kn::reference::Executor::Create(*graph);
  ASSERT_TRUE(exec);
  for (const auto& [id, vals] : bind.values) ASSERT_TRUE(exec->BindValues(id, vals));
  ASSERT_TRUE(exec->Run());
  const auto want_f = exec->Values(graph->outputs()[0]);
  ASSERT_TRUE(want_f);
  const std::vector<double> want(want_f->begin(), want_f->end());
  // The reference's formula itself (op.h kSwiGluOai), at a few points.
  const auto formula = [](double gate, double up) {
    const double x = std::min(gate, 7.0);
    return x / (1.0 + std::exp(-1.702 * x)) * (std::clamp(up, -7.0, 7.0) + 1.0);
  };
  for (const std::size_t i : {0UL, 17UL, 2879UL, 30000UL}) {
    EXPECT_NEAR(want[i], formula(bind.values[0].second[i], bind.values[1].second[i]), 1e-5);
  }
  const auto ran = RunOnGpu(*graph, bind);
  ASSERT_TRUE(ran) << ran.error();
  EXPECT_TRUE(ran->implementations.contains("ggml.swiglu_oai"));
  double worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    worst = std::max(worst, std::fabs(static_cast<double>(ran->values[i]) - want[i]) /
                                std::max(1.0, std::fabs(want[i])));
  }
  EXPECT_LE(worst, kGluBound);
}

// fused.add_id, the routed experts' bias rows (ffn.moe's expert biases):
// GGML's add_id_kernel against the reference executor (its decomposition:
// the gathered rows added), gpt-oss's width, 4 of 128 experts, 12 rows.
TEST(GptOssAddIdGpuTest, ExpertBiasRowsMatchTheReferenceOnTheDevice) {
  constexpr std::uint64_t kWidth = 2880;
  constexpr std::uint64_t kUsed = 4;
  constexpr std::uint64_t kExperts = 128;
  constexpr std::uint64_t kRows = 12;
  // Written before the first run (F4, 2026-11-04): one F32 addition on
  // both sides, so equal to F32 rounding.
  constexpr double kAddIdBound = 1e-6;
  std::mt19937 random(11);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 2.0F);
  std::uniform_int_distribution<std::int64_t> expert(0, kExperts - 1);
  ir::Builder b;
  b.SetOwner(0);
  const auto a =
      b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kWidth, kUsed, kRows})), "a");
  const auto bias =
      b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kWidth, kExperts})), "bias");
  const auto ids = b.Input(ir::Dense(format::Encoding::kI32, ir::ShapeOf({kUsed, kRows})), "ids");
  const std::array<ir::TensorId, 3> sources{a, bias, ids};
  b.Output(b.Fused(ir::FusedKind::kAddId, sources).ids[0]);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  Bindings bind;
  std::vector<float> av(kWidth * kUsed * kRows), bv(kWidth * kExperts);
  for (float& v : av) v = normal(random);
  for (float& v : bv) v = normal(random);
  std::vector<std::int64_t> iv(kUsed * kRows);
  for (auto& v : iv) v = expert(random);
  bind.values.emplace_back(a, av);
  bind.values.emplace_back(bias, bv);
  bind.ints.emplace_back(ids, iv);
  auto exec = kn::reference::Executor::Create(*graph);
  ASSERT_TRUE(exec);
  for (const auto& [id, vals] : bind.values) ASSERT_TRUE(exec->BindValues(id, vals));
  for (const auto& [id, vals] : bind.ints) ASSERT_TRUE(exec->BindInts(id, vals));
  ASSERT_TRUE(exec->Run());
  const auto want = exec->Values(graph->outputs()[0]);
  ASSERT_TRUE(want);
  // The definition itself at a few points: a + b[:, ids[u, t]].
  for (const std::size_t i : {0UL, 2879UL, 2880UL * 5 + 7, 2880UL * 47 + 2879}) {
    const std::size_t row = i / kWidth, col = i % kWidth;
    EXPECT_FLOAT_EQ((*want)[i], av[i] + bv[(static_cast<std::size_t>(iv[row]) * kWidth) + col]);
  }
  const auto ran = RunOnGpu(*graph, bind);
  ASSERT_TRUE(ran) << ran.error();
  EXPECT_TRUE(ran->implementations.contains("ggml.add_id"));
  double worst = 0.0;
  for (std::size_t i = 0; i < want->size(); ++i) {
    worst = std::max(worst, std::fabs(static_cast<double>(ran->values[i]) - (*want)[i]) /
                                std::max(1.0, std::fabs(static_cast<double>((*want)[i]))));
  }
  EXPECT_LE(worst, kAddIdBound);
}

}  // namespace
}  // namespace llmp
