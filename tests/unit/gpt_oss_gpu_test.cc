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

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <format>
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
#include "kernels/ggml/plan_step.h"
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

constexpr std::uint64_t kPoolBytes = 512ULL << 20;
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
  kg::CublasHandle& cublas() { return *cublas_; }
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
    // The work stream is non-blocking, so legacy-stream fills and pageable
    // copies are not ordered with its kernels: wait for them (CatFlake).
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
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
  std::set<std::string> launched;  // the lowered steps' concrete members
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
  for (const auto& step : lowered->plan.steps)
    ran.launched.insert(std::string(step.implementation));
  for (const kn::InputSlot& slot : lowered->inputs) {
    const auto staged_bytes = exec->Bytes(slot.tensor);
    if (staged_bytes.size() != slot.bytes) return std::unexpected("an input slot's size differs");
    EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(slot.device_address), staged_bytes.data(),
                         staged_bytes.size(), cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);  // see Device::Allocate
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

// gpt-oss's attention at production prefill widths (G1, 2026-11-05): one
// 1,024- or 4,096-row step from position 0 over its own cells (a sliding
// layer's ring of window + chunk cells, a full layer's chunk), as planned
// (the vector kernel) and pinned to the tensor-core kernel (vector_rows 8,
// which served prefill takes), against a direct double evaluation of op.h's
// kAttention on sampled rows (the reference executor would score every
// masked cell). Queries at scale 1 and 4: the sharper softmax at scale 4
// magnifies the kernels' F16 operands.
//
// The bound (G1b, written before the run that restored scale 4): the
// 64-row case's 2e-3, or twice the gap that F16 operands alone open in the
// same direct evaluation, whichever is larger. The tensor-core kernel
// (fattn-mma) multiplies F16 tiles: Q, and the softmax weights P before
// P·V, are rounded to F16. That rounding is its precision contract with
// F16 K/V, upstream's as well, so the double evaluation with Q and P
// rounded to F16 measures how far the truth itself moves at that
// precision. The vector kernel keeps Q in F32 on NVIDIA and is held to
// the same rule, as is the tensor-core kernel at scale 1.
//
// The tensor-core kernel at scale 4 (G4, RE-068): before GGML patch 0022 it
// accumulated P·V in F16 although the node asks for Accumulate::kF32, and
// missed the rule above there (job g1b-j1b: worst 7.4e-3 at 1,024 rows and
// 1.1e-2 at 4,096), so it was held to an evaluation of its F16 arithmetic.
// With F32 accumulators every case is held to the exact rule.
TEST(GptOssAttentionGpuTest, WideChunksMatchADirectEvaluation) {
  constexpr std::uint64_t kHead = 64;
  constexpr std::uint64_t kHeads = 64;
  constexpr std::uint64_t kKvHeads = 8;
  // Written before the first run: the 64-row case's bound.
  constexpr double kAttentionBound = 2e-3;
  for (const std::uint64_t rows : {1024ULL, 4096ULL}) {
    for (const std::uint32_t window : {128U, 0U}) {
      for (const float query_scale : {1.0F, 4.0F}) {
        SCOPED_TRACE(std::to_string(rows) + " rows, window " + std::to_string(window) +
                     ", query scale " + std::to_string(query_scale));
        const std::uint64_t cells = window != 0 ? ((rows + window + 255) / 256) * 256 : rows;
        std::mt19937 random(5);  // NOLINT(bugprone-random-generator-seed): reproducible
        std::normal_distribution<float> normal(0.0F, 1.0F);
        const auto values = [&](std::size_t count, float scale) {
          std::vector<float> out(count);
          for (float& v : out) v = normal(random) * scale;
          return out;
        };
        // F16 K/V as staged: the evaluation reads the rounded values.
        const auto half = [](std::vector<float> v) {
          for (float& x : v) x = __half2float(__float2half(x));
          return v;
        };
        const std::vector<float> qv = values(kHead * rows * kHeads, query_scale);
        const std::vector<float> qh = half(qv);
        const std::vector<float> kv = half(values(kHead * cells * kKvHeads, 1.0F));
        const std::vector<float> vv = half(values(kHead * cells * kKvHeads, 1.0F));
        const std::vector<float> sv = values(kHeads, 2.0F);
        std::vector<float> mask(cells * rows, -std::numeric_limits<float>::infinity());
        for (std::uint64_t r = 0; r < rows; ++r)
          for (std::uint64_t c = 0; c <= r; ++c)
            if (window == 0 || r - c < window) mask[(r * cells) + c] = 0.0F;
        ir::Builder b;
        b.SetOwner(0);
        const auto q =
            b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kHead, rows, kHeads})), "q");
        const auto k =
            b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kHead, cells, kKvHeads})), "k");
        const auto v =
            b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kHead, cells, kKvHeads})), "v");
        const auto m =
            b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({cells, rows})), "mask");
        const auto sinks =
            b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kHeads})), "sinks");
        b.Output(b.Attention(q, k, v, m, sinks,
                             {.scale = 0.125F,
                              .window = window,
                              .sinks = true,
                              .accumulate = ir::Accumulate::kF32}));
        auto graph = std::move(b).Finish();
        ASSERT_TRUE(graph) << graph.error().detail;
        Bindings bind;
        bind.values.emplace_back(q, qv);
        bind.values.emplace_back(k, kv);
        bind.values.emplace_back(v, vv);
        bind.values.emplace_back(m, mask);
        bind.values.emplace_back(sinks, sv);
        for (const std::uint32_t vector_rows : {0U, 8U}) {
          SCOPED_TRACE("vector_rows " + std::to_string(vector_rows));
          pl::Policy policy;
          policy.vector_rows = vector_rows;
          const auto planned = RunOnGpu(*graph, bind, policy);
          ASSERT_TRUE(planned) << planned.error();
          std::string ran;
          for (const auto& name : planned->implementations) ran += " " + name;
          EXPECT_TRUE(planned->implementations.contains(
              vector_rows == 0 ? "ggml.flash_attn_ext.vec" : "ggml.flash_attn_ext.mma_common"))
              << "ran" << ran;
          ASSERT_EQ(planned->values.size(), kHead * kHeads * rows) << ran;
          double worst = 0.0, f16_gap = 0.0, exact_worst = 0.0;
          std::uint64_t worst_row = 0;
          std::vector<double> scores(cells), scores16(cells);
          // Every row of one 8-row tile in each 96, and the last row.
          for (std::uint64_t r = 0; r < rows; r = (r + 1 == rows || r % 8 != 7) ? r + 1 : r + 89) {
            for (std::uint64_t h = 0; h < kHeads; ++h) {
              const std::uint64_t kvh = h / (kHeads / kKvHeads);
              double top = sv[h], top16 = sv[h];
              for (std::uint64_t c = 0; c < cells; ++c) {
                scores[c] = scores16[c] = -INFINITY;
                if (!std::isfinite(mask[(r * cells) + c])) continue;
                double dot = 0.0, dot16 = 0.0;
                for (std::uint64_t d = 0; d < kHead; ++d) {
                  const double key = kv[((kvh * cells + c) * kHead) + d];
                  dot += static_cast<double>(qv[((h * rows + r) * kHead) + d]) * key;
                  dot16 += static_cast<double>(qh[((h * rows + r) * kHead) + d]) * key;
                }
                scores[c] = dot * 0.125;
                scores16[c] = dot16 * 0.125;
                top = std::max(top, scores[c]);
                top16 = std::max(top16, scores16[c]);
              }
              double sum = std::exp(sv[h] - top), sum16 = std::exp(sv[h] - top16);
              std::array<double, kHead> acc{}, acc16{};
              for (std::uint64_t c = 0; c < cells; ++c) {
                if (!std::isfinite(scores[c])) continue;
                const double p = std::exp(scores[c] - top);
                const double p16 = std::exp(scores16[c] - top16);
                const double p16_rounded = __half2float(__float2half(static_cast<float>(p16)));
                sum += p;
                sum16 += p16;
                for (std::uint64_t d = 0; d < kHead; ++d) {
                  acc[d] += p * vv[((kvh * cells + c) * kHead) + d];
                  acc16[d] += p16_rounded * vv[((kvh * cells + c) * kHead) + d];
                }
              }
              std::array<double, kHead> want{};
              for (std::uint64_t d = 0; d < kHead; ++d) want[d] = acc[d] / sum;
              for (std::uint64_t d = 0; d < kHead; ++d) {
                const double got = planned->values[((r * kHeads + h) * kHead) + d];
                exact_worst = std::max(exact_worst, std::fabs(got - (acc[d] / sum)));
                const double gap = std::fabs(got - want[d]);
                f16_gap = std::max(f16_gap, std::fabs((acc16[d] / sum16) - (acc[d] / sum)));
                if (!(gap <= worst)) {
                  worst = std::isnan(gap) ? INFINITY : gap;
                  worst_row = r;
                }
              }
            }
          }
          const double bound = std::max(kAttentionBound, 2 * f16_gap);
          const std::string summary =
              std::format("worst {:.3g} exact_worst {:.3g} f16_gap {:.3g} bound {:.3g}", worst,
                          exact_worst, f16_gap, bound);
          ::testing::Test::RecordProperty(
              std::format("r{}_w{}_s{}_v{}", rows, window, query_scale, vector_rows), summary);
          std::printf("wide attention: %s: %s\n",
                      std::format("{} rows, window {}, query scale {}, vector_rows {}", rows,
                                  window, query_scale, vector_rows)
                          .c_str(),
                      summary.c_str());
          EXPECT_LE(worst, bound) << "worst row " << worst_row << ", F16 gap " << f16_gap << ", ran"
                                  << ran;
        }
      }
    }
  }
}

// gpt-oss's decode attention as owner roots (F4a, prereg in
// docs/experiments/m35-f4a-owner-sinks): one fused.owner_attention of 2 to 4
// owners, each one row at its own position over its own F16 cache, with the
// layer's sinks, against a direct double evaluation (exact, and with Q and P
// rounded to F16, the tensor-core kernel's precision contract), against the
// current path (each owner's own attention node, the vector kernel at one
// row) and decomposed. G1: the owner kernel within max(2e-3, twice the gap F16
// Q and P alone open) of exact (G1b's rule). G2' (prereg amendment 4): over
// four draws a case, each draw's RMS and worst error against exact within the
// spread of each owner's own tensor-core attention (Q and P in F16 as here) at
// 8 and 32 query rows across those draws (the vector kernel keeps Q in F32;
// reported, not compared). Sink presence: with the sinks dropped (-inf) the
// kernel matches the sink-free truth and loses the sinks' own effect. The
// deciding gate is model-level (amendment 4).
TEST(GptOssAttentionGpuTest, OwnerRootsTakeSinks) {
  constexpr std::uint64_t kHead = 64;
  constexpr std::uint64_t kHeads = 64;
  constexpr std::uint64_t kKvHeads = 8;
  constexpr std::uint64_t kMaskRows = 32;
  constexpr double kAttentionBound = 2e-3;
  constexpr int kSeeds = 4;           // G2' (amendment 4): draws an operator case
  constexpr double kSinkJump = 10.0;  // dropped sinks: at least this times the error
  constexpr std::string_view kOwnerName = "llmp.flash_attn.owner_roots.mma_common";
  constexpr float kInf = std::numeric_limits<float>::infinity();
  std::mt19937 random(65);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const auto values = [&](std::size_t count, float scale) {
    std::vector<float> out(count);
    for (float& v : out) v = normal(random) * scale;
    return out;
  };
  const auto half = [](float x) { return __half2float(__float2half(x)); };
  struct Case {
    std::uint64_t owners, cells;
    bool bounded = false;  // owners' caches narrower than the mask (bounded roots)
    std::uint32_t window;
    float scale;
    // Positions near the start of a 4,096-cell mask: the hidden tail covers
    // most KV batches, so the blocks that write a tile's output (several a
    // tile, unbounded plan) find their whole share hidden and must still
    // carry the sinks (D2f-1e's visible-range pre-pass).
    bool early = false;
  };
  std::vector<Case> cases;
  for (const std::uint64_t owners : {2ULL, 3ULL, 4ULL})
    for (const std::uint64_t cells : {512ULL, 4096ULL})
      for (const std::uint32_t window : {0U, 128U})
        for (const float scale : {1.0F, 4.0F})
          cases.push_back({owners, cells, false, window, scale});
  for (const std::uint32_t window : {0U, 128U})
    for (const float scale : {1.0F, 4.0F}) cases.push_back({4, 4096, true, window, scale});
  for (const std::uint64_t owners : {2ULL, 4ULL})
    for (const std::uint32_t window : {0U, 128U})
      cases.push_back({owners, 4096, false, window, 1.0F, true});
  // Amendment 5: per draw, the owner's worst and RMS over the worse
  // tensor-core tiling's, with the sinks and with them dropped (against the
  // sink-free truth): {on worst, on RMS, off worst, off RMS}.
  std::vector<std::array<double, 4>> ratios;
  for (const Case& t : cases) {
    const std::uint64_t n = t.owners, cells = t.cells;
    SCOPED_TRACE(std::format("{} owners, {} cells, window {}, query scale {}{}", n, cells, t.window,
                             t.scale, t.bounded ? ", bounded" : ""));
    // G2' (amendment 4): the tensor-core path's own spread, over the seeds
    // and its two tilings (8 and 32 query rows an owner), of RMS and worst
    // error against exact; the owner path's, seed by seed, must sit within it.
    double tc_rms_top = 0.0, tc_worst_top = 0.0;
    std::vector<std::array<double, 2>> owner_stats;
    std::string summaries;
    for (int seed = 0; seed < kSeeds; ++seed) {
      // Each owner's position (its query's), the last ones a little apart.
      std::vector<std::uint64_t> pos(n);
      std::vector<std::uint64_t> width(n, cells);
      if (t.bounded) width = {4096, 3840, 1024, 256};
      for (std::uint64_t o = 0; o < n; ++o)
        pos[o] = t.early ? 40 + 37 * o : width[o] - 1 - (37 * o);
      const auto qv = values(kHead * kHeads * n, t.scale * 0.125F);
      std::vector<std::vector<float>> kv(n), vv(n);
      for (std::uint64_t o = 0; o < n; ++o) {
        kv[o] = values(kHead * kKvHeads * width[o], 1.0F);
        vv[o] = values(kHead * kKvHeads * width[o], 1.0F);
        for (float& x : kv[o]) x = half(x);
        for (float& x : vv[o]) x = half(x);
      }
      const auto sv = values(kHeads, 2.0F);
      std::vector<float> mask(cells * kMaskRows * n, -kInf);
      for (std::uint64_t o = 0; o < n; ++o)
        for (std::uint64_t c = 0; c <= pos[o]; ++c)
          if (t.window == 0 || pos[o] - c < t.window) mask[o * cells * kMaskRows + c] = 0.0F;
      const ir::AttnParams attn{.scale = 1.0F, .sinks = true, .accumulate = ir::Accumulate::kF32};
      // The owner node.
      Bindings owner_bind;
      auto owner_graph = [&]() {
        ir::Builder b;
        // Spatial graph ports belong to an owner (lower.cc MakeLeaf): the
        // joined operands to the first, each cache to its own.
        b.SetOwner(0);
        const auto q =
            b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kHead, 1, kHeads, n})), "q");
        const auto m = b.Input(
            ir::Dense(format::Encoding::kF16, ir::ShapeOf({cells, kMaskRows, 1, n})), "mask");
        std::vector<ir::TensorId> sources{q, m};
        std::vector<ir::TensorId> raw;
        for (const char* kind : {"k", "v"}) {
          for (std::uint64_t o = 0; o < n; ++o) {
            b.SetOwner(static_cast<std::uint8_t>(o));
            const auto in =
                b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kHead, kKvHeads, width[o]})),
                        std::format("{}{}", kind, o));
            raw.push_back(in);
            sources.push_back(b.Permute(in, {0, 2, 1, 3}));
          }
        }
        b.SetOwner(0);
        const auto s = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kHeads})), "sinks");
        sources.push_back(s);
        b.SetJoined();  // as the owner_attention rewrite emits it
        const auto joined =
            b.Fused(ir::FusedKind::kOwnerAttention, sources,
                    ir::OwnerAttnParams{.attn = attn, .owners = static_cast<std::uint32_t>(n)})[0];
        // A spatial result has an owner (lower.cc): the first's, plus zeros.
        b.SetOwner(0);
        const auto zero =
            b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kHead, kHeads, 1, n})), "zero");
        b.Output(b.Add(joined, zero));
        owner_bind.values.emplace_back(zero, std::vector<float>(kHead * kHeads * n, 0.0F));
        owner_bind.values.emplace_back(q, qv);
        owner_bind.values.emplace_back(m, mask);
        for (std::uint64_t o = 0; o < n; ++o) {
          owner_bind.values.emplace_back(raw[o], kv[o]);
          owner_bind.values.emplace_back(raw[n + o], vv[o]);
        }
        owner_bind.values.emplace_back(s, sv);
        return std::move(b).Finish();
      }();
      ASSERT_TRUE(owner_graph) << owner_graph.error().detail;
      // The current path: each owner's own attention node, joined on dim 3,
      // at one row (the vector kernel, as served) and at 8 rows whose last is
      // the owner's query (the tensor-core kernel: Q and P in F16 as the owner
      // kernel keeps them; vector_rows 4 refuses the vector kernel there).
      const auto current_graph = [&](std::uint64_t rows, Bindings& bind) {
        ir::Builder b;
        ir::TensorId joined{};
        for (std::uint64_t o = 0; o < n; ++o) {
          b.SetOwner(static_cast<std::uint8_t>(o));
          // Each owner's port of the layer's sinks (a weight in the model).
          const auto s = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kHeads})),
                                 std::format("sinks{}", o));
          bind.values.emplace_back(s, sv);
          const auto q =
              b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kHead, rows, kHeads})),
                      std::format("q{}", o));
          const auto k =
              b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kHead, kKvHeads, width[o]})),
                      std::format("k{}", o));
          const auto v =
              b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kHead, kKvHeads, width[o]})),
                      std::format("v{}", o));
          const auto m = b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({width[o], rows})),
                                 std::format("m{}", o));
          // [D, rows, H]: the last row the owner's query, the others random.
          std::vector<float> qs = values(kHead * rows * kHeads, t.scale * 0.125F);
          for (std::uint64_t h = 0; h < kHeads; ++h)
            for (std::uint64_t d = 0; d < kHead; ++d)
              qs[((h * rows + rows - 1) * kHead) + d] = qv[((o * kHeads + h) * kHead) + d];
          std::vector<float> ms(width[o] * rows, -kInf);
          for (std::uint64_t r = 0; r < rows; ++r) {
            const std::uint64_t at = pos[o] + 1 + r - rows;
            for (std::uint64_t c = 0; c <= at; ++c)
              if (t.window == 0 || at - c < t.window) ms[(r * width[o]) + c] = 0.0F;
          }
          bind.values.emplace_back(q, qs);
          bind.values.emplace_back(k, kv[o]);
          bind.values.emplace_back(v, vv[o]);
          bind.values.emplace_back(m, ms);
          const auto a =
              b.Attention(q, b.Permute(k, {0, 2, 1, 3}), b.Permute(v, {0, 2, 1, 3}), m, s, attn);
          b.SetJoined();
          joined = joined.valid() ? b.Concat(joined, a, 3) : a;
        }
        b.SetOwner(0);
        const auto zero = b.Input(
            ir::Dense(format::Encoding::kF32, ir::ShapeOf({kHead, kHeads, rows, n})), "zero");
        b.Output(b.Add(joined, zero));
        bind.values.emplace_back(zero, std::vector<float>(kHead * kHeads * rows * n, 0.0F));
        return std::move(b).Finish();
      };
      Bindings own_bind;
      auto own_graph = current_graph(1, own_bind);
      ASSERT_TRUE(own_graph) << own_graph.error().detail;

      // The direct double evaluation: exact, and with Q and P rounded to F16.
      std::vector<double> exact(kHead * kHeads * n), f16(kHead * kHeads * n);
      std::vector<double> bare(kHead * kHeads * n);  // exact without the sinks
      std::vector<double> scores(cells), scores16(cells);
      for (std::uint64_t o = 0; o < n; ++o) {
        for (std::uint64_t h = 0; h < kHeads; ++h) {
          const std::uint64_t kvh = h / (kHeads / kKvHeads);
          double top = sv[h], top16 = sv[h], top_bare = -INFINITY;
          for (std::uint64_t c = 0; c < width[o]; ++c) {
            scores[c] = scores16[c] = -INFINITY;
            if (!std::isfinite(mask[o * cells * kMaskRows + c])) continue;
            double dot = 0.0, dot16 = 0.0;
            for (std::uint64_t d = 0; d < kHead; ++d) {
              const double key = kv[o][((c * kKvHeads + kvh) * kHead) + d];
              const float qx = qv[((o * kHeads + h) * kHead) + d];
              dot += static_cast<double>(qx) * key;
              dot16 += static_cast<double>(half(qx)) * key;
            }
            scores[c] = dot;
            scores16[c] = dot16;
            top = std::max(top, dot);
            top_bare = std::max(top_bare, dot);
            top16 = std::max(top16, dot16);
          }
          double sum = std::exp(sv[h] - top), sum16 = std::exp(sv[h] - top16), sum_bare = 0.0;
          std::array<double, kHead> acc{}, acc16{}, acc_bare{};
          for (std::uint64_t c = 0; c < width[o]; ++c) {
            if (!std::isfinite(scores[c])) continue;
            const double p = std::exp(scores[c] - top);
            const double p16 = std::exp(scores16[c] - top16);
            const double p_bare = std::exp(scores[c] - top_bare);
            sum += p;
            sum_bare += p_bare;
            sum16 += p16;
            for (std::uint64_t d = 0; d < kHead; ++d) {
              const double value = vv[o][((c * kKvHeads + kvh) * kHead) + d];
              acc[d] += p * value;
              acc16[d] += half(static_cast<float>(p16)) * value;
              acc_bare[d] += p_bare * value;
            }
          }
          for (std::uint64_t d = 0; d < kHead; ++d) {
            exact[((o * kHeads + h) * kHead) + d] = acc[d] / sum;
            f16[((o * kHeads + h) * kHead) + d] = acc16[d] / sum16;
            bare[((o * kHeads + h) * kHead) + d] = acc_bare[d] / sum_bare;
          }
        }
      }
      const auto worst = [](const std::vector<float>& got, const std::vector<double>& want) {
        double w = got.size() == want.size() ? 0.0 : INFINITY;
        for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
          const double gap = std::fabs(got[i] - want[i]);
          w = std::isnan(gap) ? INFINITY : std::max(w, gap);
        }
        return w;
      };
      const auto rms = [](const std::vector<float>& got, const std::vector<double>& want) {
        if (got.size() != want.size() || got.empty()) return static_cast<double>(INFINITY);
        double sq = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i) sq += (got[i] - want[i]) * (got[i] - want[i]);
        return std::isnan(sq) ? INFINITY : std::sqrt(sq / static_cast<double>(got.size()));
      };
      const std::vector<float> bare_f(bare.begin(), bare.end());
      const double sink_effect = worst(bare_f, exact);
      double f16_gap = 0.0;
      for (std::size_t i = 0; i < exact.size(); ++i)
        f16_gap = std::max(f16_gap, std::fabs(f16[i] - exact[i]));

      const auto owner = RunOnGpu(*owner_graph, owner_bind);
      ASSERT_TRUE(owner) << owner.error();
      const auto current = RunOnGpu(*own_graph, own_bind);
      ASSERT_TRUE(current) << current.error();
      std::string ran, ran_current;
      for (const auto& name : owner->implementations) ran += " " + name;
      for (const auto& name : current->implementations) ran_current += " " + name;
      const double owner_exact = worst(owner->values, exact);
      const double owner_f16 = worst(owner->values, f16);
      const double owner_rms = rms(owner->values, exact);
      owner_stats.push_back({owner_rms, owner_exact});
      // Sink presence: the same node with its sinks dropped on purpose (-inf,
      // so exp(sink - max) is 0) must lose what the sinks contribute.
      Bindings dropped_bind = owner_bind;
      dropped_bind.values.back().second = std::vector<float>(kHeads, -kInf);
      const auto dropped = RunOnGpu(*owner_graph, dropped_bind);
      ASSERT_TRUE(dropped) << dropped.error();
      const double dropped_exact = worst(dropped->values, exact);
      const double dropped_bare = worst(dropped->values, bare);
      const double current_exact = worst(current->values, exact);
      const double g1 = std::max(kAttentionBound, 2 * f16_gap);
      // The tensor-core kernel at 8 and at 32 query rows an owner (two column
      // tilings of the same Q/P precision): the worse of the two (amendment 3).
      std::string ran_tc;
      std::string tc_stats;
      double tc_on_worst = 0.0, tc_on_rms = 0.0, tc_off_worst = 0.0, tc_off_rms = 0.0;
      for (const std::uint64_t rows : {8ULL, 32ULL}) {
        Bindings tc_bind;
        auto tc_graph = current_graph(rows, tc_bind);
        ASSERT_TRUE(tc_graph) << tc_graph.error().detail;
        pl::Policy tc_policy;
        tc_policy.vector_rows = 4;
        const auto tc = RunOnGpu(*tc_graph, tc_bind, tc_policy);
        ASSERT_TRUE(tc) << tc.error();
        EXPECT_TRUE(tc->implementations.contains("ggml.flash_attn_ext.mma_common"));
        for (const auto& name : tc->implementations) ran_tc += " " + name;
        // Its last rows: [D, H, rows, owners] at row rows - 1.
        const auto last_rows = [&](const std::vector<float>& all) {
          std::vector<float> last(kHead * kHeads * n);
          if (all.size() != kHead * kHeads * rows * n) return std::vector<float>{};
          for (std::uint64_t o = 0; o < n; ++o)
            for (std::uint64_t i = 0; i < kHead * kHeads; ++i)
              last[(o * kHead * kHeads) + i] = all[((o * rows + rows - 1) * kHead * kHeads) + i];
          return last;
        };
        const std::vector<float> last = last_rows(tc->values);
        ASSERT_FALSE(last.empty());
        const double tc_worst = worst(last, exact), tc_rms = rms(last, exact);
        tc_on_worst = std::max(tc_on_worst, tc_worst);
        tc_on_rms = std::max(tc_on_rms, tc_rms);
        // The same tiling with the sinks dropped, against the sink-free truth.
        Bindings tc_off_bind = tc_bind;
        for (auto& [id, vals] : tc_off_bind.values)
          if (vals == sv) vals.assign(kHeads, -kInf);
        const auto tc_off = RunOnGpu(*tc_graph, tc_off_bind, tc_policy);
        ASSERT_TRUE(tc_off) << tc_off.error();
        const std::vector<float> last_off = last_rows(tc_off->values);
        ASSERT_FALSE(last_off.empty());
        tc_off_worst = std::max(tc_off_worst, worst(last_off, bare));
        tc_off_rms = std::max(tc_off_rms, rms(last_off, bare));
        tc_worst_top = std::max(tc_worst_top, tc_worst);
        tc_rms_top = std::max(tc_rms_top, tc_rms);
        tc_stats += std::format(" r{} {:.3g}/{:.3g}", rows, tc_rms, tc_worst);
      }
      const double dropped_bare_rms = rms(dropped->values, bare);
      ratios.push_back({owner_exact / tc_on_worst, owner_rms / tc_on_rms,
                        dropped_bare / tc_off_worst, dropped_bare_rms / tc_off_rms});
      tc_stats += std::format("; owner/tc on {:.4f}/{:.4f} off {:.4f}/{:.4f}", ratios.back()[0],
                              ratios.back()[1], ratios.back()[2], ratios.back()[3]);
      const std::string summary = std::format(
          "seed {}: owner rms/worst {:.3g}/{:.3g} (G1 {:.3g}) tc rms/worst{} current_exact {:.3g} "
          "owner_f16 {:.3g} f16_gap {:.3g}; sinks dropped {:.3g} (bare {:.3g}, sink effect {:.3g}, "
          "x{:.3g}); ran{}; current ran{}; tc ran{}",
          seed, owner_rms, owner_exact, g1, tc_stats, current_exact, owner_f16, f16_gap,
          dropped_exact, dropped_bare, sink_effect, dropped_exact / owner_exact, ran, ran_current,
          ran_tc);
      std::printf("owner sinks: %s: %s\n",
                  std::format("{} owners, {} cells, window {}, scale {}{}", n, cells, t.window,
                              t.scale, t.bounded ? ", bounded" : "")
                      .c_str(),
                  summary.c_str());
      summaries += summary + "\n";
      EXPECT_TRUE(owner->implementations.contains(std::string(kOwnerName))) << summary;
      EXPECT_LE(owner_exact, g1) << summary;
      EXPECT_LE(current_exact, kAttentionBound) << summary;
      // Sink presence: with the sinks dropped the kernel matches the sink-free
      // truth (G1) and is off exact by at least half the sinks' own effect, and
      // by kSinkJump times its error with them wherever the truth says the
      // sinks move the output that far (20 times that error).
      EXPECT_LE(dropped_bare, g1) << summary;
      EXPECT_GE(dropped_exact, 0.5 * sink_effect) << summary;
      if (sink_effect >= 20 * owner_exact)
        EXPECT_GE(dropped_exact, kSinkJump * owner_exact) << summary;
      if (seed != 0) continue;

      // Decomposed: each owner's attention with the layer's sinks.
      auto expanded = ir::ExpandWithMap(*owner_graph, true);
      ASSERT_TRUE(expanded) << expanded.error().detail;
      Bindings moved;
      for (const auto& [id, vals] : owner_bind.values)
        moved.values.emplace_back(expanded->map[id.v], vals);
      const auto flat = RunOnGpu(expanded->graph, moved);
      ASSERT_TRUE(flat) << flat.error();
      EXPECT_FALSE(flat->implementations.contains(std::string(kOwnerName)));
      EXPECT_LE(worst(flat->values, exact), kAttentionBound) << summary;
    }
    // G2' (amendment 4), reported: every draw's owner RMS and worst error
    // within the tensor-core path's spread (its largest over draws and
    // tilings). It failed by 0.1-7% in run f4a-op10 with G1 and sink presence
    // passing, so amendment 4's decision tree took its tiling-noise branch:
    // the sink-specific check below (amendment 5) and model quality decide.
    int g2_over = 0;
    for (const auto& [owner_rms, owner_worst] : owner_stats)
      g2_over += (owner_rms > tc_rms_top) + (owner_worst > tc_worst_top);
    std::printf(
        "owner sinks G2': %d of %zu draw statistics over the spread (rms %.3g, worst %.3g)\n",
        g2_over, 2 * owner_stats.size(), tc_rms_top, tc_worst_top);
    for (const auto& r : ratios)
      std::printf("owner sinks ratio: %.6f %.6f %.6f %.6f\n", r[0], r[1], r[2], r[3]);
  }
  // Amendment 5's sink-specific check, over every draw: the owner's ratio
  // to the worse tensor-core tiling with the sinks no more than one standard
  // deviation of the sink-free ratio above it, for worst and for RMS.
  for (const std::size_t k : {std::size_t{0}, std::size_t{1}}) {
    double on = 0.0, off = 0.0, sq = 0.0, top = -INFINITY;
    for (const auto& r : ratios) {
      on += r[k];
      off += r[k + 2];
      top = std::max(top, r[k] - r[k + 2]);
    }
    const auto count = static_cast<double>(ratios.size());
    on /= count;
    off /= count;
    for (const auto& r : ratios) sq += (r[k + 2] - off) * (r[k + 2] - off);
    const double sd = std::sqrt(sq / (count - 1));
    std::printf(
        "owner sinks amendment 5 (%s): on %.4f off %.4f sd %.4f, largest draw on-off %.4f\n",
        k == 0 ? "worst" : "rms", on, off, sd, top);
    EXPECT_TRUE(std::isfinite(on) && std::isfinite(off));
    EXPECT_LE(on - off, sd) << (k == 0 ? "worst" : "rms");
  }
}

// gpt-oss's router (G1, 2026-11-05): its F32 weights (2,880 x 128, the
// GGUF's ffn_gate_inp) times F32 rows, against a double evaluation, at
// batched-decode widths (4, 12 and 16 columns, which upstream sends to MMF's
// TF32 MMA) and at the 4,096-row prefill chunk (cuBLAS Sgemm). Each width
// must launch cuBLAS, not MMF (ops.cu SelectMulMat), on the handle's default
// math (cublas.cc), and meet the bound. The control: the same operands in a
// direct cublasSgemm on the handle switched to upstream's TF32 math (a
// test-only switch) must miss the bound at 4,096 columns. TF32 rounds both operands to 10-bit
// mantissas (Sgemm at this shape, measured in G1's g1-gpu4: worst
// 0.06-0.08, mean 0.013 absolute at every width from 8 to 4,096 columns,
// against 1e-4 in F32).
TEST(GptOssRouterGpuTest, WideF32ProductRunsInF32) {
  constexpr std::uint64_t kWidth = 2880;
  constexpr std::uint64_t kExperts = 128;
  // Written before the first run: F32 accumulation over 2,880 unit-variance
  // terms (sums near 54) is good to a few 1e-5; TF32's rounding is about
  // 2^-11 of each term.
  constexpr double kRouterBound = 1e-3;
  auto& gpu = Gpu::Instance();
  const cublasHandle_t native = gpu.cublas().native();
  const auto math = [native] {
    cublasMath_t mode = CUBLAS_DEFAULT_MATH;
    EXPECT_EQ(cublasGetMathMode(native, &mode), CUBLAS_STATUS_SUCCESS);
    return mode;
  };
  ASSERT_EQ(math(), CUBLAS_DEFAULT_MATH) << "the shared handle computes F32 products in F32";
  for (const std::uint64_t rows : {4ULL, 12ULL, 16ULL, 4096ULL}) {
    SCOPED_TRACE(std::to_string(rows) + " columns");
    std::mt19937 random(13);  // NOLINT(bugprone-random-generator-seed): reproducible
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> wv(kWidth * kExperts), xv(kWidth * rows);
    for (float& v : wv) v = normal(random);
    for (float& v : xv) v = normal(random);
    ir::Builder b;
    b.SetOwner(0);
    const auto w = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kWidth, kExperts})), "w");
    const auto x = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kWidth, rows})), "x");
    b.Output(b.MatMul(w, x));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    Bindings bind;
    bind.values.emplace_back(w, wv);
    bind.values.emplace_back(x, xv);
    const auto worst = [&](const std::vector<float>& got) {
      double out = 0.0;
      for (std::uint64_t r = 0; r < rows; ++r) {
        for (std::uint64_t e = 0; e < kExperts; ++e) {
          double want = 0.0;
          for (std::uint64_t k = 0; k < kWidth; ++k)
            want += static_cast<double>(wv[(e * kWidth) + k]) * xv[(r * kWidth) + k];
          const double gap = std::fabs(got[(r * kExperts) + e] - want);
          out = std::isnan(gap) ? INFINITY : std::max(out, gap);
        }
      }
      return out;
    };
    const auto ran = RunOnGpu(*graph, bind);
    ASSERT_TRUE(ran) << ran.error();
    std::string names;
    for (const auto& name : ran->launched) names += " " + name;
    const bool ran_f32_kernel =
        ran->launched.contains(std::string(kg::kMulMatCublas)) ||
        (rows <= 8 && ran->launched.contains(std::string(kg::kMulMatBf16Vec)));
    EXPECT_TRUE(ran_f32_kernel) << "launched" << names;
    EXPECT_FALSE(ran->launched.contains(std::string(kg::kMulMatTensorCore))) << "launched" << names;
    ASSERT_EQ(ran->values.size(), kExperts * rows);
    EXPECT_LE(worst(ran->values), kRouterBound) << "launched" << names;
    if (rows != 4096) continue;

    // The control: a direct Sgemm (the launcher's call: weights transposed)
    // on the handle switched to TF32 math, on the handle's stream.
    float* dw = nullptr;
    float* dx = nullptr;
    float* dy = nullptr;
    ASSERT_EQ(cudaMalloc(&dw, wv.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dx, xv.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dy, kExperts * rows * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(dw, wv.data(), wv.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(dx, xv.data(), xv.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);  // legacy-stream copies (CatFlake)
    const float alpha = 1.0F;
    const float beta = 0.0F;
    ASSERT_EQ(cublasSetMathMode(native, CUBLAS_TF32_TENSOR_OP_MATH), CUBLAS_STATUS_SUCCESS);
    const cublasStatus_t control = cublasSgemm(
        native, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(kExperts), static_cast<int>(rows),
        static_cast<int>(kWidth), &alpha, dw, static_cast<int>(kWidth), dx,
        static_cast<int>(kWidth), &beta, dy, static_cast<int>(kExperts));
    ASSERT_EQ(cublasSetMathMode(native, CUBLAS_DEFAULT_MATH), CUBLAS_STATUS_SUCCESS);
    ASSERT_EQ(control, CUBLAS_STATUS_SUCCESS);
    const auto stream = static_cast<cudaStream_t>(gpu.cublas().native_stream().handle);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    std::vector<float> tf32(kExperts * rows);
    ASSERT_EQ(cudaMemcpy(tf32.data(), dy, tf32.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    (void)cudaFree(dw);
    (void)cudaFree(dx);
    (void)cudaFree(dy);
    const double tf32_worst = worst(tf32);
    ::testing::Test::RecordProperty("tf32_worst_4096", std::to_string(tf32_worst));
    EXPECT_GT(tf32_worst, kRouterBound) << "the bound does not tell TF32 from F32";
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
    ASSERT_TRUE(std::isfinite(ran->values[i]) && std::isfinite(want[i])) << "non-finite at i=" << i;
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
    ASSERT_TRUE(std::isfinite(ran->values[i]) && std::isfinite((*want)[i]))
        << "non-finite at i=" << i;
    worst = std::max(worst, std::fabs(static_cast<double>(ran->values[i]) - (*want)[i]) /
                                std::max(1.0, std::fabs(static_cast<double>((*want)[i]))));
  }
  EXPECT_LE(worst, kAddIdBound);
}

}  // namespace
}  // namespace llmp
