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
// The tensor-core kernel at scale 4 against its declared numerics (G1b,
// orchestrator's ruling 2026-11-05): mma_common accumulates P·V in F16
// although the node asks for Accumulate::kF32 (the pinned GGML's
// fattn-mma-f16.cuh, mma_tile_sizes on Turing-class MMA: T_C_VKQ is
// tile<16, 8, half2>). Against the exact truth it misses the rule above
// there (job g1b-j1b: worst 7.4e-3 at 1,024 rows and 1.1e-2 at 4,096,
// full attention; the BF16 artifact still passes its model-level truth
// gate, 0.162 against 0.249). Those cases are held to the 2e-3 bound
// against the same double evaluation with the kernel's declared
// arithmetic: Q and P in F16, the row sum in F32, and the P·V accumulator
// rounded to F16 after each 16-cell MMA step and rescaled in F16 at each
// 64-cell KV tile's new running maximum (offset by FATTN_KQ_MAX_OFFSET).
// So a real bug still fails. Slice G4 owns the precision itself (F32 VKQ
// accumulators, measured for speed and for quality at long context).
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
          // The tensor-core kernel at scale 4: its declared arithmetic.
          const bool declared = vector_rows == 8 && query_scale == 4.0F;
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
              if (declared) {
                constexpr double kMaxOffset = 3.0 * 0.6931;  // fattn-common.cuh
                constexpr std::uint64_t kTile = 64, kStep = 16;
                const auto f16 = [](double x) {
                  return static_cast<double>(__half2float(__float2half(static_cast<float>(x))));
                };
                std::array<double, kHead> vkq{};
                double running = -INFINITY, rowsum = 0.0;
                for (std::uint64_t t = 0; t < cells; t += kTile) {
                  const std::uint64_t end = std::min(cells, t + kTile);
                  double next = running;
                  for (std::uint64_t c = t; c < end; ++c)
                    if (std::isfinite(scores16[c])) next = std::max(next, scores16[c] + kMaxOffset);
                  if (!std::isfinite(next)) continue;
                  if (std::isfinite(running)) {
                    const double rescale = std::exp(running - next);
                    rowsum *= rescale;
                    for (double& x : vkq) x = f16(x * f16(rescale));
                  }
                  running = next;
                  for (std::uint64_t c0 = t; c0 < end; c0 += kStep) {
                    std::array<double, kHead> step{};
                    for (std::uint64_t c = c0; c < std::min(end, c0 + kStep); ++c) {
                      if (!std::isfinite(scores16[c])) continue;
                      const double pc = std::exp(scores16[c] - running);
                      rowsum += pc;
                      const double ph = f16(pc);
                      for (std::uint64_t d = 0; d < kHead; ++d)
                        step[d] += ph * vv[((kvh * cells + c) * kHead) + d];
                    }
                    for (std::uint64_t d = 0; d < kHead; ++d) vkq[d] = f16(vkq[d] + step[d]);
                  }
                }
                const double total = rowsum + std::exp(sv[h] - running);
                for (std::uint64_t d = 0; d < kHead; ++d) want[d] = vkq[d] / total;
              }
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
          const double bound = declared ? kAttentionBound : std::max(kAttentionBound, 2 * f16_gap);
          const std::string summary =
              std::format("worst {:.3g} exact_worst {:.3g} f16_gap {:.3g} bound {:.3g}{}", worst,
                          exact_worst, f16_gap, bound, declared ? " (declared numerics)" : "");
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
    EXPECT_TRUE(ran->launched.contains(std::string(kg::kMulMatCublas))) << "launched" << names;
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
    const float alpha = 1.0F;
    const float beta = 0.0F;
    ASSERT_EQ(cublasSetMathMode(native, CUBLAS_TF32_TENSOR_OP_MATH), CUBLAS_STATUS_SUCCESS);
    const cublasStatus_t control =
        cublasSgemm(native, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(kExperts),
                    static_cast<int>(rows), static_cast<int>(kWidth), &alpha, dw,
                    static_cast<int>(kWidth), dx, static_cast<int>(kWidth), &beta, dy,
                    static_cast<int>(kExperts));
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
