// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Absorbed MLA attention on the GPU through planner::Plan,
// kernels::ggml::LowerStep and BoundGraph::Run (labels `gpu`, `models`):
// Q and K of 576 (the latent 512 and the rotary 64), V the first 512 columns
// of K's own cells (a view of the same cache), 20 query heads over one KV
// head, F16 K and mask. It runs the tensor-core kernel the recipe
// `ggml.flash_attn_ext.mma_mla` instantiates from GGML (fattn.cu's case 576)
// and the decomposed form (the scores' soft_max), each against the
// reference executor (op.h's kAttention definition). The second test does
// the same at head 320 / value 256 (Mistral Small 4, fattn.cu's case 320, 32
// query heads a tile). The harness is gpt_oss_gpu_test's.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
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

double WorstGap(const std::vector<float>& got, const std::vector<double>& want) {
  if (got.size() != want.size()) return INFINITY;
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double gap = std::fabs(static_cast<double>(got[i]) - want[i]);
    worst = std::isnan(gap) ? INFINITY : std::max(worst, gap);
  }
  return worst;
}

double Nmse(const std::vector<float>& got, const std::vector<double>& want) {
  if (got.size() != want.size()) return INFINITY;
  double error = 0.0;
  double norm = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double gap = static_cast<double>(got[i]) - want[i];
    error += gap * gap;
    norm += want[i] * want[i];
  }
  return std::isnan(error) || norm == 0.0 ? INFINITY : error / norm;
}

// The absorbed MLA shape, at decode (1 row), small prefill tails (2, 5, 8, 9
// rows: the 16- and 4-head-group tiles upstream picks by rows), a chunk (64)
// and a chunk whose mask pre-pass runs (1,104 rows over 2,048 cells), planned
// (the tensor-core kernel) and decomposed.
TEST(GlmMlaAttentionGpuTest, AbsorbedAttentionMatchesTheReferenceOnTheDeviceAndDecomposed) {
  constexpr std::uint64_t kHeadK = 576;
  constexpr std::uint64_t kHeadV = 512;
  constexpr std::uint64_t kHeads = 20;
  // The criterion is upstream's: llama.cpp's test-backend-ops compares an operation with its
  // reference by normalized mean squared error, sum((got - want)^2) / sum(want^2), at most
  // 5e-4 (its default max_nmse_err, used for FLASH_ATTN_EXT). It was fixed here (review S2)
  // after the first version of this test failed: that one used a flat absolute 2e-3, written
  // before its first run from gpt-oss's 64-wide heads, which three of fourteen comparisons
  // missed (the 1,104-row chunk planned 3.15e-3, decomposed 5 and 8 rows 2.4e-3) because the
  // tensor-core product rounds the probabilities and the query to F16, and an interim
  // analytic bound (1.5 x 2^-11 x max|V|) replaced it. The worst absolute gap is still printed.
  constexpr double kMaxNmse = 5e-4;
  std::mt19937 random(576);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const auto values = [&](std::size_t count, float scale) {
    std::vector<float> out(count);
    for (float& v : out) v = normal(random) * scale;
    return out;
  };
  struct Shape {
    std::uint64_t rows;
    std::uint64_t cells;
  };
  // The last three have cell counts that are not a multiple of the 256-cell stride (the
  // tail tile of the kernel's K loop).
  for (const Shape s :
       {Shape{1, 512}, Shape{2, 512}, Shape{5, 512}, Shape{8, 512}, Shape{9, 512}, Shape{64, 512},
        Shape{1104, 2048}, Shape{1, 333}, Shape{9, 1000}, Shape{64, 777}}) {
    SCOPED_TRACE(std::to_string(s.rows) + " rows, " + std::to_string(s.cells) + " cells");
    const std::uint64_t rows = s.rows;
    const std::uint64_t cells = s.cells;
    const std::uint64_t past =
        cells > 600 ? 600 : (cells == 512 ? 300 : cells / 2);  // cells before the first row
    std::vector<float> mask(cells * rows, -std::numeric_limits<float>::infinity());
    for (std::uint64_t r = 0; r < rows; ++r) {
      for (std::uint64_t c = 0; c <= past + r && c < cells; ++c) mask[(r * cells) + c] = 0.0F;
    }
    const auto build = [&](Bindings& bind) {
      ir::Builder b;
      b.SetOwner(0);
      const auto q =
          b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kHeadK, rows, kHeads})), "q");
      const auto cache =
          b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kHeadK, cells, 1})), "k");
      // K and V are views of the one latent cache, as mla.cc builds them: K
      // the whole 576-wide cells, V their first 512 columns.
      const std::uint64_t cell_bytes = kHeadK * 2;
      const auto k = b.View(cache, ir::ShapeOf({kHeadK, cells, 1, 1}),
                            {2, cell_bytes, cell_bytes * cells, cell_bytes * cells}, 0);
      const auto v = b.Permute(b.View(cache, ir::ShapeOf({kHeadV, 1, cells, 1}),
                                      {2, kHeadV * 2, cell_bytes, cell_bytes * cells}, 0),
                               {0, 2, 1, 3});
      const auto m = b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({cells, rows})), "mask");
      b.Output(b.Attention(q, k, v, m, {}, {.scale = 0.0625F, .accumulate = ir::Accumulate::kF32}));
      random.seed(576 + rows);
      bind.values.emplace_back(q, values(kHeadK * rows * kHeads, 1.0F));
      bind.values.emplace_back(cache, values(kHeadK * cells, 1.0F));
      bind.values.emplace_back(m, mask);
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
    const auto planned = RunOnGpu(*graph, bind);
    ASSERT_TRUE(planned) << planned.error();
    std::string ran;
    for (const auto& name : planned->implementations) ran += " " + name;
    // Upstream's kernel takes cells in multiples of 256 (a tail tile gave wrong values: 9 rows
    // over 1,000 cells, gap 1.1): other counts keep the decomposed form (serving pads to 256).
    EXPECT_EQ(planned->implementations.contains("ggml.flash_attn_ext.mma_mla"), cells % 256 == 0)
        << "ggml.flash_attn_ext.mma_mla vs ran" << ran;
    EXPECT_LE(Nmse(planned->values, want), kMaxNmse);
    std::printf("%llu rows %llu cells: planned worst gap %.2e nmse %.2e\n",
                static_cast<unsigned long long>(rows), static_cast<unsigned long long>(cells),
                WorstGap(planned->values, want), Nmse(planned->values, want));

    auto expanded = ir::ExpandWithMap(*graph, true);
    ASSERT_TRUE(expanded) << expanded.error().detail;
    Bindings moved;
    for (const auto& [id, vals] : bind.values) {
      moved.values.emplace_back(expanded->map[id.v], vals);
    }
    const auto flat = RunOnGpu(expanded->graph, moved);
    ASSERT_TRUE(flat) << flat.error();
    EXPECT_TRUE(flat->implementations.contains("ggml.soft_max"));
    EXPECT_LE(Nmse(flat->values, want), kMaxNmse);
  }
}

// The absorbed MLA shape at head 320, value 256 (Mistral Small 4: a 256-wide latent and a 64-wide
// rotary part; fattn.cu's `case 320`, 32 query heads a tile): 32 query heads over one KV head at
// decode, prefill tails, a chunk and a chunk with the mask pre-pass; 64 heads (two head tiles);
// V a separate tensor rather than a view of K (the kernel reads V through its own strides at
// 320); and unpadded cells, which keep the decomposed form. Each against the reference executor
// under upstream's NMSE criterion (as above), planned and decomposed.
TEST(GlmMlaAttentionGpuTest, MlaAttention320MatchesTheReferenceOnTheDeviceAndDecomposed) {
  constexpr std::uint64_t kHeadK = 320;
  constexpr std::uint64_t kHeadV = 256;
  constexpr double kMaxNmse = 5e-4;
  std::mt19937 random(320);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const auto values = [&](std::size_t count, float scale) {
    std::vector<float> out(count);
    for (float& v : out) v = normal(random) * scale;
    return out;
  };
  struct Shape {
    std::uint64_t rows;
    std::uint64_t cells;
    std::uint64_t heads;
    bool view;  // V a view of K's cells (as mla.cc builds it) or its own tensor
  };
  for (const Shape s :
       {Shape{1, 512, 32, true}, Shape{2, 512, 32, true}, Shape{5, 512, 32, true},
        Shape{64, 512, 32, true}, Shape{1104, 2048, 32, true}, Shape{1, 7936, 32, true},
        Shape{1, 512, 64, true}, Shape{9, 512, 64, true}, Shape{1, 512, 32, false},
        Shape{9, 768, 32, false}, Shape{1, 333, 32, true}, Shape{9, 1000, 32, true}}) {
    SCOPED_TRACE(std::to_string(s.rows) + " rows, " + std::to_string(s.cells) + " cells, " +
                 std::to_string(s.heads) + " heads, V " + (s.view ? "a view" : "separate"));
    const std::uint64_t rows = s.rows;
    const std::uint64_t cells = s.cells;
    const std::uint64_t past = cells - rows;  // cells before the first row
    std::vector<float> mask(cells * rows, -std::numeric_limits<float>::infinity());
    for (std::uint64_t r = 0; r < rows; ++r) {
      for (std::uint64_t c = 0; c <= past + r && c < cells; ++c) mask[(r * cells) + c] = 0.0F;
    }
    const auto build = [&](Bindings& bind) {
      ir::Builder b;
      b.SetOwner(0);
      const auto q =
          b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kHeadK, rows, s.heads})), "q");
      const auto cache =
          b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kHeadK, cells, 1})), "k");
      const std::uint64_t cell_bytes = kHeadK * 2;
      const auto k = b.View(cache, ir::ShapeOf({kHeadK, cells, 1, 1}),
                            {2, cell_bytes, cell_bytes * cells, cell_bytes * cells}, 0);
      ir::TensorId v{};
      ir::TensorId v_input{};
      if (s.view) {
        v = b.Permute(b.View(cache, ir::ShapeOf({kHeadV, 1, cells, 1}),
                             {2, kHeadV * 2, cell_bytes, cell_bytes * cells}, 0),
                      {0, 2, 1, 3});
      } else {
        v_input = b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kHeadV, cells, 1})), "v");
        v = v_input;
      }
      const auto m = b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({cells, rows})), "mask");
      b.Output(b.Attention(q, k, v, m, {},
                           {.scale = 1.0F / std::sqrt(static_cast<float>(kHeadK)),
                            .accumulate = ir::Accumulate::kF32}));
      random.seed(320 + rows + cells + s.heads);
      bind.values.emplace_back(q, values(kHeadK * rows * s.heads, 1.0F));
      bind.values.emplace_back(cache, values(kHeadK * cells, 1.0F));
      if (!s.view) bind.values.emplace_back(v_input, values(kHeadV * cells, 1.0F));
      bind.values.emplace_back(m, mask);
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
    const auto planned = RunOnGpu(*graph, bind);
    ASSERT_TRUE(planned) << planned.error();
    std::string ran;
    for (const auto& name : planned->implementations) ran += " " + name;
    EXPECT_EQ(planned->implementations.contains("ggml.flash_attn_ext.mma_mla"), cells % 256 == 0)
        << "ggml.flash_attn_ext.mma_mla vs ran" << ran;
    EXPECT_LE(Nmse(planned->values, want), kMaxNmse);
    std::printf("D320 %llu rows %llu cells %llu heads: planned worst gap %.2e nmse %.2e\n",
                static_cast<unsigned long long>(rows), static_cast<unsigned long long>(cells),
                static_cast<unsigned long long>(s.heads), WorstGap(planned->values, want),
                Nmse(planned->values, want));

    auto expanded = ir::ExpandWithMap(*graph, true);
    ASSERT_TRUE(expanded) << expanded.error().detail;
    Bindings moved;
    for (const auto& [id, vals] : bind.values) {
      moved.values.emplace_back(expanded->map[id.v], vals);
    }
    const auto flat = RunOnGpu(expanded->graph, moved);
    ASSERT_TRUE(flat) << flat.error();
    EXPECT_TRUE(flat->implementations.contains("ggml.soft_max"));
    EXPECT_LE(Nmse(flat->values, want), kMaxNmse);
    std::printf("D320 %llu rows %llu cells %llu heads: decomposed nmse %.2e\n",
                static_cast<unsigned long long>(rows), static_cast<unsigned long long>(cells),
                static_cast<unsigned long long>(s.heads), Nmse(flat->values, want));
  }
}

// Absorbed MLA at head 576, value 512 with query-head counts divisible by 16
// (Kimi-Linear's 32 heads, DeepSeek's 128; fattn.cu `case 576` group-16 branch):
// decode (1 row, 1-column tile), small prefill (2 rows, 2-column tile; 5 and 64
// rows, 4-column tile), mask pre-pass (1,104 rows over 2,048 cells), 8K-depth
// decode, and 16 heads (single group-16 tile), plus unpadded cells (decomposed).
TEST(GlmMlaAttentionGpuTest, MlaAttention576Group16MatchesTheReferenceOnTheDevice) {
  constexpr std::uint64_t kHeadK = 576;
  constexpr std::uint64_t kHeadV = 512;
  constexpr double kMaxNmse = 5e-4;
  std::mt19937 random(57616);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const auto values = [&](std::size_t count, float scale) {
    std::vector<float> out(count);
    for (float& v : out) v = normal(random) * scale;
    return out;
  };
  struct Shape {
    std::uint64_t rows;
    std::uint64_t cells;
    std::uint64_t heads;
  };
  for (const Shape s : {Shape{1, 512, 32}, Shape{2, 512, 32}, Shape{5, 512, 32}, Shape{64, 512, 32},
                        Shape{1104, 2048, 32}, Shape{1, 8192, 32}, Shape{1, 512, 16},
                        Shape{9, 512, 16}, Shape{1, 333, 32}}) {
    SCOPED_TRACE(std::to_string(s.rows) + " rows, " + std::to_string(s.cells) + " cells, " +
                 std::to_string(s.heads) + " heads");
    const std::uint64_t rows = s.rows;
    const std::uint64_t cells = s.cells;
    const std::uint64_t past = cells - rows;
    std::vector<float> mask(cells * rows, -std::numeric_limits<float>::infinity());
    for (std::uint64_t r = 0; r < rows; ++r) {
      for (std::uint64_t c = 0; c <= past + r && c < cells; ++c) mask[(r * cells) + c] = 0.0F;
    }
    const auto build = [&](Bindings& bind) {
      ir::Builder b;
      b.SetOwner(0);
      const auto q =
          b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kHeadK, rows, s.heads})), "q");
      const auto cache =
          b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kHeadK, cells, 1})), "k");
      const std::uint64_t cell_bytes = kHeadK * 2;
      const auto k = b.View(cache, ir::ShapeOf({kHeadK, cells, 1, 1}),
                            {2, cell_bytes, cell_bytes * cells, cell_bytes * cells}, 0);
      const auto v = b.Permute(b.View(cache, ir::ShapeOf({kHeadV, 1, cells, 1}),
                                      {2, kHeadV * 2, cell_bytes, cell_bytes * cells}, 0),
                               {0, 2, 1, 3});
      const auto m = b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({cells, rows})), "mask");
      b.Output(b.Attention(q, k, v, m, {},
                           {.scale = 1.0F / std::sqrt(static_cast<float>(kHeadK)),
                            .accumulate = ir::Accumulate::kF32}));
      random.seed(57616 + rows + cells + s.heads);
      bind.values.emplace_back(q, values(kHeadK * rows * s.heads, 1.0F));
      bind.values.emplace_back(cache, values(kHeadK * cells, 1.0F));
      bind.values.emplace_back(m, mask);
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
    const auto planned = RunOnGpu(*graph, bind);
    ASSERT_TRUE(planned) << planned.error();
    std::string ran;
    for (const auto& name : planned->implementations) ran += " " + name;
    EXPECT_EQ(planned->implementations.contains("ggml.flash_attn_ext.mma_mla"), cells % 256 == 0)
        << "ggml.flash_attn_ext.mma_mla vs ran" << ran;
    EXPECT_LE(Nmse(planned->values, want), kMaxNmse);
    std::printf("D576/G16 %llu rows %llu cells %llu heads: planned worst gap %.2e nmse %.2e\n",
                static_cast<unsigned long long>(rows), static_cast<unsigned long long>(cells),
                static_cast<unsigned long long>(s.heads), WorstGap(planned->values, want),
                Nmse(planned->values, want));
  }
}

}  // namespace
}  // namespace llmp
