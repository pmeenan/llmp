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
#include <cstring>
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
#include "components/step.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "ggml.h"
#include "ir/builder.h"
#include "ir/decompose.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/common/step_program.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/executor.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/kv_fp8.h"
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

constexpr std::uint64_t kPoolBytes = 640ULL << 20;
constexpr std::uint64_t kCublasBytes = 32ULL << 20;

struct Bindings {
  std::vector<std::pair<ir::TensorId, std::vector<float>>> values;
  std::vector<std::pair<ir::TensorId, std::vector<std::int64_t>>> ints;
  std::vector<std::pair<ir::TensorId, std::vector<std::uint8_t>>> raw_state;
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
  std::uint32_t arch() const { return arch_; }
  const std::string& device_class() const { return device_class_; }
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
    cudaDeviceProp prop{};
    EXPECT_EQ(cudaGetDeviceProperties(&prop, 0), cudaSuccess);
    arch_ = static_cast<std::uint32_t>((prop.major * 10) + prop.minor);
    device_class_ = "sm_" + std::to_string(arch_);
  }
  std::unique_ptr<providers::DeviceExecution> execution_;
  providers::StreamId stream_{};
  void* pool_ = nullptr;
  void* cublas_memory_ = nullptr;
  std::unique_ptr<kg::CublasHandle> cublas_;
  std::unique_ptr<kg::LaunchContext> launch_;
  std::unique_ptr<ex::Registry> registry_;
  std::uint32_t arch_ = 0;
  std::string device_class_;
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
std::expected<Ran, std::string> RunOnGpu(
    const ir::Graph& graph, const Bindings& bind, pl::Policy policy = {},
    const pl::StepShape* shape = nullptr,
    std::span<const components::StepInput> step_inputs = {}) {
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
  std::vector<ir::TensorId> staged;
  if (!step_inputs.empty()) {
    for (const components::StepInput& si : step_inputs) {
      if (si.kind != components::InputKind::kCellPositions) staged.push_back(si.tensor);
    }
  } else {
    staged.assign(graph.inputs().begin(), graph.inputs().end());
  }
  auto plan =
      pl::Plan(graph.Clone(), gpu.registry(),
               {.device_class = gpu.device_class(), .arch = gpu.arch()}, policy,
               {.staged = staged,
                .written = kg::WrittenBytes,
                .within = kg::WithinRoot,
                .shape = shape,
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
  std::vector<std::pair<ir::StateRef, std::uint64_t>> state_addrs;
  for (std::uint32_t i = 0; i < graph.tensor_count(); ++i) {
    const ir::TensorId st{i};
    const auto* sref = std::get_if<ir::StateRef>(&graph.tensor(st).binding);
    if (sref == nullptr) continue;
    const std::vector<std::uint8_t>* raw_override = nullptr;
    for (const auto& [rid, rbytes] : bind.raw_state) {
      if (rid == st) {
        raw_override = &rbytes;
        break;
      }
    }
    if (raw_override != nullptr) {
      const std::uint64_t addr = mem.Allocate(std::max<std::size_t>(raw_override->size(), 256));
      if (!raw_override->empty()) {
        EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(addr), raw_override->data(),
                             raw_override->size(), cudaMemcpyHostToDevice),
                  cudaSuccess);
      }
      state_addrs.emplace_back(*sref, addr);
      continue;
    }
    const auto staged_bytes = exec->Bytes(st);
    const std::uint64_t addr = mem.Allocate(std::max<std::size_t>(staged_bytes.size(), 256));
    if (!staged_bytes.empty()) {
      EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(addr), staged_bytes.data(), staged_bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
    }
    state_addrs.emplace_back(*sref, addr);
  }
  addresses.state = [&](const ir::StateRef& ref) -> std::uint64_t {
    for (const auto& [r, a] : state_addrs) {
      if (r == ref) return a;
    }
    return 0;
  };
  addresses.activations = 0;
  addresses.activation_bytes = 0;
  addresses.activation_alignment = 256;
  const auto choices = kg::DeviceChoicesOf(gpu.launch());
  auto cloned_step = graph.Clone();
  if (!cloned_step) return std::unexpected("clone: " + cloned_step.error().detail);
  components::StepGraph step_graph{std::move(*cloned_step), {}, {}, {}, {}, {}, {}, {}, {}, {}, {},
                                   {}};
  if (!step_inputs.empty()) {
    step_graph.inputs.assign(step_inputs.begin(), step_inputs.end());
  } else {
    for (const ir::TensorId in_id : graph.inputs()) {
      components::StepInput si{};
      si.tensor = in_id;
      step_graph.inputs.push_back(si);
    }
  }
  for (std::uint32_t i = 0; i < graph.tensor_count(); ++i) {
    const ir::TensorId st{i};
    const auto* sref = std::get_if<ir::StateRef>(&graph.tensor(st).binding);
    if (sref == nullptr) continue;
    components::StepState ss{};
    ss.tensor = st;
    ss.ref = *sref;
    step_graph.state.push_back(ss);
  }
  const planner::StepShape step_shape = shape != nullptr ? *shape : planner::StepShape{};
  const auto do_lower = [&]() {
    if (!state_addrs.empty()) {
      return kg::LowerStep({*plan, step_graph, step_shape, addresses, 16}, gpu.registry(), choices);
    }
    return kg::LowerStep({*plan, io, addresses}, gpu.registry(), choices);
  };
  auto measured = do_lower();
  if (!measured) return std::unexpected("measure: " + measured.error().detail);
  const std::uint64_t bytes =
      std::max<std::uint64_t>(std::max(plan->placement.extent, measured->extent), 256);
  addresses.activations = mem.Allocate(bytes);
  addresses.activation_bytes = bytes;
  auto lowered = do_lower();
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

TEST(GlmMlaAttentionGpuTest, MlaSplitKvDecodeCoversPartialMasksAndR1To4) {
  constexpr double kMaxNmse = 5e-4;
  std::mt19937 random(5764);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const auto values = [&](std::size_t count, float scale) {
    std::vector<float> out(count);
    for (float& v : out) v = normal(random) * scale;
    return out;
  };
  struct Case {
    std::uint64_t dk;
    std::uint64_t dv;
    std::uint64_t heads;
    std::uint64_t rows;
    std::uint64_t cells;
    std::uint64_t valid_cells;
  };
  for (const Case c : {Case{576, 512, 20, 1, 256, 73}, Case{576, 512, 20, 4, 256, 128},
                       Case{576, 512, 20, 1, 8192, 4100}, Case{576, 512, 128, 1, 512, 300},
                       Case{320, 256, 32, 1, 256, 95}, Case{320, 256, 32, 3, 512, 400}}) {
    SCOPED_TRACE("dk=" + std::to_string(c.dk) + " h=" + std::to_string(c.heads) +
                 " r=" + std::to_string(c.rows) + " cells=" + std::to_string(c.cells));
    std::vector<float> mask(c.cells * c.rows, -std::numeric_limits<float>::infinity());
    for (std::uint64_t r = 0; r < c.rows; ++r) {
      const std::uint64_t lim = std::min(c.cells, c.valid_cells + r);
      for (std::uint64_t k = 0; k < lim; ++k) mask[(r * c.cells) + k] = 0.0F;
    }
    Bindings bind;
    ir::Builder b;
    b.SetOwner(0);
    const auto q =
        b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({c.dk, c.rows, c.heads})), "q");
    const auto cache =
        b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({c.dk, c.cells, 1})), "k");
    const std::uint64_t cell_bytes = c.dk * 2;
    const auto k = b.View(cache, ir::ShapeOf({c.dk, c.cells, 1, 1}),
                          {2, cell_bytes, cell_bytes * c.cells, cell_bytes * c.cells}, 0);
    const auto v = b.Permute(b.View(cache, ir::ShapeOf({c.dv, 1, c.cells, 1}),
                                    {2, c.dv * 2, cell_bytes, cell_bytes * c.cells}, 0),
                             {0, 2, 1, 3});
    const auto m = b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({c.cells, c.rows})), "m");
    b.Output(b.Attention(q, k, v, m, {},
                         {.scale = 1.0F / std::sqrt(static_cast<float>(c.dk)),
                          .accumulate = ir::Accumulate::kF32}));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    random.seed(57640 + c.dk + c.heads + c.rows + c.cells);
    bind.values.emplace_back(q, values(c.dk * c.rows * c.heads, 1.0F));
    bind.values.emplace_back(cache, values(c.dk * c.cells, 1.0F));
    bind.values.emplace_back(m, mask);

    auto exec = kn::reference::Executor::Create(*graph);
    ASSERT_TRUE(exec);
    for (const auto& [id, vals] : bind.values) ASSERT_TRUE(exec->BindValues(id, vals));
    ASSERT_TRUE(exec->Run());
    const auto want_f = exec->Values(graph->outputs()[0]);
    ASSERT_TRUE(want_f);
    const std::vector<double> want(want_f->begin(), want_f->end());

    const auto planned = RunOnGpu(*graph, bind);
    ASSERT_TRUE(planned) << planned.error();
    EXPECT_TRUE(planned->implementations.contains("ggml.flash_attn_ext.mma_mla"));
    EXPECT_LE(Nmse(planned->values, want), kMaxNmse);
    std::printf("SplitKV D%llu/%llu H%llu R%llu C%llu(v%llu): worst %.2e nmse %.2e\n",
                static_cast<unsigned long long>(c.dk), static_cast<unsigned long long>(c.dv),
                static_cast<unsigned long long>(c.heads), static_cast<unsigned long long>(c.rows),
                static_cast<unsigned long long>(c.cells),
                static_cast<unsigned long long>(c.valid_cells), WorstGap(planned->values, want),
                Nmse(planned->values, want));
  }
}

TEST(GlmMlaAttentionGpuTest, MlaKvPrepMatchesDecomposedReferenceOnGpu) {
  std::mt19937 random(9001);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const auto values = [&](std::size_t count) {
    std::vector<float> out(count);
    for (float& v : out) v = normal(random);
    return out;
  };
  struct Case {
    std::uint32_t kv_lora;
    std::uint32_t rope_dim;
    std::uint32_t kv_a_width;
    std::uint32_t owners;
    std::uint32_t rows_per_owner;
    ir::RopeMode mode;
    bool nope;
    bool yarn;
    std::int32_t base_pos;
  };
  for (const Case c : {
           Case{512, 64, 576, 1, 1, ir::RopeMode::kNormal, false, true, 8192},
           Case{512, 64, 576, 4, 1, ir::RopeMode::kNormal, false, true, 1234},
           Case{512, 64, 640, 2, 4, ir::RopeMode::kNormal, false, false, 64},
           Case{256, 64, 320, 2, 2, ir::RopeMode::kNeox, false, true, 4096},
           Case{512, 64, 576, 1, 2, ir::RopeMode::kNormal, true, false, 10},
           Case{512, 0, 512, 1, 2, ir::RopeMode::kNormal, false, false, 10},
       }) {
    const std::uint64_t kd = std::uint64_t{c.kv_lora} + c.rope_dim;
    const std::uint64_t total_rows = std::uint64_t{c.owners} * c.rows_per_owner;
    const std::uint64_t cache_cells = 16;
    SCOPED_TRACE("lora=" + std::to_string(c.kv_lora) + " rope=" + std::to_string(c.rope_dim) +
                 " owners=" + std::to_string(c.owners));

    ir::Builder b;
    const auto kva =
        b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({c.kv_a_width, total_rows})), "kva");
    const auto norm = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({c.kv_lora})), "norm");
    const auto pos = b.Input(ir::Dense(format::Encoding::kI32, ir::ShapeOf({total_rows})), "pos");

    std::vector<ir::TensorId> caches;
    std::vector<ir::TensorId> stores;
    std::vector<ir::TensorId> srcs{kva, norm, pos};
    for (std::uint32_t o = 0; o < c.owners; ++o) {
      const auto cache = b.State(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kd, cache_cells})),
                                 {.segment = static_cast<std::uint8_t>(o)},
                                 "cache_" + std::to_string(o));
      const auto st = b.Input(ir::Dense(format::Encoding::kI64, ir::ShapeOf({c.rows_per_owner})),
                              "store_" + std::to_string(o));
      caches.push_back(cache);
      stores.push_back(st);
      srcs.push_back(cache);
      srcs.push_back(st);
    }
    const ir::MlaKvPrepParams params{
        .kv_lora_rank = c.kv_lora,
        .qk_rope_dim = c.rope_dim,
        .original_context = c.yarn ? 4096U : 0U,
        .eps = 1e-6F,
        .rope_base = 1000000.0F,
        .rope_scale = c.yarn ? 0.025F : 1.0F,
        .ext_factor = c.yarn ? 1.0F : 0.0F,
        .attn_factor = 1.0F,
        .beta_fast = 32.0F,
        .beta_slow = 1.0F,
        .rope_mode = c.mode,
        .nope = c.nope,
    };
    b.Fused(ir::FusedKind::kMlaKvPrep, srcs, params);
    // Read back all owners' caches as F32 concatenated along axis 1 so we verify every owner.
    ir::TensorId joined = b.Convert(caches[0], format::Encoding::kF32);
    for (std::uint32_t o = 1; o < c.owners; ++o) {
      joined = b.Concat(joined, b.Convert(caches[o], format::Encoding::kF32), 1);
    }
    b.Output(joined);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;

    Bindings bind;
    bind.values.emplace_back(kva, values(c.kv_a_width * total_rows));
    bind.values.emplace_back(norm, values(c.kv_lora));
    std::vector<std::int64_t> pos_vals(total_rows);
    for (std::uint64_t r = 0; r < total_rows; ++r) pos_vals[r] = c.base_pos + static_cast<int>(r);
    bind.ints.emplace_back(pos, pos_vals);
    for (std::uint32_t o = 0; o < c.owners; ++o) {
      bind.values.emplace_back(caches[o], std::vector<float>(kd * cache_cells, 0.0F));
      std::vector<std::int64_t> ids(c.rows_per_owner);
      for (std::uint32_t r = 0; r < c.rows_per_owner; ++r) {
        ids[r] = static_cast<std::int64_t>((o * 3U) + (r * 2U) + 1U);
      }
      bind.ints.emplace_back(stores[o], ids);
    }

    auto expanded = ir::Expand(*graph, false);
    ASSERT_TRUE(expanded) << expanded.error().detail;
    auto exec = kn::reference::Executor::Create(*expanded);
    ASSERT_TRUE(exec);
    for (const auto& [id, vals] : bind.values) ASSERT_TRUE(exec->BindValues(id, vals));
    for (const auto& [id, vals] : bind.ints) ASSERT_TRUE(exec->BindInts(id, vals));
    ASSERT_TRUE(exec->Run());
    const auto want_f = exec->Values(expanded->outputs()[0]);
    ASSERT_TRUE(want_f);
    const std::vector<double> want(want_f->begin(), want_f->end());

    const auto planned = RunOnGpu(*graph, bind);
    ASSERT_TRUE(planned) << planned.error();
    EXPECT_TRUE(planned->implementations.contains("llmp.mla.kv_prep"));
    EXPECT_LE(WorstGap(planned->values, want), 5e-3);
    EXPECT_LE(Nmse(planned->values, want), 1e-5);
    std::printf("MlaKvPrep lora=%u rope=%u owners=%u: worst %.2e nmse %.2e\n", c.kv_lora, c.rope_dim,
                c.owners, WorstGap(planned->values, want), Nmse(planned->values, want));
  }
}

// Multi-owner absorbed MLA decode (`llmp.flash_attn.owner_roots.mla_decode`):
// verifies that planner::Plan automatically rewrites per-owner absorbed MLA
// decode (Op::kAttention + Op::kConcat) into FusedKind::kOwnerAttention and
// that the single-launch multi-owner split-KV + combine kernels are 100%
// bit-exact to calling single-owner `ggml.flash_attn_ext.mma_mla` per owner
// across both D=320/256 (Mistral-4) and D=576/512 (GLM-4.7 / DeepSeek), with
// heterogeneous per-owner KV lengths and split counts.
TEST(GlmMlaAttentionGpuTest, MultiOwnerAbsorbedDecodeBitExactToSingleOwner) {
  std::mt19937 random(42042);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const auto values = [&](std::size_t count, float scale) {
    std::vector<float> out(count);
    for (float& v : out) v = normal(random) * scale;
    return out;
  };

  struct Case {
    std::uint64_t kd;
    std::uint64_t vd;
    std::uint64_t heads;
    std::vector<std::uint64_t> kv_cells;
    bool bit_exact_vs_single;  // single-owner mma_mla requires kv_cells % 256 == 0
  };
  const std::vector<Case> cases = {
      // Mistral-Small-4 (D=320/256, H=32): 2, 3, and 4 owners, heterogeneous n_kv
      {320, 256, 32, {256, 512}, true},
      {320, 256, 32, {512, 256, 768}, true},
      {320, 256, 32, {256, 512, 768, 1024}, true},
      // GLM-4.7-Flash (D=576/512, H=20): 2 and 4 owners, heterogeneous n_kv
      {576, 512, 20, {256, 512}, true},
      {576, 512, 20, {256, 768, 512, 1024}, true},
      // DeepSeek (D=576/512, H=64, kGroups=4): 2 and 4 owners, heterogeneous n_kv
      {576, 512, 64, {256, 512}, true},
      {576, 512, 64, {512, 256, 768, 256}, true},
      // GLM-5.3-Flash NoPE (D=512/512, H=64, kGroups=4): 2 and 4 owners, heterogeneous n_kv
      {512, 512, 64, {256, 512}, true},
      {512, 512, 64, {256, 512, 768, 1024}, true},
  };

  for (const Case& c : cases) {
    const std::uint64_t owners = c.kv_cells.size();
    const float scale = 1.0F / std::sqrt(static_cast<float>(c.kd));
    ir::Builder b;
    std::vector<components::SegmentRows> segs;
    std::vector<std::int64_t> query_positions;
    std::uint64_t max_cap = 0;
    for (std::uint64_t o = 0; o < owners; ++o) {
      const std::uint64_t cells = c.kv_cells[o];
      max_cap = std::max(max_cap, cells);
      const std::uint32_t past = static_cast<std::uint32_t>(cells > 8 ? cells - 5 - (o % 3) : cells - 1);
      segs.push_back({.first_row = static_cast<std::uint32_t>(o),
                      .rows = 1,
                      .past = past,
                      .read_cells = static_cast<std::uint32_t>(cells),
                      .outputs = 1});
      query_positions.push_back(static_cast<std::int64_t>(past));
    }
    components::StepContext step_ctx(b, segs, /*greedy=*/true);
    const ir::TensorId q_all =
        b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({c.kd, c.heads, owners, 1})), "q");
    const ir::TensorDesc qd = b.tensor(q_all);

    // Build all masks before the attention layer, matching BuildStep's order.
    std::vector<ir::TensorId> mask_ids(owners);
    std::vector<ir::TensorId> cache_ids(owners);
    for (std::uint64_t o = 0; o < owners; ++o) {
      b.SetOwner(static_cast<std::uint8_t>(o));
      const std::uint64_t cells = c.kv_cells[o];
      const ir::TensorId seg_pos = step_ctx.SegmentPositions(o);
      const ir::TensorId held = step_ctx.HeldPositions(o, {.capacity = cells});
      mask_ids[o] = b.MaskBuild(seg_pos, held, 32, {}, format::Encoding::kF16);
      cache_ids[o] = b.State(ir::Dense(format::Encoding::kF16, ir::ShapeOf({c.kd, 1, cells, 1})),
                             {.segment = static_cast<std::uint8_t>(o)},
                             "kv_" + std::to_string(o));
      b.SetJoined();
    }

    // Emit per-owner absorbed MLA attention + Reshape + Concat, matching mla.cc.
    ir::TensorId joined{};
    for (std::uint64_t o = 0; o < owners; ++o) {
      b.SetOwner(static_cast<std::uint8_t>(o));
      const std::uint64_t cells = c.kv_cells[o];
      const ir::TensorId q_seg = b.Permute(
          b.View(q_all, ir::ShapeOf({c.kd, c.heads, 1, 1}),
                 {qd.nb[0], qd.nb[1], qd.nb[2], qd.nb[2]}, o * qd.nb[2]),
          {0, 2, 1, 3});
      const std::uint64_t cell_bytes = c.kd * 2;
      const ir::TensorId k_seg = b.Permute(
          b.View(cache_ids[o], ir::ShapeOf({c.kd, 1, cells, 1}),
                 {2, c.kd * 2, cell_bytes, cell_bytes * cells}, 0),
          {0, 2, 1, 3});
      const ir::TensorId v_seg = b.Permute(
          b.View(cache_ids[o], ir::ShapeOf({c.vd, 1, cells, 1}),
                 {2, c.vd * 2, cell_bytes, cell_bytes * cells}, 0),
          {0, 2, 1, 3});
      const ir::TensorId att = b.Attention(q_seg, k_seg, v_seg, mask_ids[o], {},
                                           {.scale = scale, .accumulate = ir::Accumulate::kF32});
      const ir::TensorId rows = b.Reshape(att, ir::ShapeOf({c.vd * c.heads, 1}));
      b.SetJoined();
      joined = joined.valid() ? b.Concat(joined, rows, 1) : rows;
    }
    b.Output(joined);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;

    std::vector<components::StepInput> step_inputs = step_ctx.TakeInputs();
    step_inputs.push_back({.tensor = q_all});

    Bindings bind;
    bind.values.emplace_back(q_all, values(c.kd * c.heads * owners, 0.35F));
    for (const components::StepInput& si : step_inputs) {
      if (si.kind == components::InputKind::kPositions) {
        bind.ints.emplace_back(si.tensor, query_positions);
      } else if (si.kind == components::InputKind::kCellPositions) {
        const std::uint64_t cells = c.kv_cells[si.segment];
        std::vector<std::int64_t> held(cells);
        for (std::uint64_t i = 0; i < cells; ++i) held[i] = static_cast<std::int64_t>(i);
        bind.ints.emplace_back(si.tensor, std::move(held));
      }
    }
    for (std::uint64_t o = 0; o < owners; ++o) {
      bind.values.emplace_back(cache_ids[o], values(c.kd * c.kv_cells[o], 0.25F));
    }

    pl::StepShape shape{};
    for (std::uint64_t o = 0; o < owners; ++o) {
      shape.segments.push_back({.rows = 1, .past = segs[o].past, .outputs = 1});
    }

    const auto multi = RunOnGpu(*graph, bind, {}, &shape, step_inputs);
    ASSERT_TRUE(multi) << multi.error();
    EXPECT_TRUE(multi->implementations.contains("llmp.flash_attn.owner_roots.mla_decode"))
        << "D=" << c.kd << "/" << c.vd << " H=" << c.heads << " owners=" << owners;
    EXPECT_FALSE(multi->implementations.contains("ggml.flash_attn_ext.mma_mla"));

    if (c.bit_exact_vs_single) {
      pl::Policy no_owner{};
      no_owner.disabled.push_back("owner_attention");
      const auto single = RunOnGpu(*graph, bind, no_owner, &shape, step_inputs);
      ASSERT_TRUE(single) << single.error();
      EXPECT_TRUE(single->implementations.contains("ggml.flash_attn_ext.mma_mla"));
      ASSERT_EQ(multi->values.size(), single->values.size());
      std::size_t mismatches = 0;
      for (std::size_t i = 0; i < multi->values.size(); ++i) {
        std::uint32_t a = 0;
        std::uint32_t b_bits = 0;
        std::memcpy(&a, &multi->values[i], sizeof(a));
        std::memcpy(&b_bits, &single->values[i], sizeof(b_bits));
        if (a != b_bits) ++mismatches;
      }
      EXPECT_EQ(mismatches, 0U)
          << "D=" << c.kd << "/" << c.vd << " H=" << c.heads << " owners=" << owners;
      std::printf("MultiOwnerMla D=%lu/%lu H=%lu owners=%lu: bit-exact (%zu mismatches / %zu)\n",
                  static_cast<unsigned long>(c.kd), static_cast<unsigned long>(c.vd),
                  static_cast<unsigned long>(c.heads), static_cast<unsigned long>(owners),
                  mismatches, multi->values.size());
    } else {
      auto exec = kn::reference::Executor::Create(*graph);
      ASSERT_TRUE(exec);
      for (const auto& [id, vals] : bind.values) ASSERT_TRUE(exec->BindValues(id, vals));
      for (const auto& [id, vals] : bind.ints) ASSERT_TRUE(exec->BindInts(id, vals));
      ASSERT_TRUE(exec->Run());
      const auto want_f = exec->Values(graph->outputs()[0]);
      ASSERT_TRUE(want_f);
      const std::vector<double> want(want_f->begin(), want_f->end());
      EXPECT_LE(Nmse(multi->values, want), 5e-4)
          << "D=" << c.kd << "/" << c.vd << " H=" << c.heads << " owners=" << owners;
      std::printf("MultiOwnerMla D=%lu/%lu H=%lu owners=%lu (mixed/tail): worst %.2e nmse %.2e\n",
                  static_cast<unsigned long>(c.kd), static_cast<unsigned long>(c.vd),
                  static_cast<unsigned long>(c.heads), static_cast<unsigned long>(owners),
                  WorstGap(multi->values, want), Nmse(multi->values, want));
    }
  }
}

// Pure host OCP E4M3 decode/encode helpers (bias 7, max finite 448.0, 0x7F/0xFF NaN).
float DecodeE4M3(std::uint8_t u) {
  const bool neg = (u & 0x80U) != 0U;
  const int exp = (u >> 3U) & 0xFU;
  const int mant = u & 0x7U;
  float val = 0.0F;
  if (exp == 0) {
    val = std::ldexp(static_cast<float>(mant), -9);
  } else {
    val = std::ldexp(static_cast<float>(8 + mant), exp - 10);
  }
  return neg ? -val : val;
}

std::uint8_t EncodeE4M3(float x) {
  const bool neg = std::signbit(x);
  const float ax = std::min(std::fabs(x), 448.0F);
  std::uint8_t best = 0;
  float best_err = std::numeric_limits<float>::infinity();
  for (int code = 0; code <= 0x7E; ++code) {
    const float v = DecodeE4M3(static_cast<std::uint8_t>(code));
    const float err = std::fabs(ax - v);
    if (err < best_err) {
      best_err = err;
      best = static_cast<std::uint8_t>(code);
    }
  }
  return neg ? static_cast<std::uint8_t>(best | 0x80U) : best;
}

// Encodes [512, cells] F32 latents into split-precision NoPE D=512/512 FP8 cells
// (528 B/cell: 512 OCP E4M3 + 4 x F32 per-128-ch scales) and returns both raw bytes
// and the exact dequantized F32 values for reference attention.
void EncodeNope512Fp8Cells(const std::vector<float>& kv_f32, std::uint64_t cells,
                           std::vector<std::uint8_t>& raw_out, std::vector<float>& deq_out) {
  constexpr std::uint64_t kD = 512;
  constexpr std::uint64_t kCellBytes = kg::MlaFp8CellBytes(kD, 0);
  static_assert(kCellBytes == 528);
  raw_out.assign(static_cast<std::size_t>(cells * kCellBytes), 0U);
  deq_out.resize(static_cast<std::size_t>(cells * kD));
  for (std::uint64_t c = 0; c < cells; ++c) {
    std::uint8_t* cell = raw_out.data() + (c * kCellBytes);
    for (std::uint64_t blk = 0; blk < 4; ++blk) {
      float amax = 0.0F;
      for (std::uint64_t i = 0; i < 128; ++i) {
        amax = std::max(amax, std::fabs(kv_f32[(c * kD) + (blk * 128) + i]));
      }
      const float sc = amax > 0.0F ? (amax / 448.0F) : 1.0F;
      const float inv_sc = 1.0F / sc;
      std::memcpy(cell + kD + (blk * 4), &sc, sizeof(sc));
      for (std::uint64_t i = 0; i < 128; ++i) {
        const std::size_t idx = static_cast<std::size_t>((c * kD) + (blk * 128) + i);
        const std::uint8_t code = EncodeE4M3(kv_f32[idx] * inv_sc);
        cell[(blk * 128) + i] = code;
        deq_out[idx] = DecodeE4M3(code) * sc;
      }
    }
  }
}

// Exact FP32 reference for absorbed NoPE D=512/512 attention (Q [D, T, H], KV [D, C], mask [C, T]).
std::vector<double> RefNope512Attention(const std::vector<float>& q, const std::vector<float>& kv,
                                        const std::vector<float>& mask, std::uint64_t d,
                                        std::uint64_t rows, std::uint64_t heads,
                                        std::uint64_t cells, float scale) {
  std::vector<double> out(static_cast<std::size_t>(d * heads * rows), 0.0);
  std::vector<double> scores(static_cast<std::size_t>(cells));
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t h = 0; h < heads; ++h) {
      const float* q_ptr = q.data() + (((h * rows) + r) * d);
      double m = -std::numeric_limits<double>::infinity();
      for (std::uint64_t c = 0; c < cells; ++c) {
        const float mb = mask[(r * cells) + c];
        if (std::isinf(mb) && mb < 0.0F) {
          scores[c] = -std::numeric_limits<double>::infinity();
          continue;
        }
        const float* k_ptr = kv.data() + (c * d);
        double dot = 0.0;
        for (std::uint64_t i = 0; i < d; ++i) {
          dot += static_cast<double>(q_ptr[i]) * static_cast<double>(k_ptr[i]);
        }
        const double s = (dot * static_cast<double>(scale)) + static_cast<double>(mb);
        scores[c] = s;
        m = std::max(m, s);
      }
      double l = 0.0;
      for (std::uint64_t c = 0; c < cells; ++c) {
        if (scores[c] > -std::numeric_limits<double>::infinity()) {
          const double p = std::exp(scores[c] - m);
          scores[c] = p;
          l += p;
        } else {
          scores[c] = 0.0;
        }
      }
      double* out_ptr = out.data() + (((r * heads) + h) * d);
      if (l > 0.0) {
        const double inv_l = 1.0 / l;
        for (std::uint64_t c = 0; c < cells; ++c) {
          const double w = scores[c] * inv_l;
          if (w == 0.0) continue;
          const float* v_ptr = kv.data() + (c * d);
          for (std::uint64_t i = 0; i < d; ++i) {
            out_ptr[i] += w * static_cast<double>(v_ptr[i]);
          }
        }
      }
    }
  }
  return out;
}

// Builds a dense causal or sparse DSA mask [cells, rows] with whole all-(-inf) 16-cell tiles.
std::vector<float> MakeNopeMask(std::uint64_t rows, std::uint64_t cells, bool sparse) {
  std::vector<float> mask(static_cast<std::size_t>(cells * rows),
                          -std::numeric_limits<float>::infinity());
  const std::uint64_t past = cells > rows ? (cells - rows) : 0;
  for (std::uint64_t r = 0; r < rows; ++r) {
    const std::uint64_t limit = std::min(cells, past + r + 1);
    if (!sparse) {
      for (std::uint64_t c = 0; c < limit; ++c) mask[(r * cells) + c] = 0.0F;
    } else {
      // Activate every 4th 16-cell tile plus the tail tile (leaving 75% of tiles all -inf).
      for (std::uint64_t c = 0; c < limit; ++c) {
        const std::uint64_t tile = c / 16;
        const bool tail = (c + 16 >= limit);
        if (tail || (tile % 4 == ((r * 3) % 4))) {
          mask[(r * cells) + c] = 0.0F;
        }
      }
    }
  }
  return mask;
}

// Times a planned+lowered graph on GPU using CUDA events (returns median ms).
std::expected<double, std::string> TimeOnGpu(const ir::Graph& graph, const Bindings& bind,
                                             int warmup, int iters,
                                             std::set<std::string>* impls_out = nullptr) {
  auto& gpu = Gpu::Instance();
  Device mem;
  auto exec = kn::reference::Executor::Create(graph);
  if (!exec) return std::unexpected(exec.error().detail);
  for (const auto& [id, values] : bind.values)
    if (!exec->BindValues(id, values)) return std::unexpected("bind values");
  for (const auto& [id, ints] : bind.ints)
    if (!exec->BindInts(id, ints)) return std::unexpected("bind ints");
  std::vector<ir::TensorId> staged(graph.inputs().begin(), graph.inputs().end());
  auto plan =
      pl::Plan(graph.Clone(), gpu.registry(),
               {.device_class = gpu.device_class(), .arch = gpu.arch()}, {},
               {.staged = staged,
                .written = kg::WrittenBytes,
                .within = kg::WithinRoot,
                .activation_alignment = 256,
                .alignment_staged = staged});
  if (!plan) return std::unexpected("plan: " + plan.error().detail);
  if (impls_out != nullptr) {
    for (const auto& step : plan->steps)
      impls_out->insert(std::string(gpu.registry().at(step.implementation).name));
  }
  const components::GraphBuildIO io{
      .graph = graph, .inputs = graph.inputs(), .outputs = graph.outputs(), .weights = {}};
  kn::Addresses addresses;
  addresses.weight = [](const ir::WeightRef&, format::PartRole) -> std::uint64_t { return 0; };
  addresses.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256ULL; };
  std::vector<std::pair<ir::StateRef, std::uint64_t>> state_addrs;
  for (std::uint32_t i = 0; i < graph.tensor_count(); ++i) {
    const ir::TensorId st{i};
    const auto* sref = std::get_if<ir::StateRef>(&graph.tensor(st).binding);
    if (sref == nullptr) continue;
    const std::vector<std::uint8_t>* raw_override = nullptr;
    for (const auto& [rid, rbytes] : bind.raw_state) {
      if (rid == st) {
        raw_override = &rbytes;
        break;
      }
    }
    if (raw_override != nullptr) {
      const std::uint64_t addr = mem.Allocate(std::max<std::size_t>(raw_override->size(), 256));
      if (!raw_override->empty()) {
        EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(addr), raw_override->data(),
                             raw_override->size(), cudaMemcpyHostToDevice),
                  cudaSuccess);
      }
      state_addrs.emplace_back(*sref, addr);
    } else {
      const auto staged_bytes = exec->Bytes(st);
      const std::uint64_t addr = mem.Allocate(std::max<std::size_t>(staged_bytes.size(), 256));
      if (!staged_bytes.empty()) {
        EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(addr), staged_bytes.data(),
                             staged_bytes.size(), cudaMemcpyHostToDevice),
                  cudaSuccess);
      }
      state_addrs.emplace_back(*sref, addr);
    }
  }
  addresses.state = [&](const ir::StateRef& ref) -> std::uint64_t {
    for (const auto& [r, a] : state_addrs) {
      if (r == ref) return a;
    }
    return 0;
  };
  addresses.activations = 0;
  addresses.activation_bytes = 0;
  addresses.activation_alignment = 256;
  const auto choices = kg::DeviceChoicesOf(gpu.launch());
  auto cloned_step = graph.Clone();
  if (!cloned_step) return std::unexpected("clone: " + cloned_step.error().detail);
  components::StepGraph step_graph{std::move(*cloned_step), {}, {}, {}, {}, {}, {}, {}, {}, {}, {},
                                   {}};
  for (const ir::TensorId in_id : graph.inputs()) {
    components::StepInput si{};
    si.tensor = in_id;
    step_graph.inputs.push_back(si);
  }
  for (std::uint32_t i = 0; i < graph.tensor_count(); ++i) {
    const ir::TensorId st{i};
    const auto* sref = std::get_if<ir::StateRef>(&graph.tensor(st).binding);
    if (sref == nullptr) continue;
    components::StepState ss{};
    ss.tensor = st;
    ss.ref = *sref;
    step_graph.state.push_back(ss);
  }
  const auto do_lower = [&]() {
    if (!state_addrs.empty()) {
      return kg::LowerStep({*plan, step_graph, {}, addresses, 16}, gpu.registry(), choices);
    }
    return kg::LowerStep({*plan, io, addresses}, gpu.registry(), choices);
  };
  auto measured = do_lower();
  if (!measured) return std::unexpected("measure: " + measured.error().detail);
  const std::uint64_t bytes =
      std::max<std::uint64_t>(std::max(plan->placement.extent, measured->extent), 256);
  addresses.activations = mem.Allocate(bytes);
  addresses.activation_bytes = bytes;
  auto lowered = do_lower();
  if (!lowered) return std::unexpected("lower: " + lowered.error().detail);
  for (const kn::InputSlot& slot : lowered->inputs) {
    const auto staged_bytes = exec->Bytes(slot.tensor);
    if (staged_bytes.size() != slot.bytes) return std::unexpected("input slot size differs");
    EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(slot.device_address), staged_bytes.data(),
                         staged_bytes.size(), cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  auto bound = kg::BoundGraph::Bind(gpu.registry(), lowered->plan);
  if (!bound) return std::unexpected("bind: " + bound.error().detail);

  for (int i = 0; i < warmup; ++i) {
    if (auto run = bound->Run(gpu.launch()); !run) return std::unexpected(run.error().detail);
  }
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  // Run batches of `iters` back-to-back launches and take the median per-launch time,
  // avoiding host fence-poll granularity on sub-100us kernels.
  constexpr int kSamples = 5;
  std::vector<double> times_ms;
  times_ms.reserve(kSamples);
  for (int s = 0; s < kSamples; ++s) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
      if (auto run = bound->Run(gpu.launch()); !run) return std::unexpected(run.error().detail);
    }
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto t1 = std::chrono::steady_clock::now();
    times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() /
                       static_cast<double>(iters));
  }
  std::sort(times_ms.begin(), times_ms.end());
  return times_ms[times_ms.size() / 2];
}

// NoPE absorbed MLA D=512/512, H=64 (GLM-5.3-Flash): FP16 KV across T={1,4,8,32,128}
// and KV_len={64,512,2560}, both dense causal and sparse DSA masks, against exact FP32 reference.
TEST(GlmMlaAttentionGpuTest, Nope512Fp16MatchesReferenceDenseAndSparse) {
  constexpr std::uint64_t kD = 512;
  constexpr std::uint64_t kHeads = 64;
  constexpr double kMaxNmse = 5e-4;
  const float scale = 1.0F / std::sqrt(static_cast<float>(kD));
  std::mt19937 random(5120);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const auto values = [&](std::size_t count, float s) {
    std::vector<float> out(count);
    for (float& v : out) v = normal(random) * s;
    return out;
  };

  for (const std::uint64_t cells : {std::uint64_t{17}, std::uint64_t{64}, std::uint64_t{65},
                                    std::uint64_t{512}, std::uint64_t{517}, std::uint64_t{2560}}) {
    const std::vector<float> kv_f32 = values(static_cast<std::size_t>(kD * cells), 0.25F);
    for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{4}, std::uint64_t{8},
                                     std::uint64_t{32}, std::uint64_t{128}}) {
      if (rows > cells) continue;
      const std::vector<float> q_f32 = values(static_cast<std::size_t>(kD * rows * kHeads), 0.35F);
      for (const bool sparse : {false, true}) {
        SCOPED_TRACE("FP16 T=" + std::to_string(rows) + " KV=" + std::to_string(cells) +
                     (sparse ? " sparse" : " dense"));
        const std::vector<float> mask = MakeNopeMask(rows, cells, sparse);

        ir::Builder b;
        b.SetOwner(0);
        const auto q =
            b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kD, rows, kHeads})), "q");
        const auto cache =
            b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kD, 1, cells})), "cache");
        const auto m =
            b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({cells, rows})), "mask");
        const std::uint64_t cell_bytes = kD * 2;
        const auto k = b.Permute(
            b.View(cache, ir::ShapeOf({kD, 1, cells}), {2, kD * 2, cell_bytes, cell_bytes * cells},
                   0),
            {0, 2, 1, 3});
        const auto v = b.Permute(
            b.View(cache, ir::ShapeOf({kD, 1, cells}), {2, kD * 2, cell_bytes, cell_bytes * cells},
                   0),
            {0, 2, 1, 3});
        const auto att = b.Attention(q, k, v, m, {},
                                     {.scale = scale, .accumulate = ir::Accumulate::kF32});
        b.Output(att);
        auto graph = std::move(b).Finish();
        ASSERT_TRUE(graph) << graph.error().detail;

        Bindings bind;
        bind.values.emplace_back(q, q_f32);
        bind.values.emplace_back(cache, kv_f32);
        bind.values.emplace_back(m, mask);

        const auto ran = RunOnGpu(*graph, bind);
        ASSERT_TRUE(ran) << ran.error();
        EXPECT_TRUE(ran->implementations.contains("ggml.flash_attn_ext.mma_mla"));
        EXPECT_FALSE(ran->implementations.contains("ggml.flash_attn_ext.mma"));

        const std::vector<double> want =
            RefNope512Attention(q_f32, kv_f32, mask, kD, rows, kHeads, cells, scale);
        const double nmse = Nmse(ran->values, want);
        const double worst = WorstGap(ran->values, want);
        EXPECT_LE(nmse, kMaxNmse) << "worst=" << worst << " nmse=" << nmse;
        std::printf("Nope512 FP16 %s T=%3lu KV=%4lu: worst %.2e nmse %.2e\n",
                    sparse ? "sparse" : "dense ", static_cast<unsigned long>(rows),
                    static_cast<unsigned long>(cells), worst, nmse);
      }
    }
  }
}

// NoPE absorbed MLA D=512/512, H=64 (GLM-5.3-Flash): split-precision FP8 KV (528 B/cell)
// across T={1,4,8,32,128} and KV_len={64,512,2560}, dense causal & sparse DSA masks.
TEST(GlmMlaAttentionGpuTest, Nope512Fp8MatchesReferenceDenseAndSparse) {
  constexpr std::uint64_t kD = 512;
  constexpr std::uint64_t kHeads = 64;
  constexpr std::uint64_t kCellBytes = kg::MlaFp8CellBytes(kD, 0);
  static_assert(kCellBytes == 528);
  constexpr double kMaxNmse = 5e-4;
  const float scale = 1.0F / std::sqrt(static_cast<float>(kD));
  std::mt19937 random(5128);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const auto values = [&](std::size_t count, float s) {
    std::vector<float> out(count);
    for (float& v : out) v = normal(random) * s;
    return out;
  };

  for (const std::uint64_t cells : {std::uint64_t{17}, std::uint64_t{64}, std::uint64_t{65},
                                    std::uint64_t{512}, std::uint64_t{517}, std::uint64_t{2560}}) {
    const std::vector<float> kv_f32 = values(static_cast<std::size_t>(kD * cells), 0.35F);
    std::vector<std::uint8_t> raw_fp8;
    std::vector<float> deq_fp8;
    EncodeNope512Fp8Cells(kv_f32, cells, raw_fp8, deq_fp8);
    for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{4}, std::uint64_t{8},
                                     std::uint64_t{32}, std::uint64_t{128}}) {
      if (rows > cells) continue;
      const std::vector<float> q_f32 = values(static_cast<std::size_t>(kD * rows * kHeads), 0.35F);
      for (const bool sparse : {false, true}) {
        SCOPED_TRACE("FP8 T=" + std::to_string(rows) + " KV=" + std::to_string(cells) +
                     (sparse ? " sparse" : " dense"));
        const std::vector<float> mask = MakeNopeMask(rows, cells, sparse);

        ir::Builder b;
        b.SetOwner(0);
        const auto q =
            b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kD, rows, kHeads})), "q");
        format::TensorFormat state_fmt =
            ir::Dense(format::Encoding::kF8E4M3, ir::ShapeOf({kCellBytes, cells, 1, 1}));
        state_fmt.params.mla_fp8_split = true;
        const auto cache = b.State(state_fmt, {.segment = 0}, "cache_fp8");
        const auto m =
            b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({cells, rows})), "mask");
        const auto k = b.Permute(
            b.View(cache, ir::ShapeOf({kD, 1, cells, 1}), {1, kD, kCellBytes, kCellBytes * cells},
                   0),
            {0, 2, 1, 3});
        const auto v = b.Permute(
            b.View(cache, ir::ShapeOf({kD, 1, cells, 1}), {1, kD, kCellBytes, kCellBytes * cells},
                   0),
            {0, 2, 1, 3});
        const auto att = b.Attention(q, k, v, m, {},
                                     {.scale = scale, .accumulate = ir::Accumulate::kF32});
        b.Output(att);
        auto graph = std::move(b).Finish();
        ASSERT_TRUE(graph) << graph.error().detail;

        Bindings bind;
        bind.values.emplace_back(q, q_f32);
        bind.values.emplace_back(m, mask);
        bind.raw_state.emplace_back(cache, raw_fp8);

        const auto ran = RunOnGpu(*graph, bind);
        ASSERT_TRUE(ran) << ran.error();
        EXPECT_TRUE(ran->implementations.contains("llmp.flash_attn_ext.mla_fp8"));
        EXPECT_FALSE(ran->implementations.contains("llmp.mla.kv_decode_fp8_f16"));

        const std::vector<double> want =
            RefNope512Attention(q_f32, deq_fp8, mask, kD, rows, kHeads, cells, scale);
        const double nmse = Nmse(ran->values, want);
        const double worst = WorstGap(ran->values, want);
        EXPECT_LE(nmse, kMaxNmse) << "worst=" << worst << " nmse=" << nmse;
        std::printf("Nope512 FP8  %s T=%3lu KV=%4lu: worst %.2e nmse %.2e\n",
                    sparse ? "sparse" : "dense ", static_cast<unsigned long>(rows),
                    static_cast<unsigned long>(cells), worst, nmse);
      }
    }
  }
}

// Divergent per-row sparse masks with odd / non-multiple-of-16 KV_len (both splits > 1 and
// splits == 1), including an all-(-inf) row, single-split-active row, tail-cell-only row, and
// cross-split active rows, for both FP16 and FP8 KV.
TEST(GlmMlaAttentionGpuTest, Nope512EdgeMasksAndMultiRowDivergence) {
  constexpr std::uint64_t kD = 512;
  constexpr std::uint64_t kHeads = 64;
  constexpr std::uint64_t kCellBytes = kg::MlaFp8CellBytes(kD, 0);
  constexpr double kMaxNmse = 5e-4;
  const float scale = 1.0F / std::sqrt(static_cast<float>(kD));
  std::mt19937 random(5130);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const auto values = [&](std::size_t count, float s) {
    std::vector<float> out(count);
    for (float& v : out) v = normal(random) * s;
    return out;
  };

  struct EdgeCase {
    std::uint64_t rows;
    std::uint64_t cells;
  };
  for (const EdgeCase ec : {EdgeCase{8, 517}, EdgeCase{64, 133}, EdgeCase{17, 2053}}) {
    const std::vector<float> kv_f32 = values(static_cast<std::size_t>(kD * ec.cells), 0.3F);
    std::vector<std::uint8_t> raw_fp8;
    std::vector<float> deq_fp8;
    EncodeNope512Fp8Cells(kv_f32, ec.cells, raw_fp8, deq_fp8);
    const std::vector<float> q_f32 = values(static_cast<std::size_t>(kD * ec.rows * kHeads), 0.35F);

    std::vector<float> mask(static_cast<std::size_t>(ec.cells * ec.rows),
                            -std::numeric_limits<float>::infinity());
    for (std::uint64_t r = 0; r < ec.rows; ++r) {
      if (r == 0) continue;  // all -inf across entire KV sequence
      if (r == 1) {
        for (std::uint64_t c = 0; c < std::min<std::uint64_t>(16, ec.cells); ++c) {
          mask[(r * ec.cells) + c] = 0.0F;
        }
      } else if (r == 2) {
        mask[(r * ec.cells) + (ec.cells - 1)] = 0.0F;  // tail cell only
      } else if (r == 3) {
        for (const std::uint64_t c : {std::uint64_t{0}, std::uint64_t{15}, std::uint64_t{16},
                                      std::uint64_t{63}, std::uint64_t{64}, ec.cells - 1}) {
          if (c < ec.cells) mask[(r * ec.cells) + c] = 0.0F;
        }
      } else if (r == 4) {
        // Leave the middle compaction window [1024, 2048) empty while activating windows 0 and 2.
        for (std::uint64_t c = 0; c < ec.cells; ++c) {
          if (c >= 1024 && c < 2048) continue;
          if (((c / 16) + r) % 3 == 0) mask[(r * ec.cells) + c] = 0.0F;
        }
      } else {
        for (std::uint64_t c = 0; c < ec.cells; ++c) {
          if (((c / 16) + r) % 3 == 0) mask[(r * ec.cells) + c] = 0.0F;
        }
      }
    }

    // FP16 KV
    {
      SCOPED_TRACE("Edge FP16 T=" + std::to_string(ec.rows) + " KV=" + std::to_string(ec.cells));
      ir::Builder b;
      b.SetOwner(0);
      const auto q =
          b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kD, ec.rows, kHeads})), "q");
      const auto cache =
          b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kD, 1, ec.cells})), "cache");
      const auto m =
          b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({ec.cells, ec.rows})), "mask");
      const std::uint64_t cell_bytes = kD * 2;
      const auto k = b.Permute(b.View(cache, ir::ShapeOf({kD, 1, ec.cells}),
                                      {2, kD * 2, cell_bytes, cell_bytes * ec.cells}, 0),
                               {0, 2, 1, 3});
      const auto v = b.Permute(b.View(cache, ir::ShapeOf({kD, 1, ec.cells}),
                                      {2, kD * 2, cell_bytes, cell_bytes * ec.cells}, 0),
                               {0, 2, 1, 3});
      b.Output(b.Attention(q, k, v, m, {}, {.scale = scale, .accumulate = ir::Accumulate::kF32}));
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;

      Bindings bind;
      bind.values.emplace_back(q, q_f32);
      bind.values.emplace_back(cache, kv_f32);
      bind.values.emplace_back(m, mask);
      const auto ran = RunOnGpu(*graph, bind);
      ASSERT_TRUE(ran) << ran.error();
      EXPECT_TRUE(ran->implementations.contains("ggml.flash_attn_ext.mma_mla"));

      for (std::uint64_t i = 0; i < kD * kHeads; ++i) {
        EXPECT_EQ(ran->values[i], 0.0F) << "all-(-inf) row 0 must be exact 0.0";
      }
      const std::vector<double> want =
          RefNope512Attention(q_f32, kv_f32, mask, kD, ec.rows, kHeads, ec.cells, scale);
      EXPECT_LE(Nmse(ran->values, want), kMaxNmse)
          << "worst=" << WorstGap(ran->values, want) << " nmse=" << Nmse(ran->values, want);
    }

    // FP8 KV
    {
      SCOPED_TRACE("Edge FP8 T=" + std::to_string(ec.rows) + " KV=" + std::to_string(ec.cells));
      ir::Builder b;
      b.SetOwner(0);
      const auto q =
          b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kD, ec.rows, kHeads})), "q");
      format::TensorFormat state_fmt =
          ir::Dense(format::Encoding::kF8E4M3, ir::ShapeOf({kCellBytes, ec.cells, 1, 1}));
      state_fmt.params.mla_fp8_split = true;
      const auto cache = b.State(state_fmt, {.segment = 0}, "cache_fp8");
      const auto m =
          b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({ec.cells, ec.rows})), "mask");
      const auto k = b.Permute(b.View(cache, ir::ShapeOf({kD, 1, ec.cells, 1}),
                                      {1, kD, kCellBytes, kCellBytes * ec.cells}, 0),
                               {0, 2, 1, 3});
      const auto v = b.Permute(b.View(cache, ir::ShapeOf({kD, 1, ec.cells, 1}),
                                      {1, kD, kCellBytes, kCellBytes * ec.cells}, 0),
                               {0, 2, 1, 3});
      b.Output(b.Attention(q, k, v, m, {}, {.scale = scale, .accumulate = ir::Accumulate::kF32}));
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;

      Bindings bind;
      bind.values.emplace_back(q, q_f32);
      bind.values.emplace_back(m, mask);
      bind.raw_state.emplace_back(cache, raw_fp8);
      const auto ran = RunOnGpu(*graph, bind);
      ASSERT_TRUE(ran) << ran.error();
      EXPECT_TRUE(ran->implementations.contains("llmp.flash_attn_ext.mla_fp8"));

      for (std::uint64_t i = 0; i < kD * kHeads; ++i) {
        EXPECT_EQ(ran->values[i], 0.0F) << "all-(-inf) row 0 must be exact 0.0";
      }
      const std::vector<double> want =
          RefNope512Attention(q_f32, deq_fp8, mask, kD, ec.rows, kHeads, ec.cells, scale);
      EXPECT_LE(Nmse(ran->values, want), kMaxNmse)
          << "worst=" << WorstGap(ran->values, want) << " nmse=" << Nmse(ran->values, want);
    }
  }

  // Multi-owner NoPE 512/512 with non-multiple-of-16 heterogeneous KV lengths ({65, 133})
  // and 2 rows/owner: bit-exact between llmp.flash_attn.owner_roots.mla_decode and
  // single-owner ggml.flash_attn_ext.mma_mla.
  {
    constexpr std::uint64_t kRowsPerOwner = 2;
    constexpr std::array<std::uint64_t, 2> kOwnerCells{65, 133};
    constexpr std::uint64_t kMaxCells = 133;
    const std::vector<float> q_all_f32 =
        values(static_cast<std::size_t>(kD * kRowsPerOwner * kHeads * 2), 0.35F);
    const std::vector<float> kv0_f32 = values(static_cast<std::size_t>(kD * kOwnerCells[0]), 0.25F);
    const std::vector<float> kv1_f32 = values(static_cast<std::size_t>(kD * kOwnerCells[1]), 0.25F);
    std::vector<float> mask_joined(static_cast<std::size_t>(kMaxCells * kRowsPerOwner * 2),
                                   -std::numeric_limits<float>::infinity());
    std::array<std::vector<float>, 2> mask_single;
    for (std::size_t o = 0; o < 2; ++o) {
      mask_single[o].assign(static_cast<std::size_t>(kOwnerCells[o] * kRowsPerOwner),
                            -std::numeric_limits<float>::infinity());
      for (std::uint64_t r = 0; r < kRowsPerOwner; ++r) {
        for (std::uint64_t c = 0; c < kOwnerCells[o]; ++c) {
          if (r == 0 && (c / 16) % 2 == 1) continue;  // row 0 skips odd tiles; row 1 dense
          mask_single[o][(r * kOwnerCells[o]) + c] = 0.0F;
          mask_joined[(((o * kRowsPerOwner) + r) * kMaxCells) + c] = 0.0F;
        }
      }
    }

    ir::Builder mb;
    mb.SetJoined();
    const auto q_in = mb.Input(
        ir::Dense(format::Encoding::kF32, ir::ShapeOf({kD, kRowsPerOwner, kHeads, 2})), "q_all");
    const auto m_in = mb.Input(
        ir::Dense(format::Encoding::kF16, ir::ShapeOf({kMaxCells, kRowsPerOwner, 1, 2})), "m_all");
    std::array<ir::TensorId, 2> st_ids{};
    std::array<ir::TensorId, 2> kv_views{};
    for (std::size_t o = 0; o < 2; ++o) {
      mb.SetOwner(static_cast<std::uint8_t>(o));
      st_ids[o] =
          mb.State(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kD, 1, kOwnerCells[o], 1})),
                   {.segment = static_cast<std::uint8_t>(o)}, "kv_" + std::to_string(o));
      const std::uint64_t cb = kD * 2;
      kv_views[o] = mb.Permute(mb.View(st_ids[o], ir::ShapeOf({kD, 1, kOwnerCells[o], 1}),
                                       {2, kD * 2, cb, cb * kOwnerCells[o]}, 0),
                               {0, 2, 1, 3});
      mb.SetJoined();
    }
    const std::array<ir::TensorId, 6> owner_srcs{q_in,        m_in,        kv_views[0],
                                                 kv_views[1], kv_views[0], kv_views[1]};
    const ir::TensorId owner_out =
        mb.Fused(ir::FusedKind::kOwnerAttention, owner_srcs,
                 ir::OwnerAttnParams{.attn = {.scale = scale, .accumulate = ir::Accumulate::kF32},
                                     .owners = 2,
                                     .cohort = 2,
                                     .offset = 0})[0];
    mb.Output(mb.Reshape(owner_out, ir::ShapeOf({kD * kHeads, kRowsPerOwner * 2})));
    auto mgraph = std::move(mb).Finish();
    ASSERT_TRUE(mgraph) << mgraph.error().detail;

    Bindings mbind;
    mbind.values.emplace_back(q_in, q_all_f32);
    mbind.values.emplace_back(m_in, mask_joined);
    mbind.values.emplace_back(st_ids[0], kv0_f32);
    mbind.values.emplace_back(st_ids[1], kv1_f32);
    const auto mran = RunOnGpu(*mgraph, mbind);
    ASSERT_TRUE(mran) << mran.error();
    EXPECT_TRUE(mran->implementations.contains("llmp.flash_attn.owner_roots.mla_decode"));

    std::vector<float> single_joined;
    for (std::size_t o = 0; o < 2; ++o) {
      ir::Builder sb;
      sb.SetOwner(0);
      const std::size_t q_elems = static_cast<std::size_t>(kD * kRowsPerOwner * kHeads);
      const std::vector<float> q_slice(
          q_all_f32.begin() + static_cast<std::ptrdiff_t>(o * q_elems),
          q_all_f32.begin() + static_cast<std::ptrdiff_t>((o + 1) * q_elems));
      const auto sq = sb.Input(
          ir::Dense(format::Encoding::kF32, ir::ShapeOf({kD, kRowsPerOwner, kHeads})), "q");
      const auto scache = sb.Input(
          ir::Dense(format::Encoding::kF16, ir::ShapeOf({kD, 1, kOwnerCells[o]})), "cache");
      const auto sm = sb.Input(
          ir::Dense(format::Encoding::kF16, ir::ShapeOf({kOwnerCells[o], kRowsPerOwner})), "mask");
      const std::uint64_t cb = kD * 2;
      const auto sk = sb.Permute(sb.View(scache, ir::ShapeOf({kD, 1, kOwnerCells[o]}),
                                         {2, kD * 2, cb, cb * kOwnerCells[o]}, 0),
                                 {0, 2, 1, 3});
      const auto sv = sb.Permute(sb.View(scache, ir::ShapeOf({kD, 1, kOwnerCells[o]}),
                                         {2, kD * 2, cb, cb * kOwnerCells[o]}, 0),
                                 {0, 2, 1, 3});
      sb.Output(
          sb.Attention(sq, sk, sv, sm, {}, {.scale = scale, .accumulate = ir::Accumulate::kF32}));
      auto sgraph = std::move(sb).Finish();
      ASSERT_TRUE(sgraph) << sgraph.error().detail;

      Bindings sbind;
      sbind.values.emplace_back(sq, q_slice);
      sbind.values.emplace_back(scache, o == 0 ? kv0_f32 : kv1_f32);
      sbind.values.emplace_back(sm, mask_single[o]);
      const auto sran = RunOnGpu(*sgraph, sbind);
      ASSERT_TRUE(sran) << sran.error();
      EXPECT_TRUE(sran->implementations.contains("ggml.flash_attn_ext.mma_mla"));
      single_joined.insert(single_joined.end(), sran->values.begin(), sran->values.end());
    }

    ASSERT_EQ(mran->values.size(), single_joined.size());
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < mran->values.size(); ++i) {
      std::uint32_t a = 0;
      std::uint32_t b_bits = 0;
      std::memcpy(&a, &mran->values[i], sizeof(a));
      std::memcpy(&b_bits, &single_joined[i], sizeof(b_bits));
      if (a != b_bits) ++mismatches;
    }
    EXPECT_EQ(mismatches, 0U)
        << "non-256 multi-owner NoPE 512/512 must be bit-exact to single-owner";
  }
}

// Measures GB10 latencies for NoPE D=512/512, H=64 at T={1,8,64} on KV=2048 (dense)
// and KV=8192 (sparse DSA: 2048 active keys, 75% all-(-inf) tiles) for FP16 and FP8 KV.
TEST(GlmMlaAttentionGpuTest, Nope512LatenciesDenseAndSparse) {
  constexpr std::uint64_t kD = 512;
  constexpr std::uint64_t kHeads = 64;
  constexpr std::uint64_t kCellBytes = kg::MlaFp8CellBytes(kD, 0);
  const float scale = 1.0F / std::sqrt(static_cast<float>(kD));
  std::mt19937 random(5129);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const auto values = [&](std::size_t count, float s) {
    std::vector<float> out(count);
    for (float& v : out) v = normal(random) * s;
    return out;
  };

  struct BenchCase {
    std::uint64_t cells;
    bool sparse;
    const char* label;
  };
  for (const BenchCase& bc :
       {BenchCase{2048, false, "KV=2048 dense "}, BenchCase{8192, true, "KV=8192 sparse2048"}}) {
    const std::vector<float> kv_f32 = values(static_cast<std::size_t>(kD * bc.cells), 0.25F);
    std::vector<std::uint8_t> raw_fp8;
    std::vector<float> deq_fp8;
    EncodeNope512Fp8Cells(kv_f32, bc.cells, raw_fp8, deq_fp8);

    for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{8}, std::uint64_t{64}}) {
      const std::vector<float> q_f32 = values(static_cast<std::size_t>(kD * rows * kHeads), 0.35F);
      const std::vector<float> mask = MakeNopeMask(rows, bc.cells, bc.sparse);

      // FP16 KV
      {
        ir::Builder b;
        b.SetOwner(0);
        const auto q =
            b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kD, rows, kHeads})), "q");
        const auto cache =
            b.State(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kD, 1, bc.cells, 1})),
                    {.segment = 0}, "cache_f16");
        const auto m =
            b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({bc.cells, rows})), "mask");
        const std::uint64_t cell_bytes = kD * 2;
        const auto k = b.Permute(b.View(cache, ir::ShapeOf({kD, 1, bc.cells, 1}),
                                        {2, kD * 2, cell_bytes, cell_bytes * bc.cells}, 0),
                                 {0, 2, 1, 3});
        const auto v = b.Permute(b.View(cache, ir::ShapeOf({kD, 1, bc.cells, 1}),
                                        {2, kD * 2, cell_bytes, cell_bytes * bc.cells}, 0),
                                 {0, 2, 1, 3});
        b.Output(b.Attention(q, k, v, m, {}, {.scale = scale, .accumulate = ir::Accumulate::kF32}));
        auto graph = std::move(b).Finish();
        ASSERT_TRUE(graph) << graph.error().detail;

        Bindings bind;
        bind.values.emplace_back(q, q_f32);
        bind.values.emplace_back(cache, kv_f32);
        bind.values.emplace_back(m, mask);
        std::set<std::string> impls;
        const auto ms = TimeOnGpu(*graph, bind, 5, 20, &impls);
        ASSERT_TRUE(ms) << ms.error();
        EXPECT_TRUE(impls.contains("ggml.flash_attn_ext.mma_mla"));
        std::printf("Bench Nope512 FP16 %s T=%2lu: %.3f ms (%.1f us)\n", bc.label,
                    static_cast<unsigned long>(rows), *ms, *ms * 1000.0);
      }

      // FP8 KV
      {
        ir::Builder b;
        b.SetOwner(0);
        const auto q =
            b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kD, rows, kHeads})), "q");
        format::TensorFormat state_fmt =
            ir::Dense(format::Encoding::kF8E4M3, ir::ShapeOf({kCellBytes, bc.cells, 1, 1}));
        state_fmt.params.mla_fp8_split = true;
        const auto cache = b.State(state_fmt, {.segment = 0}, "cache_fp8");
        const auto m =
            b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({bc.cells, rows})), "mask");
        const auto k = b.Permute(b.View(cache, ir::ShapeOf({kD, 1, bc.cells, 1}),
                                        {1, kD, kCellBytes, kCellBytes * bc.cells}, 0),
                                 {0, 2, 1, 3});
        const auto v = b.Permute(b.View(cache, ir::ShapeOf({kD, 1, bc.cells, 1}),
                                        {1, kD, kCellBytes, kCellBytes * bc.cells}, 0),
                                 {0, 2, 1, 3});
        b.Output(b.Attention(q, k, v, m, {}, {.scale = scale, .accumulate = ir::Accumulate::kF32}));
        auto graph = std::move(b).Finish();
        ASSERT_TRUE(graph) << graph.error().detail;

        Bindings bind;
        bind.values.emplace_back(q, q_f32);
        bind.values.emplace_back(m, mask);
        bind.raw_state.emplace_back(cache, raw_fp8);
        std::set<std::string> impls;
        const auto ms = TimeOnGpu(*graph, bind, 5, 20, &impls);
        ASSERT_TRUE(ms) << ms.error();
        EXPECT_TRUE(impls.contains("llmp.flash_attn_ext.mla_fp8"));
        std::printf("Bench Nope512 FP8  %s T=%2lu: %.3f ms (%.1f us)\n", bc.label,
                    static_cast<unsigned long>(rows), *ms, *ms * 1000.0);
      }
    }
  }
}

std::vector<float> MakeKpool4SparseMask(std::uint64_t rows, std::uint64_t cells,
                                        std::uint64_t topk) {
  std::vector<float> mask(static_cast<std::size_t>(cells * rows),
                          -std::numeric_limits<float>::infinity());
  constexpr std::uint64_t kPool = 4;
  const std::uint64_t past = cells > rows ? (cells - rows) : 0;
  const std::uint64_t pool_stride = std::max<std::uint64_t>(1, cells / topk);
  for (std::uint64_t r = 0; r < rows; ++r) {
    const std::uint64_t limit = std::min(cells, past + r + 1);
    const std::uint64_t max_pool = (limit + kPool - 1) / kPool;
    const std::uint64_t shift = (r * 3) % pool_stride;
    for (std::uint64_t g = 0; g < max_pool; ++g) {
      if ((g % pool_stride == shift) || (g + 1 == max_pool)) {
        const std::uint64_t c0 = g * kPool;
        const std::uint64_t c1 = std::min(limit, c0 + kPool);
        for (std::uint64_t c = c0; c < c1; ++c) mask[(r * cells) + c] = 0.0F;
      }
    }
  }
  return mask;
}

TEST(GlmMlaAttentionGpuTest, Nope512PrefillAndSparseDsaBenchmark) {
  constexpr std::uint64_t kHeads = 64;
  constexpr std::uint64_t kKvLora = 512;
  constexpr std::uint64_t kNope = 256;
  constexpr std::uint64_t kV = 256;
  constexpr std::uint64_t kPer = kNope + kV;
  constexpr std::uint64_t kTopK = 2048;
  constexpr std::uint64_t kKPool = 4;
  constexpr std::uint64_t kCellBytes = kg::MlaFp8CellBytes(kKvLora, 0);
  const float scale = 1.0F / std::sqrt(static_cast<float>(kNope));

  const auto det_vals = [](std::size_t n, float s) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
      v[i] = static_cast<float>(static_cast<int>(i % 97) - 48) * (s / 48.0F);
    }
    return v;
  };

  constexpr std::uint64_t kCells = 8192;
  const std::vector<float> kv_f32 = det_vals(static_cast<std::size_t>(kKvLora * kCells), 0.25F);
  std::vector<std::uint8_t> raw_fp8;
  std::vector<float> deq_fp8;
  EncodeNope512Fp8Cells(kv_f32, kCells, raw_fp8, deq_fp8);
  const std::vector<float> kvb_w =
      det_vals(static_cast<std::size_t>(kKvLora * kHeads * kPer), 0.125F);

  // SparseMaskBuild (EmitIndexerSparseMask at rows=4096, read=8192, kpool=4, topk=2048)
  {
    constexpr std::uint64_t kRows = 4096;
    constexpr std::uint64_t kReadGroups = kCells / kKPool;
    constexpr std::uint64_t kTopGroups = kTopK / kKPool;
    ir::Builder b;
    b.SetOwner(0);
    const auto dummy_state =
        b.State(ir::Dense(format::Encoding::kF32, ir::ShapeOf({16, 1})), {.segment = 0}, "state");
    (void)dummy_state;
    const auto scores =
        b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kReadGroups, kRows})), "scores");
    const auto gmask =
        b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kReadGroups, kRows})), "gmask");
    const auto cm_rows =
        b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kCells, kRows})), "causal");
    const auto best = b.Cont(b.TopK(scores, static_cast<std::uint32_t>(kTopGroups)));
    const ir::TensorDesc bd = b.tensor(best);
    const auto best3 = b.View(best, ir::ShapeOf({kTopGroups, kRows, 1, 1}),
                              {bd.nb[0], bd.nb[1], bd.nb[2], bd.nb[3]}, 0);
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const auto zeros = b.Fill(ir::ShapeOf({1, kTopGroups, kRows, 1}), 0.0F, format::Encoding::kF16);
    const auto all = b.Fill(ir::ShapeOf({kReadGroups, kRows}), neg_inf, format::Encoding::kF16);
    const ir::TensorDesc ad = b.tensor(all);
    const auto all4 = b.View(all, ir::ShapeOf({1, kReadGroups, kRows, 1}),
                             {ad.nb[0], ad.nb[0], ad.nb[1], ad.nb[2]}, 0);
    const auto masked = b.CacheStore(all4, zeros, best3);
    const ir::TensorDesc md = b.tensor(masked);
    const auto group_rows = b.View(masked, ir::ShapeOf({kReadGroups, kRows, 1, 1}),
                                   {md.nb[0], md.nb[2], md.nb[3], md.nb[3]}, 0);
    const auto group_sel = b.Add(group_rows, gmask);
    const auto g3 = b.Convert(b.Reshape(group_sel, ir::ShapeOf({1, kReadGroups, kRows, 1})),
                              format::Encoding::kF32);
    const auto rep = b.Convert(b.Repeat(g3, ir::ShapeOf({kKPool, kReadGroups, kRows, 1})),
                               format::Encoding::kF16);
    const auto tok = b.Reshape(rep, ir::ShapeOf({kCells, kRows}));
    b.Output(b.Add(tok, cm_rows));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    Bindings bind;
    bind.values.emplace_back(scores, det_vals(static_cast<std::size_t>(kReadGroups * kRows), 1.0F));
    bind.values.emplace_back(
        gmask, std::vector<float>(static_cast<std::size_t>(kReadGroups * kRows), 0.0F));
    bind.values.emplace_back(cm_rows, MakeNopeMask(kRows, kCells, false));
    std::set<std::string> impls;
    const auto ms = TimeOnGpu(*graph, bind, 2, 3, &impls);
    ASSERT_TRUE(ms) << ms.error();
    std::printf("Bench EmitIndexerSparseMask T=4096 KV=8192 kpool=4: %.3f ms\n", *ms);
  }

  for (const std::uint64_t rows : {std::uint64_t{4096}, std::uint64_t{8192}}) {
    const std::vector<float> q_expanded =
        det_vals(static_cast<std::size_t>(kNope * kHeads * rows), 0.35F);
    const std::vector<float> sparse_mask = MakeKpool4SparseMask(rows, kCells, kTopK);
    const std::vector<float> causal_mask = MakeNopeMask(rows, kCells, false);

    // 1. Current 4-group (group=16) F32 kvb -> Cont -> Convert -> FA2 at T=4096 (baseline)
    if (rows == 4096) {
      constexpr std::uint64_t kGroup = 16;
      constexpr std::uint64_t kEl = 4;
      ir::Builder b;
      b.SetOwner(0);
      format::TensorFormat state_fmt =
          ir::Dense(format::Encoding::kF8E4M3, ir::ShapeOf({kCellBytes, kCells, 1, 1}));
      state_fmt.params.mla_fp8_split = true;
      const auto cache = b.State(state_fmt, {.segment = 0}, "cache_fp8");
      const auto kv_b =
          b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kKvLora, kHeads * kPer})), "kv_b");
      const auto q_full =
          b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kNope, kHeads, rows, 1})), "q");
      const auto mask =
          b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kCells, rows})), "mask");
      const auto cache_f16 =
          b.Convert(b.View(cache, ir::ShapeOf({kKvLora, kCells}),
                           {1, kCellBytes, kCellBytes * kCells, kCellBytes * kCells}, 0),
                    format::Encoding::kF16);
      const auto latent =
          b.Convert(b.View(cache_f16, ir::ShapeOf({kKvLora, kCells}), {2, kKvLora * 2, 0, 0}, 0),
                    format::Encoding::kF32);
      const ir::TensorDesc kvbd = b.tensor(kv_b);
      const ir::TensorDesc qd = b.tensor(q_full);
      std::vector<ir::TensorId> parts;
      for (std::uint64_t h0 = 0; h0 < kHeads; h0 += kGroup) {
        const format::Shape w_sh = ir::ShapeOf({kKvLora, kGroup * kPer});
        const auto wg = b.View(kv_b, w_sh, {kvbd.nb[0], kvbd.nb[1], kvbd.nb[1] * w_sh.ne[1], 0},
                               h0 * kPer * kvbd.nb[1]);
        const auto kvb = b.MatMul(wg, latent);
        const std::array<std::uint64_t, format::kMaxDims> nb{kEl, kPer * kEl, kGroup * kPer * kEl,
                                                             kGroup * kPer * kEl * kCells};
        const auto k = b.Cont(b.View(kvb, ir::ShapeOf({kNope, kGroup, kCells, 1}), nb, 0));
        const auto v = b.Cont(b.View(kvb, ir::ShapeOf({kV, kGroup, kCells, 1}), nb, kNope * kEl));
        const auto keys = b.Permute(b.Convert(k, format::Encoding::kF16), {0, 2, 1, 3});
        const auto values = b.Permute(b.Convert(v, format::Encoding::kF16), {0, 2, 1, 3});
        const auto qv = b.View(q_full, ir::ShapeOf({kNope, kGroup, rows, 1}),
                               {qd.nb[0], qd.nb[1], qd.nb[2], qd.nb[2] * rows}, h0 * qd.nb[1]);
        const auto queries = b.Permute(qv, {0, 2, 1, 3});
        parts.push_back(b.Attention(queries, keys, values, mask, {},
                                    {.scale = scale, .accumulate = ir::Accumulate::kF32}));
      }
      auto joined = parts.front();
      for (std::size_t i = 1; i < parts.size(); ++i) joined = b.Concat(joined, parts[i], 0);
      b.Output(joined);
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;
      Bindings bind;
      bind.values.emplace_back(kv_b, kvb_w);
      bind.values.emplace_back(q_full, q_expanded);
      bind.values.emplace_back(mask, sparse_mask);
      bind.raw_state.emplace_back(cache, raw_fp8);
      std::set<std::string> impls;
      const auto ms = TimeOnGpu(*graph, bind, 2, 3, &impls);
      ASSERT_TRUE(ms) << ms.error();
      std::printf("Bench Expanded 4G (group=16, F32->F16) T=%lu KV=8192 sparse2048: %.3f ms\n",
                  static_cast<unsigned long>(rows), *ms);
    }

    // 2. 1-group (group=64) Zero-Copy F16 kvb + Wave37B F16Q FA2 (sparse2048 & causal)
    for (const bool is_sparse : {true, false}) {
      ir::Builder b;
      b.SetOwner(0);
      format::TensorFormat state_fmt =
          ir::Dense(format::Encoding::kF8E4M3, ir::ShapeOf({kCellBytes, kCells, 1, 1}));
      state_fmt.params.mla_fp8_split = true;
      const auto cache = b.State(state_fmt, {.segment = 0}, "cache_fp8");
      const auto kv_b =
          b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kKvLora, kHeads * kPer})), "kv_b");
      const auto q_in = b.Input(
          ir::Dense(format::Encoding::kF16, ir::ShapeOf({kNope, kHeads, rows, 1})), "q_f16");
      const auto mask =
          b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kCells, rows})), "mask");
      const auto latent_f16 =
          b.Convert(b.View(cache, ir::ShapeOf({kKvLora, kCells}),
                           {1, kCellBytes, kCellBytes * kCells, kCellBytes * kCells}, 0),
                    format::Encoding::kF16);
      ir::TensorDesc f16_req;
      f16_req.format.encoding = format::Encoding::kF16;
      f16_req.format.layout = format::Layout::kDense;
      const auto kvb_f16 = b.Emit(ir::Primitive(ir::Op::kMatMul), ir::ToBytes(ir::ProductParams{}),
                                  std::array{kv_b, latent_f16}, std::span(&f16_req, 1))[0];
      constexpr std::uint64_t kH16 = 2;
      const std::array<std::uint64_t, format::kMaxDims> nb{kH16, kPer * kH16, kHeads * kPer * kH16,
                                                           kHeads * kPer * kH16 * kCells};
      const auto keys =
          b.Permute(b.View(kvb_f16, ir::ShapeOf({kNope, kHeads, kCells, 1}), nb, 0), {0, 2, 1, 3});
      const auto values = b.Permute(
          b.View(kvb_f16, ir::ShapeOf({kV, kHeads, kCells, 1}), nb, kNope * kH16), {0, 2, 1, 3});
      const auto queries = b.Permute(q_in, {0, 2, 1, 3});
      b.Output(b.Attention(queries, keys, values, mask, {},
                           {.scale = scale, .accumulate = ir::Accumulate::kF32}));
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;
      Bindings bind;
      bind.values.emplace_back(kv_b, kvb_w);
      bind.values.emplace_back(q_in, q_expanded);
      bind.values.emplace_back(mask, is_sparse ? sparse_mask : causal_mask);
      bind.raw_state.emplace_back(cache, raw_fp8);
      std::set<std::string> impls;
      const auto ms = TimeOnGpu(*graph, bind, 2, 3, &impls);
      ASSERT_TRUE(ms) << ms.error();
      std::printf("Bench Expanded 1G ZeroCopy F16 T=%lu KV=8192 %s: %.3f ms (fa2=%d)\n",
                  static_cast<unsigned long>(rows), is_sparse ? "sparse2048" : "causal    ", *ms,
                  impls.contains(std::string(kg::kFlashAttnFa2Name)) ? 1 : 0);
    }

    // 3. Absorbed D=512/512 FP8 MlaMmaSplitKernel at T=4096, KV=8192, sparse2048
    if (rows == 4096) {
      ir::Builder b;
      b.SetOwner(0);
      const auto q =
          b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kKvLora, rows, kHeads})), "q");
      format::TensorFormat state_fmt =
          ir::Dense(format::Encoding::kF8E4M3, ir::ShapeOf({kCellBytes, kCells, 1, 1}));
      state_fmt.params.mla_fp8_split = true;
      const auto cache = b.State(state_fmt, {.segment = 0}, "cache_fp8");
      const auto mask =
          b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kCells, rows})), "mask");
      const auto k = b.Permute(b.View(cache, ir::ShapeOf({kKvLora, 1, kCells, 1}),
                                      {1, kKvLora, kCellBytes, kCellBytes * kCells}, 0),
                               {0, 2, 1, 3});
      const auto v = b.Permute(b.View(cache, ir::ShapeOf({kKvLora, 1, kCells, 1}),
                                      {1, kKvLora, kCellBytes, kCellBytes * kCells}, 0),
                               {0, 2, 1, 3});
      b.Output(b.Attention(q, k, v, mask, {},
                           {.scale = 1.0F / std::sqrt(static_cast<float>(kKvLora)),
                            .accumulate = ir::Accumulate::kF32}));
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;
      Bindings bind;
      bind.values.emplace_back(q,
                               det_vals(static_cast<std::size_t>(kKvLora * rows * kHeads), 0.35F));
      bind.values.emplace_back(mask, sparse_mask);
      bind.raw_state.emplace_back(cache, raw_fp8);
      std::set<std::string> impls;
      const auto ms = TimeOnGpu(*graph, bind, 2, 3, &impls);
      ASSERT_TRUE(ms) << ms.error();
      std::printf("Bench Absorbed D512/512 FP8 T=4096 KV=8192 sparse2048: %.3f ms\n", *ms);
    }

    // 4. Full Absorbed Sparse Layer (W_kb + D512/512 FP8 + W_vb) at T=4096/8192, KV=8192
    {
      ir::Builder b;
      b.SetOwner(0);
      const auto q_nope =
          b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kNope, kHeads, rows, 1})), "q");
      const auto w_kb = b.Input(
          ir::Dense(format::Encoding::kF16, ir::ShapeOf({kNope, kKvLora, kHeads, 1})), "w_kb");
      const auto w_vb =
          b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kKvLora, kV, kHeads, 1})), "w_vb");
      format::TensorFormat state_fmt =
          ir::Dense(format::Encoding::kF8E4M3, ir::ShapeOf({kCellBytes, kCells, 1, 1}));
      state_fmt.params.mla_fp8_split = true;
      const auto cache = b.State(state_fmt, {.segment = 0}, "cache_fp8");
      const auto mask =
          b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kCells, rows})), "mask");
      const auto q_abs = b.MatMul(w_kb, b.Permute(q_nope, {0, 2, 1, 3}));
      const auto q_lat = b.Cont(b.Permute(q_abs, {0, 2, 1, 3}));
      const auto k = b.Permute(b.View(cache, ir::ShapeOf({kKvLora, 1, kCells, 1}),
                                      {1, kKvLora, kCellBytes, kCellBytes * kCells}, 0),
                               {0, 2, 1, 3});
      const auto v = b.Permute(b.View(cache, ir::ShapeOf({kKvLora, 1, kCells, 1}),
                                      {1, kKvLora, kCellBytes, kCellBytes * kCells}, 0),
                               {0, 2, 1, 3});
      const auto queries = b.Permute(q_lat, {0, 2, 1, 3});
      const auto att = b.Attention(queries, k, v, mask, {},
                                   {.scale = 1.0F / std::sqrt(static_cast<float>(kKvLora)),
                                    .accumulate = ir::Accumulate::kF32});
      const auto att_4d = b.Reshape(att, ir::ShapeOf({kKvLora, kHeads, rows, 1}));
      const auto v_out = b.MatMul(w_vb, b.Permute(att_4d, {0, 2, 1, 3}));
      b.Output(b.Reshape(b.Cont(b.Permute(v_out, {0, 2, 1, 3})), ir::ShapeOf({kV * kHeads, rows})));
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;
      Bindings bind;
      bind.values.emplace_back(q_nope, q_expanded);
      bind.values.emplace_back(
          w_kb, det_vals(static_cast<std::size_t>(kNope * kKvLora * kHeads), 0.125F));
      bind.values.emplace_back(w_vb,
                               det_vals(static_cast<std::size_t>(kKvLora * kV * kHeads), 0.125F));
      bind.values.emplace_back(mask, sparse_mask);
      bind.raw_state.emplace_back(cache, raw_fp8);
      std::set<std::string> impls;
      const auto ms = TimeOnGpu(*graph, bind, 2, 3, &impls);
      ASSERT_TRUE(ms) << ms.error();
      std::printf(
          "Bench Full Absorbed Sparse Layer (W_kb+D512+W_vb) T=%lu KV=8192 sparse2048: %.3f ms\n",
          static_cast<unsigned long>(rows), *ms);
    }

    // 5. Fast Absorbed Sparse Layer (merged kv_b, F16 Convert->Permute, no-Cont q_abs, compacted
    // D512)
    {
      ir::Builder b;
      b.SetOwner(0);
      const auto q_nope =
          b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kNope, kHeads, rows, 1})), "q");
      const auto kv_b =
          b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kKvLora, kHeads * kPer})), "kv_b");
      format::TensorFormat state_fmt =
          ir::Dense(format::Encoding::kF8E4M3, ir::ShapeOf({kCellBytes, kCells, 1, 1}));
      state_fmt.params.mla_fp8_split = true;
      const auto cache = b.State(state_fmt, {.segment = 0}, "cache_fp8");
      const auto mask =
          b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kCells, rows})), "mask");
      const std::uint64_t el16 = 2;
      const std::uint64_t row_bytes = kKvLora * el16;
      const std::uint64_t head_bytes = kPer * row_bytes;
      const std::uint64_t total_bytes = kHeads * head_bytes;
      const auto merged_kb_t = b.View(kv_b, ir::ShapeOf({kKvLora, kNope, kHeads, 1}),
                                      {el16, row_bytes, head_bytes, total_bytes}, 0);
      const auto w_vb = b.View(kv_b, ir::ShapeOf({kKvLora, kV, kHeads, 1}),
                               {el16, row_bytes, head_bytes, total_bytes}, kNope * row_bytes);
      const auto q_nope_f16 = b.Convert(q_nope, format::Encoding::kF16);
      const auto kb_mat = b.Cont(b.Permute(merged_kb_t, {1, 0, 2, 3}));
      const auto q_abs = b.MatMul(kb_mat, b.Permute(q_nope_f16, {0, 2, 1, 3}));
      const auto q_lat = b.Permute(q_abs, {0, 2, 1, 3});
      const auto k = b.Permute(b.View(cache, ir::ShapeOf({kKvLora, 1, kCells, 1}),
                                      {1, kKvLora, kCellBytes, kCellBytes * kCells}, 0),
                               {0, 2, 1, 3});
      const auto v = b.Permute(b.View(cache, ir::ShapeOf({kKvLora, 1, kCells, 1}),
                                      {1, kKvLora, kCellBytes, kCellBytes * kCells}, 0),
                               {0, 2, 1, 3});
      const auto queries = b.Permute(q_lat, {0, 2, 1, 3});
      const auto att = b.Attention(queries, k, v, mask, {},
                                   {.scale = 1.0F / std::sqrt(static_cast<float>(kKvLora)),
                                    .accumulate = ir::Accumulate::kF32});
      const auto att_4d = b.Reshape(att, ir::ShapeOf({kKvLora, kHeads, rows, 1}));
      const auto att_f16 = b.Convert(att_4d, format::Encoding::kF16);
      const auto v_out = b.MatMul(w_vb, b.Permute(att_f16, {0, 2, 1, 3}));
      b.Output(b.Reshape(b.Cont(b.Permute(v_out, {0, 2, 1, 3})), ir::ShapeOf({kV * kHeads, rows})));
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;
      Bindings bind;
      bind.values.emplace_back(q_nope, q_expanded);
      bind.values.emplace_back(kv_b, kvb_w);
      bind.values.emplace_back(mask, sparse_mask);
      bind.raw_state.emplace_back(cache, raw_fp8);
      std::set<std::string> impls;
      const auto ms = TimeOnGpu(*graph, bind, 2, 3, &impls);
      ASSERT_TRUE(ms) << ms.error();
      std::printf(
          "Bench Fast Absorbed Sparse Layer (F16+NoCont+D512) T=%lu KV=8192 sparse2048: %.3f ms\n",
          static_cast<unsigned long>(rows), *ms);
    }
  }
}

TEST(GlmMlaAttentionGpuTest, Nope512ZeroCopyF16ExpandedComponentAndExecution) {
  namespace cp = llmp::components;
  namespace sp = llmp::spec;
  auto& gpu = Gpu::Instance();

  constexpr std::uint64_t kHeads = 64;
  constexpr std::uint64_t kKvLora = 512;
  constexpr std::uint64_t kNope = 256;
  constexpr std::uint64_t kV = 256;
  constexpr std::uint64_t kPer = kNope + kV;

  const auto plan_component = [&](std::uint64_t rows, std::uint64_t past, std::uint64_t read,
                                  bool indexer, std::uint64_t topk, std::set<std::string>& impls,
                                  std::size_t& attn_nodes,
                                  format::Encoding kvb_enc = format::Encoding::kF16) {
    impls.clear();
    attn_nodes = 0;
    const auto p_val = [](std::string name, auto val) {
      return sp::Param{.name = std::move(name), .value = val};
    };
    std::vector<sp::Param> params{
        p_val("cache", std::string("latent")),
        p_val("eps", 1e-5),
        p_val("heads", static_cast<std::int64_t>(kHeads)),
        p_val("kv_encoding", std::string("fp8")),
        p_val("kv_lora_rank", static_cast<std::int64_t>(kKvLora)),
        p_val("nope", true),
        p_val("placement", std::string("pre")),
        p_val("q_lora_rank", static_cast<std::int64_t>(64)),
        p_val("qk_nope_dim", static_cast<std::int64_t>(kNope)),
        p_val("qk_rope_dim", std::int64_t{0}),
        p_val("split_kv_b", false),
        p_val("v_dim", static_cast<std::int64_t>(kV)),
    };
    if (indexer) {
      params.push_back(p_val("index_dim", std::int64_t{64}));
      params.push_back(p_val("index_kpool", std::int64_t{4}));
      params.push_back(p_val("index_heads", std::int64_t{4}));
      params.push_back(p_val("index_select_tail", true));
      params.push_back(p_val("index_topk", static_cast<std::int64_t>(topk)));
      params.push_back(p_val("indexer", true));
    }
    std::sort(params.begin(), params.end(),
              [](const sp::Param& a, const sp::Param& b) { return a.name < b.name; });
    const sp::ComponentRef cref{.kind = "attention.mla", .version = 1, .params = std::move(params)};
    const cp::StageFacts facts{.width = 64, .context = 8192};
    auto in = cp::MakeInstance(cref, facts, cp::Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    const auto shapes = in->def->shapes(*in);
    ASSERT_TRUE(shapes.has_value()) << shapes.error();
    std::vector<format::TensorFormat> formats(in->def->roles.size(),
                                              ir::Dense(format::Encoding::kF32, ir::ShapeOf({1})));
    for (const cp::RoleShape& r : *shapes) {
      const auto enc = in->def->roles[r.role].name == "kv_b" ? kvb_enc : format::Encoding::kF32;
      formats[r.role] = ir::Dense(enc, format::Shape{.ne = r.ne, .rank = r.rank});
    }
    const planner::StepShape shape{
        .segments = {planner::Segment{.slot = 0,
                                      .rows = static_cast<std::uint32_t>(rows),
                                      .past = static_cast<std::uint32_t>(past),
                                      .read_cells = static_cast<std::uint32_t>(read),
                                      .outputs = static_cast<std::uint32_t>(rows)}}};
    const model::StateContract contract = in->def->state(*in);
    const std::vector<std::uint64_t> cells(contract.tensors.size(), 8192);
    const cp::ComponentInputs ci{.mla_prefill = cp::MlaPrefill::kMeasured,
                                 .device_arch = gpu.arch()};
    auto built = cp::BuildComponent(*in, shape, formats, cells, ci);
    ASSERT_TRUE(built.has_value()) << built.error();
    std::vector<ir::TensorId> staged;
    for (cp::StepInput& si : built->step.inputs) {
      if (si.kind == cp::InputKind::kStream) si.kind = cp::InputKind::kFeatures;
      if (si.kind != cp::InputKind::kCellPositions) staged.push_back(si.tensor);
    }
    auto plan = pl::Plan(built->step.graph.Clone(), gpu.registry(),
                         {.device_class = gpu.device_class(), .arch = gpu.arch()}, pl::Policy{},
                         {.staged = staged,
                          .written = kg::WrittenBytes,
                          .within = kg::WithinRoot,
                          .shape = &shape,
                          .activation_alignment = 256,
                          .alignment_staged = staged});
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    kn::Addresses addrs;
    addrs.weight = [](const ir::WeightRef& w, format::PartRole) {
      return (std::uint64_t{1} << 40) + (static_cast<std::uint64_t>(w.role + 1) << 30);
    };
    addrs.weight_rows = [](const ir::WeightRef&) { return 0ULL; };
    addrs.state = [](const ir::StateRef& s) {
      return (std::uint64_t{2} << 40) + (static_cast<std::uint64_t>(s.segment + 1) << 32) +
             (static_cast<std::uint64_t>(s.tensor + 1) << 28);
    };
    addrs.save = [](std::uint32_t, std::uint16_t, std::string_view, std::uint8_t) { return 0ULL; };
    addrs.save_rows = 0;
    addrs.activations = 0;
    addrs.activation_bytes = 0;
    addrs.activation_alignment = 256;
    addrs.state_alignment = [](const ir::StateRef&) { return 256ULL; };
    addrs.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256ULL; };
    const auto choices = kg::DeviceChoicesOf(gpu.launch());
    auto measured =
        kg::LowerStep({*plan, built->step, shape, addrs, 8192}, gpu.registry(), choices);
    ASSERT_TRUE(measured.has_value()) << measured.error().detail;
    addrs.activations = std::uint64_t{3} << 40;
    addrs.activation_bytes = std::max<std::uint64_t>(
        std::max<std::uint64_t>(plan->placement.extent, measured->extent), 256ULL);
    auto lowered = kg::LowerStep({*plan, built->step, shape, addrs, 8192}, gpu.registry(), choices);
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
    for (const auto& step : lowered->plan.steps) {
      impls.insert(std::string(step.implementation));
      if (step.operation == ir::Primitive(ir::Op::kAttention)) ++attn_nodes;
    }
  };

  // 1. Verify AttentionMla component + planner chooses 1-group Zero-Copy F16 FA2 at T=512, KV=512,
  //    and BF16 merged-kv_b cleanly plans & lowers via the supported F32->F16 path.
  {
    std::set<std::string> impls;
    std::size_t attn_nodes = 0;
    plan_component(512, 0, 512, false, 0, impls, attn_nodes);
    if (HasFatalFailure()) return;
    EXPECT_EQ(attn_nodes, 1U);
    EXPECT_TRUE(impls.contains(std::string(kg::kFlashAttnFa2Name)));
    EXPECT_TRUE(impls.contains("llmp.gemm.bf16"));

    std::set<std::string> bf16_impls;
    std::size_t bf16_attn = 0;
    plan_component(512, 0, 512, false, 0, bf16_impls, bf16_attn, format::Encoding::kBF16);
    if (HasFatalFailure()) return;
    EXPECT_GE(bf16_attn, 1U);
    EXPECT_TRUE(bf16_impls.contains(std::string(kg::kFlashAttnFa2Name)));
    EXPECT_TRUE(bf16_impls.contains("ggml.mul_mat.cublas"));
  }

  // 2. Execute Zero-Copy F16 Expanded path on GPU and check numerical accuracy against FP64.
  {
    constexpr std::uint64_t kRows = 128;
    constexpr std::uint64_t kCells = 512;
    constexpr std::uint64_t kCellBytes = kg::MlaFp8CellBytes(kKvLora, 0);
    const float scale = 1.0F / std::sqrt(static_cast<float>(kNope));
    const auto det_vals = [](std::size_t n, float s) {
      std::vector<float> v(n);
      for (std::size_t i = 0; i < n; ++i) {
        v[i] = static_cast<float>(static_cast<int>(i % 89) - 44) * (s / 44.0F);
      }
      return v;
    };
    const std::vector<float> kv_f32 = det_vals(static_cast<std::size_t>(kKvLora * kCells), 0.25F);
    std::vector<std::uint8_t> raw_fp8;
    std::vector<float> deq_fp8;
    EncodeNope512Fp8Cells(kv_f32, kCells, raw_fp8, deq_fp8);
    const std::vector<float> kvb_w =
        det_vals(static_cast<std::size_t>(kKvLora * kHeads * kPer), 0.125F);
    const std::vector<float> q_f32 =
        det_vals(static_cast<std::size_t>(kNope * kHeads * kRows), 0.3F);
    const std::vector<float> mask = MakeNopeMask(kRows, kCells, false);

    ir::Builder b;
    b.SetOwner(0);
    format::TensorFormat state_fmt =
        ir::Dense(format::Encoding::kF8E4M3, ir::ShapeOf({kCellBytes, kCells, 1, 1}));
    state_fmt.params.mla_fp8_split = true;
    const auto cache = b.State(state_fmt, {.segment = 0}, "cache_fp8");
    const auto kv_b =
        b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kKvLora, kHeads * kPer})), "kv_b");
    const auto q_in =
        b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kNope, kHeads, kRows, 1})), "q_f32");
    const auto mask_in =
        b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kCells, kRows})), "mask");
    const auto latent_f16 =
        b.Convert(b.View(cache, ir::ShapeOf({kKvLora, kCells}),
                         {1, kCellBytes, kCellBytes * kCells, kCellBytes * kCells}, 0),
                  format::Encoding::kF16);
    ir::TensorDesc f16_req;
    f16_req.format.encoding = format::Encoding::kF16;
    f16_req.format.layout = format::Layout::kDense;
    const auto kvb_f16 = b.Emit(ir::Primitive(ir::Op::kMatMul), ir::ToBytes(ir::ProductParams{}),
                                std::array{kv_b, latent_f16}, std::span(&f16_req, 1))[0];
    constexpr std::uint64_t kH16 = 2;
    const std::array<std::uint64_t, format::kMaxDims> nb{kH16, kPer * kH16, kHeads * kPer * kH16,
                                                         kHeads * kPer * kH16 * kCells};
    const auto keys =
        b.Permute(b.View(kvb_f16, ir::ShapeOf({kNope, kHeads, kCells, 1}), nb, 0), {0, 2, 1, 3});
    const auto values = b.Permute(
        b.View(kvb_f16, ir::ShapeOf({kV, kHeads, kCells, 1}), nb, kNope * kH16), {0, 2, 1, 3});
    const auto q_f16 = b.Convert(q_in, format::Encoding::kF16);
    const auto queries = b.Permute(q_f16, {0, 2, 1, 3});
    b.Output(b.Attention(queries, keys, values, mask_in, {},
                         {.scale = scale, .accumulate = ir::Accumulate::kF32}));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;

    Bindings bind;
    bind.values.emplace_back(kv_b, kvb_w);
    bind.values.emplace_back(q_in, q_f32);
    bind.values.emplace_back(mask_in, mask);
    bind.raw_state.emplace_back(cache, raw_fp8);
    const auto ran = RunOnGpu(*graph, bind);
    ASSERT_TRUE(ran) << ran.error();
    EXPECT_TRUE(ran->implementations.contains(std::string(kg::kFlashAttnFa2Name)));
    EXPECT_TRUE(ran->implementations.contains("llmp.gemm.bf16"));

    // Independent FP64 reference over dequantized FP8 latents * kv_b -> K, V -> attention.
    std::vector<double> k_exp(static_cast<std::size_t>(kNope * kHeads * kCells), 0.0);
    std::vector<double> v_exp(static_cast<std::size_t>(kV * kHeads * kCells), 0.0);
    for (std::uint64_t c = 0; c < kCells; ++c) {
      const float* lat = deq_fp8.data() + (c * kKvLora);
      for (std::uint64_t h = 0; h < kHeads; ++h) {
        const std::uint64_t w_base = (h * kPer) * kKvLora;
        for (std::uint64_t d = 0; d < kNope; ++d) {
          double acc = 0.0;
          const float* wr = kvb_w.data() + w_base + (d * kKvLora);
          for (std::uint64_t j = 0; j < kKvLora; ++j) {
            acc += static_cast<double>(wr[j]) * static_cast<double>(lat[j]);
          }
          k_exp[((c * kHeads + h) * kNope) + d] = acc;
        }
        for (std::uint64_t d = 0; d < kV; ++d) {
          double acc = 0.0;
          const float* wr = kvb_w.data() + w_base + ((kNope + d) * kKvLora);
          for (std::uint64_t j = 0; j < kKvLora; ++j) {
            acc += static_cast<double>(wr[j]) * static_cast<double>(lat[j]);
          }
          v_exp[((c * kHeads + h) * kV) + d] = acc;
        }
      }
    }
    std::vector<double> want(static_cast<std::size_t>(kV * kHeads * kRows), 0.0);
    std::vector<double> scores(static_cast<std::size_t>(kCells));
    for (std::uint64_t r = 0; r < kRows; ++r) {
      for (std::uint64_t h = 0; h < kHeads; ++h) {
        const float* qr = q_f32.data() + ((r * kHeads + h) * kNope);
        double mx = -std::numeric_limits<double>::infinity();
        for (std::uint64_t c = 0; c < kCells; ++c) {
          const float mb = mask[(r * kCells) + c];
          if (std::isinf(mb) && mb < 0.0F) {
            scores[c] = -std::numeric_limits<double>::infinity();
            continue;
          }
          double dot = 0.0;
          const double* kr = k_exp.data() + ((c * kHeads + h) * kNope);
          for (std::uint64_t d = 0; d < kNope; ++d) dot += static_cast<double>(qr[d]) * kr[d];
          const double s = (dot * static_cast<double>(scale)) + static_cast<double>(mb);
          scores[c] = s;
          mx = std::max(mx, s);
        }
        double denom = 0.0;
        for (std::uint64_t c = 0; c < kCells; ++c) {
          if (scores[c] > -std::numeric_limits<double>::infinity()) {
            scores[c] = std::exp(scores[c] - mx);
            denom += scores[c];
          } else {
            scores[c] = 0.0;
          }
        }
        double* out_r = want.data() + ((r * kHeads + h) * kV);
        if (denom > 0.0) {
          const double inv = 1.0 / denom;
          for (std::uint64_t c = 0; c < kCells; ++c) {
            const double w = scores[c] * inv;
            if (w == 0.0) continue;
            const double* vr = v_exp.data() + ((c * kHeads + h) * kV);
            for (std::uint64_t d = 0; d < kV; ++d) out_r[d] += w * vr[d];
          }
        }
      }
    }
    const double worst = WorstGap(ran->values, want);
    const double nmse = Nmse(ran->values, want);
    std::printf("Nope512 ZeroCopy 1G F16 Expanded T=128 KV=512: worst %.2e nmse %.2e\n", worst,
                nmse);
    EXPECT_LE(worst, 2e-2);
    EXPECT_LE(nmse, 5e-4);
  }

  // 3. Verify sparse DSA routing picks Absorbed Sparse at T=4096/KV=8192 and Expanded 1G at
  // T=8192/KV=8192.
  {
    std::set<std::string> impls_4k;
    std::size_t attn_4k = 0;
    plan_component(4096, 4096, 8192, true, 2048, impls_4k, attn_4k);
    if (HasFatalFailure()) return;
    EXPECT_EQ(attn_4k, 1U);
    EXPECT_TRUE(impls_4k.contains(std::string(kg::kFlashAttnMlaFp8Name)));
    EXPECT_TRUE(impls_4k.contains("llmp.mul_mat_transposed_w"));
    EXPECT_TRUE(impls_4k.contains("ggml.mul_mat.cublas"));
    EXPECT_FALSE(impls_4k.contains(std::string(kg::kFlashAttnFa2Name)));

    std::set<std::string> impls_8k;
    std::size_t attn_8k = 0;
    plan_component(8192, 0, 8192, true, 2048, impls_8k, attn_8k);
    if (HasFatalFailure()) return;
    EXPECT_EQ(attn_8k, 1U);
    EXPECT_TRUE(impls_8k.contains(std::string(kg::kFlashAttnFa2Name)));
    EXPECT_TRUE(impls_8k.contains("llmp.gemm.bf16"));
    EXPECT_FALSE(impls_8k.contains(std::string(kg::kFlashAttnMlaFp8Name)));
  }

  // 4. Execute Fast Absorbed Sparse Layer (F16 Conv->Permute + NoCont q_abs + D512 + W_vb F16
  // direct)
  //    on GPU and match FP64 reference.
  {
    constexpr std::uint64_t kRows = 128;
    constexpr std::uint64_t kCells = 2560;
    constexpr std::uint64_t kTopK = 640;
    constexpr std::uint64_t kCellBytes = kg::MlaFp8CellBytes(kKvLora, 0);
    const float att_scale = 1.0F / std::sqrt(static_cast<float>(kKvLora));
    const auto det_vals = [](std::size_t n, float s) {
      std::vector<float> v(n);
      for (std::size_t i = 0; i < n; ++i) {
        v[i] = static_cast<float>(static_cast<int>(i % 73) - 36) * (s / 36.0F);
      }
      return v;
    };
    const std::vector<float> kv_f32 = det_vals(static_cast<std::size_t>(kKvLora * kCells), 0.25F);
    std::vector<std::uint8_t> raw_fp8;
    std::vector<float> deq_fp8;
    EncodeNope512Fp8Cells(kv_f32, kCells, raw_fp8, deq_fp8);
    const std::vector<float> kvb_w =
        det_vals(static_cast<std::size_t>(kKvLora * kHeads * kPer), 0.125F);
    const std::vector<float> q_nope_vals =
        det_vals(static_cast<std::size_t>(kNope * kHeads * kRows), 0.3F);
    const std::vector<float> sparse_mask = MakeKpool4SparseMask(kRows, kCells, kTopK);

    ir::Builder b;
    b.SetOwner(0);
    const auto q_nope = b.Input(
        ir::Dense(format::Encoding::kF32, ir::ShapeOf({kNope, kHeads, kRows, 1})), "q_nope");
    const auto kv_b =
        b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kKvLora, kHeads * kPer})), "kv_b");
    format::TensorFormat state_fmt =
        ir::Dense(format::Encoding::kF8E4M3, ir::ShapeOf({kCellBytes, kCells, 1, 1}));
    state_fmt.params.mla_fp8_split = true;
    const auto cache = b.State(state_fmt, {.segment = 0}, "cache_fp8");
    const auto mask =
        b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kCells, kRows})), "mask");
    const std::uint64_t el16 = 2;
    const std::uint64_t row_bytes = kKvLora * el16;
    const std::uint64_t head_bytes = kPer * row_bytes;
    const std::uint64_t total_bytes = kHeads * head_bytes;
    const auto merged_kb_t = b.View(kv_b, ir::ShapeOf({kKvLora, kNope, kHeads, 1}),
                                    {el16, row_bytes, head_bytes, total_bytes}, 0);
    const auto w_vb = b.View(kv_b, ir::ShapeOf({kKvLora, kV, kHeads, 1}),
                             {el16, row_bytes, head_bytes, total_bytes}, kNope * row_bytes);
    const auto q_nope_f16 = b.Convert(q_nope, format::Encoding::kF16);
    const auto kb_mat = b.Cont(b.Permute(merged_kb_t, {1, 0, 2, 3}));
    const auto q_abs = b.MatMul(kb_mat, b.Permute(q_nope_f16, {0, 2, 1, 3}));
    const auto q_lat = b.Permute(q_abs, {0, 2, 1, 3});
    const auto k = b.Permute(b.View(cache, ir::ShapeOf({kKvLora, 1, kCells, 1}),
                                    {1, kKvLora, kCellBytes, kCellBytes * kCells}, 0),
                             {0, 2, 1, 3});
    const auto v = b.Permute(b.View(cache, ir::ShapeOf({kKvLora, 1, kCells, 1}),
                                    {1, kKvLora, kCellBytes, kCellBytes * kCells}, 0),
                             {0, 2, 1, 3});
    const auto queries = b.Permute(q_lat, {0, 2, 1, 3});
    const auto att = b.Attention(queries, k, v, mask, {},
                                 {.scale = att_scale, .accumulate = ir::Accumulate::kF32});
    const auto att_4d = b.Reshape(att, ir::ShapeOf({kKvLora, kHeads, kRows, 1}));
    const auto att_f16 = b.Convert(att_4d, format::Encoding::kF16);
    const auto v_out = b.MatMul(w_vb, b.Permute(att_f16, {0, 2, 1, 3}));
    b.Output(b.Reshape(b.Cont(b.Permute(v_out, {0, 2, 1, 3})), ir::ShapeOf({kV * kHeads, kRows})));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;

    Bindings bind;
    bind.values.emplace_back(q_nope, q_nope_vals);
    bind.values.emplace_back(kv_b, kvb_w);
    bind.values.emplace_back(mask, sparse_mask);
    bind.raw_state.emplace_back(cache, raw_fp8);
    const auto ran = RunOnGpu(*graph, bind);
    ASSERT_TRUE(ran) << ran.error();
    EXPECT_TRUE(ran->implementations.contains(std::string(kg::kFlashAttnMlaFp8Name)));
    EXPECT_TRUE(ran->implementations.contains("ggml.mul_mat.cublas"));

    // FP64 reference: q_abs [kKvLora, kRows, kHeads], attention, W_vb [kV, kHeads, kRows].
    std::vector<float> q_abs_f32(static_cast<std::size_t>(kKvLora * kRows * kHeads), 0.0F);
    for (std::uint64_t h = 0; h < kHeads; ++h) {
      const std::uint64_t w_base = (h * kPer) * kKvLora;
      for (std::uint64_t r = 0; r < kRows; ++r) {
        const float* qr = q_nope_vals.data() + ((r * kHeads + h) * kNope);
        for (std::uint64_t j = 0; j < kKvLora; ++j) {
          double acc = 0.0;
          for (std::uint64_t d = 0; d < kNope; ++d) {
            acc +=
                static_cast<double>(kvb_w[w_base + (d * kKvLora) + j]) * static_cast<double>(qr[d]);
          }
          q_abs_f32[(((h * kRows) + r) * kKvLora) + j] = static_cast<float>(acc);
        }
      }
    }
    const std::vector<double> att_ref = RefNope512Attention(
        q_abs_f32, deq_fp8, sparse_mask, kKvLora, kRows, kHeads, kCells, att_scale);
    std::vector<double> want(static_cast<std::size_t>(kV * kHeads * kRows), 0.0);
    for (std::uint64_t r = 0; r < kRows; ++r) {
      for (std::uint64_t h = 0; h < kHeads; ++h) {
        const std::uint64_t w_base = ((h * kPer) + kNope) * kKvLora;
        const double* ar = att_ref.data() + ((r * kHeads + h) * kKvLora);
        double* out_r = want.data() + ((r * kHeads + h) * kV);
        for (std::uint64_t d = 0; d < kV; ++d) {
          double acc = 0.0;
          const float* wr = kvb_w.data() + w_base + (d * kKvLora);
          for (std::uint64_t j = 0; j < kKvLora; ++j) {
            acc += static_cast<double>(wr[j]) * ar[j];
          }
          out_r[d] = acc;
        }
      }
    }
    const double worst = WorstGap(ran->values, want);
    const double nmse = Nmse(ran->values, want);
    std::printf("Nope512 Fast Absorbed Sparse T=128 KV=2560 kpool=4: worst %.2e nmse %.2e\n", worst,
                nmse);
    EXPECT_LE(worst, 2e-2);
    EXPECT_LE(nmse, 5e-4);
  }
}

TEST(GlmMlaAttentionGpuTest, Fa2F16QCapabilityMatchesCheckFlashAttnFa2) {
  auto& gpu = Gpu::Instance();
  const execution::Capability* cap = kg::CapabilityOf(kg::kFlashAttnFa2Name);
  ASSERT_NE(cap, nullptr);
  ASSERT_NE(cap->accepts, nullptr);

  const ir::AttnParams params{.scale = 0.0625F, .accumulate = ir::Accumulate::kF32};
  const ir::ParamBytes param_bytes = ir::ToBytes(params);
  const std::uint32_t arch = gpu.arch();
  const std::uint32_t features = execution::FeaturesForArch(arch);
  const auto make_op = [](std::uint8_t index, format::Encoding enc, std::array<std::uint64_t, 4> ne,
                          std::array<std::uint64_t, 4> nb, std::uint64_t root_align = 16ULL,
                          std::uint64_t offset = 0ULL) {
    return execution::OperandFormat{
        .operand = index,
        .encoding = enc,
        .layout = format::Layout::kDense,
        .ne = ne,
        .memory = execution::OperandMemory{
            .nb = nb, .view_offset = offset, .root_alignment = root_align, .is_view = 1}};
  };

  std::array<execution::OperandFormat, 5> base_ops{
      make_op(0, format::Encoding::kF16, {128, 1, 8, 1}, {2, 256, 256, 256}),
      make_op(1, format::Encoding::kF16, {128, 128, 8, 1}, {2, 256, 32768, 32768}),
      make_op(2, format::Encoding::kF16, {128, 128, 8, 1}, {2, 256, 32768, 32768}),
      make_op(3, format::Encoding::kF16, {128, 1, 1, 1}, {2, 256, 256, 256}),
      make_op(execution::kOutputOperand, format::Encoding::kF32, {128, 8, 1, 1},
              {4, 512, 4096, 4096}),
  };
  execution::CapabilityQuery q{.op = ir::Primitive(ir::Op::kAttention),
                               .operands = base_ops,
                               .rows = 1,
                               .k = 128,
                               .n = 128,
                               .arch = arch,
                               .features = features,
                               .params = param_bytes};
  EXPECT_TRUE(cap->accepts(q));

  // Non-unit inner stride nb[0] != 2 on Q or mask must be rejected (matches CheckFlashAttnFa2).
  {
    auto ops = base_ops;
    ops[0].memory->nb[0] = 4;
    q.operands = ops;
    EXPECT_FALSE(cap->accepts(q));
  }
  {
    auto ops = base_ops;
    ops[3].memory->nb[0] = 4;
    q.operands = ops;
    EXPECT_FALSE(cap->accepts(q));
  }
  // Unaligned stride even when ne[axis] == 1 (AlignedEverywhere requires nb[1..3] % 16 == 0).
  {
    auto ops = base_ops;
    ops[0].memory->nb[1] = 264;
    q.operands = ops;
    EXPECT_FALSE(cap->accepts(q));
  }
  {
    auto ops = base_ops;
    ops[3].memory->nb[1] = 264;
    q.operands = ops;
    EXPECT_FALSE(cap->accepts(q));
  }
  // Sub-16B root alignment must be rejected.
  {
    auto ops = base_ops;
    ops[1].memory->root_alignment = 4;
    q.operands = ops;
    EXPECT_FALSE(cap->accepts(q));
  }
}

}  // namespace
}  // namespace llmp
