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
#include <print>
#include <random>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "checked.h"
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
#include "kernels/ggml/fattn_mla_decode.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/kv_fp8.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/lower.h"
#include "kernels/ggml/tensors.h"
#include "kernels/reference/exec.h"
#include "planner/plan.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"
#include "providers/device_runtime.h"

using llmp::test_support::Checked;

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
    const auto fence = Checked(execution_->Record(stream_));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    FenceState state = FenceState::kPending;
    while ((state = Checked(execution_->Query(fence))) == FenceState::kPending &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    ASSERT_EQ(state, FenceState::kComplete);
    ASSERT_TRUE(execution_->Release(fence).has_value());
  }

 private:
  Gpu() {
    execution_ = Checked(providers::cuda::OpenDeviceExecution(0));
    stream_ = Checked(execution_->CreateStream());
    EXPECT_EQ(cudaMalloc(&pool_, kPoolBytes), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&cublas_memory_, kCublasBytes), cudaSuccess);
    cublas_ =
        Checked(kg::CublasHandle::Create(0, *execution_, stream_,
                                         {.base = reinterpret_cast<std::uintptr_t>(cublas_memory_),
                                          .size = base::Bytes(kCublasBytes)}));
    launch_ = Checked(kg::LaunchContext::Create(
        0, *execution_, stream_,
        {.base = reinterpret_cast<std::uintptr_t>(pool_), .size = base::Bytes(kPoolBytes)},
        cublas_.get()));
    registry_ =
        std::make_unique<ex::Registry>(Checked(ex::Registry::Create(kg::Implementations())));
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
  std::uint64_t plan_scratch = 0;
};
std::expected<Ran, std::string> RunOnGpu(const ir::Graph& graph, const Bindings& bind,
                                         pl::Policy policy = {},
                                         const pl::StepShape* shape = nullptr,
                                         std::span<const components::StepInput> step_inputs = {},
                                         std::uint32_t step_context = 16) {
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
  auto plan = pl::Plan(graph.Clone(), gpu.registry(),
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
  components::StepGraph step_graph{
      std::move(*cloned_step), {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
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
      return kg::LowerStep({*plan, step_graph, step_shape, addresses, step_context}, gpu.registry(),
                           choices);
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
  const auto scratch = kg::PlanScratch(gpu.launch(), lowered->plan);
  if (!scratch) return std::unexpected("scratch: " + scratch.error().detail);
  ran.plan_scratch = *scratch;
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
    b.Output(b.Attention(
        q, k, v, m, {},
        {.scale = 1.0F / std::sqrt(static_cast<float>(c.dk)), .accumulate = ir::Accumulate::kF32}));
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
      const auto cache =
          b.State(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kd, cache_cells})),
                  {.segment = static_cast<std::uint8_t>(o)}, "cache_" + std::to_string(o));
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
    std::printf("MlaKvPrep lora=%u rope=%u owners=%u: worst %.2e nmse %.2e\n", c.kv_lora,
                c.rope_dim, c.owners, WorstGap(planned->values, want), Nmse(planned->values, want));
  }
}

// Multi-owner absorbed MLA decode (`llmp.flash_attn.owner_roots.mla_decode`):
// verifies that planner::Plan automatically rewrites per-owner absorbed MLA
// decode (Op::kAttention + Op::kConcat) into FusedKind::kOwnerAttention and
// matches calling single-owner `ggml.flash_attn_ext.mma_mla` per owner across
// D=320/256, D=576/512, and D=512/512 (non-zero causal outputs, tight FP16 MMA
// numerical parity for owners=2..4 with total_rows-scaled splits, and exact
// bitwise parity for owners=1).
TEST(GlmMlaAttentionGpuTest, MultiOwnerAbsorbedDecodeNumericParityToSingleOwner) {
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
      const std::uint32_t past =
          static_cast<std::uint32_t>(cells > 8 ? cells - 5 - (o % 3) : cells - 1);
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
                             {.segment = static_cast<std::uint8_t>(o)}, "kv_" + std::to_string(o));
      b.SetJoined();
    }

    // Emit per-owner absorbed MLA attention + Reshape + Concat, matching mla.cc.
    ir::TensorId joined{};
    for (std::uint64_t o = 0; o < owners; ++o) {
      b.SetOwner(static_cast<std::uint8_t>(o));
      const std::uint64_t cells = c.kv_cells[o];
      const ir::TensorId q_seg =
          b.Permute(b.View(q_all, ir::ShapeOf({c.kd, c.heads, 1, 1}),
                           {qd.nb[0], qd.nb[1], qd.nb[2], qd.nb[2]}, o * qd.nb[2]),
                    {0, 2, 1, 3});
      const std::uint64_t cell_bytes = c.kd * 2;
      const ir::TensorId k_seg = b.Permute(b.View(cache_ids[o], ir::ShapeOf({c.kd, 1, cells, 1}),
                                                  {2, c.kd * 2, cell_bytes, cell_bytes * cells}, 0),
                                           {0, 2, 1, 3});
      const ir::TensorId v_seg = b.Permute(b.View(cache_ids[o], ir::ShapeOf({c.vd, 1, cells, 1}),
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

    const auto multi =
        RunOnGpu(*graph, bind, {}, &shape, step_inputs, static_cast<std::uint32_t>(max_cap));
    ASSERT_TRUE(multi) << multi.error();
    EXPECT_TRUE(multi->implementations.contains("llmp.flash_attn.owner_roots.mla_decode"))
        << "D=" << c.kd << "/" << c.vd << " H=" << c.heads << " owners=" << owners;
    EXPECT_FALSE(multi->implementations.contains("ggml.flash_attn_ext.mma_mla"));

    if (c.bit_exact_vs_single) {
      pl::Policy no_owner{};
      no_owner.disabled.emplace_back("owner_attention");
      const auto single = RunOnGpu(*graph, bind, no_owner, &shape, step_inputs,
                                   static_cast<std::uint32_t>(max_cap));
      ASSERT_TRUE(single) << single.error();
      EXPECT_TRUE(single->implementations.contains("ggml.flash_attn_ext.mma_mla"));
      ASSERT_EQ(multi->values.size(), single->values.size());
      double dot = 0.0;
      double norm_m = 0.0;
      double norm_s = 0.0;
      double err2 = 0.0;
      double max_abs = 0.0;
      for (std::size_t i = 0; i < multi->values.size(); ++i) {
        const auto vm = static_cast<double>(multi->values[i]);
        const auto vs = static_cast<double>(single->values[i]);
        dot += vm * vs;
        norm_m += vm * vm;
        norm_s += vs * vs;
        const double d = vm - vs;
        err2 += d * d;
        max_abs = std::max(max_abs, std::abs(d));
      }
      const double cos = dot / std::sqrt(norm_m * norm_s);
      const double nmse = err2 / norm_s;
      EXPECT_GT(norm_m, 0.0) << "multi-owner output must not be all zeros";
      EXPECT_GE(cos, 0.999999) << "D=" << c.kd << "/" << c.vd << " H=" << c.heads
                               << " owners=" << owners;
      EXPECT_LE(nmse, 5e-5) << "D=" << c.kd << "/" << c.vd << " H=" << c.heads
                            << " owners=" << owners;
      EXPECT_LE(max_abs, 1e-4) << "D=" << c.kd << "/" << c.vd << " H=" << c.heads
                               << " owners=" << owners;
      std::printf("MultiOwnerMla D=%lu/%lu H=%lu owners=%lu: max_abs=%.3e nmse=%.3e cos=%.10f\n",
                  static_cast<unsigned long>(c.kd), static_cast<unsigned long>(c.vd),
                  static_cast<unsigned long>(c.heads), static_cast<unsigned long>(owners), max_abs,
                  nmse, cos);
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

  // Verify owners == 1 MlaOwners is bitwise identical (0 mismatches) to single-owner Mla
  // across non-zero causal outputs for D=320/256, D=576/512, and D=512/512.
  for (const auto& [kd, vd, heads] :
       {std::array<std::uint64_t, 3>{320, 256, 32}, std::array<std::uint64_t, 3>{576, 512, 20},
        std::array<std::uint64_t, 3>{512, 512, 64}}) {
    constexpr std::uint64_t kCells = 1024;
    const float scale = 1.0F / std::sqrt(static_cast<float>(kd));
    const std::vector<float> q_vals = values(static_cast<std::size_t>(kd * heads), 0.35F);
    const std::vector<float> kv_vals = values(static_cast<std::size_t>(kd * kCells), 0.25F);
    std::vector<float> mask_vals(static_cast<std::size_t>(kCells),
                                 -std::numeric_limits<float>::infinity());
    for (std::uint64_t c = 0; c < kCells - 3; ++c) mask_vals[static_cast<std::size_t>(c)] = 0.0F;

    ir::Builder mb;
    mb.SetJoined();
    const auto q_m =
        mb.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kd, 1, heads, 1})), "q");
    const auto m_m =
        mb.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kCells, 1, 1, 1})), "m");
    mb.SetOwner(0);
    const auto kv_m = mb.State(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kd, 1, kCells, 1})),
                               {.segment = 0}, "kv");
    const std::uint64_t cb = kd * 2;
    const auto k_m =
        mb.Permute(mb.View(kv_m, ir::ShapeOf({kd, 1, kCells, 1}), {2, kd * 2, cb, cb * kCells}, 0),
                   {0, 2, 1, 3});
    const auto v_m =
        mb.Permute(mb.View(kv_m, ir::ShapeOf({vd, 1, kCells, 1}), {2, vd * 2, cb, cb * kCells}, 0),
                   {0, 2, 1, 3});
    mb.SetJoined();
    const ir::TensorId out_m =
        mb.Fused(ir::FusedKind::kOwnerAttention, std::array{q_m, m_m, k_m, v_m},
                 ir::OwnerAttnParams{.attn = {.scale = scale, .accumulate = ir::Accumulate::kF32},
                                     .owners = 1,
                                     .cohort = 1,
                                     .offset = 0})[0];
    mb.Output(mb.Reshape(out_m, ir::ShapeOf({vd * heads, 1})));
    auto mgraph = std::move(mb).Finish();
    ASSERT_TRUE(mgraph) << mgraph.error().detail;

    Bindings mbind;
    mbind.values.emplace_back(q_m, q_vals);
    mbind.values.emplace_back(m_m, mask_vals);
    mbind.values.emplace_back(kv_m, kv_vals);
    const auto multi1 = RunOnGpu(*mgraph, mbind);
    ASSERT_TRUE(multi1) << multi1.error();
    EXPECT_TRUE(multi1->implementations.contains("llmp.flash_attn.owner_roots.mla_decode"));

    ir::Builder sb;
    sb.SetOwner(0);
    const auto q_s = sb.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kd, 1, heads})), "q");
    const auto kv_s =
        sb.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kd, 1, kCells})), "kv");
    const auto m_s = sb.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kCells, 1})), "m");
    const auto k_s = sb.Permute(
        sb.View(kv_s, ir::ShapeOf({kd, 1, kCells}), {2, kd * 2, cb, cb * kCells}, 0), {0, 2, 1, 3});
    const auto v_s = sb.Permute(
        sb.View(kv_s, ir::ShapeOf({vd, 1, kCells}), {2, vd * 2, cb, cb * kCells}, 0), {0, 2, 1, 3});
    sb.Output(
        sb.Attention(q_s, k_s, v_s, m_s, {}, {.scale = scale, .accumulate = ir::Accumulate::kF32}));
    auto sgraph = std::move(sb).Finish();
    ASSERT_TRUE(sgraph) << sgraph.error().detail;

    Bindings sbind;
    sbind.values.emplace_back(q_s, q_vals);
    sbind.values.emplace_back(kv_s, kv_vals);
    sbind.values.emplace_back(m_s, mask_vals);
    const auto single1 = RunOnGpu(*sgraph, sbind);
    ASSERT_TRUE(single1) << single1.error();
    EXPECT_TRUE(single1->implementations.contains("ggml.flash_attn_ext.mma_mla"));

    ASSERT_EQ(multi1->values.size(), single1->values.size());
    double norm1 = 0.0;
    std::size_t mismatches1 = 0;
    for (std::size_t i = 0; i < multi1->values.size(); ++i) {
      norm1 += static_cast<double>(multi1->values[i]) * static_cast<double>(multi1->values[i]);
      std::uint32_t a = 0;
      std::uint32_t b_bits = 0;
      std::memcpy(&a, &multi1->values[i], sizeof(a));
      std::memcpy(&b_bits, &single1->values[i], sizeof(b_bits));
      if (a != b_bits) ++mismatches1;
    }
    EXPECT_GT(norm1, 0.0);
    EXPECT_EQ(mismatches1, 0U) << "owners=1 D=" << kd << "/" << vd;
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
  auto plan = pl::Plan(graph.Clone(), gpu.registry(),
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
  components::StepGraph step_graph{
      std::move(*cloned_step), {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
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
        const auto k = b.Permute(b.View(cache, ir::ShapeOf({kD, 1, cells}),
                                        {2, kD * 2, cell_bytes, cell_bytes * cells}, 0),
                                 {0, 2, 1, 3});
        const auto v = b.Permute(b.View(cache, ir::ShapeOf({kD, 1, cells}),
                                        {2, kD * 2, cell_bytes, cell_bytes * cells}, 0),
                                 {0, 2, 1, 3});
        const auto att =
            b.Attention(q, k, v, m, {}, {.scale = scale, .accumulate = ir::Accumulate::kF32});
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
        const auto k = b.Permute(b.View(cache, ir::ShapeOf({kD, 1, cells, 1}),
                                        {1, kD, kCellBytes, kCellBytes * cells}, 0),
                                 {0, 2, 1, 3});
        const auto v = b.Permute(b.View(cache, ir::ShapeOf({kD, 1, cells, 1}),
                                        {1, kD, kCellBytes, kCellBytes * cells}, 0),
                                 {0, 2, 1, 3});
        const auto att =
            b.Attention(q, k, v, m, {}, {.scale = scale, .accumulate = ir::Accumulate::kF32});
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

    // 6. Fast Absorbed Sparse Layer (decode_to_f16 + F16 Ldsm4/Ldsm4T D512)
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
      const auto latents = b.Convert(b.View(cache, ir::ShapeOf({kKvLora, 1, kCells}),
                                            {1, kCellBytes, kCellBytes, kCellBytes * kCells}, 0),
                                     format::Encoding::kF16);
      const auto k = b.Permute(latents, {0, 2, 1, 3});
      const auto v = b.Permute(latents, {0, 2, 1, 3});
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
          "Bench Fast Absorbed Sparse Layer (decode_to_f16+F16 Ldsm4) T=%lu KV=8192 sparse2048: "
          "%.3f ms (mma_mla=%d decode=%d)\n",
          static_cast<unsigned long>(rows), *ms,
          impls.contains("ggml.flash_attn_ext.mma_mla") ? 1 : 0,
          impls.contains("llmp.mla.kv_decode_fp8_f16") ? 1 : 0);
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
                                  format::Encoding kvb_enc = format::Encoding::kF16,
                                  std::string_view kv_encoding = "fp8") {
    impls.clear();
    attn_nodes = 0;
    const std::uint64_t ctx = std::max<std::uint64_t>(8192, read);
    const auto p_val = [](std::string name, auto val) {
      return sp::Param{.name = std::move(name), .value = val};
    };
    std::vector<sp::Param> params{
        p_val("cache", std::string("latent")),
        p_val("eps", 1e-5),
        p_val("heads", static_cast<std::int64_t>(kHeads)),
        p_val("kv_encoding", std::string(kv_encoding)),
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
    std::ranges::sort(params,
                      [](const sp::Param& a, const sp::Param& b) { return a.name < b.name; });
    const sp::ComponentRef cref{.kind = "attention.mla", .version = 1, .params = std::move(params)};
    const cp::StageFacts facts{.width = 64, .context = static_cast<std::uint32_t>(ctx)};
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
    const std::vector<std::uint64_t> cells(contract.tensors.size(), ctx);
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
        kg::LowerStep({*plan, built->step, shape, addrs, static_cast<std::uint32_t>(ctx)},
                      gpu.registry(), choices);
    ASSERT_TRUE(measured.has_value()) << measured.error().detail;
    addrs.activations = std::uint64_t{3} << 40;
    addrs.activation_bytes = std::max<std::uint64_t>(
        std::max<std::uint64_t>(plan->placement.extent, measured->extent), 256ULL);
    auto lowered =
        kg::LowerStep({*plan, built->step, shape, addrs, static_cast<std::uint32_t>(ctx)},
                      gpu.registry(), choices);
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

  // 3. Verify sparse DSA routing:
  //    - T=4096/KV=8192 and T=8192/KV=8192 sparse DSA route to absorbed (decode-to-F16 + mma_mla
  //      for rows > 64) rather than expanded FA2.
  //    - Causal dense attention (indexer=false) at T=8192 and 4K prefix sparse at T=4096/KV=4096
  //      stay on Expanded 1G FA2, while rows <= 64 sparse keeps direct FP8 MLA.
  {
    std::set<std::string> impls_4k;
    std::size_t attn_4k = 0;
    plan_component(4096, 4096, 8192, true, 2048, impls_4k, attn_4k);
    if (HasFatalFailure()) return;
    EXPECT_EQ(attn_4k, 1U);
    EXPECT_TRUE(impls_4k.contains("llmp.mla.kv_decode_fp8_f16"));
    EXPECT_TRUE(impls_4k.contains("ggml.flash_attn_ext.mma_mla"));
    EXPECT_TRUE(impls_4k.contains("llmp.mul_mat_transposed_w"));
    EXPECT_TRUE(impls_4k.contains("ggml.mul_mat.cublas"));
    EXPECT_FALSE(impls_4k.contains(std::string(kg::kFlashAttnFa2Name)));
    EXPECT_FALSE(impls_4k.contains(std::string(kg::kFlashAttnMlaFp8Name)));

    std::set<std::string> impls_8k;
    std::size_t attn_8k = 0;
    plan_component(8192, 0, 8192, true, 2048, impls_8k, attn_8k);
    if (HasFatalFailure()) return;
    // Dense causal prefix [0..2047] (FA2 inside mma_mla) + sparse suffix [2048..8191] (compacted
    // mma_mla).
    EXPECT_EQ(attn_8k, 2U);
    EXPECT_TRUE(impls_8k.contains("llmp.mla.kv_decode_fp8_f16"));
    EXPECT_TRUE(impls_8k.contains("ggml.flash_attn_ext.mma_mla"));
    EXPECT_FALSE(impls_8k.contains(std::string(kg::kFlashAttnFa2Name)));
    EXPECT_FALSE(impls_8k.contains(std::string(kg::kFlashAttnMlaFp8Name)));

    std::set<std::string> impls_8k_dense;
    std::size_t attn_8k_dense = 0;
    plan_component(8192, 0, 8192, false, 2048, impls_8k_dense, attn_8k_dense);
    if (HasFatalFailure()) return;
    EXPECT_EQ(attn_8k_dense, 1U);
    EXPECT_TRUE(impls_8k_dense.contains(std::string(kg::kFlashAttnFa2Name)));
    EXPECT_TRUE(impls_8k_dense.contains("llmp.gemm.bf16"));
    EXPECT_FALSE(impls_8k_dense.contains("ggml.flash_attn_ext.mma_mla"));
    EXPECT_FALSE(impls_8k_dense.contains(std::string(kg::kFlashAttnMlaFp8Name)));

    std::set<std::string> impls_4k_start;
    std::size_t attn_4k_start = 0;
    plan_component(4096, 0, 4096, true, 2048, impls_4k_start, attn_4k_start);
    if (HasFatalFailure()) return;
    EXPECT_EQ(attn_4k_start, 1U);
    EXPECT_TRUE(impls_4k_start.contains(std::string(kg::kFlashAttnFa2Name)));

    std::set<std::string> impls_32;
    std::size_t attn_32 = 0;
    plan_component(32, 4096, 4128, true, 2048, impls_32, attn_32);
    if (HasFatalFailure()) return;
    EXPECT_EQ(attn_32, 1U);
    EXPECT_TRUE(impls_32.contains(std::string(kg::kFlashAttnMlaFp8Name)));
    EXPECT_FALSE(impls_32.contains("llmp.mla.kv_decode_fp8_f16"));

    // F16 KV at 32K context (rows=8192, read=32768) stays absorbed (mma_mla) without
    // overflowing INT32_MAX in CheckIrIndexBounds, for both sparse DSA and dense causal.
    for (const bool sparse : {true, false}) {
      std::set<std::string> impls_f16_32k;
      std::size_t attn_f16_32k = 0;
      plan_component(8192, 24576, 32768, sparse, 2048, impls_f16_32k, attn_f16_32k,
                     format::Encoding::kF16, "f16");
      if (HasFatalFailure()) return;
      EXPECT_EQ(attn_f16_32k, 1U);
      EXPECT_TRUE(impls_f16_32k.contains("ggml.flash_attn_ext.mma_mla"));
      EXPECT_FALSE(impls_f16_32k.contains(std::string(kg::kFlashAttnFa2Name)));
      EXPECT_FALSE(impls_f16_32k.contains("llmp.mla.kv_decode_fp8_f16"));
    }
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

struct DirectNopeFp8Result {
  kg::FlashAttnPlan plan{};
  std::vector<float> values;
};

struct DirectNopeF16Result {
  kg::FlashAttnMmaPlan plan{};
  std::vector<float> values;
};

template <typename T>
ggml_tensor* PlaceDirectTensor(Device& mem, ggml_tensor* t, const std::vector<T>& host = {}) {
  const std::size_t nbytes = ggml_nbytes(t);
  const std::uint64_t addr = mem.Allocate(std::max<std::size_t>(nbytes, 256));
  kg::TensorArena::Bind(t, addr);
  if (!host.empty()) {
    EXPECT_EQ(host.size() * sizeof(T), nbytes);
    EXPECT_EQ(
        cudaMemcpy(reinterpret_cast<void*>(addr), host.data(), nbytes, cudaMemcpyHostToDevice),
        cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }
  return t;
}

std::vector<double> CheckNope512SampledRows(const std::vector<float>& q_f32,
                                            const std::vector<float>& kv_deq,
                                            const std::vector<float>& mask_f32,
                                            const std::vector<float>& got, std::uint64_t d,
                                            std::uint64_t rows, std::uint64_t heads,
                                            std::uint64_t cells, float scale,
                                            std::span<const std::uint64_t> sample_rows) {
  double max_nmse = 0.0;
  double max_worst = 0.0;
  for (const std::uint64_t r : sample_rows) {
    std::vector<float> q_row(static_cast<std::size_t>(d * heads));
    for (std::uint64_t h = 0; h < heads; ++h) {
      const std::size_t src_off = static_cast<std::size_t>(((h * rows) + r) * d);
      std::copy_n(q_f32.data() + src_off, d, q_row.data() + (h * d));
    }
    const std::vector<float> mask_row(
        mask_f32.begin() + static_cast<std::ptrdiff_t>(r * cells),
        mask_f32.begin() + static_cast<std::ptrdiff_t>((r + 1) * cells));
    const std::vector<double> want =
        RefNope512Attention(q_row, kv_deq, mask_row, d, 1, heads, cells, scale);
    const std::vector<float> got_row(
        got.begin() + static_cast<std::ptrdiff_t>(r * d * heads),
        got.begin() + static_cast<std::ptrdiff_t>((r + 1) * d * heads));
    max_nmse = std::max(max_nmse, Nmse(got_row, want));
    max_worst = std::max(max_worst, WorstGap(got_row, want));
  }
  return {max_worst, max_nmse};
}

ggml_tensor* PlaceMaskTensor(Device& mem, ggml_context* ctx, std::uint64_t rows,
                             std::uint64_t cells, const std::vector<float>& mask_f32,
                             bool misalign_mask) {
  if (!misalign_mask) {
    std::vector<ggml_fp16_t> mask_f16(mask_f32.size());
    for (std::size_t i = 0; i < mask_f32.size(); ++i) mask_f16[i] = ggml_fp32_to_fp16(mask_f32[i]);
    return PlaceDirectTensor(
        mem,
        ggml_new_tensor_2d(ctx, GGML_TYPE_F16, static_cast<std::int64_t>(cells),
                           static_cast<std::int64_t>(rows)),
        mask_f16);
  }
  // View a contiguous mask buffer at a +2B offset so data % 16 == 2 triggers PadMaskF16Kernel.
  std::vector<ggml_fp16_t> padded(mask_f32.size() + 1, ggml_fp32_to_fp16(0.0F));
  for (std::size_t i = 0; i < mask_f32.size(); ++i) padded[1 + i] = ggml_fp32_to_fp16(mask_f32[i]);
  auto* backing = PlaceDirectTensor(
      mem, ggml_new_tensor_1d(ctx, GGML_TYPE_F16, static_cast<std::int64_t>(padded.size())),
      padded);
  return ggml_view_2d(ctx, backing, static_cast<std::int64_t>(cells),
                      static_cast<std::int64_t>(rows), cells * sizeof(ggml_fp16_t),
                      sizeof(ggml_fp16_t));
}

std::expected<DirectNopeF16Result, std::string> RunDirectNope512F16(
    std::uint64_t rows, std::uint64_t heads, std::uint64_t cells, const std::vector<float>& q_f32,
    const std::vector<float>& mask_f32, const std::vector<ggml_fp16_t>& kv_f16, bool causal_mask,
    bool misalign_mask = false, bool cold_cuda_graph_capture = false) {
  constexpr std::uint64_t kD = 512;
  const float scale = 1.0F / std::sqrt(static_cast<float>(kD));

  auto& gpu = Gpu::Instance();
  Device mem;
  auto arena = kg::TensorArena::Create(32);
  if (!arena) return std::unexpected(arena.error().detail);
  ggml_context* ctx = arena->context();

  auto* q = PlaceDirectTensor(
      mem,
      ggml_new_tensor_3d(ctx, GGML_TYPE_F32, static_cast<std::int64_t>(kD),
                         static_cast<std::int64_t>(rows), static_cast<std::int64_t>(heads)),
      q_f32);
  auto* k_cache =
      PlaceDirectTensor(mem,
                        ggml_new_tensor_2d(ctx, GGML_TYPE_F16, static_cast<std::int64_t>(kD),
                                           static_cast<std::int64_t>(cells)),
                        kv_f16);
  auto* k_3d =
      ggml_view_3d(ctx, k_cache, static_cast<std::int64_t>(kD), static_cast<std::int64_t>(cells), 1,
                   k_cache->nb[1], k_cache->nb[1] * static_cast<std::size_t>(cells), 0);
  auto* v_3d =
      ggml_view_3d(ctx, k_cache, static_cast<std::int64_t>(kD), static_cast<std::int64_t>(cells), 1,
                   k_cache->nb[1], k_cache->nb[1] * static_cast<std::size_t>(cells), 0);
  kg::TensorArena::Bind(k_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
  kg::TensorArena::Bind(v_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
  auto* mask_dev = PlaceMaskTensor(mem, ctx, rows, cells, mask_f32, misalign_mask);
  auto* out = PlaceDirectTensor<float>(
      mem, ggml_flash_attn_ext(ctx, q, k_3d, v_3d, mask_dev, scale, 0.0F, 0.0F));
  ggml_prec_set_acc(out, GGML_PREC_F32);
  if (causal_mask) kg::SetFlashAttnCausalMask(out);

  auto plan = kg::PlanFlashAttnMlaDecode(gpu.launch(), out);
  if (!plan) return std::unexpected(plan.error().detail);

  if (cold_cuda_graph_capture) {
    auto cap = gpu.launch().Capture(
        [&](kg::LaunchContext& lc) { return kg::FlashAttnMlaDecode(lc, out); });
    if (!cap) return std::unexpected("cold cuda graph capture: " + cap.error().detail);
    if (auto replay = gpu.launch().Launch(*cap); !replay) {
      return std::unexpected("cold cuda graph launch: " + replay.error().detail);
    }
    gpu.Finish();
  } else {
    if (auto run = kg::FlashAttnMlaDecode(gpu.launch(), out); !run) {
      return std::unexpected(run.error().detail);
    }
    gpu.Finish();
  }

  DirectNopeF16Result res{};
  res.plan = *plan;
  res.values = Read(out);
  return res;
}

std::expected<DirectNopeFp8Result, std::string> RunDirectNope512Fp8(
    std::uint64_t rows, std::uint64_t heads, std::uint64_t cells, const std::vector<float>& q_f32,
    const std::vector<float>& mask_f32, const std::vector<std::uint8_t>& raw_fp8, bool causal_mask,
    bool sparse_any = false, bool test_cuda_graph_capture = false) {
  constexpr std::uint64_t kD = 512;
  constexpr std::uint64_t kCellBytes = kg::MlaFp8CellBytes(kD, 0);
  const float scale = 1.0F / std::sqrt(static_cast<float>(kD));

  auto& gpu = Gpu::Instance();
  Device mem;
  auto arena = kg::TensorArena::Create(32);
  if (!arena) return std::unexpected(arena.error().detail);
  ggml_context* ctx = arena->context();

  auto* q = PlaceDirectTensor(
      mem,
      ggml_new_tensor_3d(ctx, GGML_TYPE_F32, static_cast<std::int64_t>(kD),
                         static_cast<std::int64_t>(rows), static_cast<std::int64_t>(heads)),
      q_f32);
  auto* k_cache =
      PlaceDirectTensor(mem,
                        ggml_new_tensor_2d(ctx, GGML_TYPE_I8, static_cast<std::int64_t>(kCellBytes),
                                           static_cast<std::int64_t>(cells)),
                        raw_fp8);
  auto* k_3d =
      ggml_view_3d(ctx, k_cache, static_cast<std::int64_t>(kD), static_cast<std::int64_t>(cells), 1,
                   k_cache->nb[1], k_cache->nb[1] * static_cast<std::size_t>(cells), 0);
  auto* v_3d =
      ggml_view_3d(ctx, k_cache, static_cast<std::int64_t>(kD), static_cast<std::int64_t>(cells), 1,
                   k_cache->nb[1], k_cache->nb[1] * static_cast<std::size_t>(cells), 0);
  kg::TensorArena::Bind(k_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
  kg::TensorArena::Bind(v_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));

  auto* mask_dev = PlaceMaskTensor(mem, ctx, rows, cells, mask_f32, /*misalign_mask=*/false);
  auto* out = PlaceDirectTensor<float>(
      mem, ggml_flash_attn_ext(ctx, q, k_3d, v_3d, mask_dev, scale, 0.0F, 0.0F));
  ggml_prec_set_acc(out, GGML_PREC_F32);
  kg::SetMlaFp8Split(out);
  if (causal_mask) kg::SetFlashAttnCausalMask(out);
  if (sparse_any) kg::SetFlashAttnSparseAny(out);

  if (auto chk = kg::CheckFlashAttnMlaFp8(out); !chk) return std::unexpected(chk.error().detail);
  auto plan = kg::PlanFlashAttnMlaFp8(gpu.launch(), out);
  if (!plan) return std::unexpected(plan.error().detail);

  // Run eagerly once (ensures any PerDeviceOnce shared-mem setup runs before optional capture).
  if (auto run = kg::FlashAttnMlaFp8(gpu.launch(), out); !run) {
    return std::unexpected(run.error().detail);
  }
  gpu.Finish();

  if (test_cuda_graph_capture) {
    EXPECT_EQ(cudaMemset(out->data, 0, ggml_nbytes(out)), cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    auto cap =
        gpu.launch().Capture([&](kg::LaunchContext& lc) { return kg::FlashAttnMlaFp8(lc, out); });
    if (!cap) return std::unexpected("cuda graph capture: " + cap.error().detail);
    if (auto replay = gpu.launch().Launch(*cap); !replay) {
      return std::unexpected("cuda graph launch: " + replay.error().detail);
    }
    gpu.Finish();
  }

  DirectNopeFp8Result res{};
  res.plan = *plan;
  res.values = Read(out);
  return res;
}

TEST(GlmMlaAttentionGpuTest, Nope512Fp8MultiRowPrefillMatchesReferenceAndSplitInvariance) {
  constexpr std::uint64_t kD = 512;
  constexpr std::uint64_t kHeads = 64;
  constexpr std::uint64_t kCellBytes = kg::MlaFp8CellBytes(kD, 0);
  constexpr double kMaxNmse = 5e-4;
  const float scale = 1.0F / std::sqrt(static_cast<float>(kD));
  std::uint32_t rng_state = 5124080U;
  const auto values = [&](std::size_t count, float s) {
    std::vector<float> out(count);
    for (float& v : out) {
      rng_state = (rng_state * 1664525U) + 1013904223U;
      v = ((static_cast<float>(rng_state >> 8U) * (2.0F / 16777216.0F)) - 1.0F) * s;
    }
    return out;
  };

  auto run_fp8 = [&](std::uint64_t rows, std::uint64_t cells, const std::vector<float>& q_f32,
                     const std::vector<float>& mask, const std::vector<std::uint8_t>& raw_fp8,
                     bool use_causal_mask_build = false) {
    ir::Builder b;
    std::vector<components::SegmentRows> segs;
    std::vector<std::int64_t> query_positions;
    if (use_causal_mask_build) {
      const std::uint32_t past = static_cast<std::uint32_t>(cells - rows);
      segs.push_back({.first_row = 0,
                      .rows = static_cast<std::uint32_t>(rows),
                      .past = past,
                      .read_cells = static_cast<std::uint32_t>(cells),
                      .outputs = static_cast<std::uint32_t>(rows)});
      query_positions.resize(static_cast<std::size_t>(rows));
      for (std::uint64_t r = 0; r < rows; ++r) {
        query_positions[static_cast<std::size_t>(r)] = static_cast<std::int64_t>(past + r);
      }
    }
    components::StepContext step_ctx(b, segs, /*greedy=*/true);
    b.SetOwner(0);
    const auto q = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kD, rows, kHeads})), "q");
    format::TensorFormat state_fmt =
        ir::Dense(format::Encoding::kF8E4M3, ir::ShapeOf({kCellBytes, cells, 1, 1}));
    state_fmt.params.mla_fp8_split = true;
    const auto cache = b.State(state_fmt, {.segment = 0}, "cache_fp8");
    const ir::TensorId m =
        use_causal_mask_build
            ? b.MaskBuild(step_ctx.SegmentPositions(0),
                          step_ctx.HeldPositions(0, {.capacity = cells}), rows, {},
                          format::Encoding::kF16)
            : b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({cells, rows})), "mask");
    const auto k = b.Permute(
        b.View(cache, ir::ShapeOf({kD, 1, cells, 1}), {1, kD, kCellBytes, kCellBytes * cells}, 0),
        {0, 2, 1, 3});
    const auto v = b.Permute(
        b.View(cache, ir::ShapeOf({kD, 1, cells, 1}), {1, kD, kCellBytes, kCellBytes * cells}, 0),
        {0, 2, 1, 3});
    b.Output(b.Attention(q, k, v, m, {}, {.scale = scale, .accumulate = ir::Accumulate::kF32}));
    auto graph = std::move(b).Finish();
    EXPECT_TRUE(graph) << (graph ? "" : graph.error().detail);

    Bindings bind;
    bind.values.emplace_back(q, q_f32);
    bind.raw_state.emplace_back(cache, raw_fp8);
    std::vector<components::StepInput> step_inputs;
    pl::StepShape shape{};
    if (use_causal_mask_build) {
      step_inputs = step_ctx.TakeInputs();
      step_inputs.push_back({.tensor = q});
      for (const components::StepInput& si : step_inputs) {
        if (si.kind == components::InputKind::kPositions) {
          bind.ints.emplace_back(si.tensor, query_positions);
        } else if (si.kind == components::InputKind::kCellPositions) {
          std::vector<std::int64_t> held(static_cast<std::size_t>(cells));
          for (std::uint64_t i = 0; i < cells; ++i) held[i] = static_cast<std::int64_t>(i);
          bind.ints.emplace_back(si.tensor, std::move(held));
        }
      }
      shape.segments.push_back({.rows = static_cast<std::uint32_t>(rows),
                                .past = static_cast<std::uint32_t>(cells - rows),
                                .read_cells = static_cast<std::uint32_t>(cells),
                                .outputs = static_cast<std::uint32_t>(rows)});
    } else {
      bind.values.emplace_back(m, mask);
    }
    auto ran = RunOnGpu(*graph, bind, {}, use_causal_mask_build ? &shape : nullptr, step_inputs,
                        use_causal_mask_build ? static_cast<std::uint32_t>(cells) : 16U);
    EXPECT_TRUE(ran) << (ran ? "" : ran.error());
    if (ran) {
      EXPECT_TRUE(ran->implementations.contains("llmp.flash_attn_ext.mla_fp8"));
    }
    return ran;
  };

  // 1. Multi-row FP8 prefill on unaligned and chunk-2 shapes:
  //    - Causal (lower.cc SetFlashAttnCausalMask / direct SetFlashAttnCausalMask) routes via FA2
  //      with zero stream syncs (verified with CUDA graph capture) and non-zero FA2 scratch.
  //    - Sparse-2048 (FlashAttnCausalMask unset or SetFlashAttnSparseAny) reserves 0 bytes FA2
  //      scratch and routes via compacted MlaMmaSplitKernel.
  const std::array<std::uint64_t, 4> sample64{0, 15, 31, 63};
  const std::array<std::uint64_t, 4> sample512{0, 63, 64, 511};
  const auto check_rows = [&](const std::vector<float>& q_f32, const std::vector<float>& kv_deq,
                              const std::vector<float>& mask, const std::vector<float>& got,
                              std::uint64_t rows, std::uint64_t cells) {
    const std::span<const std::uint64_t> sample = (rows <= 64) ? std::span(sample64) : sample512;
    return CheckNope512SampledRows(q_f32, kv_deq, mask, got, kD, rows, kHeads, cells, scale,
                                   sample);
  };

  for (const auto& [rows, cells] : {std::pair<std::uint64_t, std::uint64_t>{64, 1003},
                                    std::pair<std::uint64_t, std::uint64_t>{512, 2561}}) {
    const std::vector<float> kv_f32 = values(static_cast<std::size_t>(kD * cells), 0.35F);
    std::vector<std::uint8_t> raw_fp8;
    std::vector<float> deq_fp8;
    EncodeNope512Fp8Cells(kv_f32, cells, raw_fp8, deq_fp8);
    const std::vector<float> q_f32 = values(static_cast<std::size_t>(kD * rows * kHeads), 0.35F);
    for (const bool sparse : {false, true}) {
      const std::vector<float> mask = MakeNopeMask(rows, cells, sparse);

      // Lowered IR graph without CausalMaskBuild falls back cleanly to MlaMmaSplit (0 FA2 scratch).
      const auto ran = run_fp8(rows, cells, q_f32, mask, raw_fp8, /*use_causal_mask_build=*/false);
      ASSERT_TRUE(ran);
      EXPECT_EQ(ran->plan_scratch, 0ULL);
      const auto ir_err = check_rows(q_f32, deq_fp8, mask, ran->values, rows, cells);
      EXPECT_LE(ir_err[0], 2e-2);
      EXPECT_LE(ir_err[1], kMaxNmse);

      // Direct GGML node check: verify exact routing plan, 0-scratch fallback, and CUDA graph
      // capture safety.
      const auto direct =
          RunDirectNope512Fp8(rows, kHeads, cells, q_f32, mask, raw_fp8, /*causal_mask=*/!sparse,
                              /*sparse_any=*/false, /*test_cuda_graph_capture=*/rows == 64);
      ASSERT_TRUE(direct) << direct.error();
      const std::uint64_t fa2_blocks = ((rows + 63ULL) / 64ULL) * kHeads;
      if (!sparse) {
        EXPECT_EQ(direct->plan.columns_per_block, 64);
        EXPECT_EQ(direct->plan.parallel_blocks, static_cast<int>(fa2_blocks));
        EXPECT_GE(direct->plan.scratch, cells * kD * sizeof(ggml_fp16_t));
      } else {
        EXPECT_EQ(direct->plan.columns_per_block, static_cast<int>(rows));
        EXPECT_EQ(direct->plan.parallel_blocks, static_cast<int>(rows));
        EXPECT_EQ(direct->plan.scratch, 0ULL);
      }
      const auto dir_err = check_rows(q_f32, deq_fp8, mask, direct->values, rows, cells);
      std::printf("Nope512 FP8 Prefill %s T=%4lu KV=%4lu: worst %.2e nmse %.2e (scratch=%lu)\n",
                  sparse ? "sparse" : "causal", static_cast<unsigned long>(rows),
                  static_cast<unsigned long>(cells), dir_err[0], dir_err[1],
                  static_cast<unsigned long>(direct->plan.scratch));
      EXPECT_LE(dir_err[0], 2e-2);
      EXPECT_LE(dir_err[1], kMaxNmse);
    }

    // Even if FlashAttnCausalMask is set, sparse_any suppresses FA2 at plan time (0 FA2 scratch).
    if (rows == 64) {
      const std::vector<float> mask = MakeNopeMask(rows, cells, /*sparse=*/true);
      const auto forced_sparse = RunDirectNope512Fp8(rows, kHeads, cells, q_f32, mask, raw_fp8,
                                                     /*causal_mask=*/true, /*sparse_any=*/true);
      ASSERT_TRUE(forced_sparse) << forced_sparse.error();
      EXPECT_EQ(forced_sparse->plan.scratch, 0ULL);
    }
  }

  // 1b. End-to-end lowered IR path via StepContext MaskBuild (lower.cc:2313 SetFlashAttnCausalMask)
  //     routes through FA2 D=512 (non-zero FA2 scratch) and matches exact FP64 reference.
  for (const auto& [rows, cells] : {std::pair<std::uint64_t, std::uint64_t>{64, 1024},
                                    std::pair<std::uint64_t, std::uint64_t>{512, 2560}}) {
    const std::vector<float> kv_f32 = values(static_cast<std::size_t>(kD * cells), 0.35F);
    std::vector<std::uint8_t> raw_fp8;
    std::vector<float> deq_fp8;
    EncodeNope512Fp8Cells(kv_f32, cells, raw_fp8, deq_fp8);
    const std::vector<float> q_f32 = values(static_cast<std::size_t>(kD * rows * kHeads), 0.35F);
    const std::vector<float> mask = MakeNopeMask(rows, cells, /*sparse=*/false);

    const auto ran = run_fp8(rows, cells, q_f32, mask, raw_fp8, /*use_causal_mask_build=*/true);
    ASSERT_TRUE(ran);
    EXPECT_GE(ran->plan_scratch, cells * kD * sizeof(ggml_fp16_t));
    const auto err = check_rows(q_f32, deq_fp8, mask, ran->values, rows, cells);
    EXPECT_LE(err[0], 2e-2);
    EXPECT_LE(err[1], kMaxNmse);
  }

  // 1c. F16 K/V (GGML_TYPE_F16) FA2 D=512 coverage via FlashAttnMlaDecode:
  //     - Cold CUDA-Graph capture (Capture + Launch before any eager
  //     LaunchFa2Nope512Prefill<false>)
  //       with misaligned mask (+2B view -> PadMaskF16Kernel) on T=128, KV=1024.
  //     - (n_kv % 32) != 0 fallback on T=64, KV=1003 (scratch == 0, even with causal hint set).
  //     - Sparse mask fallback on T=64, KV=1024 (FlashAttnCausalMask unset -> scratch == 0).
  {
    const auto make_f16_kv = [&](std::uint64_t cells) {
      const std::vector<float> kv_f32 = values(static_cast<std::size_t>(kD * cells), 0.35F);
      std::vector<ggml_fp16_t> kv_f16(kv_f32.size());
      std::vector<float> deq_f16(kv_f32.size());
      for (std::size_t i = 0; i < kv_f32.size(); ++i) {
        kv_f16[i] = ggml_fp32_to_fp16(kv_f32[i]);
        deq_f16[i] = ggml_fp16_to_fp32(kv_f16[i]);
      }
      return std::pair{std::move(kv_f16), std::move(deq_f16)};
    };

    // Cold capture with unaligned mask on T=128, KV=1024 (first <false> FA2 call in process).
    {
      constexpr std::uint64_t kRows = 128;
      constexpr std::uint64_t kCells = 1024;
      const auto [kv_f16, deq_f16] = make_f16_kv(kCells);
      const std::vector<float> q_f32 = values(static_cast<std::size_t>(kD * kRows * kHeads), 0.35F);
      const std::vector<float> mask = MakeNopeMask(kRows, kCells, /*sparse=*/false);
      const auto cold = RunDirectNope512F16(kRows, kHeads, kCells, q_f32, mask, kv_f16,
                                            /*causal_mask=*/true, /*misalign_mask=*/true,
                                            /*cold_cuda_graph_capture=*/true);
      ASSERT_TRUE(cold) << cold.error();
      EXPECT_EQ(cold->plan.group, 64);
      EXPECT_EQ(cold->plan.blocks, static_cast<int>(((kRows + 63ULL) / 64ULL) * kHeads));
      EXPECT_GT(cold->plan.scratch, 0ULL);
      const std::array<std::uint64_t, 4> sample128{0, 63, 64, 127};
      const auto err = CheckNope512SampledRows(q_f32, deq_f16, mask, cold->values, kD, kRows,
                                               kHeads, kCells, scale, sample128);
      std::printf(
          "Nope512 F16 FA2 cold-graph T=128 KV=1024 (unaligned mask): worst %.2e nmse %.2e\n",
          err[0], err[1]);
      EXPECT_LE(err[0], 2e-2);
      EXPECT_LE(err[1], kMaxNmse);
    }

    // Fallback check: (n_kv % 32) != 0 (KV=1003, causal_mask=true) and sparse (KV=1024, unset).
    for (const auto& [cells, causal_mask] : {std::pair<std::uint64_t, bool>{1003, true},
                                             std::pair<std::uint64_t, bool>{1024, false}}) {
      constexpr std::uint64_t kRows = 64;
      const auto [kv_f16, deq_f16] = make_f16_kv(cells);
      const std::vector<float> q_f32 = values(static_cast<std::size_t>(kD * kRows * kHeads), 0.35F);
      const std::vector<float> mask = MakeNopeMask(kRows, cells, /*sparse=*/!causal_mask);
      const auto fb = RunDirectNope512F16(kRows, kHeads, cells, q_f32, mask, kv_f16, causal_mask);
      ASSERT_TRUE(fb) << fb.error();
      EXPECT_EQ(fb->plan.scratch, 0ULL);
      const auto err = check_rows(q_f32, deq_f16, mask, fb->values, kRows, cells);
      EXPECT_LE(err[0], 2e-2);
      EXPECT_LE(err[1], kMaxNmse);
    }
  }

  // 2. Chunk 2 large prefill shape (T=4080, KV=8192): both causal (FA2) and sparse2048
  //    (compacted MlaMmaSplitKernel with 0 FA2 scratch and zero stream syncs).
  {
    constexpr std::uint64_t kRows = 4080;
    constexpr std::uint64_t kCells = 8192;
    const std::vector<float> kv_f32 = values(static_cast<std::size_t>(kD * kCells), 0.35F);
    std::vector<std::uint8_t> raw_fp8;
    std::vector<float> deq_fp8;
    EncodeNope512Fp8Cells(kv_f32, kCells, raw_fp8, deq_fp8);
    const std::vector<float> q_f32 = values(static_cast<std::size_t>(kD * kRows * kHeads), 0.35F);
    const std::array<std::uint64_t, 4> sample4080{0, 63, 64, 4079};
    for (const bool sparse : {false, true}) {
      const std::vector<float> mask = MakeNopeMask(kRows, kCells, sparse);
      const auto direct =
          RunDirectNope512Fp8(kRows, kHeads, kCells, q_f32, mask, raw_fp8, /*causal_mask=*/!sparse,
                              /*sparse_any=*/false, /*test_cuda_graph_capture=*/true);
      ASSERT_TRUE(direct) << direct.error();
      if (!sparse) {
        EXPECT_EQ(direct->plan.columns_per_block, 64);
        EXPECT_EQ(direct->plan.parallel_blocks,
                  static_cast<int>(((kRows + 63ULL) / 64ULL) * kHeads));
        EXPECT_GE(direct->plan.scratch, kCells * kD * sizeof(ggml_fp16_t));
      } else {
        EXPECT_EQ(direct->plan.columns_per_block, static_cast<int>(kRows));
        EXPECT_EQ(direct->plan.parallel_blocks, static_cast<int>(kRows));
        EXPECT_EQ(direct->plan.scratch, 0ULL);
      }

      const auto err = CheckNope512SampledRows(q_f32, deq_fp8, mask, direct->values, kD, kRows,
                                               kHeads, kCells, scale, sample4080);
      std::printf("Nope512 FP8 Prefill %s T=4080 KV=8192 (sampled rows): worst %.2e nmse %.2e\n",
                  sparse ? "sparse" : "causal", err[0], err[1]);
      EXPECT_LE(err[0], 2e-2);
      EXPECT_LE(err[1], kMaxNmse);
    }
  }

  // 3. D-092 split invariance at n_kv=2561 (Arm A n_rows=1 vs Arm B n_rows=8).
  {
    constexpr std::uint64_t kCells = 2561;
    constexpr std::uint64_t kRowsB = 8;
    const std::vector<float> kv_f32 = values(static_cast<std::size_t>(kD * kCells), 0.35F);
    std::vector<std::uint8_t> raw_fp8;
    std::vector<float> deq_fp8;
    EncodeNope512Fp8Cells(kv_f32, kCells, raw_fp8, deq_fp8);
    const std::vector<float> q_b = values(static_cast<std::size_t>(kD * kRowsB * kHeads), 0.35F);
    const std::vector<float> mask_b = MakeNopeMask(kRowsB, kCells, /*sparse=*/false);
    const auto ran_b = run_fp8(kRowsB, kCells, q_b, mask_b, raw_fp8);
    ASSERT_TRUE(ran_b);

    double worst_row_abs = 0.0;
    double worst_row_cos = 1.0;
    for (const std::uint64_t r : {std::uint64_t{0}, std::uint64_t{3}, std::uint64_t{7}}) {
      std::vector<float> q_a(static_cast<std::size_t>(kD * kHeads));
      for (std::uint64_t h = 0; h < kHeads; ++h) {
        const std::size_t src_off = static_cast<std::size_t>(((h * kRowsB) + r) * kD);
        std::copy_n(q_b.data() + src_off, kD, q_a.data() + (h * kD));
      }
      const std::vector<float> mask_a(
          mask_b.begin() + static_cast<std::ptrdiff_t>(r * kCells),
          mask_b.begin() + static_cast<std::ptrdiff_t>((r + 1) * kCells));
      const auto ran_a = run_fp8(1, kCells, q_a, mask_a, raw_fp8);
      ASSERT_TRUE(ran_a);

      double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
      const auto row_elems = static_cast<std::size_t>(kD * kHeads);
      const std::size_t b_off = static_cast<std::size_t>(r) * row_elems;
      for (std::size_t i = 0; i < row_elems; ++i) {
        const double va = static_cast<double>(ran_a->values[i]);
        const double vb = static_cast<double>(ran_b->values[b_off + i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        max_abs = std::max(max_abs, std::abs(va - vb));
      }
      const double cos = dot / std::sqrt(na * nb);
      worst_row_abs = std::max(worst_row_abs, max_abs);
      worst_row_cos = std::min(worst_row_cos, cos);
    }
    std::printf("Nope512 FP8 Split Invariance KV=2561 (R=1 vs R=8): max_abs=%.3e cos=%.10f\n",
                worst_row_abs, worst_row_cos);
    EXPECT_LE(worst_row_abs, 1e-4);
    EXPECT_GE(worst_row_cos, 0.999999);
  }
}

TEST(GlmMlaAttentionGpuTest, MlaAndOwnersSplitKDeterminismAcrossRows) {
  std::mt19937 random(920146);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const auto values = [&](std::size_t count, float scale) {
    std::vector<float> out(count);
    for (float& v : out) v = normal(random) * scale;
    return out;
  };
  const auto check_bit_exact = [](const std::vector<float>& ref, std::size_t ref_off,
                                  const std::vector<float>& got, std::size_t got_off,
                                  std::size_t len, const std::string& label) {
    float max_abs_diff = 0.0F;
    std::size_t bit_mismatches = 0;
    for (std::size_t i = 0; i < len; ++i) {
      max_abs_diff = std::max(max_abs_diff, std::abs(ref[ref_off + i] - got[got_off + i]));
      std::uint32_t a = 0;
      std::uint32_t b = 0;
      std::memcpy(&a, &ref[ref_off + i], sizeof(a));
      std::memcpy(&b, &got[got_off + i], sizeof(b));
      if (a != b) ++bit_mismatches;
    }
    EXPECT_EQ(max_abs_diff, 0.0F) << label;
    EXPECT_EQ(bit_mismatches, 0U) << label;
  };

  // 1. ChooseMlaSplitConfig: row_invariant=true vs row_invariant=false and L2 partial_o cap.
  {
    constexpr int kNsm = 48;
    constexpr std::size_t kL224M = std::size_t{24} << 20;
    constexpr std::size_t kL26M = std::size_t{6} << 20;

    const kg::MlaSplitConfig inv_ref =
        kg::ChooseMlaSplitConfig(kNsm, kL224M, 512, 512, 64, 1, 8192, /*row_invariant=*/true);
    for (const int n_rows : {1, 4, 6, 8, 12}) {
      const kg::MlaSplitConfig inv = kg::ChooseMlaSplitConfig(kNsm, kL224M, 512, 512, 64, n_rows,
                                                              8192, /*row_invariant=*/true);
      EXPECT_EQ(inv.groups, inv_ref.groups);
      EXPECT_EQ(inv.head_groups, inv_ref.head_groups);
      EXPECT_EQ(inv.splits, inv_ref.splits);
      EXPECT_EQ(inv.cells_per_split, inv_ref.cells_per_split);
    }

    // Default row_invariant=false scales splits with batch rows while capping partial_o <= L2/2.
    const kg::MlaSplitConfig dec8 = kg::ChooseMlaSplitConfig(kNsm, kL224M, 512, 512, 64, 8, 8192);
    EXPECT_EQ(dec8.splits, 6);
    EXPECT_LE(dec8.scratch_o_bytes, kL224M / 2);

    const kg::MlaSplitConfig c4_r4 = kg::ChooseMlaSplitConfig(kNsm, kL224M, 512, 512, 64, 16, 8192);
    EXPECT_EQ(c4_r4.splits, 3);
    EXPECT_LE(c4_r4.scratch_o_bytes, kL224M / 2);

    const kg::MlaSplitConfig c4_r8 = kg::ChooseMlaSplitConfig(kNsm, kL224M, 512, 512, 64, 32, 8192);
    EXPECT_EQ(c4_r8.splits, 2);
    EXPECT_LE(c4_r8.scratch_o_bytes, kL224M / 2);

    const kg::MlaSplitConfig tight = kg::ChooseMlaSplitConfig(kNsm, kL26M, 512, 512, 64, 8, 8192);
    EXPECT_LE(tight.splits, 3);
    EXPECT_LE(tight.scratch_o_bytes, kL26M / 2);
  }

  // 2. Repeated same-shape GPU execution is bit-exact (0.0F, 0 mismatches) across
  //    n_rows = {1, 4, 6, 8, 12} for single-owner Mla (F16 and FP8, dense and sparse).
  {
    constexpr std::uint64_t kD = 512;
    constexpr std::uint64_t kHeads = 64;
    constexpr std::uint64_t kCells = 2561;
    constexpr std::uint64_t kCellBytes = kg::MlaFp8CellBytes(kD, 0);
    const float scale = 1.0F / std::sqrt(static_cast<float>(kD));

    const std::vector<float> kv_f32 = values(static_cast<std::size_t>(kD * kCells), 0.25F);
    std::vector<std::uint8_t> raw_fp8;
    std::vector<float> deq_fp8;
    EncodeNope512Fp8Cells(kv_f32, kCells, raw_fp8, deq_fp8);

    for (const bool sparse : {false, true}) {
      for (const bool fp8 : {false, true}) {
        for (const std::uint64_t n_rows : {std::uint64_t{1}, std::uint64_t{4}, std::uint64_t{6},
                                           std::uint64_t{8}, std::uint64_t{12}}) {
          const std::vector<float> q_multi =
              values(static_cast<std::size_t>(kD * n_rows * kHeads), 0.35F);
          const std::vector<float> mask_multi = MakeNopeMask(n_rows, kCells, sparse);

          ir::Builder b;
          b.SetOwner(0);
          const auto q =
              b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kD, n_rows, kHeads})), "q");
          const auto m =
              b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kCells, n_rows})), "mask");
          ir::TensorId cache{};
          ir::TensorId k{};
          ir::TensorId v{};
          if (fp8) {
            format::TensorFormat state_fmt =
                ir::Dense(format::Encoding::kF8E4M3, ir::ShapeOf({kCellBytes, kCells, 1, 1}));
            state_fmt.params.mla_fp8_split = true;
            cache = b.State(state_fmt, {.segment = 0}, "cache_fp8");
            k = b.Permute(b.View(cache, ir::ShapeOf({kD, 1, kCells, 1}),
                                 {1, kD, kCellBytes, kCellBytes * kCells}, 0),
                          {0, 2, 1, 3});
            v = b.Permute(b.View(cache, ir::ShapeOf({kD, 1, kCells, 1}),
                                 {1, kD, kCellBytes, kCellBytes * kCells}, 0),
                          {0, 2, 1, 3});
          } else {
            cache = b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kD, 1, kCells})),
                            "cache_f16");
            const std::uint64_t cb = kD * 2;
            k = b.Permute(
                b.View(cache, ir::ShapeOf({kD, 1, kCells}), {2, kD * 2, cb, cb * kCells}, 0),
                {0, 2, 1, 3});
            v = b.Permute(
                b.View(cache, ir::ShapeOf({kD, 1, kCells}), {2, kD * 2, cb, cb * kCells}, 0),
                {0, 2, 1, 3});
          }
          b.Output(
              b.Attention(q, k, v, m, {}, {.scale = scale, .accumulate = ir::Accumulate::kF32}));
          auto graph = std::move(b).Finish();
          ASSERT_TRUE(graph) << graph.error().detail;

          Bindings bind;
          bind.values.emplace_back(q, q_multi);
          bind.values.emplace_back(m, mask_multi);
          if (fp8) {
            bind.raw_state.emplace_back(cache, raw_fp8);
          } else {
            bind.values.emplace_back(cache, kv_f32);
          }
          const auto run_a = RunOnGpu(*graph, bind);
          const auto run_b = RunOnGpu(*graph, bind);
          ASSERT_TRUE(run_a) << run_a.error();
          ASSERT_TRUE(run_b) << run_b.error();
          EXPECT_TRUE(run_a->implementations.contains(fp8 ? "llmp.flash_attn_ext.mla_fp8"
                                                          : "ggml.flash_attn_ext.mma_mla"));
          check_bit_exact(run_a->values, 0, run_b->values, 0, run_a->values.size(),
                          std::string(fp8 ? "MlaFp8" : "MlaF16") + (sparse ? " sparse" : " dense") +
                              " n_rows=" + std::to_string(n_rows));
        }
      }
    }
  }

  // 3. PlanFlashAttnMlaDecode L2-bounded split check at 16 and 32 rows (KV=8192) on live device.
  {
    auto& gpu = Gpu::Instance();
    const auto facts = providers::QueryDeviceFacts(gpu.launch().device());
    ASSERT_TRUE(facts.has_value());
    const std::size_t l2_bytes = facts->l2_cache_bytes;
    constexpr std::uint64_t kD = 512;
    constexpr std::uint64_t kHeads = 64;
    constexpr std::uint64_t kCells = 8192;
    for (const std::uint64_t n_rows : {std::uint64_t{16}, std::uint64_t{32}}) {
      Device mem;
      auto arena = kg::TensorArena::Create(16);
      ASSERT_TRUE(arena) << arena.error().detail;
      ggml_context* ctx = arena->context();
      cudaDeviceProp prop{};
      ASSERT_EQ(cudaGetDeviceProperties(&prop, gpu.launch().device()), cudaSuccess);
      auto* q = PlaceDirectTensor<float>(
          mem,
          ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, static_cast<std::int64_t>(n_rows), kHeads));
      auto* kv = PlaceDirectTensor<ggml_fp16_t>(
          mem, ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kD, kCells, 1));
      auto* mask = PlaceDirectTensor<ggml_fp16_t>(
          mem, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kCells, static_cast<std::int64_t>(n_rows)));
      auto* out = PlaceDirectTensor<float>(
          mem, ggml_flash_attn_ext(ctx, q, kv, kv, mask, 1.0F, 0.0F, 0.0F));
      ggml_prec_set_acc(out, GGML_PREC_F32);
      const auto plan = kg::PlanFlashAttnMlaDecode(gpu.launch(), out);
      ASSERT_TRUE(plan.has_value()) << plan.error().detail;
      const int splits = plan->blocks / static_cast<int>(n_rows);
      if (l2_bytes > 0U && splits > 1) {
        EXPECT_LE(static_cast<std::uint64_t>(splits) * n_rows * kHeads * kD * sizeof(float),
                  l2_bytes / 2ULL);
      }
      EXPECT_LE(splits, (prop.multiProcessorCount + static_cast<int>(n_rows) - 1) /
                            static_cast<int>(n_rows));
    }
  }

  // 4. Multi-owner MlaOwners: repeated same-shape bit-exactness for 3 owners across
  //    rows_per_owner = {1, 2, 4} (512/512, 576/512, 320/256), plus 4 owners * 4 rows
  //    (total_rows = 16, D=512/512, KV=8192) matched against single-owner F32 reference.
  struct OwnerCase {
    std::uint64_t kd;
    std::uint64_t vd;
    std::uint64_t heads;
    std::vector<std::uint64_t> kv_cells;
    bool check_ref;
  };
  const std::vector<OwnerCase> owner_cases = {
      {512, 512, 64, {2560, 1024, 2048}, false},
      {576, 512, 20, {2560, 1024, 2048}, false},
      {320, 256, 32, {2560, 1024, 2048}, false},
      {512, 512, 64, {8192, 8192, 8192, 8192}, true},
  };
  for (const OwnerCase& oc : owner_cases) {
    const auto owners = static_cast<std::uint32_t>(oc.kv_cells.size());
    const float scale = 1.0F / std::sqrt(static_cast<float>(oc.kd));
    const auto row_out_elems = static_cast<std::size_t>(oc.vd * oc.heads);
    const auto row_q_elems = static_cast<std::size_t>(oc.kd * oc.heads);
    const std::uint64_t max_cells = std::ranges::max(oc.kv_cells);

    std::vector<std::vector<float>> owner_kv(owners);
    for (std::uint32_t o = 0; o < owners; ++o) {
      owner_kv[o] = values(static_cast<std::size_t>(oc.kd * oc.kv_cells[o]), 0.25F);
    }

    const std::vector<std::uint64_t> row_list =
        oc.check_ref ? std::vector<std::uint64_t>{4} : std::vector<std::uint64_t>{1, 2, 4};
    for (const std::uint64_t rows_per_owner : row_list) {
      const std::uint64_t total_rows = owners * rows_per_owner;
      const std::vector<float> q_buf =
          values(static_cast<std::size_t>(row_q_elems * total_rows), 0.35F);
      std::vector<float> mask_joined(static_cast<std::size_t>(max_cells * rows_per_owner * owners),
                                     -std::numeric_limits<float>::infinity());
      for (std::uint32_t o = 0; o < owners; ++o) {
        const std::uint64_t past = oc.kv_cells[o] - 10 - (o % 3);
        for (std::uint64_t r = 0; r < rows_per_owner; ++r) {
          const std::uint64_t limit = std::min(oc.kv_cells[o], past + r + 1);
          for (std::uint64_t c = 0; c < limit; ++c) {
            if (r > 0 && ((c / 16) % 2 == 1)) continue;
            mask_joined[((((o * rows_per_owner) + r) * max_cells) + c)] = 0.0F;
          }
        }
      }

      ir::Builder mb;
      mb.SetJoined();
      const auto q_in = mb.Input(
          ir::Dense(format::Encoding::kF32, ir::ShapeOf({oc.kd, rows_per_owner, oc.heads, owners})),
          "q_all");
      const auto m_in = mb.Input(
          ir::Dense(format::Encoding::kF16, ir::ShapeOf({max_cells, rows_per_owner, 1, owners})),
          "m_all");
      std::vector<ir::TensorId> st_ids(owners);
      std::vector<ir::TensorId> k_views(owners);
      std::vector<ir::TensorId> v_views(owners);
      for (std::uint32_t o = 0; o < owners; ++o) {
        mb.SetOwner(static_cast<std::uint8_t>(o));
        const std::uint64_t cells = oc.kv_cells[o];
        st_ids[o] = mb.State(ir::Dense(format::Encoding::kF16, ir::ShapeOf({oc.kd, 1, cells, 1})),
                             {.segment = static_cast<std::uint8_t>(o)}, "kv_" + std::to_string(o));
        const std::uint64_t cb = oc.kd * 2;
        k_views[o] = mb.Permute(mb.View(st_ids[o], ir::ShapeOf({oc.kd, 1, cells, 1}),
                                        {2, oc.kd * 2, cb, cb * cells}, 0),
                                {0, 2, 1, 3});
        v_views[o] = mb.Permute(mb.View(st_ids[o], ir::ShapeOf({oc.vd, 1, cells, 1}),
                                        {2, oc.vd * 2, cb, cb * cells}, 0),
                                {0, 2, 1, 3});
        mb.SetJoined();
      }
      std::vector<ir::TensorId> owner_srcs;
      owner_srcs.reserve(2 + (2 * owners));
      owner_srcs.emplace_back(q_in);
      owner_srcs.emplace_back(m_in);
      for (std::uint32_t o = 0; o < owners; ++o) owner_srcs.emplace_back(k_views[o]);
      for (std::uint32_t o = 0; o < owners; ++o) owner_srcs.emplace_back(v_views[o]);
      const ir::TensorId owner_out =
          mb.Fused(ir::FusedKind::kOwnerAttention, owner_srcs,
                   ir::OwnerAttnParams{.attn = {.scale = scale, .accumulate = ir::Accumulate::kF32},
                                       .owners = owners,
                                       .cohort = owners,
                                       .offset = 0})[0];
      mb.Output(mb.Reshape(owner_out, ir::ShapeOf({oc.vd * oc.heads, total_rows})));
      auto mgraph = std::move(mb).Finish();
      ASSERT_TRUE(mgraph) << mgraph.error().detail;

      Bindings mbind;
      mbind.values.emplace_back(q_in, q_buf);
      mbind.values.emplace_back(m_in, mask_joined);
      for (std::uint32_t o = 0; o < owners; ++o) {
        mbind.values.emplace_back(st_ids[o], owner_kv[o]);
      }
      const auto run_a = RunOnGpu(*mgraph, mbind);
      const auto run_b = RunOnGpu(*mgraph, mbind);
      ASSERT_TRUE(run_a) << run_a.error();
      ASSERT_TRUE(run_b) << run_b.error();
      EXPECT_TRUE(run_a->implementations.contains("llmp.flash_attn.owner_roots.mla_decode"));
      check_bit_exact(run_a->values, 0, run_b->values, 0, run_a->values.size(),
                      "MlaOwners repeat D=" + std::to_string(oc.kd) + "/" + std::to_string(oc.vd) +
                          " owners=" + std::to_string(owners) +
                          " rows=" + std::to_string(rows_per_owner));

      if (oc.check_ref) {
        const auto facts = providers::QueryDeviceFacts(Gpu::Instance().launch().device());
        ASSERT_TRUE(facts.has_value());
        if (facts->l2_cache_bytes > 0U) {
          EXPECT_LE(run_a->plan_scratch, (facts->l2_cache_bytes / 2ULL) + (std::size_t{64} << 10));
        }
        for (std::uint32_t o = 0; o < owners; ++o) {
          const auto q_off = static_cast<std::size_t>(o * row_q_elems * rows_per_owner);
          const auto m_off = static_cast<std::size_t>(o * rows_per_owner * max_cells);
          const auto out_off = static_cast<std::size_t>(o * row_out_elems * rows_per_owner);
          const std::vector<float> q_slice(
              q_buf.begin() + static_cast<std::ptrdiff_t>(q_off),
              q_buf.begin() + static_cast<std::ptrdiff_t>(q_off + (row_q_elems * rows_per_owner)));
          const std::vector<float> m_slice(
              mask_joined.begin() + static_cast<std::ptrdiff_t>(m_off),
              mask_joined.begin() +
                  static_cast<std::ptrdiff_t>(m_off + (rows_per_owner * max_cells)));
          const std::vector<double> want = RefNope512Attention(
              q_slice, owner_kv[o], m_slice, oc.kd, rows_per_owner, oc.heads, max_cells, scale);
          const std::vector<float> got(
              run_a->values.begin() + static_cast<std::ptrdiff_t>(out_off),
              run_a->values.begin() +
                  static_cast<std::ptrdiff_t>(out_off + (row_out_elems * rows_per_owner)));
          EXPECT_LE(Nmse(got, want), 5e-4) << "o=" << o;
          EXPECT_LE(WorstGap(got, want), 2e-2) << "o=" << o;
        }
      }
    }
  }
}

TEST(GlmMlaAttentionGpuTest, Nope512Fp8Prefill4080x8192Benchmark) {
  constexpr std::uint64_t kD = 512;
  constexpr std::uint64_t kHeads = 64;
  constexpr std::uint64_t kCells = 8192;
  constexpr std::uint64_t kCellBytes = kg::MlaFp8CellBytes(kD, 0);
  const float scale = 1.0F / std::sqrt(static_cast<float>(kD));
  std::mt19937 random(40808192);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const auto values = [&](std::size_t count, float s) {
    std::vector<float> out(count);
    for (float& v : out) v = normal(random) * s;
    return out;
  };
  const std::vector<float> kv_f32 = values(static_cast<std::size_t>(kD * kCells), 0.35F);
  std::vector<std::uint8_t> raw_fp8;
  std::vector<float> deq_fp8;
  EncodeNope512Fp8Cells(kv_f32, kCells, raw_fp8, deq_fp8);

  auto& gpu = Gpu::Instance();
  for (const std::uint64_t rows : {std::uint64_t{64}, std::uint64_t{128}, std::uint64_t{256},
                                   std::uint64_t{512}, std::uint64_t{4080}}) {
    const std::vector<float> q_f32 = values(static_cast<std::size_t>(kD * rows * kHeads), 0.35F);
    for (const bool sparse : {false, true}) {
      const std::vector<float> mask = MakeNopeMask(rows, kCells, sparse);
      Device mem;
      auto arena = kg::TensorArena::Create(32);
      ASSERT_TRUE(arena) << arena.error().detail;
      ggml_context* ctx = arena->context();

      auto* q = PlaceDirectTensor(
          mem,
          ggml_new_tensor_3d(ctx, GGML_TYPE_F32, static_cast<std::int64_t>(kD),
                             static_cast<std::int64_t>(rows), static_cast<std::int64_t>(kHeads)),
          q_f32);
      auto* k_cache = PlaceDirectTensor(
          mem,
          ggml_new_tensor_2d(ctx, GGML_TYPE_I8, static_cast<std::int64_t>(kCellBytes),
                             static_cast<std::int64_t>(kCells)),
          raw_fp8);
      auto* k_3d = ggml_view_3d(ctx, k_cache, static_cast<std::int64_t>(kD),
                                static_cast<std::int64_t>(kCells), 1, k_cache->nb[1],
                                k_cache->nb[1] * static_cast<std::size_t>(kCells), 0);
      auto* v_3d = ggml_view_3d(ctx, k_cache, static_cast<std::int64_t>(kD),
                                static_cast<std::int64_t>(kCells), 1, k_cache->nb[1],
                                k_cache->nb[1] * static_cast<std::size_t>(kCells), 0);
      kg::TensorArena::Bind(k_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
      kg::TensorArena::Bind(v_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
      auto* mask_dev = PlaceMaskTensor(mem, ctx, rows, kCells, mask, /*misalign_mask=*/false);
      auto* out = PlaceDirectTensor<float>(
          mem, ggml_flash_attn_ext(ctx, q, k_3d, v_3d, mask_dev, scale, 0.0F, 0.0F));
      ggml_prec_set_acc(out, GGML_PREC_F32);
      kg::SetMlaFp8Split(out);
      if (!sparse) kg::SetFlashAttnCausalMask(out);

      ASSERT_TRUE(kg::CheckFlashAttnMlaFp8(out).has_value());
      const auto plan = kg::PlanFlashAttnMlaFp8(gpu.launch(), out);
      ASSERT_TRUE(plan.has_value()) << plan.error().detail;
      if (!sparse) {
        EXPECT_EQ(plan->columns_per_block, 64);
        EXPECT_GE(plan->scratch, kCells * kD * sizeof(ggml_fp16_t));
      } else {
        EXPECT_EQ(plan->columns_per_block, static_cast<int>(rows));
        EXPECT_EQ(plan->scratch, 0ULL);
      }

      for (int i = 0; i < 3; ++i) {
        ASSERT_TRUE(kg::FlashAttnMlaFp8(gpu.launch(), out).has_value());
      }
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      constexpr int kSamples = 5;
      constexpr int kIters = 5;
      std::vector<double> times_ms;
      times_ms.reserve(kSamples);
      for (int s = 0; s < kSamples; ++s) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) {
          ASSERT_TRUE(kg::FlashAttnMlaFp8(gpu.launch(), out).has_value());
        }
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto t1 = std::chrono::steady_clock::now();
        times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() /
                           static_cast<double>(kIters));
      }
      gpu.Finish();
      std::sort(times_ms.begin(), times_ms.end());
      std::printf("Bench Absorbed D512/512 FP8 T=%4lu KV=%lu %s (scratch=%lu): %.3f ms\n",
                  static_cast<unsigned long>(rows), static_cast<unsigned long>(kCells),
                  sparse ? "sparse2048" : "causal    ", static_cast<unsigned long>(plan->scratch),
                  times_ms[times_ms.size() / 2]);
    }
  }
}

// Multi-owner FP8 split-precision absorbed MLA decode/verify:
// 4 owners x {1, 2, 4, 8} rows/owner at NoPE D=512/512 H=64 with heterogeneous
// KV lengths, verifying capability selection (AcceptsOwnerAttentionMla),
// lowering (MakeOwners), validation (FlashAttnOwnersMlaFromNode), and GPU
// execution (MlaMmaSplitKernel<512, 512, 4, true, MlaOwnerSplitArgs>) against
// FP64 reference over dequantized FP8 cells.
TEST(GlmMlaAttentionGpuTest, MultiOwnerFp8MlaMatchesReferenceAndSupportsRows1To8) {
  constexpr std::uint64_t kD = 512;
  constexpr std::uint64_t kHeads = 64;
  constexpr std::uint64_t kOwners = 4;
  constexpr std::uint64_t kCellBytes = kg::MlaFp8CellBytes(kD, 0);
  static_assert(kCellBytes == 528);
  constexpr double kMaxNmse = 5e-4;
  const float scale = 1.0F / std::sqrt(static_cast<float>(kD));
  const std::array<std::uint64_t, kOwners> kv_cells = {256, 512, 768, 1024};
  const std::uint64_t max_cap = 1024;

  std::mt19937 random(42088);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const auto values = [&](std::size_t count, float s) {
    std::vector<float> out(count);
    for (float& v : out) v = normal(random) * s;
    return out;
  };

  std::array<std::vector<std::uint8_t>, kOwners> raw_fp8;
  std::array<std::vector<float>, kOwners> deq_fp8;
  for (std::uint64_t o = 0; o < kOwners; ++o) {
    const std::vector<float> kv_f32 = values(static_cast<std::size_t>(kD * kv_cells[o]), 0.35F);
    EncodeNope512Fp8Cells(kv_f32, kv_cells[o], raw_fp8[o], deq_fp8[o]);
  }

  for (const std::uint64_t rows :
       {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{4}, std::uint64_t{8}}) {
    SCOPED_TRACE("MultiOwner FP8 D=512/512 H=64 owners=4 rows=" + std::to_string(rows));
    const std::uint64_t total_rows = kOwners * rows;
    std::array<std::uint32_t, kOwners> pasts{};
    for (std::uint64_t o = 0; o < kOwners; ++o) {
      pasts[o] = static_cast<std::uint32_t>(kv_cells[o] - rows - 3 - o);
    }

    ir::Builder b;
    const ir::TensorId q_all =
        b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kD, rows, kHeads, kOwners})), "q");
    const ir::TensorId mask_all = b.Input(
        ir::Dense(format::Encoding::kF16, ir::ShapeOf({max_cap, rows, 1, kOwners})), "mask");

    std::array<ir::TensorId, kOwners> cache_ids{};
    std::array<ir::TensorId, 2 + (2 * kOwners)> srcs{};
    srcs[0] = q_all;
    srcs[1] = mask_all;
    for (std::uint64_t o = 0; o < kOwners; ++o) {
      const std::uint64_t cells = kv_cells[o];
      format::TensorFormat state_fmt =
          ir::Dense(format::Encoding::kF8E4M3, ir::ShapeOf({kCellBytes, cells, 1, 1}));
      state_fmt.params.mla_fp8_split = true;
      cache_ids[o] = b.State(state_fmt, {.segment = static_cast<std::uint8_t>(o)},
                             "kv_fp8_" + std::to_string(o));
      const ir::TensorId k_seg = b.Permute(b.View(cache_ids[o], ir::ShapeOf({kD, 1, cells, 1}),
                                                  {1, kD, kCellBytes, kCellBytes * cells}, 0),
                                           {0, 2, 1, 3});
      const ir::TensorId v_seg = b.Permute(b.View(cache_ids[o], ir::ShapeOf({kD, 1, cells, 1}),
                                                  {1, kD, kCellBytes, kCellBytes * cells}, 0),
                                           {0, 2, 1, 3});
      srcs[2 + o] = k_seg;
      srcs[2 + kOwners + o] = v_seg;
    }

    const ir::OwnerAttnParams params{
        .attn = {.scale = scale, .accumulate = ir::Accumulate::kF32},
        .owners = static_cast<std::uint32_t>(kOwners),
        .cohort = static_cast<std::uint32_t>(kOwners),
        .offset = 0,
    };
    const ir::TensorId out = b.Fused(ir::FusedKind::kOwnerAttention, srcs, params)[0];
    b.Output(out);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;

    const std::vector<float> q_vals =
        values(static_cast<std::size_t>(kD * rows * kHeads * kOwners), 0.35F);
    std::vector<float> mask_vals(static_cast<std::size_t>(max_cap * rows * kOwners),
                                 -std::numeric_limits<float>::infinity());
    for (std::uint64_t o = 0; o < kOwners; ++o) {
      for (std::uint64_t r = 0; r < rows; ++r) {
        const std::uint64_t limit = pasts[o] + r;
        for (std::uint64_t c = 0; c <= limit && c < kv_cells[o]; ++c) {
          mask_vals[static_cast<std::size_t>((o * rows + r) * max_cap + c)] = 0.0F;
        }
      }
    }

    Bindings bind;
    bind.values.emplace_back(q_all, q_vals);
    bind.values.emplace_back(mask_all, mask_vals);
    for (std::uint64_t o = 0; o < kOwners; ++o) {
      bind.raw_state.emplace_back(cache_ids[o], raw_fp8[o]);
    }

    const auto multi = RunOnGpu(*graph, bind);
    ASSERT_TRUE(multi) << multi.error();
    EXPECT_TRUE(multi->implementations.contains("llmp.flash_attn.owner_roots.mla_decode"))
        << "rows=" << rows;

    const std::size_t owner_elems = static_cast<std::size_t>(kD * kHeads * rows);
    ASSERT_EQ(multi->values.size(), owner_elems * kOwners);
    double max_nmse = 0.0;
    double max_worst = 0.0;
    for (std::uint64_t o = 0; o < kOwners; ++o) {
      const std::uint64_t cells = kv_cells[o];
      const std::size_t q_off = static_cast<std::size_t>(o * kD * rows * kHeads);
      std::vector<float> q_owner(
          q_vals.begin() + static_cast<std::ptrdiff_t>(q_off),
          q_vals.begin() + static_cast<std::ptrdiff_t>(q_off + kD * rows * kHeads));
      std::vector<float> mask_owner(static_cast<std::size_t>(cells * rows),
                                    -std::numeric_limits<float>::infinity());
      for (std::uint64_t r = 0; r < rows; ++r) {
        for (std::uint64_t c = 0; c < cells; ++c) {
          mask_owner[static_cast<std::size_t>(r * cells + c)] =
              mask_vals[static_cast<std::size_t>((o * rows + r) * max_cap + c)];
        }
      }
      const std::vector<double> want =
          RefNope512Attention(q_owner, deq_fp8[o], mask_owner, kD, rows, kHeads, cells, scale);
      std::vector<float> got(
          multi->values.begin() + static_cast<std::ptrdiff_t>(o * owner_elems),
          multi->values.begin() + static_cast<std::ptrdiff_t>((o + 1) * owner_elems));
      const double nmse = Nmse(got, want);
      const double worst = WorstGap(got, want);
      max_nmse = std::max(max_nmse, nmse);
      max_worst = std::max(max_worst, worst);
      EXPECT_LE(nmse, kMaxNmse) << "owner=" << o << " rows=" << rows << " worst=" << worst;
    }
    std::printf(
        "MultiOwnerFp8Mla D=512/512 H=64 owners=4 rows=%lu (total=%lu): max_worst=%.2e "
        "max_nmse=%.2e\n",
        static_cast<unsigned long>(rows), static_cast<unsigned long>(total_rows), max_worst,
        max_nmse);
  }
}

// Lightning indexer prefill parity (H in {16, 32, 64}, D=128, causal + dense
// masks vs FP64 reference) and 8K prefill latency benchmark (T=8192, KV=2048,
// H=64, D=128, causal kpool=4 mask).
TEST(GlmMlaAttentionGpuTest, LightningIndexerPrefillParityAndBenchmark) {
  constexpr std::uint64_t kDim = 128;
  std::mt19937 random(31081);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 0.5F);
  const auto values = [&](std::size_t n) {
    std::vector<float> out(n);
    for (float& v : out) v = normal(random);
    return out;
  };

  for (const std::uint64_t heads : {std::uint64_t{16}, std::uint64_t{32}, std::uint64_t{64}}) {
    constexpr std::uint64_t kRows = 64;
    constexpr std::uint64_t kKv = 135;  // non-multiple of 64 to exercise tail bounds
    const std::vector<float> q_vals = values(static_cast<std::size_t>(kDim * heads * kRows));
    const std::vector<float> k_vals = values(static_cast<std::size_t>(kDim * kKv));
    const std::vector<float> w_vals = values(static_cast<std::size_t>(heads * kRows));
    std::vector<float> mask(static_cast<std::size_t>(kKv * kRows),
                            -std::numeric_limits<float>::infinity());
    for (std::uint64_t r = 0; r < kRows; ++r) {
      // Causal-like prefix with all-masked upper-right tiles and partial diagonal tiles.
      const std::uint64_t lim = std::min<std::uint64_t>(kKv, (r + 1) * 2);
      for (std::uint64_t c = 0; c < lim; ++c) {
        mask[static_cast<std::size_t>(r * kKv + c)] = 0.0F;
      }
    }

    ir::Builder b;
    b.SetOwner(0);
    (void)b.State(ir::Dense(format::Encoding::kF32, ir::ShapeOf({16, 1})), {.segment = 0}, "state");
    const auto q =
        b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kDim, heads, kRows, 1})), "idx_q");
    const auto k =
        b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kDim, 1, kKv, 1})), "idx_k");
    const auto w =
        b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({heads, kRows, 1, 1})), "idx_w");
    const auto m =
        b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kKv, kRows})), "idx_mask");
    b.Output(b.IndexScore(q, k, w, m));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;

    Bindings bind;
    bind.values.emplace_back(q, q_vals);
    bind.values.emplace_back(k, k_vals);
    bind.values.emplace_back(w, w_vals);
    bind.values.emplace_back(m, mask);

    const auto ran = RunOnGpu(*graph, bind);
    ASSERT_TRUE(ran) << ran.error();
    ASSERT_EQ(ran->values.size(), static_cast<std::size_t>(kKv * kRows));

    // FP64 reference over F16-rounded K.
    double err2 = 0.0;
    double ref2 = 0.0;
    double worst = 0.0;
    for (std::uint64_t r = 0; r < kRows; ++r) {
      for (std::uint64_t c = 0; c < kKv; ++c) {
        const std::size_t idx = static_cast<std::size_t>(r * kKv + c);
        const float got = ran->values[idx];
        if (std::isinf(mask[idx]) && mask[idx] < 0.0F) {
          EXPECT_TRUE(std::isinf(got) && got < 0.0F) << "H=" << heads << " r=" << r << " c=" << c;
          continue;
        }
        double score = 0.0;
        for (std::uint64_t h = 0; h < heads; ++h) {
          double dot = 0.0;
          for (std::uint64_t d = 0; d < kDim; ++d) {
            const float qv = q_vals[static_cast<std::size_t>((r * heads + h) * kDim + d)];
            const float kv = ggml_fp16_to_fp32(
                ggml_fp32_to_fp16(k_vals[static_cast<std::size_t>(c * kDim + d)]));
            dot += static_cast<double>(qv) * static_cast<double>(kv);
          }
          if (dot > 0.0) {
            score += dot * static_cast<double>(w_vals[static_cast<std::size_t>(r * heads + h)]);
          }
        }
        const double diff = static_cast<double>(got) - score;
        err2 += diff * diff;
        ref2 += score * score;
        worst = std::max(worst, std::abs(diff));
      }
    }
    const double nmse = ref2 > 0.0 ? (err2 / ref2) : err2;
    EXPECT_LE(nmse, 5e-4) << "H=" << heads << " worst=" << worst;
    std::printf("LightningIndexer Parity H=%2lu T=%lu KV=%lu: worst=%.2e nmse=%.2e\n",
                static_cast<unsigned long>(heads), static_cast<unsigned long>(kRows),
                static_cast<unsigned long>(kKv), worst, nmse);
  }

  // 8K prefill causal benchmark (T=8192, KV=2048, H=64, D=128, kpool=4 causal mask).
  {
    constexpr std::uint64_t kHeads = 64;
    constexpr std::uint64_t kRows = 8192;
    constexpr std::uint64_t kKv = 2048;
    const auto det = [](std::size_t n) {
      std::vector<float> v(n);
      for (std::size_t i = 0; i < n; ++i) {
        v[i] = static_cast<float>(static_cast<int>(i % 31) - 15) * 0.05F;
      }
      return v;
    };
    std::vector<float> mask(static_cast<std::size_t>(kKv * kRows),
                            -std::numeric_limits<float>::infinity());
    for (std::uint64_t r = 0; r < kRows; ++r) {
      const std::uint64_t groups = (r + 1) / 4;
      for (std::uint64_t g = 0; g < groups && g < kKv; ++g) {
        mask[static_cast<std::size_t>(r * kKv + g)] = 0.0F;
      }
    }
    ir::Builder b;
    b.SetOwner(0);
    (void)b.State(ir::Dense(format::Encoding::kF32, ir::ShapeOf({16, 1})), {.segment = 0}, "state");
    const auto q =
        b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kDim, kHeads, kRows, 1})), "idx_q");
    const auto k =
        b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kDim, 1, kKv, 1})), "idx_k");
    const auto w =
        b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kHeads, kRows, 1, 1})), "idx_w");
    const auto m =
        b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kKv, kRows})), "idx_mask");
    b.Output(b.IndexScore(q, k, w, m));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;

    Bindings bind;
    bind.values.emplace_back(q, det(static_cast<std::size_t>(kDim * kHeads * kRows)));
    bind.values.emplace_back(k, det(static_cast<std::size_t>(kDim * kKv)));
    bind.values.emplace_back(w, det(static_cast<std::size_t>(kHeads * kRows)));
    bind.values.emplace_back(m, mask);

    std::set<std::string> impls;
    const auto ms = TimeOnGpu(*graph, bind, 2, 5, &impls);
    ASSERT_TRUE(ms) << ms.error();
    std::printf("Bench LightningIndexer T=8192 KV=2048 H=64 D=128 causal: %.3f ms\n", *ms);
  }
}

TEST(GlmMlaAttentionGpuTest, Nope512DirectF16OutputParityAndBenchmark) {
  constexpr std::uint64_t kD = 512;
  constexpr std::uint64_t kHeads = 64;
  const float scale = 1.0F / std::sqrt(static_cast<float>(kD));
  std::mt19937 random(5120016);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const auto values = [&](std::size_t count, float s) {
    std::vector<float> out(count);
    for (float& v : out) v = normal(random) * s;
    return out;
  };
  auto& gpu = Gpu::Instance();

  const auto make_f16_out = [&](Device& mem, ggml_context* ctx, ggml_tensor* q, ggml_tensor* k,
                                ggml_tensor* v, ggml_tensor* mask) {
    ggml_tensor* out = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0F, 0.0F);
    out->type = GGML_TYPE_F16;
    out->nb[0] = sizeof(ggml_fp16_t);
    out->nb[1] = out->nb[0] * static_cast<std::size_t>(out->ne[0]);
    out->nb[2] = out->nb[1] * static_cast<std::size_t>(out->ne[1]);
    out->nb[3] = out->nb[2] * static_cast<std::size_t>(out->ne[2]);
    return PlaceDirectTensor<ggml_fp16_t>(mem, out);
  };

  // 1. Parity across all three kernel paths (MlaMmaSplitKernel single-split,
  //    MlaDecodeCombineKernel multi-split, and LaunchFa2Nope512Prefill),
  //    for both F16 KV (ggml.flash_attn_ext.mma_mla) and FP8 KV (llmp.flash_attn_ext.mla_fp8).
  struct Case {
    const char* label;
    std::uint64_t rows;
    std::uint64_t cells;
    bool causal;
    bool sparse;
  };
  const std::array<Case, 3> cases{{
      {.label = "MlaMmaSplit(single)", .rows = 32, .cells = 512, .causal = false, .sparse = true},
      {.label = "MlaDecodeCombine(split-K)",
       .rows = 1,
       .cells = 4096,
       .causal = false,
       .sparse = false},
      {.label = "Fa2Nope512Prefill", .rows = 128, .cells = 512, .causal = true, .sparse = false},
  }};

  for (const Case& c : cases) {
    const std::vector<float> q_f32 = values(static_cast<std::size_t>(kD * c.rows * kHeads), 0.35F);
    const std::vector<float> kv_f32 = values(static_cast<std::size_t>(kD * c.cells), 0.35F);
    const std::vector<float> mask = MakeNopeMask(c.rows, c.cells, c.sparse);
    std::vector<ggml_fp16_t> kv_f16(kv_f32.size());
    for (std::size_t i = 0; i < kv_f32.size(); ++i) kv_f16[i] = ggml_fp32_to_fp16(kv_f32[i]);
    std::vector<std::uint8_t> raw_fp8;
    std::vector<float> deq_fp8;
    EncodeNope512Fp8Cells(kv_f32, c.cells, raw_fp8, deq_fp8);

    for (const bool fp8 : {false, true}) {
      Device mem;
      auto arena = kg::TensorArena::Create(32);
      ASSERT_TRUE(arena) << arena.error().detail;
      ggml_context* ctx = arena->context();

      auto* q = PlaceDirectTensor(
          mem,
          ggml_new_tensor_3d(ctx, GGML_TYPE_F32, static_cast<std::int64_t>(kD),
                             static_cast<std::int64_t>(c.rows), static_cast<std::int64_t>(kHeads)),
          q_f32);
      ggml_tensor* k_3d = nullptr;
      ggml_tensor* v_3d = nullptr;
      if (fp8) {
        constexpr std::uint64_t kCellBytes = kg::MlaFp8CellBytes(kD, 0);
        auto* k_cache = PlaceDirectTensor(
            mem,
            ggml_new_tensor_2d(ctx, GGML_TYPE_I8, static_cast<std::int64_t>(kCellBytes),
                               static_cast<std::int64_t>(c.cells)),
            raw_fp8);
        k_3d = ggml_view_3d(ctx, k_cache, static_cast<std::int64_t>(kD),
                            static_cast<std::int64_t>(c.cells), 1, k_cache->nb[1],
                            k_cache->nb[1] * static_cast<std::size_t>(c.cells), 0);
        v_3d = ggml_view_3d(ctx, k_cache, static_cast<std::int64_t>(kD),
                            static_cast<std::int64_t>(c.cells), 1, k_cache->nb[1],
                            k_cache->nb[1] * static_cast<std::size_t>(c.cells), 0);
        kg::TensorArena::Bind(k_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
        kg::TensorArena::Bind(v_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
      } else {
        auto* k_cache =
            PlaceDirectTensor(mem,
                              ggml_new_tensor_2d(ctx, GGML_TYPE_F16, static_cast<std::int64_t>(kD),
                                                 static_cast<std::int64_t>(c.cells)),
                              kv_f16);
        k_3d = ggml_view_3d(ctx, k_cache, static_cast<std::int64_t>(kD),
                            static_cast<std::int64_t>(c.cells), 1, k_cache->nb[1],
                            k_cache->nb[1] * static_cast<std::size_t>(c.cells), 0);
        v_3d = ggml_view_3d(ctx, k_cache, static_cast<std::int64_t>(kD),
                            static_cast<std::int64_t>(c.cells), 1, k_cache->nb[1],
                            k_cache->nb[1] * static_cast<std::size_t>(c.cells), 0);
        kg::TensorArena::Bind(k_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
        kg::TensorArena::Bind(v_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
      }
      auto* mask_dev = PlaceMaskTensor(mem, ctx, c.rows, c.cells, mask, /*misalign_mask=*/false);
      auto* out_f32 = PlaceDirectTensor<float>(
          mem, ggml_flash_attn_ext(ctx, q, k_3d, v_3d, mask_dev, scale, 0.0F, 0.0F));
      auto* out_f16 = make_f16_out(mem, ctx, q, k_3d, v_3d, mask_dev);
      for (ggml_tensor* o : {out_f32, out_f16}) {
        ggml_prec_set_acc(o, GGML_PREC_F32);
        if (fp8) kg::SetMlaFp8Split(o);
        if (c.causal) kg::SetFlashAttnCausalMask(o);
      }

      if (fp8) {
        ASSERT_TRUE(kg::CheckFlashAttnMlaFp8(out_f32).has_value());
        ASSERT_TRUE(kg::CheckFlashAttnMlaFp8(out_f16).has_value());
        ASSERT_TRUE(kg::FlashAttnMlaFp8(gpu.launch(), out_f32).has_value());
        ASSERT_TRUE(kg::FlashAttnMlaFp8(gpu.launch(), out_f16).has_value());
      } else {
        ASSERT_TRUE(kg::CheckFlashAttnMmaMla(out_f32).has_value());
        ASSERT_TRUE(kg::CheckFlashAttnMmaMla(out_f16).has_value());
        ASSERT_TRUE(kg::FlashAttnMmaMla(gpu.launch(), out_f32).has_value());
        ASSERT_TRUE(kg::FlashAttnMmaMla(gpu.launch(), out_f16).has_value());
      }
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      gpu.Finish();

      const std::size_t total = static_cast<std::size_t>(kD * kHeads * c.rows);
      std::vector<float> got_f32(total);
      std::vector<ggml_fp16_t> got_f16(total);
      EXPECT_EQ(
          cudaMemcpy(got_f32.data(), out_f32->data, total * sizeof(float), cudaMemcpyDeviceToHost),
          cudaSuccess);
      EXPECT_EQ(cudaMemcpy(got_f16.data(), out_f16->data, total * sizeof(ggml_fp16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      double worst = 0.0;
      for (std::size_t i = 0; i < total; ++i) {
        const double ref_f16 =
            static_cast<double>(ggml_fp16_to_fp32(ggml_fp32_to_fp16(got_f32[i])));
        const double act_f16 = static_cast<double>(ggml_fp16_to_fp32(got_f16[i]));
        worst = std::max(worst, std::abs(act_f16 - ref_f16));
      }
      EXPECT_LE(worst, 1e-3) << c.label << (fp8 ? " FP8" : " F16");
      std::printf("Nope512 kOutF16 parity %-26s %s: max_abs_vs_f32_rounded=%.2e\n", c.label,
                  fp8 ? "FP8" : "F16", worst);
    }
  }

  // 2. 8K prefill split timing: 2048 dense causal prefix (FA2) + 6144 sparse suffix (MlaMmaSplit),
  //    F32 output vs direct F16 output (kOutF16 = true).
  {
    constexpr std::uint64_t kCells = 8192;
    const std::vector<float> kv_f32 = values(static_cast<std::size_t>(kD * kCells), 0.35F);
    std::vector<ggml_fp16_t> kv_f16(kv_f32.size());
    for (std::size_t i = 0; i < kv_f32.size(); ++i) kv_f16[i] = ggml_fp32_to_fp16(kv_f32[i]);

    for (const bool prefix : {true, false}) {
      const std::uint64_t rows = prefix ? 2048 : 6144;
      const std::vector<float> q_f32 = values(static_cast<std::size_t>(kD * rows * kHeads), 0.35F);
      const std::vector<float> mask = MakeNopeMask(rows, kCells, /*sparse=*/!prefix);
      for (const bool out_f16_flag : {false, true}) {
        Device mem;
        auto arena = kg::TensorArena::Create(32);
        ASSERT_TRUE(arena) << arena.error().detail;
        ggml_context* ctx = arena->context();
        auto* q = PlaceDirectTensor(
            mem,
            ggml_new_tensor_3d(ctx, GGML_TYPE_F32, static_cast<std::int64_t>(kD),
                               static_cast<std::int64_t>(rows), static_cast<std::int64_t>(kHeads)),
            q_f32);
        auto* k_cache =
            PlaceDirectTensor(mem,
                              ggml_new_tensor_2d(ctx, GGML_TYPE_F16, static_cast<std::int64_t>(kD),
                                                 static_cast<std::int64_t>(kCells)),
                              kv_f16);
        auto* k_3d = ggml_view_3d(ctx, k_cache, static_cast<std::int64_t>(kD),
                                  static_cast<std::int64_t>(kCells), 1, k_cache->nb[1],
                                  k_cache->nb[1] * static_cast<std::size_t>(kCells), 0);
        auto* v_3d = ggml_view_3d(ctx, k_cache, static_cast<std::int64_t>(kD),
                                  static_cast<std::int64_t>(kCells), 1, k_cache->nb[1],
                                  k_cache->nb[1] * static_cast<std::size_t>(kCells), 0);
        kg::TensorArena::Bind(k_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
        kg::TensorArena::Bind(v_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
        auto* mask_dev = PlaceMaskTensor(mem, ctx, rows, kCells, mask, /*misalign_mask=*/false);
        ggml_tensor* out =
            out_f16_flag
                ? make_f16_out(mem, ctx, q, k_3d, v_3d, mask_dev)
                : PlaceDirectTensor<float>(
                      mem, ggml_flash_attn_ext(ctx, q, k_3d, v_3d, mask_dev, scale, 0.0F, 0.0F));
        ggml_prec_set_acc(out, GGML_PREC_F32);
        if (prefix) kg::SetFlashAttnCausalMask(out);
        ASSERT_TRUE(kg::CheckFlashAttnMmaMla(out).has_value());

        for (int i = 0; i < 2; ++i) {
          ASSERT_TRUE(kg::FlashAttnMmaMla(gpu.launch(), out).has_value());
        }
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<double> times_ms;
        for (int s = 0; s < 5; ++s) {
          const auto t0 = std::chrono::steady_clock::now();
          ASSERT_TRUE(kg::FlashAttnMmaMla(gpu.launch(), out).has_value());
          EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          const auto t1 = std::chrono::steady_clock::now();
          times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        gpu.Finish();
        std::sort(times_ms.begin(), times_ms.end());
        std::printf("Bench Nope512 F16KV T=%lu KV=%lu %s out=%s: %.3f ms\n",
                    static_cast<unsigned long>(rows), static_cast<unsigned long>(kCells),
                    prefix ? "causal    " : "sparse2048", out_f16_flag ? "F16" : "F32",
                    times_ms[times_ms.size() / 2]);
      }
    }
  }
}

TEST(GlmMlaAttentionGpuTest, Wave7CF16CublasGemmOverridesGpuParity) {
  auto& gpu = Gpu::Instance();
  std::mt19937 random(7070016);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const auto fill_f32 = [&](std::size_t n) {
    std::vector<float> out(n);
    for (float& v : out) v = normal(random) * 0.25F;
    return out;
  };
  const auto to_f16 = [](const std::vector<float>& src) {
    std::vector<ggml_fp16_t> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) dst[i] = ggml_fp32_to_fp16(src[i]);
    return dst;
  };

  struct Case {
    const char* label;
    std::int64_t k;
    std::int64_t n;
    std::int64_t m;
    std::int64_t batch;
  };
  const std::array<Case, 1> cases{{
      {.label = "MLA W_vb [512,128,64]x[512,16,64]", .k = 512, .n = 128, .m = 16, .batch = 64},
  }};

  for (const Case& c : cases) {
    const std::vector<float> w_f32 = fill_f32(static_cast<std::size_t>(c.k * c.n * c.batch));
    const std::vector<ggml_fp16_t> w_f16 = to_f16(w_f32);
    const std::vector<float> x_f32 = fill_f32(static_cast<std::size_t>(c.k * c.m * c.batch));

    Device mem;
    auto arena = kg::TensorArena::Create(16);
    ASSERT_TRUE(arena) << arena.error().detail;
    ggml_context* ctx = arena->context();
    ggml_tensor* w =
        PlaceDirectTensor(mem, ggml_new_tensor_3d(ctx, GGML_TYPE_F16, c.k, c.n, c.batch), w_f16);
    ggml_tensor* x =
        PlaceDirectTensor(mem, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.k, c.m, c.batch), x_f32);
    ggml_tensor* dst = PlaceDirectTensor<float>(mem, ggml_mul_mat(ctx, w, x));

    const auto plan = kg::PlanMulMatCublas(gpu.launch(), dst);
    ASSERT_TRUE(plan.has_value()) << c.label << ": " << plan.error().detail;
    const auto status = kg::MulMatCublas(gpu.launch(), dst);
    ASSERT_TRUE(status.has_value()) << c.label << ": " << status.error().detail;
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    gpu.Finish();

    const std::size_t total = static_cast<std::size_t>(c.n * c.m * c.batch);
    std::vector<float> got(total);
    EXPECT_EQ(cudaMemcpy(got.data(), dst->data, total * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);

    double err_sq = 0.0;
    double ref_sq = 0.0;
    double worst = 0.0;
    for (std::int64_t b = 0; b < c.batch; ++b) {
      for (std::int64_t col = 0; col < c.m; ++col) {
        for (std::int64_t row = 0; row < c.n; ++row) {
          double acc = 0.0;
          const std::size_t w_off = static_cast<std::size_t>((b * c.n + row) * c.k);
          const std::size_t x_off = static_cast<std::size_t>((b * c.m + col) * c.k);
          for (std::int64_t kk = 0; kk < c.k; ++kk) {
            acc += static_cast<double>(
                       ggml_fp16_to_fp32(w_f16[w_off + static_cast<std::size_t>(kk)])) *
                   static_cast<double>(x_f32[x_off + static_cast<std::size_t>(kk)]);
          }
          const double act =
              static_cast<double>(got[static_cast<std::size_t>((b * c.m + col) * c.n + row)]);
          const double diff = act - acc;
          err_sq += diff * diff;
          ref_sq += acc * acc;
          worst = std::max(worst, std::abs(diff));
        }
      }
    }
    const double nmse = ref_sq > 0.0 ? err_sq / ref_sq : err_sq;
    EXPECT_LE(nmse, 1e-5) << c.label;
    EXPECT_LE(worst, 5e-2) << c.label;
    std::printf("Wave7C F16 cuBLAS override %-36s: worst=%.2e nmse=%.2e\n", c.label, worst, nmse);
  }
}

TEST(GlmMlaAttentionGpuTest, Wave9CF16Mxfp8ComponentEmissionAndPlanning) {
  namespace cp = llmp::components;
  namespace sp = llmp::spec;
  const auto p_val = [](std::string name, auto val) {
    return sp::Param{.name = std::move(name), .value = val};
  };

  // 1. attention.mla (NoPE, absorbed prefill, EXL3 q_b & output, F16 kv_b): q_b and w_vb keep F32
  // output when consuming/producing weight is EXL3 (F16 compounds with EXL3 MXFP8 reconstruction).
  {
    std::vector<sp::Param> params{
        p_val("cache", std::string("latent")),
        p_val("eps", 1e-5),
        p_val("heads", std::int64_t{4}),
        p_val("kv_encoding", std::string("fp8")),
        p_val("kv_lora_rank", std::int64_t{512}),
        p_val("nope", true),
        p_val("placement", std::string("pre")),
        p_val("q_lora_rank", std::int64_t{128}),
        p_val("qk_nope_dim", std::int64_t{128}),
        p_val("qk_rope_dim", std::int64_t{0}),
        p_val("split_kv_b", false),
        p_val("v_dim", std::int64_t{128}),
    };
    std::ranges::sort(params,
                      [](const sp::Param& a, const sp::Param& b) { return a.name < b.name; });
    const sp::ComponentRef cref{.kind = "attention.mla", .version = 1, .params = std::move(params)};
    const cp::StageFacts facts{.width = 256, .context = 8192};
    auto in = cp::MakeInstance(cref, facts, cp::Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    const auto shapes = in->def->shapes(*in);
    ASSERT_TRUE(shapes.has_value()) << shapes.error();
    std::vector<format::TensorFormat> formats(in->def->roles.size(),
                                              ir::Dense(format::Encoding::kF32, ir::ShapeOf({1})));
    for (const cp::RoleShape& r : *shapes) {
      const std::string_view name = in->def->roles[r.role].name;
      if (name == "q_b" || name == "output") {
        format::TensorFormat tf{};
        tf.encoding = format::Encoding::kExl3Trellis;
        tf.layout = format::Layout::kExl3Tiles;
        tf.shape = format::Shape{.ne = r.ne, .rank = r.rank};
        tf.params.k_bits = 4;
        tf.params.codebook = format::Codebook::kMcg;
        formats[r.role] = tf;
      } else if (name == "kv_b") {
        formats[r.role] =
            ir::Dense(format::Encoding::kF16, format::Shape{.ne = r.ne, .rank = r.rank});
      } else {
        formats[r.role] =
            ir::Dense(format::Encoding::kF32, format::Shape{.ne = r.ne, .rank = r.rank});
      }
    }
    const planner::StepShape shape{
        .segments = {planner::Segment{
            .slot = 0, .rows = 256, .past = 4096, .read_cells = 4352, .outputs = 256}}};
    const model::StateContract contract = in->def->state(*in);
    const std::vector<std::uint64_t> cells(contract.tensors.size(), 8192);
    const cp::ComponentInputs ci{.mla_prefill = cp::MlaPrefill::kAbsorbed, .device_arch = 121};
    auto built = cp::BuildComponent(*in, shape, formats, cells, ci);
    ASSERT_TRUE(built.has_value()) << built.error();
    int exl3_matmuls = 0;
    bool all_exl3_f32 = true;
    bool o_in_f32 = false;
    for (const ir::Node& n : built->step.graph.nodes()) {
      if (n.key == ir::Primitive(ir::Op::kMatMul) && n.nsrc == 2 && n.nout == 1) {
        const auto& wd = built->step.graph.tensor(n.src[0]);
        if (wd.format.encoding == format::Encoding::kExl3Trellis) {
          ++exl3_matmuls;
          if (built->step.graph.tensor(n.out[0]).format.encoding != format::Encoding::kF32) {
            all_exl3_f32 = false;
          }
          // Output projection `o` takes v_flat (w_vb output) as src[1]; verify it stays F32.
          if (wd.ne(0) == 512 && wd.ne(1) == 256) {
            o_in_f32 = built->step.graph.tensor(n.src[1]).format.encoding == format::Encoding::kF32;
          }
        }
      }
    }
    EXPECT_EQ(exl3_matmuls, 2);
    EXPECT_TRUE(all_exl3_f32) << "EXL3 q_b and o MatMuls should keep F32 outputs";
    EXPECT_TRUE(o_in_f32) << "w_vb output feeding EXL3 o should stay F32";
  }

  // 2. attention.kda (fused_qkv, EXL3 qkv, rows >= 128): qkv keeps F32 output.
  {
    std::vector<sp::Param> params{
        p_val("a_log", false),
        p_val("conv", std::int64_t{4}),
        p_val("eps", 1e-5),
        p_val("f_rank", std::int64_t{128}),
        p_val("fused_qkv", true),
        p_val("g_rank", std::int64_t{128}),
        p_val("head_dim", std::int64_t{128}),
        p_val("heads", std::int64_t{4}),
        p_val("output_gate", std::string("sigmoid")),
        p_val("placement", std::string("pre")),
    };
    std::ranges::sort(params,
                      [](const sp::Param& a, const sp::Param& b) { return a.name < b.name; });
    const sp::ComponentRef cref{.kind = "attention.kda", .version = 1, .params = std::move(params)};
    const std::array<std::string, 1> kda_folds{"ssm.a_neg_exp"};
    const cp::StageFacts facts{.width = 256, .context = 8192, .folds = kda_folds};
    auto in = cp::MakeInstance(cref, facts, cp::Site::kLayer, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    const auto shapes = in->def->shapes(*in);
    ASSERT_TRUE(shapes.has_value()) << shapes.error();
    std::vector<format::TensorFormat> formats(in->def->roles.size(),
                                              ir::Dense(format::Encoding::kF32, ir::ShapeOf({1})));
    for (const cp::RoleShape& r : *shapes) {
      const std::string_view name = in->def->roles[r.role].name;
      if (name == "qkv") {
        format::TensorFormat tf{};
        tf.encoding = format::Encoding::kExl3Trellis;
        tf.layout = format::Layout::kExl3Tiles;
        tf.shape = format::Shape{.ne = r.ne, .rank = r.rank};
        tf.params.k_bits = 4;
        tf.params.codebook = format::Codebook::kMcg;
        formats[r.role] = tf;
      } else {
        formats[r.role] =
            ir::Dense(format::Encoding::kF32, format::Shape{.ne = r.ne, .rank = r.rank});
      }
    }
    const planner::StepShape shape{
        .segments = {
            planner::Segment{.slot = 0, .rows = 256, .past = 0, .read_cells = 1, .outputs = 256}}};
    const model::StateContract contract = in->def->state(*in);
    const std::vector<std::uint64_t> cells(contract.tensors.size(), 1);
    const cp::ComponentInputs ci{.device_arch = 121};
    auto built = cp::BuildComponent(*in, shape, formats, cells, ci);
    ASSERT_TRUE(built.has_value()) << built.error();
    bool saw_f32_qkv = false;
    for (const ir::Node& n : built->step.graph.nodes()) {
      if (n.key == ir::Primitive(ir::Op::kMatMul) && n.nsrc == 2 && n.nout == 1) {
        if (built->step.graph.tensor(n.src[0]).format.encoding == format::Encoding::kExl3Trellis) {
          saw_f32_qkv =
              built->step.graph.tensor(n.out[0]).format.encoding == format::Encoding::kF32;
        }
      }
    }
    EXPECT_TRUE(saw_f32_qkv) << "EXL3 qkv MatMul should keep F32 output";
  }
}

TEST(GlmMlaAttentionGpuTest, Wave10CIndexerSparseMaskBitExactAndBench) {
  struct Case {
    const char* name;
    std::uint32_t rows;
    std::uint32_t read;
    std::uint32_t read_groups;
    std::uint32_t top_groups;
    std::uint32_t ratio;
    bool select_tail;
  };
  const std::array<Case, 6> cases{{
      {"C1_8k_tail", 1, 8192, 2048, 512, 4, true},
      {"PF_8k_tail", 8192, 8192, 2048, 512, 4, true},
      {"PF_8k_notail", 8192, 8192, 2048, 512, 4, false},
      {"unaligned_exp_lt_read", 7, 37, 9, 4, 4, true},
      {"unaligned_exp_gt_read", 7, 35, 9, 4, 4, true},
      {"generic_ratio3_tail", 5, 29, 10, 4, 3, true},
  }};

  const float neg_inf = -std::numeric_limits<float>::infinity();
  for (const Case& c : cases) {
    ir::Builder b;
    b.SetOwner(0);
    const auto best =
        b.Input(ir::Dense(format::Encoding::kI32, ir::ShapeOf({c.top_groups, c.rows})), "best");
    const auto gmask =
        b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({c.read_groups, c.rows})), "gmask");
    const auto cm_rows =
        b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({c.read, c.rows})), "cm_rows");
    ir::TensorId tail_ids{};
    if (c.select_tail) {
      tail_ids = b.Input(ir::Dense(format::Encoding::kI32, ir::ShapeOf({c.ratio - 1, c.rows})),
                         "tail_ids");
    }
    const ir::IndexerSparseMaskParams params{
        .ratio = c.ratio,
        .read = c.read,
        .read_groups = c.read_groups,
        .select_tail = c.select_tail ? 1U : 0U,
    };
    const ir::TensorId mask = c.select_tail
                                  ? b.Fused(ir::FusedKind::kIndexerSparseMask,
                                            std::array{best, gmask, cm_rows, tail_ids}, params)[0]
                                  : b.Fused(ir::FusedKind::kIndexerSparseMask,
                                            std::array{best, gmask, cm_rows}, params)[0];
    b.Output(b.Convert(mask, format::Encoding::kF32));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << c.name << ": " << graph.error().detail;

    std::mt19937 rng(1000U + c.rows + c.read + c.ratio);  // NOLINT(bugprone-random-generator-seed)
    std::vector<std::int64_t> best_data(static_cast<std::size_t>(c.top_groups) * c.rows);
    for (std::uint32_t r = 0; r < c.rows; ++r) {
      for (std::uint32_t i = 0; i < c.top_groups; ++i) {
        best_data[(static_cast<std::size_t>(r) * c.top_groups) + i] =
            static_cast<std::int64_t>(rng() % c.read_groups);
      }
    }
    std::vector<float> gmask_data(static_cast<std::size_t>(c.read_groups) * c.rows, 0.0F);
    for (std::uint32_t r = 0; r < c.rows; ++r) {
      const std::uint32_t lim = std::min(c.read_groups, (r / c.ratio) + 1U);
      for (std::uint32_t g = lim; g < c.read_groups; ++g) {
        gmask_data[(static_cast<std::size_t>(r) * c.read_groups) + g] = neg_inf;
      }
    }
    std::vector<float> cm_data(static_cast<std::size_t>(c.read) * c.rows, 0.0F);
    for (std::uint32_t r = 0; r < c.rows; ++r) {
      const std::uint32_t pos = std::min(c.read - 1U, r);
      for (std::uint32_t t = pos + 1U; t < c.read; ++t) {
        cm_data[(static_cast<std::size_t>(r) * c.read) + t] = neg_inf;
      }
    }
    std::vector<std::int64_t> tail_data;
    if (c.select_tail) {
      tail_data.resize(static_cast<std::size_t>(c.ratio - 1) * c.rows, 0);
      for (std::uint32_t r = 0; r < c.rows; ++r) {
        const std::uint32_t pos = std::min(c.read - 1U, r);
        const std::uint32_t base = ((pos + 1U) / c.ratio) * c.ratio;
        for (std::uint32_t j = 0; j < c.ratio - 1; ++j) {
          const std::uint32_t t = base + j;
          tail_data[(static_cast<std::size_t>(r) * (c.ratio - 1)) + j] =
              (t <= pos && t < c.read) ? static_cast<std::int64_t>(t + 1U) : 0;
        }
      }
    }

    Bindings bind;
    bind.ints.emplace_back(best, best_data);
    bind.values.emplace_back(gmask, gmask_data);
    bind.values.emplace_back(cm_rows, cm_data);
    if (c.select_tail) bind.ints.emplace_back(tail_ids, tail_data);

    const auto fused = RunOnGpu(*graph, bind);
    ASSERT_TRUE(fused) << c.name << ": " << fused.error();
    EXPECT_TRUE(fused->implementations.contains("llmp.mla.indexer_sparse_mask")) << c.name;

    auto expanded = ir::ExpandWithMap(*graph, true);
    ASSERT_TRUE(expanded) << c.name << ": " << expanded.error().detail;
    Bindings moved;
    for (const auto& [id, vals] : bind.values) moved.values.emplace_back(expanded->map[id.v], vals);
    for (const auto& [id, ints] : bind.ints) moved.ints.emplace_back(expanded->map[id.v], ints);
    const auto unfused = RunOnGpu(expanded->graph, moved);
    ASSERT_TRUE(unfused) << c.name << ": " << unfused.error();
    EXPECT_FALSE(unfused->implementations.contains("llmp.mla.indexer_sparse_mask")) << c.name;

    ASSERT_EQ(fused->values.size(), unfused->values.size()) << c.name;
    std::size_t diffs = 0;
    for (std::size_t i = 0; i < fused->values.size(); ++i) {
      std::uint32_t a = 0;
      std::uint32_t d = 0;
      std::memcpy(&a, &fused->values[i], sizeof(a));
      std::memcpy(&d, &unfused->values[i], sizeof(d));
      if (a != d) {
        if (diffs == 0) {
          ADD_FAILURE() << c.name << " first bit mismatch at idx=" << i
                        << " fused=" << fused->values[i] << " unfused=" << unfused->values[i];
        }
        ++diffs;
      }
    }
    EXPECT_EQ(diffs, 0U) << c.name << " bit-exact parity failed with " << diffs << " mismatches";
  }

  // Benchmark 8K prefill (rows=8192, read=8192, kpool=4, topk=2048, select_tail=true):
  // fused llmp.mla.indexer_sparse_mask vs unfused 10-kernel decomposition.
  {
    constexpr std::uint32_t kRows = 8192;
    constexpr std::uint32_t kRead = 8192;
    constexpr std::uint32_t kRatio = 4;
    constexpr std::uint32_t kReadGroups = kRead / kRatio;
    constexpr std::uint32_t kTopGroups = 2048 / kRatio;
    ir::Builder b;
    b.SetOwner(0);
    // Use State tensors so repeated TimeOnGpu iterations never recycle the input slots.
    const auto best = b.State(ir::Dense(format::Encoding::kI32, ir::ShapeOf({kTopGroups, kRows})),
                              {.tensor = 0, .segment = 0}, "best");
    const auto gmask = b.State(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kReadGroups, kRows})),
                               {.tensor = 1, .segment = 0}, "gmask");
    const auto cm_rows = b.State(ir::Dense(format::Encoding::kF16, ir::ShapeOf({kRead, kRows})),
                                 {.tensor = 2, .segment = 0}, "cm_rows");
    const auto tail_ids =
        b.State(ir::Dense(format::Encoding::kI32, ir::ShapeOf({kRatio - 1, kRows})),
                {.tensor = 3, .segment = 0}, "tail_ids");
    const ir::IndexerSparseMaskParams params{
        .ratio = kRatio, .read = kRead, .read_groups = kReadGroups, .select_tail = 1U};
    b.Output(b.Fused(ir::FusedKind::kIndexerSparseMask, std::array{best, gmask, cm_rows, tail_ids},
                     params)[0]);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;

    std::vector<std::int64_t> best_data(static_cast<std::size_t>(kTopGroups) * kRows, 0);
    for (std::uint32_t r = 0; r < kRows; ++r) {
      for (std::uint32_t i = 0; i < kTopGroups; ++i) {
        best_data[(static_cast<std::size_t>(r) * kTopGroups) + i] =
            static_cast<std::int64_t>(i % kReadGroups);
      }
    }
    std::vector<float> gmask_data(static_cast<std::size_t>(kReadGroups) * kRows, 0.0F);
    std::vector<float> cm_data(static_cast<std::size_t>(kRead) * kRows, 0.0F);
    std::vector<std::int64_t> tail_data(static_cast<std::size_t>(kRatio - 1) * kRows, 0);

    Bindings bind;
    bind.ints.emplace_back(best, best_data);
    bind.values.emplace_back(gmask, gmask_data);
    bind.values.emplace_back(cm_rows, cm_data);
    bind.ints.emplace_back(tail_ids, tail_data);

    std::set<std::string> fused_impls;
    const auto fused_ms = TimeOnGpu(*graph, bind, 3, 10, &fused_impls);
    ASSERT_TRUE(fused_ms) << fused_ms.error();
    EXPECT_TRUE(fused_impls.contains("llmp.mla.indexer_sparse_mask"));

    auto expanded = ir::ExpandWithMap(*graph, true);
    ASSERT_TRUE(expanded) << expanded.error().detail;
    Bindings moved;
    for (const auto& [id, vals] : bind.values) moved.values.emplace_back(expanded->map[id.v], vals);
    for (const auto& [id, ints] : bind.ints) moved.ints.emplace_back(expanded->map[id.v], ints);
    std::set<std::string> unfused_impls;
    const auto unfused_ms = TimeOnGpu(expanded->graph, moved, 2, 5, &unfused_impls);
    ASSERT_TRUE(unfused_ms) << unfused_ms.error();
    EXPECT_FALSE(unfused_impls.contains("llmp.mla.indexer_sparse_mask"));

    std::println(
        "Bench IndexerSparseMask 8K (T=8192 KV=8192 kpool=4 tail=1): unfused={:.3f} ms (11L={:.2f}"
        " ms) fused={:.3f} ms (11L={:.2f} ms) speedup={:.2f}x",
        *unfused_ms, *unfused_ms * 11.0, *fused_ms, *fused_ms * 11.0, *unfused_ms / *fused_ms);
  }
}

// Encodes [576, cells] F32 K/V latents into split-precision D=576/512 FP8 cells
// (656 B/cell: 512 OCP E4M3 + 64 F16 RoPE + 4 x F32 per-128-ch scales) and
// returns both raw bytes and the exact dequantized F32 values for reference.
void EncodeMla576Fp8Cells(const std::vector<float>& kv_f32, std::uint64_t cells,
                          std::vector<std::uint8_t>& raw_out, std::vector<float>& deq_out) {
  constexpr std::uint64_t kDk = 576;
  constexpr std::uint64_t kDv = 512;
  constexpr std::uint64_t kRope = 64;
  constexpr std::uint64_t kCellBytes = kg::MlaFp8CellBytes(kDv, kRope);
  static_assert(kCellBytes == 656);
  raw_out.assign(static_cast<std::size_t>(cells * kCellBytes), 0U);
  deq_out.resize(static_cast<std::size_t>(cells * kDk));
  for (std::uint64_t c = 0; c < cells; ++c) {
    std::uint8_t* cell = raw_out.data() + (c * kCellBytes);
    for (std::uint64_t blk = 0; blk < 4; ++blk) {
      float amax = 0.0F;
      for (std::uint64_t i = 0; i < 128; ++i) {
        amax = std::max(amax, std::fabs(kv_f32[(c * kDk) + (blk * 128) + i]));
      }
      const float sc = amax > 0.0F ? (amax / 448.0F) : 1.0F;
      const float inv_sc = 1.0F / sc;
      std::memcpy(cell + kDv + (2 * kRope) + (blk * 4), &sc, sizeof(sc));
      for (std::uint64_t i = 0; i < 128; ++i) {
        const std::size_t idx = static_cast<std::size_t>((c * kDk) + (blk * 128) + i);
        const std::uint8_t code = EncodeE4M3(kv_f32[idx] * inv_sc);
        cell[(blk * 128) + i] = code;
        deq_out[idx] = DecodeE4M3(code) * sc;
      }
    }
    for (std::uint64_t i = 0; i < kRope; ++i) {
      const std::size_t idx = static_cast<std::size_t>((c * kDk) + kDv + i);
      const ggml_fp16_t h = ggml_fp32_to_fp16(kv_f32[idx]);
      std::memcpy(cell + kDv + (2 * i), &h, sizeof(h));
      deq_out[idx] = ggml_fp16_to_fp32(h);
    }
  }
}

std::vector<double> RefMla576Attention(const std::vector<float>& q, const std::vector<float>& kv,
                                       const std::vector<float>& mask, std::uint64_t rows,
                                       std::uint64_t heads, std::uint64_t cells, float scale) {
  constexpr std::uint64_t kDk = 576;
  constexpr std::uint64_t kDv = 512;
  std::vector<double> out(static_cast<std::size_t>(kDv * heads * rows), 0.0);
  std::vector<double> scores(static_cast<std::size_t>(cells));
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t h = 0; h < heads; ++h) {
      const float* q_ptr = q.data() + (((h * rows) + r) * kDk);
      double m = -std::numeric_limits<double>::infinity();
      for (std::uint64_t c = 0; c < cells; ++c) {
        const float mb = mask[(r * cells) + c];
        if (std::isinf(mb) && mb < 0.0F) {
          scores[c] = -std::numeric_limits<double>::infinity();
          continue;
        }
        const float* k_ptr = kv.data() + (c * kDk);
        double dot = 0.0;
        for (std::uint64_t i = 0; i < kDk; ++i) {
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
      double* out_ptr = out.data() + (((r * heads) + h) * kDv);
      if (l > 0.0) {
        const double inv_l = 1.0 / l;
        for (std::uint64_t c = 0; c < cells; ++c) {
          const double w = scores[c] * inv_l;
          if (w == 0.0) continue;
          const float* v_ptr = kv.data() + (c * kDk);
          for (std::uint64_t i = 0; i < kDv; ++i) {
            out_ptr[i] += w * static_cast<double>(v_ptr[i]);
          }
        }
      }
    }
  }
  return out;
}

// Item 2: Verify llmp.flash_attn_ext.mla_fp8 for D=576/512 at multi-row counts
// (rows = 5, 8, 16, 32) for both dense and sparse DSA masks against exact FP64
// reference over the dequantized split-precision FP8 KV cells.
TEST(GlmMlaAttentionGpuTest, MlaFp8D576MultiRowParity) {
  auto& gpu = Gpu::Instance();
  if ((execution::FeaturesForArch(gpu.arch()) & execution::kF16Mma) == 0U) {
    GTEST_SKIP() << "requires execution::kF16Mma";
  }

  constexpr std::uint64_t kDk = 576;
  constexpr std::uint64_t kDv = 512;
  constexpr std::uint64_t kRope = 64;
  constexpr std::uint64_t kHeads = 64;
  constexpr std::uint64_t kCells = 512;
  constexpr std::uint64_t kCellBytes = kg::MlaFp8CellBytes(kDv, kRope);
  const float scale = 1.0F / std::sqrt(256.0F);

  std::mt19937 rng(20261214U);
  std::uniform_real_distribution<float> dist(-0.35F, 0.35F);
  const auto values = [&](std::size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };

  const std::vector<float> kv_f32 = values(static_cast<std::size_t>(kDk * kCells));
  std::vector<std::uint8_t> raw_fp8;
  std::vector<float> deq_fp8;
  EncodeMla576Fp8Cells(kv_f32, kCells, raw_fp8, deq_fp8);

  for (const std::uint64_t rows : {5ULL, 8ULL, 16ULL, 32ULL}) {
    const std::vector<float> q_f32 = values(static_cast<std::size_t>(kDk * rows * kHeads));
    for (const bool sparse : {false, true}) {
      const std::vector<float> mask = MakeNopeMask(rows, kCells, sparse);
      const std::vector<double> ref =
          RefMla576Attention(q_f32, deq_fp8, mask, rows, kHeads, kCells, scale);

      Device mem;
      auto arena = kg::TensorArena::Create(32);
      ASSERT_TRUE(arena) << arena.error().detail;
      ggml_context* ctx = arena->context();

      auto* q = PlaceDirectTensor(
          mem,
          ggml_new_tensor_3d(ctx, GGML_TYPE_F32, static_cast<std::int64_t>(kDk),
                             static_cast<std::int64_t>(rows), static_cast<std::int64_t>(kHeads)),
          q_f32);
      auto* k_cache = PlaceDirectTensor(
          mem,
          ggml_new_tensor_2d(ctx, GGML_TYPE_I8, static_cast<std::int64_t>(kCellBytes),
                             static_cast<std::int64_t>(kCells)),
          raw_fp8);
      auto* k_3d = ggml_view_3d(ctx, k_cache, static_cast<std::int64_t>(kDk),
                                static_cast<std::int64_t>(kCells), 1, k_cache->nb[1],
                                k_cache->nb[1] * static_cast<std::size_t>(kCells), 0);
      auto* v_3d = ggml_view_3d(ctx, k_cache, static_cast<std::int64_t>(kDv),
                                static_cast<std::int64_t>(kCells), 1, k_cache->nb[1],
                                k_cache->nb[1] * static_cast<std::size_t>(kCells), 0);
      kg::TensorArena::Bind(k_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
      kg::TensorArena::Bind(v_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
      auto* mask_dev = PlaceMaskTensor(mem, ctx, rows, kCells, mask, /*misalign_mask=*/false);
      auto* out = PlaceDirectTensor<float>(
          mem, ggml_flash_attn_ext(ctx, q, k_3d, v_3d, mask_dev, scale, 0.0F, 0.0F));
      ggml_prec_set_acc(out, GGML_PREC_F32);
      kg::SetMlaFp8Split(out);

      ASSERT_TRUE(kg::CheckFlashAttnMlaFp8(out).has_value())
          << "rows=" << rows << " sparse=" << sparse;
      ASSERT_TRUE(kg::FlashAttnMlaFp8(gpu.launch(), out).has_value())
          << "rows=" << rows << " sparse=" << sparse;
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      gpu.Finish();

      std::vector<float> got(ref.size());
      EXPECT_EQ(
          cudaMemcpy(got.data(), out->data, got.size() * sizeof(float), cudaMemcpyDeviceToHost),
          cudaSuccess);

      double max_abs = 0.0;
      double err_sq = 0.0;
      double ref_sq = 0.0;
      for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        max_abs = std::max(max_abs, std::fabs(d));
        err_sq += d * d;
        ref_sq += ref[i] * ref[i];
      }
      const double rel_l2 = ref_sq > 0.0 ? std::sqrt(err_sq / ref_sq) : 0.0;
      EXPECT_LE(max_abs, 2e-3) << "rows=" << rows << " sparse=" << sparse;
      EXPECT_LE(rel_l2, 2e-3) << "rows=" << rows << " sparse=" << sparse;
      std::println("MlaFp8 D=576/512 rows={:2} {:6}: max_abs={:.2e} rel_l2={:.2e}", rows,
                   sparse ? "sparse" : "dense", max_abs, rel_l2);
    }
  }
}

// Item 5: Verify sparse DSA absorbed mma_mla fires for qk_rope_dim == 64
// (D=576/512, heads=64, past=8192, rows=3495, topk=2048), matches ExpandedPrefill
// numerically, and measure its kernel time vs ExpandedPrefill.
TEST(GlmMlaAttentionGpuTest, SparseDsaAbsorbedMmaMlaD576ParityAndSpeed) {
  auto& gpu = Gpu::Instance();
  if ((execution::FeaturesForArch(gpu.arch()) & execution::kF16Mma) == 0U) {
    GTEST_SKIP() << "requires execution::kF16Mma";
  }

  // Part 1: Planner check + numerical parity between sparse DSA absorbed mma_mla
  // and ExpandedPrefill on D=576/512 (heads=64, kv_lora_rank=512, qk_rope_dim=64).
  {
    constexpr std::uint64_t kDk = 576;
    constexpr std::uint64_t kDv = 512;
    constexpr std::uint64_t kHeads = 64;
    constexpr std::uint64_t kRows = 512;
    constexpr std::uint64_t kCells = 2048;  // multiple of 256 for mma_mla
    const float scale = 1.0F / std::sqrt(256.0F);

    std::mt19937 rng(20261215U);
    std::uniform_real_distribution<float> dist(-0.3F, 0.3F);
    const auto values = [&](std::size_t n) {
      std::vector<float> v(n);
      for (float& x : v) x = dist(rng);
      return v;
    };
    const std::vector<float> q_f32 = values(static_cast<std::size_t>(kDk * kRows * kHeads));
    const std::vector<float> kv_f32 = values(static_cast<std::size_t>(kDk * kCells));
    std::vector<ggml_fp16_t> kv_f16(kv_f32.size());
    for (std::size_t i = 0; i < kv_f32.size(); ++i) kv_f16[i] = ggml_fp32_to_fp16(kv_f32[i]);

    // Sparse DSA mask: 256 active keys per row (87.5% sparse).
    std::vector<float> mask(static_cast<std::size_t>(kRows * kCells),
                            -std::numeric_limits<float>::infinity());
    for (std::uint64_t r = 0; r < kRows; ++r) {
      for (std::uint64_t j = 0; j < 256; ++j) {
        const std::uint64_t c = ((r * 7) + (j * 5)) % kCells;
        mask[(r * kCells) + c] = 0.0F;
      }
    }

    Device mem;
    auto arena = kg::TensorArena::Create(32);
    ASSERT_TRUE(arena) << arena.error().detail;
    ggml_context* ctx = arena->context();
    auto* q = PlaceDirectTensor(
        mem,
        ggml_new_tensor_3d(ctx, GGML_TYPE_F32, static_cast<std::int64_t>(kDk),
                           static_cast<std::int64_t>(kRows), static_cast<std::int64_t>(kHeads)),
        q_f32);
    auto* k_cache =
        PlaceDirectTensor(mem,
                          ggml_new_tensor_2d(ctx, GGML_TYPE_F16, static_cast<std::int64_t>(kDk),
                                             static_cast<std::int64_t>(kCells)),
                          kv_f16);
    auto* k_3d = ggml_view_3d(ctx, k_cache, static_cast<std::int64_t>(kDk),
                              static_cast<std::int64_t>(kCells), 1, k_cache->nb[1],
                              k_cache->nb[1] * static_cast<std::size_t>(kCells), 0);
    auto* v_3d = ggml_view_3d(ctx, k_cache, static_cast<std::int64_t>(kDv),
                              static_cast<std::int64_t>(kCells), 1, k_cache->nb[1],
                              k_cache->nb[1] * static_cast<std::size_t>(kCells), 0);
    kg::TensorArena::Bind(k_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
    kg::TensorArena::Bind(v_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
    auto* mask_dev = PlaceMaskTensor(mem, ctx, kRows, kCells, mask, /*misalign_mask=*/false);
    auto* out = PlaceDirectTensor<float>(
        mem, ggml_flash_attn_ext(ctx, q, k_3d, v_3d, mask_dev, scale, 0.0F, 0.0F));
    ggml_prec_set_acc(out, GGML_PREC_F32);

    ASSERT_TRUE(kg::CheckFlashAttnMmaMla(out).has_value());
    ASSERT_TRUE(kg::FlashAttnMmaMla(gpu.launch(), out).has_value());
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    gpu.Finish();

    // Check first 8 rows against exact FP64 reference over F16-rounded KV.
    std::vector<float> kv_f16_f32(kv_f32.size());
    for (std::size_t i = 0; i < kv_f32.size(); ++i) kv_f16_f32[i] = ggml_fp16_to_fp32(kv_f16[i]);
    std::vector<float> got(static_cast<std::size_t>(kDv * kHeads * kRows));
    EXPECT_EQ(cudaMemcpy(got.data(), out->data, got.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);

    constexpr std::uint64_t kCheckRows = 8;
    std::vector<float> q_sub(static_cast<std::size_t>(kDk * kCheckRows * kHeads));
    for (std::uint64_t h = 0; h < kHeads; ++h) {
      for (std::uint64_t r = 0; r < kCheckRows; ++r) {
        std::copy_n(q_f32.data() + (((h * kRows) + r) * kDk), kDk,
                    q_sub.data() + (((h * kCheckRows) + r) * kDk));
      }
    }
    std::vector<float> mask_sub(mask.begin(),
                                mask.begin() + static_cast<std::ptrdiff_t>(kCheckRows * kCells));
    const std::vector<double> ref =
        RefMla576Attention(q_sub, kv_f16_f32, mask_sub, kCheckRows, kHeads, kCells, scale);
    double max_abs = 0.0;
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      const double d = static_cast<double>(got[i]) - ref[i];
      max_abs = std::max(max_abs, std::fabs(d));
      err_sq += d * d;
      ref_sq += ref[i] * ref[i];
    }
    const double rel_l2 = ref_sq > 0.0 ? std::sqrt(err_sq / ref_sq) : 0.0;
    EXPECT_LE(max_abs, 2e-3);
    EXPECT_LE(rel_l2, 2e-3);
    std::println(
        "Sparse DSA mma_mla D=576/512 parity (rows=512, cells=2048): max_abs={:.2e} "
        "rel_l2={:.2e}",
        max_abs, rel_l2);
  }

  // Part 2: Target GLM-5 / DeepSeek-V3.2 sparse DSA shape timing:
  // D=576/512, heads=64, past=8192, rows=3495, cells=11776 (padded to 256), topk=2048.
  {
    constexpr std::uint64_t kDk = 576;
    constexpr std::uint64_t kDv = 512;
    constexpr std::uint64_t kExpD = 256;
    constexpr std::uint64_t kHeads = 64;
    constexpr std::uint64_t kPast = 8192;
    constexpr std::uint64_t kRows = 3495;
    constexpr std::uint64_t kCells = 11776;  // ceil((8192 + 3495) / 256) * 256
    constexpr std::uint64_t kTopK = 2048;
    const float scale = 1.0F / std::sqrt(256.0F);

    // Build realistic sparse DSA mask (kTopK active keys per row distributed across [0, past+r]),
    // padded to 16 rows for mma_mla's rows >= 1024 mask pre-pass.
    constexpr std::uint64_t kMaskRows = ((kRows + 15U) / 16U) * 16U;
    std::vector<float> mask(static_cast<std::size_t>(kMaskRows * kCells),
                            -std::numeric_limits<float>::infinity());
    for (std::uint64_t r = 0; r < kRows; ++r) {
      const std::uint64_t limit = kPast + r + 1;
      const std::uint64_t step = std::max<std::uint64_t>(1, limit / kTopK);
      for (std::uint64_t j = 0; j < kTopK; ++j) {
        const std::uint64_t c = ((r * 3) + (j * step)) % limit;
        mask[(r * kCells) + c] = 0.0F;
      }
    }

    auto time_kernel = [&](auto&& fn) -> double {
      cudaEvent_t ev0 = nullptr;
      cudaEvent_t ev1 = nullptr;
      EXPECT_EQ(cudaEventCreate(&ev0), cudaSuccess);
      EXPECT_EQ(cudaEventCreate(&ev1), cudaSuccess);
      for (int w = 0; w < 2; ++w) fn();
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_EQ(
          cudaEventRecord(ev0, static_cast<cudaStream_t>(gpu.launch().native_stream().handle)),
          cudaSuccess);
      constexpr int kIters = 5;
      for (int it = 0; it < kIters; ++it) fn();
      EXPECT_EQ(
          cudaEventRecord(ev1, static_cast<cudaStream_t>(gpu.launch().native_stream().handle)),
          cudaSuccess);
      EXPECT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
      float ms = 0.0F;
      EXPECT_EQ(cudaEventElapsedTime(&ms, ev0, ev1), cudaSuccess);
      EXPECT_EQ(cudaEventDestroy(ev0), cudaSuccess);
      EXPECT_EQ(cudaEventDestroy(ev1), cudaSuccess);
      return static_cast<double>(ms) / kIters;
    };

    double abs_ms = 0.0;
    {
      Device mem;
      auto arena = kg::TensorArena::Create(32);
      ASSERT_TRUE(arena) << arena.error().detail;
      ggml_context* ctx = arena->context();
      auto* q = PlaceDirectTensor<float>(
          mem,
          ggml_new_tensor_3d(ctx, GGML_TYPE_F32, static_cast<std::int64_t>(kDk),
                             static_cast<std::int64_t>(kRows), static_cast<std::int64_t>(kHeads)));
      auto* k_cache = PlaceDirectTensor<ggml_fp16_t>(
          mem, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, static_cast<std::int64_t>(kDk),
                                  static_cast<std::int64_t>(kCells)));
      auto* k_3d = ggml_view_3d(ctx, k_cache, static_cast<std::int64_t>(kDk),
                                static_cast<std::int64_t>(kCells), 1, k_cache->nb[1],
                                k_cache->nb[1] * static_cast<std::size_t>(kCells), 0);
      auto* v_3d = ggml_view_3d(ctx, k_cache, static_cast<std::int64_t>(kDv),
                                static_cast<std::int64_t>(kCells), 1, k_cache->nb[1],
                                k_cache->nb[1] * static_cast<std::size_t>(kCells), 0);
      kg::TensorArena::Bind(k_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
      kg::TensorArena::Bind(v_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
      auto* mask_dev = PlaceMaskTensor(mem, ctx, kMaskRows, kCells, mask, /*misalign_mask=*/false);
      auto* out = PlaceDirectTensor<float>(
          mem, ggml_flash_attn_ext(ctx, q, k_3d, v_3d, mask_dev, scale, 0.0F, 0.0F));
      ggml_prec_set_acc(out, GGML_PREC_F32);
      ASSERT_TRUE(kg::CheckFlashAttnMmaMla(out).has_value());
      abs_ms =
          time_kernel([&] { ASSERT_TRUE(kg::FlashAttnMmaMla(gpu.launch(), out).has_value()); });
    }

    double exp_ms = 0.0;
    {
      Device mem;
      auto arena = kg::TensorArena::Create(32);
      ASSERT_TRUE(arena) << arena.error().detail;
      ggml_context* ctx = arena->context();
      auto* q = PlaceDirectTensor<float>(
          mem,
          ggml_new_tensor_3d(ctx, GGML_TYPE_F32, static_cast<std::int64_t>(kExpD),
                             static_cast<std::int64_t>(kRows), static_cast<std::int64_t>(kHeads)));
      auto* k_3d = PlaceDirectTensor<ggml_fp16_t>(
          mem,
          ggml_new_tensor_3d(ctx, GGML_TYPE_F16, static_cast<std::int64_t>(kExpD),
                             static_cast<std::int64_t>(kCells), static_cast<std::int64_t>(kHeads)));
      auto* v_3d = PlaceDirectTensor<ggml_fp16_t>(
          mem,
          ggml_new_tensor_3d(ctx, GGML_TYPE_F16, static_cast<std::int64_t>(kExpD),
                             static_cast<std::int64_t>(kCells), static_cast<std::int64_t>(kHeads)));
      auto* mask_dev = PlaceMaskTensor(mem, ctx, kMaskRows, kCells, mask, /*misalign_mask=*/false);
      auto* out = PlaceDirectTensor<float>(
          mem, ggml_flash_attn_ext(ctx, q, k_3d, v_3d, mask_dev, scale, 0.0F, 0.0F));
      ggml_prec_set_acc(out, GGML_PREC_F32);
      ASSERT_TRUE(kg::CheckFlashAttnFa2(out).has_value());
      exp_ms = time_kernel([&] { ASSERT_TRUE(kg::FlashAttnFa2(gpu.launch(), out).has_value()); });
    }

    std::println(
        "Bench Sparse DSA D=576/512 (H=64 past=8192 rows=3495 cells=11776 topk=2048): "
        "expanded_fa2={:.2f} ms absorbed_mma_mla={:.2f} ms delta={:+.2f} ms (40L={:+.1f} ms)",
        exp_ms, abs_ms, abs_ms - exp_ms, (abs_ms - exp_ms) * 40.0);
  }
}

}  // namespace
}  // namespace llmp
