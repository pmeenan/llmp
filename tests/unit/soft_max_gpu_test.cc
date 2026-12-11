// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GGML's soft_max on the GPU through planner::Plan, kernels::ggml::LowerStep
// and BoundGraph::Run (label `gpu`), against a double-precision reference.
// The harness is gpt_oss_gpu_test's.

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

// A masked soft_max row wider than the device's shared memory (review S6;
// Gemma 4 E4B's decomposed attention past about 24K cells): upstream's
// global-memory kernel (softmax.cu soft_max_f32<false>), against the scores'
// own masked softmax in double precision.
TEST(SoftMaxGpuTest, AMaskedRowWiderThanSharedMemoryMatchesTheReference) {
  constexpr std::uint64_t kCols = 32768, kRows = 3;
  // The row is wider than one block's opt-in shared memory, so upstream
  // takes its global-memory kernel (validate.cc SoftMaxSharedBytes).
  cudaDeviceProp prop{};
  ASSERT_EQ(cudaGetDeviceProperties(&prop, 0), cudaSuccess);
  ASSERT_GT((kCols + 32) * sizeof(float), prop.sharedMemPerBlockOptin);
  ir::Builder b;
  b.SetOwner(0);
  const ir::TensorId x = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kCols, kRows})));
  const ir::TensorId mask = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kCols, kRows})));
  const float scale = 0.125F;
  b.Output(b.SoftMax(x, mask, {}, {.scale = scale}));
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph.has_value());
  std::mt19937 rng(11);
  // Scaled scores of ±100: exp of them overflows F32 without the row's
  // max subtracted first.
  std::uniform_real_distribution<float> u(-800.0F, 800.0F);
  std::vector<float> xs(kCols * kRows), ms(kCols * kRows, 0.0F);
  for (float& v : xs) v = u(rng);
  // Each row sees a causal-like prefix of its own length.
  for (std::uint64_t r = 0; r < kRows; ++r)
    for (std::uint64_t c = kCols - 1000 * (r + 1); c < kCols; ++c)
      ms[(r * kCols) + c] = -std::numeric_limits<float>::infinity();
  Bindings bind;
  bind.values = {{x, xs}, {mask, ms}};
  auto ran = RunOnGpu(*graph, bind);
  ASSERT_TRUE(ran.has_value()) << ran.error();
  EXPECT_TRUE(ran->implementations.contains("ggml.soft_max"));
  std::vector<double> want(kCols * kRows);
  for (std::uint64_t r = 0; r < kRows; ++r) {
    double top = -INFINITY;
    for (std::uint64_t c = 0; c < kCols; ++c) {
      const double v = (static_cast<double>(xs[(r * kCols) + c]) * scale) + ms[(r * kCols) + c];
      top = std::max(top, v);
    }
    double sum = 0.0;
    for (std::uint64_t c = 0; c < kCols; ++c)
      sum +=
          std::exp((static_cast<double>(xs[(r * kCols) + c]) * scale) + ms[(r * kCols) + c] - top);
    for (std::uint64_t c = 0; c < kCols; ++c)
      want[(r * kCols) + c] =
          std::exp((static_cast<double>(xs[(r * kCols) + c]) * scale) + ms[(r * kCols) + c] - top) /
          sum;
  }
  // F32 accumulation over 32K columns: each probability within 1e-6
  // absolute (they sum to 1) and NMSE within 1e-8.
  EXPECT_LE(WorstGap(ran->values, want), 1e-6);
  EXPECT_LE(Nmse(ran->values, want), 1e-8);
}

// An unmasked soft_max row wider than the device's shared memory (e.g.
// LiLiCorr vocab-wide softmax at 131K): runs the zero-scratch, CUDA-graph-
// capturable global-memory kernel instead of refusing.
TEST(SoftMaxGpuTest, AnUnmaskedRowWiderThanSharedMemoryMatchesTheReference) {
  constexpr std::uint64_t kCols = 131072, kRows = 2;
  cudaDeviceProp prop{};
  ASSERT_EQ(cudaGetDeviceProperties(&prop, 0), cudaSuccess);
  ASSERT_GT((kCols + 32) * sizeof(float), prop.sharedMemPerBlockOptin);
  ir::Builder b;
  b.SetOwner(0);
  const ir::TensorId x = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({kCols, kRows})));
  b.Output(b.SoftMax(x, {}, {}, {.scale = 1.0F}));
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph.has_value());
  std::mt19937 rng(17);
  std::uniform_real_distribution<float> u(-10.0F, 10.0F);
  std::vector<float> xs(kCols * kRows);
  for (float& v : xs) v = u(rng);
  xs[42] = 25.0F;
  xs[kCols + 90000] = 24.5F;
  Bindings bind;
  bind.values = {{x, xs}};
  auto ran = RunOnGpu(*graph, bind);
  ASSERT_TRUE(ran.has_value()) << ran.error();
  EXPECT_TRUE(ran->implementations.contains("ggml.soft_max"));
  std::vector<double> want(kCols * kRows);
  for (std::uint64_t r = 0; r < kRows; ++r) {
    double top = -INFINITY;
    for (std::uint64_t c = 0; c < kCols; ++c) {
      top = std::max(top, static_cast<double>(xs[(r * kCols) + c]));
    }
    double sum = 0.0;
    for (std::uint64_t c = 0; c < kCols; ++c) {
      sum += std::exp(static_cast<double>(xs[(r * kCols) + c]) - top);
    }
    for (std::uint64_t c = 0; c < kCols; ++c) {
      want[(r * kCols) + c] = std::exp(static_cast<double>(xs[(r * kCols) + c]) - top) / sum;
    }
  }
  EXPECT_LE(WorstGap(ran->values, want), 1e-6);
  EXPECT_LE(Nmse(ran->values, want), 1e-8);
}

}  // namespace
}  // namespace llmp
