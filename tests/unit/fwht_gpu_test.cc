// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Normalized Sylvester Walsh-Hadamard transform (Op::kFwht / llmp.fwht, slice
// F9c) planned, lowered and run on the GPU against both the reference executor
// and an independent exact FP64 Sylvester transform across all supported power-
// of-two block sizes (1..8192), non-unit batches, F32/F16 inputs, and optional
// fused pre-/post-sign vectors.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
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
using format::Encoding;
using providers::FenceState;

constexpr std::uint64_t kPoolBytes = 64ULL << 20;
constexpr std::uint64_t kCublasBytes = 32ULL << 20;

class Gpu {
 public:
  static Gpu& Instance() {
    static Gpu gpu;
    return gpu;
  }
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
    EXPECT_EQ(cudaMemset(p, 0x5a, rounded), cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    blocks.push_back(p);
    return reinterpret_cast<std::uintptr_t>(p);
  }
};

std::vector<float> ReadF32(const ggml_tensor* t) {
  std::vector<float> out(static_cast<std::size_t>(ggml_nelements(t)));
  EXPECT_EQ(t->type, GGML_TYPE_F32);
  EXPECT_TRUE(ggml_is_contiguous(t));
  EXPECT_EQ(cudaMemcpy(out.data(), t->data, out.size() * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess);
  return out;
}

struct Ran {
  std::set<std::string> implementations;
  std::vector<float> device;
  std::vector<float> reference;
};

std::expected<Ran, std::string> RunBoth(
    const ir::Graph& graph,
    const std::vector<std::pair<ir::TensorId, std::vector<float>>>& inputs) {
  auto& gpu = Gpu::Instance();
  Device mem;
  auto exec = kn::reference::Executor::Create(graph);
  if (!exec) return std::unexpected(exec.error().detail);
  for (const auto& [id, values] : inputs)
    if (!exec->BindValues(id, values)) return std::unexpected("bind values");
  if (auto run = exec->Run(); !run) return std::unexpected("reference: " + run.error().detail);
  Ran ran;
  auto want = exec->Values(graph.outputs()[0]);
  if (!want) return std::unexpected("reference output");
  ran.reference = std::move(*want);
  int sms = 0, major = 0, minor = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) != cudaSuccess)
    return std::unexpected("device attributes");
  const auto arch = static_cast<std::uint32_t>(10 * major + minor);
  const std::vector<ir::TensorId> staged(graph.inputs().begin(), graph.inputs().end());
  auto plan = pl::Plan(graph.Clone(), gpu.registry(),
                       {.device_class = std::format("sm_{}", arch),
                        .arch = arch,
                        .multiprocessors = static_cast<std::uint32_t>(sms)},
                       pl::Policy{},
                       {.staged = staged,
                        .written = kg::WrittenBytes,
                        .within = kg::WithinRoot,
                        .activation_alignment = 256,
                        .alignment_staged = staged});
  if (!plan) return std::unexpected("plan: " + plan.error().detail);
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
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  auto bound = kg::BoundGraph::Bind(gpu.registry(), lowered->plan);
  if (!bound) return std::unexpected("bind: " + bound.error().detail);
  if (auto run = bound->Run(gpu.launch()); !run)
    return std::unexpected("run: " + run.error().detail);
  gpu.Finish();
  if (lowered->keep.empty()) return std::unexpected("no kept output");
  ran.device = ReadF32(lowered->keep[0]);
  return ran;
}

// Independent exact FP64 normalized Sylvester Walsh-Hadamard transform.
std::vector<double> ExactSylvester(std::span<const float> x, std::uint64_t width,
                                   std::uint32_t block, std::span<const float> signs,
                                   bool signs_after) {
  const std::uint64_t rows = x.size() / width;
  const double scale = 1.0 / std::sqrt(static_cast<double>(block));
  std::vector<double> out(x.size(), 0.0);
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t b = 0; b < width; b += block) {
      for (std::uint32_t i = 0; i < block; ++i) {
        double sum = 0.0;
        for (std::uint32_t j = 0; j < block; ++j) {
          double v = static_cast<double>(x[(r * width) + b + j]);
          if (!signs.empty() && !signs_after) v *= static_cast<double>(signs[b + j]);
          const double h = (std::popcount(i & j) & 1) != 0 ? -1.0 : 1.0;
          sum += h * v;
        }
        double res = sum * scale;
        if (!signs.empty() && signs_after) res *= static_cast<double>(signs[b + i]);
        out[(r * width) + b + i] = res;
      }
    }
  }
  return out;
}

TEST(GgmlOpsFwhtGpu, MatchesExactSylvesterAcrossBlockSizesAndSignModes) {
  std::mt19937 rng(20261122U);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  std::uniform_int_distribution<int> bit_dist(0, 1);

  for (const std::uint32_t block :
       {1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U, 256U, 512U, 1024U, 2048U, 4096U, 8192U}) {
    const std::uint64_t blocks_per_row = block <= 1024U ? 3U : 2U;
    const std::uint64_t width = blocks_per_row * block;
    const std::uint64_t rows = block <= 1024U ? 5U : 2U;

    std::vector<float> x(width * rows);
    for (float& v : x) v = dist(rng);
    std::vector<float> signs(width);
    for (float& s : signs) s = bit_dist(rng) != 0 ? -1.0f : 1.0f;

    for (const int mode : {0, 1, 2}) {  // 0: no signs, 1: pre-signs, 2: post-signs
      SCOPED_TRACE(std::format("block={} width={} rows={} mode={}", block, width, rows, mode));
      ir::Builder b;
      b.SetOwner(0);
      const auto x_id = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({width, rows})), "x");
      ir::TensorId s_id{};
      std::vector<std::pair<ir::TensorId, std::vector<float>>> bind{{x_id, x}};
      if (mode != 0) {
        s_id = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({width})), "signs");
        bind.emplace_back(s_id, signs);
      }
      b.Output(b.Fwht(x_id, s_id, ir::FwhtParams{.block_size = block, .signs_after = (mode == 2)}));
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph.has_value()) << graph.error().detail;

      auto ran = RunBoth(*graph, bind);
      ASSERT_TRUE(ran.has_value()) << ran.error();
      EXPECT_TRUE(ran->implementations.contains("llmp.fwht"));
      ASSERT_EQ(ran->device.size(), ran->reference.size());

      double max_ref_err = 0.0;
      for (std::size_t i = 0; i < ran->device.size(); ++i) {
        ASSERT_TRUE(std::isfinite(ran->device[i]) && std::isfinite(ran->reference[i]))
            << "non-finite output at i=" << i << " block=" << block << " mode=" << mode;
        max_ref_err = std::max(max_ref_err, std::abs(static_cast<double>(ran->device[i]) -
                                                     static_cast<double>(ran->reference[i])));
      }
      EXPECT_LT(max_ref_err, 1e-4) << "block=" << block << " mode=" << mode;

      // Cross-check exact O(B^2) FP64 Sylvester matrix formula for block <= 256.
      if (block <= 256U) {
        const auto exact = ExactSylvester(
            x, width, block, mode == 0 ? std::span<const float>{} : std::span<const float>(signs),
            mode == 2);
        double max_exact_err = 0.0;
        for (std::size_t i = 0; i < exact.size(); ++i) {
          ASSERT_TRUE(std::isfinite(ran->device[i]) && std::isfinite(exact[i]))
              << "non-finite output at i=" << i;
          max_exact_err =
              std::max(max_exact_err, std::abs(static_cast<double>(ran->device[i]) - exact[i]));
        }
        EXPECT_LT(max_exact_err, 1e-4);
      }
    }
  }
}

TEST(GgmlOpsFwhtGpu, Bonsai2WidthsInvolutionAndF16Input) {
  std::mt19937 rng(998877U);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::uniform_int_distribution<int> bit_dist(0, 1);

  for (const std::uint64_t width : {5120ULL, 6144ULL, 17408ULL}) {
    const std::uint64_t rows = 7;
    std::vector<float> x(width * rows);
    for (float& v : x) v = dist(rng);
    std::vector<float> signs(width);
    for (float& s : signs) s = bit_dist(rng) != 0 ? -1.0f : 1.0f;

    // Forward H(D x) followed by inverse D H(y) must recover x.
    ir::Builder b;
    b.SetOwner(0);
    const auto x_id = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({width, rows})), "x");
    const auto s_id = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({width})), "signs");
    const auto fwd = b.Fwht(x_id, s_id, ir::FwhtParams{.block_size = 1024, .signs_after = false});
    const auto inv = b.Fwht(fwd, s_id, ir::FwhtParams{.block_size = 1024, .signs_after = true});
    b.Output(inv);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;

    auto ran = RunBoth(*graph, {{x_id, x}, {s_id, signs}});
    ASSERT_TRUE(ran.has_value()) << ran.error();
    EXPECT_TRUE(ran->implementations.contains("llmp.fwht"));

    double max_err = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
      ASSERT_TRUE(std::isfinite(ran->device[i]))
          << "non-finite output at i=" << i << " width=" << width;
      max_err = std::max(max_err,
                         std::abs(static_cast<double>(ran->device[i]) - static_cast<double>(x[i])));
    }
    EXPECT_LT(max_err, 2e-5) << "width=" << width;
  }

  // F16 input -> F32 output on a 3D batch [1024, 3, 2].
  {
    const std::uint64_t width = 1024;
    std::vector<float> x(width * 6);
    for (float& v : x) v = dist(rng);
    std::vector<float> signs(width);
    for (float& s : signs) s = bit_dist(rng) != 0 ? -1.0f : 1.0f;

    ir::Builder b;
    b.SetOwner(0);
    const auto x_id = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({width, 3, 2})), "x_f16");
    const auto s_id = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({width})), "signs");
    b.Output(b.Fwht(x_id, s_id, ir::FwhtParams{.block_size = 1024, .signs_after = false}));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;

    auto ran = RunBoth(*graph, {{x_id, x}, {s_id, signs}});
    ASSERT_TRUE(ran.has_value()) << ran.error();
    EXPECT_TRUE(ran->implementations.contains("llmp.fwht"));
    double max_err = 0.0;
    for (std::size_t i = 0; i < ran->device.size(); ++i) {
      ASSERT_TRUE(std::isfinite(ran->device[i]) && std::isfinite(ran->reference[i]))
          << "non-finite output at i=" << i;
      max_err = std::max(max_err, std::abs(static_cast<double>(ran->device[i]) -
                                           static_cast<double>(ran->reference[i])));
    }
    EXPECT_LT(max_err, 5e-4);
  }
}

}  // namespace
}  // namespace llmp
