// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Inkling 2's attention pieces (slice INK-3) on the GPU through
// planner::Plan, kernels::ggml::LowerStep and BoundGraph::Run (label
// `gpu`), against the reference executor: llmp.relative_bias (ir
// kRelativeBias, exact bit copies) at a realistic shape (E 1024, H 24,
// R 37, C 2100, a gap of empty cells and distances on both sides of
// [0, E)); explicit scores [C, R, H] plus that bias plus a padded F16 mask
// viewed to its first R rows ([C, R, 1], kAdd's broadcast over heads); and
// the log scaling tau = 1 + 0.1 log(max((pos + 1) / 8192, 1)) through
// GGML's ggml_log (ir UnaryFn::kLog).

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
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
    // A pattern no output holds: an unwritten element shows.
    EXPECT_EQ(cudaMemset(p, 0x5a, rounded), cudaSuccess);
    // The work stream is non-blocking: wait for the legacy-stream fill.
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    blocks.push_back(p);
    return reinterpret_cast<std::uintptr_t>(p);
  }
};

std::vector<std::uint32_t> ReadBits(const ggml_tensor* t) {
  std::vector<std::uint32_t> out(static_cast<std::size_t>(ggml_nelements(t)));
  EXPECT_EQ(t->type, GGML_TYPE_F32);
  EXPECT_TRUE(ggml_is_contiguous(t));
  EXPECT_EQ(cudaMemcpy(out.data(), t->data, out.size() * 4, cudaMemcpyDeviceToHost), cudaSuccess);
  return out;
}

struct Inputs {
  std::vector<std::pair<ir::TensorId, std::vector<float>>> values;
  std::vector<std::pair<ir::TensorId, std::vector<std::int64_t>>> ints;
};

struct Ran {
  std::set<std::string> implementations;
  std::vector<std::uint32_t> device;  // the output's F32 bits
  std::vector<float> reference;
};

// Plans, lowers and runs `graph` (one output) once on the device and once
// on the reference executor, which also encodes the staged inputs.
std::expected<Ran, std::string> RunBoth(const ir::Graph& graph, const Inputs& bind) {
  auto& gpu = Gpu::Instance();
  Device mem;
  auto exec = kn::reference::Executor::Create(graph);
  if (!exec) return std::unexpected(exec.error().detail);
  for (const auto& [id, values] : bind.values)
    if (!exec->BindValues(id, values)) return std::unexpected("bind values");
  for (const auto& [id, ints] : bind.ints)
    if (!exec->BindInts(id, ints)) return std::unexpected("bind ints");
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
  ran.device = ReadBits(lowered->keep[0]);
  return ran;
}

std::uint32_t Bits(float v) {
  std::uint32_t b = 0;
  std::memcpy(&b, &v, 4);
  return b;
}
float FromBits(std::uint32_t b) {
  float v = 0;
  std::memcpy(&v, &b, 4);
  return v;
}

constexpr std::uint64_t kE = 1024, kH = 24, kR = 37, kC = 2100;
constexpr std::uint64_t kPitch = kE + 6;  // the table a pitched view of its root

// Cells: positions 0..999, 100 empty, 1400..2359, 40 empty at the end.
// Rows: 2340 + 3 r, so a row sees distances past E (1400 from late rows),
// E - 1 and below, 0 and negative ones (cells after it).
std::vector<std::int64_t> CellPositions() {
  std::vector<std::int64_t> cells;
  for (std::int64_t i = 0; i < 1000; ++i) cells.push_back(i);
  for (int i = 0; i < 100; ++i) cells.push_back(-1);
  for (std::int64_t i = 0; i < 960; ++i) cells.push_back(1400 + i);
  while (cells.size() < kC) cells.push_back(-1);
  return cells;
}
std::vector<std::int64_t> RowPositions() {
  std::vector<std::int64_t> rows;
  for (std::int64_t r = 0; r < static_cast<std::int64_t>(kR); ++r) rows.push_back(2340 + 3 * r);
  return rows;
}

TEST(GgmlOpsRelativeBiasGpu, CopiesTheTableBitForBitAtARealisticShape) {
  ir::Builder b;
  b.SetOwner(0);  // one request's stage ports, as media_ops_gpu_test's
  const auto root = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kPitch, kH, kR})));
  const auto table = b.View(root, ir::ShapeOf({kE, kH, kR}),
                            {4, kPitch * 4, kPitch * kH * 4, kPitch * kH * kR * 4}, 4);
  const auto q_pos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({kR})));
  const auto cell_pos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({kC})));
  b.Output(b.RelativeBias(table, q_pos, cell_pos));
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  std::mt19937 rng(51050);
  std::normal_distribution<float> normal(0.0F, 2.0F);
  std::vector<float> values(kPitch * kH * kR);
  for (float& v : values) v = normal(rng);
  // Signed zeros and subnormals survive as bits.
  values[1] = -0.0F;
  values[2] = std::numeric_limits<float>::denorm_min();
  const Inputs bind{.values = {{root, values}},
                    .ints = {{q_pos, RowPositions()}, {cell_pos, CellPositions()}}};
  auto ran = RunBoth(*graph, bind);
  ASSERT_TRUE(ran) << ran.error();
  EXPECT_TRUE(ran->implementations.contains("llmp.relative_bias"));
  ASSERT_EQ(ran->device.size(), kC * kR * kH);
  ASSERT_EQ(ran->reference.size(), ran->device.size());
  // The reference against an independent loop over the definition, then
  // the device against both, bit for bit.
  const auto cells = CellPositions();
  const auto rows = RowPositions();
  std::uint64_t copied = 0, mismatched = 0;
  bool below = false, edge = false, past = false, negative = false;
  for (std::uint64_t h = 0; h < kH; ++h)
    for (std::uint64_t r = 0; r < kR; ++r)
      for (std::uint64_t c = 0; c < kC; ++c) {
        const std::size_t i = c + kC * (r + kR * h);
        const std::int64_t d = rows[r] - cells[c];
        const bool in = cells[c] >= 0 && d >= 0 && d < static_cast<std::int64_t>(kE);
        if (cells[c] >= 0) {
          below = below || (d >= 0 && d < 8);
          edge = edge || d == static_cast<std::int64_t>(kE) - 1;
          past = past || d == static_cast<std::int64_t>(kE);
          negative = negative || d < 0;
        }
        const std::uint32_t want =
            in ? Bits(values[1 + static_cast<std::size_t>(d) + kPitch * (h + kH * r)]) : 0U;
        copied += in;
        mismatched += ran->device[i] != want || Bits(ran->reference[i]) != want;
      }
  EXPECT_EQ(mismatched, 0U);
  EXPECT_GT(copied, 0U);
  EXPECT_TRUE(below && edge && past && negative);
}

// Explicit attention scores [C, R, H] + the bias + a mask padded to R' rows
// (an F16 [C, R'] as kMaskBuild makes, -inf past the rows), viewed to its
// first R rows as [C, R, 1]: kAdd broadcasts it over the heads. Rows past R
// do not broadcast ([C, R', 1] over [C, R, H] needs R % R' == 0), so the
// mask must be viewed to the step's rows first.
TEST(GgmlOpsRelativeBiasGpu, ScoresPlusBiasPlusAViewedPaddedMaskMatchTheReference) {
  constexpr std::uint64_t kPadded = 40;
  ir::Builder b;
  b.SetOwner(0);  // one request's stage ports, as media_ops_gpu_test's
  const auto scores = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kC, kR, kH})));
  const auto table = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kE, kH, kR})));
  const auto q_pos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({kR})));
  const auto cell_pos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({kC})));
  const auto mask = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kC, kPadded})));
  const auto rows =
      b.View(mask, ir::ShapeOf({kC, kR, 1}), {2, kC * 2, kC * kR * 2, kC * kR * 2}, 0);
  const auto sum = b.Add(b.Add(scores, b.RelativeBias(table, q_pos, cell_pos)), rows);
  b.Output(sum);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  // The padded mask must not broadcast unviewed.
  {
    ir::Builder x;
    const auto s = x.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kC, kR, kH})));
    const auto m = x.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kC, kPadded, 1})));
    x.Output(x.Add(s, m));
    EXPECT_FALSE(std::move(x).Finish());
  }
  std::mt19937 rng(8192);
  std::normal_distribution<float> normal(0.0F, 3.0F);
  std::vector<float> s(kC * kR * kH), t(kE * kH * kR);
  for (float& v : s) v = normal(rng);
  for (float& v : t) v = normal(rng);
  const auto cells = CellPositions();
  const auto positions = RowPositions();
  const float inf = std::numeric_limits<float>::infinity();
  std::vector<float> m(kC * kPadded, -inf);
  for (std::uint64_t r = 0; r < kR; ++r)
    for (std::uint64_t c = 0; c < kC; ++c)
      if (cells[c] >= 0 && cells[c] <= positions[r]) m[c + kC * r] = 0.0F;
  const Inputs bind{.values = {{scores, s}, {table, t}, {mask, m}},
                    .ints = {{q_pos, positions}, {cell_pos, cells}}};
  auto ran = RunBoth(*graph, bind);
  ASSERT_TRUE(ran) << ran.error();
  EXPECT_TRUE(ran->implementations.contains("llmp.relative_bias"));
  ASSERT_EQ(ran->device.size(), ran->reference.size());
  // Two F32 adds of the same operands (and a widened F16 0 or -inf): exact.
  std::uint64_t mismatched = 0, masked = 0;
  for (std::size_t i = 0; i < ran->device.size(); ++i) {
    const float got = FromBits(ran->device[i]);
    masked += std::isinf(got);
    mismatched += got != ran->reference[i];
  }
  EXPECT_EQ(mismatched, 0U);
  EXPECT_GT(masked, 0U);
  EXPECT_LT(masked, ran->device.size());
}

// tau = 1 + 0.1 log(max((pos + 1) / 8192, 1)) through ggml_log.
TEST(GgmlOpsRelativeBiasGpu, LogScalingMatchesTheReference) {
  constexpr std::uint64_t kN = 4096;
  ir::Builder b;
  b.SetOwner(0);  // one request's stage ports, as media_ops_gpu_test's
  const auto pos = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kN})));
  const auto ratio = b.Scale(pos, 1.0F / 8192.0F, 1.0F / 8192.0F);
  const auto tau =
      b.Scale(b.Unary(b.Clamp(ratio, 1.0F, std::numeric_limits<float>::max()), ir::UnaryFn::kLog),
              0.1F, 1.0F);
  b.Output(tau);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  std::vector<float> p(kN);
  for (std::uint64_t i = 0; i < kN; ++i) p[i] = static_cast<float>(i * 97);  // 0 .. 397,000
  auto ran = RunBoth(*graph, {.values = {{pos, p}}, .ints = {}});
  ASSERT_TRUE(ran) << ran.error();
  EXPECT_TRUE(ran->implementations.contains("ggml.unary"));
  ASSERT_EQ(ran->device.size(), kN);
  // Written before the first run: within 1e-6 of the reference (GGML's
  // logf under fast math, the reference's double log rounded to F32), and
  // the reference within 1e-6 of the formula in double.
  double worst = 0.0;
  for (std::uint64_t i = 0; i < kN; ++i) {
    const double truth =
        1.0 + 0.1 * std::log(std::max((static_cast<double>(p[i]) + 1.0) / 8192.0, 1.0));
    EXPECT_NEAR(ran->reference[i], truth, 1e-6) << i;
    const float dv = FromBits(ran->device[i]);
    ASSERT_TRUE(std::isfinite(dv) && std::isfinite(ran->reference[i])) << "non-finite at i=" << i;
    worst = std::max(worst,
                     std::fabs(static_cast<double>(dv) - static_cast<double>(ran->reference[i])));
  }
  EXPECT_LE(worst, 1e-6);
}

}  // namespace
}  // namespace llmp
