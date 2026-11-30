// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The IR's media operations (I1) on the GPU through planner::Plan,
// kernels::ggml::LowerStep and BoundGraph::Run (label `gpu`), against
// upstream PyTorch and Hugging Face transformers (media_ops_cases.h's
// golden, tools/reference/media_ops_golden.py): each case once as built
// (the registry's direct implementations: llmp.conv1d.direct,
// llmp.conv_transpose_1d, llmp.lstm, ggml.pad and ggml.pad_reflect_1d,
// GGML's sin, cos and vision rotation) and once with every composite and
// fused node decomposed first (the primitive fallback through GGML's
// products, views, copies and elementwise kernels).

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <tuple>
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
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/lower.h"
#include "kernels/ggml/tensors.h"
#include "kernels/reference/exec.h"
#include "media_ops_cases.h"
#include "planner/plan.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

namespace llmp {
namespace {

namespace ex = llmp::execution;
namespace kg = llmp::kernels::ggml;
namespace kn = llmp::kernels;
namespace pl = llmp::planner;
namespace mc = llmp::test_media;
using providers::FenceState;

// Written before the first GPU run (I1, 2026-11-03): every value within
// 1e-4 of upstream's, relative above magnitude one. GGML's kernels build
// with fast math (the device's sinf, cosf, expf, tanhf and FMA contraction)
// and its products may sum in another order than the reference's.
constexpr double kBound = 1e-4;
constexpr std::uint64_t kPoolBytes = 64ULL << 20;
constexpr std::uint64_t kCublasBytes = 32ULL << 20;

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

double Gap(std::span<const float> got, std::span<const double> want) {
  if (got.size() != want.size()) return INFINITY;
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double gap =
        std::fabs(static_cast<double>(got[i]) - want[i]) / std::max(1.0, std::fabs(want[i]));
    worst = std::isnan(gap) ? INFINITY : std::max(worst, gap);
  }
  return worst;
}

// Plans, lowers and runs `graph` once; the selected implementations and
// the output's values.
struct Ran {
  std::set<std::string> implementations;
  std::vector<float> values;
  double seconds = 0.0;  // with `batches`: the median batch's time a run
};
// The median of `batches` batches of `runs` runs each, after the first
// run, in seconds a run: `run` enqueues one, `finish` waits for the queue.
template <typename RunOnce, typename FinishAll>
std::expected<double, std::string> MedianRun(RunOnce&& run, FinishAll&& finish, int batches,
                                             int runs) {
  std::vector<double> times;
  for (int i = 0; i < batches; ++i) {
    const auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < runs; ++r)
      if (auto ok = run(); !ok) return std::unexpected(ok.error());
    finish();
    times.push_back(
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / runs);
  }
  std::ranges::sort(times);
  return times[times.size() / 2];
}
// The device's SMs: the implicit GEMM's gate counts output tiles an SM
// (measured_ranks.h ConvGemmGateFor); 0 if unknown.
std::uint32_t Sms() {
  int sms = 0;
  return cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) == cudaSuccess && sms > 0
             ? static_cast<std::uint32_t>(sms)
             : 0U;
}

std::expected<Ran, std::string> RunOnGpu(const ir::Graph& graph, const mc::Bindings& bind,
                                         std::span<const ir::TensorId> map, int batches = 0,
                                         int runs = 0) {
  auto& gpu = Gpu::Instance();
  Device mem;
  const auto at = [&](ir::TensorId id) { return map.empty() ? id : map[id.v]; };
  // The staged bytes: the reference executor encodes each input as a
  // binding would.
  auto exec = kn::reference::Executor::Create(graph);
  if (!exec) return std::unexpected(exec.error().detail);
  for (const auto& [id, values] : bind.values)
    if (!exec->BindValues(at(id), values)) return std::unexpected("bind values");
  for (const auto& [id, ints] : bind.ints)
    if (!exec->BindInts(at(id), ints)) return std::unexpected("bind ints");
  const std::vector<ir::TensorId> staged(graph.inputs().begin(), graph.inputs().end());
  const std::uint32_t sms = Sms();
  if (sms == 0) return std::unexpected("multiprocessor count");
  auto plan =
      pl::Plan(graph.Clone(), gpu.registry(),
               {.device_class = "sm_121", .arch = 121, .multiprocessors = sms}, pl::Policy{},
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
  // Timed runs repeat the step without restaging its inputs, whose slots
  // its intermediates may reuse: their values are not read, only the time
  // (the kernels' work does not depend on the values).
  if (batches > 0) {
    auto timed = MedianRun(
        [&]() -> std::expected<void, std::string> {
          if (auto again = bound->Run(gpu.launch()); !again)
            return std::unexpected("run: " + again.error().detail);
          return {};
        },
        [&] { gpu.Finish(); }, batches, runs);
    if (!timed) return std::unexpected(timed.error());
    ran.seconds = *timed;
  }
  return ran;
}

TEST(MediaOpsGpuTest, GoldenCasesMatchUpstreamOnTheDevice) {
  auto cases = mc::LoadMediaCases();
  ASSERT_TRUE(cases) << cases.error();
  // The implementation each case's op must take as built.
  const std::map<std::string, std::string> direct = {
      {"unary", "ggml.unary"},
      {"conv1d", "llmp.conv1d.direct"},
      {"conv_transpose1d", "llmp.conv_transpose_1d"},
      {"lstm", "llmp.lstm"},
      {"istft", "llmp.conv_transpose_1d"},
      {"rope_gemma4_vision", "ggml.rope.ext"},
      {"rope_qwen3_vl_vision", "ggml.rope.ext"},
  };
  for (const mc::MediaCase& c : *cases) {
    SCOPED_TRACE(c.name);
    auto built = mc::BuildMediaCase(c);
    ASSERT_TRUE(built) << built.error();
    auto as_built = RunOnGpu(built->graph, built->bind, {});
    ASSERT_TRUE(as_built) << as_built.error();
    std::string names;
    for (const auto& n : as_built->implementations) names += n + " ";
    SCOPED_TRACE(names);
    EXPECT_LE(Gap(as_built->values, c.output.expected), kBound) << "as built";
    if (c.op == "pad") {
      EXPECT_TRUE(as_built->implementations.contains(
          c.text.at("mode") == "reflect" && c.list.at("lo")[1] == 0 && c.list.at("hi")[1] == 0
              ? "ggml.pad_reflect_1d"
              : (c.text.at("mode") == "constant" && c.number.at("value") == 0.0 ? "ggml.pad"
                                                                                : "ggml.concat")));
    } else if (c.op == "conv1d") {
      // The GEMM's domain: 16 inputs and 16 outputs a group; else the
      // direct kernel's: (IC / g) · K at most 224 (capabilities.cc).
      const auto& kernel = c.inputs.at("kernel").ne;
      const std::uint64_t groups =
          c.number.contains("groups") ? static_cast<std::uint64_t>(c.number.at("groups")) : 1;
      const std::uint64_t ocg = kernel[2] / groups;
      const std::uint64_t tiles = ((c.output.ne[0] + 127) / 128) * ((ocg + 63) / 64) *
                                  (c.output.ne.size() > 2 ? c.output.ne[2] : 1) * groups;
      // The GB10's gate (measured_ranks.h ConvGemmGateFor): two tiles an SM.
      if (kernel[1] >= 16 && ocg >= 16 && tiles >= 2U * Sms())
        EXPECT_TRUE(as_built->implementations.contains("llmp.conv1d.gemm"));
      else if (kernel[0] * kernel[1] <= 224 || (ocg < 16 && kernel[0] * kernel[1] <= 896))
        EXPECT_TRUE(as_built->implementations.contains("llmp.conv1d.direct"));
    } else {
      EXPECT_TRUE(as_built->implementations.contains(direct.at(c.op)));
    }
    auto expanded = ir::ExpandWithMap(built->graph, true);
    ASSERT_TRUE(expanded) << expanded.error().detail;
    auto decomposed = RunOnGpu(expanded->graph, built->bind, expanded->map);
    ASSERT_TRUE(decomposed) << decomposed.error();
    for (const auto& n : decomposed->implementations) {
      EXPECT_FALSE(n.starts_with("llmp.conv") || n == "llmp.lstm" || n.starts_with("ggml.pad"))
          << n;
    }
    EXPECT_LE(Gap(decomposed->values, c.output.expected), kBound) << "decomposed";
  }
}

// The direct kernels' domains the golden's F32 cases leave out (review,
// I1): F16 and BF16 weights and biases read in place (D-108), the LSTM's
// 512-thread launch (H >= 256, Kokoro's 256-unit directions) with given
// states, and a reflection by its maximum n - 1; against the reference
// executor, which the golden holds to upstream on the CPU.
TEST(MediaOpsGpuTest, DirectKernelsReadStoredEncodingsAndWideStates) {
  using format::Encoding;
  struct Built {
    ir::Graph graph;
    mc::Bindings bind;
    std::string implementation;
    std::string name;
  };
  std::mt19937 rng(20261104);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  const auto fill = [&](mc::Bindings& bind, ir::Builder& b, ir::TensorId id, float scale) {
    std::vector<float> v(ir::Elements(b.tensor(id).shape()));
    for (float& x : v) x = scale * u(rng);
    bind.values.emplace_back(id, std::move(v));
  };
  std::vector<Built> cases;
  for (const Encoding weights : {Encoding::kF16, Encoding::kBF16}) {
    const std::string tag = weights == Encoding::kF16 ? "f16" : "bf16";
    {  // A grouped dilated strided convolution with a stored-encoding bias.
      ir::Builder b;
      b.SetOwner(0);
      mc::Bindings bind;
      const auto w = b.Input(ir::Dense(weights, ir::ShapeOf({5, 3, 12})), "w");
      const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({37, 12, 2})), "x");
      const auto bias = b.Input(ir::Dense(weights, ir::ShapeOf({12})), "bias");
      fill(bind, b, w, 0.5F);
      fill(bind, b, x, 1.0F);
      fill(bind, b, bias, 0.25F);
      b.Output(b.Conv1d(w, x, bias,
                        ir::Conv1dParams{.stride = 2, .padding = 3, .dilation = 2, .groups = 4}));
      auto g = std::move(b).Finish();
      ASSERT_TRUE(g) << g.error().detail;
      cases.push_back({std::move(*g), std::move(bind), "llmp.conv1d.direct", "conv1d " + tag});
    }
    {  // A grouped transposed convolution, output padding below the dilation.
      ir::Builder b;
      b.SetOwner(0);
      mc::Bindings bind;
      const auto w = b.Input(ir::Dense(weights, ir::ShapeOf({7, 4, 8})), "w");
      const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({11, 8, 2})), "x");
      const auto bias = b.Input(ir::Dense(weights, ir::ShapeOf({8})), "bias");
      fill(bind, b, w, 0.5F);
      fill(bind, b, x, 1.0F);
      fill(bind, b, bias, 0.25F);
      b.Output(b.ConvTranspose1d(
          w, x, bias,
          ir::ConvTranspose1dParams{
              .stride = 2, .padding = 2, .output_padding = 2, .dilation = 3, .groups = 2}));
      auto g = std::move(b).Finish();
      ASSERT_TRUE(g) << g.error().detail;
      cases.push_back(
          {std::move(*g), std::move(bind), "llmp.conv_transpose_1d", "conv_transpose1d " + tag});
    }
    for (const bool reverse : {false, true}) {  // H = 256: the 512-thread launch.
      constexpr std::uint32_t kHidden = 256;
      ir::Builder b;
      b.SetOwner(0);
      mc::Bindings bind;
      const auto xp = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({4 * kHidden, 9, 3})), "xp");
      const auto w = b.Input(ir::Dense(weights, ir::ShapeOf({kHidden, 4 * kHidden})), "w_hh");
      const auto h0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHidden, 3})), "h0");
      const auto c0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHidden, 3})), "c0");
      fill(bind, b, xp, 1.0F);
      fill(bind, b, w, 0.1F);
      fill(bind, b, h0, 0.5F);
      fill(bind, b, c0, 1.0F);
      b.Output(b.Fused(ir::FusedKind::kLstm, std::array{xp, w, h0, c0},
                       ir::LstmParams{.reverse = reverse, .reserved = {}, .hidden = kHidden})[0]);
      auto g = std::move(b).Finish();
      ASSERT_TRUE(g) << g.error().detail;
      cases.push_back({std::move(*g), std::move(bind), "llmp.lstm",
                       std::format("lstm H256 {} reverse {}", tag, reverse)});
    }
  }
  {  // A reflection by n - 1 on both sides.
    ir::Builder b;
    b.SetOwner(0);
    mc::Bindings bind;
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({6, 5, 2})), "x");
    fill(bind, b, x, 1.0F);
    ir::PadParams p{.mode = ir::PadMode::kReflect};
    p.lo[0] = 5;
    p.hi[0] = 5;
    b.Output(b.Pad(x, p));
    auto g = std::move(b).Finish();
    ASSERT_TRUE(g) << g.error().detail;
    cases.push_back({std::move(*g), std::move(bind), "ggml.pad_reflect_1d", "reflect n - 1"});
  }
  for (const Built& c : cases) {
    SCOPED_TRACE(c.name);
    auto exec = kn::reference::Executor::Create(c.graph);
    ASSERT_TRUE(exec) << exec.error().detail;
    for (const auto& [id, values] : c.bind.values) ASSERT_TRUE(exec->BindValues(id, values));
    ASSERT_TRUE(exec->Run());
    const auto want_f = exec->Values(c.graph.outputs()[0]);
    ASSERT_TRUE(want_f);
    const std::vector<double> want(want_f->begin(), want_f->end());
    auto ran = RunOnGpu(c.graph, c.bind, {});
    ASSERT_TRUE(ran) << ran.error();
    EXPECT_TRUE(ran->implementations.contains(c.implementation));
    EXPECT_LE(Gap(ran->values, want), kBound);
  }
}

// The implicit-GEMM convolutions (P6a-1): the shapes the planner gives them
// (a group's 16 or more inputs and outputs; for Conv1d, two tiles an SM) with partial tiles,
// strides, dilations, groups, padding, sequences, a transposed phase no tap
// reaches and F16/BF16 weights read in place; against the reference executor.
TEST(MediaOpsGpuTest, GemmConvolutionsMatchTheReference) {
  using format::Encoding;
  std::mt19937 rng(20261114);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  struct Conv {
    std::uint64_t t, ic, oc, k, n;
    ir::Conv1dParams p;
    Encoding weights;
  };
  struct Transposed {
    std::uint64_t t, ic, oc, k, n;
    ir::ConvTranspose1dParams p;
    Encoding weights;
  };
  const std::array convs{
      Conv{8000,
           64,
           40,
           7,
           2,
           {.stride = 1, .padding = 9, .dilation = 3, .groups = 1},
           Encoding::kF32},
      Conv{6201,
           96,
           200,
           5,
           1,
           {.stride = 2, .padding = 2, .dilation = 1, .groups = 2},
           Encoding::kF16},
      Conv{36500,
           48,
           33,
           7,
           1,
           {.stride = 3, .padding = 0, .dilation = 2, .groups = 1},
           Encoding::kBF16},
  };
  const std::array transposed{
      Transposed{37,
                 32,
                 70,
                 10,
                 2,
                 {.stride = 5, .padding = 2, .output_padding = 1, .dilation = 1, .groups = 1},
                 Encoding::kF32},
      Transposed{29,
                 64,
                 48,
                 7,
                 1,
                 {.stride = 3, .padding = 1, .output_padding = 0, .dilation = 2, .groups = 2},
                 Encoding::kF16},
      Transposed{41,
                 16,
                 20,
                 2,
                 1,  // K < s: phase 2 has no tap (bias alone)
                 {.stride = 3, .padding = 0, .output_padding = 0, .dilation = 1, .groups = 1},
                 Encoding::kBF16},
      Transposed{150,
                 24,
                 96,
                 16,
                 1,
                 {.stride = 8, .padding = 0, .output_padding = 0, .dilation = 1, .groups = 1},
                 Encoding::kF32},
  };
  const auto run = [&](ir::Builder& b, mc::Bindings& bind, const char* implementation,
                       const std::string& name) {
    SCOPED_TRACE(name);
    auto g = std::move(b).Finish();
    ASSERT_TRUE(g) << g.error().detail;
    auto exec = kn::reference::Executor::Create(*g);
    ASSERT_TRUE(exec) << exec.error().detail;
    for (const auto& [id, values] : bind.values) ASSERT_TRUE(exec->BindValues(id, values));
    ASSERT_TRUE(exec->Run());
    const auto want_f = exec->Values(g->outputs()[0]);
    ASSERT_TRUE(want_f);
    const std::vector<double> want(want_f->begin(), want_f->end());
    auto ran = RunOnGpu(*g, bind, {});
    ASSERT_TRUE(ran) << ran.error();
    std::string names;
    for (const auto& n : ran->implementations) names += n + " ";
    EXPECT_TRUE(ran->implementations.contains(implementation)) << names;
    EXPECT_LE(Gap(ran->values, want), kBound);
  };
  const auto fill = [&](mc::Bindings& bind, ir::Builder& b, ir::TensorId id, float scale) {
    std::vector<float> v(ir::Elements(b.tensor(id).shape()));
    for (float& x : v) x = scale * u(rng);
    bind.values.emplace_back(id, std::move(v));
  };
  int index = 0;
  for (const Conv& c : convs) {
    ir::Builder b;
    b.SetOwner(0);
    mc::Bindings bind;
    const auto w = b.Input(ir::Dense(c.weights, ir::ShapeOf({c.k, c.ic / c.p.groups, c.oc})), "w");
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({c.t, c.ic, c.n})), "x");
    const auto bias = b.Input(ir::Dense(c.weights, ir::ShapeOf({c.oc})), "bias");
    fill(bind, b, w, 0.2F);
    fill(bind, b, x, 1.0F);
    fill(bind, b, bias, 0.25F);
    b.Output(b.Conv1d(w, x, bias, c.p));
    run(b, bind, "llmp.conv1d.gemm", std::format("conv1d gemm {}", index++));
  }
  for (const Transposed& c : transposed) {
    ir::Builder b;
    b.SetOwner(0);
    mc::Bindings bind;
    const auto w = b.Input(ir::Dense(c.weights, ir::ShapeOf({c.k, c.oc / c.p.groups, c.ic})), "w");
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({c.t, c.ic, c.n})), "x");
    const auto bias = b.Input(ir::Dense(c.weights, ir::ShapeOf({c.oc})), "bias");
    fill(bind, b, w, 0.2F);
    fill(bind, b, x, 1.0F);
    fill(bind, b, bias, 0.25F);
    b.Output(b.ConvTranspose1d(w, x, bias, c.p));
    run(b, bind, "llmp.conv_transpose_1d.gemm", std::format("conv_transpose1d gemm {}", index++));
  }
}

// The GEMM launches' grid z (n * groups [* stride]) is capped at 65535: a
// batch past it is refused by the check, not launched, while the direct kernel
// (no such grid) still accepts it.
TEST(MediaOpsGpuTest, GemmConvolutionsRefuseGridsPastTheLaunchLimit) {
  Device mem;
  auto arena = kg::TensorArena::Create(8);
  ASSERT_TRUE(arena);
  ggml_context* c = arena->context();
  const auto place = [&](ggml_tensor* t) {
    kg::TensorArena::Bind(t, mem.Allocate(ggml_nbytes(t)));
    return t;
  };
  ggml_tensor* w = place(ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, 1, 1));
  ggml_tensor* x = place(ggml_new_tensor_3d(c, GGML_TYPE_F32, 4, 1, 65536));
  ggml_tensor* conv = kg::Conv1dDirect(c, w, x, nullptr, 1, 0, 1, 1, true);
  ASSERT_NE(conv, nullptr);
  place(conv);
  EXPECT_FALSE(kg::CheckConv1dGemm(conv));
  ggml_tensor* direct = place(kg::Conv1dDirect(c, w, x, nullptr, 1, 0, 1, 1, false));
  EXPECT_TRUE(kg::CheckConv1dDirect(direct));
  ggml_tensor* up = kg::ConvTranspose1dDirect(c, w, x, nullptr, 1, 0, 0, 1, 1, true);
  ASSERT_NE(up, nullptr);
  place(up);
  EXPECT_FALSE(kg::CheckConvTranspose1dGemm(up));
}

// The direct 1-D convolution's gate (docs/experiments/m35-media-ops/
// README.md, pre-registered before this ran): llmp.conv1d.direct on a GGML
// node outside the planner, so fields past the current gate are timed too,
// against the fully decomposed graph through the planner, over shapes of
// the target models. Prints one line a shape; run explicitly on an idle GPU
// (--gtest_also_run_disabled_tests), never by CTest.
TEST(MediaOpsGpuTest, DISABLED_TimingConv1dDirectAgainstDecomposition) {
  struct Shape {
    const char* name;
    std::uint64_t t, ic, oc, k;
    std::uint32_t stride, padding, groups;
  };
  constexpr std::array kShapes{
      Shape{"codec depthwise C1024 K7", 400, 1024, 1024, 7, 1, 3, 1024},
      Shape{"dense C16 K7", 4000, 16, 16, 7, 1, 3, 1},
      Shape{"dense C32 K7", 4000, 32, 32, 7, 1, 3, 1},
      Shape{"dense C64 K7", 4000, 64, 64, 7, 1, 3, 1},
      Shape{"whisper conv1 IC80 OC384 K3", 3000, 80, 384, 3, 1, 1, 1},
      Shape{"kokoro resblock C128 K3", 24000, 128, 128, 3, 1, 1, 1},
      Shape{"whisper conv1 IC128 OC1280 K3", 3000, 128, 1280, 3, 1, 1, 1},
      Shape{"kokoro conv_post IC128 OC22 K7", 24000, 128, 22, 7, 1, 3, 1},
      Shape{"kokoro resblock C256 K7", 2000, 256, 256, 7, 1, 3, 1},
      Shape{"kokoro text C512 K5", 200, 512, 512, 5, 1, 2, 1},
      Shape{"whisper conv2 C1280 K3 s2", 3000, 1280, 1280, 3, 2, 1, 1},
      Shape{"qwen3-tts pre IC1024 OC1536 K7", 328, 1024, 1536, 7, 1, 3, 1},
      Shape{"qwen3-tts res C768 K7", 2624, 768, 768, 7, 1, 3, 1},
      Shape{"qwen3-tts res C96 K7", 157440, 96, 96, 7, 1, 3, 1},
      Shape{"qwen3-tts res C192 K1", 52480, 192, 192, 1, 1, 0, 1},
      Shape{"qwen3-tts res C96 K1", 157440, 96, 96, 1, 1, 0, 1},
      Shape{"qwen3-tts final IC96 OC1 K7", 157440, 96, 1, 7, 1, 3, 1},
      // The GEMM's tile gate's crossover zone on 48 to 80 SMs (DevThresh):
      // 56 to 304 output tiles of 64 x 128.
      Shape{"sweep C512 K5 T800", 800, 512, 512, 5, 1, 2, 1},
      Shape{"sweep C512 K5 T1024", 1024, 512, 512, 5, 1, 2, 1},
      Shape{"sweep C512 K5 T1600", 1600, 512, 512, 5, 1, 2, 1},
      Shape{"sweep C512 K5 T2000", 2000, 512, 512, 5, 1, 2, 1},
      Shape{"sweep C512 K5 T2400", 2400, 512, 512, 5, 1, 2, 1},
      Shape{"sweep C512 K5 T2800", 2800, 512, 512, 5, 1, 2, 1},
      Shape{"sweep C512 K5 T3200", 3200, 512, 512, 5, 1, 2, 1},
      Shape{"sweep C512 K5 T4800", 4800, 512, 512, 5, 1, 2, 1},
      Shape{"sweep IC1024 OC1536 K7 T656", 656, 1024, 1536, 7, 1, 3, 1},
      Shape{"sweep IC1024 OC1536 K7 T1312", 1312, 1024, 1536, 7, 1, 3, 1},
  };
  constexpr int kBatches = 3, kRuns = 20;
  auto& gpu = Gpu::Instance();
  std::mt19937 rng(20261104);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  for (const Shape& sh : kShapes) {
    SCOPED_TRACE(sh.name);
    const std::uint64_t icg = sh.ic / sh.groups;
    std::vector<float> w(sh.k * icg * sh.oc), x(sh.t * sh.ic), bias(sh.oc);
    for (float& v : w) v = u(rng) / static_cast<float>(icg * sh.k);
    for (float& v : x) v = u(rng);
    for (float& v : bias) v = u(rng);
    // Decomposed, through the planner.
    ir::Builder b;
    b.SetOwner(0);
    const auto tw = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({sh.k, icg, sh.oc})));
    const auto tx = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({sh.t, sh.ic, 1})));
    const auto tb = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({sh.oc})));
    const ir::Conv1dParams params{
        .stride = sh.stride, .padding = sh.padding, .dilation = 1, .groups = sh.groups};
    b.Output(b.Conv1d(tw, tx, tb, params));
    auto g = std::move(b).Finish();
    ASSERT_TRUE(g) << g.error().detail;
    mc::Bindings bind;
    bind.values = {{tw, w}, {tx, x}, {tb, bias}};
    auto expanded = ir::ExpandWithMap(*g, true);
    ASSERT_TRUE(expanded) << expanded.error().detail;
    auto decomposed = RunOnGpu(expanded->graph, bind, expanded->map, kBatches, kRuns);
    ASSERT_TRUE(decomposed) << decomposed.error();
    // Direct, on its own node.
    Device mem;
    auto arena = kg::TensorArena::Create(8);
    ASSERT_TRUE(arena);
    ggml_context* c = arena->context();
    const auto place = [&](ggml_tensor* t, const std::vector<float>& v) {
      const std::uint64_t at = mem.Allocate(ggml_nbytes(t));
      kg::TensorArena::Bind(t, at);
      if (!v.empty())
        EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(at), v.data(), v.size() * sizeof(float),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);  // see Device::Allocate
      return t;
    };
    const auto ne = [](std::uint64_t v) { return static_cast<std::int64_t>(v); };
    ggml_tensor* gw = place(ggml_new_tensor_3d(c, GGML_TYPE_F32, ne(sh.k), ne(icg), ne(sh.oc)), w);
    ggml_tensor* gx = place(ggml_new_tensor_3d(c, GGML_TYPE_F32, ne(sh.t), ne(sh.ic), 1), x);
    ggml_tensor* gb = place(ggml_new_tensor_1d(c, GGML_TYPE_F32, ne(sh.oc)), bias);
    ggml_tensor* node = kg::Conv1dDirect(c, gw, gx, gb, sh.stride, sh.padding, 1, sh.groups);
    ASSERT_NE(node, nullptr);
    place(node, {});
    ASSERT_TRUE(kg::RunConv1dDirect(gpu.launch(), node));
    gpu.Finish();
    auto direct = MedianRun(
        [&]() -> std::expected<void, std::string> {
          if (auto ok = kg::RunConv1dDirect(gpu.launch(), node); !ok)
            return std::unexpected(ok.error().detail);
          return {};
        },
        [&] { gpu.Finish(); }, kBatches, kRuns);
    ASSERT_TRUE(direct) << direct.error();
    const auto direct_values = Read(node);
    // The implicit GEMM, on its own node (llmp.conv1d.gemm).
    ggml_tensor* gemm_node =
        kg::Conv1dDirect(c, gw, gx, gb, sh.stride, sh.padding, 1, sh.groups, true);
    ASSERT_NE(gemm_node, nullptr);
    place(gemm_node, {});
    ASSERT_TRUE(kg::RunConv1dGemm(gpu.launch(), gemm_node));
    gpu.Finish();
    auto gemm = MedianRun(
        [&]() -> std::expected<void, std::string> {
          if (auto ok = kg::RunConv1dGemm(gpu.launch(), gemm_node); !ok)
            return std::unexpected(ok.error().detail);
          return {};
        },
        [&] { gpu.Finish(); }, kBatches, kRuns);
    ASSERT_TRUE(gemm) << gemm.error();
    const std::vector<double> want(decomposed->values.begin(), decomposed->values.end());
    EXPECT_LE(Gap(Read(gemm_node), want), 1e-3);
    EXPECT_LE(Gap(direct_values, want), 1e-3)
        << direct_values.size() << " vs " << want.size() << ": " << direct_values[0] << " vs "
        << want[0] << ", " << direct_values.back() << " vs " << want.back();
    std::printf(
        "conv1d timing | %-34s | field %5llu | direct %10.1f us | gemm %10.1f us | "
        "decomposed %10.1f us | direct/dec %.2f | gemm/dec %.2f | tiles %llu\n",
        sh.name, static_cast<unsigned long long>(icg * sh.k), *direct * 1e6, *gemm * 1e6,
        decomposed->seconds * 1e6, *direct / decomposed->seconds, *gemm / decomposed->seconds,
        static_cast<unsigned long long>(
            (((sh.t + (2 * sh.padding) - sh.k) / sh.stride + 1 + 127) / 128) *
            ((sh.oc / sh.groups + 63) / 64) * sh.groups));
  }
}

// The polyphase GEMM against the gather (P6a-1): the codec's transposed
// upsamplings (K = 2s) and a 2x one, each on its own GGML node; the two
// results must agree.
TEST(MediaOpsGpuTest, DISABLED_TimingConvTranspose1dGatherAgainstGemm) {
  struct Shape {
    const char* name;
    std::uint64_t t, ic, oc, k;
    std::uint32_t stride;
  };
  constexpr std::array kShapes{
      Shape{"qwen3-tts up2 C1024 K2 s2", 164, 1024, 1024, 2, 2},
      Shape{"qwen3-tts r8 1536->768 K16", 328, 1536, 768, 16, 8},
      Shape{"qwen3-tts r5 768->384 K10", 2624, 768, 384, 10, 5},
      Shape{"qwen3-tts r4 384->192 K8", 13120, 384, 192, 8, 4},
      Shape{"qwen3-tts r3 192->96 K6", 52480, 192, 96, 6, 3},
  };
  constexpr int kBatches = 3, kRuns = 10;
  auto& gpu = Gpu::Instance();
  std::mt19937 rng(20261114);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  for (const Shape& sh : kShapes) {
    SCOPED_TRACE(sh.name);
    std::vector<float> w(sh.k * sh.oc * sh.ic), x(sh.t * sh.ic), bias(sh.oc);
    for (float& v : w) v = u(rng) / static_cast<float>(sh.ic);
    for (float& v : x) v = u(rng);
    for (float& v : bias) v = u(rng);
    Device mem;
    auto arena = kg::TensorArena::Create(8);
    ASSERT_TRUE(arena);
    ggml_context* c = arena->context();
    const auto place = [&](ggml_tensor* t, const std::vector<float>& v) {
      const std::uint64_t at = mem.Allocate(ggml_nbytes(t));
      kg::TensorArena::Bind(t, at);
      if (!v.empty())
        EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(at), v.data(), v.size() * sizeof(float),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);  // see Device::Allocate
      return t;
    };
    const auto ne = [](std::uint64_t v) { return static_cast<std::int64_t>(v); };
    ggml_tensor* gw =
        place(ggml_new_tensor_3d(c, GGML_TYPE_F32, ne(sh.k), ne(sh.oc), ne(sh.ic)), w);
    ggml_tensor* gx = place(ggml_new_tensor_3d(c, GGML_TYPE_F32, ne(sh.t), ne(sh.ic), 1), x);
    ggml_tensor* gb = place(ggml_new_tensor_1d(c, GGML_TYPE_F32, ne(sh.oc)), bias);
    double seconds[2] = {};
    std::vector<float> gemm_values;
    std::vector<double> gather_values;
    for (int arm = 0; arm < 2; ++arm) {
      const bool gemm = arm == 1;
      ggml_tensor* node = kg::ConvTranspose1dDirect(c, gw, gx, gb, sh.stride, 0, 0, 1, 1, gemm);
      ASSERT_NE(node, nullptr);
      place(node, {});
      const auto once = [&]() -> std::expected<void, std::string> {
        auto ok = gemm ? kg::RunConvTranspose1dGemm(gpu.launch(), node)
                       : kg::RunConvTranspose1d(gpu.launch(), node);
        if (!ok) return std::unexpected(ok.error().detail);
        return {};
      };
      ASSERT_TRUE(once());
      gpu.Finish();
      auto timed = MedianRun(once, [&] { gpu.Finish(); }, kBatches, kRuns);
      ASSERT_TRUE(timed) << timed.error();
      seconds[arm] = *timed;
      const auto read = Read(node);
      if (gemm) {
        gemm_values = read;
      } else {
        gather_values.assign(read.begin(), read.end());
      }
    }
    EXPECT_LE(Gap(gemm_values, gather_values), 1e-3);
    std::printf(
        "conv_transpose1d timing | %-30s | gather %10.1f us | gemm %10.1f us | ratio %.3f\n",
        sh.name, seconds[0] * 1e6, seconds[1] * 1e6, seconds[1] / seconds[0]);
  }
}

TEST(MediaOpsGpuTest, FusedInstanceNormSnakeWeightNormAndCoopLstmMatchReference) {
  using format::Encoding;
  std::mt19937 rng(20261123);
  std::uniform_real_distribution<float> u(-1.5F, 1.5F);
  std::uniform_real_distribution<float> pos(0.25F, 2.5F);

  const auto fill = [&](std::size_t n, auto&& dist) {
    std::vector<float> out(n);
    for (float& v : out) v = dist(rng);
    return out;
  };
  const auto check_fused = [&](const char* label, ir::Builder& b, const mc::Bindings& bind,
                               std::string_view want_impl) {
    SCOPED_TRACE(label);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    auto exec = kn::reference::Executor::Create(*graph);
    ASSERT_TRUE(exec) << exec.error().detail;
    for (const auto& [id, values] : bind.values) ASSERT_TRUE(exec->BindValues(id, values));
    ASSERT_TRUE(exec->Run());
    const auto want_f = exec->Values(graph->outputs()[0]);
    ASSERT_TRUE(want_f);
    const std::vector<double> want(want_f->begin(), want_f->end());
    auto fused = RunOnGpu(*graph, bind, {});
    ASSERT_TRUE(fused) << fused.error();
    EXPECT_TRUE(fused->implementations.contains(std::string(want_impl)))
        << "expected " << want_impl << " to be selected";
    EXPECT_LE(Gap(fused->values, want), kBound);
  };

  // 1. InstanceNormAffine: aligned (T%4==0, gamma_bias=1.0) and tail (T%4!=0, N>1, gamma_bias=0.0).
  for (const auto& [name, t, c, n, bias] : std::array<std::tuple<const char*, std::uint64_t,
                                                                 std::uint64_t, std::uint64_t, float>,
                                                      2>{{{"inorm aligned", 64, 16, 2, 1.0F},
                                                          {"inorm tail", 37, 7, 3, 0.0F}}}) {
    ir::Builder b;
    b.SetOwner(0);
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({t, 1, c, n})), "x");
    const auto gb = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({2 * c})), "gb");
    const std::array<ir::TensorId, 2> srcs{x, gb};
    const auto y = b.Fused(ir::FusedKind::kInstanceNormAffine, srcs,
                           ir::InstanceNormAffineParams{.eps = 1e-5F, .gamma_bias = bias});
    b.Output(y[0]);
    mc::Bindings bind;
    bind.values.emplace_back(x, fill(t * c * n, u));
    bind.values.emplace_back(gb, fill(2 * c, u));
    check_fused(name, b, bind, kg::kInstanceNormAffineName);
  }

  // 2. SnakeAlpha: aligned (plane%4==0, N>1) and tail (plane%4!=0, N>1).
  for (const auto& [name, w, h, c, n] :
       std::array<std::tuple<const char*, std::uint64_t, std::uint64_t, std::uint64_t,
                             std::uint64_t>,
                  2>{{{"snake aligned", 64, 2, 12, 2}, {"snake tail", 37, 1, 7, 3}}}) {
    ir::Builder b;
    b.SetOwner(0);
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({w, h, c, n})), "x");
    const auto alpha = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({1, 1, c, 1})), "alpha");
    const std::array<ir::TensorId, 2> srcs{x, alpha};
    const auto y = b.Fused(ir::FusedKind::kSnakeAlpha, srcs);
    b.Output(y[0]);
    mc::Bindings bind;
    bind.values.emplace_back(x, fill(w * h * c * n, u));
    bind.values.emplace_back(alpha, fill(c, pos));
    check_fused(name, b, bind, kg::kSnakeAlphaName);
  }

  // 3. WeightNorm: aligned (inner%4==0) and tail (inner%4!=0).
  for (const auto& [name, inner, outer] :
       std::array<std::tuple<const char*, std::uint64_t, std::uint64_t>, 2>{
           {{"weight_norm aligned", 128, 32}, {"weight_norm tail", 37, 19}}}) {
    ir::Builder b;
    b.SetOwner(0);
    const auto v = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({inner, outer})), "v");
    const auto g = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({1, outer})), "g");
    const std::array<ir::TensorId, 2> srcs{v, g};
    const auto y = b.Fused(ir::FusedKind::kWeightNorm, srcs);
    b.Output(y[0]);
    mc::Bindings bind;
    bind.values.emplace_back(v, fill(inner * outer, u));
    bind.values.emplace_back(g, fill(outer, pos));
    check_fused(name, b, bind, kg::kWeightNormName);
  }

  // 4. LstmCoopKernel: F32 float4 path (hidden=128, fwd & rev) and odd hidden >= 64 (hidden=67, B=2).
  for (const auto& [name, hidden, steps, batch, reverse] :
       std::array<std::tuple<const char*, std::uint64_t, std::uint64_t, std::uint64_t, bool>, 3>{
           {{"lstm coop f32 vec4 fwd", 128, 12, 1, false},
            {"lstm coop f32 vec4 rev", 128, 12, 1, true},
            {"lstm coop odd hidden", 67, 9, 2, false}}}) {
    ir::Builder b;
    b.SetOwner(0);
    const auto xp = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({4 * hidden, steps, batch})), "xp");
    const auto whh = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({hidden, 4 * hidden})), "whh");
    const auto h0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({hidden, batch})), "h0");
    const auto c0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({hidden, batch})), "c0");
    const std::array<ir::TensorId, 4> srcs{xp, whh, h0, c0};
    const auto y = b.Fused(
        ir::FusedKind::kLstm, srcs,
        ir::LstmParams{.reverse = reverse, .hidden = static_cast<std::uint32_t>(hidden)});
    b.Output(y[0]);
    mc::Bindings bind;
    bind.values.emplace_back(xp, fill(4 * hidden * steps * batch, u));
    auto whh_v = fill(hidden * 4 * hidden, u);
    for (float& v : whh_v) v /= static_cast<float>(hidden);
    bind.values.emplace_back(whh, std::move(whh_v));
    bind.values.emplace_back(h0, fill(hidden * batch, u));
    bind.values.emplace_back(c0, fill(hidden * batch, u));
    check_fused(name, b, bind, kg::kLstmName);
  }
}

// Regression test: fused InstanceNormAffine (AdaIN) must center x before
// scaling so constant large-mean channels preserve small learned beta without
// catastrophic cancellation.
TEST(MediaOpsGpuTest, FusedInstanceNormAffinePreservesBetaOnConstantLargeMeanChannel) {
  using format::Encoding;
  for (const auto& [name, t] :
       std::array<std::pair<const char*, std::uint64_t>, 2>{{{"vec4", 64}, {"scalar", 37}}}) {
    SCOPED_TRACE(name);
    constexpr std::uint64_t kChannels = 4;
    constexpr float kBeta = 0.001F;
    ir::Builder b;
    b.SetOwner(0);
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({t, 1, kChannels, 1})), "x");
    const auto gb = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({2 * kChannels})), "gb");
    const std::array<ir::TensorId, 2> srcs{x, gb};
    const auto y = b.Fused(ir::FusedKind::kInstanceNormAffine, srcs,
                           ir::InstanceNormAffineParams{.eps = 1e-5F, .gamma_bias = 0.0F});
    b.Output(y[0]);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;

    mc::Bindings bind;
    bind.values.emplace_back(x, std::vector<float>(t * kChannels, 128.0F));
    std::vector<float> gb_vals(2 * kChannels, 0.0F);
    for (std::uint64_t c = 0; c < kChannels; ++c) {
      gb_vals[c] = 1.0F;              // gamma = 1
      gb_vals[kChannels + c] = kBeta;  // beta = 0.001
    }
    bind.values.emplace_back(gb, std::move(gb_vals));

    auto fused = RunOnGpu(*graph, bind, {});
    ASSERT_TRUE(fused) << fused.error();
    EXPECT_TRUE(fused->implementations.contains(std::string(kg::kInstanceNormAffineName)));
    ASSERT_EQ(fused->values.size(), t * kChannels);
    for (const float v : fused->values) {
      EXPECT_NEAR(v, kBeta, 1e-6F);
    }
  }
}

}  // namespace
}  // namespace llmp
