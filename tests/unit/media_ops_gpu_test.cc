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
  auto plan =
      pl::Plan(graph.Clone(), gpu.registry(), {.device_class = "sm_121", .arch = 121}, pl::Policy{},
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
      // The direct kernel's domain: (IC / g) · K at most 224 (capabilities.cc).
      if (c.inputs.at("kernel").ne[0] * c.inputs.at("kernel").ne[1] <= 224)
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
    const std::vector<double> want(decomposed->values.begin(), decomposed->values.end());
    EXPECT_LE(Gap(direct_values, want), 1e-3)
        << direct_values.size() << " vs " << want.size() << ": " << direct_values[0] << " vs "
        << want[0] << ", " << direct_values.back() << " vs " << want.back();
    std::printf(
        "conv1d timing | %-34s | field %5llu | direct %10.1f us | decomposed %10.1f us | "
        "ratio %.2f\n",
        sh.name, static_cast<unsigned long long>(icg * sh.k), *direct * 1e6,
        decomposed->seconds * 1e6, *direct / decomposed->seconds);
  }
}

}  // namespace
}  // namespace llmp
