// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The decode module's templates (kernels/decode/products.h, D-108) against
// the tuned kernels they would someday replace, one representative
// Qwen3.8 shape each, on a GB10 (the tuned kernels are sm_121a-only):
//
//   vector      MXFP8 K 2560 x N 10240 (blk.N.attn_qkv), rows 1 and 16,
//               against llmp.mxfp8.mul_mat_vec;
//   vector_glu  MXFP8 K 2560 x N 640 gate and up (the shared expert), rows
//               1 and 16, against two llmp.mxfp8.mul_mat_vec and SwiGLU;
//   matrix      the qkv shape, rows 512, against llmp.mxfp8.quantize,
//               .swizzle and .gemm (CUTLASS), and the swizzle alone;
//               matrix_fma beside it;
//   grouped     NVFP4 experts in the CUTLASS layout (512 experts, gate and
//               up K 2560 x N 1280), 10 of 512 experts a token: rows 1 and
//               16 against llmp.moe.gemv, rows 512 against llmp.moe.route,
//               .quantize and .gemm (CUTLASS), and the route alone;
//   rows        the n-gram table's row-interleaved NVFP4 rows (160 values),
//               16 ids a token at 1, 16 and 512 tokens, against
//               llmp.nvfp4.get_rows.
// The worklist the grouped template reads is built on the host here; the
// tuned path's routing is timed alone beside it. Weights are constant
// bytes (speed does not depend on their values), sized as the model's;
// decode-shaped products rotate over copies of their weights (4 of qkv,
// 16 of the shared expert) or over 8 routings and id sets, so successive
// launches do not find their weights in L2.
//
// Each candidate is one CUDA graph of --reps launches, replayed --batches
// times in alternation with its counterpart on one stream; the median
// replay's time per launch is reported (JSON lines), with the batches'
// range. Informational: nothing here selects an implementation.
//
//   affine      F11-2a: the affine prefill GEMM against the tile template,
//               Llama 3.3 70B linears in AWQ's and MLX's formats, rows 32 to 4096
//               (--case affine only).
//   affine_decode F11-2b: the affine vector and vector_glu products, Llama 3.3
//               70B's and Qwen3.8 27B's linears (and smaller ones) in AWQ's,
//               GPTQ's and MLX's formats, rows 1 to 16: the F32 vector kernel
//               against the tensor-core form (".tiles") and the shape's own
//               choice (--case affine_decode only).
//
//   nvfp4_dense F7c: dense NVFP4 products at rows 1 to 2,048: the decode
//               family's vector kernels and tiles over the split and scale-atom
//               layouts and a declared W4A4 product (llmp.nvfp4.gemm.cutlass),
//               Llama 4 Scout's and Llama 3.3 70B's linears (--case nvfp4_dense
//               only).
//
//   fp4_fused   NV4P: the declared-W4A4 GEMM and its fused GLU and residual
//               forms against llmp.nvfp4.gemm.cutlass and the plan before, rows
//               4 to 8192 (--case fp4_fused [--only PREFIX]).
//   fp4_shared  NV4P: products of one input over one prepare_fp4_rows against
//               each quantizing its own (--case fp4_shared [--only PREFIX]).
//
//   nvfp4_w4a8  XM8c: NVFP4 products over int8 activations against the
//               production decode products, rows 1 to 16, cold weights
//               (--case nvfp4_w4a8 [--only llama70|scout|qwen27]).
//
//   llmp_decode_templates [--case
//   all|mxfp8|glu|grouped|rows|dense|onebit|onebit_rect|affine|affine_decode|nvfp4_dense|
//   fp8_gemm|fp8_fused|fp8_shared|fp4_fused|fp4_shared|nvfp4_w4a8|fp8_tiles|nvfp4_ggml|grouped_vector|
//   grouped_prefill|grouped_glu|nvfp4_grouped_glu|nvfp4_ggml_prefill]
//   [--rows 1|16|512] [--only PREFIX (affine_decode: a shape prefix or a format)]
//   [--splits (affine_decode: each forced split-K against the device's)]
//   [--inputs (affine_decode: only each block's own input against the
//   prepared one, XM8b's table sweep)]
//                         [--reps 64] [--batches 7]

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <format>
#include <functional>
#include <memory>
#include <numeric>
#include <print>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "components/graph_io.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "ggml.h"
#include "ir/builder.h"
#include "ir/op.h"
#include "kernels/decode/fp4_gemm.h"
#include "kernels/decode/fp8_gemm.h"
#include "kernels/decode/implementations.h"
#include "kernels/decode/launch.h"
#include "kernels/decode/nvfp4_w4a8.h"
#include "kernels/decode/products.h"
#include "kernels/ggml/executor.h"
#include "kernels/ggml/fusion.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/lower.h"
#include "kernels/ggml/moe_layout.h"
#include "kernels/ggml/nvfp4_cutlass.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/tensors.h"
#include "planner/plan.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

namespace {

namespace kg = llmp::kernels::ggml;
namespace decode = llmp::kernels::decode;
namespace fp4 = llmp::kernels::decode::fp4;
namespace format = llmp::format;
namespace pl = llmp::planner;
namespace co = llmp::components;
namespace kn = llmp::kernels;
namespace ir = llmp::ir;
using format::Encoding;
using format::Layout;
using format::PartRole;

using Status = std::expected<void, std::string>;

[[noreturn]] void Die(std::string_view what) {
  (void)std::fflush(stdout);
  std::println(stderr, "llmp_decode_templates: {}", what);
  (void)std::fflush(stderr);
  std::_Exit(1);  // no GPU-resource destructors after a failure
}

void Cuda(cudaError_t status, std::string_view what) {
  if (status != cudaSuccess) {
    Die(std::format("{}: {}", what, cudaGetErrorString(status)));
  }
}

template <typename T>
T Ok(std::expected<T, std::string> value, std::string_view what) {
  if (!value) {
    Die(std::format("{}: {}", what, value.error()));
  }
  return std::move(*value);
}
void Ok(const Status& status, std::string_view what) {
  if (!status) {
    Die(std::format("{}: {}", what, status.error()));
  }
}

template <typename T>
T* Pointer(std::uint64_t address) {
  return reinterpret_cast<T*>(address);  // NOLINT(performance-no-int-to-ptr)
}

constexpr std::uint64_t kWorkspace = std::uint64_t{512} << 20U;
constexpr std::int64_t kWidth = 2560;
constexpr std::int64_t kFfn = 640;
constexpr std::int64_t kQkv = 10240;
constexpr std::int64_t kExperts = 512;
constexpr std::int64_t kUsed = 10;
constexpr std::size_t kRoutings = 8;

class Bench {
 public:
  using Replay = std::function<void()>;

  Bench(int reps, int batches, int rows) : reps_(reps), batches_(batches), rows_(rows) {
    auto execution = llmp::providers::cuda::OpenDeviceExecution(0);
    if (!execution) {
      Die("no CUDA device execution");
    }
    execution_ = std::move(*execution);
    stream_ = execution_->CreateStream().value();
    native_ = static_cast<cudaStream_t>(execution_->Submission(stream_).value().handle);
    auto launch = kg::LaunchContext::Create(
        0, *execution_, stream_,
        {.base = Allocate(kWorkspace), .size = llmp::base::Bytes(kWorkspace)});
    if (!launch) {
      Die(launch.error().detail);
    }
    launch_ = std::move(*launch);
    arena_ = std::make_unique<kg::TensorArena>(kg::TensorArena::Create(4096).value());
    auto registry = llmp::execution::Registry::Create(kg::Implementations());
    if (!registry) {
      Die("the GGML module's registry");
    }
    registry_ = std::make_unique<llmp::execution::Registry>(std::move(*registry));
    Cuda(cudaEventCreate(&start_), "event");
    Cuda(cudaEventCreate(&end_), "event");
  }

  bool RowsEnabled(std::int64_t rows) const { return rows_ == 0 || rows_ == rows; }
  bool RowsExact(std::int64_t rows) const { return rows_ == rows; }
  cudaStream_t native() const { return native_; }

  std::uint64_t Allocate(std::uint64_t bytes, int fill = 0) {
    void* p = nullptr;
    const auto allocated = std::max<std::uint64_t>(bytes, 256);
    Cuda(cudaMalloc(&p, allocated), "cudaMalloc");
    allocated_bytes_ += allocated;
    Cuda(cudaMemset(p, fill, bytes), "cudaMemset");
    return reinterpret_cast<std::uintptr_t>(p);
  }
  template <typename T>
  T* Upload(const std::vector<T>& host) {
    auto* p = Pointer<T>(Allocate(host.size() * sizeof(T)));
    Cuda(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
  }

  ggml_context* c() const { return arena_->context(); }
  ggml_tensor* Leaf(ggml_tensor* t, std::uint64_t address) {
    kg::TensorArena::Bind(t, address);
    return t;
  }
  ggml_tensor* Leaf(ggml_tensor* t, const void* address) {
    return Leaf(t, reinterpret_cast<std::uintptr_t>(address));
  }

  // Lowers an IR graph using the production planner and lowering engine.
  kg::LoweredStep Lower(
      const ir::Graph& graph, std::span<const co::StepWeight> weights = {},
      const std::function<std::uint64_t(const ir::WeightRef&, PartRole)>& weight_addr = {},
      const std::vector<const void*>& input_sources = {}, std::uint64_t activation_bytes = 0) {
    pl::DeviceFacts facts{
        .device_class = "sm_121", .arch = 121, .features = llmp::execution::kBf16Mma};
    auto plan = pl::Plan(graph.Clone(), *registry_, facts, {});
    if (!plan) Die(plan.error().detail);
    const std::uint64_t extent = std::max(plan->placement.extent, activation_bytes);
    const std::uint64_t act_base = Allocate(std::max<std::uint64_t>(extent, 256));
    kn::Addresses addresses{
        .weight = weight_addr,
        .weight_rows = {},
        .state = {},
        .save = {},
        .save_rows = 0,
        .activations = act_base,
        .activation_bytes = extent,
        .activation_alignment = 256,
        .state_alignment = {},
        .expert_part = {},
        .weight_alignment = {},
    };
    co::GraphBuildIO io{graph, graph.inputs(), graph.outputs(), weights};
    auto lowered = kg::LowerStep({*plan, io, addresses}, *registry_, kg::DeviceChoicesOf(*launch_));
    if (!lowered) Die(lowered.error().detail);
    for (std::size_t i = 0; i < lowered->inputs.size(); ++i) {
      if (i < input_sources.size() && input_sources[i] != nullptr) {
        Cuda(cudaMemcpyAsync(reinterpret_cast<void*>(lowered->inputs[i].device_address),
                             input_sources[i], lowered->inputs[i].bytes, cudaMemcpyDeviceToDevice,
                             native_),
             "input copy");
      }
    }
    Cuda(cudaStreamSynchronize(native_), "input sync");
    return std::move(*lowered);
  }

  // The lowered steps planned, bound and captured: launch r runs step r mod steps.
  Replay Tuned(const std::vector<kg::LoweredStep>& steps) {
    std::vector<std::shared_ptr<kg::BoundGraph>> bound;
    for (const auto& step : steps) {
      if (bound.empty()) {
        for (const auto& s : step.plan.steps)
          std::println(R"({{"kind":"resolved_route","implementation":"{}"}})", s.implementation);
      }
      auto one = kg::BoundGraph::Bind(*registry_, step.plan);
      if (!one) {
        Die(one.error().detail);
      }
      bound.push_back(std::make_shared<kg::BoundGraph>(std::move(*one)));
    }
    auto graph =
        launch_->Capture([&](kg::LaunchContext& l) -> std::expected<void, kg::KernelFailure> {
          for (int r = 0; r < reps_; ++r) {
            if (auto ran = bound[static_cast<std::size_t>(r) % bound.size()]->Run(l); !ran) {
              return ran;
            }
          }
          return {};
        });
    if (!graph) {
      Die(graph.error().detail);
    }
    auto captured = std::make_shared<kg::CapturedGraph>(std::move(*graph));
    return [this, bound, captured] {
      if (auto ran = launch_->Launch(*captured); !ran) {
        Die(ran.error().detail);
      }
    };
  }

  // Single-node GGML plans (one step a node, by its implementation name),
  // bound and captured: launch r runs plan r mod plans.
  Replay Nodes(const std::vector<std::pair<ggml_tensor*, std::string_view>>& nodes) {
    std::vector<kg::LoweredStep> steps;
    for (const auto& [node, name] : nodes) {
      kg::LoweredStep step;
      const auto at = registry_->Find(name);
      if (!at) Die(std::format("no implementation {}", name));
      step.plan.steps.push_back(
          {.operation = registry_->at(*at).operation, .implementation = name, .nodes = {node}});
      steps.push_back(std::move(step));
    }
    return Tuned(steps);
  }

  // The decode module's launches, captured on the same stream: launch r is
  // queue(stream, r).
  Replay Ours(const std::function<Status(void*, std::size_t)>& queue) {
    for (int r = 0; r < reps_; ++r) {  // checks and module loads, outside the capture
      Ok(queue(native_, static_cast<std::size_t>(r)), "a first launch");
    }
    Cuda(cudaStreamSynchronize(native_), "sync");
    (void)execution_->Submission(stream_);
    Cuda(cudaStreamBeginCapture(native_, cudaStreamCaptureModeThreadLocal), "capture");
    for (int r = 0; r < reps_; ++r) {
      Ok(queue(native_, static_cast<std::size_t>(r)), "capture a launch");
    }
    cudaGraph_t graph = nullptr;
    Cuda(cudaStreamEndCapture(native_, &graph), "end capture");
    cudaGraphExec_t exec = nullptr;
    Cuda(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    Cuda(cudaGraphDestroy(graph), "graph");
    return [this, exec] {
      (void)execution_->Submission(stream_);
      Cuda(cudaGraphLaunch(exec, native_), "graph launch");
    };
  }

  // Microseconds a launch: the median batch, and the batches' range.
  struct Time {
    double median = 0;
    double low = 0;
    double high = 0;
  };
  std::vector<Time> Measure(const std::vector<Replay>& candidates) {
    for (const Replay& r : candidates) {  // warm
      r();
      r();
    }
    Cuda(cudaStreamSynchronize(native_), "warm");
    std::vector<std::vector<double>> samples(candidates.size());
    for (int b = 0; b < batches_; ++b) {
      for (std::size_t i = 0; i < candidates.size(); ++i) {
        const std::size_t c = (b % 2 == 0) ? i : candidates.size() - 1 - i;  // ABBA
        Cuda(cudaEventRecord(start_, native_), "event");
        candidates[c]();
        Cuda(cudaEventRecord(end_, native_), "event");
        Cuda(cudaEventSynchronize(end_), "event wait");
        float ms = 0;
        Cuda(cudaEventElapsedTime(&ms, start_, end_), "event time");
        samples[c].push_back(static_cast<double>(ms) * 1000.0 / reps_);
      }
    }
    std::vector<Time> out;
    for (std::vector<double>& s : samples) {
      std::ranges::sort(s);
      out.push_back({.median = s[s.size() / 2], .low = s.front(), .high = s.back()});
    }
    return out;
  }

  void Report(std::string_view tmpl, std::string_view shape, std::int64_t rows,
              const std::vector<std::string>& names, const std::vector<Replay>& candidates,
              const float* baseline = nullptr, const float* candidate = nullptr,
              std::size_t elements = 0, double tolerance = 0.01) {
    if (baseline && candidate) {
      candidates[0]();
      candidates[1]();
      Cuda(cudaStreamSynchronize(native_), "correctness sync");
      std::vector<float> a(elements), z(elements);
      Cuda(cudaMemcpy(a.data(), baseline, elements * sizeof(float), cudaMemcpyDeviceToHost),
           "baseline result");
      Cuda(cudaMemcpy(z.data(), candidate, elements * sizeof(float), cudaMemcpyDeviceToHost),
           "candidate result");
      double squared = 0, reference = 0;
      for (std::size_t i = 0; i < elements; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(z[i])) Die("non-finite comparison output");
        const double delta = static_cast<double>(a[i]) - z[i];
        squared += delta * delta;
        reference += static_cast<double>(a[i]) * a[i];
      }
      const double rms = std::sqrt(squared / std::max(reference, 1e-20));
      std::println(
          R"({{"kind":"correctness","template":"{}","rows":{},"relative_rms":{:.9g},"tolerance":{}}})",
          tmpl, rows, rms, tolerance);
      if (rms > tolerance)
        Die(std::format("{} relative RMS {} exceeds frozen tolerance {}; first output {} vs {}",
                        names[1], rms, tolerance, a.front(), z.front()));
    }
    std::size_t free = 0, total = 0;
    Cuda(cudaMemGetInfo(&free, &total), "memory accounting");
    std::println(
        R"({{"kind":"memory","template":"{}","rows":{},"harness_allocated_bytes":{},"device_used_bytes":{},"device_total_bytes":{}}})",
        tmpl, rows, allocated_bytes_, total - free, total);
    const std::vector<Time> times = Measure(candidates);
    for (std::size_t i = 0; i < names.size(); ++i) {
      std::println(
          R"({{"template": "{}", "shape": "{}", "rows": {}, "candidate": "{}", "us": {:.2f}, "low": {:.2f}, "high": {:.2f}}})",
          tmpl, shape, rows, names[i], times[i].median, times[i].low, times[i].high);
    }
    (void)std::fflush(stdout);
  }

 private:
  std::uint64_t allocated_bytes_ = 0;
  int reps_;
  int batches_;
  int rows_;
  std::unique_ptr<llmp::providers::DeviceExecution> execution_;
  llmp::providers::StreamId stream_;
  cudaStream_t native_ = nullptr;
  std::unique_ptr<kg::LaunchContext> launch_;
  std::unique_ptr<kg::TensorArena> arena_;
  std::unique_ptr<llmp::execution::Registry> registry_;
  cudaEvent_t start_ = nullptr;
  cudaEvent_t end_ = nullptr;
};

std::vector<float> Normal(std::size_t n, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> out(n);
  for (float& v : out) {
    v = dist(rng);
  }
  return out;
}

format::TensorFormat Format(Encoding e, Layout l, std::int64_t k, std::int64_t n,
                            std::uint8_t stacked = 1) {
  format::TensorFormat f;
  f.encoding = e;
  f.layout = l;
  f.shape =
      format::ShapeOf(std::array{static_cast<std::uint64_t>(k), static_cast<std::uint64_t>(n)})
          .value();
  f.stacked = stacked;
  return f;
}

// An MXFP8 [k, n]: codes 0x38 (1.0), scales 127 (1.0).
struct Mxfp8 {
  std::uint64_t codes = 0;
  std::uint64_t scales = 0;
  std::int64_t k = 0;
  std::int64_t n = 0;
  std::array<decode::DevicePart, 2> parts{};
  decode::Weight weight() const {
    return {.format = Format(Encoding::kMxfp8, Layout::kSplit, k, n), .parts = parts};
  }
  ggml_tensor* Codes(Bench& b) const {
    return b.Leaf(ggml_new_tensor_2d(b.c(), GGML_TYPE_I8, k, n), codes);
  }
  ggml_tensor* Scales(Bench& b) const {
    return b.Leaf(ggml_new_tensor_2d(b.c(), GGML_TYPE_I8, k / 32, n), scales);
  }
};
std::vector<Mxfp8> MakeMxfp8(Bench& b, std::int64_t k, std::int64_t n, std::size_t copies) {
  std::vector<Mxfp8> out;
  for (std::size_t i = 0; i < copies; ++i) {
    Mxfp8 m;
    m.k = k;
    m.n = n;
    m.codes = b.Allocate(static_cast<std::uint64_t>(k * n), 0x38);
    m.scales = b.Allocate(static_cast<std::uint64_t>(k / 32 * n), 127);
    m.parts = {{{PartRole::kCodes, Pointer<const void>(m.codes), static_cast<std::uint64_t>(k * n)},
                {PartRole::kBlockScales, Pointer<const void>(m.scales),
                 static_cast<std::uint64_t>(k / 32 * n)}}};
    out.push_back(m);
  }
  return out;
}

void VectorAndMatrix(Bench& b) {
  const std::vector<Mxfp8> w = MakeMxfp8(b, kWidth, kQkv, 4);
  for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{16}, std::int64_t{512}}) {
    if (!b.RowsEnabled(rows)) continue;
    float* x = b.Upload(Normal(static_cast<std::size_t>(kWidth * rows), 1));
    auto* y = Pointer<float>(b.Allocate(static_cast<std::uint64_t>(kQkv * rows * 4)));
    const auto product = [&](const Mxfp8& m) {
      return decode::Product{.weight = m.weight(),
                             .first = 0,
                             .outputs = kQkv,
                             .x = x,
                             .rows = static_cast<std::uint64_t>(rows),
                             .x_stride = kWidth,
                             .y = y,
                             .y_stride = kQkv};
    };
    std::vector<kg::LoweredStep> tuned;
    for (const Mxfp8& m : w) {
      ir::Builder bld;
      const auto xt = bld.Input(ir::Dense(
          Encoding::kF32,
          ir::ShapeOf({static_cast<std::uint64_t>(kWidth), static_cast<std::uint64_t>(rows)})));
      const auto wt = bld.Weight(m.weight().format, ir::WeightRef{});
      bld.Output(bld.MatMul(wt, xt));
      auto g = std::move(bld).Finish();
      if (!g) Die(g.error().detail);
      const std::array w_spec{co::StepWeight{
          .tensor = wt,
          .ref = ir::WeightRef{},
          .parts = {{"codes", PartRole::kCodes}, {"scales", PartRole::kBlockScales}}}};
      tuned.push_back(b.Lower(*g, w_spec,
                              [&](const ir::WeightRef&, PartRole role) {
                                return role == PartRole::kCodes ? m.codes : m.scales;
                              },
                              {x}));
    }
    if (rows <= 16) {
      const auto incumbent = b.Tuned(tuned);
      b.Report("vector", "mxfp8.split K2560 N10240", rows,
               {"llmp.mxfp8.mul_mat_vec", "llmp.decode.vector.mxfp8.split"},
               {incumbent, b.Ours([&](void* s, std::size_t r) {
                  return decode::RunVector(product(w[r % w.size()]), s);
                })},
               static_cast<const float*>(tuned.back().keep.front()->data), y,
               static_cast<std::size_t>(kQkv * rows));
      continue;
    }
    std::vector<kg::LoweredStep> swizzle;
    for (const Mxfp8& m : w) {
      ir::Builder bld;
      const auto sc = bld.Input(Format(Encoding::kMxfp8, Layout::kSplit, kWidth / 32, kQkv));
      bld.Output(bld.Convert(sc, Encoding::kMxfp8));
      auto g = std::move(bld).Finish();
      if (!g) Die(g.error().detail);
      swizzle.push_back(b.Lower(*g, {}, [&](const ir::WeightRef&, PartRole) { return 0ULL; },
                                {Pointer<const void>(m.scales)}));
    }
    b.Report("matrix", "mxfp8.split K2560 N10240", rows,
             {"llmp.mxfp8.quantize+swizzle+gemm", "llmp.mxfp8.swizzle alone",
              "llmp.decode.matrix.mxfp8.split", "llmp.decode.matrix_fma.mxfp8.split"},
             {b.Tuned(tuned), b.Tuned(swizzle), b.Ours([&](void* s, std::size_t r) {
                return decode::RunMatrix(product(w[r % w.size()]), decode::MatrixPath::kMma, s);
              }),
              b.Ours([&](void* s, std::size_t r) {
                return decode::RunMatrix(product(w[r % w.size()]), decode::MatrixPath::kFma, s);
              })});
  }
}

void Glu(Bench& b) {
  const std::vector<Mxfp8> gate = MakeMxfp8(b, kWidth, kFfn, 16);
  const std::vector<Mxfp8> up = MakeMxfp8(b, kWidth, kFfn, 16);
  for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{16}}) {
    if (!b.RowsEnabled(rows)) continue;
    float* x = b.Upload(Normal(static_cast<std::size_t>(kWidth * rows), 2));
    auto* y = Pointer<float>(b.Allocate(static_cast<std::uint64_t>(kFfn * rows * 4)));
    std::vector<kg::LoweredStep> tuned;
    for (std::size_t i = 0; i < gate.size(); ++i) {
      ir::Builder bld;
      const auto xt = bld.Input(ir::Dense(
          Encoding::kF32,
          ir::ShapeOf({static_cast<std::uint64_t>(kWidth), static_cast<std::uint64_t>(rows)})));
      const auto wg =
          bld.Weight(gate[i].weight().format,
                     ir::WeightRef{.component = static_cast<std::uint16_t>(i), .layer = 0});
      const auto wu =
          bld.Weight(up[i].weight().format,
                     ir::WeightRef{.component = static_cast<std::uint16_t>(i), .layer = 1});
      const auto g = bld.MatMul(wg, xt);
      const auto u = bld.MatMul(wu, xt);
      bld.Output(bld.Glu(g, u, ir::GluParams{.kind = ir::GluKind::kSwiGlu}));
      auto graph = std::move(bld).Finish();
      if (!graph) Die(graph.error().detail);
      const std::array w_spec{
          co::StepWeight{
              .tensor = wg,
              .ref = ir::WeightRef{.component = static_cast<std::uint16_t>(i), .layer = 0},
              .parts = {{"codes", PartRole::kCodes}, {"scales", PartRole::kBlockScales}}},
          co::StepWeight{
              .tensor = wu,
              .ref = ir::WeightRef{.component = static_cast<std::uint16_t>(i), .layer = 1},
              .parts = {{"codes", PartRole::kCodes}, {"scales", PartRole::kBlockScales}}}};
      tuned.push_back(b.Lower(*graph, w_spec,
                              [&](const ir::WeightRef& ref, PartRole role) {
                                const auto& m = ref.layer == 0 ? gate[i] : up[i];
                                return role == PartRole::kCodes ? m.codes : m.scales;
                              },
                              {x}));
    }
    const auto incumbent = b.Tuned(tuned);
    b.Report("vector_glu", "mxfp8.split K2560 N640 gate and up", rows,
             {"2x llmp.mxfp8.mul_mat_vec+swiglu", "llmp.decode.vector_glu.mxfp8.split"},
             {incumbent, b.Ours([&](void* s, std::size_t r) {
                const decode::GluProduct p{.gate = gate[r % gate.size()].weight(),
                                           .up = up[r % up.size()].weight(),
                                           .outputs = kFfn,
                                           .glu = {.kind = llmp::ir::GluKind::kSwiGlu},
                                           .x = x,
                                           .rows = static_cast<std::uint64_t>(rows),
                                           .x_stride = kWidth,
                                           .y = y,
                                           .y_stride = kFfn};
                return decode::RunVectorGlu(p, s);
              })},
             static_cast<const float*>(tuned.back().keep.front()->data), y,
             static_cast<std::size_t>(kFfn * rows));
  }
}

// One routing of `tokens` tokens to kUsed of kExperts each, as the tuned
// path's ids and the decode module's worklist sorted by expert.
struct Routing {
  std::int32_t* ids = nullptr;
  std::int32_t* offsets = nullptr;
  std::int32_t* pair_rows = nullptr;
  std::int32_t* pair_out = nullptr;
  std::uint64_t pairs = 0;
};
Routing Route(Bench& b, std::int64_t tokens, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<std::int32_t> ids;
  for (std::int64_t t = 0; t < tokens; ++t) {
    std::vector<std::int32_t> all(kExperts);
    for (std::int32_t i = 0; i < kExperts; ++i) {
      all[static_cast<std::size_t>(i)] = i;
    }
    std::shuffle(all.begin(), all.end(), rng);
    ids.insert(ids.end(), all.begin(), all.begin() + kUsed);
  }
  std::vector<std::int32_t> offsets;
  std::vector<std::int32_t> pair_rows;
  std::vector<std::int32_t> pair_out;
  for (std::int32_t e = 0; e < kExperts; ++e) {
    offsets.push_back(static_cast<std::int32_t>(pair_rows.size()));
    for (std::size_t s = 0; s < ids.size(); ++s) {
      if (ids[s] == e) {
        pair_rows.push_back(static_cast<std::int32_t>(s / kUsed));
        pair_out.push_back(static_cast<std::int32_t>(s));
      }
    }
  }
  offsets.push_back(static_cast<std::int32_t>(pair_rows.size()));
  return {.ids = b.Upload(ids),
          .offsets = b.Upload(offsets),
          .pair_rows = b.Upload(pair_rows),
          .pair_out = b.Upload(pair_out),
          .pairs = pair_rows.size()};
}

void Grouped(Bench& b) {
  namespace moe = kg::moe;
  const moe::ExpertLayout l{.ffn = kFfn, .width = kWidth};
  const std::uint64_t stride = l.bytes();
  const std::uint64_t slab = b.Allocate(stride * kExperts, 0x22);
  // The decode module's operands: each expert's gate and up codes and atoms.
  const format::TensorFormat f = Format(Encoding::kNvfp4, Layout::kScaleAtoms, kWidth, 2 * kFfn, 2);
  std::vector<decode::Operand> operands;
  for (std::int64_t e = 0; e < kExperts; ++e) {
    const std::uint64_t base = slab + (static_cast<std::uint64_t>(e) * stride);
    const std::array<decode::DevicePart, 2> parts = {
        {{PartRole::kCodes, Pointer<const void>(base), l.gate_up_scales()},
         {PartRole::kBlockScales, Pointer<const void>(base + l.gate_up_scales()),
          l.down_codes() - l.gate_up_scales()}}};
    operands.push_back(Ok(decode::OperandOf({.format = f, .parts = parts}), "expert operand"));
  }
  const decode::Operand* table = b.Upload(operands);
  const std::string shape = "nvfp4.scale_atoms K2560 N1280, 10 of 512 experts";
  for (const std::int64_t tokens : {std::int64_t{1}, std::int64_t{16}, std::int64_t{512}}) {
    if (!b.RowsEnabled(tokens)) continue;
    std::vector<Routing> routings;
    for (std::size_t i = 0; i < (tokens <= 16 ? kRoutings : 1); ++i) {
      routings.push_back(Route(
          b, tokens, static_cast<std::uint32_t>(tokens * 100) + static_cast<std::uint32_t>(i)));
    }
    float* x = b.Upload(Normal(static_cast<std::size_t>(kWidth * tokens), 3));
    auto* y = Pointer<float>(b.Allocate(static_cast<std::uint64_t>(2 * kFfn * kUsed * tokens * 4)));
    const auto ours = [&](void* s, std::size_t r) {
      const Routing& route = routings[r % routings.size()];
      const decode::GroupedProduct p{.format = f,
                                     .experts = table,
                                     .experts_count = kExperts,
                                     .first = 0,
                                     .outputs = 2 * kFfn,
                                     .offsets = route.offsets,
                                     .pair_rows = route.pair_rows,
                                     .pair_out = route.pair_out,
                                     .pairs = route.pairs,
                                     .x = x,
                                     .x_rows = static_cast<std::uint64_t>(tokens),
                                     .x_stride = kWidth,
                                     .y = y,
                                     .y_rows = static_cast<std::uint64_t>(kUsed * tokens),
                                     .y_stride = 2 * kFfn,
                                     .rows_hint = route.pairs / kExperts};
      return decode::RunGrouped(p, s);
    };
    std::vector<kg::LoweredStep> tuned;
    std::vector<kg::LoweredStep> route_only;
    for (const Routing& route : routings) {
      ir::Builder bld;
      const auto wt = bld.Weight(f, ir::WeightRef{});
      const auto idt = bld.Input(ir::Dense(
          Encoding::kI32,
          ir::ShapeOf({static_cast<std::uint64_t>(kUsed), static_cast<std::uint64_t>(tokens)})));
      if (tokens <= 16) {
        const auto x3 = bld.Input(
            ir::Dense(Encoding::kF32, ir::ShapeOf({static_cast<std::uint64_t>(kWidth), 1ULL,
                                                   static_cast<std::uint64_t>(tokens)})));
        bld.Output(bld.MatMulId(wt, x3, idt));
        auto g = std::move(bld).Finish();
        if (!g) Die(g.error().detail);
        const std::array w_spec{co::StepWeight{
            .tensor = wt, .ref = ir::WeightRef{}, .parts = {{"slab", PartRole::kData}}}};
        tuned.push_back(b.Lower(*g, w_spec, [&](const ir::WeightRef&, PartRole) { return slab; },
                                {route.ids, x}));
      } else {
        const auto xt = bld.Input(ir::Dense(
            Encoding::kF32,
            ir::ShapeOf({static_cast<std::uint64_t>(kWidth), static_cast<std::uint64_t>(tokens)})));
        bld.Output(bld.MatMulId(wt, xt, idt));
        auto g = std::move(bld).Finish();
        if (!g) Die(g.error().detail);
        const std::array w_spec{co::StepWeight{
            .tensor = wt, .ref = ir::WeightRef{}, .parts = {{"slab", PartRole::kData}}}};
        tuned.push_back(b.Lower(*g, w_spec, [&](const ir::WeightRef&, PartRole) { return slab; },
                                {route.ids, x}));
        ir::Builder rbld;
        const auto ridt = rbld.Input(ir::Dense(
            Encoding::kI32,
            ir::ShapeOf({static_cast<std::uint64_t>(kUsed), static_cast<std::uint64_t>(tokens)})));
        const auto routed = rbld.ExpertSort(ridt, static_cast<std::uint32_t>(kExperts));
        rbld.Output(routed[0]);
        rbld.Output(routed[1]);
        auto rg = std::move(rbld).Finish();
        if (!rg) Die(rg.error().detail);
        route_only.push_back(
            b.Lower(*rg, {}, [&](const ir::WeightRef&, PartRole) { return 0ULL; }, {route.ids}));
      }
    }
    if (tokens <= 16) {
      b.Report("grouped", shape, tokens, {"llmp.moe.gemv", "llmp.decode.grouped.nvfp4.scale_atoms"},
               {b.Tuned(tuned), b.Ours(ours)});
      continue;
    }
    b.Report("grouped", shape, tokens,
             {"llmp.moe.route+quantize+gemm", "llmp.moe.route alone",
              "llmp.decode.grouped.nvfp4.scale_atoms"},
             {b.Tuned(tuned), b.Tuned(route_only), b.Ours(ours)});
  }
}

void Rows(Bench& b) {
  constexpr std::int64_t kTableRows = std::int64_t{1} << 20U;
  constexpr std::int64_t kValues = 160;
  constexpr std::int64_t kRowBytes = (kValues / 2) + (kValues / 16);
  const std::uint64_t table = b.Allocate(static_cast<std::uint64_t>(kTableRows * kRowBytes), 0x22);
  float* scale = b.Upload(std::vector<float>{1.0f});
  format::TensorFormat f = Format(Encoding::kNvfp4, Layout::kRowInterleaved, kValues, kTableRows);
  f.params.tensor_scale = true;
  const std::array<decode::DevicePart, 2> parts = {
      {{PartRole::kData, Pointer<const void>(table),
        static_cast<std::uint64_t>(kTableRows * kRowBytes)},
       {PartRole::kTensorScale, scale, 4}}};
  for (const std::int64_t tokens : {std::int64_t{1}, std::int64_t{16}, std::int64_t{512}}) {
    if (!b.RowsEnabled(tokens)) continue;
    const std::int64_t count = 16 * tokens;
    std::vector<std::int32_t*> id_sets;
    std::mt19937 rng(static_cast<std::uint32_t>(tokens));
    for (std::size_t i = 0; i < kRoutings; ++i) {
      std::vector<std::int32_t> ids(static_cast<std::size_t>(count));
      for (std::int32_t& id : ids) {
        id = static_cast<std::int32_t>(rng() % kTableRows);
      }
      id_sets.push_back(b.Upload(ids));
    }
    auto* out = Pointer<float>(b.Allocate(static_cast<std::uint64_t>(count * kValues * 4)));
    std::vector<kg::LoweredStep> tuned;
    for (std::int32_t* ids : id_sets) {
      ir::Builder bld;
      const auto wt = bld.Weight(f, ir::WeightRef{});
      const auto it =
          bld.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({static_cast<std::uint64_t>(count)})));
      bld.Output(bld.GetRows(wt, it));
      auto g = std::move(bld).Finish();
      if (!g) Die(g.error().detail);
      const std::array w_spec{
          co::StepWeight{.tensor = wt,
                         .ref = ir::WeightRef{},
                         .parts = {{"data", PartRole::kData}, {"scale", PartRole::kTensorScale}}}};
      tuned.push_back(b.Lower(*g, w_spec,
                              [&](const ir::WeightRef&, PartRole role) {
                                return role == PartRole::kData
                                           ? table
                                           : reinterpret_cast<std::uintptr_t>(scale);
                              },
                              {ids}));
    }
    const auto incumbent = b.Tuned(tuned);
    b.Report("rows", "nvfp4.row_interleaved 160 values, 16 ids a token", tokens,
             {"llmp.nvfp4.get_rows", "llmp.decode.rows.nvfp4.row_interleaved"},
             {incumbent, b.Ours([&](void* s, std::size_t r) {
                const decode::RowsGather g{.weight = {.format = f, .parts = parts},
                                           .ids = id_sets[r % id_sets.size()],
                                           .count = static_cast<std::uint64_t>(count),
                                           .out = out,
                                           .out_stride = kValues};
                return decode::RunRows(g, s);
              })},
             static_cast<const float*>(tuned.back().keep.front()->data), out,
             static_cast<std::size_t>(count * kValues), 0.0);
  }
}

// Gemma 2 2B's dense BF16 FFN projection (the frozen fixture profile).
void Dense(Bench& b) {
  constexpr std::int64_t k = 2304, n = 9216;
  std::vector<decode::DevicePart> weights;
  for (int i = 0; i < 4; ++i) {
    auto* data = b.Upload(std::vector<std::uint16_t>(k * n, 0x3f80));
    weights.push_back({PartRole::kData, data, k * n * 2});
  }
  for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{16}, std::int64_t{512}}) {
    if (!b.RowsEnabled(rows)) continue;
    const auto inputs = Normal(k * static_cast<std::uint64_t>(rows), 7);
    auto* x = b.Upload(inputs);
    if (rows == 1) {
      double f32_sum = 0, bf16_sum = 0;
      for (const float value : inputs) {
        f32_sum += value;
        auto bits = std::bit_cast<std::uint32_t>(value);
        bits += 0x7fffU + ((bits >> 16U) & 1U);
        bf16_sum += std::bit_cast<float>(bits & 0xffff0000U);
      }
      // The constant unit weights make the expected activation-rounding
      // difference independently visible before any candidate can qualify.
      std::println(R"({{"kind":"dense_input_sums","f32":{:.9g},"bf16":{:.9g}}})", f32_sum,
                   bf16_sum);
    }
    auto* out = Pointer<float>(b.Allocate(n * static_cast<std::uint64_t>(rows) * 4));
    std::vector<kg::LoweredStep> tuned;
    for (std::size_t i = 0; i < weights.size(); ++i) {
      ir::Builder bld;
      const auto xt = bld.Input(ir::Dense(
          Encoding::kF32,
          ir::ShapeOf({static_cast<std::uint64_t>(k), static_cast<std::uint64_t>(rows)})));
      const auto wt = bld.Weight(Format(Encoding::kBF16, Layout::kDense, k, n),
                                 ir::WeightRef{.layer = static_cast<std::uint32_t>(i)});
      bld.Output(bld.MatMul(wt, xt));
      auto g = std::move(bld).Finish();
      if (!g) Die(g.error().detail);
      const std::array w_spec{
          co::StepWeight{.tensor = wt,
                         .ref = ir::WeightRef{.layer = static_cast<std::uint32_t>(i)},
                         .parts = {{"data", PartRole::kData}}}};
      tuned.push_back(b.Lower(*g, w_spec,
                              [&](const ir::WeightRef&, PartRole) {
                                return reinterpret_cast<std::uintptr_t>(weights[i].address);
                              },
                              {x}));
    }
    const auto product = [&](std::size_t r) {
      return decode::Product{.weight = {.format = Format(Encoding::kBF16, Layout::kDense, k, n),
                                        .parts = std::span(weights).subspan(r % weights.size(), 1)},
                             .outputs = static_cast<std::uint64_t>(n),
                             .x = x,
                             .rows = static_cast<std::uint64_t>(rows),
                             .x_stride = static_cast<std::uint64_t>(k),
                             .y = out,
                             .y_stride = static_cast<std::uint64_t>(n)};
    };
    std::vector<std::string> names{"ggml.mul_mat", "llmp.decode.matrix.bf16.dense",
                                   "llmp.decode.matrix_fma.bf16.dense"};
    std::vector<Bench::Replay> arms{
        b.Tuned(tuned), b.Ours([&](void* stream, std::size_t r) {
          return decode::RunMatrix(product(r), decode::MatrixPath::kMma, stream);
        }),
        b.Ours([&](void* stream, std::size_t r) {
          return decode::RunMatrix(product(r), decode::MatrixPath::kFma, stream);
        })};
    if (rows <= 16) {
      names.push_back("llmp.decode.vector.bf16.dense");
      arms.push_back(b.Ours(
          [&](void* stream, std::size_t r) { return decode::RunVector(product(r), stream); }));
    }
    for (std::size_t i = 1; i < arms.size(); ++i) {
      b.Report("dense", "bf16.dense K2304 N9216", rows, {names[0], names[i]}, {arms[0], arms[i]},
               static_cast<const float*>(tuned.back().keep.front()->data), out,
               static_cast<std::size_t>(n * rows));
    }
  }
}
// Explicit operator screen. No tuning entries or model qualification follow.
// Eight packed copies rotate; the report does not assume they miss in L2.
void OneBit(Bench& b, bool rectangular) {
  const std::int64_t k = rectangular ? 768 : 4096;
  const std::int64_t n = rectangular ? 384 : 4096;
  for (const auto type : {GGML_TYPE_Q1_0, GGML_TYPE_IQ1_M}) {
    const auto encoding = type == GGML_TYPE_Q1_0 ? Encoding::kQ1_0 : Encoding::kIQ1_M;
    const auto f = Format(encoding, Layout::kGgmlBlocks, k, n);
    const auto decoder = decode::DecoderOf(f).value();
    const auto bytes = ggml_row_size(type, k) * static_cast<std::size_t>(n);
    std::vector<std::uint8_t> packed(bytes);
    std::mt19937 random(20261030);
    for (auto& byte : packed) byte = static_cast<std::uint8_t>(random());
    const std::size_t block = type == GGML_TYPE_Q1_0 ? 18 : 56;
    for (std::size_t offset = 0; offset < bytes; offset += block) {
      if (type == GGML_TYPE_Q1_0) {
        packed[offset] = 0x55;
        packed[offset + 1] = 0x35;
      } else {
        constexpr std::uint16_t d = 0x2555;
        for (std::size_t nibble = 0; nibble < 4; ++nibble) {
          auto& high = packed[offset + 49 + nibble * 2];
          high = static_cast<std::uint8_t>((high & 15U) | (((d >> (4 * nibble)) & 15U) << 4U));
        }
      }
    }
    std::vector<decode::DevicePart> weights;
    for (int copy = 0; copy < 8; ++copy)
      weights.push_back({PartRole::kData, b.Upload(packed), bytes});
    std::println(
        R"({{"kind":"packed_onebit","encoding":"{}","k":{},"n":{},"weight_bytes":{},"copies":8,"expanded_weight_bytes":0}})",
        format::Info(encoding).name, k, n, bytes);
    for (const std::int64_t rows : {1, 4, 16, 64, 256}) {
      if (!b.RowsEnabled(rows)) continue;
      const auto inputs = Normal(static_cast<std::size_t>(k * rows), 17);
      auto* x = b.Upload(inputs);
      auto* y = Pointer<float>(b.Allocate(static_cast<std::uint64_t>(n * rows * 4)));
      const auto product = [&](std::size_t r) {
        return decode::Product{
            .weight = {.format = f, .parts = std::span(weights).subspan(r % 8, 1)},
            .outputs = static_cast<std::uint64_t>(n),
            .x = x,
            .rows = static_cast<std::uint64_t>(rows),
            .x_stride = static_cast<std::uint64_t>(k),
            .y = y,
            .y_stride = static_cast<std::uint64_t>(n)};
      };
      std::vector<std::string> names;
      std::vector<Bench::Replay> arms;
      for (const auto t :
           {decode::Template::kVector, decode::Template::kMatrixFma, decode::Template::kMatrix}) {
        if ((t == decode::Template::kVector && rows > 16) ||
            (t == decode::Template::kMatrix && !decode::DecoderHasMma(decoder)))
          continue;
        auto replay = b.Ours([&](void* stream, std::size_t r) {
          return t == decode::Template::kVector
                     ? decode::RunVector(product(r), stream)
                     : decode::RunMatrix(product(r),
                                         t == decode::Template::kMatrix ? decode::MatrixPath::kMma
                                                                        : decode::MatrixPath::kFma,
                                         stream);
        });
        replay();
        Cuda(cudaDeviceSynchronize(), "onebit correctness");
        std::vector<float> got(static_cast<std::size_t>(n * rows));
        Cuda(cudaMemcpy(got.data(), y, got.size() * sizeof(float), cudaMemcpyDeviceToHost),
             "onebit output");
        // Pinned CPU decoder and F64 dot products for nonadjacent sampled
        // outputs, at the first and last input rows. Unit tests cover all outputs.
        std::vector<float> decoded(static_cast<std::size_t>(k));
        const auto* traits = ggml_get_type_traits(type);
        if (!traits || !traits->to_float) Die("missing pinned CPU decoder");
        for (const std::int64_t row : {std::int64_t{0}, rows - 1}) {
          for (const std::int64_t out : {std::int64_t{0}, n / 3, n - 1}) {
            traits->to_float(packed.data() + static_cast<std::size_t>(out) * ggml_row_size(type, k),
                             decoded.data(), k);
            double sum = 0, abs = 0, wabs = 0;
            for (std::int64_t i = 0; i < k; ++i) {
              const double w = decoded[static_cast<std::size_t>(i)];
              const double p = w * inputs[static_cast<std::size_t>(row * k + i)];
              sum += p;
              abs += std::abs(p);
              wabs += std::abs(w);
            }
            const double ku = static_cast<double>(k + 4) * 0x1p-24;
            const double tolerance =
                ku / (1 - ku) + (t == decode::Template::kMatrix ? 0x1p-11 : 0.0);
            const double bound = tolerance * abs + 0x1p-24 * wabs;
            const double value = got[static_cast<std::size_t>(row * n + out)];
            if (!std::isfinite(value) || std::abs(value - sum) > bound)
              Die("onebit CPU oracle bound failed");
          }
        }
        names.push_back(decode::ImplementationName({.tmpl = t, .gate = decoder, .up = decoder}));
        arms.push_back(std::move(replay));
      }
      b.Report("onebit", std::format("{} K{} N{}", decode::DecoderName(decoder), k, n), rows, names,
               arms);
    }
  }
}

void Q1Pq2(Bench& b) {
  struct Shape {
    const char* name;
    std::int64_t k, n;
    bool glu;
  };
  constexpr std::array<Shape, 4> kDecodeShapes = {{
      {"qkv", 5120, 10240, false},
      {"attn_out", 6144, 5120, false},
      {"mlp_glu", 5120, 17408, true},
      {"down", 17408, 5120, false},
  }};
  constexpr std::array<Shape, 3> kPrefillShapes = {{
      {"qkv", 5120, 10240, false},
      {"mlp", 5120, 17408, false},
      {"down", 17408, 5120, false},
  }};
  cublasHandle_t blas = nullptr;
  if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) Die("cublasCreate");
  const std::uint64_t ws = std::uint64_t{32} << 20U;
  void* workspace = Pointer<void>(b.Allocate(ws));
  if (cublasSetStream(blas, b.native()) != CUBLAS_STATUS_SUCCESS ||
      cublasSetWorkspace(blas, workspace, ws) != CUBLAS_STATUS_SUCCESS)
    Die("cublas stream and workspace");

  std::mt19937 rng(20261123);
  for (const Encoding enc : {Encoding::kQ1_0, Encoding::kPq2_0}) {
    const std::size_t blk_bytes = enc == Encoding::kQ1_0 ? 18U : 34U;
    const auto make_weight_bytes = [&](std::int64_t k, std::int64_t n) {
      const std::size_t row_bytes = static_cast<std::size_t>(k / 128) * blk_bytes;
      std::vector<std::uint8_t> raw(row_bytes * static_cast<std::size_t>(n));
      for (auto& byte : raw) byte = static_cast<std::uint8_t>(rng());
      for (std::size_t off = 0; off < raw.size(); off += blk_bytes) {
        raw[off] = 0x55;
        raw[off + 1] = 0x35;
      }
      return raw;
    };

    for (const Shape& sh : kDecodeShapes) {
      const auto f = Format(enc, Layout::kGgmlBlocks, sh.k, sh.n);
      const auto raw = make_weight_bytes(sh.k, sh.n);
      constexpr std::size_t kCopies = 4;
      std::vector<decode::DevicePart> wparts;
      std::vector<decode::DevicePart> uparts;
      for (std::size_t c = 0; c < kCopies; ++c) {
        wparts.push_back({PartRole::kData, b.Upload(raw), raw.size()});
        if (sh.glu) uparts.push_back({PartRole::kData, b.Upload(raw), raw.size()});
      }
      for (const std::int64_t rows :
           {std::int64_t{1}, std::int64_t{2}, std::int64_t{4}, std::int64_t{8}}) {
        if (!b.RowsEnabled(rows)) continue;
        float* x = b.Upload(Normal(static_cast<std::size_t>(sh.k * rows), 7));
        auto* y = Pointer<float>(b.Allocate(static_cast<std::uint64_t>(sh.n * rows * 4)));
        const std::uint64_t sc_bytes = decode::VectorQ8Scratch(static_cast<std::uint64_t>(sh.k),
                                                               static_cast<std::uint64_t>(rows));
        void* sc = Pointer<void>(b.Allocate(sc_bytes));
        const std::string label =
            std::format("{} {} K{} N{}", format::Info(enc).name, sh.name, sh.k, sh.n);
        if (sh.glu) {
          auto arm = b.Ours([&](void* stream, std::size_t r) {
            return decode::RunVectorGluQ8(
                {.gate = {.format = f, .parts = std::span(wparts).subspan(r % kCopies, 1)},
                 .up = {.format = f, .parts = std::span(uparts).subspan(r % kCopies, 1)},
                 .outputs = static_cast<std::uint64_t>(sh.n),
                 .glu = {.kind = ir::GluKind::kSwiGlu},
                 .x = x,
                 .rows = static_cast<std::uint64_t>(rows),
                 .x_stride = static_cast<std::uint64_t>(sh.k),
                 .y = y,
                 .y_stride = static_cast<std::uint64_t>(sh.n),
                 .scratch = sc,
                 .scratch_bytes = sc_bytes},
                stream);
          });
          b.Report("q1_pq2_decode", label, rows, {"vector_glu_q8"}, {arm});
        } else {
          auto arm = b.Ours([&](void* stream, std::size_t r) {
            return decode::RunVectorQ8(
                {.weight = {.format = f, .parts = std::span(wparts).subspan(r % kCopies, 1)},
                 .outputs = static_cast<std::uint64_t>(sh.n),
                 .x = x,
                 .rows = static_cast<std::uint64_t>(rows),
                 .x_stride = static_cast<std::uint64_t>(sh.k),
                 .y = y,
                 .y_stride = static_cast<std::uint64_t>(sh.n),
                 .scratch = sc,
                 .scratch_bytes = sc_bytes},
                stream);
          });
          b.Report("q1_pq2_decode", label, rows, {"vector_q8"}, {arm});
        }
      }
    }

    for (const Shape& sh : kPrefillShapes) {
      const auto f = Format(enc, Layout::kGgmlBlocks, sh.k, sh.n);
      const auto raw = make_weight_bytes(sh.k, sh.n);
      constexpr std::size_t kCopies = 2;
      std::vector<decode::DevicePart> wparts;
      for (std::size_t c = 0; c < kCopies; ++c) {
        wparts.push_back({PartRole::kData, b.Upload(raw), raw.size()});
      }
      const auto dec_id = decode::DecoderOf(f).value();
      for (const std::int64_t rows : {std::int64_t{1024}, std::int64_t{2048}}) {
        if (!b.RowsEnabled(rows)) continue;
        float* x = b.Upload(Normal(static_cast<std::size_t>(sh.k * rows), 11));
        auto* y = Pointer<float>(b.Allocate(static_cast<std::uint64_t>(sh.n * rows * 4)));
        const std::uint64_t sc_bytes = decode::DequantGemmScratch(
            static_cast<std::uint64_t>(sh.k), static_cast<std::uint64_t>(sh.n),
            static_cast<std::uint64_t>(rows), false);
        void* sc = Pointer<void>(b.Allocate(sc_bytes));
        const std::uint64_t slice = decode::DequantGemmSlice(static_cast<std::uint64_t>(sh.k),
                                                             static_cast<std::uint64_t>(sh.n));
        void* deq_out = Pointer<void>(b.Allocate(slice * static_cast<std::uint64_t>(sh.k) * 2U));
        const std::string label =
            std::format("{} {} K{} N{}", format::Info(enc).name, sh.name, sh.k, sh.n);
        auto gemm_arm = b.Ours([&](void* stream, std::size_t r) {
          return decode::RunDequantGemm(
              {.weight = {.format = f, .parts = std::span(wparts).subspan(r % kCopies, 1)},
               .outputs = static_cast<std::uint64_t>(sh.n),
               .x = x,
               .rows = static_cast<std::uint64_t>(rows),
               .x_stride = static_cast<std::uint64_t>(sh.k),
               .y = y,
               .y_stride = static_cast<std::uint64_t>(sh.n),
               .scratch = sc,
               .scratch_bytes = sc_bytes},
              blas, stream);
        });
        auto deq_arm = b.Ours([&](void* stream, std::size_t r) {
          const auto op =
              decode::OperandOf({.format = f, .parts = std::span(wparts).subspan(r % kCopies, 1)})
                  .value();
          for (std::uint64_t j = 0; j < static_cast<std::uint64_t>(sh.n); j += slice) {
            const std::uint64_t n = std::min(slice, static_cast<std::uint64_t>(sh.n) - j);
            if (auto ok = decode::LaunchDequantRowsIq1({.decoder = dec_id,
                                                        .w = op,
                                                        .first = static_cast<std::uint32_t>(j),
                                                        .rows = static_cast<std::uint32_t>(n),
                                                        .out = deq_out,
                                                        .f16 = false},
                                                       stream);
                !ok)
              return ok;
          }
          return Status{};
        });
        b.Report("q1_pq2_prefill", label, rows, {"dequant_gemm", "dequant_only"},
                 {gemm_arm, deq_arm});
      }
    }
  }
}

// Q35-C9: an expert worklist at decode, 1 to 16 tokens of 8 of 256
// experts (Qwen3.6-35B-A3B's routing), MLX affine 4-bit (group 64, BF16
// scales and biases): gate or up K 2048 N 512 and down K 512 N 2048, and a
// 128-expert MoE's K 2048 N 1536 and K 768 N 2048. The tiles against the
// `.rows` vector form (GroupedVectorKernel, forced at 1 to 4 tokens). Every
// expert's own weight, so the routed experts stream cold; 8 routings rotate.
void GroupedVector(Bench& b) {
  struct Shape {
    std::int64_t k, n;
    std::int32_t experts, used;
  };
  std::mt19937 rng(29);
  for (const Shape sh : {Shape{2048, 512, 256, 8}, Shape{512, 2048, 256, 8},
                         Shape{2048, 1536, 128, 8}, Shape{768, 2048, 128, 8}}) {
    format::TensorFormat f = Format(Encoding::kAffine, Layout::kSplit, sh.k, sh.n);
    f.params = format::EncodingParams{.bits = 4, .group = 64, .scale = format::AffineScale::kBF16};
    std::vector<decode::Operand> operands;
    for (std::int32_t e = 0; e < sh.experts; ++e) {
      std::vector<decode::DevicePart> parts;
      for (const auto& part : format::PartsOf(f).value().parts()) {
        std::vector<std::uint8_t> bytes(part.bytes);
        if (part.role == PartRole::kBlockScales || part.role == PartRole::kBiases) {
          for (std::size_t j = 0; j + 1 < bytes.size(); j += 2) {
            const auto h = static_cast<std::uint16_t>(0x3A00U + (rng() % 0x0100U));
            std::memcpy(bytes.data() + j, &h, 2);
          }
        } else {
          for (auto& v : bytes) v = static_cast<std::uint8_t>(rng());
        }
        parts.push_back({.role = part.role, .address = b.Upload(bytes), .bytes = part.bytes});
      }
      operands.push_back(Ok(decode::OperandOf({.format = f, .parts = parts}), "expert operand"));
    }
    const decode::Operand* table = b.Upload(operands);
    for (const std::int64_t tokens : {1, 2, 3, 4, 8, 16}) {
      if (!b.RowsEnabled(tokens)) continue;
      std::vector<Routing> routings;
      for (std::uint32_t i = 0; i < 8; ++i) {
        std::mt19937 r(static_cast<std::uint32_t>(tokens * 100) + i);
        std::vector<std::int32_t> ids;
        for (std::int64_t t = 0; t < tokens; ++t) {
          std::vector<std::int32_t> all(static_cast<std::size_t>(sh.experts));
          for (std::int32_t j = 0; j < sh.experts; ++j) all[static_cast<std::size_t>(j)] = j;
          std::shuffle(all.begin(), all.end(), r);
          ids.insert(ids.end(), all.begin(), all.begin() + sh.used);
        }
        std::vector<std::int32_t> offsets, pair_rows, pair_out;
        for (std::int32_t e = 0; e < sh.experts; ++e) {
          offsets.push_back(static_cast<std::int32_t>(pair_rows.size()));
          for (std::size_t q = 0; q < ids.size(); ++q) {
            if (ids[q] == e) {
              pair_rows.push_back(static_cast<std::int32_t>(q / static_cast<std::size_t>(sh.used)));
              pair_out.push_back(static_cast<std::int32_t>(q));
            }
          }
        }
        offsets.push_back(static_cast<std::int32_t>(pair_rows.size()));
        routings.push_back({.ids = b.Upload(ids),
                            .offsets = b.Upload(offsets),
                            .pair_rows = b.Upload(pair_rows),
                            .pair_out = b.Upload(pair_out),
                            .pairs = pair_rows.size()});
      }
      float* x = b.Upload(Normal(static_cast<std::size_t>(sh.k * tokens), 3));
      const auto y_rows = static_cast<std::uint64_t>(sh.used * tokens);
      auto* y0 = Pointer<float>(b.Allocate(y_rows * static_cast<std::uint64_t>(sh.n) * 4));
      auto* y1 = Pointer<float>(b.Allocate(y_rows * static_cast<std::uint64_t>(sh.n) * 4));
      const auto arm = [&](bool by_rows) {
        float* y = by_rows ? y1 : y0;
        return b.Ours([&, by_rows, y](void* s, std::size_t r) {
          const Routing& route = routings[r % routings.size()];
          return decode::RunGrouped({.format = f,
                                     .experts = table,
                                     .experts_count = static_cast<std::uint64_t>(sh.experts),
                                     .first = 0,
                                     .outputs = static_cast<std::uint64_t>(sh.n),
                                     .offsets = route.offsets,
                                     .pair_rows = route.pair_rows,
                                     .pair_out = route.pair_out,
                                     .pairs = route.pairs,
                                     .x = x,
                                     .x_rows = static_cast<std::uint64_t>(tokens),
                                     .x_stride = static_cast<std::uint64_t>(sh.k),
                                     .y = y,
                                     .y_rows = y_rows,
                                     .y_stride = static_cast<std::uint64_t>(sh.n),
                                     .rows_hint = static_cast<std::uint64_t>(tokens),
                                     .force_vector = by_rows},
                                    s);
        });
      };
      // BF16-rounded inputs in the tiles against F32 in the vector form.
      b.Report(
          "grouped_vector",
          std::format("affine4 g64 K{} N{}, {} of {} experts", sh.k, sh.n, sh.used, sh.experts),
          tokens, {"llmp.decode.grouped.affine.split", "llmp.decode.grouped.affine.split.rows"},
          {arm(false), arm(true)}, y0, y1,
          static_cast<std::size_t>(y_rows * static_cast<std::uint64_t>(sh.n)), 0.02);
    }
  }
}

// Q35PF: the grouped tiles at prefill (an 8K prompt's chunks), the 35B's
// MLX affine 4-bit experts (group 64, BF16 scales and biases; gate or up K
// 2048 N 512, down K 512 N 2048, 8 of 256) and a 128-expert MoE's: TileKernel
// (form 1) against GroupedPipeKernel (form 2), which must match it bit for bit.
//
// Q35FUSE (glu): the fused grouped GLU (RunGroupedGlu, one pipe over gate and
// up with the SwiGLU in its epilogue) against the gate and up pipes alone
// (form 2; the separate GLU's own pass not counted), at the gate/up shapes.
void GroupedPrefill(Bench& b, bool glu = false, bool nvfp4 = false,
                    Layout layout = Layout::kSplit) {
  struct Shape {
    std::int64_t k, n;
    std::int32_t experts, used;
  };
  std::mt19937 rng(31);
  const std::vector<Shape> shapes =
      glu ? std::vector<Shape>{{2048, 512, 256, 8}, {2048, 768, 128, 8}, {4096, 1536, 128, 8}}
          : std::vector<Shape>{{2048, 512, 256, 8},
                               {512, 2048, 256, 8},
                               {2048, 1536, 128, 8},
                               {768, 2048, 128, 8}};
  for (const Shape sh : shapes) {
    format::TensorFormat f = Format(Encoding::kAffine, Layout::kSplit, sh.k, sh.n);
    f.params = format::EncodingParams{.bits = 4, .group = 64, .scale = format::AffineScale::kBF16};
    if (nvfp4) f = Format(Encoding::kNvfp4, layout, sh.k, sh.n);
    std::vector<decode::Operand> operands;
    for (std::int32_t e = 0; e < sh.experts; ++e) {
      std::vector<decode::DevicePart> parts;
      for (const auto& part : format::PartsOf(f).value().parts()) {
        std::vector<std::uint8_t> bytes(part.bytes);
        if (nvfp4 && part.role == PartRole::kTensorScale) {
          const float scale = 1.0F / 64.0F;
          std::memcpy(bytes.data(), &scale, sizeof(scale));
        } else if (nvfp4 && part.role == PartRole::kBlockScales) {
          for (auto& v : bytes) v = static_cast<std::uint8_t>(32U + rng() % 24U);
        } else if (part.role == PartRole::kBlockScales || part.role == PartRole::kBiases) {
          for (std::size_t j = 0; j + 1 < bytes.size(); j += 2) {
            const auto h = static_cast<std::uint16_t>(0x3A00U + (rng() % 0x0100U));
            std::memcpy(bytes.data() + j, &h, 2);
          }
        } else {
          for (auto& v : bytes) v = static_cast<std::uint8_t>(rng());
        }
        parts.push_back({.role = part.role, .address = b.Upload(bytes), .bytes = part.bytes});
      }
      operands.push_back(Ok(decode::OperandOf({.format = f, .parts = parts}), "expert operand"));
    }
    const decode::Operand* table = b.Upload(operands);
    for (const std::int64_t tokens : {64, 256, 1024, 2048, 4096})
      for (const bool skew : {false, true}) {
        if (!b.RowsEnabled(tokens)) continue;
        std::mt19937 r(static_cast<std::uint32_t>(tokens * 7));
        std::vector<std::vector<std::int32_t>> by_expert(static_cast<std::size_t>(sh.experts));
        // Uniform routing, or skewed: expert j drawn with weight 1 / (j + 4)
        // (a few hot experts with several times the mean pairs).
        std::vector<double> weight(static_cast<std::size_t>(sh.experts));
        for (std::int32_t j = 0; j < sh.experts; ++j)
          weight[static_cast<std::size_t>(j)] = skew ? 1.0 / (j + 4) : 1.0;
        for (std::int64_t t = 0; t < tokens; ++t) {
          std::vector<double> left = weight;
          for (std::int32_t u = 0; u < sh.used; ++u) {
            std::discrete_distribution<std::int32_t> pick(left.begin(), left.end());
            const std::int32_t j = pick(r);
            left[static_cast<std::size_t>(j)] = 0.0;
            by_expert[static_cast<std::size_t>(j)].push_back(
                static_cast<std::int32_t>((t * sh.used) + u));
          }
        }
        std::vector<std::int32_t> offsets, pair_rows, pair_out;
        for (std::int32_t e = 0; e < sh.experts; ++e) {
          offsets.push_back(static_cast<std::int32_t>(pair_rows.size()));
          for (const std::int32_t q : by_expert[static_cast<std::size_t>(e)]) {
            pair_rows.push_back(q / sh.used);
            pair_out.push_back(q);
          }
        }
        offsets.push_back(static_cast<std::int32_t>(pair_rows.size()));
        const auto* d_offsets = b.Upload(offsets);
        const auto* d_rows = b.Upload(pair_rows);
        const auto* d_out = b.Upload(pair_out);
        float* x = b.Upload(Normal(static_cast<std::size_t>(sh.k * tokens), 3));
        const auto y_rows = static_cast<std::uint64_t>(sh.used * tokens);
        auto* y0 = Pointer<float>(b.Allocate(y_rows * static_cast<std::uint64_t>(sh.n) * 4));
        auto* y1 = Pointer<float>(b.Allocate(y_rows * static_cast<std::uint64_t>(sh.n) * 4));
        const auto arm = [&](std::uint8_t form) {
          float* y = form == 2 ? y1 : y0;
          return b.Ours([&, form, y](void* s, std::size_t) {
            return decode::RunGrouped({.format = f,
                                       .experts = table,
                                       .experts_count = static_cast<std::uint64_t>(sh.experts),
                                       .first = 0,
                                       .outputs = static_cast<std::uint64_t>(sh.n),
                                       .offsets = d_offsets,
                                       .pair_rows = d_rows,
                                       .pair_out = d_out,
                                       .pairs = pair_rows.size(),
                                       .x = x,
                                       .x_rows = static_cast<std::uint64_t>(tokens),
                                       .x_stride = static_cast<std::uint64_t>(sh.k),
                                       .y = y,
                                       .y_rows = y_rows,
                                       .y_stride = static_cast<std::uint64_t>(sh.n),
                                       .rows_hint = static_cast<std::uint64_t>(tokens),
                                       .tile_form = form},
                                      s);
          });
        };
        if (glu) {
          auto* yu = Pointer<float>(b.Allocate(y_rows * static_cast<std::uint64_t>(sh.n) * 4));
          const decode::GroupedProduct base{.format = f,
                                            .experts = table,
                                            .experts_count = static_cast<std::uint64_t>(sh.experts),
                                            .first = 0,
                                            .outputs = static_cast<std::uint64_t>(sh.n),
                                            .offsets = d_offsets,
                                            .pair_rows = d_rows,
                                            .pair_out = d_out,
                                            .pairs = pair_rows.size(),
                                            .x = x,
                                            .x_rows = static_cast<std::uint64_t>(tokens),
                                            .x_stride = static_cast<std::uint64_t>(sh.k),
                                            .y = y0,
                                            .y_rows = y_rows,
                                            .y_stride = static_cast<std::uint64_t>(sh.n),
                                            .rows_hint = static_cast<std::uint64_t>(tokens),
                                            .tile_form = 2};
          // The up weight: each slot the next expert's (other bytes, one table).
          std::vector<decode::Operand> up_ops(operands.size());
          for (std::size_t e = 0; e < operands.size(); ++e)
            up_ops[e] = operands[(e + 1) % operands.size()];
          const decode::Operand* up_table = b.Upload(up_ops);
          const auto separate = b.Ours([&, base, up_table, yu](void* s, std::size_t) -> Status {
            if (auto r = decode::RunGrouped(base, s); !r) return r;
            auto u = base;
            u.experts = up_table;
            u.y = yu;
            return decode::RunGrouped(u, s);
          });
          for (const bool clamp : {false, true}) {
            if (clamp && !nvfp4) continue;
            const auto fused = b.Ours([&, base, up_table, clamp](void* s, std::size_t) {
              auto g = base;
              g.y = y1;
              g.up_experts = up_table;
              g.up_format = f;
              if (clamp) {
                g.glu = static_cast<std::uint8_t>(ir::GluKind::kSwiGluClamp);
                g.limit = 7.0F;
              }
              return decode::RunGroupedGlu(g, s);
            });
            if (nvfp4) {
              const auto elements = y_rows * static_cast<std::uint64_t>(sh.n);
              auto* reference = Pointer<float>(b.Allocate(elements * sizeof(float)));
              // Match the routed product's [hidden, used, tokens] layout.
              // Flattening selects a different 2D-only SiLU implementation.
              const auto input = [&](float* data) {
                return b.Leaf(ggml_new_tensor_3d(b.c(), GGML_TYPE_F32, sh.n, sh.used, tokens),
                              data);
              };
              auto* node = clamp ? ggml_swiglu_clamp(b.c(), input(y0), input(yu), 7.0F)
                                 : ggml_swiglu_split(b.c(), input(y0), input(yu));
              b.Leaf(node, reference);
              const auto swiglu = b.Nodes({{node, clamp ? "ggml.swiglu_clamp" : "ggml.swiglu"}});
              const Bench::Replay unfused = [separate, swiglu] {
                separate();
                swiglu();
              };
              b.Report(clamp ? "nvfp4_grouped_glu_clamp" : "nvfp4_grouped_glu",
                       std::format("NVFP4 {} K{} N{}, {} of {} experts{}",
                                   layout == Layout::kSplit ? "split" : "atoms", sh.k, sh.n,
                                   sh.used, sh.experts, skew ? ", skewed" : ""),
                       tokens, {"gate+up+swiglu", "fused glu", "gate+up pipes"},
                       {unfused, fused, separate}, reference, y1, elements, 0.0);
              continue;
            }
            b.Report("grouped_glu",
                     std::format("affine4 g64 K{} N{}, {} of {} experts{}", sh.k, sh.n, sh.used,
                                 sh.experts, skew ? ", skewed" : ""),
                     tokens, {"gate+up pipes", "fused glu"}, {separate, fused});
          }
          continue;
        }
        b.Report("grouped_prefill",
                 std::format("affine4 g64 K{} N{}, {} of {} experts{}", sh.k, sh.n, sh.used,
                             sh.experts, skew ? ", skewed" : ""),
                 tokens, {"tiles", "pipe"}, {arm(1), arm(2)}, y0, y1,
                 static_cast<std::size_t>(y_rows * static_cast<std::uint64_t>(sh.n)), 0.0);
      }
  }
}

// Q35-C9: the vector products over GGML's block_nvfp4 (a GGUF NVFP4
// checkpoint's dense linears) at rows 1 to 4, Qwen3.5-4B's shapes and
// Qwen3.8 27B's MLP: VectorKernel against VectorOutsKernel's forms
// (VectorOutsOf). Eight weight copies rotate so the weights stream cold;
// random codes, UE4M3 scales of 1.
void Nvfp4Ggml(Bench& b) {
  struct Shape {
    std::int64_t k, n;
  };
  for (const Shape shape :
       {Shape{2560, 9216}, Shape{9216, 2560}, Shape{2560, 8192}, Shape{4096, 2560},
        Shape{2560, 4096}, Shape{2560, 1024}, Shape{5120, 17408}, Shape{17408, 5120}}) {
    const std::int64_t k = shape.k, n = shape.n;
    const auto bytes = static_cast<std::uint64_t>(n * (k / 64) * 36);
    std::mt19937 rng(static_cast<std::uint32_t>(k + n));
    std::vector<std::uint8_t> host(bytes);
    for (std::uint64_t i = 0; i < bytes; ++i)
      host[i] = (i % 36) < 4 ? std::uint8_t{0x38} : static_cast<std::uint8_t>(rng());
    std::vector<std::array<decode::DevicePart, 1>> w(8);
    for (auto& m : w) m = {{{PartRole::kData, static_cast<const void*>(b.Upload(host)), bytes}}};
    for (const std::int64_t rows : {1, 2, 3, 4}) {
      if (!b.RowsEnabled(rows)) continue;
      float* x = b.Upload(Normal(static_cast<std::size_t>(k * rows), 3));
      auto* y = Pointer<float>(b.Allocate(static_cast<std::uint64_t>(n * rows * 4)));
      const auto f = Format(Encoding::kNvfp4, Layout::kGgmlNvfp4Blocks, k, n);
      b.Report("nvfp4_ggml", std::format("nvfp4.ggml K{} N{}", k, n), rows,
               {"llmp.decode.vector.nvfp4.ggml_nvfp4_blocks"},
               {b.Ours([&, x, y, f](void* s, std::size_t r) {
                 return decode::RunVector(
                     decode::Product{.weight = {.format = f, .parts = std::span(w[r % w.size()])},
                                     .first = 0,
                                     .outputs = static_cast<std::uint64_t>(n),
                                     .x = x,
                                     .rows = static_cast<std::uint64_t>(rows),
                                     .x_stride = static_cast<std::uint64_t>(k),
                                     .y = y,
                                     .y_stride = static_cast<std::uint64_t>(n)},
                     s);
               })});
    }
  }
}

// Q35PF: GGML's block_nvfp4 at prefill rows (Qwen3.5-4B NVFP4 GGUF's dense
// linears, 64 to 4,096 rows): the matrix tiles against the dequant GEMM (the
// weight's slices decoded to BF16, then cuBLAS; F11-2a's path). Two weight
// copies alternate; random codes, UE4M3 scales of 1.
void Nvfp4GgmlPrefill(Bench& b) {
  struct Shape {
    std::int64_t k, n;
  };
  cublasHandle_t blas = nullptr;
  if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) Die("cublasCreate");
  const std::uint64_t ws = std::uint64_t{32} << 20U;
  void* workspace = Pointer<void>(b.Allocate(ws));
  if (cublasSetStream(blas, b.native()) != CUBLAS_STATUS_SUCCESS ||
      cublasSetWorkspace(blas, workspace, ws) != CUBLAS_STATUS_SUCCESS)
    Die("cublas stream and workspace");
  std::mt19937 rng(37);
  for (const Shape shape : {Shape{2560, 9216}, Shape{9216, 2560}, Shape{2560, 8192},
                            Shape{4096, 2560}, Shape{2560, 4096}, Shape{2560, 1024}}) {
    const std::int64_t k = shape.k, n = shape.n;
    const auto f = Format(Encoding::kNvfp4, Layout::kGgmlNvfp4Blocks, k, n);
    const auto bytes = static_cast<std::uint64_t>(n * (k / 64) * 36);
    std::vector<std::uint8_t> host(bytes);
    for (std::uint64_t i = 0; i < bytes; ++i)
      host[i] = (i % 36) < 4 ? std::uint8_t{0x38} : static_cast<std::uint8_t>(rng());
    std::vector<std::array<decode::DevicePart, 1>> w(2);
    for (auto& m : w) m = {{{PartRole::kData, static_cast<const void*>(b.Upload(host)), bytes}}};
    for (const std::int64_t rows : {256, 512, 1024, 2048, 4096}) {
      if (!b.RowsEnabled(rows)) continue;
      const auto r64 = static_cast<std::uint64_t>(rows);
      float* x = b.Upload(Normal(static_cast<std::size_t>(k * rows), 3));
      auto* y0 = Pointer<float>(b.Allocate(static_cast<std::uint64_t>(n * rows * 4)));
      auto* y1 = Pointer<float>(b.Allocate(static_cast<std::uint64_t>(n * rows * 4)));
      const std::uint64_t scratch_bytes = decode::DequantGemmScratch(
          static_cast<std::uint64_t>(k), static_cast<std::uint64_t>(n), r64);
      void* scratch = Pointer<void>(b.Allocate(scratch_bytes));
      const auto arm = [&](bool gemm) {
        float* y = gemm ? y1 : y0;
        return b.Ours([&, gemm, x, y, f](void* s, std::size_t r) -> Status {
          const decode::Product p{.weight = {.format = f, .parts = std::span(w[r % w.size()])},
                                  .first = 0,
                                  .outputs = static_cast<std::uint64_t>(n),
                                  .x = x,
                                  .rows = r64,
                                  .x_stride = static_cast<std::uint64_t>(k),
                                  .y = y,
                                  .y_stride = static_cast<std::uint64_t>(n),
                                  .scratch = scratch,
                                  .scratch_bytes = scratch_bytes};
          return gemm ? decode::RunDequantGemm(p, blas, s)
                      : decode::RunMatrix(p, decode::MatrixPath::kMma, s);
        });
      };
      b.Report("nvfp4_ggml_prefill", std::format("nvfp4.ggml K{} N{}", k, n), rows,
               {"llmp.decode.matrix.nvfp4.ggml_nvfp4_blocks",
                "llmp.decode.dequant_gemm.nvfp4.ggml_nvfp4_blocks"},
               {arm(false), arm(true)}, y0, y1, static_cast<std::size_t>(n * rows), 1e-5);
    }
  }
}

// F7c: the dense NVFP4 products of a checkpoint that declared W4A4 (Llama
// 4 Scout NVFP4's linears: K 5120 to N 5120, 1024 and 8192, K 8192 to N
// 5120; Llama 3.3 70B NVFP4's: K 8192 to N 8192, 1024 and 28672, K 28672
// to N 8192) at every row band: the decode family's vector kernels (to 16
// rows), the fused vector GLU against two tiles, the tiles over NVFP4's
// split layout (every dense NVFP4 matrix's, declared or not), and
// llmp.nvfp4.gemm.cutlass (the rows' FP4 quantization, the weight's scales
// into transient atoms and CUTLASS's block-scaled GEMM). The row bands'
// policy (Nvfp4VectorRows, Nvfp4GemmMinRows) comes from these cells. Two
// copies of each weight, alternated; random codes, E4M3 scales of 1, a
// tensor scale of 1/64.
// atoms_only (F7f, --atoms): only the vector kernels over the split scales
// against the same products over scale atoms (rows 1 to 16), whose outputs
// must match bit for bit (the same scales: E4M3 1 everywhere).
void Nvfp4Dense(Bench& b, bool w4a4, bool atoms_only, bool atoms_band = false) {
  struct Shape {
    std::int64_t k, n;
  };
  const std::vector<Shape> default_shapes = {
      {5120, 5120},
      {5120, 1024},
      {5120, 8192},
      {8192, 5120},
      {8192, 8192},
      {8192, 1024},
      {8192, 28672},
      {28672, 8192},
      // Qwen3.8 27B's (Q35-C4): gate/up, down, GDN qkv and output, attention q.
      {5120, 17408},
      {17408, 5120},
      {5120, 10240},
      {6144, 5120},
      {5120, 12288}};
  const std::vector<Shape> band_shapes = {
      // Nemotron 3 Nano 30B-A3B NVFP4 dense scale_atoms shapes (Pre-M4 A4).
      {2688, 3712},
      {3712, 2688},
      {2688, 10304},
      {4096, 2688},
      // Llama 4 / 3.3 70B & Qwen3.8 27B reference shapes.
      {5120, 5120},
      {5120, 8192},
      {8192, 5120},
      {8192, 8192},
      {5120, 10240},
      {6144, 5120},
      {5120, 12288},
      {5120, 17408},
      {17408, 5120}};
  for (const Shape shape : (atoms_band ? band_shapes : default_shapes)) {
    const std::int64_t k = shape.k, n = shape.n;
    const auto codes_bytes = static_cast<std::uint64_t>(k / 2 * n);
    const auto split_scales = static_cast<std::uint64_t>(k / 16 * n);
    const auto atom_scales =
        static_cast<std::uint64_t>(((n + 127) / 128) * 128) * static_cast<std::uint64_t>(k / 16);
    struct Copy {
      std::uint64_t codes, split, scale;
      std::array<decode::DevicePart, 3> split_parts;
      std::array<decode::DevicePart, 3> atom_parts;
    };
    // F7f: the atoms screen rotates 8 weight copies (LLMP_DIAGNOSTIC_ATOM_COPIES,
    // 2 to 16), so no scale buffer survives in the L2 between launches: the
    // scales stream cold, as a model step reads them (round 6: two copies
    // left them warm and hid the atom forms' line width).
    std::size_t copies = atoms_only ? 8 : 2;
    if (const char* v = atoms_only ? std::getenv("LLMP_DIAGNOSTIC_ATOM_COPIES") : nullptr) {
      const long want = std::strtol(v, nullptr, 10);
      if (want >= 2 && want <= 16) copies = static_cast<std::size_t>(want);
    }
    std::vector<Copy> w(copies);
    std::mt19937 rng(static_cast<std::uint32_t>(k + n));
    std::vector<std::uint8_t> random_codes(codes_bytes);
    for (auto& c : random_codes) c = static_cast<std::uint8_t>(rng());
    for (Copy& m : w) {
      m.codes = reinterpret_cast<std::uintptr_t>(b.Upload(random_codes));
      m.split = b.Allocate(atom_scales, 0x38);
      m.scale = reinterpret_cast<std::uintptr_t>(b.Upload(std::vector<float>{1.0f / 64.0f}));
      m.split_parts = {{{PartRole::kCodes, Pointer<const void>(m.codes), codes_bytes},
                        {PartRole::kBlockScales, Pointer<const void>(m.split), split_scales},
                        {PartRole::kTensorScale, Pointer<const void>(m.scale), 4}}};
      m.atom_parts = {{{PartRole::kCodes, Pointer<const void>(m.codes), codes_bytes},
                       {PartRole::kBlockScales, Pointer<const void>(m.split), atom_scales},
                       {PartRole::kTensorScale, Pointer<const void>(m.scale), 4}}};
    }
    for (const std::int64_t rows :
         {1,  2,  3,  4,  5,  6,  7,  8,   9,   10,  11,  12,  13,  14,  15,
          16, 17, 24, 32, 48, 64, 96, 128, 192, 256, 384, 511, 512, 2048}) {
      if (!b.RowsEnabled(rows)) continue;
      if (atoms_band && (rows < 4 || rows > 17 ||
                         (rows != 4 && rows != 5 && rows != 6 && rows != 7 && rows != 8 &&
                          rows != 10 && rows != 12 && rows != 14 && rows != 16 && rows != 17))) {
        continue;
      }
      float* x = b.Upload(Normal(static_cast<std::size_t>(k * rows), 3));
      const auto out = [&] {
        return Pointer<float>(b.Allocate(static_cast<std::uint64_t>(n * rows * 4)));
      };
      float* y_split = out();
      float* y = out();
      const auto product = [&](const Copy& m, float* to, Layout layout = Layout::kSplit) {
        auto f = Format(Encoding::kNvfp4, layout, k, n);
        f.params.tensor_scale = true;
        return decode::Product{
            .weight = {.format = f,
                       .parts =
                           std::span(layout == Layout::kScaleAtoms ? m.atom_parts : m.split_parts)},
            .first = 0,
            .outputs = static_cast<std::uint64_t>(n),
            .x = x,
            .rows = static_cast<std::uint64_t>(rows),
            .x_stride = static_cast<std::uint64_t>(k),
            .y = to,
            .y_stride = static_cast<std::uint64_t>(n)};
      };
      const auto tiles = [&](float* to) {
        return b.Ours([&, to](void* s, std::size_t r) {
          return decode::RunMatrix(product(w[r % w.size()], to), decode::MatrixPath::kMma, s);
        });
      };
      const auto vector = [&](float* to, Layout layout = Layout::kSplit) {
        return b.Ours([&, to, layout](void* s, std::size_t r) {
          return decode::RunVector(product(w[r % w.size()], to, layout), s);
        });
      };
      if (atoms_band) {
        std::vector<std::string> names;
        std::vector<Bench::Replay> runs;
        float* y_vec = out();
        float* y_mat = out();
        if (rows <= 16) {
          names.emplace_back("llmp.decode.vector.nvfp4.scale_atoms");
          runs.push_back(vector(y_vec, Layout::kScaleAtoms));
        }
        names.emplace_back("llmp.decode.matrix.nvfp4.scale_atoms");
        runs.push_back(b.Ours([&, y_mat](void* s, std::size_t r) {
          return decode::RunMatrix(product(w[r % w.size()], y_mat, Layout::kScaleAtoms),
                                   decode::MatrixPath::kMma, s);
        }));
        if (w4a4) {
          std::vector<std::pair<ggml_tensor*, std::string_view>> stored_gemms;
          for (const Copy& m : w) {
            ggml_tensor* xt = b.Leaf(ggml_new_tensor_2d(b.c(), GGML_TYPE_F32, k, rows), x);
            ggml_tensor* codes = b.Leaf(
                ggml_new_tensor_1d(b.c(), GGML_TYPE_I8, static_cast<std::int64_t>(codes_bytes)),
                m.codes);
            ggml_tensor* scales = b.Leaf(
                ggml_new_tensor_1d(b.c(), GGML_TYPE_I8, static_cast<std::int64_t>(atom_scales)),
                m.split);
            ggml_tensor* ts = b.Leaf(ggml_new_tensor_1d(b.c(), GGML_TYPE_F32, 1), m.scale);
            ggml_tensor* g = kg::Nvfp4Gemm(b.c(), xt, codes, scales, ts, n, true);
            b.Leaf(g, y);
            if (auto checked = kg::CheckNvfp4Gemm(g); !checked) Die(checked.error().detail);
            stored_gemms.emplace_back(g, kg::kNvfp4GemmName);
          }
          names.emplace_back("llmp.nvfp4.gemm.cutlass scale_atoms");
          runs.push_back(b.Nodes(stored_gemms));
        }
        b.Report("nvfp4_dense", std::format("nvfp4 K{} N{}", k, n), rows, names, runs);
        continue;
      }
      if (atoms_only) {
        // The W4A4 GEMM over split scales (its per-call move into atoms)
        // against the same weight stored as atoms (no move): same bytes
        // here, so the same outputs.
        // A few row counts (the bench's one GGML context holds every node);
        // not under a forced vector form (it changes no GEMM).
        if (w4a4 &&
            (rows == 3 || rows == 4 || rows == 5 || rows == 8 || rows == 64 || rows == 512) &&
            std::getenv("LLMP_DIAGNOSTIC_ATOM_OUTS") == nullptr) {
          std::array<std::vector<std::pair<ggml_tensor*, std::string_view>>, 2> arms;
          float* y_moved = out();
          float* y_stored = out();
          for (const Copy& m : w) {
            for (int stored = 0; stored < 2; ++stored) {
              ggml_tensor* xt = b.Leaf(ggml_new_tensor_2d(b.c(), GGML_TYPE_F32, k, rows), x);
              ggml_tensor* codes = b.Leaf(
                  ggml_new_tensor_1d(b.c(), GGML_TYPE_I8, static_cast<std::int64_t>(codes_bytes)),
                  m.codes);
              ggml_tensor* scales = b.Leaf(
                  ggml_new_tensor_1d(b.c(), GGML_TYPE_I8, static_cast<std::int64_t>(split_scales)),
                  m.split);
              ggml_tensor* ts = b.Leaf(ggml_new_tensor_1d(b.c(), GGML_TYPE_F32, 1), m.scale);
              ggml_tensor* g = kg::Nvfp4Gemm(b.c(), xt, codes, scales, ts, n, stored == 1);
              b.Leaf(g, stored == 1 ? y_stored : y_moved);
              if (auto checked = kg::CheckNvfp4Gemm(g); !checked) Die(checked.error().detail);
              arms[static_cast<std::size_t>(stored)].emplace_back(g, kg::kNvfp4GemmName);
            }
          }
          b.Report("nvfp4_dense", std::format("nvfp4 K{} N{}", k, n), rows,
                   {"llmp.nvfp4.gemm.cutlass split", "llmp.nvfp4.gemm.cutlass scale_atoms"},
                   {b.Nodes(arms[0]), b.Nodes(arms[1])}, y_moved, y_stored,
                   static_cast<std::size_t>(n * rows), 0.0);
        }
        if (rows <= 16) {
          float* y_atoms = out();
          b.Report("nvfp4_dense", std::format("nvfp4 K{} N{}", k, n), rows,
                   {"llmp.decode.vector.nvfp4.split", "llmp.decode.vector.nvfp4.scale_atoms"},
                   {vector(y_split), vector(y_atoms, Layout::kScaleAtoms)}, y_split, y_atoms,
                   static_cast<std::size_t>(n * rows), 0.0);
          // The fused vector GLU (two copies a launch, the gate's and the
          // up's, rotated like the vectors' so the scales stay cold), both layouts.
          const auto glu = [&](float* to, Layout layout) {
            return b.Ours([&, to, layout](void* s, std::size_t r) {
              const auto g = product(w[(2 * r) % w.size()], to, layout),
                         u = product(w[((2 * r) + 1) % w.size()], to, layout);
              return decode::RunVectorGlu({.gate = g.weight,
                                           .up = u.weight,
                                           .outputs = static_cast<std::uint64_t>(n),
                                           .glu = ir::GluParams{.kind = ir::GluKind::kSwiGlu},
                                           .x = x,
                                           .rows = static_cast<std::uint64_t>(rows),
                                           .x_stride = static_cast<std::uint64_t>(k),
                                           .y = to,
                                           .y_stride = static_cast<std::uint64_t>(n)},
                                          s);
            });
          };
          float* y_glu_split = out();
          float* y_glu_atoms = out();
          b.Report(
              "nvfp4_dense", std::format("nvfp4 glu K{} N{}", k, n), rows,
              {"llmp.decode.vector_glu.nvfp4.split", "llmp.decode.vector_glu.nvfp4.scale_atoms"},
              {glu(y_glu_split, Layout::kSplit), glu(y_glu_atoms, Layout::kScaleAtoms)},
              y_glu_split, y_glu_atoms, static_cast<std::size_t>(n * rows), 0.0);
        }
        continue;
      }
      std::vector<std::pair<ggml_tensor*, std::string_view>> gemms;
      for (const Copy& m : w) {
        if (!w4a4) break;
        ggml_tensor* xt = b.Leaf(ggml_new_tensor_2d(b.c(), GGML_TYPE_F32, k, rows), x);
        ggml_tensor* codes =
            b.Leaf(ggml_new_tensor_1d(b.c(), GGML_TYPE_I8, static_cast<std::int64_t>(codes_bytes)),
                   m.codes);
        ggml_tensor* scales =
            b.Leaf(ggml_new_tensor_1d(b.c(), GGML_TYPE_I8, static_cast<std::int64_t>(split_scales)),
                   m.split);
        ggml_tensor* ts = b.Leaf(ggml_new_tensor_1d(b.c(), GGML_TYPE_F32, 1), m.scale);
        ggml_tensor* g = kg::Nvfp4Gemm(b.c(), xt, codes, scales, ts, n);
        b.Leaf(g, y);
        if (auto checked = kg::CheckNvfp4Gemm(g); !checked) Die(checked.error().detail);
        gemms.emplace_back(g, kg::kNvfp4GemmName);
      }
      // The tiles against the GEMM (its time includes its per-call scale
      // atoms, RunNvfp4Gemm); the GEMM's FP4 activations are checked by the
      // unit tests.
      std::vector<std::string> names{"llmp.decode.matrix.nvfp4.split"};
      std::vector<Bench::Replay> runs{tiles(y_split)};
      if (w4a4) {
        names.emplace_back("llmp.nvfp4.gemm.cutlass");
        runs.push_back(b.Nodes(gemms));
      }
      b.Report("nvfp4_dense", std::format("nvfp4 K{} N{}", k, n), rows, names, runs);
      if (rows <= 16) {
        float* y_vector = out();
        b.Report("nvfp4_dense", std::format("nvfp4 K{} N{}", k, n), rows,
                 {"llmp.decode.vector.nvfp4.split", "llmp.decode.matrix.nvfp4.split"},
                 {vector(y_vector), tiles(y_split)});
        // The fused vector GLU (copy 0 the gate, copy 1 the up) against the
        // tiles' two products it yields to past Nvfp4VectorRows (the tiles'
        // arm leaves out the GLU's own element-wise kernel, so it favours
        // the tiles).
        const auto glu = [&](float* to) {
          return b.Ours([&, to](void* s, std::size_t) {
            const auto g = product(w[0], to), u = product(w[1], to);
            return decode::RunVectorGlu({.gate = g.weight,
                                         .up = u.weight,
                                         .outputs = static_cast<std::uint64_t>(n),
                                         .glu = ir::GluParams{.kind = ir::GluKind::kSwiGlu},
                                         .x = x,
                                         .rows = static_cast<std::uint64_t>(rows),
                                         .x_stride = static_cast<std::uint64_t>(k),
                                         .y = to,
                                         .y_stride = static_cast<std::uint64_t>(n)},
                                        s);
          });
        };
        float* y_glu = out();
        float* y_up = out();
        const auto two_tiles = b.Ours([&](void* s, std::size_t) -> Status {
          if (auto g = decode::RunMatrix(product(w[0], y), decode::MatrixPath::kMma, s); !g)
            return g;
          return decode::RunMatrix(product(w[1], y_up), decode::MatrixPath::kMma, s);
        });
        b.Report("nvfp4_dense", std::format("nvfp4 glu K{} N{}", k, n), rows,
                 {"llmp.decode.vector_glu.nvfp4.split", "2x llmp.decode.matrix.nvfp4.split"},
                 {glu(y_glu), two_tiles});
      }
    }
  }
}

// XM8c: NVFP4 products over int8 activations (nvfp4_w4a8.h) against the
// production decode products at rows 1 to 16, cold (8 rotating weight
// copies, so no scale or code buffer survives in the L2 between launches),
// random codes and random UE4M3 scales (0.25 to 4), both layouts: the
// product (vector to Nvfp4VectorRows, the tiles past it over split; the
// vector over atoms at every row count) and the GLU
// (vector GLU, else two of the products). The W4A8 arm includes its
// quantization; its outputs are checked against the production arm's by
// relative RMS (int8 activations: 0.02).
void Nvfp4W4A8(Bench& b, std::string_view only) {
  struct Shape {
    std::int64_t k, n;
    std::string_view name;
  };
  for (const Shape shape :
       {Shape{8192, 28672, "llama70"}, Shape{28672, 8192, "llama70"}, Shape{8192, 8192, "llama70"},
        Shape{8192, 1024, "llama70"}, Shape{5120, 8192, "scout"}, Shape{8192, 5120, "scout"},
        Shape{5120, 5120, "scout"}, Shape{5120, 1024, "scout"}, Shape{5120, 17408, "qwen27"},
        Shape{17408, 5120, "qwen27"}, Shape{5120, 10240, "qwen27"}, Shape{6144, 5120, "qwen27"},
        Shape{5120, 12288, "qwen27"}}) {
    if (!only.empty() && shape.name != only) continue;
    const std::int64_t k = shape.k, n = shape.n;
    const auto codes_bytes = static_cast<std::uint64_t>(k / 2 * n);
    const auto scale_bytes = static_cast<std::uint64_t>(k / 16 * n);
    constexpr std::size_t kCopies = 8;
    std::mt19937 rng(static_cast<std::uint32_t>(k + n));
    std::vector<std::uint8_t> random_codes(codes_bytes), random_scales(scale_bytes);
    for (auto& c : random_codes) c = static_cast<std::uint8_t>(rng());
    // UE4M3 0.25 (0x28) to 4 (0x48).
    for (auto& c : random_scales) c = static_cast<std::uint8_t>(0x28 + (rng() % 0x21));
    struct Copy {
      std::array<decode::DevicePart, 3> parts;
    };
    std::vector<Copy> w(kCopies);
    for (Copy& m : w) {
      m.parts = {{{PartRole::kCodes, b.Upload(random_codes), codes_bytes},
                  {PartRole::kBlockScales, b.Upload(random_scales), scale_bytes},
                  {PartRole::kTensorScale, b.Upload(std::vector<float>{1.0f / 64.0f}), 4}}};
    }
    const std::uint64_t scratch_bytes = decode::Nvfp4W4A8Scratch(static_cast<std::uint64_t>(k), 16);
    void* scratch = Pointer<void>(b.Allocate(scratch_bytes));
    for (const std::int64_t rows : {1, 2, 3, 4, 5, 6, 7, 8, 12, 16}) {
      if (!b.RowsEnabled(rows)) continue;
      float* x = b.Upload(Normal(static_cast<std::size_t>(k * rows), 3));
      const auto out = [&] {
        return Pointer<float>(b.Allocate(static_cast<std::uint64_t>(n * rows * 4)));
      };
      for (const Layout layout : {Layout::kSplit, Layout::kScaleAtoms}) {
        const bool atoms = layout == Layout::kScaleAtoms;
        const auto product = [&](const Copy& m, float* to) {
          auto f = Format(Encoding::kNvfp4, layout, k, n);
          f.params.tensor_scale = true;
          return decode::Product{.weight = {.format = f, .parts = std::span(m.parts)},
                                 .first = 0,
                                 .outputs = static_cast<std::uint64_t>(n),
                                 .x = x,
                                 .rows = static_cast<std::uint64_t>(rows),
                                 .x_stride = static_cast<std::uint64_t>(k),
                                 .y = to,
                                 .y_stride = static_cast<std::uint64_t>(n),
                                 .scratch = scratch,
                                 .scratch_bytes = scratch_bytes};
        };
        // Atoms: the vector kernels at every row count (a D-092 verify plan
        // keeps a declared W4A4 weight's products in them to 16 rows; other
        // plans take the declared GEMM from Nvfp4GemmMinRows, screened by
        // nvfp4_dense).
        const bool vector_rows = atoms || rows <= static_cast<std::int64_t>(decode::Nvfp4VectorRows(
                                                      121, static_cast<std::uint64_t>(n)));
        float* y_prod = out();
        float* y_w4a8 = out();
        const auto production = b.Ours([&, y_prod](void* s, std::size_t r) {
          const auto p = product(w[r % w.size()], y_prod);
          return vector_rows ? decode::RunVector(p, s)
                             : decode::RunMatrix(p, decode::MatrixPath::kMma, s);
        });
        const auto w4a8 = b.Ours([&, y_w4a8](void* s, std::size_t r) {
          return decode::RunNvfp4W4A8(product(w[r % w.size()], y_w4a8), decode::W4A8Input::kInt8,
                                      s);
        });
        const std::string_view lname = atoms ? "scale_atoms" : "split";
        b.Report("nvfp4_w4a8", std::format("{} K{} N{} {}", shape.name, k, n, lname), rows,
                 {vector_rows ? "llmp.decode.vector.nvfp4" : "llmp.decode.matrix.nvfp4",
                  "nvfp4.w4a8.int8"},
                 {production, w4a8}, y_prod, y_w4a8, static_cast<std::size_t>(n * rows), 0.02);
        // The declared-W4A4 input (W4A8Input::kFp4, the GEMM's own
        // quantization): its quality is the checkpoint's arithmetic (exact
        // to it, qwen38_fast_test); the RMS bound here only catches a broken
        // kernel (FP4 activations put the products ~0.1 from F32's).
        float* y_fp4 = out();
        const auto fp4 = b.Ours([&, y_fp4](void* s, std::size_t r) {
          return decode::RunNvfp4W4A8(product(w[r % w.size()], y_fp4), decode::W4A8Input::kFp4, s);
        });
        b.Report("nvfp4_w4a8_fp4", std::format("{} K{} N{} {}", shape.name, k, n, lname), rows,
                 {vector_rows ? "llmp.decode.vector.nvfp4" : "llmp.decode.matrix.nvfp4",
                  "nvfp4.w4a8.fp4"},
                 {production, fp4}, y_prod, y_fp4, static_cast<std::size_t>(n * rows), 0.3);
        // GLU: copy 2r the gate, 2r + 1 the up.
        const auto glu_of = [&](std::size_t r, float* to) {
          const auto g = product(w[(2 * r) % w.size()], to),
                     u = product(w[((2 * r) + 1) % w.size()], to);
          return decode::GluProduct{.gate = g.weight,
                                    .up = u.weight,
                                    .outputs = static_cast<std::uint64_t>(n),
                                    .glu = ir::GluParams{.kind = ir::GluKind::kSwiGlu},
                                    .x = x,
                                    .rows = static_cast<std::uint64_t>(rows),
                                    .x_stride = static_cast<std::uint64_t>(k),
                                    .y = to,
                                    .y_stride = static_cast<std::uint64_t>(n)};
        };
        if (!vector_rows) continue;
        float* y_glu = out();
        float* y_glu_w4a8 = out();
        const auto glu_prod = b.Ours([&, y_glu](void* s, std::size_t r) {
          return decode::RunVectorGlu(glu_of(r, y_glu), s);
        });
        const auto glu_w4a8 = b.Ours([&, y_glu_w4a8](void* s, std::size_t r) {
          return decode::RunNvfp4W4A8Glu(glu_of(r, y_glu_w4a8), decode::W4A8Input::kInt8, scratch,
                                         scratch_bytes, s);
        });
        b.Report("nvfp4_w4a8", std::format("{} glu K{} N{} {}", shape.name, k, n, lname), rows,
                 {"llmp.decode.vector_glu.nvfp4", "nvfp4.w4a8_glu.int8"}, {glu_prod, glu_w4a8},
                 y_glu, y_glu_w4a8, static_cast<std::size_t>(n * rows), 0.02);
        float* y_glu_fp4 = out();
        const auto glu_fp4 = b.Ours([&, y_glu_fp4](void* s, std::size_t r) {
          return decode::RunNvfp4W4A8Glu(glu_of(r, y_glu_fp4), decode::W4A8Input::kFp4, scratch,
                                         scratch_bytes, s);
        });
        b.Report("nvfp4_w4a8_fp4", std::format("{} glu K{} N{} {}", shape.name, k, n, lname), rows,
                 {"llmp.decode.vector_glu.nvfp4", "nvfp4.w4a8_glu.fp4"}, {glu_prod, glu_fp4}, y_glu,
                 y_glu_fp4, static_cast<std::size_t>(n * rows), 0.3);
      }
    }
  }
}

std::string_view Case(int argc, char** argv) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::string_view(argv[i]) == "--case") return argv[i + 1];
  return "all";
}

int Flag(int argc, char** argv, std::string_view name, int fallback) {
  const std::span<char*> args(argv, static_cast<std::size_t>(argc));
  for (std::size_t i = 1; i + 1 < args.size(); ++i) {
    if (std::string_view(args[i]) == name) {
      int v = 0;
      const std::string_view text(args[i + 1]);
      if (std::from_chars(text.data(), text.data() + text.size(), v).ec == std::errc{} && v > 0) {
        return v;
      }
      Die(std::format("{} takes a positive integer", name));
    }
  }
  return fallback;
}

void Fp8Scaled(Bench& b) {
  // And Qwen3.8 27B's (Q35-C4): gate/up, down, GDN qkv and output, attention q.
  constexpr std::array<std::pair<std::int64_t, std::int64_t>, 7> shapes = {{{4096, 4096},
                                                                            {4096, 12288},
                                                                            {5120, 17408},
                                                                            {17408, 5120},
                                                                            {5120, 10240},
                                                                            {6144, 5120},
                                                                            {5120, 12288}}};
  for (const auto& [k, n] : shapes) {
    format::TensorFormat f{
        .encoding = Encoding::kFp8Scaled,
        .params = {.block_rows = 128, .block_cols = 128},
        .layout = Layout::kSplit,
        .shape = ir::ShapeOf({static_cast<std::uint64_t>(k), static_cast<std::uint64_t>(n)})};
    const auto extents = format::PartsOf(f).value();
    const auto code_bytes = extents[0].bytes;
    const auto scale_bytes = extents[1].bytes;
    std::vector<std::byte> codes(code_bytes, std::byte{0x38});  // 1.0f in E4M3
    std::vector<float> scales(scale_bytes / 4, 1.0f);
    std::vector<std::array<decode::DevicePart, 2>> weights(8);
    for (std::size_t copy = 0; copy < 8; ++copy) {
      weights[copy] = {decode::DevicePart{PartRole::kCodes, b.Upload(codes), code_bytes},
                       decode::DevicePart{PartRole::kBlockScales, b.Upload(scales), scale_bytes}};
    }
    std::println(
        R"({{"kind":"fp8_scaled","k":{},"n":{},"code_bytes":{},"scale_bytes":{},"copies":8}})", k,
        n, code_bytes, scale_bytes);
    for (const std::int64_t rows : {1, 2, 4, 128}) {
      if (!b.RowsEnabled(rows)) continue;
      const auto inputs = Normal(static_cast<std::size_t>(k * rows), 17);
      auto* x = b.Upload(inputs);
      auto* y = Pointer<float>(b.Allocate(static_cast<std::uint64_t>(n * rows * 4)));
      const auto product = [&](std::size_t r) {
        return decode::Product{.weight = {.format = f, .parts = weights[r % 8]},
                               .outputs = static_cast<std::uint64_t>(n),
                               .x = x,
                               .rows = static_cast<std::uint64_t>(rows),
                               .x_stride = static_cast<std::uint64_t>(k),
                               .y = y,
                               .y_stride = static_cast<std::uint64_t>(n)};
      };
      std::vector<std::string> names;
      std::vector<Bench::Replay> arms;
      for (const auto t :
           {decode::Template::kVector, decode::Template::kMatrixFma, decode::Template::kMatrix}) {
        if ((t == decode::Template::kVector && rows > 16) ||
            (t == decode::Template::kMatrix &&
             !decode::DecoderHasMma(decode::DecoderId::kFp8ScaledSplit)))
          continue;
        auto replay = b.Ours([&](void* stream, std::size_t r) {
          return t == decode::Template::kVector
                     ? decode::RunVector(product(r), stream)
                     : decode::RunMatrix(product(r),
                                         t == decode::Template::kMatrix ? decode::MatrixPath::kMma
                                                                        : decode::MatrixPath::kFma,
                                         stream);
        });
        names.push_back(decode::ImplementationName({.tmpl = t,
                                                    .gate = decode::DecoderId::kFp8ScaledSplit,
                                                    .up = decode::DecoderId::kFp8ScaledSplit}));
        arms.push_back(std::move(replay));
      }
      b.Report("fp8_scaled", std::format("fp8_scaled.split K{} N{}", k, n), rows, names, arms);
    }
  }
}

}  // namespace

// Act-order affine (D-133): affine.permuted_split, which reads x through the input order in the
// kernel, against affine.split on the same codes, scales and zero points read with x gathered
// by the order on the host (so both compute the same sums in the same order); GPTQ's 4-bit,
// group 128, F16 scales and zero points, Llama 3.3 70B's shapes, 4 rotating copies, each copy
// (and each GLU weight) its own order; the GLU also with its up bound to the gate's stored order
// (F11-3b's shared input orders: one gather). The GLU arms are timed only: split reads one x for
// both weights, so their outputs differ (DecodeGpuTest checks the mixed-order GLU).
// docs/experiments/m35-f11b2-permuted-products/bounds.json registers the bound.
void ActOrder(Bench& b, bool probe) {
  struct Shape {
    std::string_view name;
    std::int64_t k, n;
    bool glu;
  };
  constexpr std::array<Shape, 4> kShapes = {{{"q_proj", 8192, 8192, false},
                                             {"v_proj", 8192, 1024, false},
                                             {"down_proj", 28672, 8192, false},
                                             {"gate_up", 8192, 28672, true}}};
  constexpr std::size_t kCopies = 4;
  std::mt19937 rng(11);
  for (const Shape& s : kShapes) {
    if (probe && s.name != "down_proj") continue;  // g2's worst cell (512 rows) first
    const auto k = static_cast<std::uint64_t>(s.k), n = static_cast<std::uint64_t>(s.n);
    format::TensorFormat split = Format(Encoding::kAffine, Layout::kSplit, s.k, s.n);
    split.params = {
        .bits = 4, .group = 128, .scale = format::AffineScale::kF16, .zero_point = true};
    format::TensorFormat permuted = split;
    permuted.layout = Layout::kPermutedSplit;
    // Copy c of gate (and of up for the GLU): its split parts, and the same with its order.
    std::vector<std::array<decode::DevicePart, 3>> split_parts;
    std::vector<std::array<decode::DevicePart, 4>> permuted_parts;
    std::vector<std::vector<std::uint32_t>> orders;
    for (std::size_t c = 0; c < kCopies * (s.glu ? 2 : 1); ++c) {
      std::vector<std::uint32_t>& order = orders.emplace_back(k);
      std::iota(order.begin(), order.end(), 0U);
      std::ranges::shuffle(order, rng);
      const auto* order_d = b.Upload(order);
      const auto extents = format::PartsOf(split).value();
      std::array<decode::DevicePart, 3> sp{};
      for (std::size_t i = 0; i < 3; ++i) {
        const auto& e = extents[i];
        std::vector<std::uint8_t> bytes(e.bytes);
        if (e.role == PartRole::kBlockScales) {
          for (std::size_t j = 0; j + 1 < bytes.size(); j += 2) {
            const auto h = static_cast<std::uint16_t>(0x2000U + (rng() % 0x0400U));
            std::memcpy(bytes.data() + j, &h, 2);
          }
        } else {
          for (auto& v : bytes) v = static_cast<std::uint8_t>(rng());
        }
        sp[i] = {.role = e.role, .address = b.Upload(bytes), .bytes = e.bytes};
      }
      split_parts.push_back(sp);
      permuted_parts.push_back(
          {sp[0], sp[1], sp[2],
           decode::DevicePart{.role = PartRole::kInputOrder, .address = order_d, .bytes = k * 4}});
    }
    // A GLU's up bound to its gate's stored order (the importer's shared input orders,
    // docs/artifact-format.md): its own codes and scales, the gate's order part.
    std::vector<std::array<decode::DevicePart, 4>> shared_parts;
    if (s.glu) {
      for (std::size_t c = 0; c < kCopies; ++c) {
        shared_parts.push_back(permuted_parts[(2 * c) + 1]);
        shared_parts.back()[3] = permuted_parts[2 * c][3];
      }
    }
    for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{4}, std::int64_t{512}}) {
      if (!b.RowsEnabled(rows) || (probe && rows != 512)) continue;
      if (s.glu && rows > 16) continue;  // the GLU template is decode-shaped
      const auto r64 = static_cast<std::uint64_t>(rows);
      const std::vector<float> xs = Normal(k * r64, 5);
      float* x = b.Upload(xs);
      // x gathered by each copy's order (the GLU's by its gate's): the split arm's input.
      std::vector<const float*> xg;
      for (std::size_t c = 0; c < kCopies; ++c) {
        const auto& order = orders[s.glu ? 2 * c : c];
        std::vector<float> gathered(xs.size());
        for (std::uint64_t t = 0; t < r64; ++t)
          for (std::uint64_t i = 0; i < k; ++i) gathered[t * k + i] = xs[t * k + order[i]];
        xg.push_back(b.Upload(gathered));
      }
      const std::uint64_t out = n;
      auto* y0 = Pointer<float>(b.Allocate(out * r64 * 4));
      auto* y1 = Pointer<float>(b.Allocate(out * r64 * 4));
      const auto weight = [&](bool perm, std::size_t c) {
        return decode::Weight{.format = perm ? permuted : split,
                              .parts = perm ? std::span<const decode::DevicePart>(permuted_parts[c])
                                            : std::span<const decode::DevicePart>(split_parts[c])};
      };
      // The permuted arm's gathered input (each GLU weight its own): timed with
      // the product, as one call's launches.
      void* scratch = Pointer<void>(b.Allocate(decode::PermutedGluScratch(k, r64)));
      const std::uint64_t scratch_bytes = decode::PermutedGluScratch(k, r64);
      const auto arm = [&](bool perm, bool shared = false) {
        float* y = perm ? y1 : y0;
        return b.Ours([&, perm, shared, y](void* stream, std::size_t r) -> Status {
          const std::size_t c = r % kCopies;
          const float* in = perm ? x : xg[c];
          if (s.glu) {
            const decode::Weight up =
                shared ? decode::Weight{.format = permuted, .parts = shared_parts[c]}
                       : weight(perm, (2 * c) + 1);
            return decode::RunVectorGlu({.gate = weight(perm, 2 * c),
                                         .up = up,
                                         .outputs = n,
                                         .glu = {.kind = ir::GluKind::kSwiGlu},
                                         .x = in,
                                         .rows = r64,
                                         .x_stride = k,
                                         .y = y,
                                         .y_stride = n,
                                         .scratch = scratch,
                                         .scratch_bytes = scratch_bytes},
                                        stream);
          }
          const decode::Product p{.weight = weight(perm, c),
                                  .outputs = n,
                                  .x = in,
                                  .rows = r64,
                                  .x_stride = k,
                                  .y = y,
                                  .y_stride = n,
                                  .scratch = scratch,
                                  .scratch_bytes = scratch_bytes};
          return rows <= 16 ? decode::RunVector(p, stream)
                            : decode::RunMatrix(p, decode::MatrixPath::kMma, stream);
        });
      };
      const std::string tmpl = s.glu ? "vector_glu" : (rows <= 16 ? "vector" : "matrix");
      std::vector<std::string> names = {std::format("llmp.decode.{}.affine.split", tmpl),
                                        std::format("llmp.decode.{}.affine.permuted_split", tmpl)};
      std::vector<Bench::Replay> arms = {arm(false), arm(true)};
      if (s.glu) {  // F11-3b: one gather for a gate and up of one stored order
        names.push_back("llmp.decode.vector_glu.affine.permuted_split.shared_order");
        arms.push_back(arm(true, true));
      }
      b.Report(std::format("actorder.{}", tmpl), std::format("{} K{} N{}", s.name, s.k, s.n), rows,
               names, arms, s.glu ? nullptr : y0, s.glu ? nullptr : y1,
               static_cast<std::size_t>(out * r64), 1e-6);
    }
  }
  if (probe) return;
  // A routed expert product: 64 act-order experts (each its own order) of K 2048 x N 768,
  // 8 a token, against the split product over the same bytes reading each pair's input
  // gathered on the host by its expert's order.
  constexpr std::uint64_t kE = 64, kU = 8, kK = 2048, kN2 = 768;
  format::TensorFormat split3 = Format(Encoding::kAffine, Layout::kSplit, kK, kN2);
  split3.params = {.bits = 4, .group = 128, .scale = format::AffineScale::kF16, .zero_point = true};
  split3.shape = format::ShapeOf(std::array{kK, kN2, kE}).value();
  format::TensorFormat perm3 = split3;
  perm3.layout = Layout::kPermutedSplit;
  const auto extents = format::PartsOf(perm3).value();
  std::array<decode::DevicePart, 4> parts3{};
  std::vector<std::uint32_t> orders(kE * kK);
  for (std::uint64_t e = 0; e < kE; ++e) {
    const auto first = orders.begin() + static_cast<std::ptrdiff_t>(e * kK);
    std::iota(first, first + static_cast<std::ptrdiff_t>(kK), 0U);
    std::shuffle(first, first + static_cast<std::ptrdiff_t>(kK), rng);
  }
  for (std::size_t i = 0; i < 4; ++i) {
    const auto& e = extents[i];
    if (e.role == PartRole::kInputOrder) {
      parts3[i] = {.role = e.role, .address = b.Upload(orders), .bytes = e.bytes};
      continue;
    }
    std::vector<std::uint8_t> bytes(e.bytes);
    if (e.role == PartRole::kBlockScales) {
      for (std::size_t j = 0; j + 1 < bytes.size(); j += 2) {
        const auto h = static_cast<std::uint16_t>(0x2000U + (rng() % 0x0400U));
        std::memcpy(bytes.data() + j, &h, 2);
      }
    } else {
      for (auto& v : bytes) v = static_cast<std::uint8_t>(rng());
    }
    parts3[i] = {.role = e.role, .address = b.Upload(bytes), .bytes = e.bytes};
  }
  std::vector<decode::Operand> split_ops, perm_ops;
  for (std::uint64_t e = 0; e < kE; ++e) {
    perm_ops.push_back(decode::OperandOf({.format = perm3, .parts = parts3, .matrix = e}).value());
    split_ops.push_back(
        decode::OperandOf({.format = split3, .parts = std::span(parts3).first(3), .matrix = e})
            .value());
  }
  const auto* d_split_ops = b.Upload(split_ops);
  const auto* d_perm_ops = b.Upload(perm_ops);
  format::TensorFormat one_split = split3, one_perm = perm3;
  one_split.shape = one_perm.shape = format::ShapeOf(std::array{kK, kN2}).value();
  for (const std::uint64_t tokens : {std::uint64_t{1}, std::uint64_t{4}, std::uint64_t{512}}) {
    if (!b.RowsEnabled(static_cast<std::int64_t>(tokens))) continue;
    const std::uint64_t pairs = tokens * kU;
    // Token t's slot u routes to expert (7 t + 3 u) mod 64; pairs sorted by expert.
    std::vector<std::vector<std::int32_t>> by_expert(kE), out_of(kE);
    for (std::uint64_t t = 0; t < tokens; ++t)
      for (std::uint64_t u = 0; u < kU; ++u) {
        const auto e = ((7 * t) + (3 * u)) % kE;
        by_expert[e].push_back(static_cast<std::int32_t>(t));
        out_of[e].push_back(static_cast<std::int32_t>((t * kU) + u));
      }
    std::vector<std::int32_t> offsets{0}, rows_of, outs, identity(pairs);
    for (std::uint64_t e = 0; e < kE; ++e) {
      rows_of.insert(rows_of.end(), by_expert[e].begin(), by_expert[e].end());
      outs.insert(outs.end(), out_of[e].begin(), out_of[e].end());
      offsets.push_back(static_cast<std::int32_t>(rows_of.size()));
    }
    std::iota(identity.begin(), identity.end(), 0);
    const std::vector<float> xs = Normal(kK * tokens, 9);
    std::vector<float> gathered(pairs * kK);
    for (std::uint64_t e = 0, p = 0; e < kE; ++e)
      for (std::size_t j = 0; j < by_expert[e].size(); ++j, ++p)
        for (std::uint64_t i = 0; i < kK; ++i)
          gathered[p * kK + i] =
              xs[(static_cast<std::uint64_t>(by_expert[e][j]) * kK) + orders[e * kK + i]];
    const float* x = b.Upload(xs);
    const float* xg = b.Upload(gathered);
    const auto* d_offsets = b.Upload(offsets);
    const auto* d_rows = b.Upload(rows_of);
    const auto* d_outs = b.Upload(outs);
    const auto* d_identity = b.Upload(identity);
    auto* y0 = Pointer<float>(b.Allocate(pairs * kN2 * 4));
    auto* y1 = Pointer<float>(b.Allocate(pairs * kN2 * 4));
    void* scratch = Pointer<void>(b.Allocate(decode::PermutedGroupedScratch(kK, pairs)));
    const auto grouped = [&](bool perm) {
      float* y = perm ? y1 : y0;
      return b.Ours([&, perm, y](void* stream, std::size_t) -> Status {
        return decode::RunGrouped({.format = perm ? one_perm : one_split,
                                   .experts = perm ? d_perm_ops : d_split_ops,
                                   .experts_count = kE,
                                   .outputs = kN2,
                                   .offsets = d_offsets,
                                   .pair_rows = perm ? d_rows : d_identity,
                                   .pair_out = d_outs,
                                   .pairs = pairs,
                                   .x = perm ? x : xg,
                                   .x_rows = perm ? tokens : pairs,
                                   .x_stride = kK,
                                   .y = y,
                                   .y_rows = pairs,
                                   .y_stride = kN2,
                                   .rows_hint = pairs / kE,
                                   .scratch = scratch,
                                   .scratch_bytes = decode::PermutedGroupedScratch(kK, pairs)},
                                  stream);
      });
    };
    b.Report("actorder.grouped", "64 experts K2048 N768, 8 a token",
             static_cast<std::int64_t>(tokens),
             {"llmp.decode.grouped.affine.split", "llmp.decode.grouped.affine.permuted_split"},
             {grouped(false), grouped(true)}, y0, y1, static_cast<std::size_t>(pairs * kN2), 1e-6);
  }
}

// F11-2a: the affine prefill GEMM (weight slices decoded to F16/BF16, then
// cuBLAS) against the tile template, on Llama 3.3 70B's linears, AWQ's format
// (4-bit, group 128, F16 scales, zero points, F16 activations) and MLX's
// (4-bit, group 64, BF16 scales and biases), 2 copies each.
void Affine(Bench& b) {
  struct Shape {
    std::string_view name;
    std::int64_t k, n;
  };
  constexpr std::array<Shape, 7> kShapes = {{{"q_proj", 8192, 8192},
                                             {"v_proj", 8192, 1024},
                                             {"gate_proj", 8192, 28672},
                                             {"down_proj", 28672, 8192},
                                             {"q36_qkv", 2048, 8192},
                                             {"q36_out", 4096, 2048},
                                             {"q27_mlp", 5120, 17408}}};
  constexpr std::size_t kCopies = 2;
  cublasHandle_t blas = nullptr;
  if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) Die("cublasCreate");
  const std::uint64_t ws = std::uint64_t{32} << 20U;
  void* workspace = Pointer<void>(b.Allocate(ws));
  if (cublasSetStream(blas, b.native()) != CUBLAS_STATUS_SUCCESS ||
      cublasSetWorkspace(blas, workspace, ws) != CUBLAS_STATUS_SUCCESS)
    Die("cublas stream and workspace");
  std::mt19937 rng(13);
  for (const bool mlx : {false, true}) {
    for (const Shape& s : kShapes) {
      const auto k = static_cast<std::uint64_t>(s.k), n = static_cast<std::uint64_t>(s.n);
      format::TensorFormat f = Format(Encoding::kAffine, Layout::kSplit, s.k, s.n);
      f.params =
          mlx ? format::EncodingParams{.bits = 4, .group = 64, .scale = format::AffineScale::kBF16}
              : format::EncodingParams{.bits = 4,
                                       .group = 128,
                                       .scale = format::AffineScale::kF16,
                                       .zero_point = true,
                                       .f16_activations = true};
      std::vector<std::vector<decode::DevicePart>> parts;
      for (std::size_t c = 0; c < kCopies; ++c) {
        auto& sp = parts.emplace_back();
        for (const auto& e : format::PartsOf(f).value().parts()) {
          std::vector<std::uint8_t> bytes(e.bytes);
          if (e.role == PartRole::kBlockScales || e.role == PartRole::kBiases) {
            for (std::size_t j = 0; j + 1 < bytes.size(); j += 2) {
              // Small positive F16 (0x2000..) or BF16 (0x3a00..) values.
              const auto h =
                  static_cast<std::uint16_t>((mlx ? 0x3A00U : 0x2000U) + (rng() % 0x0100U));
              std::memcpy(bytes.data() + j, &h, 2);
            }
          } else {
            for (auto& v : bytes) v = static_cast<std::uint8_t>(rng());
          }
          sp.push_back({.role = e.role, .address = b.Upload(bytes), .bytes = e.bytes});
        }
      }
      for (const std::int64_t rows : {32, 64, 128, 256, 512, 1024, 2048, 4096}) {
        if (!b.RowsEnabled(rows)) continue;
        const auto r64 = static_cast<std::uint64_t>(rows);
        float* x = b.Upload(Normal(k * r64, 5));
        auto* y0 = Pointer<float>(b.Allocate(n * r64 * 4));
        auto* y1 = Pointer<float>(b.Allocate(n * r64 * 4));
        const std::uint64_t scratch_bytes = decode::DequantGemmScratch(k, n, r64);
        void* scratch = Pointer<void>(b.Allocate(scratch_bytes));
        void* x_bf16 = mlx ? Pointer<void>(b.Allocate(k * r64 * 2)) : nullptr;
        if (mlx) {
          if (auto ok = decode::LaunchConvertInput({.x = x,
                                                    .rows = static_cast<std::uint32_t>(r64),
                                                    .x_stride = k,
                                                    .k = static_cast<std::uint32_t>(k),
                                                    .out = x_bf16,
                                                    .f16 = false},
                                                   b.native());
              !ok)
            Die(ok.error());
          (void)cudaStreamSynchronize(b.native());
        }
        const auto arm = [&](int mode) {
          float* y = mode == 0 ? y0 : y1;
          return b.Ours([&, mode, y](void* stream, std::size_t r) -> Status {
            const decode::Product p{.weight = {.format = f, .parts = parts[r % kCopies]},
                                    .outputs = n,
                                    .x = x,
                                    .rows = r64,
                                    .x_stride = k,
                                    .y = y,
                                    .y_stride = n,
                                    .scratch = scratch,
                                    .scratch_bytes = scratch_bytes,
                                    .x_bf16 = (mode == 3) ? x_bf16 : nullptr};
            if (mode == 0) return decode::RunMatrix(p, decode::MatrixPath::kMma, stream);
            if (mode == 1) return decode::RunDequantGemm(p, blas, stream);
            const auto op = decode::OperandOf(p.weight);
            if (!op) return std::unexpected(op.error());
            decode::Args a;
            a.w = *op;
            a.outputs = static_cast<std::uint32_t>(n);
            a.rows = static_cast<std::uint32_t>(r64);
            a.x = (mode == 2) ? x : nullptr;
            a.x_bf16 = (mode == 3) ? x_bf16 : nullptr;
            a.x_stride = k;
            a.y = y;
            a.y_stride = n;
            return decode::LaunchAffineDensePipe(a, stream);
          });
        };
        if (mlx) {
          b.Report("affine.mlx", std::format("{} K{} N{}", s.name, s.k, s.n), rows,
                   {"llmp.decode.matrix.affine.split", "llmp.decode.dequant_gemm.affine.split",
                    "llmp.decode.affine_dense_pipe.f32", "llmp.decode.affine_dense_pipe.bf16"},
                   {arm(0), arm(1), arm(2), arm(3)}, y0, y1, static_cast<std::size_t>(n * r64),
                   0.05);
        } else {
          b.Report("affine.awq", std::format("{} K{} N{}", s.name, s.k, s.n), rows,
                   {"llmp.decode.matrix.affine.split", "llmp.decode.dequant_gemm.affine.split"},
                   {arm(0), arm(1)}, y0, y1, static_cast<std::size_t>(n * r64), 0.05);
        }
      }
    }
  }
}

// FP8P: the block-FP8 prefill GEMM (input quantized per row and 128-value
// group, CUTLASS's SM120 blockwise FP8 GEMM) against the tile template, on
// Qwen3.8-27B-FP8's linears and other 128 x 128 block-FP8 shapes (MiMo-V2.6's
// and DeepSeek V3's dense projections), 2 copies each, rows 16 to 8192
// (--rows one). Weight codes avoid E4M3's NaN; scales are small positive
// F32. The tile arm is the BF16 mma.sync template the GEMM replaces.
void Fp8Gemm(Bench& b, std::string_view only) {
  struct Shape {
    std::string_view name;
    std::int64_t k, n;
  };
  constexpr std::array<Shape, 14> kShapes = {{{"qwen27.q_proj", 5120, 12288},
                                              {"qwen27.kv_proj", 5120, 1024},
                                              {"qwen27.o_proj", 6144, 5120},
                                              {"qwen27.gdn_qkv", 5120, 10240},
                                              {"qwen27.gdn_z", 5120, 6144},
                                              {"qwen27.gate_proj", 5120, 17408},
                                              {"qwen27.down_proj", 17408, 5120},
                                              {"mimo.q_proj", 4096, 8192},
                                              {"mimo.o_proj", 8192, 4096},
                                              {"mimo.shared_up", 4096, 2048},
                                              {"dsv3.q_b_proj", 1536, 24576},
                                              {"dsv3.o_proj", 16384, 7168},
                                              {"dsv3.gate_proj", 7168, 18432},
                                              {"dsv3.down_proj", 18432, 7168}}};
  constexpr std::size_t kCopies = 2;
  std::mt19937 rng(17);
  for (const Shape& s : kShapes) {
    if (!only.empty() && !s.name.starts_with(only)) continue;
    const auto k = static_cast<std::uint64_t>(s.k), n = static_cast<std::uint64_t>(s.n);
    format::TensorFormat f = Format(Encoding::kFp8Scaled, Layout::kSplit, s.k, s.n);
    f.params = format::EncodingParams{.block_rows = 128, .block_cols = 128};
    f.params.fp8_inputs = true;
    std::vector<std::vector<decode::DevicePart>> parts;
    for (std::size_t c = 0; c < kCopies; ++c) {
      auto& sp = parts.emplace_back();
      for (const auto& e : format::PartsOf(f).value().parts()) {
        std::vector<std::uint8_t> bytes(e.bytes);
        if (e.role == PartRole::kBlockScales) {
          for (std::size_t j = 0; j + 3 < bytes.size(); j += 4) {
            const float v = 1e-3F * static_cast<float>(1 + (rng() % 64));
            std::memcpy(bytes.data() + j, &v, 4);
          }
        } else {
          for (auto& v : bytes) {
            v = static_cast<std::uint8_t>(rng());
            if ((v & 0x7FU) == 0x7FU) v = static_cast<std::uint8_t>(v & 0xFEU);  // not NaN
          }
        }
        sp.push_back({.role = e.role, .address = b.Upload(bytes), .bytes = e.bytes});
      }
    }
    for (const std::int64_t rows : {16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192}) {
      if (!b.RowsEnabled(rows)) continue;
      const auto r64 = static_cast<std::uint64_t>(rows);
      float* x = b.Upload(Normal(k * r64, 5));
      auto* y0 = Pointer<float>(b.Allocate(n * r64 * 4));
      auto* y1 = Pointer<float>(b.Allocate(n * r64 * 4));
      const std::uint64_t scratch_bytes = decode::Fp8GemmScratch(k, n, r64);
      void* scratch = Pointer<void>(b.Allocate(scratch_bytes));
      const auto arm = [&](bool gemm) {
        float* y = gemm ? y1 : y0;
        return b.Ours([&, gemm, y](void* stream, std::size_t r) -> Status {
          const decode::Product p{.weight = {.format = f, .parts = parts[r % kCopies]},
                                  .outputs = n,
                                  .x = x,
                                  .rows = r64,
                                  .x_stride = k,
                                  .y = y,
                                  .y_stride = n,
                                  .scratch = scratch,
                                  .scratch_bytes = scratch_bytes};
          return gemm ? decode::RunFp8Gemm(p, stream)
                      : decode::RunMatrix(p, decode::MatrixPath::kMma, stream);
        });
      };
      // W8A8 against the W8A16 tiles: E4M3 input rounding, a few percent RMS.
      b.Report("fp8_gemm", std::format("{} K{} N{}", s.name, s.k, s.n), rows,
               {"llmp.decode.matrix.fp8_scaled.split", "llmp.decode.fp8_gemm.fp8_scaled.split"},
               {arm(false), arm(true)}, y0, y1, static_cast<std::size_t>(n * r64), 0.08);
    }
  }
}

// XM5: the block-FP8 GEMM's two CUTLASS tiles (fp8_gemm.h tile_m: 64, the
// ping-pong tile, against 128, the cooperative one), plain and with the
// epilogue residual (--residual on), on Fp8Gemm's shapes and rows 16 to 8192
// (--rows one); with --swizzle on, CUTLASS's tile swizzle 1 (none), 2, 4 and 8
// at the measured tile instead; with --confirm on, the measured choice
// (tile and swizzle 0) against the fixed rule it replaced (64 rows up to 256,
// swizzle 8 once N x K exceeds the L2). Enough weight copies rotate through each timed batch to
// stream the weight from DRAM (at least 256 MiB of codes), as a model's
// layers do; the input is quantized inside each call, as served.
void Fp8Tiles(Bench& b, std::string_view only, bool residual_form, bool swizzles, bool confirm) {
  struct Shape {
    std::string_view name;
    std::int64_t k, n;
  };
  constexpr std::array<Shape, 14> kShapes = {{{"qwen27.q_proj", 5120, 12288},
                                              {"qwen27.kv_proj", 5120, 1024},
                                              {"qwen27.o_proj", 6144, 5120},
                                              {"qwen27.gdn_qkv", 5120, 10240},
                                              {"qwen27.gdn_z", 5120, 6144},
                                              {"qwen27.gate_proj", 5120, 17408},
                                              {"qwen27.down_proj", 17408, 5120},
                                              {"mimo.q_proj", 4096, 8192},
                                              {"mimo.o_proj", 8192, 4096},
                                              {"mimo.shared_up", 4096, 2048},
                                              {"dsv3.q_b_proj", 1536, 24576},
                                              {"dsv3.o_proj", 16384, 7168},
                                              {"dsv3.gate_proj", 7168, 18432},
                                              {"dsv3.down_proj", 18432, 7168}}};
  std::mt19937 rng(23);
  for (const Shape& s : kShapes) {
    if (!only.empty() && !s.name.starts_with(only)) continue;
    const auto k = static_cast<std::uint64_t>(s.k), n = static_cast<std::uint64_t>(s.n);
    format::TensorFormat f = Format(Encoding::kFp8Scaled, Layout::kSplit, s.k, s.n);
    f.params = format::EncodingParams{.block_rows = 128, .block_cols = 128};
    f.params.fp8_inputs = true;
    const std::size_t copies = std::max<std::size_t>(2, ((256ULL << 20) + k * n - 1) / (k * n));
    std::vector<std::vector<decode::DevicePart>> parts;
    for (std::size_t c = 0; c < copies; ++c) {
      auto& sp = parts.emplace_back();
      for (const auto& e : format::PartsOf(f).value().parts()) {
        std::vector<std::uint8_t> bytes(e.bytes);
        if (e.role == PartRole::kBlockScales) {
          for (std::size_t j = 0; j + 3 < bytes.size(); j += 4) {
            const float v = 1e-3F * static_cast<float>(1 + (rng() % 64));
            std::memcpy(bytes.data() + j, &v, 4);
          }
        } else {
          for (auto& v : bytes) {
            v = static_cast<std::uint8_t>(rng());
            if ((v & 0x7FU) == 0x7FU) v = static_cast<std::uint8_t>(v & 0xFEU);  // not NaN
          }
        }
        sp.push_back({.role = e.role, .address = b.Upload(bytes), .bytes = e.bytes});
      }
    }
    for (const std::int64_t rows : {16,  32,  64,  96,  128, 192,  256,  288,  320,  352,  384,
                                    512, 768, 832, 896, 960, 1024, 1088, 1536, 2048, 4096, 8192}) {
      // The rows between the first screen's (XM5's confirmation): only by --rows.
      const bool between =
          rows == 288 || rows == 352 || (rows > 768 && rows < 1536 && rows != 1024);
      if (!b.RowsEnabled(rows) || (between && !b.RowsExact(rows))) continue;
      const auto r64 = static_cast<std::uint64_t>(rows);
      float* x = b.Upload(Normal(k * r64, 5));
      float* residual = residual_form ? b.Upload(Normal(n * r64, 3)) : nullptr;
      auto* y0 = Pointer<float>(b.Allocate(n * r64 * 4));
      auto* y1 = Pointer<float>(b.Allocate(n * r64 * 4));
      const std::uint64_t scratch_bytes = decode::Fp8GemmScratch(k, n, r64, residual_form);
      void* scratch = Pointer<void>(b.Allocate(scratch_bytes));
      const auto arm = [&](std::uint32_t tile, std::uint32_t swizzle, float* y) {
        return b.Ours([&, tile, swizzle, y](void* stream, std::size_t r) -> Status {
          decode::Product p{.weight = {.format = f, .parts = parts[r % copies]},
                            .outputs = n,
                            .x = x,
                            .rows = r64,
                            .x_stride = k,
                            .y = y,
                            .y_stride = n,
                            .scratch = scratch,
                            .scratch_bytes = scratch_bytes};
          p.gemm_tile = tile;
          p.gemm_swizzle = swizzle;
          if (residual != nullptr) {
            p.c = residual;
            p.c_stride = n;
          }
          return decode::RunFp8Gemm(p, stream);
        });
      };
      const std::string label = std::format("{} K{} N{}", s.name, s.k, s.n);
      if (confirm) {
        int device = 0, l2 = 0;
        Cuda(cudaGetDevice(&device), "device");
        Cuda(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device), "L2 size");
        const std::uint32_t old_tile = rows > 256 ? 128 : 64;
        const std::uint32_t old_swizzle = n * k > static_cast<std::uint64_t>(l2) ? 8 : 1;
        const int tile =
            decode::fp8::TileRows(static_cast<int>(rows), static_cast<int>(n), static_cast<int>(k));
        b.Report(residual_form ? "fp8_confirm_add" : "fp8_confirm", label, rows,
                 {std::format("fixed tile {} swizzle {}", old_tile, old_swizzle),
                  std::format("measured (tile {})", tile)},
                 {arm(old_tile, old_swizzle, y0), arm(0, 0, y1)}, y0, y1,
                 static_cast<std::size_t>(n * r64), 1e-6);
      } else if (swizzles) {
        b.Report(residual_form ? "fp8_swizzle_add" : "fp8_swizzle", label, rows,
                 {"swizzle 1", "swizzle 2", "swizzle 4", "swizzle 8"},
                 {arm(0, 1, y0), arm(0, 2, y1), arm(0, 4, y1), arm(0, 8, y1)}, y0, y1,
                 static_cast<std::size_t>(n * r64), 1e-6);
      } else {
        b.Report(residual_form ? "fp8_tiles_add" : "fp8_tiles", label, rows,
                 {"fp8_gemm tile 64 (ping-pong)", "fp8_gemm tile 128 (cooperative)"},
                 {arm(64, 0, y0), arm(128, 0, y1)}, y0, y1, static_cast<std::size_t>(n * r64),
                 1e-6);
      }
    }
  }
}

// XM4: the block-FP8 GEMM's fused forms against the separate operations the
// plan ran before (GGML's ggml.swiglu into F32, the GEMM with its own input
// quantization, GGML's ggml.add): a SwiGLU into a product with its residual
// add (fp8_glu_gemm) and a product with its residual add (fp8_gemm_add), on
// Qwen3.8-27B's down and o projections and MiMo-V2.6's and DeepSeek V3's,
// rows 32 to 8192 (--rows one), 2 weight copies each. Both arms write the
// same bits (fp8_glu_gpu_test); the check here is a 1e-6 relative RMS.
void Fp8Fused(Bench& b, std::string_view only) {
  struct Shape {
    std::string_view name;
    std::int64_t k, n;
    bool glu;
  };
  constexpr std::array<Shape, 6> kShapes = {{{"qwen27.down_proj+glu+add", 17408, 5120, true},
                                             {"mimo.shared_down+glu+add", 2048, 4096, true},
                                             {"dsv3.down_proj+glu+add", 18432, 7168, true},
                                             {"qwen27.o_proj+add", 6144, 5120, false},
                                             {"mimo.o_proj+add", 8192, 4096, false},
                                             {"dsv3.o_proj+add", 16384, 7168, false}}};
  constexpr std::size_t kCopies = 2;
  std::mt19937 rng(19);
  for (const Shape& s : kShapes) {
    if (!only.empty() && !s.name.starts_with(only)) continue;
    const auto k = static_cast<std::uint64_t>(s.k), n = static_cast<std::uint64_t>(s.n);
    format::TensorFormat f = Format(Encoding::kFp8Scaled, Layout::kSplit, s.k, s.n);
    f.params = format::EncodingParams{.block_rows = 128, .block_cols = 128};
    f.params.fp8_inputs = true;
    std::vector<std::vector<decode::DevicePart>> parts;
    for (std::size_t c = 0; c < kCopies; ++c) {
      auto& sp = parts.emplace_back();
      for (const auto& e : format::PartsOf(f).value().parts()) {
        std::vector<std::uint8_t> bytes(e.bytes);
        if (e.role == PartRole::kBlockScales) {
          for (std::size_t j = 0; j + 3 < bytes.size(); j += 4) {
            const float v = 1e-3F * static_cast<float>(1 + (rng() % 64));
            std::memcpy(bytes.data() + j, &v, 4);
          }
        } else {
          for (auto& v : bytes) {
            v = static_cast<std::uint8_t>(rng());
            if ((v & 0x7FU) == 0x7FU) v = static_cast<std::uint8_t>(v & 0xFEU);  // not NaN
          }
        }
        sp.push_back({.role = e.role, .address = b.Upload(bytes), .bytes = e.bytes});
      }
    }
    for (const std::int64_t rows : {32, 64, 128, 256, 512, 1024, 2048, 4096, 8192}) {
      if (!b.RowsEnabled(rows)) continue;
      const auto r64 = static_cast<std::uint64_t>(rows);
      float* gate = b.Upload(Normal(k * r64, 3));
      float* up = b.Upload(Normal(k * r64, 3));
      float* residual = b.Upload(Normal(n * r64, 3));
      auto* glu = Pointer<float>(b.Allocate(k * r64 * 4));
      auto* y_sep = Pointer<float>(b.Allocate(n * r64 * 4));
      auto* y_sum = Pointer<float>(b.Allocate(n * r64 * 4));
      auto* y_fused = Pointer<float>(b.Allocate(n * r64 * 4));
      const std::uint64_t scratch_bytes = decode::Fp8GemmScratch(k, n, r64, true);
      void* scratch = Pointer<void>(b.Allocate(scratch_bytes));
      const auto product = [&](bool fused) {
        return b.Ours([&, fused](void* stream, std::size_t r) -> Status {
          decode::Product p{.weight = {.format = f, .parts = parts[r % kCopies]},
                            .outputs = n,
                            .x = s.glu && !fused ? glu : gate,
                            .rows = r64,
                            .x_stride = k,
                            .y = fused ? y_fused : y_sep,
                            .y_stride = n,
                            .scratch = scratch,
                            .scratch_bytes = scratch_bytes};
          if (fused) {
            if (s.glu) {
              p.up = up;
              p.up_stride = k;
              p.glu = {.kind = llmp::ir::GluKind::kSwiGlu};
            }
            p.c = residual;
            p.c_stride = n;
          }
          return decode::RunFp8Gemm(p, stream);
        });
      };
      ggml_tensor* add =
          ggml_add(b.c(), b.Leaf(ggml_new_tensor_2d(b.c(), GGML_TYPE_F32, s.n, rows), y_sep),
                   b.Leaf(ggml_new_tensor_2d(b.c(), GGML_TYPE_F32, s.n, rows), residual));
      b.Leaf(add, y_sum);
      const Bench::Replay add_run = b.Nodes({{add, "ggml.add"}});
      const Bench::Replay gemm_run = product(false);
      Bench::Replay separate;
      if (s.glu) {
        ggml_tensor* g = ggml_swiglu_split(
            b.c(), b.Leaf(ggml_new_tensor_2d(b.c(), GGML_TYPE_F32, s.k, rows), gate),
            b.Leaf(ggml_new_tensor_2d(b.c(), GGML_TYPE_F32, s.k, rows), up));
        b.Leaf(g, glu);
        const Bench::Replay glu_run = b.Nodes({{g, "ggml.swiglu"}});
        separate = [glu_run, gemm_run, add_run] {
          glu_run();
          gemm_run();
          add_run();
        };
      } else {
        separate = [gemm_run, add_run] {
          gemm_run();
          add_run();
        };
      }
      b.Report(
          "fp8_fused", std::format("{} K{} N{}", s.name, s.k, s.n), rows,
          {s.glu ? "ggml.swiglu+llmp.decode.fp8_gemm+ggml.add" : "llmp.decode.fp8_gemm+ggml.add",
           s.glu ? "llmp.decode.fp8_glu_gemm (residual)" : "llmp.decode.fp8_gemm_add"},
          {separate, product(true)}, y_sum, y_fused, static_cast<std::size_t>(n * r64), 1e-6);
    }
  }
}

// NV4P: declared-W4A4 NVFP4 products from 4 rows (llmp.decode.fp4_gemm
// and its fused forms against llmp.nvfp4.gemm.cutlass and the plan before):
// a SwiGLU into a product with its residual add (fp4_glu_gemm) and a product
// with its residual add (fp4_gemm_add) against GGML's ggml.swiglu, the
// CUTLASS GEMM and ggml.add; and the plain fp4_gemm against the CUTLASS
// GEMM. Qwen3.8-27B's and Llama 3.3 70B's down and o projections, 2 weight
// copies each, scale atoms. Every arm writes the same bits (fp4_gemm_gpu_test);
// the check here is a 1e-6 relative RMS. kFp4AddMinRows comes from these cells.
void Fp4Fused(Bench& b, std::string_view only) {
  struct Shape {
    std::string_view name;
    std::int64_t k, n;
    bool glu;
  };
  constexpr std::array<Shape, 6> kShapes = {{{"qwen27.down_proj+glu+add", 17408, 5120, true},
                                             {"llama70.down_proj+glu+add", 28672, 8192, true},
                                             {"qwen27.o_proj+add", 6144, 5120, false},
                                             {"llama70.o_proj+add", 8192, 8192, false},
                                             {"qwen27.gate_proj", 5120, 17408, false},
                                             {"llama70.q_proj", 8192, 8192, false}}};
  constexpr std::size_t kCopies = 2;
  std::mt19937 rng(23);
  for (const Shape& s : kShapes) {
    if (!only.empty() && !s.name.starts_with(only)) continue;
    const auto k = static_cast<std::uint64_t>(s.k), n = static_cast<std::uint64_t>(s.n);
    format::TensorFormat f = Format(Encoding::kNvfp4, Layout::kScaleAtoms, s.k, s.n);
    f.params.tensor_scale = true;
    f.params.fp4_inputs = true;
    struct Copy {
      std::vector<decode::DevicePart> parts;
      std::uint64_t codes = 0, scales = 0, ts = 0;
    };
    std::vector<Copy> w(kCopies);
    // The copies hold the same bytes, so the arms' outputs compare.
    std::vector<std::vector<std::uint8_t>> contents;
    for (const auto& e : format::PartsOf(f).value().parts()) {
      std::vector<std::uint8_t> bytes(e.bytes);
      if (e.role == PartRole::kTensorScale) {
        const float v = 1.0F / 64.0F;
        std::memcpy(bytes.data(), &v, 4);
      } else if (e.role == PartRole::kBlockScales) {
        for (auto& v : bytes) v = static_cast<std::uint8_t>(0x28 + (rng() % 0x20));  // E4M3
      } else {
        for (auto& v : bytes) v = static_cast<std::uint8_t>(rng());
      }
      contents.push_back(std::move(bytes));
    }
    for (Copy& c : w) {
      std::size_t part = 0;
      for (const auto& e : format::PartsOf(f).value().parts()) {
        const void* address = b.Upload(contents[part++]);
        c.parts.push_back({.role = e.role, .address = address, .bytes = e.bytes});
        const auto a = reinterpret_cast<std::uintptr_t>(address);
        (e.role == PartRole::kTensorScale   ? c.ts
         : e.role == PartRole::kBlockScales ? c.scales
                                            : c.codes) = a;
      }
    }
    for (const std::int64_t rows : {4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192}) {
      if (!b.RowsEnabled(rows)) continue;
      const auto r64 = static_cast<std::uint64_t>(rows);
      float* gate = b.Upload(Normal(k * r64, 3));
      float* up = b.Upload(Normal(k * r64, 3));
      float* residual = b.Upload(Normal(n * r64, 3));
      auto* glu = Pointer<float>(b.Allocate(k * r64 * 4));
      auto* y_sep = Pointer<float>(b.Allocate(n * r64 * 4));
      auto* y_sum = Pointer<float>(b.Allocate(n * r64 * 4));
      auto* y_fused = Pointer<float>(b.Allocate(n * r64 * 4));
      auto* y_plain = Pointer<float>(b.Allocate(n * r64 * 4));
      const std::uint64_t scratch_bytes = decode::Fp4GemmScratch(k, n, r64, true);
      void* scratch = Pointer<void>(b.Allocate(scratch_bytes));
      const bool fusable = s.glu || s.name.find("+add") != std::string_view::npos;
      const auto ours = [&](bool fused, bool plain_arm) {
        return b.Ours([&, fused, plain_arm](void* stream, std::size_t r) -> Status {
          decode::Product p{.weight = {.format = f, .parts = w[r % kCopies].parts},
                            .outputs = n,
                            .x = s.glu && !fused && !plain_arm ? glu : gate,
                            .rows = r64,
                            .x_stride = k,
                            .y = plain_arm ? y_plain
                                 : fused   ? y_fused
                                           : y_sep,
                            .y_stride = n,
                            .scratch = scratch,
                            .scratch_bytes = scratch_bytes};
          if (fused) {
            if (s.glu) {
              p.up = up;
              p.up_stride = k;
              p.glu = {.kind = llmp::ir::GluKind::kSwiGlu};
            }
            p.c = residual;
            p.c_stride = n;
          }
          return decode::RunFp4Gemm(p, stream);
        });
      };
      // The main chain's GEMM: llmp.nvfp4.gemm.cutlass over the same atoms,
      // launch r over weight copy r mod kCopies as ours (one plan a copy:
      // a single copy would stay in L2 where ours would not).
      const auto cutlass = [&](float* to, const float* x) {
        std::vector<std::pair<ggml_tensor*, std::string_view>> nodes;
        for (const Copy& c : w) {
          ggml_tensor* xt = b.Leaf(ggml_new_tensor_2d(b.c(), GGML_TYPE_F32, s.k, rows), x);
          ggml_tensor* codes =
              b.Leaf(ggml_new_tensor_1d(b.c(), GGML_TYPE_I8, static_cast<std::int64_t>(k / 2 * n)),
                     c.codes);
          ggml_tensor* scales =
              b.Leaf(ggml_new_tensor_1d(b.c(), GGML_TYPE_I8,
                                        static_cast<std::int64_t>(fp4::PaddedRows(n) * (k / 16))),
                     c.scales);
          ggml_tensor* ts = b.Leaf(ggml_new_tensor_1d(b.c(), GGML_TYPE_F32, 1), c.ts);
          ggml_tensor* g = kg::Nvfp4Gemm(b.c(), xt, codes, scales, ts, s.n, true);
          b.Leaf(g, to);
          if (auto checked = kg::CheckNvfp4Gemm(g); !checked) Die(checked.error().detail);
          nodes.emplace_back(g, kg::kNvfp4GemmName);
        }
        return b.Nodes(nodes);
      };
      const Bench::Replay gemm_run = cutlass(y_sep, s.glu ? glu : gate);
      // Both plain arms read the same input (gate) into their own outputs.
      b.Report("fp4_fused", std::format("{} K{} N{} plain", s.name, s.k, s.n), rows,
               {"llmp.nvfp4.gemm.cutlass", "llmp.decode.fp4_gemm"},
               {cutlass(y_sep, gate), ours(false, true)}, y_sep, y_plain,
               static_cast<std::size_t>(n * r64), 1e-6);
      if (!fusable) continue;
      ggml_tensor* add =
          ggml_add(b.c(), b.Leaf(ggml_new_tensor_2d(b.c(), GGML_TYPE_F32, s.n, rows), y_sep),
                   b.Leaf(ggml_new_tensor_2d(b.c(), GGML_TYPE_F32, s.n, rows), residual));
      b.Leaf(add, y_sum);
      const Bench::Replay add_run = b.Nodes({{add, "ggml.add"}});
      Bench::Replay separate;
      if (s.glu) {
        ggml_tensor* g = ggml_swiglu_split(
            b.c(), b.Leaf(ggml_new_tensor_2d(b.c(), GGML_TYPE_F32, s.k, rows), gate),
            b.Leaf(ggml_new_tensor_2d(b.c(), GGML_TYPE_F32, s.k, rows), up));
        b.Leaf(g, glu);
        const Bench::Replay glu_run = b.Nodes({{g, "ggml.swiglu"}});
        separate = [glu_run, gemm_run, add_run] {
          glu_run();
          gemm_run();
          add_run();
        };
      } else {
        separate = [gemm_run, add_run] {
          gemm_run();
          add_run();
        };
      }
      b.Report("fp4_fused", std::format("{} K{} N{}", s.name, s.k, s.n), rows,
               {s.glu ? "ggml.swiglu+llmp.nvfp4.gemm.cutlass+ggml.add"
                      : "llmp.nvfp4.gemm.cutlass+ggml.add",
                s.glu ? "llmp.decode.fp4_glu_gemm (residual)" : "llmp.decode.fp4_gemm_add"},
               {separate, ours(true, false)}, y_sum, y_fused, static_cast<std::size_t>(n * r64),
               1e-6);
    }
  }
}

// NV4P diagnosis: the two units' CUTLASS GEMMs (kernels/ggml/nvfp4_cutlass.cu
// Run, what llmp.nvfp4.gemm.cutlass launches, and kernels/decode/fp4_gemm.cu
// Run) over the same quantized rows, alpha and weight copies, and the decode
// unit's input quantization alone (--case fp4_parts). Outputs of the two
// GEMMs compared (relative RMS 0).
void Fp4Parts(Bench& b) {
  struct Shape {
    std::string_view name;
    std::int64_t k, n;
  };
  constexpr std::array<Shape, 3> kShapes = {{{"qwen27.down_proj", 17408, 5120},
                                             {"llama70.down_proj", 28672, 8192},
                                             {"qwen27.o_proj", 6144, 5120}}};
  constexpr std::size_t kCopies = 2;
  std::mt19937 rng(31);
  int sms = 0;
  Cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), "sms");
  for (const Shape& s : kShapes) {
    const auto k = static_cast<std::uint64_t>(s.k), n = static_cast<std::uint64_t>(s.n);
    std::vector<const void*> codes, atoms;
    for (std::size_t c = 0; c < kCopies; ++c) {
      std::vector<std::uint8_t> w(k / 2 * n), sc(fp4::PaddedRows(n) * (k / 16));
      for (auto& v : w) v = static_cast<std::uint8_t>(rng());
      for (auto& v : sc) v = static_cast<std::uint8_t>(0x28 + (rng() % 0x20));
      codes.push_back(b.Upload(w));
      atoms.push_back(b.Upload(sc));
    }
    const float* ts = b.Upload(std::vector<float>{1.0F / 64.0F});
    for (const std::int64_t rows : {256, 1024, 2048, 8192}) {
      if (!b.RowsEnabled(rows)) continue;
      const auto r64 = static_cast<std::uint64_t>(rows);
      const float* x = b.Upload(Normal(k * r64, 3));
      const fp4::RowsLayout q{.k = k, .rows = r64};
      auto* rowsb = Pointer<std::byte>(b.Allocate(q.bytes()));
      auto* qrows = Pointer<std::byte>(b.Allocate(q.bytes()));
      auto* alpha = reinterpret_cast<float*>(rowsb + q.row_scales());
      Cuda(static_cast<cudaError_t>(fp4::Quantize(x, static_cast<std::uint32_t>(r64), k,
                                                  static_cast<std::uint32_t>(k), ts, rowsb,
                                                  rowsb + q.scales(), alpha, b.native())),
           "quantize");
      Cuda(cudaStreamSynchronize(b.native()), "sync");
      std::array<float*, 2> y{};
      for (auto& out : y) out = Pointer<float>(b.Allocate(n * r64 * 4));
      kg::nvfp4::Gemm base{.m = static_cast<int>(r64),
                           .n = static_cast<int>(n),
                           .k = static_cast<int>(k),
                           .a = rowsb + q.codes(),
                           .a_scales = rowsb + q.scales(),
                           .alpha = alpha};
      void* ws0 =
          Pointer<void>(b.Allocate(std::max<std::size_t>(kg::nvfp4::Scratch(base, sms), 256)));
      const std::size_t ws1_bytes = fp4::Workspace(base.m, base.n, base.k, false);
      void* ws1 = Pointer<void>(b.Allocate(std::max<std::size_t>(ws1_bytes, 256)));
      const auto ggml_arm = b.Ours([&](void* stream, std::size_t r) -> Status {
        kg::nvfp4::Gemm g = base;
        g.b = codes[r % kCopies];
        g.b_scales = atoms[r % kCopies];
        g.d = y[0];
        g.scratch = ws0;
        if (kg::nvfp4::Run(g, sms, stream) != 0) return std::unexpected("ggml nvfp4 run");
        return Status{};
      });
      const auto decode_arm = b.Ours([&](void* stream, std::size_t r) -> Status {
        const fp4::Gemm g{.m = base.m,
                          .n = base.n,
                          .k = base.k,
                          .a = base.a,
                          .a_scales = base.a_scales,
                          .b = codes[r % kCopies],
                          .b_scales = atoms[r % kCopies],
                          .alpha = alpha,
                          .d = y[1],
                          .ldd = static_cast<std::int64_t>(n),
                          .workspace = ws1_bytes != 0 ? ws1 : nullptr};
        if (fp4::Run(g, stream) != 0) return std::unexpected("decode fp4 run");
        return Status{};
      });
      const auto quant_arm = b.Ours([&](void* stream, std::size_t) -> Status {
        if (fp4::Quantize(x, static_cast<std::uint32_t>(r64), k, static_cast<std::uint32_t>(k), ts,
                          qrows, qrows + q.scales(),
                          reinterpret_cast<float*>(qrows + q.row_scales()), stream) != 0)
          return std::unexpected("quantize");
        return Status{};
      });
      b.Report("fp4_parts", std::format("{} K{} N{}", s.name, s.k, s.n), rows,
               {"ggml nvfp4::Run", "decode fp4::Run", "decode fp4::Quantize"},
               {ggml_arm, decode_arm, quant_arm}, y[0], y[1], static_cast<std::size_t>(n * r64),
               0.0);
    }
  }
}

// NV4P: declared-W4A4 NVFP4 products of one input (shared_fp4_inputs) three
// ways: each llmp.nvfp4.gemm.cutlass (the plan before: each quantizes the
// input), each plain llmp.decode.fp4_gemm, and one prepare_fp4_rows then each
// prepared_fp4_gemm over its rows; Qwen3.8-27B's gate+up and Llama 3.3 70B's
// q+k+v and gate+up, rows 4 to 8192, 2 weight copies each (launch r over copy
// r mod 2 in every arm). The prepared arm's outputs are checked against the
// CUTLASS arm's (relative RMS 0: the same bits, fp4_gemm_gpu_test).
void Fp4Shared(Bench& b, std::string_view only) {
  struct Set {
    std::string_view name;
    std::int64_t k;
    std::vector<std::int64_t> n;
  };
  const std::array<Set, 3> kSets = {{{"qwen27.gate+up", 5120, {17408, 17408}},
                                     {"llama70.q+k+v", 8192, {8192, 1024, 1024}},
                                     {"llama70.gate+up", 8192, {28672, 28672}}}};
  constexpr std::size_t kCopies = 2;
  std::mt19937 rng(29);
  struct Copy {
    std::vector<decode::DevicePart> parts;
    std::uint64_t codes = 0, scales = 0, ts = 0;
  };
  struct Weight {
    format::TensorFormat f;
    std::vector<Copy> copies;
  };
  const auto weight = [&](std::int64_t k, std::int64_t n) {
    Weight w{.f = Format(Encoding::kNvfp4, Layout::kScaleAtoms, k, n), .copies = {}};
    w.f.params.tensor_scale = true;
    w.f.params.fp4_inputs = true;
    std::vector<std::vector<std::uint8_t>> contents;
    for (const auto& e : format::PartsOf(w.f).value().parts()) {
      std::vector<std::uint8_t> bytes(e.bytes);
      if (e.role == PartRole::kTensorScale) {
        const float v = 1.0F / 64.0F;
        std::memcpy(bytes.data(), &v, 4);
      } else if (e.role == PartRole::kBlockScales) {
        for (auto& v : bytes) v = static_cast<std::uint8_t>(0x28 + (rng() % 0x20));  // E4M3
      } else {
        for (auto& v : bytes) v = static_cast<std::uint8_t>(rng());
      }
      contents.push_back(std::move(bytes));
    }
    for (std::size_t c = 0; c < kCopies; ++c) {
      Copy& copy = w.copies.emplace_back();
      std::size_t part = 0;
      for (const auto& e : format::PartsOf(w.f).value().parts()) {
        const void* address = b.Upload(contents[part++]);
        copy.parts.push_back({.role = e.role, .address = address, .bytes = e.bytes});
        const auto a = reinterpret_cast<std::uintptr_t>(address);
        (e.role == PartRole::kTensorScale   ? copy.ts
         : e.role == PartRole::kBlockScales ? copy.scales
                                            : copy.codes) = a;
      }
    }
    return w;
  };
  for (const Set& s : kSets) {
    if (!only.empty() && !s.name.starts_with(only)) continue;
    const auto k = static_cast<std::uint64_t>(s.k);
    std::vector<Weight> ws;
    std::uint64_t sum = 0;
    std::string label;
    for (const std::int64_t n : s.n) {
      ws.push_back(weight(s.k, n));
      sum += static_cast<std::uint64_t>(n);
      label += std::format("{}{}", label.empty() ? "N" : "+", n);
    }
    for (const std::int64_t rows : {4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192}) {
      if (!b.RowsEnabled(rows)) continue;
      const auto r64 = static_cast<std::uint64_t>(rows);
      float* x = b.Upload(Normal(k * r64, 7));
      std::array<float*, 3> y{};
      for (auto& out : y) out = Pointer<float>(b.Allocate(sum * r64 * 4));
      std::uint64_t scratch_bytes = 0;
      for (const std::int64_t n : s.n) {
        const auto n64 = static_cast<std::uint64_t>(n);
        scratch_bytes = std::max({scratch_bytes, decode::Fp4GemmScratch(k, n64, r64, false),
                                  decode::Fp4GemmScratch(k, n64, r64, false, true)});
      }
      void* scratch = Pointer<void>(b.Allocate(scratch_bytes));
      const std::uint64_t payload_bytes = llmp::ir::Fp4PreparedBytes(k, r64);
      auto* payload = Pointer<std::byte>(b.Allocate(payload_bytes));
      const auto* atoms =
          reinterpret_cast<const float*>(payload + llmp::ir::Fp4PreparedScalesOffset(k, r64));
      // The CUTLASS arm: one replay a product (launch r over copy r mod 2).
      std::vector<Bench::Replay> each;
      float* to = y[0];
      for (std::size_t i = 0; i < ws.size(); ++i) {
        const auto n = static_cast<std::uint64_t>(s.n[i]);
        std::vector<std::pair<ggml_tensor*, std::string_view>> nodes;
        for (const Copy& c : ws[i].copies) {
          ggml_tensor* xt = b.Leaf(ggml_new_tensor_2d(b.c(), GGML_TYPE_F32, s.k, rows), x);
          ggml_tensor* codes =
              b.Leaf(ggml_new_tensor_1d(b.c(), GGML_TYPE_I8, static_cast<std::int64_t>(k / 2 * n)),
                     c.codes);
          ggml_tensor* sc =
              b.Leaf(ggml_new_tensor_1d(b.c(), GGML_TYPE_I8,
                                        static_cast<std::int64_t>(fp4::PaddedRows(n) * (k / 16))),
                     c.scales);
          ggml_tensor* ts = b.Leaf(ggml_new_tensor_1d(b.c(), GGML_TYPE_F32, 1), c.ts);
          ggml_tensor* g = kg::Nvfp4Gemm(b.c(), xt, codes, sc, ts, s.n[i], true);
          b.Leaf(g, to);
          if (auto checked = kg::CheckNvfp4Gemm(g); !checked) Die(checked.error().detail);
          nodes.emplace_back(g, kg::kNvfp4GemmName);
        }
        each.push_back(b.Nodes(nodes));
        to += n * r64;
      }
      const Bench::Replay cutlass = [each] {
        for (const Bench::Replay& r : each) r();
      };
      const auto ours = [&](bool prepared) {
        return b.Ours([&, prepared](void* stream, std::size_t r) -> Status {
          if (prepared) {
            if (auto ok = decode::RunFp4Prepare(x, r64, k, k, payload, payload_bytes, stream); !ok)
              return ok;
          }
          float* out = y[prepared ? 1 : 2];
          for (const Weight& w : ws) {
            const auto n = static_cast<std::uint64_t>(w.f.shape.ne[1]);
            decode::Product p{.weight = {.format = w.f, .parts = w.copies[r % kCopies].parts},
                              .outputs = n,
                              .x = x,
                              .rows = r64,
                              .x_stride = k,
                              .y = out,
                              .y_stride = n,
                              .scratch = scratch,
                              .scratch_bytes = scratch_bytes};
            if (prepared) {
              p.prepared_codes = payload;
              p.prepared_scales = atoms;
            }
            if (auto ok = decode::RunFp4Gemm(p, stream); !ok) return ok;
            out += n * r64;
          }
          return Status{};
        });
      };
      b.Report("fp4_shared", std::format("{} K{} {}", s.name, s.k, label), rows,
               {"each llmp.nvfp4.gemm.cutlass", "prepare_fp4_rows+each prepared_fp4_gemm",
                "each llmp.decode.fp4_gemm"},
               {cutlass, ours(true), ours(false)}, y[0], y[1], static_cast<std::size_t>(sum * r64),
               0.0);
    }
  }
}

// XM1: block-FP8 products of one input (Qwen3.8-27B's sibling sets, K 5120)
// three ways: each product quantizing the input itself (the plan before
// XM1), one prepare_fp8_rows and each product over its rows (the shared
// quantization), and one GEMM over the weights concatenated (lever B, an
// import relayout: timing only, its outputs not compared). Rows 32 to 4096
// (--rows one), 2 weight copies each. The first two write the same bits
// (fp8_glu_gpu_test); the check here is all products' relative RMS, 0.
void Fp8Shared(Bench& b, std::string_view only) {
  struct Set {
    std::string_view name;
    std::vector<std::int64_t> n;
  };
  const std::array<Set, 3> kSets = {{{"qwen27.gdn_qkv+z", {10240, 6144}},
                                     {"qwen27.q+k+v", {12288, 1024, 1024}},
                                     {"qwen27.gate+up", {17408, 17408}}}};
  constexpr std::int64_t kK = 5120;
  constexpr std::size_t kCopies = 2;
  std::mt19937 rng(23);
  const auto weight = [&](std::int64_t n) {
    format::TensorFormat f = Format(Encoding::kFp8Scaled, Layout::kSplit, kK, n);
    f.params = format::EncodingParams{.block_rows = 128, .block_cols = 128};
    f.params.fp8_inputs = true;
    std::vector<std::vector<decode::DevicePart>> parts;
    for (std::size_t c = 0; c < kCopies; ++c) {
      auto& sp = parts.emplace_back();
      for (const auto& e : format::PartsOf(f).value().parts()) {
        std::vector<std::uint8_t> bytes(e.bytes);
        if (e.role == PartRole::kBlockScales) {
          for (std::size_t j = 0; j + 3 < bytes.size(); j += 4) {
            const float v = 1e-3F * static_cast<float>(1 + (rng() % 64));
            std::memcpy(bytes.data() + j, &v, 4);
          }
        } else {
          for (auto& v : bytes) {
            v = static_cast<std::uint8_t>(rng());
            if ((v & 0x7FU) == 0x7FU) v = static_cast<std::uint8_t>(v & 0xFEU);  // not NaN
          }
        }
        sp.push_back({.role = e.role, .address = b.Upload(bytes), .bytes = e.bytes});
      }
    }
    return std::pair{f, parts};
  };
  const auto k = static_cast<std::uint64_t>(kK);
  for (const Set& s : kSets) {
    if (!only.empty() && !s.name.starts_with(only)) continue;
    std::vector<std::pair<format::TensorFormat, std::vector<std::vector<decode::DevicePart>>>> ws;
    std::int64_t total = 0;
    std::string label;
    for (const std::int64_t n : s.n) {
      ws.push_back(weight(n));
      total += n;
      label += std::format("{}{}", label.empty() ? "N" : "+", n);
    }
    const auto concatenated = weight(total);
    for (const std::int64_t rows : {32, 64, 128, 256, 512, 1024, 2048, 4096}) {
      if (!b.RowsEnabled(rows)) continue;
      const auto r64 = static_cast<std::uint64_t>(rows);
      const auto sum = static_cast<std::uint64_t>(total);
      float* x = b.Upload(Normal(k * r64, 7));
      // Each arm its own outputs, one after another per product.
      std::array<float*, 3> y{};
      for (auto& out : y) out = Pointer<float>(b.Allocate(sum * r64 * 4));
      std::uint64_t scratch_bytes = decode::Fp8GemmScratch(k, sum, r64);
      for (const std::int64_t n : s.n)
        scratch_bytes =
            std::max(scratch_bytes, decode::Fp8GemmScratch(k, static_cast<std::uint64_t>(n), r64));
      void* scratch = Pointer<void>(b.Allocate(scratch_bytes));
      const std::uint64_t payload_bytes = llmp::ir::Fp8PreparedBytes(k, r64);
      auto* payload = Pointer<std::byte>(b.Allocate(payload_bytes));
      const auto* scales =
          reinterpret_cast<const float*>(payload + llmp::ir::Fp8PreparedScalesOffset(k, r64));
      const auto arm = [&](int form) {
        return b.Ours([&, form](void* stream, std::size_t r) -> Status {
          if (form == 2) {
            const decode::Product p{
                .weight = {.format = concatenated.first, .parts = concatenated.second[r % kCopies]},
                .outputs = sum,
                .x = x,
                .rows = r64,
                .x_stride = k,
                .y = y[2],
                .y_stride = sum,
                .scratch = scratch,
                .scratch_bytes = scratch_bytes};
            return decode::RunFp8Gemm(p, stream);
          }
          if (form == 1) {
            if (auto ok = decode::RunFp8Prepare(x, r64, k, k, payload, payload_bytes, stream); !ok)
              return ok;
          }
          float* out = y[static_cast<std::size_t>(form)];
          for (const auto& [f, parts] : ws) {
            const auto n = static_cast<std::uint64_t>(f.shape.ne[1]);
            decode::Product p{.weight = {.format = f, .parts = parts[r % kCopies]},
                              .outputs = n,
                              .x = x,
                              .rows = r64,
                              .x_stride = k,
                              .y = out,
                              .y_stride = n,
                              .scratch = scratch,
                              .scratch_bytes = scratch_bytes};
            if (form == 1) {
              p.prepared_codes = payload;
              p.prepared_scales = scales;
            }
            if (auto ok = decode::RunFp8Gemm(p, stream); !ok) return ok;
            out += n * r64;
          }
          return Status{};
        });
      };
      b.Report("fp8_shared", std::format("{} K{} {}", s.name, kK, label), rows,
               {"each llmp.decode.fp8_gemm", "prepare_fp8_rows+each prepared_fp8_gemm",
                std::format("one llmp.decode.fp8_gemm N{} (concatenated)", total)},
               {arm(0), arm(1), arm(2)}, y[0], y[1], static_cast<std::size_t>(sum * r64), 0.0);
    }
  }
}

// F11-2b: the affine decode products (vector and vector_glu, 1 to 16 rows)
// on Llama 3.3 70B's and Qwen3.8 27B's linears, in AWQ's format (4-bit,
// group 128, F16 scales, zero points, F16 activations), GPTQ's (the same
// with BF16 activations) and MLX's (group 64, BF16 scales and biases). Each
// weight rotates over copies of at least 64 MiB together, so L2 holds none;
// the vector arm's output is checked against matrix_fma's (F32). Each
// line's "bytes" is the weight bytes a launch reads (codes, scales, zeros
// or biases).
void AffineDecode(Bench& b, std::string_view only, bool splits, bool inputs) {
  struct Shape {
    std::string_view name;
    std::int64_t k, n;
    bool glu;
  };
  // small.*: below the tensor-core form's default size (README).
  // sweep.*: the size rule's crossover zone on 48 to 80 SMs (DevThresh), codes
  // from 1.5 to 8 MiB at N 1,024 and 2,048, and two GLUs.
  constexpr std::array<Shape, 34> kShapes = {{{"small.k512", 512, 1024, false},
                                              {"small.k1024", 1024, 1024, false},
                                              {"small.k2048", 2048, 1024, false},
                                              {"small.k2560n256", 2560, 256, false},
                                              {"small.k2560n512", 2560, 512, false},
                                              {"small.k5120n512", 5120, 512, false},
                                              {"llama.q_proj", 8192, 8192, false},
                                              {"llama.v_proj", 8192, 1024, false},
                                              {"llama.gate_up", 8192, 28672, true},
                                              {"llama.down_proj", 28672, 8192, false},
                                              {"qwen27.q_proj", 5120, 12288, false},
                                              {"qwen27.v_proj", 5120, 1024, false},
                                              {"qwen27.o_proj", 6144, 5120, false},
                                              {"qwen27.gate_up", 5120, 17408, true},
                                              {"qwen27.down_proj", 17408, 5120, false},
                                              // Qwen3.8 Flash Next's dense linears above
                                              // the size rule (MLX groups of 32).
                                              {"q38.q_proj", 2560, 12288, false},
                                              {"q38.in_proj_qkvz", 2560, 16384, false},
                                              {"q38.o_proj", 6144, 2560, false},
                                              {"sweep.k2560n2048", 2560, 2048, false},
                                              {"sweep.k3072n1024", 3072, 1024, false},
                                              {"sweep.k4096n1024", 4096, 1024, false},
                                              {"sweep.k6144n1024", 6144, 1024, false},
                                              {"sweep.k10240n1024", 10240, 1024, false},
                                              {"sweep.k10240n2560", 10240, 2560, false},
                                              {"sweep.k12288n1024", 12288, 1024, false},
                                              {"sweep.k16384n1024", 16384, 1024, false},
                                              {"sweep.k2048n2048", 2048, 2048, false},
                                              {"sweep.k3072n2048", 3072, 2048, false},
                                              {"sweep.k4096n2048", 4096, 2048, false},
                                              {"sweep.k5120n2048", 5120, 2048, false},
                                              {"sweep.k6144n2048", 6144, 2048, false},
                                              {"sweep.glu.k2048n2048", 2048, 2048, true},
                                              {"sweep.glu.k2048n3072", 2048, 3072, true},
                                              {"sweep.glu.k2560n10240", 2560, 10240, true}}};
  struct Fmt {
    std::string_view name;
    format::EncodingParams params;
    Layout layout = Layout::kSplit;
  };
  // gptq.ao / ct32.ao: act-order forms (D-133's permuted_split, a random input
  // order a weight), whose GLU reads two gathered inputs (F11-2d).
  const std::array<Fmt, 7> formats = {
      {{"awq",
        {.bits = 4,
         .group = 128,
         .scale = format::AffineScale::kF16,
         .zero_point = true,
         .f16_activations = true}},
       {"gptq", {.bits = 4, .group = 128, .scale = format::AffineScale::kF16, .zero_point = true}},
       {"mlx", {.bits = 4, .group = 64, .scale = format::AffineScale::kBF16}},
       {"mlx32", {.bits = 4, .group = 32, .scale = format::AffineScale::kBF16}},
       {"gptq.ao",
        {.bits = 4, .group = 128, .scale = format::AffineScale::kF16, .zero_point = true},
        Layout::kPermutedSplit},
       {"ct32", {.bits = 4, .group = 32, .scale = format::AffineScale::kBF16, .zero_point = true}},
       {"ct32.ao",
        {.bits = 4, .group = 32, .scale = format::AffineScale::kBF16, .zero_point = true},
        Layout::kPermutedSplit}}};
  std::mt19937 rng(17);
  for (const Fmt& fm : formats) {
    for (const Shape& s : kShapes) {
      if (!only.empty() && !s.name.starts_with(only) && fm.name != only) continue;
      const auto k = static_cast<std::uint64_t>(s.k), n = static_cast<std::uint64_t>(s.n);
      format::TensorFormat f = Format(Encoding::kAffine, fm.layout, s.k, s.n);
      f.params = fm.params;
      std::uint64_t bytes = 0;
      for (const auto& e : format::PartsOf(f).value().parts()) bytes += e.bytes;
      const std::size_t copies = std::max<std::size_t>(
          2, static_cast<std::size_t>(((std::uint64_t{64} << 20U) + bytes - 1) / bytes));
      const auto upload = [&] {
        std::vector<std::vector<decode::DevicePart>> parts;
        for (std::size_t c = 0; c < copies; ++c) {
          auto& sp = parts.emplace_back();
          for (const auto& e : format::PartsOf(f).value().parts()) {
            std::vector<std::uint8_t> v(e.bytes);
            if (e.role == PartRole::kInputOrder) {  // a permutation of K a matrix
              std::vector<std::uint32_t> order(static_cast<std::size_t>(k));
              for (std::size_t m = 0; m < v.size() / (order.size() * 4); ++m) {
                std::iota(order.begin(), order.end(), 0U);
                std::shuffle(order.begin(), order.end(), rng);
                std::memcpy(v.data() + (m * order.size() * 4), order.data(), order.size() * 4);
              }
            } else if (e.role == PartRole::kBlockScales ||
                       (e.role == PartRole::kBiases && !fm.params.zero_point)) {
              for (std::size_t j = 0; j + 1 < v.size(); j += 2) {
                const bool bf16 = fm.params.scale == format::AffineScale::kBF16;
                auto h = static_cast<std::uint16_t>((bf16 ? 0x3A00U : 0x2000U) + (rng() % 0x0100U));
                if (e.role == PartRole::kBiases) h |= 0x8000U;  // negative biases
                std::memcpy(v.data() + j, &h, 2);
              }
            } else {
              for (auto& x : v) x = static_cast<std::uint8_t>(rng());
            }
            sp.push_back({.role = e.role, .address = b.Upload(v), .bytes = e.bytes});
          }
        }
        return parts;
      };
      const auto gate = upload();
      const auto up = s.glu ? upload() : gate;
      for (const std::int64_t rows : {1, 2, 3, 4, 5, 6, 7, 8, 16}) {
        if (!b.RowsEnabled(rows)) continue;
        const auto r64 = static_cast<std::uint64_t>(rows);
        float* x = b.Upload(Normal(k * r64, 5));
        auto* y0 = Pointer<float>(b.Allocate(n * r64 * 4));
        auto* y1 = Pointer<float>(b.Allocate(n * r64 * 4));
        // The scratch production gives the products (F11-2d's prepared input).
        const std::uint64_t scratch_bytes = decode::AffineVectorScratch(f, k, r64, s.glu);
        void* scratch = scratch_bytes != 0 ? Pointer<void>(b.Allocate(scratch_bytes)) : nullptr;
        const auto product = [&](float* y, std::size_t r) {
          return decode::Product{.weight = {.format = f, .parts = gate[r % copies]},
                                 .outputs = n,
                                 .x = x,
                                 .rows = r64,
                                 .x_stride = k,
                                 .y = y,
                                 .y_stride = n};
        };
        const std::string shape =
            std::format("{} K{} N{} bytes {}", s.name, s.k, s.n, bytes * (s.glu ? 2U : 1U));
        // The F32 vector kernel (the baseline), the tensor-core form at every
        // shape, and the shape's own choice (production), each checked
        // against the F32 kernel's outputs.
        const auto run = [&](void* stream, float* y, std::size_t r, decode::VectorPath path,
                             std::uint32_t split = 0, std::uint32_t input = 0,
                             std::uint32_t cluster = 0, std::uint32_t mtile = 0) -> Status {
          if (s.glu) {
            const decode::GluProduct p{.gate = {.format = f, .parts = gate[r % copies]},
                                       .up = {.format = f, .parts = up[r % copies]},
                                       .outputs = n,
                                       .glu = {.kind = llmp::ir::GluKind::kSwiGlu},
                                       .x = x,
                                       .rows = r64,
                                       .x_stride = k,
                                       .y = y,
                                       .y_stride = n,
                                       .scratch = scratch,
                                       .scratch_bytes = scratch_bytes,
                                       .vector_path = path,
                                       .vector_split = split,
                                       .vector_cluster = cluster,
                                       .vector_input = input};
            return decode::RunVectorGlu(p, stream);
          }
          decode::Product p = product(y, r);
          p.scratch = scratch;
          p.scratch_bytes = scratch_bytes;
          p.vector_path = path;
          p.vector_split = split;
          p.vector_cluster = cluster;
          p.vector_input = input;
          p.vector_mtile = mtile;
          return decode::RunVector(p, stream);
        };
        const std::string name =
            s.glu ? "llmp.decode.vector_glu.affine.split" : "llmp.decode.vector.affine.split";
        // kAuto: the row-blind rule (verify plans); kAutoRows: by rows (the
        // `.rows` declarations, DevThresh).
        for (const auto path : {decode::VectorPath::kTiles, decode::VectorPath::kAuto,
                                decode::VectorPath::kAutoRows}) {
          if (inputs) break;
          b.Report(std::format("affine_decode.{}", fm.name), shape, rows,
                   {name + ".f32", name + (path == decode::VectorPath::kTiles      ? ".tiles"
                                           : path == decode::VectorPath::kAutoRows ? ".rows"
                                                                                   : "")},
                   {b.Ours([&, y0](void* stream, std::size_t r) -> Status {
                      return run(stream, y0, r, decode::VectorPath::kF32);
                    }),
                    b.Ours([&, y1, path](void* stream, std::size_t r) -> Status {
                      return run(stream, y1, r, path);
                    })},
                   y0, y1, static_cast<std::size_t>(n * r64), 1e-3);
        }
        // The tensor-core form with each block preparing its input itself,
        // the prepared input read from global memory, and the prepared
        // input at any size (forced), against the device's choice (F11-2d).
        if (inputs) {  // --inputs: the prepared-input table's two forms only
          b.Report(std::format("affine_decode.{}", fm.name), shape, rows,
                   {name + ".tiles.inblock", name + ".tiles.prep"},
                   {b.Ours([&, y0](void* stream, std::size_t r) -> Status {
                      return run(stream, y0, r, decode::VectorPath::kTiles, 0, 1);
                    }),
                    b.Ours([&, y1](void* stream, std::size_t r) -> Status {
                      return run(stream, y1, r, decode::VectorPath::kTiles, 0, 4);
                    })},
                   y0, y1, static_cast<std::size_t>(n * r64), 1e-3);
        }
        for (const std::uint32_t input : {1U, 3U, 4U}) {
          if (inputs) break;
          b.Report(std::format("affine_decode.{}", fm.name), shape, rows,
                   {name + (input == 1U   ? ".tiles.inblock"
                            : input == 3U ? ".tiles.global"
                                          : ".tiles.prep"),
                    name + ".tiles"},
                   {b.Ours([&, y0, input](void* stream, std::size_t r) -> Status {
                      return run(stream, y0, r, decode::VectorPath::kTiles, 0, input);
                    }),
                    b.Ours([&, y1](void* stream, std::size_t r) -> Status {
                      return run(stream, y1, r, decode::VectorPath::kTiles);
                    })},
                   y0, y1, static_cast<std::size_t>(n * r64), 1e-3);
        }
        // XM8b: 16 and 32 output rows a warp forced (the input form and split
        // the device's), past one n-tile (rows 5 to 8), plain products only.
        if (rows >= 5 && rows <= 8 && !inputs && !s.glu) {
          b.Report(std::format("affine_decode.{}", fm.name), shape, rows,
                   {name + ".rows.m16", name + ".rows.m32"},
                   {b.Ours([&, y0](void* stream, std::size_t r) -> Status {
                      return run(stream, y0, r, decode::VectorPath::kAutoRows, 0, 0, 0, 16);
                    }),
                    b.Ours([&, y1](void* stream, std::size_t r) -> Status {
                      return run(stream, y1, r, decode::VectorPath::kAutoRows, 0, 0, 0, 32);
                    })},
                   y0, y1, static_cast<std::size_t>(n * r64), 1e-3);
        }
        // --splits: the tensor-core form at each forced split-K (DevThresh),
        // against the device's own choice (a split the shape cannot take
        // falls back to the F32 kernel, and reads as about 1).
        for (const std::uint32_t split : {1U, 2U, 4U}) {
          if (!splits || (s.glu && split == 4U)) continue;
          b.Report(std::format("affine_decode.{}", fm.name), shape, rows,
                   {name + ".tiles", name + std::format(".tiles.s{}", split)},
                   {b.Ours([&, y0](void* stream, std::size_t r) -> Status {
                      return run(stream, y0, r, decode::VectorPath::kTiles);
                    }),
                    b.Ours([&, y1, split](void* stream, std::size_t r) -> Status {
                      return run(stream, y1, r, decode::VectorPath::kTiles, split);
                    })},
                   y0, y1, static_cast<std::size_t>(n * r64), 1e-3);
        }
        // F11-3, --splits: each forced cluster of blocks splitting K (sm_90
        // on; 1 none) against the device's own choice.
        for (const std::uint32_t cluster : {1U, 2U, 3U, 4U}) {
          if (!splits) continue;
          b.Report(std::format("affine_decode.{}", fm.name), shape, rows,
                   {name + ".tiles", name + std::format(".tiles.c{}", cluster)},
                   {b.Ours([&, y0](void* stream, std::size_t r) -> Status {
                      return run(stream, y0, r, decode::VectorPath::kTiles);
                    }),
                    b.Ours([&, y1, cluster](void* stream, std::size_t r) -> Status {
                      return run(stream, y1, r, decode::VectorPath::kTiles, 0, 0, cluster);
                    })},
                   y0, y1, static_cast<std::size_t>(n * r64), 1e-3);
        }
      }
    }
    // Merged sibling projections (RunVectorMulti vs separate RunVector).
    if (!splits && !inputs && fm.layout == Layout::kSplit) {
      struct MultiShape {
        std::string_view name;
        std::int64_t k;
        std::uint32_t count;
        std::array<std::int64_t, 3> ns;
      };
      for (const MultiShape ms : {
               MultiShape{"llama.qkv", 8192, 3, {8192, 1024, 1024}},
               MultiShape{"qwen27.qkv", 5120, 3, {12288, 1024, 1024}},
               MultiShape{"qwen27.gdn_qkvz", 5120, 2, {10240, 6144, 0}},
           }) {
        if (!only.empty() && !ms.name.starts_with(only) && fm.name != only) continue;
        const auto k = static_cast<std::uint64_t>(ms.k);
        std::uint64_t total_n = 0;
        for (std::uint32_t i = 0; i < ms.count; ++i)
          total_n += static_cast<std::uint64_t>(ms.ns[i]);
        constexpr std::size_t kMultiCopies = 4;
        struct MultiCopy {
          std::array<format::TensorFormat, 3> formats;
          std::array<std::vector<decode::DevicePart>, 3> parts;
        };
        std::vector<MultiCopy> copies(kMultiCopies);
        for (std::size_t c = 0; c < kMultiCopies; ++c) {
          for (std::uint32_t i = 0; i < ms.count; ++i) {
            format::TensorFormat f = Format(Encoding::kAffine, Layout::kSplit, ms.k, ms.ns[i]);
            f.params = fm.params;
            copies[c].formats[i] = f;
            for (const auto& part : format::PartsOf(f).value().parts()) {
              std::vector<std::uint8_t> bytes(part.bytes);
              if (part.role == PartRole::kBlockScales ||
                  (part.role == PartRole::kBiases && !fm.params.zero_point)) {
                const bool bf16 = fm.params.scale == format::AffineScale::kBF16;
                for (std::size_t off = 0; off + 1 < bytes.size(); off += 2) {
                  auto h =
                      static_cast<std::uint16_t>((bf16 ? 0x3A00U : 0x2000U) + (rng() % 0x0100U));
                  if (part.role == PartRole::kBiases) h |= 0x8000U;
                  bytes[off] = static_cast<std::uint8_t>(h & 0xFFU);
                  bytes[off + 1] = static_cast<std::uint8_t>(h >> 8U);
                }
              } else {
                for (auto& byte : bytes) byte = static_cast<std::uint8_t>(rng());
              }
              copies[c].parts[i].push_back({part.role, b.Upload(bytes), part.bytes});
            }
          }
        }
        const std::uint64_t scratch_bytes =
            std::max<std::uint64_t>(decode::AffinePreparedBytes(k, 4, 1), 4096);
        void* scratch = Pointer<void>(b.Allocate(scratch_bytes));
        for (const std::int64_t rows : {1, 2, 4}) {
          if (!b.RowsEnabled(rows)) continue;
          const auto r64 = static_cast<std::uint64_t>(rows);
          float* x = b.Upload(Normal(static_cast<std::size_t>(k * r64), 7));
          float* y_sep = Pointer<float>(b.Allocate(total_n * r64 * sizeof(float)));
          float* y_multi = Pointer<float>(b.Allocate(total_n * r64 * sizeof(float)));
          const auto run_sep = b.Ours([&, y_sep](void* stream, std::size_t r) -> Status {
            const auto& cp = copies[r % copies.size()];
            std::uint64_t off = 0;
            for (std::uint32_t i = 0; i < ms.count; ++i) {
              const auto ni = static_cast<std::uint64_t>(ms.ns[i]);
              decode::Product p{.weight = {.format = cp.formats[i], .parts = cp.parts[i]},
                                .first = 0,
                                .outputs = ni,
                                .x = x,
                                .rows = r64,
                                .x_stride = k,
                                .y = y_sep + off * r64,
                                .y_stride = ni,
                                .scratch = scratch,
                                .scratch_bytes = scratch_bytes,
                                .vector_path = decode::VectorPath::kAutoRows};
              if (auto s = decode::RunVector(p, stream); !s) return s;
              off += ni;
            }
            return {};
          });
          const auto run_multi = b.Ours([&, y_multi](void* stream, std::size_t r) -> Status {
            const auto& cp = copies[r % copies.size()];
            decode::MultiProduct mp;
            mp.num_projs = ms.count;
            mp.x = x;
            mp.rows = r64;
            mp.x_stride = k;
            mp.scratch = scratch;
            mp.scratch_bytes = scratch_bytes;
            std::uint64_t off = 0;
            for (std::uint32_t i = 0; i < ms.count; ++i) {
              const auto ni = static_cast<std::uint64_t>(ms.ns[i]);
              mp.weights[i] = {.format = cp.formats[i], .parts = cp.parts[i]};
              mp.first[i] = 0;
              mp.outputs[i] = ni;
              mp.y[i] = y_multi + off * r64;
              mp.y_stride[i] = ni;
              off += ni;
            }
            return decode::RunVectorMulti(mp, stream);
          });
          b.Report(std::format("affine_decode.{}", fm.name),
                   std::format("{} K{} N{}", ms.name, k, total_n), rows,
                   {"separate.rows", "vector_multi.rows"}, {run_sep, run_multi}, y_sep, y_multi,
                   static_cast<std::size_t>(total_n * r64), 1e-3);
        }
      }
    }
  }
}

int main(int argc, char** argv) {
  const auto selected = Case(argc, argv);
  if (selected != "all" && selected != "mxfp8" && selected != "glu" && selected != "grouped" &&
      selected != "rows" && selected != "dense" && selected != "onebit" &&
      selected != "onebit_rect" && selected != "fp8_scaled" && selected != "actorder" &&
      selected != "actorder_probe" && selected != "affine" && selected != "affine_decode" &&
      selected != "nvfp4_dense" && selected != "fp8_gemm" && selected != "fp8_fused" &&
      selected != "fp8_shared" && selected != "fp4_fused" && selected != "fp4_shared" &&
      selected != "fp4_parts" && selected != "nvfp4_w4a8" && selected != "fp8_tiles" &&
      selected != "nvfp4_ggml" && selected != "grouped_vector" && selected != "grouped_prefill" &&
      selected != "grouped_glu" && selected != "nvfp4_grouped_glu" &&
      selected != "nvfp4_ggml_prefill" && selected != "q1_pq2")
    Die("unknown --case");
  const int reps = Flag(argc, argv, "--reps", 64), batches = Flag(argc, argv, "--batches", 7);
  const int rows = Flag(argc, argv, "--rows", 0);
  cudaDeviceProp device{};
  Cuda(cudaGetDeviceProperties(&device, 0), "device properties");
  int driver = 0, runtime = 0;
  Cuda(cudaDriverGetVersion(&driver), "driver version");
  Cuda(cudaRuntimeGetVersion(&runtime), "runtime version");
  std::println(
      R"({{"kind":"provenance","device":"{}","arch":{},"sms":{},"driver":{},"runtime":{},"reps":{},"batches":{},"case":"{}","rows_filter":{}}})",
      device.name, device.major * 10 + device.minor, device.multiProcessorCount, driver, runtime,
      reps, batches, selected, rows);
  Bench b(reps, batches, rows);
  if (selected == "all" || selected == "mxfp8") VectorAndMatrix(b);
  if (selected == "all" || selected == "glu") Glu(b);
  if (selected == "all" || selected == "grouped") Grouped(b);
  if (selected == "all" || selected == "rows") Rows(b);
  if (selected == "all" || selected == "dense") Dense(b);
  if (selected == "onebit" || selected == "onebit_rect") OneBit(b, selected == "onebit_rect");
  if (selected == "q1_pq2") Q1Pq2(b);
  if (selected == "all" || selected == "fp8_scaled") Fp8Scaled(b);
  if (selected == "affine") Affine(b);
  if (selected == "fp8_gemm") {
    std::string_view only;  // --only: shapes starting with it
    for (int i = 1; i + 1 < argc; ++i)
      if (std::string_view(argv[i]) == "--only") only = argv[i + 1];
    Fp8Gemm(b, only);
  }
  if (selected == "fp8_tiles") {
    std::string_view only;  // --only: shapes starting with it
    bool residual = false;  // --residual on: the epilogue-add form
    bool swizzles = false;  // --swizzle on: the tile swizzles instead of the tiles
    bool confirm = false;   // --confirm on: the measured choice against the fixed rule
    for (int i = 1; i + 1 < argc; ++i) {
      const std::string_view arg = argv[i], value = argv[i + 1];
      if (arg == "--only") only = value;
      if (arg == "--residual") residual = value == "on";
      if (arg == "--swizzle") swizzles = value == "on";
      if (arg == "--confirm") confirm = value == "on";
    }
    Fp8Tiles(b, only, residual, swizzles, confirm);
  }
  if (selected == "fp8_fused") {
    std::string_view only;  // --only: shapes starting with it
    for (int i = 1; i + 1 < argc; ++i)
      if (std::string_view(argv[i]) == "--only") only = argv[i + 1];
    Fp8Fused(b, only);
  }
  if (selected == "fp4_fused") {
    std::string_view only;  // --only: shapes starting with it
    for (int i = 1; i + 1 < argc; ++i)
      if (std::string_view(argv[i]) == "--only") only = argv[i + 1];
    Fp4Fused(b, only);
  }
  if (selected == "fp4_parts") Fp4Parts(b);
  if (selected == "fp4_shared") {
    std::string_view only;  // --only: sets starting with it
    for (int i = 1; i + 1 < argc; ++i)
      if (std::string_view(argv[i]) == "--only") only = argv[i + 1];
    Fp4Shared(b, only);
  }
  if (selected == "fp8_shared") {
    std::string_view only;  // --only: sets starting with it
    for (int i = 1; i + 1 < argc; ++i)
      if (std::string_view(argv[i]) == "--only") only = argv[i + 1];
    Fp8Shared(b, only);
  }
  if (selected == "nvfp4_ggml") Nvfp4Ggml(b);
  if (selected == "grouped_vector") GroupedVector(b);
  if (selected == "grouped_prefill") GroupedPrefill(b);
  if (selected == "grouped_glu") GroupedPrefill(b, true);
  if (selected == "nvfp4_grouped_glu") {
    GroupedPrefill(b, true, true);
    GroupedPrefill(b, true, true, Layout::kScaleAtoms);
  }
  if (selected == "nvfp4_ggml_prefill") Nvfp4GgmlPrefill(b);
  if (selected == "nvfp4_dense") {
    bool atoms_only = false;
    bool atoms_band = false;
    for (int i = 1; i < argc; ++i) {
      if (std::string_view(argv[i]) == "--atoms") atoms_only = true;
      if (std::string_view(argv[i]) == "--atoms-band") atoms_band = true;
    }
    Nvfp4Dense(b, device.major * 10 + device.minor == 121, atoms_only || atoms_band, atoms_band);
  }
  if (selected == "nvfp4_w4a8") {
    std::string_view only;  // --only: llama70, scout or qwen27
    for (int i = 1; i + 1 < argc; ++i)
      if (std::string_view(argv[i]) == "--only") only = argv[i + 1];
    Nvfp4W4A8(b, only);
  }
  if (selected == "affine_decode") {
    std::string_view only;  // --only: shapes starting with it, or one format
    for (int i = 1; i + 1 < argc; ++i)
      if (std::string_view(argv[i]) == "--only") only = argv[i + 1];
    bool splits = false;
    for (int i = 1; i < argc; ++i)
      if (std::string_view(argv[i]) == "--splits") splits = true;
    bool inputs = false;
    for (int i = 1; i < argc; ++i)
      if (std::string_view(argv[i]) == "--inputs") inputs = true;
    AffineDecode(b, only, splits, inputs);
  }
  if (selected == "actorder" || selected == "actorder_probe")
    ActOrder(b, selected == "actorder_probe");
  std::_Exit(0);  // the process ends; its GPU resources go with it
}
