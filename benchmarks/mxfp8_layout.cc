// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// MXFP8 layout comparison: identical production products over split scales
// (including a paid swizzle for GEMM) versus imported scale atoms. Rotating
// weight banks, captured paid operations and three event batches per arm.
// Shared fixture utilities follow qwen38_mxfp8_tune.cc's completion contract.

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <format>
#include <initializer_list>
#include <memory>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "format/layout.h"
#include "ggml.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/measured_ranks.h"
#include "kernels/ggml/mxfp8_cutlass.h"
#include "kernels/ggml/tensors.h"
#include "providers/cuda/cuda_device_execution.h"

namespace {
namespace kg = llmp::kernels::ggml;

using Status = std::expected<void, std::string>;
std::unexpected<std::string> Error(std::string message) {
  return std::unexpected(std::move(message));
}
void Cuda(cudaError_t status, std::string_view operation) {
  if (status != cudaSuccess) {
    std::println(stderr, "terminal CUDA failure: {}: {}", operation, cudaGetErrorString(status));
    (void)std::fflush(stderr);
    std::_Exit(1);
  }
}
void Kernel(const std::expected<void, kg::KernelFailure>& result) {
  if (!result) {
    std::println(stderr, "kernel failure: {}", result.error().detail);
    (void)std::fflush(stderr);
    std::_Exit(1);
  }
}
struct Shape {
  int columns = 0;
  int outputs = 0;
  int inputs = 0;
};
struct Options {
  int padding = 0;
  int reps = 128;
  int warmup_ms = 20;
  bool check_only = false;
  std::vector<Shape> shapes;
};
bool Integer(std::string_view text, int& value) {
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  return error == std::errc() && end == text.data() + text.size();
}
std::expected<Options, std::string> Parse(std::span<char*> args) {
  Options options;
  for (std::size_t i = 1; i < args.size(); ++i) {
    const std::string_view option(args[i]);
    if (i + 1 == args.size()) return Error(std::format("{} needs a value", option));
    const std::string_view value(args[++i]);
    bool ok = true;
    if (option == "--shape") {
      std::array<int, 3> dims{};
      std::size_t begin = 0;
      for (int& dim : dims) {
        const std::size_t end = std::min(value.find(',', begin), value.size());
        if (begin > value.size() || !Integer(value.substr(begin, end - begin), dim)) {
          ok = false;
          break;
        }
        begin = end + 1;
      }
      ok = ok && begin == value.size() + 1 && dims[0] >= 1 && dims[0] <= 256 && dims[1] >= 128 &&
           dims[1] % 128 == 0 && dims[1] <= 262144 && dims[2] >= 128 && dims[2] <= 20480 &&
           dims[2] % 128 == 0;
      if (ok) options.shapes.push_back({dims[0], dims[1], dims[2]});
    } else if (option == "--padding") {
      ok = Integer(value, options.padding) && options.padding >= 0 && options.padding <= 4096 &&
           options.padding % 4 == 0;
    } else if (option == "--reps") {
      ok = Integer(value, options.reps) && options.reps >= 1 && options.reps <= 16384;
    } else if (option == "--warmup-ms") {
      ok = Integer(value, options.warmup_ms) && options.warmup_ms >= 0 && options.warmup_ms <= 100;
    } else if (option == "--check-only") {
      ok = value == "on" || value == "off";
      options.check_only = value == "on";
    } else {
      return Error(std::format("unknown option {}", option));
    }
    if (!ok) return Error(std::format("invalid {} value {}", option, value));
  }
  if (options.shapes.empty() || options.shapes.size() > 32)
    return Error("provide between 1 and 32 --shape columns,outputs,inputs cases");
  for (const Shape& shape : options.shapes) {
    const auto weights =
        static_cast<std::uint64_t>(shape.outputs) * static_cast<std::uint64_t>(shape.inputs);
    if (weights > (std::uint64_t{512} << 20U))
      return Error("a case's code weights exceed the 512 MiB benchmark bound");
  }
  return options;
}

class Fixture {
 public:
  Fixture() {
    auto execution = llmp::providers::cuda::OpenDeviceExecution(0);
    if (!execution) Terminal(execution.error().detail);
    execution_ = std::move(*execution);
    auto stream = execution_->CreateStream();
    if (!stream) Terminal(stream.error().detail);
    stream_ = *stream;
    auto native = execution_->Submission(stream_);
    if (!native) Terminal(native.error().detail);
    native_ = static_cast<cudaStream_t>(native->handle);
    Cuda(cudaMalloc(&workspace_, 64ULL << 20U), "workspace");
    auto launch = kg::LaunchContext::Create(0, *execution_, stream_,
                                            {.base = reinterpret_cast<std::uintptr_t>(workspace_),
                                             .size = llmp::base::Bytes(64ULL << 20U)});
    if (!launch) Terminal(launch.error().detail);
    launch_ = std::move(*launch);
  }
  Fixture(const Fixture&) = delete;
  Fixture& operator=(const Fixture&) = delete;
  Fixture(Fixture&&) = delete;
  Fixture& operator=(Fixture&&) = delete;
  ~Fixture() {
    Cuda(cudaStreamSynchronize(native_), "fixture completion");
    auto fence = execution_->Record(stream_);
    if (!fence) Terminal(fence.error().detail);
    Cuda(cudaStreamSynchronize(native_), "fence completion");
    auto state = execution_->Query(*fence);
    if (!state || *state != llmp::providers::FenceState::kComplete || !execution_->Release(*fence))
      Terminal("fence retirement failed");
    launch_.reset();
    Cuda(cudaFree(workspace_), "workspace retirement");
    if (!execution_->DestroyStream(stream_)) Terminal("stream destruction failed");
  }
  cudaStream_t stream() const { return native_; }
  kg::LaunchContext& launch() { return *launch_; }

 private:
  [[noreturn]] static void Terminal(std::string_view message) {
    std::println(stderr, "terminal provider failure: {}", message);
    (void)std::fflush(stderr);
    std::_Exit(1);
  }
  std::unique_ptr<llmp::providers::DeviceExecution> execution_;
  llmp::providers::StreamId stream_;
  void* workspace_ = nullptr;
  cudaStream_t native_ = nullptr;
  std::unique_ptr<kg::LaunchContext> launch_;
};
struct Buffers {
  cudaStream_t stream = nullptr;
  std::vector<void*> owners;
  explicit Buffers(cudaStream_t owner) : stream(owner) {}
  Buffers(const Buffers&) = delete;
  Buffers& operator=(const Buffers&) = delete;
  Buffers(Buffers&&) = delete;
  Buffers& operator=(Buffers&&) = delete;
  ~Buffers() {
    Cuda(cudaStreamSynchronize(stream), "buffer completion");
    for (void* owner : owners) Cuda(cudaFree(owner), "free buffer");
  }
  template <class T>
  T* Allocate(std::uint64_t count) {
    void* memory = nullptr;
    Cuda(cudaMalloc(&memory, static_cast<std::size_t>(count * sizeof(T))), "allocate");
    owners.push_back(memory);
    return static_cast<T*>(memory);
  }
};
struct Captured {
  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  explicit Captured(cudaStream_t owner) : stream(owner) {}
  Captured(const Captured&) = delete;
  Captured& operator=(const Captured&) = delete;
  Captured(Captured&&) = delete;
  Captured& operator=(Captured&&) = delete;
  ~Captured() {
    Cuda(cudaStreamSynchronize(stream), "graph completion");
    if (executable != nullptr) Cuda(cudaGraphExecDestroy(executable), "destroy graph executable");
    if (graph != nullptr) Cuda(cudaGraphDestroy(graph), "destroy graph");
  }
};
struct Events {
  cudaEvent_t start = nullptr;
  cudaEvent_t end = nullptr;
  Events() {
    Cuda(cudaEventCreate(&start), "event");
    Cuda(cudaEventCreate(&end), "event");
  }
  Events(const Events&) = delete;
  Events& operator=(const Events&) = delete;
  Events(Events&&) = delete;
  Events& operator=(Events&&) = delete;
  ~Events() {
    Cuda(cudaEventDestroy(end), "destroy event");
    Cuda(cudaEventDestroy(start), "destroy event");
  }
};
template <class Launch>
double Time(const Options& options, cudaStream_t stream, int capture_calls, Launch&& launch) {
  Events events;
  const auto batch = [&](int calls) {
    Cuda(cudaEventRecord(events.start, stream), "timing event");
    for (int i = 0; i < calls; ++i) launch();
    Cuda(cudaEventRecord(events.end, stream), "timing event");
    Cuda(cudaEventSynchronize(events.end), "timing completion");
    float elapsed = 0;
    Cuda(cudaEventElapsedTime(&elapsed, events.start, events.end), "timing read");
    return static_cast<double>(elapsed) / calls;
  };
  const double first = batch(1);
  if (options.warmup_ms > 0) {
    const int warm =
        std::clamp(static_cast<int>(options.warmup_ms / std::max(first, 0.001)), 1, 10000);
    (void)batch(warm);
  }
  Captured captured(stream);
  Cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
  for (int i = 0; i < capture_calls; ++i) launch();
  Cuda(cudaStreamEndCapture(stream, &captured.graph), "capture completion");
  Cuda(cudaGraphInstantiate(&captured.executable, captured.graph, 0), "graph instantiate");
  const int graphs = (options.reps + capture_calls - 1) / capture_calls;
  std::array<double, 3> values{};
  for (double& value : values) {
    Cuda(cudaEventRecord(events.start, stream), "graph timing");
    for (int i = 0; i < graphs; ++i) Cuda(cudaGraphLaunch(captured.executable, stream), "graph");
    Cuda(cudaEventRecord(events.end, stream), "graph timing");
    Cuda(cudaEventSynchronize(events.end), "graph completion");
    float elapsed = 0;
    Cuda(cudaEventElapsedTime(&elapsed, events.start, events.end), "graph timing read");
    value = static_cast<double>(elapsed) / (graphs * capture_calls);
  }
  std::ranges::sort(values);
  return values[1];
}
std::uint32_t Hash(std::size_t i) {
  std::uint32_t value = static_cast<std::uint32_t>(i) * 2654435761U;
  value ^= value >> 15U;
  value *= 2246822519U;
  return value ^ (value >> 13U);
}
struct Differences {
  std::uint64_t bits = 0;
  std::uint64_t nonfinite = 0;
};
Differences Compare(const float* actual, const float* reference, std::size_t count) {
  std::vector<float> a(count);
  std::vector<float> b(count);
  Cuda(cudaMemcpy(a.data(), actual, count * sizeof(float), cudaMemcpyDeviceToHost), "compare");
  Cuda(cudaMemcpy(b.data(), reference, count * sizeof(float), cudaMemcpyDeviceToHost), "compare");
  Differences difference;
  for (std::size_t i = 0; i < count; ++i) {
    difference.bits +=
        std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i]) ? 1U : 0U;
    difference.nonfinite += !std::isfinite(a[i]) || !std::isfinite(b[i]) ? 1U : 0U;
  }
  return difference;
}

Status Tune(Fixture& fixture, const Options& options, const Shape& shape) {
  const auto k = static_cast<std::uint64_t>(shape.inputs);
  const auto n = static_cast<std::uint64_t>(shape.outputs);
  const auto t = static_cast<std::uint64_t>(shape.columns);
  const bool gemm = t > static_cast<std::uint64_t>(kg::kMxfp8VecWaveColumns);
  namespace ex = llmp::execution;
  namespace fmt = llmp::format;
  const auto registry = ex::Registry::Create(kg::Implementations(), kg::MeasuredRanks()).value();
  cudaDeviceProp device{};
  Cuda(cudaGetDeviceProperties(&device, 0), "device");
  std::array<std::optional<kg::Kernel>, 2> selected;
  if (!gemm) {
    for (const auto arm : {0U, 1U}) {
      const std::array operands{
          ex::OperandFormat{.operand = 0,
                            .encoding = fmt::Encoding::kMxfp8,
                            .layout = arm == 0 ? fmt::Layout::kSplit : fmt::Layout::kScaleAtoms,
                            .ne = {k, n, 1, 1}},
          ex::OperandFormat{.operand = 1,
                            .encoding = fmt::Encoding::kF32,
                            .layout = fmt::Layout::kDense,
                            .ne = {k, t, 1, 1}},
          ex::OperandFormat{.operand = ex::kOutputOperand,
                            .encoding = fmt::Encoding::kF32,
                            .layout = fmt::Layout::kDense,
                            .ne = {n, t, 1, 1}}};
      const ex::CapabilityQuery query{
          .op = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
          .operands = operands,
          .rows = t,
          .k = k,
          .n = n,
          .arch = static_cast<std::uint32_t>(device.major * 10 + device.minor),
          .device_class = "sm_121",
          .device_model = device.name,
          .multiprocessors = static_cast<std::uint32_t>(device.multiProcessorCount)};
      const auto candidates = ex::Candidates(registry, query);
      if (candidates.empty()) return Error("no selected MXFP8 vector implementation");
      auto kernel = kg::Kernel::Bind(registry.at(candidates.front()));
      if (!kernel) return Error(kernel.error().detail);
      selected[arm] = std::move(*kernel);
    }
  }
  const std::uint64_t code_bytes = k * n, scale_bytes = code_bytes / 32;
  const auto weight_bytes = code_bytes + scale_bytes;
  const std::uint64_t copies =
      options.check_only
          ? 1U
          : std::clamp<std::uint64_t>(
                ((std::uint64_t{256} << 20U) + weight_bytes - 1) / weight_bytes, 1, 1024);
  const int capture_calls = std::max(64, static_cast<int>(copies));
  const int stride = shape.inputs + options.padding;
  Buffers buffers(fixture.stream());
  auto* codes = buffers.Allocate<std::uint8_t>(code_bytes * copies);
  auto* split = buffers.Allocate<std::uint8_t>(scale_bytes * copies);
  auto* atoms = buffers.Allocate<std::uint8_t>(scale_bytes * copies);
  auto* input = buffers.Allocate<float>(static_cast<std::uint64_t>(stride) * t);
  auto* baseline = buffers.Allocate<float>(n * t);
  auto* candidate = buffers.Allocate<float>(n * t);
  std::vector<std::uint8_t> hc(static_cast<std::size_t>(code_bytes));
  std::vector<std::uint8_t> hs(static_cast<std::size_t>(scale_bytes)), ha(hs.size());
  std::vector<float> hx(static_cast<std::size_t>(static_cast<std::uint64_t>(stride) * t));
  for (std::size_t i = 0; i < hc.size(); ++i) {
    const auto code = static_cast<std::uint8_t>(Hash(i) & 255U);
    hc[i] = (code & 127U) == 127U ? static_cast<std::uint8_t>(code - 1) : code;
  }
  for (std::uint64_t r = 0; r < n; ++r)
    for (std::uint64_t b = 0; b < k / 32; ++b) {
      const auto scale = static_cast<std::uint8_t>(117 + (Hash(r * (k / 32) + b) % 14));
      hs[static_cast<std::size_t>(r * (k / 32) + b)] = scale;
      ha[llmp::format::ScaleAtomOffset(r, b, k / 32)] = scale;
    }
  for (std::size_t i = 0; i < hx.size(); ++i)
    hx[i] = (static_cast<float>(Hash(i) & 65535U) / 32768.0f) - 1.0f;
  Cuda(cudaMemcpy(codes, hc.data(), hc.size(), cudaMemcpyHostToDevice), "codes");
  Cuda(cudaMemcpy(split, hs.data(), hs.size(), cudaMemcpyHostToDevice), "split");
  Cuda(cudaMemcpy(atoms, ha.data(), ha.size(), cudaMemcpyHostToDevice), "atoms");
  Cuda(cudaMemcpy(input, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "input");
  for (std::uint64_t copy = 1; copy < copies; ++copy) {
    for (auto [pointer, bytes] :
         {std::pair{codes, code_bytes}, {split, scale_bytes}, {atoms, scale_bytes}})
      Cuda(cudaMemcpyAsync(pointer + copy * bytes, pointer, static_cast<std::size_t>(bytes),
                           cudaMemcpyDeviceToDevice, fixture.stream()),
           "weight banks");
  }
  Cuda(cudaStreamSynchronize(fixture.stream()), "initialization");
  auto arena = kg::TensorArena::Create(16);
  if (!arena) return Error(arena.error().detail);
  auto* c = arena->context();
  const auto bind = [](ggml_tensor* tensor, void* address) {
    kg::TensorArena::Bind(tensor, reinterpret_cast<std::uintptr_t>(address));
    return tensor;
  };
  auto* wc = bind(ggml_new_tensor_2d(c, GGML_TYPE_I8, shape.inputs, shape.outputs), codes);
  auto* ws = bind(ggml_new_tensor_2d(c, GGML_TYPE_I8, shape.inputs / 32, shape.outputs), split);
  auto* wa =
      bind(ggml_new_tensor_1d(c, GGML_TYPE_I8, static_cast<std::int64_t>(scale_bytes)), atoms);
  auto* x = bind(ggml_new_tensor_2d(c, GGML_TYPE_F32, shape.inputs, shape.columns), input);
  x->nb[1] = static_cast<std::size_t>(stride) * sizeof(float);
  x->nb[2] = x->nb[1] * static_cast<std::size_t>(shape.columns);
  x->nb[3] = x->nb[2];
  ggml_tensor* q = nullptr;
  ggml_tensor* sw = nullptr;
  ggml_tensor* y0 = nullptr;
  ggml_tensor* y1 = nullptr;
  if (gemm) {
    q = kg::Mxfp8Quantize(c, x);
    bind(q, buffers.Allocate<std::uint8_t>(ggml_nbytes(q)));
    sw = kg::Mxfp8Swizzle(c, ws);
    bind(sw, buffers.Allocate<std::uint8_t>(ggml_nbytes(sw)));
    y0 = kg::Mxfp8Gemm(c, q, wc, sw, GGML_TYPE_F32, shape.columns);
    y1 = kg::Mxfp8Gemm(c, q, wc, wa, GGML_TYPE_F32, shape.columns);
  } else {
    y0 = kg::Mxfp8MulMatVec(c, wc, ws, x);
    y1 = kg::Mxfp8MulMatVec(c, wc, wa, x, true);
  }
  bind(y0, baseline);
  bind(y1, candidate);
  std::uint64_t index = 0;
  const auto run = [&](bool imported) {
    const auto copy = index++ % copies;
    wc->data = codes + copy * code_bytes;
    ws->data = split + copy * scale_bytes;
    wa->data = atoms + copy * scale_bytes;
    if (gemm) {
      Kernel(kg::RunMxfp8Quantize(fixture.launch(), q));
      if (!imported) Kernel(kg::RunMxfp8Swizzle(fixture.launch(), sw));
      Kernel(kg::RunMxfp8Gemm(fixture.launch(), imported ? y1 : y0));
    } else {
      const std::array nodes{imported ? y1 : y0};
      Kernel(selected[imported ? 1 : 0]->Run(fixture.launch(), nodes));
    }
  };
  run(false);
  run(true);
  Cuda(cudaStreamSynchronize(fixture.stream()), "comparison completion");
  const auto difference = Compare(candidate, baseline, static_cast<std::size_t>(n * t));
  if (difference.bits || difference.nonfinite)
    return Error("layout products differ or are nonfinite");
  for (const int arm : {0, 1, 0}) {
    index = 0;
    const auto ms = options.check_only
                        ? 0
                        : Time(options, fixture.stream(), capture_calls, [&] { run(arm == 1); });
    std::println(
        R"({{"shape":[{},{},{}],"arm":"{}","implementation":"{}","ms":{:.8f},"reference_differ":{},"nonfinite":{},"weight_bytes":{},"copies":{},"working_set":{},"removed_swizzle_bytes":{}}})",
        shape.columns, shape.outputs, shape.inputs, arm == 1 ? "atoms" : "split",
        gemm ? std::string_view{"llmp.mxfp8.gemm.cutlass"}
             : selected[static_cast<std::size_t>(arm)]->name(),
        ms, difference.bits, difference.nonfinite, weight_bytes, copies, weight_bytes * copies,
        gemm ? scale_bytes : 0);
    (void)std::fflush(stdout);
  }
  return {};
}

Status Run(const Options& options) {
  cudaDeviceProp device{};
  Cuda(cudaGetDeviceProperties(&device, 0), "device");
  if (device.major != 12 || device.minor != 1) return Error("this layout diagnostic requires GB10");
  std::println(R"({{"device":"{}","cc":{}{},"sms":{},"l2_bytes":{},)"
               R"("reps":{},"warmup_ms":{},"check_only":{}}})",
               device.name, device.major, device.minor, device.multiProcessorCount,
               device.l2CacheSize, options.reps, options.warmup_ms, options.check_only);
  Fixture fixture;
  bool failed = false;
  for (const Shape& shape : options.shapes) {
    auto result = Tune(fixture, options, shape);
    if (!result) {
      failed = true;
      std::println(stderr, "{}x{}x{}: {}", shape.columns, shape.outputs, shape.inputs,
                   result.error());
    }
  }
  return failed ? Error("some cases failed") : Status{};
}
}  // namespace

int main(int argc, char** argv) {
  auto options = Parse(std::span(argv, static_cast<std::size_t>(argc)));
  if (!options) {
    std::println(stderr, "{}", options.error());
    return 2;
  }
  auto result = Run(*options);
  if (!result) {
    std::println(stderr, "{}", result.error());
    return 1;
  }
}
