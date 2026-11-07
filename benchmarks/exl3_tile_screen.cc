// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Bounded synthetic screen of the EXL3 GEMM's row tiles (slice D2,
// docs/experiments/m35-d2-exllamav3/). ExLlamaV3 v1.6.6 adds 32-, 48- and
// 64-row tile shapes (5 to 7) beside the 16-row shapes 1 to 4. For each
// codebook and rate (every compiled one, half-bit mul1 included), output type, matrix and
// row count this times every shape that divides, for the GEMM and the multi-GEMM,
// the matrix, at the grid DefaultGemmPlan would give that shape, on the same
// resident operands, and prints what DefaultGemmPlan selects with and without row_tiles. Every
// shape's output must be within 2^-7 relative RMS of shape 1's (each is within 2^-8 of the exact
// product, exl3_trellis_test), or the screen stops: a timed launch is a correct one.
// Random trellis words are real EXL3 operands (every word decodes); no
// checkpoint or model quality is measured here.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <memory>
#include <print>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "kernels/exl3/launch.h"
#include "kernels/exl3/packed_tuning.h"
#include "providers/cuda/cuda_device_execution.h"

namespace {
namespace ex = llmp::kernels::exl3;
namespace pr = llmp::providers;

void Require(bool ok, std::string_view what) {
  if (!ok) {
    std::println(stderr, "failed: {}", what);
    std::exit(1);
  }
}
void Cuda(cudaError_t result) { Require(result == cudaSuccess, cudaGetErrorString(result)); }
void Launch(const std::expected<void, ex::KernelFailure>& result) {
  if (!result) Require(false, result.error().detail);
}

class Buffer {
 public:
  explicit Buffer(std::size_t bytes) : bytes_(bytes) { Cuda(cudaMalloc(&ptr_, bytes)); }
  template <typename T>
  explicit Buffer(const std::vector<T>& values) : Buffer(values.size() * sizeof(T)) {
    Cuda(cudaMemcpy(ptr_, values.data(), bytes_, cudaMemcpyHostToDevice));
    Cuda(cudaStreamSynchronize(nullptr));
  }
  ~Buffer() { Cuda(cudaFree(ptr_)); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  std::uint64_t address() const { return reinterpret_cast<std::uint64_t>(ptr_); }
  std::vector<float> Read() const {
    std::vector<float> values(bytes_ / sizeof(float));
    Cuda(cudaMemcpy(values.data(), ptr_, bytes_, cudaMemcpyDeviceToHost));
    return values;
  }

 private:
  void* ptr_ = nullptr;
  std::size_t bytes_ = 0;
};

std::vector<std::uint16_t> Halves(std::size_t count, std::uint32_t seed) {
  std::vector<std::uint16_t> values(count);
  for (auto& value : values) {
    seed = seed * 1664525U + 1013904223U;
    value = static_cast<std::uint16_t>(0x3400U | (seed & 0x83ffU));
  }
  return values;
}

void Finish(pr::DeviceExecution& execution, pr::StreamId stream) {
  const auto fence = execution.Record(stream);
  Require(fence.has_value(), "record fence");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  for (;;) {
    const auto state = execution.Query(*fence);
    Require(state.has_value(), "query fence");
    if (*state == pr::FenceState::kComplete) break;
    Require(*state == pr::FenceState::kPending && std::chrono::steady_clock::now() < deadline,
            "complete fence");
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  Require(execution.Release(*fence).has_value(), "release fence");
}

// Mean wall microseconds per launch over one batch, dispatch and completion included;
// each arm reports the median, least and greatest of its batches.
template <typename F>
double Measure(F&& launch, int repeats) {
  Cuda(cudaDeviceSynchronize());
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeats; ++i) launch();
  Cuda(cudaDeviceSynchronize());
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
             .count() /
         repeats;
}

// DefaultGemmPlan's grid for one shape (packed_tuning.cc), so each shape is
// timed at the grid the plan would launch it with; the multi-GEMM's as
// DefaultMultiGemmPlan derives it.
struct Grid {
  int blocks = 0, concurrency = 1;
};
Grid GridFor(const ex::PackedCapacity& capacity, bool multi, int output, std::size_t rate,
             int shape, int k, int n) {
  const auto at = static_cast<std::size_t>(shape);
  const int count =
      (multi ? capacity.multi : capacity.gemm)[static_cast<std::size_t>(output)][rate][at - 1];
  if (k % ex::kTileK[at] || n % ex::kTileN[at] || count <= 0) return {};
  const int slices = (k / ex::kTileK[at]) * (n / ex::kTileN[at]);
  const int concurrency = (multi && slices * 2 <= count && count >= 2) ? 2 : 1;
  return {std::min(count / concurrency, slices), concurrency};
}

double RelativeRms(const std::vector<float>& got, const std::vector<float>& want) {
  double num = 0, den = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    Require(std::isfinite(got[i]), "finite output");
    const double d = static_cast<double>(got[i]) - want[i];
    num += d * d;
    den += static_cast<double>(want[i]) * want[i];
  }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

// The first `count` results, F32 or F16 as written.
std::vector<float> Floats(const Buffer& y, ex::Output output, std::size_t count) {
  const auto raw = y.Read();
  if (output == ex::Output::kF32) return {raw.begin(), raw.begin() + static_cast<long>(count)};
  const auto* h = reinterpret_cast<const __half*>(raw.data());
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; ++i) out[i] = __half2float(h[i]);
  return out;
}
}  // namespace

int main() {
  constexpr int kBatches = 3;
  constexpr int kRepeats = 30;
  constexpr double kMaxRelativeRms = 0x1p-7;
  Cuda(cudaSetDevice(0));
  cudaDeviceProp prop{};
  Cuda(cudaGetDeviceProperties(&prop, 0));
  std::println("# exl3_tile_screen v2 device={},sm={}{},sms={},batches={},repeats={}", prop.name,
               prop.major, prop.minor, prop.multiProcessorCount, kBatches, kRepeats);
  auto opened = pr::cuda::OpenDeviceExecution(0);
  Require(opened.has_value(), "open execution");
  auto execution = std::move(*opened);
  const auto stream = execution->CreateStream();
  Require(stream.has_value(), "create stream");
  const Buffer locks(ex::kLockBytes);
  auto created = ex::LaunchContext::Create(0, *execution, *stream, locks.address());
  Require(created.has_value(), "create launch context");
  auto launch = std::move(*created);
  auto capacity = ex::QueryPackedCapacity(0);
  Require(capacity.has_value(), "query packed capacity");
  // arm: the shape's own timing; aa: a second, interleaved timing of the
  // pre-D2 (row_tiles off) plan, the same-plan noise for the per-case bound.
  std::println(
      "case,kind,codebook,bits,half,output,k,n,rows,arm,shape,tile_m,blocks,concurrency,us,"
      "us_min,us_max,rel_rms_vs_shape1,selected,old");
  int case_id = 0;
  for (std::size_t rate = 0; rate < ex::kCompiledVariants.size(); ++rate) {
    const auto variant = ex::kCompiledVariants[rate];
    const auto codebook = variant.codebook;
    const int bits = variant.bits;
    const bool half = variant.half_bit;
    for (const auto [k, n] : {std::pair{896, 4864}, std::pair{4864, 896}, std::pair{4096, 12288}}) {
      const ex::Weights shape_only{
          .k = k, .n = n, .bits = bits, .codebook = codebook, .half_bit = half};
      const auto bytes = ex::TrellisBytes(shape_only);
      std::vector<std::uint32_t> words(bytes / 4);
      std::uint32_t seed = 7919U + static_cast<std::uint32_t>(rate);
      for (auto& word : words) {
        seed = seed * 1664525U + 1013904223U;
        word = seed;
      }
      std::vector<std::uint32_t> words2(words.size());
      for (auto& word : words2) {
        seed = seed * 1664525U + 1013904223U;
        word = seed;
      }
      const Buffer codes(words), codes2(words2), suh(Halves(static_cast<unsigned>(k), 17)),
          svh(Halves(static_cast<unsigned>(n), 41));
      ex::Weights weights = shape_only;
      weights.trellis = codes.address();
      weights.suh = suh.address();
      weights.svh = svh.address();
      ex::Weights second = weights;
      second.trellis = codes2.address();
      // The multi-GEMM on the gate/up-shaped matrix only.
      const bool with_multi = k == 896 && n == 4864;
      const auto written = ex::MultiGemmTables(weights, second);
      const Buffer tables(std::vector<std::uint64_t>(written.begin(), written.end()));
      for (const auto output : {ex::Output::kF32, ex::Output::kF16}) {
        const int out_index = output == ex::Output::kF32 ? 1 : 0;
        for (const int rows : {16, 17, 24, 32, 33, 40, 48, 49, 64, 65, 80, 96, 112, 128, 144}) {
          for (const bool multi : {false, true}) {
            if (multi && !with_multi) continue;
            ++case_id;
            const auto elements = static_cast<std::size_t>(rows) * static_cast<unsigned>(k);
            const Buffer input(Halves(elements, 101U + static_cast<unsigned>(rows))),
                scratch(elements * 2 * (multi ? 2 : 1)),
                y(static_cast<std::size_t>(rows) * static_cast<unsigned>(n) * 4 * (multi ? 2 : 1));
            const ex::LinearOperands operands{.weights = weights,
                                              .x = input.address(),
                                              .a_had = scratch.address(),
                                              .y = y.address(),
                                              .output = output,
                                              .m = rows};
            const ex::MultiLinearOperands moperands{.first = weights,
                                                    .second = second,
                                                    .trellis_table = tables.address(),
                                                    .suh_table = tables.address() + 16,
                                                    .svh_table = tables.address() + 32,
                                                    .written = written,
                                                    .x = input.address(),
                                                    .a_had = scratch.address(),
                                                    .y = y.address(),
                                                    .output = output,
                                                    .m = rows};
            int selected = 0, old = 0;
            if (multi) {
              const auto s = ex::DefaultMultiGemmPlan(codebook, *capacity, rows, k, n, bits, output,
                                                      half, /*row_tiles=*/true);
              const auto o = ex::DefaultMultiGemmPlan(codebook, *capacity, rows, k, n, bits, output,
                                                      half, false);
              Require(s.has_value() && o.has_value(), "default multi plans");
              selected = s->shape;
              old = o->shape;
            } else {
              const auto s = ex::DefaultGemmPlan(codebook, *capacity, rows, k, n, bits, output,
                                                 false, half, /*row_tiles=*/true);
              const auto o = ex::DefaultGemmPlan(codebook, *capacity, rows, k, n, bits, output,
                                                 false, half, false);
              Require(s.has_value() && o.has_value(), "default plans");
              selected = s->shape;
              old = o->shape;
            }
            struct Arm {
              int shape;
              Grid grid;
              bool aa;
              std::vector<double> times;
              double rel = 0;
            };
            std::vector<Arm> arms;
            const auto run = [&](const Arm& arm) {
              if (multi)
                Launch(launch->MultiGemm(moperands, {.shape = arm.shape,
                                                     .blocks = arm.grid.blocks,
                                                     .concurrency = arm.grid.concurrency}));
              else
                Launch(launch->Gemm(operands, {.shape = arm.shape, .blocks = arm.grid.blocks}));
            };
            std::vector<float> reference;
            for (int shape = 1; shape <= ex::kShapes; ++shape) {
              const Grid grid = GridFor(*capacity, multi, out_index, rate, shape, k, n);
              if (grid.blocks <= 0) continue;
              Arm arm{shape, grid, false, {}, 0};
              run(arm);
              Cuda(cudaDeviceSynchronize());
              const auto got = Floats(
                  y, output,
                  static_cast<std::size_t>(rows) * static_cast<unsigned>(n) * (multi ? 2 : 1));
              if (reference.empty()) reference = got;
              arm.rel = RelativeRms(got, reference);
              if (arm.rel > kMaxRelativeRms) {
                std::println(stderr, "case {} shape {}: relative RMS {} against shape 1", case_id,
                             shape, arm.rel);
                Require(false, "a shape's output differs from shape 1's");
              }
              arms.push_back(arm);
              if (shape == old) arms.push_back(Arm{shape, grid, true, {}, arm.rel});
            }
            for (const auto& arm : arms)
              for (int warm = 0; warm < 3; ++warm) run(arm);
            for (int batch = 0; batch < kBatches; ++batch) {
              for (std::size_t i = 0; i < arms.size(); ++i) {
                auto& arm = arms[batch % 2 == 0 ? i : arms.size() - 1 - i];
                arm.times.push_back(Measure([&] { run(arm); }, kRepeats));
              }
            }
            for (auto& arm : arms) {
              std::ranges::sort(arm.times);
              std::println(
                  "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.3f},{:.3f},{:.3f},{:.6g},{},{}",
                  case_id, multi ? "mgemm" : "gemm", ex::UpstreamCodebook(codebook), bits,
                  half ? 1 : 0, output == ex::Output::kF32 ? "f32" : "f16", k, n, rows,
                  arm.aa ? "aa" : "arm", arm.shape, ex::kTileM[static_cast<std::size_t>(arm.shape)],
                  arm.grid.blocks, arm.grid.concurrency, arm.times[1], arm.times.front(),
                  arm.times.back(), arm.rel, arm.shape == selected ? 1 : 0,
                  arm.shape == old ? 1 : 0);
            }
            Finish(*execution, *stream);
          }
        }
      }
    }
  }
  Finish(*execution, *stream);
  launch.reset();
  Require(execution->DestroyStream(*stream).has_value(), "destroy stream");
}
