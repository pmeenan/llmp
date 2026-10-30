// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Bounded synthetic operator screen for EXL3 MCG/3inst K2/K3/K4 and mul1 K1..8. Each row
// compares GEMV and occupancy-selected GEMM on identical resident operands;
// K4 is a control, not a different checkpoint or a quantization-quality oracle.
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
#include <span>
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
    // Complete pageable-upload DMA before the provider's nonblocking stream.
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

// Finite signed FP16 values with nonuniform significands, exactly reproducible.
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

// Three matched batches, with alternating path order. Wall time includes
// dispatch and final device completion; no graph capture or hidden autotuning.
template <typename F>
double Measure(F&& launch) {
  constexpr int kRepeats = 100;
  Cuda(cudaDeviceSynchronize());
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < kRepeats; ++i) launch();
  Cuda(cudaDeviceSynchronize());
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
             .count() /
         kRepeats;
}
}  // namespace

int main() {
  Cuda(cudaSetDevice(0));
  cudaDeviceProp prop{};
  Cuda(cudaGetDeviceProperties(&prop, 0));
  int driver = 0, runtime = 0;
  Cuda(cudaDriverGetVersion(&driver));
  Cuda(cudaRuntimeGetVersion(&runtime));
  std::println("# device={},sm={}{},sms={},driver={},runtime={},repeats=100,batches=3", prop.name,
               prop.major, prop.minor, prop.multiProcessorCount, driver, runtime);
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
  std::println(
      "codebook,bits,k,n,rows,gemm_shape,gemm_blocks,gemv_config,gemv_blocks,gemm_us,gemv_us,"
      "relative_l2");
  for (const auto codebook : {llmp::format::Codebook::kMcg, llmp::format::Codebook::k3Inst,
                              llmp::format::Codebook::kMul1}) {
    for (int bits = 1; bits <= 8; ++bits) {
      if (codebook != llmp::format::Codebook::kMul1 && (bits < 2 || bits > 4)) continue;
      for (const auto [k, n] :
           {std::pair{256, 384}, std::pair{1536, 2304}, std::pair{4096, 12288}}) {
        std::vector<std::uint32_t> words(static_cast<std::size_t>(k) * static_cast<unsigned>(n) *
                                         static_cast<unsigned>(bits) / 32);
        std::uint32_t seed = 7919;
        for (auto& word : words) {
          seed = seed * 1664525U + 1013904223U;
          word = seed;
        }
        const Buffer codes(words), suh(Halves(static_cast<unsigned>(k), 17)),
            svh(Halves(static_cast<unsigned>(n), 41));
        const ex::Weights weights{.trellis = codes.address(),
                                  .suh = suh.address(),
                                  .svh = svh.address(),
                                  .k = k,
                                  .n = n,
                                  .bits = bits,
                                  .codebook = codebook};
        for (const int rows : {1, 4, 8}) {
          const auto elements = static_cast<std::size_t>(rows) * static_cast<unsigned>(k);
          const Buffer input(Halves(elements, 101)), scratch(elements * 2),
              output(static_cast<std::size_t>(rows) * static_cast<unsigned>(n) * 4);
          const ex::LinearOperands operands{.weights = weights,
                                            .x = input.address(),
                                            .a_had = scratch.address(),
                                            .y = output.address(),
                                            .output = ex::Output::kF32,
                                            .m = rows};
          const auto gemm =
              ex::DefaultGemmPlan(codebook, *capacity, rows, k, n, bits, ex::Output::kF32);
          const auto gemv = launch->UpstreamGemv(weights, ex::Output::kF32, rows);
          Require(gemm.has_value() && gemv.has_value(), "plans");
          const auto run_gemm = [&] { Launch(launch->Gemm(operands, *gemm)); };
          run_gemm();
          Cuda(cudaDeviceSynchronize());
          const auto reference = output.Read();
          std::array<double, 3> gm{}, gv{};
          double relative = 0;
          if (*gemv) {
            const auto run_gemv = [&] { Launch(launch->Gemv(operands, **gemv)); };
            run_gemv();
            Cuda(cudaDeviceSynchronize());
            const auto actual = output.Read();
            double norm = 0, error = 0;
            for (std::size_t i = 0; i < reference.size(); ++i) {
              norm += static_cast<double>(reference[i]) * reference[i];
              const double diff = static_cast<double>(actual[i]) - reference[i];
              error += diff * diff;
            }
            relative = std::sqrt(error / norm);
            Require(std::isfinite(relative) && relative <= 0x1p-8, "GEMV/GEMM numerical control");
            for (int warm = 0; warm < 10; ++warm) {
              run_gemm();
              run_gemv();
            }
            for (std::size_t repeat = 0; repeat < gm.size(); ++repeat) {
              if (repeat % 2 == 0) {
                gm[repeat] = Measure(run_gemm);
                gv[repeat] = Measure(run_gemv);
              } else {
                gv[repeat] = Measure(run_gemv);
                gm[repeat] = Measure(run_gemm);
              }
            }
          } else {
            for (int warm = 0; warm < 10; ++warm) run_gemm();
            for (auto& value : gm) value = Measure(run_gemm);
          }
          std::ranges::sort(gm);
          std::ranges::sort(gv);
          std::println("{},{},{},{},{},{},{},{},{},{:.3f},{:.3f},{:.7f}",
                       ex::UpstreamCodebook(codebook), bits, k, n, rows, gemm->shape, gemm->blocks,
                       *gemv ? (**gemv).config : -1, *gemv ? (**gemv).blocks : 0, gm[1], gv[1],
                       relative);
          Finish(*execution, *stream);
        }
      }
    }
  }
  Finish(*execution, *stream);
  launch.reset();
  Require(execution->DestroyStream(*stream).has_value(), "destroy stream");
}
