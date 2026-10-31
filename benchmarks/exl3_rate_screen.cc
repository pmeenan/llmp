// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Bounded synthetic operator screen for EXL3 MCG, 3inst and mul1 integer rates K1..8. Each row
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
#include <format>
#include <fstream>
#include <memory>
#include <print>
#include <span>
#include <string>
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

struct CaseRecord {
  std::string codebook;
  int bits = 0;
  int k = 0;
  int n = 0;
  int rows = 0;
  int gemm_shape = 0;
  int gemm_blocks = 0;
  int gemv_config = -1;
  int gemv_blocks = 0;
  double gemm_us = 0.0;
  double gemv_us = 0.0;
  double relative_l2 = 0.0;
  bool has_gemv = false;
};

std::string_view CodebookName(llmp::format::Codebook cb) {
  switch (cb) {
    case llmp::format::Codebook::kNone:
      return "none";
    case llmp::format::Codebook::kMcg:
      return "mcg";
    case llmp::format::Codebook::k3Inst:
      return "3inst";
    case llmp::format::Codebook::kMul1:
      return "mul1";
  }
  return "unknown";
}

void WriteJsonReport(const std::string& path, const std::vector<CaseRecord>& cases) {
  std::ofstream out(path);
  Require(out.is_open(), "open json output file");

  int gemv_cases = 0;
  int gemm_fallback_cases = 0;
  int gemv_over_10_percent = 0;
  double max_paired_relative_l2 = 0.0;

  for (const auto& c : cases) {
    if (c.has_gemv) {
      ++gemv_cases;
      if (c.relative_l2 > max_paired_relative_l2) {
        max_paired_relative_l2 = c.relative_l2;
      }
      if (c.gemv_us > 1.10 * c.gemm_us) {
        ++gemv_over_10_percent;
      }
    } else {
      ++gemm_fallback_cases;
    }
  }

  out << "{\n";
  out << "  \"schema\": 1,\n";
  out << "  \"experiment\": \"M3.5 U7d complete integer EXL3 device coverage\",\n";
  out << "  \"date\": \"2026-10-31\",\n";
  out << "  \"host\": \"spark\",\n";
  out << "  \"screen\": {\n";
  out << std::format("    \"exact_cases\": {},\n", cases.size());
  out << std::format("    \"gemv_cases\": {},\n", gemv_cases);
  out << std::format("    \"gemm_fallback_cases\": {},\n", gemm_fallback_cases);
  out << "    \"rows\": [\n      1,\n      4,\n      8\n    ],\n";
  out << "    \"matrix_shapes\": [\n";
  out << "      [\n        256,\n        384\n      ],\n";
  out << "      [\n        1536,\n        2304\n      ],\n";
  out << "      [\n        4096,\n        12288\n      ]\n";
  out << "    ],\n";
  out << "    \"warmup_pairs\": 10,\n";
  out << "    \"batches\": 3,\n";
  out << "    \"launches_per_batch\": 100,\n";
  out << "    \"statistic\": \"median wall microseconds including dispatch and completion, "
         "alternating pair order\",\n";
  out << "    \"relative_l2_limit\": 0.00390625,\n";
  out << std::format("    \"max_paired_relative_l2\": {:.7f},\n", max_paired_relative_l2);
  out << std::format("    \"gemv_over_10_percent_slower_cases\": {},\n", gemv_over_10_percent);

  out << "    \"aggregates\": [\n";
  bool first_agg = true;
  for (const auto codebook_name : {"mcg", "3inst", "mul1"}) {
    for (int bits = 1; bits <= 8; ++bits) {
      if (!first_agg) out << ",\n";
      first_agg = false;

      int agg_cases = 0;
      int agg_gemv_cases = 0;
      int agg_gemm_fallback = 0;
      double gemm_us_min = 1e9;
      double gemm_us_max = 0.0;
      double gemv_to_gemm_min = 1e9;
      double gemv_to_gemm_max = 0.0;
      double agg_max_l2 = 0.0;

      for (const auto& c : cases) {
        if (c.codebook == codebook_name && c.bits == bits) {
          ++agg_cases;
          gemm_us_min = std::min(gemm_us_min, c.gemm_us);
          gemm_us_max = std::max(gemm_us_max, c.gemm_us);
          if (c.has_gemv) {
            ++agg_gemv_cases;
            const double ratio = c.gemv_us / c.gemm_us;
            gemv_to_gemm_min = std::min(gemv_to_gemm_min, ratio);
            gemv_to_gemm_max = std::max(gemv_to_gemm_max, ratio);
            agg_max_l2 = std::max(agg_max_l2, c.relative_l2);
          } else {
            ++agg_gemm_fallback;
          }
        }
      }

      out << "      {\n";
      out << std::format("        \"codebook\": \"{}\",\n", codebook_name);
      out << std::format("        \"bits\": {},\n", bits);
      out << std::format("        \"cases\": {},\n", agg_cases);
      out << std::format("        \"gemv_cases\": {},\n", agg_gemv_cases);
      out << std::format("        \"gemm_fallback_cases\": {},\n", agg_gemm_fallback);
      out << std::format("        \"gemm_us_min\": {:.3f},\n", gemm_us_min);
      out << std::format("        \"gemm_us_max\": {:.3f},\n", gemm_us_max);
      if (agg_gemv_cases > 0) {
        out << std::format("        \"gemv_to_gemm_min\": {:.16f},\n", gemv_to_gemm_min);
        out << std::format("        \"gemv_to_gemm_max\": {:.16f},\n", gemv_to_gemm_max);
        out << std::format("        \"max_paired_relative_l2\": {:.7f}\n", agg_max_l2);
      } else {
        out << "        \"gemv_to_gemm_min\": null,\n";
        out << "        \"gemv_to_gemm_max\": null,\n";
        out << "        \"max_paired_relative_l2\": null\n";
      }
      out << "      }";
    }
  }
  out << "\n    ],\n";
  out << "    \"scope\": \"Synthetic production-kernel operator screen; no new checkpoint/model "
         "quality or end-to-end/prefill competitiveness qualification.\"\n";
  out << "  }\n";
  out << "}\n";
}
}  // namespace

int main(int argc, char** argv) {
  const std::string json_path = (argc > 1) ? argv[1] : "";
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
  std::vector<CaseRecord> records;
  records.reserve(216);
  for (const auto codebook : {llmp::format::Codebook::kMcg, llmp::format::Codebook::k3Inst,
                              llmp::format::Codebook::kMul1}) {
    for (int bits = 1; bits <= 8; ++bits) {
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
          records.push_back(CaseRecord{
              .codebook = std::string(CodebookName(codebook)),
              .bits = bits,
              .k = k,
              .n = n,
              .rows = rows,
              .gemm_shape = gemm->shape,
              .gemm_blocks = gemm->blocks,
              .gemv_config = *gemv ? (**gemv).config : -1,
              .gemv_blocks = *gemv ? (**gemv).blocks : 0,
              .gemm_us = gm[1],
              .gemv_us = *gemv ? gv[1] : 0.0,
              .relative_l2 = relative,
              .has_gemv = gemv->has_value(),
          });
          Finish(*execution, *stream);
        }
      }
    }
  }
  Finish(*execution, *stream);
  launch.reset();
  Require(execution->DestroyStream(*stream).has_value(), "destroy stream");

  if (!json_path.empty()) {
    WriteJsonReport(json_path, records);
  }
}
