// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Ordered reduction and sigmoid HC old/new screen; see experiments/hc-reduce/README.md.
// Build this identical collector against each source arm. No timing in CTest.
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <print>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "base/sha256.h"
#include "execution/registry.h"
#include "ggml.h"
#include "kernels/ggml/dsv4_weighted_reduce.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/tensors.h"
#include "providers/cuda/cuda_device_execution.h"

namespace {
namespace kg = llmp::kernels::ggml;
constexpr int kNodes = 128, kReplays = 128, kWarmups = 4, kSamples = 7;
[[noreturn]] void Fail(std::string_view message) {
  std::println(stderr, "HC/reduce screen failed: {}", message);
  std::abort();  // Supervisor retains process ownership until all work retires.
}
void Check(cudaError_t error) {
  if (error != cudaSuccess) Fail(cudaGetErrorString(error));
}
template <class T, class E>
T Must(std::expected<T, E> result) {
  if (!result) Fail("provider or kernel operation failed");
  if constexpr (!std::is_void_v<T>) return std::move(*result);
}
void Run(std::string_view kind, int rows) {
  auto execution = Must(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Must(execution->CreateStream());
  const auto native = Must(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);
  const bool reduce = kind == "reduce";
  const bool lo = kind == "lo";
  const bool norm = kind == "norm" || kind == "norm_bf16";
  const bool norm_mix = kind == "norm_mix";
  const bool hc_norm = norm || norm_mix;
  const bool bf16_output = lo || kind == "norm_bf16";
  const int width = reduce ? 4096 : (lo ? 320 : 2560);
  const int slots = reduce ? 6 : 4;
  const std::size_t input_values = static_cast<std::size_t>(width * slots * rows);
  const std::size_t output_values = static_cast<std::size_t>(width * rows * (norm ? slots : 1));
  const std::size_t input_bytes = input_values * 4;
  const std::size_t output_bytes = output_values * (bf16_output ? 2 : 4);
  void* allocation = nullptr;
  const std::size_t output_offset = (hc_norm ? 3 : 2) * input_bytes;
  const std::size_t fixture_bytes = output_offset + output_bytes;
  Check(cudaMalloc(&allocation, fixture_bytes));
  std::vector<float> initial(input_values, 0.25F);
  // Constant finite fixtures have a closed-form result in every shape.
  Check(cudaMemcpy(allocation, initial.data(), input_bytes, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(static_cast<char*>(allocation) + input_bytes, initial.data(), input_bytes,
                   cudaMemcpyHostToDevice));
  if (hc_norm) {
    Check(cudaMemcpy(static_cast<char*>(allocation) + 2 * input_bytes, initial.data(), input_bytes,
                     cudaMemcpyHostToDevice));
  }
  if (!reduce && !lo && !hc_norm) {
    std::vector<std::uint16_t> bf16(input_values, 0x3e80);  // BF16 0.25
    Check(cudaMemcpy(allocation, bf16.data(), input_values * 2, cudaMemcpyHostToDevice));
    Check(cudaMemcpy(static_cast<char*>(allocation) + input_bytes, bf16.data(), input_values * 2,
                     cudaMemcpyHostToDevice));
  }
  Check(cudaDeviceSynchronize());
  auto arena = Must(kg::TensorArena::Create(8));
  const auto base = reinterpret_cast<std::uintptr_t>(allocation);
  auto* x = (reduce || hc_norm)
                ? ggml_new_tensor_3d(arena.context(), GGML_TYPE_F32, width, slots, rows)
                : ggml_new_tensor_2d(arena.context(), lo ? GGML_TYPE_F32 : GGML_TYPE_BF16,
                                     lo ? width : width * slots, rows);
  auto* weights = hc_norm ? ggml_new_tensor_1d(arena.context(), GGML_TYPE_F32, width * slots)
                  : reduce
                      ? ggml_new_tensor_3d(arena.context(), GGML_TYPE_F32, 1, slots, rows)
                      : ggml_new_tensor_2d(arena.context(), GGML_TYPE_BF16, width * slots, rows);
  kg::TensorArena::Bind(x, base);
  kg::TensorArena::Bind(weights, base + input_bytes);
  auto* gate =
      hc_norm ? ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, width * slots, rows) : nullptr;
  if (gate) kg::TensorArena::Bind(gate, base + 2 * input_bytes);
  auto* gates = norm       ? kg::HcNorm(arena.context(), x, weights, 1e-5F,
                                        bf16_output ? GGML_TYPE_BF16 : GGML_TYPE_F32)
                : norm_mix ? kg::HcMix(arena.context(), x, weights, gate, 1e-5F)
                : reduce   ? kg::Dsv4OrderedReduce(arena.context(), x, weights)
                : lo       ? kg::HcLo(arena.context(), x, slots)
                           : kg::HcMixBf16(arena.context(), x, weights, slots);
  if (!gates) Fail("constructor refused fixed fixture");
  kg::TensorArena::Bind(gates, base + output_offset);
  const auto run = [&](kg::LaunchContext& context) {
    return norm       ? kg::RunHcNorm(context, gates)
           : norm_mix ? kg::RunHcMix(context, gates)
           : reduce   ? kg::RunDsv4OrderedReduce(context, gates)
           : lo       ? kg::RunHcLo(context, gates)
                      : kg::RunHcMixBf16(context, gates);
  };
  auto launch = Must(
      kg::LaunchContext::Create(0, *execution, stream, {.base = 0, .size = llmp::base::Bytes(0)}));
  const auto finish = [&] {
    const auto fence = Must(execution->Record(stream));
    Check(cudaStreamSynchronize(cuda_stream));
    if (Must(execution->Query(fence)) != llmp::providers::FenceState::kComplete)
      Fail("provider fence incomplete after stream synchronization");
    Must(execution->Release(fence));
  };
  const auto read = [&] {
    std::vector<std::uint8_t> values(output_bytes);
    Check(cudaMemcpy(values.data(), gates->data, values.size(), cudaMemcpyDeviceToHost));
    return values;
  };
  Must(run(*launch));
  finish();
  const auto expected = read();
  const double norm_value = 0.25 * 0.25 / std::sqrt(0.25 * 0.25 + 1e-5);
  const double want = norm       ? norm_value
                      : norm_mix ? norm_value / (1 + std::exp(-0.25))
                      : reduce   ? 0.0625 * slots
                      : lo       ? 0.0625 / (1 + std::exp(-0.0625))
                                 : 0.25 / (1 + std::exp(-0.25));
  for (std::size_t i = 0; i < output_values; ++i) {
    float got = 0;
    if (bf16_output) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, expected.data() + i * 2, 2);
      got = std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    } else {
      std::memcpy(&got, expected.data() + i * 4, 4);
    }
    if (!std::isfinite(got) || std::abs(got - want) > (bf16_output ? 0.0002 : 2e-6))
      Fail("fixed fixture output mismatch");
  }
  llmp::base::Sha256 hash;
  hash.Update(std::as_bytes(std::span(expected)));
  const auto registry = Must(llmp::execution::Registry::Create(kg::Implementations()));
  int driver = 0, runtime = 0;
  Check(cudaDriverGetVersion(&driver));
  Check(cudaRuntimeGetVersion(&runtime));
  cudaDeviceProp properties{};
  Check(cudaGetDeviceProperties(&properties, 0));
  std::println(
      "{{\"event\":\"identity\",\"kind\":\"{}\",\"rows\":{},\"nodes\":{},"
      "\"replays\":{},\"warmups\":{},\"samples\":{},\"device\":\"{}\","
      "\"driver\":{},\"runtime\":{},\"registry_digest\":\"{}\","
      "\"output_sha256\":\"{}\",\"fixture_bytes\":{},\"scratch_bytes\":0}}",
      kind, rows, kNodes, kReplays, kWarmups, kSamples, properties.name, driver, runtime,
      llmp::base::ToHex(registry.Digest()), llmp::base::ToHex(hash.Finish()), fixture_bytes);
  {
    auto graph = Must(
        launch->Capture([&](kg::LaunchContext& captured) -> std::expected<void, kg::KernelFailure> {
          for (int i = 0; i < kNodes; ++i) {
            if (auto result = run(captured); !result) return result;
          }
          return {};
        }));
    if (graph.nodes() != kNodes) Fail("capture has the wrong paid kernel count");
    // Poison output before a replay proves the captured graph writes the output.
    Check(cudaMemset(gates->data, 0x7b, output_bytes));
    Check(cudaDeviceSynchronize());
    Must(launch->Launch(graph));
    finish();
    if (read() != expected) Fail("captured output differs from the checked direct launch");
    {
      cudaEvent_t start = nullptr, stop = nullptr;
      Check(cudaEventCreate(&start));
      Check(cudaEventCreate(&stop));
      for (int sample = -kWarmups; sample < kSamples; ++sample) {
        Check(cudaEventRecord(start, cuda_stream));
        for (int replay = 0; replay < kReplays; ++replay) Must(launch->Launch(graph));
        Check(cudaEventRecord(stop, cuda_stream));
        Check(cudaEventSynchronize(stop));
        finish();
        float milliseconds = 0;
        Check(cudaEventElapsedTime(&milliseconds, start, stop));
        if (!(milliseconds > 0) || !std::isfinite(milliseconds)) Fail("invalid timer result");
        if (read() != expected) Fail("timed output differs from the checked direct launch");
        std::println("{{\"event\":\"sample\",\"sample\":{},\"ns_per_kernel\":{}}}", sample,
                     static_cast<double>(milliseconds) * 1e6 / (kNodes * kReplays));
      }
      Check(cudaEventDestroy(start));
      Check(cudaEventDestroy(stop));
    }
    finish();
  }
  launch.reset();
  Must(execution->DestroyStream(stream));
  Check(cudaFree(allocation));
  std::println("{{\"event\":\"complete\",\"validation_only\":{}}}", false);
}
}  // namespace
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const std::string_view kind(argv[1]);
  const int rows = std::atoi(argv[2]);
  if ((kind != "reduce" && kind != "fold" && kind != "lo" && kind != "norm" &&
       kind != "norm_bf16" && kind != "norm_mix") ||
      rows < 1 || rows > 64)
    return 2;
  Run(kind, rows);
}
