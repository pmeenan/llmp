// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Identical baseline/candidate collector for the unchanged four-stream
// Sinkhorn helper. The prospective protocol is in experiments/sinkhorn/README.md.
#include <cuda_runtime.h>

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/tensors.h"
#include "providers/cuda/cuda_device_execution.h"

namespace {
namespace kg = llmp::kernels::ggml;
constexpr int kNodes = 128, kReplays = 128, kWarmups = 4, kSamples = 7;
[[noreturn]] void Fail(std::string_view message) {
  std::println(stderr, "Sinkhorn screen failed: {}", message);
  std::abort();  // Supervisor keeps owners protected until the process retires.
}
void Check(cudaError_t error) {
  if (error != cudaSuccess) Fail(cudaGetErrorString(error));
}
template <class T, class E>
T Must(std::expected<T, E> result) {
  if (!result) Fail("provider or kernel operation failed");
  if constexpr (!std::is_void_v<T>) return std::move(*result);
}
void Run(std::uint32_t rows) {
  auto execution = Must(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Must(execution->CreateStream());
  const auto native = Must(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);
  const std::size_t input_bytes = std::size_t{24} * rows * sizeof(float);
  const std::size_t output_bytes = std::size_t{16} * rows * sizeof(float);
  const std::size_t scale_offset = input_bytes;
  const std::size_t base_offset = scale_offset + 3 * sizeof(float);
  const std::size_t output_offset = base_offset + 24 * sizeof(float);
  const std::size_t fixture_bytes = output_offset + output_bytes;
  void* allocation = nullptr;
  Check(cudaMalloc(&allocation, fixture_bytes));
  const std::vector<float> mixes_values(std::size_t{24} * rows, 0.25F);
  const std::vector<float> scale_values{0.2F, 0.3F, 0.6F};
  const std::vector<float> base_values(24, 0.01F);
  Check(cudaMemcpy(allocation, mixes_values.data(), input_bytes, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(static_cast<char*>(allocation) + scale_offset, scale_values.data(), 12,
                   cudaMemcpyHostToDevice));
  Check(cudaMemcpy(static_cast<char*>(allocation) + base_offset, base_values.data(), 96,
                   cudaMemcpyHostToDevice));
  Check(cudaDeviceSynchronize());
  auto arena = Must(kg::TensorArena::Create(8));
  auto* mixes = ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, 24, rows);
  auto* scale = ggml_new_tensor_1d(arena.context(), GGML_TYPE_F32, 3);
  auto* bias = ggml_new_tensor_1d(arena.context(), GGML_TYPE_F32, 24);
  const auto address = reinterpret_cast<std::uintptr_t>(allocation);
  kg::TensorArena::Bind(mixes, address);
  kg::TensorArena::Bind(scale, address + scale_offset);
  kg::TensorArena::Bind(bias, address + base_offset);
  auto* output = ggml_dsv4_hc_comb(arena.context(), mixes, scale, bias, 1e-6F, 20);
  kg::TensorArena::Bind(output, address + output_offset);
  const auto run = [&](kg::LaunchContext& context) { return kg::HcComb(context, output); };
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
    std::vector<float> values(std::size_t{16} * rows);
    Check(cudaMemcpy(values.data(), output->data, output_bytes, cudaMemcpyDeviceToHost));
    return values;
  };
  Must(run(*launch));
  finish();
  const auto expected = read();
  for (const float value : expected)
    if (!std::isfinite(value) || std::abs(value - 0.25F) > 1e-6F)
      Fail("symmetric matrix differs from its known quarter weights");
  llmp::base::Sha256 hash;
  hash.Update(std::as_bytes(std::span(expected)));
  const auto registry = Must(llmp::execution::Registry::Create(kg::Implementations()));
  int driver = 0, runtime = 0;
  Check(cudaDriverGetVersion(&driver));
  Check(cudaRuntimeGetVersion(&runtime));
  cudaDeviceProp properties{};
  Check(cudaGetDeviceProperties(&properties, 0));
  std::println(
      "{{\"event\":\"identity\",\"kind\":\"sinkhorn_legacy\",\"rows\":{},\"iterations\":20,"
      "\"nodes\":{},\"replays\":{},\"warmups\":{},\"samples\":{},\"device\":\"{}\","
      "\"driver\":{},\"runtime\":{},\"registry_digest\":\"{}\","
      "\"output_sha256\":\"{}\",\"fixture_bytes\":{},\"scratch_bytes\":0}}",
      rows, kNodes, kReplays, kWarmups, kSamples, properties.name, driver, runtime,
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
    Check(cudaMemset(output->data, 0x7b, output_bytes));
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
  if (argc != 2) return 2;
  const std::string_view text(argv[1]);
  std::uint32_t rows = 0;
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), rows);
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || rows == 0) return 2;
  Run(rows);
}
