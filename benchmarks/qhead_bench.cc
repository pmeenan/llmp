// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Identical baseline/candidate collector for the qualified Q-head corridor.
// Prospective protocol: experiments/qhead-capability/README.md.
#include <cuda_runtime.h>

#include <charconv>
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
#include "kernels/ggml/dsv4_qhead.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/tensors.h"
#include "providers/cuda/cuda_device_execution.h"

namespace {
namespace kg = llmp::kernels::ggml;
constexpr int kNodes = 16, kReplays = 8, kWarmups = 3, kSamples = 7;
[[noreturn]] void Fail(std::string_view message) {
  std::println(stderr, "Q-head screen failed: {}", message);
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
void Run(std::uint32_t rows, bool half) {
  auto execution = Must(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Must(execution->CreateStream());
  const auto native = Must(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);
  const std::size_t count = std::size_t{512} * 64 * rows;
  const std::size_t input_bytes = count * sizeof(float);
  const std::size_t output_bytes = count * (half ? sizeof(ggml_fp16_t) : sizeof(float));
  const std::size_t positions_offset = input_bytes;
  const std::size_t output_offset =
      (positions_offset + rows * sizeof(std::int32_t) + 255) / 256 * 256;
  const std::size_t fixture_bytes = output_offset + output_bytes;
  void* allocation = nullptr;
  Check(cudaMalloc(&allocation, fixture_bytes));
  std::vector<float> values(count);
  for (std::size_t i = 0; i < count; ++i)
    values[i] = static_cast<float>(static_cast<int>(i % 113) - 56) / 64.0F;
  std::vector<std::int32_t> positions(rows);
  for (std::uint32_t row = 0; row < rows; ++row)
    positions[row] = static_cast<std::int32_t>(row + 97);
  Check(cudaMemcpy(allocation, values.data(), input_bytes, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(static_cast<char*>(allocation) + positions_offset, positions.data(),
                   rows * sizeof(std::int32_t), cudaMemcpyHostToDevice));
  Check(cudaDeviceSynchronize());
  auto arena = Must(kg::TensorArena::Create(8));
  auto* input = ggml_new_tensor_3d(arena.context(), GGML_TYPE_F32, 512, 64, rows);
  auto* pos = ggml_new_tensor_1d(arena.context(), GGML_TYPE_I32, rows);
  const auto address = reinterpret_cast<std::uintptr_t>(allocation);
  kg::TensorArena::Bind(input, address);
  kg::TensorArena::Bind(pos, address + positions_offset);
  auto* output = kg::Dsv4QHead(arena.context(), input, pos,
                               {.eps = 1e-6F,
                                .original_context = 65536,
                                .base = 1000000,
                                .scale = 0.125F,
                                .extension = 1,
                                .attention = 1.25F,
                                .beta_fast = 32,
                                .beta_slow = 1},
                               half ? GGML_TYPE_F16 : GGML_TYPE_F32);
  if (!output) Fail("metadata rejected");
  kg::TensorArena::Bind(output, address + output_offset);
  const auto run = [&](kg::LaunchContext& context) { return kg::RunDsv4QHead(context, output); };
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
    std::vector<std::byte> result(output_bytes);
    Check(cudaMemcpy(result.data(), output->data, output_bytes, cudaMemcpyDeviceToHost));
    return result;
  };
  Must(run(*launch));
  finish();
  const auto expected = read();
  for (std::size_t i = 0; i < count; ++i) {
    float value = 0;
    if (half) {
      ggml_fp16_t encoded{};
      std::memcpy(&encoded, expected.data() + i * sizeof(encoded), sizeof(encoded));
      value = ggml_fp16_to_fp32(encoded);
    } else {
      std::memcpy(&value, expected.data() + i * sizeof(value), sizeof(value));
    }
    if (!std::isfinite(value)) Fail("nonfinite output");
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
      "{{\"event\":\"identity\",\"kind\":\"qhead_legacy\",\"rows\":{},\"f16\":{},"
      "\"nodes\":{},\"replays\":{},\"warmups\":{},\"samples\":{},\"device\":\"{}\","
      "\"driver\":{},\"runtime\":{},\"registry_digest\":\"{}\","
      "\"output_sha256\":\"{}\",\"fixture_bytes\":{},\"scratch_bytes\":0}}",
      rows, half, kNodes, kReplays, kWarmups, kSamples, properties.name, driver, runtime,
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
  if (argc != 3) return 2;
  const std::string_view text(argv[1]);
  std::uint32_t rows = 0;
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), rows);
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || rows < 16 ||
      rows > 8192)
    return 2;
  const std::string_view type(argv[2]);
  if (type != "f32" && type != "f16") return 2;
  Run(rows, type == "f16");
}
