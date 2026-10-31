// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Identical baseline/candidate collector for the qualified three-tap history.
// Prospective protocol: experiments/gdn-history/README.md.
#include <cuda_runtime.h>

#include <bit>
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
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/tensors.h"
#include "providers/cuda/cuda_device_execution.h"

namespace {
namespace kg = llmp::kernels::ggml;
constexpr int kNodes = 64, kReplays = 32, kWarmups = 3, kSamples = 7;
[[noreturn]] void Fail(std::string_view message) {
  std::println(stderr, "history screen failed: {}", message);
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
void Run(std::uint32_t rows, bool bf16) {
  auto execution = Must(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Must(execution->CreateStream());
  const auto native = Must(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);
  constexpr std::uint64_t channels = 10240, taps = 3;
  const std::size_t count = channels * rows;
  const std::size_t input_bytes = count * (bf16 ? 2 : 4);
  const std::size_t output_bytes = channels * taps * sizeof(float);
  const auto history_offset = (input_bytes + 255) / 256 * 256;
  const auto output_offset = history_offset + output_bytes;
  const auto fixture_bytes = output_offset + output_bytes;
  void* allocation = nullptr;
  Check(cudaMalloc(&allocation, fixture_bytes));
  std::vector<float> values(count), history(channels * taps);
  std::vector<std::uint16_t> packed(count);
  for (std::size_t i = 0; i < count; ++i) {
    values[i] = static_cast<float>(static_cast<int>(i % 113) - 56) / 64.0F;
    packed[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(values[i]) >> 16U);
  }
  for (std::size_t i = 0; i < history.size(); ++i)
    history[i] = static_cast<float>(static_cast<int>(i % 79) - 39) / 32.0F;
  Check(cudaMemcpy(allocation, bf16 ? static_cast<const void*>(packed.data()) : values.data(),
                   input_bytes, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(static_cast<char*>(allocation) + history_offset, history.data(), output_bytes,
                   cudaMemcpyHostToDevice));
  Check(cudaDeviceSynchronize());
  auto arena = Must(kg::TensorArena::Create(8));
  auto* input =
      ggml_new_tensor_2d(arena.context(), bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F32, channels, rows);
  auto* old = ggml_new_tensor_1d(arena.context(), GGML_TYPE_F32, channels * taps);
  const auto address = reinterpret_cast<std::uintptr_t>(allocation);
  kg::TensorArena::Bind(input, address);
  kg::TensorArena::Bind(old, address + history_offset);
  auto* output = kg::GdnHistory(arena.context(), input, taps, rows < taps ? old : nullptr);
  if (!output) Fail("metadata rejected");
  kg::TensorArena::Bind(output, address + output_offset);
  const auto run = [&](kg::LaunchContext& context) { return kg::RunGdnHistory(context, output); };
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
  for (std::size_t c = 0; c < channels; ++c) {
    for (std::size_t j = 0; j < taps; ++j) {
      const auto at = rows + j;
      const auto wanted = at < taps ? history[c * taps + at] : values[(at - taps) * channels + c];
      float got = 0;
      std::memcpy(&got, expected.data() + (c * taps + j) * sizeof(float), sizeof(float));
      if (std::bit_cast<std::uint32_t>(got) != std::bit_cast<std::uint32_t>(wanted))
        Fail("independent history reference disagrees");
    }
  }
  llmp::base::Sha256 hash;
  hash.Update(expected);
  const auto registry = Must(llmp::execution::Registry::Create(kg::Implementations()));
  int driver = 0, runtime = 0;
  Check(cudaDriverGetVersion(&driver));
  Check(cudaRuntimeGetVersion(&runtime));
  cudaDeviceProp properties{};
  Check(cudaGetDeviceProperties(&properties, 0));
  std::println(
      "{{\"event\":\"identity\",\"kind\":\"gdn_history_legacy\",\"rows\":{},\"bf16\":{},"
      "\"nodes\":{},\"replays\":{},\"warmups\":{},\"samples\":{},\"device\":\"{}\","
      "\"driver\":{},\"runtime\":{},\"registry_digest\":\"{}\","
      "\"output_sha256\":\"{}\",\"fixture_bytes\":{},\"scratch_bytes\":0}}",
      rows, bf16, kNodes, kReplays, kWarmups, kSamples, properties.name, driver, runtime,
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
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
      (rows != 1 && rows != 64))
    return 2;
  const std::string_view type(argv[2]);
  if (type != "f32" && type != "bf16") return 2;
  Run(rows, type == "bf16");
}
