// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Identical baseline/candidate collector for the qualified QSA prep/pool kernels.
// Prospective protocol: experiments/qsa-preparation/README.md.
#include <cuda_runtime.h>

#include <array>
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
constexpr int kNodes = 64, kReplays = 64, kWarmups = 4, kSamples = 7;
[[noreturn]] void Fail(std::string_view message) {
  std::println(stderr, "QSA preparation screen failed: {}", message);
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
void Run(bool pooled, std::uint32_t d, std::uint32_t heads, std::uint32_t rows,
         std::uint32_t ratio) {
  auto execution = Must(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Must(execution->CreateStream());
  const auto native = Must(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);
  const auto align = [](std::size_t n) { return (n + 255) / 256 * 256; };
  const std::uint32_t past = pooled ? ratio - 1 : 137;
  const std::uint32_t cells = ((past + rows + ratio - 1) / ratio) * ratio;
  const std::uint32_t blocks = cells / ratio;
  const std::uint32_t step_blocks = (rows + ratio - 1) / ratio;
  const std::uint32_t first_block = past / ratio;
  const std::size_t input_values =
      pooled ? std::size_t{d} * cells : std::size_t{2} * d * heads * rows;
  const std::size_t output_values =
      pooled ? std::size_t{d} * blocks : std::size_t{d} * heads * rows;
  const std::size_t input_bytes = input_values * 4;
  const std::size_t weight_offset = align(input_bytes);
  const std::size_t position_offset = weight_offset + align(std::size_t{d} * 4);
  const std::size_t pos_elems = pooled ? std::size_t{rows} : std::size_t{4} * rows;
  const std::size_t block_pos_offset = position_offset + align(pos_elems * 4);
  const std::size_t output_offset = block_pos_offset + align(std::size_t{4} * step_blocks * 4);
  const std::size_t output_bytes = output_values * (pooled ? 2 : 4);
  const std::size_t marker_offset = output_offset + align(output_bytes);
  const std::size_t fixture_bytes = marker_offset + 256;
  void* allocation = nullptr;
  Check(cudaMalloc(&allocation, fixture_bytes));
  const auto address = reinterpret_cast<std::uintptr_t>(allocation);
  const std::vector<float> input(input_values, 0.25F), weights(d, 1.0F);
  std::vector<std::int32_t> positions(pos_elems);
  for (std::size_t i = 0; i < positions.size(); ++i)
    positions[i] = static_cast<std::int32_t>(past + i % rows);
  std::vector<std::int32_t> block_positions(std::size_t{4} * step_blocks);
  for (std::size_t s = 0; s < 4; ++s) {
    for (std::uint32_t lb = 0; lb < step_blocks; ++lb) {
      block_positions[s * step_blocks + lb] = static_cast<std::int32_t>((first_block + lb) * ratio);
    }
  }
  Check(cudaMemcpy(allocation, input.data(), input_bytes, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(reinterpret_cast<void*>(address + weight_offset), weights.data(), d * 4,
                   cudaMemcpyHostToDevice));
  Check(cudaMemcpy(reinterpret_cast<void*>(address + position_offset), positions.data(),
                   positions.size() * 4, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(reinterpret_cast<void*>(address + block_pos_offset), block_positions.data(),
                   block_positions.size() * 4, cudaMemcpyHostToDevice));
  Check(cudaMemset(reinterpret_cast<void*>(address + output_offset), 0, output_bytes));
  Check(cudaDeviceSynchronize());
  auto arena = Must(kg::TensorArena::Create(16));
  auto* x = ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, pooled ? d : 2 * d * heads,
                               pooled ? cells : rows);
  auto* weight = ggml_new_tensor_1d(arena.context(), GGML_TYPE_F32, d);
  auto* pos = ggml_new_tensor_1d(arena.context(), GGML_TYPE_I32, static_cast<std::int64_t>(pos_elems));
  auto* block_pos = ggml_new_tensor_1d(arena.context(), GGML_TYPE_I32, 4 * step_blocks);
  kg::TensorArena::Bind(x, address);
  kg::TensorArena::Bind(weight, address + weight_offset);
  kg::TensorArena::Bind(pos, address + position_offset);
  kg::TensorArena::Bind(block_pos, address + block_pos_offset);
  const float theta_scale = std::pow(10000000.0F, -2.0F / 64.0F);
  ggml_tensor* output = nullptr;
  ggml_tensor* node = nullptr;
  if (pooled) {
    output = ggml_new_tensor_2d(arena.context(), GGML_TYPE_BF16, d, blocks);
    kg::TensorArena::Bind(output, address + output_offset);
    node = kg::QsaPool(arena.context(), x, output, weight, pos, block_pos, ratio, 1e-6F,
                       theta_scale);
    kg::TensorArena::Bind(node, address + marker_offset);
  } else {
    node = kg::QsaPrep(arena.context(), x, weight, pos, d, heads, 2 * d, 1e-6F, theta_scale);
    output = node;
    kg::TensorArena::Bind(output, address + output_offset);
  }
  const auto run = [&](kg::LaunchContext& context) {
    return pooled ? kg::RunQsaPool(context, node) : kg::RunQsaPrep(context, node);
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
    std::vector<std::byte> values(output_bytes);
    Check(cudaMemcpy(values.data(), output->data, output_bytes, cudaMemcpyDeviceToHost));
    return values;
  };
  Must(run(*launch));
  finish();
  const auto expected = read();
  const double norm = 0.25 / std::sqrt(0.25 * 0.25 + 1e-6);
  const std::size_t groups = pooled ? blocks : std::size_t{heads} * rows;
  for (std::size_t g = 0; g < groups; ++g) {
    const bool written = !pooled || (g >= past / ratio && g < (past + rows) / ratio);
    const double position =
        pooled ? static_cast<double>(g * ratio) : static_cast<double>(past + g / heads);
    for (std::size_t i = 0; i < d; ++i) {
      double want = written ? norm : 0.0;
      if (written && i < 64) {
        const double theta = position * std::pow(static_cast<double>(theta_scale), i % 32);
        want *= i < 32 ? std::cos(theta) - std::sin(theta) : std::sin(theta) + std::cos(theta);
      }
      float got = 0;
      if (pooled) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, expected.data() + (g * d + i) * 2, 2);
        got = std::bit_cast<float>(std::uint32_t{bits} << 16U);
      } else
        std::memcpy(&got, expected.data() + (g * d + i) * 4, 4);
      if (!std::isfinite(got) || std::abs(got - want) > (pooled ? 0.008 : 0.0001))
        Fail("legacy output differs from the independent uniform-input oracle");
    }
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
      "{{\"event\":\"identity\",\"kind\":\"qsa_legacy\",\"pool\":{},\"d\":{},"
      "\"heads\":{},\"rows\":{},\"ratio\":{},\"nodes\":{},\"replays\":{},"
      "\"warmups\":{},\"samples\":{},\"device\":\"{}\",\"driver\":{},\"runtime\":{},"
      "\"registry_digest\":\"{}\",\"output_sha256\":\"{}\",\"fixture_bytes\":{},\"scratch_bytes\":"
      "0}}",
      pooled, d, heads, rows, ratio, kNodes, kReplays, kWarmups, kSamples, properties.name, driver,
      runtime, llmp::base::ToHex(registry.Digest()), llmp::base::ToHex(hash.Finish()),
      fixture_bytes);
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
    const auto written_bytes =
        pooled ? std::size_t{d} * ((past + rows) / ratio - past / ratio) * 2 : output_bytes;
    Check(cudaMemset(output->data, 0x7b, written_bytes));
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
  if (argc != 6) return 2;
  std::array<std::uint32_t, 5> p{};
  for (int i = 0; i < 5; ++i) {
    const std::string_view text(argv[i + 1]);
    const auto parsed =
        std::from_chars(text.data(), text.data() + text.size(), p[static_cast<std::size_t>(i)]);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) return 2;
  }
  // Collector fixture limits, not runtime capability bounds.
  if (p[0] > 1 || p[1] < 64 || p[1] > 512 || p[1] % 32 || p[2] == 0 || p[2] > 64 || p[3] == 0 ||
      p[3] > 512 || p[4] == 0 || p[4] > 32)
    return 2;
  Run(p[0] == 1, p[1], p[2], p[3], p[4]);
}
