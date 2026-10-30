// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Identical baseline/candidate collector for legacy QSA indexer selection.
// Prospective protocol: docs/experiments/qsa-indexer/README.md.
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
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/tensors.h"
#include "providers/cuda/cuda_device_execution.h"

namespace {
namespace kg = llmp::kernels::ggml;
constexpr int kNodes = 16, kReplays = 32, kWarmups = 4, kSamples = 7;
[[noreturn]] void Fail(std::string_view message) {
  std::println(stderr, "QSA indexer screen failed: {}", message);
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
void Run(std::uint32_t rows, std::uint32_t blocks) {
  auto execution = Must(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Must(execution->CreateStream());
  const auto native = Must(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);
  constexpr std::int64_t d = 128, heads = 4, ratio = 4, width = 7;
  const kg::QsaTopKLayout layout{.t = rows, .n_blocks = blocks, .width = width, .ratio = ratio};
  const auto align = kg::QsaTopKLayout::Align;
  const auto query_bytes = static_cast<std::uint64_t>(rows * d * heads * 4);
  const auto key_offset = align(query_bytes);
  const auto position_offset = key_offset + align(blocks * d * 2);
  const auto raw_offset = position_offset + align(rows * 4 * 4);
  const auto norm_offset = raw_offset + align(d * ratio * 4);
  const auto marker_offset = norm_offset + align(d * 4);
  const auto output_offset = marker_offset + 256;
  const auto output_bytes = static_cast<std::uint64_t>(kg::QsaTopKRow(width) * rows * 4);
  const auto scratch_offset = output_offset + align(output_bytes);
  const auto fixture_bytes = scratch_offset + layout.bytes();
  void* allocation = nullptr;
  Check(cudaMalloc(&allocation, fixture_bytes));
  Check(cudaMemset(allocation, 0, fixture_bytes));
  const std::vector<std::int32_t> positions(rows * 4,
                                            static_cast<std::int32_t>(blocks * ratio - 1));
  Check(cudaMemcpy(static_cast<char*>(allocation) + position_offset, positions.data(),
                   positions.size() * 4, cudaMemcpyHostToDevice));
  Check(cudaDeviceSynchronize());
  auto arena = Must(kg::TensorArena::Create(16));
  const auto address = reinterpret_cast<std::uintptr_t>(allocation);
  auto* query = ggml_new_tensor_3d(arena.context(), GGML_TYPE_F32, d, heads, rows);
  auto* keys = ggml_new_tensor_2d(arena.context(), GGML_TYPE_BF16, d, blocks);
  auto* pos = ggml_new_tensor_1d(arena.context(), GGML_TYPE_I32, rows * 4);
  auto* raw = ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, d, ratio);
  auto* norm = ggml_new_tensor_1d(arena.context(), GGML_TYPE_F32, d);
  kg::TensorArena::Bind(query, address);
  kg::TensorArena::Bind(keys, address + key_offset);
  kg::TensorArena::Bind(pos, address + position_offset);
  kg::TensorArena::Bind(raw, address + raw_offset);
  kg::TensorArena::Bind(norm, address + norm_offset);
  auto* pool = kg::QsaPool(arena.context(), raw, keys, norm, pos, ratio, 1e-6F, 0.5F);
  kg::TensorArena::Bind(pool, address + marker_offset);
  auto* output = kg::QsaTopK(arena.context(), query, keys, pos, pool, blocks, width, ratio);
  kg::TensorArena::Bind(output, address + output_offset);
  if (kg::PlanQsaTopK(output) != layout.bytes()) Fail("scratch accounting differs");
  const auto run = [&](kg::LaunchContext& context) { return kg::RunQsaTopK(context, output); };
  auto launch = Must(kg::LaunchContext::Create(
      0, *execution, stream,
      {.base = address + scratch_offset, .size = llmp::base::Bytes(layout.bytes())}));
  const auto finish = [&] {
    const auto fence = Must(execution->Record(stream));
    Check(cudaStreamSynchronize(cuda_stream));
    if (Must(execution->Query(fence)) != llmp::providers::FenceState::kComplete)
      Fail("provider fence incomplete after stream synchronization");
    Must(execution->Release(fence));
  };
  const auto read = [&] {
    std::vector<std::int32_t> values(static_cast<std::size_t>(kg::QsaTopKRow(width)) * rows);
    Check(cudaMemcpy(values.data(), output->data, output_bytes, cudaMemcpyDeviceToHost));
    return values;
  };
  Must(run(*launch));
  finish();
  const auto expected = read();
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const auto cell = static_cast<std::int32_t>(i % kg::QsaTopKRow(width));
    if (expected[i] != (cell < width ? cell : -1)) Fail("tied selection differs from lower cells");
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
      "{{\"event\":\"identity\",\"kind\":\"qsa_indexer_legacy\",\"rows\":{},\"blocks\":{},"
      "\"nodes\":{},\"replays\":{},\"warmups\":{},\"samples\":{},\"device\":\"{}\","
      "\"driver\":{},\"runtime\":{},\"registry_digest\":\"{}\","
      "\"output_sha256\":\"{}\",\"fixture_bytes\":{},\"scratch_bytes\":{}}}",
      rows, blocks, kNodes, kReplays, kWarmups, kSamples, properties.name, driver, runtime,
      llmp::base::ToHex(registry.Digest()), llmp::base::ToHex(hash.Finish()), fixture_bytes,
      layout.bytes());
  {
    auto graph = Must(
        launch->Capture([&](kg::LaunchContext& captured) -> std::expected<void, kg::KernelFailure> {
          for (int i = 0; i < kNodes; ++i) {
            if (auto result = run(captured); !result) return result;
          }
          return {};
        }));
    if (graph.nodes() != kNodes * (layout.tiles() == 1 ? 3U : 4U))
      Fail("capture has the wrong paid kernel count");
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
        std::println("{{\"event\":\"sample\",\"sample\":{},\"ns_per_selection\":{}}}", sample,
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
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || rows == 0) return 2;
  const std::string_view block_text(argv[2]);
  std::uint32_t blocks = 0;
  const auto block_parsed =
      std::from_chars(block_text.data(), block_text.data() + block_text.size(), blocks);
  if (block_parsed.ec != std::errc{} || block_parsed.ptr != block_text.data() + block_text.size())
    return 2;
  if (!((rows == 1 && blocks == 256) || (rows == 17 && blocks == 256) ||
        (rows == 3 && blocks == 8193)))
    return 2;
  Run(rows, blocks);
}
