// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Identical baseline/candidate collector for the full four-stream HC preparation.
// Prospective protocol: experiments/hc-full-preparation/README.md.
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
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/tensors.h"
#include "providers/cuda/cuda_device_execution.h"

namespace {
namespace kg = llmp::kernels::ggml;
constexpr int kNodes = 64, kReplays = 64, kWarmups = 4, kSamples = 7;
[[noreturn]] void Fail(std::string_view message) {
  std::println(stderr, "HC preparation screen failed: {}", message);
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
void Run(std::uint32_t width, std::uint32_t rows, ggml_type encoding) {
  auto execution = Must(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Must(execution->CreateStream());
  const auto native = Must(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);
  const auto flat = std::size_t{width} * 4;
  const auto align = [](std::size_t n) { return (n + 255) / 256 * 256; };
  const auto x_bytes = flat * rows * 4;
  const auto fn_offset = align(x_bytes);
  const auto fn_bytes = flat * 24 * ggml_type_size(encoding);
  const auto scale_offset = fn_offset + align(fn_bytes);
  const auto base_offset = scale_offset + 256;
  const auto norm_offset = base_offset + 256;
  const auto partial_offset = norm_offset + align(width * 4);
  const auto partial_bytes = std::size_t{25} * kg::kDsv4HcChunks * rows * 4;
  const auto output_offset = partial_offset + align(partial_bytes);
  const auto output_bytes = (std::size_t{width} + kg::kDsv4HcTail) * rows * 4;
  const auto fixture_bytes = output_offset + align(output_bytes);
  void* allocation = nullptr;
  Check(cudaMalloc(&allocation, fixture_bytes));
  const auto address = reinterpret_cast<std::uintptr_t>(allocation);
  auto arena = Must(kg::TensorArena::Create(16));
  auto* c = arena.context();
  auto* x = ggml_new_tensor_3d(c, GGML_TYPE_F32, width, 4, rows);
  auto* fn = ggml_new_tensor_2d(c, encoding, static_cast<std::int64_t>(flat), 24);
  auto* scale = ggml_new_tensor_1d(c, GGML_TYPE_F32, 3);
  auto* bias = ggml_new_tensor_1d(c, GGML_TYPE_F32, 24);
  auto* norm = ggml_new_tensor_1d(c, GGML_TYPE_F32, width);
  kg::TensorArena::Bind(x, address);
  kg::TensorArena::Bind(fn, address + fn_offset);
  kg::TensorArena::Bind(scale, address + scale_offset);
  kg::TensorArena::Bind(bias, address + base_offset);
  kg::TensorArena::Bind(norm, address + norm_offset);
  auto* partial = kg::Dsv4HcMix(c, x, fn);
  auto* output = kg::Dsv4HcPre(c, partial, x, scale, bias, norm, 1e-6F, 1e-6F, 20);
  if (!partial || !output) Fail("descriptor construction");
  kg::TensorArena::Bind(partial, address + partial_offset);
  kg::TensorArena::Bind(output, address + output_offset);
  const std::vector<float> x_values(flat * rows, 0.25F);
  const std::vector<float> fn_values(flat * 24, 0.01F / static_cast<float>(flat));
  const std::vector<float> scale_values{0.2F, 0.3F, 0.6F}, base_values(24, 0.01F);
  const std::vector<float> norm_values(width, 1.0F);
  std::vector<std::byte> encoded(fn_bytes);
  float weight = fn_values[0];
  if (encoding == GGML_TYPE_F32)
    std::memcpy(encoded.data(), fn_values.data(), fn_bytes);
  else if (encoding == GGML_TYPE_F16) {
    const auto value = ggml_fp32_to_fp16(weight);
    weight = ggml_fp16_to_fp32(value);
    for (std::size_t i = 0; i < fn_values.size(); ++i)
      std::memcpy(encoded.data() + i * 2, &value, 2);
  } else {
    const auto value = ggml_fp32_to_bf16(weight);
    weight = ggml_bf16_to_fp32(value);
    for (std::size_t i = 0; i < fn_values.size(); ++i)
      std::memcpy(encoded.data() + i * 2, &value, 2);
  }
  Check(cudaMemcpy(x->data, x_values.data(), x_bytes, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(fn->data, encoded.data(), fn_bytes, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(scale->data, scale_values.data(), 12, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(bias->data, base_values.data(), 96, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(norm->data, norm_values.data(), width * 4, cudaMemcpyHostToDevice));
  Check(cudaDeviceSynchronize());
  const auto run = [&](kg::LaunchContext& context) -> std::expected<void, kg::KernelFailure> {
    if (auto result = kg::RunDsv4HcMix(context, partial); !result) return result;
    return kg::RunDsv4HcPre(context, output);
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
    std::vector<float> raw(output_bytes / 4), values;
    Check(cudaMemcpy(raw.data(), output->data, output_bytes, cudaMemcpyDeviceToHost));
    values.insert(values.end(), raw.begin(), raw.begin() + width * rows);
    for (std::uint32_t t = 0; t < rows; ++t) {
      const auto first = raw.begin() + width * rows + t * kg::kDsv4HcTail;
      values.insert(values.end(), first, first + 20);
    }
    return values;
  };
  Must(run(*launch));
  finish();
  const auto expected = read();
  const double mix =
      static_cast<double>(flat) * static_cast<double>(weight) * 0.25 / std::sqrt(0.0625 + 1e-6F);
  const double pre = 1.0 / (1.0 + std::exp(-(mix * scale_values[0] + base_values[0]))) + 1e-6F;
  const double normed = pre / std::sqrt(pre * pre + 1e-6F);
  const double post = 2.0 / (1.0 + std::exp(-(mix * scale_values[1] + base_values[0])));
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const double want = i < width * rows ? normed : ((i - width * rows) % 20 < 4 ? post : 0.25);
    if (!std::isfinite(expected[i]) || std::abs(expected[i] - want) > 2e-5)
      Fail("symmetric full output differs from independent scalar oracle");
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
      "{{\"event\":\"identity\",\"kind\":\"hc_full_legacy\",\"width\":{},\"encoding\":{},\"rows\":{"
      "},\"iterations\":20,"
      "\"nodes\":{},\"replays\":{},\"warmups\":{},\"samples\":{},\"device\":\"{}\","
      "\"driver\":{},\"runtime\":{},\"registry_digest\":\"{}\","
      "\"output_sha256\":\"{}\",\"fixture_bytes\":{},\"scratch_bytes\":0}}",
      width, static_cast<int>(encoding), rows, kNodes, kReplays, kWarmups, kSamples,
      properties.name, driver, runtime, llmp::base::ToHex(registry.Digest()),
      llmp::base::ToHex(hash.Finish()), fixture_bytes);
  {
    auto graph = Must(
        launch->Capture([&](kg::LaunchContext& captured) -> std::expected<void, kg::KernelFailure> {
          for (int i = 0; i < kNodes; ++i) {
            if (auto result = run(captured); !result) return result;
          }
          return {};
        }));
    if (graph.nodes() != 2 * kNodes) Fail("capture has the wrong paid kernel count");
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
        std::println("{{\"event\":\"sample\",\"sample\":{},\"ns_per_preparation\":{}}}", sample,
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
  if (argc != 4) return 2;
  std::uint32_t values[3]{};
  for (int i = 0; i < 3; ++i) {
    const std::string_view text(argv[i + 1]);
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), values[i]);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) return 2;
  }
  if ((values[0] != 256 && values[0] != 4096 && values[0] != 8192) ||
      (values[1] != 1 && values[1] != 4 && values[1] != 16) || values[2] > 2)
    return 2;
  const ggml_type encodings[]{GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16};
  Run(values[0], values[1], encodings[values[2]]);
}
