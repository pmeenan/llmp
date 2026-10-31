// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Baseline-compatible collector; the identical file runs in both builds.
// Prospective contract: docs/experiments/owner-attention-capability/README.md.
#include <cuda_runtime.h>

#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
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
#include "kernels/ggml/fattn_owner.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/tensors.h"
#include "providers/cuda/cuda_device_execution.h"

namespace {
namespace kg = llmp::kernels::ggml;
constexpr int kNodes = 8, kReplays = 16, kWarmups = 3, kSamples = 7;
[[noreturn]] void Fail(std::string_view message) {
  std::println(stderr, "Owner attention screen failed: {}", message);
  std::abort();
}
void Check(cudaError_t error) {
  if (error != cudaSuccess) Fail(cudaGetErrorString(error));
}
template <class T, class E>
T Must(std::expected<T, E> result) {
  if (!result) Fail("provider or kernel operation failed");
  if constexpr (!std::is_void_v<T>) return std::move(*result);
}
struct Case {
  int d, heads, rows, owners, cohort, offset, cells, cap;
  bool bounded;
};
constexpr std::array<Case, 8> kCases{{
    {256, 8, 1, 2, 2, 0, 512, 0, false},
    {256, 8, 1, 2, 2, 0, 512, 50, false},
    {512, 32, 1, 4, 4, 0, 512, 0, false},
    {256, 8, 33, 2, 2, 0, 1024, 50, false},
    {256, 8, 129, 2, 2, 0, 1024, 0, false},
    {512, 16, 1, 2, 2, 0, 1024, 0, true},
    {256, 8, 1, 1, 5, 4, 512, 0, false},
    {256, 8, 1, 4, 12, 0, 512, 0, false},
}};
void Run(std::size_t index) {
  const auto s = kCases[index];
  const int kv = s.heads / (s.d == 256 ? 2 : 8);  // recorded legacy fixture, not dispatch
  const int mask_rows = (s.rows + 31) / 32 * 32;
  auto execution = Must(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Must(execution->CreateStream());
  const auto native = Must(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);
  auto arena = Must(kg::TensorArena::Create(64));
  auto* c = arena.context();
  std::vector<void*> allocations;
  std::uint64_t fixture_bytes = 0;
  const auto allocate = [&](std::size_t bytes) {
    void* p = nullptr;
    Check(cudaMalloc(&p, bytes));
    allocations.push_back(p);
    fixture_bytes += bytes;
    return reinterpret_cast<std::uintptr_t>(p);
  };
  const auto place = [&](ggml_tensor* t) {
    kg::TensorArena::Bind(t, allocate(ggml_nbytes(t)));
    return t;
  };
  const auto permute = [&](ggml_tensor* t) {
    auto* v = ggml_permute(c, t, 0, 2, 1, 3);
    kg::TensorArena::Bind(v, reinterpret_cast<std::uintptr_t>(t->data));
    return v;
  };
  auto* raw_q = place(ggml_new_tensor_4d(c, GGML_TYPE_F32, s.d, s.heads, s.rows, s.owners));
  const std::vector<float> qs(static_cast<std::size_t>(ggml_nelements(raw_q)), 0.125F);
  Check(cudaMemcpy(raw_q->data, qs.data(), ggml_nbytes(raw_q), cudaMemcpyHostToDevice));
  std::array<ggml_tensor*, 4> keys{}, values{};
  std::vector<ggml_fp16_t> masks(static_cast<std::size_t>(s.cells * mask_rows * s.owners),
                                 ggml_fp32_to_fp16(-INFINITY));
  for (int o = 0; o < s.owners; ++o) {
    const int actual = s.bounded && o == 0 ? s.cells / 2 : s.cells;
    for (const bool value : {false, true}) {
      auto* raw = place(ggml_new_tensor_3d(c, GGML_TYPE_F16, s.d, kv, actual));
      const std::vector<ggml_fp16_t> data(
          static_cast<std::size_t>(ggml_nelements(raw)),
          ggml_fp32_to_fp16(value ? static_cast<float>(o + 1) * 0.125F : 0.25F));
      Check(cudaMemcpy(raw->data, data.data(), ggml_nbytes(raw), cudaMemcpyHostToDevice));
      (value ? values : keys)[static_cast<std::size_t>(o)] = permute(raw);
    }
    for (int r = 0; r < s.rows; ++r)
      for (int cell = 0; cell < actual / 2; ++cell)
        masks[static_cast<std::size_t>((o * mask_rows + r) * s.cells + cell)] = 0;
  }
  auto* mask = place(ggml_new_tensor_4d(c, GGML_TYPE_F16, s.cells, mask_rows, 1, s.owners));
  Check(cudaMemcpy(mask->data, masks.data(), ggml_nbytes(mask), cudaMemcpyHostToDevice));
  auto* output = place(kg::FlashAttnOwnersNode(
      c, permute(raw_q), mask, keys, values, static_cast<std::uint32_t>(s.cohort),
      static_cast<std::uint32_t>(s.owners), static_cast<std::uint32_t>(s.offset),
      static_cast<decltype(kg::FlashAttnOwners{}.logit_softcap)>(s.cap), s.bounded));
  Check(cudaDeviceSynchronize());
  const auto in = Must(kg::FlashAttnOwnersFromNode(output));
  auto measuring = Must(
      kg::LaunchContext::Create(0, *execution, stream, {.base = 0, .size = llmp::base::Bytes(0)}));
  const auto geometry = Must(kg::PlanFlashAttnOwners(*measuring, in));
  const auto scratch = geometry.original.scratch;
  const auto workspace = allocate(scratch);
  auto launch = Must(kg::LaunchContext::Create(
      0, *execution, stream, {.base = workspace, .size = llmp::base::Bytes(scratch)}));
  const auto finish = [&] {
    const auto fence = Must(execution->Record(stream));
    Check(cudaStreamSynchronize(cuda_stream));
    if (Must(execution->Query(fence)) != llmp::providers::FenceState::kComplete)
      Fail("provider fence incomplete");
    Must(execution->Release(fence));
  };
  const auto read = [&] {
    std::vector<float> data(static_cast<std::size_t>(ggml_nelements(output)));
    Check(cudaMemcpy(data.data(), output->data, ggml_nbytes(output), cudaMemcpyDeviceToHost));
    return data;
  };
  const auto run = [&](kg::LaunchContext& context) { return kg::FlashAttnOwnerRoots(context, in); };
  Must(run(*launch));
  finish();
  const auto expected = read();
  const auto per_owner = static_cast<std::size_t>(s.d * s.heads * s.rows);
  for (std::size_t i = 0; i < expected.size(); ++i)
    if (!std::isfinite(expected[i]) ||
        std::abs(expected[i] - static_cast<float>(i / per_owner + 1) * 0.125F) > 0.002F)
      Fail("constant-V independent oracle differs");
  llmp::base::Sha256 hash;
  hash.Update(std::as_bytes(std::span(expected)));
  const auto registry = Must(llmp::execution::Registry::Create(kg::Implementations()));
  int driver = 0, runtime = 0;
  Check(cudaDriverGetVersion(&driver));
  Check(cudaRuntimeGetVersion(&runtime));
  cudaDeviceProp props{};
  Check(cudaGetDeviceProperties(&props, 0));
  std::println(
      "{{\"event\":\"identity\",\"case\":{},\"device\":\"{}\",\"driver\":{},"
      "\"runtime\":{},\"registry_digest\":\"{}\",\"output_sha256\":\"{}\","
      "\"fixture_bytes\":{},\"scratch_bytes\":{},\"blocks\":{},\"columns\":{},"
      "\"group\":{},\"threads\":{},\"shared_bytes\":{}}}",
      index, props.name, driver, runtime, llmp::base::ToHex(registry.Digest()),
      llmp::base::ToHex(hash.Finish()), fixture_bytes, scratch, geometry.original.blocks,
      geometry.original.columns, geometry.original.group, geometry.threads, geometry.shared_bytes);
  {
    auto graph = Must(
        launch->Capture([&](kg::LaunchContext& context) -> std::expected<void, kg::KernelFailure> {
          for (int i = 0; i < kNodes; ++i)
            if (auto result = run(context); !result) return result;
          return {};
        }));
    Check(cudaMemset(output->data, 0xFF, ggml_nbytes(output)));
    Check(cudaMemset(reinterpret_cast<void*>(workspace), 0xFF, scratch));
    Check(cudaDeviceSynchronize());
    Must(launch->Launch(graph));
    finish();
    if (read() != expected) Fail("captured output differs");
    std::println(
        "{{\"event\":\"capture\",\"nodes\":{},\"operations\":{},\"replays\":{},"
        "\"warmups\":{},\"samples\":{}}}",
        graph.nodes(), kNodes, kReplays, kWarmups, kSamples);
    cudaEvent_t start = nullptr, stop = nullptr;
    Check(cudaEventCreate(&start));
    Check(cudaEventCreate(&stop));
    for (int sample = -kWarmups; sample < kSamples; ++sample) {
      Check(cudaEventRecord(start, cuda_stream));
      for (int replay = 0; replay < kReplays; ++replay) Must(launch->Launch(graph));
      Check(cudaEventRecord(stop, cuda_stream));
      Check(cudaEventSynchronize(stop));
      float ms = 0;
      Check(cudaEventElapsedTime(&ms, start, stop));
      finish();
      if (!(ms > 0) || !std::isfinite(ms)) Fail("invalid timer result");
      if (read() != expected) Fail("timed output differs");
      if (sample >= 0)
        std::println("{{\"event\":\"sample\",\"case\":{},\"sample\":{},\"us\":{}}}", index, sample,
                     ms * 1000 / (kNodes * kReplays));
    }
    if (read() != expected) Fail("timed output differs");
    Check(cudaEventDestroy(start));
    Check(cudaEventDestroy(stop));
  }
  launch.reset();
  measuring.reset();
  Must(execution->DestroyStream(stream));
  for (void* p : allocations) Check(cudaFree(p));
  std::println("{{\"event\":\"complete\",\"case\":{}}}", index);
}
}  // namespace
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  std::size_t index = 0;
  const std::string_view text(argv[1]);
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), index);
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || index >= kCases.size())
    return 2;
  Run(index);
}
