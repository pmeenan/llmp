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
  const auto block_pos_offset = position_offset + align(rows * 4);
  const auto raw_offset = block_pos_offset + align(blocks * 4 * 4);
  const auto norm_offset = raw_offset + align(d * ratio * 4);
  const auto marker_offset = norm_offset + align(d * 4);
  const auto output_offset = marker_offset + 256;
  const auto output_bytes = static_cast<std::uint64_t>(kg::QsaTopKRow(width) * rows * 4);
  const auto scratch_offset = output_offset + align(output_bytes);
  const auto fixture_bytes = scratch_offset + layout.bytes();
  void* allocation = nullptr;
  Check(cudaMalloc(&allocation, fixture_bytes));
  Check(cudaMemset(allocation, 0, fixture_bytes));
  const std::vector<std::int32_t> positions(rows,
                                            static_cast<std::int32_t>(blocks * ratio - 1));
  Check(cudaMemcpy(static_cast<char*>(allocation) + position_offset, positions.data(),
                   positions.size() * 4, cudaMemcpyHostToDevice));
  std::vector<std::int32_t> block_positions(std::size_t{4} * blocks);
  for (std::size_t s = 0; s < 4; ++s) {
    for (std::uint32_t b = 0; b < blocks; ++b) {
      block_positions[s * blocks + b] = static_cast<std::int32_t>(b * ratio);
    }
  }
  Check(cudaMemcpy(static_cast<char*>(allocation) + block_pos_offset, block_positions.data(),
                   block_positions.size() * 4, cudaMemcpyHostToDevice));
  Check(cudaDeviceSynchronize());
  auto arena = Must(kg::TensorArena::Create(16));
  const auto address = reinterpret_cast<std::uintptr_t>(allocation);
  auto* query = ggml_new_tensor_3d(arena.context(), GGML_TYPE_F32, d, heads, rows);
  auto* keys = ggml_new_tensor_2d(arena.context(), GGML_TYPE_BF16, d, blocks);
  auto* pos = ggml_new_tensor_1d(arena.context(), GGML_TYPE_I32, rows);
  auto* block_pos = ggml_new_tensor_1d(arena.context(), GGML_TYPE_I32, blocks * 4);
  auto* raw = ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, d, ratio);
  auto* norm = ggml_new_tensor_1d(arena.context(), GGML_TYPE_F32, d);
  kg::TensorArena::Bind(query, address);
  kg::TensorArena::Bind(keys, address + key_offset);
  kg::TensorArena::Bind(pos, address + position_offset);
  kg::TensorArena::Bind(block_pos, address + block_pos_offset);
  kg::TensorArena::Bind(raw, address + raw_offset);
  kg::TensorArena::Bind(norm, address + norm_offset);
  auto* pool = kg::QsaPool(arena.context(), raw, keys, norm, pos, block_pos, ratio, 1e-6F, 0.5F);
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
    const std::size_t per_select =
        (rows <= kg::kQsaTopKVecRows ? 0U : 1U) + (layout.tiles() == 1 ? 2U : 3U);
    if (graph.nodes() != kNodes * per_select)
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

struct Q8_0Block {
  uint16_t d;
  int8_t qs[32];
};
static_assert(sizeof(Q8_0Block) == 34);

void RunAttn(bool q8, std::uint32_t t, std::uint32_t width) {
  auto execution = Must(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Must(execution->CreateStream());
  const auto native = Must(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);

  constexpr std::int64_t d = 256, heads = 16, kv_heads = 2, cells = 256;
  const std::int64_t row = kg::QsaTopKRow(width);
  const float scale = 1.0f / std::sqrt(static_cast<float>(d));

  const auto align = [](std::uint64_t b) { return (b + 255ULL) & ~255ULL; };

  const auto query_bytes =
      static_cast<std::uint64_t>(t) * static_cast<std::uint64_t>(heads * d) * sizeof(float);
  const auto idx_bytes =
      static_cast<std::uint64_t>(t) * static_cast<std::uint64_t>(row) * sizeof(std::int32_t);
  const auto kv_row_bytes = q8 ? ggml_row_size(GGML_TYPE_Q8_0, d * kv_heads)
                               : static_cast<std::size_t>(d * kv_heads * sizeof(uint16_t));
  const auto cache_bytes =
      static_cast<std::uint64_t>(cells) * static_cast<std::uint64_t>(kv_row_bytes);
  const auto out_bytes =
      static_cast<std::uint64_t>(t) * static_cast<std::uint64_t>(heads * d) * sizeof(float);

  const auto q_offset = 0ULL;
  const auto idx_offset = align(query_bytes);
  const auto k_offset = idx_offset + align(idx_bytes);
  const auto v_offset = k_offset + align(cache_bytes);
  const auto out_offset = v_offset + align(cache_bytes);

  const auto shares = kg::QsaAttnShares(t, kv_heads, row);
  const auto scratch_bytes = shares > 1 ? align(static_cast<std::uint64_t>(t * kv_heads * shares) *
                                                kg::QsaAttnPartial(heads / kv_heads))
                                        : 0ULL;
  const auto scratch_offset = out_offset + align(out_bytes);
  const auto fixture_bytes = scratch_offset + scratch_bytes;

  void* allocation = nullptr;
  Check(cudaMalloc(&allocation, fixture_bytes));
  Check(cudaMemset(allocation, 0, fixture_bytes));

  std::vector<float> q_data(static_cast<std::size_t>(t * heads * d));
  for (std::size_t i = 0; i < q_data.size(); ++i) {
    q_data[i] = std::sin(static_cast<float>(i + 1) * 0.05f) * 0.1f;
  }
  Check(cudaMemcpy(static_cast<char*>(allocation) + q_offset, q_data.data(),
                   q_data.size() * sizeof(float), cudaMemcpyHostToDevice));

  std::vector<std::int32_t> idx_data(static_cast<std::size_t>(t * row), -1);
  for (std::uint32_t r = 0; r < t; ++r) {
    for (std::uint32_t i = 0; i < width; ++i) {
      idx_data[static_cast<std::size_t>(r * row + i)] =
          static_cast<std::int32_t>((i * 3 + r) % cells);
    }
  }
  Check(cudaMemcpy(static_cast<char*>(allocation) + idx_offset, idx_data.data(),
                   idx_data.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));

  if (q8) {
    std::vector<char> cache_data(cache_bytes);
    const std::int64_t blocks_per_row = (d * kv_heads) / 32;
    for (std::int64_t c = 0; c < cells; ++c) {
      const std::size_t offset = static_cast<std::size_t>(c) * kv_row_bytes;
      auto* b = reinterpret_cast<Q8_0Block*>(cache_data.data() + offset);
      for (std::int64_t blk = 0; blk < blocks_per_row; ++blk) {
        b[blk].d = ggml_fp32_to_fp16(0.0625f);
        for (int j = 0; j < 32; ++j) {
          b[blk].qs[j] = static_cast<int8_t>(((j + blk + c) % 7) - 3);
        }
      }
    }
    Check(cudaMemcpy(static_cast<char*>(allocation) + k_offset, cache_data.data(), cache_bytes,
                     cudaMemcpyHostToDevice));
    Check(cudaMemcpy(static_cast<char*>(allocation) + v_offset, cache_data.data(), cache_bytes,
                     cudaMemcpyHostToDevice));
  } else {
    std::vector<uint16_t> cache_data(static_cast<std::size_t>(cells * d * kv_heads));
    for (std::size_t i = 0; i < cache_data.size(); ++i) {
      cache_data[i] = ggml_fp32_to_fp16(std::cos(static_cast<float>(i + 1) * 0.03f) * 0.5f);
    }
    Check(cudaMemcpy(static_cast<char*>(allocation) + k_offset, cache_data.data(), cache_bytes,
                     cudaMemcpyHostToDevice));
    Check(cudaMemcpy(static_cast<char*>(allocation) + v_offset, cache_data.data(), cache_bytes,
                     cudaMemcpyHostToDevice));
  }
  Check(cudaDeviceSynchronize());

  auto arena = Must(kg::TensorArena::Create(16));
  const auto address = reinterpret_cast<std::uintptr_t>(allocation);
  auto* query = ggml_new_tensor_3d(arena.context(), GGML_TYPE_F32, d, heads, t);
  auto* k =
      ggml_new_tensor_2d(arena.context(), q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16, d * kv_heads, cells);
  auto* v =
      ggml_new_tensor_2d(arena.context(), q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16, d * kv_heads, cells);
  auto* idx = ggml_new_tensor_2d(arena.context(), GGML_TYPE_I32, row, t);

  kg::TensorArena::Bind(query, address + q_offset);
  kg::TensorArena::Bind(k, address + k_offset);
  kg::TensorArena::Bind(v, address + v_offset);
  kg::TensorArena::Bind(idx, address + idx_offset);

  auto* output = kg::QsaAttn(arena.context(), query, k, v, idx, scale);
  kg::TensorArena::Bind(output, address + out_offset);

  if (kg::PlanQsaAttn(output) != scratch_bytes) Fail("scratch accounting differs");

  const auto run = [&](kg::LaunchContext& context) { return kg::RunQsaAttn(context, output); };
  auto launch = Must(kg::LaunchContext::Create(
      0, *execution, stream,
      {.base = address + scratch_offset, .size = llmp::base::Bytes(scratch_bytes)}));

  const auto finish = [&] {
    const auto fence = Must(execution->Record(stream));
    Check(cudaStreamSynchronize(cuda_stream));
    if (Must(execution->Query(fence)) != llmp::providers::FenceState::kComplete)
      Fail("provider fence incomplete after stream synchronization");
    Must(execution->Release(fence));
  };

  const auto read = [&] {
    std::vector<float> values(static_cast<std::size_t>(d * heads * t));
    Check(cudaMemcpy(values.data(), output->data, out_bytes, cudaMemcpyDeviceToHost));
    return values;
  };

  Must(run(*launch));
  finish();

  const auto expected = read();
  llmp::base::Sha256 hash;
  hash.Update(std::as_bytes(std::span(expected)));

  const auto registry = Must(llmp::execution::Registry::Create(kg::Implementations()));
  int driver = 0, runtime = 0;
  Check(cudaDriverGetVersion(&driver));
  Check(cudaRuntimeGetVersion(&runtime));
  cudaDeviceProp properties{};
  Check(cudaGetDeviceProperties(&properties, 0));

  std::println(
      "{{\"event\":\"identity\",\"kind\":\"qsa_attn_legacy\",\"type\":\"{}\",\"t\":{},\"width\":{},"
      "\"nodes\":{},\"replays\":{},\"warmups\":{},\"samples\":{},\"device\":\"{}\","
      "\"driver\":{},\"runtime\":{},\"registry_digest\":\"{}\","
      "\"output_sha256\":\"{}\",\"fixture_bytes\":{},\"scratch_bytes\":{}}}",
      q8 ? "q8" : "f16", t, width, kNodes, kReplays, kWarmups, kSamples, properties.name, driver,
      runtime, llmp::base::ToHex(registry.Digest()), llmp::base::ToHex(hash.Finish()),
      fixture_bytes, scratch_bytes);

  {
    auto graph = Must(
        launch->Capture([&](kg::LaunchContext& captured) -> std::expected<void, kg::KernelFailure> {
          for (int i = 0; i < kNodes; ++i) {
            if (auto result = run(captured); !result) return result;
          }
          return {};
        }));

    Check(cudaMemset(output->data, 0x7b, out_bytes));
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
  if (argc == 5 && std::string_view(argv[1]) == "attn") {
    const std::string_view type_text(argv[2]);
    const bool q8 = type_text == "q8";
    if (type_text != "f16" && type_text != "q8") return 2;
    const std::string_view t_text(argv[3]);
    std::uint32_t t = 0;
    const auto t_parsed = std::from_chars(t_text.data(), t_text.data() + t_text.size(), t);
    if (t_parsed.ec != std::errc{} || t_parsed.ptr != t_text.data() + t_text.size() || t == 0)
      return 2;
    const std::string_view width_text(argv[4]);
    std::uint32_t width = 0;
    const auto w_parsed =
        std::from_chars(width_text.data(), width_text.data() + width_text.size(), width);
    if (w_parsed.ec != std::errc{} || w_parsed.ptr != width_text.data() + width_text.size() ||
        width == 0)
      return 2;
    RunAttn(q8, t, width);
    return 0;
  }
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
