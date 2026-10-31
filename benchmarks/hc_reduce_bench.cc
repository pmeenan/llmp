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
#include "kernels/ggml/dsv4_hc_norm.h"
#include "kernels/ggml/dsv4_weighted_reduce.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops_ext.h"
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
  const bool prep = kind.starts_with("prep");
  const bool combine = kind == "prep_both" || kind == "prep_combine";
  const bool inject = kind == "prep_both" || kind == "prep_inject";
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
  const std::size_t input_bytes =
      prep ? std::max(input_values * 4, static_cast<std::size_t>(width * slots * slots * 2))
           : input_values * 4;
  const kg::HcPrepLayout prep_layout{
      .width = width, .hc = slots, .t = rows, .combine = combine, .inject = inject};
  const std::size_t output_bytes =
      prep ? prep_layout.bytes() : output_values * (bf16_output ? 2 : 4);
  void* allocation = nullptr;
  const std::size_t output_offset = (prep ? 5 : (hc_norm ? 3 : 2)) * input_bytes;
  const std::size_t fixture_bytes = output_offset + output_bytes;
  Check(cudaMalloc(&allocation, fixture_bytes));
  std::vector<float> initial(input_bytes / 4, 0.25F);
  // Constant finite fixtures have a closed-form result in every shape.
  Check(cudaMemcpy(allocation, initial.data(), input_bytes, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(static_cast<char*>(allocation) + input_bytes, initial.data(), input_bytes,
                   cudaMemcpyHostToDevice));
  if (prep) {
    for (std::size_t region = 2; region < 5; ++region)
      Check(cudaMemcpy(static_cast<char*>(allocation) + region * input_bytes, initial.data(),
                       input_bytes, cudaMemcpyHostToDevice));
    std::vector<std::uint16_t> bf16(static_cast<std::size_t>(width * slots * slots), 0x3e80);
    Check(cudaMemcpy(static_cast<char*>(allocation) + 2 * input_bytes, bf16.data(), bf16.size() * 2,
                     cudaMemcpyHostToDevice));
  }
  if (hc_norm) {
    Check(cudaMemcpy(static_cast<char*>(allocation) + 2 * input_bytes, initial.data(), input_bytes,
                     cudaMemcpyHostToDevice));
  }
  if (!reduce && !lo && !hc_norm && !prep) {
    std::vector<std::uint16_t> bf16(input_values, 0x3e80);  // BF16 0.25
    Check(cudaMemcpy(allocation, bf16.data(), input_values * 2, cudaMemcpyHostToDevice));
    Check(cudaMemcpy(static_cast<char*>(allocation) + input_bytes, bf16.data(), input_values * 2,
                     cudaMemcpyHostToDevice));
  }
  Check(cudaDeviceSynchronize());
  auto arena = Must(kg::TensorArena::Create(12));
  const auto base = reinterpret_cast<std::uintptr_t>(allocation);
  auto* x = (reduce || hc_norm || prep)
                ? ggml_new_tensor_3d(arena.context(), GGML_TYPE_F32, width, slots, rows)
                : ggml_new_tensor_2d(arena.context(), lo ? GGML_TYPE_F32 : GGML_TYPE_BF16,
                                     lo ? width : width * slots, rows);
  auto* weights =
      (hc_norm || prep) ? ggml_new_tensor_1d(arena.context(), GGML_TYPE_F32, width * slots)
      : reduce          ? ggml_new_tensor_3d(arena.context(), GGML_TYPE_F32, 1, slots, rows)
                        : ggml_new_tensor_2d(arena.context(), GGML_TYPE_BF16, width * slots, rows);
  kg::TensorArena::Bind(x, base);
  kg::TensorArena::Bind(weights, base + input_bytes);
  auto* gate =
      hc_norm ? ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, width * slots, rows) : nullptr;
  if (gate) kg::TensorArena::Bind(gate, base + 2 * input_bytes);
  auto* inj = prep && inject
                  ? ggml_new_tensor_2d(arena.context(), GGML_TYPE_BF16, width * slots, slots)
                  : nullptr;
  auto* previous =
      prep && combine ? ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, width, rows) : nullptr;
  auto* logits =
      prep && combine ? ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, slots, rows) : nullptr;
  if (inj) kg::TensorArena::Bind(inj, base + 2 * input_bytes);
  if (previous) kg::TensorArena::Bind(previous, base + 3 * input_bytes);
  if (logits) kg::TensorArena::Bind(logits, base + 4 * input_bytes);
  auto* gates = prep       ? kg::HcPrep(arena.context(), x, weights, inj, previous, logits, 1e-5F)
                : norm     ? kg::HcNorm(arena.context(), x, weights, 1e-5F,
                                        bf16_output ? GGML_TYPE_BF16 : GGML_TYPE_F32)
                : norm_mix ? kg::HcMix(arena.context(), x, weights, gate, 1e-5F)
                : reduce   ? kg::Dsv4OrderedReduce(arena.context(), x, weights)
                : lo       ? kg::HcLo(arena.context(), x, slots)
                           : kg::HcMixBf16(arena.context(), x, weights, slots);
  if (!gates) Fail("constructor refused fixed fixture");
  kg::TensorArena::Bind(gates, base + output_offset);
  const auto run = [&](kg::LaunchContext& context) {
    return prep       ? kg::RunHcPrep(context, gates)
           : norm     ? kg::RunHcNorm(context, gates)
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
    if (!prep) return values;
    // Hash/check only logical outputs; aligned blob padding is not written.
    std::vector<std::uint8_t> logical;
    const auto append = [&](std::size_t offset, std::size_t bytes) {
      logical.insert(logical.end(), values.begin() + static_cast<std::ptrdiff_t>(offset),
                     values.begin() + static_cast<std::ptrdiff_t>(offset + bytes));
    };
    append(prep_layout.normed(), input_values * 2);
    if (combine) append(0, input_values * 4);
    if (inject) append(prep_layout.logits(), static_cast<std::size_t>(slots * rows) * 4);
    return logical;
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
  if (prep) {
    const double stream_value = 0.25 + (combine ? 0.5 / (1 + std::exp(-0.25 / slots)) : 0);
    const double normalized = 0.25 * stream_value / std::sqrt(stream_value * stream_value + 1e-5);
    std::size_t offset = 0;
    const auto check_values = [&](std::size_t count, double wanted, bool bf16) {
      for (std::size_t i = 0; i < count; ++i) {
        float got = 0;
        if (bf16) {
          std::uint16_t bits = 0;
          std::memcpy(&bits, expected.data() + offset, 2);
          got = std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
        } else {
          std::memcpy(&got, expected.data() + offset, 4);
        }
        offset += bf16 ? 2 : 4;
        if (!std::isfinite(got) ||
            std::abs(got - wanted) > (bf16 ? 0.002 : 2e-6) * std::max(1.0, std::abs(wanted)))
          Fail("preparation fixed fixture output mismatch");
      }
    };
    check_values(input_values, normalized, true);
    if (combine) check_values(input_values, stream_value, false);
    if (inject)
      check_values(static_cast<std::size_t>(slots * rows), normalized * 0.25 * width * slots,
                   false);
  } else {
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

void RunU7a(std::string_view kind, int rows) {
  constexpr int kU7aNodes = 64, kU7aReplays = 64;
  auto execution = Must(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Must(execution->CreateStream());
  const auto native = Must(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);

  constexpr int width = 4096;
  constexpr int streams = 4;
  constexpr int flat = width * streams;  // 16384

  const bool is_pre = kind == "dsv4_hc_pre";
  const bool is_post = kind == "dsv4_hc_post";
  const bool is_norm_f16 = kind == "hc_norm_f16";
  const bool is_norm_f32 = kind == "hc_norm_f32";
  const bool is_post_norm_f16 = kind == "hc_post_norm_f16";
  const bool is_post_norm_f32 = kind == "hc_post_norm_f32";

  constexpr auto round_up = [](std::size_t bytes) {
    constexpr std::size_t align = 256;
    return (bytes + align - 1) & ~(align - 1);
  };

  std::size_t offset = 0;
  std::size_t y_offset = 0;
  std::size_t residual_offset = 0;
  std::size_t post_w_offset = 0;
  std::size_t comb_offset = 0;
  std::size_t pre_x_offset = 0;
  std::size_t pre_w_offset = 0;
  std::size_t flat_offset = 0;

  if (is_pre) {
    pre_x_offset = offset;
    offset += round_up(static_cast<std::size_t>(width * streams * rows) * sizeof(float));

    pre_w_offset = offset;
    offset += round_up(static_cast<std::size_t>(streams * rows) * sizeof(float));
  } else if (is_norm_f16 || is_norm_f32) {
    flat_offset = offset;
    offset += round_up(static_cast<std::size_t>(flat * rows) * sizeof(float));
  } else if (is_post || is_post_norm_f16 || is_post_norm_f32) {
    y_offset = offset;
    offset += round_up(static_cast<std::size_t>(width * rows) * sizeof(float));

    residual_offset = offset;
    offset += round_up(static_cast<std::size_t>(width * streams * rows) * sizeof(float));

    post_w_offset = offset;
    offset += round_up(static_cast<std::size_t>(streams * rows) * sizeof(float));

    comb_offset = offset;
    offset += round_up(static_cast<std::size_t>(streams * streams * rows) * sizeof(float));
  }

  const std::size_t output_offset = offset;
  std::size_t post_out_bytes = 0;
  std::size_t norm_out_bytes = 0;
  std::size_t total_output_bytes = 0;

  if (is_pre) {
    total_output_bytes = static_cast<std::size_t>(width * rows) * sizeof(float);
  } else if (is_post) {
    total_output_bytes = static_cast<std::size_t>(width * streams * rows) * sizeof(float);
  } else if (is_norm_f16) {
    total_output_bytes = static_cast<std::size_t>(flat * rows) * 2;
  } else if (is_norm_f32) {
    total_output_bytes = static_cast<std::size_t>(flat * rows) * sizeof(float);
  } else if (is_post_norm_f16 || is_post_norm_f32) {
    post_out_bytes = static_cast<std::size_t>(width * streams * rows) * sizeof(float);
    norm_out_bytes = static_cast<std::size_t>(flat * rows) * (is_post_norm_f16 ? 2 : sizeof(float));
    total_output_bytes = post_out_bytes + norm_out_bytes;
  }

  const std::size_t total_bytes = output_offset + round_up(total_output_bytes);
  void* allocation = nullptr;
  Check(cudaMalloc(&allocation, total_bytes));
  const auto base = reinterpret_cast<std::uintptr_t>(allocation);

  std::vector<float> init_floats(output_offset / sizeof(float), 0.25F);
  Check(cudaMemcpy(allocation, init_floats.data(), output_offset, cudaMemcpyHostToDevice));
  Check(cudaDeviceSynchronize());

  auto arena = Must(kg::TensorArena::Create(16));
  ggml_tensor* target_node = nullptr;
  ggml_tensor* post_node = nullptr;
  ggml_tensor* norm_node = nullptr;

  if (is_pre) {
    auto* x = ggml_new_tensor_3d(arena.context(), GGML_TYPE_F32, width, streams, rows);
    auto* w = ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, streams, rows);
    kg::TensorArena::Bind(x, base + pre_x_offset);
    kg::TensorArena::Bind(w, base + pre_w_offset);
    target_node = ggml_dsv4_hc_pre(arena.context(), x, w);
    kg::TensorArena::Bind(target_node, base + output_offset);
  } else if (is_post) {
    auto* y = ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, width, rows);
    auto* residual = ggml_new_tensor_3d(arena.context(), GGML_TYPE_F32, width, streams, rows);
    auto* post_w = ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, streams, rows);
    auto* comb = ggml_new_tensor_3d(arena.context(), GGML_TYPE_F32, streams, streams, rows);
    kg::TensorArena::Bind(y, base + y_offset);
    kg::TensorArena::Bind(residual, base + residual_offset);
    kg::TensorArena::Bind(post_w, base + post_w_offset);
    kg::TensorArena::Bind(comb, base + comb_offset);
    target_node = ggml_dsv4_hc_post(arena.context(), y, residual, post_w, comb);
    kg::TensorArena::Bind(target_node, base + output_offset);
  } else if (is_norm_f16 || is_norm_f32) {
    auto* flat_tensor = ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, flat, rows);
    kg::TensorArena::Bind(flat_tensor, base + flat_offset);
    target_node = kg::Dsv4HcNormF16(arena.context(), flat_tensor, 1e-5F,
                                    is_norm_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32);
    kg::TensorArena::Bind(target_node, base + output_offset);
  } else if (is_post_norm_f16 || is_post_norm_f32) {
    auto* y = ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, width, rows);
    auto* residual = ggml_new_tensor_3d(arena.context(), GGML_TYPE_F32, width, streams, rows);
    auto* post_w = ggml_new_tensor_2d(arena.context(), GGML_TYPE_F32, streams, rows);
    auto* comb = ggml_new_tensor_3d(arena.context(), GGML_TYPE_F32, streams, streams, rows);
    kg::TensorArena::Bind(y, base + y_offset);
    kg::TensorArena::Bind(residual, base + residual_offset);
    kg::TensorArena::Bind(post_w, base + post_w_offset);
    kg::TensorArena::Bind(comb, base + comb_offset);
    post_node = ggml_dsv4_hc_post(arena.context(), y, residual, post_w, comb);
    auto* flat_tensor = ggml_reshape_2d(arena.context(), post_node, flat, rows);
    kg::TensorArena::Bind(post_node, base + output_offset);
    flat_tensor->data = post_node->data;
    norm_node = kg::Dsv4HcNormF16(arena.context(), flat_tensor, 1e-5F,
                                  is_post_norm_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32);
    kg::TensorArena::Bind(norm_node, base + output_offset + post_out_bytes);
  }

  const auto run = [&](kg::LaunchContext& ctx) -> std::expected<void, kg::KernelFailure> {
    if (is_pre) return kg::HcPre(ctx, target_node);
    if (is_post) return kg::HcPost(ctx, target_node);
    if (is_norm_f16 || is_norm_f32) return kg::RunDsv4HcNormF16(ctx, target_node);
    return kg::RunDsv4HcPostNormF16(ctx, post_node, norm_node);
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
    std::vector<std::uint8_t> values(total_output_bytes);
    Check(cudaMemcpy(values.data(), reinterpret_cast<void*>(base + output_offset), values.size(),
                     cudaMemcpyDeviceToHost));
    return values;
  };

  Must(run(*launch));
  finish();
  const auto expected = read();

  // Validate expected values
  if (is_pre) {
    constexpr float want = 0.25F;  // 4 * (0.25 * 0.25)
    for (std::size_t i = 0; i < total_output_bytes / sizeof(float); ++i) {
      float got = 0;
      std::memcpy(&got, expected.data() + i * sizeof(float), sizeof(float));
      if (!std::isfinite(got) || std::abs(got - want) > 2e-6F)
        Fail("dsv4_hc_pre fixed fixture output mismatch");
    }
  } else if (is_post) {
    constexpr float want = 0.3125F;  // 0.25 * 0.25 + 4 * (0.25 * 0.25)
    for (std::size_t i = 0; i < total_output_bytes / sizeof(float); ++i) {
      float got = 0;
      std::memcpy(&got, expected.data() + i * sizeof(float), sizeof(float));
      if (!std::isfinite(got) || std::abs(got - want) > 2e-6F)
        Fail("dsv4_hc_post fixed fixture output mismatch");
    }
  } else if (is_norm_f16) {
    const double want = 0.25 / std::sqrt(0.25 * 0.25 + 1e-5);
    for (std::size_t i = 0; i < total_output_bytes / 2; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, expected.data() + i * 2, 2);
      float got = ggml_fp16_to_fp32(bits);
      if (!std::isfinite(got) || std::abs(got - want) > 0.002)
        Fail("hc_norm_f16 fixed fixture output mismatch");
    }
  } else if (is_norm_f32) {
    const double want = 0.25 / std::sqrt(0.25 * 0.25 + 1e-5);
    for (std::size_t i = 0; i < total_output_bytes / sizeof(float); ++i) {
      float got = 0;
      std::memcpy(&got, expected.data() + i * sizeof(float), sizeof(float));
      if (!std::isfinite(got) || std::abs(got - want) > 2e-6)
        Fail("hc_norm_f32 fixed fixture output mismatch");
    }
  } else if (is_post_norm_f16 || is_post_norm_f32) {
    constexpr float post_want = 0.3125F;
    const double norm_want = 0.3125 / std::sqrt(0.3125 * 0.3125 + 1e-5);
    for (std::size_t i = 0; i < post_out_bytes / sizeof(float); ++i) {
      float got = 0;
      std::memcpy(&got, expected.data() + i * sizeof(float), sizeof(float));
      if (!std::isfinite(got) || std::abs(got - post_want) > 2e-6F)
        Fail("hc_post_norm post output mismatch");
    }
    const std::uint8_t* norm_ptr = expected.data() + post_out_bytes;
    if (is_post_norm_f16) {
      for (std::size_t i = 0; i < norm_out_bytes / 2; ++i) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, norm_ptr + i * 2, 2);
        float got = ggml_fp16_to_fp32(bits);
        if (!std::isfinite(got) || std::abs(got - norm_want) > 0.002)
          Fail("hc_post_norm_f16 norm output mismatch");
      }
    } else {
      for (std::size_t i = 0; i < norm_out_bytes / sizeof(float); ++i) {
        float got = 0;
        std::memcpy(&got, norm_ptr + i * sizeof(float), sizeof(float));
        if (!std::isfinite(got) || std::abs(got - norm_want) > 2e-6)
          Fail("hc_post_norm_f32 norm output mismatch");
      }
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
      "{{\"event\":\"identity\",\"kind\":\"{}\",\"rows\":{},\"nodes\":{},"
      "\"replays\":{},\"warmups\":{},\"samples\":{},\"device\":\"{}\","
      "\"driver\":{},\"runtime\":{},\"registry_digest\":\"{}\","
      "\"output_sha256\":\"{}\",\"fixture_bytes\":{},\"scratch_bytes\":0}}",
      kind, rows, kU7aNodes, kU7aReplays, kWarmups, kSamples, properties.name, driver, runtime,
      llmp::base::ToHex(registry.Digest()), llmp::base::ToHex(hash.Finish()), total_bytes);
  {
    auto graph = Must(
        launch->Capture([&](kg::LaunchContext& captured) -> std::expected<void, kg::KernelFailure> {
          for (int i = 0; i < kU7aNodes; ++i) {
            if (auto result = run(captured); !result) return result;
          }
          return {};
        }));
    if (graph.nodes() != kU7aNodes) Fail("capture has the wrong paid kernel count");
    Check(cudaMemset(reinterpret_cast<void*>(base + output_offset), 0x7b, total_output_bytes));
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
        for (int replay = 0; replay < kU7aReplays; ++replay) Must(launch->Launch(graph));
        Check(cudaEventRecord(stop, cuda_stream));
        Check(cudaEventSynchronize(stop));
        finish();
        float milliseconds = 0;
        Check(cudaEventElapsedTime(&milliseconds, start, stop));
        if (!(milliseconds > 0) || !std::isfinite(milliseconds)) Fail("invalid timer result");
        if (read() != expected) Fail("timed output differs from the checked direct launch");
        std::println("{{\"event\":\"sample\",\"sample\":{},\"ns_per_kernel\":{}}}", sample,
                     static_cast<double>(milliseconds) * 1e6 / (kU7aNodes * kU7aReplays));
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
  if (kind == "dsv4_hc_pre" || kind == "dsv4_hc_post" || kind == "hc_norm_f16" ||
      kind == "hc_norm_f32" || kind == "hc_post_norm_f16" || kind == "hc_post_norm_f32") {
    if (rows < 1 || rows > 64) return 2;
    RunU7a(kind, rows);
    return 0;
  }
  if ((kind != "reduce" && kind != "fold" && kind != "lo" && kind != "norm" &&
       kind != "norm_bf16" && kind != "norm_mix" && kind != "prep" && kind != "prep_combine" &&
       kind != "prep_inject" && kind != "prep_both") ||
      rows < 1 || rows > 64)
    return 2;
  Run(kind, rows);
}
