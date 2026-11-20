// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GDNP3's operator screen of llmp.gdn.gate_products
// (docs/experiments/m35-gdnp/prereg-4.json, "gate_products"): a Gated
// DeltaNet layer's alpha and beta products and gates at Qwen3.8-27B's shape
// (x F32 [5,120, tokens], BF16 weights [5,120, 48] each, as the FP8
// checkpoint stores them), as the unfused graph runs them (x to BF16, two
// BF16 products, llmp.gdn.gates) against llmp.gdn.gate_products, alternated
// per sample. Prints one JSON line per (tokens, arm, sample): ms a launch;
// then the arms' agreement.
//
//     llmp_gdn_gate_products_bench [--f16] [TOKENS...]

#include <cuda_runtime.h>

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <print>
#include <random>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "ggml.h"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/tensors.h"
#include "providers/cuda/cuda_device_execution.h"

namespace {
namespace kg = llmp::kernels::ggml;
constexpr int kReps = 10, kWarmups = 2, kSamples = 7;
[[noreturn]] void Fail(std::string_view message) {
  std::println(stderr, "gdn gate products screen failed: {}", message);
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
std::uint16_t Bf16(float x) {
  std::uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  u += 0x7FFFU + ((u >> 16) & 1U);
  return static_cast<std::uint16_t>(u >> 16);
}
std::uint16_t F16(float x) {
  const auto h = static_cast<_Float16>(x);
  std::uint16_t u = 0;
  std::memcpy(&u, &h, 2);
  return u;
}
template <class F>
void Expect(F&& f) {
  if (const auto ran = f(); !ran) Fail(ran.error().detail);
}

void Run(std::int64_t tokens, bool f16) {
  constexpr std::int64_t kK = 5120, kH = 48;
  auto execution = Must(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Must(execution->CreateStream());
  const auto native = Must(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);
  const auto n = [](std::int64_t c) { return static_cast<std::size_t>(c); };
  std::mt19937 rng(11);
  std::normal_distribution<float> normal(0.f, 1.f);
  std::vector<float> x(n(kK * tokens)), dt(n(kH)), a(n(kH));
  std::vector<std::uint16_t> wa(n(kK * kH)), wb(wa.size());
  for (float& v : x) v = normal(rng);
  for (auto& v : wa) v = f16 ? F16(0.02f * normal(rng)) : Bf16(0.02f * normal(rng));
  for (auto& v : wb) v = f16 ? F16(0.02f * normal(rng)) : Bf16(0.02f * normal(rng));
  for (float& v : dt) v = normal(rng);
  for (float& v : a) v = -1.0f - (0.5f * normal(rng) * normal(rng));
  const std::size_t gates = n(2 * kH * tokens) * 4;
  const std::size_t sizes[] = {x.size() * 4, wa.size() * 2, wb.size() * 2,      dt.size() * 4,
                               a.size() * 4, x.size() * 2,  n(kH * tokens) * 4, n(kH * tokens) * 4,
                               gates,        gates};
  constexpr int kBuffers = 10;
  std::size_t total = 0, offsets[kBuffers];
  for (int i = 0; i < kBuffers; ++i) {
    offsets[i] = total;
    total += (sizes[i] + 255) / 256 * 256;
  }
  void* allocation = nullptr;
  Check(cudaMalloc(&allocation, total));
  auto* base = static_cast<char*>(allocation);
  Check(cudaMemcpy(base + offsets[0], x.data(), sizes[0], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[1], wa.data(), sizes[1], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[2], wb.data(), sizes[2], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[3], dt.data(), sizes[3], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[4], a.data(), sizes[4], cudaMemcpyHostToDevice));
  auto arena = Must(kg::TensorArena::Create(32));
  auto* c = arena.context();
  const auto address = reinterpret_cast<std::uintptr_t>(allocation);
  auto* tx = ggml_new_tensor_2d(c, GGML_TYPE_F32, kK, tokens);
  const ggml_type weight_type = f16 ? GGML_TYPE_F16 : GGML_TYPE_BF16;
  auto* ta = ggml_new_tensor_2d(c, weight_type, kK, kH);
  auto* tb = ggml_new_tensor_2d(c, weight_type, kK, kH);
  auto* tdt = ggml_new_tensor_1d(c, GGML_TYPE_F32, kH);
  auto* tsa = ggml_new_tensor_1d(c, GGML_TYPE_F32, kH);
  kg::TensorArena::Bind(tx, address + offsets[0]);
  kg::TensorArena::Bind(ta, address + offsets[1]);
  kg::TensorArena::Bind(tb, address + offsets[2]);
  kg::TensorArena::Bind(tdt, address + offsets[3]);
  kg::TensorArena::Bind(tsa, address + offsets[4]);
  // Unfused: BF16: x to BF16, the two products, the gates. F16: GGML's
  // cuBLAS mul_mat twice (it converts x to F16 itself), the gates.
  ggml_tensor *xb = nullptr, *pa = nullptr, *pb = nullptr;
  if (f16) {
    pa = ggml_mul_mat(c, ta, tx);
    pb = ggml_mul_mat(c, tb, tx);
  } else {
    xb = kg::ToBf16(c, tx);
    kg::TensorArena::Bind(xb, address + offsets[5]);
    pa = kg::GemmBf16(c, ta, xb);
    pb = kg::GemmBf16(c, tb, xb);
  }
  kg::TensorArena::Bind(pa, address + offsets[6]);
  kg::TensorArena::Bind(pb, address + offsets[7]);
  auto* unfused = kg::GdnGates(c, pa, pb, tdt, tsa);
  kg::TensorArena::Bind(unfused, address + offsets[8]);
  auto* fused = kg::GdnGateProducts(c, tx, ta, tb, tdt, tsa);
  kg::TensorArena::Bind(fused, address + offsets[9]);
  constexpr std::size_t kCublasBytes = std::size_t{64} << 20;
  void* cublas_memory = nullptr;
  Check(cudaMalloc(&cublas_memory, kCublasBytes));
  auto cublas =
      Must(kg::CublasHandle::Create(0, *execution, stream,
                                    {.base = reinterpret_cast<std::uintptr_t>(cublas_memory),
                                     .size = llmp::base::Bytes(kCublasBytes)}));
  // GGML's cuBLAS path draws its F16 conversion of x from the scratch.
  const std::size_t scratch_bytes = f16 ? n(kK * tokens) * 2 + (std::size_t{64} << 20) : 0;
  void* scratch = nullptr;
  if (scratch_bytes != 0) Check(cudaMalloc(&scratch, scratch_bytes));
  auto launch = Must(kg::LaunchContext::Create(
      0, *execution, stream,
      {.base = reinterpret_cast<std::uintptr_t>(scratch), .size = llmp::base::Bytes(scratch_bytes)},
      cublas.get()));
  cudaEvent_t start = nullptr, stop = nullptr;
  Check(cudaEventCreate(&start));
  Check(cudaEventCreate(&stop));
  for (int sample = -kWarmups; sample < kSamples; ++sample) {
    for (int arm = 0; arm < 2; ++arm) {
      const int which = (sample + arm) % 2;
      Check(cudaEventRecord(start, cuda_stream));
      for (int r = 0; r < kReps; ++r) {
        if (which == 0) {
          if (f16) {
            Expect([&] { return kg::MulMatCublas(*launch, pa); });
            Expect([&] { return kg::MulMatCublas(*launch, pb); });
          } else {
            Expect([&] { return kg::RunBf16(*launch, xb); });
            Expect([&] { return kg::RunGemmBf16(*launch, pa); });
            Expect([&] { return kg::RunGemmBf16(*launch, pb); });
          }
          Expect([&] { return kg::RunGdnGates(*launch, unfused); });
        } else {
          Expect([&] { return kg::RunGdnGateProducts(*launch, fused); });
        }
      }
      Check(cudaEventRecord(stop, cuda_stream));
      Check(cudaEventSynchronize(stop));
      float ms = 0;
      Check(cudaEventElapsedTime(&ms, start, stop));
      if (sample >= 0) {
        std::println(
            "{{\"tokens\":{},\"kernel\":\"{}\",\"sample\":{},\"ms\":{}}}", tokens,
            which == 0 ? (f16 ? "f16 cublas x2+gates" : "bf16+gemm2+gates") : "gate_products",
            sample, ms / kReps);
      }
    }
  }
  std::vector<float> u(gates / 4), f(gates / 4);
  Check(cudaMemcpy(u.data(), unfused->data, gates, cudaMemcpyDeviceToHost));
  Check(cudaMemcpy(f.data(), fused->data, gates, cudaMemcpyDeviceToHost));
  double e = 0, s = 0;
  for (std::size_t i = 0; i < u.size(); ++i) {
    e += (static_cast<double>(f[i]) - u[i]) * (static_cast<double>(f[i]) - u[i]);
    s += static_cast<double>(u[i]) * u[i];
  }
  std::println("{{\"tokens\":{},\"nmse_fused_vs_unfused\":{}}}", tokens, e / s);
  Check(cudaEventDestroy(start));
  Check(cudaEventDestroy(stop));
  launch.reset();
  cublas.reset();
  (void)execution->DestroyStream(stream);
  Check(cudaFree(allocation));
  Check(cudaFree(cublas_memory));
  if (scratch != nullptr) Check(cudaFree(scratch));
}
}  // namespace

int main(int argc, char** argv) {
  std::vector<std::int64_t> counts;
  bool f16 = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view text(argv[i]);
    if (text == "--f16") {
      f16 = true;
      continue;
    }
    std::int64_t t = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), t);
    if (parsed.ec != std::errc{} || t < 1) return 2;
    counts.push_back(t);
  }
  if (counts.empty()) counts = {1, 4, 16, 64, 128, 256, 512, 1024, 2048, 4096, 8192};
  for (const auto t : counts) Run(t, f16);
}
