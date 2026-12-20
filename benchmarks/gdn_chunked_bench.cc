// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GDNP's operator screen (docs/experiments/m35-gdnp/prereg.json): the
// prefill recurrence's lanes and chunked kernels on one gated_delta_net
// node at Qwen3.8-27B's shape (48 value and 16 key heads of 128, q, k and v
// viewed out of the convolution's [10,240, tokens] rows, tiled), alternated
// per sample. Prints one JSON line per (tokens, kernel, sample): ms a launch.
//
//     llmp_gdn_chunked_bench [TOKENS...]
//     GDN_BENCH_DUMP=FILE [GDN_BENCH_OUT=FILE] llmp_gdn_chunked_bench
#include <cuda_runtime.h>

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <print>
#include <random>
#include <source_location>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "ggml.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/tensors.h"
#include "providers/cuda/cuda_device_execution.h"

namespace {
namespace kg = llmp::kernels::ggml;
constexpr int kReps = 10, kWarmups = 2, kSamples = 7;
[[noreturn]] void Fail(std::string_view message) {
  std::println(stderr, "gdn chunked screen failed: {}", message);
  std::abort();
}
void Check(cudaError_t error) {
  if (error != cudaSuccess) Fail(cudaGetErrorString(error));
}
template <class T, class E>
T Must(std::expected<T, E> result, std::source_location at = std::source_location::current()) {
  if (!result) {
    std::println(stderr, "line {}", at.line());
    Fail("provider or kernel operation failed");
  }
  if constexpr (!std::is_void_v<T>) return std::move(*result);
}

// A dumped call (LLMP_DIAGNOSTIC_GDN_DUMP's file): its tokens, q/k heads and operands.
struct Dumped {
  std::int64_t tokens = 0, qh = 0, heads = 0;
  std::vector<float> q, k, v, g, b, s0;
};
Dumped LoadDump(const char* path) {
  Dumped d;
  FILE* f = std::fopen(path, "rb");
  if (f == nullptr) Fail("cannot open the dump");
  int hdr[4];
  if (std::fread(hdr, 4, 4, f) != 4) Fail("short dump");
  d.tokens = hdr[0];
  d.heads = hdr[1];
  d.qh = hdr[2];
  const auto rd = [&](std::vector<float>& x, std::int64_t count) {
    x.resize(static_cast<std::size_t>(count));
    if (std::fread(x.data(), 4, x.size(), f) != x.size()) Fail("short dump");
  };
  rd(d.q, d.tokens * d.qh * 128);
  rd(d.k, d.tokens * d.qh * 128);
  rd(d.v, d.tokens * d.heads * 128);
  rd(d.g, d.tokens * d.heads);
  rd(d.b, d.tokens * d.heads);
  rd(d.s0, d.heads * 128 * 128);
  std::fclose(f);
  return d;
}

void Run(std::int64_t tokens, const Dumped* dumped, const char* out_path) {
  constexpr std::int64_t kS = 128, kHv = 48;
  const std::int64_t kHk = dumped != nullptr ? dumped->qh : 16;
  const std::int64_t kCh = kS * ((2 * kHk) + kHv);
  if (dumped != nullptr) tokens = dumped->tokens;
  auto execution = Must(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Must(execution->CreateStream());
  const auto native = Must(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);
  const auto n = [](std::int64_t c) { return static_cast<std::size_t>(c); };
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.f, 1.f);
  std::uniform_real_distribution<float> uniform(0.f, 1.f);
  std::vector<float> conv(n(kCh * tokens)), g(n(kHv * tokens)), beta(g.size()),
      state(n(kS * kS * kHv));
  for (float& x : conv) x = normal(rng);
  for (std::int64_t t = 0; t < tokens; ++t) {
    for (std::int64_t h = 0; h < 2 * kHk; ++h) {
      float* row = conv.data() + n((t * kCh) + (h * kS));
      double norm = 0;
      for (std::int64_t i = 0; i < kS; ++i) norm += static_cast<double>(row[i]) * row[i];
      for (std::int64_t i = 0; i < kS; ++i) row[i] = static_cast<float>(row[i] / std::sqrt(norm));
    }
  }
  for (float& x : g) x = -(0.01f + (1.5f * uniform(rng) * uniform(rng)));
  for (float& x : beta) x = uniform(rng);
  for (float& x : state) x = 0.1f * normal(rng);
  if (dumped != nullptr) {
    if (dumped->heads != kHv) Fail("the dump's value heads are not 48");
    for (std::int64_t t = 0; t < tokens; ++t) {
      float* row = conv.data() + n(t * kCh);
      for (std::int64_t i = 0; i < kHk * kS; ++i) {
        row[i] = dumped->q[n((t * kHk * kS) + i)];
        row[(kHk * kS) + i] = dumped->k[n((t * kHk * kS) + i)];
      }
      for (std::int64_t i = 0; i < kHv * kS; ++i)
        row[(2 * kHk * kS) + i] = dumped->v[n((t * kHv * kS) + i)];
    }
    g = dumped->g;
    beta = dumped->b;
    state = dumped->s0;
  }
  const std::size_t out_bytes = (n(kS * kHv * tokens) + state.size()) * sizeof(float);
  const std::size_t sizes[] = {conv.size() * 4,  g.size() * 4, beta.size() * 4,
                               state.size() * 4, out_bytes,    out_bytes};
  std::size_t total = 0;
  std::size_t offsets[6];
  for (int i = 0; i < 6; ++i) {
    offsets[i] = total;
    total += (sizes[i] + 255) / 256 * 256;
  }
  void* allocation = nullptr;
  Check(cudaMalloc(&allocation, total));
  auto* base = static_cast<char*>(allocation);
  Check(cudaMemcpy(base + offsets[0], conv.data(), sizes[0], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[1], g.data(), sizes[1], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[2], beta.data(), sizes[2], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[3], state.data(), sizes[3], cudaMemcpyHostToDevice));
  auto arena = Must(kg::TensorArena::Create(32));
  auto* c = arena.context();
  const auto address = reinterpret_cast<std::uintptr_t>(allocation);
  auto* all = ggml_new_tensor_2d(c, GGML_TYPE_F32, kCh, tokens);
  kg::TensorArena::Bind(all, address + offsets[0]);
  const std::size_t head = ggml_row_size(GGML_TYPE_F32, kS);
  const std::size_t row = all->nb[1];
  auto* q = ggml_view_4d(c, all, kS, kHk, tokens, 1, head, row, row * n(tokens), 0);
  auto* k = ggml_view_4d(c, all, kS, kHk, tokens, 1, head, row, row * n(tokens), head * n(kHk));
  auto* v = ggml_view_4d(c, all, kS, kHv, tokens, 1, head, row, row * n(tokens), head * n(2 * kHk));
  auto* tg = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, kHv, tokens, 1);
  auto* tb = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, kHv, tokens, 1);
  auto* ts = ggml_new_tensor_4d(c, GGML_TYPE_F32, kS, kS, kHv, 1);
  kg::TensorArena::Bind(tg, address + offsets[1]);
  kg::TensorArena::Bind(tb, address + offsets[2]);
  kg::TensorArena::Bind(ts, address + offsets[3]);
  auto* lanes =
      ggml_gated_delta_net_ext(c, q, k, v, tg, tb, ts, nullptr, nullptr, nullptr, nullptr, false);
  auto* chunked =
      ggml_gated_delta_net_ext(c, q, k, v, tg, tb, ts, nullptr, nullptr, nullptr, nullptr, false);
  kg::TensorArena::Bind(lanes, address + offsets[4]);
  kg::TensorArena::Bind(chunked, address + offsets[5]);
  const std::vector<ggml_tensor*> bound = {q, k, v};
  kg::BindViews(bound);
  auto launch = Must(
      kg::LaunchContext::Create(0, *execution, stream, {.base = 0, .size = llmp::base::Bytes(0)}));
  cudaEvent_t start = nullptr, stop = nullptr;
  Check(cudaEventCreate(&start));
  Check(cudaEventCreate(&stop));
  for (int sample = -kWarmups; sample < kSamples; ++sample) {
    for (int arm = 0; arm < 2; ++arm) {
      const int which = (sample + arm) % 2;  // alternate which arm goes first
      Check(cudaEventRecord(start, cuda_stream));
      for (int r = 0; r < kReps; ++r) {
        const auto ran = which == 0 ? kg::RunGatedDeltaNetLanes(*launch, lanes)
                                    : kg::RunGatedDeltaNetChunked(*launch, chunked);
        if (!ran) Fail(ran.error().detail);
      }
      Check(cudaEventRecord(stop, cuda_stream));
      Check(cudaEventSynchronize(stop));
      float ms = 0;
      Check(cudaEventElapsedTime(&ms, start, stop));
      if (sample >= 0) {
        std::println("{{\"tokens\":{},\"kernel\":\"{}\",\"sample\":{},\"ms\":{}}}", tokens,
                     which == 0 ? "lanes" : "chunked", sample, ms / kReps);
      }
    }
  }
  // Agreement of the two (both near the F32 recurrence; the chunked one at
  // BF16 rounding): reported, not judged here (the unit test bounds it).
  std::vector<float> a(out_bytes / 4), b(out_bytes / 4);
  Check(cudaMemcpy(a.data(), lanes->data, out_bytes, cudaMemcpyDeviceToHost));
  Check(cudaMemcpy(b.data(), chunked->data, out_bytes, cudaMemcpyDeviceToHost));
  double e = 0, s = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    e += (static_cast<double>(b[i]) - a[i]) * (static_cast<double>(b[i]) - a[i]);
    s += static_cast<double>(a[i]) * a[i];
  }
  std::println("{{\"tokens\":{},\"nmse_chunked_vs_lanes\":{}}}", tokens, e / s);
  if (out_path != nullptr) {  // the chunked output and final state, as the dump's o and s1
    FILE* f = std::fopen(out_path, "wb");
    if (f == nullptr || std::fwrite(b.data(), 4, b.size(), f) != b.size())
      Fail("cannot write the output");
    std::fclose(f);
  }
  Check(cudaEventDestroy(start));
  Check(cudaEventDestroy(stop));
  launch.reset();
  (void)execution->DestroyStream(stream);  // the provider may refuse an unfenced stream
  Check(cudaFree(allocation));
}

// Interleaved A/B screen of single-CTA (kDisable) vs 2-CTA cluster (kForce)
// on Qwen4-35B-A3B's GDN shape (32 value heads, 16 key heads, kD=128) for both
// RunGatedDeltaNetChunked (mode 0) and RunGdnChunk (BF16 x, BF16 z SiLU, BF16 out).
void RunClusterAB(std::int64_t tokens, std::int64_t kHv, std::int64_t kHk) {
  constexpr std::int64_t kS = 128;
  const std::int64_t kCh = kS * ((2 * kHk) + kHv);
  const auto n = [](std::int64_t c) { return static_cast<std::size_t>(c); };
  auto execution = Must(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Must(execution->CreateStream());
  const auto native = Must(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);

  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.f, 1.f);
  std::uniform_real_distribution<float> uniform(0.f, 1.f);
  std::vector<std::uint16_t> x16(n(kCh * tokens));
  std::vector<float> history(n(3 * kCh)), weight(n(4 * kCh)), g(n(kHv * tokens)), beta(g.size()),
      state(n(kS * kS * kHv)), norm_w(n(kS));
  std::vector<std::uint16_t> z16(n(kS * kHv * tokens));
  const auto to_bf16 = [](float f) -> std::uint16_t {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<std::uint16_t>(u >> 16);
  };
  for (auto& v : x16) v = to_bf16(normal(rng));
  for (auto& v : history) v = normal(rng);
  for (auto& v : weight) v = 0.5f * normal(rng);
  for (auto& v : g) v = -(0.01f + (1.5f * uniform(rng) * uniform(rng)));
  for (auto& v : beta) v = uniform(rng);
  for (auto& v : state) v = 0.1f * normal(rng);
  for (auto& v : norm_w) v = 1.0f + (0.3f * normal(rng));
  for (auto& v : z16) v = to_bf16(normal(rng));

  const std::size_t out_bf16_bytes = (n((kS / 2) * kHv * tokens) + state.size()) * sizeof(float);
  const std::size_t out_f32_bytes = (n(kS * kHv * tokens) + state.size()) * sizeof(float);
  const std::size_t sizes[] = {
      x16.size() * 2,   history.size() * 4, weight.size() * 4, g.size() * 4,   beta.size() * 4,
      state.size() * 4, z16.size() * 2,     norm_w.size() * 4, out_bf16_bytes, out_f32_bytes};
  std::size_t total = 0;
  std::size_t offsets[10];
  for (int i = 0; i < 10; ++i) {
    offsets[i] = total;
    total += (sizes[i] + 255) / 256 * 256;
  }
  void* allocation = nullptr;
  Check(cudaMalloc(&allocation, total));
  auto* base = static_cast<char*>(allocation);
  Check(cudaMemcpy(base + offsets[0], x16.data(), sizes[0], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[1], history.data(), sizes[1], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[2], weight.data(), sizes[2], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[3], g.data(), sizes[3], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[4], beta.data(), sizes[4], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[5], state.data(), sizes[5], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[6], z16.data(), sizes[6], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[7], norm_w.data(), sizes[7], cudaMemcpyHostToDevice));

  auto arena = Must(kg::TensorArena::Create(32));
  auto* c = arena.context();
  const auto address = reinterpret_cast<std::uintptr_t>(allocation);
  auto* tx = ggml_new_tensor_2d(c, GGML_TYPE_BF16, kCh, tokens);
  auto* th = ggml_new_tensor_2d(c, GGML_TYPE_F32, 3 * kCh, 1);
  auto* tw = ggml_new_tensor_2d(c, GGML_TYPE_F32, 4, kCh);
  auto* tg = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, kHv, tokens, 1);
  auto* tb = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, kHv, tokens, 1);
  auto* ts = ggml_new_tensor_4d(c, GGML_TYPE_F32, kS, kS, kHv, 1);
  auto* tz = ggml_new_tensor_3d(c, GGML_TYPE_BF16, kS, kHv, tokens);
  auto* tnw = ggml_new_tensor_1d(c, GGML_TYPE_F32, kS);
  kg::TensorArena::Bind(tx, address + offsets[0]);
  kg::TensorArena::Bind(th, address + offsets[1]);
  kg::TensorArena::Bind(tw, address + offsets[2]);
  kg::TensorArena::Bind(tg, address + offsets[3]);
  kg::TensorArena::Bind(tb, address + offsets[4]);
  kg::TensorArena::Bind(ts, address + offsets[5]);
  kg::TensorArena::Bind(tz, address + offsets[6]);
  kg::TensorArena::Bind(tnw, address + offsets[7]);

  const float eps = 1e-6f / static_cast<float>(kS);
  const float l2 = 1.0f / std::sqrt(static_cast<float>(kS));
  auto* gated_bf16 =
      kg::GdnChunk(c, tx, th, tw, tg, tb, ts, kHk, /*grouped=*/true, eps, l2,
                   kg::GdnChunkGate{.z = tz, .w = tnw, .fn = 2, .eps = 1e-6f, .out_bf16 = true});
  auto* ungated = kg::GdnChunk(c, tx, th, tw, tg, tb, ts, kHk, /*grouped=*/true, eps, l2);
  kg::TensorArena::Bind(gated_bf16, address + offsets[8]);
  kg::TensorArena::Bind(ungated, address + offsets[9]);

  auto launch = Must(
      kg::LaunchContext::Create(0, *execution, stream, {.base = 0, .size = llmp::base::Bytes(0)}));
  cudaEvent_t start = nullptr, stop = nullptr;
  Check(cudaEventCreate(&start));
  Check(cudaEventCreate(&stop));

  for (const auto& [label, node] : {std::pair{"gdn_chunk_bf16_gated_bf16out", gated_bf16},
                                    std::pair{"gdn_chunk_bf16_ungated", ungated}}) {
    for (int sample = -kWarmups; sample < kSamples; ++sample) {
      for (int arm = 0; arm < 2; ++arm) {
        const int which = (sample + arm) % 2;
        const auto policy =
            which == 0 ? kg::GdnClusterPolicy::kDisable : kg::GdnClusterPolicy::kForce;
        Check(cudaEventRecord(start, cuda_stream));
        for (int r = 0; r < kReps; ++r) {
          const auto ran = kg::RunGdnChunk(*launch, node, policy);
          if (!ran) Fail(ran.error().detail);
        }
        Check(cudaEventRecord(stop, cuda_stream));
        Check(cudaEventSynchronize(stop));
        float ms = 0;
        Check(cudaEventElapsedTime(&ms, start, stop));
        if (sample >= 0) {
          std::println(
              "{{\"op\":\"{}\",\"tokens\":{},\"heads\":{},\"arm\":\"{}\",\"sample\":{},"
              "\"ms\":{}}}",
              label, tokens, kHv, which == 0 ? "single_cta" : "cluster_2cta", sample, ms / kReps);
        }
      }
    }
  }
  Check(cudaEventDestroy(start));
  Check(cudaEventDestroy(stop));
  launch.reset();
  (void)execution->DestroyStream(stream);
  Check(cudaFree(allocation));
}
}  // namespace

int main(int argc, char** argv) {
  if (std::getenv("GDN_BENCH_CLUSTER_AB") != nullptr) {
    const std::int64_t tokens = argc > 1 ? std::atoll(argv[1]) : 7904;
    const std::int64_t heads = argc > 2 ? std::atoll(argv[2]) : 32;
    const std::int64_t qk_heads = argc > 3 ? std::atoll(argv[3]) : 16;
    RunClusterAB(tokens, heads, qk_heads);
    return 0;
  }
  // GDN_BENCH_DUMP=FILE: one run on a dumped call's operands; GDN_BENCH_OUT=FILE writes the
  // chunked kernel's output and final state (o then s1, F32).
  if (const char* dump = std::getenv("GDN_BENCH_DUMP"); dump != nullptr) {
    const Dumped d = LoadDump(dump);
    Run(0, &d, std::getenv("GDN_BENCH_OUT"));
    return 0;
  }
  std::vector<std::int64_t> counts = {64, 128, 256, 512, 1024, 2048, 4096};
  if (argc > 1) {
    counts.clear();
    for (int i = 1; i < argc; ++i) {
      const std::string_view text(argv[i]);
      std::int64_t t = 0;
      const auto parsed = std::from_chars(text.data(), text.data() + text.size(), t);
      if (parsed.ec != std::errc{} || t < 1) return 2;
      counts.push_back(t);
    }
  }
  for (const auto t : counts) Run(t, nullptr, nullptr);
}
