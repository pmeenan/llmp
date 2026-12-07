// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GDNP2's operator screen (docs/experiments/m35-gdnp/prereg-3.json): a Gated
// DeltaNet prefill's convolution and recurrence at Qwen3.8-27B's shape (16
// key and 48 value heads of 128, rows [10,240, tokens], a nonzero history and
// state), unfused (llmp.gdn.conv, then llmp.gated_delta_net.chunked over its
// q, k and v views, the key heads read in place as the tiled order does: no
// repeat, so a lower bound of the key-grouped graph's cost) against
// llmp.gdn.chunk (the convolution in the recurrence's loads), alternated per
// sample. Prints one JSON line per (tokens, arm, sample): ms a launch; then
// the two arms' agreement (attention and state).
//
//     llmp_gdn_chunk_bench [--bf16] [--grouped] [--gate [--zbf16]] [TOKENS...]
//
// --gate (GDNP3, prereg-4.json): llmp.gdn.chunk then llmp.gdn.norm_gate
// (F32 out; z F32, or BF16 with --zbf16) against the gated llmp.gdn.chunk
// (the norm in the recurrence's epilogue).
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
  std::println(stderr, "gdn chunk screen failed: {}", message);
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

// BF16 by rounding to nearest even (finite inputs).
std::uint16_t Bf16(float x) {
  std::uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  u += 0x7FFFU + ((u >> 16) & 1U);
  return static_cast<std::uint16_t>(u >> 16);
}

void Run(std::int64_t tokens, bool bf16, bool grouped, bool gate, bool zbf16) {
  constexpr std::int64_t kS = 128, kHv = 48, kHk = 16;
  constexpr std::int64_t kCh = kS * ((2 * kHk) + kHv);
  constexpr float kEps = 1e-6F;
  const float l2 = 1.0F / std::sqrt(static_cast<float>(kS));
  auto execution = Must(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Must(execution->CreateStream());
  const auto native = Must(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);
  const auto n = [](std::int64_t c) { return static_cast<std::size_t>(c); };
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.f, 1.f);
  std::uniform_real_distribution<float> uniform(0.f, 1.f);
  std::vector<float> rows(n(kCh * tokens)), history(n(3 * kCh)), weight(n(4 * kCh)),
      g(n(kHv * tokens)), beta(g.size()), state(n(kS * kS * kHv));
  for (float& x : rows) x = normal(rng);
  for (float& x : history) x = normal(rng);
  for (float& x : weight) x = 0.5f * normal(rng);
  for (float& x : g) x = -(0.01f + (1.5f * uniform(rng) * uniform(rng)));
  for (float& x : beta) x = uniform(rng);
  for (float& x : state) x = 0.1f * normal(rng);
  std::vector<std::uint16_t> rows16;
  if (bf16) {
    rows16.resize(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) rows16[i] = Bf16(rows[i]);
  }
  const std::size_t row_bytes = bf16 ? 2 : 4;
  const std::size_t out_bytes = (n(kS * kHv * tokens) + state.size()) * sizeof(float);
  std::vector<float> z(n(kS * kHv * tokens)), norm_w(n(kS));
  for (float& x : z) x = normal(rng);
  for (float& x : norm_w) x = 1.0f + (0.3f * normal(rng));
  std::vector<std::uint16_t> z16(z.size());
  for (std::size_t i = 0; i < z.size(); ++i) z16[i] = Bf16(z[i]);
  const std::size_t sizes[] = {
      rows.size() * row_bytes, history.size() * 4, weight.size() * 4, g.size() * 4,
      beta.size() * 4,         state.size() * 4,   rows.size() * 4,   out_bytes,
      out_bytes,               z.size() * 4,       norm_w.size() * 4, z.size() * 4};
  constexpr int kBuffers = 12;
  std::size_t total = 0;
  std::size_t offsets[kBuffers];
  for (int i = 0; i < kBuffers; ++i) {
    offsets[i] = total;
    total += (sizes[i] + 255) / 256 * 256;
  }
  void* allocation = nullptr;
  Check(cudaMalloc(&allocation, total));
  auto* base = static_cast<char*>(allocation);
  Check(cudaMemcpy(base + offsets[0], bf16 ? static_cast<const void*>(rows16.data()) : rows.data(),
                   sizes[0], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[1], history.data(), sizes[1], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[2], weight.data(), sizes[2], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[3], g.data(), sizes[3], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[4], beta.data(), sizes[4], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[5], state.data(), sizes[5], cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[9], zbf16 ? static_cast<const void*>(z16.data()) : z.data(),
                   z.size() * (zbf16 ? 2 : 4), cudaMemcpyHostToDevice));
  Check(cudaMemcpy(base + offsets[10], norm_w.data(), sizes[10], cudaMemcpyHostToDevice));
  auto arena = Must(kg::TensorArena::Create(32));
  auto* c = arena.context();
  const auto address = reinterpret_cast<std::uintptr_t>(allocation);
  auto* x = ggml_new_tensor_2d(c, bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F32, kCh, tokens);
  auto* th = ggml_new_tensor_1d(c, GGML_TYPE_F32, 3 * kCh);
  auto* tw = ggml_new_tensor_2d(c, GGML_TYPE_F32, 4, kCh);
  auto* tg = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, kHv, tokens, 1);
  auto* tb = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, kHv, tokens, 1);
  auto* ts = ggml_new_tensor_4d(c, GGML_TYPE_F32, kS, kS, kHv, 1);
  kg::TensorArena::Bind(x, address + offsets[0]);
  kg::TensorArena::Bind(th, address + offsets[1]);
  kg::TensorArena::Bind(tw, address + offsets[2]);
  kg::TensorArena::Bind(tg, address + offsets[3]);
  kg::TensorArena::Bind(tb, address + offsets[4]);
  kg::TensorArena::Bind(ts, address + offsets[5]);
  // Unfused: the convolution's F32 output, the recurrence over its views.
  auto* conv = kg::GdnConv(c, x, th, tw, 2 * kHk * kS, kS, kEps, l2);
  kg::TensorArena::Bind(conv, address + offsets[6]);
  const std::size_t head = ggml_row_size(GGML_TYPE_F32, kS);
  const std::size_t row = conv->nb[1];
  auto* q = ggml_view_4d(c, conv, kS, kHk, tokens, 1, head, row, row * n(tokens), 0);
  auto* k = ggml_view_4d(c, conv, kS, kHk, tokens, 1, head, row, row * n(tokens), head * n(kHk));
  auto* v =
      ggml_view_4d(c, conv, kS, kHv, tokens, 1, head, row, row * n(tokens), head * n(2 * kHk));
  auto* chunked = ggml_gated_delta_net_ext(c, q, k, v, tg, tb, ts, nullptr, nullptr, nullptr, nullptr, false);
  kg::TensorArena::Bind(chunked, address + offsets[7]);
  const std::vector<ggml_tensor*> bound = {q, k, v};
  kg::BindViews(bound);
  // Fused (tiled, as the unfused arm reads them; --grouped times the
  // key-grouped head map, whose output then differs).
  auto* tz = ggml_new_tensor_3d(c, zbf16 ? GGML_TYPE_BF16 : GGML_TYPE_F32, kS, kHv, tokens);
  auto* tn = ggml_new_tensor_1d(c, GGML_TYPE_F32, kS);
  kg::TensorArena::Bind(tz, address + offsets[9]);
  kg::TensorArena::Bind(tn, address + offsets[10]);
  // --gate: the ungated chunk (offsets[7]) then the norm over its attention
  // (offsets[11]) against the gated chunk (offsets[8]).
  auto* plain = kg::GdnChunk(c, x, th, tw, tg, tb, ts, kHk, grouped, kEps, l2);
  kg::TensorArena::Bind(plain, address + offsets[7]);
  auto* attn = ggml_view_3d(c, plain, kS, kHv, tokens, ggml_row_size(GGML_TYPE_F32, kS),
                            ggml_row_size(GGML_TYPE_F32, kS * kHv), 0);
  const std::vector<ggml_tensor*> attn_views = {attn};
  kg::BindViews(attn_views);
  auto* z2 = ggml_reshape_2d(c, tz, kS * kHv, tokens);
  const std::vector<ggml_tensor*> z_views = {z2};
  kg::BindViews(z_views);
  auto* normed = kg::GdnNormGate(c, attn, tn, z2, kEps, GGML_TYPE_F32, 1);
  kg::TensorArena::Bind(normed, address + offsets[11]);
  auto* fused =
      gate ? kg::GdnChunk(c, x, th, tw, tg, tb, ts, kHk, grouped, kEps, l2,
                          kg::GdnChunkGate{.z = tz, .w = tn, .fn = 2, .eps = kEps})
           : kg::GdnChunk(c, x, th, tw, tg, tb, ts, kHk, grouped, kEps, l2);
  kg::TensorArena::Bind(fused, address + offsets[8]);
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
        if (which == 0 && gate) {
          if (const auto ran = kg::RunGdnChunk(*launch, plain); !ran) Fail(ran.error().detail);
          if (const auto ran = kg::RunGdnNormGate(*launch, normed); !ran) Fail(ran.error().detail);
        } else if (which == 0) {
          if (const auto ran = kg::RunGdnConv(*launch, conv); !ran) Fail(ran.error().detail);
          if (const auto ran = kg::RunGatedDeltaNetChunked(*launch, chunked); !ran)
            Fail(ran.error().detail);
        } else if (const auto ran = kg::RunGdnChunk(*launch, fused); !ran) {
          Fail(ran.error().detail);
        }
      }
      Check(cudaEventRecord(stop, cuda_stream));
      Check(cudaEventSynchronize(stop));
      float ms = 0;
      Check(cudaEventElapsedTime(&ms, start, stop));
      if (sample >= 0) {
        std::println(
            "{{\"tokens\":{},\"rows\":\"{}\",\"grouped\":{},\"kernel\":\"{}\",\"sample\":{},"
            "\"ms\":{}}}",
            tokens, bf16 ? "bf16" : "f32", grouped,
            gate ? (which == 0 ? "chunk+norm_gate" : "chunk_gate")
                 : (which == 0 ? "conv+chunked" : "chunk"),
            sample,
            ms / kReps);
      }
    }
  }
  // The arms' agreement (the same arithmetic when tiled): reported, the
  // unit test bounds it.
  // --gate: the gated attentions (llmp.gdn.norm_gate's and the epilogue's).
  const std::size_t compared = gate ? z.size() * 4 : out_bytes;
  std::vector<float> a(compared / 4), b(compared / 4);
  Check(cudaMemcpy(a.data(), gate ? normed->data : chunked->data, compared,
                   cudaMemcpyDeviceToHost));
  Check(cudaMemcpy(b.data(), fused->data, compared, cudaMemcpyDeviceToHost));
  double e = 0, s = 0, diff = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    e += (static_cast<double>(b[i]) - a[i]) * (static_cast<double>(b[i]) - a[i]);
    s += static_cast<double>(a[i]) * a[i];
    diff += a[i] != b[i] ? 1 : 0;
  }
  std::println("{{\"tokens\":{},\"nmse_chunk_vs_unfused\":{},\"differing\":{}}}", tokens, e / s,
               diff);
  Check(cudaEventDestroy(start));
  Check(cudaEventDestroy(stop));
  launch.reset();
  (void)execution->DestroyStream(stream);  // the provider may refuse an unfenced stream
  Check(cudaFree(allocation));
}
}  // namespace

int main(int argc, char** argv) {
  std::vector<std::int64_t> counts;
  bool bf16 = false, grouped = false, gate = false, zbf16 = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view text(argv[i]);
    if (text == "--bf16") {
      bf16 = true;
      continue;
    }
    if (text == "--grouped") {
      grouped = true;
      continue;
    }
    if (text == "--gate") {
      gate = true;
      continue;
    }
    if (text == "--zbf16") {
      zbf16 = true;
      continue;
    }
    std::int64_t t = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), t);
    if (parsed.ec != std::errc{} || t < 64) return 2;
    counts.push_back(t);
  }
  if (counts.empty()) counts = {64, 128, 256, 512, 1024, 2048, 4096, 8192};
  for (const auto t : counts) Run(t, bf16, grouped, gate, zbf16);
}
