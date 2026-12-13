// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GPU unit tests and microbenchmark for vector-gate KDA kernels:
//   - llmp.kda.step / llmp.kda.fused_step (register-tiled F32 state recurrence)
//   - llmp.kda.chunk / llmp.kda.fused_chunk (32-token WY/UT chunked prefill on BF16-pair MMA)
//   - llmp.kda.chunk_norm_gate (fused chunked prefill + RMSNorm * sigmoid/SiLU epilogue)

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "base/bytes.h"
#include "execution/registry.h"
#include "ggml.h"
#include "ir/builder.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/tensors.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"
#include "providers/device_runtime.h"

namespace {

using llmp::base::Bytes;
using llmp::kernels::ggml::CublasHandle;
using llmp::kernels::ggml::LaunchContext;
using llmp::kernels::ggml::TensorArena;
using llmp::providers::DeviceExecution;
using llmp::providers::FenceState;
using llmp::providers::StreamId;
namespace kg = llmp::kernels::ggml;
namespace ir = llmp::ir;

constexpr std::uint64_t kWorkspace = 64ULL << 20;

double Nmse(const std::vector<float>& got, const std::vector<double>& want) {
  EXPECT_EQ(got.size(), want.size());
  double err = 0.0;
  double norm = 0.0;
  for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
    const double d = static_cast<double>(got[i]) - want[i];
    err += d * d;
    norm += want[i] * want[i];
  }
  return norm > 0.0 ? err / norm : err;
}

double MaxAbs(const std::vector<float>& got, const std::vector<double>& want) {
  double m = 0.0;
  for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
    m = std::max(m, std::abs(static_cast<double>(got[i]) - want[i]));
  }
  return m;
}

struct KdaRefOut {
  std::vector<double> attn;
  std::vector<double> state;
};

// Exact FP64 recurrent reference for vector-gate KDA:
//   q, k: [D, Hk, T, Bk] packed (broadcast to H via h % Hk and to B via b / (B / Bk))
//   v:    [D, H, T, B] packed
//   g:    [D, H, T, B] packed
//   beta: [1, H, T, B] packed
//   s_in: [D, D, H, B] packed (dk inner, dv outer)
KdaRefOut ReferenceKda(std::size_t d, std::size_t heads, std::size_t qk_heads, std::size_t tokens,
                       std::size_t seqs, std::size_t qk_seqs, const std::vector<float>& q,
                       const std::vector<float>& k, const std::vector<float>& v,
                       const std::vector<float>& g, const std::vector<float>& beta,
                       const std::vector<float>& s_in) {
  KdaRefOut out;
  out.attn.assign(d * heads * tokens * seqs, 0.0);
  out.state.assign(s_in.begin(), s_in.end());
  const double scale = 1.0 / std::sqrt(static_cast<double>(d));
  const std::size_t rq3 = seqs / qk_seqs;

  for (std::size_t b = 0; b < seqs; ++b) {
    const std::size_t bq = b / rq3;
    for (std::size_t h = 0; h < heads; ++h) {
      const std::size_t hq = h % qk_heads;
      double* s = &out.state[((b * heads) + h) * d * d];
      for (std::size_t t = 0; t < tokens; ++t) {
        const std::size_t q_off = ((((bq * tokens) + t) * qk_heads) + hq) * d;
        const std::size_t v_off = ((((b * tokens) + t) * heads) + h) * d;
        const std::size_t b_off = (((b * tokens) + t) * heads) + h;
        const double bt = static_cast<double>(beta[b_off]);

        std::vector<double> decay(d);
        for (std::size_t dk = 0; dk < d; ++dk) {
          decay[dk] = std::exp(static_cast<double>(g[v_off + dk]));
        }

        for (std::size_t dv = 0; dv < d; ++dv) {
          double* row = s + (dv * d);
          double kv = 0.0;
          for (std::size_t dk = 0; dk < d; ++dk) {
            row[dk] *= decay[dk];
            kv += row[dk] * static_cast<double>(k[q_off + dk]);
          }
          const double delta = bt * (static_cast<double>(v[v_off + dv]) - kv);
          double ao = 0.0;
          for (std::size_t dk = 0; dk < d; ++dk) {
            row[dk] += static_cast<double>(k[q_off + dk]) * delta;
            ao += row[dk] * static_cast<double>(q[q_off + dk]);
          }
          out.attn[v_off + dv] = ao * scale;
        }
      }
    }
  }
  return out;
}

class KdaGpuTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      GTEST_SKIP() << "no CUDA device";
    }
    execution_ = std::move(llmp::providers::cuda::OpenDeviceExecution(0).value());
    stream_ = execution_->CreateStream().value();
    int major = 0;
    int minor = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
    ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
    const Bytes cublas_bytes = CublasHandle::UpstreamWorkspace((100 * major) + (10 * minor));
    auto handle = CublasHandle::Create(
        0, *execution_, stream_, {.base = Allocate(cublas_bytes.value()), .size = cublas_bytes});
    ASSERT_TRUE(handle.has_value()) << (handle ? "" : handle.error().detail);
    cublas_ = std::move(*handle);
    auto launch = LaunchContext::Create(0, *execution_, stream_,
                                        {.base = Allocate(kWorkspace), .size = Bytes(kWorkspace)},
                                        cublas_.get());
    ASSERT_TRUE(launch.has_value()) << (launch ? "" : launch.error().detail);
    launch_ = std::move(*launch);
    arena_ = std::make_unique<TensorArena>(TensorArena::Create(1024).value());
  }

  void TearDown() override {
    if (!execution_) return;
    Finish();
    launch_.reset();
    cublas_.reset();
    ASSERT_TRUE(execution_->DestroyStream(stream_).has_value());
    for (void* pointer : device_) {
      EXPECT_EQ(cudaFree(pointer), cudaSuccess);
    }
  }

  void Finish() {
    const auto fence = execution_->Record(stream_).value();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    FenceState state = FenceState::kPending;
    while ((state = execution_->Query(fence).value()) == FenceState::kPending &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    ASSERT_EQ(state, FenceState::kComplete);
    ASSERT_TRUE(execution_->Release(fence).has_value());
  }

  std::uint64_t Allocate(std::size_t bytes) {
    void* pointer = nullptr;
    EXPECT_EQ(cudaMalloc(&pointer, std::max<std::size_t>(bytes, 256)), cudaSuccess);
    device_.push_back(pointer);
    return reinterpret_cast<std::uintptr_t>(pointer);
  }

  ggml_tensor* Leaf(ggml_tensor* tensor, const std::vector<float>& data) {
    const std::uint64_t address = Allocate(ggml_nbytes(tensor));
    TensorArena::Bind(tensor, address);
    EXPECT_EQ(data.size() * sizeof(float), ggml_nbytes(tensor));
    EXPECT_EQ(cudaMemcpy(tensor->data, data.data(), ggml_nbytes(tensor), cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    return tensor;
  }

  ggml_tensor* Place(ggml_tensor* tensor) {
    TensorArena::Bind(tensor, Allocate(ggml_nbytes(tensor)));
    return tensor;
  }

  std::vector<float> Download(const ggml_tensor* tensor) {
    Finish();
    std::vector<float> host(static_cast<std::size_t>(ggml_nelements(tensor)));
    EXPECT_EQ(cudaMemcpy(host.data(), tensor->data, ggml_nbytes(tensor), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  }

  static std::uint16_t FloatToBf16(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) return static_cast<std::uint16_t>((u >> 16) | 0x0040U);
    const std::uint32_t lsb = (u >> 16) & 1U;
    u += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(u >> 16);
  }

  static float Bf16ToFloat(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
  }

  ggml_tensor* LeafBf16(ggml_tensor* tensor, const std::vector<float>& data) {
    const std::uint64_t address = Allocate(ggml_nbytes(tensor));
    TensorArena::Bind(tensor, address);
    std::vector<std::uint16_t> bf16(data.size());
    for (std::size_t i = 0; i < data.size(); ++i) {
      bf16[i] = FloatToBf16(data[i]);
    }
    EXPECT_EQ(bf16.size() * sizeof(std::uint16_t), ggml_nbytes(tensor));
    EXPECT_EQ(cudaMemcpy(tensor->data, bf16.data(), ggml_nbytes(tensor), cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    return tensor;
  }

  std::vector<float> DownloadAsFloat(const ggml_tensor* tensor) {
    if (tensor->type == GGML_TYPE_F32) return Download(tensor);
    EXPECT_EQ(tensor->type, GGML_TYPE_BF16);
    Finish();
    std::vector<std::uint16_t> raw(static_cast<std::size_t>(ggml_nelements(tensor)));
    EXPECT_EQ(cudaMemcpy(raw.data(), tensor->data, ggml_nbytes(tensor), cudaMemcpyDeviceToHost),
              cudaSuccess);
    std::vector<float> out(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
      out[i] = Bf16ToFloat(raw[i]);
    }
    return out;
  }

  static std::vector<double> ReferenceNormGate(const std::vector<double>& attn,
                                               const std::vector<float>& nw,
                                               const std::vector<float>& z, std::size_t d,
                                               std::size_t rows, float eps, bool gate_silu) {
    std::vector<double> want(d * rows);
    for (std::size_t row = 0; row < rows; ++row) {
      double ss = 0.0;
      for (std::size_t i = 0; i < d; ++i) {
        const double v = attn[(row * d) + i];
        ss += v * v;
      }
      const double inv = 1.0 / std::sqrt((ss / static_cast<double>(d)) + static_cast<double>(eps));
      for (std::size_t i = 0; i < d; ++i) {
        const double zv = static_cast<double>(z[(row * d) + i]);
        const double sig = 1.0 / (1.0 + std::exp(-zv));
        const double g = gate_silu ? (zv * sig) : sig;
        want[(row * d) + i] = attn[(row * d) + i] * inv * static_cast<double>(nw[i]) * g;
      }
    }
    return want;
  }

  struct CaseData {
    std::vector<float> q, k, v, g, beta, s;
    ggml_tensor* node = nullptr;
  };

  CaseData BuildCase(std::size_t d, std::size_t heads, std::size_t qk_heads, std::size_t tokens,
                     std::size_t seqs, std::uint32_t seed, float g_lo = -1.5f,
                     float g_hi = -0.02f, std::size_t qk_seqs = 0) {
    if (qk_seqs == 0) qk_seqs = seqs;
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> g_dist(g_lo, g_hi);
    std::uniform_real_distribution<float> b_dist(0.05f, 0.95f);

    CaseData cd;
    const std::size_t q_len = d * qk_heads * tokens * qk_seqs;
    const std::size_t v_len = d * heads * tokens * seqs;
    const std::size_t b_len = heads * tokens * seqs;
    const std::size_t s_len = d * d * heads * seqs;

    cd.q.resize(q_len);
    cd.k.resize(q_len);
    cd.v.resize(v_len);
    cd.g.resize(v_len);
    cd.beta.resize(b_len);
    cd.s.resize(s_len);

    // L2-normalize q and k per head/token (matching kda.cc).
    for (std::size_t i = 0; i < q_len; i += d) {
      float sq = 0.0f, sk = 0.0f;
      for (std::size_t j = 0; j < d; ++j) {
        cd.q[i + j] = norm(rng);
        cd.k[i + j] = norm(rng);
        sq += cd.q[i + j] * cd.q[i + j];
        sk += cd.k[i + j] * cd.k[i + j];
      }
      const float iq = 1.0f / std::sqrt(sq + 1e-6f);
      const float ik = 1.0f / std::sqrt(sk + 1e-6f);
      for (std::size_t j = 0; j < d; ++j) {
        cd.q[i + j] *= iq;
        cd.k[i + j] *= ik;
      }
    }
    for (float& x : cd.v) x = norm(rng) * 0.5f;
    for (float& x : cd.g) x = g_dist(rng);
    for (float& x : cd.beta) x = b_dist(rng);
    for (float& x : cd.s) x = norm(rng) * 0.25f;

    const auto sd = static_cast<std::int64_t>(d);
    const auto sh = static_cast<std::int64_t>(heads);
    const auto sqk = static_cast<std::int64_t>(qk_heads);
    const auto st = static_cast<std::int64_t>(tokens);
    const auto sb = static_cast<std::int64_t>(seqs);
    const auto sbk = static_cast<std::int64_t>(qk_seqs);

    ggml_context* ctx = arena_->context();
    ggml_tensor* tq = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sqk, st, sbk), cd.q);
    ggml_tensor* tk = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sqk, st, sbk), cd.k);
    ggml_tensor* tv = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sh, st, sb), cd.v);
    ggml_tensor* tg = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sh, st, sb), cd.g);
    ggml_tensor* tb = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, sh, st, sb), cd.beta);
    ggml_tensor* ts = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sd, sh, sb), cd.s);
    cd.node = Place(
        ggml_gated_delta_net_ext(ctx, tq, tk, tv, tg, tb, ts, nullptr, nullptr, nullptr, nullptr,
                                 false));
    return cd;
  }

  void VerifyOutput(const std::vector<float>& got, const KdaRefOut& ref, double nmse_bound,
                    const std::string& label) {
    ASSERT_EQ(got.size(), ref.attn.size() + ref.state.size()) << label;
    std::vector<float> got_o(got.begin(), got.begin() + static_cast<std::ptrdiff_t>(ref.attn.size()));
    std::vector<float> got_s(got.begin() + static_cast<std::ptrdiff_t>(ref.attn.size()), got.end());
    EXPECT_TRUE(std::ranges::all_of(got_o, [](float x) { return std::isfinite(x); })) << label;
    EXPECT_TRUE(std::ranges::all_of(got_s, [](float x) { return std::isfinite(x); })) << label;
    const double nmse_o = Nmse(got_o, ref.attn);
    const double nmse_s = Nmse(got_s, ref.state);
    EXPECT_LE(nmse_o, nmse_bound) << label << " attn max_abs=" << MaxAbs(got_o, ref.attn);
    EXPECT_LE(nmse_s, nmse_bound) << label << " state max_abs=" << MaxAbs(got_s, ref.state);
  }

  std::unique_ptr<DeviceExecution> execution_;
  StreamId stream_{};
  std::unique_ptr<CublasHandle> cublas_;
  std::unique_ptr<LaunchContext> launch_;
  std::unique_ptr<TensorArena> arena_;
  std::vector<void*> device_;
};

TEST_F(KdaGpuTest, StepMatchesFp64Reference) {
  struct Shape {
    std::size_t h, qk_h, d;
  };
  const std::vector<Shape> shapes = {{64, 64, 128}, {16, 16, 64}, {8, 8, 32}};
  const std::vector<std::size_t> token_counts = {1, 2, 4, 8, 17, 64};
  const std::vector<std::size_t> batches = {1, 2, 4};

  std::uint32_t seed = 100;
  for (const auto& sh : shapes) {
    for (std::size_t b : batches) {
      for (std::size_t t : token_counts) {
        if (sh.h == 64 && b > 1 && t > 17) continue;  // keep CPU FP64 ref fast
        arena_ = std::make_unique<TensorArena>(TensorArena::Create(128).value());
        auto cd = BuildCase(sh.d, sh.h, sh.qk_h, t, b, seed++);
        const auto ref =
            ReferenceKda(sh.d, sh.h, sh.qk_h, t, b, b, cd.q, cd.k, cd.v, cd.g, cd.beta, cd.s);
        auto res = kg::RunKdaStep(*launch_, cd.node);
        ASSERT_TRUE(res.has_value()) << res.error().detail;
        VerifyOutput(Download(cd.node), ref, 1e-10,
                     "kda.step H=" + std::to_string(sh.h) + " D=" + std::to_string(sh.d) +
                         " T=" + std::to_string(t) + " B=" + std::to_string(b));
      }
    }
  }
}

TEST_F(KdaGpuTest, ChunkMatchesFp64Reference) {
  const auto facts = llmp::providers::QueryDeviceFacts(0);
  if (!facts || !facts->bf16_mma) {
    GTEST_SKIP() << "device lacks kBf16Mma";
  }
  struct Shape {
    std::size_t h, qk_h, d;
  };
  const std::vector<Shape> shapes = {{64, 64, 128}, {16, 16, 64}};
  const std::vector<std::size_t> token_counts = {1, 8, 17, 32, 64, 129, 512};
  const std::vector<std::size_t> batches = {1, 2, 4};

  std::uint32_t seed = 500;
  for (const auto& sh : shapes) {
    for (std::size_t b : batches) {
      for (std::size_t t : token_counts) {
        if (sh.h == 64 && b > 1 && t > 64) continue;  // keep CPU FP64 ref fast
        if (sh.h == 64 && t == 512 && b > 1) continue;
        arena_ = std::make_unique<TensorArena>(TensorArena::Create(128).value());
        auto cd = BuildCase(sh.d, sh.h, sh.qk_h, t, b, seed++);
        const auto ref =
            ReferenceKda(sh.d, sh.h, sh.qk_h, t, b, b, cd.q, cd.k, cd.v, cd.g, cd.beta, cd.s);
        auto res = kg::RunKdaChunk(*launch_, cd.node);
        ASSERT_TRUE(res.has_value()) << res.error().detail;
        VerifyOutput(Download(cd.node), ref, 1e-7,
                     "kda.chunk H=" + std::to_string(sh.h) + " D=" + std::to_string(sh.d) +
                         " T=" + std::to_string(t) + " B=" + std::to_string(b));
      }
    }
  }
}

TEST_F(KdaGpuTest, ChunkHandlesExtremeDecayFallback) {
  const auto facts = llmp::providers::QueryDeviceFacts(0);
  if (!facts || !facts->bf16_mma) {
    GTEST_SKIP() << "device lacks kBf16Mma";
  }
  // Per-token g in [-8, -3] makes 16-token span exceed -35, triggering the exact FP32 fallback.
  for (std::size_t d : {std::size_t{64}, std::size_t{128}}) {
    arena_ = std::make_unique<TensorArena>(TensorArena::Create(128).value());
    auto cd = BuildCase(d, 8, 8, 64, 1, static_cast<std::uint32_t>(900 + d), -8.0f, -3.0f);
    const auto ref = ReferenceKda(d, 8, 8, 64, 1, 1, cd.q, cd.k, cd.v, cd.g, cd.beta, cd.s);
    auto res = kg::RunKdaChunk(*launch_, cd.node);
    ASSERT_TRUE(res.has_value()) << res.error().detail;
    VerifyOutput(Download(cd.node), ref, 1e-7, "kda.chunk extreme decay D=" + std::to_string(d));
  }
  // Positive and mixed-sign g must also route to the exact FP32 fallback without overflow/NaN.
  for (const auto& [lo, hi, tag] :
       std::vector<std::tuple<float, float, std::string>>{{-0.5f, 0.5f, "mixed"},
                                                          {0.05f, 0.25f, "positive"}}) {
    arena_ = std::make_unique<TensorArena>(TensorArena::Create(128).value());
    auto cd = BuildCase(128, 8, 8, 48, 1, 950, lo, hi);
    const auto ref = ReferenceKda(128, 8, 8, 48, 1, 1, cd.q, cd.k, cd.v, cd.g, cd.beta, cd.s);
    auto res = kg::RunKdaChunk(*launch_, cd.node);
    ASSERT_TRUE(res.has_value()) << res.error().detail;
    VerifyOutput(Download(cd.node), ref, 1e-7, "kda.chunk " + tag + " g");
  }
}

TEST_F(KdaGpuTest, BroadcastAndStridedViewsMatchFp64Reference) {
  const auto facts = llmp::providers::QueryDeviceFacts(0);
  const bool has_bf16 = facts && facts->bf16_mma;

  // (a) Dim-1 and dim-3 broadcast: seqs=4, qk_seqs=2 (rq3=2 -> bq=b/2), heads=16, qk_heads=4.
  for (std::size_t t : {std::size_t{8}, std::size_t{40}}) {
    arena_ = std::make_unique<TensorArena>(TensorArena::Create(128).value());
    auto cd = BuildCase(128, 16, 4, t, 4, static_cast<std::uint32_t>(1200 + t), -1.0f, -0.05f, 2);
    const auto ref = ReferenceKda(128, 16, 4, t, 4, 2, cd.q, cd.k, cd.v, cd.g, cd.beta, cd.s);
    ASSERT_TRUE(kg::RunKdaStep(*launch_, cd.node).has_value());
    VerifyOutput(Download(cd.node), ref, 1e-10, "kda.step broadcast T=" + std::to_string(t));
    if (has_bf16) {
      ASSERT_TRUE(kg::RunKdaChunk(*launch_, cd.node).has_value());
      VerifyOutput(Download(cd.node), ref, 1e-7, "kda.chunk broadcast T=" + std::to_string(t));
    }
  }

  // (b) Non-contiguous strided q, k, v views ([D, H, T] over [3*D*H, T], as kda.cc Commit).
  constexpr std::size_t kD = 128;
  constexpr std::size_t kH = 8;
  constexpr std::size_t kT = 48;
  constexpr std::size_t kCh = 3 * kH * kD;
  arena_ = std::make_unique<TensorArena>(TensorArena::Create(128).value());
  auto cd = BuildCase(kD, kH, kH, kT, 1, 1300);
  std::vector<float> qkv(kCh * kT, 0.0f);
  for (std::size_t t = 0; t < kT; ++t) {
    const std::size_t hd = kH * kD;
    std::copy_n(&cd.q[t * hd], hd, &qkv[(t * kCh) + (0 * hd)]);
    std::copy_n(&cd.k[t * hd], hd, &qkv[(t * kCh) + (1 * hd)]);
    std::copy_n(&cd.v[t * hd], hd, &qkv[(t * kCh) + (2 * hd)]);
  }
  ggml_context* ctx = arena_->context();
  ggml_tensor* t_qkv = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kCh, kT), qkv);
  const std::size_t nb1 = kD * sizeof(float);
  const std::size_t nb2 = kCh * sizeof(float);
  const std::size_t nb3 = kCh * kT * sizeof(float);
  const std::size_t hd_bytes = kH * kD * sizeof(float);
  ggml_tensor* vq = ggml_view_4d(ctx, t_qkv, kD, kH, kT, 1, nb1, nb2, nb3, 0);
  ggml_tensor* vk = ggml_view_4d(ctx, t_qkv, kD, kH, kT, 1, nb1, nb2, nb3, hd_bytes);
  ggml_tensor* vv = ggml_view_4d(ctx, t_qkv, kD, kH, kT, 1, nb1, nb2, nb3, 2 * hd_bytes);
  ggml_tensor* tg = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kD, kH, kT, 1), cd.g);
  ggml_tensor* tb = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, kH, kT, 1), cd.beta);
  ggml_tensor* ts = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kD, kD, kH, 1), cd.s);
  ggml_tensor* node = Place(
      ggml_gated_delta_net_ext(ctx, vq, vk, vv, tg, tb, ts, nullptr, nullptr, nullptr, nullptr,
                               false));
  const auto ref = ReferenceKda(kD, kH, kH, kT, 1, 1, cd.q, cd.k, cd.v, cd.g, cd.beta, cd.s);
  ASSERT_TRUE(kg::RunKdaStep(*launch_, node).has_value());
  VerifyOutput(Download(node), ref, 1e-10, "kda.step strided qkv views");
  if (has_bf16) {
    ASSERT_TRUE(kg::RunKdaChunk(*launch_, node).has_value());
    VerifyOutput(Download(node), ref, 1e-7, "kda.chunk strided qkv views");
  }
}

TEST_F(KdaGpuTest, RegistrySelectsKdaStepAndChunk) {
  auto reg = llmp::execution::Registry::Create(kg::Implementations());
  ASSERT_TRUE(reg.has_value());

  auto query_for = [&](std::uint64_t d, std::uint64_t heads, std::uint64_t tokens,
                       std::uint32_t features) -> std::string {
    std::vector<llmp::execution::OperandFormat> ops;
    auto add_op = [&](std::uint8_t slot, std::array<std::uint64_t, 4> ne) {
      llmp::execution::OperandFormat op{};
      op.operand = slot;
      op.encoding = llmp::format::Encoding::kF32;
      op.layout = llmp::format::Layout::kDense;
      op.ne = ne;
      ops.push_back(op);
    };
    add_op(0, {d, heads, tokens, 1});
    add_op(1, {d, heads, tokens, 1});
    add_op(2, {d, heads, tokens, 1});
    add_op(3, {d, heads, tokens, 1});  // vector gate!
    add_op(4, {1, heads, tokens, 1});
    add_op(5, {d, d, heads, 1});
    add_op(llmp::execution::kOutputOperand, {d, heads, tokens, 1});
    add_op(llmp::execution::kOutputOperand + 1, {d, d, heads, 1});
    const auto facts = llmp::providers::QueryDeviceFacts(0);
    llmp::execution::CapabilityQuery q{};
    q.op = ir::Primitive(ir::Op::kGatedDeltaNet);
    q.arch = (facts && facts->architecture > 0) ? (facts->architecture / 10U) : 80U;
    q.features = features;
    q.operands = ops;
    const auto best = llmp::execution::BestCandidate(*reg, q);
    return best ? std::string(reg->at(*best).name) : std::string{};
  };

  const std::uint32_t with_bf16 = llmp::execution::Feature::kBf16Mma;
  EXPECT_EQ(query_for(128, 64, 1, with_bf16), kg::kKdaStepName);
  EXPECT_EQ(query_for(128, 64, 8, with_bf16), kg::kKdaStepName);
  EXPECT_EQ(query_for(128, 64, 16, with_bf16), kg::kKdaStepName);
  EXPECT_EQ(query_for(128, 64, 32, with_bf16), kg::kKdaChunkName);
  EXPECT_EQ(query_for(128, 64, 512, with_bf16), kg::kKdaChunkName);

  // Without kBf16Mma, even long prefill selects llmp.kda.step instead of llmp.kda.chunk.
  EXPECT_EQ(query_for(128, 64, 512, 0U), kg::kKdaStepName);
}

TEST_F(KdaGpuTest, MicrobenchH64D128) {
  const auto facts = llmp::providers::QueryDeviceFacts(0);
  const bool has_bf16 = facts && facts->bf16_mma;

  cudaEvent_t ev0{}, ev1{};
  ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);

  auto bench = [&](auto&& fn, int warmup, int batch, std::size_t iters) -> float {
    for (int i = 0; i < warmup; ++i) {
      auto r = fn();
      EXPECT_TRUE(r.has_value());
    }
    Finish();
    cudaStream_t cu_stream = static_cast<cudaStream_t>(launch_->native_stream().handle);
    std::vector<float> ms(iters);
    for (std::size_t i = 0; i < iters; ++i) {
      EXPECT_EQ(cudaEventRecord(ev0, cu_stream), cudaSuccess);
      for (int b = 0; b < batch; ++b) {
        auto r = fn();
        EXPECT_TRUE(r.has_value());
      }
      EXPECT_EQ(cudaEventRecord(ev1, cu_stream), cudaSuccess);
      EXPECT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
      EXPECT_EQ(cudaEventElapsedTime(&ms[i], ev0, ev1), cudaSuccess);
      ms[i] /= static_cast<float>(batch);
    }
    std::sort(ms.begin(), ms.end());
    return ms[iters / 2] * 1000.0f;  // median microseconds
  };

  constexpr std::size_t kH = 64;
  constexpr std::size_t kD = 128;
  std::cout << "\n=== KDA Microbench (H=64, D=128, pure GPU event timing) ===\n";
  for (std::size_t t : {std::size_t{1}, std::size_t{8}, std::size_t{16}, std::size_t{32},
                        std::size_t{64}, std::size_t{512}, std::size_t{8192}}) {
    arena_ = std::make_unique<TensorArena>(TensorArena::Create(128).value());
    auto cd = BuildCase(kD, kH, kH, t, 1, static_cast<std::uint32_t>(777 + t));

    // State read + write bytes + Q/K/V/G/O bytes
    const double state_bytes = 2.0 * static_cast<double>(kH * kD * kD) * sizeof(float);
    const double tok_bytes = 5.0 * static_cast<double>(kH * kD * t) * sizeof(float);
    const double total_gb = (state_bytes + tok_bytes) / 1e9;

    const int batch = t <= 64 ? 20 : (t <= 512 ? 5 : 2);
    const float step_us = bench([&] { return kg::RunKdaStep(*launch_, cd.node); }, 3, batch, 7);
    float chunk_us = -1.0f;
    if (has_bf16) {
      chunk_us = bench([&] { return kg::RunKdaChunk(*launch_, cd.node); }, 3, batch, 7);
    }
    float ggml_us = -1.0f;
    if (t <= 512) {
      ggml_us = bench([&] { return kg::GatedDeltaNet(*launch_, cd.node); }, 2,
                      t <= 64 ? 10 : 3, 5);
    }

    std::cout << std::fixed << std::setprecision(1) << "T=" << std::setw(4) << t
              << " | step=" << std::setw(8) << step_us << " us (" << std::setw(5)
              << (total_gb / (static_cast<double>(step_us) * 1e-6)) << " GB/s)";
    if (chunk_us > 0.0f) {
      std::cout << " | chunk=" << std::setw(8) << chunk_us << " us";
    }
    if (has_bf16 && (t == 512 || t == 8192)) {
      ggml_context* ctx = arena_->context();
      ggml_tensor* fc = Place(kg::KdaFusedStep(ctx, cd.node->src[0], cd.node->src[1],
                                               cd.node->src[2], cd.node->src[3], cd.node->src[4],
                                               cd.node->src[5], /*write_state=*/true,
                                               /*state_only=*/false));
      std::vector<float> nw_vec(kD, 1.0f);
      std::vector<float> z_vec(kD * kH * t, 0.25f);
      ggml_tensor* t_nw = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kD), nw_vec);
      ggml_tensor* t_z_f32 = Leaf(
          ggml_new_tensor_2d(ctx, GGML_TYPE_F32, static_cast<std::int64_t>(kD * kH),
                             static_cast<std::int64_t>(t)),
          z_vec);
      ggml_tensor* t_z_bf16 = LeafBf16(
          ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, static_cast<std::int64_t>(kD * kH),
                             static_cast<std::int64_t>(t)),
          z_vec);
      ggml_tensor* ng_f32 =
          Place(kg::GdnNormGate(ctx, fc, t_nw, t_z_f32, 1e-5f, GGML_TYPE_F32, /*gate=*/0));
      ggml_tensor* ng_bf16 =
          Place(kg::GdnNormGate(ctx, fc, t_nw, t_z_bf16, 1e-5f, GGML_TYPE_BF16, /*gate=*/0));

      const float fc_us = bench([&] { return kg::RunKdaFusedChunk(*launch_, fc); }, 3, batch, 7);
      const float ng_us = bench([&] { return kg::RunGdnNormGate(*launch_, ng_f32); }, 3, batch, 7);
      const float cng_f32_us =
          bench([&] { return kg::RunKdaChunkNormGate(*launch_, fc, ng_f32); }, 3, batch, 7);
      const float cng_bf16_us =
          bench([&] { return kg::RunKdaChunkNormGate(*launch_, fc, ng_bf16); }, 3, batch, 7);
      std::cout << " | fused_chunk=" << std::setw(7) << fc_us
                << " | fc+ng=" << std::setw(7) << (fc_us + ng_us)
                << " | cng_f32=" << std::setw(7) << cng_f32_us
                << " | cng_bf16=" << std::setw(7) << cng_bf16_us;
    }
    if (ggml_us > 0.0f) {
      std::cout << " | ggml=" << std::setw(8) << ggml_us << " us"
                << " (speedup=" << std::setprecision(2)
                << (ggml_us / (chunk_us > 0.0f && t >= 32 ? chunk_us : step_us)) << "x)";
    }
    std::cout << "\n";
  }

  // Cold-HBM decode/verify measurement: rotate across 16 distinct 4 MB state buffers (64 MB > 24 MB L2)
  // so every launch reads/writes state from HBM, matching 34-layer GLM-5.3-Flash decode.
  std::cout << "\n=== KDA Cold-HBM Microbench (H=64, D=128, 16x4MB rotated state) ===\n";
  constexpr std::size_t kRing = 16;
  for (std::size_t t : {std::size_t{1}, std::size_t{8}}) {
    arena_ = std::make_unique<TensorArena>(TensorArena::Create(512).value());
    std::vector<ggml_tensor*> ring_nodes;
    std::vector<ggml_tensor*> ring_fused;
    ring_nodes.reserve(kRing);
    ring_fused.reserve(kRing);
    for (std::size_t r = 0; r < kRing; ++r) {
      auto rcd = BuildCase(kD, kH, kH, t, 1, static_cast<std::uint32_t>(1000 + r + t));
      ring_nodes.push_back(rcd.node);
      ring_fused.push_back(Place(kg::KdaFusedStep(
          arena_->context(), rcd.node->src[0], rcd.node->src[1], rcd.node->src[2], rcd.node->src[3],
          rcd.node->src[4], rcd.node->src[5], /*write_state=*/true, /*state_only=*/false)));
    }
    const double state_bytes = 2.0 * static_cast<double>(kH * kD * kD) * sizeof(float);
    const double tok_bytes = 5.0 * static_cast<double>(kH * kD * t) * sizeof(float);
    const double total_gb = (state_bytes + tok_bytes) / 1e9;

    auto bench_ring = [&](const std::vector<ggml_tensor*>& nodes, auto&& launch_one) -> float {
      for (std::size_t r = 0; r < kRing; ++r) {
        EXPECT_TRUE(launch_one(nodes[r]).has_value());
      }
      Finish();
      cudaStream_t cu_stream = static_cast<cudaStream_t>(launch_->native_stream().handle);
      std::vector<float> ms(5);
      for (std::size_t it = 0; it < ms.size(); ++it) {
        EXPECT_EQ(cudaEventRecord(ev0, cu_stream), cudaSuccess);
        for (std::size_t r = 0; r < kRing; ++r) {
          EXPECT_TRUE(launch_one(nodes[r]).has_value());
        }
        EXPECT_EQ(cudaEventRecord(ev1, cu_stream), cudaSuccess);
        EXPECT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
        EXPECT_EQ(cudaEventElapsedTime(&ms[it], ev0, ev1), cudaSuccess);
        ms[it] /= static_cast<float>(kRing);
      }
      std::sort(ms.begin(), ms.end());
      return ms[ms.size() / 2] * 1000.0f;
    };

    const float step_us =
        bench_ring(ring_nodes, [&](ggml_tensor* n) { return kg::RunKdaStep(*launch_, n); });
    const float fused_us =
        bench_ring(ring_fused, [&](ggml_tensor* n) { return kg::RunKdaFusedStep(*launch_, n); });
    const float ggml_us =
        bench_ring(ring_nodes, [&](ggml_tensor* n) { return kg::GatedDeltaNet(*launch_, n); });
    std::cout << std::fixed << std::setprecision(1) << "T=" << std::setw(4) << t
              << " | step=" << std::setw(6) << step_us << " us (" << std::setw(5)
              << (total_gb / (static_cast<double>(step_us) * 1e-6)) << " GB/s)"
              << " | fused_step=" << std::setw(6) << fused_us << " us (" << std::setw(5)
              << (total_gb / (static_cast<double>(fused_us) * 1e-6)) << " GB/s)"
              << " | ggml=" << std::setw(6) << ggml_us << " us (" << std::setw(5)
              << (total_gb / (static_cast<double>(ggml_us) * 1e-6)) << " GB/s)"
              << " | speedup=" << std::setprecision(2) << (ggml_us / fused_us) << "x\n";
  }

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
}

TEST_F(KdaGpuTest, FusedStepAndChunkRespectWriteAndStateOnly) {
  const auto facts = llmp::providers::QueryDeviceFacts(0);
  const bool has_bf16 = facts && facts->bf16_mma;

  struct Shape {
    std::size_t h, qk_h, d;
  };
  const std::vector<Shape> shapes = {{8, 4, 128}, {8, 8, 64}};
  std::uint32_t seed = 5500;
  for (const auto& sh : shapes) {
    for (std::size_t t : {std::size_t{1}, std::size_t{8}, std::size_t{48}}) {
      for (const bool use_chunk : {false, true}) {
        if (use_chunk && (!has_bf16 || t < 32)) continue;
        const double bound = use_chunk ? 1e-7 : 1e-10;
        const std::string tag = std::string(use_chunk ? "fused_chunk" : "fused_step") +
                                " H=" + std::to_string(sh.h) + " QK=" + std::to_string(sh.qk_h) +
                                " D=" + std::to_string(sh.d) + " T=" + std::to_string(t);
        auto run_fn = [&](ggml_tensor* n) {
          return use_chunk ? kg::RunKdaFusedChunk(*launch_, n) : kg::RunKdaFusedStep(*launch_, n);
        };

        // 1. write_state=true, state_only=false: updates state in-place and writes attn output.
        {
          arena_ = std::make_unique<TensorArena>(TensorArena::Create(128).value());
          auto cd = BuildCase(sh.d, sh.h, sh.qk_h, t, 1, seed++);
          const auto ref = ReferenceKda(sh.d, sh.h, sh.qk_h, t, 1, 1, cd.q, cd.k, cd.v, cd.g,
                                        cd.beta, cd.s);
          ggml_tensor* st = cd.node->src[5];
          ggml_tensor* node = Place(kg::KdaFusedStep(arena_->context(), cd.node->src[0],
                                                     cd.node->src[1], cd.node->src[2],
                                                     cd.node->src[3], cd.node->src[4], st,
                                                     /*write_state=*/true, /*state_only=*/false));
          ASSERT_TRUE(run_fn(node).has_value()) << tag << " write";
          const std::vector<float> got_o = Download(node);
          const std::vector<float> got_s = Download(st);
          EXPECT_LE(Nmse(got_o, ref.attn), bound) << tag << " write attn";
          EXPECT_LE(Nmse(got_s, ref.state), bound) << tag << " write state";
        }

        // 2. write_state=false (kVerify): writes attn output, leaves state bit-identical.
        {
          arena_ = std::make_unique<TensorArena>(TensorArena::Create(128).value());
          auto cd = BuildCase(sh.d, sh.h, sh.qk_h, t, 1, seed++);
          const auto ref = ReferenceKda(sh.d, sh.h, sh.qk_h, t, 1, 1, cd.q, cd.k, cd.v, cd.g,
                                        cd.beta, cd.s);
          ggml_tensor* st = cd.node->src[5];
          ggml_tensor* node = Place(kg::KdaFusedStep(arena_->context(), cd.node->src[0],
                                                     cd.node->src[1], cd.node->src[2],
                                                     cd.node->src[3], cd.node->src[4], st,
                                                     /*write_state=*/false, /*state_only=*/false));
          ASSERT_TRUE(run_fn(node).has_value()) << tag << " readonly";
          const std::vector<float> got_o = Download(node);
          const std::vector<float> got_s = Download(st);
          EXPECT_LE(Nmse(got_o, ref.attn), bound) << tag << " readonly attn";
          EXPECT_EQ(got_s, cd.s) << tag << " readonly mutated state!";
        }

        // 3. write_state=true, state_only=true (Commit): updates state, leaves dst untouched.
        {
          arena_ = std::make_unique<TensorArena>(TensorArena::Create(128).value());
          auto cd = BuildCase(sh.d, sh.h, sh.qk_h, t, 1, seed++);
          const auto ref = ReferenceKda(sh.d, sh.h, sh.qk_h, t, 1, 1, cd.q, cd.k, cd.v, cd.g,
                                        cd.beta, cd.s);
          ggml_tensor* st = cd.node->src[5];
          ggml_tensor* node = Place(kg::KdaFusedStep(arena_->context(), cd.node->src[0],
                                                     cd.node->src[1], cd.node->src[2],
                                                     cd.node->src[3], cd.node->src[4], st,
                                                     /*write_state=*/true, /*state_only=*/true));
          std::vector<float> sentinel(sh.d * sh.h * t, -123.5f);
          ASSERT_EQ(cudaMemcpy(node->data, sentinel.data(), ggml_nbytes(node),
                               cudaMemcpyHostToDevice),
                    cudaSuccess);
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          ASSERT_TRUE(run_fn(node).has_value()) << tag << " state_only";
          const std::vector<float> got_o = Download(node);
          const std::vector<float> got_s = Download(st);
          EXPECT_EQ(got_o, sentinel) << tag << " state_only touched dst!";
          EXPECT_LE(Nmse(got_s, ref.state), bound) << tag << " state_only state";
        }
      }
    }
  }
}

TEST_F(KdaGpuTest, ChunkNormGateMatchesFp64Reference) {
  const auto facts = llmp::providers::QueryDeviceFacts(0);
  if (!facts || !facts->bf16_mma) {
    GTEST_SKIP() << "device lacks kBf16Mma";
  }

  constexpr std::size_t kD = 128;
  constexpr std::size_t kH = 8;
  constexpr std::size_t kT = 48;
  std::uint32_t seed = 5600;
  for (const ggml_type dst_type : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
    for (const ggml_type z_type : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
      for (const std::int32_t gate : {0, 1}) {
        for (const bool write_state : {true, false}) {
          for (const bool extreme : {false, true}) {
            if (extreme && (dst_type != GGML_TYPE_F32 || z_type != GGML_TYPE_F32 || !write_state)) {
              continue;  // cover extreme-decay FP32 fallback without repeating all combos
            }
            arena_ = std::make_unique<TensorArena>(TensorArena::Create(128).value());
            auto cd = BuildCase(kD, kH, 4, kT, 1, seed++, extreme ? -8.0f : -1.5f,
                                extreme ? -3.0f : -0.02f);
            const auto ref =
                ReferenceKda(kD, kH, 4, kT, 1, 1, cd.q, cd.k, cd.v, cd.g, cd.beta, cd.s);

            std::mt19937 rng(seed++);
            std::normal_distribution<float> dist(0.0f, 1.0f);
            std::vector<float> nw(kD);
            std::vector<float> z(kD * kH * kT);
            for (float& x : nw) x = dist(rng);
            for (float& x : z) x = dist(rng);

            ggml_context* ctx = arena_->context();
            ggml_tensor* st = cd.node->src[5];
            ggml_tensor* chunk = Place(kg::KdaFusedStep(
                ctx, cd.node->src[0], cd.node->src[1], cd.node->src[2], cd.node->src[3],
                cd.node->src[4], st, write_state, /*state_only=*/false));
            ggml_tensor* t_nw = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kD), nw);
            ggml_tensor* raw_z = ggml_new_tensor_2d(
                ctx, z_type, static_cast<std::int64_t>(kD * kH), static_cast<std::int64_t>(kT));
            ggml_tensor* t_z = (z_type == GGML_TYPE_BF16) ? LeafBf16(raw_z, z) : Leaf(raw_z, z);
            ggml_tensor* ng =
                Place(kg::GdnNormGate(ctx, chunk, t_nw, t_z, 1e-5f, dst_type, gate));

            ASSERT_TRUE(kg::RunKdaChunkNormGate(*launch_, chunk, ng).has_value());

            std::vector<float> z_eff = z;
            if (z_type == GGML_TYPE_BF16) {
              for (float& x : z_eff) x = Bf16ToFloat(FloatToBf16(x));
            }
            const std::vector<double> want_out =
                ReferenceNormGate(ref.attn, nw, z_eff, kD, kH * kT, 1e-5f, gate == 1);
            const std::vector<float> got_out = DownloadAsFloat(ng);
            const double out_bound = (dst_type == GGML_TYPE_BF16) ? 1e-4 : 1e-7;
            EXPECT_LE(Nmse(got_out, want_out), out_bound)
                << "dst=" << (dst_type == GGML_TYPE_BF16 ? "BF16" : "F32")
                << " z=" << (z_type == GGML_TYPE_BF16 ? "BF16" : "F32") << " gate=" << gate
                << " write=" << write_state << " extreme=" << extreme;

            const std::vector<float> got_s = Download(st);
            if (write_state) {
              EXPECT_LE(Nmse(got_s, ref.state), 1e-7);
            } else {
              EXPECT_EQ(got_s, cd.s) << "read-only chunk_norm_gate mutated state!";
            }
          }
        }
      }
    }
  }
}

}  // namespace
