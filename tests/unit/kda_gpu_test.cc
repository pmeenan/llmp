// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GPU unit tests and microbenchmark for vector-gate KDA kernels:
//   - llmp.kda.step (register-tiled F32 state recurrence)
//   - llmp.kda.chunk (32-token WY/UT chunked prefill on BF16-pair tensor cores)

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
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
    arena_ = std::make_unique<TensorArena>(TensorArena::Create(256).value());
    std::vector<ggml_tensor*> ring_nodes;
    ring_nodes.reserve(kRing);
    for (std::size_t r = 0; r < kRing; ++r) {
      ring_nodes.push_back(BuildCase(kD, kH, kH, t, 1, static_cast<std::uint32_t>(1000 + r + t)).node);
    }
    const double state_bytes = 2.0 * static_cast<double>(kH * kD * kD) * sizeof(float);
    const double tok_bytes = 5.0 * static_cast<double>(kH * kD * t) * sizeof(float);
    const double total_gb = (state_bytes + tok_bytes) / 1e9;

    auto bench_ring = [&](auto&& launch_one) -> float {
      for (std::size_t r = 0; r < kRing; ++r) {
        EXPECT_TRUE(launch_one(ring_nodes[r]).has_value());
      }
      Finish();
      cudaStream_t cu_stream = static_cast<cudaStream_t>(launch_->native_stream().handle);
      std::vector<float> ms(5);
      for (std::size_t it = 0; it < ms.size(); ++it) {
        EXPECT_EQ(cudaEventRecord(ev0, cu_stream), cudaSuccess);
        for (std::size_t r = 0; r < kRing; ++r) {
          EXPECT_TRUE(launch_one(ring_nodes[r]).has_value());
        }
        EXPECT_EQ(cudaEventRecord(ev1, cu_stream), cudaSuccess);
        EXPECT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
        EXPECT_EQ(cudaEventElapsedTime(&ms[it], ev0, ev1), cudaSuccess);
        ms[it] /= static_cast<float>(kRing);
      }
      std::sort(ms.begin(), ms.end());
      return ms[ms.size() / 2] * 1000.0f;
    };

    const float step_us = bench_ring([&](ggml_tensor* n) { return kg::RunKdaStep(*launch_, n); });
    const float ggml_us = bench_ring([&](ggml_tensor* n) { return kg::GatedDeltaNet(*launch_, n); });
    std::cout << std::fixed << std::setprecision(1) << "T=" << std::setw(4) << t
              << " | step=" << std::setw(6) << step_us << " us (" << std::setw(5)
              << (total_gb / (static_cast<double>(step_us) * 1e-6)) << " GB/s)"
              << " | ggml=" << std::setw(6) << ggml_us << " us (" << std::setw(5)
              << (total_gb / (static_cast<double>(ggml_us) * 1e-6)) << " GB/s)"
              << " | speedup=" << std::setprecision(2) << (ggml_us / step_us) << "x\n";
  }

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
}

}  // namespace
