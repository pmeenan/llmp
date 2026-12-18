// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GPU unit tests and microbenchmark for vector-gate KDA kernels:
//   - llmp.kda.step / llmp.kda.fused_step (register-tiled F32 state recurrence)
//   - llmp.kda.chunk / llmp.kda.fused_chunk (32-token WY/UT chunked prefill on BF16-pair MMA)
//   - llmp.kda.chunk_norm_gate (fused chunked prefill + RMSNorm * sigmoid/SiLU epilogue)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <print>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "base/bytes.h"
#include "checked.h"
#include "execution/registry.h"
#include "ggml.h"
#include "ir/builder.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/mxfp8_cutlass.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/tensors.h"
#include "legacy_stream.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"
#include "providers/device_runtime.h"

using llmp::test_support::Checked;

namespace {

using llmp::test_support::AwaitLegacySetup;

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
    execution_ = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
    stream_ = Checked(execution_->CreateStream());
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
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(1024)));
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

  // The strong-decay prefill against the recurrent step; `bound_time` adds the
  // fast-over-slow speedup bound, which holds only on an unshared GPU.
  void RunStrongDecayPrefill(bool bound_time);

  void Finish() {
    const auto fence = Checked(execution_->Record(stream_));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    FenceState state = FenceState::kPending;
    while ((state = Checked(execution_->Query(fence))) == FenceState::kPending &&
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

  static std::uint16_t FloatToF16(float f) {
    const __half h = __float2half_rn(f);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
  }

  static float F16ToFloat(std::uint16_t bits) {
    __half h{};
    std::memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
  }

  ggml_tensor* LeafF16(ggml_tensor* tensor, const std::vector<float>& data) {
    const std::uint64_t address = Allocate(ggml_nbytes(tensor));
    TensorArena::Bind(tensor, address);
    std::vector<std::uint16_t> f16(data.size());
    for (std::size_t i = 0; i < data.size(); ++i) {
      f16[i] = FloatToF16(data[i]);
    }
    EXPECT_EQ(f16.size() * sizeof(std::uint16_t), ggml_nbytes(tensor));
    EXPECT_EQ(cudaMemcpy(tensor->data, f16.data(), ggml_nbytes(tensor), cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    return tensor;
  }

  ggml_tensor* LeafI32(ggml_tensor* tensor, const std::vector<std::int32_t>& data) {
    const std::uint64_t address = Allocate(ggml_nbytes(tensor));
    TensorArena::Bind(tensor, address);
    EXPECT_EQ(data.size() * sizeof(std::int32_t), ggml_nbytes(tensor));
    EXPECT_EQ(cudaMemcpy(tensor->data, data.data(), ggml_nbytes(tensor), cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    return tensor;
  }

  std::vector<float> DownloadAsFloat(const ggml_tensor* tensor) {
    if (tensor->type == GGML_TYPE_F32) return Download(tensor);
    const bool f16 = tensor->type == GGML_TYPE_F16;
    EXPECT_TRUE(f16 || tensor->type == GGML_TYPE_BF16);
    Finish();
    std::vector<std::uint16_t> raw(static_cast<std::size_t>(ggml_nelements(tensor)));
    EXPECT_EQ(cudaMemcpy(raw.data(), tensor->data, ggml_nbytes(tensor), cudaMemcpyDeviceToHost),
              cudaSuccess);
    std::vector<float> out(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
      out[i] = f16 ? F16ToFloat(raw[i]) : Bf16ToFloat(raw[i]);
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
        arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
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
        arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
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
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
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
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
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
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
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
  arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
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
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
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
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(512)));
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
          arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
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
          arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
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
          arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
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
  for (const ggml_type dst_type : {GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_F16}) {
    for (const ggml_type z_type : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
      for (const std::int32_t gate : {0, 1}) {
        for (const bool write_state : {true, false}) {
          for (const bool extreme : {false, true}) {
            if (extreme && (dst_type != GGML_TYPE_F32 || z_type != GGML_TYPE_F32 || !write_state)) {
              continue;  // cover extreme-decay FP32 fallback without repeating all combos
            }
            arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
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
            double out_bound = 1e-7;
            if (dst_type == GGML_TYPE_BF16) {
              out_bound = 1e-4;
            } else if (dst_type == GGML_TYPE_F16) {
              out_bound = 1e-5;
            }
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

TEST_F(KdaGpuTest, MidpointShiftedChunkMatchesFp64Reference) {
  const auto facts = llmp::providers::QueryDeviceFacts(0);
  if (!facts || !facts->bf16_mma) {
    GTEST_SKIP() << "Requires BF16 MMA";
  }

  auto make_inputs = [](std::size_t d, std::size_t heads, std::size_t qk_heads, std::size_t tokens,
                        std::uint32_t seed, auto&& fill_g) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> b_dist(0.05f, 0.95f);
    CaseData cd;
    cd.q.resize(d * qk_heads * tokens);
    cd.k.resize(d * qk_heads * tokens);
    cd.v.resize(d * heads * tokens);
    cd.g.resize(d * heads * tokens);
    cd.beta.resize(heads * tokens);
    cd.s.resize(d * d * heads);
    for (std::size_t i = 0; i < cd.q.size(); i += d) {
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
    for (float& x : cd.beta) x = b_dist(rng);
    for (float& x : cd.s) x = norm(rng) * 0.25f;
    fill_g(rng, cd.g);
    return cd;
  };

  auto check_case = [&](std::size_t d, std::size_t heads, std::size_t qk_heads, std::size_t tokens,
                        std::uint32_t seed, const std::string& label, auto&& fill_g) {
    const CaseData cd = make_inputs(d, heads, qk_heads, tokens, seed, fill_g);
    const auto ref =
        ReferenceKda(d, heads, qk_heads, tokens, 1, 1, cd.q, cd.k, cd.v, cd.g, cd.beta, cd.s);

    // 1. Standalone llmp.kda.chunk.
    {
      arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
      ggml_context* ctx = arena_->context();
      const auto sd = static_cast<std::int64_t>(d);
      const auto sh = static_cast<std::int64_t>(heads);
      const auto sqk = static_cast<std::int64_t>(qk_heads);
      const auto st = static_cast<std::int64_t>(tokens);
      ggml_tensor* tq = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sqk, st, 1), cd.q);
      ggml_tensor* tk = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sqk, st, 1), cd.k);
      ggml_tensor* tv = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sh, st, 1), cd.v);
      ggml_tensor* tg = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sh, st, 1), cd.g);
      ggml_tensor* tb = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, sh, st, 1), cd.beta);
      ggml_tensor* ts = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sd, sh, 1), cd.s);
      ggml_tensor* node = Place(
          ggml_gated_delta_net_ext(ctx, tq, tk, tv, tg, tb, ts, nullptr, nullptr, nullptr, nullptr,
                                   false));
      ASSERT_TRUE(kg::RunKdaChunk(*launch_, node).has_value()) << label;
      VerifyOutput(Download(node), ref, 2e-7, label);
    }

    // 2. Fused KdaChunkNormGate (D == 128 only; F32 & BF16 output, write_state = true & false).
    if (d == 128) {
      std::mt19937 nrng(seed + 10001U);
      std::normal_distribution<float> norm(0.0f, 1.0f);
      std::vector<float> nw(d);
      std::vector<float> z(d * heads * tokens);
      for (float& x : nw) x = 0.5f + (0.3f * norm(nrng));
      for (float& x : z) x = norm(nrng);
      for (const ggml_type dst_type : {GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_F16}) {
        for (const bool write_state : {true, false}) {
          arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
          ggml_context* ctx = arena_->context();
          const auto sd = static_cast<std::int64_t>(d);
          const auto sh = static_cast<std::int64_t>(heads);
          const auto sqk = static_cast<std::int64_t>(qk_heads);
          const auto st = static_cast<std::int64_t>(tokens);
          ggml_tensor* tq = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sqk, st, 1), cd.q);
          ggml_tensor* tk = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sqk, st, 1), cd.k);
          ggml_tensor* tv = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sh, st, 1), cd.v);
          ggml_tensor* tg = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sh, st, 1), cd.g);
          ggml_tensor* tb = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, sh, st, 1), cd.beta);
          ggml_tensor* ts = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sd, sh, 1), cd.s);
          ggml_tensor* chunk =
              Place(kg::KdaFusedStep(ctx, tq, tk, tv, tg, tb, ts, write_state, false));
          ggml_tensor* t_nw = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, sd), nw);
          ggml_tensor* t_z = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, sd * sh, st), z);
          ggml_tensor* ng = Place(kg::GdnNormGate(ctx, chunk, t_nw, t_z, 1e-5f, dst_type, 1));
          ASSERT_TRUE(kg::RunKdaChunkNormGate(*launch_, chunk, ng).has_value()) << label;
          const auto want = ReferenceNormGate(ref.attn, nw, z, d, heads * tokens, 1e-5f, true);
          double bound = 2e-7;
          if (dst_type == GGML_TYPE_BF16) {
            bound = 1e-4;
          } else if (dst_type == GGML_TYPE_F16) {
            bound = 1e-5;
          }
          EXPECT_LE(Nmse(DownloadAsFloat(ng), want), bound) << label;
          const std::vector<float> got_s = Download(ts);
          if (write_state) {
            EXPECT_LE(Nmse(got_s, ref.state), 1e-7) << label;
          } else {
            EXPECT_EQ(got_s, cd.s) << label;
          }
        }
      }
    }
  };

  std::uint32_t seed = 4100U;
  for (const auto [d, h, qk_h] :
       {std::tuple{std::size_t{64}, std::size_t{8}, std::size_t{4}},
        std::tuple{std::size_t{128}, std::size_t{16}, std::size_t{4}}}) {
    for (const std::size_t tokens : {std::size_t{64}, std::size_t{128}, std::size_t{177},
                                     std::size_t{512}}) {
      check_case(d, h, qk_h, tokens, seed++,
                 "uniform_g=-5.0 D=" + std::to_string(d) + " T=" + std::to_string(tokens),
                 [](std::mt19937&, std::vector<float>& g) { std::ranges::fill(g, -5.0f); });

      check_case(d, h, qk_h, tokens, seed++,
                 "random_g[-5,0] D=" + std::to_string(d) + " T=" + std::to_string(tokens),
                 [](std::mt19937& rng, std::vector<float>& g) {
                   std::uniform_real_distribution<float> dist(-5.0f, 0.0f);
                   for (float& x : g) x = dist(rng);
                 });

      check_case(d, h, qk_h, tokens, seed++,
                 "step_g D=" + std::to_string(d) + " T=" + std::to_string(tokens),
                 [d, h](std::mt19937&, std::vector<float>& g) {
                   const std::size_t stride = d * h;
                   for (std::size_t tok = 0; tok * stride < g.size(); ++tok) {
                     for (std::size_t ch = 0; ch < stride; ++ch) {
                       const bool half0 = (tok % 32U) < 16U;
                       const bool flip = (ch & 1U) != 0U;
                       g[(tok * stride) + ch] = (half0 != flip) ? -5.0f : -0.01f;
                     }
                   }
                 });
    }
  }

  // Partial tail n <= 16 (T = 41 -> n = 9, T = 79 -> n = 15) and fast -> !fast -> fast across
  // chunks.
  for (const std::size_t tokens : {std::size_t{41}, std::size_t{79}}) {
    check_case(64, 8, 4, tokens, seed++, "tail<=16 uniform_g=-5.0 D=64 T=" + std::to_string(tokens),
               [](std::mt19937&, std::vector<float>& g) { std::ranges::fill(g, -5.0f); });
    check_case(128, 8, 4, tokens, seed++,
               "tail<=16 random_g[-5,0] D=128 T=" + std::to_string(tokens),
               [](std::mt19937& rng, std::vector<float>& g) {
                 std::uniform_real_distribution<float> dist(-5.0f, 0.0f);
                 for (float& x : g) x = dist(rng);
               });
  }
  check_case(128, 8, 4, 79, seed++, "fast_to_slow_to_fast_tail15 D=128 T=79",
             [](std::mt19937& rng, std::vector<float>& g) {
               const std::size_t stride = 128U * 8U;
               std::uniform_real_distribution<float> fast_dist(-5.0f, 0.0f);
               for (std::size_t tok = 0; tok < 79U; ++tok) {
                 const bool slow_chunk = tok >= 32U && tok < 64U;
                 for (std::size_t ch = 0; ch < stride; ++ch) {
                   g[(tok * stride) + ch] = slow_chunk ? -5.5f : fast_dist(rng);
                 }
               }
             });
  check_case(128, 8, 4, 79, seed++, "fast_to_slow_tail15 D=128 T=79",
             [](std::mt19937& rng, std::vector<float>& g) {
               const std::size_t stride = 128U * 8U;
               std::uniform_real_distribution<float> fast_dist(-5.0f, 0.0f);
               for (std::size_t tok = 0; tok < 79U; ++tok) {
                 const bool slow_chunk = tok >= 64U;
                 for (std::size_t ch = 0; ch < stride; ++ch) {
                   g[(tok * stride) + ch] = slow_chunk ? -5.5f : fast_dist(rng);
                 }
               }
             });

  // Fallback checks beyond -g_last <= 160 or half-chunk drop <= 76.
  check_case(128, 8, 4, 64, seed++, "fallback_g=-5.5",
             [](std::mt19937&, std::vector<float>& g) { std::ranges::fill(g, -5.5f); });
  check_case(128, 8, 4, 64, seed++, "fallback_half0_drop>76",
             [](std::mt19937&, std::vector<float>& g) {
               const std::size_t stride = 128U * 8U;
               for (std::size_t tok = 0; tok < 64U; ++tok) {
                 const std::size_t tloc = tok % 32U;
                 const float gv = (tloc >= 1U && tloc <= 15U) ? -5.2f : 0.0f;
                 std::fill_n(g.data() + (tok * stride), stride, gv);
               }
             });
  check_case(128, 8, 4, 64, seed++, "fallback_half1_drop>76",
             [](std::mt19937&, std::vector<float>& g) {
               const std::size_t stride = 128U * 8U;
               for (std::size_t tok = 0; tok < 64U; ++tok) {
                 const std::size_t tloc = tok % 32U;
                 const float gv = (tloc >= 17U && tloc <= 31U) ? -5.2f : 0.0f;
                 std::fill_n(g.data() + (tok * stride), stride, gv);
               }
             });
}

void KdaGpuTest::RunStrongDecayPrefill(bool bound_time) {
  const auto facts = llmp::providers::QueryDeviceFacts(0);
  if (!facts || !facts->bf16_mma) {
    GTEST_SKIP() << "Requires BF16 MMA";
  }

  constexpr std::size_t kD = 128;
  constexpr std::size_t kH = 64;
  constexpr std::size_t kT = 4096;
  arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));

  std::mt19937 rng(7001U);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::uniform_real_distribution<float> b_dist(0.05f, 0.95f);
  std::vector<float> q(kD * kH * kT), k(kD * kH * kT), v(kD * kH * kT), beta(kH * kT),
      s_init(kD * kD * kH);
  for (std::size_t i = 0; i < q.size(); i += kD) {
    float sq = 0.0f, sk = 0.0f;
    for (std::size_t j = 0; j < kD; ++j) {
      q[i + j] = norm(rng);
      k[i + j] = norm(rng);
      sq += q[i + j] * q[i + j];
      sk += k[i + j] * k[i + j];
    }
    const float iq = 1.0f / std::sqrt(sq + 1e-6f);
    const float ik = 1.0f / std::sqrt(sk + 1e-6f);
    for (std::size_t j = 0; j < kD; ++j) {
      q[i + j] *= iq;
      k[i + j] *= ik;
    }
  }
  for (float& x : v) x = norm(rng) * 0.5f;
  for (float& x : beta) x = b_dist(rng);
  for (float& x : s_init) x = norm(rng) * 0.25f;
  std::vector<float> g_fast(kD * kH * kT, -3.5f);
  std::vector<float> g_slow(kD * kH * kT, -5.5f);

  ggml_context* ctx = arena_->context();
  const auto sd = static_cast<std::int64_t>(kD);
  const auto sh = static_cast<std::int64_t>(kH);
  const auto st = static_cast<std::int64_t>(kT);
  ggml_tensor* tq = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sh, st, 1), q);
  ggml_tensor* tk = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sh, st, 1), k);
  ggml_tensor* tv = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sh, st, 1), v);
  ggml_tensor* tb = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, sh, st, 1), beta);
  ggml_tensor* tg_fast = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sh, st, 1), g_fast);
  ggml_tensor* tg_slow = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sh, st, 1), g_slow);
  ggml_tensor* ts_step = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sd, sh, 1), s_init);
  ggml_tensor* ts_fast = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sd, sh, 1), s_init);
  ggml_tensor* ts_slow = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sd, sd, sh, 1), s_init);

  ggml_tensor* n_step = Place(
      ggml_gated_delta_net_ext(ctx, tq, tk, tv, tg_fast, tb, ts_step, nullptr, nullptr, nullptr,
                               nullptr, false));
  ggml_tensor* n_fast = Place(
      ggml_gated_delta_net_ext(ctx, tq, tk, tv, tg_fast, tb, ts_fast, nullptr, nullptr, nullptr,
                               nullptr, false));
  ggml_tensor* n_slow = Place(
      ggml_gated_delta_net_ext(ctx, tq, tk, tv, tg_slow, tb, ts_slow, nullptr, nullptr, nullptr,
                               nullptr, false));

  ASSERT_TRUE(kg::RunKdaStep(*launch_, n_step).has_value());
  ASSERT_TRUE(kg::RunKdaChunk(*launch_, n_fast).has_value());
  const std::vector<float> got_step = Download(n_step);
  const std::vector<float> got_fast = Download(n_fast);
  std::vector<double> step_fp64(got_step.begin(), got_step.end());
  EXPECT_LE(Nmse(got_fast, step_fp64), 1e-7);
  if (!bound_time) return;

  cudaEvent_t ev0{}, ev1{};
  ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);
  auto bench_ms = [&](ggml_tensor* node) -> float {
    for (int i = 0; i < 2; ++i) {
      EXPECT_TRUE(kg::RunKdaChunk(*launch_, node).has_value());
    }
    Finish();
    cudaStream_t cu_stream = static_cast<cudaStream_t>(launch_->native_stream().handle);
    std::vector<float> ms(5);
    for (float& m : ms) {
      EXPECT_EQ(cudaEventRecord(ev0, cu_stream), cudaSuccess);
      for (int b = 0; b < 3; ++b) {
        EXPECT_TRUE(kg::RunKdaChunk(*launch_, node).has_value());
      }
      EXPECT_EQ(cudaEventRecord(ev1, cu_stream), cudaSuccess);
      EXPECT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
      EXPECT_EQ(cudaEventElapsedTime(&m, ev0, ev1), cudaSuccess);
      m /= 3.0f;
    }
    std::ranges::sort(ms);
    return ms[ms.size() / 2];
  };

  const float fast_ms = bench_ms(n_fast);
  const float slow_ms = bench_ms(n_slow);
  EXPECT_EQ(cudaEventDestroy(ev0), cudaSuccess);
  EXPECT_EQ(cudaEventDestroy(ev1), cudaSuccess);

  const float speedup = slow_ms / fast_ms;
  std::cout << std::fixed << std::setprecision(3) << "[BENCH] KdaChunkKernel H=64 D=128 T=4096"
            << " g=-3.5 (fast) = " << fast_ms << " ms vs g=-5.5 (!fast) = " << slow_ms
            << " ms (speedup = " << std::setprecision(2) << speedup << "x)\n";
  EXPECT_GT(speedup, 2.0f);
}

TEST_F(KdaGpuTest, StrongDecayPrefillMatchesStepH64D128) {
  RunStrongDecayPrefill(/*bound_time=*/false);
}

// Label `timing`.
TEST_F(KdaGpuTest, StrongDecayPrefillBenchH64D128) { RunStrongDecayPrefill(/*bound_time=*/true); }

TEST_F(KdaGpuTest, GdnConvAndHistoryAcceptF16Qkv) {
  auto reg = llmp::execution::Registry::Create(kg::Implementations());
  ASSERT_TRUE(reg.has_value());
  const auto facts = llmp::providers::QueryDeviceFacts(0);
  const std::uint32_t arch = (facts && facts->architecture > 0) ? (facts->architecture / 10U) : 80U;
  const std::uint32_t features =
      (facts && facts->bf16_mma) ? llmp::execution::Feature::kBf16Mma : 0U;

  // 1. Registry capability checks for Encoding::kF16 qkv input.
  {
    constexpr std::uint64_t kC = 256;
    constexpr std::uint64_t kT = 16;
    std::array<llmp::execution::OperandFormat, 4> ops{};
    ops[0] = {.operand = 0,
              .encoding = llmp::format::Encoding::kF16,
              .layout = llmp::format::Layout::kDense,
              .ne = {kC, kT, 1, 1}};
    ops[1] = {.operand = 1,
              .encoding = llmp::format::Encoding::kF32,
              .layout = llmp::format::Layout::kDense,
              .ne = {3 * kC, 1, 1, 1}};
    ops[2] = {.operand = 2,
              .encoding = llmp::format::Encoding::kF32,
              .layout = llmp::format::Layout::kDense,
              .ne = {4, kC, 1, 1}};
    ops[3] = {.operand = llmp::execution::kOutputOperand,
              .encoding = llmp::format::Encoding::kF32,
              .layout = llmp::format::Layout::kDense,
              .ne = {kC, kT, 1, 1}};
    const ir::GdnConvParams conv_p{.eps = 1e-6f, .scale = 1.0f, .qk_channels = kC, .head = 128};
    llmp::execution::CapabilityQuery q{};
    q.op = ir::Fused(ir::FusedKind::kGdnConv);
    q.arch = arch;
    q.features = features;
    q.operands = ops;
    q.params = std::as_bytes(std::span(&conv_p, 1));
    const auto best = llmp::execution::BestCandidate(*reg, q);
    ASSERT_TRUE(best.has_value());
    EXPECT_EQ(reg->at(*best).name, kg::kGdnConvName);

    std::array<llmp::execution::OperandFormat, 3> hops{
        ops[0],
        ops[1],
        {.operand = llmp::execution::kOutputOperand,
         .encoding = llmp::format::Encoding::kF32,
         .layout = llmp::format::Layout::kDense,
         .ne = {3 * kC, 1, 1, 1}},
    };
    const ir::GdnHistoryParams hist_p{.taps = 3};
    llmp::execution::CapabilityQuery hq{};
    hq.op = ir::Fused(ir::FusedKind::kGdnHistory);
    hq.arch = arch;
    hq.features = features;
    hq.operands = hops;
    hq.params = std::as_bytes(std::span(&hist_p, 1));
    const auto hbest = llmp::execution::BestCandidate(*reg, hq);
    ASSERT_TRUE(hbest.has_value());
    EXPECT_EQ(reg->at(*hbest).name, kg::kGdnHistoryName);

    std::vector<llmp::execution::OperandFormat> oops;
    oops.push_back(ops[0]);
    oops.push_back({.operand = 1,
                    .encoding = llmp::format::Encoding::kF32,
                    .layout = llmp::format::Layout::kDense,
                    .ne = {4, kC, 1, 1}});
    oops.push_back({.operand = 2,
                    .encoding = llmp::format::Encoding::kI32,
                    .layout = llmp::format::Layout::kDense,
                    .ne = {1, 1, 1, 1}});
    oops.push_back({.operand = 3,
                    .encoding = llmp::format::Encoding::kF32,
                    .layout = llmp::format::Layout::kDense,
                    .ne = {3 * kC, 1, 1, 1}});
    oops.push_back({.operand = 4,
                    .encoding = llmp::format::Encoding::kF32,
                    .layout = llmp::format::Layout::kDense,
                    .ne = {3 * kC, 1, 1, 1}});
    oops.push_back(ops[3]);
    const ir::GdnOwnersConvParams oconv_p{
        .conv = {.eps = 1e-6f, .scale = 0.5f, .qk_channels = kC, .head = 128},
        .owners = 2,
        .read_only = false};
    llmp::execution::CapabilityQuery oq{};
    oq.op = ir::Fused(ir::FusedKind::kGdnOwnersConv);
    oq.arch = arch;
    oq.features = features;
    oq.operands = oops;
    oq.params = std::as_bytes(std::span(&oconv_p, 1));
    const auto obest = llmp::execution::BestCandidate(*reg, oq);
    ASSERT_TRUE(obest.has_value());
    EXPECT_EQ(reg->at(*obest).name, kg::kGdnOwnersConvName);
  }

  // 2. GdnConv & GdnHistory on F16 qkv match F32(F16ToFloat(qkv)) bit-for-bit and CPU reference.
  std::mt19937 rng(8100U);
  std::normal_distribution<float> norm(0.0f, 0.5f);
  constexpr std::int64_t kHead = 128;
  constexpr std::int64_t kQkCh = 2 * kHead;
  constexpr std::int64_t kCh = 4 * kHead;
  constexpr float kEps = 1e-6f;
  constexpr float kScale = 1.0f / 11.3137085f;
  for (const std::int64_t t : {std::int64_t{1}, std::int64_t{6}, std::int64_t{37}}) {
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
    ggml_context* ctx = arena_->context();
    std::vector<float> x_raw(static_cast<std::size_t>(kCh * t));
    std::vector<float> x_q(static_cast<std::size_t>(kCh * t));
    std::vector<float> hist(static_cast<std::size_t>(3 * kCh));
    std::vector<float> w(static_cast<std::size_t>(4 * kCh));
    for (std::size_t i = 0; i < x_raw.size(); ++i) {
      x_raw[i] = norm(rng);
      x_q[i] = F16ToFloat(FloatToF16(x_raw[i]));
    }
    for (float& v : hist) v = norm(rng);
    for (float& v : w) v = norm(rng);

    ggml_tensor* tx_f16 = LeafF16(ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kCh, t), x_raw);
    ggml_tensor* tx_f32 = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kCh, t), x_q);
    ggml_tensor* th = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3 * kCh), hist);
    ggml_tensor* tw = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, kCh), w);

    ggml_tensor* c_f16 = Place(kg::GdnConv(ctx, tx_f16, th, tw, kQkCh, kHead, kEps, kScale));
    ggml_tensor* c_f32 = Place(kg::GdnConv(ctx, tx_f32, th, tw, kQkCh, kHead, kEps, kScale));
    ASSERT_TRUE(kg::RunGdnConv(*launch_, c_f16).has_value());
    ASSERT_TRUE(kg::RunGdnConv(*launch_, c_f32).has_value());
    const auto got_f16 = Download(c_f16);
    const auto got_f32 = Download(c_f32);
    EXPECT_EQ(got_f16, got_f32) << "GdnConv F16 T=" << t;

    // CPU reference on F16-rounded values.
    std::vector<double> ref_out(static_cast<std::size_t>(kCh * t), 0.0);
    for (std::size_t row = 0; row < static_cast<std::size_t>(t); ++row) {
      for (std::size_t h = 0; h < static_cast<std::size_t>(kCh / kHead); ++h) {
        std::array<double, kHead> silu{};
        double ss = 0.0;
        for (std::size_t i = 0; i < static_cast<std::size_t>(kHead); ++i) {
          const std::size_t c = (h * static_cast<std::size_t>(kHead)) + i;
          double sum = 0.0;
          for (std::size_t j = 0; j < 4; ++j) {
            const std::size_t tau = row + j;
            const double val =
                (tau < 3) ? hist[(c * 3) + tau]
                          : x_q[((tau - 3) * static_cast<std::size_t>(kCh)) + c];
            sum += val * static_cast<double>(w[(c * 4) + j]);
          }
          const double v = sum / (1.0 + std::exp(-sum));
          silu[i] = v;
          ss += v * v;
        }
        const double inv = 1.0 / std::sqrt((ss / static_cast<double>(kHead)) + kEps);
        const bool is_qk =
            (h * static_cast<std::size_t>(kHead)) < static_cast<std::size_t>(kQkCh);
        for (std::size_t i = 0; i < static_cast<std::size_t>(kHead); ++i) {
          const std::size_t c = (h * static_cast<std::size_t>(kHead)) + i;
          const double v = silu[i];
          ref_out[(row * static_cast<std::size_t>(kCh)) + c] =
              is_qk ? (v * inv * static_cast<double>(kScale)) : v;
        }
      }
    }
    EXPECT_LE(MaxAbs(got_f16, ref_out), 1e-5) << "GdnConv CPU ref T=" << t;

    ggml_tensor* h_f16 = Place(kg::GdnHistory(ctx, tx_f16, 3, th));
    ggml_tensor* h_f32 = Place(kg::GdnHistory(ctx, tx_f32, 3, th));
    ASSERT_TRUE(kg::RunGdnHistory(*launch_, h_f16).has_value());
    ASSERT_TRUE(kg::RunGdnHistory(*launch_, h_f32).has_value());
    EXPECT_EQ(Download(h_f16), Download(h_f32)) << "GdnHistory F16 T=" << t;
  }

  // 3. GdnOwnersConv (owners=3, n=4, write=true & false) on F16 qkv matches F32 bit-for-bit.
  for (const bool write : {true, false}) {
    constexpr std::int64_t kOwners = 3;
    constexpr std::int64_t kN = 4;
    constexpr std::int64_t kTotal = kOwners * kN;
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
    ggml_context* ctx = arena_->context();
    std::vector<float> x_raw(static_cast<std::size_t>(kCh * kTotal));
    std::vector<float> x_q(static_cast<std::size_t>(kCh * kTotal));
    std::vector<float> w(static_cast<std::size_t>(4 * kCh));
    for (std::size_t i = 0; i < x_raw.size(); ++i) {
      x_raw[i] = norm(rng);
      x_q[i] = F16ToFloat(FloatToF16(x_raw[i]));
    }
    for (float& v : w) v = norm(rng);
    ggml_tensor* tx_f16 = LeafF16(ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kCh, kTotal), x_raw);
    ggml_tensor* tx_f32 = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kCh, kTotal), x_q);
    ggml_tensor* tw = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, kCh), w);

    std::array<std::vector<float>, kOwners> h_init;
    std::array<ggml_tensor*, kOwners> h_f16{};
    std::array<ggml_tensor*, kOwners> h_f32{};
    for (std::size_t o = 0; o < kOwners; ++o) {
      h_init[o].resize(static_cast<std::size_t>(3 * kCh));
      for (float& v : h_init[o]) v = norm(rng);
      h_f16[o] = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3 * kCh), h_init[o]);
      h_f32[o] = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3 * kCh), h_init[o]);
    }
    ggml_tensor* oc_f16 =
        Place(kg::GdnOwnersConv(ctx, tx_f16, tw, h_f16, kQkCh, kHead, kEps, kScale, write));
    ggml_tensor* oc_f32 =
        Place(kg::GdnOwnersConv(ctx, tx_f32, tw, h_f32, kQkCh, kHead, kEps, kScale, write));
    ASSERT_TRUE(kg::RunGdnOwnersConv(*launch_, oc_f16).has_value());
    ASSERT_TRUE(kg::RunGdnOwnersConv(*launch_, oc_f32).has_value());
    EXPECT_EQ(Download(oc_f16), Download(oc_f32)) << "GdnOwnersConv write=" << write;
    for (std::size_t o = 0; o < kOwners; ++o) {
      const auto got_h16 = Download(h_f16[o]);
      EXPECT_EQ(got_h16, Download(h_f32[o])) << "GdnOwnersConv hist write=" << write;
      if (!write) {
        EXPECT_EQ(got_h16, h_init[o]) << "read-only GdnOwnersConv mutated history";
      }
    }
  }
}

TEST_F(KdaGpuTest, KdaOwnersStepAndCommitStepMatchFp64Reference) {
  auto reg = llmp::execution::Registry::Create(kg::Implementations());
  ASSERT_TRUE(reg.has_value());
  ASSERT_TRUE(reg->Find(kg::kKdaOwnersStepName).has_value());
  ASSERT_TRUE(reg->Find(kg::kKdaOwnersCommitStepName).has_value());

  const auto facts = llmp::providers::QueryDeviceFacts(0);
  const std::uint32_t arch = (facts && facts->architecture > 0) ? (facts->architecture / 10U) : 80U;
  const std::uint32_t features =
      (facts && facts->bf16_mma) ? llmp::execution::Feature::kBf16Mma : 0U;

  // 1. Registry selection checks for vector-gate KdaOwnersStep and KdaOwnersCommitStep.
  {
    constexpr std::uint64_t kD = 128;
    constexpr std::uint64_t kHeads = 8;
    constexpr std::uint64_t kKHeads = 4;
    constexpr std::uint64_t kOwners = 3;
    constexpr std::uint64_t kN = 4;
    constexpr std::uint64_t kCh = ((2 * kKHeads) + kHeads) * kD;
    std::vector<llmp::execution::OperandFormat> sops{
        {.operand = 0,
         .encoding = llmp::format::Encoding::kF32,
         .layout = llmp::format::Layout::kDense,
         .ne = {kCh, kOwners * kN, 1, 1}},
        {.operand = 1,
         .encoding = llmp::format::Encoding::kF32,
         .layout = llmp::format::Layout::kDense,
         .ne = {kD, kHeads, kOwners * kN, 1}},
        {.operand = 2,
         .encoding = llmp::format::Encoding::kF32,
         .layout = llmp::format::Layout::kDense,
         .ne = {1, kHeads, kOwners * kN, 1}},
        {.operand = 3,
         .encoding = llmp::format::Encoding::kI32,
         .layout = llmp::format::Layout::kDense,
         .ne = {1, 1, 1, 1}},
    };
    for (std::uint8_t o = 0; o < kOwners; ++o) {
      sops.push_back({.operand = static_cast<std::uint8_t>(4 + o),
                      .encoding = llmp::format::Encoding::kF32,
                      .layout = llmp::format::Layout::kDense,
                      .ne = {kD, kD, kHeads, 1}});
    }
    sops.push_back({.operand = llmp::execution::kOutputOperand,
                    .encoding = llmp::format::Encoding::kF32,
                    .layout = llmp::format::Layout::kDense,
                    .ne = {kD, kHeads, kOwners * kN, 1}});
    const ir::GdnOwnersStepParams sp{
        .owners = kOwners, .k_heads = kKHeads, .head = kD, .grouped = false, .read_only = false};
    llmp::execution::CapabilityQuery sq{};
    sq.op = ir::Fused(ir::FusedKind::kGdnOwnersStep);
    sq.arch = arch;
    sq.features = features;
    sq.operands = sops;
    sq.params = std::as_bytes(std::span(&sp, 1));
    const auto sbest = llmp::execution::BestCandidate(*reg, sq);
    ASSERT_TRUE(sbest.has_value());
    EXPECT_EQ(reg->at(*sbest).name, kg::kKdaOwnersStepName);

    std::vector<llmp::execution::OperandFormat> cops{
        {.operand = 0,
         .encoding = llmp::format::Encoding::kI32,
         .layout = llmp::format::Layout::kDense,
         .ne = {kOwners * kN, 1, 1, 1}},
    };
    for (std::uint8_t o = 0; o < kOwners; ++o) {
      cops.push_back({.operand = static_cast<std::uint8_t>(1 + (4 * o)),
                      .encoding = llmp::format::Encoding::kF32,
                      .layout = llmp::format::Layout::kDense,
                      .ne = {kD, kD, kHeads, 1}});
      cops.push_back({.operand = static_cast<std::uint8_t>(2 + (4 * o)),
                      .encoding = llmp::format::Encoding::kF32,
                      .layout = llmp::format::Layout::kDense,
                      .ne = {kCh, kN, 1, 1}});
      cops.push_back({.operand = static_cast<std::uint8_t>(3 + (4 * o)),
                      .encoding = llmp::format::Encoding::kF32,
                      .layout = llmp::format::Layout::kDense,
                      .ne = {kD * kHeads, kN, 1, 1}});
      cops.push_back({.operand = static_cast<std::uint8_t>(4 + (4 * o)),
                      .encoding = llmp::format::Encoding::kF32,
                      .layout = llmp::format::Layout::kDense,
                      .ne = {kHeads, kN, 1, 1}});
    }
    const ir::GdnOwnersCommitStepParams cp{.owners = kOwners,
                                           .k_heads = kKHeads,
                                           .head = kD,
                                           .max_rows = kN,
                                           .first_owner = 0,
                                           .grouped = false};
    llmp::execution::CapabilityQuery cq{};
    cq.op = ir::Fused(ir::FusedKind::kGdnOwnersCommitStep);
    cq.arch = arch;
    cq.features = features;
    cq.operands = cops;
    cq.params = std::as_bytes(std::span(&cp, 1));
    const auto cbest = llmp::execution::BestCandidate(*reg, cq);
    ASSERT_TRUE(cbest.has_value());
    EXPECT_EQ(reg->at(*cbest).name, kg::kKdaOwnersCommitStepName);
  }

  constexpr std::int64_t kD = 128;
  constexpr std::int64_t kHeads = 8;
  std::mt19937 rng(9300U);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::uniform_real_distribution<float> g_dist(-3.0f, -0.02f);
  std::uniform_real_distribution<float> b_dist(0.05f, 0.95f);

  // 2. KdaOwnersStep across owners = 1..4, n = 1..5, k_heads = {4, 8}, grouped & write = {false, true}.
  for (const std::size_t owners : {std::size_t{1}, std::size_t{2}, std::size_t{4}}) {
    for (const std::int64_t n : {std::int64_t{1}, std::int64_t{3}, std::int64_t{5}}) {
      for (const std::int64_t k_heads : {std::int64_t{4}, std::int64_t{8}}) {
        for (const bool grouped : {false, true}) {
          if (k_heads == kHeads && grouped) continue;
          for (const bool write : {true, false}) {
            arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
            ggml_context* ctx = arena_->context();
            const std::int64_t total = static_cast<std::int64_t>(owners) * n;
            const std::int64_t ch = ((2 * k_heads) + kHeads) * kD;
            std::vector<float> conv_h(static_cast<std::size_t>(ch * total));
            std::vector<float> g_h(static_cast<std::size_t>(kD * kHeads * total));
            std::vector<float> b_h(static_cast<std::size_t>(kHeads * total));
            for (float& x : conv_h) x = norm(rng);
            for (float& x : g_h) x = g_dist(rng);
            for (float& x : b_h) x = b_dist(rng);

            ggml_tensor* t_conv = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, total), conv_h);
            ggml_tensor* t_g = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kHeads, total), g_h);
            ggml_tensor* t_b = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, kHeads, total), b_h);

            std::vector<std::vector<float>> s_init(owners);
            std::vector<ggml_tensor*> st_ptrs(owners);
            for (std::size_t o = 0; o < owners; ++o) {
              s_init[o].resize(static_cast<std::size_t>(kD * kD * kHeads));
              for (float& x : s_init[o]) x = norm(rng) * 0.2f;
              st_ptrs[o] = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kD, kHeads), s_init[o]);
            }

            ggml_tensor* step =
                Place(kg::KdaOwnersStep(ctx, t_conv, t_g, t_b, st_ptrs, k_heads, grouped, write));
            ASSERT_TRUE(kg::RunKdaOwnersStep(*launch_, step).has_value());
            const std::vector<float> got_all = Download(step);

            const std::size_t owner_out = static_cast<std::size_t>(kD * kHeads * n);
            for (std::size_t o = 0; o < owners; ++o) {
              const std::size_t r0 = o * static_cast<std::size_t>(n);
              std::vector<float> q_o(static_cast<std::size_t>(kD * kHeads * n));
              std::vector<float> k_o(static_cast<std::size_t>(kD * kHeads * n));
              std::vector<float> v_o(static_cast<std::size_t>(kD * kHeads * n));
              for (std::int64_t r = 0; r < n; ++r) {
                const float* row_c = conv_h.data() +
                    ((r0 + static_cast<std::size_t>(r)) * static_cast<std::size_t>(ch));
                for (std::int64_t h = 0; h < kHeads; ++h) {
                  const std::int64_t hq = grouped ? (h / (kHeads / k_heads)) : (h % k_heads);
                  const std::size_t dst_off =
                      (static_cast<std::size_t>(r) * kHeads + static_cast<std::size_t>(h)) * kD;
                  std::copy_n(row_c + (hq * kD), kD, q_o.data() + dst_off);
                  std::copy_n(row_c + ((k_heads + hq) * kD), kD, k_o.data() + dst_off);
                  std::copy_n(row_c + (((2 * k_heads) + h) * kD), kD, v_o.data() + dst_off);
                }
              }
              std::vector<float> g_o(
                  g_h.begin() +
                      static_cast<std::ptrdiff_t>((r0 + static_cast<std::size_t>(0)) * kD * kHeads),
                  g_h.begin() +
                      static_cast<std::ptrdiff_t>((r0 + static_cast<std::size_t>(n)) * kD * kHeads));
              std::vector<float> b_o(
                  b_h.begin() + static_cast<std::ptrdiff_t>(r0 * kHeads),
                  b_h.begin() +
                      static_cast<std::ptrdiff_t>((r0 + static_cast<std::size_t>(n)) * kHeads));
              const auto ref =
                  ReferenceKda(kD, kHeads, kHeads, static_cast<std::size_t>(n), 1, 1, q_o, k_o,
                               v_o, g_o, b_o, s_init[o]);
              std::vector<float> got_o(
                  got_all.begin() + static_cast<std::ptrdiff_t>(o * owner_out),
                  got_all.begin() + static_cast<std::ptrdiff_t>((o + 1) * owner_out));
              EXPECT_LE(Nmse(got_o, ref.attn), 1e-10);
              const std::vector<float> got_s = Download(st_ptrs[o]);
              if (write) {
                EXPECT_LE(Nmse(got_s, ref.state), 1e-10);
              } else {
                EXPECT_EQ(got_s, s_init[o]);
              }
            }
          }
        }
      }
    }
  }

  // 2b. Unaligned-16 coverage for KdaOwnersStep: vec-only unaligned (kStateAligned16=true,
  //     kVecAligned16=false) and state+vec unaligned (kStateAligned16=false, kVecAligned16=false)
  //     across single-token (n=1) and multi-token (n=3), write={false, true}.
  for (const bool misalign_state : {false, true}) {
    for (const std::int64_t n : {std::int64_t{1}, std::int64_t{3}}) {
      for (const bool write : {true, false}) {
        constexpr std::size_t kOwners = 2;
        constexpr std::int64_t kKHeads = 4;
        arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
        ggml_context* ctx = arena_->context();
        const std::int64_t total = static_cast<std::int64_t>(kOwners) * n;
        const std::int64_t ch = ((2 * kKHeads) + kHeads) * kD;
        std::vector<float> conv_h(static_cast<std::size_t>(ch * total));
        std::vector<float> g_h(static_cast<std::size_t>(kD * kHeads * total));
        std::vector<float> b_h(static_cast<std::size_t>(kHeads * total));
        for (float& x : conv_h) x = norm(rng);
        for (float& x : g_h) x = g_dist(rng);
        for (float& x : b_h) x = b_dist(rng);

        auto shift_view = [&](ggml_tensor* tmpl, const std::vector<float>& vals) {
          std::vector<float> padded(vals.size() + 1, 0.0f);
          std::copy(vals.begin(), vals.end(), padded.begin() + 1);
          ggml_tensor* backing =
              Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, static_cast<std::int64_t>(padded.size())),
                   padded);
          return ggml_view_4d(ctx, backing, tmpl->ne[0], tmpl->ne[1], tmpl->ne[2], tmpl->ne[3],
                              tmpl->nb[1], tmpl->nb[2], tmpl->nb[3], sizeof(float));
        };

        ggml_tensor* t_conv = shift_view(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, total), conv_h);
        ggml_tensor* t_g =
            shift_view(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kHeads, total), g_h);
        ggml_tensor* t_b =
            shift_view(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, kHeads, total), b_h);

        std::vector<std::vector<float>> s_init(kOwners);
        std::vector<ggml_tensor*> st_ptrs(kOwners);
        for (std::size_t o = 0; o < kOwners; ++o) {
          s_init[o].resize(static_cast<std::size_t>(kD * kD * kHeads));
          for (float& x : s_init[o]) x = norm(rng) * 0.2f;
          ggml_tensor* st_tmpl = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kD, kHeads);
          st_ptrs[o] = misalign_state ? shift_view(st_tmpl, s_init[o]) : Leaf(st_tmpl, s_init[o]);
        }

        ggml_tensor* step = kg::KdaOwnersStep(ctx, t_conv, t_g, t_b, st_ptrs, kKHeads,
                                              /*grouped=*/true, write);
        const std::uint64_t step_addr = Allocate(ggml_nbytes(step) + sizeof(float)) + sizeof(float);
        TensorArena::Bind(step, step_addr);
        ASSERT_TRUE(kg::RunKdaOwnersStep(*launch_, step).has_value());
        const std::vector<float> got_all = Download(step);

        const std::size_t owner_out = static_cast<std::size_t>(kD * kHeads * n);
        for (std::size_t o = 0; o < kOwners; ++o) {
          const std::size_t r0 = o * static_cast<std::size_t>(n);
          std::vector<float> q_o(static_cast<std::size_t>(kD * kHeads * n));
          std::vector<float> k_o(static_cast<std::size_t>(kD * kHeads * n));
          std::vector<float> v_o(static_cast<std::size_t>(kD * kHeads * n));
          for (std::int64_t r = 0; r < n; ++r) {
            const float* row_c =
                conv_h.data() + ((r0 + static_cast<std::size_t>(r)) * static_cast<std::size_t>(ch));
            for (std::int64_t h = 0; h < kHeads; ++h) {
              const std::int64_t hq = h / (kHeads / kKHeads);
              const std::size_t dst_off =
                  (static_cast<std::size_t>(r) * kHeads + static_cast<std::size_t>(h)) * kD;
              std::copy_n(row_c + (hq * kD), kD, q_o.data() + dst_off);
              std::copy_n(row_c + ((kKHeads + hq) * kD), kD, k_o.data() + dst_off);
              std::copy_n(row_c + (((2 * kKHeads) + h) * kD), kD, v_o.data() + dst_off);
            }
          }
          std::vector<float> g_o(
              g_h.begin() + static_cast<std::ptrdiff_t>(r0 * kD * kHeads),
              g_h.begin() +
                  static_cast<std::ptrdiff_t>((r0 + static_cast<std::size_t>(n)) * kD * kHeads));
          std::vector<float> b_o(b_h.begin() + static_cast<std::ptrdiff_t>(r0 * kHeads),
                                 b_h.begin() + static_cast<std::ptrdiff_t>(
                                                   (r0 + static_cast<std::size_t>(n)) * kHeads));
          const auto ref = ReferenceKda(kD, kHeads, kHeads, static_cast<std::size_t>(n), 1, 1, q_o,
                                        k_o, v_o, g_o, b_o, s_init[o]);
          std::vector<float> got_o(
              got_all.begin() + static_cast<std::ptrdiff_t>(o * owner_out),
              got_all.begin() + static_cast<std::ptrdiff_t>((o + 1) * owner_out));
          EXPECT_LE(Nmse(got_o, ref.attn), 1e-10);
          const std::vector<float> got_s = Download(st_ptrs[o]);
          if (write) {
            EXPECT_LE(Nmse(got_s, ref.state), 1e-10);
          } else {
            EXPECT_EQ(got_s, s_init[o]);
          }
        }
      }
    }
  }

  // 3. Multi-owner runtime-keep verify -> commit: GdnOwnersCommitHist + KdaOwnersCommitStep
  // across owners = 1..4, max_rows = 4..5, keep = 1..5, first_owner = 0/1, aligned & unaligned16.
  struct CommitCase {
    std::size_t owners;
    std::int64_t k_heads;
    bool grouped;
    std::int64_t max_rows;
    std::int64_t first_owner;
    std::vector<std::int32_t> keeps;
    bool misalign16;
  };
  const std::vector<CommitCase> commit_cases{
      {.owners = 1,
       .k_heads = 8,
       .grouped = false,
       .max_rows = 4,
       .first_owner = 0,
       .keeps = {2},
       .misalign16 = false},
      {.owners = 4,
       .k_heads = 8,
       .grouped = false,
       .max_rows = 5,
       .first_owner = 0,
       .keeps = {1, 5, 2, 4},
       .misalign16 = false},
      {.owners = 3,
       .k_heads = 4,
       .grouped = true,
       .max_rows = 5,
       .first_owner = 1,
       .keeps = {3, 1, 5},
       .misalign16 = true},
  };
  for (const CommitCase& cc : commit_cases) {
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(256)));
    ggml_context* ctx = arena_->context();
    const std::int64_t ch = ((2 * cc.k_heads) + kHeads) * kD;
    const std::int64_t total_slots = cc.first_owner + static_cast<std::int64_t>(cc.owners);
    std::vector<std::int32_t> pos_h(static_cast<std::size_t>(total_slots * cc.max_rows), 99);
    for (std::size_t o = 0; o < cc.owners; ++o) {
      for (std::int64_t r = 0; r < cc.max_rows; ++r) {
        pos_h[static_cast<std::size_t>(
            ((cc.first_owner + static_cast<std::int64_t>(o)) * cc.max_rows) + r)] =
            cc.keeps[o] + static_cast<std::int32_t>(r);
      }
    }
    ggml_tensor* t_pos = LeafI32(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, total_slots * cc.max_rows),
                                 pos_h);

    auto make_aligned_or_shifted = [&](ggml_tensor* base, const std::vector<float>& vals) {
      if (!cc.misalign16) {
        return Leaf(base, vals);
      }
      // Allocate base + 1 float and view at +4B offset so data pointer % 16 == 4 (kAligned16=false).
      std::vector<float> padded(vals.size() + 1, 0.0f);
      std::copy(vals.begin(), vals.end(), padded.begin() + 1);
      ggml_tensor* backing =
          Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, static_cast<std::int64_t>(padded.size())),
               padded);
      return ggml_view_4d(ctx, backing, base->ne[0], base->ne[1], base->ne[2], base->ne[3],
                          base->nb[1], base->nb[2], base->nb[3], sizeof(float));
    };

    std::vector<ggml_tensor*> hist_pairs(2 * cc.owners);
    std::vector<ggml_tensor*> step_quads(4 * cc.owners);
    std::vector<ggml_tensor*> got_hist(cc.owners);
    std::vector<ggml_tensor*> got_st(cc.owners);
    std::vector<ggml_tensor*> ref_hist(cc.owners);
    std::vector<ggml_tensor*> ref_st(cc.owners);
    std::vector<KdaRefOut> fp64_refs(cc.owners);

    for (std::size_t o = 0; o < cc.owners; ++o) {
      std::vector<float> h_init(static_cast<std::size_t>(3 * ch));
      std::vector<float> s_init(static_cast<std::size_t>(kD * kD * kHeads));
      std::vector<float> qkv_o(static_cast<std::size_t>(ch * cc.max_rows));
      std::vector<float> conv_o(static_cast<std::size_t>(ch * cc.max_rows));
      std::vector<float> g_o(static_cast<std::size_t>(kD * kHeads * cc.max_rows));
      std::vector<float> b_o(static_cast<std::size_t>(kHeads * cc.max_rows));
      for (float& x : h_init) x = norm(rng);
      for (float& x : s_init) x = norm(rng) * 0.2f;
      for (float& x : qkv_o) x = norm(rng);
      for (float& x : conv_o) x = norm(rng);
      for (float& x : g_o) x = g_dist(rng);
      for (float& x : b_o) x = b_dist(rng);

      got_hist[o] = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3 * ch), h_init);
      got_st[o] = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kD, kHeads), s_init);
      hist_pairs[2 * o] = got_hist[o];
      hist_pairs[(2 * o) + 1] = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, cc.max_rows), qkv_o);
      step_quads[4 * o] = got_st[o];
      step_quads[(4 * o) + 1] = make_aligned_or_shifted(
          ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, cc.max_rows), conv_o);
      step_quads[(4 * o) + 2] = make_aligned_or_shifted(
          ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kD * kHeads, cc.max_rows), g_o);
      step_quads[(4 * o) + 3] =
          Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHeads, cc.max_rows), b_o);

      const std::int64_t k = cc.keeps[o];
      std::vector<float> qkv_k(qkv_o.begin(), qkv_o.begin() + static_cast<std::ptrdiff_t>(k * ch));
      std::vector<float> conv_k(conv_o.begin(), conv_o.begin() + static_cast<std::ptrdiff_t>(k * ch));
      std::vector<float> g_k(g_o.begin(),
                             g_o.begin() + static_cast<std::ptrdiff_t>(k * kD * kHeads));
      std::vector<float> b_k(b_o.begin(), b_o.begin() + static_cast<std::ptrdiff_t>(k * kHeads));

      ggml_tensor* h_in = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3 * ch), h_init);
      ggml_tensor* qkv_kt = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, k), qkv_k);
      ref_hist[o] = Place(kg::GdnHistory(ctx, qkv_kt, 3, k < 3 ? h_in : nullptr));
      ASSERT_TRUE(kg::RunGdnHistory(*launch_, ref_hist[o]).has_value());

      ref_st[o] = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kD, kHeads), s_init);
      ggml_tensor* conv_kt = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, k), conv_k);
      ggml_tensor* g_kt = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kHeads, k), g_k);
      ggml_tensor* b_kt = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, kHeads, k), b_k);
      ggml_tensor* ref_step = Place(
          kg::KdaOwnersStep(ctx, conv_kt, g_kt, b_kt, std::span(&ref_st[o], 1), cc.k_heads,
                            cc.grouped, true));
      ASSERT_TRUE(kg::RunKdaOwnersStep(*launch_, ref_step).has_value());

      std::vector<float> q_ref(static_cast<std::size_t>(kD * kHeads * k));
      std::vector<float> k_ref(static_cast<std::size_t>(kD * kHeads * k));
      std::vector<float> v_ref(static_cast<std::size_t>(kD * kHeads * k));
      for (std::int64_t r = 0; r < k; ++r) {
        const float* row_c = conv_k.data() + (r * ch);
        for (std::int64_t h = 0; h < kHeads; ++h) {
          const std::int64_t hq = cc.grouped ? (h / (kHeads / cc.k_heads)) : (h % cc.k_heads);
          const std::size_t dst_off =
              (static_cast<std::size_t>(r) * kHeads + static_cast<std::size_t>(h)) * kD;
          std::copy_n(row_c + (hq * kD), kD, q_ref.data() + dst_off);
          std::copy_n(row_c + ((cc.k_heads + hq) * kD), kD, k_ref.data() + dst_off);
          std::copy_n(row_c + (((2 * cc.k_heads) + h) * kD), kD, v_ref.data() + dst_off);
        }
      }
      fp64_refs[o] = ReferenceKda(kD, kHeads, kHeads, static_cast<std::size_t>(k), 1, 1, q_ref,
                                  k_ref, v_ref, g_k, b_k, s_init);
    }

    ggml_tensor* chist = Place(
        kg::GdnOwnersCommitHist(ctx, t_pos, hist_pairs, cc.max_rows, cc.first_owner, 3));
    ggml_tensor* cstep = Place(kg::KdaOwnersCommitStep(
        ctx, t_pos, step_quads, cc.k_heads, cc.max_rows, cc.first_owner, cc.grouped));
    ASSERT_TRUE(kg::RunGdnOwnersCommitHist(*launch_, chist).has_value());
    ASSERT_TRUE(kg::RunKdaOwnersCommitStep(*launch_, cstep).has_value());

    for (std::size_t o = 0; o < cc.owners; ++o) {
      EXPECT_EQ(Download(got_hist[o]), Download(ref_hist[o]));
      const std::vector<float> got_so = Download(got_st[o]);
      EXPECT_EQ(got_so, Download(ref_st[o]));
      EXPECT_LE(Nmse(got_so, fp64_refs[o].state), 1e-10);
    }

    // 4. Reject sub-4B (2-byte shifted) views on positions / commit buffers and check keep=0 clamp.
    if (cc.owners == 1 && !cc.misalign16) {
      ggml_tensor* pos_pad = LeafI32(
          ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (total_slots * cc.max_rows) + 1),
          std::vector<std::int32_t>(static_cast<std::size_t>(total_slots * cc.max_rows) + 1, 0));
      ggml_tensor* pos_mis = ggml_view_1d(ctx, pos_pad, total_slots * cc.max_rows, 2);
      ggml_tensor* chist_mis =
          Place(kg::GdnOwnersCommitHist(ctx, pos_mis, hist_pairs, cc.max_rows, cc.first_owner, 3));
      ggml_tensor* cstep_mis = Place(kg::KdaOwnersCommitStep(
          ctx, pos_mis, step_quads, cc.k_heads, cc.max_rows, cc.first_owner, cc.grouped));
      EXPECT_FALSE(kg::CheckGdnOwnersCommitHist(chist_mis).has_value());
      EXPECT_FALSE(kg::CheckKdaOwnersCommitStep(cstep_mis).has_value());

      std::vector<ggml_tensor*> bad_quads = step_quads;
      ggml_tensor* conv_pad =
          Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (ch * cc.max_rows) + 1),
               std::vector<float>(static_cast<std::size_t>((ch * cc.max_rows) + 1), 0.0f));
      bad_quads[1] =
          ggml_view_2d(ctx, conv_pad, ch, cc.max_rows, static_cast<std::size_t>(ch) * 4U, 2);
      ggml_tensor* cstep_conv_mis = Place(kg::KdaOwnersCommitStep(
          ctx, t_pos, bad_quads, cc.k_heads, cc.max_rows, cc.first_owner, cc.grouped));
      EXPECT_FALSE(kg::CheckKdaOwnersCommitStep(cstep_conv_mis).has_value());

      // keep = 0 clamps identically to keep = 1 across GdnOwnersCommitHist & KdaOwnersCommitStep.
      ggml_tensor* pos_zero = LeafI32(
          ggml_new_tensor_1d(ctx, GGML_TYPE_I32, total_slots * cc.max_rows),
          std::vector<std::int32_t>(static_cast<std::size_t>(total_slots * cc.max_rows), 0));
      ggml_tensor* pos_one = LeafI32(
          ggml_new_tensor_1d(ctx, GGML_TYPE_I32, total_slots * cc.max_rows),
          std::vector<std::int32_t>(static_cast<std::size_t>(total_slots * cc.max_rows), 1));
      const auto h0_vals = Download(got_hist[0]);
      const auto s0_vals = Download(got_st[0]);
      auto run_keep_check = [&](ggml_tensor* p) {
        ggml_tensor* h_cur = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3 * ch), h0_vals);
        ggml_tensor* s_cur = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kD, kHeads), s0_vals);
        std::array<ggml_tensor*, 2> hp{h_cur, hist_pairs[1]};
        std::array<ggml_tensor*, 4> sq{s_cur, step_quads[1], step_quads[2], step_quads[3]};
        ggml_tensor* hc =
            Place(kg::GdnOwnersCommitHist(ctx, p, hp, cc.max_rows, cc.first_owner, 3));
        ggml_tensor* sc = Place(kg::KdaOwnersCommitStep(ctx, p, sq, cc.k_heads, cc.max_rows,
                                                        cc.first_owner, cc.grouped));
        EXPECT_TRUE(kg::RunGdnOwnersCommitHist(*launch_, hc).has_value());
        EXPECT_TRUE(kg::RunKdaOwnersCommitStep(*launch_, sc).has_value());
        return std::pair{Download(h_cur), Download(s_cur)};
      };
      const auto [h_zero, s_zero] = run_keep_check(pos_zero);
      const auto [h_one, s_one] = run_keep_check(pos_one);
      EXPECT_EQ(h_zero, h_one);
      EXPECT_EQ(s_zero, s_one);
    }
  }
}

TEST_F(KdaGpuTest, OwnersStepAndCommitMicrobenchH64D128) {
  constexpr std::int64_t kD = 128;
  constexpr std::int64_t kHeads = 64;
  constexpr std::int64_t kKHeads = 64;
  constexpr bool kGrouped = false;
  constexpr std::size_t kRing = 16;

  cudaEvent_t ev0{}, ev1{};
  ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);

  std::mt19937 rng(777);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> norm(0.0f, 0.2f);
  auto rand_vec = [&](std::size_t n) {
    std::vector<float> out(n);
    for (float& x : out) x = norm(rng);
    return out;
  };

  const std::int64_t ch = ((2 * kKHeads) + kHeads) * kD;
  const std::vector<float> state_one = rand_vec(static_cast<std::size_t>(kD * kD * kHeads));
  const std::size_t base_ptrs = device_.size();
  auto release_iter_ptrs = [&]() {
    Finish();
    arena_.reset();
    for (std::size_t i = base_ptrs; i < device_.size(); ++i) {
      ASSERT_EQ(cudaFree(device_[i]), cudaSuccess);
    }
    device_.resize(base_ptrs);
  };

  auto measure = [&](const std::vector<ggml_tensor*>& nodes,
                     auto&& launch_one) -> std::pair<float, float> {
    for (std::size_t r = 0; r < nodes.size(); ++r) {
      auto res = launch_one(nodes[r]);
      EXPECT_TRUE(res.has_value()) << (res ? "" : res.error().detail);
    }
    Finish();
    cudaStream_t cu_stream = static_cast<cudaStream_t>(launch_->native_stream().handle);
    std::vector<float> ms(5);
    for (std::size_t it = 0; it < ms.size(); ++it) {
      EXPECT_EQ(cudaEventRecord(ev0, cu_stream), cudaSuccess);
      for (std::size_t r = 0; r < nodes.size(); ++r) {
        auto res = launch_one(nodes[r]);
        EXPECT_TRUE(res.has_value()) << (res ? "" : res.error().detail);
      }
      EXPECT_EQ(cudaEventRecord(ev1, cu_stream), cudaSuccess);
      EXPECT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
      EXPECT_EQ(cudaEventElapsedTime(&ms[it], ev0, ev1), cudaSuccess);
      ms[it] /= static_cast<float>(nodes.size());
    }
    std::sort(ms.begin(), ms.end());
    const float cold_us = ms[ms.size() / 2] * 1000.0f;

    for (int it = 0; it < 3; ++it) {
      EXPECT_TRUE(launch_one(nodes[0]).has_value());
    }
    Finish();
    std::vector<float> warm_ms(5);
    for (std::size_t it = 0; it < warm_ms.size(); ++it) {
      EXPECT_EQ(cudaEventRecord(ev0, cu_stream), cudaSuccess);
      for (int b = 0; b < 8; ++b) {
        EXPECT_TRUE(launch_one(nodes[0]).has_value());
      }
      EXPECT_EQ(cudaEventRecord(ev1, cu_stream), cudaSuccess);
      EXPECT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
      EXPECT_EQ(cudaEventElapsedTime(&warm_ms[it], ev0, ev1), cudaSuccess);
      warm_ms[it] /= 8.0f;
    }
    std::sort(warm_ms.begin(), warm_ms.end());
    return {cold_us, warm_ms[warm_ms.size() / 2] * 1000.0f};
  };

  std::printf(
      "\n=== KDA Owners Cold-HBM Microbench (H=64, D=128, 16x(C*4MB) rotated states) ===\n");
  for (const std::size_t owners : {std::size_t{1}, std::size_t{2}, std::size_t{4}}) {
    for (const std::int64_t n : {std::int64_t{1}, std::int64_t{4}}) {
      arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(1024)));
      ggml_context* ctx = arena_->context();
      const std::int64_t total = static_cast<std::int64_t>(owners) * n;
      ggml_tensor* t_conv = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, total),
                                 rand_vec(static_cast<std::size_t>(ch * total)));
      ggml_tensor* t_g = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kHeads, total),
                              rand_vec(static_cast<std::size_t>(kD * kHeads * total)));
      ggml_tensor* t_b = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, kHeads, total),
                              rand_vec(static_cast<std::size_t>(kHeads * total)));

      std::vector<ggml_tensor*> ring_nodes(kRing);
      for (std::size_t r = 0; r < kRing; ++r) {
        std::vector<ggml_tensor*> sts(owners);
        for (std::size_t o = 0; o < owners; ++o) {
          sts[o] = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kD, kHeads), state_one);
        }
        ring_nodes[r] =
            Place(kg::KdaOwnersStep(ctx, t_conv, t_g, t_b, sts, kKHeads, kGrouped, true));
      }

      const auto [cold_us, warm_us] =
          measure(ring_nodes, [&](ggml_tensor* nd) { return kg::RunKdaOwnersStep(*launch_, nd); });
      const double state_gb = 2.0 * static_cast<double>(owners) *
                              static_cast<double>(kHeads * kD * kD) * sizeof(float) / 1e9;
      std::printf("KdaOwnersStep       C=%zu n=%2lld: cold=%6.1f us (%5.1f GB/s) | warm=%6.1f us\n",
                  owners, static_cast<long long>(n), cold_us, state_gb / (cold_us * 1e-6), warm_us);
      release_iter_ptrs();
    }

    constexpr std::int64_t kMaxRows = 8;
    for (const std::int32_t keep : {1, 4, 8}) {
      arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(1024)));
      ggml_context* ctx = arena_->context();
      ggml_tensor* t_pos = LeafI32(
          ggml_new_tensor_1d(ctx, GGML_TYPE_I32, static_cast<std::int64_t>(owners) * kMaxRows),
          std::vector<std::int32_t>(owners * static_cast<std::size_t>(kMaxRows), keep));
      std::vector<ggml_tensor*> cv(owners), gt(owners), bt(owners);
      for (std::size_t o = 0; o < owners; ++o) {
        cv[o] = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, kMaxRows),
                     rand_vec(static_cast<std::size_t>(ch * kMaxRows)));
        gt[o] = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kD * kHeads, kMaxRows),
                     rand_vec(static_cast<std::size_t>(kD * kHeads * kMaxRows)));
        bt[o] = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHeads, kMaxRows),
                     rand_vec(static_cast<std::size_t>(kHeads * kMaxRows)));
      }
      std::vector<ggml_tensor*> ring_nodes(kRing);
      for (std::size_t r = 0; r < kRing; ++r) {
        std::vector<ggml_tensor*> quads(owners * 4);
        for (std::size_t o = 0; o < owners; ++o) {
          quads[(o * 4) + 0] =
              Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kD, kHeads), state_one);
          quads[(o * 4) + 1] = cv[o];
          quads[(o * 4) + 2] = gt[o];
          quads[(o * 4) + 3] = bt[o];
        }
        ring_nodes[r] =
            Place(kg::KdaOwnersCommitStep(ctx, t_pos, quads, kKHeads, kMaxRows, 0, kGrouped));
      }

      const auto [cold_us, warm_us] = measure(
          ring_nodes, [&](ggml_tensor* nd) { return kg::RunKdaOwnersCommitStep(*launch_, nd); });
      const double state_gb = 2.0 * static_cast<double>(owners) *
                              static_cast<double>(kHeads * kD * kD) * sizeof(float) / 1e9;
      std::printf("KdaOwnersCommitStep C=%zu keep=%d: cold=%6.1f us (%5.1f GB/s) | warm=%6.1f us\n",
                  owners, keep, cold_us, state_gb / (cold_us * 1e-6), warm_us);
      release_iter_ptrs();
    }
  }

  ASSERT_EQ(cudaEventDestroy(ev0), cudaSuccess);
  ASSERT_EQ(cudaEventDestroy(ev1), cudaSuccess);
}

TEST_F(KdaGpuTest, DecayGateMatchesFp64ReferenceAcrossVec4AndScalar) {
  struct Case {
    std::int64_t d;
    std::int64_t h;
    std::int64_t t;
    bool dt_b_full;
    bool a_full;
    float a_scale;
    float out_scale;
  };
  std::uint32_t seed = 9200U;
  for (const Case& tc :
       {Case{128, 64, 64, false, false, -1.0f, -5.0f}, Case{128, 64, 1, false, false, -1.0f, -5.0f},
        Case{6, 4, 3, false, false, -1.0f, -5.0f}, Case{12, 8, 5, true, true, 0.5f, 1.0f}}) {
    SCOPED_TRACE(std::to_string(tc.d) + "x" + std::to_string(tc.h) + "x" + std::to_string(tc.t));
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(32)));
    ggml_context* ctx = arena_->context();
    std::mt19937 rng(seed++);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    const auto x_n = static_cast<std::size_t>(tc.d * tc.h * tc.t);
    const auto dt_n = static_cast<std::size_t>(tc.d * tc.h * (tc.dt_b_full ? tc.t : 1));
    const auto a_n =
        static_cast<std::size_t>((tc.a_full ? tc.d : 1) * tc.h * (tc.a_full ? tc.t : 1));
    std::vector<float> xv(x_n);
    std::vector<float> dtv(dt_n);
    std::vector<float> av(a_n);
    for (float& v : xv) v = dist(rng);
    for (float& v : dtv) v = 0.25f * dist(rng);
    for (float& v : av) v = 0.2f + std::abs(dist(rng));

    ggml_tensor* x_t = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.d, tc.h, tc.t), xv);
    ggml_tensor* dt_t =
        Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.d, tc.h, tc.dt_b_full ? tc.t : 1), dtv);
    ggml_tensor* a_t = Leaf(
        ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.a_full ? tc.d : 1, tc.h, tc.a_full ? tc.t : 1),
        av);
    ggml_tensor* out_t = Place(kg::KdaDecayGate(ctx, x_t, dt_t, a_t, tc.out_scale, tc.a_scale));
    ASSERT_NE(out_t, nullptr);
    ASSERT_TRUE(kg::CheckKdaDecayGate(out_t).has_value());
    ASSERT_TRUE(kg::RunKdaDecayGate(*launch_, out_t).has_value());

    const std::vector<float> got = Download(out_t);
    std::vector<double> want(x_n);
    for (std::int64_t t = 0; t < tc.t; ++t) {
      for (std::int64_t h = 0; h < tc.h; ++h) {
        for (std::int64_t d = 0; d < tc.d; ++d) {
          const auto x_i = static_cast<std::size_t>((((t * tc.h) + h) * tc.d) + d);
          const auto dt_i =
              static_cast<std::size_t>(((((tc.dt_b_full ? t : 0) * tc.h) + h) * tc.d) + d);
          const std::size_t a_i = tc.a_full ? x_i : static_cast<std::size_t>(h);
          const double z = (static_cast<double>(xv[x_i]) + static_cast<double>(dtv[dt_i])) *
                           (static_cast<double>(av[a_i]) * static_cast<double>(tc.a_scale));
          want[x_i] = static_cast<double>(tc.out_scale) / (1.0 + std::exp(-z));
        }
      }
    }
    EXPECT_LE(Nmse(got, want), 1e-12);
    EXPECT_LE(MaxAbs(got, want), 1e-6);
  }
}

TEST_F(KdaGpuTest, GdnNormGateF16OutMatchesF32ConvertedBits) {
  constexpr std::int64_t kD = 128;
  constexpr std::int64_t kH = 16;
  constexpr std::int64_t kT = 4;
  std::mt19937 rng(9300U);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> ov(kD * kH * kT);
  std::vector<float> wv(kD);
  std::vector<float> zv(kD * kH * kT);
  for (float& v : ov) v = dist(rng);
  for (float& v : wv) v = 0.5f + (0.25f * dist(rng));
  for (float& v : zv) v = dist(rng);

  for (const ggml_type z_type : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
    for (const std::int32_t gate : {0, 1}) {
      arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(32)));
      ggml_context* ctx = arena_->context();
      ggml_tensor* to = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kH, kT), ov);
      ggml_tensor* tw = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kD), wv);
      ggml_tensor* raw_z = ggml_new_tensor_2d(ctx, z_type, kD * kH, kT);
      ggml_tensor* tz = z_type == GGML_TYPE_BF16 ? LeafBf16(raw_z, zv) : Leaf(raw_z, zv);
      ggml_tensor* ref = Place(kg::GdnNormGate(ctx, to, tw, tz, 1e-5f, GGML_TYPE_F32, gate));
      ggml_tensor* got = Place(kg::GdnNormGate(ctx, to, tw, tz, 1e-5f, GGML_TYPE_F16, gate));
      ASSERT_NE(ref, nullptr);
      ASSERT_NE(got, nullptr);
      ASSERT_TRUE(kg::CheckGdnNormGate(got).has_value());
      ASSERT_TRUE(kg::RunGdnNormGate(*launch_, ref).has_value());
      ASSERT_TRUE(kg::RunGdnNormGate(*launch_, got).has_value());

      const std::vector<float> ref_f32 = Download(ref);
      Finish();
      std::vector<std::uint16_t> got_bits(ref_f32.size());
      ASSERT_EQ(cudaMemcpy(got_bits.data(), got->data, ggml_nbytes(got), cudaMemcpyDeviceToHost),
                cudaSuccess);
      for (std::size_t i = 0; i < ref_f32.size(); ++i) {
        ASSERT_EQ(got_bits[i], FloatToF16(ref_f32[i])) << "mismatch at element " << i;
      }
    }
  }
}

TEST_F(KdaGpuTest, GdnConvPrefill8KBenchmark) {
  constexpr std::int64_t kC = 24576;
  constexpr std::int64_t kQk = 16384;
  constexpr std::int64_t kT = 8192;

  std::mt19937 rng(9400U);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<float> xv(static_cast<std::size_t>(kC * kT));
  std::vector<float> hv(static_cast<std::size_t>(3 * kC));
  std::vector<float> wv(static_cast<std::size_t>(4 * kC));
  for (float& v : xv) v = dist(rng);
  for (float& v : hv) v = dist(rng);
  for (float& v : wv) v = dist(rng) * 0.25f;

  cudaEvent_t ev0{};
  cudaEvent_t ev1{};
  ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);
  cudaStream_t cu_stream = static_cast<cudaStream_t>(launch_->native_stream().handle);

  for (const ggml_type x_type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
    ggml_context* ctx = arena_->context();
    ggml_tensor* raw_x = ggml_new_tensor_2d(ctx, x_type, kC, kT);
    ggml_tensor* tx = x_type == GGML_TYPE_F16 ? LeafF16(raw_x, xv) : Leaf(raw_x, xv);
    ggml_tensor* th = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3 * kC), hv);
    ggml_tensor* tw = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, kC), wv);
    ggml_tensor* node = Place(kg::GdnConv(ctx, tx, th, tw, kQk, 128, 1e-6f, 1.0f));
    ASSERT_NE(node, nullptr);

    for (int i = 0; i < 3; ++i) {
      ASSERT_TRUE(kg::RunGdnConv(*launch_, node).has_value());
    }
    Finish();
    constexpr int kReps = 10;
    ASSERT_EQ(cudaEventRecord(ev0, cu_stream), cudaSuccess);
    for (int i = 0; i < kReps; ++i) {
      ASSERT_TRUE(kg::RunGdnConv(*launch_, node).has_value());
    }
    ASSERT_EQ(cudaEventRecord(ev1, cu_stream), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
    float ms = 0.0f;
    ASSERT_EQ(cudaEventElapsedTime(&ms, ev0, ev1), cudaSuccess);
    const double avg_ms = static_cast<double>(ms) / static_cast<double>(kReps);
    const double bytes =
        (static_cast<double>(ggml_nbytes(tx)) + static_cast<double>(ggml_nbytes(node))) / 1e9;
    std::println("Bench GdnConvPrefill8K C={} T={} x={:3} : {:.3f} ms (36x={:.1f} ms, {:.1f} GB/s)",
                 kC, kT, x_type == GGML_TYPE_F16 ? "F16" : "F32", avg_ms, avg_ms * 36.0,
                 bytes / (avg_ms * 1e-3));
    arena_.reset();
    for (void* p : device_) {
      ASSERT_EQ(cudaFree(p), cudaSuccess);
    }
    device_.clear();
  }

  ASSERT_EQ(cudaEventDestroy(ev0), cudaSuccess);
  ASSERT_EQ(cudaEventDestroy(ev1), cudaSuccess);
}

TEST_F(KdaGpuTest, DecayChunkAndNormGateParityAndBench8K) {
  const auto facts = llmp::providers::QueryDeviceFacts(0);
  if (!facts || !facts->bf16_mma) {
    GTEST_SKIP() << "Requires BF16 MMA";
  }

  std::mt19937 rng(9500U);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::uniform_real_distribution<float> b_dist(0.05f, 0.95f);
  auto rand_vec = [&](std::size_t n, float scale = 1.0f) {
    std::vector<float> out(n);
    for (float& x : out) x = dist(rng) * scale;
    return out;
  };

  // 1) Exact parity across D=64/128 and broadcast modes (both DecayChunk and DecayChunkNormGate).
  for (const std::int64_t d : {std::int64_t{64}, std::int64_t{128}}) {
    for (const bool dt_d1 : {true, false}) {
      for (const bool a_d1 : {true, false}) {
        constexpr std::int64_t kH = 4;
        constexpr std::int64_t kT = 64;
        arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(64)));
        ggml_context* ctx = arena_->context();

        const auto qv = rand_vec(static_cast<std::size_t>(d * kH * kT), 0.3f);
        const auto kv = rand_vec(static_cast<std::size_t>(d * kH * kT), 0.3f);
        const auto vv = rand_vec(static_cast<std::size_t>(d * kH * kT), 0.5f);
        const auto av = rand_vec(static_cast<std::size_t>(d * kH * kT), 1.0f);
        std::vector<float> bv(static_cast<std::size_t>(kH * kT));
        for (float& x : bv) x = b_dist(rng);
        const auto s0 = rand_vec(static_cast<std::size_t>(d * d * kH), 0.2f);
        const auto dtb_v = rand_vec(static_cast<std::size_t>((dt_d1 ? 1 : d) * kH), 0.5f);
        const auto ain_v = rand_vec(static_cast<std::size_t>((a_d1 ? 1 : d) * kH), 0.5f);

        ggml_tensor* tq = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, kH, kT, 1), qv);
        ggml_tensor* tk = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, kH, kT, 1), kv);
        ggml_tensor* tv = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, kH, kT, 1), vv);
        ggml_tensor* ta = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, kH, kT), av);
        ggml_tensor* tdt =
            Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dt_d1 ? 1 : d, kH, 1), dtb_v);
        ggml_tensor* tain =
            Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, a_d1 ? 1 : d, kH, 1), ain_v);
        ggml_tensor* tb = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, kH, kT, 1), bv);
        ggml_tensor* ts_ref = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, d, kH, 1), s0);
        ggml_tensor* ts_fus = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, d, kH, 1), s0);

        ggml_tensor* decay_ref = Place(kg::KdaDecayGate(ctx, ta, tdt, tain, -1.5f, 0.7f));
        ggml_tensor* decay_fus = Place(kg::KdaDecayGate(ctx, ta, tdt, tain, -1.5f, 0.7f));
        ggml_tensor* chunk_ref =
            Place(kg::KdaFusedStep(ctx, tq, tk, tv, decay_ref, tb, ts_ref, true, false));
        ggml_tensor* chunk_fus =
            Place(kg::KdaFusedStep(ctx, tq, tk, tv, decay_fus, tb, ts_fus, true, false));

        ASSERT_TRUE(kg::RunKdaDecayGate(*launch_, decay_ref).has_value());
        ASSERT_TRUE(kg::RunKdaFusedChunk(*launch_, chunk_ref).has_value());
        ASSERT_TRUE(kg::RunKdaDecayChunk(*launch_, decay_fus, chunk_fus).has_value());

        const auto out_ref = Download(chunk_ref);
        const auto out_fus = Download(chunk_fus);
        const auto st_ref = Download(ts_ref);
        const auto st_fus = Download(ts_fus);
        for (std::size_t i = 0; i < out_ref.size(); ++i) {
          ASSERT_NEAR(out_fus[i], out_ref[i], 1e-6f) << "d=" << d << " i=" << i;
        }
        for (std::size_t i = 0; i < st_ref.size(); ++i) {
          ASSERT_NEAR(st_fus[i], st_ref[i], 1e-6f) << "state d=" << d << " i=" << i;
        }

        if (d == 128) {
          const auto nw = rand_vec(static_cast<std::size_t>(d), 1.0f);
          const auto zv = rand_vec(static_cast<std::size_t>(d * kH * kT), 1.0f);
          ggml_tensor* tnw = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d), nw);
          ggml_tensor* tz = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d * kH, kT), zv);
          ggml_tensor* ts_ng_ref = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, d, kH, 1), s0);
          ggml_tensor* ts_ng_fus = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, d, kH, 1), s0);
          ggml_tensor* c_ng_ref =
              Place(kg::KdaFusedStep(ctx, tq, tk, tv, decay_ref, tb, ts_ng_ref, true, false));
          ggml_tensor* c_ng_fus =
              Place(kg::KdaFusedStep(ctx, tq, tk, tv, decay_fus, tb, ts_ng_fus, true, false));
          ggml_tensor* ng_ref =
              Place(kg::GdnNormGate(ctx, c_ng_ref, tnw, tz, 1e-5f, GGML_TYPE_F32, 1));
          ggml_tensor* ng_fus =
              Place(kg::GdnNormGate(ctx, c_ng_fus, tnw, tz, 1e-5f, GGML_TYPE_F32, 1));
          ASSERT_TRUE(kg::RunKdaChunkNormGate(*launch_, c_ng_ref, ng_ref).has_value());
          ASSERT_TRUE(
              kg::RunKdaDecayChunkNormGate(*launch_, decay_fus, c_ng_fus, ng_fus).has_value());
          const auto n_ref = Download(ng_ref);
          const auto n_fus = Download(ng_fus);
          for (std::size_t i = 0; i < n_ref.size(); ++i) {
            ASSERT_NEAR(n_fus[i], n_ref[i], 1e-6f) << "norm_gate i=" << i;
          }
        }
        arena_.reset();
        for (void* p : device_) ASSERT_EQ(cudaFree(p), cudaSuccess);
        device_.clear();
      }
    }
  }

  // 2) 8K prefill benchmark: unfused (KdaDecayGate + KdaChunkNormGate) vs fused
  //    (KdaDecayChunkNormGate) at H=64, D=128, T=8192.
  {
    constexpr std::int64_t kD = 128;
    constexpr std::int64_t kH = 64;
    constexpr std::int64_t kT = 8192;
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
    ggml_context* ctx = arena_->context();

    const auto qv = rand_vec(static_cast<std::size_t>(kD * kH * kT), 0.1f);
    const auto kv = rand_vec(static_cast<std::size_t>(kD * kH * kT), 0.1f);
    const auto vv = rand_vec(static_cast<std::size_t>(kD * kH * kT), 0.5f);
    const auto av = rand_vec(static_cast<std::size_t>(kD * kH * kT), 0.5f);
    std::vector<float> bv(static_cast<std::size_t>(kH * kT), 0.25f);
    std::vector<float> s0(static_cast<std::size_t>(kD * kD * kH), 0.0f);
    std::vector<float> dtb_v(static_cast<std::size_t>(kD * kH), 0.1f);
    std::vector<float> ain_v(static_cast<std::size_t>(kH), 1.0f);
    std::vector<float> nw(static_cast<std::size_t>(kD), 1.0f);
    const auto zv = rand_vec(static_cast<std::size_t>(kD * kH * kT), 0.5f);

    ggml_tensor* tq = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kD, kH, kT, 1), qv);
    ggml_tensor* tk = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kD, kH, kT, 1), kv);
    ggml_tensor* tv = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kD, kH, kT, 1), vv);
    ggml_tensor* ta = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kH, kT), av);
    ggml_tensor* tdt = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kH, 1), dtb_v);
    ggml_tensor* tain = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, kH, 1), ain_v);
    ggml_tensor* tb = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, kH, kT, 1), bv);
    ggml_tensor* ts = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kD, kD, kH, 1), s0);
    ggml_tensor* tnw = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kD), nw);
    ggml_tensor* tz = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kD * kH, kT), zv);

    ggml_tensor* decay = Place(kg::KdaDecayGate(ctx, ta, tdt, tain, -1.5f, 1.0f));
    ggml_tensor* chunk = Place(kg::KdaFusedStep(ctx, tq, tk, tv, decay, tb, ts, true, false));
    ggml_tensor* ng = Place(kg::GdnNormGate(ctx, chunk, tnw, tz, 1e-5f, GGML_TYPE_F16, 1));

    cudaEvent_t ev0{};
    cudaEvent_t ev1{};
    ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
    ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(launch_->native_stream().handle);

    auto time_fn = [&](auto&& fn) -> double {
      for (int i = 0; i < 2; ++i) EXPECT_TRUE(fn());
      Finish();
      constexpr int kReps = 5;
      EXPECT_EQ(cudaEventRecord(ev0, cu_stream), cudaSuccess);
      for (int i = 0; i < kReps; ++i) EXPECT_TRUE(fn());
      EXPECT_EQ(cudaEventRecord(ev1, cu_stream), cudaSuccess);
      EXPECT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
      float ms = 0.0f;
      EXPECT_EQ(cudaEventElapsedTime(&ms, ev0, ev1), cudaSuccess);
      return static_cast<double>(ms) / static_cast<double>(kReps);
    };

    const double unfused_ms = time_fn([&]() {
      return kg::RunKdaDecayGate(*launch_, decay).has_value() &&
             kg::RunKdaChunkNormGate(*launch_, chunk, ng).has_value();
    });
    const double fused_ms = time_fn(
        [&]() { return kg::RunKdaDecayChunkNormGate(*launch_, decay, chunk, ng).has_value(); });
    std::println(
        "Bench KdaDecayChunkNormGate H=64 D=128 T=8192 : Unfused={:.3f} ms (36x={:.1f} ms) | "
        "Fused={:.3f} ms (36x={:.1f} ms) | delta={:.3f} ms (36x={:.1f} ms)",
        unfused_ms, unfused_ms * 36.0, fused_ms, fused_ms * 36.0, fused_ms - unfused_ms,
        (fused_ms - unfused_ms) * 36.0);

    ASSERT_EQ(cudaEventDestroy(ev0), cudaSuccess);
    ASSERT_EQ(cudaEventDestroy(ev1), cudaSuccess);
    arena_.reset();
    for (void* p : device_) ASSERT_EQ(cudaFree(p), cudaSuccess);
    device_.clear();
  }
}

TEST_F(KdaGpuTest, ConvDecayChunkAndNormGateParityAndBench8K) {
  const auto facts = llmp::providers::QueryDeviceFacts(0);
  if (!facts || !facts->bf16_mma) {
    GTEST_SKIP() << "Requires BF16 MMA";
  }

  std::mt19937 rng(9600U);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::uniform_real_distribution<float> b_dist(0.05f, 0.95f);
  auto rand_vec = [&](std::size_t n, float scale = 1.0f) {
    std::vector<float> out(n);
    for (float& x : out) x = dist(rng) * scale;
    return out;
  };

  // 1) Exact parity across F32/F16 x, with/without decay, normal and fallback decay paths,
  //    and with/without fused NormGate epilogue.
  for (const ggml_type x_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
    for (const float out_scale : {-1.5f, -10.0f}) {  // -10.0f exercises !fast fallback path
      constexpr std::int64_t kD = 128;
      constexpr std::int64_t kH = 4;
      constexpr std::int64_t kC = 3 * kH * kD;
      constexpr std::int64_t kQk = 2 * kH * kD;
      constexpr std::int64_t kT = 64;
      arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
      ggml_context* ctx = arena_->context();

      const auto xv = rand_vec(static_cast<std::size_t>(kC * kT), 0.5f);
      const auto hv = rand_vec(static_cast<std::size_t>(3 * kC), 0.5f);
      const auto wv = rand_vec(static_cast<std::size_t>(4 * kC), 0.25f);
      const auto av = rand_vec(static_cast<std::size_t>(kD * kH * kT), 1.0f);
      std::vector<float> bv(static_cast<std::size_t>(kH * kT));
      for (float& x : bv) x = b_dist(rng);
      const auto s0 = rand_vec(static_cast<std::size_t>(kD * kD * kH), 0.2f);
      const auto dtb_v = rand_vec(static_cast<std::size_t>(kD * kH), 0.5f);
      const auto ain_v = rand_vec(static_cast<std::size_t>(kH), 0.5f);
      const auto nw = rand_vec(static_cast<std::size_t>(kD), 1.0f);
      const auto zv = rand_vec(static_cast<std::size_t>(kD * kH * kT), 0.8f);

      ggml_tensor* raw_x = ggml_new_tensor_2d(ctx, x_type, kC, kT);
      ggml_tensor* tx = x_type == GGML_TYPE_F16 ? LeafF16(raw_x, xv) : Leaf(raw_x, xv);
      ggml_tensor* th = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3 * kC), hv);
      ggml_tensor* tw = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, kC), wv);
      ggml_tensor* conv =
          Place(kg::GdnConv(ctx, tx, th, tw, kQk, kD, 1e-6f, 1.0f / std::sqrt(128.0f)));
      ASSERT_NE(conv, nullptr);

      const std::size_t nb1 = static_cast<std::size_t>(kD) * sizeof(float);
      const std::size_t nb2 = static_cast<std::size_t>(kC) * sizeof(float);
      const std::size_t nb3 = static_cast<std::size_t>(kC * kT) * sizeof(float);
      ggml_tensor* tq = ggml_view_4d(ctx, conv, kD, kH, kT, 1, nb1, nb2, nb3, 0);
      ggml_tensor* tk = ggml_view_4d(ctx, conv, kD, kH, kT, 1, nb1, nb2, nb3,
                                     static_cast<std::size_t>(kH * kD) * sizeof(float));
      ggml_tensor* tv = ggml_view_4d(ctx, conv, kD, kH, kT, 1, nb1, nb2, nb3,
                                     static_cast<std::size_t>(2 * kH * kD) * sizeof(float));

      ggml_tensor* ta = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kH, kT), av);
      ggml_tensor* tdt = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kH, 1), dtb_v);
      ggml_tensor* tain = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, kH, 1), ain_v);
      ggml_tensor* tb = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, kH, kT, 1), bv);
      ggml_tensor* tnw = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kD), nw);
      ggml_tensor* tz = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kD * kH, kT), zv);

      ggml_tensor* decay = Place(kg::KdaDecayGate(ctx, ta, tdt, tain, out_scale, 1.0f));
      ggml_tensor* ts_ref = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kD, kD, kH, 1), s0);
      ggml_tensor* ts_fus = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kD, kD, kH, 1), s0);
      ggml_tensor* c_ref = Place(kg::KdaFusedStep(ctx, tq, tk, tv, decay, tb, ts_ref, true, false));
      ggml_tensor* c_fus = Place(kg::KdaFusedStep(ctx, tq, tk, tv, decay, tb, ts_fus, true, false));
      ggml_tensor* ng_ref = Place(kg::GdnNormGate(ctx, c_ref, tnw, tz, 1e-5f, GGML_TYPE_F32, 1));
      ggml_tensor* ng_fus = Place(kg::GdnNormGate(ctx, c_fus, tnw, tz, 1e-5f, GGML_TYPE_F32, 1));

      ASSERT_TRUE(kg::RunGdnConv(*launch_, conv).has_value());
      ASSERT_TRUE(kg::RunKdaDecayChunkNormGate(*launch_, decay, c_ref, ng_ref).has_value());
      ASSERT_TRUE(
          kg::RunKdaConvDecayChunkNormGate(*launch_, conv, decay, c_fus, ng_fus).has_value());

      const auto out_ref = Download(ng_ref);
      const auto out_fus = Download(ng_fus);
      const auto st_ref = Download(ts_ref);
      const auto st_fus = Download(ts_fus);
      double max_out = 0.0;
      double max_st = 0.0;
      for (std::size_t i = 0; i < out_ref.size(); ++i) {
        max_out = std::max(max_out, std::abs(static_cast<double>(out_fus[i]) - out_ref[i]));
      }
      for (std::size_t i = 0; i < st_ref.size(); ++i) {
        max_st = std::max(max_st, std::abs(static_cast<double>(st_fus[i]) - st_ref[i]));
      }
      EXPECT_LE(max_out, 1e-5) << "x_type=" << x_type << " out_scale=" << out_scale;
      EXPECT_LE(max_st, 1e-5) << "x_type=" << x_type << " out_scale=" << out_scale;

      // Also test ConvDecayChunk without NormGate and without DecayGate.
      ggml_tensor* ts2_ref = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kD, kD, kH, 1), s0);
      ggml_tensor* ts2_fus = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kD, kD, kH, 1), s0);
      ggml_tensor* c2_ref =
          Place(kg::KdaFusedStep(ctx, tq, tk, tv, decay, tb, ts2_ref, true, false));
      ggml_tensor* c2_fus =
          Place(kg::KdaFusedStep(ctx, tq, tk, tv, decay, tb, ts2_fus, true, false));
      ASSERT_TRUE(kg::RunKdaDecayGate(*launch_, decay).has_value());
      ASSERT_TRUE(kg::RunKdaFusedChunk(*launch_, c2_ref).has_value());
      ASSERT_TRUE(kg::RunKdaConvDecayChunk(*launch_, conv, nullptr, c2_fus).has_value());
      const auto o2_ref = Download(c2_ref);
      const auto o2_fus = Download(c2_fus);
      double max_o2 = 0.0;
      for (std::size_t i = 0; i < o2_ref.size(); ++i) {
        max_o2 = std::max(max_o2, std::abs(static_cast<double>(o2_fus[i]) - o2_ref[i]));
      }
      EXPECT_LE(max_o2, 1e-5) << "no-decay x_type=" << x_type << " out_scale=" << out_scale;

      arena_.reset();
      for (void* p : device_) ASSERT_EQ(cudaFree(p), cudaSuccess);
      device_.clear();
    }
  }

  // 2) 8K Prefill benchmark: H=64, D=128, T=8192, C=24576 (34 layers for GLM-5.3).
  for (const ggml_type x_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
    constexpr std::int64_t kD = 128;
    constexpr std::int64_t kH = 64;
    constexpr std::int64_t kC = 3 * kH * kD;
    constexpr std::int64_t kQk = 2 * kH * kD;
    constexpr std::int64_t kT = 8192;
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
    ggml_context* ctx = arena_->context();

    const auto xv = rand_vec(static_cast<std::size_t>(kC * kT), 0.3f);
    std::vector<float> hv(static_cast<std::size_t>(3 * kC), 0.0f);
    std::vector<float> wv(static_cast<std::size_t>(4 * kC), 0.25f);
    const auto av = rand_vec(static_cast<std::size_t>(kD * kH * kT), 0.5f);
    std::vector<float> bv(static_cast<std::size_t>(kH * kT), 0.25f);
    std::vector<float> s0(static_cast<std::size_t>(kD * kD * kH), 0.0f);
    std::vector<float> dtb_v(static_cast<std::size_t>(kD * kH), 0.1f);
    std::vector<float> ain_v(static_cast<std::size_t>(kH), 1.0f);
    std::vector<float> nw(static_cast<std::size_t>(kD), 1.0f);
    const auto zv = rand_vec(static_cast<std::size_t>(kD * kH * kT), 0.5f);

    ggml_tensor* raw_x = ggml_new_tensor_2d(ctx, x_type, kC, kT);
    ggml_tensor* tx = x_type == GGML_TYPE_F16 ? LeafF16(raw_x, xv) : Leaf(raw_x, xv);
    ggml_tensor* th = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3 * kC), hv);
    ggml_tensor* tw = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, kC), wv);
    ggml_tensor* conv =
        Place(kg::GdnConv(ctx, tx, th, tw, kQk, kD, 1e-6f, 1.0f / std::sqrt(128.0f)));

    const std::size_t nb1 = static_cast<std::size_t>(kD) * sizeof(float);
    const std::size_t nb2 = static_cast<std::size_t>(kC) * sizeof(float);
    const std::size_t nb3 = static_cast<std::size_t>(kC * kT) * sizeof(float);
    ggml_tensor* tq = ggml_view_4d(ctx, conv, kD, kH, kT, 1, nb1, nb2, nb3, 0);
    ggml_tensor* tk = ggml_view_4d(ctx, conv, kD, kH, kT, 1, nb1, nb2, nb3,
                                   static_cast<std::size_t>(kH * kD) * sizeof(float));
    ggml_tensor* tv = ggml_view_4d(ctx, conv, kD, kH, kT, 1, nb1, nb2, nb3,
                                   static_cast<std::size_t>(2 * kH * kD) * sizeof(float));

    ggml_tensor* ta = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kH, kT), av);
    ggml_tensor* tdt = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kH, 1), dtb_v);
    ggml_tensor* tain = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, kH, 1), ain_v);
    ggml_tensor* tb = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, kH, kT, 1), bv);
    ggml_tensor* ts = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kD, kD, kH, 1), s0);
    ggml_tensor* tnw = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kD), nw);
    ggml_tensor* tz = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kD * kH, kT), zv);

    ggml_tensor* decay = Place(kg::KdaDecayGate(ctx, ta, tdt, tain, -1.5f, 1.0f));
    ggml_tensor* chunk = Place(kg::KdaFusedStep(ctx, tq, tk, tv, decay, tb, ts, true, false));
    ggml_tensor* ng = Place(kg::GdnNormGate(ctx, chunk, tnw, tz, 1e-5f, GGML_TYPE_F16, 1));

    cudaEvent_t ev0{};
    cudaEvent_t ev1{};
    ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
    ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(launch_->native_stream().handle);

    auto time_fn = [&](auto&& fn) -> double {
      for (int i = 0; i < 2; ++i) EXPECT_TRUE(fn());
      Finish();
      constexpr int kReps = 5;
      EXPECT_EQ(cudaEventRecord(ev0, cu_stream), cudaSuccess);
      for (int i = 0; i < kReps; ++i) EXPECT_TRUE(fn());
      EXPECT_EQ(cudaEventRecord(ev1, cu_stream), cudaSuccess);
      EXPECT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
      float ms = 0.0f;
      EXPECT_EQ(cudaEventElapsedTime(&ms, ev0, ev1), cudaSuccess);
      return static_cast<double>(ms) / static_cast<double>(kReps);
    };

    const double unfused_ms = time_fn([&]() {
      return kg::RunGdnConv(*launch_, conv).has_value() &&
             kg::RunKdaDecayChunkNormGate(*launch_, decay, chunk, ng).has_value();
    });
    const double fused_ms = time_fn([&]() {
      return kg::RunKdaConvDecayChunkNormGate(*launch_, conv, decay, chunk, ng).has_value();
    });
    std::println(
        "Bench KdaConvDecayChunkNormGate x={:3} H=64 D=128 T=8192 : Unfused={:.3f} ms "
        "(34x={:.1f} ms) | Fused={:.3f} ms (34x={:.1f} ms) | delta={:.3f} ms (34x={:.1f} ms)",
        x_type == GGML_TYPE_F16 ? "F16" : "F32", unfused_ms, unfused_ms * 34.0, fused_ms,
        fused_ms * 34.0, fused_ms - unfused_ms, (fused_ms - unfused_ms) * 34.0);

    ASSERT_EQ(cudaEventDestroy(ev0), cudaSuccess);
    ASSERT_EQ(cudaEventDestroy(ev1), cudaSuccess);
    arena_.reset();
    for (void* p : device_) ASSERT_EQ(cudaFree(p), cudaSuccess);
    device_.clear();
  }
}

TEST_F(KdaGpuTest, OwnersStepFusedDecayAndBetaSigmoidParityAndBench) {
  std::mt19937 rng(9700U);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> dist(0.0f, 0.5f);
  auto rand_vec = [&](std::size_t n, float scale = 1.0f) {
    std::vector<float> out(n);
    for (float& x : out) x = dist(rng) * scale;
    return out;
  };

  // 1) Exact parity (<= 1e-6) for owners=1,2,4 across decay-only, beta-only, and both.
  constexpr std::int64_t kD = 128;
  constexpr std::int64_t kH = 4;
  constexpr std::int64_t kC = 3 * kH * kD;
  for (const int owners : {1, 2, 4}) {
    for (const bool dt_d1 : {true, false}) {
      for (const bool a_d1 : {true, false}) {
        arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
        ggml_context* ctx = arena_->context();

        const auto cv = rand_vec(static_cast<std::size_t>(kC * owners), 0.4f);
        const auto av = rand_vec(static_cast<std::size_t>(kD * kH * owners), 1.0f);
        const auto bv_raw = rand_vec(static_cast<std::size_t>(kH * owners), 1.0f);
        const auto dtb_v = rand_vec(static_cast<std::size_t>((dt_d1 ? 1 : kD) * kH), 0.5f);
        const auto ain_v = rand_vec(static_cast<std::size_t>((a_d1 ? 1 : kD) * kH), 0.5f);
        std::vector<std::vector<float>> s0s(static_cast<std::size_t>(owners));
        for (int o = 0; o < owners; ++o) {
          s0s[static_cast<std::size_t>(o)] = rand_vec(static_cast<std::size_t>(kD * kD * kH), 0.2f);
        }

        ggml_tensor* tconv = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kC, owners), cv);
        ggml_tensor* ta = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kH, owners), av);
        ggml_tensor* tdt =
            Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dt_d1 ? 1 : kD, kH, 1), dtb_v);
        ggml_tensor* tain =
            Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, a_d1 ? 1 : kD, kH, 1), ain_v);
        ggml_tensor* tb_raw =
            Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, kH, owners, 1), bv_raw);
        ggml_tensor* tb_sig = Place(ggml_sigmoid(ctx, tb_raw));
        ggml_tensor* decay = Place(kg::KdaDecayGate(ctx, ta, tdt, tain, -1.5f, 0.7f));

        auto make_states = [&]() {
          std::vector<ggml_tensor*> st(static_cast<std::size_t>(owners));
          for (int o = 0; o < owners; ++o) {
            st[static_cast<std::size_t>(o)] =
                Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kD, kD, kH, 1),
                     s0s[static_cast<std::size_t>(o)]);
          }
          return st;
        };

        auto st_ref = make_states();
        auto st_both = make_states();
        auto st_dec = make_states();
        auto st_sig = make_states();

        ggml_tensor* step_ref =
            Place(kg::KdaOwnersStep(ctx, tconv, decay, tb_sig, st_ref, kH, false, true));
        ggml_tensor* step_both =
            Place(kg::KdaOwnersStep(ctx, tconv, decay, tb_sig, st_both, kH, false, true));
        ggml_tensor* step_dec =
            Place(kg::KdaOwnersStep(ctx, tconv, decay, tb_sig, st_dec, kH, false, true));
        ggml_tensor* step_sig =
            Place(kg::KdaOwnersStep(ctx, tconv, decay, tb_sig, st_sig, kH, false, true));

        ASSERT_TRUE(kg::RunKdaDecayGate(*launch_, decay).has_value());
        ASSERT_TRUE(kg::Unary(*launch_, tb_sig).has_value());
        ASSERT_TRUE(kg::RunKdaOwnersStep(*launch_, step_ref).has_value());
        ASSERT_TRUE(kg::RunKdaOwnersStepFused(*launch_, decay, tb_sig, step_both).has_value());
        ASSERT_TRUE(kg::RunKdaOwnersStepFused(*launch_, decay, nullptr, step_dec).has_value());
        ASSERT_TRUE(kg::RunKdaOwnersStepFused(*launch_, nullptr, tb_sig, step_sig).has_value());

        const auto o_ref = Download(step_ref);
        for (const auto& [name, st_t, o_t] : std::array{
                 std::tuple{"both", &st_both, step_both}, std::tuple{"decay", &st_dec, step_dec},
                 std::tuple{"beta_sig", &st_sig, step_sig}}) {
          const auto o_got = Download(o_t);
          for (std::size_t i = 0; i < o_ref.size(); ++i) {
            ASSERT_NEAR(o_got[i], o_ref[i], 1e-6f) << name << " owners=" << owners << " i=" << i;
          }
          for (int o = 0; o < owners; ++o) {
            const auto sr = Download(st_ref[static_cast<std::size_t>(o)]);
            const auto sg = Download((*st_t)[static_cast<std::size_t>(o)]);
            for (std::size_t i = 0; i < sr.size(); ++i) {
              ASSERT_NEAR(sg[i], sr[i], 1e-6f)
                  << name << " state owners=" << owners << " o=" << o << " i=" << i;
            }
          }
        }
        arena_.reset();
        for (void* p : device_) ASSERT_EQ(cudaFree(p), cudaSuccess);
        device_.clear();
      }
    }
  }

  // 2) C1 decode cold-HBM microbench: H=64, D=128, C=1, n=1 (34 layers).
  {
    constexpr std::int64_t kBH = 64;
    constexpr std::int64_t kBC = 3 * kBH * kD;
    constexpr int kCopies = 16;
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
    ggml_context* ctx = arena_->context();

    const auto cv = rand_vec(static_cast<std::size_t>(kBC), 0.3f);
    const auto av = rand_vec(static_cast<std::size_t>(kD * kBH), 0.5f);
    const auto bv = rand_vec(static_cast<std::size_t>(kBH), 0.5f);
    std::vector<float> dtb_v(static_cast<std::size_t>(kD * kBH), 0.1f);
    std::vector<float> ain_v(static_cast<std::size_t>(kBH), 1.0f);
    std::vector<float> s0(static_cast<std::size_t>(kD * kD * kBH), 0.01f);

    ggml_tensor* tconv = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kBC, 1), cv);
    ggml_tensor* ta = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kBH, 1), av);
    ggml_tensor* tdt = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kBH, 1), dtb_v);
    ggml_tensor* tain = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, kBH, 1), ain_v);
    ggml_tensor* tb_raw = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, kBH, 1, 1), bv);
    ggml_tensor* tb_sig = Place(ggml_sigmoid(ctx, tb_raw));
    ggml_tensor* decay = Place(kg::KdaDecayGate(ctx, ta, tdt, tain, -1.5f, 1.0f));

    std::vector<ggml_tensor*> steps(kCopies);
    for (int c = 0; c < kCopies; ++c) {
      ggml_tensor* st = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kD, kD, kBH, 1), s0);
      std::array<ggml_tensor*, 1> sts{st};
      steps[static_cast<std::size_t>(c)] =
          Place(kg::KdaOwnersStep(ctx, tconv, decay, tb_sig, sts, kBH, false, true));
    }

    cudaEvent_t ev0{};
    cudaEvent_t ev1{};
    ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
    ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(launch_->native_stream().handle);

    auto time_cold = [&](auto&& fn) -> double {
      for (int c = 0; c < kCopies; ++c) EXPECT_TRUE(fn(steps[static_cast<std::size_t>(c)]));
      Finish();
      constexpr int kRounds = 4;
      EXPECT_EQ(cudaEventRecord(ev0, cu_stream), cudaSuccess);
      for (int r = 0; r < kRounds; ++r) {
        for (int c = 0; c < kCopies; ++c) EXPECT_TRUE(fn(steps[static_cast<std::size_t>(c)]));
      }
      EXPECT_EQ(cudaEventRecord(ev1, cu_stream), cudaSuccess);
      EXPECT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
      float ms = 0.0f;
      EXPECT_EQ(cudaEventElapsedTime(&ms, ev0, ev1), cudaSuccess);
      return (static_cast<double>(ms) * 1000.0) / static_cast<double>(kRounds * kCopies);
    };

    const double unfused_us = time_cold([&](ggml_tensor* st) {
      return kg::RunKdaDecayGate(*launch_, decay).has_value() &&
             kg::Unary(*launch_, tb_sig).has_value() &&
             kg::RunKdaOwnersStep(*launch_, st).has_value();
    });
    const double fused_us = time_cold([&](ggml_tensor* st) {
      return kg::RunKdaOwnersStepFused(*launch_, decay, tb_sig, st).has_value();
    });
    std::println(
        "Bench KdaOwnersStepFused C=1 n=1 H=64 D=128 : Unfused={:.1f} us (34x={:.3f} ms) | "
        "Fused={:.1f} us (34x={:.3f} ms) | delta={:.1f} us (34x={:.3f} ms)",
        unfused_us, unfused_us * 34.0 * 1e-3, fused_us, fused_us * 34.0 * 1e-3,
        fused_us - unfused_us, (fused_us - unfused_us) * 34.0 * 1e-3);

    ASSERT_EQ(cudaEventDestroy(ev0), cudaSuccess);
    ASSERT_EQ(cudaEventDestroy(ev1), cudaSuccess);
    arena_.reset();
    for (void* p : device_) ASSERT_EQ(cudaFree(p), cudaSuccess);
    device_.clear();
  }
}

TEST_F(KdaGpuTest, ConvDecayChunkNormGateMxfp8AndF16ParityBench8K) {
  const auto facts = llmp::providers::QueryDeviceFacts(0);
  if (!facts || !facts->bf16_mma) {
    GTEST_SKIP() << "Requires BF16 MMA";
  }
  auto rand_vec = [](std::size_t n, float scale, std::uint32_t seed) {
    std::vector<float> out(n);
    std::uint32_t s = seed;
    for (std::size_t i = 0; i < n; ++i) {
      s = (s * 1664525U) + 1013904223U;
      out[i] =
          (((static_cast<float>(s >> 8) / static_cast<float>(1U << 24)) * 2.0f) - 1.0f) * scale;
    }
    return out;
  };

  // 1) Exact MXFP8 parity (codes + scales + padded scale rows) across aligned (T=64) and
  //    unaligned/padded (T=77), z in {F32, BF16}, gate in {sigmoid, silu}.
  for (const std::int64_t kT : {64, 77}) {
    for (const ggml_type z_type : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
      for (const int gate_silu : {0, 1}) {
        constexpr std::int64_t kD = 128;
        constexpr std::int64_t kH = 4;
        constexpr std::int64_t kC = 3 * kH * kD;
        constexpr std::int64_t kQk = 2 * kH * kD;
        arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
        ggml_context* ctx = arena_->context();

        const auto xv = rand_vec(static_cast<std::size_t>(kC * kT), 0.35f, 101U);
        const auto hv = rand_vec(static_cast<std::size_t>(3 * kC), 0.2f, 202U);
        const auto wv = rand_vec(static_cast<std::size_t>(4 * kC), 0.25f, 303U);
        const auto av = rand_vec(static_cast<std::size_t>(kD * kH * kT), 0.5f, 404U);
        std::vector<float> bv(static_cast<std::size_t>(kH * kT), 0.25f);
        const auto s0 = rand_vec(static_cast<std::size_t>(kD * kD * kH), 0.1f, 505U);
        const auto dtb_v = rand_vec(static_cast<std::size_t>(kD * kH), 0.15f, 606U);
        std::vector<float> ain_v(static_cast<std::size_t>(kH), 1.0f);
        const auto nw = rand_vec(static_cast<std::size_t>(kD), 0.9f, 707U);
        const auto zv = rand_vec(static_cast<std::size_t>(kD * kH * kT), 0.7f, 808U);

        ggml_tensor* tx = LeafF16(ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kC, kT), xv);
        ggml_tensor* th = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3 * kC), hv);
        ggml_tensor* tw = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, kC), wv);
        ggml_tensor* conv =
            Place(kg::GdnConv(ctx, tx, th, tw, kQk, kD, 1e-6f, 1.0f / std::sqrt(128.0f)));

        const std::size_t nb1 = static_cast<std::size_t>(kD) * sizeof(float);
        const std::size_t nb2 = static_cast<std::size_t>(kC) * sizeof(float);
        const std::size_t nb3 = static_cast<std::size_t>(kC * kT) * sizeof(float);
        ggml_tensor* tq = ggml_view_4d(ctx, conv, kD, kH, kT, 1, nb1, nb2, nb3, 0);
        ggml_tensor* tk = ggml_view_4d(ctx, conv, kD, kH, kT, 1, nb1, nb2, nb3,
                                       static_cast<std::size_t>(kH * kD) * sizeof(float));
        ggml_tensor* tv = ggml_view_4d(ctx, conv, kD, kH, kT, 1, nb1, nb2, nb3,
                                       static_cast<std::size_t>(2 * kH * kD) * sizeof(float));

        ggml_tensor* ta = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kH, kT), av);
        ggml_tensor* tdt = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kH, 1), dtb_v);
        ggml_tensor* tain = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, kH, 1), ain_v);
        ggml_tensor* tb = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, kH, kT, 1), bv);
        ggml_tensor* ts_ref = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kD, kD, kH, 1), s0);
        ggml_tensor* ts_fus = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kD, kD, kH, 1), s0);
        ggml_tensor* tnw = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kD), nw);
        ggml_tensor* raw_z = ggml_new_tensor_2d(ctx, z_type, kD * kH, kT);
        ggml_tensor* tz = z_type == GGML_TYPE_BF16 ? LeafBf16(raw_z, zv) : Leaf(raw_z, zv);

        ggml_tensor* decay = Place(kg::KdaDecayGate(ctx, ta, tdt, tain, -1.5f, 1.0f));
        ggml_tensor* c_ref =
            Place(kg::KdaFusedStep(ctx, tq, tk, tv, decay, tb, ts_ref, true, false));
        ggml_tensor* c_fus =
            Place(kg::KdaFusedStep(ctx, tq, tk, tv, decay, tb, ts_fus, true, false));
        ggml_tensor* ng_ref =
            Place(kg::GdnNormGate(ctx, c_ref, tnw, tz, 1e-5f, GGML_TYPE_I8, gate_silu));
        ggml_tensor* ng_fus =
            Place(kg::GdnNormGate(ctx, c_fus, tnw, tz, 1e-5f, GGML_TYPE_I8, gate_silu));
        // Poison output buffers first to prove padding rows are explicitly zeroed.
        ASSERT_EQ(cudaMemset(ng_ref->data, 0xA5, ggml_nbytes(ng_ref)), cudaSuccess);
        ASSERT_EQ(cudaMemset(ng_fus->data, 0x5A, ggml_nbytes(ng_fus)), cudaSuccess);
        AwaitLegacySetup();

        ASSERT_TRUE(kg::RunKdaConvDecayChunk(*launch_, conv, decay, c_ref).has_value());
        ASSERT_TRUE(kg::RunGdnNormGate(*launch_, ng_ref).has_value());
        ASSERT_TRUE(
            kg::RunKdaConvDecayChunkNormGate(*launch_, conv, decay, c_fus, ng_fus).has_value());
        Finish();

        const std::size_t nbytes = ggml_nbytes(ng_ref);
        std::vector<std::uint8_t> ref_b(nbytes);
        std::vector<std::uint8_t> fus_b(nbytes);
        ASSERT_EQ(cudaMemcpy(ref_b.data(), ng_ref->data, nbytes, cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(fus_b.data(), ng_fus->data, nbytes, cudaMemcpyDeviceToHost),
                  cudaSuccess);
        const auto codes_bytes = static_cast<std::size_t>(kD * kH * kT);
        std::size_t code_diffs = 0;
        for (std::size_t i = 0; i < codes_bytes; ++i) {
          if (ref_b[i] != fus_b[i]) ++code_diffs;
        }
        // Scales (including padded rows) must match; allow tiny 1-ULP FP8 rounding boundary diffs
        // from FMA vs separate multiply in norm*gate.
        EXPECT_LE(code_diffs, (codes_bytes / 1000U) + 4U)
            << "T=" << kT << " z_bf16=" << (z_type == GGML_TYPE_BF16) << " silu=" << gate_silu;
        const std::size_t scales_off = static_cast<std::size_t>(kg::mxfp8::RowsLayout{
            .k = static_cast<std::uint64_t>(kD * kH), .rows = static_cast<std::uint64_t>(kT)}
                                                                    .scales());
        std::size_t scale_diffs = 0;
        for (std::size_t i = scales_off; i < nbytes; ++i) {
          if (ref_b[i] != fus_b[i]) ++scale_diffs;
        }
        EXPECT_EQ(scale_diffs, 0U)
            << "T=" << kT << " z_bf16=" << (z_type == GGML_TYPE_BF16) << " silu=" << gate_silu;

        arena_.reset();
        for (void* p : device_) ASSERT_EQ(cudaFree(p), cudaSuccess);
        device_.clear();
      }
    }
  }

  // 2) 8K Prefill benchmark: H=64, D=128, T=8192, x=F16 (34 GLM-5.3 layers)
  //    comparing F32 out vs F16 out vs direct MXFP8 (I8) out vs unfused F32+GdnNormGate(I8).
  {
    constexpr std::int64_t kD = 128;
    constexpr std::int64_t kH = 64;
    constexpr std::int64_t kC = 3 * kH * kD;
    constexpr std::int64_t kQk = 2 * kH * kD;
    constexpr std::int64_t kT = 8192;
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(128)));
    ggml_context* ctx = arena_->context();

    const auto xv = rand_vec(static_cast<std::size_t>(kC * kT), 0.3f, 11U);
    std::vector<float> hv(static_cast<std::size_t>(3 * kC), 0.0f);
    std::vector<float> wv(static_cast<std::size_t>(4 * kC), 0.25f);
    const auto av = rand_vec(static_cast<std::size_t>(kD * kH * kT), 0.5f, 22U);
    std::vector<float> bv(static_cast<std::size_t>(kH * kT), 0.25f);
    std::vector<float> s0(static_cast<std::size_t>(kD * kD * kH), 0.0f);
    std::vector<float> dtb_v(static_cast<std::size_t>(kD * kH), 0.1f);
    std::vector<float> ain_v(static_cast<std::size_t>(kH), 1.0f);
    std::vector<float> nw(static_cast<std::size_t>(kD), 1.0f);
    const auto zv = rand_vec(static_cast<std::size_t>(kD * kH * kT), 0.5f, 33U);

    ggml_tensor* tx = LeafF16(ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kC, kT), xv);
    ggml_tensor* th = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3 * kC), hv);
    ggml_tensor* tw = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, kC), wv);
    ggml_tensor* conv =
        Place(kg::GdnConv(ctx, tx, th, tw, kQk, kD, 1e-6f, 1.0f / std::sqrt(128.0f)));

    const std::size_t nb1 = static_cast<std::size_t>(kD) * sizeof(float);
    const std::size_t nb2 = static_cast<std::size_t>(kC) * sizeof(float);
    const std::size_t nb3 = static_cast<std::size_t>(kC * kT) * sizeof(float);
    ggml_tensor* tq = ggml_view_4d(ctx, conv, kD, kH, kT, 1, nb1, nb2, nb3, 0);
    ggml_tensor* tk = ggml_view_4d(ctx, conv, kD, kH, kT, 1, nb1, nb2, nb3,
                                   static_cast<std::size_t>(kH * kD) * sizeof(float));
    ggml_tensor* tv = ggml_view_4d(ctx, conv, kD, kH, kT, 1, nb1, nb2, nb3,
                                   static_cast<std::size_t>(2 * kH * kD) * sizeof(float));

    ggml_tensor* ta = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kH, kT), av);
    ggml_tensor* tdt = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kD, kH, 1), dtb_v);
    ggml_tensor* tain = Leaf(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, kH, 1), ain_v);
    ggml_tensor* tb = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, kH, kT, 1), bv);
    ggml_tensor* ts = Leaf(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kD, kD, kH, 1), s0);
    ggml_tensor* tnw = Leaf(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kD), nw);
    ggml_tensor* tz = Leaf(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kD * kH, kT), zv);

    ggml_tensor* decay = Place(kg::KdaDecayGate(ctx, ta, tdt, tain, -1.5f, 1.0f));
    ggml_tensor* chunk = Place(kg::KdaFusedStep(ctx, tq, tk, tv, decay, tb, ts, true, false));
    ggml_tensor* ng_f32 = Place(kg::GdnNormGate(ctx, chunk, tnw, tz, 1e-5f, GGML_TYPE_F32, 1));
    ggml_tensor* ng_f16 = Place(kg::GdnNormGate(ctx, chunk, tnw, tz, 1e-5f, GGML_TYPE_F16, 1));
    ggml_tensor* ng_i8 = Place(kg::GdnNormGate(ctx, chunk, tnw, tz, 1e-5f, GGML_TYPE_I8, 1));

    cudaEvent_t ev0{};
    cudaEvent_t ev1{};
    ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
    ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(launch_->native_stream().handle);

    auto time_fn = [&](auto&& fn) -> double {
      for (int i = 0; i < 2; ++i) EXPECT_TRUE(fn());
      Finish();
      constexpr int kReps = 5;
      EXPECT_EQ(cudaEventRecord(ev0, cu_stream), cudaSuccess);
      for (int i = 0; i < kReps; ++i) EXPECT_TRUE(fn());
      EXPECT_EQ(cudaEventRecord(ev1, cu_stream), cudaSuccess);
      EXPECT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
      float ms = 0.0f;
      EXPECT_EQ(cudaEventElapsedTime(&ms, ev0, ev1), cudaSuccess);
      return static_cast<double>(ms) / static_cast<double>(kReps);
    };

    const double unfused_i8_ms = time_fn([&]() {
      return kg::RunKdaConvDecayChunk(*launch_, conv, decay, chunk).has_value() &&
             kg::RunGdnNormGate(*launch_, ng_i8).has_value();
    });
    const double fused_f32_ms = time_fn([&]() {
      return kg::RunKdaConvDecayChunkNormGate(*launch_, conv, decay, chunk, ng_f32).has_value();
    });
    const double fused_f16_ms = time_fn([&]() {
      return kg::RunKdaConvDecayChunkNormGate(*launch_, conv, decay, chunk, ng_f16).has_value();
    });
    const double fused_i8_ms = time_fn([&]() {
      return kg::RunKdaConvDecayChunkNormGate(*launch_, conv, decay, chunk, ng_i8).has_value();
    });
    std::println(
        "Bench KdaConvDecayChunkNormGate out-dtype H=64 D=128 T=8192 (34 layers):\n"
        "  Unfused ConvDecayChunk(F32) + NormGate(MXFP8): {:.3f} ms (34x = {:.1f} ms)\n"
        "  Fused   ConvDecayChunkNormGate(F32)          : {:.3f} ms (34x = {:.1f} ms)\n"
        "  Fused   ConvDecayChunkNormGate(F16)          : {:.3f} ms (34x = {:.1f} ms)\n"
        "  Fused   ConvDecayChunkNormGate(MXFP8/I8)     : {:.3f} ms (34x = {:.1f} ms)",
        unfused_i8_ms, unfused_i8_ms * 34.0, fused_f32_ms, fused_f32_ms * 34.0, fused_f16_ms,
        fused_f16_ms * 34.0, fused_i8_ms, fused_i8_ms * 34.0);

    ASSERT_EQ(cudaEventDestroy(ev0), cudaSuccess);
    ASSERT_EQ(cudaEventDestroy(ev1), cudaSuccess);
    arena_.reset();
    for (void* p : device_) ASSERT_EQ(cudaFree(p), cudaSuccess);
    device_.clear();
  }
}

}  // namespace
