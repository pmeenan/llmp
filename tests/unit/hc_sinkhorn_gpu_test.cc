// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GPU numerical verification and latency benchmark for the fused 4-stream
// Sinkhorn hyper-connection corridor (llmp.hc.sinkhorn_post_pre_corridor and
// llmp.hc.sinkhorn_pre_corridor) against independent FP64 host references and
// current baseline kernels across decode, verify, and prefill token counts.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <expected>
#include <limits>
#include <memory>
#include <numeric>
#include <print>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "base/bytes.h"
#include "ggml.h"
#include "kernels/device/mxfp8_cutlass.h"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/hc_norm.h"
#include "kernels/ggml/hc_sinkhorn.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/sinkhorn.h"
#include "kernels/ggml/sinkhorn_corridor.h"
#include "kernels/ggml/tensors.h"
#include "legacy_stream.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

namespace {

using llmp::test_support::AwaitLegacySetup;

using llmp::base::Bytes;
using llmp::kernels::ggml::KernelFailure;
using llmp::kernels::ggml::LaunchContext;
using llmp::kernels::ggml::SinkhornCorridorParams;
using llmp::kernels::ggml::SinkhornCorridorSchedule;
using llmp::kernels::ggml::TensorArena;
using llmp::providers::DeviceExecution;
using llmp::providers::FenceState;
using llmp::providers::StreamId;
namespace kg = llmp::kernels::ggml;

constexpr std::uint64_t kWorkspaceBytes = 128ULL << 20;

std::vector<float> NormalF32(std::uint64_t seed, std::size_t count, float sigma = 1.0F) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> dist(0.0F, sigma);
  std::vector<float> v(count);
  for (float& x : v) x = dist(rng);
  return v;
}

double SigmoidF64(double x) { return 1.0 / (1.0 + std::exp(-x)); }

struct TokenReference {
  std::vector<double> h_out;   // [4 * W] (if has_post)
  std::vector<double> normed;  // [W]
  std::array<double, 4> post{};
  std::array<double, 16> comb{};
};

// Exact FP64 reference for a single token `t` of the 4-stream Sinkhorn corridor.
TokenReference ComputeTokenFp64(const float* y_tok, const float* h_tok, const float* post_in_tok,
                                const float* comb_in_tok, const std::vector<float>& fn_f32,
                                const std::vector<float>& scale, const std::vector<float>& base,
                                const std::vector<float>& norm, std::int64_t width, float rms_eps,
                                float hc_eps, int iterations, bool has_post) {
  constexpr int kHc = 4;
  constexpr int kMixes = 24;
  const std::int64_t flat = width * kHc;

  TokenReference out;
  std::vector<double> h_cur(static_cast<std::size_t>(flat));
  if (has_post) {
    out.h_out.resize(static_cast<std::size_t>(flat));
    for (int idst = 0; idst < kHc; ++idst) {
      const double p = static_cast<double>(post_in_tok[idst]);
      for (std::int64_t d = 0; d < width; ++d) {
        double sum = static_cast<double>(y_tok[d]) * p;
        for (int isrc = 0; isrc < kHc; ++isrc) {
          sum += static_cast<double>(h_tok[isrc * width + d]) *
                 static_cast<double>(comb_in_tok[idst + kHc * isrc]);
        }
        h_cur[static_cast<std::size_t>(idst * width + d)] = sum;
        out.h_out[static_cast<std::size_t>(idst * width + d)] = sum;
      }
    }
  } else {
    for (std::int64_t k = 0; k < flat; ++k) {
      h_cur[static_cast<std::size_t>(k)] = static_cast<double>(h_tok[k]);
    }
  }

  double ss_h = 0.0;
  for (std::int64_t k = 0; k < flat; ++k) {
    const double v = h_cur[static_cast<std::size_t>(k)];
    ss_h += v * v;
  }
  const double inv_rms_h = 1.0 / std::sqrt((ss_h / static_cast<double>(flat)) + rms_eps);

  std::array<double, kMixes> m{};
  for (int j = 0; j < kMixes; ++j) {
    double dot = 0.0;
    const float* fn_row =
        fn_f32.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(flat);
    for (std::int64_t k = 0; k < flat; ++k) {
      dot += static_cast<double>(fn_row[k]) * h_cur[static_cast<std::size_t>(k)];
    }
    m[static_cast<std::size_t>(j)] = dot * inv_rms_h;
  }

  std::array<double, kHc> pre{};
  for (int h = 0; h < kHc; ++h) {
    pre[static_cast<std::size_t>(h)] = SigmoidF64((m[static_cast<std::size_t>(h)] * scale[0]) +
                                                  base[static_cast<std::size_t>(h)]) +
                                       hc_eps;
    out.post[static_cast<std::size_t>(h)] =
        2.0 * SigmoidF64((m[static_cast<std::size_t>(kHc + h)] * scale[1]) +
                         base[static_cast<std::size_t>(kHc + h)]);
  }

  for (int isrc = 0; isrc < kHc; ++isrc) {
    double mx = -1e300;
    for (int idst = 0; idst < kHc; ++idst) {
      const int idx = idst + kHc * isrc;
      const double v = (m[static_cast<std::size_t>((2 * kHc) + idx)] * scale[2]) +
                       base[static_cast<std::size_t>((2 * kHc) + idx)];
      out.comb[static_cast<std::size_t>(idx)] = v;
      mx = std::max(mx, v);
    }
    double sum = 0.0;
    for (int idst = 0; idst < kHc; ++idst) {
      const int idx = idst + kHc * isrc;
      out.comb[static_cast<std::size_t>(idx)] =
          std::exp(out.comb[static_cast<std::size_t>(idx)] - mx);
      sum += out.comb[static_cast<std::size_t>(idx)];
    }
    for (int idst = 0; idst < kHc; ++idst) {
      const int idx = idst + kHc * isrc;
      out.comb[static_cast<std::size_t>(idx)] =
          (out.comb[static_cast<std::size_t>(idx)] / sum) + hc_eps;
    }
  }

  const auto normalize = [&](bool columns) {
    for (int a = 0; a < kHc; ++a) {
      double s = hc_eps;
      for (int b = 0; b < kHc; ++b) {
        s += out.comb[static_cast<std::size_t>(columns ? (a + kHc * b) : (b + kHc * a))];
      }
      for (int b = 0; b < kHc; ++b) {
        out.comb[static_cast<std::size_t>(columns ? (a + kHc * b) : (b + kHc * a))] /= s;
      }
    }
  };
  normalize(true);
  for (int iter = 1; iter < iterations; ++iter) {
    normalize(false);
    normalize(true);
  }

  out.normed.resize(static_cast<std::size_t>(width));
  double ss_fold = 0.0;
  for (std::int64_t d = 0; d < width; ++d) {
    double v = 0.0;
    for (int s = 0; s < kHc; ++s) {
      v += h_cur[static_cast<std::size_t>(s * width + d)] * pre[static_cast<std::size_t>(s)];
    }
    out.normed[static_cast<std::size_t>(d)] = v;
    ss_fold += v * v;
  }
  const double inv_rms_fold = 1.0 / std::sqrt((ss_fold / static_cast<double>(width)) + rms_eps);
  for (std::int64_t d = 0; d < width; ++d) {
    out.normed[static_cast<std::size_t>(d)] *=
        inv_rms_fold * static_cast<double>(norm[static_cast<std::size_t>(d)]);
  }
  return out;
}

class HcSinkhornGpuTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto execution = llmp::providers::cuda::OpenDeviceExecution(0);
    ASSERT_TRUE(execution) << execution.error().detail;
    execution_ = std::move(*execution);
    auto stream = execution_->CreateStream();
    ASSERT_TRUE(stream) << stream.error().detail;
    stream_ = *stream;
    const std::uint64_t cb_size = 32ULL << 20;
    const std::uint64_t cb_ws = Allocate(cb_size);
    auto cublas =
        kg::CublasHandle::Create(0, *execution_, stream_, {.base = cb_ws, .size = Bytes(cb_size)});
    ASSERT_TRUE(cublas) << cublas.error().detail;
    cublas_ = std::move(*cublas);
    const std::uint64_t workspace = Allocate(kWorkspaceBytes);
    auto launch =
        LaunchContext::Create(0, *execution_, stream_,
                              {.base = workspace, .size = Bytes(kWorkspaceBytes)}, cublas_.get());
    ASSERT_TRUE(launch) << launch.error().detail;
    launch_ = std::move(*launch);
    auto arena = TensorArena::Create(4096);
    ASSERT_TRUE(arena) << arena.error().detail;
    arena_ = std::make_unique<TensorArena>(std::move(*arena));
  }

  void TearDown() override {
    if (stream_.valid()) {
      (void)Finish();
      launch_.reset();
      cublas_.reset();
      EXPECT_TRUE(execution_->DestroyStream(stream_).has_value());
    }
    for (void* p : allocations_) {
      EXPECT_EQ(cudaFree(p), cudaSuccess);
    }
  }

  std::uint64_t Allocate(std::size_t bytes) {
    void* p = nullptr;
    EXPECT_EQ(cudaMalloc(&p, std::max<std::size_t>(bytes, 256)), cudaSuccess);
    allocations_.push_back(p);
    return reinterpret_cast<std::uintptr_t>(p);
  }

  void FreeTemporary(std::vector<void*>& temps) {
    for (void* p : temps) {
      EXPECT_EQ(cudaFree(p), cudaSuccess);
      auto it = std::ranges::find(allocations_, p);
      if (it != allocations_.end()) allocations_.erase(it);
    }
    temps.clear();
  }

  bool Finish() {
    auto rec = execution_->Record(stream_);
    EXPECT_TRUE(rec.has_value());
    if (!rec) return false;
    const auto fence = *rec;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    FenceState st = FenceState::kPending;
    do {
      auto q = execution_->Query(fence);
      if (!q) return false;
      st = *q;
      if (st != FenceState::kPending) break;
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    } while (std::chrono::steady_clock::now() < deadline);
    EXPECT_EQ(st, FenceState::kComplete);
    if (st != FenceState::kComplete) return false;
    return execution_->Release(fence).has_value();
  }

  ggml_context* c() const { return arena_->context(); }
  LaunchContext& launch() { return *launch_; }

  template <typename T = float>
  ggml_tensor* Place(ggml_tensor* t, const std::vector<T>& host = {},
                     std::vector<void*>* track = nullptr) {
    const std::size_t bytes = ggml_nbytes(t);
    const std::uint64_t addr = Allocate(bytes);
    if (track != nullptr) track->push_back(reinterpret_cast<void*>(addr));
    TensorArena::Bind(t, addr);
    if (!host.empty()) {
      EXPECT_EQ(host.size() * sizeof(T), bytes);
      EXPECT_EQ(
          cudaMemcpy(reinterpret_cast<void*>(addr), host.data(), bytes, cudaMemcpyHostToDevice),
          cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    }
    return t;
  }

  template <typename T = float>
  std::vector<T> Download(const ggml_tensor* t) {
    EXPECT_TRUE(Finish());
    std::vector<T> out(ggml_nbytes(t) / sizeof(T));
    EXPECT_EQ(cudaMemcpy(out.data(), t->data, ggml_nbytes(t), cudaMemcpyDeviceToHost), cudaSuccess);
    return out;
  }

  void VerifyCorridorCase(std::int64_t width, std::int64_t tokens, bool has_post, ggml_type fn_type,
                          float rms_eps, float hc_eps, int iterations,
                          SinkhornCorridorSchedule sched) {
    auto next_arena = TensorArena::Create(4096);
    ASSERT_TRUE(next_arena.has_value()) << next_arena.error().detail;
    arena_ = std::make_unique<TensorArena>(std::move(*next_arena));

    std::vector<void*> temps;
    const std::int64_t flat = width * 4;
    const std::uint64_t seed_base =
        static_cast<std::uint64_t>(width) * 131 + static_cast<std::uint64_t>(tokens) * 17 +
        (has_post ? 1000ULL : 0ULL) + static_cast<std::uint64_t>(sched) * 7ULL;

    const auto x_host = NormalF32(seed_base + 1, static_cast<std::size_t>(flat * tokens), 0.7F);
    const auto fn_f32_raw = NormalF32(seed_base + 2, static_cast<std::size_t>(flat * 24), 0.02F);
    const std::vector<float> scale_host = {0.73F, 1.27F, 0.91F};
    const auto base_host = NormalF32(seed_base + 3, 24, 0.35F);
    const auto norm_host = NormalF32(seed_base + 4, static_cast<std::size_t>(width), 0.4F);

    std::vector<float> y_host;
    std::vector<float> post_in_host;
    std::vector<float> comb_in_host;
    if (has_post) {
      y_host = NormalF32(seed_base + 5, static_cast<std::size_t>(width * tokens), 0.6F);
      post_in_host = NormalF32(seed_base + 6, static_cast<std::size_t>(4 * tokens), 0.5F);
      comb_in_host = NormalF32(seed_base + 7, static_cast<std::size_t>(16 * tokens), 0.25F);
    }

    // Prepare fn in target type and decode back to F32 for exact FP64 reference.
    std::vector<float> fn_ref(fn_f32_raw.size());
    ggml_tensor* fn_t = nullptr;
    if (fn_type == GGML_TYPE_F32) {
      fn_ref = fn_f32_raw;
      fn_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, flat, 24), fn_f32_raw, &temps);
    } else if (fn_type == GGML_TYPE_F16) {
      std::vector<ggml_fp16_t> h(fn_f32_raw.size());
      for (std::size_t i = 0; i < fn_f32_raw.size(); ++i) {
        h[i] = ggml_fp32_to_fp16(fn_f32_raw[i]);
        fn_ref[i] = ggml_fp16_to_fp32(h[i]);
      }
      fn_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, flat, 24), h, &temps);
    } else {
      std::vector<ggml_bf16_t> b(fn_f32_raw.size());
      for (std::size_t i = 0; i < fn_f32_raw.size(); ++i) {
        b[i] = ggml_fp32_to_bf16(fn_f32_raw[i]);
        fn_ref[i] = ggml_bf16_to_fp32(b[i]);
      }
      fn_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, flat, 24), b, &temps);
    }

    auto* x_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, width, 4, tokens), x_host, &temps);
    auto* scale_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), scale_host, &temps);
    auto* base_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), base_host, &temps);
    auto* norm_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width), norm_host, &temps);

    SinkhornCorridorParams p{.rms_eps = rms_eps,
                             .hc_eps = hc_eps,
                             .streams = 4,
                             .iterations = static_cast<std::uint32_t>(iterations),
                             .has_post = has_post ? 1U : 0U};

    ggml_tensor* node = nullptr;
    if (has_post) {
      auto* y_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, tokens), y_host, &temps);
      auto* pin_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, tokens), post_in_host, &temps);
      auto* cin_t =
          Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4, 4, tokens), comb_in_host, &temps);
      node = Place(
          kg::SinkhornCorridorPost(c(), y_t, x_t, pin_t, cin_t, fn_t, scale_t, base_t, norm_t, p),
          {}, &temps);
    } else {
      node =
          Place(kg::SinkhornCorridorInit(c(), x_t, fn_t, scale_t, base_t, norm_t, p), {}, &temps);
    }
    ASSERT_NE(node, nullptr);
    const auto layout = kg::SinkhornCorridorShape(static_cast<std::uint64_t>(width), 4,
                                                  static_cast<std::uint64_t>(tokens), has_post)
                            .value();

    const auto res = kg::RunSinkhornCorridorWithSchedule(launch(), node, sched);
    ASSERT_TRUE(res.has_value()) << res.error().detail;

    const auto blob = Download(node);
    for (float v : blob) {
      ASSERT_TRUE(std::isfinite(v));
    }

    const std::size_t h_off_f = layout.h_off / sizeof(float);
    const std::size_t n_off_f = layout.normed_off / sizeof(float);
    const std::size_t p_off_f = layout.post_off / sizeof(float);
    const std::size_t c_off_f = layout.comb_off / sizeof(float);

    // Check sampled tokens (all when <= 256; strided dense sample + boundaries for 2048/4096).
    std::vector<std::int64_t> check_tokens;
    if (tokens <= 256) {
      check_tokens.resize(static_cast<std::size_t>(tokens));
      std::iota(check_tokens.begin(), check_tokens.end(), 0);
    } else {
      for (std::int64_t t = 0; t < 16; ++t) check_tokens.push_back(t);
      for (std::int64_t t = 16; t < tokens - 16; t += tokens / 32) check_tokens.push_back(t);
      for (std::int64_t t = tokens - 16; t < tokens; ++t) check_tokens.push_back(t);
    }

    double err_h = 0.0, norm_h = 0.0;
    double err_n = 0.0, norm_n = 0.0;
    double err_p = 0.0, norm_p = 0.0;
    double err_c = 0.0, norm_c = 0.0;

    for (const std::int64_t t : check_tokens) {
      const float* y_ptr =
          has_post ? (y_host.data() + static_cast<std::size_t>(t * width)) : nullptr;
      const float* pin_ptr =
          has_post ? (post_in_host.data() + static_cast<std::size_t>(t * 4)) : nullptr;
      const float* cin_ptr =
          has_post ? (comb_in_host.data() + static_cast<std::size_t>(t * 16)) : nullptr;
      const auto ref = ComputeTokenFp64(y_ptr, x_host.data() + static_cast<std::size_t>(t * flat),
                                        pin_ptr, cin_ptr, fn_ref, scale_host, base_host, norm_host,
                                        width, rms_eps, hc_eps, iterations, has_post);
      if (has_post) {
        for (std::int64_t i = 0; i < flat; ++i) {
          const double g = blob[h_off_f + static_cast<std::size_t>(t * flat + i)];
          const double w = ref.h_out[static_cast<std::size_t>(i)];
          err_h += (g - w) * (g - w);
          norm_h += w * w;
        }
      }
      for (std::int64_t d = 0; d < width; ++d) {
        const double g = blob[n_off_f + static_cast<std::size_t>(t * width + d)];
        const double w = ref.normed[static_cast<std::size_t>(d)];
        err_n += (g - w) * (g - w);
        norm_n += w * w;
      }
      for (int s = 0; s < 4; ++s) {
        const double g = blob[p_off_f + static_cast<std::size_t>(t * 4 + s)];
        const double w = ref.post[static_cast<std::size_t>(s)];
        err_p += (g - w) * (g - w);
        norm_p += w * w;
      }
      for (int idx = 0; idx < 16; ++idx) {
        const double g = blob[c_off_f + static_cast<std::size_t>(t * 16 + idx)];
        const double w = ref.comb[static_cast<std::size_t>(idx)];
        err_c += (g - w) * (g - w);
        norm_c += w * w;
      }
    }

    const std::string tag = "w=" + std::to_string(width) + " t=" + std::to_string(tokens) +
                            " post=" + std::to_string(has_post) +
                            " sched=" + std::to_string(static_cast<int>(sched));
    if (has_post) {
      EXPECT_LE(err_h / norm_h, 1e-10) << "H_out " << tag;
    }
    EXPECT_LE(err_n / norm_n, 1e-8) << "stream_normed " << tag;
    EXPECT_LE(err_p / norm_p, 1e-8) << "post_out " << tag;
    EXPECT_LE(err_c / norm_c, 1e-8) << "comb_out " << tag;

    FreeTemporary(temps);
  }

  std::unique_ptr<DeviceExecution> execution_;
  StreamId stream_;
  std::vector<void*> allocations_;
  std::unique_ptr<kg::CublasHandle> cublas_;
  std::unique_ptr<LaunchContext> launch_;
  std::unique_ptr<TensorArena> arena_;
};

TEST_F(HcSinkhornGpuTest, ShiftedCorridorFoldsPreviousAndExportsNewPre) {
  constexpr int width = 5120;
  for (const int rows : {1, 32}) {
    const auto count = static_cast<std::size_t>(rows);
    const auto x = NormalF32(41, width * 4 * count, 0.7F);
    const auto fn = NormalF32(42, width * 4 * 24, 0.02F);
    const auto base = NormalF32(43, 24, 0.35F);
    const auto norm = NormalF32(44, width, 0.4F);
    const auto previous = NormalF32(45, 4 * count, 0.5F);
    const std::vector<float> scale{0.73F, 1.27F, 0.91F};
    const SinkhornCorridorParams p{.rms_eps = 1e-5F, .hc_eps = 1e-6F, .iterations = 20};
    auto* node = Place(kg::SinkhornCorridorInit(
        c(), Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, width, 4, rows), x),
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width * 4, 24), fn),
        Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), scale),
        Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), base),
        Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width), norm), p,
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, rows), previous)));
    ASSERT_NE(node, nullptr);
    const auto init = [&](ggml_tensor* projection, ggml_tensor* carry) {
      return kg::SinkhornCorridorInit(c(), node->src[0], projection, node->src[2], node->src[3],
                                      node->src[4], p, carry);
    };
    EXPECT_EQ(init(node->src[1], ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, rows + 1)), nullptr);
    EXPECT_EQ(init(node->src[1], ggml_new_tensor_2d(c(), GGML_TYPE_F16, 4, rows)), nullptr);
    EXPECT_EQ(init(ggml_new_tensor_2d(c(), GGML_TYPE_F16, width * 4, 24), node->src[5]), nullptr);
    auto ran = kg::RunSinkhornCorridor(launch(), node);
    ASSERT_TRUE(ran) << ran.error().detail;
    const auto blob = Download(node);
    const auto layout =
        kg::SinkhornCorridorShape(width, 4, count, false, false, false, false, 0, true).value();
    std::vector<float> out(width * count), next(4 * count), post(4 * count), comb(16 * count);
    kg::HcShiftSinkhornNormCpu(
        x, fn, scale, base, previous, norm,
        {.width = width, .iterations = p.iterations, .norm_eps = p.rms_eps, .hc_eps = p.hc_eps},
        out, next, post, comb);
    const auto check = [&](std::uint64_t offset, const std::vector<float>& expected) {
      double err = 0, sq = 0;
      for (std::size_t i = 0; i < expected.size(); ++i) {
        const double delta = blob.at(offset / sizeof(float) + i) - expected[i];
        err += delta * delta;
        sq += static_cast<double>(expected[i]) * expected[i];
      }
      EXPECT_LE(err / sq, 1e-8) << offset;
    };
    check(layout.normed_off, out);
    check(layout.next_pre_off, next);
    check(layout.post_off, post);
    check(layout.comb_off, comb);
  }
}

TEST_F(HcSinkhornGpuTest, MatchesFp64AcrossSizesModesAndWeights) {
  for (const std::int64_t width : {2048, 4096}) {
    for (const std::int64_t tokens : {1, 4, 8, 32, 256}) {
      for (const bool has_post : {false, true}) {
        // Test default auto selection + explicit schedules across boundaries.
        VerifyCorridorCase(width, tokens, has_post, GGML_TYPE_F32, 1e-5F, 1e-6F, 20,
                           SinkhornCorridorSchedule::kAuto);
      }
    }
  }
  // Explicit schedule sweep on GLM-5.3 dimensions (W=4096, glm5 eps=1e-5/1e-6) and odd width.
  for (const auto sched :
       {SinkhornCorridorSchedule::kSplitKSingleFinish,
        SinkhornCorridorSchedule::kSplitKMultiSmFinish, SinkhornCorridorSchedule::kPrefillStrip4,
        SinkhornCorridorSchedule::kPrefillStrip8, SinkhornCorridorSchedule::kPrefillStrip16}) {
    VerifyCorridorCase(4096, 8, true, GGML_TYPE_F32, 1e-5F, 1e-6F, 20, sched);
    VerifyCorridorCase(4096, 8, false, GGML_TYPE_F32, 1e-5F, 1e-6F, 20, sched);
  }
  VerifyCorridorCase(4096, 17, true, GGML_TYPE_F32, 1e-5F, 1e-6F, 20,
                     SinkhornCorridorSchedule::kPrefillStrip16);
  // Odd unaligned width (arbitrary positive width contract) and F16/BF16 fn weights.
  VerifyCorridorCase(130, 5, true, GGML_TYPE_F32, 1e-5F, 1e-6F, 20,
                     SinkhornCorridorSchedule::kSplitKSingleFinish);
  VerifyCorridorCase(130, 13, true, GGML_TYPE_F32, 1e-5F, 1e-6F, 20,
                     SinkhornCorridorSchedule::kPrefillStrip8);
  VerifyCorridorCase(4096, 32, true, GGML_TYPE_F16, 1e-6F, 1e-6F, 20,
                     SinkhornCorridorSchedule::kAuto);
  VerifyCorridorCase(5120, 1, true, GGML_TYPE_BF16, 1e-6F, 1e-6F, 20,
                     SinkhornCorridorSchedule::kAuto);
  VerifyCorridorCase(5120, 32, true, GGML_TYPE_BF16, 1e-6F, 1e-6F, 20,
                     SinkhornCorridorSchedule::kAuto);
  VerifyCorridorCase(4096, 32, true, GGML_TYPE_BF16, 1e-6F, 1e-6F, 20,
                     SinkhornCorridorSchedule::kAuto);
}

TEST_F(HcSinkhornGpuTest, MatchesFp64AtLargePrefillTokens2048And4096) {
  for (const std::int64_t tokens : {2048, 4096}) {
    for (const bool has_post : {false, true}) {
      VerifyCorridorCase(4096, tokens, has_post, GGML_TYPE_F32, 1e-5F, 1e-6F, 20,
                         SinkhornCorridorSchedule::kPrefillStrip8);
      VerifyCorridorCase(4096, tokens, has_post, GGML_TYPE_F32, 1e-5F, 1e-6F, 20,
                         SinkhornCorridorSchedule::kPrefillStrip16);
    }
  }
}

TEST_F(HcSinkhornGpuTest, RejectsInvalidAndAliasedDescriptors) {
  std::vector<void*> temps;
  constexpr std::int64_t kW = 256, kT = 4;
  auto* x = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kW, 4, kT), {}, &temps);
  auto* fn = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW * 4, 24), {}, &temps);
  auto* scale = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), {}, &temps);
  auto* base = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), {}, &temps);
  auto* norm = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kW), {}, &temps);

  const SinkhornCorridorParams good{
      .rms_eps = 1e-5F, .hc_eps = 1e-6F, .streams = 4, .iterations = 20};
  auto* valid = Place(kg::SinkhornCorridorInit(c(), x, fn, scale, base, norm, good), {}, &temps);
  ASSERT_NE(valid, nullptr);
  EXPECT_TRUE(kg::CheckSinkhornCorridor(valid).has_value());

  // Aliasing output onto input must fail CheckSinkhornCorridor.
  auto* aliased = kg::SinkhornCorridorInit(c(), x, fn, scale, base, norm, good);
  TensorArena::Bind(aliased, reinterpret_cast<std::uintptr_t>(x->data));
  EXPECT_FALSE(kg::CheckSinkhornCorridor(aliased).has_value());

  // Zero iterations rejected before node construction.
  SinkhornCorridorParams bad_iters = good;
  bad_iters.iterations = 0;
  EXPECT_EQ(kg::SinkhornCorridorInit(c(), x, fn, scale, base, norm, bad_iters), nullptr);

  FreeTemporary(temps);
}

TEST_F(HcSinkhornGpuTest, DecodeIsBitExactRowInvariantUpTo16Tokens) {
  auto repeat_rows = [](const std::vector<float>& row0, std::int64_t tokens, std::uint64_t seed) {
    const std::size_t row_len = row0.size();
    std::vector<float> out = NormalF32(seed, row_len * static_cast<std::size_t>(tokens), 0.7F);
    std::memcpy(out.data(), row0.data(), row_len * sizeof(float));
    return out;
  };

  for (const std::int64_t width : {130, 4096}) {
    for (const bool has_post : {false, true}) {
      SCOPED_TRACE(width);
      SCOPED_TRACE(has_post);
      const std::int64_t flat = width * 4;
      const auto x0 = NormalF32(501, static_cast<std::size_t>(flat), 0.7F);
      const auto y0 =
          has_post ? NormalF32(502, static_cast<std::size_t>(width), 0.6F) : std::vector<float>{};
      const auto p0 = has_post ? NormalF32(503, 4, 0.5F) : std::vector<float>{};
      const auto c0 = has_post ? NormalF32(504, 16, 0.25F) : std::vector<float>{};
      const auto fn_f32 = NormalF32(505, static_cast<std::size_t>(flat * 24), 0.02F);
      const std::vector<float> scale_h = {0.73F, 1.27F, 0.91F};
      const auto base_h = NormalF32(506, 24, 0.35F);
      const auto norm_h = NormalF32(507, static_cast<std::size_t>(width), 0.4F);
      const SinkhornCorridorParams params{.rms_eps = 1e-5F,
                                          .hc_eps = 1e-6F,
                                          .streams = 4,
                                          .iterations = 20,
                                          .has_post = has_post ? 1U : 0U};

      auto run_one = [&](std::int64_t tokens) -> std::vector<float> {
        auto next_arena = TensorArena::Create(4096);
        EXPECT_TRUE(next_arena.has_value());
        arena_ = std::make_unique<TensorArena>(std::move(*next_arena));
        std::vector<void*> temps;
        auto* x_t =
            Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, width, 4, tokens),
                  repeat_rows(x0, tokens, 601 + static_cast<std::uint64_t>(tokens)), &temps);
        ggml_tensor* fn_t = nullptr;
        if (width == 4096) {
          std::vector<ggml_bf16_t> bf(fn_f32.size());
          for (std::size_t i = 0; i < fn_f32.size(); ++i) bf[i] = ggml_fp32_to_bf16(fn_f32[i]);
          fn_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, flat, 24), bf, &temps);
        } else {
          fn_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, flat, 24), fn_f32, &temps);
        }
        auto* s_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), scale_h, &temps);
        auto* b_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), base_h, &temps);
        auto* n_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width), norm_h, &temps);
        ggml_tensor* node = nullptr;
        if (has_post) {
          auto* y_t =
              Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, tokens),
                    repeat_rows(y0, tokens, 701 + static_cast<std::uint64_t>(tokens)), &temps);
          auto* pin_t =
              Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, tokens),
                    repeat_rows(p0, tokens, 801 + static_cast<std::uint64_t>(tokens)), &temps);
          auto* cin_t =
              Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4, 4, tokens),
                    repeat_rows(c0, tokens, 901 + static_cast<std::uint64_t>(tokens)), &temps);
          node = Place(
              kg::SinkhornCorridorPost(c(), y_t, x_t, pin_t, cin_t, fn_t, s_t, b_t, n_t, params),
              {}, &temps);
        } else {
          node = Place(kg::SinkhornCorridorInit(c(), x_t, fn_t, s_t, b_t, n_t, params), {}, &temps);
        }
        EXPECT_TRUE(
            kg::RunSinkhornCorridorWithSchedule(launch(), node, SinkhornCorridorSchedule::kAuto)
                .has_value());
        auto out = Download(node);
        FreeTemporary(temps);
        return out;
      };

      const auto ref_layout =
          kg::SinkhornCorridorShape(static_cast<std::uint64_t>(width), 4, 1, has_post).value();
      const auto ref_blob = run_one(1);
      for (const std::int64_t tokens : {4, 7, 8, 16}) {
        SCOPED_TRACE(tokens);
        const auto layout = kg::SinkhornCorridorShape(static_cast<std::uint64_t>(width), 4,
                                                      static_cast<std::uint64_t>(tokens), has_post)
                                .value();
        const auto blob = run_one(tokens);
        if (has_post) {
          EXPECT_EQ(std::memcmp(blob.data() + layout.h_off / sizeof(float),
                                ref_blob.data() + ref_layout.h_off / sizeof(float),
                                static_cast<std::size_t>(flat) * sizeof(float)),
                    0);
        }
        EXPECT_EQ(std::memcmp(blob.data() + layout.normed_off / sizeof(float),
                              ref_blob.data() + ref_layout.normed_off / sizeof(float),
                              static_cast<std::size_t>(width) * sizeof(float)),
                  0);
        EXPECT_EQ(
            std::memcmp(blob.data() + layout.post_off / sizeof(float),
                        ref_blob.data() + ref_layout.post_off / sizeof(float), 4U * sizeof(float)),
            0);
        EXPECT_EQ(
            std::memcmp(blob.data() + layout.comb_off / sizeof(float),
                        ref_blob.data() + ref_layout.comb_off / sizeof(float), 16U * sizeof(float)),
            0);
      }
    }
  }
}

TEST_F(HcSinkhornGpuTest, AutoScheduleVerifyWidthsUpTo32TokensRow0Deterministic) {
  auto repeat_rows = [](const std::vector<float>& row0, std::int64_t tokens, std::uint64_t seed) {
    const std::size_t row_len = row0.size();
    std::vector<float> out = NormalF32(seed, row_len * static_cast<std::size_t>(tokens), 0.7F);
    std::memcpy(out.data(), row0.data(), row_len * sizeof(float));
    return out;
  };

  for (const std::int64_t width : {2048, 4096}) {
    for (const bool has_post : {false, true}) {
      const std::int64_t flat = width * 4;
      const auto x0 = NormalF32(1501, static_cast<std::size_t>(flat), 0.7F);
      const auto y0 =
          has_post ? NormalF32(1502, static_cast<std::size_t>(width), 0.6F) : std::vector<float>{};
      const auto p0 = has_post ? NormalF32(1503, 4, 0.5F) : std::vector<float>{};
      const auto c0 = has_post ? NormalF32(1504, 16, 0.25F) : std::vector<float>{};
      const auto fn_f32 = NormalF32(1505, static_cast<std::size_t>(flat * 24), 0.02F);
      std::vector<ggml_bf16_t> bf(fn_f32.size());
      for (std::size_t i = 0; i < fn_f32.size(); ++i) bf[i] = ggml_fp32_to_bf16(fn_f32[i]);
      const std::vector<float> scale_h = {0.73F, 1.27F, 0.91F};
      const auto base_h = NormalF32(1506, 24, 0.35F);
      const auto norm_h = NormalF32(1507, static_cast<std::size_t>(width), 0.4F);
      const SinkhornCorridorParams params{.rms_eps = 1e-5F,
                                          .hc_eps = 1e-6F,
                                          .streams = 4,
                                          .iterations = 20,
                                          .has_post = has_post ? 1U : 0U};

      auto run_one = [&](std::int64_t tokens) -> std::vector<float> {
        auto next_arena = TensorArena::Create(4096);
        EXPECT_TRUE(next_arena.has_value());
        arena_ = std::make_unique<TensorArena>(std::move(*next_arena));
        std::vector<void*> temps;
        auto* x_t =
            Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, width, 4, tokens),
                  repeat_rows(x0, tokens, 1601 + static_cast<std::uint64_t>(tokens)), &temps);
        auto* fn_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, flat, 24), bf, &temps);
        auto* s_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), scale_h, &temps);
        auto* b_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), base_h, &temps);
        auto* n_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width), norm_h, &temps);
        ggml_tensor* node = nullptr;
        if (has_post) {
          auto* y_t =
              Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, tokens),
                    repeat_rows(y0, tokens, 1701 + static_cast<std::uint64_t>(tokens)), &temps);
          auto* pin_t =
              Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, tokens),
                    repeat_rows(p0, tokens, 1801 + static_cast<std::uint64_t>(tokens)), &temps);
          auto* cin_t =
              Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4, 4, tokens),
                    repeat_rows(c0, tokens, 1901 + static_cast<std::uint64_t>(tokens)), &temps);
          node = Place(
              kg::SinkhornCorridorPost(c(), y_t, x_t, pin_t, cin_t, fn_t, s_t, b_t, n_t, params),
              {}, &temps);
        } else {
          node = Place(kg::SinkhornCorridorInit(c(), x_t, fn_t, s_t, b_t, n_t, params), {}, &temps);
        }
        EXPECT_TRUE(
            kg::RunSinkhornCorridorWithSchedule(launch(), node, SinkhornCorridorSchedule::kAuto)
                .has_value());
        auto out = Download(node);
        FreeTemporary(temps);
        return out;
      };

      const auto ref_layout =
          kg::SinkhornCorridorShape(static_cast<std::uint64_t>(width), 4, 1, has_post).value();
      const auto ref_blob = run_one(1);
      for (const std::int64_t tokens : {4, 8, 16, 32}) {
        SCOPED_TRACE(width);
        SCOPED_TRACE(tokens);
        const auto layout = kg::SinkhornCorridorShape(static_cast<std::uint64_t>(width), 4,
                                                      static_cast<std::uint64_t>(tokens), has_post)
                                .value();
        const auto blob = run_one(tokens);
        float max_abs_diff = 0.0F;
        for (std::int64_t d = 0; d < width; ++d) {
          const float a = blob[(layout.normed_off / sizeof(float)) + static_cast<std::size_t>(d)];
          const float b =
              ref_blob[(ref_layout.normed_off / sizeof(float)) + static_cast<std::size_t>(d)];
          max_abs_diff = std::max(max_abs_diff, std::abs(a - b));
        }
        EXPECT_EQ(max_abs_diff, 0.0F);
      }
    }
  }
}

TEST_F(HcSinkhornGpuTest, BenchmarkCorridorVsBaselineAndCrossover) {
  constexpr std::int64_t kW = 4096;
  constexpr int kIterations = 20;
  constexpr float kRmsEps = 1e-5F;
  constexpr float kHcEps = 1e-6F;

  const std::vector<std::int64_t> tokens_list = {1, 4, 8, 16, 32, 64, 128, 256, 2048, 4096};
  int dev = 0;
  int nsm = 0;
  (void)cudaGetDevice(&dev);
  (void)cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  std::printf("\n=== Sinkhorn mHC Corridor Benchmark (W=%lld, streams=4, iters=%d, nsm=%d) ===\n",
              static_cast<long long>(kW), kIterations, nsm);
  std::printf("%-6s | %-11s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s | %-11s\n", "T",
              "Baseline(us)", "Auto(us)", "SplitK1", "SplitK2", "Strip4", "Strip8", "Strip16",
              "90x Auto(ms)");

  cudaStream_t raw_stream = static_cast<cudaStream_t>(launch().native_stream().handle);
  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_stop = nullptr;
  ASSERT_EQ(cudaEventCreate(&ev_start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&ev_stop), cudaSuccess);

  auto time_fn = [&](int warmup, int reps, auto&& fn) -> double {
    for (int i = 0; i < warmup; ++i) {
      EXPECT_TRUE(fn().has_value());
    }
    EXPECT_TRUE(Finish());
    EXPECT_EQ(cudaEventRecord(ev_start, raw_stream), cudaSuccess);
    for (int i = 0; i < reps; ++i) {
      EXPECT_TRUE(fn().has_value());
    }
    EXPECT_EQ(cudaEventRecord(ev_stop, raw_stream), cudaSuccess);
    EXPECT_EQ(cudaEventSynchronize(ev_stop), cudaSuccess);
    float ms = 0.0F;
    EXPECT_EQ(cudaEventElapsedTime(&ms, ev_start, ev_stop), cudaSuccess);
    return (static_cast<double>(ms) * 1000.0) / static_cast<double>(reps);
  };

  for (const std::int64_t tokens : tokens_list) {
    auto next_arena = TensorArena::Create(4096);
    ASSERT_TRUE(next_arena.has_value()) << next_arena.error().detail;
    arena_ = std::make_unique<TensorArena>(std::move(*next_arena));
    std::vector<void*> temps;
    const std::int64_t flat = kW * 4;
    const auto y_h = NormalF32(101, static_cast<std::size_t>(kW * tokens), 0.5F);
    const auto h_h = NormalF32(102, static_cast<std::size_t>(flat * tokens), 0.5F);
    const auto pin_h = NormalF32(103, static_cast<std::size_t>(4 * tokens), 0.5F);
    const auto cin_h = NormalF32(104, static_cast<std::size_t>(16 * tokens), 0.25F);
    const auto fn_h = NormalF32(105, static_cast<std::size_t>(flat * 24), 0.02F);
    const std::vector<float> s_h = {0.7F, 1.3F, 0.9F};
    const auto b_h = NormalF32(106, 24, 0.3F);
    const auto n_h = NormalF32(107, kW, 0.4F);

    auto* y_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, tokens), y_h, &temps);
    auto* h_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kW, 4, tokens), h_h, &temps);
    auto* pin_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, tokens), pin_h, &temps);
    auto* cin_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4, 4, tokens), cin_h, &temps);
    auto* fn_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, flat, 24), fn_h, &temps);
    auto* s_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), s_h, &temps);
    auto* b_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), b_h, &temps);
    auto* n_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kW), n_h, &temps);

    const SinkhornCorridorParams cp{.rms_eps = kRmsEps,
                                    .hc_eps = kHcEps,
                                    .streams = 4,
                                    .iterations = kIterations,
                                    .has_post = 1};
    auto* corr = Place(
        kg::SinkhornCorridorPost(c(), y_t, h_t, pin_t, cin_t, fn_t, s_t, b_t, n_t, cp), {}, &temps);

    const int reps = tokens <= 32 ? 200 : (tokens <= 256 ? 80 : 20);
    const int warmup = tokens <= 32 ? 20 : 5;

    // Baseline path:
    // - T <= 16: HcPost + RunDsv4HcMix + RunDsv4HcPre (current decode/verify plan)
    // - T > 16: HcPost + Dsv4HcNormF16 + MulMat + Sinkhorn + HcPre + RmsNormMul (current prefill)
    double baseline_us = 0.0;
    if (tokens <= 16) {
      auto* post_out = Place(ggml_dsv4_hc_post(c(), y_t, h_t, pin_t, cin_t), {}, &temps);
      auto* mix_out = Place(kg::Dsv4HcMix(c(), post_out, fn_t), {}, &temps);
      auto* pre_out =
          Place(kg::Dsv4HcPre(c(), mix_out, post_out, s_t, b_t, n_t, kRmsEps, kHcEps, kIterations),
                {}, &temps);
      // Capture in CUDA Graph to mirror real decode/verify execution.
      auto cap = launch().Capture([&](LaunchContext& l) -> std::expected<void, KernelFailure> {
        if (auto r = kg::HcPost(l, post_out); !r) return r;
        if (auto r = kg::RunDsv4HcMix(l, mix_out); !r) return r;
        return kg::RunDsv4HcPre(l, pre_out);
      });
      ASSERT_TRUE(cap.has_value()) << cap.error().detail;
      baseline_us = time_fn(warmup, reps, [&]() { return launch().Launch(*cap); });
    } else {
      auto* post_out = Place(ggml_dsv4_hc_post(c(), y_t, h_t, pin_t, cin_t), {}, &temps);
      auto* flat_v = ggml_reshape_2d(c(), post_out, flat, tokens);
      TensorArena::Bind(flat_v, reinterpret_cast<std::uintptr_t>(post_out->data));
      auto* norm_flat = Place(kg::Dsv4HcNormF16(c(), flat_v, kRmsEps, GGML_TYPE_F32), {}, &temps);
      auto* mixes = Place(ggml_mul_mat(c(), fn_t, norm_flat), {}, &temps);
      auto* comb = Place(kg::Sinkhorn(c(), mixes, s_t, b_t,
                                      {.streams = 4, .iterations = kIterations, .eps = kHcEps}),
                         {}, &temps);
      auto* pre_w = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, tokens),
                          std::vector<float>(static_cast<std::size_t>(4 * tokens), 0.25F), &temps);
      auto* folded = Place(ggml_dsv4_hc_pre(c(), post_out, pre_w), {}, &temps);
      auto* rn = ggml_rms_norm(c(), folded, kRmsEps);
      TensorArena::Bind(rn, Allocate(ggml_nbytes(rn)));
      temps.push_back(rn->data);
      auto* mul = Place(ggml_mul(c(), rn, n_t), {}, &temps);
      const auto mm_path = kg::SelectMulMat(launch(), mixes);
      ASSERT_TRUE(mm_path.has_value()) << mm_path.error().detail;
      baseline_us = time_fn(warmup, reps, [&]() -> std::expected<void, KernelFailure> {
        if (auto r = kg::RunDsv4HcPostNormF16(launch(), post_out, norm_flat); !r) return r;
        if (*mm_path == kg::MulMatPath::kVector) {
          if (auto r = kg::MulMatVecF(launch(), mixes); !r) return r;
        } else if (*mm_path == kg::MulMatPath::kTensorCore) {
          if (auto r = kg::MulMatF(launch(), mixes); !r) return r;
        } else {
          if (auto r = kg::MulMatCublas(launch(), mixes); !r) return r;
        }
        if (auto r = kg::RunSinkhorn(launch(), comb); !r) return r;
        if (auto r = kg::HcPre(launch(), folded); !r) return r;
        return kg::RmsNormMul(launch(), rn, mul);
      });
    }

    auto measure_sched = [&](SinkhornCorridorSchedule sched) -> double {
      EXPECT_TRUE(kg::PlanSinkhornCorridor(launch(), corr).has_value());
      if (tokens <= 32) {
        auto cap = launch().Capture(
            [&](LaunchContext& l) { return kg::RunSinkhornCorridorWithSchedule(l, corr, sched); });
        if (!cap) return -1.0;
        return time_fn(warmup, reps, [&]() { return launch().Launch(*cap); });
      }
      return time_fn(warmup, reps,
                     [&]() { return kg::RunSinkhornCorridorWithSchedule(launch(), corr, sched); });
    };

    const double au = measure_sched(SinkhornCorridorSchedule::kAuto);
    const double s1 =
        tokens <= 256 ? measure_sched(SinkhornCorridorSchedule::kSplitKSingleFinish) : -1.0;
    const double s2 =
        tokens <= 256 ? measure_sched(SinkhornCorridorSchedule::kSplitKMultiSmFinish) : -1.0;
    const double p4 = measure_sched(SinkhornCorridorSchedule::kPrefillStrip4);
    const double p8 = measure_sched(SinkhornCorridorSchedule::kPrefillStrip8);
    const double p16 = measure_sched(SinkhornCorridorSchedule::kPrefillStrip16);

    auto fmt_us = [](double v) {
      if (v < 0.0) return std::string("-");
      char buf[32];
      std::snprintf(buf, sizeof(buf), "%.2f", v);
      return std::string(buf);
    };
    std::printf(
        "%-6lld | %-11.2f | %-10.2f | %-10s | %-10s | %-10.2f | %-10.2f | %-10.2f | %-11.2f\n",
        static_cast<long long>(tokens), baseline_us, au, fmt_us(s1).c_str(), fmt_us(s2).c_str(), p4,
        p8, p16, (au * 90.0) / 1000.0);

    FreeTemporary(temps);
  }

  EXPECT_EQ(cudaEventDestroy(ev_start), cudaSuccess);
  EXPECT_EQ(cudaEventDestroy(ev_stop), cudaSuccess);
  std::printf(
      "==================================================================================\n");
}

TEST_F(HcSinkhornGpuTest, F16IoMatchesFp64AcrossDecodeAndPrefill) {
  constexpr float kRmsEps = 1e-5F;
  constexpr float kHcEps = 1e-6F;
  constexpr int kIters = 20;

  for (const std::int64_t width : {2048, 4096}) {
    for (const std::int64_t tokens : {1, 4, 32, 256}) {
      if (width == 4096 && tokens > 32) continue;
      for (const bool has_post : {false, true}) {
        std::vector<void*> temps;
        const auto y_f32 = NormalF32(701 + static_cast<std::uint64_t>(width + tokens),
                                     static_cast<std::size_t>(width * tokens), 0.5F);
        std::vector<ggml_fp16_t> y_f16(y_f32.size());
        std::vector<float> y_quant(y_f32.size());
        for (std::size_t i = 0; i < y_f32.size(); ++i) {
          y_f16[i] = ggml_fp32_to_fp16(y_f32[i]);
          y_quant[i] = ggml_fp16_to_fp32(y_f16[i]);
        }
        const auto x_h = NormalF32(702 + static_cast<std::uint64_t>(width),
                                   static_cast<std::size_t>(width * 4 * tokens), 0.4F);
        const auto pin_h = NormalF32(703, static_cast<std::size_t>(4 * tokens), 0.3F);
        const auto cin_h = NormalF32(704, static_cast<std::size_t>(16 * tokens), 0.3F);
        const auto fn_h = NormalF32(705, static_cast<std::size_t>(width * 4 * 24), 0.05F);
        const auto sc_h = NormalF32(706, 3, 0.2F);
        const auto ba_h = NormalF32(707, 24, 0.1F);
        const auto nm_h = NormalF32(708, static_cast<std::size_t>(width), 0.8F);

        auto* x_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, width, 4, tokens), x_h, &temps);
        auto* fn_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width * 4, 24), fn_h, &temps);
        auto* sc_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), sc_h, &temps);
        auto* ba_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), ba_h, &temps);
        auto* nm_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width), nm_h, &temps);
        ggml_tensor* y_t = nullptr;
        ggml_tensor* pin_t = nullptr;
        ggml_tensor* cin_t = nullptr;
        if (has_post) {
          y_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, width, tokens), {}, &temps);
          ASSERT_EQ(cudaMemcpy(y_t->data, y_f16.data(), y_f16.size() * sizeof(ggml_fp16_t),
                               cudaMemcpyHostToDevice),
                    cudaSuccess);
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          pin_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, tokens), pin_h, &temps);
          cin_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4, 4, tokens), cin_h, &temps);
        }

        const SinkhornCorridorParams p{.rms_eps = kRmsEps,
                                       .hc_eps = kHcEps,
                                       .streams = 4,
                                       .iterations = kIters,
                                       .f16_normed = 1U};
        ggml_tensor* node = Place(
            has_post
                ? kg::SinkhornCorridorPost(c(), y_t, x_t, pin_t, cin_t, fn_t, sc_t, ba_t, nm_t, p)
                : kg::SinkhornCorridorInit(c(), x_t, fn_t, sc_t, ba_t, nm_t, p),
            {}, &temps);
        ASSERT_NE(node, nullptr);
        ASSERT_TRUE(kg::CheckSinkhornCorridor(node).has_value());
        ASSERT_TRUE(kg::PlanSinkhornCorridor(launch(), node).has_value());

        const auto layout = kg::SinkhornCorridorShape(static_cast<std::uint64_t>(width), 4,
                                                      static_cast<std::uint64_t>(tokens), has_post,
                                                      /*f16_normed=*/true);
        ASSERT_TRUE(layout.has_value());
        EXPECT_EQ(ggml_nbytes(node), layout->output_bytes);

        const auto res = kg::RunSinkhornCorridor(launch(), node);
        ASSERT_TRUE(res.has_value()) << res.error().detail;

        const auto blob = Download<std::uint8_t>(node);
        const auto* h_ptr = reinterpret_cast<const float*>(blob.data() + layout->h_off);
        const auto* normed_ptr =
            reinterpret_cast<const ggml_fp16_t*>(blob.data() + layout->normed_off);
        const auto* post_ptr = reinterpret_cast<const float*>(blob.data() + layout->post_off);
        const auto* comb_ptr = reinterpret_cast<const float*>(blob.data() + layout->comb_off);

        double normed_err_sq = 0.0;
        double normed_ref_sq = 0.0;
        double h_err_sq = 0.0;
        double h_ref_sq = 0.0;
        for (std::int64_t t = 0; t < tokens; ++t) {
          const TokenReference ref = ComputeTokenFp64(
              has_post ? y_quant.data() + t * width : nullptr, x_h.data() + t * width * 4,
              has_post ? pin_h.data() + t * 4 : nullptr, has_post ? cin_h.data() + t * 16 : nullptr,
              fn_h, sc_h, ba_h, nm_h, width, kRmsEps, kHcEps, kIters, has_post);
          if (has_post) {
            for (std::int64_t i = 0; i < width * 4; ++i) {
              const float got = h_ptr[t * width * 4 + i];
              ASSERT_TRUE(std::isfinite(got));
              const double diff = static_cast<double>(got) - ref.h_out[static_cast<std::size_t>(i)];
              h_err_sq += diff * diff;
              h_ref_sq +=
                  ref.h_out[static_cast<std::size_t>(i)] * ref.h_out[static_cast<std::size_t>(i)];
            }
          }
          for (std::int64_t d = 0; d < width; ++d) {
            const float got = ggml_fp16_to_fp32(normed_ptr[t * width + d]);
            ASSERT_TRUE(std::isfinite(got));
            const double want = ref.normed[static_cast<std::size_t>(d)];
            const double diff = static_cast<double>(got) - want;
            normed_err_sq += diff * diff;
            normed_ref_sq += want * want;
          }
          for (int s = 0; s < 4; ++s) {
            const float got = post_ptr[t * 4 + s];
            ASSERT_TRUE(std::isfinite(got));
            EXPECT_NEAR(got, ref.post[static_cast<std::size_t>(s)], 1e-4);
          }
          for (int k = 0; k < 16; ++k) {
            const float got = comb_ptr[t * 16 + k];
            ASSERT_TRUE(std::isfinite(got));
            EXPECT_NEAR(got, ref.comb[static_cast<std::size_t>(k)], 1e-4);
          }
        }
        const double normed_rel = std::sqrt(normed_err_sq / std::max(normed_ref_sq, 1e-30));
        EXPECT_LE(normed_rel, 1.5e-3) << "F16 normed rel mismatch width=" << width
                                      << " tokens=" << tokens << " has_post=" << has_post;
        if (has_post) {
          const double h_rel = std::sqrt(h_err_sq / std::max(h_ref_sq, 1e-30));
          EXPECT_LE(h_rel, 1e-5) << "F32 h_out rel mismatch width=" << width
                                 << " tokens=" << tokens;
        }
        FreeTemporary(temps);
      }
    }
  }
}

TEST_F(HcSinkhornGpuTest, F16IoDecodeGraphReplayAndBitExactC1ToC4) {
  constexpr float kRmsEps = 1e-5F;
  constexpr float kHcEps = 1e-6F;
  constexpr int kIters = 20;

  for (const std::int64_t width : {2048, 4096}) {
    for (const bool f16_normed : {false, true}) {
      const auto y_all = NormalF32(801, static_cast<std::size_t>(width * 4), 0.5F);
      std::vector<ggml_fp16_t> y_f16(y_all.size());
      std::vector<float> y_quant_f32(y_all.size());
      for (std::size_t i = 0; i < y_all.size(); ++i) {
        y_f16[i] = ggml_fp32_to_fp16(y_all[i]);
        y_quant_f32[i] = ggml_fp16_to_fp32(y_f16[i]);
      }
      const auto x_all = NormalF32(802, static_cast<std::size_t>(width * 4 * 4), 0.4F);
      const auto pin_all = NormalF32(803, 4 * 4, 0.3F);
      const auto cin_all = NormalF32(804, 16 * 4, 0.3F);
      const auto fn_h = NormalF32(805, static_cast<std::size_t>(width * 4 * 24), 0.05F);
      const auto sc_h = NormalF32(806, 3, 0.2F);
      const auto ba_h = NormalF32(807, 24, 0.1F);
      const auto nm_h = NormalF32(808, static_cast<std::size_t>(width), 0.8F);

      const TokenReference ref0 = ComputeTokenFp64(
          f16_normed ? y_quant_f32.data() : y_all.data(), x_all.data(), pin_all.data(),
          cin_all.data(), fn_h, sc_h, ba_h, nm_h, width, kRmsEps, kHcEps, kIters, true);

      std::vector<float> c1_h0;
      std::vector<std::uint8_t> c1_norm0;
      std::vector<float> c1_post0;
      std::vector<float> c1_comb0;

      for (const std::int64_t tokens : {1, 2, 3, 4}) {
        std::vector<void*> temps;
        auto* fn_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width * 4, 24), fn_h, &temps);
        auto* sc_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), sc_h, &temps);
        auto* ba_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), ba_h, &temps);
        auto* nm_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width), nm_h, &temps);

        // Make token 0 identical across C1..C4 to test D-092 bit-exact row invariance.
        std::vector<float> x_tok(x_all.begin(), x_all.begin() + (width * 4 * tokens));
        std::vector<float> pin_tok(pin_all.begin(), pin_all.begin() + (4 * tokens));
        std::vector<float> cin_tok(cin_all.begin(), cin_all.begin() + (16 * tokens));
        ggml_tensor* y_t = nullptr;
        auto* const raw_stream = static_cast<cudaStream_t>(launch().native_stream().handle);
        if (f16_normed) {
          y_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, width, tokens), {}, &temps);
          ASSERT_EQ(cudaMemcpyAsync(y_t->data, y_f16.data(),
                                    static_cast<std::size_t>(width * tokens) * sizeof(ggml_fp16_t),
                                    cudaMemcpyHostToDevice, raw_stream),
                    cudaSuccess);
        } else {
          std::vector<float> y_tok(y_all.begin(), y_all.begin() + (width * tokens));
          y_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, tokens), y_tok, &temps);
        }
        auto* x_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, width, 4, tokens), x_tok, &temps);
        auto* pin_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, tokens), pin_tok, &temps);
        auto* cin_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4, 4, tokens), cin_tok, &temps);

        const SinkhornCorridorParams p{.rms_eps = kRmsEps,
                                       .hc_eps = kHcEps,
                                       .streams = 4,
                                       .iterations = kIters,
                                       .f16_normed = f16_normed ? 1U : 0U};
        ggml_tensor* node_graph =
            Place(kg::SinkhornCorridorPost(c(), y_t, x_t, pin_t, cin_t, fn_t, sc_t, ba_t, nm_t, p),
                  {}, &temps);
        ggml_tensor* node_eager =
            Place(kg::SinkhornCorridorPost(c(), y_t, x_t, pin_t, cin_t, fn_t, sc_t, ba_t, nm_t, p),
                  {}, &temps);
        ASSERT_NE(node_graph, nullptr);
        ASSERT_NE(node_eager, nullptr);

        ASSERT_TRUE(kg::PlanSinkhornCorridor(launch(), node_graph).has_value());
        auto cap = launch().Capture([&](LaunchContext& l) {
          return kg::RunSinkhornCorridorWithSchedule(l, node_graph,
                                                     SinkhornCorridorSchedule::kAuto);
        });
        ASSERT_TRUE(cap.has_value()) << cap.error().detail;

        std::vector<std::uint8_t> replay0;
        for (int replay = 0; replay < 3; ++replay) {
          ASSERT_EQ(cudaMemsetAsync(node_graph->data, 0xA5, ggml_nbytes(node_graph), raw_stream),
                    cudaSuccess);
          ASSERT_TRUE(launch().Launch(*cap).has_value());
          const auto got = Download<std::uint8_t>(node_graph);
          if (replay == 0) {
            replay0 = got;
          } else {
            EXPECT_EQ(std::memcmp(got.data(), replay0.data(), replay0.size()), 0)
                << "graph replay " << replay << " mismatch width=" << width << " tokens=" << tokens
                << " f16=" << f16_normed;
          }
        }

        // Bit-exact against eager execution of the same kAuto path.
        ASSERT_EQ(cudaMemsetAsync(node_eager->data, 0xA5, ggml_nbytes(node_eager), raw_stream),
                  cudaSuccess);
        ASSERT_TRUE(kg::RunSinkhornCorridor(launch(), node_eager).has_value());
        const auto ref_eager = Download<std::uint8_t>(node_eager);
        EXPECT_EQ(std::memcmp(replay0.data(), ref_eager.data(), replay0.size()), 0)
            << "graph vs eager mismatch width=" << width << " tokens=" << tokens
            << " f16=" << f16_normed;

        // D-092 row-invariance on token 0 across C1..C4 and numerical check vs FP64 reference.
        const auto layout =
            kg::SinkhornCorridorShape(static_cast<std::uint64_t>(width), 4,
                                      static_cast<std::uint64_t>(tokens), true, f16_normed)
                .value();
        const std::size_t norm_elem_bytes = f16_normed ? sizeof(ggml_fp16_t) : sizeof(float);
        const std::size_t h_slice = static_cast<std::size_t>(width * 4) * sizeof(float);
        const std::size_t norm_slice = static_cast<std::size_t>(width) * norm_elem_bytes;
        const std::size_t post_slice = 4U * sizeof(float);
        const std::size_t comb_slice = 16U * sizeof(float);

        const auto* h_ptr = reinterpret_cast<const float*>(replay0.data() + layout.h_off);
        const auto* post_ptr = reinterpret_cast<const float*>(replay0.data() + layout.post_off);
        const auto* comb_ptr = reinterpret_cast<const float*>(replay0.data() + layout.comb_off);
        for (std::size_t i = 0; i < static_cast<std::size_t>(width * 4); ++i) {
          ASSERT_NEAR(h_ptr[i], static_cast<float>(ref0.h_out[i]), 1e-4F);
        }
        for (std::size_t i = 0; i < 4; ++i) {
          ASSERT_NEAR(post_ptr[i], static_cast<float>(ref0.post[i]), 1e-4F);
        }
        for (std::size_t i = 0; i < 16; ++i) {
          ASSERT_NEAR(comb_ptr[i], static_cast<float>(ref0.comb[i]), 1e-4F);
        }
        if (f16_normed) {
          const auto* n_ptr =
              reinterpret_cast<const ggml_fp16_t*>(replay0.data() + layout.normed_off);
          for (std::size_t i = 0; i < static_cast<std::size_t>(width); ++i) {
            ASSERT_NEAR(ggml_fp16_to_fp32(n_ptr[i]), static_cast<float>(ref0.normed[i]), 1.5e-2F);
          }
        } else {
          const auto* n_ptr = reinterpret_cast<const float*>(replay0.data() + layout.normed_off);
          for (std::size_t i = 0; i < static_cast<std::size_t>(width); ++i) {
            ASSERT_NEAR(n_ptr[i], static_cast<float>(ref0.normed[i]), 1e-4F);
          }
        }

        if (tokens == 1) {
          c1_h0.assign(h_ptr, h_ptr + width * 4);
          c1_norm0.assign(replay0.data() + layout.normed_off,
                          replay0.data() + layout.normed_off + norm_slice);
          c1_post0.assign(post_ptr, post_ptr + 4);
          c1_comb0.assign(comb_ptr, comb_ptr + 16);
        } else {
          EXPECT_EQ(std::memcmp(replay0.data() + layout.h_off, c1_h0.data(), h_slice), 0);
          EXPECT_EQ(std::memcmp(replay0.data() + layout.normed_off, c1_norm0.data(), norm_slice),
                    0);
          EXPECT_EQ(std::memcmp(replay0.data() + layout.post_off, c1_post0.data(), post_slice), 0);
          EXPECT_EQ(std::memcmp(replay0.data() + layout.comb_off, c1_comb0.data(), comb_slice), 0);
        }
        FreeTemporary(temps);
      }
    }
  }
}

TEST_F(HcSinkhornGpuTest, BenchmarkW3EF16IoDecodeAndPrefill) {
  constexpr std::int64_t kWidth = 2048;
  constexpr float kRmsEps = 1e-5F;
  constexpr float kHcEps = 1e-6F;
  constexpr int kIters = 20;

  cudaStream_t raw_stream = static_cast<cudaStream_t>(launch().native_stream().handle);
  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_stop = nullptr;
  ASSERT_EQ(cudaEventCreate(&ev_start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&ev_stop), cudaSuccess);

  std::printf("\n=== W3-E SinkhornCorridor Microbenchmark (W=%lld) ===\n",
              static_cast<long long>(kWidth));

  for (const std::int64_t tokens : {1, 2, 4}) {
    std::vector<void*> temps;
    const auto y_h = NormalF32(901, static_cast<std::size_t>(kWidth * tokens), 0.5F);
    const auto x_h = NormalF32(902, static_cast<std::size_t>(kWidth * 4 * tokens), 0.4F);
    const auto pin_h = NormalF32(903, static_cast<std::size_t>(4 * tokens), 0.3F);
    const auto cin_h = NormalF32(904, static_cast<std::size_t>(16 * tokens), 0.3F);
    const auto fn_h = NormalF32(905, static_cast<std::size_t>(kWidth * 4 * 24), 0.05F);
    const auto sc_h = NormalF32(906, 3, 0.2F);
    const auto ba_h = NormalF32(907, 24, 0.1F);
    const auto nm_h = NormalF32(908, static_cast<std::size_t>(kWidth), 0.8F);

    auto* y_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, tokens), y_h, &temps);
    auto* x_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, 4, tokens), x_h, &temps);
    auto* pin_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, tokens), pin_h, &temps);
    auto* cin_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4, 4, tokens), cin_h, &temps);
    auto* fn_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth * 4, 24), fn_h, &temps);
    auto* sc_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), sc_h, &temps);
    auto* ba_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), ba_h, &temps);
    auto* nm_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kWidth), nm_h, &temps);

    const SinkhornCorridorParams p{
        .rms_eps = kRmsEps, .hc_eps = kHcEps, .streams = 4, .iterations = kIters};
    auto* node =
        Place(kg::SinkhornCorridorPost(c(), y_t, x_t, pin_t, cin_t, fn_t, sc_t, ba_t, nm_t, p), {},
              &temps);
    ASSERT_TRUE(kg::PlanSinkhornCorridor(launch(), node).has_value());

    auto time_sched = [&](SinkhornCorridorSchedule sched) -> double {
      auto cap = launch().Capture(
          [&](LaunchContext& l) { return kg::RunSinkhornCorridorWithSchedule(l, node, sched); });
      EXPECT_TRUE(cap.has_value());
      for (int i = 0; i < 10; ++i) EXPECT_TRUE(launch().Launch(*cap).has_value());
      EXPECT_TRUE(Finish());
      constexpr int kItersBench = 200;
      EXPECT_EQ(cudaEventRecord(ev_start, raw_stream), cudaSuccess);
      for (int i = 0; i < kItersBench; ++i) EXPECT_TRUE(launch().Launch(*cap).has_value());
      EXPECT_EQ(cudaEventRecord(ev_stop, raw_stream), cudaSuccess);
      EXPECT_TRUE(Finish());
      float ms = 0.0F;
      EXPECT_EQ(cudaEventElapsedTime(&ms, ev_start, ev_stop), cudaSuccess);
      return static_cast<double>(ms) * 1000.0 / kItersBench;
    };

    const double us_single = time_sched(SinkhornCorridorSchedule::kSplitKSingleFinish);
    const double us_multi = time_sched(SinkhornCorridorSchedule::kSplitKMultiSmFinish);
    std::printf("Decode T=%lld: single_finish=%.2f us, multi_finish=%.2f us (ratio=%.2fx)\n",
                static_cast<long long>(tokens), us_single, us_multi,
                us_multi / std::max(us_single, 1e-6));
    FreeTemporary(temps);
  }

  for (const std::int64_t tokens : {4096, 8192}) {
    std::vector<void*> temps;
    const auto y_f32 = NormalF32(951, static_cast<std::size_t>(kWidth * tokens), 0.5F);
    std::vector<ggml_fp16_t> y_f16(y_f32.size());
    for (std::size_t i = 0; i < y_f32.size(); ++i) y_f16[i] = ggml_fp32_to_fp16(y_f32[i]);
    const auto x_h = NormalF32(952, static_cast<std::size_t>(kWidth * 4 * tokens), 0.4F);
    const auto pin_h = NormalF32(953, static_cast<std::size_t>(4 * tokens), 0.3F);
    const auto cin_h = NormalF32(954, static_cast<std::size_t>(16 * tokens), 0.3F);
    const auto fn_h = NormalF32(955, static_cast<std::size_t>(kWidth * 4 * 24), 0.05F);
    const auto sc_h = NormalF32(956, 3, 0.2F);
    const auto ba_h = NormalF32(957, 24, 0.1F);
    const auto nm_h = NormalF32(958, static_cast<std::size_t>(kWidth), 0.8F);

    auto* yf32_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, tokens), y_f32, &temps);
    auto* yf16_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kWidth, tokens), {}, &temps);
    ASSERT_EQ(cudaMemcpyAsync(yf16_t->data, y_f16.data(), y_f16.size() * sizeof(ggml_fp16_t),
                              cudaMemcpyHostToDevice, raw_stream),
              cudaSuccess);
    auto* x_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kWidth, 4, tokens), x_h, &temps);
    auto* pin_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, tokens), pin_h, &temps);
    auto* cin_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4, 4, tokens), cin_h, &temps);
    auto* fn_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth * 4, 24), fn_h, &temps);
    auto* sc_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), sc_h, &temps);
    auto* ba_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), ba_h, &temps);
    auto* nm_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kWidth), nm_h, &temps);

    const SinkhornCorridorParams p_f32{
        .rms_eps = kRmsEps, .hc_eps = kHcEps, .streams = 4, .iterations = kIters, .f16_normed = 0};
    const SinkhornCorridorParams p_f16{
        .rms_eps = kRmsEps, .hc_eps = kHcEps, .streams = 4, .iterations = kIters, .f16_normed = 1};
    auto* node_f32 = Place(
        kg::SinkhornCorridorPost(c(), yf32_t, x_t, pin_t, cin_t, fn_t, sc_t, ba_t, nm_t, p_f32), {},
        &temps);
    auto* node_f16 = Place(
        kg::SinkhornCorridorPost(c(), yf16_t, x_t, pin_t, cin_t, fn_t, sc_t, ba_t, nm_t, p_f16), {},
        &temps);

    auto time_node = [&](ggml_tensor* n) -> double {
      EXPECT_TRUE(kg::PlanSinkhornCorridor(launch(), n).has_value());
      for (int i = 0; i < 5; ++i) EXPECT_TRUE(kg::RunSinkhornCorridor(launch(), n).has_value());
      EXPECT_TRUE(Finish());
      constexpr int kItersBench = 30;
      EXPECT_EQ(cudaEventRecord(ev_start, raw_stream), cudaSuccess);
      for (int i = 0; i < kItersBench; ++i)
        EXPECT_TRUE(kg::RunSinkhornCorridor(launch(), n).has_value());
      EXPECT_EQ(cudaEventRecord(ev_stop, raw_stream), cudaSuccess);
      EXPECT_TRUE(Finish());
      float ms = 0.0F;
      EXPECT_EQ(cudaEventElapsedTime(&ms, ev_start, ev_stop), cudaSuccess);
      return static_cast<double>(ms) * 1000.0 / kItersBench;
    };

    const double us_f32 = time_node(node_f32);
    const double us_f16 = time_node(node_f16);
    std::printf("Prefill T=%lld: F32-IO=%.2f us, F16-IO=%.2f us (ratio=%.2fx)\n",
                static_cast<long long>(tokens), us_f32, us_f16, us_f32 / std::max(us_f16, 1e-6));
    FreeTemporary(temps);
  }

  EXPECT_EQ(cudaEventDestroy(ev_start), cudaSuccess);
  EXPECT_EQ(cudaEventDestroy(ev_stop), cudaSuccess);
  std::printf("=========================================================\n");
}

TEST_F(HcSinkhornGpuTest, DualNormedMatchesF32AndF16BitExactAcrossDecodeAndPrefill) {
  constexpr float kRmsEps = 1e-5F;
  constexpr float kHcEps = 1e-6F;
  constexpr int kIters = 10;

  for (const std::int64_t width : {386, 4096}) {
    for (const std::int64_t tokens : {1, 4, 65}) {
      for (const bool has_post : {false, true}) {
        SCOPED_TRACE(std::format("width={} tokens={} has_post={}", width, tokens, has_post));
        std::vector<void*> temps;
        const auto x_h = NormalF32(961, static_cast<std::size_t>(width * 4 * tokens), 0.5F);
        const auto fn_h = NormalF32(962, static_cast<std::size_t>(width * 4 * 24), 0.05F);
        const auto sc_h = NormalF32(963, 3, 0.2F);
        const auto ba_h = NormalF32(964, 24, 0.1F);
        const auto nm_h = NormalF32(965, static_cast<std::size_t>(width), 0.8F);
        auto* x_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, width, 4, tokens), x_h, &temps);
        auto* fn_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width * 4, 24), fn_h, &temps);
        auto* sc_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), sc_h, &temps);
        auto* ba_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), ba_h, &temps);
        auto* nm_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, width), nm_h, &temps);

        ggml_tensor* y_t = nullptr;
        ggml_tensor* pin_t = nullptr;
        ggml_tensor* cin_t = nullptr;
        if (has_post) {
          const auto y_f32 = NormalF32(966, static_cast<std::size_t>(width * tokens), 0.5F);
          std::vector<ggml_fp16_t> y_f16(y_f32.size());
          for (std::size_t i = 0; i < y_f32.size(); ++i) y_f16[i] = ggml_fp32_to_fp16(y_f32[i]);
          y_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, width, tokens), {}, &temps);
          ASSERT_EQ(cudaMemcpyAsync(y_t->data, y_f16.data(), y_f16.size() * sizeof(ggml_fp16_t),
                                    cudaMemcpyHostToDevice,
                                    static_cast<cudaStream_t>(launch().native_stream().handle)),
                    cudaSuccess);
          pin_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, tokens),
                        NormalF32(967, static_cast<std::size_t>(4 * tokens), 0.3F), &temps);
          cin_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4, 4, tokens),
                        NormalF32(968, static_cast<std::size_t>(16 * tokens), 0.3F), &temps);
        }

        const auto make_node = [&](std::uint32_t mode) {
          const SinkhornCorridorParams p{.rms_eps = kRmsEps,
                                         .hc_eps = kHcEps,
                                         .streams = 4,
                                         .iterations = kIters,
                                         .f16_normed = mode};
          return Place(has_post ? kg::SinkhornCorridorPost(c(), y_t, x_t, pin_t, cin_t, fn_t, sc_t,
                                                           ba_t, nm_t, p)
                                : kg::SinkhornCorridorInit(c(), x_t, fn_t, sc_t, ba_t, nm_t, p),
                       {}, &temps);
        };
        ggml_tensor* node_f32 = make_node(0U);
        ggml_tensor* node_f16 = make_node(1U);
        ggml_tensor* node_dual = make_node(2U);
        ASSERT_NE(node_f32, nullptr);
        ASSERT_NE(node_f16, nullptr);
        ASSERT_NE(node_dual, nullptr);

        for (ggml_tensor* n : {node_f32, node_f16, node_dual}) {
          ASSERT_TRUE(kg::CheckSinkhornCorridor(n).has_value());
          ASSERT_TRUE(kg::PlanSinkhornCorridor(launch(), n).has_value());
          ASSERT_TRUE(kg::RunSinkhornCorridor(launch(), n).has_value());
        }

        const auto ref_f32 = Download<std::uint8_t>(node_f32);
        const auto ref_f16 = Download<std::uint8_t>(node_f16);
        const auto got_dual = Download<std::uint8_t>(node_dual);

        const auto l_f32_opt =
            kg::SinkhornCorridorShape(static_cast<std::uint64_t>(width), 4,
                                      static_cast<std::uint64_t>(tokens), has_post, false, false);
        const auto l_f16_opt =
            kg::SinkhornCorridorShape(static_cast<std::uint64_t>(width), 4,
                                      static_cast<std::uint64_t>(tokens), has_post, true, false);
        const auto l_dual_opt =
            kg::SinkhornCorridorShape(static_cast<std::uint64_t>(width), 4,
                                      static_cast<std::uint64_t>(tokens), has_post, false, true);
        if (!l_f32_opt.has_value() || !l_f16_opt.has_value() || !l_dual_opt.has_value()) {
          ADD_FAILURE() << "missing SinkhornCorridorShape";
          return;
        }
        const auto& l_f32 = *l_f32_opt;
        const auto& l_f16 = *l_f16_opt;
        const auto& l_dual = *l_dual_opt;
        const auto elems = static_cast<std::size_t>(width * tokens);
        if (has_post) {
          EXPECT_EQ(std::memcmp(got_dual.data() + l_dual.h_off, ref_f32.data() + l_f32.h_off,
                                elems * 4 * sizeof(float)),
                    0);
        }
        EXPECT_EQ(std::memcmp(got_dual.data() + l_dual.normed_off,
                              ref_f32.data() + l_f32.normed_off, elems * sizeof(float)),
                  0);
        EXPECT_EQ(std::memcmp(got_dual.data() + l_dual.normed_f16_off,
                              ref_f16.data() + l_f16.normed_off, elems * sizeof(ggml_fp16_t)),
                  0);
        EXPECT_EQ(std::memcmp(got_dual.data() + l_dual.post_off, ref_f32.data() + l_f32.post_off,
                              static_cast<std::size_t>(4 * tokens) * sizeof(float)),
                  0);
        EXPECT_EQ(std::memcmp(got_dual.data() + l_dual.comb_off, ref_f32.data() + l_f32.comb_off,
                              static_cast<std::size_t>(16 * tokens) * sizeof(float)),
                  0);
        FreeTemporary(temps);
      }
    }
  }
}

TEST_F(HcSinkhornGpuTest, PostCorridorNinthSourceYAddMatchesSummedYReference) {
  constexpr float kRmsEps = 1e-5F;
  constexpr float kHcEps = 1e-6F;
  constexpr int kIters = 10;

  for (const std::int64_t kW : {386, 4096}) {
    for (const std::int64_t tokens : {1, 65}) {
      for (const bool y0_f16 : {false, true}) {
        for (const bool y1_f16 : {false, true}) {
          SCOPED_TRACE(
              std::format("kW={} tokens={} y0_f16={} y1_f16={}", kW, tokens, y0_f16, y1_f16));
          std::vector<void*> temps;
          const auto y0_h = NormalF32(1011, static_cast<std::size_t>(kW * tokens), 0.5F);
          const auto y1_h = NormalF32(1012, static_cast<std::size_t>(kW * tokens), 0.5F);
          const auto x_h = NormalF32(1013, static_cast<std::size_t>(kW * 4 * tokens), 0.5F);
          const auto fn_h = NormalF32(1014, static_cast<std::size_t>(kW * 4 * 24), 0.05F);
          const auto sc_h = NormalF32(1015, 3, 0.2F);
          const auto ba_h = NormalF32(1016, 24, 0.1F);
          const auto nm_h = NormalF32(1017, static_cast<std::size_t>(kW), 0.8F);
          const auto pin_h = NormalF32(1018, static_cast<std::size_t>(4 * tokens), 0.3F);
          const auto cin_h = NormalF32(1019, static_cast<std::size_t>(16 * tokens), 0.3F);

          auto upload_y = [&](const std::vector<float>& vals, bool as_f16) -> ggml_tensor* {
            if (!as_f16)
              return Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, tokens), vals, &temps);
            std::vector<ggml_fp16_t> h16(vals.size());
            for (std::size_t i = 0; i < vals.size(); ++i) h16[i] = ggml_fp32_to_fp16(vals[i]);
            ggml_tensor* t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kW, tokens), {}, &temps);
            EXPECT_EQ(cudaMemcpyAsync(t->data, h16.data(), h16.size() * sizeof(ggml_fp16_t),
                                      cudaMemcpyHostToDevice,
                                      static_cast<cudaStream_t>(launch().native_stream().handle)),
                      cudaSuccess);
            return t;
          };

          std::vector<float> y_sum_h(y0_h.size());
          for (std::size_t i = 0; i < y0_h.size(); ++i) {
            const float a = y0_f16 ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(y0_h[i])) : y0_h[i];
            const float b_val = y1_f16 ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(y1_h[i])) : y1_h[i];
            y_sum_h[i] = a + b_val;
          }
          ggml_tensor* y0_t = upload_y(y0_h, y0_f16);
          ggml_tensor* y1_t = upload_y(y1_h, y1_f16);
          ggml_tensor* y_sum_t =
              Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, tokens), y_sum_h, &temps);
          ggml_tensor* x_t =
              Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kW, 4, tokens), x_h, &temps);
          ggml_tensor* pin_t =
              Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, tokens), pin_h, &temps);
          ggml_tensor* cin_t =
              Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4, 4, tokens), cin_h, &temps);
          ggml_tensor* fn_t =
              Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW * 4, 24), fn_h, &temps);
          ggml_tensor* sc_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), sc_h, &temps);
          ggml_tensor* ba_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), ba_h, &temps);
          ggml_tensor* nm_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kW), nm_h, &temps);

          const SinkhornCorridorParams p{.rms_eps = kRmsEps,
                                         .hc_eps = kHcEps,
                                         .streams = 4,
                                         .iterations = kIters,
                                         .f16_normed = 2U};
          ggml_tensor* ref = Place(
              kg::SinkhornCorridorPost(c(), y_sum_t, x_t, pin_t, cin_t, fn_t, sc_t, ba_t, nm_t, p),
              {}, &temps);
          ggml_tensor* got = Place(kg::SinkhornCorridorPost(c(), y0_t, x_t, pin_t, cin_t, fn_t,
                                                            sc_t, ba_t, nm_t, p, y1_t),
                                   {}, &temps);
          ASSERT_NE(ref, nullptr);
          ASSERT_NE(got, nullptr);
          ASSERT_TRUE(kg::CheckSinkhornCorridor(ref).has_value());
          ASSERT_TRUE(kg::CheckSinkhornCorridor(got).has_value());
          ASSERT_TRUE(kg::RunSinkhornCorridor(launch(), ref).has_value());
          ASSERT_TRUE(kg::RunSinkhornCorridor(launch(), got).has_value());

          const auto ref_bytes = Download<std::uint8_t>(ref);
          const auto got_bytes = Download<std::uint8_t>(got);
          ASSERT_EQ(ref_bytes.size(), got_bytes.size());
          const auto layout_opt =
              kg::SinkhornCorridorShape(static_cast<std::uint64_t>(kW), 4,
                                        static_cast<std::uint64_t>(tokens), true, false, true);
          if (!layout_opt.has_value()) {
            ADD_FAILURE() << "missing SinkhornCorridorShape";
            return;
          }
          const auto& layout = *layout_opt;
          const auto elems = static_cast<std::size_t>(kW * tokens);
          EXPECT_EQ(std::memcmp(got_bytes.data() + layout.h_off, ref_bytes.data() + layout.h_off,
                                elems * 4 * sizeof(float)),
                    0);
          EXPECT_EQ(std::memcmp(got_bytes.data() + layout.normed_off,
                                ref_bytes.data() + layout.normed_off, elems * sizeof(float)),
                    0);
          EXPECT_EQ(
              std::memcmp(got_bytes.data() + layout.normed_f16_off,
                          ref_bytes.data() + layout.normed_f16_off, elems * sizeof(ggml_fp16_t)),
              0);
          EXPECT_EQ(
              std::memcmp(got_bytes.data() + layout.post_off, ref_bytes.data() + layout.post_off,
                          static_cast<std::size_t>(4 * tokens) * sizeof(float)),
              0);
          EXPECT_EQ(
              std::memcmp(got_bytes.data() + layout.comb_off, ref_bytes.data() + layout.comb_off,
                          static_cast<std::size_t>(16 * tokens) * sizeof(float)),
              0);
          FreeTemporary(temps);
        }
      }
    }
  }
}

TEST_F(HcSinkhornGpuTest, BenchmarkDecodeColdAndPrefill8K) {
  constexpr std::int64_t kW = 4096;
  constexpr std::int64_t kFlat = kW * 4;
  constexpr int kIterations = 20;
  constexpr float kRmsEps = 1e-5F;
  constexpr float kHcEps = 1e-6F;

  cudaStream_t raw_stream = static_cast<cudaStream_t>(launch().native_stream().handle);
  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_stop = nullptr;
  ASSERT_EQ(cudaEventCreate(&ev_start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&ev_stop), cudaSuccess);

  // 1) Cold-L2 decode (T=1) rotating across 48 fn weight buffers (~36 MiB BF16 / ~72 MiB F32 > L2).
  for (const ggml_type fn_type : {GGML_TYPE_BF16, GGML_TYPE_F32}) {
    auto next_arena = TensorArena::Create(4096);
    ASSERT_TRUE(next_arena.has_value());
    arena_ = std::make_unique<TensorArena>(std::move(*next_arena));
    std::vector<void*> temps;
    constexpr int kRing = 48;
    const auto y_h = NormalF32(201, kW, 0.5F);
    const auto h_h = NormalF32(202, kFlat, 0.5F);
    const auto pin_h = NormalF32(203, 4, 0.5F);
    const auto cin_h = NormalF32(204, 16, 0.25F);
    const auto fn_h = NormalF32(205, kFlat * 24, 0.02F);
    const std::vector<float> s_h = {0.7F, 1.3F, 0.9F};
    const auto b_h = NormalF32(206, 24, 0.3F);
    const auto n_h = NormalF32(207, kW, 0.4F);

    auto* y_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, 1), y_h, &temps);
    auto* h_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kW, 4, 1), h_h, &temps);
    auto* pin_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, 1), pin_h, &temps);
    auto* cin_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4, 4, 1), cin_h, &temps);
    auto* s_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), s_h, &temps);
    auto* b_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), b_h, &temps);
    auto* n_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kW), n_h, &temps);

    std::vector<ggml_bf16_t> fn_bf16;
    if (fn_type == GGML_TYPE_BF16) {
      fn_bf16.resize(fn_h.size());
      for (std::size_t i = 0; i < fn_h.size(); ++i) fn_bf16[i] = ggml_fp32_to_bf16(fn_h[i]);
    }
    const SinkhornCorridorParams cp{.rms_eps = kRmsEps,
                                    .hc_eps = kHcEps,
                                    .streams = 4,
                                    .iterations = kIterations,
                                    .has_post = 1};
    std::vector<ggml_tensor*> nodes(kRing);
    for (int r = 0; r < kRing; ++r) {
      ggml_tensor* fn_t =
          (fn_type == GGML_TYPE_BF16)
              ? Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kFlat, 24), fn_bf16, &temps)
              : Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kFlat, 24), fn_h, &temps);
      nodes[static_cast<std::size_t>(r)] =
          Place(kg::SinkhornCorridorPost(c(), y_t, h_t, pin_t, cin_t, fn_t, s_t, b_t, n_t, cp), {},
                &temps);
    }
    for (int i = 0; i < kRing; ++i) {
      ASSERT_TRUE(kg::RunSinkhornCorridorWithSchedule(launch(), nodes[static_cast<std::size_t>(i)],
                                                      SinkhornCorridorSchedule::kSplitKSingleFinish)
                      .has_value());
    }
    ASSERT_TRUE(Finish());
    constexpr int kReps = 96;
    ASSERT_EQ(cudaEventRecord(ev_start, raw_stream), cudaSuccess);
    for (int i = 0; i < kReps; ++i) {
      ASSERT_TRUE(kg::RunSinkhornCorridorWithSchedule(launch(),
                                                      nodes[static_cast<std::size_t>(i % kRing)],
                                                      SinkhornCorridorSchedule::kSplitKSingleFinish)
                      .has_value());
    }
    ASSERT_EQ(cudaEventRecord(ev_stop, raw_stream), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(ev_stop), cudaSuccess);
    float ms = 0.0F;
    ASSERT_EQ(cudaEventElapsedTime(&ms, ev_start, ev_stop), cudaSuccess);
    const double us = (static_cast<double>(ms) * 1000.0) / static_cast<double>(kReps);
    std::printf("Bench COLD CorridorDecode W=4096 T=1 %-4s : %6.2f us/call (90x = %.3f ms)\n",
                fn_type == GGML_TYPE_BF16 ? "BF16" : "F32", us, us * 0.090);
    FreeTemporary(temps);
  }

  // 2) Prefill T=4096 and T=8192 (BF16 and F32 fn, F32 y/h): Auto (reg-resident) vs Strip4.
  for (const ggml_type fn_type : {GGML_TYPE_BF16, GGML_TYPE_F32}) {
    for (const std::int64_t tokens : {4096, 8192}) {
      auto next_arena = TensorArena::Create(4096);
      ASSERT_TRUE(next_arena.has_value());
      arena_ = std::make_unique<TensorArena>(std::move(*next_arena));
      std::vector<void*> temps;
      const auto y_h = NormalF32(301, static_cast<std::size_t>(kW * tokens), 0.5F);
      const auto h_h = NormalF32(302, static_cast<std::size_t>(kFlat * tokens), 0.5F);
      const auto pin_h = NormalF32(303, static_cast<std::size_t>(4 * tokens), 0.5F);
      const auto cin_h = NormalF32(304, static_cast<std::size_t>(16 * tokens), 0.25F);
      const auto fn_h = NormalF32(305, static_cast<std::size_t>(kFlat * 24), 0.02F);
      std::vector<ggml_bf16_t> fn_bf16;
      if (fn_type == GGML_TYPE_BF16) {
        fn_bf16.resize(fn_h.size());
        for (std::size_t i = 0; i < fn_h.size(); ++i) fn_bf16[i] = ggml_fp32_to_bf16(fn_h[i]);
      }
      const std::vector<float> s_h = {0.7F, 1.3F, 0.9F};
      const auto b_h = NormalF32(306, 24, 0.3F);
      const auto n_h = NormalF32(307, kW, 0.4F);

      auto* y_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, tokens), y_h, &temps);
      auto* h_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kW, 4, tokens), h_h, &temps);
      auto* pin_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, tokens), pin_h, &temps);
      auto* cin_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4, 4, tokens), cin_h, &temps);
      ggml_tensor* fn_t =
          (fn_type == GGML_TYPE_BF16)
              ? Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kFlat, 24), fn_bf16, &temps)
              : Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kFlat, 24), fn_h, &temps);
      auto* s_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), s_h, &temps);
      auto* b_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), b_h, &temps);
      auto* n_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kW), n_h, &temps);
      const SinkhornCorridorParams cp{.rms_eps = kRmsEps,
                                      .hc_eps = kHcEps,
                                      .streams = 4,
                                      .iterations = kIterations,
                                      .has_post = 1};
      auto* corr =
          Place(kg::SinkhornCorridorPost(c(), y_t, h_t, pin_t, cin_t, fn_t, s_t, b_t, n_t, cp), {},
                &temps);

      // Verify numerical parity (<= 1e-5) between Auto (reg-resident) and Strip4 (general).
      ASSERT_TRUE(kg::RunSinkhornCorridorWithSchedule(launch(), corr,
                                                      SinkhornCorridorSchedule::kPrefillStrip4)
                      .has_value());
      ASSERT_TRUE(Finish());
      const std::size_t out_floats = ggml_nbytes(corr) / sizeof(float);
      std::vector<float> ref_out(out_floats);
      ASSERT_EQ(cudaMemcpy(ref_out.data(), corr->data, ggml_nbytes(corr), cudaMemcpyDeviceToHost),
                cudaSuccess);
      ASSERT_TRUE(
          kg::RunSinkhornCorridorWithSchedule(launch(), corr, SinkhornCorridorSchedule::kAuto)
              .has_value());
      ASSERT_TRUE(Finish());
      std::vector<float> auto_out(out_floats);
      ASSERT_EQ(cudaMemcpy(auto_out.data(), corr->data, ggml_nbytes(corr), cudaMemcpyDeviceToHost),
                cudaSuccess);
      float max_abs = 0.0F;
      for (std::size_t i = 0; i < out_floats; ++i) {
        max_abs = std::max(max_abs, std::fabs(auto_out[i] - ref_out[i]));
      }
      EXPECT_LE(max_abs, 1e-5F) << "T=" << tokens << " fn_type=" << fn_type;

      auto time_sched = [&](SinkhornCorridorSchedule sched) {
        for (int i = 0; i < 3; ++i) {
          EXPECT_TRUE(kg::RunSinkhornCorridorWithSchedule(launch(), corr, sched).has_value());
        }
        EXPECT_TRUE(Finish());
        constexpr int kReps = 10;
        EXPECT_EQ(cudaEventRecord(ev_start, raw_stream), cudaSuccess);
        for (int i = 0; i < kReps; ++i) {
          EXPECT_TRUE(kg::RunSinkhornCorridorWithSchedule(launch(), corr, sched).has_value());
        }
        EXPECT_EQ(cudaEventRecord(ev_stop, raw_stream), cudaSuccess);
        EXPECT_EQ(cudaEventSynchronize(ev_stop), cudaSuccess);
        float ms = 0.0F;
        EXPECT_EQ(cudaEventElapsedTime(&ms, ev_start, ev_stop), cudaSuccess);
        return static_cast<double>(ms) / static_cast<double>(kReps);
      };
      const double auto_ms = time_sched(SinkhornCorridorSchedule::kAuto);
      const double strip4_ms = time_sched(SinkhornCorridorSchedule::kPrefillStrip4);
      std::println(
          "Bench CorridorPrefill W=4096 T={} {:4} : Auto={:.3f} ms (90x={:.1f} ms) | "
          "Strip4={:.3f} ms (90x={:.1f} ms) | max_abs={:.2e}",
          tokens, fn_type == GGML_TYPE_BF16 ? "BF16" : "F32", auto_ms, auto_ms * 90.0, strip4_ms,
          strip4_ms * 90.0, max_abs);
      FreeTemporary(temps);
    }
  }
  ASSERT_EQ(cudaEventDestroy(ev_start), cudaSuccess);
  ASSERT_EQ(cudaEventDestroy(ev_stop), cudaSuccess);
}

// Storage equivalence, independent of the model-level residual-carry gate.
// Keep projection values identical when changing only their source encoding.
TEST_F(HcSinkhornGpuTest, NarrowProjectionPreservesQualifiedF32CarryArithmetic) {
  for (bool narrow_h : {false, true}) {
    SCOPED_TRACE(narrow_h);
    for (const int rows : {1, 4, 32, 1024, 8192, 32768}) {
      const int width = rows > 1024 ? 128 : 4096;
      const auto flat = width * 4;
      const auto count = static_cast<std::size_t>(rows);
      std::vector<void*> temps;
      const auto tensor = [&](int cols, int n, int batches, unsigned seed) {
        return Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, cols, n, batches),
                     NormalF32(seed,
                               static_cast<std::size_t>(cols) * static_cast<unsigned>(n) *
                                   static_cast<unsigned>(batches),
                               0.4F),
                     &temps);
      };
      auto* y = tensor(width, rows, 1, 11);
      ggml_tensor* h;
      if (narrow_h) {
        const auto values = NormalF32(12, static_cast<unsigned>(flat) * count, 0.4F);
        std::vector<ggml_bf16_t> packed(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) packed[i] = ggml_fp32_to_bf16(values[i]);
        h = Place(ggml_new_tensor_3d(c(), GGML_TYPE_BF16, width, 4, rows), packed, &temps);
      } else
        h = tensor(width, 4, rows, 12);
      auto* post = tensor(4, rows, 1, 13);
      auto* comb = tensor(4, 4, rows, 14);
      auto* scale = tensor(3, 1, 1, 15);
      auto* base = tensor(24, 1, 1, 16);
      auto* norm = tensor(width, 1, 1, 17);
      const auto weights = NormalF32(18, static_cast<std::size_t>(flat) * 24, 0.02F);
      const SinkhornCorridorParams cp{
          .rms_eps = 1e-5F, .hc_eps = 1e-6F, .iterations = 20, .has_post = 1, .bf16_h_out = 1};
      const auto run = [&](ggml_tensor* fn) {
        auto* corr =
            Place(kg::SinkhornCorridorPostCompact(c(), y, h, post, comb, fn, scale, base, norm, cp),
                  {}, &temps);
        EXPECT_EQ(cudaMemset(corr->data, 0, ggml_nbytes(corr)), cudaSuccess);
        AwaitLegacySetup();
        EXPECT_TRUE(kg::RunSinkhornCorridor(launch(), corr).has_value());
        return Download<std::byte>(corr);
      };
      for (auto type : {GGML_TYPE_BF16, GGML_TYPE_F16}) {
        SCOPED_TRACE(std::format("rows {} type {}", count, static_cast<int>(type)));
        std::vector<float> exact(weights.size());
        auto* fn = ggml_new_tensor_2d(c(), type, flat, 24);
        if (type == GGML_TYPE_BF16) {
          std::vector<ggml_bf16_t> packed(weights.size());
          for (std::size_t j = 0; j < packed.size(); ++j) {
            packed[j] = ggml_fp32_to_bf16(weights[j]);
            exact[j] = ggml_bf16_to_fp32(packed[j]);
          }
          Place(fn, packed, &temps);
        } else {
          std::vector<ggml_fp16_t> packed(weights.size());
          for (std::size_t j = 0; j < packed.size(); ++j) {
            packed[j] = ggml_fp32_to_fp16(weights[j]);
            exact[j] = ggml_fp16_to_fp32(packed[j]);
          }
          Place(fn, packed, &temps);
        }
        auto* wide = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, flat, 24), exact, &temps);
        EXPECT_TRUE(run(fn) == run(wide));
      }
      FreeTemporary(temps);
    }
  }
}

TEST_F(HcSinkhornGpuTest, Bf16ResidualCarryParityAndBench) {
  constexpr int kIterations = 20;
  constexpr float kRmsEps = 1e-5F;
  constexpr float kHcEps = 1e-6F;

  auto to_bf16 = [](const std::vector<float>& src) {
    std::vector<ggml_bf16_t> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) dst[i] = ggml_fp32_to_bf16(src[i]);
    return dst;
  };
  auto from_bf16 = [](const std::vector<ggml_bf16_t>& src) {
    std::vector<float> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) dst[i] = ggml_bf16_to_fp32(src[i]);
    return dst;
  };

  // 1) Parity across (bf16_in, bf16_out) combinations, Vec4 and Scalar widths, and schedules.
  struct ParityCase {
    std::int64_t width;
    std::int64_t tokens;
    SinkhornCorridorSchedule sched;
  };
  const std::array<ParityCase, 4> cases = {{
      {.width = 128, .tokens = 1, .sched = SinkhornCorridorSchedule::kSplitKSingleFinish},
      {.width = 128, .tokens = 8, .sched = SinkhornCorridorSchedule::kSplitKMultiSmFinish},
      {.width = 128, .tokens = 64, .sched = SinkhornCorridorSchedule::kPrefillStrip4},
      {.width = 66, .tokens = 4, .sched = SinkhornCorridorSchedule::kPrefillStrip4},
  }};
  for (const auto& tc : cases) {
    const std::int64_t flat = tc.width * 4;
    const auto y_h = NormalF32(501, static_cast<std::size_t>(tc.width * tc.tokens), 0.5F);
    const auto h_h = NormalF32(502, static_cast<std::size_t>(flat * tc.tokens), 0.5F);
    const auto pin_h = NormalF32(503, static_cast<std::size_t>(4 * tc.tokens), 0.5F);
    const auto cin_h = NormalF32(504, static_cast<std::size_t>(16 * tc.tokens), 0.25F);
    const auto fn_h = NormalF32(505, static_cast<std::size_t>(flat * 24), 0.02F);
    const std::vector<float> s_h = {0.7F, 1.3F, 0.9F};
    const auto b_h = NormalF32(506, 24, 0.3F);
    const auto n_h = NormalF32(507, static_cast<std::size_t>(tc.width), 0.4F);
    const auto fn_bf16 = to_bf16(fn_h);
    const auto fn_ref_f32 = from_bf16(fn_bf16);
    const auto h_bf16 = to_bf16(h_h);

    for (const bool bf16_in : {false, true}) {
      for (const bool bf16_out : {false, true}) {
        if (!bf16_in && !bf16_out) continue;
        auto next_arena = TensorArena::Create(1024);
        ASSERT_TRUE(next_arena.has_value());
        arena_ = std::make_unique<TensorArena>(std::move(*next_arena));
        std::vector<void*> temps;

        auto* y_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, tc.width, tc.tokens), y_h, &temps);
        ggml_tensor* h_t =
            bf16_in ? Place(ggml_new_tensor_3d(c(), GGML_TYPE_BF16, tc.width, 4, tc.tokens), h_bf16,
                            &temps)
                    : Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, tc.width, 4, tc.tokens), h_h,
                            &temps);
        auto* pin_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, tc.tokens), pin_h, &temps);
        auto* cin_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4, 4, tc.tokens), cin_h, &temps);
        auto* fn_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, flat, 24), fn_bf16, &temps);
        auto* s_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), s_h, &temps);
        auto* b_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), b_h, &temps);
        auto* n_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, tc.width), n_h, &temps);

        const SinkhornCorridorParams cp{.rms_eps = kRmsEps,
                                        .hc_eps = kHcEps,
                                        .streams = 4,
                                        .iterations = kIterations,
                                        .has_post = 1,
                                        .f16_normed = 0,
                                        .bf16_h_out = bf16_out ? 1U : 0U};
        ggml_tensor* corr = Place(
            kg::SinkhornCorridorPostCompact(c(), y_t, h_t, pin_t, cin_t, fn_t, s_t, b_t, n_t, cp),
            {}, &temps);
        ASSERT_NE(corr, nullptr);

        const auto layout = kg::SinkhornCorridorShape(static_cast<std::uint64_t>(tc.width), 4,
                                                      static_cast<std::uint64_t>(tc.tokens), true,
                                                      false, false, bf16_out);
        ASSERT_TRUE(layout.has_value());
        EXPECT_EQ(ggml_nbytes(corr), layout->output_bytes);

        ASSERT_TRUE(kg::RunSinkhornCorridorWithSchedule(launch(), corr, tc.sched).has_value());
        ASSERT_TRUE(Finish());

        std::vector<std::byte> blob(layout->output_bytes);
        ASSERT_EQ(cudaMemcpy(blob.data(), corr->data, layout->output_bytes, cudaMemcpyDeviceToHost),
                  cudaSuccess);

        const auto h_ref_in = bf16_in ? from_bf16(h_bf16) : h_h;
        double max_h_err = 0.0;
        double max_norm_err = 0.0;
        double max_norm_bf16_ref_err = 0.0;
        double max_post_err = 0.0;
        double max_comb_err = 0.0;
        for (std::int64_t t = 0; t < tc.tokens; ++t) {
          const TokenReference ref =
              ComputeTokenFp64(y_h.data() + static_cast<std::size_t>(t * tc.width),
                               h_ref_in.data() + static_cast<std::size_t>(t * flat),
                               pin_h.data() + static_cast<std::size_t>(t * 4),
                               cin_h.data() + static_cast<std::size_t>(t * 16), fn_ref_f32, s_h,
                               b_h, n_h, tc.width, kRmsEps, kHcEps, kIterations, true);
          std::vector<double> ref_normed_bf16_carry = ref.normed;
          if (bf16_out) {
            std::vector<double> h_q(static_cast<std::size_t>(flat));
            double ss_h = 0.0;
            for (std::int64_t i = 0; i < flat; ++i) {
              const double hv = ref.h_out[static_cast<std::size_t>(i)];
              ss_h += hv * hv;
              h_q[static_cast<std::size_t>(i)] =
                  static_cast<double>(ggml_bf16_to_fp32(ggml_fp32_to_bf16(static_cast<float>(hv))));
            }
            const double inv_rms_h = 1.0 / std::sqrt((ss_h / static_cast<double>(flat)) + kRmsEps);
            std::array<double, 4> pre{};
            for (int h = 0; h < 4; ++h) {
              double dot = 0.0;
              const float* fn_row = fn_ref_f32.data() + static_cast<std::size_t>(h * flat);
              for (std::int64_t k = 0; k < flat; ++k) {
                dot += static_cast<double>(fn_row[k]) * ref.h_out[static_cast<std::size_t>(k)];
              }
              pre[static_cast<std::size_t>(h)] =
                  SigmoidF64((dot * inv_rms_h * s_h[0]) + b_h[static_cast<std::size_t>(h)]) +
                  kHcEps;
            }
            double ss_f = 0.0;
            for (std::int64_t d = 0; d < tc.width; ++d) {
              double v = 0.0;
              for (int s = 0; s < 4; ++s) {
                v += h_q[static_cast<std::size_t>((s * tc.width) + d)] *
                     pre[static_cast<std::size_t>(s)];
              }
              ref_normed_bf16_carry[static_cast<std::size_t>(d)] = v;
              ss_f += v * v;
            }
            const double inv_rms_f =
                1.0 / std::sqrt((ss_f / static_cast<double>(tc.width)) + kRmsEps);
            for (std::int64_t d = 0; d < tc.width; ++d) {
              ref_normed_bf16_carry[static_cast<std::size_t>(d)] *=
                  inv_rms_f * static_cast<double>(n_h[static_cast<std::size_t>(d)]);
            }
          }
          for (std::int64_t i = 0; i < flat; ++i) {
            const auto idx = static_cast<std::size_t>((t * flat) + i);
            float got = 0.0F;
            if (bf16_out) {
              ggml_bf16_t raw{};
              std::memcpy(&raw, blob.data() + layout->h_off + (idx * sizeof(ggml_bf16_t)),
                          sizeof(raw));
              got = ggml_bf16_to_fp32(raw);
            } else {
              std::memcpy(&got, blob.data() + layout->h_off + (idx * sizeof(float)), sizeof(got));
            }
            max_h_err = std::max(max_h_err, std::fabs(static_cast<double>(got) -
                                                      ref.h_out[static_cast<std::size_t>(i)]));
          }
          for (std::int64_t d = 0; d < tc.width; ++d) {
            float got = 0.0F;
            std::memcpy(&got,
                        blob.data() + layout->normed_off +
                            (static_cast<std::size_t>((t * tc.width) + d) * sizeof(float)),
                        sizeof(got));
            max_norm_err = std::max(
                max_norm_err,
                std::fabs(static_cast<double>(got) - ref.normed[static_cast<std::size_t>(d)]));
            max_norm_bf16_ref_err =
                std::max(max_norm_bf16_ref_err,
                         std::fabs(static_cast<double>(got) -
                                   ref_normed_bf16_carry[static_cast<std::size_t>(d)]));
          }
          for (int s = 0; s < 4; ++s) {
            float got = 0.0F;
            std::memcpy(&got,
                        blob.data() + layout->post_off +
                            (static_cast<std::size_t>((t * 4) + s) * sizeof(float)),
                        sizeof(got));
            max_post_err = std::max(max_post_err, std::fabs(static_cast<double>(got) -
                                                            ref.post[static_cast<std::size_t>(s)]));
          }
          for (int k = 0; k < 16; ++k) {
            float got = 0.0F;
            std::memcpy(&got,
                        blob.data() + layout->comb_off +
                            (static_cast<std::size_t>((t * 16) + k) * sizeof(float)),
                        sizeof(got));
            max_comb_err = std::max(max_comb_err, std::fabs(static_cast<double>(got) -
                                                            ref.comb[static_cast<std::size_t>(k)]));
          }
        }
        EXPECT_LE(max_h_err, 1e-2) << "W=" << tc.width << " T=" << tc.tokens
                                   << " bf16_in=" << bf16_in << " bf16_out=" << bf16_out;
        EXPECT_LE(max_norm_bf16_ref_err, 1e-3)
            << "W=" << tc.width << " T=" << tc.tokens << " bf16_in=" << bf16_in
            << " bf16_out=" << bf16_out;
        EXPECT_LE(max_norm_err, 2e-2) << "W=" << tc.width << " T=" << tc.tokens
                                      << " bf16_in=" << bf16_in << " bf16_out=" << bf16_out;
        EXPECT_LE(max_post_err, 1e-2) << "W=" << tc.width << " T=" << tc.tokens
                                      << " bf16_in=" << bf16_in << " bf16_out=" << bf16_out;
        EXPECT_LE(max_comb_err, 1e-2) << "W=" << tc.width << " T=" << tc.tokens
                                      << " bf16_in=" << bf16_in << " bf16_out=" << bf16_out;
        FreeTemporary(temps);
      }
    }
  }

  // 2) Cold GPU benchmarks: F32->F32 vs BF16->BF16 at W=4096 T=1 and W=4096 T=8192.
  constexpr std::int64_t kW = 4096;
  constexpr std::int64_t kFlat = kW * 4;
  cudaStream_t raw_stream = static_cast<cudaStream_t>(launch().native_stream().handle);
  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_stop = nullptr;
  ASSERT_EQ(cudaEventCreate(&ev_start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&ev_stop), cudaSuccess);

  // Cold-L2 Decode T=1 (48-slot ring).
  for (const bool bf16_carry : {false, true}) {
    auto next_arena = TensorArena::Create(4096);
    ASSERT_TRUE(next_arena.has_value());
    arena_ = std::make_unique<TensorArena>(std::move(*next_arena));
    std::vector<void*> temps;
    constexpr int kRing = 48;
    const auto y_h = NormalF32(601, kW, 0.5F);
    const auto h_h = NormalF32(602, kFlat, 0.5F);
    const auto h_bf16 = to_bf16(h_h);
    const auto pin_h = NormalF32(603, 4, 0.5F);
    const auto cin_h = NormalF32(604, 16, 0.25F);
    const auto fn_bf16 = to_bf16(NormalF32(605, kFlat * 24, 0.02F));
    const std::vector<float> s_h = {0.7F, 1.3F, 0.9F};
    const auto b_h = NormalF32(606, 24, 0.3F);
    const auto n_h = NormalF32(607, kW, 0.4F);

    auto* y_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, 1), y_h, &temps);
    ggml_tensor* h_t =
        bf16_carry ? Place(ggml_new_tensor_3d(c(), GGML_TYPE_BF16, kW, 4, 1), h_bf16, &temps)
                   : Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kW, 4, 1), h_h, &temps);
    auto* pin_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, 1), pin_h, &temps);
    auto* cin_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4, 4, 1), cin_h, &temps);
    auto* s_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), s_h, &temps);
    auto* b_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), b_h, &temps);
    auto* n_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kW), n_h, &temps);
    const SinkhornCorridorParams cp{.rms_eps = kRmsEps,
                                    .hc_eps = kHcEps,
                                    .streams = 4,
                                    .iterations = kIterations,
                                    .has_post = 1,
                                    .f16_normed = 0,
                                    .bf16_h_out = bf16_carry ? 1U : 0U};
    std::vector<ggml_tensor*> nodes(kRing);
    for (int r = 0; r < kRing; ++r) {
      auto* fn_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kFlat, 24), fn_bf16, &temps);
      nodes[static_cast<std::size_t>(r)] = Place(
          kg::SinkhornCorridorPostCompact(c(), y_t, h_t, pin_t, cin_t, fn_t, s_t, b_t, n_t, cp), {},
          &temps);
    }
    for (int i = 0; i < kRing; ++i) {
      ASSERT_TRUE(kg::RunSinkhornCorridorWithSchedule(launch(), nodes[static_cast<std::size_t>(i)],
                                                      SinkhornCorridorSchedule::kSplitKSingleFinish)
                      .has_value());
    }
    ASSERT_TRUE(Finish());
    constexpr int kReps = 96;
    ASSERT_EQ(cudaEventRecord(ev_start, raw_stream), cudaSuccess);
    for (int i = 0; i < kReps; ++i) {
      ASSERT_TRUE(kg::RunSinkhornCorridorWithSchedule(launch(),
                                                      nodes[static_cast<std::size_t>(i % kRing)],
                                                      SinkhornCorridorSchedule::kSplitKSingleFinish)
                      .has_value());
    }
    ASSERT_EQ(cudaEventRecord(ev_stop, raw_stream), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(ev_stop), cudaSuccess);
    float ms = 0.0F;
    ASSERT_EQ(cudaEventElapsedTime(&ms, ev_start, ev_stop), cudaSuccess);
    const double us = (static_cast<double>(ms) * 1000.0) / static_cast<double>(kReps);
    std::println("Bench COLD CorridorDecode W=4096 T=1 {:9} : {:6.2f} us/call (90x = {:.3f} ms)",
                 bf16_carry ? "BF16->BF16" : "F32->F32", us, us * 0.090);
    FreeTemporary(temps);
  }

  // Prefill T=8192: F32->F32 vs BF16->BF16.
  for (const bool bf16_carry : {false, true}) {
    constexpr std::int64_t kTokens = 8192;
    auto next_arena = TensorArena::Create(4096);
    ASSERT_TRUE(next_arena.has_value());
    arena_ = std::make_unique<TensorArena>(std::move(*next_arena));
    std::vector<void*> temps;
    const auto y_h = NormalF32(701, static_cast<std::size_t>(kW * kTokens), 0.5F);
    const auto h_h = NormalF32(702, static_cast<std::size_t>(kFlat * kTokens), 0.5F);
    const auto h_bf16 = to_bf16(h_h);
    const auto pin_h = NormalF32(703, static_cast<std::size_t>(4 * kTokens), 0.5F);
    const auto cin_h = NormalF32(704, static_cast<std::size_t>(16 * kTokens), 0.25F);
    const auto fn_bf16 = to_bf16(NormalF32(705, static_cast<std::size_t>(kFlat * 24), 0.02F));
    const std::vector<float> s_h = {0.7F, 1.3F, 0.9F};
    const auto b_h = NormalF32(706, 24, 0.3F);
    const auto n_h = NormalF32(707, kW, 0.4F);

    auto* y_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, kTokens), y_h, &temps);
    ggml_tensor* h_t =
        bf16_carry ? Place(ggml_new_tensor_3d(c(), GGML_TYPE_BF16, kW, 4, kTokens), h_bf16, &temps)
                   : Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kW, 4, kTokens), h_h, &temps);
    auto* pin_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, kTokens), pin_h, &temps);
    auto* cin_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4, 4, kTokens), cin_h, &temps);
    auto* fn_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kFlat, 24), fn_bf16, &temps);
    auto* s_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), s_h, &temps);
    auto* b_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), b_h, &temps);
    auto* n_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kW), n_h, &temps);
    const SinkhornCorridorParams cp{.rms_eps = kRmsEps,
                                    .hc_eps = kHcEps,
                                    .streams = 4,
                                    .iterations = kIterations,
                                    .has_post = 1,
                                    .f16_normed = 0,
                                    .bf16_h_out = bf16_carry ? 1U : 0U};
    auto* corr =
        Place(kg::SinkhornCorridorPostCompact(c(), y_t, h_t, pin_t, cin_t, fn_t, s_t, b_t, n_t, cp),
              {}, &temps);
    ASSERT_NE(corr, nullptr);
    const std::size_t expected_h_bytes = static_cast<std::size_t>(kFlat * kTokens) *
                                         (bf16_carry ? sizeof(std::uint16_t) : sizeof(float));
    const auto layout = kg::SinkhornCorridorShape(kW, 4, kTokens, true, false, false, bf16_carry);
    ASSERT_TRUE(layout.has_value());
    EXPECT_EQ(layout->normed_off, expected_h_bytes);
    EXPECT_EQ(ggml_nbytes(corr), layout->output_bytes);

    for (int i = 0; i < 3; ++i) {
      ASSERT_TRUE(
          kg::RunSinkhornCorridorWithSchedule(launch(), corr, SinkhornCorridorSchedule::kAuto)
              .has_value());
    }
    ASSERT_TRUE(Finish());
    constexpr int kReps = 10;
    ASSERT_EQ(cudaEventRecord(ev_start, raw_stream), cudaSuccess);
    for (int i = 0; i < kReps; ++i) {
      ASSERT_TRUE(
          kg::RunSinkhornCorridorWithSchedule(launch(), corr, SinkhornCorridorSchedule::kAuto)
              .has_value());
    }
    ASSERT_EQ(cudaEventRecord(ev_stop, raw_stream), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(ev_stop), cudaSuccess);
    float ms = 0.0F;
    ASSERT_EQ(cudaEventElapsedTime(&ms, ev_start, ev_stop), cudaSuccess);
    const double avg_ms = static_cast<double>(ms) / static_cast<double>(kReps);
    std::println(
        "Bench CorridorPrefill W=4096 T=8192 {:10} : {:.3f} ms (90x = {:.1f} ms) | blob={:.2f} MiB",
        bf16_carry ? "BF16->BF16" : "F32->F32", avg_ms, avg_ms * 90.0,
        static_cast<double>(ggml_nbytes(corr)) / (1024.0 * 1024.0));
    FreeTemporary(temps);
  }

  ASSERT_EQ(cudaEventDestroy(ev_start), cudaSuccess);
  ASSERT_EQ(cudaEventDestroy(ev_stop), cudaSuccess);
}

TEST_F(HcSinkhornGpuTest, CorridorPrefillDirectMxfp8BitExactParityAndBench) {
  constexpr std::int64_t kW = 4096;
  constexpr std::int64_t kFlat = kW * 4;
  constexpr float kRmsEps = 1e-6F;
  constexpr float kHcEps = 1e-6F;
  constexpr int kIterations = 20;

  const auto to_bf16 = [](const std::vector<float>& src) {
    std::vector<std::uint16_t> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, &src[i], sizeof(bits));
      const std::uint32_t round_bias = 0x7FFFU + ((bits >> 16U) & 1U);
      dst[i] = static_cast<std::uint16_t>((bits + round_bias) >> 16U);
    }
    return dst;
  };

  struct ParityCase {
    std::int64_t tokens;
    bool has_post;
    bool bf16_carry;
    std::uint32_t mxfp8_mode;  // 1: MXFP8-only, 2: Dual F32 + MXFP8
  };
  const std::vector<ParityCase> cases{
      {300, true, true, 1U},    // non-128-multiple (padding-row scale zeroing), BF16 carry, MXFP8
      {300, true, false, 2U},   // non-128-multiple, F32 carry, Dual F32 + MXFP8
      {512, true, true, 1U},    // 128-multiple, BF16 carry, MXFP8-only
      {300, false, false, 1U},  // Init (no post), MXFP8-only
      {300, false, false, 2U},  // Init (no post), Dual F32 + MXFP8
  };

  for (const auto& tc : cases) {
    auto next_arena = TensorArena::Create(4096);
    ASSERT_TRUE(next_arena.has_value());
    arena_ = std::make_unique<TensorArena>(std::move(*next_arena));
    std::vector<void*> temps;

    const auto y_h = NormalF32(801, static_cast<std::size_t>(kW * tc.tokens), 0.5F);
    const auto h_h = NormalF32(802, static_cast<std::size_t>(kFlat * tc.tokens), 0.5F);
    const auto h_bf16 = to_bf16(h_h);
    const auto pin_h = NormalF32(803, static_cast<std::size_t>(4 * tc.tokens), 0.5F);
    const auto cin_h = NormalF32(804, static_cast<std::size_t>(16 * tc.tokens), 0.25F);
    const auto fn_bf16 = to_bf16(NormalF32(805, static_cast<std::size_t>(kFlat * 24), 0.02F));
    const std::vector<float> s_h = {0.7F, 1.3F, 0.9F};
    const auto b_h = NormalF32(806, 24, 0.3F);
    const auto n_h = NormalF32(807, kW, 0.4F);

    auto* y_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, tc.tokens), y_h, &temps);
    ggml_tensor* h_t =
        (tc.has_post && tc.bf16_carry)
            ? Place(ggml_new_tensor_3d(c(), GGML_TYPE_BF16, kW, 4, tc.tokens), h_bf16, &temps)
            : Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kW, 4, tc.tokens), h_h, &temps);
    auto* pin_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, tc.tokens), pin_h, &temps);
    auto* cin_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4, 4, tc.tokens), cin_h, &temps);
    auto* fn_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kFlat, 24), fn_bf16, &temps);
    auto* s_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), s_h, &temps);
    auto* b_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), b_h, &temps);
    auto* n_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kW), n_h, &temps);

    // Reference: unfused CorridorPrefillVec4Kernel (F32 normed) + Mxfp8Quantize.
    const SinkhornCorridorParams ref_p{.rms_eps = kRmsEps,
                                       .hc_eps = kHcEps,
                                       .streams = 4,
                                       .iterations = kIterations,
                                       .has_post = tc.has_post ? 1U : 0U,
                                       .f16_normed = 0U,
                                       .bf16_h_out = (tc.has_post && tc.bf16_carry) ? 1U : 0U,
                                       .mxfp8_normed = 0U};
    ggml_tensor* ref_corr =
        tc.has_post ? Place(kg::SinkhornCorridorPostCompact(c(), y_t, h_t, pin_t, cin_t, fn_t, s_t,
                                                            b_t, n_t, ref_p),
                            {}, &temps)
                    : Place(kg::SinkhornCorridorInitCompact(c(), h_t, fn_t, s_t, b_t, n_t, ref_p),
                            {}, &temps);
    ASSERT_NE(ref_corr, nullptr);
    const auto ref_layout =
        kg::SinkhornCorridorShape(kW, 4, static_cast<std::uint64_t>(tc.tokens), tc.has_post, false,
                                  false, tc.has_post && tc.bf16_carry, 0U);
    ASSERT_TRUE(ref_layout.has_value());

    ggml_tensor* ref_normed_view =
        ggml_view_2d(c(), ref_corr, kW, tc.tokens, static_cast<std::size_t>(kW) * sizeof(float),
                     static_cast<std::size_t>(ref_layout->normed_off));
    ggml_tensor* ref_q = Place(kg::Mxfp8Quantize(c(), ref_normed_view), {}, &temps);
    ASSERT_NE(ref_q, nullptr);

    // Fused: CorridorPrefillVec4Kernel with direct MXFP8 output.
    const SinkhornCorridorParams fused_p{.rms_eps = kRmsEps,
                                         .hc_eps = kHcEps,
                                         .streams = 4,
                                         .iterations = kIterations,
                                         .has_post = tc.has_post ? 1U : 0U,
                                         .f16_normed = 0U,
                                         .bf16_h_out = (tc.has_post && tc.bf16_carry) ? 1U : 0U,
                                         .mxfp8_normed = tc.mxfp8_mode};
    ggml_tensor* fused_corr =
        tc.has_post ? Place(kg::SinkhornCorridorPostCompact(c(), y_t, h_t, pin_t, cin_t, fn_t, s_t,
                                                            b_t, n_t, fused_p),
                            {}, &temps)
                    : Place(kg::SinkhornCorridorInitCompact(c(), h_t, fn_t, s_t, b_t, n_t, fused_p),
                            {}, &temps);
    ASSERT_NE(fused_corr, nullptr);
    const auto fused_layout =
        kg::SinkhornCorridorShape(kW, 4, static_cast<std::uint64_t>(tc.tokens), tc.has_post, false,
                                  false, tc.has_post && tc.bf16_carry, tc.mxfp8_mode);
    ASSERT_TRUE(fused_layout.has_value());
    EXPECT_EQ(ggml_nbytes(fused_corr), fused_layout->output_bytes);

    // Poison both output blobs before launch so padding-row zeroing is actually verified.
    ASSERT_EQ(cudaMemset(ref_q->data, 0xAA, ggml_nbytes(ref_q)), cudaSuccess);
    ASSERT_EQ(cudaMemset(fused_corr->data, 0x55, ggml_nbytes(fused_corr)), cudaSuccess);
    AwaitLegacySetup();

    ASSERT_TRUE(kg::RunSinkhornCorridorWithSchedule(launch(), ref_corr,
                                                    SinkhornCorridorSchedule::kPrefillStrip4)
                    .has_value());
    ASSERT_TRUE(kg::RunMxfp8Quantize(launch(), ref_q).has_value());
    ASSERT_TRUE(kg::RunSinkhornCorridorWithSchedule(launch(), fused_corr,
                                                    SinkhornCorridorSchedule::kPrefillStrip4)
                    .has_value());
    ASSERT_TRUE(Finish());

    const llmp::kernels::device::mxfp8::RowsLayout rows_layout{
        .k = static_cast<std::uint64_t>(kW), .rows = static_cast<std::uint64_t>(tc.tokens)};
    ASSERT_EQ(ggml_nbytes(ref_q), rows_layout.bytes());

    std::vector<std::uint8_t> h_ref_q(rows_layout.bytes());
    std::vector<std::uint8_t> h_fused_blob(fused_layout->output_bytes);
    std::vector<std::uint8_t> h_ref_blob(ref_layout->output_bytes);
    ASSERT_EQ(cudaMemcpy(h_ref_q.data(), ref_q->data, h_ref_q.size(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_fused_blob.data(), fused_corr->data, h_fused_blob.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(h_ref_blob.data(), ref_corr->data, h_ref_blob.size(), cudaMemcpyDeviceToHost),
        cudaSuccess);

    // 1. Bit-exact MXFP8 codes [tokens * W] and swizzled E8M0 scales [PaddedRows(tokens) * W/32].
    const std::size_t code_bytes =
        static_cast<std::size_t>(tc.tokens) * static_cast<std::size_t>(kW);
    const std::size_t scale_bytes = rows_layout.bytes() - rows_layout.scales();
    EXPECT_EQ(std::memcmp(h_ref_q.data(), h_fused_blob.data() + fused_layout->normed_mxfp8_off,
                          code_bytes),
              0)
        << "MXFP8 codes not bit-exact for T=" << tc.tokens << " post=" << tc.has_post
        << " mode=" << tc.mxfp8_mode;
    EXPECT_EQ(std::memcmp(h_ref_q.data() + rows_layout.scales(),
                          h_fused_blob.data() + fused_layout->normed_mxfp8_scales_off, scale_bytes),
              0)
        << "MXFP8 scales not bit-exact for T=" << tc.tokens << " post=" << tc.has_post
        << " mode=" << tc.mxfp8_mode;

    // 2. Bit-exact post_out and comb_out (and F32 normed when mxfp8_mode == 2).
    EXPECT_EQ(std::memcmp(h_ref_blob.data() + ref_layout->post_off,
                          h_fused_blob.data() + fused_layout->post_off,
                          static_cast<std::size_t>(4 * tc.tokens) * sizeof(float)),
              0);
    EXPECT_EQ(std::memcmp(h_ref_blob.data() + ref_layout->comb_off,
                          h_fused_blob.data() + fused_layout->comb_off,
                          static_cast<std::size_t>(16 * tc.tokens) * sizeof(float)),
              0);
    if (tc.mxfp8_mode == 2U) {
      EXPECT_EQ(std::memcmp(h_ref_blob.data() + ref_layout->normed_off,
                            h_fused_blob.data() + fused_layout->normed_off,
                            static_cast<std::size_t>(kW * tc.tokens) * sizeof(float)),
                0);
    }

    FreeTemporary(temps);
  }

  // Benchmark W=4096, T=8192 (BF16 residual carry, matching GLM-5.3 8K prefill):
  // Unfused (Corridor F32 + Mxfp8Quantize) vs Fused MXFP8-only (mode 1) vs Fused Dual (mode 2).
  constexpr std::int64_t kTokens = 8192;
  auto next_arena = TensorArena::Create(4096);
  ASSERT_TRUE(next_arena.has_value());
  arena_ = std::make_unique<TensorArena>(std::move(*next_arena));
  std::vector<void*> temps;
  const auto y_h = NormalF32(901, static_cast<std::size_t>(kW * kTokens), 0.5F);
  const auto h_bf16 = to_bf16(NormalF32(902, static_cast<std::size_t>(kFlat * kTokens), 0.5F));
  const auto pin_h = NormalF32(903, static_cast<std::size_t>(4 * kTokens), 0.5F);
  const auto cin_h = NormalF32(904, static_cast<std::size_t>(16 * kTokens), 0.25F);
  const auto fn_bf16 = to_bf16(NormalF32(905, static_cast<std::size_t>(kFlat * 24), 0.02F));
  const std::vector<float> s_h = {0.7F, 1.3F, 0.9F};
  const auto b_h = NormalF32(906, 24, 0.3F);
  const auto n_h = NormalF32(907, kW, 0.4F);

  auto* y_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, kTokens), y_h, &temps);
  auto* h_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_BF16, kW, 4, kTokens), h_bf16, &temps);
  auto* pin_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, kTokens), pin_h, &temps);
  auto* cin_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4, 4, kTokens), cin_h, &temps);
  auto* fn_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kFlat, 24), fn_bf16, &temps);
  auto* s_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), s_h, &temps);
  auto* b_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), b_h, &temps);
  auto* n_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kW), n_h, &temps);

  const SinkhornCorridorParams p_f32{.rms_eps = kRmsEps,
                                     .hc_eps = kHcEps,
                                     .streams = 4,
                                     .iterations = kIterations,
                                     .has_post = 1,
                                     .f16_normed = 0,
                                     .bf16_h_out = 1,
                                     .mxfp8_normed = 0};
  const SinkhornCorridorParams p_mxfp8{.rms_eps = kRmsEps,
                                       .hc_eps = kHcEps,
                                       .streams = 4,
                                       .iterations = kIterations,
                                       .has_post = 1,
                                       .f16_normed = 0,
                                       .bf16_h_out = 1,
                                       .mxfp8_normed = 1};
  const SinkhornCorridorParams p_dual{.rms_eps = kRmsEps,
                                      .hc_eps = kHcEps,
                                      .streams = 4,
                                      .iterations = kIterations,
                                      .has_post = 1,
                                      .f16_normed = 0,
                                      .bf16_h_out = 1,
                                      .mxfp8_normed = 2};

  auto* corr_f32 = Place(
      kg::SinkhornCorridorPostCompact(c(), y_t, h_t, pin_t, cin_t, fn_t, s_t, b_t, n_t, p_f32), {},
      &temps);
  const auto l_f32 = kg::SinkhornCorridorShape(kW, 4, kTokens, true, false, false, true, 0U);
  ASSERT_TRUE(l_f32.has_value());
  auto* normed_view =
      ggml_view_2d(c(), corr_f32, kW, kTokens, static_cast<std::size_t>(kW) * sizeof(float),
                   static_cast<std::size_t>(l_f32->normed_off));
  auto* q_node = Place(kg::Mxfp8Quantize(c(), normed_view), {}, &temps);
  auto* corr_mxfp8 = Place(
      kg::SinkhornCorridorPostCompact(c(), y_t, h_t, pin_t, cin_t, fn_t, s_t, b_t, n_t, p_mxfp8),
      {}, &temps);
  auto* corr_dual = Place(
      kg::SinkhornCorridorPostCompact(c(), y_t, h_t, pin_t, cin_t, fn_t, s_t, b_t, n_t, p_dual), {},
      &temps);
  ASSERT_NE(corr_f32, nullptr);
  ASSERT_NE(q_node, nullptr);
  ASSERT_NE(corr_mxfp8, nullptr);
  ASSERT_NE(corr_dual, nullptr);

  cudaStream_t raw_stream = static_cast<cudaStream_t>(launch().native_stream().handle);
  cudaEvent_t ev0 = nullptr;
  cudaEvent_t ev1 = nullptr;
  ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);

  const auto time_fn = [&](auto&& fn) -> double {
    for (int i = 0; i < 3; ++i) fn();
    EXPECT_TRUE(Finish());
    constexpr int kReps = 10;
    EXPECT_EQ(cudaEventRecord(ev0, raw_stream), cudaSuccess);
    for (int i = 0; i < kReps; ++i) fn();
    EXPECT_EQ(cudaEventRecord(ev1, raw_stream), cudaSuccess);
    EXPECT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
    float ms = 0.0F;
    EXPECT_EQ(cudaEventElapsedTime(&ms, ev0, ev1), cudaSuccess);
    return static_cast<double>(ms) / static_cast<double>(kReps);
  };

  const double unfused_ms = time_fn([&]() {
    ASSERT_TRUE(
        kg::RunSinkhornCorridorWithSchedule(launch(), corr_f32, SinkhornCorridorSchedule::kAuto)
            .has_value());
    ASSERT_TRUE(kg::RunMxfp8Quantize(launch(), q_node).has_value());
  });
  const double mxfp8_only_ms = time_fn([&]() {
    ASSERT_TRUE(
        kg::RunSinkhornCorridorWithSchedule(launch(), corr_mxfp8, SinkhornCorridorSchedule::kAuto)
            .has_value());
  });
  const double dual_ms = time_fn([&]() {
    ASSERT_TRUE(
        kg::RunSinkhornCorridorWithSchedule(launch(), corr_dual, SinkhornCorridorSchedule::kAuto)
            .has_value());
  });

  std::println(
      "Bench CorridorPrefill MXFP8 W=4096 T=8192 BF16->BF16: "
      "Unfused(F32+Quantize)={:.3f} ms (85x={:.1f} ms) | "
      "Fused(MXFP8-only)={:.3f} ms (85x={:.1f} ms, delta={:+.1f} ms, blob={:.1f} MiB) | "
      "Fused(Dual F32+MXFP8)={:.3f} ms (85x={:.1f} ms, delta={:+.1f} ms, blob={:.1f} MiB)",
      unfused_ms, unfused_ms * 85.0, mxfp8_only_ms, mxfp8_only_ms * 85.0,
      (mxfp8_only_ms - unfused_ms) * 85.0,
      static_cast<double>(ggml_nbytes(corr_mxfp8)) / (1024.0 * 1024.0), dual_ms, dual_ms * 85.0,
      (dual_ms - unfused_ms) * 85.0,
      static_cast<double>(ggml_nbytes(corr_dual)) / (1024.0 * 1024.0));

  ASSERT_EQ(cudaEventDestroy(ev0), cudaSuccess);
  ASSERT_EQ(cudaEventDestroy(ev1), cudaSuccess);
  FreeTemporary(temps);
}

TEST_F(HcSinkhornGpuTest, PrefillF16AndDualMxfp8BitExact) {
  constexpr std::int64_t kW = 512;
  constexpr std::int64_t kFlat = kW * 4;
  constexpr float kRmsEps = 1e-5F;
  constexpr float kHcEps = 1e-6F;
  constexpr std::uint32_t kIterations = 10;

  // Negative shape checks: mode > 2 rejected when !dual_normed; mode > 4 rejected when dual_normed.
  EXPECT_FALSE(kg::SinkhornCorridorShape(kW, 4, 128, false, false, false, false, 3U).has_value());
  EXPECT_FALSE(kg::SinkhornCorridorShape(kW, 4, 128, false, true, false, false, 3U).has_value());
  EXPECT_FALSE(kg::SinkhornCorridorShape(kW, 4, 128, true, false, true, false, 5U).has_value());

  const auto to_bf16 = [](const std::vector<float>& src) {
    std::vector<ggml_bf16_t> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) out[i] = ggml_fp32_to_bf16(src[i]);
    return out;
  };

  struct Case {
    std::int64_t tokens;
    bool has_post;
    bool bf16_carry;
    std::uint32_t f16_normed;  // 1: f16_normed, 2: dual_normed
    std::uint32_t mxfp8_mode;
  };
  const std::vector<Case> cases = {
      // f16_normed (f16_normed == 1): modes 1 (replace) and 2 (keep F16 + MXFP8)
      {.tokens = 131, .has_post = false, .bf16_carry = false, .f16_normed = 1U, .mxfp8_mode = 1U},
      {.tokens = 131, .has_post = false, .bf16_carry = false, .f16_normed = 1U, .mxfp8_mode = 2U},
      {.tokens = 131, .has_post = true, .bf16_carry = true, .f16_normed = 1U, .mxfp8_mode = 1U},
      {.tokens = 256, .has_post = true, .bf16_carry = true, .f16_normed = 1U, .mxfp8_mode = 2U},
      // dual_normed (f16_normed == 2): modes 1, 2 (from F32) and 3, 4 (from F16)
      {.tokens = 131, .has_post = false, .bf16_carry = false, .f16_normed = 2U, .mxfp8_mode = 1U},
      {.tokens = 131, .has_post = false, .bf16_carry = false, .f16_normed = 2U, .mxfp8_mode = 2U},
      {.tokens = 131, .has_post = false, .bf16_carry = false, .f16_normed = 2U, .mxfp8_mode = 3U},
      {.tokens = 131, .has_post = false, .bf16_carry = false, .f16_normed = 2U, .mxfp8_mode = 4U},
      {.tokens = 131, .has_post = true, .bf16_carry = true, .f16_normed = 2U, .mxfp8_mode = 1U},
      {.tokens = 131, .has_post = true, .bf16_carry = true, .f16_normed = 2U, .mxfp8_mode = 2U},
      {.tokens = 131, .has_post = true, .bf16_carry = true, .f16_normed = 2U, .mxfp8_mode = 3U},
      {.tokens = 256, .has_post = true, .bf16_carry = true, .f16_normed = 2U, .mxfp8_mode = 4U},
  };

  for (const auto& tc : cases) {
    const bool is_f16 = tc.f16_normed == 1U;
    const bool is_dual = tc.f16_normed == 2U;
    const bool mxfp8_from_f16 = is_f16 || (is_dual && tc.mxfp8_mode >= 3U);

    auto next_arena = TensorArena::Create(4096);
    ASSERT_TRUE(next_arena.has_value());
    arena_ = std::make_unique<TensorArena>(std::move(*next_arena));
    std::vector<void*> temps;

    const auto y_h = NormalF32(1001, static_cast<std::size_t>(kW * tc.tokens), 0.5F);
    const auto h_h = NormalF32(1002, static_cast<std::size_t>(kFlat * tc.tokens), 0.5F);
    const auto h_bf16 = to_bf16(h_h);
    const auto pin_h = NormalF32(1003, static_cast<std::size_t>(4 * tc.tokens), 0.5F);
    const auto cin_h = NormalF32(1004, static_cast<std::size_t>(16 * tc.tokens), 0.25F);
    const auto fn_bf16 = to_bf16(NormalF32(1005, static_cast<std::size_t>(kFlat * 24), 0.02F));
    const std::vector<float> s_h = {0.7F, 1.3F, 0.9F};
    const auto b_h = NormalF32(1006, 24, 0.3F);
    const auto n_h = NormalF32(1007, kW, 0.4F);

    auto* y_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, tc.tokens), y_h, &temps);
    ggml_tensor* h_t =
        (tc.has_post && tc.bf16_carry)
            ? Place(ggml_new_tensor_3d(c(), GGML_TYPE_BF16, kW, 4, tc.tokens), h_bf16, &temps)
            : Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kW, 4, tc.tokens), h_h, &temps);
    auto* pin_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, 4, tc.tokens), pin_h, &temps);
    auto* cin_t = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 4, 4, tc.tokens), cin_h, &temps);
    auto* fn_t = Place(ggml_new_tensor_2d(c(), GGML_TYPE_BF16, kFlat, 24), fn_bf16, &temps);
    auto* s_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 3), s_h, &temps);
    auto* b_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 24), b_h, &temps);
    auto* n_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, kW), n_h, &temps);

    // Reference: unfused CorridorPrefillVec4Kernel with matching f16_normed / dual_normed.
    const SinkhornCorridorParams ref_p{.rms_eps = kRmsEps,
                                       .hc_eps = kHcEps,
                                       .streams = 4,
                                       .iterations = kIterations,
                                       .has_post = tc.has_post ? 1U : 0U,
                                       .f16_normed = tc.f16_normed,
                                       .bf16_h_out = (tc.has_post && tc.bf16_carry) ? 1U : 0U,
                                       .mxfp8_normed = 0U};
    ggml_tensor* ref_corr =
        tc.has_post ? Place(kg::SinkhornCorridorPostCompact(c(), y_t, h_t, pin_t, cin_t, fn_t, s_t,
                                                            b_t, n_t, ref_p),
                            {}, &temps)
                    : Place(kg::SinkhornCorridorInitCompact(c(), h_t, fn_t, s_t, b_t, n_t, ref_p),
                            {}, &temps);
    ASSERT_NE(ref_corr, nullptr);
    const auto ref_layout =
        kg::SinkhornCorridorShape(kW, 4, static_cast<std::uint64_t>(tc.tokens), tc.has_post, is_f16,
                                  is_dual, tc.has_post && tc.bf16_carry, 0U);
    ASSERT_TRUE(ref_layout.has_value());

    // Fused: CorridorPrefillVec4Kernel with direct MXFP8 output.
    const SinkhornCorridorParams fused_p{.rms_eps = kRmsEps,
                                         .hc_eps = kHcEps,
                                         .streams = 4,
                                         .iterations = kIterations,
                                         .has_post = tc.has_post ? 1U : 0U,
                                         .f16_normed = tc.f16_normed,
                                         .bf16_h_out = (tc.has_post && tc.bf16_carry) ? 1U : 0U,
                                         .mxfp8_normed = tc.mxfp8_mode};
    ggml_tensor* fused_corr =
        tc.has_post ? Place(kg::SinkhornCorridorPostCompact(c(), y_t, h_t, pin_t, cin_t, fn_t, s_t,
                                                            b_t, n_t, fused_p),
                            {}, &temps)
                    : Place(kg::SinkhornCorridorInitCompact(c(), h_t, fn_t, s_t, b_t, n_t, fused_p),
                            {}, &temps);
    ASSERT_NE(fused_corr, nullptr);
    const auto fused_layout =
        kg::SinkhornCorridorShape(kW, 4, static_cast<std::uint64_t>(tc.tokens), tc.has_post, is_f16,
                                  is_dual, tc.has_post && tc.bf16_carry, tc.mxfp8_mode);
    ASSERT_TRUE(fused_layout.has_value());
    EXPECT_EQ(ggml_nbytes(fused_corr), fused_layout->output_bytes);
    EXPECT_EQ(fused_layout->normed_mxfp8_off % 256U, 0U);
    EXPECT_EQ(fused_layout->normed_f16_off % 256U, 0U);
    EXPECT_EQ(fused_layout->post_off % 256U, 0U);
    EXPECT_EQ(fused_layout->comb_off % 256U, 0U);

    ASSERT_EQ(cudaMemset(fused_corr->data, 0x55, ggml_nbytes(fused_corr)), cudaSuccess);
    AwaitLegacySetup();
    ASSERT_TRUE(kg::RunSinkhornCorridorWithSchedule(launch(), ref_corr,
                                                    SinkhornCorridorSchedule::kPrefillStrip4)
                    .has_value());
    ASSERT_TRUE(kg::RunSinkhornCorridorWithSchedule(launch(), fused_corr,
                                                    SinkhornCorridorSchedule::kPrefillStrip4)
                    .has_value());
    ASSERT_TRUE(Finish());

    std::vector<std::uint8_t> h_ref_blob(ref_layout->output_bytes);
    std::vector<std::uint8_t> h_fused_blob(fused_layout->output_bytes);
    ASSERT_EQ(
        cudaMemcpy(h_ref_blob.data(), ref_corr->data, h_ref_blob.size(), cudaMemcpyDeviceToHost),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_fused_blob.data(), fused_corr->data, h_fused_blob.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    // Build reference MXFP8 from the reference F32 or F16-widened normed output.
    ggml_tensor* ref_q_src = nullptr;
    if (mxfp8_from_f16) {
      const std::uint64_t f16_off = is_dual ? ref_layout->normed_f16_off : ref_layout->normed_off;
      const auto* f16_ptr = reinterpret_cast<const ggml_fp16_t*>(h_ref_blob.data() + f16_off);
      std::vector<float> widened(static_cast<std::size_t>(kW * tc.tokens));
      for (std::size_t i = 0; i < widened.size(); ++i) {
        widened[i] = ggml_fp16_to_fp32(f16_ptr[i]);
      }
      ref_q_src = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kW, tc.tokens), widened, &temps);
    } else {
      ref_q_src =
          ggml_view_2d(c(), ref_corr, kW, tc.tokens, static_cast<std::size_t>(kW) * sizeof(float),
                       static_cast<std::size_t>(ref_layout->normed_off));
    }
    ggml_tensor* ref_q = Place(kg::Mxfp8Quantize(c(), ref_q_src), {}, &temps);
    ASSERT_NE(ref_q, nullptr);
    ASSERT_EQ(cudaMemset(ref_q->data, 0xAA, ggml_nbytes(ref_q)), cudaSuccess);
    AwaitLegacySetup();
    ASSERT_TRUE(kg::RunMxfp8Quantize(launch(), ref_q).has_value());
    ASSERT_TRUE(Finish());

    const llmp::kernels::device::mxfp8::RowsLayout rows_layout{
        .k = static_cast<std::uint64_t>(kW), .rows = static_cast<std::uint64_t>(tc.tokens)};
    std::vector<std::uint8_t> h_ref_q(rows_layout.bytes());
    ASSERT_EQ(cudaMemcpy(h_ref_q.data(), ref_q->data, h_ref_q.size(), cudaMemcpyDeviceToHost),
              cudaSuccess);

    // 1. Bit-exact MXFP8 codes and swizzled E8M0 scales (including zeroed padding rows).
    const std::size_t code_bytes =
        static_cast<std::size_t>(tc.tokens) * static_cast<std::size_t>(kW);
    const std::size_t scale_bytes = rows_layout.bytes() - rows_layout.scales();
    EXPECT_EQ(std::memcmp(h_ref_q.data(), h_fused_blob.data() + fused_layout->normed_mxfp8_off,
                          code_bytes),
              0)
        << "MXFP8 codes mismatch for f16_normed=" << tc.f16_normed << " mode=" << tc.mxfp8_mode
        << " T=" << tc.tokens << " post=" << tc.has_post;
    EXPECT_EQ(std::memcmp(h_ref_q.data() + rows_layout.scales(),
                          h_fused_blob.data() + fused_layout->normed_mxfp8_scales_off, scale_bytes),
              0)
        << "MXFP8 scales mismatch for f16_normed=" << tc.f16_normed << " mode=" << tc.mxfp8_mode
        << " T=" << tc.tokens << " post=" << tc.has_post;

    // 2. Bit-exact h_out, post_out, comb_out, and every retained normed buffer.
    if (tc.has_post) {
      const std::size_t h_bytes = static_cast<std::size_t>(kFlat * tc.tokens) *
                                  (tc.bf16_carry ? sizeof(ggml_bf16_t) : sizeof(float));
      EXPECT_EQ(std::memcmp(h_ref_blob.data() + ref_layout->h_off,
                            h_fused_blob.data() + fused_layout->h_off, h_bytes),
                0);
    }
    EXPECT_EQ(std::memcmp(h_ref_blob.data() + ref_layout->post_off,
                          h_fused_blob.data() + fused_layout->post_off,
                          static_cast<std::size_t>(4 * tc.tokens) * sizeof(float)),
              0);
    EXPECT_EQ(std::memcmp(h_ref_blob.data() + ref_layout->comb_off,
                          h_fused_blob.data() + fused_layout->comb_off,
                          static_cast<std::size_t>(16 * tc.tokens) * sizeof(float)),
              0);
    if (tc.mxfp8_mode != 1U) {
      const std::size_t prim_bytes =
          static_cast<std::size_t>(kW * tc.tokens) * (is_f16 ? sizeof(ggml_fp16_t) : sizeof(float));
      EXPECT_EQ(std::memcmp(h_ref_blob.data() + ref_layout->normed_off,
                            h_fused_blob.data() + fused_layout->normed_off, prim_bytes),
                0);
    }
    if (is_dual && tc.mxfp8_mode != 3U) {
      const std::size_t f16_bytes = static_cast<std::size_t>(kW * tc.tokens) * sizeof(ggml_fp16_t);
      EXPECT_EQ(std::memcmp(h_ref_blob.data() + ref_layout->normed_f16_off,
                            h_fused_blob.data() + fused_layout->normed_f16_off, f16_bytes),
                0);
    }

    FreeTemporary(temps);
  }
}

}  // namespace
