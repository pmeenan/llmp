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
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "base/bytes.h"
#include "ggml.h"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/hc_norm.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/sinkhorn.h"
#include "kernels/ggml/sinkhorn_corridor.h"
#include "kernels/ggml/tensors.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

namespace {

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
  cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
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

}  // namespace
