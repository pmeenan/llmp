// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <vector>

#include "format/tfq6.h"
#include "import/files.h"
#include "import/readers/tfq6.h"
#include "kernels/decode/tfq6_moe.h"
#include "kernels/reference/tfq6_ref.h"

namespace llmp {
namespace {

namespace kd = kernels::decode;
namespace ref = kernels::reference::tfq6;

std::uint16_t F32ToF16Bits(float f) {
  const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
  const std::uint32_t sign = (u >> 16U) & 0x8000U;
  const int exp = static_cast<int>((u >> 23U) & 0xFFU) - 127 + 15;
  const std::uint32_t mant = u & 0x7FFFFFU;
  if (exp <= 0) return static_cast<std::uint16_t>(sign);
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00U);
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10U) |
                                    ((mant + 0x1000U) >> 13U));
}

template <typename T>
struct DevBuf {
  T* ptr = nullptr;
  std::size_t count = 0;

  explicit DevBuf(std::size_t n) : count(n) {
    if (n > 0) {
      EXPECT_EQ(cudaMalloc(&ptr, n * sizeof(T)), cudaSuccess);
    }
  }
  ~DevBuf() {
    if (ptr) (void)cudaFree(ptr);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  void Upload(const std::vector<T>& src) {
    ASSERT_EQ(src.size(), count);
    if (count > 0) {
      ASSERT_EQ(cudaMemcpy(ptr, src.data(), count * sizeof(T), cudaMemcpyHostToDevice),
                cudaSuccess);
    }
  }
  std::vector<T> Download() const {
    std::vector<T> out(count);
    if (count > 0) {
      EXPECT_EQ(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost),
                cudaSuccess);
    }
    return out;
  }
};

struct HostMatrix {
  std::uint32_t r = 0;
  std::uint32_t c = 0;
  std::uint32_t rate_x2 = 0;
  std::vector<std::uint32_t> words;
  std::vector<std::uint16_t> scales;
  std::vector<std::uint16_t> su;
  std::vector<std::uint16_t> sv;
};

HostMatrix MakeHostMatrix(std::uint32_t r, std::uint32_t c, std::uint32_t rate_x2,
                          std::uint32_t seed) {
  HostMatrix m{.r = r, .c = c, .rate_x2 = rate_x2, .words = {}, .scales = {}, .su = {}, .sv = {}};
  std::mt19937 rng(seed);
  const auto wc = *format::Tfq6TensorU32Words(r, c, rate_x2);
  m.words.resize(static_cast<std::size_t>(wc));
  for (std::uint32_t& w : m.words) w = static_cast<std::uint32_t>(rng());
  const auto nsc = *format::Tfq6MatScales(r, c);
  m.scales.resize(static_cast<std::size_t>(nsc));
  std::uniform_real_distribution<float> sc_dist(0.05F, 0.2F);
  for (std::uint16_t& s : m.scales) s = F32ToF16Bits(sc_dist(rng));
  std::uniform_real_distribution<float> sv_dist(0.75F, 1.25F);
  m.su.resize(c);
  for (std::uint16_t& v : m.su) v = F32ToF16Bits(sv_dist(rng));
  m.sv.resize(r);
  for (std::uint16_t& v : m.sv) v = F32ToF16Bits(sv_dist(rng));
  return m;
}

float MaxRelErr(const std::vector<float>& got, const std::vector<float>& want) {
  float max_abs = 0.0F;
  float max_ref = 1.0F;
  for (std::size_t i = 0; i < got.size(); ++i) {
    max_abs = std::max(max_abs, std::fabs(got[i] - want[i]));
    max_ref = std::max(max_ref, std::fabs(want[i]));
  }
  return max_abs / max_ref;
}

TEST(Tfq6GpuTest, SingleMatrixAllRatesMatchCpuRef) {
  int dev = 0;
  ASSERT_EQ(cudaGetDevice(&dev), cudaSuccess);
  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> x_dist(-1.0F, 1.0F);
  constexpr std::uint32_t kR = 256;
  constexpr std::uint32_t kC = 256;
  constexpr std::uint32_t kM = 17;  // exercises full 16-row tile + 1-row tail tile

  std::vector<float> x(static_cast<std::size_t>(kM) * kC);
  for (float& v : x) v = x_dist(rng);
  DevBuf<float> d_x(x.size());
  d_x.Upload(x);
  DevBuf<float> d_y(static_cast<std::size_t>(kM) * kR);

  for (std::uint32_t r2 = 1; r2 <= 12; ++r2) {
    SCOPED_TRACE(r2);
    const HostMatrix hm = MakeHostMatrix(kR, kC, r2, 1000U + r2);
    DevBuf<std::uint32_t> d_w(hm.words.size());
    DevBuf<std::uint16_t> d_sc(hm.scales.size());
    DevBuf<std::uint16_t> d_su(hm.su.size());
    DevBuf<std::uint16_t> d_sv(hm.sv.size());
    d_w.Upload(hm.words);
    d_sc.Upload(hm.scales);
    d_su.Upload(hm.su);
    d_sv.Upload(hm.sv);
    kd::Tfq6MatrixDesc desc{.words = d_w.ptr,
                            .scales = d_sc.ptr,
                            .su = d_su.ptr,
                            .sv = d_sv.ptr,
                            .rows = kR,
                            .cols = kC,
                            .rate_x2 = r2};

    std::vector<float> want_a16(static_cast<std::size_t>(kM) * kR);
    std::vector<float> want_a8(static_cast<std::size_t>(kM) * kR);
    for (std::uint32_t m = 0; m < kM; ++m) {
      const auto xs = std::span(x).subspan(static_cast<std::size_t>(m) * kC, kC);
      ASSERT_TRUE(
          ref::MatvecRefF32(hm.words, hm.scales, kR, kC, r2, hm.su, hm.sv, xs, false,
                            std::span(want_a16).subspan(static_cast<std::size_t>(m) * kR, kR)));
      ASSERT_TRUE(
          ref::MatvecRefF32(hm.words, hm.scales, kR, kC, r2, hm.su, hm.sv, xs, true,
                            std::span(want_a8).subspan(static_cast<std::size_t>(m) * kR, kR)));
    }

    // A16 fallback (always supported).
    ASSERT_EQ(
        kd::LaunchTfq6MatMul(dev, desc, d_x.ptr, d_y.ptr, kM, kd::Tfq6KernelMode::kA16, nullptr),
        cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_LT(MaxRelErr(d_y.Download(), want_a16), 1e-5F);

    // A8 dp4a (when supported).
    kd::Tfq6KernelMode chosen{};
    if (kd::ResolveTfq6Mode(dev, kd::Tfq6KernelMode::kA8Dp4a, kM, chosen)) {
      ASSERT_EQ(kd::LaunchTfq6MatMul(dev, desc, d_x.ptr, d_y.ptr, kM, kd::Tfq6KernelMode::kA8Dp4a,
                                     nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_LT(MaxRelErr(d_y.Download(), want_a8), 1e-5F);
    }

    // A8 m16n8k32.s8 MMA (when supported).
    if (kd::ResolveTfq6Mode(dev, kd::Tfq6KernelMode::kA8Mma, kM, chosen)) {
      ASSERT_EQ(kd::LaunchTfq6MatMul(dev, desc, d_x.ptr, d_y.ptr, kM, kd::Tfq6KernelMode::kA8Mma,
                                     nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_LT(MaxRelErr(d_y.Download(), want_a8), 1e-5F);
    }
  }

  // Invalid arguments must fail loudly, never silently no-op.
  kd::Tfq6MatrixDesc bad{};
  EXPECT_NE(kd::LaunchTfq6MatMul(dev, bad, d_x.ptr, d_y.ptr, 1, kd::Tfq6KernelMode::kAuto, nullptr),
            cudaSuccess);
}

TEST(Tfq6GpuTest, GroupedMoeIndependentRatesAndGraphCapture) {
  int dev = 0;
  ASSERT_EQ(cudaGetDevice(&dev), cudaSuccess);
  constexpr std::uint32_t kE = 3;
  constexpr std::uint32_t kH = 128;
  constexpr std::uint32_t kI = 128;
  constexpr std::uint32_t kTopK = 2;
  constexpr std::uint32_t kToks = 20;  // exercises MMA tile + tail
  constexpr std::uint32_t kSlots = kToks * kTopK;
  const std::array<std::array<std::uint32_t, 3>, kE> rates = {{
      {1, 2, 3},
      {4, 1, 9},
      {5, 7, 1},
  }};

  std::vector<HostMatrix> gs, us, ds;
  std::vector<std::unique_ptr<DevBuf<std::uint32_t>>> dw;
  std::vector<std::unique_ptr<DevBuf<std::uint16_t>>> dmeta;
  std::vector<kd::Tfq6ExpertDesc> h_exp(kE);
  for (std::uint32_t e = 0; e < kE; ++e) {
    auto upload_mat = [&](const HostMatrix& hm) {
      auto bw = std::make_unique<DevBuf<std::uint32_t>>(hm.words.size());
      auto bsc = std::make_unique<DevBuf<std::uint16_t>>(hm.scales.size());
      auto bsu = std::make_unique<DevBuf<std::uint16_t>>(hm.su.size());
      auto bsv = std::make_unique<DevBuf<std::uint16_t>>(hm.sv.size());
      bw->Upload(hm.words);
      bsc->Upload(hm.scales);
      bsu->Upload(hm.su);
      bsv->Upload(hm.sv);
      kd::Tfq6MatrixDesc md{.words = bw->ptr,
                            .scales = bsc->ptr,
                            .su = bsu->ptr,
                            .sv = bsv->ptr,
                            .rows = hm.r,
                            .cols = hm.c,
                            .rate_x2 = hm.rate_x2};
      dw.push_back(std::move(bw));
      dmeta.push_back(std::move(bsc));
      dmeta.push_back(std::move(bsu));
      dmeta.push_back(std::move(bsv));
      return md;
    };
    gs.push_back(MakeHostMatrix(kI, kH, rates[e][0], 2000U + e));
    us.push_back(MakeHostMatrix(kI, kH, rates[e][1], 3000U + e));
    ds.push_back(MakeHostMatrix(kH, kI, rates[e][2], 4000U + e));
    h_exp[e].gate = upload_mat(gs.back());
    h_exp[e].up = upload_mat(us.back());
    h_exp[e].down = upload_mat(ds.back());
  }

  std::mt19937 rng(777);
  std::uniform_real_distribution<float> x_dist(-0.5F, 0.5F);
  std::vector<float> x(static_cast<std::size_t>(kToks) * kH);
  for (float& v : x) v = x_dist(rng);
  std::vector<std::int32_t> topk_ids(kSlots);
  std::vector<float> topk_w(kSlots);
  for (std::uint32_t t = 0; t < kToks; ++t) {
    topk_ids[(t * kTopK) + 0] = static_cast<std::int32_t>(t % kE);
    topk_ids[(t * kTopK) + 1] = static_cast<std::int32_t>((t + 1) % kE);
    topk_w[(t * kTopK) + 0] = 0.6F;
    topk_w[(t * kTopK) + 1] = 0.4F;
  }

  auto run_ref = [&](bool use_a8) {
    std::vector<float> out(static_cast<std::size_t>(kToks) * kH, 0.0F);
    std::vector<float> gv(kI), uv(kI), hv(kI), dv(kH);
    for (std::uint32_t t = 0; t < kToks; ++t) {
      const auto xr = std::span(x).subspan(static_cast<std::size_t>(t) * kH, kH);
      for (std::uint32_t k = 0; k < kTopK; ++k) {
        const auto slot = (t * kTopK) + k;
        const auto e = static_cast<std::size_t>(topk_ids[slot]);
        EXPECT_TRUE(ref::MatvecRefF32(gs[e].words, gs[e].scales, kI, kH, gs[e].rate_x2, gs[e].su,
                                      gs[e].sv, xr, use_a8, gv));
        EXPECT_TRUE(ref::MatvecRefF32(us[e].words, us[e].scales, kI, kH, us[e].rate_x2, us[e].su,
                                      us[e].sv, xr, use_a8, uv));
        for (std::uint32_t i = 0; i < kI; ++i) {
          hv[i] = ref::ActivateF32(gv[i], uv[i], ref::MoeActMode::kSwigluClamp, 10.0F, 0.0F);
        }
        EXPECT_TRUE(ref::MatvecRefF32(ds[e].words, ds[e].scales, kH, kI, ds[e].rate_x2, ds[e].su,
                                      ds[e].sv, hv, use_a8, dv));
        for (std::uint32_t i = 0; i < kH; ++i) {
          out[(static_cast<std::size_t>(t) * kH) + i] += topk_w[slot] * dv[i];
        }
      }
    }
    return out;
  };

  const auto want_a16 = run_ref(false);
  const auto want_a8 = run_ref(true);

  DevBuf<kd::Tfq6ExpertDesc> d_exp(kE);
  DevBuf<float> d_x(x.size());
  DevBuf<std::int32_t> d_ids(topk_ids.size());
  DevBuf<float> d_w(topk_w.size());
  DevBuf<float> d_inter(static_cast<std::size_t>(kSlots) * kI);
  DevBuf<float> d_down(static_cast<std::size_t>(kSlots) * kH);
  DevBuf<float> d_out(static_cast<std::size_t>(kToks) * kH);
  d_exp.Upload(h_exp);
  d_x.Upload(x);
  d_ids.Upload(topk_ids);
  d_w.Upload(topk_w);

  // A16 fallback.
  ASSERT_EQ(kd::LaunchTfq6MoeForward(dev, d_exp.ptr, kE, d_x.ptr, d_ids.ptr, d_w.ptr, d_inter.ptr,
                                     d_down.ptr, d_out.ptr, kToks, kTopK, kH, kI,
                                     kd::Tfq6MoeActMode::kSwigluClamp, 10.0F, 0.0F,
                                     kd::Tfq6KernelMode::kA16, nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_LT(MaxRelErr(d_out.Download(), want_a16), 1e-5F);

  // A8 dp4a.
  kd::Tfq6KernelMode chosen{};
  if (kd::ResolveTfq6Mode(dev, kd::Tfq6KernelMode::kA8Dp4a, kToks, chosen)) {
    ASSERT_EQ(kd::LaunchTfq6MoeForward(dev, d_exp.ptr, kE, d_x.ptr, d_ids.ptr, d_w.ptr, d_inter.ptr,
                                       d_down.ptr, d_out.ptr, kToks, kTopK, kH, kI,
                                       kd::Tfq6MoeActMode::kSwigluClamp, 10.0F, 0.0F,
                                       kd::Tfq6KernelMode::kA8Dp4a, nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_LT(MaxRelErr(d_out.Download(), want_a8), 1e-5F);
  }

  // A8 m16n8k32.s8 prefill + CUDA-graph capture, replay, & bit-exact determinism.
  if (kd::ResolveTfq6Mode(dev, kd::Tfq6KernelMode::kA8Mma, kToks, chosen)) {
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), cudaSuccess);
    ASSERT_EQ(kd::LaunchTfq6MoeForward(dev, d_exp.ptr, kE, d_x.ptr, d_ids.ptr, d_w.ptr, d_inter.ptr,
                                       d_down.ptr, d_out.ptr, kToks, kTopK, kH, kI,
                                       kd::Tfq6MoeActMode::kSwigluClamp, 10.0F, 0.0F,
                                       kd::Tfq6KernelMode::kA8Mma, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    const std::vector<float> run1 = d_out.Download();
    EXPECT_LT(MaxRelErr(run1, want_a8), 1e-4F);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    const std::vector<float> run2 = d_out.Download();
    ASSERT_EQ(run1.size(), run2.size());
    EXPECT_EQ(std::memcmp(run1.data(), run2.data(), run1.size() * sizeof(float)), 0)
        << "A8 MMA prefill must be bit-exact repeatable across runs";
    (void)cudaGraphExecDestroy(exec);
    (void)cudaGraphDestroy(graph);
    (void)cudaStreamDestroy(stream);
  }

  // Missing or mismatched selected expert must poison that token's output with NaN (D-008),
  // never silently drop the expert or read stale scratch.
  h_exp[0].down.words = nullptr;
  d_exp.Upload(h_exp);
  for (const auto mode :
       {kd::Tfq6KernelMode::kA16, kd::Tfq6KernelMode::kA8Dp4a, kd::Tfq6KernelMode::kA8Mma}) {
    if (!kd::ResolveTfq6Mode(dev, mode, kToks, chosen)) continue;
    ASSERT_EQ(
        kd::LaunchTfq6MoeForward(dev, d_exp.ptr, kE, d_x.ptr, d_ids.ptr, d_w.ptr, d_inter.ptr,
                                 d_down.ptr, d_out.ptr, kToks, kTopK, kH, kI,
                                 kd::Tfq6MoeActMode::kSwigluClamp, 10.0F, 0.0F, mode, nullptr),
        cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const std::vector<float> got = d_out.Download();
    for (std::uint32_t t = 0; t < kToks; ++t) {
      bool uses_e0 = false;
      for (std::uint32_t k = 0; k < kTopK; ++k) {
        if (topk_ids[(t * kTopK) + k] == 0) uses_e0 = true;
      }
      if (uses_e0) {
        EXPECT_TRUE(std::isnan(got[t * kH])) << "mode=" << static_cast<int>(mode) << " tok=" << t;
      } else {
        EXPECT_TRUE(std::isfinite(got[t * kH]))
            << "mode=" << static_cast<int>(mode) << " tok=" << t;
      }
    }
  }
}

TEST(Tfq6GpuTest, NanPropagationA8EligibleAndLargeM) {
  int dev = 0;
  ASSERT_EQ(cudaGetDevice(&dev), cudaSuccess);
  constexpr std::uint32_t kR = 128;
  constexpr std::uint32_t kC = 128;
  const HostMatrix hm = MakeHostMatrix(kR, kC, /*rate_x2=*/1, 5555U);
  DevBuf<std::uint32_t> d_w(hm.words.size());
  DevBuf<std::uint16_t> d_sc(hm.scales.size());
  DevBuf<std::uint16_t> d_su(hm.su.size());
  DevBuf<std::uint16_t> d_sv(hm.sv.size());
  d_w.Upload(hm.words);
  d_sc.Upload(hm.scales);
  d_su.Upload(hm.su);
  d_sv.Upload(hm.sv);
  kd::Tfq6MatrixDesc desc{.words = d_w.ptr,
                          .scales = d_sc.ptr,
                          .su = d_su.ptr,
                          .sv = d_sv.ptr,
                          .rows = kR,
                          .cols = kC,
                          .rate_x2 = 1,
                          .a8_eligible = true};

  // NaN in row 0 must propagate to all outputs in row 0 while row 1 remains finite.
  constexpr std::uint32_t kM = 16;
  std::vector<float> x(static_cast<std::size_t>(kM) * kC, 0.25F);
  x[7] = std::numeric_limits<float>::quiet_NaN();
  DevBuf<float> d_x(x.size());
  DevBuf<float> d_y(static_cast<std::size_t>(kM) * kR);
  d_x.Upload(x);
  for (const auto mode :
       {kd::Tfq6KernelMode::kA16, kd::Tfq6KernelMode::kA8Dp4a, kd::Tfq6KernelMode::kA8Mma}) {
    kd::Tfq6KernelMode chosen{};
    if (!kd::ResolveTfq6Mode(dev, mode, kM, chosen)) continue;
    ASSERT_EQ(kd::LaunchTfq6MatMul(dev, desc, d_x.ptr, d_y.ptr, kM, mode, nullptr), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const std::vector<float> got = d_y.Download();
    for (std::uint32_t c = 0; c < kR; ++c) {
      EXPECT_TRUE(std::isnan(got[c])) << "mode=" << static_cast<int>(mode) << " col=" << c;
      EXPECT_TRUE(std::isfinite(got[kR + c])) << "mode=" << static_cast<int>(mode) << " col=" << c;
    }
  }

  // a8_eligible=false must refuse explicit A8 modes and force A16 under kAuto.
  std::vector<float> x_clean(static_cast<std::size_t>(kM) * kC, 0.25F);
  d_x.Upload(x_clean);
  std::vector<float> want_a16(static_cast<std::size_t>(kM) * kR);
  for (std::uint32_t m = 0; m < kM; ++m) {
    ASSERT_TRUE(ref::MatvecRefF32(hm.words, hm.scales, kR, kC, 1, hm.su, hm.sv,
                                  std::span(x_clean).subspan(m * kC, kC), false,
                                  std::span(want_a16).subspan(m * kR, kR)));
  }
  desc.a8_eligible = false;
  EXPECT_EQ(
      kd::LaunchTfq6MatMul(dev, desc, d_x.ptr, d_y.ptr, kM, kd::Tfq6KernelMode::kA8Dp4a, nullptr),
      static_cast<int>(cudaErrorNotSupported));
  EXPECT_EQ(
      kd::LaunchTfq6MatMul(dev, desc, d_x.ptr, d_y.ptr, kM, kd::Tfq6KernelMode::kA8Mma, nullptr),
      static_cast<int>(cudaErrorNotSupported));
  ASSERT_EQ(
      kd::LaunchTfq6MatMul(dev, desc, d_x.ptr, d_y.ptr, kM, kd::Tfq6KernelMode::kAuto, nullptr),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_LT(MaxRelErr(d_y.Download(), want_a16), 1e-5F);

  // Large M (> 65535) must succeed because M lives on gridDim.x, not gridDim.y.
  desc.a8_eligible = true;
  constexpr std::uint32_t kLargeM = 66000U;
  std::vector<float> x_large(static_cast<std::size_t>(kLargeM) * kC, 0.125F);
  DevBuf<float> d_xl(x_large.size());
  DevBuf<float> d_yl(static_cast<std::size_t>(kLargeM) * kR);
  d_xl.Upload(x_large);
  kd::Tfq6KernelMode chosen{};
  if (kd::ResolveTfq6Mode(dev, kd::Tfq6KernelMode::kA8Dp4a, kLargeM, chosen)) {
    ASSERT_EQ(kd::LaunchTfq6MatMul(dev, desc, d_xl.ptr, d_yl.ptr, kLargeM,
                                   kd::Tfq6KernelMode::kA8Dp4a, nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> want_row(kR);
    ASSERT_TRUE(ref::MatvecRefF32(hm.words, hm.scales, kR, kC, 1, hm.su, hm.sv,
                                  std::span(x_large).subspan(0, kC), true, want_row));
    std::vector<float> got_last(kR);
    ASSERT_EQ(cudaMemcpy(got_last.data(), d_yl.ptr + (static_cast<std::size_t>(kLargeM - 1U) * kR),
                         kR * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_LT(MaxRelErr(got_last, want_row), 1e-5F);
  }
}

TEST(Tfq6GpuTest, RealArchivedTffp6SliceMatchesCpuRef) {
  const std::filesystem::path shard_path =
      "/mnt/llm/checkpoints/hf/TensorFold/"
      "DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw@8ad7784ba0d7b93e30e97a33f67be12369b1e308/"
      "moe_L00.tffp6";
  if (!std::filesystem::exists(shard_path)) {
    GTEST_SKIP() << "Archived TFQ6 checkpoint not mounted";
  }
  int dev = 0;
  ASSERT_EQ(cudaGetDevice(&dev), cudaSuccess);
  auto parsed = import::ValidateTfp6File(shard_path, false);
  ASSERT_TRUE(parsed.has_value()) << parsed.error().ToString();
  auto opened = import::OpenCheckpointFile(shard_path, 0U);
  ASSERT_TRUE(opened.has_value()) << opened.error().ToString();

  const auto& ti = parsed->tensors[0];
  std::vector<std::uint32_t> words(static_cast<std::size_t>(ti.word_count));
  std::vector<std::uint16_t> scales(static_cast<std::size_t>(ti.scales_bytes / 2ULL));
  std::vector<std::uint16_t> su(ti.c);
  std::vector<std::uint16_t> sv(ti.r);
  ASSERT_TRUE(import::ReadExactly(opened->fd.get(), ti.codes_file_offset,
                                  std::as_writable_bytes(std::span(words)), 0U)
                  .has_value());
  ASSERT_TRUE(import::ReadExactly(opened->fd.get(), ti.scales_file_offset,
                                  std::as_writable_bytes(std::span(scales)), 0U)
                  .has_value());
  ASSERT_TRUE(import::ReadExactly(opened->fd.get(), ti.su_file_offset,
                                  std::as_writable_bytes(std::span(su)), 0U)
                  .has_value());
  ASSERT_TRUE(import::ReadExactly(opened->fd.get(), ti.sv_file_offset,
                                  std::as_writable_bytes(std::span(sv)), 0U)
                  .has_value());

  std::mt19937 rng(99);
  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> x(ti.c);
  for (float& v : x) v = dist(rng);
  std::vector<float> want_a8(ti.r);
  ASSERT_TRUE(ref::MatvecRefF32(words, scales, ti.r, ti.c, ti.rate_x2, su, sv, x, true, want_a8));

  DevBuf<std::uint32_t> d_w(words.size());
  DevBuf<std::uint16_t> d_sc(scales.size());
  DevBuf<std::uint16_t> d_su(su.size());
  DevBuf<std::uint16_t> d_sv(sv.size());
  DevBuf<float> d_x(x.size());
  DevBuf<float> d_y(ti.r);
  d_w.Upload(words);
  d_sc.Upload(scales);
  d_su.Upload(su);
  d_sv.Upload(sv);
  d_x.Upload(x);
  kd::Tfq6MatrixDesc desc{.words = d_w.ptr,
                          .scales = d_sc.ptr,
                          .su = d_su.ptr,
                          .sv = d_sv.ptr,
                          .rows = ti.r,
                          .cols = ti.c,
                          .rate_x2 = ti.rate_x2};
  ASSERT_EQ(
      kd::LaunchTfq6MatMul(dev, desc, d_x.ptr, d_y.ptr, 1, kd::Tfq6KernelMode::kAuto, nullptr),
      cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_LT(MaxRelErr(d_y.Download(), want_a8), 1e-5F);
}

}  // namespace
}  // namespace llmp
