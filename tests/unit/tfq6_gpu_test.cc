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
#include "ir/op.h"
#include "kernels/common/selected_operation.h"
#include "kernels/common/tensor_ref.h"
#include "kernels/decode/selected_tfq6.h"
#include "kernels/decode/tfq6_moe.h"
#include "kernels/reference/tfq6_ref.h"
#include "providers/cuda/cuda_device_execution.h"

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
    EXPECT_TRUE(std::isfinite(got[i])) << i;
    EXPECT_TRUE(std::isfinite(want[i])) << i;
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

template <std::uint32_t kH, std::uint32_t kI>
void CheckGroupedMoe(unsigned seed, float mean) {
  int dev = 0;
  ASSERT_EQ(cudaGetDevice(&dev), cudaSuccess);
  constexpr std::uint32_t kE = 5;
  constexpr std::uint32_t kTopK = 2;
  constexpr std::uint32_t kToks = 20;  // exercises MMA tile + tail
  constexpr std::uint32_t kSlots = kToks * kTopK;
  const std::array<std::array<std::uint32_t, 3>, kE> rates = {{
      {1, 2, 3},
      {4, 1, 9},
      {5, 7, 1},
      {6, 8, 10},
      {11, 12, 2},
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

  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> x_dist(-0.5F, 0.5F);
  std::vector<float> x(static_cast<std::size_t>(kToks) * kH);
  for (float& v : x) v = mean + x_dist(rng);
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

  DevBuf<std::uint8_t> aux(kd::Tfq6DecodeBytes(kSlots, kToks, kH, kI));
  for (auto mode : {kd::Tfq6KernelMode::kA8Dp4a, kd::Tfq6KernelMode::kA8Mma}) {
    if (kd::ResolveTfq6Mode(dev, mode, kToks, chosen)) {
      cudaStream_t stream = nullptr;
      ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), cudaSuccess);
      ASSERT_EQ(kd::LaunchTfq6MoeForward(dev, d_exp.ptr, kE, d_x.ptr, d_ids.ptr, d_w.ptr,
                                         d_inter.ptr, d_down.ptr, d_out.ptr, kToks, kTopK, kH, kI,
                                         kd::Tfq6MoeActMode::kSwigluClamp, 10.0F, 0.0F, mode,
                                         stream, aux.ptr),
                cudaSuccess);
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), cudaSuccess);
      const auto replay = [&] {
        ASSERT_EQ(cudaMemsetAsync(d_out.ptr, 0xff, d_out.count * sizeof(float), stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemsetAsync(aux.ptr, 0xff, aux.count, stream), cudaSuccess);
        ASSERT_EQ(cudaMemsetAsync(d_down.ptr, 0xff, d_down.count * sizeof(float), stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemsetAsync(d_inter.ptr, 0xff, d_inter.count * sizeof(float), stream),
                  cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      };
      replay();
      const std::vector<float> run1 = d_out.Download();
      EXPECT_LT(MaxRelErr(run1, want_a8), mode == kd::Tfq6KernelMode::kA8Dp4a ? 1e-5F : 1e-4F)
          << "mode=" << static_cast<int>(mode);
      replay();
      const std::vector<float> run2 = d_out.Download();
      for (const float value : run2) ASSERT_TRUE(std::isfinite(value));
      ASSERT_EQ(run1.size(), run2.size());
      EXPECT_EQ(std::memcmp(run1.data(), run2.data(), run1.size() * sizeof(float)), 0)
          << "A8 MoE must be bit-exact repeatable across runs";
      if (mode == kd::Tfq6KernelMode::kA8Dp4a) {
        auto invalid = topk_ids;
        invalid[0] = -1;
        invalid[3] = static_cast<std::int32_t>(kE);
        d_ids.Upload(invalid);
        replay();
        const auto poisoned = d_out.Download();
        for (std::size_t i = 0; i < 2 * kH; ++i) ASSERT_TRUE(std::isnan(poisoned[i]));
        for (std::size_t i = 2 * kH; i < poisoned.size(); ++i)
          ASSERT_TRUE(std::isfinite(poisoned[i]));
        d_ids.Upload(topk_ids);
      }
      (void)cudaGraphExecDestroy(exec);
      (void)cudaGraphDestroy(graph);
      (void)cudaStreamDestroy(stream);
    }
  }
  // Missing or mismatched selected expert must poison that token's output with NaN (D-008),
  // never silently drop the expert or read stale scratch.
  h_exp[0].down.words = nullptr;
  d_exp.Upload(h_exp);
  for (const auto mode :
       {kd::Tfq6KernelMode::kA16, kd::Tfq6KernelMode::kA8Dp4a, kd::Tfq6KernelMode::kA8Mma}) {
    if (!kd::ResolveTfq6Mode(dev, mode, kToks, chosen)) continue;
    ASSERT_EQ(kd::LaunchTfq6MoeForward(dev, d_exp.ptr, kE, d_x.ptr, d_ids.ptr, d_w.ptr, d_inter.ptr,
                                       d_down.ptr, d_out.ptr, kToks, kTopK, kH, kI,
                                       kd::Tfq6MoeActMode::kSwigluClamp, 10.0F, 0.0F, mode, nullptr,
                                       aux.ptr),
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
        for (unsigned col = 0; col < kH; ++col)
          EXPECT_TRUE(std::isfinite(got[t * kH + col]))
              << "mode=" << static_cast<int>(mode) << " tok=" << t;
      }
    }
  }
}

TEST(Tfq6GpuTest, GroupedMoeIndependentRatesAndGraphCapture) {
  CheckGroupedMoe<640, 384>(777, 0.0F);
  CheckGroupedMoe<640, 384>(1234, 0.25F);
  CheckGroupedMoe<384, 640>(5678, -0.25F);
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

TEST(Tfq6GpuTest, SelectedTfq6SourceRegistersCapabilityGatedDeclarations) {
  auto src = kd::Tfq6SelectedSource();
  ASSERT_TRUE(src.has_value()) << src.error();
  const auto decls = (*src)->Implementations();
  ASSERT_EQ(decls.size(), 6U);
  for (const auto& d : decls) {
    ASSERT_TRUE(d.capability.has_value());
    EXPECT_EQ(d.capability->device.min_arch, 0U) << d.name;
    EXPECT_EQ(d.capability->device.max_arch, std::numeric_limits<std::uint32_t>::max()) << d.name;
    EXPECT_TRUE(d.capability->capturable) << d.name;
    EXPECT_TRUE((*src)->Owns(d.name)) << d.name;
  }
  const auto find = [&](std::string_view name) {
    return std::ranges::find(decls, name, &execution::Implementation::name);
  };
  const auto vec_dp4a = find("llmp.decode.vector.tfq6.tfq6_tiles");
  const auto mat_mma = find("llmp.decode.matrix.tfq6.tfq6_tiles");
  const auto vec_a16 = find("llmp.decode.vector.tfq6.tfq6_tiles.a16");
  const auto moe_dp4a = find("llmp.decode.moe.tfq6.tfq6_tiles");
  const auto moe_mma = find("llmp.decode.moe.tfq6.tfq6_tiles.mma");
  const auto moe_a16 = find("llmp.decode.moe.tfq6.tfq6_tiles.a16");
  ASSERT_NE(vec_dp4a, decls.end());
  ASSERT_NE(mat_mma, decls.end());
  ASSERT_NE(vec_a16, decls.end());
  ASSERT_NE(moe_dp4a, decls.end());
  ASSERT_NE(moe_mma, decls.end());
  ASSERT_NE(moe_a16, decls.end());
  EXPECT_EQ(vec_dp4a->capability->device.needs, execution::kDp4a);
  EXPECT_EQ(mat_mma->capability->device.needs, execution::kInt8Mma | execution::kBf16Mma);
  EXPECT_EQ(vec_a16->capability->device.needs, 0U);
  EXPECT_EQ(moe_dp4a->capability->device.needs, execution::kDp4a);
  EXPECT_EQ(moe_mma->capability->device.needs, execution::kInt8Mma | execution::kBf16Mma);
  EXPECT_EQ(moe_a16->capability->device.needs, 0U);
  EXPECT_GT((*src)->persistent_bytes(), 0U);
}

struct FakeTfqTensor {
  kernels::TensorFacts facts{};
};

kernels::TensorFacts ReadFakeTfqTensor(const void* h) {
  return static_cast<const FakeTfqTensor*>(h)->facts;
}

kernels::TensorRef MakeTfqRef(const FakeTfqTensor& t) {
  return kernels::TensorRef(&t, &ReadFakeTfqTensor);
}

TEST(Tfq6GpuTest, SelectedTfq6MatMulAndMoeExecutionAndCaptureSafety) {
  int dev = 0;
  ASSERT_EQ(cudaGetDevice(&dev), cudaSuccess);
  auto src = kd::Tfq6SelectedSource();
  ASSERT_TRUE(src.has_value()) << src.error();
  const auto decls = (*src)->Implementations();
  const auto find_decl = [&](std::string_view name) -> const execution::Implementation& {
    const auto it = std::ranges::find(decls, name, &execution::Implementation::name);
    EXPECT_NE(it, decls.end()) << name;
    return *it;
  };

  auto exec = providers::cuda::OpenDeviceExecution(dev);
  ASSERT_TRUE(exec.has_value()) << exec.error().detail;
  auto stream_id = (*exec)->CreateStream();
  ASSERT_TRUE(stream_id.has_value()) << stream_id.error().detail;
  auto native = (*exec)->Submission(*stream_id);
  ASSERT_TRUE(native.has_value()) << native.error().detail;
  auto* cuda_stream = static_cast<cudaStream_t>(native->handle);

  const std::uint64_t pers_bytes = (*src)->persistent_bytes();
  DevBuf<std::byte> d_pers(pers_bytes);
  ASSERT_EQ(cudaMemset(d_pers.ptr, 0, pers_bytes), cudaSuccess);
  kernels::SelectedWorkspace pers_ws{.base = reinterpret_cast<std::uint64_t>(d_pers.ptr),
                                     .bytes = pers_bytes};
  auto launch = (*src)->Launch(dev, **exec, *stream_id, pers_ws);
  ASSERT_TRUE(launch.has_value()) << launch.error().detail;

  auto make_dense_desc = [](format::Encoding enc, std::array<std::uint64_t, 4> ne,
                            std::uint64_t elem_bytes) {
    ir::TensorDesc d;
    d.format.encoding = enc;
    d.format.layout = format::Layout::kDense;
    d.format.shape.ne = ne;
    d.format.shape.rank = ne[2] > 1 ? 3 : 2;
    d.nb[0] = elem_bytes;
    d.nb[1] = d.nb[0] * ne[0];
    d.nb[2] = d.nb[1] * ne[1];
    d.nb[3] = d.nb[2] * ne[2];
    return d;
  };
  auto make_dense_facts = [](kernels::StorageType type, std::array<std::int64_t, 4> ne, void* ptr,
                             std::uint64_t elem_bytes) {
    kernels::TensorFacts f;
    f.type = type;
    f.ne = ne;
    f.nb[0] = elem_bytes;
    f.nb[1] = f.nb[0] * static_cast<std::uint64_t>(ne[0]);
    f.nb[2] = f.nb[1] * static_cast<std::uint64_t>(ne[1]);
    f.nb[3] = f.nb[2] * static_cast<std::uint64_t>(ne[2]);
    f.data = ptr;
    f.element_bytes = elem_bytes;
    f.row_bytes = f.nb[1];
    f.elements = ne[0] * ne[1] * ne[2] * ne[3];
    f.bytes = f.nb[3] * static_cast<std::uint64_t>(ne[3]);
    f.extent = f.bytes;
    f.contiguous = true;
    f.current = true;
    return f;
  };

  // --- 1. MatMul: tfq6_a8=true (dp4a), tfq6_a8=false (A8 refused, A16 runs), ne[2]>1 refused ---
  constexpr std::uint32_t kR = 128;
  constexpr std::uint32_t kC = 128;
  constexpr std::uint32_t kM = 2;
  const HostMatrix hm = MakeHostMatrix(kR, kC, /*rate_x2=*/3, 8100U);
  DevBuf<std::uint32_t> dw(hm.words.size());
  DevBuf<std::uint16_t> dsc(hm.scales.size());
  DevBuf<std::uint16_t> dsu(hm.su.size());
  DevBuf<std::uint16_t> dsv(hm.sv.size());
  dw.Upload(hm.words);
  dsc.Upload(hm.scales);
  dsu.Upload(hm.su);
  dsv.Upload(hm.sv);

  std::mt19937 rng(8101U);
  std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
  std::vector<float> hx(static_cast<std::size_t>(kM) * kC);
  for (float& v : hx) v = dist(rng);
  DevBuf<float> dx(hx.size());
  DevBuf<float> dy(static_cast<std::size_t>(kM) * kR);
  dx.Upload(hx);

  std::vector<float> want_a8(static_cast<std::size_t>(kM) * kR);
  std::vector<float> want_a16(static_cast<std::size_t>(kM) * kR);
  for (std::uint32_t m = 0; m < kM; ++m) {
    const auto xs = std::span(hx).subspan(static_cast<std::size_t>(m) * kC, kC);
    ASSERT_TRUE(ref::MatvecRefF32(hm.words, hm.scales, kR, kC, 3, hm.su, hm.sv, xs, true,
                                  std::span(want_a8).subspan(m * kR, kR)));
    ASSERT_TRUE(ref::MatvecRefF32(hm.words, hm.scales, kR, kC, 3, hm.su, hm.sv, xs, false,
                                  std::span(want_a16).subspan(m * kR, kR)));
  }

  FakeTfqTensor fw{.facts =
                       make_dense_facts(kernels::StorageType::kOther, {kC, kR, 1, 1}, dw.ptr, 4)};
  FakeTfqTensor fsc{.facts = make_dense_facts(
                        kernels::StorageType::kF16,
                        {static_cast<std::int64_t>(hm.scales.size()), 1, 1, 1}, dsc.ptr, 2)};
  FakeTfqTensor fsu{.facts =
                        make_dense_facts(kernels::StorageType::kF16, {kC, 1, 1, 1}, dsu.ptr, 2)};
  FakeTfqTensor fsv{.facts =
                        make_dense_facts(kernels::StorageType::kF16, {kR, 1, 1, 1}, dsv.ptr, 2)};
  FakeTfqTensor fx{.facts =
                       make_dense_facts(kernels::StorageType::kF32, {kC, kM, 1, 1}, dx.ptr, 4)};
  FakeTfqTensor fy{.facts =
                       make_dense_facts(kernels::StorageType::kF32, {kR, kM, 1, 1}, dy.ptr, 4)};

  auto make_wop = [&](std::uint64_t cols, std::uint64_t rows, std::uint64_t depth,
                      std::uint8_t rate_x2, bool a8, const FakeTfqTensor& w,
                      const FakeTfqTensor& sc, const FakeTfqTensor& su, const FakeTfqTensor& sv) {
    kernels::SelectedOperand op;
    op.desc.format.encoding = format::Encoding::kTfq6;
    op.desc.format.layout = format::Layout::kTfq6Tiles;
    op.desc.format.params.tfq6_rate_x2 = rate_x2;
    op.desc.format.params.tfq6_a8 = a8;
    op.desc.format.shape.ne = {cols, rows, depth, 1};
    op.desc.format.shape.rank = depth > 1 ? 3 : 2;
    op.parts = {
        {.role = format::PartRole::kCodes, .tensor = MakeTfqRef(w)},
        {.role = format::PartRole::kBlockScales, .tensor = MakeTfqRef(sc)},
        {.role = format::PartRole::kInputSigns, .tensor = MakeTfqRef(su)},
        {.role = format::PartRole::kOutputSigns, .tensor = MakeTfqRef(sv)},
    };
    return op;
  };

  auto make_dense_op = [&](format::Encoding enc, std::array<std::uint64_t, 4> ne,
                           std::uint64_t elem_bytes, const FakeTfqTensor& t) {
    kernels::SelectedOperand op;
    op.desc = make_dense_desc(enc, ne, elem_bytes);
    op.tensor = MakeTfqRef(t);
    return op;
  };
  ir::Node mm_node;
  mm_node.key = ir::Primitive(ir::Op::kMatMul);
  const auto op_x = make_dense_op(format::Encoding::kF32, {kC, kM, 1, 1}, 4, fx);
  const auto op_y = make_dense_op(format::Encoding::kF32, {kR, kM, 1, 1}, 4, fy);

  const auto& vec_dp4a = find_decl("llmp.decode.vector.tfq6.tfq6_tiles");
  const auto& vec_a16 = find_decl("llmp.decode.vector.tfq6.tfq6_tiles.a16");
  auto op_w_a8 = make_wop(kC, kR, 1, 3, true, fw, fsc, fsu, fsv);
  auto op_w_a16 = make_wop(kC, kR, 1, 3, false, fw, fsc, fsu, fsv);
  auto op_w_3d = make_wop(kC, kR, 2, 3, true, fw, fsc, fsu, fsv);

  // Refusals: tfq6_a8=false on A8 decl, ne[2]>1 on MatMul.
  EXPECT_FALSE((*src)->Lower(vec_dp4a, mm_node, std::array{op_w_a16, op_x}, std::array{op_y}));
  EXPECT_FALSE((*src)->Lower(vec_dp4a, mm_node, std::array{op_w_3d, op_x}, std::array{op_y}));
  EXPECT_FALSE((*src)->Lower(vec_a16, mm_node, std::array{op_w_3d, op_x}, std::array{op_y}));

  // Zero weight address refused by Bind().
  FakeTfqTensor fw_zero = fw;
  fw_zero.facts.data = nullptr;
  auto op_w_zero = make_wop(kC, kR, 1, 3, true, fw_zero, fsc, fsu, fsv);
  auto zero_call = (*src)->Lower(vec_dp4a, mm_node, std::array{op_w_zero, op_x}, std::array{op_y});
  ASSERT_TRUE(zero_call.has_value()) << zero_call.error().detail;
  EXPECT_FALSE((*zero_call)->Bind(vec_dp4a, **launch, {}));

  // Execute A8 dp4a MatMul through Lower -> Bind -> Run.
  auto mm_a8_call = (*src)->Lower(vec_dp4a, mm_node, std::array{op_w_a8, op_x}, std::array{op_y});
  ASSERT_TRUE(mm_a8_call.has_value()) << mm_a8_call.error().detail;
  auto mm_a8_bound = (*mm_a8_call)->Bind(vec_dp4a, **launch, {});
  ASSERT_TRUE(mm_a8_bound.has_value()) << mm_a8_bound.error().detail;
  ASSERT_TRUE((*mm_a8_bound)->Run(*native).has_value());
  ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
  EXPECT_LT(MaxRelErr(dy.Download(), want_a8), 1e-5F);

  // Execute A16 fallback MatMul when tfq6_a8=false.
  auto mm_a16_call = (*src)->Lower(vec_a16, mm_node, std::array{op_w_a16, op_x}, std::array{op_y});
  ASSERT_TRUE(mm_a16_call.has_value()) << mm_a16_call.error().detail;
  auto mm_a16_bound = (*mm_a16_call)->Bind(vec_a16, **launch, {});
  ASSERT_TRUE(mm_a16_bound.has_value()) << mm_a16_bound.error().detail;
  ASSERT_TRUE((*mm_a16_bound)->Run(*native).has_value());
  ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
  EXPECT_LT(MaxRelErr(dy.Download(), want_a16), 1e-5F);

  // --- 2. MoE: capture-before-eager-Run -> BeforeReplay() -> replay & eager Run ---
  constexpr std::uint32_t kE = 2;
  constexpr std::uint32_t kTopK = 2;
  constexpr std::uint32_t kToks = 3;
  std::vector<HostMatrix> gs, us, ds;
  std::vector<std::unique_ptr<DevBuf<std::uint32_t>>> moe_dw;
  std::vector<std::unique_ptr<DevBuf<std::uint16_t>>> moe_meta;
  std::array<std::vector<std::uint64_t>, 3> addrs_w, addrs_sc, addrs_su, addrs_sv;
  std::array<std::vector<std::uint8_t>, 3> slice_r2;
  for (std::uint32_t e = 0; e < kE; ++e) {
    const std::array<std::uint32_t, 3> r2s = {1U + e, 2U + e, 3U + e};
    for (std::size_t j = 0; j < 3; ++j) {
      HostMatrix hm_e =
          MakeHostMatrix(kR, kC, r2s[j], 9000U + (e * 10U) + static_cast<std::uint32_t>(j));
      auto bw = std::make_unique<DevBuf<std::uint32_t>>(hm_e.words.size());
      auto bsc = std::make_unique<DevBuf<std::uint16_t>>(hm_e.scales.size());
      auto bsu = std::make_unique<DevBuf<std::uint16_t>>(hm_e.su.size());
      auto bsv = std::make_unique<DevBuf<std::uint16_t>>(hm_e.sv.size());
      bw->Upload(hm_e.words);
      bsc->Upload(hm_e.scales);
      bsu->Upload(hm_e.su);
      bsv->Upload(hm_e.sv);
      addrs_w[j].push_back(reinterpret_cast<std::uint64_t>(bw->ptr));
      addrs_sc[j].push_back(reinterpret_cast<std::uint64_t>(bsc->ptr));
      addrs_su[j].push_back(reinterpret_cast<std::uint64_t>(bsu->ptr));
      addrs_sv[j].push_back(reinterpret_cast<std::uint64_t>(bsv->ptr));
      slice_r2[j].push_back(static_cast<std::uint8_t>(r2s[j]));
      moe_dw.push_back(std::move(bw));
      moe_meta.push_back(std::move(bsc));
      moe_meta.push_back(std::move(bsu));
      moe_meta.push_back(std::move(bsv));
      if (j == 0)
        gs.push_back(std::move(hm_e));
      else if (j == 1)
        us.push_back(std::move(hm_e));
      else
        ds.push_back(std::move(hm_e));
    }
  }

  std::vector<float> mx(static_cast<std::size_t>(kToks) * kC);
  for (float& v : mx) v = dist(rng);
  std::vector<std::int32_t> mids = {0, 1, 1, 0, 0, 1};
  std::vector<float> mw = {0.7F, 0.3F, 0.6F, 0.4F, 0.5F, 0.5F};
  DevBuf<float> dmx(mx.size());
  DevBuf<std::int32_t> dmids(mids.size());
  DevBuf<float> dmw(mw.size());
  DevBuf<float> dmy(static_cast<std::size_t>(kToks) * kC);
  dmx.Upload(mx);
  dmids.Upload(mids);
  dmw.Upload(mw);

  std::vector<float> want_moe(static_cast<std::size_t>(kToks) * kC, 0.0F);
  std::vector<float> gv(kR), uv(kR), hv(kR), dv(kC);
  for (std::uint32_t t = 0; t < kToks; ++t) {
    const auto xr = std::span(mx).subspan(t * kC, kC);
    for (std::uint32_t k = 0; k < kTopK; ++k) {
      const auto slot = (t * kTopK) + k;
      const auto e = static_cast<std::size_t>(mids[slot]);
      ASSERT_TRUE(ref::MatvecRefF32(gs[e].words, gs[e].scales, kR, kC, gs[e].rate_x2, gs[e].su,
                                    gs[e].sv, xr, true, gv));
      ASSERT_TRUE(ref::MatvecRefF32(us[e].words, us[e].scales, kR, kC, us[e].rate_x2, us[e].su,
                                    us[e].sv, xr, true, uv));
      for (std::uint32_t i = 0; i < kR; ++i) {
        hv[i] = ref::ActivateF32(gv[i], uv[i], ref::MoeActMode::kSwigluClamp, 10.0F, 0.0F);
      }
      ASSERT_TRUE(ref::MatvecRefF32(ds[e].words, ds[e].scales, kC, kR, ds[e].rate_x2, ds[e].su,
                                    ds[e].sv, hv, true, dv));
      for (std::uint32_t i = 0; i < kC; ++i) want_moe[(t * kC) + i] += mw[slot] * dv[i];
    }
  }

  auto make_moe_w = [&](std::size_t j, bool a8) {
    kernels::SelectedOperand op = make_wop(kC, kR, kE, slice_r2[j][0], a8, fw, fsc, fsu, fsv);
    op.parts[0].slice_addresses = addrs_w[j];
    op.parts[0].slice_k2 = slice_r2[j];
    op.parts[1].slice_addresses = addrs_sc[j];
    op.parts[2].slice_addresses = addrs_su[j];
    op.parts[3].slice_addresses = addrs_sv[j];
    return op;
  };
  FakeTfqTensor fmx{
      .facts = make_dense_facts(kernels::StorageType::kF32, {kC, kToks, 1, 1}, dmx.ptr, 4)};
  FakeTfqTensor fmids{
      .facts = make_dense_facts(kernels::StorageType::kI32, {kTopK, kToks, 1, 1}, dmids.ptr, 4)};
  FakeTfqTensor fmw{
      .facts = make_dense_facts(kernels::StorageType::kF32, {kTopK, kToks, 1, 1}, dmw.ptr, 4)};
  FakeTfqTensor fmy{
      .facts = make_dense_facts(kernels::StorageType::kF32, {kC, kToks, 1, 1}, dmy.ptr, 4)};
  const auto op_mx = make_dense_op(format::Encoding::kF32, {kC, kToks, 1, 1}, 4, fmx);
  const auto op_mids = make_dense_op(format::Encoding::kI32, {kTopK, kToks, 1, 1}, 4, fmids);
  const auto op_mw = make_dense_op(format::Encoding::kF32, {kTopK, kToks, 1, 1}, 4, fmw);
  const auto op_my = make_dense_op(format::Encoding::kF32, {kC, kToks, 1, 1}, 4, fmy);

  ir::MoeExpertsParams mp;
  mp.glu.kind = ir::GluKind::kSwiGluClamp;
  mp.glu.limit = 10.0F;
  mp.glu.swapped = false;
  ir::Node moe_node;
  moe_node.key = ir::Fused(ir::FusedKind::kRoutedExperts);
  static_assert(sizeof(mp) <= sizeof(moe_node.params));
  std::memcpy(moe_node.params.data(), &mp, sizeof(mp));

  const auto& moe_dp4a = find_decl("llmp.decode.moe.tfq6.tfq6_tiles");
  const auto op_g = make_moe_w(0, true);
  const auto op_u = make_moe_w(1, true);
  const auto op_d = make_moe_w(2, true);

  // Refusals: extra operand (operand 6), glu.swapped=true.
  EXPECT_FALSE((*src)->Lower(moe_dp4a, moe_node,
                             std::array{op_g, op_u, op_d, op_mx, op_mids, op_mw, op_mw},
                             std::array{op_my}));
  {
    ir::Node swapped_node = moe_node;
    ir::MoeExpertsParams sp = mp;
    sp.glu.swapped = true;
    std::memcpy(swapped_node.params.data(), &sp, sizeof(sp));
    EXPECT_FALSE((*src)->Lower(moe_dp4a, swapped_node,
                               std::array{op_g, op_u, op_d, op_mx, op_mids, op_mw},
                               std::array{op_my}));
  }

  auto moe_call = (*src)->Lower(
      moe_dp4a, moe_node, std::array{op_g, op_u, op_d, op_mx, op_mids, op_mw}, std::array{op_my});
  ASSERT_TRUE(moe_call.has_value()) << moe_call.error().detail;
  DevBuf<std::byte> d_scratch((*moe_call)->scratch_bytes());
  kernels::SelectedWorkspace scr{.base = reinterpret_cast<std::uint64_t>(d_scratch.ptr),
                                 .bytes = (*moe_call)->scratch_bytes()};
  auto moe_bound = (*moe_call)->Bind(moe_dp4a, **launch, scr);
  ASSERT_TRUE(moe_bound.has_value()) << moe_bound.error().detail;

  // Capture BEFORE any eager Run, verify BeforeReplay() refuses inside capture,
  // then call BeforeReplay() outside capture and replay!
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(cuda_stream, cudaStreamCaptureModeGlobal), cudaSuccess);
  EXPECT_FALSE((*launch)->BeforeReplay().has_value());
  ASSERT_TRUE((*moe_bound)->Run(*native).has_value());
  ASSERT_EQ(cudaStreamEndCapture(cuda_stream, &graph), cudaSuccess);
  ASSERT_EQ(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), cudaSuccess);

  // Now upload descriptors outside capture via BeforeReplay().
  ASSERT_TRUE((*launch)->BeforeReplay().has_value());
  ASSERT_EQ(cudaGraphLaunch(graph_exec, cuda_stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
  EXPECT_LT(MaxRelErr(dmy.Download(), want_moe), 1e-5F);

  // Eager Run also matches CPU reference.
  ASSERT_EQ(cudaMemsetAsync(dmy.ptr, 0, dmy.count * sizeof(float), cuda_stream), cudaSuccess);
  ASSERT_TRUE((*moe_bound)->Run(*native).has_value());
  ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
  EXPECT_LT(MaxRelErr(dmy.Download(), want_moe), 1e-5F);

  // Pitched ids/weights (e.g. sliced top-k view into full router buffer).
  constexpr std::uint32_t kPitchElems = 8U;
  std::vector<std::int32_t> pitched_ids(static_cast<std::size_t>(kToks) * kPitchElems, -1);
  std::vector<float> pitched_w(static_cast<std::size_t>(kToks) * kPitchElems, 99.0F);
  for (std::uint32_t t = 0; t < kToks; ++t) {
    for (std::uint32_t k = 0; k < kTopK; ++k) {
      pitched_ids[(t * kPitchElems) + k] = mids[(t * kTopK) + k];
      pitched_w[(t * kPitchElems) + k] = mw[(t * kTopK) + k];
    }
  }
  DevBuf<std::int32_t> dpids(pitched_ids.size());
  DevBuf<float> dpw(pitched_w.size());
  dpids.Upload(pitched_ids);
  dpw.Upload(pitched_w);
  auto make_pitched_facts = [&](kernels::StorageType type, void* ptr) {
    kernels::TensorFacts f = make_dense_facts(type, {kTopK, kToks, 1, 1}, ptr, 4);
    f.nb[1] = static_cast<std::uint64_t>(kPitchElems) * 4ULL;
    f.nb[2] = f.nb[1] * kToks;
    f.nb[3] = f.nb[2];
    f.row_bytes = f.nb[1];
    f.bytes = f.nb[2];
    f.extent = f.nb[2];
    f.contiguous = false;
    return f;
  };
  FakeTfqTensor fpids{.facts = make_pitched_facts(kernels::StorageType::kI32, dpids.ptr)};
  FakeTfqTensor fpw{.facts = make_pitched_facts(kernels::StorageType::kF32, dpw.ptr)};
  auto op_pids = make_dense_op(format::Encoding::kI32, {kTopK, kToks, 1, 1}, 4, fpids);
  op_pids.desc.nb[1] = static_cast<std::uint64_t>(kPitchElems) * 4ULL;
  op_pids.desc.nb[2] = op_pids.desc.nb[1] * kToks;
  op_pids.desc.nb[3] = op_pids.desc.nb[2];
  auto op_pw = make_dense_op(format::Encoding::kF32, {kTopK, kToks, 1, 1}, 4, fpw);
  op_pw.desc.nb[1] = static_cast<std::uint64_t>(kPitchElems) * 4ULL;
  op_pw.desc.nb[2] = op_pw.desc.nb[1] * kToks;
  op_pw.desc.nb[3] = op_pw.desc.nb[2];
  auto pitched_call = (*src)->Lower(
      moe_dp4a, moe_node, std::array{op_g, op_u, op_d, op_mx, op_pids, op_pw}, std::array{op_my});
  ASSERT_TRUE(pitched_call.has_value()) << pitched_call.error().detail;
  EXPECT_GT((*pitched_call)->scratch_bytes(), (*moe_call)->scratch_bytes());
  EXPECT_EQ((*moe_call)->launches(), 3U);
  EXPECT_EQ((*pitched_call)->launches(), 4U);
  DevBuf<std::byte> d_pscratch((*pitched_call)->scratch_bytes());
  kernels::SelectedWorkspace pscr{.base = reinterpret_cast<std::uint64_t>(d_pscratch.ptr),
                                  .bytes = (*pitched_call)->scratch_bytes()};
  auto pitched_bound = (*pitched_call)->Bind(moe_dp4a, **launch, pscr);
  ASSERT_TRUE(pitched_bound.has_value()) << pitched_bound.error().detail;
  ASSERT_EQ(cudaMemsetAsync(dmy.ptr, 0, dmy.count * sizeof(float), cuda_stream), cudaSuccess);
  ASSERT_TRUE((*pitched_bound)->Run(*native).has_value());
  ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
  EXPECT_LT(MaxRelErr(dmy.Download(), want_moe), 1e-5F);

  // Truncated backing extent on pitched ids must be rejected before launch.
  FakeTfqTensor fpids_short = fpids;
  fpids_short.facts.extent = ((static_cast<std::uint64_t>(kToks) - 1ULL) * op_pids.desc.nb[1]) +
                             (static_cast<std::uint64_t>(kTopK) * 4ULL) - 1ULL;
  auto op_pids_short = op_pids;
  op_pids_short.tensor = MakeTfqRef(fpids_short);
  EXPECT_FALSE((*src)
                   ->Lower(moe_dp4a, moe_node,
                           std::array{op_g, op_u, op_d, op_mx, op_pids_short, op_pw},
                           std::array{op_my})
                   .has_value());
  // Absent backing extent on pitched ids must also be rejected.
  FakeTfqTensor fpids_no_extent = fpids;
  fpids_no_extent.facts.extent = std::nullopt;
  auto op_pids_no_extent = op_pids;
  op_pids_no_extent.tensor = MakeTfqRef(fpids_no_extent);
  EXPECT_FALSE((*src)
                   ->Lower(moe_dp4a, moe_node,
                           std::array{op_g, op_u, op_d, op_mx, op_pids_no_extent, op_pw},
                           std::array{op_my})
                   .has_value());

  (void)cudaGraphExecDestroy(graph_exec);
  (void)cudaGraphDestroy(graph);
  (void)(*exec)->DestroyStream(*stream_id);
}

}  // namespace
}  // namespace llmp
