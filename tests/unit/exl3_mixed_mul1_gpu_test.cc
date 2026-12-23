// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GB10 / CUDA unit tests for Pre-M4 Stream E Chunk E4:
//   - EXL3 mul1 1-bit (K2=2, k_bits=1, half_bit=false) GEMV kernel (narrow &
//     wide, M=1 & M=4) against CPU FP64 trellis reference.
//   - Mixed-K2 mul1 MoeCoop (M=1 & M=4, K2 in {2, 3, 4, 5}, swiglu_clamp=10.0)
//     against FP32 dequantized reference, including CUDA graph capture/replay.
//   - Mixed-K2 mul1 PromptMoE (M=24, K2 in {2, 3, 4, 5}, swiglu_clamp=10.0)
//     against FP32 dequantized reference, including CUDA graph capture/replay.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "artifact/json.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "ir/op.h"
#include "kernels/common/selected_operation.h"
#include "kernels/common/tensor_ref.h"
#include "kernels/exl3/launch.h"
#include "kernels/exl3/selected_source.h"
#include "kernels/exl3/validate.h"
#include "kernels/reference/decode.h"
#include "kernels/reference/decode_exl3.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

namespace llmp {
namespace {

namespace exl3 = kernels::exl3;
namespace ref = kernels::reference;

struct DeviceBuf {
  void* ptr = nullptr;
  std::uint64_t bytes = 0;
  DeviceBuf() = default;
  explicit DeviceBuf(std::uint64_t n) : bytes(n) {
    if (n > 0) EXPECT_EQ(cudaMalloc(&ptr, n), cudaSuccess);
  }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;
  DeviceBuf(DeviceBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
    o.ptr = nullptr;
    o.bytes = 0;
  }
  DeviceBuf& operator=(DeviceBuf&& o) noexcept {
    if (this != &o) {
      if (ptr) cudaFree(ptr);
      ptr = o.ptr;
      bytes = o.bytes;
      o.ptr = nullptr;
      o.bytes = 0;
    }
    return *this;
  }
  ~DeviceBuf() {
    if (ptr) cudaFree(ptr);
  }
  std::uint64_t addr() const { return reinterpret_cast<std::uint64_t>(ptr); }
  void CopyFrom(const void* src, std::size_t n) {
    ASSERT_LE(n, bytes);
    ASSERT_EQ(cudaMemcpy(ptr, src, n, cudaMemcpyHostToDevice), cudaSuccess);
  }
  void CopyTo(void* dst, std::size_t n) const {
    ASSERT_LE(n, bytes);
    ASSERT_EQ(cudaMemcpy(dst, ptr, n, cudaMemcpyDeviceToHost), cudaSuccess);
  }
  void Zero() {
    if (bytes > 0) ASSERT_EQ(cudaMemset(ptr, 0, bytes), cudaSuccess);
  }
};

struct HostExl3Matrix {
  int k = 0;
  int n = 0;
  int k2 = 0;
  format::TensorFormat fmt;
  std::vector<std::uint16_t> trellis;
  std::vector<__half> suh;
  std::vector<__half> svh;
  std::vector<float> w_orig;  // [n][k] row-major (output features x input features)
  DeviceBuf d_trellis;
  DeviceBuf d_suh;
  DeviceBuf d_svh;
};

HostExl3Matrix MakeMul1Matrix(int k, int n, int k2, std::uint32_t seed) {
  HostExl3Matrix m;
  m.k = k;
  m.n = n;
  m.k2 = k2;
  const int bits = k2 / 2;
  const bool half_bit = (k2 % 2) != 0;
  m.fmt = format::TensorFormat{
      .encoding = format::Encoding::kExl3Trellis,
      .params = {.k_bits = static_cast<std::uint8_t>(bits),
                 .codebook = format::Codebook::kMul1,
                 .half_bit = half_bit},
      .layout = format::Layout::kExl3Tiles,
      .shape = {.ne = {static_cast<std::uint64_t>(k), static_cast<std::uint64_t>(n), 1, 1},
                .rank = 2},
  };
  const std::uint64_t tile_u16 =
      (16ULL * static_cast<std::uint64_t>(bits)) + (half_bit ? 8ULL : 0ULL);
  const std::uint64_t nwords =
      (static_cast<std::uint64_t>(k) / 16ULL) * (static_cast<std::uint64_t>(n) / 16ULL) * tile_u16;
  std::mt19937 rng(seed);
  m.trellis.resize(nwords);
  for (auto& w : m.trellis) w = static_cast<std::uint16_t>(rng());
  m.suh.resize(static_cast<std::size_t>(k));
  m.svh.resize(static_cast<std::size_t>(n));
  std::uniform_real_distribution<float> scale_dist(0.03F, 0.12F);
  for (auto& s : m.suh) s = __float2half(((rng() & 1U) ? 1.0F : -1.0F) * scale_dist(rng));
  for (auto& s : m.svh) s = __float2half(((rng() & 1U) ? 1.0F : -1.0F) * scale_dist(rng));

  m.w_orig.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(k));
  ref::exl3::Matrix rm{.codes = std::as_bytes(std::span(m.trellis)),
                       .suh = std::as_bytes(std::span(m.suh)),
                       .svh = std::as_bytes(std::span(m.svh))};
  ref::exl3::Rows(m.fmt, rm, 0, static_cast<std::uint64_t>(n), m.w_orig);

  m.d_trellis = DeviceBuf(m.trellis.size() * 2U);
  m.d_suh = DeviceBuf(m.suh.size() * 2U);
  m.d_svh = DeviceBuf(m.svh.size() * 2U);
  m.d_trellis.CopyFrom(m.trellis.data(), m.trellis.size() * 2U);
  m.d_suh.CopyFrom(m.suh.data(), m.suh.size() * 2U);
  m.d_svh.CopyFrom(m.svh.data(), m.svh.size() * 2U);
  return m;
}

float ActSwigluClamp(float g, float u, float limit) {
  if (limit != 0.0F) {
    g = std::min(g, limit);
    u = std::clamp(u, -limit, limit);
  }
  return (g / (1.0F + std::exp(-g))) * u;
}

double Cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

double MaxRelError(const std::vector<float>& ref_v, const std::vector<float>& got_v) {
  double max_abs = 0.0, max_ref = 1e-6;
  for (std::size_t i = 0; i < ref_v.size(); ++i) {
    max_abs = std::max(max_abs, std::fabs(static_cast<double>(ref_v[i] - got_v[i])));
    max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref_v[i])));
  }
  return max_abs / max_ref;
}

bool RequireF16Mma() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return false;
  int major = 0, minor = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
  const auto feats = execution::FeaturesForArch(static_cast<std::uint32_t>((major * 10) + minor));
  return (feats & execution::kF16Mma) != 0U;
}

TEST(Exl3MixedMul1GpuTest, GemvMul1OneBitMatchesReference) {
  if (!RequireF16Mma()) GTEST_SKIP() << "device lacks F16 MMA";
  auto exec = providers::cuda::OpenDeviceExecution(0);
  ASSERT_TRUE(exec) << exec.error().detail;
  auto stream_id = (*exec)->CreateStream();
  ASSERT_TRUE(stream_id) << stream_id.error().detail;
  DeviceBuf locks(exl3::kLockBytes);
  locks.Zero();
  auto launch = exl3::LaunchContext::Create(0, **exec, *stream_id, locks.addr());
  ASSERT_TRUE(launch) << launch.error().detail;

  constexpr int kK = 256;
  constexpr int kN = 256;
  auto mat = MakeMul1Matrix(kK, kN, /*k2=*/2, 0x1B17U);

  for (const int m : {1, 4}) {
    std::mt19937 rng(0xABCDU + static_cast<std::uint32_t>(m));
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<__half> hx(static_cast<std::size_t>(m * kK));
    for (auto& v : hx) v = __float2half(dist(rng));

    std::vector<float> ref_y(static_cast<std::size_t>(m * kN), 0.0F);
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < kN; ++c) {
        double acc = 0.0;
        for (int i = 0; i < kK; ++i) {
          acc += static_cast<double>(__half2float(hx[static_cast<std::size_t>((r * kK) + i)])) *
                 static_cast<double>(mat.w_orig[static_cast<std::size_t>((c * kK) + i)]);
        }
        ref_y[static_cast<std::size_t>((r * kN) + c)] = static_cast<float>(acc);
      }
    }

    DeviceBuf dx(hx.size() * 2U);
    DeviceBuf dahad(static_cast<std::uint64_t>(m * kK) * 2U);
    DeviceBuf dy(static_cast<std::uint64_t>(m * kN) * 4U);
    dx.CopyFrom(hx.data(), hx.size() * 2U);

    exl3::Weights w{.trellis = mat.d_trellis.addr(),
                    .suh = mat.d_suh.addr(),
                    .svh = mat.d_svh.addr(),
                    .k = kK,
                    .n = kN,
                    .bits = 1,
                    .codebook = format::Codebook::kMul1,
                    .half_bit = false};
    exl3::LinearOperands ops{.weights = w,
                             .x = dx.addr(),
                             .a_had = dahad.addr(),
                             .y = dy.addr(),
                             .output = exl3::Output::kF32,
                             .m = m};
    for (const int cfg : {0, 1}) {
      auto co = (*launch)->GemvCoresident(format::Codebook::kMul1, 1, exl3::Output::kF32, m, cfg);
      ASSERT_TRUE(co) << co.error().detail;
      const int blocks = std::min(kN / exl3::GemvColumns(cfg), *co);
      ASSERT_GT(blocks, 0);
      auto ok = (*launch)->Gemv(ops, {.config = cfg, .blocks = blocks});
      ASSERT_TRUE(ok) << ok.error().detail;
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<float> got_y(static_cast<std::size_t>(m * kN));
      dy.CopyTo(got_y.data(), got_y.size() * 4U);
      EXPECT_GT(Cosine(ref_y, got_y), 0.9999) << "m=" << m << " cfg=" << cfg;
      EXPECT_LT(MaxRelError(ref_y, got_y), 0.01) << "m=" << m << " cfg=" << cfg;
    }
  }
}

template <int kW = 256, int kF = 256, int kUsed = 4>
void CheckMixedDecode(bool low) {
  if (!RequireF16Mma()) GTEST_SKIP() << "device lacks F16 MMA";
  auto exec = providers::cuda::OpenDeviceExecution(0);
  ASSERT_TRUE(exec) << exec.error().detail;
  auto stream_id = (*exec)->CreateStream();
  ASSERT_TRUE(stream_id) << stream_id.error().detail;
  DeviceBuf locks(exl3::kLockBytes);
  locks.Zero();
  auto launch = exl3::LaunchContext::Create(0, **exec, *stream_id, locks.addr());
  ASSERT_TRUE(launch) << launch.error().detail;

  constexpr std::size_t kExperts = 8;
  constexpr float kLimit = 10.0F;
  // Cover Mia K2 rates {2, 3, 4, 5} plus K2 >= 6 ({6, 8}) and unequal g/u vs d.
  const std::array<int, kExperts> kK2GU = {2, 3, 4, 5, low ? 3 : 6, low ? 5 : 8, 2, 3};
  const std::array<int, kExperts> kK2D = {2, 4, low ? 3 : 6, low ? 5 : 8, 3, 5, 5, 2};

  std::vector<HostExl3Matrix> g_mats, u_mats, d_mats;
  std::array<std::vector<std::uint64_t>, 3> tr_ptrs, suh_ptrs, svh_ptrs;
  std::array<std::vector<std::uint8_t>, 3> k2_host;
  for (std::size_t e = 0; e < kExperts; ++e) {
    const auto seed_e = static_cast<std::uint32_t>(e);
    g_mats.push_back(MakeMul1Matrix(kW, kF, kK2GU[e], 0x100U + seed_e));
    u_mats.push_back(MakeMul1Matrix(kW, kF, kK2GU[e], 0x200U + seed_e));
    d_mats.push_back(MakeMul1Matrix(kF, kW, kK2D[e], 0x300U + seed_e));
    tr_ptrs[0].push_back(g_mats.back().d_trellis.addr());
    suh_ptrs[0].push_back(g_mats.back().d_suh.addr());
    svh_ptrs[0].push_back(g_mats.back().d_svh.addr());
    tr_ptrs[1].push_back(u_mats.back().d_trellis.addr());
    suh_ptrs[1].push_back(u_mats.back().d_suh.addr());
    svh_ptrs[1].push_back(u_mats.back().d_svh.addr());
    tr_ptrs[2].push_back(d_mats.back().d_trellis.addr());
    suh_ptrs[2].push_back(d_mats.back().d_suh.addr());
    svh_ptrs[2].push_back(d_mats.back().d_svh.addr());
    k2_host[0].push_back(static_cast<std::uint8_t>(kK2GU[e]));
    k2_host[1].push_back(static_cast<std::uint8_t>(kK2GU[e]));
    k2_host[2].push_back(static_cast<std::uint8_t>(kK2D[e]));
  }
  std::array<DeviceBuf, 3> d_tr, d_suh, d_svh, d_k2;
  for (std::size_t j = 0; j < 3; ++j) {
    d_tr[j] = DeviceBuf(kExperts * 8U);
    d_suh[j] = DeviceBuf(kExperts * 8U);
    d_svh[j] = DeviceBuf(kExperts * 8U);
    d_k2[j] = DeviceBuf(kExperts);
    d_tr[j].CopyFrom(tr_ptrs[j].data(), kExperts * 8U);
    d_suh[j].CopyFrom(suh_ptrs[j].data(), kExperts * 8U);
    d_svh[j].CopyFrom(svh_ptrs[j].data(), kExperts * 8U);
    d_k2[j].CopyFrom(k2_host[j].data(), kExperts);
  }

  ASSERT_TRUE(exl3::LaunchContext::PrepareMoeCoopMixed(kW).has_value());

  for (const int tokens : {1, 4, 16}) {
    if (kUsed == 8 && tokens > 1) continue;
    std::mt19937 rng(0xE4C00U + static_cast<std::uint32_t>(tokens));
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<__half> hx(static_cast<std::size_t>(tokens * kW));
    for (auto& v : hx) v = __float2half(dist(rng));
    std::vector<std::int32_t> hids(static_cast<std::size_t>(tokens * kUsed));
    std::vector<float> hwt(static_cast<std::size_t>(tokens * kUsed));
    for (int t = 0; t < tokens; ++t) {
      float sum = 0.0F;
      for (int u = 0; u < kUsed; ++u) {
        const auto idx = static_cast<std::size_t>((t * kUsed) + u);
        // Ensure distinct K2 rates appear within every token.
        hids[idx] = (t + u * (kUsed == 8 ? 1 : 2)) % static_cast<int>(kExperts);
        hwt[idx] = 0.2F + 0.1F * static_cast<float>(u);
        sum += hwt[idx];
      }
      for (int u = 0; u < kUsed; ++u) {
        const auto idx = static_cast<std::size_t>((t * kUsed) + u);
        hwt[idx] = (hwt[idx] / sum) * 1.5F;
      }
    }

    // Exact FP64 reference.
    std::vector<float> ref_y(static_cast<std::size_t>(tokens * kW), 0.0F);
    for (int t = 0; t < tokens; ++t) {
      for (int u = 0; u < kUsed; ++u) {
        const auto idx = static_cast<std::size_t>((t * kUsed) + u);
        const auto e = static_cast<std::size_t>(hids[idx]);
        const float wt = hwt[idx];
        std::vector<float> act(static_cast<std::size_t>(kF));
        for (int i = 0; i < kF; ++i) {
          double dg = 0.0, du = 0.0;
          for (int k = 0; k < kW; ++k) {
            const double xv = __half2float(hx[static_cast<std::size_t>((t * kW) + k)]);
            const auto wk = static_cast<std::size_t>((i * kW) + k);
            dg += xv * static_cast<double>(g_mats[e].w_orig[wk]);
            du += xv * static_cast<double>(u_mats[e].w_orig[wk]);
          }
          act[static_cast<std::size_t>(i)] =
              ActSwigluClamp(static_cast<float>(dg), static_cast<float>(du), kLimit);
        }
        for (int o = 0; o < kW; ++o) {
          double dd = 0.0;
          for (int i = 0; i < kF; ++i) {
            dd += static_cast<double>(act[static_cast<std::size_t>(i)]) *
                  static_cast<double>(d_mats[e].w_orig[static_cast<std::size_t>((o * kF) + i)]);
          }
          ref_y[static_cast<std::size_t>((t * kW) + o)] += wt * static_cast<float>(dd);
        }
      }
    }

    const int slots_max = 64;
    const std::uint64_t ctr_bytes =
        ((static_cast<std::uint64_t>(slots_max) * static_cast<std::uint64_t>(kF / 128)) +
         (static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(kW / 128)) + 2U +
         (static_cast<std::uint64_t>(slots_max) + 1U) + static_cast<std::uint64_t>(slots_max)) *
        4U;
    DeviceBuf dx(hx.size() * 2U), dids(hids.size() * 4U), dwt(hwt.size() * 4U);
    DeviceBuf dy(static_cast<std::uint64_t>(tokens * kW) * 4U);
    DeviceBuf had_g(static_cast<std::uint64_t>(slots_max * kW) * 2U);
    DeviceBuf had_u(static_cast<std::uint64_t>(slots_max * kW) * 2U);
    DeviceBuf gu_g(static_cast<std::uint64_t>(slots_max * kF) * 4U);
    DeviceBuf gu_u(static_cast<std::uint64_t>(slots_max * kF) * 4U);
    DeviceBuf act_out(static_cast<std::uint64_t>(slots_max * kF) * 2U);
    DeviceBuf d_out(static_cast<std::uint64_t>(slots_max * kW) * 4U);
    DeviceBuf ctr(ctr_bytes);
    dx.CopyFrom(hx.data(), hx.size() * 2U);
    dids.CopyFrom(hids.data(), hids.size() * 4U);
    dwt.CopyFrom(hwt.data(), hwt.size() * 4U);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    auto native = (*exec)->Submission(*stream_id);
    ASSERT_TRUE(native) << native.error().detail;
    cudaStream_t raw_stream = static_cast<cudaStream_t>(native->handle);

    // Poison counter scratch with 0xFF on the launch stream to prove
    // MoeCoopMixedLaunch initializes counters on-stream (both eager and across
    // CUDA graph replay) without racing the non-blocking stream.
    ASSERT_EQ(cudaMemsetAsync(dy.ptr, 0, static_cast<std::size_t>(tokens * kW) * 4U, raw_stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(ctr.ptr, 0xFF, ctr_bytes, raw_stream), cudaSuccess);

    exl3::MoeCoopMixedOperands op;
    op.max_k2_gu = op.max_k2_d = low ? 5 : 8;
    for (std::size_t j = 0; j < 3; ++j) {
      op.trellis_ptrs[j] = d_tr[j].addr();
      op.suh_ptrs[j] = d_suh[j].addr();
      op.svh_ptrs[j] = d_svh[j].addr();
      op.expert_k2[j] = d_k2[j].addr();
      op.expert_k2_host[j] = k2_host[j];
    }
    op.experts = static_cast<int>(kExperts);
    op.width = kW;
    op.hidden = kF;
    op.logical_width = kW;
    op.logical_hidden = kF;
    op.used = kUsed;
    op.tokens = tokens;
    op.act = 6;
    op.act_limit = kLimit;
    op.x = dx.addr();
    op.ids = dids.addr();
    op.weights = dwt.addr();
    op.y = dy.addr();
    op.had_g = had_g.addr();
    op.had_u = had_u.addr();
    op.gu_g = gu_g.addr();
    op.gu_u = gu_u.addr();
    op.act_out = act_out.addr();
    op.d_out = d_out.addr();
    op.ctr = ctr.addr();
    op.ctr_bytes = ctr_bytes;
    auto underestimated = op;
    underestimated.max_k2_gu = 4;
    EXPECT_FALSE(exl3::CheckMoeCoopMixed(underestimated));
    underestimated = op;
    underestimated.max_k2_d = 4;
    EXPECT_FALSE(exl3::CheckMoeCoopMixed(underestimated));
    op.slots_max = slots_max;

    auto ok = (*launch)->MoeCoopMixed(op);
    ASSERT_TRUE(ok) << ok.error().detail;
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> got_y(static_cast<std::size_t>(tokens * kW));
    dy.CopyTo(got_y.data(), got_y.size() * 4U);
    EXPECT_GT(Cosine(ref_y, got_y), 0.9999) << "tokens=" << tokens;
    EXPECT_LT(MaxRelError(ref_y, got_y), 0.015) << "tokens=" << tokens;

    // Verify CUDA graph capture + replay matches eager output even with poisoned ctr.
    if (raw_stream != nullptr) {
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t graph_exec = nullptr;
      ASSERT_EQ(cudaStreamBeginCapture(raw_stream, cudaStreamCaptureModeGlobal), cudaSuccess);
      auto cap_ok = (*launch)->MoeCoopMixed(op);
      ASSERT_EQ(cudaStreamEndCapture(raw_stream, &graph), cudaSuccess);
      ASSERT_TRUE(cap_ok) << cap_ok.error().detail;
      ASSERT_EQ(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), cudaSuccess);
      ASSERT_EQ(cudaMemsetAsync(dy.ptr, 0, static_cast<std::size_t>(tokens * kW) * 4U, raw_stream),
                cudaSuccess);
      ASSERT_EQ(cudaMemsetAsync(ctr.ptr, 0xFF, ctr_bytes, raw_stream), cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(graph_exec, raw_stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(raw_stream), cudaSuccess);
      std::vector<float> graph_y(static_cast<std::size_t>(tokens * kW));
      dy.CopyTo(graph_y.data(), graph_y.size() * 4U);
      EXPECT_GT(Cosine(got_y, graph_y), 0.999999) << "graph replay tokens=" << tokens;
      cudaGraphExecDestroy(graph_exec);
      cudaGraphDestroy(graph);
    }

    // Also verify x_is_f32 = true path on MoeCoopMixed.
    {
      std::vector<float> hx_f32(hx.size());
      for (std::size_t i = 0; i < hx.size(); ++i) hx_f32[i] = __half2float(hx[i]);
      DeviceBuf dx_f32(hx_f32.size() * 4U);
      dx_f32.CopyFrom(hx_f32.data(), hx_f32.size() * 4U);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      exl3::MoeCoopMixedOperands op_f32 = op;
      op_f32.x = dx_f32.addr();
      op_f32.x_is_f32 = true;
      ASSERT_EQ(cudaMemsetAsync(dy.ptr, 0, static_cast<std::size_t>(tokens * kW) * 4U, raw_stream),
                cudaSuccess);
      ASSERT_EQ(cudaMemsetAsync(ctr.ptr, 0xFF, ctr_bytes, raw_stream), cudaSuccess);
      auto ok_f32 = (*launch)->MoeCoopMixed(op_f32);
      ASSERT_TRUE(ok_f32) << ok_f32.error().detail;
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<float> got_f32(static_cast<std::size_t>(tokens * kW));
      dy.CopyTo(got_f32.data(), got_f32.size() * 4U);
      EXPECT_GT(Cosine(ref_y, got_f32), 0.9999) << "x_is_f32 tokens=" << tokens;
      EXPECT_LT(MaxRelError(ref_y, got_f32), 0.015) << "x_is_f32 tokens=" << tokens;
    }
  }
}

TEST(Exl3MixedMul1GpuTest, MoeCoopMixedK2MatchesReferenceAndGraphCaptures) {
  CheckMixedDecode(false);
}
TEST(Exl3MixedMul1GpuTest, MoeCoopLowK2MatchesReferenceAndGraphCaptures) {
  CheckMixedDecode(true);
  // Exercise the single-token four-warp grid with all rates selected.
  CheckMixedDecode<1536, 768, 8>(true);
}

TEST(Exl3MixedMul1GpuTest, PromptMoeMixedK2MatchesReferenceAndGraphCaptures) {
  if (!RequireF16Mma()) GTEST_SKIP() << "device lacks F16 MMA";
  auto exec = providers::cuda::OpenDeviceExecution(0);
  ASSERT_TRUE(exec) << exec.error().detail;
  auto stream_id = (*exec)->CreateStream();
  ASSERT_TRUE(stream_id) << stream_id.error().detail;
  DeviceBuf locks(exl3::kLockBytes);
  locks.Zero();
  auto launch = exl3::LaunchContext::Create(0, **exec, *stream_id, locks.addr());
  ASSERT_TRUE(launch) << launch.error().detail;

  constexpr std::size_t kExperts = 8;
  constexpr int kW = 256;
  constexpr int kF = 256;
  constexpr int kUsed = 4;
  constexpr int kTokens = 24;
  constexpr int kAssign = kTokens * kUsed;
  constexpr float kLimit = 10.0F;
  constexpr std::array<int, kExperts> kK2GU = {2, 3, 4, 5, 6, 8, 2, 3};
  constexpr std::array<int, kExperts> kK2D = {5, 2, 6, 8, 4, 3, 2, 4};

  std::vector<HostExl3Matrix> g_mats, u_mats, d_mats;
  std::vector<std::int64_t> tables(9U * kExperts);
  std::array<std::vector<std::uint8_t>, 3> k2_host;
  for (std::size_t e = 0; e < kExperts; ++e) {
    const auto seed_e = static_cast<std::uint32_t>(e);
    g_mats.push_back(MakeMul1Matrix(kW, kF, kK2GU[e], 0x1100U + seed_e));
    u_mats.push_back(MakeMul1Matrix(kW, kF, kK2GU[e], 0x1200U + seed_e));
    d_mats.push_back(MakeMul1Matrix(kF, kW, kK2D[e], 0x1300U + seed_e));
    tables[(0U * kExperts) + e] = static_cast<std::int64_t>(g_mats.back().d_trellis.addr());
    tables[(1U * kExperts) + e] = static_cast<std::int64_t>(g_mats.back().d_suh.addr());
    tables[(2U * kExperts) + e] = static_cast<std::int64_t>(g_mats.back().d_svh.addr());
    tables[(3U * kExperts) + e] = static_cast<std::int64_t>(u_mats.back().d_trellis.addr());
    tables[(4U * kExperts) + e] = static_cast<std::int64_t>(u_mats.back().d_suh.addr());
    tables[(5U * kExperts) + e] = static_cast<std::int64_t>(u_mats.back().d_svh.addr());
    tables[(6U * kExperts) + e] = static_cast<std::int64_t>(d_mats.back().d_trellis.addr());
    tables[(7U * kExperts) + e] = static_cast<std::int64_t>(d_mats.back().d_suh.addr());
    tables[(8U * kExperts) + e] = static_cast<std::int64_t>(d_mats.back().d_svh.addr());
    k2_host[0].push_back(static_cast<std::uint8_t>(kK2GU[e]));
    k2_host[1].push_back(static_cast<std::uint8_t>(kK2GU[e]));
    k2_host[2].push_back(static_cast<std::uint8_t>(kK2D[e]));
  }

  std::mt19937 rng(0xE4B00U);
  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<__half> hx(static_cast<std::size_t>(kTokens * kW));
  for (auto& v : hx) v = __float2half(dist(rng));

  // Build sorted expert CSR bins directly.
  std::vector<std::vector<std::pair<std::int64_t, float>>> bins(kExperts);
  std::vector<float> ref_y(static_cast<std::size_t>(kTokens * kW), 0.0F);
  for (int t = 0; t < kTokens; ++t) {
    float sum = 0.0F;
    std::array<float, static_cast<std::size_t>(kUsed)> raw_w{};
    for (std::size_t u = 0; u < static_cast<std::size_t>(kUsed); ++u) {
      raw_w[u] = 0.2F + 0.1F * static_cast<float>(u);
      sum += raw_w[u];
    }
    for (std::size_t u = 0; u < static_cast<std::size_t>(kUsed); ++u) {
      const auto e =
          static_cast<std::size_t>((t + static_cast<int>(u) * 2) % static_cast<int>(kExperts));
      const float wt = (raw_w[u] / sum) * 1.5F;
      bins[e].push_back({t, wt});
    }
  }
  std::vector<std::int64_t> count(kExperts + 1U, 0), slot_base(kExperts, 0);
  std::vector<std::int64_t> token_sorted;
  std::vector<__half> weight_sorted;
  std::int64_t cur = 0;
  for (std::size_t e = 0; e < kExperts; ++e) {
    slot_base[e] = cur;
    count[e] = static_cast<std::int64_t>(bins[e].size());
    for (const auto& [tok, wt] : bins[e]) {
      token_sorted.push_back(tok);
      weight_sorted.push_back(__float2half(wt));
      const float wtf = __half2float(weight_sorted.back());
      const auto tok_sz = static_cast<std::size_t>(tok);
      std::vector<float> act(static_cast<std::size_t>(kF));
      for (int i = 0; i < kF; ++i) {
        double dg = 0.0, du = 0.0;
        for (int k = 0; k < kW; ++k) {
          const double xv = __half2float(
              hx[(tok_sz * static_cast<std::size_t>(kW)) + static_cast<std::size_t>(k)]);
          const auto wk = static_cast<std::size_t>((i * kW) + k);
          dg += xv * static_cast<double>(g_mats[e].w_orig[wk]);
          du += xv * static_cast<double>(u_mats[e].w_orig[wk]);
        }
        act[static_cast<std::size_t>(i)] =
            ActSwigluClamp(static_cast<float>(dg), static_cast<float>(du), kLimit);
      }
      for (int o = 0; o < kW; ++o) {
        double dd = 0.0;
        for (int i = 0; i < kF; ++i) {
          dd += static_cast<double>(act[static_cast<std::size_t>(i)]) *
                static_cast<double>(d_mats[e].w_orig[static_cast<std::size_t>((o * kF) + i)]);
        }
        ref_y[(tok_sz * static_cast<std::size_t>(kW)) + static_cast<std::size_t>(o)] +=
            wtf * static_cast<float>(dd);
      }
    }
    cur += count[e];
  }
  ASSERT_EQ(cur, kAssign);

  ASSERT_TRUE((*launch)->PrepareMoeFusedMixed(kW, kF).has_value());

  const int item_cap = exl3::MoeFusedPromptItemCap(kTokens, kUsed, static_cast<int>(kExperts));
  DeviceBuf dx(hx.size() * 2U), dcount(count.size() * 8U), dbase(slot_base.size() * 8U);
  DeviceBuf dtok(token_sorted.size() * 8U), dwt(weight_sorted.size() * 2U);
  DeviceBuf dtbl(tables.size() * 8U);
  std::array<DeviceBuf, 3> d_k2;
  for (std::size_t j = 0; j < 3; ++j) {
    d_k2[j] = DeviceBuf(kExperts);
    d_k2[j].CopyFrom(k2_host[j].data(), kExperts);
  }
  DeviceBuf xgu(exl3::MoeFusedPromptXguBytes(kTokens, kUsed, kW));
  DeviceBuf xd(exl3::MoeFusedPromptXdBytes(kTokens, kUsed, kF));
  DeviceBuf items(static_cast<std::uint64_t>(item_cap) * 16U);
  DeviceBuf waves(256U), counts(256U);
  DeviceBuf dy(static_cast<std::uint64_t>(kTokens * kW) * 4U);

  dx.CopyFrom(hx.data(), hx.size() * 2U);
  dcount.CopyFrom(count.data(), count.size() * 8U);
  dbase.CopyFrom(slot_base.data(), slot_base.size() * 8U);
  dtok.CopyFrom(token_sorted.data(), token_sorted.size() * 8U);
  dwt.CopyFrom(weight_sorted.data(), weight_sorted.size() * 2U);
  dtbl.CopyFrom(tables.data(), tables.size() * 8U);

  exl3::MoeFusedMixedOperands op;
  for (std::size_t j = 0; j < 3; ++j) {
    op.expert_k2[j] = d_k2[j].addr();
    op.expert_k2_host[j] = k2_host[j];
  }
  op.experts = static_cast<int>(kExperts);
  op.width = kW;
  op.hidden = kF;
  op.logical_width = kW;
  op.logical_hidden = kF;
  op.used = kUsed;
  op.tokens = kTokens;
  op.act = 6;
  op.act_limit = kLimit;
  op.x = dx.addr();
  op.count = dcount.addr();
  op.slot_base = dbase.addr();
  op.token_sorted = dtok.addr();
  op.weight_sorted = dwt.addr();
  op.tables = dtbl.addr();
  op.prompt_xgu = xgu.addr();
  op.prompt_xd = xd.addr();
  op.prompt_items = items.addr();
  op.prompt_waves = waves.addr();
  op.prompt_counts = counts.addr();
  op.prompt_item_cap = item_cap;
  op.y = dy.addr();

  auto ok = (*launch)->MoeFusedMixed(op);
  ASSERT_TRUE(ok) << ok.error().detail;
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<float> got_y(static_cast<std::size_t>(kTokens * kW));
  dy.CopyTo(got_y.data(), got_y.size() * 4U);
  EXPECT_GT(Cosine(ref_y, got_y), 0.9999);
  EXPECT_LT(MaxRelError(ref_y, got_y), 0.015);

  // Verify CUDA graph capture + replay.
  auto native = (*exec)->Submission(*stream_id);
  ASSERT_TRUE(native) << native.error().detail;
  cudaStream_t raw_stream = static_cast<cudaStream_t>(native->handle);
  if (raw_stream != nullptr) {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(raw_stream, cudaStreamCaptureModeGlobal), cudaSuccess);
    auto cap_ok = (*launch)->MoeFusedMixed(op);
    ASSERT_EQ(cudaStreamEndCapture(raw_stream, &graph), cudaSuccess);
    ASSERT_TRUE(cap_ok) << cap_ok.error().detail;
    ASSERT_EQ(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), cudaSuccess);
    dy.Zero();
    ASSERT_EQ(cudaGraphLaunch(graph_exec, raw_stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(raw_stream), cudaSuccess);
    std::vector<float> graph_y(static_cast<std::size_t>(kTokens * kW));
    dy.CopyTo(graph_y.data(), graph_y.size() * 4U);
    EXPECT_GT(Cosine(got_y, graph_y), 0.999999);
    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
  }
}

TEST(Exl3MixedMul1GpuTest, RealMiaRoutedExpertK2TwoGemvMatchesReference) {
  if (!RequireF16Mma()) GTEST_SKIP() << "device lacks F16 MMA";
  const std::filesystem::path shard_path =
      "/mnt/llm/checkpoints/hf/Mia-AiLab/"
      "DeepSeek-V4.1-Flash-1214-One-DGX-Spark@79cfc0c795b7a4035e0ea4f74bc79d8fd47cb7a0/"
      "routed-00.safetensors";
  if (!std::filesystem::exists(shard_path)) {
    GTEST_SKIP() << "Mia routed-00.safetensors not mounted";
  }
  std::ifstream in(shard_path, std::ios::binary);
  ASSERT_TRUE(in.good());
  std::uint64_t hdr_len = 0;
  ASSERT_TRUE(in.read(reinterpret_cast<char*>(&hdr_len), 8));
  ASSERT_GT(hdr_len, 2U);
  ASSERT_LT(hdr_len, 64ULL << 20U);
  std::string hdr_str(static_cast<std::size_t>(hdr_len), '\0');
  ASSERT_TRUE(in.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len)));
  auto parsed = artifact::json::Parse(hdr_str);
  ASSERT_TRUE(parsed.has_value());
  const auto& root = parsed->root();

  // Locate a real K2=2 (mul1 1-bit, last_dim=16 I16) routed expert in layer 0.
  std::string stem;
  std::uint64_t k_dim = 0;
  std::uint64_t n_dim = 0;
  for (int e = 0; e < 384; ++e) {
    const std::string cand = "layers.0.ffn.experts." + std::to_string(e) + ".w1";
    const auto tr = root.find(cand + ".trellis");
    if (!tr || !tr->is_object()) continue;
    const auto sh = tr->find("shape");
    if (!sh || !sh->is_array() || sh->size() != 3) continue;
    if (sh->at(2).integer() == 16) {
      ASSERT_TRUE(sh->at(0).integer().has_value() && sh->at(1).integer().has_value());
      k_dim = static_cast<std::uint64_t>(*sh->at(0).integer()) * 16U;
      n_dim = static_cast<std::uint64_t>(*sh->at(1).integer()) * 16U;
      stem = cand;
      break;
    }
  }
  ASSERT_FALSE(stem.empty()) << "no K2=2 expert found in routed-00.safetensors";

  const auto read_tensor = [&](const std::string& name) -> std::vector<std::byte> {
    const auto ent = root.find(name);
    EXPECT_TRUE(ent && ent->is_object()) << name;
    const auto offs = ent->find("data_offsets");
    EXPECT_TRUE(offs && offs->is_array() && offs->size() == 2);
    const auto begin_opt = offs->at(0).integer();
    const auto end_opt = offs->at(1).integer();
    EXPECT_TRUE(begin_opt.has_value() && end_opt.has_value());
    const auto begin = static_cast<std::uint64_t>(begin_opt.value_or(0));
    const auto end = static_cast<std::uint64_t>(end_opt.value_or(0));
    std::vector<std::byte> buf(static_cast<std::size_t>(end - begin));
    in.seekg(static_cast<std::streamoff>(8U + hdr_len + begin));
    EXPECT_TRUE(
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size())));
    return buf;
  };
  const auto tr_bytes = read_tensor(stem + ".trellis");
  const auto suh_bytes = read_tensor(stem + ".suh");
  const auto svh_bytes = read_tensor(stem + ".svh");
  ASSERT_EQ(suh_bytes.size(), k_dim * 2U);
  ASSERT_EQ(svh_bytes.size(), n_dim * 2U);

  const format::TensorFormat fmt{
      .encoding = format::Encoding::kExl3Trellis,
      .params = {.k_bits = 1, .codebook = format::Codebook::kMul1, .half_bit = false},
      .layout = format::Layout::kExl3Tiles,
      .shape = {.ne = {k_dim, n_dim, 1, 1}, .rank = 2},
  };
  std::vector<float> w_orig(static_cast<std::size_t>(n_dim * k_dim));
  ref::exl3::Matrix rm{.codes = tr_bytes, .suh = suh_bytes, .svh = svh_bytes};
  ref::exl3::Rows(fmt, rm, 0, n_dim, w_orig);

  DeviceBuf d_tr(tr_bytes.size()), d_suh(suh_bytes.size()), d_svh(svh_bytes.size());
  d_tr.CopyFrom(tr_bytes.data(), tr_bytes.size());
  d_suh.CopyFrom(suh_bytes.data(), suh_bytes.size());
  d_svh.CopyFrom(svh_bytes.data(), svh_bytes.size());

  auto exec = providers::cuda::OpenDeviceExecution(0);
  ASSERT_TRUE(exec) << exec.error().detail;
  auto stream_id = (*exec)->CreateStream();
  ASSERT_TRUE(stream_id) << stream_id.error().detail;
  DeviceBuf locks(exl3::kLockBytes);
  locks.Zero();
  auto launch = exl3::LaunchContext::Create(0, **exec, *stream_id, locks.addr());
  ASSERT_TRUE(launch) << launch.error().detail;

  const int k = static_cast<int>(k_dim);
  const int n = static_cast<int>(n_dim);
  for (const int m : {1, 4}) {
    std::mt19937 rng(0xE40000U + static_cast<std::uint32_t>(m));
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<__half> hx(static_cast<std::size_t>(m) * k_dim);
    for (auto& v : hx) v = __float2half(dist(rng));

    std::vector<float> ref_y(static_cast<std::size_t>(m) * n_dim, 0.0F);
    for (int r = 0; r < m; ++r) {
      for (std::uint64_t c = 0; c < n_dim; ++c) {
        double acc = 0.0;
        for (std::uint64_t i = 0; i < k_dim; ++i) {
          acc += static_cast<double>(__half2float(hx[(static_cast<std::size_t>(r) * k_dim) + i])) *
                 static_cast<double>(w_orig[(c * k_dim) + i]);
        }
        ref_y[(static_cast<std::size_t>(r) * n_dim) + c] = static_cast<float>(acc);
      }
    }

    DeviceBuf dx(hx.size() * 2U);
    DeviceBuf dahad(static_cast<std::uint64_t>(m) * k_dim * 2U);
    DeviceBuf dy(static_cast<std::uint64_t>(m) * n_dim * 4U);
    dx.CopyFrom(hx.data(), hx.size() * 2U);
    exl3::Weights w{.trellis = d_tr.addr(),
                    .suh = d_suh.addr(),
                    .svh = d_svh.addr(),
                    .k = k,
                    .n = n,
                    .bits = 1,
                    .codebook = format::Codebook::kMul1,
                    .half_bit = false};
    exl3::LinearOperands ops{.weights = w,
                             .x = dx.addr(),
                             .a_had = dahad.addr(),
                             .y = dy.addr(),
                             .output = exl3::Output::kF32,
                             .m = m};
    for (const int cfg : {0, 1}) {
      auto co = (*launch)->GemvCoresident(format::Codebook::kMul1, 1, exl3::Output::kF32, m, cfg);
      ASSERT_TRUE(co) << co.error().detail;
      const int blocks = std::min(n / exl3::GemvColumns(cfg), *co);
      ASSERT_GT(blocks, 0);
      auto ok = (*launch)->Gemv(ops, {.config = cfg, .blocks = blocks});
      ASSERT_TRUE(ok) << ok.error().detail;
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<float> got_y(static_cast<std::size_t>(m) * n_dim);
      dy.CopyTo(got_y.data(), got_y.size() * 4U);
      EXPECT_GT(Cosine(ref_y, got_y), 0.9999) << stem << " m=" << m << " cfg=" << cfg;
      EXPECT_LT(MaxRelError(ref_y, got_y), 0.01) << stem << " m=" << m << " cfg=" << cfg;
    }
  }
}

struct FakeExl3Tensor {
  kernels::TensorFacts facts{};
};

kernels::TensorFacts ReadFakeExl3Tensor(const void* h) {
  return static_cast<const FakeExl3Tensor*>(h)->facts;
}

kernels::TensorRef MakeExl3Ref(const FakeExl3Tensor& t) {
  return kernels::TensorRef(&t, &ReadFakeExl3Tensor);
}

TEST(Exl3MixedMul1GpuTest, SelectedSourceMixedK2AndBatchedOutA) {
  auto exec = providers::cuda::OpenDeviceExecution(0);
  ASSERT_TRUE(exec) << exec.error().detail;
  auto stream_id = (*exec)->CreateStream();
  ASSERT_TRUE(stream_id) << stream_id.error().detail;
  auto native = (*exec)->Submission(*stream_id);
  ASSERT_TRUE(native) << native.error().detail;
  auto* cuda_stream = static_cast<cudaStream_t>(native->handle);

  auto src = exl3::DeviceSelectedSource(0);
  ASSERT_TRUE(src) << src.error();
  const auto decls = (*src)->Implementations();
  const auto find_decl = [&](std::string_view name) -> const execution::Implementation* {
    const auto it = std::ranges::find(decls, name, &execution::Implementation::name);
    return it == decls.end() ? nullptr : &*it;
  };
  const std::uint64_t pers_bytes = (*src)->persistent_bytes();
  DeviceBuf d_pers(pers_bytes);
  d_pers.Zero();
  auto launch = (*src)->Launch(0, **exec, *stream_id, {.base = d_pers.addr(), .bytes = pers_bytes});
  ASSERT_TRUE(launch) << launch.error().detail;

  auto dense_desc = [](format::Encoding enc, std::array<std::uint64_t, 4> ne,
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
  auto dense_facts = [](kernels::StorageType type, std::array<std::int64_t, 4> ne, void* ptr,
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

  // --- 1. 3D batched out_a (ne[2] = 2) with both F16 and F32 input ---
  auto make_dense_op = [&](format::Encoding enc, std::array<std::uint64_t, 4> ne,
                           std::uint64_t elem_bytes, const FakeExl3Tensor& t) {
    kernels::SelectedOperand op;
    op.desc = dense_desc(enc, ne, elem_bytes);
    op.tensor = MakeExl3Ref(t);
    return op;
  };
  constexpr int kK = 256;
  constexpr int kN = 128;
  constexpr int kB = 2;
  constexpr int kRows = 1;
  HostExl3Matrix s0 = MakeMul1Matrix(kK, kN, /*k2=*/4, 0xA100U);
  HostExl3Matrix s1 = MakeMul1Matrix(kK, kN, /*k2=*/6, 0xA101U);
  std::mt19937 rng(0xA200U);
  std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
  std::vector<float> hx_f32(static_cast<std::size_t>(kB) * kRows * kK);
  std::vector<__half> hx_f16(hx_f32.size());
  for (std::size_t i = 0; i < hx_f32.size(); ++i) {
    hx_f16[i] = __float2half(dist(rng));
    hx_f32[i] = __half2float(hx_f16[i]);
  }
  std::vector<float> want_3d(static_cast<std::size_t>(kB) * kRows * kN, 0.0F);
  for (std::size_t b = 0; b < static_cast<std::size_t>(kB); ++b) {
    const auto& hm = (b == 0) ? s0 : s1;
    for (std::size_t c = 0; c < static_cast<std::size_t>(kN); ++c) {
      double acc = 0.0;
      for (std::size_t i = 0; i < static_cast<std::size_t>(kK); ++i) {
        acc += static_cast<double>(hx_f32[(b * static_cast<std::size_t>(kK)) + i]) *
               static_cast<double>(hm.w_orig[(c * static_cast<std::size_t>(kK)) + i]);
      }
      want_3d[(b * static_cast<std::size_t>(kN)) + c] = static_cast<float>(acc);
    }
  }
  DeviceBuf dx_f16(hx_f16.size() * 2U);
  DeviceBuf dx_f32(hx_f32.size() * 4U);
  DeviceBuf dy_3d(want_3d.size() * 4U);
  dx_f16.CopyFrom(hx_f16.data(), dx_f16.bytes);
  dx_f32.CopyFrom(hx_f32.data(), dx_f32.bytes);

  // Helper: build the 4 format-derived EXL3 physical parts for a kMul1 stacked operand.
  auto make_part_facts = [&](std::uint64_t single, std::uint64_t count, void* ptr) {
    kernels::TensorFacts f;
    f.type = kernels::StorageType::kOther;
    f.ne = {static_cast<std::int64_t>(single * count), 1, 1, 1};
    f.nb = {1, single * count, single * count, single * count};
    f.data = ptr;
    f.element_bytes = 1;
    f.row_bytes = single * count;
    f.elements = static_cast<std::int64_t>(single * count);
    f.bytes = single * count;
    f.extent = f.bytes;
    f.contiguous = true;
    f.current = true;
    return f;
  };
  DeviceBuf d_marker(64);
  d_marker.Zero();
  auto make_exl3_op = [&](int cols, int rows, int count, std::uint8_t rep_k2,
                          std::array<FakeExl3Tensor, 4>& store, const HostExl3Matrix& first,
                          std::vector<std::uint64_t> addrs_c, std::vector<std::uint64_t> addrs_su,
                          std::vector<std::uint64_t> addrs_sv, std::vector<std::uint8_t> k2s) {
    kernels::SelectedOperand op;
    op.desc.format.encoding = format::Encoding::kExl3Trellis;
    op.desc.format.layout = format::Layout::kExl3Tiles;
    op.desc.format.params = {.k_bits = static_cast<std::uint8_t>(rep_k2 / 2U),
                             .codebook = format::Codebook::kMul1,
                             .half_bit = (rep_k2 & 1U) != 0U};
    op.desc.format.shape.ne = {static_cast<std::uint64_t>(cols), static_cast<std::uint64_t>(rows),
                               static_cast<std::uint64_t>(count), 1};
    op.desc.format.shape.rank = 3;
    auto one = op.desc.format;
    one.shape.rank = 2;
    one.shape.ne[2] = one.shape.ne[3] = 1;
    const auto extents = format::PartsOf(one);
    EXPECT_TRUE(extents.has_value());
    const auto cnt = static_cast<std::uint64_t>(count);
    constexpr std::array<format::PartRole, 4> kRoles = {
        format::PartRole::kCodes, format::PartRole::kInputSigns, format::PartRole::kOutputSigns,
        format::PartRole::kCodebookMarker};
    const std::array<void*, 4> ptrs = {first.d_trellis.ptr, first.d_suh.ptr, first.d_svh.ptr,
                                       d_marker.ptr};
    for (std::size_t i = 0; i < 4; ++i) {
      const auto ext = extents->Find(kRoles[i]);
      EXPECT_TRUE(ext.has_value());
      store[i].facts = make_part_facts(ext ? ext->readable : 1U, cnt, ptrs[i]);
      kernels::SelectedPart part;
      part.role = kRoles[i];
      part.tensor = MakeExl3Ref(store[i]);
      if (i == 0) {
        part.slice_addresses = std::move(addrs_c);
        part.slice_k2 = std::move(k2s);
      } else if (i == 1) {
        part.slice_addresses = std::move(addrs_su);
      } else if (i == 2) {
        part.slice_addresses = std::move(addrs_sv);
      }
      op.parts.push_back(std::move(part));
    }
    return op;
  };
  std::array<FakeExl3Tensor, 4> w3d_store;
  const auto op_w3d = make_exl3_op(
      kK, kN, kB, /*rep_k2=*/4, w3d_store, s0, {s0.d_trellis.addr(), s1.d_trellis.addr()},
      {s0.d_suh.addr(), s1.d_suh.addr()}, {s0.d_svh.addr(), s1.d_svh.addr()}, {4, 6});
  FakeExl3Tensor fx_f16{
      .facts = dense_facts(kernels::StorageType::kF16, {kK, kRows, kB, 1}, dx_f16.ptr, 2)};
  FakeExl3Tensor fx_f32{
      .facts = dense_facts(kernels::StorageType::kF32, {kK, kRows, kB, 1}, dx_f32.ptr, 4)};
  FakeExl3Tensor fy_3d{
      .facts = dense_facts(kernels::StorageType::kF32, {kN, kRows, kB, 1}, dy_3d.ptr, 4)};
  const auto op_xf16 = make_dense_op(format::Encoding::kF16, {kK, kRows, kB, 1}, 2, fx_f16);
  const auto op_xf32 = make_dense_op(format::Encoding::kF32, {kK, kRows, kB, 1}, 4, fx_f32);
  const auto op_y3d = make_dense_op(format::Encoding::kF32, {kN, kRows, kB, 1}, 4, fy_3d);

  ir::Node mm_node;
  mm_node.key = ir::Primitive(ir::Op::kMatMul);
  mm_node.nsrc = 2;
  mm_node.nout = 1;
  const auto* gemv_decl = find_decl("exl3.device.linear.gemv");
  const auto* gemv_f32_decl = find_decl("exl3.device.linear.gemv.f32_input");
  ASSERT_NE(gemv_decl, nullptr);
  ASSERT_NE(gemv_f32_decl, nullptr);
  // F16-only decl must refuse F32 input.
  EXPECT_FALSE((*src)->Lower(*gemv_decl, mm_node, std::array{op_w3d, op_xf32}, std::array{op_y3d}));
  // Check F16 and F32 3D batched out_a.
  for (const bool use_f32 : {false, true}) {
    const auto* decl = use_f32 ? gemv_f32_decl : gemv_decl;
    const auto& op_x = use_f32 ? op_xf32 : op_xf16;
    auto call = (*src)->Lower(*decl, mm_node, std::array{op_w3d, op_x}, std::array{op_y3d});
    ASSERT_TRUE(call) << "use_f32=" << use_f32 << ": " << call.error().detail;
    EXPECT_GE((*call)->launches(), static_cast<std::uint64_t>(kB));
    DeviceBuf scr((*call)->scratch_bytes());
    auto bound = (*call)->Bind(*decl, **launch, {.base = scr.addr(), .bytes = scr.bytes});
    ASSERT_TRUE(bound) << "use_f32=" << use_f32 << ": " << bound.error().detail;
    dy_3d.Zero();
    ASSERT_TRUE((*bound)->Run(*native).has_value());
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    std::vector<float> got(want_3d.size());
    dy_3d.CopyTo(got.data(), got.size() * 4U);
    EXPECT_GT(Cosine(want_3d, got), 0.9999) << "use_f32=" << use_f32;
    EXPECT_LT(MaxRelError(want_3d, got), 0.01) << "use_f32=" << use_f32;
  }

  // --- 1b. MQA 3D out_a planner reachability at rows=1 (GEMV) and rows=1024 (GEMM;
  //         reconstruct/reconstruct_fused MUST refuse ne[2]>1!) ---
  {
    const auto* gemm_decl = find_decl("exl3.device.linear.gemm");
    const auto* recon_decl = find_decl("exl3.device.linear.reconstruct");
    const auto* recon_fused_decl = find_decl("exl3.device.linear.reconstruct_fused");
    ASSERT_NE(gemm_decl, nullptr);
    auto check_3d_accept = [&](const execution::Implementation* d, std::uint64_t rows) {
      if (!d || !d->capability || !d->capability->accepts) return false;
      const std::array<execution::OperandFormat, 3> ops = {{
          {.operand = 0,
           .encoding = format::Encoding::kExl3Trellis,
           .layout = format::Layout::kExl3Tiles,
           .params = {.k_bits = 2, .codebook = format::Codebook::kMul1, .half_bit = false},
           .ne = {kK, kN, kB, 1}},
          {.operand = 1,
           .encoding = format::Encoding::kF16,
           .layout = format::Layout::kDense,
           .ne = {kK, rows, kB, 1}},
          {.operand = execution::kOutputOperand,
           .encoding = format::Encoding::kF32,
           .layout = format::Layout::kDense,
           .ne = {kN, rows, kB, 1}},
      }};
      execution::CapabilityQuery q;
      q.op = ir::Primitive(ir::Op::kMatMul);
      q.operands = ops;
      q.arch = 121;
      q.features = execution::kF16Mma;
      q.rows = rows;
      q.k = kK;
      q.n = kN;
      return d->capability->accepts(q);
    };
    EXPECT_TRUE(check_3d_accept(gemv_decl, 1));
    EXPECT_TRUE(check_3d_accept(gemm_decl, 1024));
    for (const auto& d : decls) {
      if (d.name.contains(".linear.reconstruct")) {
        EXPECT_FALSE(check_3d_accept(&d, 1024)) << d.name;
      }
    }
    (void)recon_decl;
    (void)recon_fused_decl;

    // Lower MQA 3D out_a at rows=1024 (above reconstruction crossover) via GEMM.
    constexpr int kBigRows = 1024;
    DeviceBuf dx_big(static_cast<std::uint64_t>(kB) * kBigRows * kK * 2U);
    DeviceBuf dy_big(static_cast<std::uint64_t>(kB) * kBigRows * kN * 4U);
    FakeExl3Tensor fx_big{
        .facts = dense_facts(kernels::StorageType::kF16, {kK, kBigRows, kB, 1}, dx_big.ptr, 2)};
    FakeExl3Tensor fy_big{
        .facts = dense_facts(kernels::StorageType::kF32, {kN, kBigRows, kB, 1}, dy_big.ptr, 4)};
    const auto op_xbig = make_dense_op(format::Encoding::kF16, {kK, kBigRows, kB, 1}, 2, fx_big);
    const auto op_ybig = make_dense_op(format::Encoding::kF32, {kN, kBigRows, kB, 1}, 4, fy_big);
    auto big_call =
        (*src)->Lower(*gemm_decl, mm_node, std::array{op_w3d, op_xbig}, std::array{op_ybig});
    ASSERT_TRUE(big_call) << big_call.error().detail;
    EXPECT_GE((*big_call)->launches(), static_cast<std::uint64_t>(kB));
  }

  // --- 2. Mixed-K2 MoeCoopMixed, Routed() refusal, and MoeFusedMixed ---
  constexpr int kE = 4;
  constexpr int kUsed = 2;
  constexpr int kMH = 256;
  constexpr int kMI = 256;
  const std::array<int, kE> r_g = {2, 4, 3, 5};
  const std::array<int, kE> r_u = {4, 2, 5, 3};  // intentionally unequal gate vs up
  const std::array<int, kE> r_d = {3, 5, 2, 4};
  std::vector<HostExl3Matrix> gs, us, ds;
  std::array<std::vector<std::uint64_t>, 3> pt, psu, psv;
  std::array<std::vector<std::uint8_t>, 3> pk2;
  for (std::size_t e = 0; e < static_cast<std::size_t>(kE); ++e) {
    gs.push_back(MakeMul1Matrix(kMH, kMI, r_g[e], 0xB000U + static_cast<std::uint32_t>(e)));
    us.push_back(MakeMul1Matrix(kMH, kMI, r_u[e], 0xB100U + static_cast<std::uint32_t>(e)));
    ds.push_back(MakeMul1Matrix(kMI, kMH, r_d[e], 0xB200U + static_cast<std::uint32_t>(e)));
    const std::array<const HostExl3Matrix*, 3> ms = {&gs.back(), &us.back(), &ds.back()};
    for (std::size_t j = 0; j < 3; ++j) {
      pt[j].push_back(ms[j]->d_trellis.addr());
      psu[j].push_back(ms[j]->d_suh.addr());
      psv[j].push_back(ms[j]->d_svh.addr());
      pk2[j].push_back(static_cast<std::uint8_t>(ms[j]->k2));
    }
  }
  std::array<std::array<FakeExl3Tensor, 4>, 3> moe_stores;
  const auto op_mg =
      make_exl3_op(kMH, kMI, kE, pk2[0][0], moe_stores[0], gs[0], pt[0], psu[0], psv[0], pk2[0]);
  const auto op_mu =
      make_exl3_op(kMH, kMI, kE, pk2[1][0], moe_stores[1], us[0], pt[1], psu[1], psv[1], pk2[1]);
  const auto op_md =
      make_exl3_op(kMI, kMH, kE, pk2[2][0], moe_stores[2], ds[0], pt[2], psu[2], psv[2], pk2[2]);

  // Routed() MUST refuse heterogeneous slice_addresses.
  const auto* routed_decl = find_decl("exl3.device.moe.matmul_id");
  ASSERT_NE(routed_decl, nullptr);
  {
    DeviceBuf drx(static_cast<std::uint64_t>(kMH) * 2U);
    DeviceBuf drids(static_cast<std::uint64_t>(kUsed) * 4U);
    DeviceBuf dry(static_cast<std::uint64_t>(kMI) * kUsed * 4U);
    FakeExl3Tensor frx{.facts =
                           dense_facts(kernels::StorageType::kF16, {kMH, 1, 1, 1}, drx.ptr, 2)};
    FakeExl3Tensor frids{
        .facts = dense_facts(kernels::StorageType::kI32, {kUsed, 1, 1, 1}, drids.ptr, 4)};
    FakeExl3Tensor fry{.facts =
                           dense_facts(kernels::StorageType::kF32, {kMI, kUsed, 1, 1}, dry.ptr, 4)};
    const auto ox = make_dense_op(format::Encoding::kF16, {kMH, 1, 1, 1}, 2, frx);
    const auto oi = make_dense_op(format::Encoding::kI32, {kUsed, 1, 1, 1}, 4, frids);
    const auto oy = make_dense_op(format::Encoding::kF32, {kMI, kUsed, 1, 1}, 4, fry);
    ir::Node rid_node;
    rid_node.key = ir::Primitive(ir::Op::kMatMulId);
    rid_node.nsrc = 3;
    rid_node.nout = 1;
    EXPECT_FALSE((*src)->Lower(*routed_decl, rid_node, std::array{op_mg, ox, oi}, std::array{oy}));
  }

  // MoeCoopMixed (decode, tokens = 2): unequal gate/up representative rates allowed.
  const auto* coop_decl = find_decl("exl3.device.moe.coop");
  const auto* fused_decl = find_decl("exl3.device.moe.fused");
  ASSERT_NE(coop_decl, nullptr);
  ASSERT_NE(fused_decl, nullptr);
  ir::MoeExpertsParams mp;
  mp.hidden = static_cast<std::uint32_t>(kMI);
  mp.glu.kind = ir::GluKind::kSwiGluClamp;
  mp.glu.limit = 10.0F;
  mp.glu.swapped = false;
  ir::Node moe_node;
  moe_node.key = ir::Fused(ir::FusedKind::kRoutedExperts);
  moe_node.nsrc = 6;
  moe_node.nout = 1;
  static_assert(sizeof(mp) <= sizeof(moe_node.params));
  std::memcpy(moe_node.params.data(), &mp, sizeof(mp));

  auto run_moe_check = [&](const execution::Implementation* decl,
                           const kernels::SelectedOperand& mg, const kernels::SelectedOperand& mu,
                           const kernels::SelectedOperand& md,
                           const std::vector<HostExl3Matrix>& u_mats, int toks, const char* tag) {
    std::vector<__half> mx_h(static_cast<std::size_t>(toks) * kMH);
    std::vector<float> mx_f(mx_h.size());
    for (std::size_t i = 0; i < mx_h.size(); ++i) {
      mx_h[i] = __float2half(dist(rng));
      mx_f[i] = __half2float(mx_h[i]);
    }
    std::vector<std::int32_t> mids(static_cast<std::size_t>(toks) * kUsed);
    std::vector<float> mw(mids.size());
    for (int t = 0; t < toks; ++t) {
      mids[(static_cast<std::size_t>(t) * kUsed) + 0] = t % kE;
      mids[(static_cast<std::size_t>(t) * kUsed) + 1] = (t + 1) % kE;
      mw[(static_cast<std::size_t>(t) * kUsed) + 0] = 0.65F;
      mw[(static_cast<std::size_t>(t) * kUsed) + 1] = 0.35F;
    }
    DeviceBuf dmx(mx_h.size() * 2U);
    DeviceBuf dmids(mids.size() * 4U);
    DeviceBuf dmw(mw.size() * 4U);
    DeviceBuf dmy(static_cast<std::uint64_t>(toks) * kMH * 4U);
    dmx.CopyFrom(mx_h.data(), dmx.bytes);
    dmids.CopyFrom(mids.data(), dmids.bytes);
    dmw.CopyFrom(mw.data(), dmw.bytes);
    dmy.Zero();

    FakeExl3Tensor fx{.facts =
                          dense_facts(kernels::StorageType::kF16, {kMH, toks, 1, 1}, dmx.ptr, 2)};
    FakeExl3Tensor fi{
        .facts = dense_facts(kernels::StorageType::kI32, {kUsed, toks, 1, 1}, dmids.ptr, 4)};
    FakeExl3Tensor fw{.facts =
                          dense_facts(kernels::StorageType::kF32, {kUsed, toks, 1, 1}, dmw.ptr, 4)};
    FakeExl3Tensor fy{.facts =
                          dense_facts(kernels::StorageType::kF32, {kMH, toks, 1, 1}, dmy.ptr, 4)};
    const auto ox =
        make_dense_op(format::Encoding::kF16, {kMH, static_cast<std::uint64_t>(toks), 1, 1}, 2, fx);
    const auto oi = make_dense_op(format::Encoding::kI32,
                                  {kUsed, static_cast<std::uint64_t>(toks), 1, 1}, 4, fi);
    const auto ow = make_dense_op(format::Encoding::kF32,
                                  {kUsed, static_cast<std::uint64_t>(toks), 1, 1}, 4, fw);
    const auto oy =
        make_dense_op(format::Encoding::kF32, {kMH, static_cast<std::uint64_t>(toks), 1, 1}, 4, fy);
    auto call = (*src)->Lower(*decl, moe_node, std::array{mg, mu, md, ox, oi, ow}, std::array{oy});
    ASSERT_TRUE(call) << tag << ": " << call.error().detail;
    DeviceBuf scr((*call)->scratch_bytes());
    scr.Zero();
    auto bound = (*call)->Bind(*decl, **launch, {.base = scr.addr(), .bytes = scr.bytes});
    ASSERT_TRUE(bound) << tag << ": " << bound.error().detail;
    ASSERT_TRUE((*launch)->BeforeReplay().has_value()) << tag;
    ASSERT_TRUE((*bound)->Run(*native).has_value()) << tag;
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess) << tag;
    std::vector<float> got(static_cast<std::size_t>(toks) * static_cast<std::size_t>(kMH));
    dmy.CopyTo(got.data(), got.size() * 4U);
    auto check_tok = [&](int t) {
      std::vector<float> want(static_cast<std::size_t>(kMH), 0.0F);
      for (std::size_t k = 0; k < static_cast<std::size_t>(kUsed); ++k) {
        const auto slot = (static_cast<std::size_t>(t) * static_cast<std::size_t>(kUsed)) + k;
        const auto e = static_cast<std::size_t>(mids[slot]);
        std::vector<float> gv(static_cast<std::size_t>(kMI));
        std::vector<float> uv(static_cast<std::size_t>(kMI));
        std::vector<float> hv(static_cast<std::size_t>(kMI));
        for (std::size_t i = 0; i < static_cast<std::size_t>(kMI); ++i) {
          double ag = 0.0, au = 0.0;
          for (std::size_t c = 0; c < static_cast<std::size_t>(kMH); ++c) {
            const double xv =
                mx_f[(static_cast<std::size_t>(t) * static_cast<std::size_t>(kMH)) + c];
            ag += xv * gs[e].w_orig[(i * static_cast<std::size_t>(kMH)) + c];
            au += xv * u_mats[e].w_orig[(i * static_cast<std::size_t>(kMH)) + c];
          }
          hv[i] = ActSwigluClamp(static_cast<float>(ag), static_cast<float>(au), 10.0F);
        }
        for (std::size_t c = 0; c < static_cast<std::size_t>(kMH); ++c) {
          double ad = 0.0;
          for (std::size_t i = 0; i < static_cast<std::size_t>(kMI); ++i) {
            ad +=
                static_cast<double>(hv[i]) * ds[e].w_orig[(c * static_cast<std::size_t>(kMI)) + i];
          }
          want[c] += mw[slot] * static_cast<float>(ad);
        }
      }
      const std::vector<float> got_t(got.begin() + (static_cast<std::ptrdiff_t>(t) * kMH),
                                     got.begin() + (static_cast<std::ptrdiff_t>(t + 1) * kMH));
      EXPECT_GT(Cosine(want, got_t), 0.999) << tag << " tok=" << t;
    };
    check_tok(0);
    check_tok(toks - 1);
  };
  // Decode (coop): allows unequal gate/up representative rates.
  run_moe_check(coop_decl, op_mg, op_mu, op_md, us, /*toks=*/2, "MoeCoopMixed");

  // Prefill (fused): gate K2 == up K2 per expert while varying across experts.
  const std::array<int, kE> r_u_eq = {2, 4, 3, 5};
  std::vector<HostExl3Matrix> us_eq;
  std::vector<std::uint64_t> pt_eq, psu_eq, psv_eq;
  std::vector<std::uint8_t> pk2_eq;
  for (std::size_t e = 0; e < static_cast<std::size_t>(kE); ++e) {
    us_eq.push_back(MakeMul1Matrix(kMH, kMI, r_u_eq[e], 0xB300U + static_cast<std::uint32_t>(e)));
    pt_eq.push_back(us_eq.back().d_trellis.addr());
    psu_eq.push_back(us_eq.back().d_suh.addr());
    psv_eq.push_back(us_eq.back().d_svh.addr());
    pk2_eq.push_back(static_cast<std::uint8_t>(us_eq.back().k2));
  }
  // Prefill (fused) must reject unequal gate/up representative rates.
  {
    DeviceBuf tmp_x(static_cast<std::uint64_t>(64) * kMH * 2U);
    DeviceBuf tmp_i(static_cast<std::uint64_t>(64) * kUsed * 4U);
    DeviceBuf tmp_w(static_cast<std::uint64_t>(64) * kUsed * 4U);
    DeviceBuf tmp_y(static_cast<std::uint64_t>(64) * kMH * 4U);
    FakeExl3Tensor fx{.facts =
                          dense_facts(kernels::StorageType::kF16, {kMH, 64, 1, 1}, tmp_x.ptr, 2)};
    FakeExl3Tensor fi{.facts =
                          dense_facts(kernels::StorageType::kI32, {kUsed, 64, 1, 1}, tmp_i.ptr, 4)};
    FakeExl3Tensor fw{.facts =
                          dense_facts(kernels::StorageType::kF32, {kUsed, 64, 1, 1}, tmp_w.ptr, 4)};
    FakeExl3Tensor fy{.facts =
                          dense_facts(kernels::StorageType::kF32, {kMH, 64, 1, 1}, tmp_y.ptr, 4)};
    const auto ox = make_dense_op(format::Encoding::kF16, {kMH, 64, 1, 1}, 2, fx);
    const auto oi = make_dense_op(format::Encoding::kI32, {kUsed, 64, 1, 1}, 4, fi);
    const auto ow = make_dense_op(format::Encoding::kF32, {kUsed, 64, 1, 1}, 4, fw);
    const auto oy = make_dense_op(format::Encoding::kF32, {kMH, 64, 1, 1}, 4, fy);
    EXPECT_FALSE((*src)->Lower(*fused_decl, moe_node, std::array{op_mg, op_mu, op_md, ox, oi, ow},
                               std::array{oy}));
  }
  std::array<FakeExl3Tensor, 4> eq_store;
  const auto op_mu_eq =
      make_exl3_op(kMH, kMI, kE, pk2_eq[0], eq_store, us_eq[0], pt_eq, psu_eq, psv_eq, pk2_eq);
  run_moe_check(fused_decl, op_mg, op_mu_eq, op_md, us_eq, /*toks=*/64, "MoeFusedMixed-single");
  // Exercise MoeFusedMixed with tokens > kMoeFusedMaxSubTokens (8192) so sub-chunk loop runs twice.
  run_moe_check(fused_decl, op_mg, op_mu_eq, op_md, us_eq, /*toks=*/8256,
                "MoeFusedMixed-subchunked");

  (void)(*exec)->DestroyStream(*stream_id);
}

}  // namespace
}  // namespace llmp
