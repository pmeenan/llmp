// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GPU unit tests for Pre-M4 Stream D, Chunk D2 CUDA kernels:
//   - LaunchWideReadNorm (with & without shortcut) + LaunchWideWrite
//   - LaunchClampedRelu2 (clamped 16.0 and unclamped 0.0)
//   - LaunchGdpConvL2Norm + LaunchGdpRecurrenceF32 + LaunchGdpGatedNorm
//     (including bit-exact M=1 vs Verify(4) + Commit(k) ReplaySSM parity!)
//   - LaunchAffineLayerNorm + LaunchUe8m0QuantE4m3 + LaunchDsaKvStoreFp8Ds +
//     LaunchDsaIndexerStoreFp8 + LaunchDsaIndexerScore + LaunchDsaTopKSelect +
//     LaunchDsaSparseMqaFp8Ds.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "kernels/ggml/dsa_ops.h"
#include "kernels/ggml/gdp_householder.h"
#include "kernels/ggml/wide_residual.h"

namespace {

using namespace llmp::kernels::ggml;

template <typename T>
struct DeviceBuf {
  T* ptr = nullptr;
  std::size_t n = 0;
  explicit DeviceBuf(std::size_t count) : n(count) {
    if (n > 0) EXPECT_EQ(cudaMalloc(&ptr, n * sizeof(T)), cudaSuccess);
  }
  explicit DeviceBuf(const std::vector<T>& host) : DeviceBuf(host.size()) {
    if (n > 0)
      EXPECT_EQ(cudaMemcpy(ptr, host.data(), n * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
  }
  ~DeviceBuf() {
    if (ptr != nullptr) cudaFree(ptr);
  }
  std::vector<T> ToHost() const {
    std::vector<T> out(n);
    if (n > 0)
      EXPECT_EQ(cudaMemcpy(out.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
    return out;
  }
};

float RoundBf16(float x) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  if ((bits & 0x7F800000U) == 0x7F800000U) {
    if ((bits & 0x007FFFFFU) != 0U) bits |= 0x00400000U;
    bits &= 0xFFFF0000U;
  } else {
    bits = (bits + (0x00007FFFU + ((bits >> 16U) & 1U))) & 0xFFFF0000U;
  }
  float out = 0.0F;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

float SigmoidF(float x) { return 1.0F / (1.0F + std::exp(-x)); }
float SiluF(float x) { return x / (1.0F + std::exp(-x)); }

float Ue8m0CeilScale(float amax) {
  const double a = std::max(static_cast<double>(amax), 1e-10);
  return static_cast<float>(std::ldexp(1.0, static_cast<int>(std::ceil(std::log2(a / 448.0)))));
}

// ------------------------------------------------------------ Wide residuals

TEST(NemoChonkD2Gpu, WideReadNormShortcutAndWrite) {
  constexpr std::uint32_t W = 64;
  constexpr std::uint32_t S = 3;
  constexpr std::uint32_t R = 5;
  constexpr float kEps = 1e-5F;
  constexpr float kMaxForget = 0.1F;

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-2.0F, 2.0F);
  std::vector<float> h_res(W * S * R), h_rl(S), h_nw(W), h_srl(S), h_snw(W), h_u(W * R), h_wl(S),
      h_retl(S);
  for (auto& v : h_res) v = dist(rng);
  for (auto& v : h_rl) v = dist(rng);
  for (auto& v : h_nw) v = dist(rng);
  for (auto& v : h_srl) v = dist(rng);
  for (auto& v : h_snw) v = dist(rng);
  for (auto& v : h_u) v = dist(rng);
  for (auto& v : h_wl) v = dist(rng);
  for (auto& v : h_retl) v = dist(rng);

  DeviceBuf<float> d_res(h_res), d_rl(h_rl), d_nw(h_nw), d_srl(h_srl), d_snw(h_snw), d_u(h_u),
      d_wl(h_wl), d_retl(h_retl), d_out(W * R), d_sc(W * R), d_res_out(W * S * R);
  ASSERT_EQ(LaunchWideReadNorm(d_res.ptr, d_rl.ptr, d_nw.ptr, d_out.ptr, d_srl.ptr, d_snw.ptr,
                               d_sc.ptr, W, S, R, kEps, nullptr),
            cudaSuccess);
  ASSERT_EQ(LaunchWideWrite(d_res.ptr, d_u.ptr, d_wl.ptr, d_retl.ptr, d_res_out.ptr, W, S, R,
                            kMaxForget, nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const auto got_out = d_out.ToHost();
  const auto got_sc = d_sc.ToHost();
  const auto got_res = d_res_out.ToHost();

  for (std::uint32_t r = 0; r < R; ++r) {
    auto check_read = [&](const std::vector<float>& logits, const std::vector<float>& nw,
                          const std::vector<float>& got) {
      std::vector<float> m(W);
      float ss = 0.0F;
      for (std::uint32_t i = 0; i < W; ++i) {
        float acc = 0.0F;
        for (std::uint32_t s = 0; s < S; ++s) {
          acc += RoundBf16(SigmoidF(logits[s])) * h_res[((r * S + s) * W) + i];
        }
        m[i] = RoundBf16(acc);
        ss += m[i] * m[i];
      }
      const float inv = 1.0F / std::sqrt((ss / W) + kEps);
      for (std::uint32_t i = 0; i < W; ++i) {
        EXPECT_NEAR(got[(r * W) + i], m[i] * inv * nw[i], 1e-4F);
      }
    };
    check_read(h_rl, h_nw, got_out);
    check_read(h_srl, h_snw, got_sc);
    for (std::uint32_t s = 0; s < S; ++s) {
      const float w = 2.0F * SigmoidF(h_wl[s]);
      const float rho = 1.0F - (kMaxForget * SigmoidF(-h_retl[s]));
      for (std::uint32_t i = 0; i < W; ++i) {
        const float want = RoundBf16((rho * h_res[((r * S + s) * W) + i]) + (w * h_u[(r * W) + i]));
        EXPECT_FLOAT_EQ(got_res[((r * S + s) * W) + i], want);
      }
    }
  }
}

TEST(NemoChonkD2Gpu, ClampedRelu2Parity) {
  std::vector<float> in{-100.0F, -16.0F, -0.01F, 0.0F, 0.5F, 8.0F, 16.0F, 32.0F, 1000.0F};
  DeviceBuf<float> d_in(in), d_out(in.size());
  ASSERT_EQ(LaunchClampedRelu2(d_in.ptr, d_out.ptr, in.size(), 16.0F, nullptr), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto got = d_out.ToHost();
  for (std::size_t i = 0; i < in.size(); ++i) {
    const float c = RoundBf16(16.0F * std::tanh(in[i] / 16.0F));
    const float r = c > 0.0F ? c : 0.0F;
    EXPECT_NEAR(got[i], r * r, 1e-3F);
  }
}

// -------------------------------------------- GDP Householder-3 & ReplaySSM

TEST(NemoChonkD2Gpu, GdpHouseholder3BitExactReplaySsm) {
  // Real NemoChonk head geometry (128x64, householder=3, conv=4), 2 heads for fast test.
  const GdpGeometry geom{.k_heads = 2,
                         .v_heads = 2,
                         .k_head_dim = 128,
                         .v_head_dim = 64,
                         .householder = 3,
                         .conv_kernel = 4,
                         .eps = 1e-5F,
                         .grouped = false};
  constexpr std::uint32_t M = 4;
  const std::uint32_t ch = geom.channels();
  const std::uint32_t hist = geom.conv_kernel - 1U;
  const std::uint32_t state_elems = geom.k_head_dim * geom.v_head_dim * geom.v_heads;

  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
  std::vector<float> h_hist0(hist * ch), h_state0(state_elems), h_qkv(M * ch),
      h_conv_w(geom.conv_kernel * ch), h_gate(M * geom.v_heads),
      h_beta(M * geom.v_heads * geom.householder), h_z(M * geom.v_heads * geom.v_head_dim),
      h_nw(geom.v_heads * geom.v_head_dim);
  for (auto& v : h_hist0) v = dist(rng);
  for (auto& v : h_state0) v = dist(rng) * 0.1F;
  for (auto& v : h_qkv) v = dist(rng);
  for (auto& v : h_conv_w) v = dist(rng);
  for (auto& v : h_gate) v = -0.05F - std::fabs(dist(rng));
  for (auto& v : h_beta) v = SigmoidF(dist(rng));
  for (auto& v : h_z) v = dist(rng) * 2.0F;
  for (auto& v : h_nw) v = 0.5F + std::fabs(dist(rng));

  // Verify(4) with read_only=true: must NOT modify hist0 or state0!
  DeviceBuf<float> d_hist_v(h_hist0), d_state_v(h_state0), d_qkv(h_qkv), d_cw(h_conv_w),
      d_conv_saved(M * ch), d_gate(h_gate), d_beta(h_beta),
      d_out_v(M * geom.v_heads * geom.v_head_dim);
  ASSERT_EQ(LaunchGdpConvL2Norm(d_hist_v.ptr, d_qkv.ptr, d_cw.ptr, d_conv_saved.ptr, d_hist_v.ptr,
                                geom, M, /*read_only=*/true, nullptr),
            cudaSuccess);
  ASSERT_EQ(LaunchGdpRecurrenceF32(d_conv_saved.ptr, d_gate.ptr, d_beta.ptr, d_state_v.ptr,
                                   d_out_v.ptr, nullptr, geom, M, M, /*read_only=*/true, nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(std::memcmp(d_hist_v.ToHost().data(), h_hist0.data(), h_hist0.size() * 4), 0);
  EXPECT_EQ(std::memcmp(d_state_v.ToHost().data(), h_state0.data(), h_state0.size() * 4), 0);

  // Bit-exactness: for EVERY k in {0, 1, 2, 3, 4}, Verify(4) + Commit(k) MUST
  // equal serial M=1 decode repeated k times BIT FOR BIT!
  for (std::uint32_t k = 0; k <= M; ++k) {
    // Path A: Commit(k) from Verify(4)'s strictly-FP32 saved buffers.
    DeviceBuf<float> d_hist_c(h_hist0), d_state_c(h_state0),
        d_out_c(M * geom.v_heads * geom.v_head_dim);
    ASSERT_EQ(LaunchGdpCommitConvHist(d_hist_c.ptr, d_qkv.ptr, geom, k, M, nullptr), cudaSuccess);
    ASSERT_EQ(
        LaunchGdpRecurrenceF32(d_conv_saved.ptr, d_gate.ptr, d_beta.ptr, d_state_c.ptr, d_out_c.ptr,
                               d_state_c.ptr, geom, M, k, /*read_only=*/false, nullptr),
        cudaSuccess);

    // Path B: Serial M=1 decode k times.
    DeviceBuf<float> d_hist_s(h_hist0), d_state_s(h_state0), d_conv_1(ch),
        d_out_1(geom.v_heads * geom.v_head_dim);
    std::vector<float> serial_out(k * geom.v_heads * geom.v_head_dim);
    for (std::uint32_t t = 0; t < k; ++t) {
      ASSERT_EQ(LaunchGdpConvL2Norm(d_hist_s.ptr, d_qkv.ptr + (t * ch), d_cw.ptr, d_conv_1.ptr,
                                    d_hist_s.ptr, geom, 1, /*read_only=*/false, nullptr),
                cudaSuccess);
      ASSERT_EQ(LaunchGdpRecurrenceF32(d_conv_1.ptr, d_gate.ptr + (t * geom.v_heads),
                                       d_beta.ptr + (t * geom.v_heads * geom.householder),
                                       d_state_s.ptr, d_out_1.ptr, d_state_s.ptr, geom, 1, 1,
                                       /*read_only=*/false, nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(serial_out.data() + (t * geom.v_heads * geom.v_head_dim), d_out_1.ptr,
                           geom.v_heads * geom.v_head_dim * 4, cudaMemcpyDeviceToHost),
                cudaSuccess);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto hc = d_hist_c.ToHost();
    const auto hs = d_hist_s.ToHost();
    const auto sc = d_state_c.ToHost();
    const auto ss = d_state_s.ToHost();
    const auto oc = d_out_c.ToHost();
    EXPECT_EQ(std::memcmp(hc.data(), hs.data(), hc.size() * 4), 0) << "hist mismatch at k=" << k;
    EXPECT_EQ(std::memcmp(sc.data(), ss.data(), sc.size() * 4), 0) << "state mismatch at k=" << k;
    if (k > 0) {
      EXPECT_EQ(std::memcmp(oc.data(), serial_out.data(), serial_out.size() * 4), 0)
          << "attn_out mismatch at k=" << k;
    }
  }

  // Verify GdpGatedNorm with per_head_norm_w=true and norm_before_gate=false vs true.
  DeviceBuf<float> d_z(h_z), d_nw(h_nw), d_gn_after(d_out_v.n), d_gn_before(d_out_v.n);
  ASSERT_EQ(LaunchGdpGatedNorm(d_out_v.ptr, d_z.ptr, d_nw.ptr, d_gn_after.ptr, geom.v_head_dim,
                               geom.v_heads, M, 1e-5F, /*norm_before_gate=*/false,
                               /*silu_gate=*/true, nullptr, /*per_head_norm_w=*/true),
            cudaSuccess);
  ASSERT_EQ(LaunchGdpGatedNorm(d_out_v.ptr, d_z.ptr, d_nw.ptr, d_gn_before.ptr, geom.v_head_dim,
                               geom.v_heads, M, 1e-5F, /*norm_before_gate=*/true,
                               /*silu_gate=*/true, nullptr, /*per_head_norm_w=*/true),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto o_raw = d_out_v.ToHost();
  const auto gn_a = d_gn_after.ToHost();
  const auto gn_b = d_gn_before.ToHost();
  float max_ab = 0.0F;
  for (std::uint32_t t = 0; t < M; ++t) {
    for (std::uint32_t h = 0; h < geom.v_heads; ++h) {
      const std::size_t base = ((t * geom.v_heads) + h) * geom.v_head_dim;
      double ss = 0.0;
      for (std::uint32_t i = 0; i < geom.v_head_dim; ++i) {
        const double pre = o_raw[base + i] * SiluF(h_z[base + i]);
        ss += pre * pre;
      }
      const double inv = 1.0 / std::sqrt((ss / geom.v_head_dim) + 1e-5);
      for (std::uint32_t i = 0; i < geom.v_head_dim; ++i) {
        const double want =
            o_raw[base + i] * SiluF(h_z[base + i]) * inv * h_nw[(h * geom.v_head_dim) + i];
        EXPECT_NEAR(gn_a[base + i], want, 1e-4F);
        max_ab = std::max(max_ab, std::fabs(gn_a[base + i] - gn_b[base + i]));
      }
    }
  }
  EXPECT_GT(max_ab, 1e-2F);
}

// --------------------------------------------------- DSA & UE8M0 FP8

TEST(NemoChonkD2Gpu, DsaAffineLayerNormUe8m0KvAndSparseMqa) {
  constexpr std::uint32_t D = 256;
  constexpr std::uint32_t IDIM = 128;
  constexpr std::uint32_t IH = 4;
  constexpr std::uint32_t H = 4;
  constexpr std::uint32_t CELLS = 8;
  constexpr std::uint32_t TOPK = 4;
  constexpr std::uint32_t KV_BYTES = 528;   // 256 K + 256 V + 4 * F32 scales
  constexpr std::uint32_t IDX_BYTES = 132;  // 128 K_i + 1 * F32 scale

  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-3.0F, 3.0F);
  std::vector<float> h_x(2 * IDIM), h_gamma(IDIM), h_beta(IDIM);
  for (auto& v : h_x) v = dist(rng) + 5.0F;  // shifted mean to distinguish LayerNorm vs RMSNorm!
  for (auto& v : h_gamma) v = 0.5F + std::fabs(dist(rng));
  for (auto& v : h_beta) v = dist(rng);

  DeviceBuf<float> d_x(h_x), d_g(h_gamma), d_b(h_beta), d_ln(h_x.size());
  ASSERT_EQ(LaunchAffineLayerNorm(d_x.ptr, d_g.ptr, d_b.ptr, d_ln.ptr, IDIM, 2, 1e-6F, nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto got_ln = d_ln.ToHost();
  for (std::uint32_t r = 0; r < 2; ++r) {
    double sum = 0.0;
    for (std::uint32_t i = 0; i < IDIM; ++i) sum += h_x[(r * IDIM) + i];
    const double mean = sum / IDIM;
    double sq = 0.0;
    for (std::uint32_t i = 0; i < IDIM; ++i) {
      const double d = h_x[(r * IDIM) + i] - mean;
      sq += d * d;
    }
    const double inv = 1.0 / std::sqrt((sq / IDIM) + 1e-6);
    for (std::uint32_t i = 0; i < IDIM; ++i) {
      const double want = ((h_x[(r * IDIM) + i] - mean) * inv * h_gamma[i]) + h_beta[i];
      EXPECT_NEAR(got_ln[(r * IDIM) + i], want, 1e-4F);
    }
  }

  // Verify UE8M0 ceiling power-of-two scale (boundary + exact + zero).
  std::vector<float> h_q(3 * IDIM, 0.0F);
  h_q[0] = 448.0F;     // exact -> scale = 1.0
  h_q[IDIM] = 448.5F;  // just above -> scale = 2.0 (NOT 448.5/448!)
  // Block 2 all zeros -> 2^ceil(log2(1e-10/448))
  DeviceBuf<float> d_qv(h_q), d_scales(3);
  DeviceBuf<std::uint8_t> d_codes(h_q.size());
  ASSERT_EQ(LaunchUe8m0QuantE4m3(d_qv.ptr, d_codes.ptr, d_scales.ptr, IDIM, 3, nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto got_s = d_scales.ToHost();
  EXPECT_FLOAT_EQ(got_s[0], 1.0F);
  EXPECT_FLOAT_EQ(got_s[1], 2.0F);
  EXPECT_FLOAT_EQ(got_s[2], Ue8m0CeilScale(0.0F));
  for (float s : got_s) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(s);
    EXPECT_EQ(bits & 0x807FFFFFU, 0U) << "UE8M0 scale must be exact positive power of two!";
  }

  // Full DSA pipeline: KV store (528 B/tok) + indexer store (132 B/tok) +
  // score + deterministic top-K + sparse MQA.
  std::vector<float> h_k(CELLS * D), h_v(CELLS * D), h_idx_k(CELLS * IDIM),
      h_idx_q(CELLS * IH * IDIM), h_idx_w(CELLS * IH), h_attn_q(CELLS * H * D);
  for (auto& v : h_k) v = dist(rng);
  for (auto& v : h_v) v = dist(rng);
  for (auto& v : h_idx_k) v = dist(rng);
  for (auto& v : h_idx_q) v = dist(rng);
  for (auto& v : h_idx_w) v = 0.25F;
  for (auto& v : h_attn_q) v = dist(rng) * 0.25F;

  DeviceBuf<float> d_k(h_k), d_v(h_v), d_ik(h_idx_k), d_iq(h_idx_q), d_iw(h_idx_w), d_aq(h_attn_q),
      d_iq_s(CELLS * IH), d_scores(CELLS * CELLS), d_mqa_out(CELLS * H * D);
  DeviceBuf<std::uint8_t> d_kv_cache(CELLS * KV_BYTES), d_idx_cache(CELLS * IDX_BYTES),
      d_iq_c(CELLS * IH * IDIM);
  DeviceBuf<std::int32_t> d_topk(CELLS * TOPK);

  ASSERT_EQ(LaunchDsaKvStoreFp8Ds(d_k.ptr, d_v.ptr, d_kv_cache.ptr, D, 0, CELLS, nullptr),
            cudaSuccess);
  ASSERT_EQ(LaunchDsaIndexerStoreFp8(d_ik.ptr, d_idx_cache.ptr, IDIM, 0, CELLS, nullptr),
            cudaSuccess);
  ASSERT_EQ(LaunchUe8m0QuantE4m3(d_iq.ptr, d_iq_c.ptr, d_iq_s.ptr, IDIM, CELLS * IH, nullptr),
            cudaSuccess);
  ASSERT_EQ(LaunchDsaIndexerScore(d_iq_c.ptr, d_iq_s.ptr, d_idx_cache.ptr, d_iw.ptr, d_scores.ptr,
                                  IDIM, IH, CELLS, 0, CELLS, nullptr),
            cudaSuccess);
  ASSERT_EQ(LaunchDsaTopKSelect(d_scores.ptr, d_topk.ptr, CELLS, TOPK, CELLS, nullptr),
            cudaSuccess);
  ASSERT_EQ(LaunchDsaSparseMqaFp8Ds(d_aq.ptr, d_kv_cache.ptr, d_topk.ptr, d_mqa_out.ptr, H, D,
                                    CELLS, TOPK, 0, CELLS, nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const auto got_topk = d_topk.ToHost();
  const auto got_scores = d_scores.ToHost();
  const auto got_mqa = d_mqa_out.ToHost();
  const auto got_kv_bytes = d_kv_cache.ToHost();
  const auto got_idx_bytes = d_idx_cache.ToHost();
  const auto got_iq_c = d_iq_c.ToHost();
  const auto got_iq_s = d_iq_s.ToHost();

  // Verify packed UE8M0 power-of-two scale words in both KV (528 B/tok) and indexer (132 B/tok).
  for (std::uint32_t c = 0; c < CELLS; ++c) {
    const float* kv_scales =
        reinterpret_cast<const float*>(got_kv_bytes.data() + (c * KV_BYTES) + 2 * D);
    for (int s = 0; s < 4; ++s) {
      const std::uint32_t bits = std::bit_cast<std::uint32_t>(kv_scales[s]);
      EXPECT_EQ(bits & 0x807FFFFFU, 0U);
      EXPECT_GT(kv_scales[s], 0.0F);
    }
    const float idx_s =
        *reinterpret_cast<const float*>(got_idx_bytes.data() + (c * IDX_BYTES) + IDIM);
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(idx_s);
    EXPECT_EQ(bits & 0x807FFFFFU, 0U);
    EXPECT_GT(idx_s, 0.0F);
  }

  // Decode helper using __half-free pure IEEE E4M3FN math.
  auto dec_e4m3 = [](std::uint8_t code) -> float {
    const bool neg = (code & 0x80U) != 0U;
    const int exp = (code >> 3U) & 0x0FU;
    const int man = code & 0x07U;
    if (exp == 15 && man == 7) return NAN;
    const float v = (exp == 0) ? std::ldexp(static_cast<float>(man), -9)
                               : std::ldexp(static_cast<float>(8 + man), exp - 10);
    return neg ? -v : v;
  };

  // Verify indexer causal scores against CPU reference.
  const float inv_sqrt_idx = 1.0F / std::sqrt(static_cast<float>(IDIM * IH));
  for (std::uint32_t t = 0; t < CELLS; ++t) {
    for (std::uint32_t c = 0; c < CELLS; ++c) {
      const float got = got_scores[(t * CELLS) + c];
      if (c > t) {
        EXPECT_TRUE(std::isinf(got) && got < 0.0F);
        continue;
      }
      const std::uint8_t* kp = got_idx_bytes.data() + (c * IDX_BYTES);
      const float sk = *reinterpret_cast<const float*>(kp + IDIM);
      float want = 0.0F;
      for (std::uint32_t h = 0; h < IH; ++h) {
        const std::uint8_t* qp = got_iq_c.data() + (((t * IH) + h) * IDIM);
        float dot = 0.0F;
        for (std::uint32_t i = 0; i < IDIM; ++i) dot += dec_e4m3(qp[i]) * dec_e4m3(kp[i]);
        want += (h_idx_w[(t * IH) + h] * got_iq_s[(t * IH) + h] * inv_sqrt_idx) *
                std::max(0.0F, dot * sk);
      }
      EXPECT_NEAR(got, want, 1e-3F);
    }
    // Ascending cell order + strict causal bound check.
    for (std::uint32_t j = 0; j < TOPK; ++j) {
      const std::int32_t cur = got_topk[(t * TOPK) + j];
      if (cur >= 0) {
        EXPECT_LE(cur, static_cast<std::int32_t>(t));
        if (j > 0) EXPECT_GT(cur, got_topk[(t * TOPK) + j - 1]);
      }
    }
    // Verify sparse MQA output matches CPU reference over selected cells!
    std::vector<std::int32_t> valid_sel;
    for (std::uint32_t j = 0; j < TOPK; ++j) {
      const std::int32_t c = got_topk[(t * TOPK) + j];
      if (c >= 0) valid_sel.push_back(c);
    }
    ASSERT_FALSE(valid_sel.empty());
    for (std::uint32_t h = 0; h < H; ++h) {
      std::vector<double> logits(valid_sel.size());
      double max_l = -1e300;
      for (std::size_t j = 0; j < valid_sel.size(); ++j) {
        const auto c = static_cast<std::uint32_t>(valid_sel[j]);
        const std::uint8_t* kp = got_kv_bytes.data() + (c * KV_BYTES);
        const float* ks = reinterpret_cast<const float*>(kp + 2 * D);
        double dot = 0.0;
        for (std::uint32_t i = 0; i < D; ++i) {
          dot += h_attn_q[(((t * H) + h) * D) + i] * (dec_e4m3(kp[i]) * ks[i / 128]);
        }
        logits[j] = dot / std::sqrt(static_cast<double>(D));
        max_l = std::max(max_l, logits[j]);
      }
      double denom = 0.0;
      for (double& l : logits) {
        l = std::exp(l - max_l);
        denom += l;
      }
      for (std::uint32_t i = 0; i < D; ++i) {
        double acc = 0.0;
        for (std::size_t j = 0; j < valid_sel.size(); ++j) {
          const auto c = static_cast<std::uint32_t>(valid_sel[j]);
          const std::uint8_t* vp = got_kv_bytes.data() + (c * KV_BYTES) + D;
          const float* vs =
              reinterpret_cast<const float*>(got_kv_bytes.data() + (c * KV_BYTES) + 2 * D) + 2;
          acc += (logits[j] / denom) * (dec_e4m3(vp[i]) * vs[i / 128]);
        }
        EXPECT_NEAR(got_mqa[(((t * H) + h) * D) + i], acc, 1e-4F);
      }
    }
  }

  // Verify dense causal mode runs cleanly too.
  ASSERT_EQ(LaunchDsaSparseMqaFp8Ds(d_aq.ptr, d_kv_cache.ptr, nullptr, d_mqa_out.ptr, H, D, CELLS,
                                    TOPK, 0, CELLS, nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (float v : d_mqa_out.ToHost()) EXPECT_TRUE(std::isfinite(v));

  // Verify num_cells == 0 is rejected and out-of-bounds cell indices (>= num_cells)
  // are safely skipped without reading past the KV buffer.
  EXPECT_EQ(LaunchDsaSparseMqaFp8Ds(d_aq.ptr, d_kv_cache.ptr, d_topk.ptr, d_mqa_out.ptr, H, D,
                                    /*num_cells=*/0, TOPK, 0, 1, nullptr),
            cudaErrorInvalidValue);
  std::vector<std::int32_t> oob_sel{0, static_cast<std::int32_t>(CELLS + 5), -1,
                                    static_cast<std::int32_t>(CELLS)};
  DeviceBuf<std::int32_t> d_oob(oob_sel);
  ASSERT_EQ(LaunchDsaSparseMqaFp8Ds(d_aq.ptr, d_kv_cache.ptr, d_oob.ptr, d_mqa_out.ptr, H, D, CELLS,
                                    TOPK, CELLS - 1, 1, nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (std::uint32_t i = 0; i < H * D; ++i) {
    EXPECT_TRUE(std::isfinite(d_mqa_out.ToHost()[i]));
  }
}

TEST(NemoChonkD2Gpu, DsaStoreBoundsAndTopKCrossing2048) {
  constexpr std::uint32_t D = 128;
  constexpr std::uint32_t KV_BYTES = (2U * D) + 8U;
  constexpr std::uint32_t IDX_BYTES = D + 4U;
  constexpr std::uint32_t CELLS = 8;
  constexpr std::uint32_t GUARD = 1;

  // Allocate guard cell before and after the cache; write to cell=-1 and cell=CELLS
  // and verify neither guard byte is modified.
  std::vector<std::uint8_t> h_kv((CELLS + 2 * GUARD) * KV_BYTES, 0xA5U);
  std::vector<std::uint8_t> h_idx((CELLS + 2 * GUARD) * IDX_BYTES, 0x5AU);
  DeviceBuf<std::uint8_t> d_kv(h_kv), d_idx(h_idx);
  std::vector<float> h_vec(2 * D, 1.5F);
  std::vector<std::int64_t> h_cells{-1, static_cast<std::int64_t>(CELLS)};
  DeviceBuf<float> d_vec(h_vec);
  DeviceBuf<std::int64_t> d_cells(h_cells);

  ASSERT_EQ(LaunchDsaKvStoreFp8Ds(d_vec.ptr, d_vec.ptr, d_kv.ptr + (GUARD * KV_BYTES), D, 0, 2,
                                  nullptr, d_cells.ptr, CELLS),
            cudaSuccess);
  ASSERT_EQ(LaunchDsaIndexerStoreFp8(d_vec.ptr, d_idx.ptr + (GUARD * IDX_BYTES), D, 0, 2, nullptr,
                                     d_cells.ptr, CELLS),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(d_kv.ToHost(), h_kv);
  EXPECT_EQ(d_idx.ToHost(), h_idx);

  // Top-K crossing position 2048 (top_k = 2048, num_cells = 2052):
  // Row 0 sees 2047 cells -> 2047 valid sorted IDs + trailing -1 sentinel.
  // Row 1 sees 2052 cells -> 2048 valid strictly ascending IDs (no -1).
  constexpr std::uint32_t N = 2052;
  constexpr std::uint32_t K = 2048;
  std::vector<float> h_scores(2 * N, -INFINITY);
  for (std::uint32_t c = 0; c < 2047; ++c) h_scores[c] = static_cast<float>(c) * 0.1F;
  for (std::uint32_t c = 0; c < N; ++c) h_scores[N + c] = static_cast<float>((c * 17U) % N);
  DeviceBuf<float> d_scores(h_scores);
  DeviceBuf<std::int32_t> d_out(2 * K);
  ASSERT_EQ(LaunchDsaTopKSelect(d_scores.ptr, d_out.ptr, N, K, 2, nullptr), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto got = d_out.ToHost();
  for (std::uint32_t i = 0; i < 2047; ++i) EXPECT_EQ(got[i], static_cast<std::int32_t>(i));
  EXPECT_EQ(got[2047], -1);
  for (std::uint32_t i = 0; i < K; ++i) {
    EXPECT_GE(got[K + i], 0);
    EXPECT_LT(got[K + i], static_cast<std::int32_t>(N));
    if (i > 0) EXPECT_GT(got[K + i], got[K + i - 1]);
  }
}

}  // namespace
