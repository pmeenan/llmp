// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// llmp.gated_delta_net.chunked (llmp_ops.h): GGML's gated_delta_net node (one
// sequence, 128-wide heads, a scalar log decay g and beta per token and
// value head) in chunks of 64 tokens, in the WY/UT form of the chunked
// delta rule (Yang, Kautz and Hatamizadeh, "Gated Delta Networks", 2024):
// within a chunk with cumulative log decays gc and gamma = e^gc,
//   A     = strictly lower beta_i e^(gc_i - gc_j) k_i . k_j,   T = (I + A)^-1,
//   R^T   = V^T - gamma o (S^T K^T)          (the state's prediction),
//   D^T   = R^T (T diag(beta))^T             (the chunk's deltas),
//   O^T   = scale gamma o (S^T Q^T) + D^T P^T,  P = lower scale e^(gc_i - gc_j) q_i . k_j,
//   S^T  <- e^gc_last S^T + (D^T o e^(gc_last - gc)) K,
// which is the token recurrence exactly (each token's delta
// beta_t (v_t - e^g_t S_{t-1}^T k_t), S_t = e^g_t S_{t-1} + k_t delta_t^T).
// Written independently of FLA's and FlashInfer's kernels; unlike FLA it
// never forms W = T diag(beta gamma) K or U = T diag(beta) V, folding both
// into R and one product with T.
//
// One CTA a value head, eight warps; the state S^T [128 v, 128 k] stays in
// the warps' F32 accumulators (16 value rows a warp) across the chunks. The
// products run on mma.sync m16n8k16 with F32 accumulation over BF16 pairs:
// every operand x enters as hi = bf16(x) and lo = bf16(x - hi), and a product
// is ah bh + ah bl + al bh (three MMAs; al bl, about 2^-18 of it, is
// dropped), so q, k, the state, R, the deltas, P and T keep about 16 bits. v
// enters R in F32 (read per element; llmp.gdn.chunk stages it in dst). The decays, A and the
// inverse T (blocked forward substitution) are F32. Against the FP64
// recurrence on Qwen3.8-27B's dumped activations: NMSE 4e-11 on the
// attention and 2e-10 on the state, against 4e-6 and 5e-6 with BF16
// operands (where no single operand dominated; GDNP's README) and 2e-13 and
// 3e-12 for the F32 lanes kernel; the pairs cost about 10% of the operator.
// tests/unit/qwen38_fused_test.cc bounds it; docs/experiments/m35-gdnp gates it against the BF16
// truth. Shared memory: k's pair for the whole chunk; q's pair until the state's products, then T
// and P's pair in its place (P waits in registers); A, then Tu's pair in its place. The decays
// enter as differences of cumulative sums, so a decay of exactly zero (g = -inf, outside GDN's
// softplus gate) would give NaN where the token recurrence gives 0.
//
// llmp.gdn.chunk (GDNP2) is the same kernel with llmp.gdn.conv folded into its loads: it reads
// the qkv rows before the convolution (F32 or BF16) and computes, as GdnConvKernel does, each
// channel's 4-tap multiply-add chain over the history then the rows, SiLU and the q and k heads'
// L2 norms (rms_norm's float4 order: a warp a token, a lane four channels), so neither the
// convolution's F32 output nor the key-grouped heads' repeated copies are written; key head
// h / (heads / k_heads) is read in place. v's convolution is staged in the chunk's rows of the
// head's own attention output (dst) and read back in step 3 by the thread that overwrites that
// element in step 4. Bit for bit the unfused pair (unit test, tiled; key-grouped against FP64).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <expected>
#include <string>
#include <type_traits>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/rms_norm_order.cuh"

namespace llmp::kernels::ggml {
namespace {

constexpr int kC = 64;
constexpr int kD = 128;
constexpr int kKP = kD + 8;
constexpr int kTP = kC + 8;
constexpr int kAP = kC + 4;

// A BF16 pair of one operand: x = hi + lo to about 16 bits.
struct Pair {
  __nv_bfloat16 hi[kC][kKP];
  __nv_bfloat16 lo[kC][kKP];
};
struct TilePair {
  __nv_bfloat16 hi[kC][kTP];
  __nv_bfloat16 lo[kC][kTP];
};
struct Smem {
  Pair k;
  union {
    Pair q;  // through the state's products
    struct {
      float t[kC][kAP];  // T = (I + A)^-1
      TilePair p;
    } tp;
    float o_smem[kC][kD + 4];  // coalesced output / gated-norm staging (after P is dead)
  } w;
  union {
    float a[kC][kAP];
    TilePair tu;  // T diag(beta)
  } u;
  float gc[kC];
  float beta[kC];
  float gam[kC];    // expf(gc[t])
  float dlast[kC];  // expf(gc[kC - 1] - gc[t])
};

__device__ __forceinline__ std::uint32_t Smem32(const void* p) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void Ldsm4(std::uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(Smem32(p)));
}
__device__ __forceinline__ void Ldsm4T(std::uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(Smem32(p)));
}
__device__ __forceinline__ void Mma(float (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                    std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
      "{%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// c += (ah + al)(bh + bl) without al bl (below F32's rounding of the sum).
__device__ __forceinline__ void Mma3(float (&c)[4], const std::uint32_t (&ah)[4],
                                     const std::uint32_t (&al)[4], std::uint32_t bh0,
                                     std::uint32_t bh1, std::uint32_t bl0, std::uint32_t bl1) {
  Mma(c, al, bh0, bh1);
  Mma(c, ah, bl0, bl1);
  Mma(c, ah, bh0, bh1);
}
// The hi and lo BF16 pairs of two values.
__device__ __forceinline__ void Split(float x0, float x1, std::uint32_t& hi, std::uint32_t& lo) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(x0, x1);
  const float2 hf = __bfloat1622float2(h);
  const __nv_bfloat162 l = __floats2bfloat162_rn(x0 - hf.x, x1 - hf.y);
  hi = *reinterpret_cast<const std::uint32_t*>(&h);
  lo = *reinterpret_cast<const std::uint32_t*>(&l);
}

// GGML's warp_reduce_sum over 32 lanes (llmp_fused.cu's WarpSum).
__device__ __forceinline__ float WarpSum(float x) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, offset, 32);
  }
  return x;
}

// The kernel's operands. Plain (kMode 0): q, k: element (d, hq, t) at
// t * sq2 + hq * sq1 + d; v: (d, h, t) at t * sv2 + h * sv1 + d. Fused with
// the convolution (llmp.gdn.chunk; kMode 1 F32 rows, 2 BF16 rows): the qkv
// rows x [channels, t] before the convolution, its history [3 * channels]
// (channel c's taps at 3c) and weight [4, channels]; q of key head hq at
// channel hq * 128, k at qk_channels / 2 + hq * 128, v of value head h at
// qk_channels + h * 128, each the causal convolution and SiLU, q and k
// L2-normed, as llmp.gdn.conv computes them. g, beta at t * sb2 + h * sb1;
// state [h][v][k].
struct ChunkArgs {
  const float* q;
  const float* k;
  const float* v;
  const void* x;
  const float* history;
  const float* weight;
  const float* g;
  const float* beta;
  const float* state_in;
  float* dst;
  float* state_out;
  int heads;
  int qk_heads;
  int grouped;
  int tokens;
  std::int64_t sq1, sq2, sv1, sv2, sb1, sb2;
  int channels;
  int qk_channels;
  float eps;
  float l2_scale;
  float bias;  // llmp.gdn.conv's zero bias, an argument so it is not folded away
  float scale;
  // The gated output norm (kGate): each head's RMS norm times norm_w and
  // sigmoid(z) or SiLU(z) (silu), z [d, heads, t] dense, in the attention's place.
  const void* z;
  const float* norm_w;
  float norm_eps;
  int silu;
};

__device__ __forceinline__ float4 Load4(const float* p) {
  return __ldg(reinterpret_cast<const float4*>(p));
}
__device__ __forceinline__ float4 Load4(const __nv_bfloat16* p) {
  const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
// llmp.gdn.conv's channel: the 4-tap multiply-add chain over the window, its
// bias, then SiLU (ggml_cuda_op_silu_single).
__device__ __forceinline__ float ConvSilu(float i0, float i1, float i2, float i3, const float4 w,
                                          float bias) {
  float sum = fmaf(i0, w.x, 0.0f);
  sum = fmaf(i1, w.y, sum);
  sum = fmaf(i2, w.z, sum);
  sum = fmaf(i3, w.w, sum);
  sum = sum + bias;
  return sum / (1.0f + expf(-sum));
}

// Rows [t0 + first - 3, t0 + first + 7] of four channels from c0, the
// history's taps before row 0 and zero past the tokens: a warp's eight
// tokens' convolution windows. Issued together up front to hide DRAM latency.
template <typename X>
__device__ __forceinline__ void LoadWindow(float4 (&win)[11], const X* __restrict__ x,
                                           const float* __restrict__ history, int channels, int c0,
                                           int row0, int tokens) {
#pragma unroll
  for (int r = 0; r < 11; ++r) {
    const int row = row0 + r;
    if (row >= 0 && row < tokens) {
      win[r] = Load4(x + (static_cast<std::int64_t>(row) * channels) + c0);
    } else if (row < 0) {
      const int tau = row + 3;
      win[r] =
          make_float4(__ldg(history + (c0 * 3) + tau), __ldg(history + ((c0 + 1) * 3) + tau),
                      __ldg(history + ((c0 + 2) * 3) + tau), __ldg(history + ((c0 + 3) * 3) + tau));
    } else {
      win[r] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }
}

__device__ __forceinline__ float GateAct(float z, int silu) {
  return silu ? z / (1.0f + expf(-z)) : 1.0f / (1.0f + expf(-z));
}

// Lower 16x16 tile row/col indices for items 0..9, bit-packed to avoid local stack spills.
__device__ __forceinline__ int TileMt(int idx) {
  constexpr std::uint32_t kPacked = (0u << 0) | (1u << 2) | (1u << 4) | (2u << 6) | (2u << 8) |
                                    (2u << 10) | (3u << 12) | (3u << 14) | (3u << 16) | (3u << 18);
  return static_cast<int>((kPacked >> (2 * idx)) & 3u);
}
__device__ __forceinline__ int TileNp(int idx) {
  constexpr std::uint32_t kPacked = (0u << 0) | (0u << 2) | (1u << 4) | (0u << 6) | (1u << 8) |
                                    (2u << 10) | (0u << 12) | (1u << 14) | (2u << 16) | (3u << 18);
  return static_cast<int>((kPacked >> (2 * idx)) & 3u);
}

// kGate: 0 the attention; 1 (F32 z) or 2 (BF16 z) the gated output norm of
// it (llmp.gdn.norm_gate's arithmetic, its sum of squares in the
// accumulators' order) in its place.
template <int kNW, int kMode, int kGate = 0, bool kOutBf16 = false>
__global__ void __launch_bounds__(kNW * 32, 1) GdnChunkedKernel(const ChunkArgs a) {
  using X = std::conditional_t<kMode == 2, __nv_bfloat16, float>;
  const float* __restrict__ q = a.q;
  const float* __restrict__ k = a.k;
  const float* __restrict__ v = a.v;
  const X* __restrict__ x = static_cast<const X*>(a.x);
  const float* __restrict__ g = a.g;
  const float* __restrict__ beta = a.beta;
  const int heads = a.heads;
  const int tokens = a.tokens;
  const std::int64_t sq1 = a.sq1, sq2 = a.sq2, sv1 = a.sv1, sv2 = a.sv2, sb1 = a.sb1, sb2 = a.sb2;
  const float scale = a.scale;
  float* __restrict__ dst = a.dst;
  static_assert(kNW == 8, "the A and P tiles' map below is eight warps'");
  constexpr int kBV = 16 * kNW;
  constexpr int kThreads = 32 * kNW;
  extern __shared__ __align__(16) unsigned char raw[];
  Smem& s = *reinterpret_cast<Smem*>(raw);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int gi = lane / 4;
  const int ti = lane % 4;
  const int h = static_cast<int>(blockIdx.x);
  const int vb0 = static_cast<int>(blockIdx.y) * kBV;  // the block's first value column
  const int hq = a.grouped ? h / (heads / a.qk_heads) : h % a.qk_heads;
  const int vw = 16 * warp;  // the warp's first column within the block

  // H^T rows (value columns vb0 + vw + gi (+8)), columns k = 8 nt + 2 ti (+1).
  float hs[16][4];
  {
    const float* s0 = a.state_in + (static_cast<std::int64_t>(h) * kD * kD);
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int kk = (8 * nt) + (2 * ti);
      const float2 lo = *reinterpret_cast<const float2*>(
          s0 + (static_cast<std::int64_t>(vb0 + vw + gi) * kD) + kk);
      const float2 hi = *reinterpret_cast<const float2*>(
          s0 + (static_cast<std::int64_t>(vb0 + vw + gi + 8) * kD) + kk);
      hs[nt][0] = lo.x;
      hs[nt][1] = lo.y;
      hs[nt][2] = hi.x;
      hs[nt][3] = hi.y;
    }
  }
  const std::int64_t so = static_cast<std::int64_t>(heads) * kD;
  const int chunks = static_cast<int>((static_cast<std::int64_t>(tokens) + kC - 1) / kC);
  for (int c = 0; c < chunks; ++c) {
    const int t0 = c * kC;
    const int n = min(kC, tokens - t0);
    // 1. Load k and q as BF16 pairs (zero rows past n).
    if constexpr (kMode == 0) {
      // Every load issued before any store.
      constexpr int kKI = kC * (kD / 4) / kThreads;
      float4 kf[kKI], qf[kKI];
#pragma unroll
      for (int u = 0; u < kKI; ++u) {
        const int i = tid + (u * kThreads);
        const int tok = i / (kD / 4);
        const int c4 = i % (kD / 4);
        kf[u] = make_float4(0.f, 0.f, 0.f, 0.f);
        qf[u] = kf[u];
        if (tok < n) {
          const std::int64_t at =
              (static_cast<std::int64_t>(t0 + tok) * sq2) + (hq * sq1) + (4 * c4);
          kf[u] = __ldg(reinterpret_cast<const float4*>(k + at));
          qf[u] = __ldg(reinterpret_cast<const float4*>(q + at));
        }
      }
#pragma unroll
      for (int u = 0; u < kKI; ++u) {
        const int i = tid + (u * kThreads);
        const int tok = i / (kD / 4);
        const int c4 = i % (kD / 4);
        std::uint32_t h0 = 0, l0 = 0, h1 = 0, l1 = 0;
        Split(kf[u].x, kf[u].y, h0, l0);
        Split(kf[u].z, kf[u].w, h1, l1);
        *reinterpret_cast<uint2*>(&s.k.hi[tok][4 * c4]) = make_uint2(h0, h1);
        *reinterpret_cast<uint2*>(&s.k.lo[tok][4 * c4]) = make_uint2(l0, l1);
        Split(qf[u].x, qf[u].y, h0, l0);
        Split(qf[u].z, qf[u].w, h1, l1);
        *reinterpret_cast<uint2*>(&s.w.q.hi[tok][4 * c4]) = make_uint2(h0, h1);
        *reinterpret_cast<uint2*>(&s.w.q.lo[tok][4 * c4]) = make_uint2(l0, l1);
      }
    } else {
      // The convolution in the load: a warp eight consecutive tokens, a lane
      // four channels of the head, the window in registers; then each
      // token's L2 norm over the warp in rms_norm's float4 order (lane l
      // sums channels 4l to 4l + 3, then one warp sum), as llmp.gdn.conv.
      // v's convolution likewise, staged in this chunk's rows of the
      // head's attention output (each element read back and then
      // overwritten by the one thread that owns it in step 4).
      static_assert(kNW * 8 == kC, "a warp eight tokens of the chunk");
      static_assert(kBV == kD, "v staged whole in the head's output rows");
      const int first = 8 * warp;
#pragma unroll
      for (int which = 0; which < 3; ++which) {  // k, q, then v
        const int c0 = (which == 0   ? (a.qk_channels / 2) + (hq * kD)
                        : which == 1 ? hq * kD
                                     : a.qk_channels + (h * kD)) +
                       (4 * lane);
        float4 win[11];
        LoadWindow(win, x, a.history, a.channels, c0, t0 + first - 3, tokens);
        const float4 w0 = __ldg(reinterpret_cast<const float4*>(a.weight) + c0);
        const float4 w1 = __ldg(reinterpret_cast<const float4*>(a.weight) + c0 + 1);
        const float4 w2 = __ldg(reinterpret_cast<const float4*>(a.weight) + c0 + 2);
        const float4 w3 = __ldg(reinterpret_cast<const float4*>(a.weight) + c0 + 3);
        Pair& dstp = which == 0 ? s.k : s.w.q;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float4 y;
          y.x = ConvSilu(win[j].x, win[j + 1].x, win[j + 2].x, win[j + 3].x, w0, a.bias);
          y.y = ConvSilu(win[j].y, win[j + 1].y, win[j + 2].y, win[j + 3].y, w1, a.bias);
          y.z = ConvSilu(win[j].z, win[j + 1].z, win[j + 2].z, win[j + 3].z, w2, a.bias);
          y.w = ConvSilu(win[j].w, win[j + 1].w, win[j + 2].w, win[j + 3].w, w3, a.bias);
          if (which == 2) {
            if (first + j < n) {
              // Stage v in the head's own state_out (128x128 F32, dead until after all chunks):
              // 64x128 floats (32 KiB/head), contiguous and L2-resident (avoids DRAM traffic on dst).
              *reinterpret_cast<float4*>(a.state_out + (static_cast<std::int64_t>(h) * kD * kD) +
                                         (static_cast<std::int64_t>(first + j) * kD) +
                                         (4 * lane)) = y;
            }
            continue;
          }
          const float tmp = WarpSum(RmsNormAdd4(0.0f, y));
          const float sc = RmsNormScale(tmp, kD, a.eps, RmsNormOrderOf(kD, true));
          const int tok = first + j;
          if (tok < n) {
            y.x = (a.l2_scale * (sc * y.x)) + a.bias;
            y.y = (a.l2_scale * (sc * y.y)) + a.bias;
            y.z = (a.l2_scale * (sc * y.z)) + a.bias;
            y.w = (a.l2_scale * (sc * y.w)) + a.bias;
          } else {
            y = make_float4(0.f, 0.f, 0.f, 0.f);
          }
          std::uint32_t h0 = 0, l0 = 0, h1 = 0, l1 = 0;
          Split(y.x, y.y, h0, l0);
          Split(y.z, y.w, h1, l1);
          *reinterpret_cast<uint2*>(&dstp.hi[tok][4 * lane]) = make_uint2(h0, h1);
          *reinterpret_cast<uint2*>(&dstp.lo[tok][4 * lane]) = make_uint2(l0, l1);
        }
      }
    }
    if constexpr (kGate == 2) {
      // BF16 gates: the next chunk's rows (this one's too, the first time)
      // into L2, 64 rows of the head's 128 values (128 B lines). Screened
      // (GDNP3 part 4): 1.16x -> 1.32x at 4,096 rows for BF16 z, but F32 z
      // lost (1.25x -> 1.17x), so F32 gates are read without it.
      using Z = std::conditional_t<kGate == 2, __nv_bfloat16, float>;
      constexpr int kLines = kD * static_cast<int>(sizeof(Z)) / 128;
      for (int pass = c == 0 ? 0 : 1; pass < 2; ++pass) {
        const int tz = t0 + (pass * kC);
        const int nz = min(kC, tokens - tz);
        for (int i = tid; i < nz * kLines; i += kThreads) {
          const Z* line = static_cast<const Z*>(a.z) +
                          (static_cast<std::int64_t>(tz + (i / kLines)) * so) + (h * kD) +
                          ((i % kLines) * (128 / static_cast<int>(sizeof(Z))));
          asm volatile("prefetch.global.L2 [%0];" ::"l"(line));
        }
      }
    }
    if (c + 1 < chunks) {
      // The next chunk's rows into L2: 64 rows of k and q (512 B each), v (BV * 4 B).
      const int t1 = t0 + kC;
      const int n1 = min(kC, tokens - t1);
      for (int i = tid; i < n1 * 12; i += kThreads) {
        const int tok = i / 12;
        const int part = i % 12;
        if constexpr (kMode == 0) {
          const float* base =
              part < 4 ? k + (static_cast<std::int64_t>(t1 + tok) * sq2) + (hq * sq1) + (part * 32)
              : part < 8
                  ? q + (static_cast<std::int64_t>(t1 + tok) * sq2) + (hq * sq1) + ((part - 4) * 32)
                  : v + (static_cast<std::int64_t>(t1 + tok) * sv2) + (h * sv1) + vb0 +
                        ((part - 8) * 32);
          if (part < 8 || (part - 8) * 32 < kBV)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(base));
        } else {
          const int channel = part < 4   ? (a.qk_channels / 2) + (hq * kD) + (part * 32)
                              : part < 8 ? (hq * kD) + ((part - 4) * 32)
                                         : a.qk_channels + (h * kD) + vb0 + ((part - 8) * 32);
          const X* base = x + (static_cast<std::int64_t>(t1 + tok) * a.channels) + channel;
          if (part < 8 || (part - 8) * 32 < kBV)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(base));
        }
      }
    }
    if (warp == 0) {
      float g0 = 0.f, g1 = 0.f, b0 = 0.f, b1 = 0.f;
      const int i0 = 2 * lane;
      if (i0 < n) {
        const std::int64_t gb = (static_cast<std::int64_t>(t0 + i0) * sb2) + (h * sb1);
        g0 = g[gb];
        b0 = beta[gb];
      }
      if (i0 + 1 < n) {
        const std::int64_t gb = (static_cast<std::int64_t>(t0 + i0 + 1) * sb2) + (h * sb1);
        g1 = g[gb];
        b1 = beta[gb];
      }
      float incl = g0 + g1;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const float y = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += y;
      }
      const float excl = incl - (g0 + g1);
      const float gc0 = excl + g0;
      const float gc1 = incl;
      const float glast = __shfl_sync(0xffffffffu, incl, 31);
      s.gc[i0] = gc0;
      s.gc[i0 + 1] = gc1;
      s.beta[i0] = b0;
      s.beta[i0 + 1] = b1;
      s.gam[i0] = expf(gc0);
      s.gam[i0 + 1] = expf(gc1);
      s.dlast[i0] = expf(glast - gc0);
      s.dlast[i0 + 1] = expf(glast - gc1);
    }
    __syncthreads();
    // 2a. A = strictly lower beta_i e^(gc_i - gc_j) k_i.k_j (F32, to shared memory)
    // and the warp's tiles of P = lower-or-diag q_i.k_j (held until q is dead):
    // items warp, warp + 8 and warp + 16; only the last two can be P's.
    float pacc[2][2][4] = {};
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
      const int item = warp + (kNW * slot);
      if (item < 20) {
        const bool is_p = item >= 10;
        const int mt = TileMt(item % 10);
        const int np = TileNp(item % 10);
        float acc[2][4] = {};
        const Pair& x = is_p ? s.w.q : s.k;
#pragma unroll
        for (int ks = 0; ks < kD / 16; ++ks) {
          const int ar = (16 * mt) + (lane % 8) + (((lane / 8) % 2) * 8);
          const int ac = (16 * ks) + ((lane / 16) * 8);
          const int br = (16 * np) + (lane % 8) + ((lane / 16) * 8);
          const int bc = (16 * ks) + (((lane / 8) % 2) * 8);
          std::uint32_t ah[4], al[4], bh[4], bl[4];
          Ldsm4(ah, &x.hi[ar][ac]);
          Ldsm4(al, &x.lo[ar][ac]);
          Ldsm4(bh, &s.k.hi[br][bc]);
          Ldsm4(bl, &s.k.lo[br][bc]);
          Mma3(acc[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
          Mma3(acc[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
        if (is_p) {
          if (slot > 0) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
              for (int e = 0; e < 4; ++e) pacc[slot - 1][nt][e] = acc[nt][e];
            }
          }
        } else {
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
              const int i = (16 * mt) + gi + (hi * 8);
              const int j = (16 * np) + (8 * nt) + (2 * ti);
              const float b = s.beta[i];
              s.u.a[i][j] = i > j ? acc[nt][2 * hi] * b * expf(s.gc[i] - s.gc[j]) : 0.f;
              s.u.a[i][j + 1] =
                  i > j + 1 ? acc[nt][(2 * hi) + 1] * b * expf(s.gc[i] - s.gc[j + 1]) : 0.f;
            }
          }
        }
      }
    }
    // 2b. The state's part, a warp's 16 value columns: Y = S^T K^T, O = S^T Q^T.
    float y[8][4] = {};
    float o[8][4] = {};
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
      std::uint32_t ah[4], al[4];
      Split(hs[2 * ks][0], hs[2 * ks][1], ah[0], al[0]);
      Split(hs[2 * ks][2], hs[2 * ks][3], ah[1], al[1]);
      Split(hs[(2 * ks) + 1][0], hs[(2 * ks) + 1][1], ah[2], al[2]);
      Split(hs[(2 * ks) + 1][2], hs[(2 * ks) + 1][3], ah[3], al[3]);
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        std::uint32_t bh[4], bl[4];
        const int row = (16 * np) + (lane % 8) + ((lane / 16) * 8);
        const int col = (16 * ks) + (((lane / 8) % 2) * 8);
        Ldsm4(bh, &s.k.hi[row][col]);
        Ldsm4(bl, &s.k.lo[row][col]);
        Mma3(y[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
        Mma3(y[(2 * np) + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        Ldsm4(bh, &s.w.q.hi[row][col]);
        Ldsm4(bl, &s.w.q.lo[row][col]);
        Mma3(o[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
        Mma3(o[(2 * np) + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
      }
    }
    __syncthreads();  // q is dead and A complete
    // 3. The warp's v (F32, for R), issued before T-inverse to hide load latency.
    float vr[8][4];
    if constexpr (kMode == 0) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int tok = (8 * nt) + (2 * ti) + (e % 2);
          const int col = vb0 + vw + gi + ((e / 2) * 8);
          vr[nt][e] = tok < n
                          ? __ldg(v + (static_cast<std::int64_t>(t0 + tok) * sv2) + (h * sv1) + col)
                          : 0.f;
        }
      }
    } else {
      const float* vs = a.state_out + (static_cast<std::int64_t>(h) * kD * kD);
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int tok = (8 * nt) + (2 * ti) + (e % 2);
          const int col = vb0 + vw + gi + ((e / 2) * 8);
          vr[nt][e] = tok < n ? __ldcg(vs + (static_cast<std::int64_t>(tok) * kD) + col) : 0.f;
        }
      }
    }
    // P = scale e^(gc_i - gc_j) (q_i.k_j), lower or diagonal, as BF16 pairs.
#pragma unroll
    for (int slot = 1; slot < 3; ++slot) {
      const int item = warp + (kNW * slot);
      if (item >= 10 && item < 20) {
        const int mt = TileMt(item - 10);
        const int np = TileNp(item - 10);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
          for (int hi = 0; hi < 2; ++hi) {
            const int i = (16 * mt) + gi + (hi * 8);
            const int j = (16 * np) + (8 * nt) + (2 * ti);
            const float p0 =
                i >= j ? pacc[slot - 1][nt][2 * hi] * scale * expf(s.gc[i] - s.gc[j]) : 0.f;
            const float p1 =
                i >= j + 1 ? pacc[slot - 1][nt][(2 * hi) + 1] * scale * expf(s.gc[i] - s.gc[j + 1])
                           : 0.f;
            std::uint32_t ph = 0, pl = 0;
            Split(p0, p1, ph, pl);
            *reinterpret_cast<std::uint32_t*>(&s.w.tp.p.hi[i][j]) = ph;
            *reinterpret_cast<std::uint32_t*>(&s.w.tp.p.lo[i][j]) = pl;
          }
        }
      }
    }
    // 3a. T's diagonal 16 x 16 blocks: (I + A_bb)^-1 by forward substitution,
    // a lane a column.
    if (warp < 4 && lane < 16) {
      const int b0 = 16 * warp;
      const int cc = lane;
      float x[16];
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < r; ++j) acc = fmaf(s.u.a[b0 + r][b0 + j], x[j], acc);
        x[r] = r == cc ? 1.f : (r < cc ? 0.f : -acc);
      }
#pragma unroll
      for (int r = 0; r < 16; ++r) s.w.tp.t[b0 + r][b0 + cc] = x[r];
    }
    __syncthreads();
    // 3b. Off-diagonal blocks: T_ij = -T_ii sum_k=j..i-1 A_ik T_kj, by
    // distance; M_ij staged in the (unused) upper block (j, i).
#pragma unroll 1
    for (int d = 1; d < 4; ++d) {
      // A thread a row of four columns of one block.
      for (int e = tid; e < (4 - d) * 64; e += kThreads) {
        const int jb = e / 64;
        const int ib = jb + d;
        const int r = (e % 64) / 4;
        const int c0 = 4 * (e % 4);
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int kb = jb; kb < ib; ++kb) {
#pragma unroll
          for (int l = 0; l < 16; l += 4) {
            const float4 a4 =
                *reinterpret_cast<const float4*>(&s.u.a[(16 * ib) + r][(16 * kb) + l]);
            const float av[4] = {a4.x, a4.y, a4.z, a4.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              const float4 t4 =
                  *reinterpret_cast<const float4*>(&s.w.tp.t[(16 * kb) + l + u][(16 * jb) + c0]);
              acc.x = fmaf(av[u], t4.x, acc.x);
              acc.y = fmaf(av[u], t4.y, acc.y);
              acc.z = fmaf(av[u], t4.z, acc.z);
              acc.w = fmaf(av[u], t4.w, acc.w);
            }
          }
        }
        *reinterpret_cast<float4*>(&s.w.tp.t[(16 * jb) + r][(16 * ib) + c0]) = acc;
      }
      __syncthreads();
      for (int e = tid; e < (4 - d) * 64; e += kThreads) {
        const int jb = e / 64;
        const int ib = jb + d;
        const int r = (e % 64) / 4;
        const int c0 = 4 * (e % 4);
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int l = 0; l < 16; l += 4) {
          const float4 x4 =
              *reinterpret_cast<const float4*>(&s.w.tp.t[(16 * ib) + r][(16 * ib) + l]);
          const float xv[4] = {x4.x, x4.y, x4.z, x4.w};
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const float4 m4 =
                *reinterpret_cast<const float4*>(&s.w.tp.t[(16 * jb) + l + u][(16 * ib) + c0]);
            acc.x = fmaf(xv[u], m4.x, acc.x);
            acc.y = fmaf(xv[u], m4.y, acc.y);
            acc.z = fmaf(xv[u], m4.z, acc.z);
            acc.w = fmaf(xv[u], m4.w, acc.w);
          }
        }
        *reinterpret_cast<float4*>(&s.w.tp.t[(16 * ib) + r][(16 * jb) + c0]) =
            make_float4(-acc.x, -acc.y, -acc.z, -acc.w);
      }
      __syncthreads();
    }
    // 3c. Tu = T diag(beta), lower, as BF16 pairs (over A, now dead).
    for (int e = tid; e < kC * kC / 2; e += kThreads) {
      const int i = e / (kC / 2);
      const int j = 2 * (e % (kC / 2));
      std::uint32_t th = 0, tl = 0;
      Split(j <= i ? s.w.tp.t[i][j] * s.beta[j] : 0.f,
            j + 1 <= i ? s.w.tp.t[i][j + 1] * s.beta[j + 1] : 0.f, th, tl);
      *reinterpret_cast<std::uint32_t*>(&s.u.tu.hi[i][j]) = th;
      *reinterpret_cast<std::uint32_t*>(&s.u.tu.lo[i][j]) = tl;
    }
    __syncthreads();
    // 4. R = V^T - gamma o Y in place (overwriting y), and O *= gamma * scale.
    // Splitting on-the-fly inside ks loops avoids 32-reg arh/avh/auh arrays.
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const float g0 = s.gam[(8 * nt) + (2 * ti)];
      const float g1 = s.gam[(8 * nt) + (2 * ti) + 1];
      y[nt][0] = vr[nt][0] - (g0 * y[nt][0]);
      y[nt][1] = vr[nt][1] - (g1 * y[nt][1]);
      y[nt][2] = vr[nt][2] - (g0 * y[nt][2]);
      y[nt][3] = vr[nt][3] - (g1 * y[nt][3]);
      o[nt][0] *= g0 * scale;
      o[nt][1] *= g1 * scale;
      o[nt][2] *= g0 * scale;
      o[nt][3] *= g1 * scale;
    }
    // Vn^T = R Tu^T (on-the-fly Split of R from y).
    float vn[8][4] = {};
#pragma unroll
    for (int ks = 0; ks < kC / 16; ++ks) {
      std::uint32_t ah[4], al[4];
      Split(y[2 * ks][0], y[2 * ks][1], ah[0], al[0]);
      Split(y[2 * ks][2], y[2 * ks][3], ah[1], al[1]);
      Split(y[(2 * ks) + 1][0], y[(2 * ks) + 1][1], ah[2], al[2]);
      Split(y[(2 * ks) + 1][2], y[(2 * ks) + 1][3], ah[3], al[3]);
#pragma unroll
      for (int np = ks; np < 4; ++np) {
        const int row = (16 * np) + (lane % 8) + ((lane / 16) * 8);
        const int col = (16 * ks) + (((lane / 8) % 2) * 8);
        std::uint32_t bh[4], bl[4];
        Ldsm4(bh, &s.u.tu.hi[row][col]);
        Ldsm4(bl, &s.u.tu.lo[row][col]);
        Mma3(vn[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
        Mma3(vn[(2 * np) + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
      }
    }
    // O^T += Vn^T P^T (on-the-fly Split of vn).
#pragma unroll
    for (int ks = 0; ks < kC / 16; ++ks) {
      std::uint32_t ah[4], al[4];
      Split(vn[2 * ks][0], vn[2 * ks][1], ah[0], al[0]);
      Split(vn[2 * ks][2], vn[2 * ks][3], ah[1], al[1]);
      Split(vn[(2 * ks) + 1][0], vn[(2 * ks) + 1][1], ah[2], al[2]);
      Split(vn[(2 * ks) + 1][2], vn[(2 * ks) + 1][3], ah[3], al[3]);
#pragma unroll
      for (int np = ks; np < 4; ++np) {
        const int row = (16 * np) + (lane % 8) + ((lane / 16) * 8);
        const int col = (16 * ks) + (((lane / 8) % 2) * 8);
        std::uint32_t bh[4], bl[4];
        Ldsm4(bh, &s.w.tp.p.hi[row][col]);
        Ldsm4(bl, &s.w.tp.p.lo[row][col]);
        Mma3(o[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
        Mma3(o[(2 * np) + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
      }
    }
    if constexpr (kGate == 0) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int tok = (8 * nt) + (2 * ti) + (e % 2);
          const int col = vb0 + vw + gi + ((e / 2) * 8);
          if (tok < n) dst[(static_cast<std::int64_t>(t0 + tok) * so) + (h * kD) + col] = o[nt][e];
        }
      }
    } else {
      // Coalesced gated-norm epilogue through s.w.o_smem (reusing dead s.w.tp):
      // turns 24 KiB-strided scalar loads/stores of z and dst into 128 B float4/uint2 transactions
      // and computes RMS norm in rms_norm's coalesced float4 WarpSum order (no s.red needed).
      static_assert(kBV == kD && kNW == 8, "a CTA the head's whole row");
      __syncthreads();  // s.w.tp.p is dead across all warps
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int tok0 = (8 * nt) + (2 * ti);
        const int col0 = vw + gi;
        s.w.o_smem[tok0][col0] = o[nt][0];
        s.w.o_smem[tok0 + 1][col0] = o[nt][1];
        s.w.o_smem[tok0][col0 + 8] = o[nt][2];
        s.w.o_smem[tok0 + 1][col0 + 8] = o[nt][3];
      }
      __syncthreads();
      const int first = 8 * warp;
      using Z = std::conditional_t<kGate == 2, __nv_bfloat16, float>;
      const Z* __restrict__ zp = static_cast<const Z*>(a.z);
      const float4 nw = __ldg(reinterpret_cast<const float4*>(a.norm_w) + lane);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int tok = first + j;
        if (tok < n) {
          const float4 ov = *reinterpret_cast<const float4*>(&s.w.o_smem[tok][4 * lane]);
          const float sum = WarpSum(RmsNormAdd4(0.0f, ov));
          const float r = rsqrtf(fmaf(sum, 1.0f / kD, a.norm_eps));
          const std::int64_t at =
              (static_cast<std::int64_t>(t0 + tok) * so) + (h * kD) + (4 * lane);
          const float4 zv = Load4(zp + at);
          const float4 out4 = make_float4(r * ov.x * nw.x * GateAct(zv.x, a.silu),
                                          r * ov.y * nw.y * GateAct(zv.y, a.silu),
                                          r * ov.z * nw.z * GateAct(zv.z, a.silu),
                                          r * ov.w * nw.w * GateAct(zv.w, a.silu));
          if constexpr (kOutBf16) {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(out4.x, out4.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(out4.z, out4.w);
            auto* const dst_bf16 = reinterpret_cast<__nv_bfloat16*>(dst);
            *reinterpret_cast<uint2*>(dst_bf16 + at) =
                make_uint2(*reinterpret_cast<const std::uint32_t*>(&b0),
                           *reinterpret_cast<const std::uint32_t*>(&b1));
          } else {
            *reinterpret_cast<float4*>(dst + at) = out4;
          }
        }
      }
    }
    // H^T = e^glast H^T + (Vn^T o e^(gc_last - gc_tok)) K (on-the-fly Split using s.dlast).
    const float dl = s.gam[kC - 1];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) hs[nt][e] *= dl;
    }
#pragma unroll
    for (int ks = 0; ks < kC / 16; ++ks) {
      std::uint32_t ah[4], al[4];
      const int tok0 = (16 * ks) + (2 * ti);
      const float d0 = s.dlast[tok0];
      const float d1 = s.dlast[tok0 + 1];
      const float d2 = s.dlast[tok0 + 8];
      const float d3 = s.dlast[tok0 + 9];
      Split(vn[2 * ks][0] * d0, vn[2 * ks][1] * d1, ah[0], al[0]);
      Split(vn[2 * ks][2] * d0, vn[2 * ks][3] * d1, ah[1], al[1]);
      Split(vn[(2 * ks) + 1][0] * d2, vn[(2 * ks) + 1][1] * d3, ah[2], al[2]);
      Split(vn[(2 * ks) + 1][2] * d2, vn[(2 * ks) + 1][3] * d3, ah[3], al[3]);
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        const int row = (16 * ks) + (lane % 8) + (((lane / 8) % 2) * 8);
        const int col = (16 * np) + ((lane / 16) * 8);
        std::uint32_t bh[4], bl[4];
        Ldsm4T(bh, &s.k.hi[row][col]);
        Ldsm4T(bl, &s.k.lo[row][col]);
        Mma3(hs[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
        Mma3(hs[(2 * np) + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
      }
    }
    __syncthreads();
  }
  float* s1 = a.state_out + (static_cast<std::int64_t>(h) * kD * kD);
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int kk = (8 * nt) + (2 * ti);
    *reinterpret_cast<float2*>(s1 + (static_cast<std::int64_t>(vb0 + vw + gi) * kD) + kk) =
        make_float2(hs[nt][0], hs[nt][1]);
    *reinterpret_cast<float2*>(s1 + (static_cast<std::int64_t>(vb0 + vw + gi + 8) * kD) + kk) =
        make_float2(hs[nt][2], hs[nt][3]);
  }
}

// llmp.gdn.gate_products (GDNP3): a Gated DeltaNet layer's alpha and beta
// products of one input x F32 [k, t] (weights [k, heads] each, BF16 or F16)
// as one tensor-core product with llmp.gdn.gates' epilogue: the decay's log
// softplus(alpha + dt_bias) · a and sigmoid(beta). x is rounded to the
// weights' type on its load (as the BF16 product's conversion and GGML's
// F16 product round it), F32 accumulation. A CTA 32 rows and all 2 · heads
// columns (at most 128); four warps, 16 rows and half of each 128-deep k
// step each, the halves summed in shared memory at the end.
constexpr int kGpRows = 32;
constexpr int kGpK = 128;
constexpr int kGpKp = kGpK + 8;
constexpr int kGpMaxN = 128;

template <typename W>
__device__ __forceinline__ void MmaW(float (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                     std::uint32_t b1) {
  if constexpr (std::is_same_v<W, __nv_bfloat16>) {
    Mma(c, a, b0, b1);
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
}
template <typename W>
__device__ __forceinline__ std::uint32_t PackW(float x0, float x1) {
  if constexpr (std::is_same_v<W, __nv_bfloat16>) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(x0, x1);
    return *reinterpret_cast<const std::uint32_t*>(&h);
  } else {
    const __half2 h = __floats2half2_rn(x0, x1);
    return *reinterpret_cast<const std::uint32_t*>(&h);
  }
}
__device__ __forceinline__ float LoadDt(const float* p) { return __ldg(p); }
__device__ __forceinline__ float LoadDt(const __nv_bfloat16* p) { return __bfloat162float(*p); }

struct GateProductArgs {
  const float* x;
  const void* wa;
  const void* wb;
  const void* dt;
  const float* a;
  float* dst;  // the decay's log [heads, t], then beta [heads, t]
  int k;
  int heads;
  int tokens;
  std::int64_t sx;  // x's row stride in floats
};

template <typename W, typename D>
__global__ void __launch_bounds__(128) GdnGateProductsKernel(const GateProductArgs a) {
  __shared__ __align__(16) W as[kGpRows][kGpKp];
  __shared__ __align__(16) W bs[kGpMaxN][kGpKp];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int gi = lane / 4;
  const int ti = lane % 4;
  const int heads = a.heads;
  const int cols = 2 * heads;
  const int r0 = static_cast<int>(blockIdx.x) * kGpRows;
  const int wr = (warp % 2) * 16;
  const int wk = (warp / 2) * (kGpK / 2);
  const W* __restrict__ wa = static_cast<const W*>(a.wa);
  const W* __restrict__ wb = static_cast<const W*>(a.wb);
  float acc[kGpMaxN / 8][4] = {};
  for (int k0 = 0; k0 < a.k; k0 += kGpK) {
#pragma unroll
    for (int u = 0; u < kGpRows * kGpK / 4 / 128; ++u) {
      const int i = tid + (u * 128);
      const int row = i / (kGpK / 4);
      const int c4 = i % (kGpK / 4);
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (r0 + row < a.tokens) {
        v = __ldg(reinterpret_cast<const float4*>(a.x + ((r0 + row) * a.sx) + k0) + c4);
      }
      *reinterpret_cast<uint2*>(&as[row][4 * c4]) =
          make_uint2(PackW<W>(v.x, v.y), PackW<W>(v.z, v.w));
    }
    for (int i = tid; i < cols * (kGpK / 8); i += 128) {
      const int n = i / (kGpK / 8);
      const int c8 = i % (kGpK / 8);
      const W* src = n < heads ? wa + (static_cast<std::int64_t>(n) * a.k)
                               : wb + (static_cast<std::int64_t>(n - heads) * a.k);
      *reinterpret_cast<uint4*>(&bs[n][8 * c8]) =
          __ldg(reinterpret_cast<const uint4*>(src + k0) + c8);
    }
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < kGpK / 2 / 16; ++ks) {
      const int kk = wk + (16 * ks) + (2 * ti);
      std::uint32_t af[4];
      af[0] = *reinterpret_cast<const std::uint32_t*>(&as[wr + gi][kk]);
      af[1] = *reinterpret_cast<const std::uint32_t*>(&as[wr + gi + 8][kk]);
      af[2] = *reinterpret_cast<const std::uint32_t*>(&as[wr + gi][kk + 8]);
      af[3] = *reinterpret_cast<const std::uint32_t*>(&as[wr + gi + 8][kk + 8]);
#pragma unroll
      for (int nt = 0; nt < kGpMaxN / 8; ++nt) {
        if (8 * nt < cols) {
          const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&bs[(8 * nt) + gi][kk]);
          const std::uint32_t b1 =
              *reinterpret_cast<const std::uint32_t*>(&bs[(8 * nt) + gi][kk + 8]);
          MmaW<W>(acc[nt], af, b0, b1);
        }
      }
    }
    __syncthreads();
  }
  // The second k half's partial sums through shared memory (bs is free).
  static_assert(sizeof(float) * kGpRows * kGpMaxN <= sizeof(W) * kGpMaxN * kGpKp);
  float* part = reinterpret_cast<float*>(&bs[0][0]);
  if (warp >= 2) {
#pragma unroll
    for (int nt = 0; nt < kGpMaxN / 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        part[((wr + gi + ((e / 2) * 8)) * kGpMaxN) + (8 * nt) + (2 * ti) + (e % 2)] = acc[nt][e];
      }
    }
  }
  __syncthreads();
  if (warp >= 2) return;
  const D* __restrict__ dt = static_cast<const D*>(a.dt);
  const std::int64_t plane = static_cast<std::int64_t>(heads) * a.tokens;
#pragma unroll
  for (int nt = 0; nt < kGpMaxN / 8; ++nt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int row = wr + gi + ((e / 2) * 8);
      const int col = (8 * nt) + (2 * ti) + (e % 2);
      const int t = r0 + row;
      if (col >= cols || t >= a.tokens) continue;
      const float v = acc[nt][e] + part[(row * kGpMaxN) + col];
      if (col < heads) {
        const float x = __fadd_rn(v, LoadDt(dt + col));
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        a.dst[(static_cast<std::int64_t>(t) * heads) + col] = __fmul_rn(sp, __ldg(a.a + col));
      } else {
        a.dst[plane + (static_cast<std::int64_t>(t) * heads) + (col - heads)] =
            1.0f / (1.0f + expf(-v));
      }
    }
  }
}

template <typename W>
__device__ __forceinline__ void Unpack8W(uint4 u, float (&out)[8]) {
  if constexpr (std::is_same_v<W, __nv_bfloat16>) {
    const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
    const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
    const __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162*>(&u.z);
    const __nv_bfloat162 v3 = *reinterpret_cast<const __nv_bfloat162*>(&u.w);
    const float2 f0 = __bfloat1622float2(v0);
    const float2 f1 = __bfloat1622float2(v1);
    const float2 f2 = __bfloat1622float2(v2);
    const float2 f3 = __bfloat1622float2(v3);
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
    out[4] = f2.x;
    out[5] = f2.y;
    out[6] = f3.x;
    out[7] = f3.y;
  } else {
    const __half2 v0 = *reinterpret_cast<const __half2*>(&u.x);
    const __half2 v1 = *reinterpret_cast<const __half2*>(&u.y);
    const __half2 v2 = *reinterpret_cast<const __half2*>(&u.z);
    const __half2 v3 = *reinterpret_cast<const __half2*>(&u.w);
    const float2 f0 = __half22float2(v0);
    const float2 f1 = __half22float2(v1);
    const float2 f2 = __half22float2(v2);
    const float2 f3 = __half22float2(v3);
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
    out[4] = f2.x;
    out[5] = f2.y;
    out[6] = f3.x;
    out[7] = f3.y;
  }
}

template <typename W>
__device__ __forceinline__ void Load8W(const W* base, int col, float (&out)[8]) {
  if constexpr (std::is_same_v<W, float>) {
    const float4* p = reinterpret_cast<const float4*>(base) + (col << 1);
    const float4 v0 = __ldg(p);
    const float4 v1 = __ldg(p + 1);
    out[0] = v0.x;
    out[1] = v0.y;
    out[2] = v0.z;
    out[3] = v0.w;
    out[4] = v1.x;
    out[5] = v1.y;
    out[6] = v1.z;
    out[7] = v1.w;
  } else {
    Unpack8W<W>(__ldg(reinterpret_cast<const uint4*>(base) + col), out);
  }
}

// Decode-band fused alpha + beta + gates kernel (1 <= tokens <= 16): one CTA per
// head (256 threads = 8 warps), streaming wa[h] and wb[h] once across all tokens
// and reading x once for both products, then applying softplus(alpha + dt_bias)*a
// and sigmoid(beta) in registers. Supports F16, BF16, and F32 weights with exact
// F32 x and row-invariant reduction across batch sizes 1..16.
template <typename W, typename D, int kFixedTokens>
__global__ void __launch_bounds__(256) GdnGateProductsVecKernel(const GateProductArgs a) {
  constexpr int kCap = kFixedTokens > 0 ? kFixedTokens : 16;
  const int tokens = kFixedTokens > 0 ? kFixedTokens : a.tokens;
  const int h = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int k8 = a.k >> 3;

  const W* __restrict__ wa_row = static_cast<const W*>(a.wa) + (static_cast<std::int64_t>(h) * a.k);
  const W* __restrict__ wb_row = static_cast<const W*>(a.wb) + (static_cast<std::int64_t>(h) * a.k);

  ggml_cuda_pdl_sync();

  float sa[kCap];
  float sb[kCap];
#pragma unroll
  for (int r = 0; r < kCap; ++r) {
    sa[r] = 0.0f;
    sb[r] = 0.0f;
  }

  for (int col = tid; col < k8; col += 256) {
    float wa_f[8];
    float wb_f[8];
    Load8W<W>(wa_row, col, wa_f);
    Load8W<W>(wb_row, col, wb_f);
#pragma unroll
    for (int r = 0; r < kCap; ++r) {
      if (kFixedTokens == 0 && r >= tokens) break;
      const float4* xr =
          reinterpret_cast<const float4*>(a.x + (static_cast<std::int64_t>(r) * a.sx));
      const float4 x0 = xr[col << 1];
      const float4 x1 = xr[(col << 1) + 1];
      sa[r] = fmaf(x0.x, wa_f[0], sa[r]);
      sa[r] = fmaf(x0.y, wa_f[1], sa[r]);
      sa[r] = fmaf(x0.z, wa_f[2], sa[r]);
      sa[r] = fmaf(x0.w, wa_f[3], sa[r]);
      sa[r] = fmaf(x1.x, wa_f[4], sa[r]);
      sa[r] = fmaf(x1.y, wa_f[5], sa[r]);
      sa[r] = fmaf(x1.z, wa_f[6], sa[r]);
      sa[r] = fmaf(x1.w, wa_f[7], sa[r]);
      sb[r] = fmaf(x0.x, wb_f[0], sb[r]);
      sb[r] = fmaf(x0.y, wb_f[1], sb[r]);
      sb[r] = fmaf(x0.z, wb_f[2], sb[r]);
      sb[r] = fmaf(x0.w, wb_f[3], sb[r]);
      sb[r] = fmaf(x1.x, wb_f[4], sb[r]);
      sb[r] = fmaf(x1.y, wb_f[5], sb[r]);
      sb[r] = fmaf(x1.z, wb_f[6], sb[r]);
      sb[r] = fmaf(x1.w, wb_f[7], sb[r]);
    }
  }

  ggml_cuda_pdl_lc();

  __shared__ float sh_a[kCap][8];
  __shared__ float sh_b[kCap][8];
#pragma unroll
  for (int r = 0; r < kCap; ++r) {
    if (kFixedTokens == 0 && r >= tokens) break;
    float va = sa[r];
    float vb = sb[r];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      va += __shfl_xor_sync(0xffffffffu, va, offset);
      vb += __shfl_xor_sync(0xffffffffu, vb, offset);
    }
    if (lane == 0) {
      sh_a[r][warp] = va;
      sh_b[r][warp] = vb;
    }
  }
  __syncthreads();

  if (tid < tokens) {
    float va = 0.0f;
    float vb = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      va += sh_a[tid][w];
      vb += sh_b[tid][w];
    }
    const D* __restrict__ dt = static_cast<const D*>(a.dt);
    const std::int64_t plane = static_cast<std::int64_t>(a.heads) * tokens;
    const float gx = __fadd_rn(va, LoadDt(dt + h));
    const float sp = gx > 20.0f ? gx : log1pf(expf(gx));
    a.dst[(static_cast<std::int64_t>(tid) * a.heads) + h] = __fmul_rn(sp, __ldg(a.a + h));
    a.dst[plane + (static_cast<std::int64_t>(tid) * a.heads) + h] = 1.0f / (1.0f + expf(-vb));
  }
}

template <typename W, typename D>
void LaunchGdnGateProductsVec(const GateProductArgs& args, cudaStream_t stream) {
  const ggml_cuda_kernel_launch_params params(dim3(static_cast<unsigned>(args.heads)), dim3(256), 0,
                                              stream);
  if (args.tokens == 1) {
    ggml_cuda_kernel_launch(GdnGateProductsVecKernel<W, D, 1>, params, args);
  } else if (args.tokens == 2) {
    ggml_cuda_kernel_launch(GdnGateProductsVecKernel<W, D, 2>, params, args);
  } else if (args.tokens == 4) {
    ggml_cuda_kernel_launch(GdnGateProductsVecKernel<W, D, 4>, params, args);
  } else {
    ggml_cuda_kernel_launch(GdnGateProductsVecKernel<W, D, 0>, params, args);
  }
}

constexpr int kWarps = 8;

template <int kMode, int kGate = 0, bool kOutBf16 = false>
bool Raised() {
  static const bool raised = cudaFuncSetAttribute(GdnChunkedKernel<kWarps, kMode, kGate, kOutBf16>,
                                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                  static_cast<int>(sizeof(Smem))) == cudaSuccess;
  return raised;
}

std::expected<void, KernelFailure> SharedRefused(std::string_view name) {
  (void)cudaGetLastError();
  return std::unexpected(KernelFailure{.error = KernelError::kUnknown,
                                       .detail = std::string(name) + " needs " +
                                                 std::to_string(sizeof(Smem)) +
                                                 " bytes of shared memory a block"});
}

template <int kMode, int kGate = 0, bool kOutBf16 = false>
void Launch(const ChunkArgs& args, cudaStream_t stream) {
  GdnChunkedKernel<kWarps, kMode, kGate, kOutBf16>
      <<<dim3(static_cast<unsigned>(args.heads), 1), 32 * kWarps, sizeof(Smem), stream>>>(args);
}

std::int64_t Floats(std::size_t bytes) { return static_cast<std::int64_t>(bytes / sizeof(float)); }

}  // namespace

std::size_t GatedDeltaNetChunkedSharedBytes() { return sizeof(Smem); }

std::expected<void, KernelFailure> RunGatedDeltaNetChunked(LaunchContext& launch,
                                                           ggml_tensor* node) {
  if (auto checked = CheckGatedDeltaNetChunked(node); !checked) {
    return checked;
  }
  if (!Raised<0>()) return SharedRefused("llmp.gated_delta_net.chunked");
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* q = node->src[0];
    const ggml_tensor* v = node->src[2];
    const ggml_tensor* beta = node->src[4];
    const int heads = static_cast<int>(v->ne[1]);
    const int tokens = static_cast<int>(v->ne[2]);
    auto* dst = static_cast<float*>(node->data);
    ChunkArgs args{};
    args.q = static_cast<const float*>(q->data);
    args.k = static_cast<const float*>(node->src[1]->data);
    args.v = static_cast<const float*>(v->data);
    args.g = static_cast<const float*>(node->src[3]->data);
    args.beta = static_cast<const float*>(beta->data);
    args.state_in = static_cast<const float*>(node->src[5]->data);
    args.dst = dst;
    args.state_out = dst + (static_cast<std::int64_t>(kD) * heads * tokens);
    args.heads = heads;
    args.qk_heads = static_cast<int>(q->ne[1]);
    args.grouped = 0;
    args.tokens = tokens;
    args.sq1 = Floats(q->nb[1]);
    args.sq2 = Floats(q->nb[2]);
    args.sv1 = Floats(v->nb[1]);
    args.sv2 = Floats(v->nb[2]);
    args.sb1 = Floats(beta->nb[1]);
    args.sb2 = Floats(beta->nb[2]);
    args.scale = 1.0f / sqrtf(static_cast<float>(kD));
    Launch<0>(args, context.stream());
  });
}

std::expected<void, KernelFailure> RunGdnChunk(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGdnChunk(node); !checked) {
    return checked;
  }
  const bool bf16 = node->src[0]->type == GGML_TYPE_BF16;
  const GdnChunkShape shape = GdnChunkShapeOf(node);
  const std::int32_t gate = shape.gate;
  const int zg = gate == 0 ? 0 : (node->src[6]->type == GGML_TYPE_BF16 ? 2 : 1);
  const bool out_bf16 = shape.out_bf16 && zg != 0;
  const bool raised = out_bf16 ? (bf16 ? (zg == 1 ? Raised<2, 1, true>() : Raised<2, 2, true>())
                                       : (zg == 1 ? Raised<1, 1, true>() : Raised<1, 2, true>()))
                               : (bf16 ? (zg == 0   ? Raised<2>()
                                          : zg == 1 ? Raised<2, 1>()
                                                    : Raised<2, 2>())
                                       : (zg == 0   ? Raised<1>()
                                          : zg == 1 ? Raised<1, 1>()
                                                    : Raised<1, 2>()));
  if (!raised) return SharedRefused("llmp.gdn.chunk");
  return launch.Run(base::Bytes(0), [node, bf16, zg, out_bf16](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const ggml_tensor* g = node->src[3];
    const int channels = static_cast<int>(x->ne[0]);
    const int tokens = static_cast<int>(x->ne[1]);
    const GdnChunkShape shape = GdnChunkShapeOf(node);
    auto* dst = static_cast<float*>(node->data);
    ChunkArgs args{};
    args.x = x->data;
    args.history = static_cast<const float*>(node->src[1]->data);
    args.weight = static_cast<const float*>(node->src[2]->data);
    args.g = static_cast<const float*>(g->data);
    args.beta = static_cast<const float*>(node->src[4]->data);
    args.state_in = static_cast<const float*>(node->src[5]->data);
    args.dst = dst;
    args.state_out =
        dst + (static_cast<std::int64_t>(out_bf16 ? (kD / 2) : kD) * shape.v_heads * tokens);
    args.heads = static_cast<int>(shape.v_heads);
    args.qk_heads = static_cast<int>(shape.k_heads);
    args.grouped = shape.grouped ? 1 : 0;
    args.tokens = tokens;
    args.sb1 = Floats(g->nb[1]);
    args.sb2 = Floats(g->nb[2]);
    args.channels = channels;
    args.qk_channels = static_cast<int>(2 * shape.k_heads * kD);
    args.eps = shape.eps;
    args.l2_scale = shape.l2_scale;
    args.bias = 0.0f;
    args.scale = 1.0f / sqrtf(static_cast<float>(kD));
    if (zg != 0) {
      args.z = node->src[6]->data;
      args.norm_w = static_cast<const float*>(node->src[7]->data);
      args.norm_eps = shape.norm_eps;
      args.silu = shape.gate == 2 ? 1 : 0;
    }
    cudaStream_t stream = context.stream();
    if (out_bf16) {
      if (bf16) {
        zg == 1 ? Launch<2, 1, true>(args, stream) : Launch<2, 2, true>(args, stream);
      } else {
        zg == 1 ? Launch<1, 1, true>(args, stream) : Launch<1, 2, true>(args, stream);
      }
    } else if (bf16) {
      zg == 0   ? Launch<2>(args, stream)
      : zg == 1 ? Launch<2, 1>(args, stream)
                : Launch<2, 2>(args, stream);
    } else {
      zg == 0   ? Launch<1>(args, stream)
      : zg == 1 ? Launch<1, 1>(args, stream)
                : Launch<1, 2>(args, stream);
    }
  });
}

std::expected<void, KernelFailure> RunGdnGateProducts(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGdnGateProducts(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const ggml_tensor* wa = node->src[1];
    GateProductArgs args{};
    args.x = static_cast<const float*>(x->data);
    args.wa = wa->data;
    args.wb = node->src[2]->data;
    args.dt = node->src[3]->data;
    args.a = static_cast<const float*>(node->src[4]->data);
    args.dst = static_cast<float*>(node->data);
    args.k = static_cast<int>(x->ne[0]);
    args.heads = static_cast<int>(wa->ne[1]);
    args.tokens = static_cast<int>(x->ne[1]);
    args.sx = Floats(x->nb[1]);
    cudaStream_t stream = context.stream();
    const bool bf16_dt = node->src[3]->type == GGML_TYPE_BF16;
    if (args.tokens <= 16) {
      if (wa->type == GGML_TYPE_BF16) {
        if (bf16_dt) {
          LaunchGdnGateProductsVec<__nv_bfloat16, __nv_bfloat16>(args, stream);
        } else {
          LaunchGdnGateProductsVec<__nv_bfloat16, float>(args, stream);
        }
      } else if (wa->type == GGML_TYPE_F32) {
        if (bf16_dt) {
          LaunchGdnGateProductsVec<float, __nv_bfloat16>(args, stream);
        } else {
          LaunchGdnGateProductsVec<float, float>(args, stream);
        }
      } else if (bf16_dt) {
        LaunchGdnGateProductsVec<__half, __nv_bfloat16>(args, stream);
      } else {
        LaunchGdnGateProductsVec<__half, float>(args, stream);
      }
      return;
    }
    const dim3 grid(static_cast<unsigned>((args.tokens + kGpRows - 1) / kGpRows));
    if (wa->type == GGML_TYPE_BF16) {
      if (bf16_dt) {
        GdnGateProductsKernel<__nv_bfloat16, __nv_bfloat16><<<grid, 128, 0, stream>>>(args);
      } else {
        GdnGateProductsKernel<__nv_bfloat16, float><<<grid, 128, 0, stream>>>(args);
      }
    } else if (bf16_dt) {
      GdnGateProductsKernel<__half, __nv_bfloat16><<<grid, 128, 0, stream>>>(args);
    } else {
      GdnGateProductsKernel<__half, float><<<grid, 128, 0, stream>>>(args);
    }
  });
}

}  // namespace llmp::kernels::ggml
