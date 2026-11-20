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
// enters R in F32 (read per element, not staged). The decays, A and the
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

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <expected>
#include <string>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"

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
  } w;
  union {
    float a[kC][kAP];
    TilePair tu;  // T diag(beta)
  } u;
  float gc[kC];
  float beta[kC];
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

// q, k: element (d, hq, t) at t * sq2 + hq * sq1 + d; v: (d, h, t) at
// t * sv2 + h * sv1 + d; g, beta at t * sb2 + h * sb1; state [h][v][k].
template <int kNW>
__global__ void __launch_bounds__(kNW * 32, 1)
    GdnChunkedKernel(const float* __restrict__ q, const float* __restrict__ k,
                     const float* __restrict__ v, const float* __restrict__ g,
                     const float* __restrict__ beta, const float* __restrict__ state_in,
                     float* __restrict__ dst, float* __restrict__ state_out, int heads,
                     int qk_heads, int grouped, int tokens, std::int64_t sq1, std::int64_t sq2,
                     std::int64_t sv1, std::int64_t sv2, std::int64_t sb1, std::int64_t sb2,
                     float scale) {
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
  const int hq = grouped ? h / (heads / qk_heads) : h % qk_heads;
  const int vw = 16 * warp;  // the warp's first column within the block
  // The lower 16 x 16 tiles of A (items 0-9) and P (10-19), row-tile major.
  constexpr int kMt[10] = {0, 1, 1, 2, 2, 2, 3, 3, 3, 3};
  constexpr int kNp[10] = {0, 0, 1, 0, 1, 2, 0, 1, 2, 3};

  // H^T rows (value columns vb0 + vw + gi (+8)), columns k = 8 nt + 2 ti (+1).
  float hs[16][4];
  {
    const float* s0 = state_in + (static_cast<std::int64_t>(h) * kD * kD);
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
    // 1. Load k and q as BF16 pairs (zero rows past n): every load issued
    // before any store.
    {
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
    }
    if (c + 1 < chunks) {
      // The next chunk's rows into L2: 64 rows of k and q (512 B each), v (BV * 4 B).
      const int t1 = t0 + kC;
      const int n1 = min(kC, tokens - t1);
      for (int i = tid; i < n1 * 12; i += kThreads) {
        const int tok = i / 12;
        const int part = i % 12;
        const float* base =
            part < 4 ? k + (static_cast<std::int64_t>(t1 + tok) * sq2) + (hq * sq1) + (part * 32)
            : part < 8
                ? q + (static_cast<std::int64_t>(t1 + tok) * sq2) + (hq * sq1) + ((part - 4) * 32)
                : v + (static_cast<std::int64_t>(t1 + tok) * sv2) + (h * sv1) + vb0 +
                      ((part - 8) * 32);
        if (part < 8 || (part - 8) * 32 < kBV) asm volatile("prefetch.global.L2 [%0];" ::"l"(base));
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
      s.gc[i0] = excl + g0;
      s.gc[i0 + 1] = incl;
      s.beta[i0] = b0;
      s.beta[i0 + 1] = b1;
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
        const int mt = kMt[item % 10];
        const int np = kNp[item % 10];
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
    // 3. The warp's v (F32, for R), issued before the inverse.
    float vr[8][4];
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
    // P = scale e^(gc_i - gc_j) (q_i.k_j), lower or diagonal, as BF16 pairs.
#pragma unroll
    for (int slot = 1; slot < 3; ++slot) {
      const int item = warp + (kNW * slot);
      if (item >= 10 && item < 20) {
        const int mt = kMt[item - 10];
        const int np = kNp[item - 10];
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
    // 4. R = V^T - gamma o Y (as BF16 pairs of A fragments over tokens).
    std::uint32_t arh[4][4], arl[4][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      float r4[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int tok = (8 * nt) + (2 * ti) + (e % 2);
        const float gam = expf(s.gc[tok]);
        r4[e] = vr[nt][e] - (gam * y[nt][e]);
        o[nt][e] *= gam * scale;
      }
      Split(r4[0], r4[1], arh[nt / 2][(nt % 2) * 2], arl[nt / 2][(nt % 2) * 2]);
      Split(r4[2], r4[3], arh[nt / 2][((nt % 2) * 2) + 1], arl[nt / 2][((nt % 2) * 2) + 1]);
    }
    // Vn^T = R Tu^T.
    float vn[8][4] = {};
#pragma unroll
    for (int ks = 0; ks < kC / 16; ++ks) {
#pragma unroll
      for (int np = ks; np < 4; ++np) {
        const int row = (16 * np) + (lane % 8) + ((lane / 16) * 8);
        const int col = (16 * ks) + (((lane / 8) % 2) * 8);
        std::uint32_t bh[4], bl[4];
        Ldsm4(bh, &s.u.tu.hi[row][col]);
        Ldsm4(bl, &s.u.tu.lo[row][col]);
        Mma3(vn[2 * np], arh[ks], arl[ks], bh[0], bh[1], bl[0], bl[1]);
        Mma3(vn[(2 * np) + 1], arh[ks], arl[ks], bh[2], bh[3], bl[2], bl[3]);
      }
    }
    // O^T += Vn^T P^T.
    {
      std::uint32_t avh[4][4], avl[4][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        Split(vn[nt][0], vn[nt][1], avh[nt / 2][(nt % 2) * 2], avl[nt / 2][(nt % 2) * 2]);
        Split(vn[nt][2], vn[nt][3], avh[nt / 2][((nt % 2) * 2) + 1],
              avl[nt / 2][((nt % 2) * 2) + 1]);
      }
#pragma unroll
      for (int ks = 0; ks < kC / 16; ++ks) {
#pragma unroll
        for (int np = ks; np < 4; ++np) {
          const int row = (16 * np) + (lane % 8) + ((lane / 16) * 8);
          const int col = (16 * ks) + (((lane / 8) % 2) * 8);
          std::uint32_t bh[4], bl[4];
          Ldsm4(bh, &s.w.tp.p.hi[row][col]);
          Ldsm4(bl, &s.w.tp.p.lo[row][col]);
          Mma3(o[2 * np], avh[ks], avl[ks], bh[0], bh[1], bl[0], bl[1]);
          Mma3(o[(2 * np) + 1], avh[ks], avl[ks], bh[2], bh[3], bl[2], bl[3]);
        }
      }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int tok = (8 * nt) + (2 * ti) + (e % 2);
        const int col = vb0 + vw + gi + ((e / 2) * 8);
        if (tok < n) dst[(static_cast<std::int64_t>(t0 + tok) * so) + (h * kD) + col] = o[nt][e];
      }
    }
    // H^T = e^glast H^T + (Vn^T o e^(gc_last - gc_tok)) K.
    const float glast = s.gc[kC - 1];
    const float dl = expf(glast);
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) hs[nt][e] *= dl;
    }
    std::uint32_t auh[4][4], aul[4][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int tok = (8 * nt) + (2 * ti);
      const float d0 = expf(glast - s.gc[tok]);
      const float d1 = expf(glast - s.gc[tok + 1]);
      Split(vn[nt][0] * d0, vn[nt][1] * d1, auh[nt / 2][(nt % 2) * 2], aul[nt / 2][(nt % 2) * 2]);
      Split(vn[nt][2] * d0, vn[nt][3] * d1, auh[nt / 2][((nt % 2) * 2) + 1],
            aul[nt / 2][((nt % 2) * 2) + 1]);
    }
#pragma unroll
    for (int ks = 0; ks < kC / 16; ++ks) {
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        const int row = (16 * ks) + (lane % 8) + (((lane / 8) % 2) * 8);
        const int col = (16 * np) + ((lane / 16) * 8);
        std::uint32_t bh[4], bl[4];
        Ldsm4T(bh, &s.k.hi[row][col]);
        Ldsm4T(bl, &s.k.lo[row][col]);
        Mma3(hs[2 * np], auh[ks], aul[ks], bh[0], bh[1], bl[0], bl[1]);
        Mma3(hs[(2 * np) + 1], auh[ks], aul[ks], bh[2], bh[3], bl[2], bl[3]);
      }
    }
    __syncthreads();
  }
  float* s1 = state_out + (static_cast<std::int64_t>(h) * kD * kD);
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int kk = (8 * nt) + (2 * ti);
    *reinterpret_cast<float2*>(s1 + (static_cast<std::int64_t>(vb0 + vw + gi) * kD) + kk) =
        make_float2(hs[nt][0], hs[nt][1]);
    *reinterpret_cast<float2*>(s1 + (static_cast<std::int64_t>(vb0 + vw + gi + 8) * kD) + kk) =
        make_float2(hs[nt][2], hs[nt][3]);
  }
}

constexpr int kWarps = 8;

}  // namespace

std::size_t GatedDeltaNetChunkedSharedBytes() { return sizeof(Smem); }

std::expected<void, KernelFailure> RunGatedDeltaNetChunked(LaunchContext& launch,
                                                           ggml_tensor* node) {
  if (auto checked = CheckGatedDeltaNetChunked(node); !checked) {
    return checked;
  }
  constexpr std::size_t kShared = sizeof(Smem);
  static const bool raised =
      cudaFuncSetAttribute(GdnChunkedKernel<kWarps>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(kShared)) == cudaSuccess;
  if (!raised) {
    (void)cudaGetLastError();
    return std::unexpected(KernelFailure{.error = KernelError::kUnknown,
                                         .detail = "llmp.gated_delta_net.chunked needs " +
                                                   std::to_string(kShared) +
                                                   " bytes of shared memory a block"});
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* q = node->src[0];
    const ggml_tensor* v = node->src[2];
    const ggml_tensor* beta = node->src[4];
    const int heads = static_cast<int>(v->ne[1]);
    const int tokens = static_cast<int>(v->ne[2]);
    const auto f = [](std::size_t bytes) {
      return static_cast<std::int64_t>(bytes / sizeof(float));
    };
    auto* dst = static_cast<float*>(node->data);
    GdnChunkedKernel<kWarps>
        <<<dim3(static_cast<unsigned>(heads), 1), 32 * kWarps, kShared, context.stream()>>>(
            static_cast<const float*>(q->data), static_cast<const float*>(node->src[1]->data),
            static_cast<const float*>(v->data), static_cast<const float*>(node->src[3]->data),
            static_cast<const float*>(beta->data), static_cast<const float*>(node->src[5]->data),
            dst, dst + (static_cast<std::int64_t>(kD) * heads * tokens), heads,
            static_cast<int>(q->ne[1]), 0, tokens, f(q->nb[1]), f(q->nb[2]), f(v->nb[1]),
            f(v->nb[2]), f(beta->nb[1]), f(beta->nb[2]), 1.0f / sqrtf(static_cast<float>(kD)));
  });
}

}  // namespace llmp::kernels::ggml
