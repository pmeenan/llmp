// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Chunked Tensor Core Mamba2 SSD scan (llmp.ssm.scan prefill):
//   S_t = exp(g_t) S_{t-1} + k_t (beta_t v_t)^T
//   o_t = S_t^T q_t
// over chunks of 64 tokens with state_size sk = 128 and head_dim sv a multiple
// of 64 (scalar log decay g_channels = 1). Within a chunk with cumulative log
// decays gc_i = sum_{u<=i} g_u and v~_j = beta_j v_j:
//   P[i, j] = exp(gc_i - gc_j) (q_i . k_j)  for i >= j, else 0
//   O^T     = exp(gc) o (S_0^T Q^T) + V~^T P^T
//   S_next^T = exp(gc_{C-1}) S_0^T + (V~^T o exp(gc_{C-1} - gc)) K
//
// One CTA per (head, 64-column value tile), four warps (128 threads); the
// 64 x 128 state tile S^T stays in the warps' F32 accumulators (16 value rows
// per warp) across chunks. All matrix products run on mma.sync m16n8k16 with
// F32 accumulation over BF16 hi+lo pairs (ah bh + ah bl + al bh), preserving
// ~16 bits of mantissa (NMSE ~1e-10 vs FP64).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"

namespace llmp::kernels::ggml {
namespace {

constexpr int kC = 64;
constexpr int kD = 128;
constexpr int kBV = 64;
constexpr int kNW = 4;
constexpr int kThreads = kNW * 32;
constexpr int kKP = kD + 8;
constexpr int kTP = kC + 8;

struct Pair {
  __nv_bfloat16 hi[kC][kKP];
  __nv_bfloat16 lo[kC][kKP];
};

struct TilePair {
  __nv_bfloat16 hi[kC][kTP];
  __nv_bfloat16 lo[kC][kTP];
};

struct SsmSmem {
  Pair k;
  union {
    Pair q;      // live through Q K^T and S^T Q^T
    TilePair p;  // lower-triangular P = exp(gc_i - gc_j) (q_i . k_j)
  } u;
  float gc[kC];
  float dt[kC];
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
__device__ __forceinline__ void Mma3(float (&c)[4], const std::uint32_t (&ah)[4],
                                     const std::uint32_t (&al)[4], std::uint32_t bh0,
                                     std::uint32_t bh1, std::uint32_t bl0, std::uint32_t bl1) {
  Mma(c, al, bh0, bh1);
  Mma(c, ah, bl0, bl1);
  Mma(c, ah, bh0, bh1);
}
__device__ __forceinline__ void Split(float x0, float x1, std::uint32_t& hi, std::uint32_t& lo) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(x0, x1);
  const float2 hf = __bfloat1622float2(h);
  const __nv_bfloat162 l = __floats2bfloat162_rn(x0 - hf.x, x1 - hf.y);
  hi = *reinterpret_cast<const std::uint32_t*>(&h);
  lo = *reinterpret_cast<const std::uint32_t*>(&l);
}

struct SsmChunkArgs {
  const float* q;
  const float* k;
  const float* v;
  const float* g;
  const float* beta;
  const float* state_in;
  float* dst;
  float* state_out;
  int heads;
  int qk_heads;
  int tokens;
  int sv;
  std::int64_t sq1, sq2, sv1, sv2, sg1, sg2, sb1, sb2;
};

__global__ void __launch_bounds__(kThreads, 1) SsmChunkedKernel(const SsmChunkArgs a) {
  extern __shared__ __align__(16) unsigned char raw[];
  SsmSmem& s = *reinterpret_cast<SsmSmem*>(raw);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int gi = lane / 4;
  const int ti = lane % 4;
  const int h = static_cast<int>(blockIdx.x);
  const int vb0 = static_cast<int>(blockIdx.y) * kBV;
  const int hq = h / (a.heads / a.qk_heads);
  const int vw = 16 * warp;

  // Lower-triangular 16x16 tiles of P = Q K^T (10 tiles total, 3 slots per warp).
  constexpr int kMt[10] = {0, 1, 1, 2, 2, 2, 3, 3, 3, 3};
  constexpr int kNp[10] = {0, 0, 1, 0, 1, 2, 0, 1, 2, 3};

  // Load state S^T [sv, 128] for this warp's 16 value rows into registers.
  float hs[16][4];
  {
    const float* s0 = a.state_in + (static_cast<std::int64_t>(h) * kD * a.sv);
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

  const std::int64_t so = static_cast<std::int64_t>(a.heads) * a.sv;
  const int chunks = static_cast<int>((static_cast<std::int64_t>(a.tokens) + kC - 1) / kC);

  for (int c = 0; c < chunks; ++c) {
    const int t0 = c * kC;
    const int n = min(kC, a.tokens - t0);

    // 1. Load K and Q for this chunk as BF16 pairs (zero past n).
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
            (static_cast<std::int64_t>(t0 + tok) * a.sq2) + (hq * a.sq1) + (4 * c4);
        kf[u] = __ldg(reinterpret_cast<const float4*>(a.k + at));
        qf[u] = __ldg(reinterpret_cast<const float4*>(a.q + at));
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
      *reinterpret_cast<uint2*>(&s.u.q.hi[tok][4 * c4]) = make_uint2(h0, h1);
      *reinterpret_cast<uint2*>(&s.u.q.lo[tok][4 * c4]) = make_uint2(l0, l1);
    }

    // Prefetch next chunk's K, Q, V into L2.
    if (c + 1 < chunks) {
      const int t1 = t0 + kC;
      const int n1 = min(kC, a.tokens - t1);
      for (int i = tid; i < n1 * 10; i += kThreads) {
        const int tok = i / 10;
        const int part = i % 10;
        const float* base =
            part < 4
                ? a.k + (static_cast<std::int64_t>(t1 + tok) * a.sq2) + (hq * a.sq1) + (part * 32)
            : part < 8
                ? a.q + (static_cast<std::int64_t>(t1 + tok) * a.sq2) + (hq * a.sq1) +
                      ((part - 4) * 32)
                : a.v + (static_cast<std::int64_t>(t1 + tok) * a.sv2) + (h * a.sv1) + vb0 +
                      ((part - 8) * 32);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(base));
      }
    }

    // Warp 0 computes inclusive prefix sum of g and loads dt (beta).
    if (warp == 0) {
      float g0 = 0.f, g1 = 0.f, b0 = 0.f, b1 = 0.f;
      const int i0 = 2 * lane;
      if (i0 < n) {
        g0 = a.g[(static_cast<std::int64_t>(t0 + i0) * a.sg2) + (h * a.sg1)];
        b0 = a.beta[(static_cast<std::int64_t>(t0 + i0) * a.sb2) + (h * a.sb1)];
      }
      if (i0 + 1 < n) {
        g1 = a.g[(static_cast<std::int64_t>(t0 + i0 + 1) * a.sg2) + (h * a.sg1)];
        b1 = a.beta[(static_cast<std::int64_t>(t0 + i0 + 1) * a.sb2) + (h * a.sb1)];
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
      s.dt[i0] = b0;
      s.dt[i0 + 1] = b1;
    }
    __syncthreads();

    // 2a. Compute lower-triangular 10 tiles of Q K^T into registers.
    float pacc[3][2][4] = {};
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
      const int item = warp + (kNW * slot);
      if (item < 10) {
        const int mt = kMt[item];
        const int np = kNp[item];
        float acc[2][4] = {};
#pragma unroll
        for (int ks = 0; ks < kD / 16; ++ks) {
          const int ar = (16 * mt) + (lane % 8) + (((lane / 8) % 2) * 8);
          const int ac = (16 * ks) + ((lane / 16) * 8);
          const int br = (16 * np) + (lane % 8) + ((lane / 16) * 8);
          const int bc = (16 * ks) + (((lane / 8) % 2) * 8);
          std::uint32_t ah[4], al[4], bh[4], bl[4];
          Ldsm4(ah, &s.u.q.hi[ar][ac]);
          Ldsm4(al, &s.u.q.lo[ar][ac]);
          Ldsm4(bh, &s.k.hi[br][bc]);
          Ldsm4(bl, &s.k.lo[br][bc]);
          Mma3(acc[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
          Mma3(acc[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
          for (int e = 0; e < 4; ++e) pacc[slot][nt][e] = acc[nt][e];
        }
      }
    }

    // 2b. State contribution: O = S^T Q^T (16 value cols x 64 tokens per warp).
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
        Ldsm4(bh, &s.u.q.hi[row][col]);
        Ldsm4(bl, &s.u.q.lo[row][col]);
        Mma3(o[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
        Mma3(o[(2 * np) + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
      }
    }
    __syncthreads();  // s.u.q is dead; s.u.p can reuse its storage.

    // 3. Load V, scale by dt -> V~ (and scale O by exp(gc)), while writing P
    //    (lower-triangular exp(gc_i - gc_j) (q_i . k_j)) as BF16 pairs into s.u.p.
    float vt[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int tok = (8 * nt) + (2 * ti) + (e % 2);
        const int col = vb0 + vw + gi + ((e / 2) * 8);
        const float vv =
            tok < n ? __ldg(a.v + (static_cast<std::int64_t>(t0 + tok) * a.sv2) + (h * a.sv1) + col)
                    : 0.f;
        vt[nt][e] = vv * s.dt[tok];
        o[nt][e] *= expf(s.gc[tok]);
      }
    }

#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
      const int item = warp + (kNW * slot);
      if (item < 10) {
        const int mt = kMt[item];
        const int np = kNp[item];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
          for (int hi = 0; hi < 2; ++hi) {
            const int i = (16 * mt) + gi + (hi * 8);
            const int j = (16 * np) + (8 * nt) + (2 * ti);
            const float d0 = i == j ? 1.f : (i > j ? expf(s.gc[i] - s.gc[j]) : 0.f);
            const float d1 = i == j + 1 ? 1.f : (i > j + 1 ? expf(s.gc[i] - s.gc[j + 1]) : 0.f);
            const float p0 = i >= j ? pacc[slot][nt][2 * hi] * d0 : 0.f;
            const float p1 = i >= j + 1 ? pacc[slot][nt][(2 * hi) + 1] * d1 : 0.f;
            std::uint32_t ph = 0, pl = 0;
            Split(p0, p1, ph, pl);
            *reinterpret_cast<std::uint32_t*>(&s.u.p.hi[i][j]) = ph;
            *reinterpret_cast<std::uint32_t*>(&s.u.p.lo[i][j]) = pl;
          }
        }
      }
    }
    __syncthreads();  // s.u.p is ready.

    // 4. Intra-chunk output: O^T += V~^T P^T (upper-triangular np >= ks).
    {
      std::uint32_t avh[4][4], avl[4][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        Split(vt[nt][0], vt[nt][1], avh[nt / 2][(nt % 2) * 2], avl[nt / 2][(nt % 2) * 2]);
        Split(vt[nt][2], vt[nt][3], avh[nt / 2][((nt % 2) * 2) + 1],
              avl[nt / 2][((nt % 2) * 2) + 1]);
      }
#pragma unroll
      for (int ks = 0; ks < kC / 16; ++ks) {
#pragma unroll
        for (int np = ks; np < 4; ++np) {
          const int row = (16 * np) + (lane % 8) + ((lane / 16) * 8);
          const int col = (16 * ks) + (((lane / 8) % 2) * 8);
          std::uint32_t bh[4], bl[4];
          Ldsm4(bh, &s.u.p.hi[row][col]);
          Ldsm4(bl, &s.u.p.lo[row][col]);
          Mma3(o[2 * np], avh[ks], avl[ks], bh[0], bh[1], bl[0], bl[1]);
          Mma3(o[(2 * np) + 1], avh[ks], avl[ks], bh[2], bh[3], bl[2], bl[3]);
        }
      }
    }

    // Store output O^T to dst [sv, heads, tokens].
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int tok = (8 * nt) + (2 * ti) + (e % 2);
        const int col = vb0 + vw + gi + ((e / 2) * 8);
        if (tok < n) {
          a.dst[(static_cast<std::int64_t>(t0 + tok) * so) + (h * a.sv) + col] = o[nt][e];
        }
      }
    }

    // 5. State update: S^T = exp(gc_last) S^T + (V~^T o exp(gc_last - gc)) K.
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
      Split(vt[nt][0] * d0, vt[nt][1] * d1, auh[nt / 2][(nt % 2) * 2], aul[nt / 2][(nt % 2) * 2]);
      Split(vt[nt][2] * d0, vt[nt][3] * d1, auh[nt / 2][((nt % 2) * 2) + 1],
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

  // Write final state S^T [sv, 128] back to state_out.
  float* s1 = a.state_out + (static_cast<std::int64_t>(h) * kD * a.sv);
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int kk = (8 * nt) + (2 * ti);
    *reinterpret_cast<float2*>(s1 + (static_cast<std::int64_t>(vb0 + vw + gi) * kD) + kk) =
        make_float2(hs[nt][0], hs[nt][1]);
    *reinterpret_cast<float2*>(s1 + (static_cast<std::int64_t>(vb0 + vw + gi + 8) * kD) + kk) =
        make_float2(hs[nt][2], hs[nt][3]);
  }
}

bool RaisedSsmChunked() {
  static const bool raised = cudaFuncSetAttribute(SsmChunkedKernel,
                                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                  static_cast<int>(sizeof(SsmSmem))) == cudaSuccess;
  return raised;
}

}  // namespace

bool TryLaunchSsmScanChunked(void* stream, const float* q, const float* k, const float* v,
                             const float* g, const float* beta, const float* state_in, float* dst,
                             float* state_out, int heads, int qk_heads, int tokens, int sk, int sv,
                             int g_channels, std::int64_t sq1, std::int64_t sq2, std::int64_t sv1,
                             std::int64_t sv2, std::int64_t sg1, std::int64_t sg2, std::int64_t sb1,
                             std::int64_t sb2) {
  if (tokens < kC || sk != kD || sv <= 0 || sv % kBV != 0 || g_channels != 1) {
    return false;
  }
  if ((reinterpret_cast<std::uintptr_t>(q) % 16) != 0 ||
      (reinterpret_cast<std::uintptr_t>(k) % 16) != 0 ||
      (reinterpret_cast<std::uintptr_t>(state_in) % 8) != 0 ||
      (reinterpret_cast<std::uintptr_t>(state_out) % 8) != 0 || (sq1 % 4) != 0 ||
      (sq2 % 4) != 0) {
    return false;
  }
  if (!RaisedSsmChunked()) {
    (void)cudaGetLastError();
    return false;
  }
  const SsmChunkArgs args{.q = q,
                          .k = k,
                          .v = v,
                          .g = g,
                          .beta = beta,
                          .state_in = state_in,
                          .dst = dst,
                          .state_out = state_out,
                          .heads = heads,
                          .qk_heads = qk_heads,
                          .tokens = tokens,
                          .sv = sv,
                          .sq1 = sq1,
                          .sq2 = sq2,
                          .sv1 = sv1,
                          .sv2 = sv2,
                          .sg1 = sg1,
                          .sg2 = sg2,
                          .sb1 = sb1,
                          .sb2 = sb2};
  const dim3 grid(static_cast<unsigned>(heads), static_cast<unsigned>(sv / kBV));
  SsmChunkedKernel<<<grid, kThreads, sizeof(SsmSmem), static_cast<cudaStream_t>(stream)>>>(args);
  return true;
}

namespace {

constexpr std::size_t kOpParamsOffset = 32;

__device__ __forceinline__ float SiluF32(float x) { return x / (1.0f + expf(-x)); }

// ------------------------------------------------------------ SsmGateNorm

__global__ void SsmGateNormKernel(const float* __restrict__ y, const float* __restrict__ z,
                                  const float* __restrict__ w, float* __restrict__ dst, int d_inner,
                                  int groups, int rows, std::int64_t z_stride, float eps) {
  const int g = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int group_size = d_inner / groups;
  const float* w_grp = w + (static_cast<std::int64_t>(g) * group_size);
  const bool vec4 = (group_size % 4 == 0) && (group_size <= 1024) && (z_stride % 4 == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(y) | reinterpret_cast<std::uintptr_t>(z) |
                      reinterpret_cast<std::uintptr_t>(w) |
                      reinterpret_cast<std::uintptr_t>(dst)) %
                         16 ==
                     0);
  __shared__ float warp_sums[8];

  for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
    const float* y_row =
        y + (static_cast<std::int64_t>(r) * d_inner) + (static_cast<std::int64_t>(g) * group_size);
    const float* z_row =
        z + (static_cast<std::int64_t>(r) * z_stride) + (static_cast<std::int64_t>(g) * group_size);
    float* o_row = dst + (static_cast<std::int64_t>(r) * d_inner) +
                   (static_cast<std::int64_t>(g) * group_size);

    float sum_sq = 0.0f;
    if (vec4) {
      float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      const int idx4 = tid * 4;
      if (idx4 < group_size) {
        const float4 yv = *reinterpret_cast<const float4*>(y_row + idx4);
        const float4 zv = *reinterpret_cast<const float4*>(z_row + idx4);
        v4.x = yv.x * SiluF32(zv.x);
        v4.y = yv.y * SiluF32(zv.y);
        v4.z = yv.z * SiluF32(zv.z);
        v4.w = yv.w * SiluF32(zv.w);
        sum_sq = fmaf(v4.x, v4.x, fmaf(v4.y, v4.y, fmaf(v4.z, v4.z, v4.w * v4.w)));
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
      }
      if (lane == 0) warp_sums[warp] = sum_sq;
      __syncthreads();
      if (warp == 0) {
        float s = lane < 8 ? warp_sums[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
          s += __shfl_xor_sync(0xffffffffu, s, off);
        }
        if (lane == 0) warp_sums[0] = rsqrtf((s / static_cast<float>(group_size)) + eps);
      }
      __syncthreads();
      const float inv_rms = warp_sums[0];
      if (idx4 < group_size) {
        const float4 wv = *reinterpret_cast<const float4*>(w_grp + idx4);
        *reinterpret_cast<float4*>(o_row + idx4) =
            make_float4(v4.x * inv_rms * wv.x, v4.y * inv_rms * wv.y, v4.z * inv_rms * wv.z,
                        v4.w * inv_rms * wv.w);
      }
    } else if (group_size <= 1024) {
      float reg[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int i = tid + (k * 256);
        if (i < group_size) {
          const float v = y_row[i] * SiluF32(z_row[i]);
          reg[k] = v;
          sum_sq = fmaf(v, v, sum_sq);
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
      }
      if (lane == 0) warp_sums[warp] = sum_sq;
      __syncthreads();
      if (warp == 0) {
        float s = lane < 8 ? warp_sums[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
          s += __shfl_xor_sync(0xffffffffu, s, off);
        }
        if (lane == 0) warp_sums[0] = rsqrtf((s / static_cast<float>(group_size)) + eps);
      }
      __syncthreads();
      const float inv_rms = warp_sums[0];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int i = tid + (k * 256);
        if (i < group_size) {
          o_row[i] = reg[k] * inv_rms * w_grp[i];
        }
      }
    } else {
      for (int i = tid; i < group_size; i += 256) {
        const float v = y_row[i] * SiluF32(z_row[i]);
        sum_sq = fmaf(v, v, sum_sq);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
      }
      if (lane == 0) warp_sums[warp] = sum_sq;
      __syncthreads();
      if (warp == 0) {
        float s = lane < 8 ? warp_sums[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
          s += __shfl_xor_sync(0xffffffffu, s, off);
        }
        if (lane == 0) warp_sums[0] = rsqrtf((s / static_cast<float>(group_size)) + eps);
      }
      __syncthreads();
      const float inv_rms = warp_sums[0];
      for (int i = tid; i < group_size; i += 256) {
        const float v = y_row[i] * SiluF32(z_row[i]);
        o_row[i] = v * inv_rms * w_grp[i];
      }
    }
    __syncthreads();
  }
}

// ------------------------------------------------------------ SsmChunk (fused prefill)

struct SsmFusedSmem {
  Pair k;
  union {
    Pair q;
    TilePair p;
  } u;
  float x[kC][kBV + 4];
  float gc[kC];
  float dt[kC];
  // 3-tap sliding history across chunks for B (0..127), C (128..255), X (256..319),
  // kept in shared memory so the MMA loop uses zero extra registers.
  float hbuf[3][(kD * 2) + kBV];
};

struct SsmFusedChunkArgs {
  const float* xbc;
  const float* history;
  const float* conv_w;
  const float* conv_bias;
  const float* gate;
  const float* dt;
  const float* state_in;
  const float* d_head;
  float* dst;
  float* state_out;
  int heads;
  int qk_heads;
  int tokens;
  int sv;
  int d_inner;
  int conv_ch;
  std::int64_t xbc_stride;
  std::int64_t sg1, sg2, sb1, sb2;
};

__global__ void __launch_bounds__(kThreads, 1) SsmChunkedFusedKernel(const SsmFusedChunkArgs a) {
  extern __shared__ __align__(16) unsigned char raw[];
  SsmFusedSmem& s = *reinterpret_cast<SsmFusedSmem*>(raw);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int gi = lane / 4;
  const int ti = lane % 4;
  const int h = static_cast<int>(blockIdx.x);
  const int vb0 = static_cast<int>(blockIdx.y) * kBV;
  const int hq = h / (a.heads / a.qk_heads);
  const int vw = 16 * warp;

  constexpr int kMt[10] = {0, 1, 1, 2, 2, 2, 3, 3, 3, 3};
  constexpr int kNp[10] = {0, 0, 1, 0, 1, 2, 0, 1, 2, 3};

  // Seed 3-tap histories in shared memory (zero registers live across chunks).
  {
    const int ch_b = a.d_inner + (hq * kD) + tid;
    const int ch_c = a.d_inner + (a.qk_heads * kD) + (hq * kD) + tid;
    s.hbuf[0][tid] = a.history[(static_cast<std::int64_t>(ch_b) * 3) + 0];
    s.hbuf[1][tid] = a.history[(static_cast<std::int64_t>(ch_b) * 3) + 1];
    s.hbuf[2][tid] = a.history[(static_cast<std::int64_t>(ch_b) * 3) + 2];
    s.hbuf[0][kD + tid] = a.history[(static_cast<std::int64_t>(ch_c) * 3) + 0];
    s.hbuf[1][kD + tid] = a.history[(static_cast<std::int64_t>(ch_c) * 3) + 1];
    s.hbuf[2][kD + tid] = a.history[(static_cast<std::int64_t>(ch_c) * 3) + 2];
    if (tid < kBV) {
      const int ch_x = (h * a.sv) + vb0 + tid;
      s.hbuf[0][(2 * kD) + tid] = a.history[(static_cast<std::int64_t>(ch_x) * 3) + 0];
      s.hbuf[1][(2 * kD) + tid] = a.history[(static_cast<std::int64_t>(ch_x) * 3) + 1];
      s.hbuf[2][(2 * kD) + tid] = a.history[(static_cast<std::int64_t>(ch_x) * 3) + 2];
    }
  }

  // Load state S^T [sv, 128] for this warp's 16 value rows into registers.
  float hs[16][4];
  {
    const float* s0 = a.state_in + (static_cast<std::int64_t>(h) * kD * a.sv);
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

  const std::int64_t so = static_cast<std::int64_t>(a.heads) * a.sv;
  const int chunks = static_cast<int>((static_cast<std::int64_t>(a.tokens) + kC - 1) / kC);

  for (int c = 0; c < chunks; ++c) {
    const int t0 = c * kC;
    const int n = min(kC, a.tokens - t0);

    // 1. Scoped causal 4-tap conv + bias + SiLU for B (K), C (Q), and X (V).
    //    All conv weights and sliding-window registers die before the MMA loop.
    {
      const int ch_b = a.d_inner + (hq * kD) + tid;
      const int ch_c = a.d_inner + (a.qk_heads * kD) + (hq * kD) + tid;
      const float4 wb = __ldg(reinterpret_cast<const float4*>(a.conv_w) + ch_b);
      const float bb = a.conv_bias != nullptr ? __ldg(a.conv_bias + ch_b) : 0.0f;
      float hb0 = s.hbuf[0][tid];
      float hb1 = s.hbuf[1][tid];
      float hb2 = s.hbuf[2][tid];

      const float4 wc = __ldg(reinterpret_cast<const float4*>(a.conv_w) + ch_c);
      const float bc = a.conv_bias != nullptr ? __ldg(a.conv_bias + ch_c) : 0.0f;
      float hc0 = s.hbuf[0][kD + tid];
      float hc1 = s.hbuf[1][kD + tid];
      float hc2 = s.hbuf[2][kD + tid];

      const int ch_x = (h * a.sv) + vb0 + (tid < kBV ? tid : 0);
      float4 wx = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float bx = 0.0f;
      float hx0 = 0.0f, hx1 = 0.0f, hx2 = 0.0f;
      if (tid < kBV) {
        wx = __ldg(reinterpret_cast<const float4*>(a.conv_w) + ch_x);
        bx = a.conv_bias != nullptr ? __ldg(a.conv_bias + ch_x) : 0.0f;
        hx0 = s.hbuf[0][(2 * kD) + tid];
        hx1 = s.hbuf[1][(2 * kD) + tid];
        hx2 = s.hbuf[2][(2 * kD) + tid];
      }

      for (int tok = 0; tok < kC; tok += 4) {
        float xb[4] = {};
        float xc[4] = {};
        float xx[4] = {};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          if (tok + u < n) {
            const std::int64_t row_off = static_cast<std::int64_t>(t0 + tok + u) * a.xbc_stride;
            xb[u] = __ldg(a.xbc + row_off + ch_b);
            xc[u] = __ldg(a.xbc + row_off + ch_c);
            if (tid < kBV) xx[u] = __ldg(a.xbc + row_off + ch_x);
          }
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          float vb = 0.0f;
          float vc = 0.0f;
          if (tok + u < n) {
            const float rb =
                fmaf(wb.w, xb[u], fmaf(wb.z, hb2, fmaf(wb.y, hb1, fmaf(wb.x, hb0, bb))));
            vb = SiluF32(rb);
            hb0 = hb1;
            hb1 = hb2;
            hb2 = xb[u];

            const float rc =
                fmaf(wc.w, xc[u], fmaf(wc.z, hc2, fmaf(wc.y, hc1, fmaf(wc.x, hc0, bc))));
            vc = SiluF32(rc);
            hc0 = hc1;
            hc1 = hc2;
            hc2 = xc[u];

            if (tid < kBV) {
              const float rx =
                  fmaf(wx.w, xx[u], fmaf(wx.z, hx2, fmaf(wx.y, hx1, fmaf(wx.x, hx0, bx))));
              s.x[tok + u][tid] = SiluF32(rx);
              hx0 = hx1;
              hx1 = hx2;
              hx2 = xx[u];
            }
          } else if (tid < kBV) {
            s.x[tok + u][tid] = 0.0f;
          }
          const float vb_other = __shfl_xor_sync(0xffffffffu, vb, 1);
          const float vc_other = __shfl_xor_sync(0xffffffffu, vc, 1);
          if ((tid & 1) == 0) {
            std::uint32_t kh = 0, kl = 0, qh = 0, ql = 0;
            Split(vb, vb_other, kh, kl);
            Split(vc, vc_other, qh, ql);
            *reinterpret_cast<std::uint32_t*>(&s.k.hi[tok + u][tid]) = kh;
            *reinterpret_cast<std::uint32_t*>(&s.k.lo[tok + u][tid]) = kl;
            *reinterpret_cast<std::uint32_t*>(&s.u.q.hi[tok + u][tid]) = qh;
            *reinterpret_cast<std::uint32_t*>(&s.u.q.lo[tok + u][tid]) = ql;
          }
        }
      }
      s.hbuf[0][tid] = hb0;
      s.hbuf[1][tid] = hb1;
      s.hbuf[2][tid] = hb2;
      s.hbuf[0][kD + tid] = hc0;
      s.hbuf[1][kD + tid] = hc1;
      s.hbuf[2][kD + tid] = hc2;
      if (tid < kBV) {
        s.hbuf[0][(2 * kD) + tid] = hx0;
        s.hbuf[1][(2 * kD) + tid] = hx1;
        s.hbuf[2][(2 * kD) + tid] = hx2;
      }
    }

    // Prefetch next chunk's xbc rows into L2.
    if (c + 1 < chunks) {
      const int t1 = t0 + kC;
      const int n1 = min(kC, a.tokens - t1);
      const int base_b = a.d_inner + (hq * kD);
      const int base_c = a.d_inner + (a.qk_heads * kD) + (hq * kD);
      const int base_x = (h * a.sv) + vb0;
      for (int i = tid; i < n1 * 10; i += kThreads) {
        const int tok = i / 10;
        const int part = i % 10;
        const std::int64_t off = static_cast<std::int64_t>(t1 + tok) * a.xbc_stride;
        const float* base = part < 4   ? a.xbc + off + base_b + (part * 32)
                            : part < 8 ? a.xbc + off + base_c + ((part - 4) * 32)
                                       : a.xbc + off + base_x + ((part - 8) * 32);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(base));
      }
    }

    // Warp 0 computes inclusive prefix sum of g and loads dt.
    if (warp == 0) {
      float g0 = 0.f, g1 = 0.f, b0 = 0.f, b1 = 0.f;
      const int i0 = 2 * lane;
      if (i0 < n) {
        g0 = a.gate[(static_cast<std::int64_t>(t0 + i0) * a.sg2) + (h * a.sg1)];
        b0 = a.dt[(static_cast<std::int64_t>(t0 + i0) * a.sb2) + (h * a.sb1)];
      }
      if (i0 + 1 < n) {
        g1 = a.gate[(static_cast<std::int64_t>(t0 + i0 + 1) * a.sg2) + (h * a.sg1)];
        b1 = a.dt[(static_cast<std::int64_t>(t0 + i0 + 1) * a.sb2) + (h * a.sb1)];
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
      s.dt[i0] = b0;
      s.dt[i0 + 1] = b1;
    }
    __syncthreads();

    // 2a. Compute lower-triangular 10 tiles of Q K^T into registers.
    float pacc[3][2][4] = {};
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
      const int item = warp + (kNW * slot);
      if (item < 10) {
        const int mt = kMt[item];
        const int np = kNp[item];
        float acc[2][4] = {};
#pragma unroll
        for (int ks = 0; ks < kD / 16; ++ks) {
          const int ar = (16 * mt) + (lane % 8) + (((lane / 8) % 2) * 8);
          const int ac = (16 * ks) + ((lane / 16) * 8);
          const int br = (16 * np) + (lane % 8) + ((lane / 16) * 8);
          const int bc = (16 * ks) + (((lane / 8) % 2) * 8);
          std::uint32_t ah[4], al[4], bh[4], bl[4];
          Ldsm4(ah, &s.u.q.hi[ar][ac]);
          Ldsm4(al, &s.u.q.lo[ar][ac]);
          Ldsm4(bh, &s.k.hi[br][bc]);
          Ldsm4(bl, &s.k.lo[br][bc]);
          Mma3(acc[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
          Mma3(acc[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
          for (int e = 0; e < 4; ++e) pacc[slot][nt][e] = acc[nt][e];
        }
      }
    }

    // 2b. State contribution: O = S^T Q^T.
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
        Ldsm4(bh, &s.u.q.hi[row][col]);
        Ldsm4(bl, &s.u.q.lo[row][col]);
        Mma3(o[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
        Mma3(o[(2 * np) + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
      }
    }
    __syncthreads();

    // 3. Read V from shared memory s.x, scale by dt -> V~, scale O by exp(gc), write P.
    float vt[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int tok = (8 * nt) + (2 * ti) + (e % 2);
        const int lcol = vw + gi + ((e / 2) * 8);
        vt[nt][e] = s.x[tok][lcol] * s.dt[tok];
        o[nt][e] *= expf(s.gc[tok]);
      }
    }

#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
      const int item = warp + (kNW * slot);
      if (item < 10) {
        const int mt = kMt[item];
        const int np = kNp[item];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
          for (int hi = 0; hi < 2; ++hi) {
            const int i = (16 * mt) + gi + (hi * 8);
            const int j = (16 * np) + (8 * nt) + (2 * ti);
            const float d0 = i == j ? 1.f : (i > j ? expf(s.gc[i] - s.gc[j]) : 0.f);
            const float d1 = i == j + 1 ? 1.f : (i > j + 1 ? expf(s.gc[i] - s.gc[j + 1]) : 0.f);
            const float p0 = i >= j ? pacc[slot][nt][2 * hi] * d0 : 0.f;
            const float p1 = i >= j + 1 ? pacc[slot][nt][(2 * hi) + 1] * d1 : 0.f;
            std::uint32_t ph = 0, pl = 0;
            Split(p0, p1, ph, pl);
            *reinterpret_cast<std::uint32_t*>(&s.u.p.hi[i][j]) = ph;
            *reinterpret_cast<std::uint32_t*>(&s.u.p.lo[i][j]) = pl;
          }
        }
      }
    }
    __syncthreads();

    // 4. Intra-chunk output: O^T += V~^T P^T.
    {
      std::uint32_t avh[4][4], avl[4][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        Split(vt[nt][0], vt[nt][1], avh[nt / 2][(nt % 2) * 2], avl[nt / 2][(nt % 2) * 2]);
        Split(vt[nt][2], vt[nt][3], avh[nt / 2][((nt % 2) * 2) + 1],
              avl[nt / 2][((nt % 2) * 2) + 1]);
      }
#pragma unroll
      for (int ks = 0; ks < kC / 16; ++ks) {
#pragma unroll
        for (int np = ks; np < 4; ++np) {
          const int row = (16 * np) + (lane % 8) + ((lane / 16) * 8);
          const int col = (16 * ks) + (((lane / 8) % 2) * 8);
          std::uint32_t bh[4], bl[4];
          Ldsm4(bh, &s.u.p.hi[row][col]);
          Ldsm4(bl, &s.u.p.lo[row][col]);
          Mma3(o[2 * np], avh[ks], avl[ks], bh[0], bh[1], bl[0], bl[1]);
          Mma3(o[(2 * np) + 1], avh[ks], avl[ks], bh[2], bh[3], bl[2], bl[3]);
        }
      }
    }

    // Store output O^T + X * d_head to dst [sv, heads, tokens].
    const float d_val = __ldg(a.d_head + h);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int tok = (8 * nt) + (2 * ti) + (e % 2);
        const int lcol = vw + gi + ((e / 2) * 8);
        if (tok < n) {
          a.dst[(static_cast<std::int64_t>(t0 + tok) * so) + (h * a.sv) + vb0 + lcol] =
              fmaf(s.x[tok][lcol], d_val, o[nt][e]);
        }
      }
    }

    // 5. State update: S^T = exp(gc_last) S^T + (V~^T o exp(gc_last - gc)) K.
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
      Split(vt[nt][0] * d0, vt[nt][1] * d1, auh[nt / 2][(nt % 2) * 2], aul[nt / 2][(nt % 2) * 2]);
      Split(vt[nt][2] * d0, vt[nt][3] * d1, auh[nt / 2][((nt % 2) * 2) + 1],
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

  float* s1 = a.state_out + (static_cast<std::int64_t>(h) * kD * a.sv);
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int kk = (8 * nt) + (2 * ti);
    *reinterpret_cast<float2*>(s1 + (static_cast<std::int64_t>(vb0 + vw + gi) * kD) + kk) =
        make_float2(hs[nt][0], hs[nt][1]);
    *reinterpret_cast<float2*>(s1 + (static_cast<std::int64_t>(vb0 + vw + gi + 8) * kD) + kk) =
        make_float2(hs[nt][2], hs[nt][3]);
  }
}

bool RaisedSsmChunkedFused() {
  static const bool raised =
      cudaFuncSetAttribute(SsmChunkedFusedKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(sizeof(SsmFusedSmem))) == cudaSuccess;
  return raised;
}

// ------------------------------------------------------------ SsmOwnersConv

struct SsmOwnersConvArgs {
  const float* xbc;
  const float* conv_w;
  const float* conv_bias;
  float* dst;
  float* histories[kSsmOwnersMax];
  int owners;
  int rows_per_owner;
  int conv_ch;
  std::int64_t xbc_stride;
};

__global__ void SsmOwnersConvKernel(const SsmOwnersConvArgs a) {
  const int ch = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  const int o = static_cast<int>(blockIdx.y);
  if (ch >= a.conv_ch || o >= a.owners) return;

  const float w0 = a.conv_w[(static_cast<std::int64_t>(ch) * 4) + 0];
  const float w1 = a.conv_w[(static_cast<std::int64_t>(ch) * 4) + 1];
  const float w2 = a.conv_w[(static_cast<std::int64_t>(ch) * 4) + 2];
  const float w3 = a.conv_w[(static_cast<std::int64_t>(ch) * 4) + 3];
  const float bias = a.conv_bias != nullptr ? a.conv_bias[ch] : 0.0f;

  float* hist = a.histories[o] + (static_cast<std::int64_t>(ch) * 3);
  float h0 = hist[0];
  float h1 = hist[1];
  float h2 = hist[2];

  const int base_tok = o * a.rows_per_owner;
  for (int t = 0; t < a.rows_per_owner; ++t) {
    const int tok = base_tok + t;
    const float x = a.xbc[(static_cast<std::int64_t>(tok) * a.xbc_stride) + ch];
    const float r = fmaf(w3, x, fmaf(w2, h2, fmaf(w1, h1, fmaf(w0, h0, bias))));
    a.dst[(static_cast<std::int64_t>(tok) * a.conv_ch) + ch] = SiluF32(r);
    h0 = h1;
    h1 = h2;
    h2 = x;
  }
  hist[0] = h0;
  hist[1] = h1;
  hist[2] = h2;
}

// ------------------------------------------------------------ SsmOwnersScan

struct SsmOwnersScanArgs {
  const float* conv;
  const float* gate;
  const float* dt;
  const float* d_head;
  float* dst;
  float* states[kSsmOwnersMax];
  int owners;
  int rows_per_owner;
  int heads;
  int qk_heads;
  int sv;
  int sk;
  int d_inner;
  int conv_ch;
  std::int64_t sg1, sg2, sb1, sb2;
};

__global__ void SsmOwnersScanKernel(const SsmOwnersScanArgs a) {
  const int h = static_cast<int>(blockIdx.x);
  const int warp = static_cast<int>(threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int col = (static_cast<int>(blockIdx.y) * 8) + warp;
  const int o = static_cast<int>(blockIdx.z);
  if (col >= a.sv || h >= a.heads || o >= a.owners) return;

  const int hq = h / (a.heads / a.qk_heads);
  const float d_val = a.d_head[h];
  float* state_ptr =
      a.states[o] + ((static_cast<std::int64_t>(h) * a.sv) + col) * a.sk;
  const int base_tok = o * a.rows_per_owner;

  if (a.sk == 128 && (a.d_inner % 4) == 0 &&
      ((reinterpret_cast<std::uintptr_t>(a.conv) |
        reinterpret_cast<std::uintptr_t>(state_ptr)) %
       16) == 0) {
    float4 st = *reinterpret_cast<const float4*>(state_ptr + (lane * 4));
    for (int t = 0; t < a.rows_per_owner; ++t) {
      const int tok = base_tok + t;
      const float* conv_row = a.conv + (static_cast<std::int64_t>(tok) * a.conv_ch);
      const float x_val = conv_row[(h * a.sv) + col];
      const float4 bv = *reinterpret_cast<const float4*>(
          conv_row + a.d_inner + (hq * 128) + (lane * 4));
      const float4 cv = *reinterpret_cast<const float4*>(
          conv_row + a.d_inner + (a.qk_heads * 128) + (hq * 128) + (lane * 4));
      const float decay = expf(a.gate[(static_cast<std::int64_t>(tok) * a.sg2) + (h * a.sg1)]);
      const float dtx = a.dt[(static_cast<std::int64_t>(tok) * a.sb2) + (h * a.sb1)] * x_val;
      st.x = fmaf(bv.x, dtx, st.x * decay);
      st.y = fmaf(bv.y, dtx, st.y * decay);
      st.z = fmaf(bv.z, dtx, st.z * decay);
      st.w = fmaf(bv.w, dtx, st.w * decay);
      float acc = fmaf(st.x, cv.x, fmaf(st.y, cv.y, fmaf(st.z, cv.z, st.w * cv.w)));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
      }
      if (lane == 0) {
        a.dst[(static_cast<std::int64_t>(tok) * a.d_inner) + (h * a.sv) + col] =
            fmaf(x_val, d_val, acc);
      }
    }
    *reinterpret_cast<float4*>(state_ptr + (lane * 4)) = st;
    return;
  }

  for (int t = 0; t < a.rows_per_owner; ++t) {
    const int tok = base_tok + t;
    const float* conv_row = a.conv + (static_cast<std::int64_t>(tok) * a.conv_ch);
    const float x_val = conv_row[(h * a.sv) + col];
    const float* b_row = conv_row + a.d_inner + (hq * a.sk);
    const float* c_row = conv_row + a.d_inner + (a.qk_heads * a.sk) + (hq * a.sk);
    const float decay = expf(a.gate[(static_cast<std::int64_t>(tok) * a.sg2) + (h * a.sg1)]);
    const float dtx = a.dt[(static_cast<std::int64_t>(tok) * a.sb2) + (h * a.sb1)] * x_val;
    float acc = 0.0f;
    for (int i = lane; i < a.sk; i += 32) {
      const float s_new = fmaf(b_row[i], dtx, state_ptr[i] * decay);
      state_ptr[i] = s_new;
      acc = fmaf(s_new, c_row[i], acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
      a.dst[(static_cast<std::int64_t>(tok) * a.d_inner) + (h * a.sv) + col] =
          fmaf(x_val, d_val, acc);
    }
  }
}

}  // namespace

std::expected<void, KernelFailure> RunSsmGateNorm(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSsmGateNorm(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* y = node->src[0];
    const ggml_tensor* z = node->src[1];
    const ggml_tensor* w = node->src[2];
    const int groups = static_cast<int>(LlmpOpInt(node, 0));
    float eps = 0.0f;
    std::memcpy(&eps, reinterpret_cast<const char*>(node->op_params) + kOpParamsOffset + 4,
                sizeof(eps));
    const int d_inner = static_cast<int>(y->ne[0]);
    const int rows = static_cast<int>(y->ne[1]);
    const std::int64_t z_stride = static_cast<std::int64_t>(z->nb[1] / sizeof(float));
    const dim3 grid(static_cast<unsigned>(groups), static_cast<unsigned>(min(rows, 65535)));
    SsmGateNormKernel<<<grid, 256, 0, context.stream()>>>(
        static_cast<const float*>(y->data), static_cast<const float*>(z->data),
        static_cast<const float*>(w->data), static_cast<float*>(node->data), d_inner, groups, rows,
        z_stride, eps);
  });
}

std::expected<void, KernelFailure> RunSsmChunk(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSsmChunk(node); !checked) {
    return checked;
  }
  if (!RaisedSsmChunkedFused()) {
    (void)cudaGetLastError();
    return std::unexpected(KernelFailure{
        .error = KernelError::kUnknown,
        .detail = "llmp.ssm.chunk exceeds device dynamic shared memory",
    });
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const int heads = static_cast<int>(LlmpOpInt(node, 0));
    const int head_dim = static_cast<int>(LlmpOpInt(node, 1));
    const int groups = static_cast<int>(LlmpOpInt(node, 3));
    const int has_bias = static_cast<int>(LlmpOpInt(node, 4));
    const ggml_tensor* xbc = node->src[0];
    const ggml_tensor* hist = node->src[1];
    const ggml_tensor* conv_w = node->src[2];
    const ggml_tensor* gate = node->src[3];
    const ggml_tensor* dt = node->src[4];
    const ggml_tensor* state = node->src[5];
    const ggml_tensor* d_head = node->src[6];
    const ggml_tensor* conv_bias = has_bias != 0 ? node->src[7] : nullptr;
    const int tokens = static_cast<int>(xbc->ne[1]);
    const int d_inner = heads * head_dim;
    auto* dst = static_cast<float*>(node->data);
    const SsmFusedChunkArgs args{
        .xbc = static_cast<const float*>(xbc->data),
        .history = static_cast<const float*>(hist->data),
        .conv_w = static_cast<const float*>(conv_w->data),
        .conv_bias = conv_bias != nullptr ? static_cast<const float*>(conv_bias->data) : nullptr,
        .gate = static_cast<const float*>(gate->data),
        .dt = static_cast<const float*>(dt->data),
        .state_in = static_cast<const float*>(state->data),
        .d_head = static_cast<const float*>(d_head->data),
        .dst = dst,
        .state_out = dst + (static_cast<std::int64_t>(d_inner) * tokens),
        .heads = heads,
        .qk_heads = groups,
        .tokens = tokens,
        .sv = head_dim,
        .d_inner = d_inner,
        .conv_ch = static_cast<int>(xbc->ne[0]),
        .xbc_stride = static_cast<std::int64_t>(xbc->nb[1] / sizeof(float)),
        .sg1 = static_cast<std::int64_t>(gate->nb[1] / sizeof(float)),
        .sg2 = static_cast<std::int64_t>(gate->nb[2] / sizeof(float)),
        .sb1 = static_cast<std::int64_t>(dt->nb[1] / sizeof(float)),
        .sb2 = static_cast<std::int64_t>(dt->nb[2] / sizeof(float)),
    };
    const dim3 grid(static_cast<unsigned>(heads), static_cast<unsigned>(head_dim / kBV));
    SsmChunkedFusedKernel<<<grid, kThreads, sizeof(SsmFusedSmem), context.stream()>>>(args);
  });
}

std::expected<void, KernelFailure> RunSsmOwnersConv(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSsmOwnersConv(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const int owners = static_cast<int>(LlmpOpInt(node, 0));
    const int has_bias = static_cast<int>(LlmpOpInt(node, 1));
    const ggml_tensor* xbc = node->src[0];
    const ggml_tensor* conv_w = node->src[1];
    const ggml_tensor* conv_bias = has_bias != 0 ? node->src[2 + owners] : nullptr;
    SsmOwnersConvArgs args{};
    args.xbc = static_cast<const float*>(xbc->data);
    args.conv_w = static_cast<const float*>(conv_w->data);
    args.conv_bias = conv_bias != nullptr ? static_cast<const float*>(conv_bias->data) : nullptr;
    args.dst = static_cast<float*>(node->data);
    for (int o = 0; o < owners; ++o) {
      args.histories[o] = static_cast<float*>(node->src[2 + o]->data);
    }
    args.owners = owners;
    args.rows_per_owner = static_cast<int>(xbc->ne[1]) / owners;
    args.conv_ch = static_cast<int>(xbc->ne[0]);
    args.xbc_stride = static_cast<std::int64_t>(xbc->nb[1] / sizeof(float));
    const dim3 grid(static_cast<unsigned>((args.conv_ch + 255) / 256),
                    static_cast<unsigned>(owners));
    SsmOwnersConvKernel<<<grid, 256, 0, context.stream()>>>(args);
  });
}

std::expected<void, KernelFailure> RunSsmOwnersScan(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSsmOwnersScan(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const int owners = static_cast<int>(LlmpOpInt(node, 0));
    const int heads = static_cast<int>(LlmpOpInt(node, 1));
    const int head_dim = static_cast<int>(LlmpOpInt(node, 2));
    const int state_size = static_cast<int>(LlmpOpInt(node, 3));
    const int groups = static_cast<int>(LlmpOpInt(node, 4));
    const ggml_tensor* conv = node->src[0];
    const ggml_tensor* gate = node->src[1];
    const ggml_tensor* dt = node->src[2];
    const ggml_tensor* d_head = node->src[3];
    SsmOwnersScanArgs args{};
    args.conv = static_cast<const float*>(conv->data);
    args.gate = static_cast<const float*>(gate->data);
    args.dt = static_cast<const float*>(dt->data);
    args.d_head = static_cast<const float*>(d_head->data);
    args.dst = static_cast<float*>(node->data);
    for (int o = 0; o < owners; ++o) {
      args.states[o] = static_cast<float*>(node->src[4 + o]->data);
    }
    args.owners = owners;
    args.rows_per_owner = static_cast<int>(conv->ne[1]) / owners;
    args.heads = heads;
    args.qk_heads = groups;
    args.sv = head_dim;
    args.sk = state_size;
    args.d_inner = heads * head_dim;
    args.conv_ch = static_cast<int>(conv->ne[0]);
    args.sg1 = static_cast<std::int64_t>(gate->nb[1] / sizeof(float));
    args.sg2 = static_cast<std::int64_t>(gate->nb[2] / sizeof(float));
    args.sb1 = static_cast<std::int64_t>(dt->nb[1] / sizeof(float));
    args.sb2 = static_cast<std::int64_t>(dt->nb[2] / sizeof(float));
    const dim3 grid(static_cast<unsigned>(heads), static_cast<unsigned>((head_dim + 7) / 8),
                    static_cast<unsigned>(owners));
    SsmOwnersScanKernel<<<grid, 256, 0, context.stream()>>>(args);
  });
}

}  // namespace llmp::kernels::ggml
