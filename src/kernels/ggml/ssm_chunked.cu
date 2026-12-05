// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Chunked Tensor Core Mamba2 SSD scan (llmp.ssm.scan prefill):
//   S_t = exp(g_t) S_{t-1} + k_t (beta_t v_t)^T
//   o_t = S_t^T q_t
// over chunks of 64 tokens with state_size sk = 128 and any head_dim sv > 0
// (scalar log decay g_channels = 1). Within a chunk with cumulative log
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
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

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

  // Load state S^T [sv, 128] for this warp's 16 value rows into registers.
  float hs[16][4];
  {
    const float* s0 = a.state_in + (static_cast<std::int64_t>(h) * kD * a.sv);
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int kk = (8 * nt) + (2 * ti);
      const float2 lo =
          (vb0 + vw + gi < a.sv)
              ? *reinterpret_cast<const float2*>(
                    s0 + (static_cast<std::int64_t>(vb0 + vw + gi) * kD) + kk)
              : make_float2(0.f, 0.f);
      const float2 hi =
          (vb0 + vw + gi + 8 < a.sv)
              ? *reinterpret_cast<const float2*>(
                    s0 + (static_cast<std::int64_t>(vb0 + vw + gi + 8) * kD) + kk)
              : make_float2(0.f, 0.f);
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
        if (part < 8 || (vb0 + ((part - 8) * 32)) < a.sv) {
          const float* base = part < 4   ? a.k + (static_cast<std::int64_t>(t1 + tok) * a.sq2) +
                                               (hq * a.sq1) + (part * 32)
                              : part < 8 ? a.q + (static_cast<std::int64_t>(t1 + tok) * a.sq2) +
                                               (hq * a.sq1) + ((part - 4) * 32)
                                         : a.v + (static_cast<std::int64_t>(t1 + tok) * a.sv2) +
                                               (h * a.sv1) + vb0 + ((part - 8) * 32);
          asm volatile("prefetch.global.L2 [%0];" ::"l"(base));
        }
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
        const int mt = TileMt(item);
        const int np = TileNp(item);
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
            (tok < n && col < a.sv)
                ? __ldg(a.v + (static_cast<std::int64_t>(t0 + tok) * a.sv2) + (h * a.sv1) + col)
                : 0.f;
        vt[nt][e] = vv * s.dt[tok];
        o[nt][e] *= expf(s.gc[tok]);
      }
    }

#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
      const int item = warp + (kNW * slot);
      if (item < 10) {
        const int mt = TileMt(item);
        const int np = TileNp(item);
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
        if (tok < n && col < a.sv) {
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
    if (vb0 + vw + gi < a.sv) {
      *reinterpret_cast<float2*>(s1 + (static_cast<std::int64_t>(vb0 + vw + gi) * kD) + kk) =
          make_float2(hs[nt][0], hs[nt][1]);
    }
    if (vb0 + vw + gi + 8 < a.sv) {
      *reinterpret_cast<float2*>(s1 + (static_cast<std::int64_t>(vb0 + vw + gi + 8) * kD) + kk) =
          make_float2(hs[nt][2], hs[nt][3]);
    }
  }
}

bool RaisedSsmChunked() {
  static const bool raised =
      cudaFuncSetAttribute(SsmChunkedKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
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
  if (tokens < kC || sk != kD || sv <= 0 || g_channels != 1) {
    return false;
  }
  if ((reinterpret_cast<std::uintptr_t>(q) % 16) != 0 ||
      (reinterpret_cast<std::uintptr_t>(k) % 16) != 0 ||
      (reinterpret_cast<std::uintptr_t>(state_in) % 8) != 0 ||
      (reinterpret_cast<std::uintptr_t>(state_out) % 8) != 0 || (sq1 % 4) != 0 || (sq2 % 4) != 0) {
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
  const dim3 grid(static_cast<unsigned>(heads), static_cast<unsigned>((sv + kBV - 1) / kBV));
  SsmChunkedKernel<<<grid, kThreads, sizeof(SsmSmem), static_cast<cudaStream_t>(stream)>>>(args);
  return true;
}

namespace {

constexpr std::size_t kOpParamsOffset = 32;

__device__ __forceinline__ float SiluF32(float x) { return x / (1.0f + expf(-x)); }

// Exact F32 dt-gate math matching Add(dt_raw, dt_bias) -> Softplus -> Clamp -> Mul(..., A)
// (unary.cu op_softplus: x > 20.0f ? x : log1pf(expf(x))).
__device__ __forceinline__ void EvalFusedDt(float dt_raw, float dt_bias, float a_head,
                                            bool has_dt_clamp, float dt_min, float dt_max,
                                            float& dt_out, float& gate_out) {
  const float x = __fadd_rn(dt_raw, dt_bias);
  float dt = x > 20.0f ? x : log1pf(expf(x));
  if (has_dt_clamp) {
    dt = fminf(fmaxf(dt, dt_min), dt_max);
  }
  dt_out = dt;
  gate_out = __fmul_rn(dt, a_head);
}

__device__ __forceinline__ std::uint64_t CreateEvictFirstPolicy() {
  std::uint64_t policy = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
#endif
  return policy;
}

__device__ __forceinline__ float4 LoadStateV4EvictFirstPolicy(const float* p,
                                                              std::uint64_t policy) {
  float4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("ld.global.cs.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p), "l"(policy));
#else
  (void)policy;
  v = __ldcs(reinterpret_cast<const float4*>(p));
#endif
  return v;
}

__device__ __forceinline__ void StoreStateV4StreamingPolicy(float* p, float4 v,
                                                            std::uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("st.global.cs.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;\n"
               :
               : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(policy));
#else
  (void)policy;
  __stcs(reinterpret_cast<float4*>(p), v);
#endif
}

__device__ __forceinline__ float4 LoadStateV4EvictFirst(const float* p) {
  return LoadStateV4EvictFirstPolicy(p, CreateEvictFirstPolicy());
}

__device__ __forceinline__ void StoreStateV4Streaming(float* p, float4 v) {
  StoreStateV4StreamingPolicy(p, v, CreateEvictFirstPolicy());
}

// Symmetric 16-bit 128-element block for Mamba2 recurrent state (Q16_0):
// 1 FP32 scale (absmax / 32767) + 128 signed 16-bit codes (260 B/row, 4-byte
// aligned on every row; never use 8/16-byte vector ops across odd rows).
struct alignas(4) SsmBlockQ16_0 {
  float scale;
  std::int16_t qs[128];
};
static_assert(sizeof(SsmBlockQ16_0) == kQ16_0BlockBytes);

__device__ __forceinline__ std::uint32_t LoadU32EvictFirstPolicy(const std::uint32_t* p,
                                                                 std::uint64_t policy) {
  std::uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("ld.global.cs.L2::cache_hint.u32 %0, [%1], %2;\n"
               : "=r"(v)
               : "l"(p), "l"(policy));
#else
  (void)policy;
  v = __ldcs(p);
#endif
  return v;
}

__device__ __forceinline__ void StoreU32StreamingPolicy(std::uint32_t* p, std::uint32_t v,
                                                        std::uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("st.global.cs.L2::cache_hint.u32 [%0], %1, %2;\n"
               :
               : "l"(p), "r"(v), "l"(policy));
#else
  (void)policy;
  __stcs(p, v);
#endif
}

__device__ __forceinline__ float LoadF32EvictFirstPolicy(const float* p, std::uint64_t policy) {
  float v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("ld.global.cs.L2::cache_hint.f32 %0, [%1], %2;\n"
               : "=f"(v)
               : "l"(p), "l"(policy));
#else
  (void)policy;
  v = __ldcs(p);
#endif
  return v;
}

__device__ __forceinline__ void StoreF32StreamingPolicy(float* p, float v, std::uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("st.global.cs.L2::cache_hint.f32 [%0], %1, %2;\n"
               :
               : "l"(p), "f"(v), "l"(policy));
#else
  (void)policy;
  __stcs(p, v);
#endif
}

__device__ __forceinline__ float4 LoadQ16_0Lane4(const SsmBlockQ16_0* blk, int lane,
                                                 std::uint64_t policy) {
  float sc = (lane == 0) ? LoadF32EvictFirstPolicy(&blk->scale, policy) : 0.0f;
  sc = __shfl_sync(0xffffffffu, sc, 0);
  const auto* qs32 = reinterpret_cast<const std::uint32_t*>(blk->qs);
  const std::uint32_t p0 = LoadU32EvictFirstPolicy(qs32 + (lane * 2), policy);
  const std::uint32_t p1 = LoadU32EvictFirstPolicy(qs32 + (lane * 2) + 1, policy);
  const auto q0 = static_cast<std::int16_t>(p0 & 0xffffu);
  const auto q1 = static_cast<std::int16_t>(p0 >> 16);
  const auto q2 = static_cast<std::int16_t>(p1 & 0xffffu);
  const auto q3 = static_cast<std::int16_t>(p1 >> 16);
  return make_float4(static_cast<float>(q0) * sc, static_cast<float>(q1) * sc,
                     static_cast<float>(q2) * sc, static_cast<float>(q3) * sc);
}

__device__ __forceinline__ void StoreQ16_0Lane4(SsmBlockQ16_0* blk, float4 st, int lane,
                                                std::uint64_t policy) {
  float amax = fmaxf(fmaxf(fabsf(st.x), fabsf(st.y)), fmaxf(fabsf(st.z), fabsf(st.w)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  const bool valid = amax > 1e-30f && isfinite(amax);
  const float sc = valid ? (amax * (1.0f / 32767.0f)) : 0.0f;
  const float inv = valid ? __fdiv_rn(32767.0f, amax) : 0.0f;
  if (lane == 0) {
    StoreF32StreamingPolicy(&blk->scale, sc, policy);
  }
  const auto quant = [&](float v) -> std::uint16_t {
    const std::int16_t q =
        (valid && isfinite(v))
            ? static_cast<std::int16_t>(__float2int_rn(fminf(fmaxf(v * inv, -32767.0f), 32767.0f)))
            : static_cast<std::int16_t>(0);
    return static_cast<std::uint16_t>(q);
  };
  const std::uint32_t p0 =
      static_cast<std::uint32_t>(quant(st.x)) | (static_cast<std::uint32_t>(quant(st.y)) << 16);
  const std::uint32_t p1 =
      static_cast<std::uint32_t>(quant(st.z)) | (static_cast<std::uint32_t>(quant(st.w)) << 16);
  auto* qs32 = reinterpret_cast<std::uint32_t*>(blk->qs);
  StoreU32StreamingPolicy(qs32 + (lane * 2), p0, policy);
  StoreU32StreamingPolicy(qs32 + (lane * 2) + 1, p1, policy);
}

__device__ __forceinline__ float4 LoadF16Lane4(const __half* p, std::uint64_t policy) {
  if ((reinterpret_cast<std::uintptr_t>(p) & 3U) == 0U) {
    const auto* u32 = reinterpret_cast<const std::uint32_t*>(p);
    const std::uint32_t p0 = LoadU32EvictFirstPolicy(u32, policy);
    const std::uint32_t p1 = LoadU32EvictFirstPolicy(u32 + 1, policy);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&p0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&p1));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
  }
  return make_float4(__half2float(p[0]), __half2float(p[1]), __half2float(p[2]),
                     __half2float(p[3]));
}

__device__ __forceinline__ void StoreF16Lane4(__half* p, float4 st, std::uint64_t policy) {
  if ((reinterpret_cast<std::uintptr_t>(p) & 3U) == 0U) {
    const __half2 h0 = __floats2half2_rn(st.x, st.y);
    const __half2 h1 = __floats2half2_rn(st.z, st.w);
    auto* u32 = reinterpret_cast<std::uint32_t*>(p);
    StoreU32StreamingPolicy(u32, *reinterpret_cast<const std::uint32_t*>(&h0), policy);
    StoreU32StreamingPolicy(u32 + 1, *reinterpret_cast<const std::uint32_t*>(&h1), policy);
    return;
  }
  p[0] = __float2half_rn(st.x);
  p[1] = __float2half_rn(st.y);
  p[2] = __float2half_rn(st.z);
  p[3] = __float2half_rn(st.w);
}

__device__ __forceinline__ float4 LoadConvW4(const float* conv_w, std::int64_t ch) {
  const float* p = conv_w + (ch * 4);
  if ((reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U) {
    return __ldg(reinterpret_cast<const float4*>(p));
  }
  return make_float4(p[0], p[1], p[2], p[3]);
}

// ------------------------------------------------------------ SsmGateNorm

// No __restrict__ on producer-written pointers (y, z) under PDL (RE-069).
template <bool kBf16Out>
__global__ void SsmGateNormKernel(const float* y, const float* z, const float* w, void* dst_raw,
                                  int d_inner, int groups, int rows, std::int64_t z_stride,
                                  float eps) {
  ggml_cuda_pdl_sync();
  const int g = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int group_size = d_inner / groups;
  const float* w_grp = w + (static_cast<std::int64_t>(g) * group_size);
  const bool vec4 = (group_size % 4 == 0) && (group_size <= 1024) && (z_stride % 4 == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(y) | reinterpret_cast<std::uintptr_t>(z) |
                      reinterpret_cast<std::uintptr_t>(w)) %
                         16 ==
                     0) &&
                    ((reinterpret_cast<std::uintptr_t>(dst_raw) % (kBf16Out ? 8 : 16)) == 0);
  __shared__ float warp_sums[8];

  for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
    const float* y_row =
        y + (static_cast<std::int64_t>(r) * d_inner) + (static_cast<std::int64_t>(g) * group_size);
    const float* z_row =
        z + (static_cast<std::int64_t>(r) * z_stride) + (static_cast<std::int64_t>(g) * group_size);
    const std::int64_t out_off =
        (static_cast<std::int64_t>(r) * d_inner) + (static_cast<std::int64_t>(g) * group_size);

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
        const float o0 = v4.x * inv_rms * wv.x;
        const float o1 = v4.y * inv_rms * wv.y;
        const float o2 = v4.z * inv_rms * wv.z;
        const float o3 = v4.w * inv_rms * wv.w;
        if constexpr (kBf16Out) {
          const __nv_bfloat162 b01 = __floats2bfloat162_rn(o0, o1);
          const __nv_bfloat162 b23 = __floats2bfloat162_rn(o2, o3);
          auto* o_row = static_cast<__nv_bfloat16*>(dst_raw) + out_off + idx4;
          *reinterpret_cast<uint2*>(o_row) =
              make_uint2(*reinterpret_cast<const std::uint32_t*>(&b01),
                         *reinterpret_cast<const std::uint32_t*>(&b23));
        } else {
          auto* o_row = static_cast<float*>(dst_raw) + out_off + idx4;
          *reinterpret_cast<float4*>(o_row) = make_float4(o0, o1, o2, o3);
        }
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
          const float val = reg[k] * inv_rms * w_grp[i];
          if constexpr (kBf16Out) {
            static_cast<__nv_bfloat16*>(dst_raw)[out_off + i] = __float2bfloat16_rn(val);
          } else {
            static_cast<float*>(dst_raw)[out_off + i] = val;
          }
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
        const float val = (y_row[i] * SiluF32(z_row[i])) * inv_rms * w_grp[i];
        if constexpr (kBf16Out) {
          static_cast<__nv_bfloat16*>(dst_raw)[out_off + i] = __float2bfloat16_rn(val);
        } else {
          static_cast<float*>(dst_raw)[out_off + i] = val;
        }
      }
    }
    __syncthreads();
  }
  ggml_cuda_pdl_lc();
}

// ------------------------------------------------------------ SsmChunk (fused prefill)

__device__ __forceinline__ std::uint32_t PackF16Pair(float x0, float x1) {
  const __half2 h = __floats2half2_rn(x0, x1);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

__device__ __forceinline__ void MmaF16(float (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                       std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
      "{%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float WarpMaxF32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

__device__ __forceinline__ void Fp16DynamicScale(float amax, float& scale, float& inv) {
  // Map [0, amax] -> [0, 16384] (4x below FP16 max 65504) for full FP32 dynamic
  // range with 10-bit FP16 mantissa precision and zero overflow/underflow.
  if (amax > 1.0e-20f && isfinite(amax)) {
    scale = amax * (1.0f / 16384.0f);
    inv = 16384.0f / amax;
  } else {
    scale = 1.0f;
    inv = amax > 0.0f ? 1.0f : 0.0f;
  }
}

struct F16K {
  __half v[kC][kKP];
};

struct F16P {
  __half v[kC][kTP];
};

// Dynamically amax-scaled FP16 MMA shared memory (~47.9 KiB <= 48 KiB):
// enables 2 CTAs/SM occupancy and 3x fewer MMAs while keeping full FP32
// dynamic range (zero FP16 overflow/underflow), 10-bit mantissa precision,
// F32 state S^T, and F32 accumulators.
struct SsmFusedSmem {
  F16K k;
  union {
    F16K q;
    F16P p;
  } u;
  __half x[kC][kBV + 4];
  float gc[kC];
  float dt[kC];
  float wmax[3][kNW];
  // 3-tap sliding history across chunks for B (0..127), C (128..255), X (256..319),
  // kept in shared memory so the MMA loop uses zero extra registers.
  float hbuf[3][(kD * 2) + kBV];
};

struct SsmFusedChunkArgs {
  const float* xbc;
  const float* history;
  const float* conv_w;
  const float* conv_bias;
  const float* gate;    // precomputed gate when !fused_dt; dt_raw when fused_dt
  const float* dt;      // precomputed dt when !fused_dt; dt_bias when fused_dt
  const float* a_head;  // A [heads] when fused_dt, else nullptr
  const void* state_in;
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
  std::int64_t dt_raw_stride;
  bool fused_dt;
  bool has_dt_clamp;
  float dt_min;
  float dt_max;
};

template <typename TState>
__global__ void __launch_bounds__(kThreads, 2) SsmChunkedFusedKernel(const SsmFusedChunkArgs a) {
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
    if constexpr (std::is_same_v<TState, SsmBlockQ16_0>) {
      const SsmBlockQ16_0* s0 =
          static_cast<const SsmBlockQ16_0*>(a.state_in) + (static_cast<std::int64_t>(h) * a.sv);
      const SsmBlockQ16_0* blk_lo = s0 + vb0 + vw + gi;
      const SsmBlockQ16_0* blk_hi = s0 + vb0 + vw + gi + 8;
      const float sc_lo = blk_lo->scale;
      const float sc_hi = blk_hi->scale;
      const auto* qs_lo = reinterpret_cast<const std::uint32_t*>(blk_lo->qs);
      const auto* qs_hi = reinterpret_cast<const std::uint32_t*>(blk_hi->qs);
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const int pair_idx = (4 * nt) + ti;
        const std::uint32_t p_lo = qs_lo[pair_idx];
        const std::uint32_t p_hi = qs_hi[pair_idx];
        hs[nt][0] = static_cast<float>(static_cast<std::int16_t>(p_lo & 0xffffu)) * sc_lo;
        hs[nt][1] = static_cast<float>(static_cast<std::int16_t>(p_lo >> 16)) * sc_lo;
        hs[nt][2] = static_cast<float>(static_cast<std::int16_t>(p_hi & 0xffffu)) * sc_hi;
        hs[nt][3] = static_cast<float>(static_cast<std::int16_t>(p_hi >> 16)) * sc_hi;
      }
    } else if constexpr (std::is_same_v<TState, __half>) {
      const __half* s0 =
          static_cast<const __half*>(a.state_in) + (static_cast<std::int64_t>(h) * kD * a.sv);
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const int kk = (8 * nt) + (2 * ti);
        const __half2 lo = *reinterpret_cast<const __half2*>(
            s0 + (static_cast<std::int64_t>(vb0 + vw + gi) * kD) + kk);
        const __half2 hi = *reinterpret_cast<const __half2*>(
            s0 + (static_cast<std::int64_t>(vb0 + vw + gi + 8) * kD) + kk);
        const float2 lof = __half22float2(lo);
        const float2 hif = __half22float2(hi);
        hs[nt][0] = lof.x;
        hs[nt][1] = lof.y;
        hs[nt][2] = hif.x;
        hs[nt][3] = hif.y;
      }
    } else {
      const float* s0 =
          static_cast<const float*>(a.state_in) + (static_cast<std::int64_t>(h) * kD * a.sv);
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
  }

  const std::int64_t so = static_cast<std::int64_t>(a.heads) * a.sv;
  const int chunks = static_cast<int>((static_cast<std::int64_t>(a.tokens) + kC - 1) / kC);

  for (int c = 0; c < chunks; ++c) {
    const int t0 = c * kC;
    const int n = min(kC, a.tokens - t0);

    // 1. Scoped causal 4-tap conv + bias + SiLU for B (K), C (Q), and X (V).
    //    Compute exact triangle-inequality upper bounds on |B|, |C|, |X|
    //    (|SiLU(r)| <= |r| for all r) so FP16 staging has full FP32 dynamic range
    //    with zero overflow/underflow.
    float scale_k = 1.0f;
    float scale_q = 1.0f;
    float scale_x = 1.0f;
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

      float max_b = fmaxf(fabsf(hb0), fmaxf(fabsf(hb1), fabsf(hb2)));
      float max_c = fmaxf(fabsf(hc0), fmaxf(fabsf(hc1), fabsf(hc2)));
      float max_x = tid < kBV ? fmaxf(fabsf(hx0), fmaxf(fabsf(hx1), fabsf(hx2))) : 0.0f;
      for (int tok = 0; tok < n; ++tok) {
        const std::int64_t row_off = static_cast<std::int64_t>(t0 + tok) * a.xbc_stride;
        max_b = fmaxf(max_b, fabsf(__ldg(a.xbc + row_off + ch_b)));
        max_c = fmaxf(max_c, fabsf(__ldg(a.xbc + row_off + ch_c)));
        if (tid < kBV) max_x = fmaxf(max_x, fabsf(__ldg(a.xbc + row_off + ch_x)));
      }
      const float bound_b =
          ((fabsf(wb.x) + fabsf(wb.y) + fabsf(wb.z) + fabsf(wb.w)) * max_b) + fabsf(bb);
      const float bound_c =
          ((fabsf(wc.x) + fabsf(wc.y) + fabsf(wc.z) + fabsf(wc.w)) * max_c) + fabsf(bc);
      const float bound_x =
          tid < kBV
              ? (((fabsf(wx.x) + fabsf(wx.y) + fabsf(wx.z) + fabsf(wx.w)) * max_x) + fabsf(bx))
              : 0.0f;
      const float wb_max = WarpMaxF32(bound_b);
      const float wc_max = WarpMaxF32(bound_c);
      const float wx_max = WarpMaxF32(bound_x);
      if (lane == 0) {
        s.wmax[0][warp] = wb_max;
        s.wmax[1][warp] = wc_max;
        s.wmax[2][warp] = wx_max;
      }
      __syncthreads();
      const float blk_b =
          fmaxf(fmaxf(s.wmax[0][0], s.wmax[0][1]), fmaxf(s.wmax[0][2], s.wmax[0][3]));
      const float blk_c =
          fmaxf(fmaxf(s.wmax[1][0], s.wmax[1][1]), fmaxf(s.wmax[1][2], s.wmax[1][3]));
      const float blk_x =
          fmaxf(fmaxf(s.wmax[2][0], s.wmax[2][1]), fmaxf(s.wmax[2][2], s.wmax[2][3]));
      float inv_k = 1.0f;
      float inv_q = 1.0f;
      float inv_x = 1.0f;
      Fp16DynamicScale(blk_b, scale_k, inv_k);
      Fp16DynamicScale(blk_c, scale_q, inv_q);
      Fp16DynamicScale(blk_x, scale_x, inv_x);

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
            vb = SiluF32(rb) * inv_k;
            hb0 = hb1;
            hb1 = hb2;
            hb2 = xb[u];

            const float rc =
                fmaf(wc.w, xc[u], fmaf(wc.z, hc2, fmaf(wc.y, hc1, fmaf(wc.x, hc0, bc))));
            vc = SiluF32(rc) * inv_q;
            hc0 = hc1;
            hc1 = hc2;
            hc2 = xc[u];

            if (tid < kBV) {
              const float rx =
                  fmaf(wx.w, xx[u], fmaf(wx.z, hx2, fmaf(wx.y, hx1, fmaf(wx.x, hx0, bx))));
              s.x[tok + u][tid] = __float2half_rn(SiluF32(rx) * inv_x);
              hx0 = hx1;
              hx1 = hx2;
              hx2 = xx[u];
            }
          } else if (tid < kBV) {
            s.x[tok + u][tid] = __float2half_rn(0.0f);
          }
          const float vb_other = __shfl_xor_sync(0xffffffffu, vb, 1);
          const float vc_other = __shfl_xor_sync(0xffffffffu, vc, 1);
          if ((tid & 1) == 0) {
            *reinterpret_cast<std::uint32_t*>(&s.k.v[tok + u][tid]) = PackF16Pair(vb, vb_other);
            *reinterpret_cast<std::uint32_t*>(&s.u.q.v[tok + u][tid]) = PackF16Pair(vc, vc_other);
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

    // Warp 0 computes inclusive prefix sum of g and loads (or evaluates fused) dt.
    if (warp == 0) {
      float g0 = 0.f, g1 = 0.f, b0 = 0.f, b1 = 0.f;
      const int i0 = 2 * lane;
      if (a.fused_dt) {
        const float dt_bias_h = a.dt[h];
        const float a_h = a.a_head[h];
        if (i0 < n) {
          const float raw0 = a.gate[(static_cast<std::int64_t>(t0 + i0) * a.dt_raw_stride) + h];
          EvalFusedDt(raw0, dt_bias_h, a_h, a.has_dt_clamp, a.dt_min, a.dt_max, b0, g0);
        }
        if (i0 + 1 < n) {
          const float raw1 = a.gate[(static_cast<std::int64_t>(t0 + i0 + 1) * a.dt_raw_stride) + h];
          EvalFusedDt(raw1, dt_bias_h, a_h, a.has_dt_clamp, a.dt_min, a.dt_max, b1, g1);
        }
      } else {
        if (i0 < n) {
          g0 = a.gate[(static_cast<std::int64_t>(t0 + i0) * a.sg2) + (h * a.sg1)];
          b0 = a.dt[(static_cast<std::int64_t>(t0 + i0) * a.sb2) + (h * a.sb1)];
        }
        if (i0 + 1 < n) {
          g1 = a.gate[(static_cast<std::int64_t>(t0 + i0 + 1) * a.sg2) + (h * a.sg1)];
          b1 = a.dt[(static_cast<std::int64_t>(t0 + i0 + 1) * a.sb2) + (h * a.sb1)];
        }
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

    // 2a. Compute lower-triangular 10 tiles of (Q * inv_q)(K * inv_k)^T.
    float pacc[3][2][4] = {};
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
      const int item = warp + (kNW * slot);
      if (item < 10) {
        const int mt = TileMt(item);
        const int np = TileNp(item);
        float acc[2][4] = {};
#pragma unroll
        for (int ks = 0; ks < kD / 16; ++ks) {
          const int ar = (16 * mt) + (lane % 8) + (((lane / 8) % 2) * 8);
          const int ac = (16 * ks) + ((lane / 16) * 8);
          const int br = (16 * np) + (lane % 8) + ((lane / 16) * 8);
          const int bc = (16 * ks) + (((lane / 8) % 2) * 8);
          std::uint32_t ah[4], bh[4];
          Ldsm4(ah, &s.u.q.v[ar][ac]);
          Ldsm4(bh, &s.k.v[br][bc]);
          MmaF16(acc[0], ah, bh[0], bh[1]);
          MmaF16(acc[1], ah, bh[2], bh[3]);
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
          for (int e = 0; e < 4; ++e) pacc[slot][nt][e] = acc[nt][e];
        }
      }
    }

    // 2b. State contribution: O = S^T Q^T (per-warp dynamic FP16 scale on S^T).
    float amax_s = 0.0f;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) amax_s = fmaxf(amax_s, fabsf(hs[nt][e]));
    }
    amax_s = WarpMaxF32(amax_s);
    float scale_s = 1.0f;
    float inv_s = 0.0f;
    Fp16DynamicScale(amax_s, scale_s, inv_s);

    float o[8][4] = {};
    if (amax_s > 0.0f) {
#pragma unroll
      for (int ks = 0; ks < kD / 16; ++ks) {
        std::uint32_t ah[4];
        ah[0] = PackF16Pair(hs[2 * ks][0] * inv_s, hs[2 * ks][1] * inv_s);
        ah[1] = PackF16Pair(hs[2 * ks][2] * inv_s, hs[2 * ks][3] * inv_s);
        ah[2] = PackF16Pair(hs[(2 * ks) + 1][0] * inv_s, hs[(2 * ks) + 1][1] * inv_s);
        ah[3] = PackF16Pair(hs[(2 * ks) + 1][2] * inv_s, hs[(2 * ks) + 1][3] * inv_s);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          std::uint32_t bh[4];
          const int row = (16 * np) + (lane % 8) + ((lane / 16) * 8);
          const int col = (16 * ks) + (((lane / 8) % 2) * 8);
          Ldsm4(bh, &s.u.q.v[row][col]);
          MmaF16(o[2 * np], ah, bh[0], bh[1]);
          MmaF16(o[(2 * np) + 1], ah, bh[2], bh[3]);
        }
      }
    }
    __syncthreads();

    // 3. Read V from shared memory s.x, scale by dt -> V~, scale O by
    //    scale_s * scale_q * exp(gc), and compute scaled lower-triangular P.
    const float sq_sk = scale_q * scale_k;
    const float ss_sq = scale_s * scale_q;
    float vt[8][4];
    float amax_vt = 0.0f;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int tok = (8 * nt) + (2 * ti) + (e % 2);
        const int lcol = vw + gi + ((e / 2) * 8);
        const float v_val = (__half2float(s.x[tok][lcol]) * scale_x) * s.dt[tok];
        vt[nt][e] = v_val;
        amax_vt = fmaxf(amax_vt, fabsf(v_val));
        o[nt][e] *= ss_sq * expf(s.gc[tok]);
      }
    }
    amax_vt = WarpMaxF32(amax_vt);

    // Compute P = lower-triangular (pacc * sq_sk * exp(gc_i - gc_j)) in-place
    // in pacc and find block-wide amax_p for dynamic FP16 staging into s.u.p.v.
    float amax_p = 0.0f;
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
      const int item = warp + (kNW * slot);
      if (item < 10) {
        const int mt = TileMt(item);
        const int np = TileNp(item);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
          for (int hi = 0; hi < 2; ++hi) {
            const int i = (16 * mt) + gi + (hi * 8);
            const int j = (16 * np) + (8 * nt) + (2 * ti);
            const float d0 = i == j ? 1.f : (i > j ? expf(s.gc[i] - s.gc[j]) : 0.f);
            const float d1 = i == j + 1 ? 1.f : (i > j + 1 ? expf(s.gc[i] - s.gc[j + 1]) : 0.f);
            const float p0 = i >= j ? (pacc[slot][nt][2 * hi] * sq_sk) * d0 : 0.f;
            const float p1 = i >= j + 1 ? (pacc[slot][nt][(2 * hi) + 1] * sq_sk) * d1 : 0.f;
            pacc[slot][nt][2 * hi] = p0;
            pacc[slot][nt][(2 * hi) + 1] = p1;
            amax_p = fmaxf(amax_p, fmaxf(fabsf(p0), fabsf(p1)));
          }
        }
      }
    }
    const float wp_max = WarpMaxF32(amax_p);
    if (lane == 0) s.wmax[0][warp] = wp_max;
    __syncthreads();
    const float blk_p = fmaxf(fmaxf(s.wmax[0][0], s.wmax[0][1]), fmaxf(s.wmax[0][2], s.wmax[0][3]));
    float scale_p = 1.0f;
    float inv_p = 0.0f;
    Fp16DynamicScale(blk_p, scale_p, inv_p);

#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
      const int item = warp + (kNW * slot);
      if (item < 10) {
        const int mt = TileMt(item);
        const int np = TileNp(item);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
          for (int hi = 0; hi < 2; ++hi) {
            const int i = (16 * mt) + gi + (hi * 8);
            const int j = (16 * np) + (8 * nt) + (2 * ti);
            *reinterpret_cast<std::uint32_t*>(&s.u.p.v[i][j]) =
                PackF16Pair(pacc[slot][nt][2 * hi] * inv_p, pacc[slot][nt][(2 * hi) + 1] * inv_p);
          }
        }
      }
    }
    __syncthreads();

    // 4. Intra-chunk output: O^T += V~^T P^T (loop np outer so rescaling uses 0 extra regs).
    if (amax_vt > 0.0f && blk_p > 0.0f) {
      float scale_vt = 1.0f;
      float inv_vt = 0.0f;
      Fp16DynamicScale(amax_vt, scale_vt, inv_vt);
      const float s_vp = scale_vt * scale_p;
      std::uint32_t avh[4][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        avh[nt / 2][(nt % 2) * 2] = PackF16Pair(vt[nt][0] * inv_vt, vt[nt][1] * inv_vt);
        avh[nt / 2][((nt % 2) * 2) + 1] = PackF16Pair(vt[nt][2] * inv_vt, vt[nt][3] * inv_vt);
      }
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        float d0[4] = {};
        float d1[4] = {};
#pragma unroll
        for (int ks = 0; ks <= np; ++ks) {
          const int row = (16 * np) + (lane % 8) + ((lane / 16) * 8);
          const int col = (16 * ks) + (((lane / 8) % 2) * 8);
          std::uint32_t bh[4];
          Ldsm4(bh, &s.u.p.v[row][col]);
          MmaF16(d0, avh[ks], bh[0], bh[1]);
          MmaF16(d1, avh[ks], bh[2], bh[3]);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          o[2 * np][e] = fmaf(d0[e], s_vp, o[2 * np][e]);
          o[(2 * np) + 1][e] = fmaf(d1[e], s_vp, o[(2 * np) + 1][e]);
        }
      }
    }

    // Store output O^T + X * d_head to dst [sv, heads, tokens].
    const float d_val = __ldg(a.d_head + h) * scale_x;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int tok = (8 * nt) + (2 * ti) + (e % 2);
        const int lcol = vw + gi + ((e / 2) * 8);
        if (tok < n) {
          a.dst[(static_cast<std::int64_t>(t0 + tok) * so) + (h * a.sv) + vb0 + lcol] =
              fmaf(__half2float(s.x[tok][lcol]), d_val, o[nt][e]);
        }
      }
    }

    // 5. State update: S^T = exp(gc_last) S^T + (V~^T o exp(gc_last - gc)) K.
    const float glast = s.gc[kC - 1];
    const float dl = expf(glast);
    float amax_u = 0.0f;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int tok = (8 * nt) + (2 * ti);
      const float d0 = expf(glast - s.gc[tok]);
      const float d1 = expf(glast - s.gc[tok + 1]);
      vt[nt][0] *= d0;
      vt[nt][1] *= d1;
      vt[nt][2] *= d0;
      vt[nt][3] *= d1;
      amax_u = fmaxf(amax_u, fmaxf(fmaxf(fabsf(vt[nt][0]), fabsf(vt[nt][1])),
                                   fmaxf(fabsf(vt[nt][2]), fabsf(vt[nt][3]))));
    }
    amax_u = WarpMaxF32(amax_u);
    if (amax_u > 0.0f) {
      float scale_u = 1.0f;
      float inv_u = 0.0f;
      Fp16DynamicScale(amax_u, scale_u, inv_u);
      const float s_uk = scale_u * scale_k;
      std::uint32_t auh[4][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        auh[nt / 2][(nt % 2) * 2] = PackF16Pair(vt[nt][0] * inv_u, vt[nt][1] * inv_u);
        auh[nt / 2][((nt % 2) * 2) + 1] = PackF16Pair(vt[nt][2] * inv_u, vt[nt][3] * inv_u);
      }
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        float d0[4] = {};
        float d1[4] = {};
#pragma unroll
        for (int ks = 0; ks < kC / 16; ++ks) {
          const int row = (16 * ks) + (lane % 8) + (((lane / 8) % 2) * 8);
          const int col = (16 * np) + ((lane / 16) * 8);
          std::uint32_t bh[4];
          Ldsm4T(bh, &s.k.v[row][col]);
          MmaF16(d0, auh[ks], bh[0], bh[1]);
          MmaF16(d1, auh[ks], bh[2], bh[3]);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          hs[2 * np][e] = fmaf(d0[e], s_uk, hs[2 * np][e] * dl);
          hs[(2 * np) + 1][e] = fmaf(d1[e], s_uk, hs[(2 * np) + 1][e] * dl);
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) hs[nt][e] *= dl;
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

template <typename TState>
bool RaisedSsmChunkedFused() {
  static const bool raised =
      cudaFuncSetAttribute(SsmChunkedFusedKernel<TState>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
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
  ggml_cuda_pdl_sync();
  const int ch = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  const int o = static_cast<int>(blockIdx.y);
  if (ch < a.conv_ch && o < a.owners) {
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
  ggml_cuda_pdl_lc();
}

// ------------------------------------------------------------ SsmOwnersScan

struct SsmOwnersScanArgs {
  const float* conv;
  const float* gate;  // precomputed gate when !fused_dt; dt_raw when fused_dt
  const float* dt;    // precomputed dt when !fused_dt; dt_bias when fused_dt
  const float* d_head;
  const float* a_head;  // A [heads] when fused_dt, else nullptr
  float* dst;
  void* states[kSsmOwnersMax];
  int owners;
  int rows_per_owner;
  int heads;
  int qk_heads;
  int sv;
  int sk;
  int d_inner;
  int conv_ch;
  std::int64_t sg1, sg2, sb1, sb2;
  std::int64_t dt_raw_stride;
  bool fused_dt;
  bool has_dt_clamp;
  float dt_min;
  float dt_max;
};

template <typename TState>
__global__ void SsmOwnersScanKernel(const SsmOwnersScanArgs a) {
  ggml_cuda_pdl_sync();
  const int h = static_cast<int>(blockIdx.x);
  const int warp = static_cast<int>(threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int col = (static_cast<int>(blockIdx.y) * 8) + warp;
  const int o = static_cast<int>(blockIdx.z);
  if (col < a.sv && h < a.heads && o < a.owners) {
    const int hq = h / (a.heads / a.qk_heads);
    const float d_val = a.d_head[h];
    const float dt_bias_h = a.fused_dt ? a.dt[h] : 0.0f;
    const float a_h = a.fused_dt ? a.a_head[h] : 0.0f;
    const int base_tok = o * a.rows_per_owner;

    if constexpr (std::is_same_v<TState, SsmBlockQ16_0>) {
      auto* blk =
          static_cast<SsmBlockQ16_0*>(a.states[o]) + (static_cast<std::int64_t>(h) * a.sv) + col;
      const std::uint64_t evict_policy = CreateEvictFirstPolicy();
      float4 st = LoadQ16_0Lane4(blk, lane, evict_policy);
      const bool conv_aligned =
          (a.d_inner % 4) == 0 && (reinterpret_cast<std::uintptr_t>(a.conv) % 16) == 0;
      for (int t = 0; t < a.rows_per_owner; ++t) {
        const int tok = base_tok + t;
        const float* conv_row = a.conv + (static_cast<std::int64_t>(tok) * a.conv_ch);
        const float x_val = conv_row[(h * a.sv) + col];
        const float* bp = conv_row + a.d_inner + (hq * 128) + (lane * 4);
        const float* cp = conv_row + a.d_inner + (a.qk_heads * 128) + (hq * 128) + (lane * 4);
        const float4 bv = conv_aligned ? *reinterpret_cast<const float4*>(bp)
                                       : make_float4(bp[0], bp[1], bp[2], bp[3]);
        const float4 cv = conv_aligned ? *reinterpret_cast<const float4*>(cp)
                                       : make_float4(cp[0], cp[1], cp[2], cp[3]);
        float dt_val = 0.0f;
        float decay = 0.0f;
        if (lane == 0) {
          if (a.fused_dt) {
            float gate_val = 0.0f;
            const float raw = a.gate[(static_cast<std::int64_t>(tok) * a.dt_raw_stride) + h];
            EvalFusedDt(raw, dt_bias_h, a_h, a.has_dt_clamp, a.dt_min, a.dt_max, dt_val, gate_val);
            decay = expf(gate_val);
          } else {
            decay = expf(a.gate[(static_cast<std::int64_t>(tok) * a.sg2) + (h * a.sg1)]);
            dt_val = a.dt[(static_cast<std::int64_t>(tok) * a.sb2) + (h * a.sb1)];
          }
        }
        dt_val = __shfl_sync(0xffffffffu, dt_val, 0);
        decay = __shfl_sync(0xffffffffu, decay, 0);
        const float dtx = dt_val * x_val;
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
      StoreQ16_0Lane4(blk, st, lane, evict_policy);
    } else if constexpr (std::is_same_v<TState, __half>) {
      __half* state_ptr =
          static_cast<__half*>(a.states[o]) + (((static_cast<std::int64_t>(h) * a.sv) + col) * a.sk);
      if (a.sk == 128) {
        const std::uint64_t evict_policy = CreateEvictFirstPolicy();
        float4 st = LoadF16Lane4(state_ptr + (lane * 4), evict_policy);
        const bool conv_aligned =
            (a.d_inner % 4) == 0 && (reinterpret_cast<std::uintptr_t>(a.conv) % 16) == 0;
        for (int t = 0; t < a.rows_per_owner; ++t) {
          const int tok = base_tok + t;
          const float* conv_row = a.conv + (static_cast<std::int64_t>(tok) * a.conv_ch);
          const float x_val = conv_row[(h * a.sv) + col];
          const float* bp = conv_row + a.d_inner + (hq * 128) + (lane * 4);
          const float* cp = conv_row + a.d_inner + (a.qk_heads * 128) + (hq * 128) + (lane * 4);
          const float4 bv = conv_aligned ? *reinterpret_cast<const float4*>(bp)
                                         : make_float4(bp[0], bp[1], bp[2], bp[3]);
          const float4 cv = conv_aligned ? *reinterpret_cast<const float4*>(cp)
                                         : make_float4(cp[0], cp[1], cp[2], cp[3]);
          float dt_val = 0.0f;
          float decay = 0.0f;
          if (lane == 0) {
            if (a.fused_dt) {
              float gate_val = 0.0f;
              const float raw = a.gate[(static_cast<std::int64_t>(tok) * a.dt_raw_stride) + h];
              EvalFusedDt(raw, dt_bias_h, a_h, a.has_dt_clamp, a.dt_min, a.dt_max, dt_val,
                          gate_val);
              decay = expf(gate_val);
            } else {
              decay = expf(a.gate[(static_cast<std::int64_t>(tok) * a.sg2) + (h * a.sg1)]);
              dt_val = a.dt[(static_cast<std::int64_t>(tok) * a.sb2) + (h * a.sb1)];
            }
          }
          dt_val = __shfl_sync(0xffffffffu, dt_val, 0);
          decay = __shfl_sync(0xffffffffu, decay, 0);
          const float dtx = dt_val * x_val;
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
        StoreF16Lane4(state_ptr + (lane * 4), st, evict_policy);
      } else {
        for (int t = 0; t < a.rows_per_owner; ++t) {
          const int tok = base_tok + t;
          const float* conv_row = a.conv + (static_cast<std::int64_t>(tok) * a.conv_ch);
          const float x_val = conv_row[(h * a.sv) + col];
          const float* b_row = conv_row + a.d_inner + (hq * a.sk);
          const float* c_row = conv_row + a.d_inner + (a.qk_heads * a.sk) + (hq * a.sk);
          float dt_val = 0.0f;
          float decay = 0.0f;
          if (lane == 0) {
            if (a.fused_dt) {
              float gate_val = 0.0f;
              const float raw = a.gate[(static_cast<std::int64_t>(tok) * a.dt_raw_stride) + h];
              EvalFusedDt(raw, dt_bias_h, a_h, a.has_dt_clamp, a.dt_min, a.dt_max, dt_val,
                          gate_val);
              decay = expf(gate_val);
            } else {
              decay = expf(a.gate[(static_cast<std::int64_t>(tok) * a.sg2) + (h * a.sg1)]);
              dt_val = a.dt[(static_cast<std::int64_t>(tok) * a.sb2) + (h * a.sb1)];
            }
          }
          dt_val = __shfl_sync(0xffffffffu, dt_val, 0);
          decay = __shfl_sync(0xffffffffu, decay, 0);
          const float dtx = dt_val * x_val;
          float acc = 0.0f;
          for (int i = lane; i < a.sk; i += 32) {
            const float s_new = fmaf(b_row[i], dtx, __half2float(state_ptr[i]) * decay);
            state_ptr[i] = __float2half_rn(s_new);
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
    } else {
      float* state_ptr =
          static_cast<float*>(a.states[o]) + (((static_cast<std::int64_t>(h) * a.sv) + col) * a.sk);

      if (a.sk == 128 && (a.d_inner % 4) == 0 &&
          ((reinterpret_cast<std::uintptr_t>(a.conv) | reinterpret_cast<std::uintptr_t>(state_ptr)) %
           16) == 0) {
        float4 st = LoadStateV4EvictFirst(state_ptr + (lane * 4));
        for (int t = 0; t < a.rows_per_owner; ++t) {
          const int tok = base_tok + t;
          const float* conv_row = a.conv + (static_cast<std::int64_t>(tok) * a.conv_ch);
          const float x_val = conv_row[(h * a.sv) + col];
          const float4 bv =
              *reinterpret_cast<const float4*>(conv_row + a.d_inner + (hq * 128) + (lane * 4));
          const float4 cv = *reinterpret_cast<const float4*>(
              conv_row + a.d_inner + (a.qk_heads * 128) + (hq * 128) + (lane * 4));
          float dt_val = 0.0f;
          float decay = 0.0f;
          if (lane == 0) {
            if (a.fused_dt) {
              float gate_val = 0.0f;
              const float raw = a.gate[(static_cast<std::int64_t>(tok) * a.dt_raw_stride) + h];
              EvalFusedDt(raw, dt_bias_h, a_h, a.has_dt_clamp, a.dt_min, a.dt_max, dt_val,
                          gate_val);
              decay = expf(gate_val);
            } else {
              decay = expf(a.gate[(static_cast<std::int64_t>(tok) * a.sg2) + (h * a.sg1)]);
              dt_val = a.dt[(static_cast<std::int64_t>(tok) * a.sb2) + (h * a.sb1)];
            }
          }
          dt_val = __shfl_sync(0xffffffffu, dt_val, 0);
          decay = __shfl_sync(0xffffffffu, decay, 0);
          const float dtx = dt_val * x_val;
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
        StoreStateV4Streaming(state_ptr + (lane * 4), st);
      } else {
        for (int t = 0; t < a.rows_per_owner; ++t) {
          const int tok = base_tok + t;
          const float* conv_row = a.conv + (static_cast<std::int64_t>(tok) * a.conv_ch);
          const float x_val = conv_row[(h * a.sv) + col];
          const float* b_row = conv_row + a.d_inner + (hq * a.sk);
          const float* c_row = conv_row + a.d_inner + (a.qk_heads * a.sk) + (hq * a.sk);
          float dt_val = 0.0f;
          float decay = 0.0f;
          if (lane == 0) {
            if (a.fused_dt) {
              float gate_val = 0.0f;
              const float raw = a.gate[(static_cast<std::int64_t>(tok) * a.dt_raw_stride) + h];
              EvalFusedDt(raw, dt_bias_h, a_h, a.has_dt_clamp, a.dt_min, a.dt_max, dt_val,
                          gate_val);
              decay = expf(gate_val);
            } else {
              decay = expf(a.gate[(static_cast<std::int64_t>(tok) * a.sg2) + (h * a.sg1)]);
              dt_val = a.dt[(static_cast<std::int64_t>(tok) * a.sb2) + (h * a.sb1)];
            }
          }
          dt_val = __shfl_sync(0xffffffffu, dt_val, 0);
          decay = __shfl_sync(0xffffffffu, decay, 0);
          const float dtx = dt_val * x_val;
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
    }
  }
  ggml_cuda_pdl_lc();
}

// -------------------------------------------------------- SsmOwnersConvScan

constexpr int kSsmConvScanMaxGroups = 64;

__device__ __forceinline__ unsigned int AtomicIncAcqRelGpu(unsigned int* ptr) {
  unsigned int prev = 0;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(prev) : "l"(ptr) : "memory");
  return prev;
}

constexpr int kSsmConvScanMaxSmemX = 256;

struct SsmOwnersConvScanArgs {
  const float* xbc;
  const float* conv_w;
  const float* conv_bias;
  const float* gate;  // precomputed gate when !fused_dt; dt_raw when fused_dt
  const float* dt;    // precomputed dt when !fused_dt; dt_bias when fused_dt
  const float* d_head;
  const float* a_head;  // A [heads] when fused_dt, else nullptr
  float* dst;
  float* histories[kSsmOwnersMax];
  void* states[kSsmOwnersMax];
  unsigned int* arrival_counters;  // per-LaunchContext [kSsmOwnersMax * kSsmConvScanMaxGroups]
  int owners;
  int heads;
  int qk_heads;
  int sv;
  int d_inner;
  int heads_per_cta;
  int sv_per_cta;
  std::int64_t xbc_stride;
  std::int64_t sg1, sg2, sb1, sb2;
  std::int64_t dt_raw_stride;
  bool fused_dt;
  bool has_dt_clamp;
  float dt_min;
  float dt_max;
};

template <typename TState>
__global__ void __launch_bounds__(256, 6) SsmOwnersConvScanKernel(const SsmOwnersConvScanArgs a) {
  const int h0 = static_cast<int>(blockIdx.x) * a.heads_per_cta;
  const int col0 = static_cast<int>(blockIdx.y) * a.sv_per_cta;
  const int col_end = min(col0 + a.sv_per_cta, a.sv);
  const int col_count = col_end - col0;
  const int o = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int heads_per_group = a.heads / a.qk_heads;
  const int hq = h0 / heads_per_group;
  const int total_ctas_per_hq = (heads_per_group / a.heads_per_cta) * static_cast<int>(gridDim.y);

  __shared__ float smem_bc[256];
  __shared__ float smem_x[kSsmConvScanMaxSmemX];
  __shared__ float smem_y[kSsmConvScanMaxSmemX];
  __shared__ float smem_dt;
  __shared__ float smem_decay;
  __shared__ float smem_d;
  __shared__ int smem_is_last;

  // 1. Prefetch producer-independent B/C conv weights and bias into L2 before
  //    waiting on PDL sync so they overlap the upstream projection tail without
  //    issuing LDG before ACQBULK (RE-069 / pdl_audit.py).
  const int bc_ch = (tid < 128) ? (a.d_inner + (hq * 128) + tid)
                                : (a.d_inner + (a.qk_heads * 128) + (hq * 128) + (tid - 128));
  const float* const bw_ptr = a.conv_w + (static_cast<std::int64_t>(bc_ch) * 4);
  if ((tid & 7) == 0) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(bw_ptr));
  }
  if (a.conv_bias != nullptr && (tid & 31) == 0) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(a.conv_bias + bc_ch));
  }

  // Wait for upstream producers (xbc / dt_raw and any prior owner history write)
  // before reading mutable histories or xbc. Avoid __ldg() here so NVCC cannot
  // hoist LDG.E.CONSTANT above ACQBULK (RE-069).
  ggml_cuda_pdl_sync();
  asm volatile("" : : : "memory");
  const float4 bw = ((reinterpret_cast<std::uintptr_t>(bw_ptr) & 15U) == 0U)
                        ? *reinterpret_cast<const float4*>(bw_ptr)
                        : make_float4(bw_ptr[0], bw_ptr[1], bw_ptr[2], bw_ptr[3]);
  const float bbias = a.conv_bias != nullptr ? a.conv_bias[bc_ch] : 0.0f;
  float* bhist = a.histories[o] + (static_cast<std::int64_t>(bc_ch) * 3);
  const float bh0 = bhist[0];
  const float bh1 = bhist[1];
  const float bh2 = bhist[2];
  const float bx = a.xbc[(static_cast<std::int64_t>(o) * a.xbc_stride) + bc_ch];
  const float br = fmaf(bw.w, bx, fmaf(bw.z, bh2, fmaf(bw.y, bh1, fmaf(bw.x, bh0, bbias))));
  smem_bc[tid] = SiluF32(br);
  __syncthreads();

  // Synchronize across all CTAs sharing (o, hq) so the last CTA writes the
  // updated B/C histories after every peer has loaded the prior values.
  // Each (o, hq) counter sits on its own 128-byte cache line.
  if (tid == 0) {
    if (total_ctas_per_hq == 1) {
      smem_is_last = 1;
    } else {
      const std::size_t slot =
          static_cast<std::size_t>((o * a.qk_heads) + hq) * LaunchContext::kSsmArrivalStride;
      const unsigned int prev = AtomicIncAcqRelGpu(&a.arrival_counters[slot]);
      if (prev == static_cast<unsigned int>(total_ctas_per_hq - 1)) {
        a.arrival_counters[slot] = 0u;
        __threadfence();
        smem_is_last = 1;
      } else {
        smem_is_last = 0;
      }
    }
  }
  __syncthreads();
  if (smem_is_last != 0) {
    bhist[0] = bh1;
    bhist[1] = bh2;
    bhist[2] = bx;
  }

  // Hoist the L2 eviction policy and state alignment check once for all heads
  // and sv columns handled by this CTA. B and C stay in SMEM (128-bit
  // conflict-free loads) to keep register pressure <= 40 regs/thread with
  // 0 spills (6 CTAs/SM = 100% occupancy on sm_121).
  const std::uint64_t evict_policy = CreateEvictFirstPolicy();
  void* const state_owner = a.states[o];
  const bool state_aligned = (reinterpret_cast<std::uintptr_t>(state_owner) & 15U) == 0U;

  // 2. For each head owned by this CTA (all in the same B/C group hq),
  //    compute all col_count x channels + dt/decay in parallel, then sweep
  //    the sk=128 SSD recurrence across 8 warps with double-buffered state
  //    loads and coalesced output stores.
  for (int hi = 0; hi < a.heads_per_cta; ++hi) {
    if (hi > 0) {
      __syncthreads();
    }
    const int h = h0 + hi;
    if (tid < col_count) {
      const int ch_x = (h * a.sv) + col0 + tid;
      const float4 xw = LoadConvW4(a.conv_w, static_cast<std::int64_t>(ch_x));
      const float xbias = a.conv_bias != nullptr ? __ldg(a.conv_bias + ch_x) : 0.0f;
      float* xhist = a.histories[o] + (static_cast<std::int64_t>(ch_x) * 3);
      const float xh0 = xhist[0];
      const float xh1 = xhist[1];
      const float xh2 = xhist[2];
      const float xx = a.xbc[(static_cast<std::int64_t>(o) * a.xbc_stride) + ch_x];
      const float xr = fmaf(xw.w, xx, fmaf(xw.z, xh2, fmaf(xw.y, xh1, fmaf(xw.x, xh0, xbias))));
      smem_x[tid] = SiluF32(xr);
      xhist[0] = xh1;
      xhist[1] = xh2;
      xhist[2] = xx;
    }
    if (tid == 0) {
      float dt_val = 0.0f;
      float decay = 0.0f;
      if (a.fused_dt) {
        float gate_val = 0.0f;
        const float raw = a.gate[(static_cast<std::int64_t>(o) * a.dt_raw_stride) + h];
        EvalFusedDt(raw, a.dt[h], a.a_head[h], a.has_dt_clamp, a.dt_min, a.dt_max, dt_val,
                    gate_val);
        decay = expf(gate_val);
      } else {
        decay = expf(a.gate[(static_cast<std::int64_t>(o) * a.sg2) + (h * a.sg1)]);
        dt_val = a.dt[(static_cast<std::int64_t>(o) * a.sb2) + (h * a.sb1)];
      }
      smem_dt = dt_val;
      smem_decay = decay;
      smem_d = a.d_head[h];
    }
    __syncthreads();

    const float dt_val = smem_dt;
    const float decay = smem_decay;

    int col_local = warp;
    if (col_local < col_count) {
      if constexpr (std::is_same_v<TState, SsmBlockQ16_0>) {
        auto* blk_ptr = static_cast<SsmBlockQ16_0*>(state_owner) +
                        (static_cast<std::int64_t>(h) * a.sv) + col0 + col_local;
        float4 st = LoadQ16_0Lane4(blk_ptr, lane, evict_policy);
        while (col_local < col_count) {
          const int next_local = col_local + 8;
          float4 st_next{};
          if (next_local < col_count) {
            st_next = LoadQ16_0Lane4(blk_ptr + 8, lane, evict_policy);
          }
          const float dtx = dt_val * smem_x[col_local];
          const float4 bv = *reinterpret_cast<const float4*>(&smem_bc[lane * 4]);
          st.x = fmaf(bv.x, dtx, st.x * decay);
          st.y = fmaf(bv.y, dtx, st.y * decay);
          st.z = fmaf(bv.z, dtx, st.z * decay);
          st.w = fmaf(bv.w, dtx, st.w * decay);
          const float4 cv = *reinterpret_cast<const float4*>(&smem_bc[128 + (lane * 4)]);
          float acc = fmaf(st.x, cv.x, fmaf(st.y, cv.y, fmaf(st.z, cv.z, st.w * cv.w)));
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
          }
          StoreQ16_0Lane4(blk_ptr, st, lane, evict_policy);
          if (lane == 0) {
            smem_y[col_local] = acc;
          }
          col_local = next_local;
          blk_ptr += 8;
          st = st_next;
        }
      } else if constexpr (std::is_same_v<TState, __half>) {
        __half* state_ptr = static_cast<__half*>(state_owner) +
                            (((static_cast<std::int64_t>(h) * a.sv) + col0 + col_local) * 128) +
                            (lane * 4);
        float4 st = LoadF16Lane4(state_ptr, evict_policy);
        while (col_local < col_count) {
          const int next_local = col_local + 8;
          float4 st_next{};
          if (next_local < col_count) {
            st_next = LoadF16Lane4(state_ptr + 1024, evict_policy);
          }
          const float dtx = dt_val * smem_x[col_local];
          const float4 bv = *reinterpret_cast<const float4*>(&smem_bc[lane * 4]);
          st.x = fmaf(bv.x, dtx, st.x * decay);
          st.y = fmaf(bv.y, dtx, st.y * decay);
          st.z = fmaf(bv.z, dtx, st.z * decay);
          st.w = fmaf(bv.w, dtx, st.w * decay);
          const float4 cv = *reinterpret_cast<const float4*>(&smem_bc[128 + (lane * 4)]);
          float acc = fmaf(st.x, cv.x, fmaf(st.y, cv.y, fmaf(st.z, cv.z, st.w * cv.w)));
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
          }
          StoreF16Lane4(state_ptr, st, evict_policy);
          if (lane == 0) {
            smem_y[col_local] = acc;
          }
          col_local = next_local;
          state_ptr += 1024;
          st = st_next;
        }
      } else {
        float* state_ptr = static_cast<float*>(state_owner) +
                           (((static_cast<std::int64_t>(h) * a.sv) + col0 + col_local) * 128) +
                           (lane * 4);
        if (state_aligned) {
          float4 st = LoadStateV4EvictFirstPolicy(state_ptr, evict_policy);
          while (col_local < col_count) {
            const int next_local = col_local + 8;
            float4 st_next{};
            if (next_local < col_count) {
              st_next = LoadStateV4EvictFirstPolicy(state_ptr + 1024, evict_policy);
            }
            const float dtx = dt_val * smem_x[col_local];
            const float4 bv = *reinterpret_cast<const float4*>(&smem_bc[lane * 4]);
            st.x = fmaf(bv.x, dtx, st.x * decay);
            st.y = fmaf(bv.y, dtx, st.y * decay);
            st.z = fmaf(bv.z, dtx, st.z * decay);
            st.w = fmaf(bv.w, dtx, st.w * decay);
            const float4 cv = *reinterpret_cast<const float4*>(&smem_bc[128 + (lane * 4)]);
            float acc = fmaf(st.x, cv.x, fmaf(st.y, cv.y, fmaf(st.z, cv.z, st.w * cv.w)));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
              acc += __shfl_down_sync(0xffffffffu, acc, off);
            }
            StoreStateV4StreamingPolicy(state_ptr, st, evict_policy);
            if (lane == 0) {
              smem_y[col_local] = acc;
            }
            col_local = next_local;
            state_ptr += 1024;
            st = st_next;
          }
        } else {
          while (col_local < col_count) {
            float4 st = make_float4(state_ptr[0], state_ptr[1], state_ptr[2], state_ptr[3]);
            const float dtx = dt_val * smem_x[col_local];
            const float4 bv = *reinterpret_cast<const float4*>(&smem_bc[lane * 4]);
            st.x = fmaf(bv.x, dtx, st.x * decay);
            st.y = fmaf(bv.y, dtx, st.y * decay);
            st.z = fmaf(bv.z, dtx, st.z * decay);
            st.w = fmaf(bv.w, dtx, st.w * decay);
            const float4 cv = *reinterpret_cast<const float4*>(&smem_bc[128 + (lane * 4)]);
            float acc = fmaf(st.x, cv.x, fmaf(st.y, cv.y, fmaf(st.z, cv.z, st.w * cv.w)));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
              acc += __shfl_down_sync(0xffffffffu, acc, off);
            }
            state_ptr[0] = st.x;
            state_ptr[1] = st.y;
            state_ptr[2] = st.z;
            state_ptr[3] = st.w;
            if (lane == 0) {
              smem_y[col_local] = acc;
            }
            col_local += 8;
            state_ptr += 1024;
          }
        }
      }
    }
    __syncthreads();
    if (tid < col_count) {
      const int ch_x = (h * a.sv) + col0 + tid;
      a.dst[(static_cast<std::int64_t>(o) * a.d_inner) + ch_x] =
          fmaf(smem_x[tid], smem_d, smem_y[tid]);
    }
  }
  ggml_cuda_pdl_lc();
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
    const ggml_cuda_kernel_launch_params params(grid, dim3(256), 0, context.stream());
    if (node->type == GGML_TYPE_BF16) {
      ggml_cuda_kernel_launch(SsmGateNormKernel<true>, params, static_cast<const float*>(y->data),
                              static_cast<const float*>(z->data),
                              static_cast<const float*>(w->data), node->data, d_inner, groups, rows,
                              z_stride, eps);
    } else {
      ggml_cuda_kernel_launch(SsmGateNormKernel<false>, params, static_cast<const float*>(y->data),
                              static_cast<const float*>(z->data),
                              static_cast<const float*>(w->data), node->data, d_inner, groups, rows,
                              z_stride, eps);
    }
  });
}

std::expected<void, KernelFailure> RunSsmChunk(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSsmChunk(node); !checked) {
    return checked;
  }
  const ggml_type state_type = node->src[5]->type;
  const bool raised = state_type == GGML_TYPE_I16   ? RaisedSsmChunkedFused<SsmBlockQ16_0>()
                      : state_type == GGML_TYPE_F16 ? RaisedSsmChunkedFused<__half>()
                                                    : RaisedSsmChunkedFused<float>();
  if (!raised) {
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
    const int flags = static_cast<int>(LlmpOpInt(node, 4));
    const bool has_bias = (flags & 1) != 0;
    const bool fused_dt = (flags & 2) != 0;
    const bool has_dt_clamp = (flags & 4) != 0;
    float dt_min = 0.0f;
    float dt_max = 0.0f;
    std::memcpy(&dt_min, reinterpret_cast<const char*>(node->op_params) + kOpParamsOffset + 20,
                sizeof(dt_min));
    std::memcpy(&dt_max, reinterpret_cast<const char*>(node->op_params) + kOpParamsOffset + 24,
                sizeof(dt_max));
    const ggml_tensor* xbc = node->src[0];
    const ggml_tensor* hist = node->src[1];
    const ggml_tensor* conv_w = node->src[2];
    const ggml_tensor* s3 = node->src[3];
    const ggml_tensor* s4 = node->src[4];
    const ggml_tensor* state = node->src[5];
    const ggml_tensor* d_head = node->src[6];
    const ggml_tensor* a_head = fused_dt ? node->src[7] : nullptr;
    const ggml_tensor* conv_bias = has_bias ? node->src[7 + (fused_dt ? 1 : 0)] : nullptr;
    const int tokens = static_cast<int>(xbc->ne[1]);
    const int d_inner = heads * head_dim;
    auto* dst = static_cast<float*>(node->data);
    const SsmFusedChunkArgs args{
        .xbc = static_cast<const float*>(xbc->data),
        .history = static_cast<const float*>(hist->data),
        .conv_w = static_cast<const float*>(conv_w->data),
        .conv_bias = conv_bias != nullptr ? static_cast<const float*>(conv_bias->data) : nullptr,
        .gate = static_cast<const float*>(s3->data),
        .dt = static_cast<const float*>(s4->data),
        .a_head = a_head != nullptr ? static_cast<const float*>(a_head->data) : nullptr,
        .state_in = state->data,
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
        .sg1 = fused_dt ? 0 : static_cast<std::int64_t>(s3->nb[1] / sizeof(float)),
        .sg2 = fused_dt ? 0 : static_cast<std::int64_t>(s3->nb[2] / sizeof(float)),
        .sb1 = fused_dt ? 0 : static_cast<std::int64_t>(s4->nb[1] / sizeof(float)),
        .sb2 = fused_dt ? 0 : static_cast<std::int64_t>(s4->nb[2] / sizeof(float)),
        .dt_raw_stride = fused_dt ? static_cast<std::int64_t>(s3->nb[1] / sizeof(float)) : 0,
        .fused_dt = fused_dt,
        .has_dt_clamp = has_dt_clamp,
        .dt_min = dt_min,
        .dt_max = dt_max,
    };
    const dim3 grid(static_cast<unsigned>(heads), static_cast<unsigned>(head_dim / kBV));
    if (state->type == GGML_TYPE_I16) {
      SsmChunkedFusedKernel<SsmBlockQ16_0>
          <<<grid, kThreads, sizeof(SsmFusedSmem), context.stream()>>>(args);
    } else if (state->type == GGML_TYPE_F16) {
      SsmChunkedFusedKernel<__half>
          <<<grid, kThreads, sizeof(SsmFusedSmem), context.stream()>>>(args);
    } else {
      SsmChunkedFusedKernel<float>
          <<<grid, kThreads, sizeof(SsmFusedSmem), context.stream()>>>(args);
    }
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
    const ggml_cuda_kernel_launch_params params(grid, dim3(256), 0, context.stream());
    ggml_cuda_kernel_launch(SsmOwnersConvKernel, params, args);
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
    const int flags = static_cast<int>(LlmpOpInt(node, 5));
    const bool fused_dt = (flags & 1) != 0;
    const bool has_dt_clamp = (flags & 2) != 0;
    float dt_min = 0.0f;
    float dt_max = 0.0f;
    std::memcpy(&dt_min, reinterpret_cast<const char*>(node->op_params) + kOpParamsOffset + 24,
                sizeof(dt_min));
    std::memcpy(&dt_max, reinterpret_cast<const char*>(node->op_params) + kOpParamsOffset + 28,
                sizeof(dt_max));
    const ggml_tensor* conv = node->src[0];
    const ggml_tensor* s1 = node->src[1];
    const ggml_tensor* s2 = node->src[2];
    const ggml_tensor* d_head = node->src[3];
    const ggml_tensor* a_head = fused_dt ? node->src[4 + owners] : nullptr;
    SsmOwnersScanArgs args{};
    args.conv = static_cast<const float*>(conv->data);
    args.gate = static_cast<const float*>(s1->data);
    args.dt = static_cast<const float*>(s2->data);
    args.d_head = static_cast<const float*>(d_head->data);
    args.a_head = a_head != nullptr ? static_cast<const float*>(a_head->data) : nullptr;
    args.dst = static_cast<float*>(node->data);
    for (int o = 0; o < owners; ++o) {
      args.states[o] = node->src[4 + o]->data;
    }
    args.owners = owners;
    args.rows_per_owner = static_cast<int>(conv->ne[1]) / owners;
    args.heads = heads;
    args.qk_heads = groups;
    args.sv = head_dim;
    args.sk = state_size;
    args.d_inner = heads * head_dim;
    args.conv_ch = static_cast<int>(conv->ne[0]);
    args.sg1 = fused_dt ? 0 : static_cast<std::int64_t>(s1->nb[1] / sizeof(float));
    args.sg2 = fused_dt ? 0 : static_cast<std::int64_t>(s1->nb[2] / sizeof(float));
    args.sb1 = fused_dt ? 0 : static_cast<std::int64_t>(s2->nb[1] / sizeof(float));
    args.sb2 = fused_dt ? 0 : static_cast<std::int64_t>(s2->nb[2] / sizeof(float));
    args.dt_raw_stride = fused_dt ? static_cast<std::int64_t>(s1->nb[1] / sizeof(float)) : 0;
    args.fused_dt = fused_dt;
    args.has_dt_clamp = has_dt_clamp;
    args.dt_min = dt_min;
    args.dt_max = dt_max;
    const dim3 grid(static_cast<unsigned>(heads), static_cast<unsigned>((head_dim + 7) / 8),
                    static_cast<unsigned>(owners));
    const ggml_cuda_kernel_launch_params params(grid, dim3(256), 0, context.stream());
    const ggml_type state_type = node->src[4]->type;
    if (state_type == GGML_TYPE_I16) {
      ggml_cuda_kernel_launch(SsmOwnersScanKernel<SsmBlockQ16_0>, params, args);
    } else if (state_type == GGML_TYPE_F16) {
      ggml_cuda_kernel_launch(SsmOwnersScanKernel<__half>, params, args);
    } else {
      ggml_cuda_kernel_launch(SsmOwnersScanKernel<float>, params, args);
    }
  });
}

std::expected<void, KernelFailure> RunSsmOwnersConvScan(LaunchContext& launch, ggml_tensor* conv,
                                                        ggml_tensor* scan) {
  if (auto checked = CheckSsmOwnersConvScan(conv, scan); !checked) {
    return checked;
  }
  static_assert(LaunchContext::kSsmArrivalCounters >=
                static_cast<std::size_t>(kSsmOwnersMax * kSsmConvScanMaxGroups));
  auto counters = launch.EnsureSsmArrivalCounters();
  if (!counters) {
    return std::unexpected(counters.error());
  }
  unsigned int* const arrival_counters = *counters;
  return launch.Run(base::Bytes(0), [conv, scan,
                                     arrival_counters](ggml_backend_cuda_context& context) {
    const int owners = static_cast<int>(LlmpOpInt(conv, 0));
    const int has_bias = static_cast<int>(LlmpOpInt(conv, 1));
    const int heads = static_cast<int>(LlmpOpInt(scan, 1));
    const int head_dim = static_cast<int>(LlmpOpInt(scan, 2));
    const int groups = static_cast<int>(LlmpOpInt(scan, 4));
    const int flags = static_cast<int>(LlmpOpInt(scan, 5));
    const bool fused_dt = (flags & 1) != 0;
    const bool has_dt_clamp = (flags & 2) != 0;
    float dt_min = 0.0f;
    float dt_max = 0.0f;
    std::memcpy(&dt_min, reinterpret_cast<const char*>(scan->op_params) + kOpParamsOffset + 24,
                sizeof(dt_min));
    std::memcpy(&dt_max, reinterpret_cast<const char*>(scan->op_params) + kOpParamsOffset + 28,
                sizeof(dt_max));
    const ggml_tensor* xbc = conv->src[0];
    const ggml_tensor* conv_w = conv->src[1];
    const ggml_tensor* conv_bias = has_bias != 0 ? conv->src[2 + owners] : nullptr;
    const ggml_tensor* s1 = scan->src[1];
    const ggml_tensor* s2 = scan->src[2];
    const ggml_tensor* d_head = scan->src[3];
    const ggml_tensor* a_head = fused_dt ? scan->src[4 + owners] : nullptr;
    SsmOwnersConvScanArgs args{};
    args.xbc = static_cast<const float*>(xbc->data);
    args.conv_w = static_cast<const float*>(conv_w->data);
    args.conv_bias = conv_bias != nullptr ? static_cast<const float*>(conv_bias->data) : nullptr;
    args.gate = static_cast<const float*>(s1->data);
    args.dt = static_cast<const float*>(s2->data);
    args.d_head = static_cast<const float*>(d_head->data);
    args.a_head = a_head != nullptr ? static_cast<const float*>(a_head->data) : nullptr;
    args.dst = static_cast<float*>(scan->data);
    for (int o = 0; o < owners; ++o) {
      args.histories[o] = static_cast<float*>(conv->src[2 + o]->data);
      args.states[o] = scan->src[4 + o]->data;
    }
    const int heads_per_group = heads / groups;
    int heads_per_cta = 1;
    int sv_per_cta = head_dim;
    int sv_tiles = 1;
    if (head_dim <= kSsmConvScanMaxSmemX) {
      const int total_heads = owners * heads;
      if (total_heads >= 512 && (heads_per_group % 2) == 0) {
        heads_per_cta = 2;
      } else if ((total_heads < 128 && head_dim >= 16) || (total_heads <= 256 && head_dim >= 32)) {
        // Split sv into 2 tiles so moderate CTA counts (e.g., 256 heads at
        // C4) fill 48+ SMs with 512 CTAs and low wave-tail imbalance while
        // keeping 4+ double-buffered iterations per warp.
        sv_tiles = 2;
        sv_per_cta = (head_dim + sv_tiles - 1) / sv_tiles;
      }
    } else {
      sv_per_cta = kSsmConvScanMaxSmemX;
      sv_tiles = (head_dim + sv_per_cta - 1) / sv_per_cta;
    }
    args.arrival_counters = arrival_counters;
    args.owners = owners;
    args.heads = heads;
    args.qk_heads = groups;
    args.sv = head_dim;
    args.d_inner = heads * head_dim;
    args.heads_per_cta = heads_per_cta;
    args.sv_per_cta = sv_per_cta;
    args.xbc_stride = static_cast<std::int64_t>(xbc->nb[1] / sizeof(float));
    args.sg1 = fused_dt ? 0 : static_cast<std::int64_t>(s1->nb[1] / sizeof(float));
    args.sg2 = fused_dt ? 0 : static_cast<std::int64_t>(s1->nb[2] / sizeof(float));
    args.sb1 = fused_dt ? 0 : static_cast<std::int64_t>(s2->nb[1] / sizeof(float));
    args.sb2 = fused_dt ? 0 : static_cast<std::int64_t>(s2->nb[2] / sizeof(float));
    args.dt_raw_stride = fused_dt ? static_cast<std::int64_t>(s1->nb[1] / sizeof(float)) : 0;
    args.fused_dt = fused_dt;
    args.has_dt_clamp = has_dt_clamp;
    args.dt_min = dt_min;
    args.dt_max = dt_max;
    const dim3 grid(static_cast<unsigned>(heads / heads_per_cta), static_cast<unsigned>(sv_tiles),
                    static_cast<unsigned>(owners));
    const ggml_cuda_kernel_launch_params params(grid, dim3(256), 0, context.stream());
    const ggml_type state_type = scan->src[4]->type;
    if (state_type == GGML_TYPE_I16) {
      ggml_cuda_kernel_launch(SsmOwnersConvScanKernel<SsmBlockQ16_0>, params, args);
    } else if (state_type == GGML_TYPE_F16) {
      ggml_cuda_kernel_launch(SsmOwnersConvScanKernel<__half>, params, args);
    } else {
      ggml_cuda_kernel_launch(SsmOwnersConvScanKernel<float>, params, args);
    }
  });
}

}  // namespace llmp::kernels::ggml
