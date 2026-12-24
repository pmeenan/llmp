// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// BF16-offset affine decode and multi-projection kernels (M1, Sm86Vec128, Mn, Bit8 stream, Multi).

#include "kernels/decode/decode_affine_common.cuh"

namespace llmp::kernels::decode {

namespace {
using namespace affine_common;


// Track 2AU / 2BT: direct-register, SMEM-staged-x, zero-prepare M=1 GEMV for
// 4-bit bias-mode BF16-scale affine weights (MLX group=32 and group=64).
// Eliminates AffinePrepareKernel + 7/8 zero-padded m16n8k16 MMA columns at
// rows == 1, uses exact F32 activations (coherent non-__ldg loads per RE-069),
// LOP3 FP16 nibble unpack (0 I2F), 2-stage register prefetch, PDL, and optional
// register + c residual.


template <bool kGlu, std::uint32_t kOuts>
__global__ void __launch_bounds__(kAffineM1Warps * 32U) AffineBf16OffsetM1Kernel(const Args a) {
  constexpr std::uint32_t kRows = kGlu ? (kOuts * 2U) : kOuts;
  // Double-buffered SMEM staging of 1024 F32 activations per iter (32 chunks x 8 float4,
  // padded to stride 9 float4s = 36 floats/chunk for 0-bank-conflict LDS.128).
  __shared__ float4 x_smem[2][32 * 9];

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n0 = ((blockIdx.x * kAffineM1Warps) + warp) * kOuts;
  const bool active = (n0 < a.outputs);

  const std::uint8_t* w_ptr[kRows];
  const std::uint16_t* s_ptr[kRows];
  const std::uint16_t* b_ptr[kRows];
  if (active) {
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t out = min(n0 + o, a.outputs - 1U);
        const std::uint32_t rg = a.first + out;
        const std::uint32_t ru = a.first2 + out;
        w_ptr[o * 2U] = a.w.data + (static_cast<std::uint64_t>(rg) * a.w.row_bytes);
        w_ptr[(o * 2U) + 1U] = a.w2.data + (static_cast<std::uint64_t>(ru) * a.w2.row_bytes);
        const std::uint64_t sg = static_cast<std::uint64_t>(rg) * a.w.scale_row_bytes;
        const std::uint64_t su = static_cast<std::uint64_t>(ru) * a.w2.scale_row_bytes;
        s_ptr[o * 2U] = reinterpret_cast<const std::uint16_t*>(a.w.scales + sg);
        s_ptr[(o * 2U) + 1U] = reinterpret_cast<const std::uint16_t*>(a.w2.scales + su);
        b_ptr[o * 2U] = reinterpret_cast<const std::uint16_t*>(a.w.biases + sg);
        b_ptr[(o * 2U) + 1U] = reinterpret_cast<const std::uint16_t*>(a.w2.biases + su);
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t row = a.first + min(n0 + r, a.outputs - 1U);
        w_ptr[r] = a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes);
        const std::uint64_t soff = static_cast<std::uint64_t>(row) * a.w.scale_row_bytes;
        s_ptr[r] = reinterpret_cast<const std::uint16_t*>(a.w.scales + soff);
        b_ptr[r] = reinterpret_cast<const std::uint16_t*>(a.w.biases + soff);
      }
    }
  }

  const std::uint32_t chunks = a.w.k >> 5U;
  const std::uint32_t full_iters = chunks >> 5U;
  const bool grp32 = (a.w.group == 32U);
  const bool sb_al4 = ((a.w.scale_row_bytes & 3U) == 0U) &&
                      ((reinterpret_cast<std::uintptr_t>(a.w.scales) & 3U) == 0U) &&
                      ((reinterpret_cast<std::uintptr_t>(a.w.biases) & 3U) == 0U) &&
                      (!kGlu || (((a.w2.scale_row_bytes & 3U) == 0U) &&
                                 ((reinterpret_cast<std::uintptr_t>(a.w2.scales) & 3U) == 0U) &&
                                 ((reinterpret_cast<std::uintptr_t>(a.w2.biases) & 3U) == 0U)));

  // Coherent loads (no __ldg) so NVCC cannot hoist LDG.E.CONSTANT above ACQBULK (RE-069).
  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kRows], float (&sv)[kRows],
                          float (&bv)[kRows]) {
    const std::uint32_t grp = grp32 ? c : (c >> 1U);
    const std::uint32_t pair = grp >> 1U;
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      wc[r] = *reinterpret_cast<const uint4*>(w_ptr[r] + (static_cast<std::uint64_t>(c) << 4U));
      if (sb_al4) {
        const std::uint32_t sp = reinterpret_cast<const std::uint32_t*>(s_ptr[r])[pair];
        const std::uint32_t bp = reinterpret_cast<const std::uint32_t*>(b_ptr[r])[pair];
        sv[r] = __uint_as_float((grp & 1U) != 0U ? (sp & ~0xFFFFU) : (sp << 16U));
        bv[r] = __uint_as_float((grp & 1U) != 0U ? (bp & ~0xFFFFU) : (bp << 16U));
      } else {
        sv[r] = __uint_as_float(static_cast<std::uint32_t>(s_ptr[r][grp]) << 16U);
        bv[r] = __uint_as_float(static_cast<std::uint32_t>(b_ptr[r][grp]) << 16U);
      }
    }
  };

  // Overlap initial weight L2 prefetch with the preceding kernel's tail via PDL
  // without issuing LDG before ACQBULK (RE-069 / pdl_audit.py).
  if (full_iters > 0U && active && (lane & 7U) == 0U) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      asm volatile(
          "prefetch.global.L2 [%0];" ::"l"(w_ptr[r] + (static_cast<std::uint64_t>(lane) << 4U)));
    }
  }
  DecodePdlSync();
  uint4 wc_cur[kRows];
  float sv_cur[kRows];
  float bv_cur[kRows];
  if (full_iters > 0U && active) {
    load_w(lane, wc_cur, sv_cur, bv_cur);
  }

  const auto load_x_stage = [&](int stage, std::uint32_t base_chunk, std::uint32_t valid_chunks) {
    const auto* const x_base =
        reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(base_chunk) << 5U));
#pragma unroll
    for (std::uint32_t i = 0U; i < 2U; ++i) {
      const std::uint32_t idx = threadIdx.x + (i * (kAffineM1Warps * 32U));
      const std::uint32_t ch = idx >> 3U;
      const std::uint32_t vec = idx & 7U;
      if (ch < valid_chunks) {
        x_smem[stage][(ch * 9U) + vec] = x_base[idx];
      }
    }
  };

  const auto compute_chunk = [&](int stage, const uint4(&wc)[kRows], const float (&sv)[kRows],
                                 const float (&bv)[kRows], float (&acc)[kRows]) {
    const float4* const x4 = &x_smem[stage][lane * 9U];
    float sx = 0.0f;
    float qd[kRows];
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) qd[r] = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 xa = x4[2 * q];
      const float4 xb = x4[(2 * q) + 1];
      sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t word = (q == 0)   ? wc[r].x
                                   : (q == 1) ? wc[r].y
                                   : (q == 2) ? wc[r].z
                                              : wc[r].w;
        qd[r] += AffineM1Dot8(word, xa, xb);
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      acc[r] = fmaf(sv[r], qd[r], fmaf(bv[r], sx, acc[r]));
    }
  };

  float acc[kRows];
#pragma unroll
  for (std::uint32_t r = 0U; r < kRows; ++r) acc[r] = 0.0f;

  if (full_iters > 0U) {
    load_x_stage(0, 0U, 32U);
    __syncthreads();
  }
  for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
    const int cur_stage = static_cast<int>(iter & 1U);
    const int nxt_stage = cur_stage ^ 1;
    uint4 wc_nxt[kRows];
    float sv_nxt[kRows];
    float bv_nxt[kRows];
    if (iter + 1U < full_iters) {
      if (active) load_w(((iter + 1U) << 5U) + lane, wc_nxt, sv_nxt, bv_nxt);
      load_x_stage(nxt_stage, (iter + 1U) << 5U, 32U);
    }
    if (active) {
      compute_chunk(cur_stage, wc_cur, sv_cur, bv_cur, acc);
    }
    if (iter + 1U < full_iters) {
      __syncthreads();
      if (active) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          wc_cur[r] = wc_nxt[r];
          sv_cur[r] = sv_nxt[r];
          bv_cur[r] = bv_nxt[r];
        }
      }
    }
  }
  if ((chunks & 31U) != 0U) {
    const int tail_stage = static_cast<int>(full_iters & 1U);
    load_x_stage(tail_stage, full_iters << 5U, chunks & 31U);
    __syncthreads();
    const std::uint32_t c = (full_iters << 5U) + lane;
    if (active && c < chunks) {
      load_w(c, wc_cur, sv_cur, bv_cur);
      compute_chunk(tail_stage, wc_cur, sv_cur, bv_cur, acc);
    }
  }
  DecodePdlLc();

  if (!active) return;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], offset);
    }
  }
  if (lane == 0U) {
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t n = n0 + o;
        if (n < a.outputs) {
          const float g = acc[o * 2U] * RowScale(a.w, a.first + n);
          const float u = acc[(o * 2U) + 1U] * RowScale(a.w2, a.first2 + n);
          a.y[n] = Glu(a.glu, g, u, a.limit, a.up_limit);
        }
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t n = n0 + r;
        if (n < a.outputs) {
          float v = acc[r] * RowScale(a.w, a.first + n);
          if (a.c != nullptr) v += a.c[n];
          a.y[n] = v;
        }
      }
    }
  }
}



template <bool kGrp32>
struct AffineM1Sb;

template <>
struct AffineM1Sb<false> {
  std::uint32_t sb;  // low 16: BF16 scale, high 16: BF16 bias
};

template <>
struct AffineM1Sb<true> {
  std::uint32_t s;  // 2 packed BF16 scales
  std::uint32_t b;  // 2 packed BF16 biases
};

template <bool kGlu, bool kGrp32, std::uint32_t kOuts, int kBits = 4>
__global__ void __launch_bounds__(kAffineM1Warps * 32U, 4)
    AffineBf16OffsetM1Vec256Kernel(const Args a) {
  static_assert(kBits == 4 || kBits == 5 || kBits == 6 || kBits == 8);
  constexpr std::uint32_t kRows = kGlu ? (kOuts * 2U) : kOuts;
  constexpr std::uint64_t kStepBytes = static_cast<std::uint64_t>(8U * kBits);
  using Codes = AffineCodes64<kBits>;
  using Sb = AffineM1Sb<kGrp32>;
  // Double-buffered SMEM staging of 2048 F32 activations per iter (32 x 64-weight blocks,
  // padded by +1 float4 = 68 floats/block for 0-bank-conflict LDS.128).
  __shared__ float4 x_smem[2][32][16 + 1];

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n0 = ((blockIdx.x * kAffineM1Warps) + warp) * kOuts;
  const bool active = (n0 < a.outputs);
  const std::uint32_t max_o = active ? (a.outputs - 1U - n0) : 0U;

  // Compact base pointers (3 for plain, 6 for GLU) to keep REG <= 128 -> 4 CTAs/SM on GB10.
  const std::uint32_t base_r0 = active ? (a.first + n0) : 0U;
  const std::uint8_t* const w0_base =
      a.w.data + (static_cast<std::uint64_t>(base_r0) * a.w.row_bytes);
  const std::uint8_t* const s0_base =
      a.w.scales + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint8_t* const b0_base =
      a.w.biases + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint32_t base_r1 = (kGlu && active) ? (a.first2 + n0) : 0U;
  const std::uint8_t* const w1_base =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(base_r1) * a.w2.row_bytes)) : nullptr;
  const std::uint8_t* const s1_base =
      kGlu ? (a.w2.scales + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;
  const std::uint8_t* const b1_base =
      kGlu ? (a.w2.biases + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;

  const std::uint32_t groups = a.w.k >> 6U;
  const std::uint32_t full_iters = groups >> 5U;
  const std::uint32_t tail = groups & 31U;

  // Coherent scale/bias loads (no __ldg) so NVCC cannot hoist LDG.E.CONSTANT above ACQBULK
  // (RE-069).
  const auto load_w = [&](std::uint32_t g, Codes(&wc)[kRows], Sb(&sb)[kRows]) {
    const std::uint64_t w_goff = static_cast<std::uint64_t>(g) * kStepBytes;
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t ro = min(o, max_o);
        const std::uint64_t woff0 = (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_goff;
        const std::uint64_t woff1 = (static_cast<std::uint64_t>(ro) * a.w2.row_bytes) + w_goff;
        const std::uint64_t soff0 = static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes;
        const std::uint64_t soff1 = static_cast<std::uint64_t>(ro) * a.w2.scale_row_bytes;
        wc[o * 2U] = LoadAffineCodes64NoAlloc<kBits>(w0_base + woff0);
        wc[(o * 2U) + 1U] = LoadAffineCodes64NoAlloc<kBits>(w1_base + woff1);
        if constexpr (kGrp32) {
          sb[o * 2U].s = reinterpret_cast<const std::uint32_t*>(s0_base + soff0)[g];
          sb[o * 2U].b = reinterpret_cast<const std::uint32_t*>(b0_base + soff0)[g];
          sb[(o * 2U) + 1U].s = reinterpret_cast<const std::uint32_t*>(s1_base + soff1)[g];
          sb[(o * 2U) + 1U].b = reinterpret_cast<const std::uint32_t*>(b1_base + soff1)[g];
        } else {
          const std::uint32_t sg = reinterpret_cast<const std::uint16_t*>(s0_base + soff0)[g];
          const std::uint32_t bg = reinterpret_cast<const std::uint16_t*>(b0_base + soff0)[g];
          const std::uint32_t su = reinterpret_cast<const std::uint16_t*>(s1_base + soff1)[g];
          const std::uint32_t bu = reinterpret_cast<const std::uint16_t*>(b1_base + soff1)[g];
          sb[o * 2U].sb = sg | (bg << 16U);
          sb[(o * 2U) + 1U].sb = su | (bu << 16U);
        }
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t ro = min(r, max_o);
        const std::uint64_t woff = (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_goff;
        const std::uint64_t soff = static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes;
        wc[r] = LoadAffineCodes64NoAlloc<kBits>(w0_base + woff);
        if constexpr (kGrp32) {
          sb[r].s = reinterpret_cast<const std::uint32_t*>(s0_base + soff)[g];
          sb[r].b = reinterpret_cast<const std::uint32_t*>(b0_base + soff)[g];
        } else {
          const std::uint32_t sv = reinterpret_cast<const std::uint16_t*>(s0_base + soff)[g];
          const std::uint32_t bv = reinterpret_cast<const std::uint16_t*>(b0_base + soff)[g];
          sb[r].sb = sv | (bv << 16U);
        }
      }
    }
  };

  // Overlap initial weight L2 prefetch with the preceding kernel's tail via PDL
  // without issuing LDG before ACQBULK (RE-069 / pdl_audit.py).
  if (active && (full_iters > 0U || lane < tail) && (lane & 3U) == 0U) {
    const std::uint64_t w_goff = static_cast<std::uint64_t>(lane) * kStepBytes;
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t ro = min(o, max_o);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(
            w0_base + (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_goff));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(
            w1_base + (static_cast<std::uint64_t>(ro) * a.w2.row_bytes) + w_goff));
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t ro = min(r, max_o);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(
            w0_base + (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_goff));
      }
    }
  }
  DecodePdlSync();
  Codes wc_cur[kRows];
  Sb sb_cur[kRows];
  if (full_iters > 0U) {
    if (active) load_w(lane, wc_cur, sb_cur);
  } else if (active && lane < tail) {
    load_w(lane, wc_cur, sb_cur);
  }

  const auto load_x_stage = [&](int stage, std::uint32_t base_grp, std::uint32_t valid_grps) {
    const auto* const x_base =
        reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(base_grp) << 6U));
#pragma unroll
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      const std::uint32_t idx = threadIdx.x + (i * (kAffineM1Warps * 32U));
      const std::uint32_t grp = idx >> 4U;
      const std::uint32_t vec = idx & 15U;
      if (grp < valid_grps) {
        x_smem[stage][grp][vec] = x_base[idx];
      }
    }
  };

  const auto compute_chunk = [&](int stage, const Codes(&wc)[kRows], const Sb(&sb)[kRows],
                                 float (&acc)[kRows]) {
    const float4* const x4 = x_smem[stage][lane];
    float sx0 = 0.0f;
    float qd0[kRows];
    if constexpr (kBits == 4) {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) qd0[r] = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa = x4[2 * q];
        const float4 xb = x4[(2 * q) + 1];
        sx0 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].v.lo.x
                                     : (q == 1) ? wc[r].v.lo.y
                                     : (q == 2) ? wc[r].v.lo.z
                                                : wc[r].v.lo.w;
          qd0[r] += AffineM1Dot8(word, xa, xb);
        }
      }
    } else {
      sx0 = AffineSum32(x4);
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        qd0[r] = AffineDot32Half<kBits>(wc[r], 0, x4);
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      float sv;
      float bv;
      if constexpr (kGrp32) {
        sv = __uint_as_float(sb[r].s << 16U);
        bv = __uint_as_float(sb[r].b << 16U);
      } else {
        sv = __uint_as_float(sb[r].sb << 16U);
        bv = __uint_as_float(sb[r].sb & ~0xFFFFU);
      }
      acc[r] = fmaf(sv, qd0[r], fmaf(bv, sx0, acc[r]));
    }
    float sx1 = 0.0f;
    float qd1[kRows];
    if constexpr (kBits == 4) {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) qd1[r] = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa = x4[8 + (2 * q)];
        const float4 xb = x4[8 + (2 * q) + 1];
        sx1 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].v.hi.x
                                     : (q == 1) ? wc[r].v.hi.y
                                     : (q == 2) ? wc[r].v.hi.z
                                                : wc[r].v.hi.w;
          qd1[r] += AffineM1Dot8(word, xa, xb);
        }
      }
    } else {
      sx1 = AffineSum32(x4 + 8);
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        qd1[r] = AffineDot32Half<kBits>(wc[r], 1, x4 + 8);
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      float sv;
      float bv;
      if constexpr (kGrp32) {
        sv = __uint_as_float(sb[r].s & ~0xFFFFU);
        bv = __uint_as_float(sb[r].b & ~0xFFFFU);
      } else {
        sv = __uint_as_float(sb[r].sb << 16U);
        bv = __uint_as_float(sb[r].sb & ~0xFFFFU);
      }
      acc[r] = fmaf(sv, qd1[r], fmaf(bv, sx1, acc[r]));
    }
  };

  float acc[kRows];
#pragma unroll
  for (std::uint32_t r = 0U; r < kRows; ++r) acc[r] = 0.0f;

  if (full_iters == 0U) {
    load_x_stage(0, 0U, tail);
    __syncthreads();
    if (active && lane < tail) {
      compute_chunk(0, wc_cur, sb_cur, acc);
    }
  } else {
    load_x_stage(0, 0U, 32U);
    __syncthreads();
    for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
      const int cur_stage = static_cast<int>(iter & 1U);
      const int nxt_stage = cur_stage ^ 1;
      Codes wc_nxt[kRows];
      Sb sb_nxt[kRows];
      if (iter + 1U < full_iters) {
        if (active) load_w(((iter + 1U) << 5U) + lane, wc_nxt, sb_nxt);
        load_x_stage(nxt_stage, (iter + 1U) << 5U, 32U);
      } else if (tail != 0U) {
        if (active && lane < tail) load_w((full_iters << 5U) + lane, wc_nxt, sb_nxt);
        load_x_stage(nxt_stage, full_iters << 5U, tail);
      }
      if (active) {
        compute_chunk(cur_stage, wc_cur, sb_cur, acc);
      }
      if (iter + 1U < full_iters) {
        __syncthreads();
        if (active) {
#pragma unroll
          for (std::uint32_t r = 0U; r < kRows; ++r) {
            wc_cur[r] = wc_nxt[r];
            sb_cur[r] = sb_nxt[r];
          }
        }
      } else if (tail != 0U) {
        __syncthreads();
        if (active && lane < tail) {
          compute_chunk(nxt_stage, wc_nxt, sb_nxt, acc);
        }
      }
    }
  }
  DecodePdlLc();

  if (!active) return;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], offset);
    }
  }
  if (lane == 0U) {
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t n = n0 + o;
        if (n < a.outputs) {
          const float g = acc[o * 2U] * RowScale(a.w, a.first + n);
          const float u = acc[(o * 2U) + 1U] * RowScale(a.w2, a.first2 + n);
          a.y[n] = Glu(a.glu, g, u, a.limit, a.up_limit);
        }
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t n = n0 + r;
        if (n < a.outputs) {
          float v = acc[r] * RowScale(a.w, a.first + n);
          if (a.c != nullptr) v += a.c[n];
          a.y[n] = v;
        }
      }
    }
  }
}

__device__ __forceinline__ uint4 LoadAffine128Stream(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
#else
  return *reinterpret_cast<const uint4*>(ptr);
#endif
}

// Direct-register, SMEM-staged exact-F32, 100%-coalesced streaming uint4
// (16 B/lane = 32 weights/lane, 512 B/warp = 4 consecutive cache lines)
// GEMV/small-M (M=1..4) for MLX BF16-offset 4-bit affine weights (g32/g64)
// on Ampere (sm_80..sm_89). Bit-exact D-092 row-invariant across M=1..4.
template <std::uint32_t kM, bool kGlu, std::uint32_t kOuts>
__global__ void __launch_bounds__(kAffineM1Warps * 32U, (kM <= 2U) ? 4 : 3)
    AffineBf16OffsetSm86Vec128Kernel(const Args a) {
  constexpr std::uint32_t kRows = kGlu ? (kOuts * 2U) : kOuts;
  constexpr std::uint32_t kStages = (kM <= 2U) ? 2U : 1U;
  __shared__ float4 x_smem[kStages][kM][32 * 9];

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n0 = ((blockIdx.x * kAffineM1Warps) + warp) * kOuts;
  const bool active = (n0 < a.outputs);
  const std::uint32_t max_o = active ? (a.outputs - 1U - n0) : 0U;

  const std::uint32_t base_r0 = active ? (a.first + n0) : 0U;
  const std::uint8_t* const w0_base =
      a.w.data + (static_cast<std::uint64_t>(base_r0) * a.w.row_bytes);
  const std::uint8_t* const s0_base =
      a.w.scales + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint8_t* const b0_base =
      a.w.biases + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint32_t base_r1 = (kGlu && active) ? (a.first2 + n0) : 0U;
  const std::uint8_t* const w1_base =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(base_r1) * a.w2.row_bytes)) : nullptr;
  const std::uint8_t* const s1_base =
      kGlu ? (a.w2.scales + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;
  const std::uint8_t* const b1_base =
      kGlu ? (a.w2.biases + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;

  const std::uint32_t grp_shift = (a.w.group == 64U) ? 1U : 0U;
  const std::uint32_t chunks = a.w.k >> 5U;
  const std::uint32_t full_iters = chunks >> 5U;
  const std::uint32_t tail = chunks & 31U;

  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kRows], std::uint32_t (&sb)[kRows]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t grp = c >> grp_shift;
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t ro = min(o, max_o);
        const std::uint64_t woff0 = (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff;
        const std::uint64_t woff1 = (static_cast<std::uint64_t>(ro) * a.w2.row_bytes) + w_coff;
        const std::uint64_t soff0 = static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes;
        const std::uint64_t soff1 = static_cast<std::uint64_t>(ro) * a.w2.scale_row_bytes;
        wc[o * 2U] = LoadAffine128Stream(w0_base + woff0);
        wc[(o * 2U) + 1U] = LoadAffine128Stream(w1_base + woff1);
        const std::uint32_t sg = reinterpret_cast<const std::uint16_t*>(s0_base + soff0)[grp];
        const std::uint32_t bg = reinterpret_cast<const std::uint16_t*>(b0_base + soff0)[grp];
        const std::uint32_t su = reinterpret_cast<const std::uint16_t*>(s1_base + soff1)[grp];
        const std::uint32_t bu = reinterpret_cast<const std::uint16_t*>(b1_base + soff1)[grp];
        sb[o * 2U] = sg | (bg << 16U);
        sb[(o * 2U) + 1U] = su | (bu << 16U);
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t ro = min(r, max_o);
        const std::uint64_t woff = (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff;
        const std::uint64_t soff = static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes;
        wc[r] = LoadAffine128Stream(w0_base + woff);
        const std::uint32_t sv = reinterpret_cast<const std::uint16_t*>(s0_base + soff)[grp];
        const std::uint32_t bv = reinterpret_cast<const std::uint16_t*>(b0_base + soff)[grp];
        sb[r] = sv | (bv << 16U);
      }
    }
  };

  DecodePdlSync();
  uint4 wc_cur[kRows];
  std::uint32_t sb_cur[kRows];
  if constexpr (kStages == 2U) {
    if (full_iters > 0U) {
      if (active) load_w(lane, wc_cur, sb_cur);
    } else if (active && lane < tail) {
      load_w(lane, wc_cur, sb_cur);
    }
  }

  const auto load_x_stage = [&](int stage, std::uint32_t base_chunk, std::uint32_t valid_chunks) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      const auto* const x_base =
          reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(m) * a.x_stride) +
                                          (static_cast<std::uint64_t>(base_chunk) << 5U));
#pragma unroll
      for (std::uint32_t i = 0U; i < 2U; ++i) {
        const std::uint32_t idx = threadIdx.x + (i * (kAffineM1Warps * 32U));
        const std::uint32_t ch = idx >> 3U;
        const std::uint32_t vec = idx & 7U;
        if (ch < valid_chunks) {
          x_smem[stage][m][(ch * 9U) + vec] = x_base[idx];
        }
      }
    }
  };

  const auto compute_chunk = [&](int stage, const uint4(&wc)[kRows],
                                 const std::uint32_t (&sb)[kRows], float (&acc)[kM][kRows]) {
    float sx[kM];
    float qd[kM][kRows];
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      sx[m] = 0.0f;
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) qd[m][r] = 0.0f;
    }
    if constexpr (kM == 1U) {
      const float4* const x4 = &x_smem[stage][0][lane * 9U];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa = x4[2 * q];
        const float4 xb = x4[(2 * q) + 1];
        sx[0] += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].x
                                     : (q == 1) ? wc[r].y
                                     : (q == 2) ? wc[r].z
                                                : wc[r].w;
          qd[0][r] += AffineM1Dot8(word, xa, xb);
        }
      }
    } else {
      // Unpack each weight word ONCE and reuse across all kM tokens.
#pragma unroll
      for (int q = 0; q < 4; ++q) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].x
                                     : (q == 1) ? wc[r].y
                                     : (q == 2) ? wc[r].z
                                                : wc[r].w;
          const float2 p0 = AffineUnpack2F16(word);
          const float2 p1 = AffineUnpack2F16(word >> 4U);
          const float2 p2 = AffineUnpack2F16(word >> 8U);
          const float2 p3 = AffineUnpack2F16(word >> 12U);
#pragma unroll
          for (std::uint32_t m = 0U; m < kM; ++m) {
            const float4* const x4 = &x_smem[stage][m][lane * 9U];
            const float4 xa = x4[2 * q];
            const float4 xb = x4[(2 * q) + 1];
            if (r == 0U) {
              sx[m] += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
            }
            float s0 = fmaf(p0.x, xa.x, 0.0f);
            float s1 = fmaf(p0.y, xb.x, 0.0f);
            s0 = fmaf(p1.x, xa.y, s0);
            s1 = fmaf(p1.y, xb.y, s1);
            s0 = fmaf(p2.x, xa.z, s0);
            s1 = fmaf(p2.y, xb.z, s1);
            s0 = fmaf(p3.x, xa.w, s0);
            s1 = fmaf(p3.y, xb.w, s1);
            qd[m][r] += s0 + s1;
          }
        }
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      const float sv = __uint_as_float(sb[r] << 16U);
      const float bv = __uint_as_float(sb[r] & ~0xFFFFU);
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        acc[m][r] = fmaf(sv, qd[m][r], fmaf(bv, sx[m], acc[m][r]));
      }
    }
  };

  float acc[kM][kRows];
#pragma unroll
  for (std::uint32_t m = 0U; m < kM; ++m) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) acc[m][r] = 0.0f;
  }

  if constexpr (kStages == 2U) {
    if (full_iters == 0U) {
      load_x_stage(0, 0U, tail);
      __syncthreads();
      if (active && lane < tail) {
        compute_chunk(0, wc_cur, sb_cur, acc);
      }
    } else {
      load_x_stage(0, 0U, 32U);
      __syncthreads();
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const int cur_stage = static_cast<int>(iter & 1U);
        const int nxt_stage = cur_stage ^ 1;
        uint4 wc_nxt[kRows];
        std::uint32_t sb_nxt[kRows];
        if (iter + 1U < full_iters) {
          if (active) load_w(((iter + 1U) << 5U) + lane, wc_nxt, sb_nxt);
          load_x_stage(nxt_stage, (iter + 1U) << 5U, 32U);
        } else if (tail != 0U) {
          if (active && lane < tail) load_w((full_iters << 5U) + lane, wc_nxt, sb_nxt);
          load_x_stage(nxt_stage, full_iters << 5U, tail);
        }
        if (active) {
          compute_chunk(cur_stage, wc_cur, sb_cur, acc);
        }
        if (iter + 1U < full_iters) {
          __syncthreads();
          if (active) {
#pragma unroll
            for (std::uint32_t r = 0U; r < kRows; ++r) {
              wc_cur[r] = wc_nxt[r];
              sb_cur[r] = sb_nxt[r];
            }
          }
        } else if (tail != 0U) {
          __syncthreads();
          if (active && lane < tail) {
            compute_chunk(nxt_stage, wc_nxt, sb_nxt, acc);
          }
        }
      }
    }
  } else {
    for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
      if (active) load_w((iter << 5U) + lane, wc_cur, sb_cur);
      load_x_stage(0, iter << 5U, 32U);
      __syncthreads();
      if (active) {
        compute_chunk(0, wc_cur, sb_cur, acc);
      }
      if (iter + 1U < full_iters || tail != 0U) {
        __syncthreads();
      }
    }
    if (tail != 0U) {
      if (active && lane < tail) load_w((full_iters << 5U) + lane, wc_cur, sb_cur);
      load_x_stage(0, full_iters << 5U, tail);
      __syncthreads();
      if (active && lane < tail) {
        compute_chunk(0, wc_cur, sb_cur, acc);
      }
    }
  }
  DecodePdlLc();

  if (!active) return;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        acc[m][r] += __shfl_down_sync(0xFFFFFFFFU, acc[m][r], offset);
      }
    }
  }
  if (lane == 0U) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      const std::uint64_t y_row = static_cast<std::uint64_t>(m) * a.y_stride;
      if constexpr (kGlu) {
#pragma unroll
        for (std::uint32_t o = 0U; o < kOuts; ++o) {
          const std::uint32_t n = n0 + o;
          if (n < a.outputs) {
            const float g = acc[m][o * 2U] * RowScale(a.w, a.first + n);
            const float u = acc[m][(o * 2U) + 1U] * RowScale(a.w2, a.first2 + n);
            a.y[y_row + n] = Glu(a.glu, g, u, a.limit, a.up_limit);
          }
        }
      } else {
        const std::uint64_t c_row = static_cast<std::uint64_t>(m) * a.c_stride;
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          const std::uint32_t n = n0 + r;
          if (n < a.outputs) {
            float v = acc[m][r] * RowScale(a.w, a.first + n);
            if (a.c != nullptr) v += a.c[c_row + n];
            if (a.relu2) v = v > 0.0f ? v * v : 0.0f;
            a.y[y_row + n] = v;
          }
        }
      }
    }
  }
}

template <std::uint32_t kM, std::uint32_t kOuts>
__global__ void __launch_bounds__(kAffineM1Warps * 32U, (kM <= 2U) ? 4 : 3)
    AffineBf16OffsetSm86Vec128MultiKernel(const MultiArgs a) {
  constexpr std::uint32_t kTileOut = kAffineM1Warps * kOuts;
  constexpr std::uint32_t kStages = (kM <= 2U) ? 2U : 1U;
  __shared__ float4 x_smem[kStages][kM][32 * 9];

  std::uint32_t tile_off[kMaxMultiProjs + 1];
  tile_off[0] = 0U;
#pragma unroll
  for (std::uint32_t i = 0U; i < kMaxMultiProjs; ++i) {
    tile_off[i + 1] =
        tile_off[i] + (i < a.num_projs ? ((a.outputs[i] + kTileOut - 1U) / kTileOut) : 0U);
  }
  const std::uint32_t tile_n = blockIdx.x;
  if (tile_n >= tile_off[a.num_projs]) return;
  std::uint32_t proj = 0U;
#pragma unroll
  for (std::uint32_t i = 1U; i < kMaxMultiProjs; ++i) {
    if (i < a.num_projs && tile_n >= tile_off[i]) proj = i;
  }
  const Operand p = a.w[proj];
  const std::uint32_t first = a.first[proj];
  const std::uint32_t outputs = a.outputs[proj];
  float* const y_base = a.y[proj];
  const std::uint32_t y_stride = a.y_stride[proj];
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n0 = ((tile_n - tile_off[proj]) * kTileOut) + (warp * kOuts);
  const bool active = (n0 < outputs);
  const std::uint32_t max_o = active ? (outputs - 1U - n0) : 0U;

  const std::uint32_t base_r0 = active ? (first + n0) : 0U;
  const std::uint8_t* const w0_base = p.data + (static_cast<std::uint64_t>(base_r0) * p.row_bytes);
  const std::uint8_t* const s0_base =
      p.scales + (static_cast<std::uint64_t>(base_r0) * p.scale_row_bytes);
  const std::uint8_t* const b0_base =
      p.biases + (static_cast<std::uint64_t>(base_r0) * p.scale_row_bytes);

  const std::uint32_t grp_shift = (p.group == 64U) ? 1U : 0U;
  const std::uint32_t chunks = p.k >> 5U;
  const std::uint32_t full_iters = chunks >> 5U;
  const std::uint32_t tail = chunks & 31U;

  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kOuts], std::uint32_t (&sb)[kOuts]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t grp = c >> grp_shift;
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t ro = min(r, max_o);
      const std::uint64_t woff = (static_cast<std::uint64_t>(ro) * p.row_bytes) + w_coff;
      const std::uint64_t soff = static_cast<std::uint64_t>(ro) * p.scale_row_bytes;
      wc[r] = LoadAffine128Stream(w0_base + woff);
      const std::uint32_t sv = reinterpret_cast<const std::uint16_t*>(s0_base + soff)[grp];
      const std::uint32_t bv = reinterpret_cast<const std::uint16_t*>(b0_base + soff)[grp];
      sb[r] = sv | (bv << 16U);
    }
  };

  DecodePdlSync();
  uint4 wc_cur[kOuts];
  std::uint32_t sb_cur[kOuts];
  if constexpr (kStages == 2U) {
    if (full_iters > 0U) {
      if (active) load_w(lane, wc_cur, sb_cur);
    } else if (active && lane < tail) {
      load_w(lane, wc_cur, sb_cur);
    }
  }

  const auto load_x_stage = [&](int stage, std::uint32_t base_chunk, std::uint32_t valid_chunks) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      const auto* const x_base =
          reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(m) * a.x_stride) +
                                          (static_cast<std::uint64_t>(base_chunk) << 5U));
#pragma unroll
      for (std::uint32_t i = 0U; i < 2U; ++i) {
        const std::uint32_t idx = threadIdx.x + (i * (kAffineM1Warps * 32U));
        const std::uint32_t ch = idx >> 3U;
        const std::uint32_t vec = idx & 7U;
        if (ch < valid_chunks) {
          x_smem[stage][m][(ch * 9U) + vec] = x_base[idx];
        }
      }
    }
  };

  const auto compute_chunk = [&](int stage, const uint4(&wc)[kOuts],
                                 const std::uint32_t (&sb)[kOuts], float (&acc)[kM][kOuts]) {
    float sx[kM];
    float qd[kM][kOuts];
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      sx[m] = 0.0f;
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) qd[m][r] = 0.0f;
    }
    if constexpr (kM == 1U) {
      const float4* const x4 = &x_smem[stage][0][lane * 9U];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa = x4[2 * q];
        const float4 xb = x4[(2 * q) + 1];
        sx[0] += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
        for (std::uint32_t r = 0U; r < kOuts; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].x
                                     : (q == 1) ? wc[r].y
                                     : (q == 2) ? wc[r].z
                                                : wc[r].w;
          qd[0][r] += AffineM1Dot8(word, xa, xb);
        }
      }
    } else {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kOuts; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].x
                                     : (q == 1) ? wc[r].y
                                     : (q == 2) ? wc[r].z
                                                : wc[r].w;
          const float2 p0 = AffineUnpack2F16(word);
          const float2 p1 = AffineUnpack2F16(word >> 4U);
          const float2 p2 = AffineUnpack2F16(word >> 8U);
          const float2 p3 = AffineUnpack2F16(word >> 12U);
#pragma unroll
          for (std::uint32_t m = 0U; m < kM; ++m) {
            const float4* const x4 = &x_smem[stage][m][lane * 9U];
            const float4 xa = x4[2 * q];
            const float4 xb = x4[(2 * q) + 1];
            if (r == 0U) {
              sx[m] += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
            }
            float s0 = fmaf(p0.x, xa.x, 0.0f);
            float s1 = fmaf(p0.y, xb.x, 0.0f);
            s0 = fmaf(p1.x, xa.y, s0);
            s1 = fmaf(p1.y, xb.y, s1);
            s0 = fmaf(p2.x, xa.z, s0);
            s1 = fmaf(p2.y, xb.z, s1);
            s0 = fmaf(p3.x, xa.w, s0);
            s1 = fmaf(p3.y, xb.w, s1);
            qd[m][r] += s0 + s1;
          }
        }
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const float sv = __uint_as_float(sb[r] << 16U);
      const float bv = __uint_as_float(sb[r] & ~0xFFFFU);
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        acc[m][r] = fmaf(sv, qd[m][r], fmaf(bv, sx[m], acc[m][r]));
      }
    }
  };

  float acc[kM][kOuts];
#pragma unroll
  for (std::uint32_t m = 0U; m < kM; ++m) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) acc[m][r] = 0.0f;
  }

  if constexpr (kStages == 2U) {
    if (full_iters == 0U) {
      load_x_stage(0, 0U, tail);
      __syncthreads();
      if (active && lane < tail) {
        compute_chunk(0, wc_cur, sb_cur, acc);
      }
    } else {
      load_x_stage(0, 0U, 32U);
      __syncthreads();
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const int cur_stage = static_cast<int>(iter & 1U);
        const int nxt_stage = cur_stage ^ 1;
        uint4 wc_nxt[kOuts];
        std::uint32_t sb_nxt[kOuts];
        if (iter + 1U < full_iters) {
          if (active) load_w(((iter + 1U) << 5U) + lane, wc_nxt, sb_nxt);
          load_x_stage(nxt_stage, (iter + 1U) << 5U, 32U);
        } else if (tail != 0U) {
          if (active && lane < tail) load_w((full_iters << 5U) + lane, wc_nxt, sb_nxt);
          load_x_stage(nxt_stage, full_iters << 5U, tail);
        }
        if (active) {
          compute_chunk(cur_stage, wc_cur, sb_cur, acc);
        }
        if (iter + 1U < full_iters) {
          __syncthreads();
          if (active) {
#pragma unroll
            for (std::uint32_t r = 0U; r < kOuts; ++r) {
              wc_cur[r] = wc_nxt[r];
              sb_cur[r] = sb_nxt[r];
            }
          }
        } else if (tail != 0U) {
          __syncthreads();
          if (active && lane < tail) {
            compute_chunk(nxt_stage, wc_nxt, sb_nxt, acc);
          }
        }
      }
    }
  } else {
    for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
      if (active) load_w((iter << 5U) + lane, wc_cur, sb_cur);
      load_x_stage(0, iter << 5U, 32U);
      __syncthreads();
      if (active) {
        compute_chunk(0, wc_cur, sb_cur, acc);
      }
      if (iter + 1U < full_iters || tail != 0U) {
        __syncthreads();
      }
    }
    if (tail != 0U) {
      if (active && lane < tail) load_w((full_iters << 5U) + lane, wc_cur, sb_cur);
      load_x_stage(0, full_iters << 5U, tail);
      __syncthreads();
      if (active && lane < tail) {
        compute_chunk(0, wc_cur, sb_cur, acc);
      }
    }
  }
  DecodePdlLc();

  if (!active) return;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
        acc[m][r] += __shfl_down_sync(0xFFFFFFFFU, acc[m][r], offset);
      }
    }
  }
  if (lane == 0U) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      const std::uint64_t y_row = static_cast<std::uint64_t>(m) * y_stride;
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
        const std::uint32_t n = n0 + r;
        if (n < outputs) {
          y_base[y_row + n] = acc[m][r] * RowScale(p, first + n);
        }
      }
    }
  }
}

// Zero-SMEM, zero-__syncthreads() streaming warp GEMV for 8-bit MLX BF16-offset
// affine weights (group=32 or 64, M=1). Each lane loads 16 contiguous 8-bit
// weights (uint4 = 16 B, 100% coalesced L1-bypassing LDG.128) which always lie
// within a single group (16 <= 32 <= 64). Activations x are read directly from
// L1 cache (4-32 KiB, 100% L1-hot across all warps). kLanesPerRow=16 covers
// short K < 512 (e.g. K=256 at 100% warp lane utilization), and kLanesPerRow=32
// covers K >= 512 (K=512..8192 at 100% warp lane utilization) with 2-stage
// software pipelining for high in-flight LDG MLP and low register pressure.
template <bool kGlu, bool kGrp32, std::uint32_t kOuts, std::uint32_t kLanesPerRow>
__global__ void __launch_bounds__(kAffineM1Warps * 32U, 4)
    AffineBf16OffsetM1Bit8StreamKernel(const Args a) {
  static_assert(kLanesPerRow == 16U || kLanesPerRow == 32U);
  constexpr std::uint32_t kRows = kGlu ? (kOuts * 2U) : kOuts;
  constexpr std::uint32_t kSubWarpsPerCta = (kAffineM1Warps * 32U) / kLanesPerRow;
  constexpr std::uint32_t kGrpChunkShift = kGrp32 ? 1U : 2U;

  const std::uint32_t sub_warp = threadIdx.x / kLanesPerRow;
  const std::uint32_t sub_lane = threadIdx.x & (kLanesPerRow - 1U);
  const std::uint32_t n0 = ((blockIdx.x * kSubWarpsPerCta) + sub_warp) * kOuts;
  const bool active = (n0 < a.outputs);
  const std::uint32_t max_o = active ? (a.outputs - 1U - n0) : 0U;

  const std::uint32_t base_r0 = active ? (a.first + n0) : 0U;
  const std::uint8_t* const w0_base =
      a.w.data + (static_cast<std::uint64_t>(base_r0) * a.w.row_bytes);
  const std::uint8_t* const s0_base =
      a.w.scales + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint8_t* const b0_base =
      a.w.biases + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint32_t base_r1 = (kGlu && active) ? (a.first2 + n0) : 0U;
  const std::uint8_t* const w1_base =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(base_r1) * a.w2.row_bytes)) : nullptr;
  const std::uint8_t* const s1_base =
      kGlu ? (a.w2.scales + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;
  const std::uint8_t* const b1_base =
      kGlu ? (a.w2.biases + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;

  const std::uint32_t chunks = a.w.k >> 4U;
  const std::uint32_t full_iters = chunks / kLanesPerRow;
  const std::uint32_t tail = chunks & (kLanesPerRow - 1U);

  // Coherent scale/bias loads (no __ldg) so NVCC cannot hoist LDG.E.CONSTANT above ACQBULK
  // (RE-069).
  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kRows], std::uint32_t (&sb)[kRows]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t g = c >> kGrpChunkShift;
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t ro = min(o, max_o);
        const std::uint64_t woff0 = (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff;
        const std::uint64_t woff1 = (static_cast<std::uint64_t>(ro) * a.w2.row_bytes) + w_coff;
        const std::uint64_t soff0 = static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes;
        const std::uint64_t soff1 = static_cast<std::uint64_t>(ro) * a.w2.scale_row_bytes;
        wc[o * 2U] = LoadAffine128NoAlloc(w0_base + woff0);
        wc[(o * 2U) + 1U] = LoadAffine128NoAlloc(w1_base + woff1);
        const std::uint32_t sg = reinterpret_cast<const std::uint16_t*>(s0_base + soff0)[g];
        const std::uint32_t bg = reinterpret_cast<const std::uint16_t*>(b0_base + soff0)[g];
        const std::uint32_t su = reinterpret_cast<const std::uint16_t*>(s1_base + soff1)[g];
        const std::uint32_t bu = reinterpret_cast<const std::uint16_t*>(b1_base + soff1)[g];
        sb[o * 2U] = sg | (bg << 16U);
        sb[(o * 2U) + 1U] = su | (bu << 16U);
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t ro = min(r, max_o);
        const std::uint64_t woff = (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff;
        const std::uint64_t soff = static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes;
        wc[r] = LoadAffine128NoAlloc(w0_base + woff);
        const std::uint32_t sv = reinterpret_cast<const std::uint16_t*>(s0_base + soff)[g];
        const std::uint32_t bv = reinterpret_cast<const std::uint16_t*>(b0_base + soff)[g];
        sb[r] = sv | (bv << 16U);
      }
    }
  };

  const auto compute_step = [&](std::uint32_t c, const uint4(&wc)[kRows],
                                const std::uint32_t (&sb)[kRows], float (&acc)[kRows]) {
    const auto* const x4 =
        reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(c) << 4U));
    float sx = 0.0f;
    float qd[kRows];
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) qd[r] = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 xv = x4[q];
      sx += (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t word = (q == 0)   ? wc[r].x
                                   : (q == 1) ? wc[r].y
                                   : (q == 2) ? wc[r].z
                                              : wc[r].w;
        qd[r] += AffineM1Dot4U8(word, xv);
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      const float sv = __uint_as_float(sb[r] << 16U);
      const float bv = __uint_as_float(sb[r] & ~0xFFFFU);
      acc[r] = fmaf(sv, qd[r], fmaf(bv, sx, acc[r]));
    }
  };

  // Overlap initial weight L2 prefetch with the preceding kernel's tail via PDL.
  if (active && (full_iters > 0U || sub_lane < tail) && (sub_lane & 7U) == 0U) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(sub_lane) << 4U;
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t ro = min(o, max_o);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(
            w0_base + (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(
            w1_base + (static_cast<std::uint64_t>(ro) * a.w2.row_bytes) + w_coff));
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t ro = min(r, max_o);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(
            w0_base + (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff));
      }
    }
  }
  DecodePdlSync();

  float acc[kRows];
#pragma unroll
  for (std::uint32_t r = 0U; r < kRows; ++r) acc[r] = 0.0f;

  if (active) {
    if constexpr (kRows >= 4U) {
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const std::uint32_t cur_c = (iter * kLanesPerRow) + sub_lane;
        uint4 wc[kRows];
        std::uint32_t sb[kRows];
        load_w(cur_c, wc, sb);
        compute_step(cur_c, wc, sb, acc);
      }
      if (tail != 0U && sub_lane < tail) {
        const std::uint32_t cur_c = (full_iters * kLanesPerRow) + sub_lane;
        uint4 wc[kRows];
        std::uint32_t sb[kRows];
        load_w(cur_c, wc, sb);
        compute_step(cur_c, wc, sb, acc);
      }
    } else if (full_iters == 0U) {
      if (sub_lane < tail) {
        uint4 wc[kRows];
        std::uint32_t sb[kRows];
        load_w(sub_lane, wc, sb);
        compute_step(sub_lane, wc, sb, acc);
      }
    } else {
      uint4 wc_cur[kRows];
      std::uint32_t sb_cur[kRows];
      load_w(sub_lane, wc_cur, sb_cur);
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const std::uint32_t cur_c = (iter * kLanesPerRow) + sub_lane;
        uint4 wc_nxt[kRows];
        std::uint32_t sb_nxt[kRows];
        if (iter + 1U < full_iters) {
          load_w(((iter + 1U) * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt);
        } else if (tail != 0U && sub_lane < tail) {
          load_w((full_iters * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt);
        }
        compute_step(cur_c, wc_cur, sb_cur, acc);
        if (iter + 1U < full_iters) {
#pragma unroll
          for (std::uint32_t r = 0U; r < kRows; ++r) {
            wc_cur[r] = wc_nxt[r];
            sb_cur[r] = sb_nxt[r];
          }
        } else if (tail != 0U && sub_lane < tail) {
          compute_step((full_iters * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt, acc);
        }
      }
    }
  }
  DecodePdlLc();

  // Execute shuffle across all 32 lanes unconditionally so half-warps stay convergent.
#pragma unroll
  for (int offset = static_cast<int>(kLanesPerRow / 2U); offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], offset, static_cast<int>(kLanesPerRow));
    }
  }
  if (active && sub_lane == 0U) {
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t n = n0 + o;
        if (n < a.outputs) {
          const float g = acc[o * 2U] * RowScale(a.w, a.first + n);
          const float u = acc[(o * 2U) + 1U] * RowScale(a.w2, a.first2 + n);
          a.y[n] = Glu(a.glu, g, u, a.limit, a.up_limit);
        }
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t n = n0 + r;
        if (n < a.outputs) {
          float v = acc[r] * RowScale(a.w, a.first + n);
          if (a.c != nullptr) v += a.c[n];
          a.y[n] = v;
        }
      }
    }
  }
}

// Zero-memset, zero-atomic, full-PDL intra-CTA Warp-K-Reduce GEMV for small-
// and medium-N 8-bit MLX BF16-offset affine projections (e.g. N=1, 4, 32, 256
// plain and N=512 GLU with K >= 1024). One CTA owns one output row (grid.x = N)
// and partitions K in 512-weight steps across kWarps warps, reducing the kWarps
// partial sums in 16-32 bytes of SMEM with deterministic warp order and full
// PDL overlap (no cudaMemsetAsync or atomicAdd).
template <bool kGlu, bool kGrp32, std::uint32_t kWarps>
__global__ void __launch_bounds__(kWarps * 32U, kWarps == 8U ? 2 : 4)
    AffineBf16OffsetM1Bit8WarpKReduceKernel(const Args a) {
  static_assert(kWarps == 4U || kWarps == 8U);
  constexpr std::uint32_t kGrpChunkShift = kGrp32 ? 1U : 2U;
  constexpr std::uint32_t kRows = kGlu ? 2U : 1U;
  __shared__ float warp_sums[kRows][kWarps];

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n = blockIdx.x;
  if (n >= a.outputs) return;

  const std::uint32_t total_chunks = a.w.k >> 4U;
  const std::uint32_t total_steps = total_chunks >> 5U;
  const std::uint32_t tail = total_chunks & 31U;
  const std::uint32_t step_begin = (warp * total_steps) / kWarps;
  const std::uint32_t step_end = ((warp + 1U) * total_steps) / kWarps;
  const bool do_tail = (warp + 1U == kWarps) && (tail != 0U);

  const std::uint32_t row0 = a.first + n;
  const std::uint8_t* const w0_base = a.w.data + (static_cast<std::uint64_t>(row0) * a.w.row_bytes);
  const std::uint8_t* const s0_base =
      a.w.scales + (static_cast<std::uint64_t>(row0) * a.w.scale_row_bytes);
  const std::uint8_t* const b0_base =
      a.w.biases + (static_cast<std::uint64_t>(row0) * a.w.scale_row_bytes);
  const std::uint32_t row1 = kGlu ? (a.first2 + n) : 0U;
  const std::uint8_t* const w1_base =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(row1) * a.w2.row_bytes)) : nullptr;
  const std::uint8_t* const s1_base =
      kGlu ? (a.w2.scales + (static_cast<std::uint64_t>(row1) * a.w2.scale_row_bytes)) : nullptr;
  const std::uint8_t* const b1_base =
      kGlu ? (a.w2.biases + (static_cast<std::uint64_t>(row1) * a.w2.scale_row_bytes)) : nullptr;

  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kRows], std::uint32_t (&sb)[kRows]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t g = c >> kGrpChunkShift;
    wc[0] = LoadAffine128NoAlloc(w0_base + w_coff);
    const std::uint32_t sv0 = reinterpret_cast<const std::uint16_t*>(s0_base)[g];
    const std::uint32_t bv0 = reinterpret_cast<const std::uint16_t*>(b0_base)[g];
    sb[0] = sv0 | (bv0 << 16U);
    if constexpr (kGlu) {
      wc[1] = LoadAffine128NoAlloc(w1_base + w_coff);
      const std::uint32_t sv1 = reinterpret_cast<const std::uint16_t*>(s1_base)[g];
      const std::uint32_t bv1 = reinterpret_cast<const std::uint16_t*>(b1_base)[g];
      sb[1] = sv1 | (bv1 << 16U);
    }
  };

  const auto compute_step = [&](std::uint32_t c, const uint4(&wc)[kRows],
                                const std::uint32_t (&sb)[kRows], float (&acc)[kRows]) {
    const auto* const x4 =
        reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(c) << 4U));
    float sx = 0.0f;
    float qd[kRows];
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) qd[r] = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 xv = x4[q];
      sx += (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t word = (q == 0)   ? wc[r].x
                                   : (q == 1) ? wc[r].y
                                   : (q == 2) ? wc[r].z
                                              : wc[r].w;
        qd[r] += AffineM1Dot4U8(word, xv);
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      const float sv = __uint_as_float(sb[r] << 16U);
      const float bv = __uint_as_float(sb[r] & ~0xFFFFU);
      acc[r] = fmaf(sv, qd[r], fmaf(bv, sx, acc[r]));
    }
  };

  if (step_begin < step_end && (lane & 7U) == 0U) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>((step_begin << 5U) + lane) << 4U;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(w0_base + w_coff));
    if constexpr (kGlu) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(w1_base + w_coff));
    }
  }
  DecodePdlSync();

  float acc[kRows];
#pragma unroll
  for (std::uint32_t r = 0U; r < kRows; ++r) acc[r] = 0.0f;

  if (step_begin < step_end) {
    uint4 wc_cur[kRows];
    std::uint32_t sb_cur[kRows];
    load_w((step_begin << 5U) + lane, wc_cur, sb_cur);
    for (std::uint32_t step = step_begin; step < step_end; ++step) {
      const std::uint32_t cur_c = (step << 5U) + lane;
      uint4 wc_nxt[kRows];
      std::uint32_t sb_nxt[kRows];
      if (step + 1U < step_end) {
        load_w(((step + 1U) << 5U) + lane, wc_nxt, sb_nxt);
      } else if (do_tail && lane < tail) {
        load_w((total_steps << 5U) + lane, wc_nxt, sb_nxt);
      }
      compute_step(cur_c, wc_cur, sb_cur, acc);
      if (step + 1U < step_end) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          wc_cur[r] = wc_nxt[r];
          sb_cur[r] = sb_nxt[r];
        }
      } else if (do_tail && lane < tail) {
        compute_step((total_steps << 5U) + lane, wc_nxt, sb_nxt, acc);
      }
    }
  } else if (do_tail && lane < tail) {
    uint4 wc[kRows];
    std::uint32_t sb[kRows];
    load_w((total_steps << 5U) + lane, wc, sb);
    compute_step((total_steps << 5U) + lane, wc, sb, acc);
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], offset);
    }
  }
  if (lane == 0U) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      warp_sums[r][warp] = acc[r];
    }
  }
  __syncthreads();
  DecodePdlLc();

  if (threadIdx.x == 0U) {
    float total0 = 0.0f;
#pragma unroll
    for (std::uint32_t w = 0U; w < kWarps; ++w) total0 += warp_sums[0][w];
    if constexpr (kGlu) {
      float total1 = 0.0f;
#pragma unroll
      for (std::uint32_t w = 0U; w < kWarps; ++w) total1 += warp_sums[1][w];
      const float g = total0 * RowScale(a.w, a.first + n);
      const float u = total1 * RowScale(a.w2, a.first2 + n);
      a.y[n] = Glu(a.glu, g, u, a.limit, a.up_limit);
    } else {
      float v = total0 * RowScale(a.w, a.first + n);
      if (a.c != nullptr) v += a.c[n];
      a.y[n] = v;
    }
  }
}

template <bool kGlu>
bool TryLaunchAffineBf16OffsetM1(const Args& a, Stream stream) {
  if (a.rows != 1U || a.vector_path != VectorPath::kAutoRows || a.outputs == 0U ||
      a.vector_split != 0U || a.vector_cluster != 0U || a.vector_input != 0U ||
      a.vector_mtile != 0U || a.order != nullptr || a.x == nullptr ||
      (reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U || !AffineBf16OffsetM1WeightFits(a.w)) {
    return false;
  }
  if constexpr (kGlu) {
    if (!AffineBf16OffsetM1WeightFits(a.w2) || a.w2.bits != a.w.bits || a.w2.k != a.w.k ||
        a.w2.group != a.w.group || a.order2 != nullptr || (a.x2 != nullptr && a.x2 != a.x)) {
      return false;
    }
  }
  const bool use_g64 =
      AffineBf16OffsetM1G64Aligned(a.w) && (!kGlu || AffineBf16OffsetM1G64Aligned(a.w2));
  const bool use_g32 =
      AffineBf16OffsetM1G32Aligned(a.w) && (!kGlu || AffineBf16OffsetM1G32Aligned(a.w2));
  const AffineDevice device = AffineDeviceOf();
  const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
  const bool split_for_waves = device.mma && !device.clusters;
  auto* const s = static_cast<cudaStream_t>(stream);
  if (a.w.bits == 8U) {
    if (!use_g64 && !use_g32) return false;
    const auto launch_stream = [&]<std::uint32_t kOuts, std::uint32_t kLanes>() -> bool {
      constexpr std::uint32_t kSubWarps = (kAffineM1Warps * 32U) / kLanes;
      const dim3 grid(Blocks(a.outputs, kSubWarps * kOuts));
      if (use_g64) {
        return AffineLaunch<kAffineM1Warps * 32U>(
            AffineBf16OffsetM1Bit8StreamKernel<kGlu, false, kOuts, kLanes>, grid, 0U, s, 1U, a);
      }
      return AffineLaunch<kAffineM1Warps * 32U>(
          AffineBf16OffsetM1Bit8StreamKernel<kGlu, true, kOuts, kLanes>, grid, 0U, s, 1U, a);
    };
    if (a.w.k < 512U) {
      constexpr std::uint32_t kSubWarps16 = (kAffineM1Warps * 32U) / 16U;
      if constexpr (kGlu) {
        if (a.outputs >= 4U * sms * kSubWarps16 * 2U) {
          return launch_stream.template operator()<2U, 16U>();
        }
        return launch_stream.template operator()<1U, 16U>();
      } else {
        if (a.outputs >= 4U * sms * kSubWarps16 * 4U) {
          return launch_stream.template operator()<4U, 16U>();
        }
        if (a.outputs >= 2U * sms * kSubWarps16 * 2U) {
          return launch_stream.template operator()<2U, 16U>();
        }
        return launch_stream.template operator()<1U, 16U>();
      }
    }
    const std::uint32_t total_steps = a.w.k >> 9U;
    if (total_steps >= 8U && a.outputs <= 16U) {
      const dim3 grid(a.outputs);
      if (use_g64) {
        return AffineLaunch<8U * 32U>(AffineBf16OffsetM1Bit8WarpKReduceKernel<kGlu, false, 8U>,
                                      grid, 0U, s, 1U, a);
      }
      return AffineLaunch<8U * 32U>(AffineBf16OffsetM1Bit8WarpKReduceKernel<kGlu, true, 8U>, grid,
                                    0U, s, 1U, a);
    }
    if ((total_steps >= 2U && a.outputs <= 2U * sms) ||
        (total_steps >= 4U && a.outputs <= 4U * sms * kAffineM1Warps)) {
      const dim3 grid(a.outputs);
      if (use_g64) {
        return AffineLaunch<4U * 32U>(AffineBf16OffsetM1Bit8WarpKReduceKernel<kGlu, false, 4U>,
                                      grid, 0U, s, 1U, a);
      }
      return AffineLaunch<4U * 32U>(AffineBf16OffsetM1Bit8WarpKReduceKernel<kGlu, true, 4U>, grid,
                                    0U, s, 1U, a);
    }
    if constexpr (kGlu) {
      if (a.outputs >= 4U * sms * kAffineM1Warps * 2U) {
        return launch_stream.template operator()<2U, 32U>();
      }
      return launch_stream.template operator()<1U, 32U>();
    } else {
      if (a.outputs >= 4U * sms * kAffineM1Warps * 4U) {
        return launch_stream.template operator()<4U, 32U>();
      }
      if (a.outputs >= 2U * sms * kAffineM1Warps * 2U) {
        return launch_stream.template operator()<2U, 32U>();
      }
      return launch_stream.template operator()<1U, 32U>();
    }
  }
  if (a.w.bits != 4U) {
    if (!use_g64 && !use_g32) return false;
    constexpr std::uint32_t kOutsHi = kGlu ? 1U : 2U;
    const dim3 grid(Blocks(a.outputs, kAffineM1Warps * kOutsHi));
    const auto launch_hi = [&]<int kBits>() -> bool {
      if (use_g64) {
        return AffineLaunch<kAffineM1Warps * 32U>(
            AffineBf16OffsetM1Vec256Kernel<kGlu, false, kOutsHi, kBits>, grid, 0U, s, 1U, a);
      }
      return AffineLaunch<kAffineM1Warps * 32U>(
          AffineBf16OffsetM1Vec256Kernel<kGlu, true, kOutsHi, kBits>, grid, 0U, s, 1U, a);
    };
    if (a.w.bits == 5U) return launch_hi.template operator()<5>();
    if (a.w.bits == 6U) return launch_hi.template operator()<6>();
    return false;
  }
  if (split_for_waves) {
    if constexpr (kGlu) {
      if (Blocks(a.outputs, kAffineM1Warps * 2U) >= 3U * sms) {
        const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 2U));
        return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetSm86Vec128Kernel<1U, true, 2U>,
                                                  grid, 0U, s, 1U, a);
      }
      const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 1U));
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetSm86Vec128Kernel<1U, true, 1U>,
                                                grid, 0U, s, 1U, a);
    } else {
      if (Blocks(a.outputs, kAffineM1Warps * 4U) >= 4U * sms) {
        const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 4U));
        return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetSm86Vec128Kernel<1U, false, 4U>,
                                                  grid, 0U, s, 1U, a);
      }
      if (Blocks(a.outputs, kAffineM1Warps * 2U) >= 3U * sms) {
        const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 2U));
        return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetSm86Vec128Kernel<1U, false, 2U>,
                                                  grid, 0U, s, 1U, a);
      }
      const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 1U));
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetSm86Vec128Kernel<1U, false, 1U>,
                                                grid, 0U, s, 1U, a);
    }
  }
  if constexpr (kGlu) {
    if (use_g64) {
      const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 2U));
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Vec256Kernel<true, false, 2U>,
                                                grid, 0U, s, 1U, a);
    }
    if (use_g32) {
      const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 2U));
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Vec256Kernel<true, true, 2U>,
                                                grid, 0U, s, 1U, a);
    }
    if (a.outputs >= 2048U) {
      const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 4U));
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Kernel<true, 4U>, grid, 0U, s, 1U,
                                                a);
    }
    const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 2U));
    return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Kernel<true, 2U>, grid, 0U, s, 1U,
                                              a);
  } else {
    if (use_g64) {
      const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 4U));
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Vec256Kernel<false, false, 4U>,
                                                grid, 0U, s, 1U, a);
    }
    if (use_g32) {
      const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 4U));
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Vec256Kernel<false, true, 4U>,
                                                grid, 0U, s, 1U, a);
    }
    if (a.outputs >= 4096U) {
      const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 8U));
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Kernel<false, 8U>, grid, 0U, s,
                                                1U, a);
    }
    const dim3 grid(Blocks(a.outputs, kAffineM1Warps * 4U));
    return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Kernel<false, 4U>, grid, 0U, s, 1U,
                                              a);
  }
}



// W26A: single-launch M=2..4 direct-register 4-bit BF16-offset affine kernel.
// Uses 8-lane sub-warps (512 weights/pass = 256 B contiguous weight burst, 0 tail on
// K multiples of 512 like 2560/6144), double-buffered XOR-swizzled SMEM (8.5 KiB for
// M=4 with precomputed x_sum), 1 sync/iter, dynamic kWarps (1/2/4) for small-N SM
// saturation, and kOuts=1 to halve register pressure (6-8 CTAs/SM, STACK:0).
template <std::uint32_t kM, bool kGlu, bool kGrp32, std::uint32_t kWarps>
__global__ void __launch_bounds__(kWarps * 32U, (kGlu ? 4 : (kWarps == 2U ? 8 : 6)))
    AffineBf16OffsetMnVec256Kernel(const Args a) {
  constexpr std::uint32_t kSubWarpsPerWarp = 4U;
  constexpr std::uint32_t kRowsPerCta = kWarps * kSubWarpsPerWarp;
  constexpr std::uint32_t kRows = kGlu ? 2U : 1U;
  using Sb = AffineM1Sb<kGrp32>;
  __shared__ uint4 x_smem[2][kM][8][8];
  __shared__ float x_sum_smem[2][kM][16];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub_id = tid >> 3U;
  const std::uint32_t sub_lane = tid & 7U;
  const std::uint32_t out = (blockIdx.x * kRowsPerCta) + sub_id;
  const bool active = out < a.outputs;

  const std::uint32_t base_r0 = active ? (a.first + out) : 0U;
  const std::uint8_t* const w0_base =
      a.w.data + (static_cast<std::uint64_t>(base_r0) * a.w.row_bytes);
  const std::uint8_t* const s0_base =
      a.w.scales + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint8_t* const b0_base =
      a.w.biases + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint32_t base_r1 = (kGlu && active) ? (a.first2 + out) : 0U;
  const std::uint8_t* const w1_base =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(base_r1) * a.w2.row_bytes)) : nullptr;
  const std::uint8_t* const s1_base =
      kGlu ? (a.w2.scales + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;
  const std::uint8_t* const b1_base =
      kGlu ? (a.w2.biases + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;

  // Coherent scale/bias loads (no __ldg) so NVCC cannot hoist LDG.E.CONSTANT above ACQBULK
  // (RE-069).
  const auto load_w = [&](std::uint32_t g, AffineVec256(&wc)[kRows], Sb(&sb)[kRows]) {
    const std::uint64_t code_off = static_cast<std::uint64_t>(g) << 5U;
    const std::uint64_t sb_off = static_cast<std::uint64_t>(g) << (kGrp32 ? 2U : 1U);
    wc[0] = LoadAffine256NoAlloc(w0_base + code_off);
    if constexpr (kGrp32) {
      sb[0].s = *reinterpret_cast<const std::uint32_t*>(s0_base + sb_off);
      sb[0].b = *reinterpret_cast<const std::uint32_t*>(b0_base + sb_off);
    } else {
      const std::uint16_t s16 = *reinterpret_cast<const std::uint16_t*>(s0_base + sb_off);
      const std::uint16_t b16 = *reinterpret_cast<const std::uint16_t*>(b0_base + sb_off);
      sb[0].sb = static_cast<std::uint32_t>(s16) | (static_cast<std::uint32_t>(b16) << 16U);
    }
    if constexpr (kGlu) {
      wc[1] = LoadAffine256NoAlloc(w1_base + code_off);
      if constexpr (kGrp32) {
        sb[1].s = *reinterpret_cast<const std::uint32_t*>(s1_base + sb_off);
        sb[1].b = *reinterpret_cast<const std::uint32_t*>(b1_base + sb_off);
      } else {
        const std::uint16_t s16 = *reinterpret_cast<const std::uint16_t*>(s1_base + sb_off);
        const std::uint16_t b16 = *reinterpret_cast<const std::uint16_t*>(b1_base + sb_off);
        sb[1].sb = static_cast<std::uint32_t>(s16) | (static_cast<std::uint32_t>(b16) << 16U);
      }
    }
  };

  const std::uint32_t num_grps = a.w.k >> 6U;
  const std::uint32_t full_iters = num_grps >> 3U;
  const std::uint32_t tail = num_grps & 7U;

  if (active && (full_iters != 0U || sub_lane < tail) && (sub_lane & 3U) == 0U) {
    const std::uint64_t code_off = static_cast<std::uint64_t>(sub_lane) << 5U;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(w0_base + code_off));
    if (sub_lane == 0U) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(s0_base));
      asm volatile("prefetch.global.L2 [%0];" ::"l"(b0_base));
    }
    if constexpr (kGlu) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(w1_base + code_off));
      if (sub_lane == 0U) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(s1_base));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(b1_base));
      }
    }
  }
  DecodePdlSync();
  AffineVec256 wc_cur[kRows];
  Sb sb_cur[kRows];
  if (active && (full_iters != 0U || sub_lane < tail)) {
    load_w(sub_lane, wc_cur, sb_cur);
  }

  const auto sync_cta = [&]() {
    if constexpr (kWarps == 1U) {
      __syncwarp();
    } else {
      __syncthreads();
    }
  };

  const auto load_x_stage = [&](std::uint32_t buf, std::uint32_t base_grp,
                                std::uint32_t valid_grps) {
    if constexpr (kWarps == 4U) {
      const std::uint32_t m_off = tid >> 6U;
      const std::uint32_t idx = tid & 63U;
      const std::uint32_t grp = idx >> 3U;
      const std::uint32_t vec = idx & 7U;
#pragma unroll
      for (std::uint32_t m0 = 0U; m0 < kM; m0 += 2U) {
        const std::uint32_t m = m0 + m_off;
        float s8 = 0.0f;
        if (m < kM && grp < valid_grps) {
          const auto* const x_base =
              reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(m) * a.x_stride) +
                                              (static_cast<std::uint64_t>(base_grp) << 6U));
          const float4 va = x_base[2U * idx];
          const float4 vb = x_base[(2U * idx) + 1U];
          const uint4 xv = make_uint4(decode::PackPair<__nv_bfloat16>(va.x, va.y),
                                      decode::PackPair<__nv_bfloat16>(va.z, va.w),
                                      decode::PackPair<__nv_bfloat16>(vb.x, vb.y),
                                      decode::PackPair<__nv_bfloat16>(vb.z, vb.w));
          x_smem[buf][m][grp][vec ^ grp] = xv;
          s8 = AffineSum8Bf16(xv);
        }
        s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 1);
        s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 2);
        if (m < kM && grp < valid_grps && (vec & 3U) == 0U) {
          x_sum_smem[buf][m][(grp << 1U) + (vec >> 2U)] = s8;
        }
      }
    } else if constexpr (kWarps == 2U) {
      const std::uint32_t idx = tid;
      const std::uint32_t grp = idx >> 3U;
      const std::uint32_t vec = idx & 7U;
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        float s8 = 0.0f;
        if (grp < valid_grps) {
          const auto* const x_base =
              reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(m) * a.x_stride) +
                                              (static_cast<std::uint64_t>(base_grp) << 6U));
          const float4 va = x_base[2U * idx];
          const float4 vb = x_base[(2U * idx) + 1U];
          const uint4 xv = make_uint4(decode::PackPair<__nv_bfloat16>(va.x, va.y),
                                      decode::PackPair<__nv_bfloat16>(va.z, va.w),
                                      decode::PackPair<__nv_bfloat16>(vb.x, vb.y),
                                      decode::PackPair<__nv_bfloat16>(vb.z, vb.w));
          x_smem[buf][m][grp][vec ^ grp] = xv;
          s8 = AffineSum8Bf16(xv);
        }
        s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 1);
        s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 2);
        if (grp < valid_grps && (vec & 3U) == 0U) {
          x_sum_smem[buf][m][(grp << 1U) + (vec >> 2U)] = s8;
        }
      }
    } else {
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        const auto* const x_base =
            reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(m) * a.x_stride) +
                                            (static_cast<std::uint64_t>(base_grp) << 6U));
#pragma unroll
        for (std::uint32_t h = 0U; h < 2U; ++h) {
          const std::uint32_t idx = (h << 5U) + tid;
          const std::uint32_t grp = idx >> 3U;
          const std::uint32_t vec = idx & 7U;
          float s8 = 0.0f;
          if (grp < valid_grps) {
            const float4 va = x_base[2U * idx];
            const float4 vb = x_base[(2U * idx) + 1U];
            const uint4 xv = make_uint4(decode::PackPair<__nv_bfloat16>(va.x, va.y),
                                        decode::PackPair<__nv_bfloat16>(va.z, va.w),
                                        decode::PackPair<__nv_bfloat16>(vb.x, vb.y),
                                        decode::PackPair<__nv_bfloat16>(vb.z, vb.w));
            x_smem[buf][m][grp][vec ^ grp] = xv;
            s8 = AffineSum8Bf16(xv);
          }
          s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 1);
          s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 2);
          if (grp < valid_grps && (vec & 3U) == 0U) {
            x_sum_smem[buf][m][(grp << 1U) + (vec >> 2U)] = s8;
          }
        }
      }
    }
  };

  const auto compute_half = [&](std::uint32_t buf, int q_base, bool hi,
                                const AffineVec256(&wc)[kRows], const Sb(&sb)[kRows],
                                float (&acc)[kM][kRows]) {
    float qd[kM][kRows];
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) qd[m][r] = 0.0f;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float2 p0[kRows], p1[kRows], p2[kRows], p3[kRows];
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const uint4 wv = hi ? wc[r].hi : wc[r].lo;
        const std::uint32_t word = (q == 0) ? wv.x : (q == 1) ? wv.y : (q == 2) ? wv.z : wv.w;
        p0[r] = AffineUnpack2F16(word);
        p1[r] = AffineUnpack2F16(word >> 4U);
        p2[r] = AffineUnpack2F16(word >> 8U);
        p3[r] = AffineUnpack2F16(word >> 12U);
      }
      const std::uint32_t swz = (static_cast<std::uint32_t>(q_base + q)) ^ sub_lane;
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        const uint4 xv = x_smem[buf][m][sub_lane][swz];
        const float4 xa =
            make_float4(__uint_as_float(xv.x << 16U), __uint_as_float(xv.x & ~0xFFFFU),
                        __uint_as_float(xv.y << 16U), __uint_as_float(xv.y & ~0xFFFFU));
        const float4 xb =
            make_float4(__uint_as_float(xv.z << 16U), __uint_as_float(xv.z & ~0xFFFFU),
                        __uint_as_float(xv.w << 16U), __uint_as_float(xv.w & ~0xFFFFU));
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          float s0 = fmaf(p0[r].x, xa.x, 0.0f);
          float s1 = fmaf(p0[r].y, xb.x, 0.0f);
          s0 = fmaf(p1[r].x, xa.y, s0);
          s1 = fmaf(p1[r].y, xb.y, s1);
          s0 = fmaf(p2[r].x, xa.z, s0);
          s1 = fmaf(p2[r].y, xb.z, s1);
          s0 = fmaf(p3[r].x, xa.w, s0);
          s1 = fmaf(p3[r].y, xb.w, s1);
          qd[m][r] += s0 + s1;
        }
      }
    }
    const std::uint32_t sum_idx = (sub_lane << 1U) + (hi ? 1U : 0U);
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      float sv;
      float bv;
      if constexpr (kGrp32) {
        sv = hi ? __uint_as_float(sb[r].s & ~0xFFFFU) : __uint_as_float(sb[r].s << 16U);
        bv = hi ? __uint_as_float(sb[r].b & ~0xFFFFU) : __uint_as_float(sb[r].b << 16U);
      } else {
        sv = __uint_as_float(sb[r].sb << 16U);
        bv = __uint_as_float(sb[r].sb & ~0xFFFFU);
      }
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        acc[m][r] = fmaf(sv, qd[m][r], fmaf(bv, x_sum_smem[buf][m][sum_idx], acc[m][r]));
      }
    }
  };

  float acc[kM][kRows];
#pragma unroll
  for (std::uint32_t m = 0U; m < kM; ++m)
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) acc[m][r] = 0.0f;

  load_x_stage(0U, 0U, (full_iters != 0U) ? 8U : tail);
  sync_cta();
  if (full_iters == 0U) {
    if (active && sub_lane < tail) {
      compute_half(0U, 0, false, wc_cur, sb_cur, acc);
      compute_half(0U, 4, true, wc_cur, sb_cur, acc);
    }
  } else {
    std::uint32_t buf = 0U;
    for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
      const std::uint32_t nxt_buf = buf ^ 1U;
      const bool has_nxt = (iter + 1U < full_iters) || (tail != 0U);
      AffineVec256 wc_nxt[kRows];
      Sb sb_nxt[kRows];
      if (iter + 1U < full_iters) {
        if (active) load_w(((iter + 1U) << 3U) + sub_lane, wc_nxt, sb_nxt);
      } else if (tail != 0U) {
        if (active && sub_lane < tail) load_w((full_iters << 3U) + sub_lane, wc_nxt, sb_nxt);
      }
      if (has_nxt) {
        load_x_stage(nxt_buf, (iter + 1U) << 3U, (iter + 1U < full_iters) ? 8U : tail);
      }
      if (active) {
        compute_half(buf, 0, false, wc_cur, sb_cur, acc);
        compute_half(buf, 4, true, wc_cur, sb_cur, acc);
      }
      if (has_nxt) {
        sync_cta();
        buf = nxt_buf;
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          wc_cur[r] = wc_nxt[r];
          sb_cur[r] = sb_nxt[r];
        }
      }
    }
    if (tail != 0U && active && sub_lane < tail) {
      compute_half(buf, 0, false, wc_cur, sb_cur, acc);
      compute_half(buf, 4, true, wc_cur, sb_cur, acc);
    }
  }
  DecodePdlLc();

#pragma unroll
  for (std::uint32_t m = 0U; m < kM; ++m) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      acc[m][r] += __shfl_down_sync(0xFFFFFFFFU, acc[m][r], 4, 8);
      acc[m][r] += __shfl_down_sync(0xFFFFFFFFU, acc[m][r], 2, 8);
      acc[m][r] += __shfl_down_sync(0xFFFFFFFFU, acc[m][r], 1, 8);
    }
    if (active && sub_lane == 0U) {
      const std::uint64_t y_row = static_cast<std::uint64_t>(m) * a.y_stride;
      const std::uint64_t c_row = static_cast<std::uint64_t>(m) * a.c_stride;
      if constexpr (kGlu) {
        const float g = acc[m][0] * RowScale(a.w, a.first + out);
        const float u = acc[m][1] * RowScale(a.w2, a.first2 + out);
        a.y[y_row + out] = Glu(a.glu, g, u, a.limit, a.up_limit);
      } else {
        float v = acc[m][0] * RowScale(a.w, a.first + out);
        if (a.c != nullptr) v += a.c[c_row + out];
        a.y[y_row + out] = v;
      }
    }
  }
}

// Zero-SMEM, zero-__syncthreads() streaming warp GEMM for 8-bit MLX BF16-offset
// affine weights (group=32 or 64, M=2..8). Loads each 8-bit weight uint4 and
// BF16 scale/bias once, unpacks once, and accumulates across all M input rows
// in registers.
template <std::uint32_t kM, bool kDynamicM, bool kGlu, bool kGrp32, std::uint32_t kOuts,
          std::uint32_t kLanesPerRow>
__global__ void __launch_bounds__(kAffineM1Warps * 32U, 4)
    AffineBf16OffsetMnBit8StreamKernel(const Args a) {
  static_assert(kLanesPerRow == 16U || kLanesPerRow == 32U);
  static_assert(kM >= 2U && kM <= 8U);
  constexpr std::uint32_t kRows = kGlu ? (kOuts * 2U) : kOuts;
  constexpr std::uint32_t kSubWarpsPerCta = (kAffineM1Warps * 32U) / kLanesPerRow;
  constexpr std::uint32_t kGrpChunkShift = kGrp32 ? 1U : 2U;
  const std::uint32_t active_m = kDynamicM ? a.rows : kM;

  const std::uint32_t sub_warp = threadIdx.x / kLanesPerRow;
  const std::uint32_t sub_lane = threadIdx.x & (kLanesPerRow - 1U);
  const std::uint32_t n0 = ((blockIdx.x * kSubWarpsPerCta) + sub_warp) * kOuts;
  const bool active = (n0 < a.outputs);
  const std::uint32_t max_o = active ? (a.outputs - 1U - n0) : 0U;

  const std::uint32_t base_r0 = active ? (a.first + n0) : 0U;
  const std::uint8_t* const w0_base =
      a.w.data + (static_cast<std::uint64_t>(base_r0) * a.w.row_bytes);
  const std::uint8_t* const s0_base =
      a.w.scales + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint8_t* const b0_base =
      a.w.biases + (static_cast<std::uint64_t>(base_r0) * a.w.scale_row_bytes);
  const std::uint32_t base_r1 = (kGlu && active) ? (a.first2 + n0) : 0U;
  const std::uint8_t* const w1_base =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(base_r1) * a.w2.row_bytes)) : nullptr;
  const std::uint8_t* const s1_base =
      kGlu ? (a.w2.scales + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;
  const std::uint8_t* const b1_base =
      kGlu ? (a.w2.biases + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;

  const std::uint32_t chunks = a.w.k >> 4U;
  const std::uint32_t full_iters = chunks / kLanesPerRow;
  const std::uint32_t tail = chunks & (kLanesPerRow - 1U);

  // Coherent scale/bias loads (no __ldg) so NVCC cannot hoist LDG.E.CONSTANT above ACQBULK
  // (RE-069).
  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kRows], std::uint32_t (&sb)[kRows]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t g = c >> kGrpChunkShift;
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t ro = min(o, max_o);
        const std::uint64_t woff0 = (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff;
        const std::uint64_t woff1 = (static_cast<std::uint64_t>(ro) * a.w2.row_bytes) + w_coff;
        const std::uint64_t soff0 = static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes;
        const std::uint64_t soff1 = static_cast<std::uint64_t>(ro) * a.w2.scale_row_bytes;
        wc[o * 2U] = LoadAffine128NoAlloc(w0_base + woff0);
        wc[(o * 2U) + 1U] = LoadAffine128NoAlloc(w1_base + woff1);
        const std::uint32_t sg = reinterpret_cast<const std::uint16_t*>(s0_base + soff0)[g];
        const std::uint32_t bg = reinterpret_cast<const std::uint16_t*>(b0_base + soff0)[g];
        const std::uint32_t su = reinterpret_cast<const std::uint16_t*>(s1_base + soff1)[g];
        const std::uint32_t bu = reinterpret_cast<const std::uint16_t*>(b1_base + soff1)[g];
        sb[o * 2U] = sg | (bg << 16U);
        sb[(o * 2U) + 1U] = su | (bu << 16U);
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t ro = min(r, max_o);
        const std::uint64_t woff = (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff;
        const std::uint64_t soff = static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes;
        wc[r] = LoadAffine128NoAlloc(w0_base + woff);
        const std::uint32_t sv = reinterpret_cast<const std::uint16_t*>(s0_base + soff)[g];
        const std::uint32_t bv = reinterpret_cast<const std::uint16_t*>(b0_base + soff)[g];
        sb[r] = sv | (bv << 16U);
      }
    }
  };

  const auto compute_step = [&](std::uint32_t c, const uint4(&wc)[kRows],
                                const std::uint32_t (&sb)[kRows], float (&acc)[kM][kRows]) {
    const std::uint64_t x_coff = static_cast<std::uint64_t>(c) << 4U;
    float sx[kM];
    float qd[kM][kRows];
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      sx[m] = 0.0f;
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) qd[m][r] = 0.0f;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float2 p02[kRows];
      float2 p13[kRows];
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t word = (q == 0)   ? wc[r].x
                                   : (q == 1) ? wc[r].y
                                   : (q == 2) ? wc[r].z
                                              : wc[r].w;
        p02[r] = AffineUnpack2F16U8(word);
        p13[r] = AffineUnpack2F16U8(word >> 8U);
      }
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        if (!kDynamicM || m < active_m) {
          const float4 xv = reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(m) * a.x_stride) + x_coff)[q];
          sx[m] += (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
          for (std::uint32_t r = 0U; r < kRows; ++r) {
            float s0 = fmaf(p02[r].x, xv.x, 0.0f);
            float s1 = fmaf(p13[r].x, xv.y, 0.0f);
            s0 = fmaf(p02[r].y, xv.z, s0);
            s1 = fmaf(p13[r].y, xv.w, s1);
            qd[m][r] += s0 + s1;
          }
        }
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      const float sv = __uint_as_float(sb[r] << 16U);
      const float bv = __uint_as_float(sb[r] & ~0xFFFFU);
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        if (!kDynamicM || m < active_m) {
          acc[m][r] = fmaf(sv, qd[m][r], fmaf(bv, sx[m], acc[m][r]));
        }
      }
    }
  };

  if (active && (full_iters > 0U || sub_lane < tail) && (sub_lane & 7U) == 0U) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(sub_lane) << 4U;
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t ro = min(o, max_o);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(
            w0_base + (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(
            w1_base + (static_cast<std::uint64_t>(ro) * a.w2.row_bytes) + w_coff));
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t ro = min(r, max_o);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(
            w0_base + (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff));
      }
    }
  }
  DecodePdlSync();

  float acc[kM][kRows];
#pragma unroll
  for (std::uint32_t m = 0U; m < kM; ++m) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) acc[m][r] = 0.0f;
  }

  if (active) {
    if constexpr (kM * kRows >= 8U) {
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const std::uint32_t cur_c = (iter * kLanesPerRow) + sub_lane;
        uint4 wc[kRows];
        std::uint32_t sb[kRows];
        load_w(cur_c, wc, sb);
        compute_step(cur_c, wc, sb, acc);
      }
      if (tail != 0U && sub_lane < tail) {
        const std::uint32_t cur_c = (full_iters * kLanesPerRow) + sub_lane;
        uint4 wc[kRows];
        std::uint32_t sb[kRows];
        load_w(cur_c, wc, sb);
        compute_step(cur_c, wc, sb, acc);
      }
    } else if (full_iters == 0U) {
      if (sub_lane < tail) {
        uint4 wc[kRows];
        std::uint32_t sb[kRows];
        load_w(sub_lane, wc, sb);
        compute_step(sub_lane, wc, sb, acc);
      }
    } else {
      uint4 wc_cur[kRows];
      std::uint32_t sb_cur[kRows];
      load_w(sub_lane, wc_cur, sb_cur);
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const std::uint32_t cur_c = (iter * kLanesPerRow) + sub_lane;
        uint4 wc_nxt[kRows];
        std::uint32_t sb_nxt[kRows];
        if (iter + 1U < full_iters) {
          load_w(((iter + 1U) * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt);
        } else if (tail != 0U && sub_lane < tail) {
          load_w((full_iters * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt);
        }
        compute_step(cur_c, wc_cur, sb_cur, acc);
        if (iter + 1U < full_iters) {
#pragma unroll
          for (std::uint32_t r = 0U; r < kRows; ++r) {
            wc_cur[r] = wc_nxt[r];
            sb_cur[r] = sb_nxt[r];
          }
        } else if (tail != 0U && sub_lane < tail) {
          compute_step((full_iters * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt, acc);
        }
      }
    }
  }
  DecodePdlLc();

#pragma unroll
  for (int offset = static_cast<int>(kLanesPerRow / 2U); offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      if (!kDynamicM || m < active_m) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          acc[m][r] +=
              __shfl_down_sync(0xFFFFFFFFU, acc[m][r], offset, static_cast<int>(kLanesPerRow));
        }
      }
    }
  }
  if (active && sub_lane == 0U) {
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t n = n0 + o;
        if (n < a.outputs) {
          const float rsg = RowScale(a.w, a.first + n);
          const float rsu = RowScale(a.w2, a.first2 + n);
#pragma unroll
          for (std::uint32_t m = 0U; m < kM; ++m) {
            if (!kDynamicM || m < active_m) {
              const std::uint64_t y_row = static_cast<std::uint64_t>(m) * a.y_stride;
              a.y[y_row + n] = Glu(a.glu, acc[m][o * 2U] * rsg, acc[m][(o * 2U) + 1U] * rsu,
                                   a.limit, a.up_limit);
            }
          }
        }
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t n = n0 + r;
        if (n < a.outputs) {
          const float rs = RowScale(a.w, a.first + n);
#pragma unroll
          for (std::uint32_t m = 0U; m < kM; ++m) {
            if (!kDynamicM || m < active_m) {
              const std::uint64_t y_row = static_cast<std::uint64_t>(m) * a.y_stride;
              const std::uint64_t c_row = static_cast<std::uint64_t>(m) * a.c_stride;
              float v = acc[m][r] * rs;
              if (a.c != nullptr) v += a.c[c_row + n];
              a.y[y_row + n] = v;
            }
          }
        }
      }
    }
  }
}

// Zero-memset, zero-atomic, full-PDL intra-CTA Warp-K-Reduce GEMM for small-
// and medium-N 8-bit MLX BF16-offset affine projections (M=2..8).
template <std::uint32_t kM, bool kDynamicM, bool kGlu, bool kGrp32, std::uint32_t kWarps>
__global__ void __launch_bounds__(kWarps * 32U, kWarps == 8U ? 2 : 4)
    AffineBf16OffsetMnBit8WarpKReduceKernel(const Args a) {
  static_assert(kWarps == 4U || kWarps == 8U);
  static_assert(kM >= 2U && kM <= 8U);
  constexpr std::uint32_t kGrpChunkShift = kGrp32 ? 1U : 2U;
  constexpr std::uint32_t kRows = kGlu ? 2U : 1U;
  const std::uint32_t active_m = kDynamicM ? a.rows : kM;
  __shared__ float warp_sums[kM][kRows][kWarps];

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n = blockIdx.x;
  if (n >= a.outputs) return;

  const std::uint32_t total_chunks = a.w.k >> 4U;
  const std::uint32_t total_steps = total_chunks >> 5U;
  const std::uint32_t tail = total_chunks & 31U;
  const std::uint32_t step_begin = (warp * total_steps) / kWarps;
  const std::uint32_t step_end = ((warp + 1U) * total_steps) / kWarps;
  const bool do_tail = (warp + 1U == kWarps) && (tail != 0U);

  const std::uint32_t row0 = a.first + n;
  const std::uint8_t* const w0_base = a.w.data + (static_cast<std::uint64_t>(row0) * a.w.row_bytes);
  const std::uint8_t* const s0_base =
      a.w.scales + (static_cast<std::uint64_t>(row0) * a.w.scale_row_bytes);
  const std::uint8_t* const b0_base =
      a.w.biases + (static_cast<std::uint64_t>(row0) * a.w.scale_row_bytes);
  const std::uint32_t row1 = kGlu ? (a.first2 + n) : 0U;
  const std::uint8_t* const w1_base =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(row1) * a.w2.row_bytes)) : nullptr;
  const std::uint8_t* const s1_base =
      kGlu ? (a.w2.scales + (static_cast<std::uint64_t>(row1) * a.w2.scale_row_bytes)) : nullptr;
  const std::uint8_t* const b1_base =
      kGlu ? (a.w2.biases + (static_cast<std::uint64_t>(row1) * a.w2.scale_row_bytes)) : nullptr;

  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kRows], std::uint32_t (&sb)[kRows]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t g = c >> kGrpChunkShift;
    wc[0] = LoadAffine128NoAlloc(w0_base + w_coff);
    const std::uint32_t sv0 = reinterpret_cast<const std::uint16_t*>(s0_base)[g];
    const std::uint32_t bv0 = reinterpret_cast<const std::uint16_t*>(b0_base)[g];
    sb[0] = sv0 | (bv0 << 16U);
    if constexpr (kGlu) {
      wc[1] = LoadAffine128NoAlloc(w1_base + w_coff);
      const std::uint32_t sv1 = reinterpret_cast<const std::uint16_t*>(s1_base)[g];
      const std::uint32_t bv1 = reinterpret_cast<const std::uint16_t*>(b1_base)[g];
      sb[1] = sv1 | (bv1 << 16U);
    }
  };

  const auto compute_step = [&](std::uint32_t c, const uint4(&wc)[kRows],
                                const std::uint32_t (&sb)[kRows], float (&acc)[kM][kRows]) {
    const std::uint64_t x_coff = static_cast<std::uint64_t>(c) << 4U;
    float sx[kM];
    float qd[kM][kRows];
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      sx[m] = 0.0f;
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) qd[m][r] = 0.0f;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float2 p02[kRows];
      float2 p13[kRows];
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t word = (q == 0)   ? wc[r].x
                                   : (q == 1) ? wc[r].y
                                   : (q == 2) ? wc[r].z
                                              : wc[r].w;
        p02[r] = AffineUnpack2F16U8(word);
        p13[r] = AffineUnpack2F16U8(word >> 8U);
      }
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        if (!kDynamicM || m < active_m) {
          const float4 xv = reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(m) * a.x_stride) + x_coff)[q];
          sx[m] += (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
          for (std::uint32_t r = 0U; r < kRows; ++r) {
            float s0 = fmaf(p02[r].x, xv.x, 0.0f);
            float s1 = fmaf(p13[r].x, xv.y, 0.0f);
            s0 = fmaf(p02[r].y, xv.z, s0);
            s1 = fmaf(p13[r].y, xv.w, s1);
            qd[m][r] += s0 + s1;
          }
        }
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) {
      const float sv = __uint_as_float(sb[r] << 16U);
      const float bv = __uint_as_float(sb[r] & ~0xFFFFU);
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        if (!kDynamicM || m < active_m) {
          acc[m][r] = fmaf(sv, qd[m][r], fmaf(bv, sx[m], acc[m][r]));
        }
      }
    }
  };

  if (step_begin < step_end && (lane & 7U) == 0U) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>((step_begin << 5U) + lane) << 4U;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(w0_base + w_coff));
    if constexpr (kGlu) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(w1_base + w_coff));
    }
  }
  DecodePdlSync();

  float acc[kM][kRows];
#pragma unroll
  for (std::uint32_t m = 0U; m < kM; ++m) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kRows; ++r) acc[m][r] = 0.0f;
  }

  if constexpr (kM * kRows >= 8U) {
    for (std::uint32_t step = step_begin; step < step_end; ++step) {
      const std::uint32_t cur_c = (step << 5U) + lane;
      uint4 wc[kRows];
      std::uint32_t sb[kRows];
      load_w(cur_c, wc, sb);
      compute_step(cur_c, wc, sb, acc);
    }
    if (do_tail && lane < tail) {
      const std::uint32_t cur_c = (total_steps << 5U) + lane;
      uint4 wc[kRows];
      std::uint32_t sb[kRows];
      load_w(cur_c, wc, sb);
      compute_step(cur_c, wc, sb, acc);
    }
  } else if (step_begin < step_end) {
    uint4 wc_cur[kRows];
    std::uint32_t sb_cur[kRows];
    load_w((step_begin << 5U) + lane, wc_cur, sb_cur);
    for (std::uint32_t step = step_begin; step < step_end; ++step) {
      const std::uint32_t cur_c = (step << 5U) + lane;
      uint4 wc_nxt[kRows];
      std::uint32_t sb_nxt[kRows];
      if (step + 1U < step_end) {
        load_w(((step + 1U) << 5U) + lane, wc_nxt, sb_nxt);
      } else if (do_tail && lane < tail) {
        load_w((total_steps << 5U) + lane, wc_nxt, sb_nxt);
      }
      compute_step(cur_c, wc_cur, sb_cur, acc);
      if (step + 1U < step_end) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          wc_cur[r] = wc_nxt[r];
          sb_cur[r] = sb_nxt[r];
        }
      } else if (do_tail && lane < tail) {
        compute_step((total_steps << 5U) + lane, wc_nxt, sb_nxt, acc);
      }
    }
  } else if (do_tail && lane < tail) {
    uint4 wc[kRows];
    std::uint32_t sb[kRows];
    load_w((total_steps << 5U) + lane, wc, sb);
    compute_step((total_steps << 5U) + lane, wc, sb, acc);
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      if (!kDynamicM || m < active_m) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          acc[m][r] += __shfl_down_sync(0xFFFFFFFFU, acc[m][r], offset);
        }
      }
    }
  }
  if (lane == 0U) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      if (!kDynamicM || m < active_m) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          warp_sums[m][r][warp] = acc[m][r];
        }
      }
    }
  }
  __syncthreads();
  DecodePdlLc();

  if (threadIdx.x < active_m) {
    const std::uint32_t m = threadIdx.x;
    const std::uint64_t y_row = static_cast<std::uint64_t>(m) * a.y_stride;
    const std::uint64_t c_row = static_cast<std::uint64_t>(m) * a.c_stride;
    float total0 = 0.0f;
#pragma unroll
    for (std::uint32_t w = 0U; w < kWarps; ++w) total0 += warp_sums[m][0][w];
    if constexpr (kGlu) {
      float total1 = 0.0f;
#pragma unroll
      for (std::uint32_t w = 0U; w < kWarps; ++w) total1 += warp_sums[m][1][w];
      const float g = total0 * RowScale(a.w, a.first + n);
      const float u = total1 * RowScale(a.w2, a.first2 + n);
      a.y[y_row + n] = Glu(a.glu, g, u, a.limit, a.up_limit);
    } else {
      float v = total0 * RowScale(a.w, a.first + n);
      if (a.c != nullptr) v += a.c[c_row + n];
      a.y[y_row + n] = v;
    }
  }
}

template <std::uint32_t kM, bool kDynamicM, bool kGlu>
bool LaunchAffineBf16OffsetMnBit8(const Args& a, bool use_g64, std::uint32_t sms, cudaStream_t s) {
  const auto launch_stream = [&]<std::uint32_t kOuts, std::uint32_t kLanes>() -> bool {
    constexpr std::uint32_t kSubWarps = (kAffineM1Warps * 32U) / kLanes;
    const dim3 grid(Blocks(a.outputs, kSubWarps * kOuts));
    if (use_g64) {
      return AffineLaunch<kAffineM1Warps * 32U>(
          AffineBf16OffsetMnBit8StreamKernel<kM, kDynamicM, kGlu, false, kOuts, kLanes>, grid, 0U,
          s, 1U, a);
    }
    return AffineLaunch<kAffineM1Warps * 32U>(
        AffineBf16OffsetMnBit8StreamKernel<kM, kDynamicM, kGlu, true, kOuts, kLanes>, grid, 0U, s,
        1U, a);
  };
  if (a.w.k < 512U) {
    constexpr std::uint32_t kSubWarps16 = (kAffineM1Warps * 32U) / 16U;
    if constexpr (!kGlu && !kDynamicM) {
      if (a.outputs >= 2U * sms * kSubWarps16 * 2U) {
        return launch_stream.template operator()<2U, 16U>();
      }
    }
    return launch_stream.template operator()<1U, 16U>();
  }
  const std::uint32_t total_steps = a.w.k >> 9U;
  if (total_steps >= 8U && a.outputs <= 16U) {
    const dim3 grid(a.outputs);
    if (use_g64) {
      return AffineLaunch<8U * 32U>(
          AffineBf16OffsetMnBit8WarpKReduceKernel<kM, kDynamicM, kGlu, false, 8U>, grid, 0U, s, 1U,
          a);
    }
    return AffineLaunch<8U * 32U>(
        AffineBf16OffsetMnBit8WarpKReduceKernel<kM, kDynamicM, kGlu, true, 8U>, grid, 0U, s, 1U, a);
  }
  if ((total_steps >= 2U && a.outputs <= 2U * sms) ||
      (total_steps >= 4U && a.outputs <= 4U * sms * kAffineM1Warps)) {
    const dim3 grid(a.outputs);
    if (use_g64) {
      return AffineLaunch<4U * 32U>(
          AffineBf16OffsetMnBit8WarpKReduceKernel<kM, kDynamicM, kGlu, false, 4U>, grid, 0U, s, 1U,
          a);
    }
    return AffineLaunch<4U * 32U>(
        AffineBf16OffsetMnBit8WarpKReduceKernel<kM, kDynamicM, kGlu, true, 4U>, grid, 0U, s, 1U, a);
  }
  if constexpr (!kGlu && !kDynamicM) {
    if (a.outputs >= 2U * sms * kAffineM1Warps * 2U) {
      return launch_stream.template operator()<2U, 32U>();
    }
  }
  return launch_stream.template operator()<1U, 32U>();
}

template <bool kGlu>
bool TryLaunchAffineBf16OffsetMn(const Args& a, Stream stream) {
  if (a.rows < 2U || a.rows > 8U || a.outputs == 0U || a.vector_path != VectorPath::kAutoRows ||
      a.vector_split != 0U || a.vector_cluster != 0U || a.vector_input != 0U ||
      a.vector_mtile != 0U || a.order != nullptr || a.x == nullptr ||
      (reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U || (a.x_stride & 3U) != 0U) {
    return false;
  }
  if (a.w.bits == 8U) {
    if (!AffineBf16OffsetM1WeightFits(a.w)) return false;
    if constexpr (kGlu) {
      if (!AffineBf16OffsetM1WeightFits(a.w2) || a.w2.bits != 8U || a.w2.k != a.w.k ||
          a.w2.group != a.w.group || a.order2 != nullptr || (a.x2 != nullptr && a.x2 != a.x)) {
        return false;
      }
    }
    const bool use_g64 =
        AffineBf16OffsetM1G64Aligned(a.w) && (!kGlu || AffineBf16OffsetM1G64Aligned(a.w2));
    const bool use_g32 =
        AffineBf16OffsetM1G32Aligned(a.w) && (!kGlu || AffineBf16OffsetM1G32Aligned(a.w2));
    if (!use_g64 && !use_g32) return false;
    const AffineDevice device = AffineDeviceOf();
    const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
    auto* const s = static_cast<cudaStream_t>(stream);
    if (a.rows == 2U) return LaunchAffineBf16OffsetMnBit8<2U, false, kGlu>(a, use_g64, sms, s);
    if (a.rows == 3U) return LaunchAffineBf16OffsetMnBit8<3U, false, kGlu>(a, use_g64, sms, s);
    if (a.rows == 4U) return LaunchAffineBf16OffsetMnBit8<4U, false, kGlu>(a, use_g64, sms, s);
    return LaunchAffineBf16OffsetMnBit8<8U, true, kGlu>(a, use_g64, sms, s);
  }
  if (!a.bf16_input_truncation || !AffineBf16OffsetM1WeightFits4(a.w)) return false;
  if constexpr (kGlu) {
    if (!AffineBf16OffsetM1WeightFits4(a.w2) || a.w2.k != a.w.k || a.w2.group != a.w.group ||
        a.order2 != nullptr || (a.x2 != nullptr && a.x2 != a.x)) {
      return false;
    }
  }
  const AffineDevice device = AffineDeviceOf();
  const bool sm8x = (device.arch >= 80 && device.arch < 90);
  if (sm8x && a.rows >= 3U && TryLaunchAffineBf16OffsetSm86SmallMMma(a, kGlu, stream)) {
    return true;
  }
  if (a.rows > 4U) return false;
  auto* const s = static_cast<cudaStream_t>(stream);
  const bool use_g64 =
      AffineBf16OffsetM1G64Aligned(a.w) && (!kGlu || AffineBf16OffsetM1G64Aligned(a.w2));
  const bool use_g32 =
      AffineBf16OffsetM1G32Aligned(a.w) && (!kGlu || AffineBf16OffsetM1G32Aligned(a.w2));
  if (!use_g64 && !use_g32) return false;
  const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
  const std::uint32_t grid16 = Blocks(a.outputs, 16U);
  const std::uint32_t grid8 = Blocks(a.outputs, 8U);
  // When N is too small to saturate all SMs with 4-warp CTAs and K is long, or for short K
  // (512..1024, e.g. shared_expert_down K=640, N=2560) at M=3..4 where scalar FMA suffers tail
  // lane waste, defer to AffineQmmVec256Kernel (sm_90+) MMA tensor cores.
  if (a.rows >= 3U && device.mma && device.arch >= 90 &&
      ((grid16 < 2U * sms && a.w.k >= 1024U) || (a.w.k >= 512U && a.w.k <= 1024U))) {
    return false;
  }
  const auto launch_w = [&]<std::uint32_t kM, std::uint32_t kWarps>(std::uint32_t gx) -> bool {
    if (use_g64) {
      return AffineLaunch<kWarps * 32U>(AffineBf16OffsetMnVec256Kernel<kM, kGlu, false, kWarps>,
                                        dim3(gx), 0U, s, 1U, a);
    }
    return AffineLaunch<kWarps * 32U>(AffineBf16OffsetMnVec256Kernel<kM, kGlu, true, kWarps>,
                                      dim3(gx), 0U, s, 1U, a);
  };
  const auto run = [&]<std::uint32_t kM>() -> bool {
    if (grid16 >= 6U * sms && a.w.k >= 1024U) return launch_w.template operator()<kM, 4U>(grid16);
    return launch_w.template operator()<kM, 2U>(grid8);
  };
  if (a.rows == 2U) return run.template operator()<2U>();
  if (a.rows == 3U) return run.template operator()<3U>();
  return run.template operator()<4U>();
}

template <std::uint32_t kOuts>
__global__ void __launch_bounds__(kAffineM1Warps * 32U)
    AffineBf16OffsetM1MultiKernel(const MultiArgs a) {
  constexpr std::uint32_t kTileOut = kAffineM1Warps * kOuts;
  __shared__ float4 x_smem[2][32 * 9];

  std::uint32_t tile_off[kMaxMultiProjs + 1];
  tile_off[0] = 0U;
#pragma unroll
  for (std::uint32_t i = 0U; i < kMaxMultiProjs; ++i) {
    tile_off[i + 1] =
        tile_off[i] + (i < a.num_projs ? ((a.outputs[i] + kTileOut - 1U) / kTileOut) : 0U);
  }
  const std::uint32_t tile_n = blockIdx.x;
  if (tile_n >= tile_off[a.num_projs]) return;
  std::uint32_t proj = 0U;
#pragma unroll
  for (std::uint32_t i = 1U; i < kMaxMultiProjs; ++i) {
    if (i < a.num_projs && tile_n >= tile_off[i]) proj = i;
  }
  const Operand p = a.w[proj];
  const std::uint32_t first = a.first[proj];
  const std::uint32_t outputs = a.outputs[proj];
  float* const y_base = a.y[proj];
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n0 = ((tile_n - tile_off[proj]) * kTileOut) + (warp * kOuts);
  const bool active = (n0 < outputs);

  const std::uint8_t* w_ptr[kOuts];
  const std::uint16_t* s_ptr[kOuts];
  const std::uint16_t* b_ptr[kOuts];
  if (active) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t row = first + min(n0 + r, outputs - 1U);
      w_ptr[r] = p.data + (static_cast<std::uint64_t>(row) * p.row_bytes);
      const std::uint64_t soff = static_cast<std::uint64_t>(row) * p.scale_row_bytes;
      s_ptr[r] = reinterpret_cast<const std::uint16_t*>(p.scales + soff);
      b_ptr[r] = reinterpret_cast<const std::uint16_t*>(p.biases + soff);
    }
  }

  const std::uint32_t chunks = p.k >> 5U;
  const std::uint32_t full_iters = chunks >> 5U;
  const bool grp32 = (p.group == 32U);
  const bool sb_al4 = ((p.scale_row_bytes & 3U) == 0U) &&
                      ((reinterpret_cast<std::uintptr_t>(p.scales) & 3U) == 0U) &&
                      ((reinterpret_cast<std::uintptr_t>(p.biases) & 3U) == 0U);

  // Coherent loads (no __ldg) so NVCC cannot hoist LDG.E.CONSTANT above ACQBULK (RE-069).
  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kOuts], float (&sv)[kOuts],
                          float (&bv)[kOuts]) {
    const std::uint32_t grp = grp32 ? c : (c >> 1U);
    const std::uint32_t pair = grp >> 1U;
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      wc[r] = *reinterpret_cast<const uint4*>(w_ptr[r] + (static_cast<std::uint64_t>(c) << 4U));
      if (sb_al4) {
        const std::uint32_t sp = reinterpret_cast<const std::uint32_t*>(s_ptr[r])[pair];
        const std::uint32_t bp = reinterpret_cast<const std::uint32_t*>(b_ptr[r])[pair];
        sv[r] = __uint_as_float((grp & 1U) != 0U ? (sp & ~0xFFFFU) : (sp << 16U));
        bv[r] = __uint_as_float((grp & 1U) != 0U ? (bp & ~0xFFFFU) : (bp << 16U));
      } else {
        sv[r] = __uint_as_float(static_cast<std::uint32_t>(s_ptr[r][grp]) << 16U);
        bv[r] = __uint_as_float(static_cast<std::uint32_t>(b_ptr[r][grp]) << 16U);
      }
    }
  };

  if (full_iters > 0U && active && (lane & 7U) == 0U) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      asm volatile(
          "prefetch.global.L2 [%0];" ::"l"(w_ptr[r] + (static_cast<std::uint64_t>(lane) << 4U)));
    }
  }
  DecodePdlSync();
  uint4 wc_cur[kOuts];
  float sv_cur[kOuts];
  float bv_cur[kOuts];
  if (full_iters > 0U && active) {
    load_w(lane, wc_cur, sv_cur, bv_cur);
  }

  const auto load_x_stage = [&](int stage, std::uint32_t base_chunk, std::uint32_t valid_chunks) {
    const auto* const x_base =
        reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(base_chunk) << 5U));
#pragma unroll
    for (std::uint32_t i = 0U; i < 2U; ++i) {
      const std::uint32_t idx = threadIdx.x + (i * (kAffineM1Warps * 32U));
      const std::uint32_t ch = idx >> 3U;
      const std::uint32_t vec = idx & 7U;
      if (ch < valid_chunks) {
        x_smem[stage][(ch * 9U) + vec] = x_base[idx];
      }
    }
  };

  const auto compute_chunk = [&](int stage, const uint4(&wc)[kOuts], const float (&sv)[kOuts],
                                 const float (&bv)[kOuts], float (&acc)[kOuts]) {
    const float4* const x4 = &x_smem[stage][lane * 9U];
    float sx = 0.0f;
    float qd[kOuts];
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) qd[r] = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 xa = x4[2 * q];
      const float4 xb = x4[(2 * q) + 1];
      sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
        const std::uint32_t word = (q == 0)   ? wc[r].x
                                   : (q == 1) ? wc[r].y
                                   : (q == 2) ? wc[r].z
                                              : wc[r].w;
        qd[r] += AffineM1Dot8(word, xa, xb);
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      acc[r] = fmaf(sv[r], qd[r], fmaf(bv[r], sx, acc[r]));
    }
  };

  float acc[kOuts];
#pragma unroll
  for (std::uint32_t r = 0U; r < kOuts; ++r) acc[r] = 0.0f;
  if (full_iters > 0U) {
    load_x_stage(0, 0U, 32U);
    __syncthreads();
  }
  for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
    const int cur_stage = static_cast<int>(iter & 1U);
    const int nxt_stage = cur_stage ^ 1;
    uint4 wc_nxt[kOuts];
    float sv_nxt[kOuts];
    float bv_nxt[kOuts];
    if (iter + 1U < full_iters) {
      if (active) load_w(((iter + 1U) << 5U) + lane, wc_nxt, sv_nxt, bv_nxt);
      load_x_stage(nxt_stage, (iter + 1U) << 5U, 32U);
    }
    if (active) {
      compute_chunk(cur_stage, wc_cur, sv_cur, bv_cur, acc);
    }
    if (iter + 1U < full_iters) {
      __syncthreads();
      if (active) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kOuts; ++r) {
          wc_cur[r] = wc_nxt[r];
          sv_cur[r] = sv_nxt[r];
          bv_cur[r] = bv_nxt[r];
        }
      }
    }
  }
  if ((chunks & 31U) != 0U) {
    const int tail_stage = static_cast<int>(full_iters & 1U);
    load_x_stage(tail_stage, full_iters << 5U, chunks & 31U);
    __syncthreads();
    const std::uint32_t c = (full_iters << 5U) + lane;
    if (active && c < chunks) {
      load_w(c, wc_cur, sv_cur, bv_cur);
      compute_chunk(tail_stage, wc_cur, sv_cur, bv_cur, acc);
    }
  }
  DecodePdlLc();

  if (!active) return;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], offset);
    }
  }
  if (lane == 0U) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t n = n0 + r;
      if (n < outputs) y_base[n] = acc[r] * RowScale(p, first + n);
    }
  }
}

template <bool kGrp32, std::uint32_t kOuts, int kBits = 4>
__global__ void __launch_bounds__(kAffineM1Warps * 32U, 4)
    AffineBf16OffsetM1Vec256MultiKernel(const MultiArgs a) {
  static_assert(kBits == 4 || kBits == 5 || kBits == 6 || kBits == 8);
  constexpr std::uint32_t kTileOut = kAffineM1Warps * kOuts;
  constexpr std::uint64_t kStepBytes = static_cast<std::uint64_t>(8U * kBits);
  using Codes = AffineCodes64<kBits>;
  using Sb = AffineM1Sb<kGrp32>;
  __shared__ float4 x_smem[2][32][16 + 1];

  std::uint32_t tile_off[kMaxMultiProjs + 1];
  tile_off[0] = 0U;
#pragma unroll
  for (std::uint32_t i = 0U; i < kMaxMultiProjs; ++i) {
    tile_off[i + 1] =
        tile_off[i] + (i < a.num_projs ? ((a.outputs[i] + kTileOut - 1U) / kTileOut) : 0U);
  }
  const std::uint32_t tile_n = blockIdx.x;
  if (tile_n >= tile_off[a.num_projs]) return;
  std::uint32_t proj = 0U;
#pragma unroll
  for (std::uint32_t i = 1U; i < kMaxMultiProjs; ++i) {
    if (i < a.num_projs && tile_n >= tile_off[i]) proj = i;
  }
  const Operand p = a.w[proj];
  const std::uint32_t first = a.first[proj];
  const std::uint32_t outputs = a.outputs[proj];
  float* const y_base = a.y[proj];
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n0 = ((tile_n - tile_off[proj]) * kTileOut) + (warp * kOuts);
  const bool active = (n0 < outputs);
  const std::uint32_t max_o = active ? (outputs - 1U - n0) : 0U;

  const std::uint32_t base_r = active ? (first + n0) : 0U;
  const std::uint8_t* const w_base = p.data + (static_cast<std::uint64_t>(base_r) * p.row_bytes);
  const std::uint8_t* const s_base =
      p.scales + (static_cast<std::uint64_t>(base_r) * p.scale_row_bytes);
  const std::uint8_t* const b_base =
      p.biases + (static_cast<std::uint64_t>(base_r) * p.scale_row_bytes);

  const std::uint32_t groups = p.k >> 6U;
  const std::uint32_t full_iters = groups >> 5U;
  const std::uint32_t tail = groups & 31U;

  // Coherent scale/bias loads (no __ldg) so NVCC cannot hoist LDG.E.CONSTANT above ACQBULK
  // (RE-069).
  const auto load_w = [&](std::uint32_t g, Codes(&wc)[kOuts], Sb(&sb)[kOuts]) {
    const std::uint64_t w_goff = static_cast<std::uint64_t>(g) * kStepBytes;
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t ro = min(r, max_o);
      const std::uint64_t woff = (static_cast<std::uint64_t>(ro) * p.row_bytes) + w_goff;
      const std::uint64_t soff = static_cast<std::uint64_t>(ro) * p.scale_row_bytes;
      wc[r] = LoadAffineCodes64NoAlloc<kBits>(w_base + woff);
      if constexpr (kGrp32) {
        sb[r].s = reinterpret_cast<const std::uint32_t*>(s_base + soff)[g];
        sb[r].b = reinterpret_cast<const std::uint32_t*>(b_base + soff)[g];
      } else {
        const std::uint32_t sv = reinterpret_cast<const std::uint16_t*>(s_base + soff)[g];
        const std::uint32_t bv = reinterpret_cast<const std::uint16_t*>(b_base + soff)[g];
        sb[r].sb = sv | (bv << 16U);
      }
    }
  };

  if (active && (full_iters > 0U || lane < tail) && (lane & 3U) == 0U) {
    const std::uint64_t w_goff = static_cast<std::uint64_t>(lane) * kStepBytes;
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t ro = min(r, max_o);
      asm volatile("prefetch.global.L2 [%0];" ::"l"(
          w_base + (static_cast<std::uint64_t>(ro) * p.row_bytes) + w_goff));
    }
  }
  DecodePdlSync();
  Codes wc_cur[kOuts];
  Sb sb_cur[kOuts];
  if (full_iters > 0U) {
    if (active) load_w(lane, wc_cur, sb_cur);
  } else if (active && lane < tail) {
    load_w(lane, wc_cur, sb_cur);
  }

  const auto load_x_stage = [&](int stage, std::uint32_t base_grp, std::uint32_t valid_grps) {
    const auto* const x_base =
        reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(base_grp) << 6U));
#pragma unroll
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      const std::uint32_t idx = threadIdx.x + (i * (kAffineM1Warps * 32U));
      const std::uint32_t grp = idx >> 4U;
      const std::uint32_t vec = idx & 15U;
      if (grp < valid_grps) {
        x_smem[stage][grp][vec] = x_base[idx];
      }
    }
  };

  const auto compute_chunk = [&](int stage, const Codes(&wc)[kOuts], const Sb(&sb)[kOuts],
                                 float (&acc)[kOuts]) {
    const float4* const x4 = x_smem[stage][lane];
    float sx0 = 0.0f;
    float qd0[kOuts];
    if constexpr (kBits == 4) {
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) qd0[r] = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa = x4[2 * q];
        const float4 xb = x4[(2 * q) + 1];
        sx0 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
        for (std::uint32_t r = 0U; r < kOuts; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].v.lo.x
                                     : (q == 1) ? wc[r].v.lo.y
                                     : (q == 2) ? wc[r].v.lo.z
                                                : wc[r].v.lo.w;
          qd0[r] += AffineM1Dot8(word, xa, xb);
        }
      }
    } else {
      sx0 = AffineSum32(x4);
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
        qd0[r] = AffineDot32Half<kBits>(wc[r], 0, x4);
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      float sv;
      float bv;
      if constexpr (kGrp32) {
        sv = __uint_as_float(sb[r].s << 16U);
        bv = __uint_as_float(sb[r].b << 16U);
      } else {
        sv = __uint_as_float(sb[r].sb << 16U);
        bv = __uint_as_float(sb[r].sb & ~0xFFFFU);
      }
      acc[r] = fmaf(sv, qd0[r], fmaf(bv, sx0, acc[r]));
    }
    float sx1 = 0.0f;
    float qd1[kOuts];
    if constexpr (kBits == 4) {
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) qd1[r] = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa = x4[8 + (2 * q)];
        const float4 xb = x4[8 + (2 * q) + 1];
        sx1 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
        for (std::uint32_t r = 0U; r < kOuts; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].v.hi.x
                                     : (q == 1) ? wc[r].v.hi.y
                                     : (q == 2) ? wc[r].v.hi.z
                                                : wc[r].v.hi.w;
          qd1[r] += AffineM1Dot8(word, xa, xb);
        }
      }
    } else {
      sx1 = AffineSum32(x4 + 8);
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
        qd1[r] = AffineDot32Half<kBits>(wc[r], 1, x4 + 8);
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      float sv;
      float bv;
      if constexpr (kGrp32) {
        sv = __uint_as_float(sb[r].s & ~0xFFFFU);
        bv = __uint_as_float(sb[r].b & ~0xFFFFU);
      } else {
        sv = __uint_as_float(sb[r].sb << 16U);
        bv = __uint_as_float(sb[r].sb & ~0xFFFFU);
      }
      acc[r] = fmaf(sv, qd1[r], fmaf(bv, sx1, acc[r]));
    }
  };

  float acc[kOuts];
#pragma unroll
  for (std::uint32_t r = 0U; r < kOuts; ++r) acc[r] = 0.0f;
  if (full_iters == 0U) {
    load_x_stage(0, 0U, tail);
    __syncthreads();
    if (active && lane < tail) {
      compute_chunk(0, wc_cur, sb_cur, acc);
    }
  } else {
    load_x_stage(0, 0U, 32U);
    __syncthreads();
    for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
      const int cur_stage = static_cast<int>(iter & 1U);
      const int nxt_stage = cur_stage ^ 1;
      Codes wc_nxt[kOuts];
      Sb sb_nxt[kOuts];
      if (iter + 1U < full_iters) {
        if (active) load_w(((iter + 1U) << 5U) + lane, wc_nxt, sb_nxt);
        load_x_stage(nxt_stage, (iter + 1U) << 5U, 32U);
      } else if (tail != 0U) {
        if (active && lane < tail) load_w((full_iters << 5U) + lane, wc_nxt, sb_nxt);
        load_x_stage(nxt_stage, full_iters << 5U, tail);
      }
      if (active) {
        compute_chunk(cur_stage, wc_cur, sb_cur, acc);
      }
      if (iter + 1U < full_iters) {
        __syncthreads();
        if (active) {
#pragma unroll
          for (std::uint32_t r = 0U; r < kOuts; ++r) {
            wc_cur[r] = wc_nxt[r];
            sb_cur[r] = sb_nxt[r];
          }
        }
      } else if (tail != 0U) {
        __syncthreads();
        if (active && lane < tail) {
          compute_chunk(nxt_stage, wc_nxt, sb_nxt, acc);
        }
      }
    }
  }
  DecodePdlLc();

  if (!active) return;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], offset);
    }
  }
  if (lane == 0U) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t n = n0 + r;
      if (n < outputs) y_base[n] = acc[r] * RowScale(p, first + n);
    }
  }
}

// W11B / W19B: single-launch M=2..4 direct-register multi-projection 4-bit BF16-offset
// affine kernel (single-buffered BF16-rounded x in SMEM, 9/13.5/18 KiB <= 24 KiB for 4 CTAs/SM,
// 1x weight unpack across kM rows, STACK:0).
template <std::uint32_t kM, bool kGrp32, std::uint32_t kWarps>
__global__ void __launch_bounds__(kWarps * 32U, 6)
    AffineBf16OffsetMnVec256MultiKernel(const MultiArgs a) {
  constexpr std::uint32_t kTileOut = kWarps * 4U;
  using Sb = AffineM1Sb<kGrp32>;
  __shared__ uint4 x_smem[2][kM][8][8];
  __shared__ float x_sum_smem[2][kM][16];

  std::uint32_t tile_off[kMaxMultiProjs + 1];
  tile_off[0] = 0U;
#pragma unroll
  for (std::uint32_t i = 0U; i < kMaxMultiProjs; ++i) {
    tile_off[i + 1] =
        tile_off[i] + (i < a.num_projs ? ((a.outputs[i] + kTileOut - 1U) / kTileOut) : 0U);
  }
  const std::uint32_t tile_n = blockIdx.x;
  if (tile_n >= tile_off[a.num_projs]) {
    DecodePdlLc();
    return;
  }
  std::uint32_t proj = 0U;
#pragma unroll
  for (std::uint32_t i = 1U; i < kMaxMultiProjs; ++i) {
    if (i < a.num_projs && tile_n >= tile_off[i]) proj = i;
  }
  const Operand p = a.w[proj];
  const std::uint32_t first = a.first[proj];
  const std::uint32_t outputs = a.outputs[proj];
  float* const y_base = a.y[proj];
  const std::uint64_t y_stride = a.y_stride[proj];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub_id = tid >> 3U;
  const std::uint32_t sub_lane = tid & 7U;
  const std::uint32_t out = ((tile_n - tile_off[proj]) * kTileOut) + sub_id;
  const bool active = (out < outputs);

  const std::uint32_t base_r = active ? (first + out) : 0U;
  const std::uint8_t* const w_base = p.data + (static_cast<std::uint64_t>(base_r) * p.row_bytes);
  const std::uint8_t* const s_base =
      p.scales + (static_cast<std::uint64_t>(base_r) * p.scale_row_bytes);
  const std::uint8_t* const b_base =
      p.biases + (static_cast<std::uint64_t>(base_r) * p.scale_row_bytes);

  const std::uint32_t num_grps = p.k >> 6U;
  const std::uint32_t full_iters = num_grps >> 3U;
  const std::uint32_t tail = num_grps & 7U;

  // Coherent scale/bias loads (no __ldg) so NVCC cannot hoist LDG.E.CONSTANT above ACQBULK
  // (RE-069).
  const auto load_w = [&](std::uint32_t g, AffineVec256& wc, Sb& sb) {
    const std::uint64_t w_goff = static_cast<std::uint64_t>(g) << 5U;
    wc = LoadAffine256NoAlloc(w_base + w_goff);
    if constexpr (kGrp32) {
      sb.s = reinterpret_cast<const std::uint32_t*>(s_base)[g];
      sb.b = reinterpret_cast<const std::uint32_t*>(b_base)[g];
    } else {
      const std::uint32_t sv = reinterpret_cast<const std::uint16_t*>(s_base)[g];
      const std::uint32_t bv = reinterpret_cast<const std::uint16_t*>(b_base)[g];
      sb.sb = sv | (bv << 16U);
    }
  };

  if (active && (full_iters != 0U || sub_lane < tail) && (sub_lane & 3U) == 0U) {
    const std::uint64_t w_goff = static_cast<std::uint64_t>(sub_lane) << 5U;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(w_base + w_goff));
    if (sub_lane == 0U) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(s_base));
      asm volatile("prefetch.global.L2 [%0];" ::"l"(b_base));
    }
  }
  DecodePdlSync();
  AffineVec256 wc_cur;
  Sb sb_cur;
  if (active && (full_iters != 0U || sub_lane < tail)) {
    load_w(sub_lane, wc_cur, sb_cur);
  }

  const auto load_x_stage = [&](std::uint32_t buf, std::uint32_t base_grp,
                                std::uint32_t valid_grps) {
    if constexpr (kWarps == 4U) {
      const std::uint32_t m_off = tid >> 6U;
      const std::uint32_t idx = tid & 63U;
      const std::uint32_t grp = idx >> 3U;
      const std::uint32_t vec = idx & 7U;
#pragma unroll
      for (std::uint32_t m0 = 0U; m0 < kM; m0 += 2U) {
        const std::uint32_t m = m0 + m_off;
        float s8 = 0.0f;
        if (m < kM && grp < valid_grps) {
          const auto* const x_base =
              reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(m) * a.x_stride) +
                                              (static_cast<std::uint64_t>(base_grp) << 6U));
          const float4 va = x_base[2U * idx];
          const float4 vb = x_base[(2U * idx) + 1U];
          const uint4 xv = make_uint4(decode::PackPair<__nv_bfloat16>(va.x, va.y),
                                      decode::PackPair<__nv_bfloat16>(va.z, va.w),
                                      decode::PackPair<__nv_bfloat16>(vb.x, vb.y),
                                      decode::PackPair<__nv_bfloat16>(vb.z, vb.w));
          x_smem[buf][m][grp][vec ^ grp] = xv;
          s8 = AffineSum8Bf16(xv);
        }
        s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 1);
        s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 2);
        if (m < kM && grp < valid_grps && (vec & 3U) == 0U) {
          x_sum_smem[buf][m][(grp << 1U) + (vec >> 2U)] = s8;
        }
      }
    } else {
      const std::uint32_t idx = tid;
      const std::uint32_t grp = idx >> 3U;
      const std::uint32_t vec = idx & 7U;
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        float s8 = 0.0f;
        if (grp < valid_grps) {
          const auto* const x_base =
              reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(m) * a.x_stride) +
                                              (static_cast<std::uint64_t>(base_grp) << 6U));
          const float4 va = x_base[2U * idx];
          const float4 vb = x_base[(2U * idx) + 1U];
          const uint4 xv = make_uint4(decode::PackPair<__nv_bfloat16>(va.x, va.y),
                                      decode::PackPair<__nv_bfloat16>(va.z, va.w),
                                      decode::PackPair<__nv_bfloat16>(vb.x, vb.y),
                                      decode::PackPair<__nv_bfloat16>(vb.z, vb.w));
          x_smem[buf][m][grp][vec ^ grp] = xv;
          s8 = AffineSum8Bf16(xv);
        }
        s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 1);
        s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 2);
        if (grp < valid_grps && (vec & 3U) == 0U) {
          x_sum_smem[buf][m][(grp << 1U) + (vec >> 2U)] = s8;
        }
      }
    }
  };

  const auto compute_half = [&](std::uint32_t buf, int q_base, bool hi, const AffineVec256& wc,
                                const Sb& sb, float (&acc)[kM]) {
    float qd[kM];
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) qd[m] = 0.0f;
    const uint4 wv = hi ? wc.hi : wc.lo;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const std::uint32_t word = (q == 0) ? wv.x : (q == 1) ? wv.y : (q == 2) ? wv.z : wv.w;
      const float2 p0 = AffineUnpack2F16(word);
      const float2 p1 = AffineUnpack2F16(word >> 4U);
      const float2 p2 = AffineUnpack2F16(word >> 8U);
      const float2 p3 = AffineUnpack2F16(word >> 12U);
      const std::uint32_t swz = (static_cast<std::uint32_t>(q_base + q)) ^ sub_lane;
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        const uint4 xv = x_smem[buf][m][sub_lane][swz];
        const float4 xa =
            make_float4(__uint_as_float(xv.x << 16U), __uint_as_float(xv.x & ~0xFFFFU),
                        __uint_as_float(xv.y << 16U), __uint_as_float(xv.y & ~0xFFFFU));
        const float4 xb =
            make_float4(__uint_as_float(xv.z << 16U), __uint_as_float(xv.z & ~0xFFFFU),
                        __uint_as_float(xv.w << 16U), __uint_as_float(xv.w & ~0xFFFFU));
        float s0 = fmaf(p0.x, xa.x, 0.0f);
        float s1 = fmaf(p0.y, xb.x, 0.0f);
        s0 = fmaf(p1.x, xa.y, s0);
        s1 = fmaf(p1.y, xb.y, s1);
        s0 = fmaf(p2.x, xa.z, s0);
        s1 = fmaf(p2.y, xb.z, s1);
        s0 = fmaf(p3.x, xa.w, s0);
        s1 = fmaf(p3.y, xb.w, s1);
        qd[m] += s0 + s1;
      }
    }
    const std::uint32_t sum_idx = (sub_lane << 1U) + (hi ? 1U : 0U);
    float sv;
    float bv;
    if constexpr (kGrp32) {
      sv = hi ? __uint_as_float(sb.s & ~0xFFFFU) : __uint_as_float(sb.s << 16U);
      bv = hi ? __uint_as_float(sb.b & ~0xFFFFU) : __uint_as_float(sb.b << 16U);
    } else {
      sv = __uint_as_float(sb.sb << 16U);
      bv = __uint_as_float(sb.sb & ~0xFFFFU);
    }
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      acc[m] = fmaf(sv, qd[m], fmaf(bv, x_sum_smem[buf][m][sum_idx], acc[m]));
    }
  };

  float acc[kM];
#pragma unroll
  for (std::uint32_t m = 0U; m < kM; ++m) acc[m] = 0.0f;

  load_x_stage(0U, 0U, (full_iters != 0U) ? 8U : tail);
  __syncthreads();
  if (full_iters == 0U) {
    if (active && sub_lane < tail) {
      compute_half(0U, 0, false, wc_cur, sb_cur, acc);
      compute_half(0U, 4, true, wc_cur, sb_cur, acc);
    }
  } else {
    std::uint32_t buf = 0U;
    for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
      const std::uint32_t nxt_buf = buf ^ 1U;
      const bool has_nxt = (iter + 1U < full_iters) || (tail != 0U);
      AffineVec256 wc_nxt;
      Sb sb_nxt;
      if (iter + 1U < full_iters) {
        if (active) load_w(((iter + 1U) << 3U) + sub_lane, wc_nxt, sb_nxt);
      } else if (tail != 0U) {
        if (active && sub_lane < tail) load_w((full_iters << 3U) + sub_lane, wc_nxt, sb_nxt);
      }
      if (has_nxt) {
        load_x_stage(nxt_buf, (iter + 1U) << 3U, (iter + 1U < full_iters) ? 8U : tail);
      }
      if (active) {
        compute_half(buf, 0, false, wc_cur, sb_cur, acc);
        compute_half(buf, 4, true, wc_cur, sb_cur, acc);
      }
      if (has_nxt) {
        __syncthreads();
        buf = nxt_buf;
        wc_cur = wc_nxt;
        sb_cur = sb_nxt;
      }
    }
    if (tail != 0U && active && sub_lane < tail) {
      compute_half(buf, 0, false, wc_cur, sb_cur, acc);
      compute_half(buf, 4, true, wc_cur, sb_cur, acc);
    }
  }
  DecodePdlLc();

#pragma unroll
  for (std::uint32_t m = 0U; m < kM; ++m) {
    acc[m] += __shfl_down_sync(0xFFFFFFFFU, acc[m], 4, 8);
    acc[m] += __shfl_down_sync(0xFFFFFFFFU, acc[m], 2, 8);
    acc[m] += __shfl_down_sync(0xFFFFFFFFU, acc[m], 1, 8);
    if (active && sub_lane == 0U) {
      const std::uint64_t y_row = static_cast<std::uint64_t>(m) * y_stride;
      y_base[y_row + out] = acc[m] * RowScale(p, first + out);
    }
  }
}

// Zero-SMEM, zero-__syncthreads() streaming warp multi-projection GEMM for
// 8-bit MLX BF16-offset affine weights (M=2..8).
template <std::uint32_t kM, bool kDynamicM, bool kGrp32, std::uint32_t kOuts,
          std::uint32_t kLanesPerRow>
__global__ void __launch_bounds__(kAffineM1Warps * 32U, 4)
    AffineBf16OffsetMnBit8StreamMultiKernel(const MultiArgs a) {
  static_assert(kLanesPerRow == 16U || kLanesPerRow == 32U);
  static_assert(kM >= 2U && kM <= 8U);
  constexpr std::uint32_t kSubWarpsPerCta = (kAffineM1Warps * 32U) / kLanesPerRow;
  constexpr std::uint32_t kTileOut = kSubWarpsPerCta * kOuts;
  constexpr std::uint32_t kGrpChunkShift = kGrp32 ? 1U : 2U;
  const std::uint32_t active_m = kDynamicM ? a.rows : kM;

  std::uint32_t tile_off[kMaxMultiProjs + 1];
  tile_off[0] = 0U;
#pragma unroll
  for (std::uint32_t i = 0U; i < kMaxMultiProjs; ++i) {
    tile_off[i + 1] =
        tile_off[i] + (i < a.num_projs ? ((a.outputs[i] + kTileOut - 1U) / kTileOut) : 0U);
  }
  const std::uint32_t tile_n = blockIdx.x;
  if (tile_n >= tile_off[a.num_projs]) return;
  std::uint32_t proj = 0U;
#pragma unroll
  for (std::uint32_t i = 1U; i < kMaxMultiProjs; ++i) {
    if (i < a.num_projs && tile_n >= tile_off[i]) proj = i;
  }
  const Operand p = a.w[proj];
  const std::uint32_t first = a.first[proj];
  const std::uint32_t outputs = a.outputs[proj];
  float* const y_base = a.y[proj];
  const std::uint64_t y_stride = a.y_stride[proj];
  const std::uint32_t sub_warp = threadIdx.x / kLanesPerRow;
  const std::uint32_t sub_lane = threadIdx.x & (kLanesPerRow - 1U);
  const std::uint32_t n0 = ((tile_n - tile_off[proj]) * kTileOut) + (sub_warp * kOuts);
  const bool active = (n0 < outputs);
  const std::uint32_t max_o = active ? (outputs - 1U - n0) : 0U;

  const std::uint32_t base_r = active ? (first + n0) : 0U;
  const std::uint8_t* const w_base = p.data + (static_cast<std::uint64_t>(base_r) * p.row_bytes);
  const std::uint8_t* const s_base =
      p.scales + (static_cast<std::uint64_t>(base_r) * p.scale_row_bytes);
  const std::uint8_t* const b_base =
      p.biases + (static_cast<std::uint64_t>(base_r) * p.scale_row_bytes);

  const std::uint32_t chunks = p.k >> 4U;
  const std::uint32_t full_iters = chunks / kLanesPerRow;
  const std::uint32_t tail = chunks & (kLanesPerRow - 1U);

  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kOuts], std::uint32_t (&sb)[kOuts]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t g = c >> kGrpChunkShift;
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t ro = min(r, max_o);
      const std::uint64_t woff = (static_cast<std::uint64_t>(ro) * p.row_bytes) + w_coff;
      const std::uint64_t soff = static_cast<std::uint64_t>(ro) * p.scale_row_bytes;
      wc[r] = LoadAffine128NoAlloc(w_base + woff);
      const std::uint32_t sv = reinterpret_cast<const std::uint16_t*>(s_base + soff)[g];
      const std::uint32_t bv = reinterpret_cast<const std::uint16_t*>(b_base + soff)[g];
      sb[r] = sv | (bv << 16U);
    }
  };

  const auto compute_step = [&](std::uint32_t c, const uint4(&wc)[kOuts],
                                const std::uint32_t (&sb)[kOuts], float (&acc)[kM][kOuts]) {
    const std::uint64_t x_coff = static_cast<std::uint64_t>(c) << 4U;
    float sx[kM];
    float qd[kM][kOuts];
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      sx[m] = 0.0f;
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) qd[m][r] = 0.0f;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float2 p02[kOuts];
      float2 p13[kOuts];
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
        const std::uint32_t word = (q == 0)   ? wc[r].x
                                   : (q == 1) ? wc[r].y
                                   : (q == 2) ? wc[r].z
                                              : wc[r].w;
        p02[r] = AffineUnpack2F16U8(word);
        p13[r] = AffineUnpack2F16U8(word >> 8U);
      }
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        if (!kDynamicM || m < active_m) {
          const float4 xv = reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(m) * a.x_stride) + x_coff)[q];
          sx[m] += (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
          for (std::uint32_t r = 0U; r < kOuts; ++r) {
            float s0 = fmaf(p02[r].x, xv.x, 0.0f);
            float s1 = fmaf(p13[r].x, xv.y, 0.0f);
            s0 = fmaf(p02[r].y, xv.z, s0);
            s1 = fmaf(p13[r].y, xv.w, s1);
            qd[m][r] += s0 + s1;
          }
        }
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const float sv = __uint_as_float(sb[r] << 16U);
      const float bv = __uint_as_float(sb[r] & ~0xFFFFU);
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        if (!kDynamicM || m < active_m) {
          acc[m][r] = fmaf(sv, qd[m][r], fmaf(bv, sx[m], acc[m][r]));
        }
      }
    }
  };

  if (active && (full_iters > 0U || sub_lane < tail) && (sub_lane & 7U) == 0U) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(sub_lane) << 4U;
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t ro = min(r, max_o);
      asm volatile("prefetch.global.L2 [%0];" ::"l"(
          w_base + (static_cast<std::uint64_t>(ro) * p.row_bytes) + w_coff));
    }
  }
  DecodePdlSync();

  float acc[kM][kOuts];
#pragma unroll
  for (std::uint32_t m = 0U; m < kM; ++m) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) acc[m][r] = 0.0f;
  }

  if (active) {
    if constexpr (kM * kOuts >= 8U) {
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const std::uint32_t cur_c = (iter * kLanesPerRow) + sub_lane;
        uint4 wc[kOuts];
        std::uint32_t sb[kOuts];
        load_w(cur_c, wc, sb);
        compute_step(cur_c, wc, sb, acc);
      }
      if (tail != 0U && sub_lane < tail) {
        const std::uint32_t cur_c = (full_iters * kLanesPerRow) + sub_lane;
        uint4 wc[kOuts];
        std::uint32_t sb[kOuts];
        load_w(cur_c, wc, sb);
        compute_step(cur_c, wc, sb, acc);
      }
    } else if (full_iters == 0U) {
      if (sub_lane < tail) {
        uint4 wc[kOuts];
        std::uint32_t sb[kOuts];
        load_w(sub_lane, wc, sb);
        compute_step(sub_lane, wc, sb, acc);
      }
    } else {
      uint4 wc_cur[kOuts];
      std::uint32_t sb_cur[kOuts];
      load_w(sub_lane, wc_cur, sb_cur);
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const std::uint32_t cur_c = (iter * kLanesPerRow) + sub_lane;
        uint4 wc_nxt[kOuts];
        std::uint32_t sb_nxt[kOuts];
        if (iter + 1U < full_iters) {
          load_w(((iter + 1U) * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt);
        } else if (tail != 0U && sub_lane < tail) {
          load_w((full_iters * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt);
        }
        compute_step(cur_c, wc_cur, sb_cur, acc);
        if (iter + 1U < full_iters) {
#pragma unroll
          for (std::uint32_t r = 0U; r < kOuts; ++r) {
            wc_cur[r] = wc_nxt[r];
            sb_cur[r] = sb_nxt[r];
          }
        } else if (tail != 0U && sub_lane < tail) {
          compute_step((full_iters * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt, acc);
        }
      }
    }
  }
  DecodePdlLc();

#pragma unroll
  for (int offset = static_cast<int>(kLanesPerRow / 2U); offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      if (!kDynamicM || m < active_m) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kOuts; ++r) {
          acc[m][r] +=
              __shfl_down_sync(0xFFFFFFFFU, acc[m][r], offset, static_cast<int>(kLanesPerRow));
        }
      }
    }
  }
  if (active && sub_lane == 0U) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t n = n0 + r;
      if (n < outputs) {
        const float rs = RowScale(p, first + n);
#pragma unroll
        for (std::uint32_t m = 0U; m < kM; ++m) {
          if (!kDynamicM || m < active_m) {
            const std::uint64_t y_row = static_cast<std::uint64_t>(m) * y_stride;
            y_base[y_row + n] = acc[m][r] * rs;
          }
        }
      }
    }
  }
}

template <std::uint32_t kM, bool kDynamicM>
bool LaunchAffineBf16OffsetMnBit8Multi(const MultiArgs& a, bool all_g64,
                                       std::uint32_t total_outputs, std::uint32_t sms,
                                       cudaStream_t s) {
  const auto launch_stream_multi = [&]<std::uint32_t kOuts, std::uint32_t kLanes>() -> bool {
    constexpr std::uint32_t kSubWarps = (kAffineM1Warps * 32U) / kLanes;
    constexpr std::uint32_t kTileOut = kSubWarps * kOuts;
    std::uint32_t total_tiles = 0U;
    for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
      total_tiles += (a.outputs[i] + kTileOut - 1U) / kTileOut;
    }
    if (all_g64) {
      return AffineLaunch<kAffineM1Warps * 32U>(
          AffineBf16OffsetMnBit8StreamMultiKernel<kM, kDynamicM, false, kOuts, kLanes>,
          dim3(total_tiles), 0U, s, 1U, a);
    }
    return AffineLaunch<kAffineM1Warps * 32U>(
        AffineBf16OffsetMnBit8StreamMultiKernel<kM, kDynamicM, true, kOuts, kLanes>,
        dim3(total_tiles), 0U, s, 1U, a);
  };
  if (a.w[0].k < 512U) {
    constexpr std::uint32_t kSubWarps16 = (kAffineM1Warps * 32U) / 16U;
    if constexpr (!kDynamicM) {
      if (total_outputs >= 2U * sms * kSubWarps16 * 2U) {
        return launch_stream_multi.template operator()<2U, 16U>();
      }
    }
    return launch_stream_multi.template operator()<1U, 16U>();
  }
  if constexpr (!kDynamicM) {
    if (total_outputs >= 2U * sms * kAffineM1Warps * 2U) {
      return launch_stream_multi.template operator()<2U, 32U>();
    }
  }
  return launch_stream_multi.template operator()<1U, 32U>();
}

bool TryLaunchAffineBf16OffsetMnMulti(const MultiArgs& a, cudaStream_t s) {
  if (a.rows < 2U || a.rows > 8U || a.permuted || a.x == nullptr ||
      (reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U || (a.x_stride & 3U) != 0U) {
    return false;
  }
  if (a.num_projs > 0U && a.w[0].bits == 8U) {
    std::uint32_t total_outputs = 0U;
    bool all_g64 = true;
    bool all_g32 = true;
    for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
      if (!AffineBf16OffsetM1WeightFits(a.w[i]) || a.w[i].bits != 8U || a.w[i].k != a.w[0].k ||
          a.outputs[i] == 0U) {
        return false;
      }
      if (!AffineBf16OffsetM1G64Aligned(a.w[i])) all_g64 = false;
      if (!AffineBf16OffsetM1G32Aligned(a.w[i])) all_g32 = false;
      total_outputs += a.outputs[i];
    }
    if (total_outputs == 0U || (!all_g64 && !all_g32)) return false;
    const AffineDevice device = AffineDeviceOf();
    const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
    if (a.rows == 2U) {
      return LaunchAffineBf16OffsetMnBit8Multi<2U, false>(a, all_g64, total_outputs, sms, s);
    }
    if (a.rows == 3U) {
      return LaunchAffineBf16OffsetMnBit8Multi<3U, false>(a, all_g64, total_outputs, sms, s);
    }
    if (a.rows == 4U) {
      return LaunchAffineBf16OffsetMnBit8Multi<4U, false>(a, all_g64, total_outputs, sms, s);
    }
    return LaunchAffineBf16OffsetMnBit8Multi<8U, true>(a, all_g64, total_outputs, sms, s);
  }
  if (!a.bf16_input_truncation) return false;
  std::uint32_t total_outputs = 0U;
  bool all_g64 = true;
  bool all_g32 = true;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    if (!AffineBf16OffsetM1WeightFits4(a.w[i]) || a.w[i].k != a.w[0].k || a.outputs[i] == 0U) {
      return false;
    }
    if (!AffineBf16OffsetM1G64Aligned(a.w[i])) all_g64 = false;
    if (!AffineBf16OffsetM1G32Aligned(a.w[i])) all_g32 = false;
    total_outputs += a.outputs[i];
  }
  if (total_outputs == 0U) return false;
  const AffineDevice device = AffineDeviceOf();
  const bool sm8x = (device.arch >= 80 && device.arch < 90);
  if (sm8x && a.rows >= 3U && TryLaunchAffineBf16OffsetSm86SmallMMmaMulti(a, s)) {
    return true;
  }
  if (a.rows > 4U || (!all_g64 && !all_g32)) {
    return false;
  }
  const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
  std::uint32_t total_tiles16 = 0U;
  std::uint32_t total_tiles8 = 0U;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    total_tiles16 += (a.outputs[i] + 15U) / 16U;
    total_tiles8 += (a.outputs[i] + 7U) / 8U;
  }
  const bool use_w4 = (total_tiles16 >= 6U * sms);
  const auto run = [&]<std::uint32_t kM>() -> bool {
    if (use_w4) {
      if (all_g64) {
        return AffineLaunch<128U>(AffineBf16OffsetMnVec256MultiKernel<kM, false, 4U>,
                                  dim3(total_tiles16), 0U, s, 1U, a);
      }
      return AffineLaunch<128U>(AffineBf16OffsetMnVec256MultiKernel<kM, true, 4U>,
                                dim3(total_tiles16), 0U, s, 1U, a);
    }
    if (all_g64) {
      return AffineLaunch<64U>(AffineBf16OffsetMnVec256MultiKernel<kM, false, 2U>,
                               dim3(total_tiles8), 0U, s, 1U, a);
    }
    return AffineLaunch<64U>(AffineBf16OffsetMnVec256MultiKernel<kM, true, 2U>, dim3(total_tiles8),
                             0U, s, 1U, a);
  };
  if (a.rows == 2U) return run.template operator()<2U>();
  if (a.rows == 3U) return run.template operator()<3U>();
  return run.template operator()<4U>();
}

// Zero-SMEM, zero-__syncthreads() streaming warp multi-projection GEMV for
// 8-bit MLX BF16-offset affine weights (M=1).
template <bool kGrp32, std::uint32_t kOuts, std::uint32_t kLanesPerRow>
__global__ void __launch_bounds__(kAffineM1Warps * 32U, 4)
    AffineBf16OffsetM1Bit8StreamMultiKernel(const MultiArgs a) {
  static_assert(kLanesPerRow == 16U || kLanesPerRow == 32U);
  constexpr std::uint32_t kSubWarpsPerCta = (kAffineM1Warps * 32U) / kLanesPerRow;
  constexpr std::uint32_t kTileOut = kSubWarpsPerCta * kOuts;
  constexpr std::uint32_t kGrpChunkShift = kGrp32 ? 1U : 2U;

  std::uint32_t tile_off[kMaxMultiProjs + 1];
  tile_off[0] = 0U;
#pragma unroll
  for (std::uint32_t i = 0U; i < kMaxMultiProjs; ++i) {
    tile_off[i + 1] =
        tile_off[i] + (i < a.num_projs ? ((a.outputs[i] + kTileOut - 1U) / kTileOut) : 0U);
  }
  const std::uint32_t tile_n = blockIdx.x;
  if (tile_n >= tile_off[a.num_projs]) return;
  std::uint32_t proj = 0U;
#pragma unroll
  for (std::uint32_t i = 1U; i < kMaxMultiProjs; ++i) {
    if (i < a.num_projs && tile_n >= tile_off[i]) proj = i;
  }
  const Operand p = a.w[proj];
  const std::uint32_t first = a.first[proj];
  const std::uint32_t outputs = a.outputs[proj];
  float* const y_base = a.y[proj];
  const std::uint32_t sub_warp = threadIdx.x / kLanesPerRow;
  const std::uint32_t sub_lane = threadIdx.x & (kLanesPerRow - 1U);
  const std::uint32_t n0 = ((tile_n - tile_off[proj]) * kTileOut) + (sub_warp * kOuts);
  const bool active = (n0 < outputs);
  const std::uint32_t max_o = active ? (outputs - 1U - n0) : 0U;

  const std::uint32_t base_r = active ? (first + n0) : 0U;
  const std::uint8_t* const w_base = p.data + (static_cast<std::uint64_t>(base_r) * p.row_bytes);
  const std::uint8_t* const s_base =
      p.scales + (static_cast<std::uint64_t>(base_r) * p.scale_row_bytes);
  const std::uint8_t* const b_base =
      p.biases + (static_cast<std::uint64_t>(base_r) * p.scale_row_bytes);

  const std::uint32_t chunks = p.k >> 4U;
  const std::uint32_t full_iters = chunks / kLanesPerRow;
  const std::uint32_t tail = chunks & (kLanesPerRow - 1U);

  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kOuts], std::uint32_t (&sb)[kOuts]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t g = c >> kGrpChunkShift;
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t ro = min(r, max_o);
      const std::uint64_t woff = (static_cast<std::uint64_t>(ro) * p.row_bytes) + w_coff;
      const std::uint64_t soff = static_cast<std::uint64_t>(ro) * p.scale_row_bytes;
      wc[r] = LoadAffine128NoAlloc(w_base + woff);
      const std::uint32_t sv = reinterpret_cast<const std::uint16_t*>(s_base + soff)[g];
      const std::uint32_t bv = reinterpret_cast<const std::uint16_t*>(b_base + soff)[g];
      sb[r] = sv | (bv << 16U);
    }
  };

  const auto compute_step = [&](std::uint32_t c, const uint4(&wc)[kOuts],
                                const std::uint32_t (&sb)[kOuts], float (&acc)[kOuts]) {
    const auto* const x4 =
        reinterpret_cast<const float4*>(a.x + (static_cast<std::uint64_t>(c) << 4U));
    float sx = 0.0f;
    float qd[kOuts];
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) qd[r] = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 xv = x4[q];
      sx += (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
        const std::uint32_t word = (q == 0)   ? wc[r].x
                                   : (q == 1) ? wc[r].y
                                   : (q == 2) ? wc[r].z
                                              : wc[r].w;
        qd[r] += AffineM1Dot4U8(word, xv);
      }
    }
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const float sv = __uint_as_float(sb[r] << 16U);
      const float bv = __uint_as_float(sb[r] & ~0xFFFFU);
      acc[r] = fmaf(sv, qd[r], fmaf(bv, sx, acc[r]));
    }
  };

  if (active && (full_iters > 0U || sub_lane < tail) && (sub_lane & 7U) == 0U) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(sub_lane) << 4U;
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t ro = min(r, max_o);
      asm volatile("prefetch.global.L2 [%0];" ::"l"(
          w_base + (static_cast<std::uint64_t>(ro) * p.row_bytes) + w_coff));
    }
  }
  DecodePdlSync();

  float acc[kOuts];
#pragma unroll
  for (std::uint32_t r = 0U; r < kOuts; ++r) acc[r] = 0.0f;

  if (active) {
    if constexpr (kOuts >= 4U) {
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const std::uint32_t cur_c = (iter * kLanesPerRow) + sub_lane;
        uint4 wc[kOuts];
        std::uint32_t sb[kOuts];
        load_w(cur_c, wc, sb);
        compute_step(cur_c, wc, sb, acc);
      }
      if (tail != 0U && sub_lane < tail) {
        const std::uint32_t cur_c = (full_iters * kLanesPerRow) + sub_lane;
        uint4 wc[kOuts];
        std::uint32_t sb[kOuts];
        load_w(cur_c, wc, sb);
        compute_step(cur_c, wc, sb, acc);
      }
    } else if (full_iters == 0U) {
      if (sub_lane < tail) {
        uint4 wc[kOuts];
        std::uint32_t sb[kOuts];
        load_w(sub_lane, wc, sb);
        compute_step(sub_lane, wc, sb, acc);
      }
    } else {
      uint4 wc_cur[kOuts];
      std::uint32_t sb_cur[kOuts];
      load_w(sub_lane, wc_cur, sb_cur);
      for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
        const std::uint32_t cur_c = (iter * kLanesPerRow) + sub_lane;
        uint4 wc_nxt[kOuts];
        std::uint32_t sb_nxt[kOuts];
        if (iter + 1U < full_iters) {
          load_w(((iter + 1U) * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt);
        } else if (tail != 0U && sub_lane < tail) {
          load_w((full_iters * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt);
        }
        compute_step(cur_c, wc_cur, sb_cur, acc);
        if (iter + 1U < full_iters) {
#pragma unroll
          for (std::uint32_t r = 0U; r < kOuts; ++r) {
            wc_cur[r] = wc_nxt[r];
            sb_cur[r] = sb_nxt[r];
          }
        } else if (tail != 0U && sub_lane < tail) {
          compute_step((full_iters * kLanesPerRow) + sub_lane, wc_nxt, sb_nxt, acc);
        }
      }
    }
  }
  DecodePdlLc();

#pragma unroll
  for (int offset = static_cast<int>(kLanesPerRow / 2U); offset > 0; offset >>= 1) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], offset, static_cast<int>(kLanesPerRow));
    }
  }
  if (active && sub_lane == 0U) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t n = n0 + r;
      if (n < outputs) {
        y_base[n] = acc[r] * RowScale(p, first + n);
      }
    }
  }
}

bool TryLaunchAffineBf16OffsetM1Multi(const MultiArgs& a, cudaStream_t s) {
  if (a.rows != 1U || a.permuted || a.x == nullptr ||
      (reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U) {
    return false;
  }
  std::uint32_t total_outputs = 0U;
  bool all_g64 = true;
  bool all_g32 = true;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    if (!AffineBf16OffsetM1WeightFits(a.w[i]) || a.w[i].bits != a.w[0].bits ||
        a.w[i].k != a.w[0].k || a.outputs[i] == 0U) {
      return false;
    }
    if (!AffineBf16OffsetM1G64Aligned(a.w[i])) all_g64 = false;
    if (!AffineBf16OffsetM1G32Aligned(a.w[i])) all_g32 = false;
    total_outputs += a.outputs[i];
  }
  if (total_outputs == 0U) return false;
  if (a.w[0].bits == 8U) {
    if (!all_g64 && !all_g32) return false;
    const AffineDevice device = AffineDeviceOf();
    const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
    const auto launch_stream_multi = [&]<std::uint32_t kOuts, std::uint32_t kLanes>() -> bool {
      constexpr std::uint32_t kSubWarps = (kAffineM1Warps * 32U) / kLanes;
      constexpr std::uint32_t kTileOut = kSubWarps * kOuts;
      std::uint32_t total_tiles = 0U;
      for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
        total_tiles += (a.outputs[i] + kTileOut - 1U) / kTileOut;
      }
      if (all_g64) {
        return AffineLaunch<kAffineM1Warps * 32U>(
            AffineBf16OffsetM1Bit8StreamMultiKernel<false, kOuts, kLanes>, dim3(total_tiles), 0U, s,
            1U, a);
      }
      return AffineLaunch<kAffineM1Warps * 32U>(
          AffineBf16OffsetM1Bit8StreamMultiKernel<true, kOuts, kLanes>, dim3(total_tiles), 0U, s,
          1U, a);
    };
    if (a.w[0].k < 512U) {
      constexpr std::uint32_t kSubWarps16 = (kAffineM1Warps * 32U) / 16U;
      if (total_outputs >= 4U * sms * kSubWarps16 * 4U) {
        return launch_stream_multi.template operator()<4U, 16U>();
      }
      if (total_outputs >= 2U * sms * kSubWarps16 * 2U) {
        return launch_stream_multi.template operator()<2U, 16U>();
      }
      return launch_stream_multi.template operator()<1U, 16U>();
    }
    if (total_outputs >= 4U * sms * kAffineM1Warps * 4U) {
      return launch_stream_multi.template operator()<4U, 32U>();
    }
    if (total_outputs >= 2U * sms * kAffineM1Warps * 2U) {
      return launch_stream_multi.template operator()<2U, 32U>();
    }
    return launch_stream_multi.template operator()<1U, 32U>();
  }
  if (a.w[0].bits != 4U) {
    if (!all_g64 && !all_g32) return false;
    constexpr std::uint32_t kTileOut = kAffineM1Warps * 2U;
    std::uint32_t total_tiles = 0U;
    for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
      total_tiles += (a.outputs[i] + kTileOut - 1U) / kTileOut;
    }
    const auto launch_hi = [&]<int kBits>() -> bool {
      if (all_g64) {
        return AffineLaunch<kAffineM1Warps * 32U>(
            AffineBf16OffsetM1Vec256MultiKernel<false, 2U, kBits>, dim3(total_tiles), 0U, s, 1U, a);
      }
      return AffineLaunch<kAffineM1Warps * 32U>(
          AffineBf16OffsetM1Vec256MultiKernel<true, 2U, kBits>, dim3(total_tiles), 0U, s, 1U, a);
    };
    if (a.w[0].bits == 5U) return launch_hi.template operator()<5>();
    if (a.w[0].bits == 6U) return launch_hi.template operator()<6>();
    return false;
  }
  const AffineDevice device = AffineDeviceOf();
  const bool sm8x = (device.arch >= 80 && device.arch < 90);
  if (sm8x) {
    const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
    const auto launch_sm86 = [&]<std::uint32_t kOuts>() -> bool {
      constexpr std::uint32_t kTileOut = kAffineM1Warps * kOuts;
      std::uint32_t total_tiles = 0U;
      for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
        total_tiles += (a.outputs[i] + kTileOut - 1U) / kTileOut;
      }
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetSm86Vec128MultiKernel<1U, kOuts>,
                                                dim3(total_tiles), 0U, s, 1U, a);
    };
    if (total_outputs >= 4U * sms * kAffineM1Warps * 2U) {
      return launch_sm86.template operator()<2U>();
    }
    return launch_sm86.template operator()<1U>();
  }
  if (all_g64 || all_g32) {
    constexpr std::uint32_t kTileOut = kAffineM1Warps * 4U;
    std::uint32_t total_tiles = 0U;
    for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
      total_tiles += (a.outputs[i] + kTileOut - 1U) / kTileOut;
    }
    if (all_g64) {
      return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Vec256MultiKernel<false, 4U>,
                                                dim3(total_tiles), 0U, s, 1U, a);
    }
    return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1Vec256MultiKernel<true, 4U>,
                                              dim3(total_tiles), 0U, s, 1U, a);
  }
  const auto launch = [&]<std::uint32_t kOuts>() -> bool {
    constexpr std::uint32_t kTileOut = kAffineM1Warps * kOuts;
    std::uint32_t total_tiles = 0U;
    for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
      total_tiles += (a.outputs[i] + kTileOut - 1U) / kTileOut;
    }
    return AffineLaunch<kAffineM1Warps * 32U>(AffineBf16OffsetM1MultiKernel<kOuts>,
                                              dim3(total_tiles), 0U, s, 1U, a);
  };
  if (total_outputs >= 4096U) return launch.template operator()<8U>();
  return launch.template operator()<4U>();
}


}  // namespace

namespace affine_dispatch {

bool TryLaunchAffineBf16OffsetM1(const Args& a, bool glu, Stream stream) {
  return glu ? llmp::kernels::decode::TryLaunchAffineBf16OffsetM1<true>(a, stream)
             : llmp::kernels::decode::TryLaunchAffineBf16OffsetM1<false>(a, stream);
}
bool TryLaunchAffineBf16OffsetM1Multi(const MultiArgs& a, cudaStream_t s) {
  return llmp::kernels::decode::TryLaunchAffineBf16OffsetM1Multi(a, s);
}
bool TryLaunchAffineBf16OffsetMn(const Args& a, bool glu, Stream stream) {
  return glu ? llmp::kernels::decode::TryLaunchAffineBf16OffsetMn<true>(a, stream)
             : llmp::kernels::decode::TryLaunchAffineBf16OffsetMn<false>(a, stream);
}
bool TryLaunchAffineBf16OffsetMnMulti(const MultiArgs& a, cudaStream_t s) {
  return llmp::kernels::decode::TryLaunchAffineBf16OffsetMnMulti(a, s);
}

}  // namespace affine_dispatch
}  // namespace llmp::kernels::decode
