// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Zero-point affine small-M/MMA kernels, fractional Q4 W4A8/W4A16 kernels, and row gather/dequant/convert kernels.

#include "kernels/decode/decode_affine_common.cuh"

namespace llmp::kernels::decode {

namespace {
using namespace affine_common;

// W19A: Direct-register, SMEM-staged exact-F32, 100%-coalesced uint4 (16B/lane =
// 32 weights/lane, 1024 weights/iter) zero-prepare GEMV/small-M (M=1..4) for 4-bit
// zero-point & symmetric affine weights (AWQ g128 F16-scale, GPTQ/CT g128 BF16-scale,
// CT32 symmetric BF16-scale, g64 zp/sym) on Ampere (sm_80..sm_89).
__device__ __forceinline__ float2 AffineUnpack2F16Sub(std::uint32_t v, std::uint32_t centre) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr std::uint32_t kMagic = Element2<__half>::kMagic;
  const std::uint32_t bits = (v & 0x000F000FU) | kMagic;
  __half2 h;
  __half2 c;
  std::memcpy(&h, &bits, 4);
  std::memcpy(&c, &centre, 4);
  return __half22float2(__hsub2(h, c));
#else
  const float zp = static_cast<float>(centre & 15U);
  return make_float2(static_cast<float>(v & 15U) - zp, static_cast<float>((v >> 16U) & 15U) - zp);
#endif
}

__device__ __forceinline__ float AffineM1Dot8Sub(std::uint32_t word, std::uint32_t centre,
                                                 float4 xa, float4 xb) {
  const float2 p0 = AffineUnpack2F16Sub(word, centre);
  const float2 p1 = AffineUnpack2F16Sub(word >> 4U, centre);
  const float2 p2 = AffineUnpack2F16Sub(word >> 8U, centre);
  const float2 p3 = AffineUnpack2F16Sub(word >> 12U, centre);
  float s0 = fmaf(p0.x, xa.x, 0.0f);
  float s1 = fmaf(p0.y, xb.x, 0.0f);
  s0 = fmaf(p1.x, xa.y, s0);
  s1 = fmaf(p1.y, xb.y, s1);
  s0 = fmaf(p2.x, xa.z, s0);
  s1 = fmaf(p2.y, xb.z, s1);
  s0 = fmaf(p3.x, xa.w, s0);
  s1 = fmaf(p3.y, xb.w, s1);
  return s0 + s1;
}

template <std::uint32_t kM, bool kGlu, std::uint32_t kOuts, bool kDistinctX>
__global__ void __launch_bounds__(kAffineM1Warps * 32U,
                                  (kM <= 2U && !(kDistinctX && kM == 2U)) ? 4 : 2)
    AffineZpVec128Kernel(const Args a) {
  static_assert(!kDistinctX || kGlu, "distinct gate/up input is only for GLU");
  constexpr std::uint32_t kRows = kGlu ? (kOuts * 2U) : kOuts;
  constexpr std::uint32_t kXInputs = kDistinctX ? 2U : 1U;
  constexpr std::uint32_t kStages = (kM * kXInputs <= 4U) ? 2U : 1U;
  __shared__ float4 x_smem[kStages][kXInputs][kM][32 * 9];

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
  const bool has_zp_buf = (a.w.biases != nullptr);
  const std::uint64_t zero_row =
      has_zp_buf ? ((((static_cast<std::uint64_t>(a.w.k / a.w.group) * 4U) + 7U) / 8U)) : 0U;
  const std::uint8_t* const z0_base =
      has_zp_buf ? (a.w.biases + (static_cast<std::uint64_t>(base_r0) * zero_row)) : nullptr;

  const std::uint32_t base_r1 = (kGlu && active) ? (a.first2 + n0) : 0U;
  const std::uint8_t* const w1_base =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(base_r1) * a.w2.row_bytes)) : nullptr;
  const std::uint8_t* const s1_base =
      kGlu ? (a.w2.scales + (static_cast<std::uint64_t>(base_r1) * a.w2.scale_row_bytes)) : nullptr;
  const std::uint8_t* const z1_base =
      (kGlu && has_zp_buf) ? (a.w2.biases + (static_cast<std::uint64_t>(base_r1) * zero_row))
                           : nullptr;

  const bool f16_scale = (a.w.scale_type & kAffineScaleElement) == 1U;
  const std::uint32_t grp_shift = (a.w.group == 32U) ? 0U : (a.w.group == 64U ? 1U : 2U);
  const std::uint32_t chunks = a.w.k >> 5U;
  const std::uint32_t full_iters = chunks >> 5U;
  const std::uint32_t tail = chunks & 31U;

  const auto decode_scale = [&](std::uint32_t sb) -> float {
    return f16_scale ? __half2float(__ushort_as_half(static_cast<unsigned short>(sb)))
                     : __uint_as_float(sb << 16U);
  };
  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kRows], float (&sv)[kRows],
                          std::uint32_t (&ctr)[kRows]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t grp = c >> grp_shift;
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t ro = min(o, max_o);
        wc[o * 2U] = __ldg(reinterpret_cast<const uint4*>(
            w0_base + (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff));
        wc[(o * 2U) + 1U] = __ldg(reinterpret_cast<const uint4*>(
            w1_base + (static_cast<std::uint64_t>(ro) * a.w2.row_bytes) + w_coff));
        const std::uint32_t sb0 =
            __ldg(reinterpret_cast<const std::uint16_t*>(
                      s0_base + (static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes)) +
                  grp);
        const std::uint32_t sb1 =
            __ldg(reinterpret_cast<const std::uint16_t*>(
                      s1_base + (static_cast<std::uint64_t>(ro) * a.w2.scale_row_bytes)) +
                  grp);
        sv[o * 2U] = decode_scale(sb0);
        sv[(o * 2U) + 1U] = decode_scale(sb1);
        if (has_zp_buf) {
          const std::uint32_t zb0 =
              __ldg(z0_base + (static_cast<std::uint64_t>(ro) * zero_row) + (grp >> 1U));
          const std::uint32_t zb1 =
              __ldg(z1_base + (static_cast<std::uint64_t>(ro) * zero_row) + (grp >> 1U));
          const std::uint32_t zp0 = (grp & 1U) != 0U ? ((zb0 >> 4U) & 15U) : (zb0 & 15U);
          const std::uint32_t zp1 = (grp & 1U) != 0U ? ((zb1 >> 4U) & 15U) : (zb1 & 15U);
          ctr[o * 2U] = Element2<__half>::kMagic | zp0 | (zp0 << 16U);
          ctr[(o * 2U) + 1U] = Element2<__half>::kMagic | zp1 | (zp1 << 16U);
        } else {
          constexpr std::uint32_t kSymCentre = Element2<__half>::kMagic | 8U | (8U << 16U);
          ctr[o * 2U] = kSymCentre;
          ctr[(o * 2U) + 1U] = kSymCentre;
        }
      }
    } else {
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        const std::uint32_t ro = min(r, max_o);
        wc[r] = __ldg(reinterpret_cast<const uint4*>(
            w0_base + (static_cast<std::uint64_t>(ro) * a.w.row_bytes) + w_coff));
        const std::uint32_t sb =
            __ldg(reinterpret_cast<const std::uint16_t*>(
                      s0_base + (static_cast<std::uint64_t>(ro) * a.w.scale_row_bytes)) +
                  grp);
        sv[r] = decode_scale(sb);
        if (has_zp_buf) {
          const std::uint32_t zb =
              __ldg(z0_base + (static_cast<std::uint64_t>(ro) * zero_row) + (grp >> 1U));
          const std::uint32_t zp = (grp & 1U) != 0U ? ((zb >> 4U) & 15U) : (zb & 15U);
          ctr[r] = Element2<__half>::kMagic | zp | (zp << 16U);
        } else {
          ctr[r] = Element2<__half>::kMagic | 8U | (8U << 16U);
        }
      }
    }
  };

  DecodePdlSync();
  uint4 wc_cur[kRows];
  float sv_cur[kRows];
  std::uint32_t ctr_cur[kRows];
  if (full_iters > 0U) {
    if (active) load_w(lane, wc_cur, sv_cur, ctr_cur);
  } else if (active && lane < tail) {
    load_w(lane, wc_cur, sv_cur, ctr_cur);
  }

  const auto load_x_stage = [&](int stage, std::uint32_t base_chunk, std::uint32_t valid_chunks) {
    const auto load_one = [&](std::uint32_t xin, const float* x_ptr) {
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        const auto* const x_base =
            reinterpret_cast<const float4*>(x_ptr + (static_cast<std::uint64_t>(m) * a.x_stride) +
                                            (static_cast<std::uint64_t>(base_chunk) << 5U));
#pragma unroll
        for (std::uint32_t i = 0U; i < 2U; ++i) {
          const std::uint32_t idx = threadIdx.x + (i * (kAffineM1Warps * 32U));
          const std::uint32_t ch = idx >> 3U;
          const std::uint32_t vec = idx & 7U;
          if (ch < valid_chunks) {
            x_smem[stage][xin][m][(ch * 9U) + vec] = x_base[idx];
          }
        }
      }
    };
    load_one(0U, a.x);
    if constexpr (kDistinctX) {
      load_one(1U, a.x2);
    }
  };

  const auto compute_chunk = [&](int stage, const uint4(&wc)[kRows], const float (&sv)[kRows],
                                 const std::uint32_t (&ctr)[kRows], float (&acc)[kRows][kM]) {
    if constexpr (kM == 1U) {
      const float4* const x4_0 = &x_smem[stage][0][0][lane * 9U];
      const float4* const x4_1 = kDistinctX ? &x_smem[stage][1][0][lane * 9U] : x4_0;
      float qd[kRows];
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) qd[r] = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa0 = x4_0[2 * q];
        const float4 xb0 = x4_0[(2 * q) + 1];
        float4 xa1 = xa0;
        float4 xb1 = xb0;
        if constexpr (kDistinctX) {
          xa1 = x4_1[2 * q];
          xb1 = x4_1[(2 * q) + 1];
        }
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].x
                                     : (q == 1) ? wc[r].y
                                     : (q == 2) ? wc[r].z
                                                : wc[r].w;
          const bool use1 = kDistinctX && ((r & 1U) != 0U);
          qd[r] += AffineM1Dot8Sub(word, ctr[r], use1 ? xa1 : xa0, use1 ? xb1 : xb0);
        }
      }
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
        acc[r][0] = fmaf(sv[r], qd[r], acc[r][0]);
      }
    } else {
      float qd[kRows][kM];
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
#pragma unroll
        for (std::uint32_t m = 0U; m < kM; ++m) qd[r][m] = 0.0f;
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kRows; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].x
                                     : (q == 1) ? wc[r].y
                                     : (q == 2) ? wc[r].z
                                                : wc[r].w;
          const float2 p0 = AffineUnpack2F16Sub(word, ctr[r]);
          const float2 p1 = AffineUnpack2F16Sub(word >> 4U, ctr[r]);
          const float2 p2 = AffineUnpack2F16Sub(word >> 8U, ctr[r]);
          const float2 p3 = AffineUnpack2F16Sub(word >> 12U, ctr[r]);
          const std::uint32_t xin = kDistinctX ? (r & 1U) : 0U;
#pragma unroll
          for (std::uint32_t m = 0U; m < kM; ++m) {
            const float4 xa =
                x_smem[stage][xin][m][(lane * 9U) + static_cast<std::uint32_t>(2 * q)];
            const float4 xb =
                x_smem[stage][xin][m][(lane * 9U) + static_cast<std::uint32_t>((2 * q) + 1)];
            float s0 = fmaf(p0.x, xa.x, 0.0f);
            float s1 = fmaf(p0.y, xb.x, 0.0f);
            s0 = fmaf(p1.x, xa.y, s0);
            s1 = fmaf(p1.y, xb.y, s1);
            s0 = fmaf(p2.x, xa.z, s0);
            s1 = fmaf(p2.y, xb.z, s1);
            s0 = fmaf(p3.x, xa.w, s0);
            s1 = fmaf(p3.y, xb.w, s1);
            qd[r][m] += (s0 + s1);
          }
        }
      }
#pragma unroll
      for (std::uint32_t r = 0U; r < kRows; ++r) {
#pragma unroll
        for (std::uint32_t m = 0U; m < kM; ++m) {
          acc[r][m] = fmaf(sv[r], qd[r][m], acc[r][m]);
        }
      }
    }
  };

  float acc[kRows][kM];
#pragma unroll
  for (std::uint32_t r = 0U; r < kRows; ++r) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) acc[r][m] = 0.0f;
  }

  if (full_iters == 0U) {
    load_x_stage(0, 0U, tail);
    __syncthreads();
    if (active && lane < tail) {
      compute_chunk(0, wc_cur, sv_cur, ctr_cur, acc);
    }
  } else {
    load_x_stage(0, 0U, 32U);
    __syncthreads();
    for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
      const int cur_stage = (kStages == 2U) ? static_cast<int>(iter & 1U) : 0;
      const int nxt_stage = (kStages == 2U) ? (cur_stage ^ 1) : 0;
      uint4 wc_nxt[kRows];
      float sv_nxt[kRows];
      std::uint32_t ctr_nxt[kRows];
      if (iter + 1U < full_iters) {
        if (active) load_w(((iter + 1U) << 5U) + lane, wc_nxt, sv_nxt, ctr_nxt);
        if constexpr (kStages == 2U) {
          load_x_stage(nxt_stage, (iter + 1U) << 5U, 32U);
        }
      } else if (tail != 0U) {
        if (active && lane < tail) load_w((full_iters << 5U) + lane, wc_nxt, sv_nxt, ctr_nxt);
        if constexpr (kStages == 2U) {
          load_x_stage(nxt_stage, full_iters << 5U, tail);
        }
      }
      if (active) {
        compute_chunk(cur_stage, wc_cur, sv_cur, ctr_cur, acc);
      }
      if (iter + 1U < full_iters) {
        if constexpr (kStages == 1U) {
          __syncthreads();
          load_x_stage(0, (iter + 1U) << 5U, 32U);
        }
        __syncthreads();
        if (active) {
#pragma unroll
          for (std::uint32_t r = 0U; r < kRows; ++r) {
            wc_cur[r] = wc_nxt[r];
            sv_cur[r] = sv_nxt[r];
            ctr_cur[r] = ctr_nxt[r];
          }
        }
      } else if (tail != 0U) {
        if constexpr (kStages == 1U) {
          __syncthreads();
          load_x_stage(0, full_iters << 5U, tail);
        }
        __syncthreads();
        if (active && lane < tail) {
          compute_chunk(nxt_stage, wc_nxt, sv_nxt, ctr_nxt, acc);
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
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        acc[r][m] += __shfl_down_sync(0xFFFFFFFFU, acc[r][m], offset);
      }
    }
  }
  if (lane == 0U) {
    if constexpr (kGlu) {
#pragma unroll
      for (std::uint32_t o = 0U; o < kOuts; ++o) {
        const std::uint32_t n = n0 + o;
        if (n < a.outputs) {
          const float rsg = RowScale(a.w, a.first + n);
          const float rsu = RowScale(a.w2, a.first2 + n);
#pragma unroll
          for (std::uint32_t m = 0U; m < kM; ++m) {
            const float g = acc[o * 2U][m] * rsg;
            const float u = acc[(o * 2U) + 1U][m] * rsu;
            a.y[(static_cast<std::uint64_t>(m) * a.y_stride) + n] =
                Glu(a.glu, g, u, a.limit, a.up_limit);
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
            float v = acc[r][m] * rs;
            if (a.c != nullptr) v += a.c[(static_cast<std::uint64_t>(m) * a.c_stride) + n];
            if (a.relu2) v = v > 0.0f ? v * v : 0.0f;
            a.y[(static_cast<std::uint64_t>(m) * a.y_stride) + n] = v;
          }
        }
      }
    }
  }
}

template <std::uint32_t kM, std::uint32_t kOuts, bool kMultiX>
__global__ void __launch_bounds__(kAffineM1Warps * 32U, kM <= 2U ? 4 : 2)
    AffineZpVec128MultiKernel(const MultiArgs a) {
  constexpr std::uint32_t kTileOut = kAffineM1Warps * kOuts;
  __shared__ float4 x_smem[2][kM][32 * 9];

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

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n0 = ((tile_n - tile_off[proj]) * kTileOut) + (warp * kOuts);
  const bool active = (n0 < outputs);
  const std::uint32_t max_o = active ? (outputs - 1U - n0) : 0U;

  const std::uint32_t base_r = active ? (first + n0) : 0U;
  const std::uint8_t* const w_base = p.data + (static_cast<std::uint64_t>(base_r) * p.row_bytes);
  const std::uint8_t* const s_base =
      p.scales + (static_cast<std::uint64_t>(base_r) * p.scale_row_bytes);
  const bool has_zp_buf = (p.biases != nullptr);
  const std::uint64_t zero_row =
      has_zp_buf ? ((((static_cast<std::uint64_t>(p.k / p.group) * 4U) + 7U) / 8U)) : 0U;
  const std::uint8_t* const z_base =
      has_zp_buf ? (p.biases + (static_cast<std::uint64_t>(base_r) * zero_row)) : nullptr;

  const bool f16_scale = (p.scale_type & kAffineScaleElement) == 1U;
  const std::uint32_t grp_shift = (p.group == 32U) ? 0U : (p.group == 64U ? 1U : 2U);
  const std::uint32_t chunks = p.k >> 5U;
  const std::uint32_t full_iters = chunks >> 5U;
  const std::uint32_t tail = chunks & 31U;

  const auto load_w = [&](std::uint32_t c, uint4(&wc)[kOuts], float (&sv)[kOuts],
                          std::uint32_t (&ctr)[kOuts]) {
    const std::uint64_t w_coff = static_cast<std::uint64_t>(c) << 4U;
    const std::uint32_t grp = c >> grp_shift;
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t ro = min(r, max_o);
      wc[r] = __ldg(reinterpret_cast<const uint4*>(
          w_base + (static_cast<std::uint64_t>(ro) * p.row_bytes) + w_coff));
      const std::uint32_t sb =
          __ldg(reinterpret_cast<const std::uint16_t*>(
                    s_base + (static_cast<std::uint64_t>(ro) * p.scale_row_bytes)) +
                grp);
      sv[r] = f16_scale ? __half2float(__ushort_as_half(static_cast<unsigned short>(sb)))
                        : __uint_as_float(sb << 16U);
      if (has_zp_buf) {
        const std::uint32_t zb =
            __ldg(z_base + (static_cast<std::uint64_t>(ro) * zero_row) + (grp >> 1U));
        const std::uint32_t zp = (grp & 1U) != 0U ? ((zb >> 4U) & 15U) : (zb & 15U);
        ctr[r] = Element2<__half>::kMagic | zp | (zp << 16U);
      } else {
        ctr[r] = Element2<__half>::kMagic | 8U | (8U << 16U);
      }
    }
  };

  DecodePdlSync();
  uint4 wc_cur[kOuts];
  float sv_cur[kOuts];
  std::uint32_t ctr_cur[kOuts];
  if (full_iters > 0U) {
    if (active) load_w(lane, wc_cur, sv_cur, ctr_cur);
  } else if (active && lane < tail) {
    load_w(lane, wc_cur, sv_cur, ctr_cur);
  }

  const float* const x_proj =
      kMultiX ? (a.x + (static_cast<std::uint64_t>(a.order_idx[proj]) * a.rows * p.k)) : a.x;
  const auto load_x_stage = [&](int stage, std::uint32_t base_chunk, std::uint32_t valid_chunks) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) {
      const auto* const x_base =
          reinterpret_cast<const float4*>(x_proj + (static_cast<std::uint64_t>(m) * a.x_stride) +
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

  const auto compute_chunk = [&](int stage, const uint4(&wc)[kOuts], const float (&sv)[kOuts],
                                 const std::uint32_t (&ctr)[kOuts], float (&acc)[kOuts][kM]) {
    if constexpr (kM == 1U) {
      const float4* const x4 = &x_smem[stage][0][lane * 9U];
      float qd[kOuts];
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) qd[r] = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa = x4[2 * q];
        const float4 xb = x4[(2 * q) + 1];
#pragma unroll
        for (std::uint32_t r = 0U; r < kOuts; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].x
                                     : (q == 1) ? wc[r].y
                                     : (q == 2) ? wc[r].z
                                                : wc[r].w;
          qd[r] += AffineM1Dot8Sub(word, ctr[r], xa, xb);
        }
      }
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
        acc[r][0] = fmaf(sv[r], qd[r], acc[r][0]);
      }
    } else {
      float qd[kOuts][kM];
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
#pragma unroll
        for (std::uint32_t m = 0U; m < kM; ++m) qd[r][m] = 0.0f;
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
#pragma unroll
        for (std::uint32_t r = 0U; r < kOuts; ++r) {
          const std::uint32_t word = (q == 0)   ? wc[r].x
                                     : (q == 1) ? wc[r].y
                                     : (q == 2) ? wc[r].z
                                                : wc[r].w;
          const float2 p0 = AffineUnpack2F16Sub(word, ctr[r]);
          const float2 p1 = AffineUnpack2F16Sub(word >> 4U, ctr[r]);
          const float2 p2 = AffineUnpack2F16Sub(word >> 8U, ctr[r]);
          const float2 p3 = AffineUnpack2F16Sub(word >> 12U, ctr[r]);
#pragma unroll
          for (std::uint32_t m = 0U; m < kM; ++m) {
            const float4 xa = x_smem[stage][m][(lane * 9U) + static_cast<std::uint32_t>(2 * q)];
            const float4 xb =
                x_smem[stage][m][(lane * 9U) + static_cast<std::uint32_t>((2 * q) + 1)];
            float s0 = fmaf(p0.x, xa.x, 0.0f);
            float s1 = fmaf(p0.y, xb.x, 0.0f);
            s0 = fmaf(p1.x, xa.y, s0);
            s1 = fmaf(p1.y, xb.y, s1);
            s0 = fmaf(p2.x, xa.z, s0);
            s1 = fmaf(p2.y, xb.z, s1);
            s0 = fmaf(p3.x, xa.w, s0);
            s1 = fmaf(p3.y, xb.w, s1);
            qd[r][m] += (s0 + s1);
          }
        }
      }
#pragma unroll
      for (std::uint32_t r = 0U; r < kOuts; ++r) {
#pragma unroll
        for (std::uint32_t m = 0U; m < kM; ++m) {
          acc[r][m] = fmaf(sv[r], qd[r][m], acc[r][m]);
        }
      }
    }
  };

  float acc[kOuts][kM];
#pragma unroll
  for (std::uint32_t r = 0U; r < kOuts; ++r) {
#pragma unroll
    for (std::uint32_t m = 0U; m < kM; ++m) acc[r][m] = 0.0f;
  }

  if (full_iters == 0U) {
    load_x_stage(0, 0U, tail);
    __syncthreads();
    if (active && lane < tail) {
      compute_chunk(0, wc_cur, sv_cur, ctr_cur, acc);
    }
  } else {
    load_x_stage(0, 0U, 32U);
    __syncthreads();
    for (std::uint32_t iter = 0U; iter < full_iters; ++iter) {
      const int cur_stage = static_cast<int>(iter & 1U);
      const int nxt_stage = cur_stage ^ 1;
      uint4 wc_nxt[kOuts];
      float sv_nxt[kOuts];
      std::uint32_t ctr_nxt[kOuts];
      if (iter + 1U < full_iters) {
        if (active) load_w(((iter + 1U) << 5U) + lane, wc_nxt, sv_nxt, ctr_nxt);
        load_x_stage(nxt_stage, (iter + 1U) << 5U, 32U);
      } else if (tail != 0U) {
        if (active && lane < tail) load_w((full_iters << 5U) + lane, wc_nxt, sv_nxt, ctr_nxt);
        load_x_stage(nxt_stage, full_iters << 5U, tail);
      }
      if (active) {
        compute_chunk(cur_stage, wc_cur, sv_cur, ctr_cur, acc);
      }
      if (iter + 1U < full_iters) {
        __syncthreads();
        if (active) {
#pragma unroll
          for (std::uint32_t r = 0U; r < kOuts; ++r) {
            wc_cur[r] = wc_nxt[r];
            sv_cur[r] = sv_nxt[r];
            ctr_cur[r] = ctr_nxt[r];
          }
        }
      } else if (tail != 0U) {
        __syncthreads();
        if (active && lane < tail) {
          compute_chunk(nxt_stage, wc_nxt, sv_nxt, ctr_nxt, acc);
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
#pragma unroll
      for (std::uint32_t m = 0U; m < kM; ++m) {
        acc[r][m] += __shfl_down_sync(0xFFFFFFFFU, acc[r][m], offset);
      }
    }
  }
  if (lane == 0U) {
#pragma unroll
    for (std::uint32_t r = 0U; r < kOuts; ++r) {
      const std::uint32_t n = n0 + r;
      if (n < outputs) {
        const float rs = RowScale(p, first + n);
#pragma unroll
        for (std::uint32_t m = 0U; m < kM; ++m) {
          y_base[(static_cast<std::uint64_t>(m) * y_stride) + n] = acc[r][m] * rs;
        }
      }
    }
  }
}

bool AffineZpVec128WeightFits(const Operand& w) {
  const std::uint8_t elem = w.scale_type & kAffineScaleElement;
  return w.bits == 4U && (w.scale_type & kAffineZeroPoint) != 0U &&
         (w.group == 32U || w.group == 64U || w.group == 128U) && (elem == 1U || elem == 2U) &&
         w.k >= 32U && (w.k % 32U) == 0U &&
         (reinterpret_cast<std::uintptr_t>(w.data) & 15U) == 0U && (w.row_bytes & 15U) == 0U;
}

template <std::uint32_t kM, bool kGlu, bool kDistinctX>
bool LaunchAffineZpVec128For(const Args& a, std::uint32_t sms, cudaStream_t s) {
  if constexpr (kGlu) {
    if constexpr (kM == 1U) {
      if (Blocks(a.outputs, kAffineM1Warps * 2U) >= 2U * sms) {
        return AffineLaunch<kAffineM1Warps * 32U>(AffineZpVec128Kernel<kM, true, 2U, kDistinctX>,
                                                  dim3(Blocks(a.outputs, kAffineM1Warps * 2U)), 0U,
                                                  s, 1U, a);
      }
    }
    return AffineLaunch<kAffineM1Warps * 32U>(AffineZpVec128Kernel<kM, true, 1U, kDistinctX>,
                                              dim3(Blocks(a.outputs, kAffineM1Warps * 1U)), 0U, s,
                                              1U, a);
  } else {
    if constexpr (kM == 1U) {
      if (Blocks(a.outputs, kAffineM1Warps * 4U) >= 6U * sms) {
        return AffineLaunch<kAffineM1Warps * 32U>(AffineZpVec128Kernel<kM, false, 4U, kDistinctX>,
                                                  dim3(Blocks(a.outputs, kAffineM1Warps * 4U)), 0U,
                                                  s, 1U, a);
      }
    }
    if (Blocks(a.outputs, kAffineM1Warps * 2U) >= 2U * sms) {
      return AffineLaunch<kAffineM1Warps * 32U>(AffineZpVec128Kernel<kM, false, 2U, kDistinctX>,
                                                dim3(Blocks(a.outputs, kAffineM1Warps * 2U)), 0U, s,
                                                1U, a);
    }
    return AffineLaunch<kAffineM1Warps * 32U>(AffineZpVec128Kernel<kM, false, 1U, kDistinctX>,
                                              dim3(Blocks(a.outputs, kAffineM1Warps * 1U)), 0U, s,
                                              1U, a);
  }
}

template <bool kGlu>
bool TryLaunchAffineZpVec128(const Args& a, Stream stream) {
  const AffineDevice device = AffineDeviceOf();
  const bool permuted = (a.order != nullptr);
  if (device.arch < 80 || device.arch >= 90 || a.rows < 1U || a.rows > 4U ||
      a.vector_path != VectorPath::kAutoRows || a.outputs == 0U || a.vector_split != 0U ||
      a.vector_cluster != 0U || a.vector_input != 0U || a.vector_mtile != 0U || a.x == nullptr ||
      !AffineZpVec128WeightFits(a.w)) {
    return false;
  }
  if (permuted) {
    if (a.gather_scratch == nullptr ||
        (reinterpret_cast<std::uintptr_t>(a.gather_scratch) & 15U) != 0U) {
      return false;
    }
  } else {
    if ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U || (a.x_stride & 3U) != 0U) {
      return false;
    }
  }
  bool distinct_x = false;
  if constexpr (kGlu) {
    if (!AffineZpVec128WeightFits(a.w2) || a.w2.k != a.w.k || a.w2.group != a.w.group ||
        a.w2.scale_type != a.w.scale_type || (a.w2.biases != nullptr) != (a.w.biases != nullptr) ||
        (a.x2 != nullptr && a.x2 != a.x)) {
      return false;
    }
    if (!permuted) {
      if (a.order2 != nullptr) return false;
    } else if (a.order2 != nullptr && a.order2 != a.order) {
      distinct_x = true;
    }
  }
  if (a.rows >= 2U && device.l2_bytes > 0U && AffineCodes<kGlu>(a) >= device.l2_bytes) {
    return false;
  }
  Args mat = a;
  if (permuted) {
    if (auto ok = MaterializePermutedInput<kGlu>(mat, stream); !ok) return false;
  }
  const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
  auto* const s = static_cast<cudaStream_t>(stream);
  switch (mat.rows) {
    case 1U:
      if constexpr (kGlu) {
        if (distinct_x) return LaunchAffineZpVec128For<1U, kGlu, true>(mat, sms, s);
      }
      return LaunchAffineZpVec128For<1U, kGlu, false>(mat, sms, s);
    case 2U:
      if constexpr (kGlu) {
        if (distinct_x) return LaunchAffineZpVec128For<2U, kGlu, true>(mat, sms, s);
      }
      return LaunchAffineZpVec128For<2U, kGlu, false>(mat, sms, s);
    case 3U:
      if constexpr (kGlu) {
        if (distinct_x) return LaunchAffineZpVec128For<3U, kGlu, true>(mat, sms, s);
      }
      return LaunchAffineZpVec128For<3U, kGlu, false>(mat, sms, s);
    case 4U:
      if constexpr (kGlu) {
        if (distinct_x) return LaunchAffineZpVec128For<4U, kGlu, true>(mat, sms, s);
      }
      return LaunchAffineZpVec128For<4U, kGlu, false>(mat, sms, s);
    default:
      return false;
  }
}

template <std::uint32_t kM, bool kMultiX>
bool LaunchAffineZpVec128MultiFor(const MultiArgs& a, std::uint32_t sms, cudaStream_t s) {
  auto count_tiles = [&](std::uint32_t outs_per_warp) {
    const std::uint32_t tile_out = kAffineM1Warps * outs_per_warp;
    std::uint32_t total = 0U;
    for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
      total += (a.outputs[i] + tile_out - 1U) / tile_out;
    }
    return total;
  };
  const std::uint32_t t2 = count_tiles(2U);
  if (t2 >= 2U * sms) {
    return AffineLaunch<kAffineM1Warps * 32U>(AffineZpVec128MultiKernel<kM, 2U, kMultiX>, dim3(t2),
                                              0U, s, 1U, a);
  }
  const std::uint32_t t1 = count_tiles(1U);
  return AffineLaunch<kAffineM1Warps * 32U>(AffineZpVec128MultiKernel<kM, 1U, kMultiX>, dim3(t1),
                                            0U, s, 1U, a);
}

bool TryLaunchAffineZpVec128Multi(const MultiArgs& a, const AffineDevice& device, cudaStream_t s) {
  if (device.arch < 80 || device.arch >= 90 || a.rows < 1U || a.rows > 4U || a.x == nullptr) {
    return false;
  }
  if (!a.permuted &&
      ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U || (a.x_stride & 3U) != 0U)) {
    return false;
  }
  std::uint64_t total_codes = 0U;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    if (!AffineZpVec128WeightFits(a.w[i]) || a.w[i].k != a.w[0].k || a.w[i].group != a.w[0].group ||
        a.w[i].scale_type != a.w[0].scale_type ||
        (a.w[i].biases != nullptr) != (a.w[0].biases != nullptr) || a.outputs[i] == 0U) {
      return false;
    }
    if (a.permuted && a.w[i].input_order == nullptr) return false;
    total_codes += (static_cast<std::uint64_t>(a.outputs[i]) * a.w[0].k) / 2U;
  }
  if (a.rows >= 2U && device.l2_bytes > 0U && total_codes >= device.l2_bytes) {
    return false;
  }
  MultiArgs mat = a;
  bool multi_x = false;
  if (a.permuted) {
    if (a.num_orders == 0U || a.num_orders > kMaxMultiProjs) return false;
    for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
      if (a.w[i].input_order == nullptr || a.order_idx[i] >= a.num_orders) return false;
    }
    const std::uint64_t row_elems = static_cast<std::uint64_t>(a.rows) * a.w[0].k;
    if (a.num_orders == 1U) {
      if (a.gather_scratch == nullptr ||
          (reinterpret_cast<std::uintptr_t>(a.gather_scratch) & 15U) != 0U) {
        return false;
      }
      if (auto ok = LaunchGatherColumns({.order = a.w[0].input_order,
                                         .k = a.w[0].k,
                                         .x = a.x,
                                         .rows = a.rows,
                                         .x_stride = a.x_stride,
                                         .out = a.gather_scratch},
                                        s);
          !ok) {
        return false;
      }
      mat.x = a.gather_scratch;
      mat.x_stride = a.w[0].k;
      mat.permuted = false;
    } else {
      const std::uint64_t need_bytes =
          static_cast<std::uint64_t>(a.num_orders) * row_elems * sizeof(float);
      if (a.prepared == nullptr || a.prepared_bytes < need_bytes ||
          (reinterpret_cast<std::uintptr_t>(a.prepared) & 15U) != 0U) {
        return false;
      }
      auto* const dst_base = static_cast<float*>(a.prepared);
      bool done[kMaxMultiProjs] = {};
      for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
        const std::uint32_t u = a.order_idx[i];
        if (done[u]) continue;
        done[u] = true;
        if (auto ok = LaunchGatherColumns({.order = a.w[i].input_order,
                                           .k = a.w[0].k,
                                           .x = a.x,
                                           .rows = a.rows,
                                           .x_stride = a.x_stride,
                                           .out = dst_base + (u * row_elems)},
                                          s);
            !ok) {
          return false;
        }
      }
      mat.x = dst_base;
      mat.x_stride = a.w[0].k;
      mat.permuted = false;
      multi_x = true;
    }
  }
  const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
  switch (mat.rows) {
    case 1U:
      return multi_x ? LaunchAffineZpVec128MultiFor<1U, true>(mat, sms, s)
                     : LaunchAffineZpVec128MultiFor<1U, false>(mat, sms, s);
    case 2U:
      return multi_x ? LaunchAffineZpVec128MultiFor<2U, true>(mat, sms, s)
                     : LaunchAffineZpVec128MultiFor<2U, false>(mat, sms, s);
    case 3U:
      return multi_x ? LaunchAffineZpVec128MultiFor<3U, true>(mat, sms, s)
                     : LaunchAffineZpVec128MultiFor<3U, false>(mat, sms, s);
    case 4U:
      return multi_x ? LaunchAffineZpVec128MultiFor<4U, true>(mat, sms, s)
                     : LaunchAffineZpVec128MultiFor<4U, false>(mat, sms, s);
    default:
      return false;
  }
}

// W25C: Register-direct m16n8k16 4-bit zero-point/symmetric affine small-M (M=2..8)
// kernel for sm_80..sm_89 (AWQ Half1, GPTQ permuted_split, CT W4A16 g=128).
// Loads 2x uint4 (128B contiguous cache line = 256 weights = 2 groups of 128) per
// 4-lane row-pair, unpacks (q - zp) directly to __half2/__nv_bfloat162 via CodePair<T>,
// and issues mma.sync.aligned.m16n8k16 with zero SMEM weight ring and zero prepare pass.
template <class T>
__device__ __forceinline__ std::uint32_t AffineZpPack2(float a, float b) {
  if constexpr (std::is_same_v<T, __half>) {
    const __half2 h = __floats2half2_rn(a, b);
    std::uint32_t out = 0U;
    std::memcpy(&out, &h, 4);
    return out;
  } else {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    std::uint32_t out = 0U;
    std::memcpy(&out, &h, 4);
    return out;
  }
}

template <class T>
__global__ void __launch_bounds__(128, 4)
    AffineZpMma256Kernel(const Args a, float* partials, std::uint32_t split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr std::uint32_t kWarps = 4U;
  constexpr std::uint32_t kThreads = kWarps * 32U;
  constexpr std::uint32_t kTileOut = kWarps * 16U;
  constexpr std::uint32_t kKIter = 256U;
  constexpr std::uint32_t kXStride = (kKIter / 2U) + 2U;
  __shared__ std::uint32_t x_smem[2][8][kXStride];

  const std::uint32_t total_iters = a.w.k / kKIter;
  const std::uint32_t sp = blockIdx.y;
  const std::uint32_t iter_begin = (total_iters * sp) / split_k;
  const std::uint32_t iter_end = (total_iters * (sp + 1U)) / split_k;
  if (iter_begin >= iter_end) return;

  DecodePdlSync();

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t n0 = (blockIdx.x * kTileOut) + (warp * 16U);
  const std::uint32_t max_o = a.outputs - 1U;
  const std::uint32_t r0 = a.first + min(n0 + g, max_o);
  const std::uint32_t r1 = a.first + min(n0 + g + 8U, max_o);

  const std::uint8_t* const w0_base = a.w.data + (static_cast<std::uint64_t>(r0) * a.w.row_bytes);
  const std::uint8_t* const w1_base = a.w.data + (static_cast<std::uint64_t>(r1) * a.w.row_bytes);
  const std::uint8_t* const s0_base =
      a.w.scales + (static_cast<std::uint64_t>(r0) * a.w.scale_row_bytes);
  const std::uint8_t* const s1_base =
      a.w.scales + (static_cast<std::uint64_t>(r1) * a.w.scale_row_bytes);
  const bool has_zp_buf = (a.w.biases != nullptr);
  const std::uint64_t zero_row =
      has_zp_buf ? (((static_cast<std::uint64_t>(a.w.k >> 7U) * 4U) + 7U) / 8U) : 0U;
  const std::uint8_t* const z0_base =
      has_zp_buf ? (a.w.biases + (static_cast<std::uint64_t>(r0) * zero_row)) : nullptr;
  const std::uint8_t* const z1_base =
      has_zp_buf ? (a.w.biases + (static_cast<std::uint64_t>(r1) * zero_row)) : nullptr;
  const bool f16_scale = (a.w.scale_type & kAffineScaleElement) == 1U;

  const auto decode_scale = [&](std::uint32_t sb) -> float {
    return f16_scale ? __half2float(__ushort_as_half(static_cast<unsigned short>(sb)))
                     : __uint_as_float(sb << 16U);
  };

  const auto load_x = [&](int stage, std::uint32_t k0) {
    constexpr std::uint32_t kGroups8 = kKIter / 8U;
    const std::uint32_t total = a.rows * kGroups8;
    for (std::uint32_t idx = threadIdx.x; idx < total; idx += kThreads) {
      const std::uint32_t m = idx / kGroups8;
      const std::uint32_t g8 = idx - (m * kGroups8);
      const float* const xp = a.x + (static_cast<std::uint64_t>(m) * a.x_stride) + k0 + (g8 * 8U);
      const float4 va = *reinterpret_cast<const float4*>(xp);
      const float4 vb = *reinterpret_cast<const float4*>(xp + 4U);
      std::uint32_t* const dst = &x_smem[stage][m][g8 * 4U];
      dst[0] = AffineZpPack2<T>(va.x, vb.x);
      dst[1] = AffineZpPack2<T>(va.y, vb.y);
      dst[2] = AffineZpPack2<T>(va.z, vb.z);
      dst[3] = AffineZpPack2<T>(va.w, vb.w);
    }
  };

  const auto load_w = [&](std::uint32_t k0, uint4(&w0)[2], uint4(&w1)[2], float (&sc0)[2],
                          float (&sc1)[2], std::uint32_t (&c0)[2], std::uint32_t (&c1)[2]) {
#pragma unroll
    for (int st = 0; st < 2; ++st) {
      const std::uint32_t ks = k0 + (static_cast<std::uint32_t>(st) * 128U);
      const std::uint64_t off =
          (static_cast<std::uint64_t>(ks) >> 1U) + (static_cast<std::uint64_t>(q) << 4U);
      w0[st] = __ldg(reinterpret_cast<const uint4*>(w0_base + off));
      w1[st] = __ldg(reinterpret_cast<const uint4*>(w1_base + off));
      const std::uint32_t grp = ks >> 7U;
      const std::uint32_t sb0 = __ldg(reinterpret_cast<const std::uint16_t*>(s0_base) + grp);
      const std::uint32_t sb1 = __ldg(reinterpret_cast<const std::uint16_t*>(s1_base) + grp);
      sc0[st] = decode_scale(sb0);
      sc1[st] = decode_scale(sb1);
      if (has_zp_buf) {
        const std::uint32_t zb0 = __ldg(z0_base + (grp >> 1U));
        const std::uint32_t zb1 = __ldg(z1_base + (grp >> 1U));
        const std::uint32_t zp0 = (grp & 1U) != 0U ? ((zb0 >> 4U) & 15U) : (zb0 & 15U);
        const std::uint32_t zp1 = (grp & 1U) != 0U ? ((zb1 >> 4U) & 15U) : (zb1 & 15U);
        c0[st] = Element2<T>::kMagic | zp0 | (zp0 << 16U);
        c1[st] = Element2<T>::kMagic | zp1 | (zp1 << 16U);
      } else {
        constexpr std::uint32_t kSymCentre = Element2<T>::kMagic | 8U | (8U << 16U);
        c0[st] = kSymCentre;
        c1[st] = kSymCentre;
      }
    }
  };

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint4 w0_cur[2];
  uint4 w1_cur[2];
  float sc0_cur[2];
  float sc1_cur[2];
  std::uint32_t c0_cur[2];
  std::uint32_t c1_cur[2];

  load_w(iter_begin * kKIter, w0_cur, w1_cur, sc0_cur, sc1_cur, c0_cur, c1_cur);
  load_x(0, iter_begin * kKIter);
  __syncthreads();

  for (std::uint32_t iter = iter_begin; iter < iter_end; ++iter) {
    const int cur = static_cast<int>((iter - iter_begin) & 1U);
    const int nxt = cur ^ 1;
    uint4 w0_nxt[2];
    uint4 w1_nxt[2];
    float sc0_nxt[2];
    float sc1_nxt[2];
    std::uint32_t c0_nxt[2];
    std::uint32_t c1_nxt[2];
    if (iter + 1U < iter_end) {
      load_w((iter + 1U) * kKIter, w0_nxt, w1_nxt, sc0_nxt, sc1_nxt, c0_nxt, c1_nxt);
      load_x(nxt, (iter + 1U) * kKIter);
    }

#pragma unroll
    for (int st = 0; st < 2; ++st) {
      float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        {
          const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, w0_cur[st].x, h, 4);
          const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, w0_cur[st].y, h, 4);
          const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, w1_cur[st].x, h, 4);
          const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, w1_cur[st].y, h, 4);
          const std::uint32_t af[4] = {CodePair<T>(u0, static_cast<int>(q), c0_cur[st]),
                                       CodePair<T>(v0, static_cast<int>(q), c1_cur[st]),
                                       CodePair<T>(u1, static_cast<int>(q), c0_cur[st]),
                                       CodePair<T>(v1, static_cast<int>(q), c1_cur[st])};
          const std::uint32_t xoff =
              (static_cast<std::uint32_t>(st) * 64U) + (static_cast<std::uint32_t>(h) * 16U) + q;
          const std::uint32_t xb0 = (g < a.rows) ? x_smem[cur][g][xoff] : 0U;
          const std::uint32_t xb1 = (g < a.rows) ? x_smem[cur][g][xoff + 4U] : 0U;
          Mma<T>(part, af, xb0, xb1);
        }
        {
          const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, w0_cur[st].z, h, 4);
          const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, w0_cur[st].w, h, 4);
          const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, w1_cur[st].z, h, 4);
          const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, w1_cur[st].w, h, 4);
          const std::uint32_t af[4] = {CodePair<T>(u0, static_cast<int>(q), c0_cur[st]),
                                       CodePair<T>(v0, static_cast<int>(q), c1_cur[st]),
                                       CodePair<T>(u1, static_cast<int>(q), c0_cur[st]),
                                       CodePair<T>(v1, static_cast<int>(q), c1_cur[st])};
          const std::uint32_t xoff = (static_cast<std::uint32_t>(st) * 64U) +
                                     (static_cast<std::uint32_t>(h) * 16U) + 8U + q;
          const std::uint32_t xb0 = (g < a.rows) ? x_smem[cur][g][xoff] : 0U;
          const std::uint32_t xb1 = (g < a.rows) ? x_smem[cur][g][xoff + 4U] : 0U;
          Mma<T>(part, af, xb0, xb1);
        }
      }
      acc[0] = fmaf(sc0_cur[st], part[0], acc[0]);
      acc[1] = fmaf(sc0_cur[st], part[1], acc[1]);
      acc[2] = fmaf(sc1_cur[st], part[2], acc[2]);
      acc[3] = fmaf(sc1_cur[st], part[3], acc[3]);
    }

    if (iter + 1U < iter_end) {
      __syncthreads();
#pragma unroll
      for (int st = 0; st < 2; ++st) {
        w0_cur[st] = w0_nxt[st];
        w1_cur[st] = w1_nxt[st];
        sc0_cur[st] = sc0_nxt[st];
        sc1_cur[st] = sc1_nxt[st];
        c0_cur[st] = c0_nxt[st];
        c1_cur[st] = c1_nxt[st];
      }
    }
  }
  DecodePdlLc();

  const std::uint32_t m0 = 2U * q;
  const std::uint32_t m1 = m0 + 1U;
  if (split_k == 1U) {
    const auto store_out = [&](std::uint32_t out_idx, float v0, float v1) {
      if (out_idx >= a.outputs) return;
      const float rs = RowScale(a.w, a.first + out_idx);
      if (m0 < a.rows) {
        float v = v0 * rs;
        if (a.c != nullptr) v += a.c[(static_cast<std::uint64_t>(m0) * a.c_stride) + out_idx];
        if (a.relu2) v = v > 0.0f ? v * v : 0.0f;
        a.y[(static_cast<std::uint64_t>(m0) * a.y_stride) + out_idx] = v;
      }
      if (m1 < a.rows) {
        float v = v1 * rs;
        if (a.c != nullptr) v += a.c[(static_cast<std::uint64_t>(m1) * a.c_stride) + out_idx];
        if (a.relu2) v = v > 0.0f ? v * v : 0.0f;
        a.y[(static_cast<std::uint64_t>(m1) * a.y_stride) + out_idx] = v;
      }
    };
    store_out(n0 + g, acc[0], acc[1]);
    store_out(n0 + g + 8U, acc[2], acc[3]);
  } else {
    float* const dst = partials + (static_cast<std::uint64_t>(sp) * a.rows * a.outputs);
    if (n0 + g < a.outputs) {
      if (m0 < a.rows) dst[(static_cast<std::uint64_t>(m0) * a.outputs) + n0 + g] = acc[0];
      if (m1 < a.rows) dst[(static_cast<std::uint64_t>(m1) * a.outputs) + n0 + g] = acc[1];
    }
    if (n0 + g + 8U < a.outputs) {
      if (m0 < a.rows) dst[(static_cast<std::uint64_t>(m0) * a.outputs) + n0 + g + 8U] = acc[2];
      if (m1 < a.rows) dst[(static_cast<std::uint64_t>(m1) * a.outputs) + n0 + g + 8U] = acc[3];
    }
  }
#else
  (void)a;
  (void)partials;
  (void)split_k;
#endif
}

__global__ void __launch_bounds__(256)
    AffineZpMmaReduceKernel(const Args a, const float* partials, std::uint32_t split_k) {
  DecodePdlSync();
  const std::uint32_t idx = (blockIdx.x * blockDim.x) + threadIdx.x;
  const std::uint32_t total = a.rows * a.outputs;
  if (idx >= total) {
    DecodePdlLc();
    return;
  }
  const std::uint32_t m = idx / a.outputs;
  const std::uint32_t n = idx - (m * a.outputs);
  float sum = 0.0f;
  for (std::uint32_t sp = 0U; sp < split_k; ++sp) {
    sum += partials[(static_cast<std::uint64_t>(sp) * total) + idx];
  }
  DecodePdlLc();
  float v = sum * RowScale(a.w, a.first + n);
  if (a.c != nullptr) v += a.c[(static_cast<std::uint64_t>(m) * a.c_stride) + n];
  if (a.relu2) v = v > 0.0f ? v * v : 0.0f;
  a.y[(static_cast<std::uint64_t>(m) * a.y_stride) + n] = v;
}

template <class T, bool kDistinctX>
__global__ void __launch_bounds__(128, 4) AffineZpMmaGlu256Kernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr std::uint32_t kWarps = 4U;
  constexpr std::uint32_t kThreads = kWarps * 32U;
  constexpr std::uint32_t kTileOut = kWarps * 16U;
  constexpr std::uint32_t kKIter = 256U;
  constexpr std::uint32_t kXStride = (kKIter / 2U) + 2U;
  constexpr std::uint32_t kXInputs = kDistinctX ? 2U : 1U;
  __shared__ std::uint32_t x_smem[2][kXInputs][8][kXStride];

  DecodePdlSync();

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t n0 = (blockIdx.x * kTileOut) + (warp * 16U);
  const std::uint32_t max_o = a.outputs - 1U;
  const std::uint32_t o0 = min(n0 + g, max_o);
  const std::uint32_t o1 = min(n0 + g + 8U, max_o);

  const std::uint32_t rg0 = a.first + o0;
  const std::uint32_t rg1 = a.first + o1;
  const std::uint32_t ru0 = a.first2 + o0;
  const std::uint32_t ru1 = a.first2 + o1;

  const bool has_zp_buf = (a.w.biases != nullptr);
  const std::uint64_t zero_row =
      has_zp_buf ? (((static_cast<std::uint64_t>(a.w.k >> 7U) * 4U) + 7U) / 8U) : 0U;
  const bool f16_scale = (a.w.scale_type & kAffineScaleElement) == 1U;

  const std::uint8_t* const wg0_base = a.w.data + (static_cast<std::uint64_t>(rg0) * a.w.row_bytes);
  const std::uint8_t* const wg1_base = a.w.data + (static_cast<std::uint64_t>(rg1) * a.w.row_bytes);
  const std::uint8_t* const sg0_base =
      a.w.scales + (static_cast<std::uint64_t>(rg0) * a.w.scale_row_bytes);
  const std::uint8_t* const sg1_base =
      a.w.scales + (static_cast<std::uint64_t>(rg1) * a.w.scale_row_bytes);
  const std::uint8_t* const zg0_base =
      has_zp_buf ? (a.w.biases + (static_cast<std::uint64_t>(rg0) * zero_row)) : nullptr;
  const std::uint8_t* const zg1_base =
      has_zp_buf ? (a.w.biases + (static_cast<std::uint64_t>(rg1) * zero_row)) : nullptr;

  const std::uint8_t* const wu0_base =
      a.w2.data + (static_cast<std::uint64_t>(ru0) * a.w2.row_bytes);
  const std::uint8_t* const wu1_base =
      a.w2.data + (static_cast<std::uint64_t>(ru1) * a.w2.row_bytes);
  const std::uint8_t* const su0_base =
      a.w2.scales + (static_cast<std::uint64_t>(ru0) * a.w2.scale_row_bytes);
  const std::uint8_t* const su1_base =
      a.w2.scales + (static_cast<std::uint64_t>(ru1) * a.w2.scale_row_bytes);
  const std::uint8_t* const zu0_base =
      has_zp_buf ? (a.w2.biases + (static_cast<std::uint64_t>(ru0) * zero_row)) : nullptr;
  const std::uint8_t* const zu1_base =
      has_zp_buf ? (a.w2.biases + (static_cast<std::uint64_t>(ru1) * zero_row)) : nullptr;

  const auto decode_scale = [&](std::uint32_t sb) -> float {
    return f16_scale ? __half2float(__ushort_as_half(static_cast<unsigned short>(sb)))
                     : __uint_as_float(sb << 16U);
  };

  const auto load_x_one = [&](int stage, std::uint32_t xin, const float* x_ptr, std::uint32_t k0) {
    constexpr std::uint32_t kGroups8 = kKIter / 8U;
    const std::uint32_t total = a.rows * kGroups8;
    for (std::uint32_t idx = threadIdx.x; idx < total; idx += kThreads) {
      const std::uint32_t m = idx / kGroups8;
      const std::uint32_t g8 = idx - (m * kGroups8);
      const float* const xp = x_ptr + (static_cast<std::uint64_t>(m) * a.x_stride) + k0 + (g8 * 8U);
      const float4 va = *reinterpret_cast<const float4*>(xp);
      const float4 vb = *reinterpret_cast<const float4*>(xp + 4U);
      std::uint32_t* const dst = &x_smem[stage][xin][m][g8 * 4U];
      dst[0] = AffineZpPack2<T>(va.x, vb.x);
      dst[1] = AffineZpPack2<T>(va.y, vb.y);
      dst[2] = AffineZpPack2<T>(va.z, vb.z);
      dst[3] = AffineZpPack2<T>(va.w, vb.w);
    }
  };

  const auto load_x = [&](int stage, std::uint32_t k0) {
    load_x_one(stage, 0U, a.x, k0);
    if constexpr (kDistinctX) {
      load_x_one(stage, 1U, a.x2, k0);
    }
  };

  const auto load_mat = [&](std::uint32_t k0, const std::uint8_t* wb0, const std::uint8_t* wb1,
                            const std::uint8_t* sb0, const std::uint8_t* sb1,
                            const std::uint8_t* zb0, const std::uint8_t* zb1, uint4(&w0)[2],
                            uint4(&w1)[2], float (&sc0)[2], float (&sc1)[2], std::uint32_t (&c0)[2],
                            std::uint32_t (&c1)[2]) {
#pragma unroll
    for (int st = 0; st < 2; ++st) {
      const std::uint32_t ks = k0 + (static_cast<std::uint32_t>(st) * 128U);
      const std::uint64_t off =
          (static_cast<std::uint64_t>(ks) >> 1U) + (static_cast<std::uint64_t>(q) << 4U);
      w0[st] = __ldg(reinterpret_cast<const uint4*>(wb0 + off));
      w1[st] = __ldg(reinterpret_cast<const uint4*>(wb1 + off));
      const std::uint32_t grp = ks >> 7U;
      sc0[st] = decode_scale(__ldg(reinterpret_cast<const std::uint16_t*>(sb0) + grp));
      sc1[st] = decode_scale(__ldg(reinterpret_cast<const std::uint16_t*>(sb1) + grp));
      if (has_zp_buf) {
        const std::uint32_t z0 = __ldg(zb0 + (grp >> 1U));
        const std::uint32_t z1 = __ldg(zb1 + (grp >> 1U));
        const std::uint32_t zp0 = (grp & 1U) != 0U ? ((z0 >> 4U) & 15U) : (z0 & 15U);
        const std::uint32_t zp1 = (grp & 1U) != 0U ? ((z1 >> 4U) & 15U) : (z1 & 15U);
        c0[st] = Element2<T>::kMagic | zp0 | (zp0 << 16U);
        c1[st] = Element2<T>::kMagic | zp1 | (zp1 << 16U);
      } else {
        constexpr std::uint32_t kSymCentre = Element2<T>::kMagic | 8U | (8U << 16U);
        c0[st] = kSymCentre;
        c1[st] = kSymCentre;
      }
    }
  };

  const auto run_mat = [&](int cur, std::uint32_t xin, const uint4(&w0)[2], const uint4(&w1)[2],
                           const float (&sc0)[2], const float (&sc1)[2],
                           const std::uint32_t (&c0)[2], const std::uint32_t (&c1)[2],
                           float (&acc)[4]) {
#pragma unroll
    for (int st = 0; st < 2; ++st) {
      float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        {
          const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, w0[st].x, h, 4);
          const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, w0[st].y, h, 4);
          const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, w1[st].x, h, 4);
          const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, w1[st].y, h, 4);
          const std::uint32_t af[4] = {CodePair<T>(u0, static_cast<int>(q), c0[st]),
                                       CodePair<T>(v0, static_cast<int>(q), c1[st]),
                                       CodePair<T>(u1, static_cast<int>(q), c0[st]),
                                       CodePair<T>(v1, static_cast<int>(q), c1[st])};
          const std::uint32_t xoff =
              (static_cast<std::uint32_t>(st) * 64U) + (static_cast<std::uint32_t>(h) * 16U) + q;
          const std::uint32_t xb0 = (g < a.rows) ? x_smem[cur][xin][g][xoff] : 0U;
          const std::uint32_t xb1 = (g < a.rows) ? x_smem[cur][xin][g][xoff + 4U] : 0U;
          Mma<T>(part, af, xb0, xb1);
        }
        {
          const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, w0[st].z, h, 4);
          const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, w0[st].w, h, 4);
          const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, w1[st].z, h, 4);
          const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, w1[st].w, h, 4);
          const std::uint32_t af[4] = {CodePair<T>(u0, static_cast<int>(q), c0[st]),
                                       CodePair<T>(v0, static_cast<int>(q), c1[st]),
                                       CodePair<T>(u1, static_cast<int>(q), c0[st]),
                                       CodePair<T>(v1, static_cast<int>(q), c1[st])};
          const std::uint32_t xoff = (static_cast<std::uint32_t>(st) * 64U) +
                                     (static_cast<std::uint32_t>(h) * 16U) + 8U + q;
          const std::uint32_t xb0 = (g < a.rows) ? x_smem[cur][xin][g][xoff] : 0U;
          const std::uint32_t xb1 = (g < a.rows) ? x_smem[cur][xin][g][xoff + 4U] : 0U;
          Mma<T>(part, af, xb0, xb1);
        }
      }
      acc[0] = fmaf(sc0[st], part[0], acc[0]);
      acc[1] = fmaf(sc0[st], part[1], acc[1]);
      acc[2] = fmaf(sc1[st], part[2], acc[2]);
      acc[3] = fmaf(sc1[st], part[3], acc[3]);
    }
  };

  const std::uint32_t num_iters = a.w.k / kKIter;
  float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  uint4 w0_a[2];
  uint4 w1_a[2];
  float sc0_a[2];
  float sc1_a[2];
  std::uint32_t c0_a[2];
  std::uint32_t c1_a[2];

  load_mat(0U, wg0_base, wg1_base, sg0_base, sg1_base, zg0_base, zg1_base, w0_a, w1_a, sc0_a, sc1_a,
           c0_a, c1_a);
  load_x(0, 0U);
  __syncthreads();

  for (std::uint32_t iter = 0U; iter < num_iters; ++iter) {
    const int cur = static_cast<int>(iter & 1U);
    const int nxt = cur ^ 1;
    uint4 w0_b[2];
    uint4 w1_b[2];
    float sc0_b[2];
    float sc1_b[2];
    std::uint32_t c0_b[2];
    std::uint32_t c1_b[2];

    load_mat(iter * kKIter, wu0_base, wu1_base, su0_base, su1_base, zu0_base, zu1_base, w0_b, w1_b,
             sc0_b, sc1_b, c0_b, c1_b);
    run_mat(cur, 0U, w0_a, w1_a, sc0_a, sc1_a, c0_a, c1_a, acc_g);

    if (iter + 1U < num_iters) {
      load_mat((iter + 1U) * kKIter, wg0_base, wg1_base, sg0_base, sg1_base, zg0_base, zg1_base,
               w0_a, w1_a, sc0_a, sc1_a, c0_a, c1_a);
      load_x(nxt, (iter + 1U) * kKIter);
    }
    run_mat(cur, kDistinctX ? 1U : 0U, w0_b, w1_b, sc0_b, sc1_b, c0_b, c1_b, acc_u);
    if (iter + 1U < num_iters) {
      __syncthreads();
    }
  }
  DecodePdlLc();

  const std::uint32_t m0 = 2U * q;
  const std::uint32_t m1 = m0 + 1U;
  const auto store_glu = [&](std::uint32_t out_idx, float g0, float g1, float u0, float u1) {
    if (out_idx >= a.outputs) return;
    const float rsg = RowScale(a.w, a.first + out_idx);
    const float rsu = RowScale(a.w2, a.first2 + out_idx);
    if (m0 < a.rows) {
      a.y[(static_cast<std::uint64_t>(m0) * a.y_stride) + out_idx] =
          Glu(a.glu, g0 * rsg, u0 * rsu, a.limit, a.up_limit);
    }
    if (m1 < a.rows) {
      a.y[(static_cast<std::uint64_t>(m1) * a.y_stride) + out_idx] =
          Glu(a.glu, g1 * rsg, u1 * rsu, a.limit, a.up_limit);
    }
  };
  store_glu(n0 + g, acc_g[0], acc_g[1], acc_u[0], acc_u[1]);
  store_glu(n0 + g + 8U, acc_g[2], acc_g[3], acc_u[2], acc_u[3]);
#else
  (void)a;
#endif
}

template <class T, std::uint32_t kWarps, bool kMultiX>
__global__ void __launch_bounds__(kWarps * 32U, 4) AffineZpMmaMulti256Kernel(const MultiArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr std::uint32_t kThreads = kWarps * 32U;
  constexpr std::uint32_t kTileOut = kWarps * 16U;
  constexpr std::uint32_t kKIter = 256U;
  constexpr std::uint32_t kXStride = (kKIter / 2U) + 2U;
  __shared__ std::uint32_t x_smem[2][8][kXStride];

  std::uint32_t tile_off[kMaxMultiProjs + 1];
  tile_off[0] = 0U;
#pragma unroll
  for (std::uint32_t i = 0U; i < kMaxMultiProjs; ++i) {
    tile_off[i + 1] =
        tile_off[i] + (i < a.num_projs ? ((a.outputs[i] + kTileOut - 1U) / kTileOut) : 0U);
  }
  const std::uint32_t tile_n = blockIdx.x;
  if (tile_n >= tile_off[a.num_projs]) return;

  DecodePdlSync();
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
  const float* const x_proj =
      kMultiX ? (a.x + (static_cast<std::uint64_t>(a.order_idx[proj]) * a.rows * p.k)) : a.x;

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t n0 = ((tile_n - tile_off[proj]) * kTileOut) + (warp * 16U);
  const std::uint32_t max_o = outputs - 1U;
  const std::uint32_t r0 = first + min(n0 + g, max_o);
  const std::uint32_t r1 = first + min(n0 + g + 8U, max_o);

  const std::uint8_t* const w0_base = p.data + (static_cast<std::uint64_t>(r0) * p.row_bytes);
  const std::uint8_t* const w1_base = p.data + (static_cast<std::uint64_t>(r1) * p.row_bytes);
  const std::uint8_t* const s0_base =
      p.scales + (static_cast<std::uint64_t>(r0) * p.scale_row_bytes);
  const std::uint8_t* const s1_base =
      p.scales + (static_cast<std::uint64_t>(r1) * p.scale_row_bytes);
  const bool has_zp_buf = (p.biases != nullptr);
  const std::uint64_t zero_row =
      has_zp_buf ? (((static_cast<std::uint64_t>(p.k >> 7U) * 4U) + 7U) / 8U) : 0U;
  const std::uint8_t* const z0_base =
      has_zp_buf ? (p.biases + (static_cast<std::uint64_t>(r0) * zero_row)) : nullptr;
  const std::uint8_t* const z1_base =
      has_zp_buf ? (p.biases + (static_cast<std::uint64_t>(r1) * zero_row)) : nullptr;
  const bool f16_scale = (p.scale_type & kAffineScaleElement) == 1U;

  const auto decode_scale = [&](std::uint32_t sb) -> float {
    return f16_scale ? __half2float(__ushort_as_half(static_cast<unsigned short>(sb)))
                     : __uint_as_float(sb << 16U);
  };

  const auto load_x = [&](int stage, std::uint32_t k0) {
    constexpr std::uint32_t kGroups8 = kKIter / 8U;
    const std::uint32_t total = a.rows * kGroups8;
    for (std::uint32_t idx = threadIdx.x; idx < total; idx += kThreads) {
      const std::uint32_t m = idx / kGroups8;
      const std::uint32_t g8 = idx - (m * kGroups8);
      const float* const xp =
          x_proj + (static_cast<std::uint64_t>(m) * a.x_stride) + k0 + (g8 * 8U);
      const float4 va = *reinterpret_cast<const float4*>(xp);
      const float4 vb = *reinterpret_cast<const float4*>(xp + 4U);
      std::uint32_t* const dst = &x_smem[stage][m][g8 * 4U];
      dst[0] = AffineZpPack2<T>(va.x, vb.x);
      dst[1] = AffineZpPack2<T>(va.y, vb.y);
      dst[2] = AffineZpPack2<T>(va.z, vb.z);
      dst[3] = AffineZpPack2<T>(va.w, vb.w);
    }
  };

  const auto load_w = [&](std::uint32_t k0, uint4(&w0)[2], uint4(&w1)[2], float (&sc0)[2],
                          float (&sc1)[2], std::uint32_t (&c0)[2], std::uint32_t (&c1)[2]) {
#pragma unroll
    for (int st = 0; st < 2; ++st) {
      const std::uint32_t ks = k0 + (static_cast<std::uint32_t>(st) * 128U);
      const std::uint64_t off =
          (static_cast<std::uint64_t>(ks) >> 1U) + (static_cast<std::uint64_t>(q) << 4U);
      w0[st] = __ldg(reinterpret_cast<const uint4*>(w0_base + off));
      w1[st] = __ldg(reinterpret_cast<const uint4*>(w1_base + off));
      const std::uint32_t grp = ks >> 7U;
      sc0[st] = decode_scale(__ldg(reinterpret_cast<const std::uint16_t*>(s0_base) + grp));
      sc1[st] = decode_scale(__ldg(reinterpret_cast<const std::uint16_t*>(s1_base) + grp));
      if (has_zp_buf) {
        const std::uint32_t zb0 = __ldg(z0_base + (grp >> 1U));
        const std::uint32_t zb1 = __ldg(z1_base + (grp >> 1U));
        const std::uint32_t zp0 = (grp & 1U) != 0U ? ((zb0 >> 4U) & 15U) : (zb0 & 15U);
        const std::uint32_t zp1 = (grp & 1U) != 0U ? ((zb1 >> 4U) & 15U) : (zb1 & 15U);
        c0[st] = Element2<T>::kMagic | zp0 | (zp0 << 16U);
        c1[st] = Element2<T>::kMagic | zp1 | (zp1 << 16U);
      } else {
        constexpr std::uint32_t kSymCentre = Element2<T>::kMagic | 8U | (8U << 16U);
        c0[st] = kSymCentre;
        c1[st] = kSymCentre;
      }
    }
  };

  const std::uint32_t num_iters = p.k / kKIter;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint4 w0_cur[2];
  uint4 w1_cur[2];
  float sc0_cur[2];
  float sc1_cur[2];
  std::uint32_t c0_cur[2];
  std::uint32_t c1_cur[2];

  load_w(0U, w0_cur, w1_cur, sc0_cur, sc1_cur, c0_cur, c1_cur);
  load_x(0, 0U);
  __syncthreads();

  for (std::uint32_t iter = 0U; iter < num_iters; ++iter) {
    const int cur = static_cast<int>(iter & 1U);
    const int nxt = cur ^ 1;
    uint4 w0_nxt[2];
    uint4 w1_nxt[2];
    float sc0_nxt[2];
    float sc1_nxt[2];
    std::uint32_t c0_nxt[2];
    std::uint32_t c1_nxt[2];
    if (iter + 1U < num_iters) {
      load_w((iter + 1U) * kKIter, w0_nxt, w1_nxt, sc0_nxt, sc1_nxt, c0_nxt, c1_nxt);
      load_x(nxt, (iter + 1U) * kKIter);
    }

#pragma unroll
    for (int st = 0; st < 2; ++st) {
      float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        {
          const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, w0_cur[st].x, h, 4);
          const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, w0_cur[st].y, h, 4);
          const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, w1_cur[st].x, h, 4);
          const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, w1_cur[st].y, h, 4);
          const std::uint32_t af[4] = {CodePair<T>(u0, static_cast<int>(q), c0_cur[st]),
                                       CodePair<T>(v0, static_cast<int>(q), c1_cur[st]),
                                       CodePair<T>(u1, static_cast<int>(q), c0_cur[st]),
                                       CodePair<T>(v1, static_cast<int>(q), c1_cur[st])};
          const std::uint32_t xoff =
              (static_cast<std::uint32_t>(st) * 64U) + (static_cast<std::uint32_t>(h) * 16U) + q;
          const std::uint32_t xb0 = (g < a.rows) ? x_smem[cur][g][xoff] : 0U;
          const std::uint32_t xb1 = (g < a.rows) ? x_smem[cur][g][xoff + 4U] : 0U;
          Mma<T>(part, af, xb0, xb1);
        }
        {
          const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, w0_cur[st].z, h, 4);
          const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, w0_cur[st].w, h, 4);
          const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, w1_cur[st].z, h, 4);
          const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, w1_cur[st].w, h, 4);
          const std::uint32_t af[4] = {CodePair<T>(u0, static_cast<int>(q), c0_cur[st]),
                                       CodePair<T>(v0, static_cast<int>(q), c1_cur[st]),
                                       CodePair<T>(u1, static_cast<int>(q), c0_cur[st]),
                                       CodePair<T>(v1, static_cast<int>(q), c1_cur[st])};
          const std::uint32_t xoff = (static_cast<std::uint32_t>(st) * 64U) +
                                     (static_cast<std::uint32_t>(h) * 16U) + 8U + q;
          const std::uint32_t xb0 = (g < a.rows) ? x_smem[cur][g][xoff] : 0U;
          const std::uint32_t xb1 = (g < a.rows) ? x_smem[cur][g][xoff + 4U] : 0U;
          Mma<T>(part, af, xb0, xb1);
        }
      }
      acc[0] = fmaf(sc0_cur[st], part[0], acc[0]);
      acc[1] = fmaf(sc0_cur[st], part[1], acc[1]);
      acc[2] = fmaf(sc1_cur[st], part[2], acc[2]);
      acc[3] = fmaf(sc1_cur[st], part[3], acc[3]);
    }

    if (iter + 1U < num_iters) {
      __syncthreads();
#pragma unroll
      for (int st = 0; st < 2; ++st) {
        w0_cur[st] = w0_nxt[st];
        w1_cur[st] = w1_nxt[st];
        sc0_cur[st] = sc0_nxt[st];
        sc1_cur[st] = sc1_nxt[st];
        c0_cur[st] = c0_nxt[st];
        c1_cur[st] = c1_nxt[st];
      }
    }
  }
  DecodePdlLc();

  const std::uint32_t m0 = 2U * q;
  const std::uint32_t m1 = m0 + 1U;
  if (n0 + g < outputs) {
    const float rs = RowScale(p, first + n0 + g);
    if (m0 < a.rows) y_base[(static_cast<std::uint64_t>(m0) * y_stride) + n0 + g] = acc[0] * rs;
    if (m1 < a.rows) y_base[(static_cast<std::uint64_t>(m1) * y_stride) + n0 + g] = acc[1] * rs;
  }
  if (n0 + g + 8U < outputs) {
    const float rs = RowScale(p, first + n0 + g + 8U);
    if (m0 < a.rows) {
      y_base[(static_cast<std::uint64_t>(m0) * y_stride) + n0 + g + 8U] = acc[2] * rs;
    }
    if (m1 < a.rows) {
      y_base[(static_cast<std::uint64_t>(m1) * y_stride) + n0 + g + 8U] = acc[3] * rs;
    }
  }
#else
  (void)a;
#endif
}

bool AffineZpMma256WeightFits(const Operand& w) {
  const std::uint8_t elem = w.scale_type & kAffineScaleElement;
  return w.bits == 4U && (w.scale_type & kAffineZeroPoint) != 0U && w.group == 128U &&
         (elem == 1U || elem == 2U) && w.k >= 256U && (w.k % 256U) == 0U &&
         (reinterpret_cast<std::uintptr_t>(w.data) & 15U) == 0U && (w.row_bytes & 15U) == 0U;
}

template <bool kGlu>
bool TryLaunchAffineZpMmaSmallM(const Args& a, Stream stream) {
  const AffineDevice device = AffineDeviceOf();
  const bool permuted = (a.order != nullptr);
  if (device.arch < 80 || device.arch >= 90 || !device.mma || a.rows < 2U || a.rows > 8U ||
      a.vector_path != VectorPath::kAutoRows || a.outputs == 0U || a.vector_split != 0U ||
      a.vector_cluster != 0U || a.vector_input != 0U || a.vector_mtile != 0U || a.x == nullptr ||
      !AffineZpMma256WeightFits(a.w) || AffineCodes<kGlu>(a) < (2ULL << 20U)) {
    return false;
  }
  if (permuted) {
    if (a.gather_scratch == nullptr ||
        (reinterpret_cast<std::uintptr_t>(a.gather_scratch) & 15U) != 0U) {
      return false;
    }
  } else {
    if ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U || (a.x_stride & 3U) != 0U) {
      return false;
    }
  }
  bool distinct_x = false;
  if constexpr (kGlu) {
    if (!AffineZpMma256WeightFits(a.w2) || a.w2.k != a.w.k || a.w2.scale_type != a.w.scale_type ||
        (a.w2.biases != nullptr) != (a.w.biases != nullptr) || (a.x2 != nullptr && a.x2 != a.x)) {
      return false;
    }
    if (!permuted) {
      if (a.order2 != nullptr) return false;
    } else if (a.order2 != nullptr && a.order2 != a.order) {
      distinct_x = true;
    }
  }
  Args mat = a;
  if (permuted) {
    if (auto ok = MaterializePermutedInput<kGlu>(mat, stream); !ok) return false;
  }
  const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
  auto* const s = static_cast<cudaStream_t>(stream);
  const bool f16_tiles = (mat.w.scale_type & kAffineF16Tiles) != 0U;
  const std::uint32_t n_tiles = Blocks(mat.outputs, 64U);
  if constexpr (kGlu) {
    if (f16_tiles) {
      return distinct_x ? AffineLaunch<128U>(AffineZpMmaGlu256Kernel<__half, true>, dim3(n_tiles),
                                             0U, s, 1U, mat)
                        : AffineLaunch<128U>(AffineZpMmaGlu256Kernel<__half, false>, dim3(n_tiles),
                                             0U, s, 1U, mat);
    }
    return distinct_x ? AffineLaunch<128U>(AffineZpMmaGlu256Kernel<__nv_bfloat16, true>,
                                           dim3(n_tiles), 0U, s, 1U, mat)
                      : AffineLaunch<128U>(AffineZpMmaGlu256Kernel<__nv_bfloat16, false>,
                                           dim3(n_tiles), 0U, s, 1U, mat);
  } else {
    std::uint32_t split_k = 1U;
    const std::uint32_t total_iters = mat.w.k / 256U;
    if (n_tiles < 3U * sms && mat.prepared != nullptr && total_iters >= 4U) {
      std::uint32_t want = ((4U * sms) + n_tiles - 1U) / n_tiles;
      want = std::min(want, std::min(8U, total_iters / 2U));
      const std::uint64_t one_slice =
          static_cast<std::uint64_t>(mat.rows) * mat.outputs * sizeof(float);
      if (one_slice > 0U) {
        const std::uint64_t max_sp = mat.prepared_bytes / one_slice;
        want = static_cast<std::uint32_t>(std::min<std::uint64_t>(want, max_sp));
      } else {
        want = 1U;
      }
      if (want >= 2U) split_k = want;
    }
    auto* const partials = (split_k > 1U) ? static_cast<float*>(mat.prepared) : nullptr;
    const bool ok =
        f16_tiles ? AffineLaunch<128U>(AffineZpMma256Kernel<__half>, dim3(n_tiles, split_k), 0U, s,
                                       1U, mat, partials, split_k)
                  : AffineLaunch<128U>(AffineZpMma256Kernel<__nv_bfloat16>, dim3(n_tiles, split_k),
                                       0U, s, 1U, mat, partials, split_k);
    if (!ok) return false;
    if (split_k > 1U) {
      const std::uint32_t red_blocks = Blocks(mat.rows * mat.outputs, 256U);
      return AffineLaunch<256U>(AffineZpMmaReduceKernel, dim3(red_blocks), 0U, s, 1U, mat, partials,
                                split_k);
    }
    return true;
  }
}

bool TryLaunchAffineZpMmaMulti(const MultiArgs& a, const AffineDevice& device, cudaStream_t s) {
  if (device.arch < 80 || device.arch >= 90 || !device.mma || a.rows < 2U || a.rows > 8U ||
      a.x == nullptr) {
    return false;
  }
  if (!a.permuted &&
      ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U || (a.x_stride & 3U) != 0U)) {
    return false;
  }
  std::uint64_t total_codes = 0U;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    if (!AffineZpMma256WeightFits(a.w[i]) || a.w[i].k != a.w[0].k ||
        a.w[i].scale_type != a.w[0].scale_type ||
        (a.w[i].biases != nullptr) != (a.w[0].biases != nullptr) || a.outputs[i] == 0U) {
      return false;
    }
    if (a.permuted && a.w[i].input_order == nullptr) return false;
    total_codes += (static_cast<std::uint64_t>(a.outputs[i]) * a.w[0].k) / 2U;
  }
  if (total_codes < (2ULL << 20U)) return false;
  MultiArgs mat = a;
  bool multi_x = false;
  if (a.permuted) {
    if (a.num_orders == 0U || a.num_orders > kMaxMultiProjs) return false;
    for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
      if (a.w[i].input_order == nullptr || a.order_idx[i] >= a.num_orders) return false;
    }
    const std::uint64_t row_elems = static_cast<std::uint64_t>(a.rows) * a.w[0].k;
    if (a.num_orders == 1U) {
      if (a.gather_scratch == nullptr ||
          (reinterpret_cast<std::uintptr_t>(a.gather_scratch) & 15U) != 0U) {
        return false;
      }
      if (auto ok = LaunchGatherColumns({.order = a.w[0].input_order,
                                         .k = a.w[0].k,
                                         .x = a.x,
                                         .rows = a.rows,
                                         .x_stride = a.x_stride,
                                         .out = a.gather_scratch},
                                        s);
          !ok) {
        return false;
      }
      mat.x = a.gather_scratch;
      mat.x_stride = a.w[0].k;
      mat.permuted = false;
    } else {
      const std::uint64_t need_bytes =
          static_cast<std::uint64_t>(a.num_orders) * row_elems * sizeof(float);
      if (a.prepared == nullptr || a.prepared_bytes < need_bytes ||
          (reinterpret_cast<std::uintptr_t>(a.prepared) & 15U) != 0U) {
        return false;
      }
      auto* const dst_base = static_cast<float*>(a.prepared);
      bool done[kMaxMultiProjs] = {};
      for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
        const std::uint32_t u = a.order_idx[i];
        if (done[u]) continue;
        done[u] = true;
        if (auto ok = LaunchGatherColumns({.order = a.w[i].input_order,
                                           .k = a.w[0].k,
                                           .x = a.x,
                                           .rows = a.rows,
                                           .x_stride = a.x_stride,
                                           .out = dst_base + (u * row_elems)},
                                          s);
            !ok) {
          return false;
        }
      }
      mat.x = dst_base;
      mat.x_stride = a.w[0].k;
      mat.permuted = false;
      multi_x = true;
    }
  }
  const auto sms = static_cast<std::uint32_t>(std::max(device.sms, 1));
  const bool f16_tiles = (mat.w[0].scale_type & kAffineF16Tiles) != 0U;
  auto count_tiles = [&](std::uint32_t tile_out) {
    std::uint32_t total = 0U;
    for (std::uint32_t i = 0U; i < mat.num_projs; ++i) {
      total += (mat.outputs[i] + tile_out - 1U) / tile_out;
    }
    return total;
  };
  const std::uint32_t t2 = count_tiles(32U);
  if (t2 >= 2U * sms) {
    if (f16_tiles) {
      return multi_x ? AffineLaunch<64U>(AffineZpMmaMulti256Kernel<__half, 2U, true>, dim3(t2), 0U,
                                         s, 1U, mat)
                     : AffineLaunch<64U>(AffineZpMmaMulti256Kernel<__half, 2U, false>, dim3(t2), 0U,
                                         s, 1U, mat);
    }
    return multi_x ? AffineLaunch<64U>(AffineZpMmaMulti256Kernel<__nv_bfloat16, 2U, true>, dim3(t2),
                                       0U, s, 1U, mat)
                   : AffineLaunch<64U>(AffineZpMmaMulti256Kernel<__nv_bfloat16, 2U, false>,
                                       dim3(t2), 0U, s, 1U, mat);
  }
  const std::uint32_t t1 = count_tiles(16U);
  if (f16_tiles) {
    return multi_x ? AffineLaunch<32U>(AffineZpMmaMulti256Kernel<__half, 1U, true>, dim3(t1), 0U, s,
                                       1U, mat)
                   : AffineLaunch<32U>(AffineZpMmaMulti256Kernel<__half, 1U, false>, dim3(t1), 0U,
                                       s, 1U, mat);
  }
  return multi_x ? AffineLaunch<32U>(AffineZpMmaMulti256Kernel<__nv_bfloat16, 1U, true>, dim3(t1),
                                     0U, s, 1U, mat)
                 : AffineLaunch<32U>(AffineZpMmaMulti256Kernel<__nv_bfloat16, 1U, false>, dim3(t1),
                                     0U, s, 1U, mat);
}


// Dynamic per-token symmetric INT8 activation quantization + vectorized multi-row
// dp4a and pipelined cp.async m16n8k32.s8 INT8 Tensor-Core kernels for
// fractional_q4 W4A8 (4-bit affine, group 256, F16 scale & fractional offset,
// decoded as (q + offset) * scale; matches qat_quantization_spec.json).
// Activation bytes are packed per 8 elements into (even_4, odd_4) int8x4 words,
// allowing aligned 16B uint4 dp4a loads AND 3-op SWAR signed-nibble unpacking
// (((w >> shift) & 0x0F0F0F0F) + 0x78787878) ^ 0x80808080 into m16n8k32.s8 with
// bit-exact integer recovery dot_u4 = dot_s8 + (sum_xq << 3).

inline constexpr int kFq4MmaBN = 128;
inline constexpr int kFq4MmaBK = 64;
inline constexpr int kFq4MmaBBytes = kFq4MmaBK / 2;  // 32B/row of 4-bit codes

__device__ __forceinline__ float FracQ4AccumGroup(float acc, float sg, float og, float sx,
                                                  std::int32_t dot_u4, std::int32_t sum_xq) {
  const float term = __fmaf_rn(og, __int2float_rn(sum_xq), __int2float_rn(dot_u4));
  return __fmaf_rn(__fmul_rn(sg, sx), term, acc);
}

__device__ __forceinline__ uint4 LoadFracQ4U4(const std::uint8_t* ptr, bool aligned16) {
  if (aligned16) return __ldg(reinterpret_cast<const uint4*>(ptr));
  const uint2 lo = __ldg(reinterpret_cast<const uint2*>(ptr));
  const uint2 hi = __ldg(reinterpret_cast<const uint2*>(ptr + 8U));
  return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
__device__ __forceinline__ std::int32_t FracQ4Dp4a32(uint4 w, uint4 xp0, uint4 xp1) {
  std::int32_t d = 0;
  d = __dp4a(static_cast<int>(w.x & 0x0F0F0F0FU), static_cast<int>(xp0.x), d);
  d = __dp4a(static_cast<int>((w.x >> 4U) & 0x0F0F0F0FU), static_cast<int>(xp0.y), d);
  d = __dp4a(static_cast<int>(w.y & 0x0F0F0F0FU), static_cast<int>(xp0.z), d);
  d = __dp4a(static_cast<int>((w.y >> 4U) & 0x0F0F0F0FU), static_cast<int>(xp0.w), d);
  d = __dp4a(static_cast<int>(w.z & 0x0F0F0F0FU), static_cast<int>(xp1.x), d);
  d = __dp4a(static_cast<int>((w.z >> 4U) & 0x0F0F0F0FU), static_cast<int>(xp1.y), d);
  d = __dp4a(static_cast<int>(w.w & 0x0F0F0F0FU), static_cast<int>(xp1.z), d);
  d = __dp4a(static_cast<int>((w.w >> 4U) & 0x0F0F0F0FU), static_cast<int>(xp1.w), d);
  return d;
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void FracQ4MmaS8(int (&d)[4], const std::uint32_t (&a)[4],
                                            std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ std::uint32_t FracQ4UnpackS8x4(std::uint32_t raw, std::uint32_t shift) {
  return (((raw >> shift) & 0x0F0F0F0FU) + 0x78787878U) ^ 0x80808080U;
}
#endif

__global__ void __launch_bounds__(256)
    QuantizeFracQ4G256A8Kernel(const float* __restrict__ x, std::uint64_t x_stride,
                               std::uint32_t rows, std::uint32_t k,
                               std::int32_t* __restrict__ x_packed_out,
                               std::int32_t* __restrict__ sum_xq_out, float* __restrict__ sx_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  __shared__ float s_max[8];
  __shared__ std::uint32_t s_bad[8];
  __shared__ float s_sx;
  __shared__ std::uint32_t s_row_bad;

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t num_groups = k >> 8U;
  const std::uint32_t k_i32 = k >> 2U;

  for (std::uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const float* const xr = x + (static_cast<std::uint64_t>(row) * x_stride);
    const bool aligned16 = (reinterpret_cast<std::uintptr_t>(xr) & 15U) == 0U;
    float local_max = 0.0f;
    bool local_bad = false;
    if (aligned16) {
      const auto* const xr4 = reinterpret_cast<const float4*>(xr);
      for (std::uint32_t i = tid; i < k_i32; i += 256U) {
        const float4 v = __ldg(xr4 + i);
        local_bad = local_bad || !(v.x == v.x && v.y == v.y && v.z == v.z && v.w == v.w) ||
                    isinf(v.x) || isinf(v.y) || isinf(v.z) || isinf(v.w);
        local_max =
            fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
      }
    } else {
      for (std::uint32_t i = tid; i < k; i += 256U) {
        const float v = __ldg(xr + i);
        local_bad = local_bad || !(v == v) || isinf(v);
        local_max = fmaxf(local_max, fabsf(v));
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, off));
    }
    const std::uint32_t wbad = __ballot_sync(0xFFFFFFFFU, local_bad);
    if (lane == 0U) {
      s_max[warp] = local_max;
      s_bad[warp] = wbad;
    }
    __syncthreads();
    if (warp == 0U) {
      float v = (lane < 8U) ? s_max[lane] : 0.0f;
      std::uint32_t b = (lane < 8U) ? s_bad[lane] : 0U;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, off));
        b |= __shfl_xor_sync(0xFFFFFFFFU, b, off);
      }
      if (lane == 0U) {
        if (b != 0U) {
          s_sx = __uint_as_float((0x7FU << 24U) | (0xC0U << 16U));
          s_row_bad = 1U;
        } else {
          const float raw_s = fmaxf(v / 127.0f, ldexpf(1.0f, -24));
          s_sx = __half2float(__float2half_rn(raw_s));
          s_row_bad = 0U;
        }
        sx_out[row] = s_sx;
      }
    }
    __syncthreads();
    const float sx = s_sx;
    const bool row_bad = s_row_bad != 0U;
    std::int32_t* const xp_row = x_packed_out + (static_cast<std::uint64_t>(row) * k_i32);
    std::int32_t* const sum_row = sum_xq_out + (static_cast<std::uint64_t>(row) * num_groups);

    for (std::uint32_t g = warp; g < num_groups; g += 8U) {
      const std::uint32_t xi = (g << 8U) + (lane << 3U);
      std::int32_t gsum = 0;
      std::uint32_t even_u = 0U;
      std::uint32_t odd_u = 0U;
      if (!row_bad) {
        float vals[8];
        if (aligned16) {
          const float4 v0 = __ldg(reinterpret_cast<const float4*>(xr + xi));
          const float4 v1 = __ldg(reinterpret_cast<const float4*>(xr + xi + 4U));
          vals[0] = v0.x;
          vals[1] = v0.y;
          vals[2] = v0.z;
          vals[3] = v0.w;
          vals[4] = v1.x;
          vals[5] = v1.y;
          vals[6] = v1.z;
          vals[7] = v1.w;
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) vals[j] = __ldg(xr + xi + static_cast<std::uint32_t>(j));
        }
        int q[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float qf = sx > 0.0f ? rintf(vals[j] / sx) : 0.0f;
          const int qi = max(-127, min(127, static_cast<int>(qf)));
          q[j] = qi;
          gsum += qi;
        }
        even_u = (static_cast<std::uint32_t>(q[0] & 0xFF)) |
                 (static_cast<std::uint32_t>(q[2] & 0xFF) << 8U) |
                 (static_cast<std::uint32_t>(q[4] & 0xFF) << 16U) |
                 (static_cast<std::uint32_t>(q[6] & 0xFF) << 24U);
        odd_u = (static_cast<std::uint32_t>(q[1] & 0xFF)) |
                (static_cast<std::uint32_t>(q[3] & 0xFF) << 8U) |
                (static_cast<std::uint32_t>(q[5] & 0xFF) << 16U) |
                (static_cast<std::uint32_t>(q[7] & 0xFF) << 24U);
      }
      *reinterpret_cast<int2*>(xp_row + (g << 6U) + (lane << 1U)) =
          make_int2(static_cast<int>(even_u), static_cast<int>(odd_u));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        gsum += __shfl_xor_sync(0xFFFFFFFFU, gsum, off);
      }
      if (lane == 0U) sum_row[g] = gsum;
    }
    __syncthreads();
  }
#else
  (void)x;
  (void)x_stride;
  (void)rows;
  (void)k;
  (void)x_packed_out;
  (void)sum_xq_out;
  (void)sx_out;
#endif
}

template <int kMaxRows, bool kGlu, int kSubWarps>
__global__ void __launch_bounds__(kSubWarps * 8)
    FracQ4G256W4A8VecKernel(const Args a, const std::int32_t* __restrict__ x_packed,
                            const std::int32_t* __restrict__ sum_xq,
                            const float* __restrict__ sx_in) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  constexpr int kThreads = kSubWarps * 8;
  constexpr int kWarps = kThreads / 32;
  constexpr std::uint32_t kTileGroups = 4U;
  __shared__ __align__(16) std::uint32_t sm_xp[kMaxRows][kTileGroups * 64U];
  __shared__ std::int32_t sm_sum[kMaxRows][kTileGroups];
  __shared__ float sm_sx[kMaxRows];
  __shared__ std::uint32_t sm_bad[kMaxRows];
  __shared__ float sm_red[kWarps > 1 ? kWarps : 1];
  __shared__ std::uint32_t sm_red_bad[kWarps > 1 ? kWarps : 1];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub_id = tid >> 3U;
  const std::uint32_t sub_lane = tid & 7U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t k = a.w.k;
  const std::uint32_t num_groups = k >> 8U;
  const std::uint32_t k_i32 = k >> 2U;

  if (x_packed != nullptr) {
    if (tid < a.rows) {
      const float sxv = __ldg(sx_in + tid);
      sm_sx[tid] = sxv;
      sm_bad[tid] = !(sxv == sxv) ? 1U : 0U;
    }
  } else {
    for (std::uint32_t r = 0U; r < a.rows; ++r) {
      const float* const xr = a.x + (static_cast<std::uint64_t>(r) * a.x_stride);
      float lmax = 0.0f;
      bool lbad = false;
      for (std::uint32_t i = tid; i < k; i += static_cast<std::uint32_t>(kThreads)) {
        const float v = __ldg(xr + i);
        lbad = lbad || !(v == v) || isinf(v);
        lmax = fmaxf(lmax, fabsf(v));
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFU, lmax, off));
      }
      const std::uint32_t wb = __ballot_sync(0xFFFFFFFFU, lbad);
      if constexpr (kWarps == 1) {
        if (tid == 0U) {
          if (wb != 0U) {
            sm_sx[r] = __uint_as_float((0x7FU << 24U) | (0xC0U << 16U));
            sm_bad[r] = 1U;
          } else {
            const float raw_s = fmaxf(lmax / 127.0f, ldexpf(1.0f, -24));
            sm_sx[r] = __half2float(__float2half_rn(raw_s));
            sm_bad[r] = 0U;
          }
        }
      } else {
        if (lane == 0U) {
          sm_red[warp] = lmax;
          sm_red_bad[warp] = wb;
        }
        __syncthreads();
        if (warp == 0U) {
          float v = (lane < static_cast<std::uint32_t>(kWarps)) ? sm_red[lane] : 0.0f;
          std::uint32_t b = (lane < static_cast<std::uint32_t>(kWarps)) ? sm_red_bad[lane] : 0U;
#pragma unroll
          for (int off = kWarps / 2; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, off));
            b |= __shfl_xor_sync(0xFFFFFFFFU, b, off);
          }
          if (lane == 0U) {
            if (b != 0U) {
              sm_sx[r] = __uint_as_float((0x7FU << 24U) | (0xC0U << 16U));
              sm_bad[r] = 1U;
            } else {
              const float raw_s = fmaxf(v / 127.0f, ldexpf(1.0f, -24));
              sm_sx[r] = __half2float(__float2half_rn(raw_s));
              sm_bad[r] = 0U;
            }
          }
        }
        __syncthreads();
      }
    }
  }
  __syncthreads();

  const std::uint32_t out_row = (blockIdx.x * static_cast<std::uint32_t>(kSubWarps)) + sub_id;
  const bool row_active = out_row < a.outputs;
  const std::uint32_t r_w1 = row_active ? (a.first + out_row) : 0U;
  const std::uint8_t* const w1_row = a.w.data + (static_cast<std::uint64_t>(r_w1) * a.w.row_bytes);
  const auto* const s1_row = reinterpret_cast<const unsigned short*>(
      a.w.scales + (static_cast<std::uint64_t>(r_w1) * a.w.scale_row_bytes));
  const auto* const o1_row = reinterpret_cast<const unsigned short*>(
      a.w.biases + (static_cast<std::uint64_t>(r_w1) * a.w.scale_row_bytes));
  const bool w1_align16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) | a.w.row_bytes) & 15U) == 0U;

  const std::uint32_t r_w2 = (kGlu && row_active) ? (a.first2 + out_row) : 0U;
  const std::uint8_t* const w2_row =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(r_w2) * a.w2.row_bytes)) : nullptr;
  const auto* const s2_row =
      kGlu ? reinterpret_cast<const unsigned short*>(
                 a.w2.scales + (static_cast<std::uint64_t>(r_w2) * a.w2.scale_row_bytes))
           : nullptr;
  const auto* const o2_row =
      kGlu ? reinterpret_cast<const unsigned short*>(
                 a.w2.biases + (static_cast<std::uint64_t>(r_w2) * a.w2.scale_row_bytes))
           : nullptr;
  const bool w2_align16 =
      kGlu && (((reinterpret_cast<std::uintptr_t>(a.w2.data) | a.w2.row_bytes) & 15U) == 0U);

  float acc1[kMaxRows];
  float acc2[kGlu ? kMaxRows : 1];
#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) {
    acc1[r] = 0.0f;
    if constexpr (kGlu) acc2[r] = 0.0f;
  }

  const std::uint32_t sub_mask = 0xFFU << (tid & 24U);
  for (std::uint32_t g0 = 0U; g0 < num_groups; g0 += kTileGroups) {
    const std::uint32_t tile_g = min(kTileGroups, num_groups - g0);
    if (x_packed != nullptr) {
      const std::uint32_t u4_count = tile_g * 16U;
      for (std::uint32_t r = 0U; r < a.rows; ++r) {
        const auto* const src_u4 = reinterpret_cast<const uint4*>(
            x_packed + (static_cast<std::uint64_t>(r) * k_i32) + (g0 << 6U));
        auto* const dst_u4 = reinterpret_cast<uint4*>(sm_xp[r]);
        for (std::uint32_t i = tid; i < u4_count; i += static_cast<std::uint32_t>(kThreads)) {
          dst_u4[i] = __ldg(src_u4 + i);
        }
        if (tid < tile_g) {
          sm_sum[r][tid] = __ldg(sum_xq + (static_cast<std::uint64_t>(r) * num_groups) + g0 + tid);
        }
      }
    } else {
      for (std::uint32_t r = 0U; r < a.rows; ++r) {
        const float* const xr = a.x + (static_cast<std::uint64_t>(r) * a.x_stride);
        const float sx = sm_sx[r];
        const bool bad = sm_bad[r] != 0U;
        for (std::uint32_t gg = warp; gg < tile_g; gg += static_cast<std::uint32_t>(kWarps)) {
          const std::uint32_t xi = ((g0 + gg) << 8U) + (lane << 3U);
          std::int32_t gsum = 0;
          std::uint32_t even_u = 0U;
          std::uint32_t odd_u = 0U;
          if (!bad) {
            int q[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const float v = __ldg(xr + xi + static_cast<std::uint32_t>(j));
              const float qf = sx > 0.0f ? rintf(v / sx) : 0.0f;
              const int qi = max(-127, min(127, static_cast<int>(qf)));
              q[j] = qi;
              gsum += qi;
            }
            even_u = (static_cast<std::uint32_t>(q[0] & 0xFF)) |
                     (static_cast<std::uint32_t>(q[2] & 0xFF) << 8U) |
                     (static_cast<std::uint32_t>(q[4] & 0xFF) << 16U) |
                     (static_cast<std::uint32_t>(q[6] & 0xFF) << 24U);
            odd_u = (static_cast<std::uint32_t>(q[1] & 0xFF)) |
                    (static_cast<std::uint32_t>(q[3] & 0xFF) << 8U) |
                    (static_cast<std::uint32_t>(q[5] & 0xFF) << 16U) |
                    (static_cast<std::uint32_t>(q[7] & 0xFF) << 24U);
          }
          sm_xp[r][(gg << 6U) + (lane << 1U)] = even_u;
          sm_xp[r][(gg << 6U) + (lane << 1U) + 1U] = odd_u;
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            gsum += __shfl_xor_sync(0xFFFFFFFFU, gsum, off);
          }
          if (lane == 0U) sm_sum[r][gg] = gsum;
        }
      }
    }
    __syncthreads();

    if (row_active) {
      for (std::uint32_t gg = 0U; gg < tile_g; ++gg) {
        const std::uint32_t g = g0 + gg;
        const uint4 w1 = LoadFracQ4U4(
            w1_row + (static_cast<std::uint64_t>(g) << 7U) + (sub_lane << 4U), w1_align16);
        const float sg1 = __half2float(__ushort_as_half(__ldg(s1_row + g)));
        const float og1 = __half2float(__ushort_as_half(__ldg(o1_row + g)));
        uint4 w2 = make_uint4(0U, 0U, 0U, 0U);
        float sg2 = 0.0f;
        float og2 = 0.0f;
        if constexpr (kGlu) {
          w2 = LoadFracQ4U4(w2_row + (static_cast<std::uint64_t>(g) << 7U) + (sub_lane << 4U),
                            w2_align16);
          sg2 = __half2float(__ushort_as_half(__ldg(s2_row + g)));
          og2 = __half2float(__ushort_as_half(__ldg(o2_row + g)));
        }
#pragma unroll
        for (int r = 0; r < kMaxRows; ++r) {
          if (static_cast<std::uint32_t>(r) < a.rows) {
            const auto* const xpr = &sm_xp[r][(gg << 6U) + (sub_lane << 3U)];
            const uint4 xp0 = *reinterpret_cast<const uint4*>(xpr);
            const uint4 xp1 = *reinterpret_cast<const uint4*>(xpr + 4U);
            std::int32_t d1 = FracQ4Dp4a32(w1, xp0, xp1);
            d1 += __shfl_down_sync(sub_mask, d1, 4, 8);
            d1 += __shfl_down_sync(sub_mask, d1, 2, 8);
            d1 += __shfl_down_sync(sub_mask, d1, 1, 8);
            if (sub_lane == 0U) {
              acc1[r] = FracQ4AccumGroup(acc1[r], sg1, og1, sm_sx[r], d1, sm_sum[r][gg]);
            }
            if constexpr (kGlu) {
              std::int32_t d2 = FracQ4Dp4a32(w2, xp0, xp1);
              d2 += __shfl_down_sync(sub_mask, d2, 4, 8);
              d2 += __shfl_down_sync(sub_mask, d2, 2, 8);
              d2 += __shfl_down_sync(sub_mask, d2, 1, 8);
              if (sub_lane == 0U) {
                acc2[r] = FracQ4AccumGroup(acc2[r], sg2, og2, sm_sx[r], d2, sm_sum[r][gg]);
              }
            }
          }
        }
      }
    }
    if (g0 + kTileGroups < num_groups) __syncthreads();
  }

  if (row_active && sub_lane == 0U) {
    const float rs1 = RowScale(a.w, r_w1);
    const float rs2 = kGlu ? RowScale(a.w2, r_w2) : 1.0f;
#pragma unroll
    for (int r = 0; r < kMaxRows; ++r) {
      if (static_cast<std::uint32_t>(r) < a.rows) {
        float v = acc1[r] * rs1;
        if constexpr (kGlu) {
          v = Glu(a.glu, v, acc2[r] * rs2, a.limit, a.up_limit);
        } else {
          if (a.c != nullptr) {
            v += a.c[(static_cast<std::uint64_t>(r) * a.c_stride) + out_row];
          }
          if (a.relu2) {
            const float p = fmaxf(v, 0.0f);
            v = p * p;
          }
        }
        a.y[(static_cast<std::uint64_t>(r) * a.y_stride) + out_row] = v;
      }
    }
  }
#else
  (void)a;
  (void)x_packed;
  (void)sum_xq;
  (void)sx_in;
#endif
}

template <int kMaxRows>
__global__ void __launch_bounds__(128)
    FracQ4G256W4A8VecMultiKernel(const MultiArgs ma, const std::int32_t* __restrict__ x_packed,
                                 const std::int32_t* __restrict__ sum_xq,
                                 const float* __restrict__ sx_in) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  constexpr int kSubWarps = 16;
  constexpr int kThreads = 128;
  constexpr std::uint32_t kTileGroups = 4U;
  __shared__ __align__(16) std::uint32_t sm_xp[kMaxRows][kTileGroups * 64U];
  __shared__ std::int32_t sm_sum[kMaxRows][kTileGroups];
  __shared__ float sm_sx[kMaxRows];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub_id = tid >> 3U;
  const std::uint32_t sub_lane = tid & 7U;
  const std::uint32_t k = ma.w[0].k;
  const std::uint32_t num_groups = k >> 8U;
  const std::uint32_t k_i32 = k >> 2U;

  if (tid < ma.rows) {
    sm_sx[tid] = __ldg(sx_in + tid);
  }
  __syncthreads();

  const std::uint32_t v_out = (blockIdx.x * static_cast<std::uint32_t>(kSubWarps)) + sub_id;
  std::uint32_t proj = ma.num_projs;
  std::uint32_t local_out = 0U;
  std::uint32_t base_out = 0U;
#pragma unroll
  for (std::uint32_t p = 0U; p < kMaxMultiProjs; ++p) {
    if (p < ma.num_projs) {
      const std::uint32_t n = ma.outputs[p];
      if (v_out >= base_out && v_out < base_out + n) {
        proj = p;
        local_out = v_out - base_out;
      }
      base_out += n;
    }
  }
  const bool row_active = proj < ma.num_projs;
  const Operand w = row_active ? ma.w[proj] : ma.w[0];
  const std::uint32_t r_w = row_active ? (ma.first[proj] + local_out) : 0U;
  const std::uint8_t* const w_row = w.data + (static_cast<std::uint64_t>(r_w) * w.row_bytes);
  const auto* const s_row = reinterpret_cast<const unsigned short*>(
      w.scales + (static_cast<std::uint64_t>(r_w) * w.scale_row_bytes));
  const auto* const o_row = reinterpret_cast<const unsigned short*>(
      w.biases + (static_cast<std::uint64_t>(r_w) * w.scale_row_bytes));
  const bool w_align16 = ((reinterpret_cast<std::uintptr_t>(w.data) | w.row_bytes) & 15U) == 0U;

  float acc[kMaxRows];
#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) acc[r] = 0.0f;

  const std::uint32_t sub_mask = 0xFFU << (tid & 24U);
  for (std::uint32_t g0 = 0U; g0 < num_groups; g0 += kTileGroups) {
    const std::uint32_t tile_g = min(kTileGroups, num_groups - g0);
    const std::uint32_t u4_count = tile_g * 16U;
    for (std::uint32_t r = 0U; r < ma.rows; ++r) {
      const auto* const src_u4 = reinterpret_cast<const uint4*>(
          x_packed + (static_cast<std::uint64_t>(r) * k_i32) + (g0 << 6U));
      auto* const dst_u4 = reinterpret_cast<uint4*>(sm_xp[r]);
      for (std::uint32_t i = tid; i < u4_count; i += static_cast<std::uint32_t>(kThreads)) {
        dst_u4[i] = __ldg(src_u4 + i);
      }
      if (tid < tile_g) {
        sm_sum[r][tid] = __ldg(sum_xq + (static_cast<std::uint64_t>(r) * num_groups) + g0 + tid);
      }
    }
    __syncthreads();

    if (row_active) {
      for (std::uint32_t gg = 0U; gg < tile_g; ++gg) {
        const std::uint32_t g = g0 + gg;
        const uint4 wv = LoadFracQ4U4(
            w_row + (static_cast<std::uint64_t>(g) << 7U) + (sub_lane << 4U), w_align16);
        const float sg = __half2float(__ushort_as_half(__ldg(s_row + g)));
        const float og = __half2float(__ushort_as_half(__ldg(o_row + g)));
#pragma unroll
        for (int r = 0; r < kMaxRows; ++r) {
          if (static_cast<std::uint32_t>(r) < ma.rows) {
            const auto* const xpr = &sm_xp[r][(gg << 6U) + (sub_lane << 3U)];
            const uint4 xp0 = *reinterpret_cast<const uint4*>(xpr);
            const uint4 xp1 = *reinterpret_cast<const uint4*>(xpr + 4U);
            std::int32_t d = FracQ4Dp4a32(wv, xp0, xp1);
            d += __shfl_down_sync(sub_mask, d, 4, 8);
            d += __shfl_down_sync(sub_mask, d, 2, 8);
            d += __shfl_down_sync(sub_mask, d, 1, 8);
            if (sub_lane == 0U) {
              acc[r] = FracQ4AccumGroup(acc[r], sg, og, sm_sx[r], d, sm_sum[r][gg]);
            }
          }
        }
      }
    }
    if (g0 + kTileGroups < num_groups) __syncthreads();
  }

  if (row_active && sub_lane == 0U) {
    const float rs = RowScale(w, r_w);
    float* const y_dst = ma.y[proj];
    const std::uint64_t y_str = ma.y_stride[proj];
#pragma unroll
    for (int r = 0; r < kMaxRows; ++r) {
      if (static_cast<std::uint32_t>(r) < ma.rows) {
        y_dst[(static_cast<std::uint64_t>(r) * y_str) + local_out] = acc[r] * rs;
      }
    }
  }
#else
  (void)ma;
  (void)x_packed;
  (void)sum_xq;
  (void)sx_in;
#endif
}

template <int kBM, int kStages>
constexpr std::uint32_t FracQ4MmaSharedBytes() {
  return static_cast<std::uint32_t>((kStages * kBM * kFq4MmaBK) +
                                    (kStages * kFq4MmaBN * kFq4MmaBBytes) +
                                    (kStages * kFq4MmaBN * sizeof(std::uint32_t)) +
                                    (kStages * kBM * sizeof(std::int32_t)) + (kBM * sizeof(float)));
}

// Pipelined cp.async m16n8k32.s8 INT8 Tensor-Core kernel for fractional_q4 W4A8.
// For kGlu, each warp's 32 SMEM B rows hold 16 gate rows (nt = 0, 1) followed
// by the corresponding 16 up rows (nt = 2, 3) so SwiGLU/GeGLU fuses purely in
// registers with a single accumulator set and zero register spills at kBM = 128.
template <int kBM, int kStages, bool kGlu>
__global__ void __launch_bounds__(256, (kBM == 128) ? 1 : 2)
    FracQ4G256W4A8MmaKernel(const Args a, const std::uint8_t* __restrict__ x_packed_bytes,
                            const std::int32_t* __restrict__ sum_xq,
                            const float* __restrict__ sx_in, const std::uint32_t l2_group) {
  static_assert(kBM == 32 || kBM == 64 || kBM == 128);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kThreads = 256;
  constexpr int kWarpsM = 2;
  constexpr int kWarpRows = kBM / kWarpsM;
  constexpr int kMt = kWarpRows / 16;
  constexpr int kNt = (kFq4MmaBN / 4) / 8;  // 4
  constexpr std::uint32_t kTileOut = kGlu ? (kFq4MmaBN / 2U) : kFq4MmaBN;

  extern __shared__ uint4 frac_q4_mma_smem[];
  auto* const as_base = reinterpret_cast<std::uint8_t*>(frac_q4_mma_smem);
  std::uint8_t* const bc_base = as_base + (kStages * kBM * kFq4MmaBK);
  auto* const sb_base =
      reinterpret_cast<std::uint32_t*>(bc_base + (kStages * kFq4MmaBN * kFq4MmaBBytes));
  auto* const asum_base = reinterpret_cast<std::int32_t*>(sb_base + (kStages * kFq4MmaBN));
  auto* const asx_base = reinterpret_cast<float*>(asum_base + (kStages * kBM));

  const std::uint32_t grid_n = gridDim.x;
  const std::uint32_t grid_m = gridDim.y;
  const std::uint32_t linear = (blockIdx.y * grid_n) + blockIdx.x;
  const std::uint32_t tiles_per_group = l2_group * grid_n;
  const std::uint32_t group_id = linear / tiles_per_group;
  const std::uint32_t first_m = group_id * l2_group;
  const std::uint32_t group_m = min(grid_m - first_m, l2_group);
  const std::uint32_t in_group = linear % tiles_per_group;
  const std::uint32_t tile_m = first_m + (in_group % group_m);
  const std::uint32_t tile_n = in_group / group_m;

  const std::uint32_t m0 = tile_m * static_cast<std::uint32_t>(kBM);
  const std::uint32_t n0 = tile_n * kTileOut;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = warp_id >> 2U;
  const std::uint32_t wn = warp_id & 3U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t k = a.w.k;
  const std::uint32_t steps = k / kFq4MmaBK;
  const std::uint32_t num_groups = k >> 8U;

  if (tid < static_cast<std::uint32_t>(kBM)) {
    asx_base[tid] = (m0 + tid < a.rows) ? __ldg(sx_in + m0 + tid) : 0.0f;
  }

  const bool w1_align16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) | a.w.row_bytes) & 15U) == 0U;
  const bool w2_align16 =
      kGlu && (((reinterpret_cast<std::uintptr_t>(a.w2.data) | a.w2.row_bytes) & 15U) == 0U);

  const std::uint32_t row_b_base = (wn * 32U) + g;
  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kWarpRows)) + (lane & 15U);
  const std::uint32_t lane_c16 = lane >> 4U;
  const std::uint32_t a_swz = (a_row_base >> 1U) & 3U;
  const std::uint32_t b_swz = (row_b_base >> 2U) & 1U;

  auto issue_loads = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * kFq4MmaBK;
    const std::uint32_t grp = st >> 2U;
    std::uint8_t* const as = as_base + (stage * kBM * kFq4MmaBK);
    std::uint8_t* const bc = bc_base + (stage * kFq4MmaBN * kFq4MmaBBytes);

    constexpr int kAChunks = (kBM * kFq4MmaBK) / 16;
    for (int idx = static_cast<int>(tid); idx < kAChunks; idx += kThreads) {
      const std::uint32_t ar = static_cast<std::uint32_t>(idx) >> 2U;
      const std::uint32_t ac16 = static_cast<std::uint32_t>(idx) & 3U;
      const std::uint32_t swz = ac16 ^ ((ar >> 1U) & 3U);
      std::uint8_t* const dst = as + (ar * kFq4MmaBK) + (swz * 16U);
      if (m0 + ar < a.rows) {
        CpAsync16(dst,
                  x_packed_bytes + (static_cast<std::uint64_t>(m0 + ar) * k) + k0 + (ac16 * 16U));
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0U, 0U, 0U, 0U);
      }
    }

    constexpr int kBChunks = (kFq4MmaBN * kFq4MmaBBytes) / 16;  // 256
#pragma unroll
    for (int bi = 0; bi < kBChunks / kThreads; ++bi) {
      const std::uint32_t idx = static_cast<std::uint32_t>(bi * kThreads) + tid;
      const std::uint32_t br = idx >> 1U;
      const std::uint32_t bc16 = idx & 1U;
      const std::uint32_t swz = bc16 ^ ((br >> 2U) & 1U);
      const bool b_up = kGlu && ((br & 16U) != 0U);
      const std::uint32_t bn = kGlu ? (n0 + ((br >> 5U) * 16U) + (br & 15U)) : (n0 + br);
      const Operand& bw = b_up ? a.w2 : a.w;
      const std::uint32_t b_first = b_up ? a.first2 : a.first;
      const bool bw_align16 = b_up ? w2_align16 : w1_align16;
      std::uint8_t* const dst = bc + (br * kFq4MmaBBytes) + (swz * 16U);
      if (bn < a.outputs) {
        const std::uint8_t* const src = bw.data +
                                        (static_cast<std::uint64_t>(b_first + bn) * bw.row_bytes) +
                                        (k0 >> 1U) + (bc16 * 16U);
        if (bw_align16) {
          CpAsync16(dst, src);
        } else {
          *reinterpret_cast<uint4*>(dst) = LoadFracQ4U4(src, false);
        }
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0U, 0U, 0U, 0U);
      }
    }
    CpAsyncCommit();

    if ((st & 3U) == 3U) {
      std::uint32_t* const sb = sb_base + (stage * kFq4MmaBN);
      if (tid < static_cast<std::uint32_t>(kFq4MmaBN)) {
        const bool sb_up = kGlu && ((tid & 16U) != 0U);
        const std::uint32_t bn = kGlu ? (n0 + ((tid >> 5U) * 16U) + (tid & 15U)) : (n0 + tid);
        const Operand& sw = sb_up ? a.w2 : a.w;
        const std::uint32_t s_first = sb_up ? a.first2 : a.first;
        std::uint32_t p = 0U;
        if (bn < a.outputs) {
          const std::uint64_t off =
              (static_cast<std::uint64_t>(s_first + bn) * sw.scale_row_bytes) + (grp * 2U);
          const std::uint32_t sv = __ldg(reinterpret_cast<const unsigned short*>(sw.scales + off));
          const std::uint32_t ov = __ldg(reinterpret_cast<const unsigned short*>(sw.biases + off));
          p = sv | (ov << 16U);
        }
        sb[tid] = p;
      }
      if (tid < static_cast<std::uint32_t>(kBM)) {
        asum_base[(stage * kBM) + tid] =
            (m0 + tid < a.rows)
                ? __ldg(sum_xq + (static_cast<std::uint64_t>(m0 + tid) * num_groups) + grp)
                : 0;
      }
    }
  };

  float facc[kMt][kNt][4];
  int iacc[kMt][kNt][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        facc[mt][nt][l] = 0.0f;
      }

#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (static_cast<std::uint32_t>(s) < steps) {
      issue_loads(static_cast<std::uint32_t>(s), s);
    } else {
      CpAsyncCommit();
    }
  }

  const std::uint32_t shift = (q & 1U) * 4U;

  for (std::uint32_t st = 0U; st < steps; ++st) {
    CpAsyncWait<kStages - 2>();
    __syncthreads();
    const std::uint32_t nxt_st = st + static_cast<std::uint32_t>(kStages - 1);
    if (nxt_st < steps) {
      issue_loads(nxt_st, static_cast<int>(nxt_st % static_cast<std::uint32_t>(kStages)));
    } else {
      CpAsyncCommit();
    }

    if ((st & 3U) == 0U) {
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
          for (int l = 0; l < 4; ++l) {
            iacc[mt][nt][l] = 0;
          }
    }

    const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
    const std::uint8_t* const a_cur = as_base + (cur * kBM * kFq4MmaBK);
    const std::uint8_t* const bc_cur = bc_base + (cur * kFq4MmaBN * kFq4MmaBBytes);

#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const std::uint32_t s_c16 = ((static_cast<std::uint32_t>(kk) * 2U) + lane_c16) ^ a_swz;
      std::uint32_t af[2][4];
      LdMatrix4(af[0], a_cur + (a_row_base * kFq4MmaBK) + (s_c16 * 16U));
      std::uint32_t b_0[kNt];
      std::uint32_t b_1[kNt];
      const std::uint32_t swz_b = static_cast<std::uint32_t>(kk) ^ b_swz;
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t rb = row_b_base + (static_cast<std::uint32_t>(nt) * 8U);
        const auto* const wp =
            reinterpret_cast<const std::uint32_t*>(bc_cur + (rb * kFq4MmaBBytes) + (swz_b * 16U));
        b_0[nt] = FracQ4UnpackS8x4(wp[q >> 1U], shift);
        b_1[nt] = FracQ4UnpackS8x4(wp[2U + (q >> 1U)], shift);
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        if (mt + 1 < kMt) {
          LdMatrix4(af[(mt + 1) & 1],
                    a_cur +
                        ((a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U)) * kFq4MmaBK) +
                        (s_c16 * 16U));
        }
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          FracQ4MmaS8(iacc[mt][nt], af[mt & 1], b_0[nt], b_1[nt]);
        }
      }
    }

    if ((st & 3U) == 3U) {
      const std::uint32_t* const sb_cur = sb_base + (cur * kFq4MmaBN);
      const std::int32_t* const asum_cur = asum_base + (cur * kBM);
      float2 sg[kNt];
      float2 og[kNt];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t cl = (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
        const std::uint32_t p0 = sb_cur[cl];
        const std::uint32_t p1 = sb_cur[cl + 1U];
        sg[nt] = make_float2(__half2float(__ushort_as_half(static_cast<unsigned short>(p0))),
                             __half2float(__ushort_as_half(static_cast<unsigned short>(p1))));
        og[nt] =
            make_float2(__half2float(__ushort_as_half(static_cast<unsigned short>(p0 >> 16U))),
                        __half2float(__ushort_as_half(static_cast<unsigned short>(p1 >> 16U))));
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const std::uint32_t r0 = (wm * static_cast<std::uint32_t>(kWarpRows)) +
                                 (static_cast<std::uint32_t>(mt) * 16U) + g;
        const float sx0 = asx_base[r0];
        const float sx1 = asx_base[r0 + 8U];
        const std::int32_t sum0 = asum_cur[r0];
        const std::int32_t sum1 = asum_cur[r0 + 8U];
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          facc[mt][nt][0] = FracQ4AccumGroup(facc[mt][nt][0], sg[nt].x, og[nt].x, sx0,
                                             iacc[mt][nt][0] + (sum0 << 3), sum0);
          facc[mt][nt][1] = FracQ4AccumGroup(facc[mt][nt][1], sg[nt].y, og[nt].y, sx0,
                                             iacc[mt][nt][1] + (sum0 << 3), sum0);
          facc[mt][nt][2] = FracQ4AccumGroup(facc[mt][nt][2], sg[nt].x, og[nt].x, sx1,
                                             iacc[mt][nt][2] + (sum1 << 3), sum1);
          facc[mt][nt][3] = FracQ4AccumGroup(facc[mt][nt][3], sg[nt].y, og[nt].y, sx1,
                                             iacc[mt][nt][3] + (sum1 << 3), sum1);
        }
      }
    }
  }
  CpAsyncWait<0>();

  auto store_one = [&](std::uint32_t row_out, std::uint32_t col, float v1, float v2) {
    if (row_out >= a.rows || col >= a.outputs) return;
    float out = v1 * RowScale(a.w, a.first + col);
    if constexpr (kGlu) {
      out = Glu(a.glu, out, v2 * RowScale(a.w2, a.first2 + col), a.limit, a.up_limit);
    } else {
      if (a.c != nullptr) {
        out += a.c[(static_cast<std::uint64_t>(row_out) * a.c_stride) + col];
      }
      if (a.relu2) {
        const float p = fmaxf(out, 0.0f);
        out = p * p;
      }
    }
    a.y[(static_cast<std::uint64_t>(row_out) * a.y_stride) + col] = out;
  };

#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
    const std::uint32_t r0 = m0 + (wm * static_cast<std::uint32_t>(kWarpRows)) +
                             (static_cast<std::uint32_t>(mt) * 16U) + g;
    if constexpr (kGlu) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const std::uint32_t col =
            n0 + (wn * 16U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
        store_one(r0, col, facc[mt][nt][0], facc[mt][nt + 2][0]);
        store_one(r0, col + 1U, facc[mt][nt][1], facc[mt][nt + 2][1]);
        store_one(r0 + 8U, col, facc[mt][nt][2], facc[mt][nt + 2][2]);
        store_one(r0 + 8U, col + 1U, facc[mt][nt][3], facc[mt][nt + 2][3]);
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t col =
            n0 + (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
        store_one(r0, col, facc[mt][nt][0], 0.0f);
        store_one(r0, col + 1U, facc[mt][nt][1], 0.0f);
        store_one(r0 + 8U, col, facc[mt][nt][2], 0.0f);
        store_one(r0 + 8U, col + 1U, facc[mt][nt][3], 0.0f);
      }
    }
  }
#else
  (void)a;
  (void)x_packed_bytes;
  (void)sum_xq;
  (void)sx_in;
  (void)l2_group;
#endif
}

// Vectorized F32 SMEM-staged decode/verify kernels for W4A16 fractional_q4
// (i8_inputs == false, fractional_offset == true, group == 256, rows <= 16),
// e.g. Muse 1.5 int4-drafter. Padded 8x36 SMEM layout gives bank-conflict-free
// LDS.128 float4 activation reads across all 8 sub-warp lanes with 128-byte
// coalesced uint4 weight loads and 0.0F bit-for-bit row invariance.
bool FracQ4G256W4A16F32Fits(const Operand& w) {
  return w.bits == 4U && w.group == 256U && (w.scale_type & kAffineScaleElement) == 1U &&
         (w.scale_type & kAffineZeroPoint) == 0U && (w.scale_type & kAffineF16Tiles) == 0U &&
         (w.scale_type & kAffineFractionalOffset) != 0U && (w.scale_type & kAffineI8Inputs) == 0U &&
         w.data != nullptr && w.scales != nullptr && w.biases != nullptr &&
         w.input_order == nullptr && w.k >= 256U && (w.k % 256U) == 0U &&
         ((reinterpret_cast<std::uintptr_t>(w.data) | w.row_bytes) & 7U) == 0U &&
         ((reinterpret_cast<std::uintptr_t>(w.scales) | reinterpret_cast<std::uintptr_t>(w.biases) |
           w.scale_row_bytes) &
          1U) == 0U;
}

__device__ __forceinline__ void FracQ4DotF32Word(std::uint32_t w8, float4 x0, float4 x1,
                                                 float& qdot) {
  qdot = __fmaf_rn(static_cast<float>(w8 & 15U), x0.x, qdot);
  qdot = __fmaf_rn(static_cast<float>((w8 >> 4U) & 15U), x0.y, qdot);
  qdot = __fmaf_rn(static_cast<float>((w8 >> 8U) & 15U), x0.z, qdot);
  qdot = __fmaf_rn(static_cast<float>((w8 >> 12U) & 15U), x0.w, qdot);
  qdot = __fmaf_rn(static_cast<float>((w8 >> 16U) & 15U), x1.x, qdot);
  qdot = __fmaf_rn(static_cast<float>((w8 >> 20U) & 15U), x1.y, qdot);
  qdot = __fmaf_rn(static_cast<float>((w8 >> 24U) & 15U), x1.z, qdot);
  qdot = __fmaf_rn(static_cast<float>((w8 >> 28U) & 15U), x1.w, qdot);
}

__device__ __forceinline__ float FracQ4SumF32_8(float4 x0, float4 x1) {
  return __fadd_rn(__fadd_rn(__fadd_rn(x0.x, x0.y), __fadd_rn(x0.z, x0.w)),
                   __fadd_rn(__fadd_rn(x1.x, x1.y), __fadd_rn(x1.z, x1.w)));
}

template <int kMaxRows, bool kGlu, int kSubWarps>
__global__ void __launch_bounds__(kSubWarps * 8) FracQ4G256W4A16F32VecKernel(const Args a) {
  constexpr int kThreads = kSubWarps * 8;
  __shared__ __align__(16) float sm_x[kMaxRows][8][36];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub_id = tid >> 3U;
  const std::uint32_t sub_lane = tid & 7U;
  const std::uint32_t num_groups = a.w.k >> 8U;

  const std::uint32_t out_row = (blockIdx.x * static_cast<std::uint32_t>(kSubWarps)) + sub_id;
  const bool row_active = out_row < a.outputs;
  const std::uint32_t r_w1 = row_active ? (a.first + out_row) : 0U;
  const std::uint8_t* const w1_row = a.w.data + (static_cast<std::uint64_t>(r_w1) * a.w.row_bytes);
  const auto* const s1_row = reinterpret_cast<const unsigned short*>(
      a.w.scales + (static_cast<std::uint64_t>(r_w1) * a.w.scale_row_bytes));
  const auto* const o1_row = reinterpret_cast<const unsigned short*>(
      a.w.biases + (static_cast<std::uint64_t>(r_w1) * a.w.scale_row_bytes));
  const bool w1_align16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) | a.w.row_bytes) & 15U) == 0U;

  const std::uint32_t r_w2 = (kGlu && row_active) ? (a.first2 + out_row) : 0U;
  const std::uint8_t* const w2_row =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(r_w2) * a.w2.row_bytes)) : nullptr;
  const auto* const s2_row =
      kGlu ? reinterpret_cast<const unsigned short*>(
                 a.w2.scales + (static_cast<std::uint64_t>(r_w2) * a.w2.scale_row_bytes))
           : nullptr;
  const auto* const o2_row =
      kGlu ? reinterpret_cast<const unsigned short*>(
                 a.w2.biases + (static_cast<std::uint64_t>(r_w2) * a.w2.scale_row_bytes))
           : nullptr;
  const bool w2_align16 =
      kGlu && (((reinterpret_cast<std::uintptr_t>(a.w2.data) | a.w2.row_bytes) & 15U) == 0U);

  float acc1[kMaxRows];
  float acc2[kGlu ? kMaxRows : 1];
#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) {
    acc1[r] = 0.0f;
    if constexpr (kGlu) acc2[r] = 0.0f;
  }

  const std::uint32_t sub_mask = 0xFFU << (tid & 24U);
  for (std::uint32_t g = 0U; g < num_groups; ++g) {
    for (std::uint32_t r = 0U; r < a.rows; ++r) {
      const float* const xr = a.x + (static_cast<std::uint64_t>(r) * a.x_stride) + (g << 8U);
      const bool x_align16 = (reinterpret_cast<std::uintptr_t>(xr) & 15U) == 0U;
      for (std::uint32_t i = tid; i < 64U; i += static_cast<std::uint32_t>(kThreads)) {
        const std::uint32_t seg = i >> 3U;
        const std::uint32_t off = (i & 7U) << 2U;
        float4 v;
        if (x_align16) {
          v = __ldg(reinterpret_cast<const float4*>(xr) + i);
        } else {
          const std::uint32_t base = i << 2U;
          v = make_float4(__ldg(xr + base), __ldg(xr + base + 1U), __ldg(xr + base + 2U),
                          __ldg(xr + base + 3U));
        }
        *reinterpret_cast<float4*>(&sm_x[r][seg][off]) = v;
      }
    }
    __syncthreads();

    if (row_active) {
      const uint4 w1 = LoadFracQ4U4(
          w1_row + (static_cast<std::uint64_t>(g) << 7U) + (sub_lane << 4U), w1_align16);
      const float sg1 = __half2float(__ushort_as_half(__ldg(s1_row + g)));
      const float og1 = __half2float(__ushort_as_half(__ldg(o1_row + g)));
      uint4 w2 = make_uint4(0U, 0U, 0U, 0U);
      float sg2 = 0.0f;
      float og2 = 0.0f;
      if constexpr (kGlu) {
        w2 = LoadFracQ4U4(w2_row + (static_cast<std::uint64_t>(g) << 7U) + (sub_lane << 4U),
                          w2_align16);
        sg2 = __half2float(__ushort_as_half(__ldg(s2_row + g)));
        og2 = __half2float(__ushort_as_half(__ldg(o2_row + g)));
      }
#pragma unroll
      for (int r = 0; r < kMaxRows; ++r) {
        if (static_cast<std::uint32_t>(r) < a.rows) {
          const auto* const xp = reinterpret_cast<const float4*>(&sm_x[r][sub_lane][0]);
          const float4 x0 = xp[0];
          const float4 x1 = xp[1];
          const float4 x2 = xp[2];
          const float4 x3 = xp[3];
          const float4 x4 = xp[4];
          const float4 x5 = xp[5];
          const float4 x6 = xp[6];
          const float4 x7 = xp[7];
          float xs = __fadd_rn(__fadd_rn(FracQ4SumF32_8(x0, x1), FracQ4SumF32_8(x2, x3)),
                               __fadd_rn(FracQ4SumF32_8(x4, x5), FracQ4SumF32_8(x6, x7)));
          float d1 = 0.0f;
          FracQ4DotF32Word(w1.x, x0, x1, d1);
          FracQ4DotF32Word(w1.y, x2, x3, d1);
          FracQ4DotF32Word(w1.z, x4, x5, d1);
          FracQ4DotF32Word(w1.w, x6, x7, d1);
          d1 = __fadd_rn(d1, __shfl_down_sync(sub_mask, d1, 4, 8));
          d1 = __fadd_rn(d1, __shfl_down_sync(sub_mask, d1, 2, 8));
          d1 = __fadd_rn(d1, __shfl_down_sync(sub_mask, d1, 1, 8));
          xs = __fadd_rn(xs, __shfl_down_sync(sub_mask, xs, 4, 8));
          xs = __fadd_rn(xs, __shfl_down_sync(sub_mask, xs, 2, 8));
          xs = __fadd_rn(xs, __shfl_down_sync(sub_mask, xs, 1, 8));
          if (sub_lane == 0U) {
            acc1[r] = __fmaf_rn(sg1, __fmaf_rn(og1, xs, d1), acc1[r]);
          }
          if constexpr (kGlu) {
            float d2 = 0.0f;
            FracQ4DotF32Word(w2.x, x0, x1, d2);
            FracQ4DotF32Word(w2.y, x2, x3, d2);
            FracQ4DotF32Word(w2.z, x4, x5, d2);
            FracQ4DotF32Word(w2.w, x6, x7, d2);
            d2 = __fadd_rn(d2, __shfl_down_sync(sub_mask, d2, 4, 8));
            d2 = __fadd_rn(d2, __shfl_down_sync(sub_mask, d2, 2, 8));
            d2 = __fadd_rn(d2, __shfl_down_sync(sub_mask, d2, 1, 8));
            if (sub_lane == 0U) {
              acc2[r] = __fmaf_rn(sg2, __fmaf_rn(og2, xs, d2), acc2[r]);
            }
          }
        }
      }
    }
    if (g + 1U < num_groups) __syncthreads();
  }

  if (row_active && sub_lane == 0U) {
    const float rs1 = RowScale(a.w, r_w1);
    const float rs2 = kGlu ? RowScale(a.w2, r_w2) : 1.0f;
#pragma unroll
    for (int r = 0; r < kMaxRows; ++r) {
      if (static_cast<std::uint32_t>(r) < a.rows) {
        float v = acc1[r] * rs1;
        if constexpr (kGlu) {
          v = Glu(a.glu, v, acc2[r] * rs2, a.limit, a.up_limit);
        } else {
          if (a.c != nullptr) {
            v += a.c[(static_cast<std::uint64_t>(r) * a.c_stride) + out_row];
          }
          if (a.relu2) {
            const float p = fmaxf(v, 0.0f);
            v = p * p;
          }
        }
        a.y[(static_cast<std::uint64_t>(r) * a.y_stride) + out_row] = v;
      }
    }
  }
}

template <int kMaxRows>
__global__ void __launch_bounds__(128) FracQ4G256W4A16F32VecMultiKernel(const MultiArgs ma) {
  constexpr int kSubWarps = 16;
  constexpr int kThreads = 128;
  __shared__ __align__(16) float sm_x[kMaxRows][8][36];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub_id = tid >> 3U;
  const std::uint32_t sub_lane = tid & 7U;
  const std::uint32_t num_groups = ma.w[0].k >> 8U;

  const std::uint32_t v_out = (blockIdx.x * static_cast<std::uint32_t>(kSubWarps)) + sub_id;
  std::uint32_t proj = ma.num_projs;
  std::uint32_t local_out = 0U;
  std::uint32_t base_out = 0U;
#pragma unroll
  for (std::uint32_t p = 0U; p < kMaxMultiProjs; ++p) {
    if (p < ma.num_projs) {
      const std::uint32_t n = ma.outputs[p];
      if (v_out >= base_out && v_out < base_out + n) {
        proj = p;
        local_out = v_out - base_out;
      }
      base_out += n;
    }
  }
  const bool row_active = proj < ma.num_projs;
  const Operand w = row_active ? ma.w[proj] : ma.w[0];
  const std::uint32_t r_w = row_active ? (ma.first[proj] + local_out) : 0U;
  const std::uint8_t* const w_row = w.data + (static_cast<std::uint64_t>(r_w) * w.row_bytes);
  const auto* const s_row = reinterpret_cast<const unsigned short*>(
      w.scales + (static_cast<std::uint64_t>(r_w) * w.scale_row_bytes));
  const auto* const o_row = reinterpret_cast<const unsigned short*>(
      w.biases + (static_cast<std::uint64_t>(r_w) * w.scale_row_bytes));
  const bool w_align16 = ((reinterpret_cast<std::uintptr_t>(w.data) | w.row_bytes) & 15U) == 0U;

  float acc[kMaxRows];
#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) acc[r] = 0.0f;

  const std::uint32_t sub_mask = 0xFFU << (tid & 24U);
  for (std::uint32_t g = 0U; g < num_groups; ++g) {
    for (std::uint32_t r = 0U; r < ma.rows; ++r) {
      const float* const xr = ma.x + (static_cast<std::uint64_t>(r) * ma.x_stride) + (g << 8U);
      const bool x_align16 = (reinterpret_cast<std::uintptr_t>(xr) & 15U) == 0U;
      for (std::uint32_t i = tid; i < 64U; i += static_cast<std::uint32_t>(kThreads)) {
        const std::uint32_t seg = i >> 3U;
        const std::uint32_t off = (i & 7U) << 2U;
        float4 v;
        if (x_align16) {
          v = __ldg(reinterpret_cast<const float4*>(xr) + i);
        } else {
          const std::uint32_t base = i << 2U;
          v = make_float4(__ldg(xr + base), __ldg(xr + base + 1U), __ldg(xr + base + 2U),
                          __ldg(xr + base + 3U));
        }
        *reinterpret_cast<float4*>(&sm_x[r][seg][off]) = v;
      }
    }
    __syncthreads();

    if (row_active) {
      const uint4 wv =
          LoadFracQ4U4(w_row + (static_cast<std::uint64_t>(g) << 7U) + (sub_lane << 4U), w_align16);
      const float sg = __half2float(__ushort_as_half(__ldg(s_row + g)));
      const float og = __half2float(__ushort_as_half(__ldg(o_row + g)));
#pragma unroll
      for (int r = 0; r < kMaxRows; ++r) {
        if (static_cast<std::uint32_t>(r) < ma.rows) {
          const auto* const xp = reinterpret_cast<const float4*>(&sm_x[r][sub_lane][0]);
          const float4 x0 = xp[0];
          const float4 x1 = xp[1];
          const float4 x2 = xp[2];
          const float4 x3 = xp[3];
          const float4 x4 = xp[4];
          const float4 x5 = xp[5];
          const float4 x6 = xp[6];
          const float4 x7 = xp[7];
          float xs = __fadd_rn(__fadd_rn(FracQ4SumF32_8(x0, x1), FracQ4SumF32_8(x2, x3)),
                               __fadd_rn(FracQ4SumF32_8(x4, x5), FracQ4SumF32_8(x6, x7)));
          float d = 0.0f;
          FracQ4DotF32Word(wv.x, x0, x1, d);
          FracQ4DotF32Word(wv.y, x2, x3, d);
          FracQ4DotF32Word(wv.z, x4, x5, d);
          FracQ4DotF32Word(wv.w, x6, x7, d);
          d = __fadd_rn(d, __shfl_down_sync(sub_mask, d, 4, 8));
          d = __fadd_rn(d, __shfl_down_sync(sub_mask, d, 2, 8));
          d = __fadd_rn(d, __shfl_down_sync(sub_mask, d, 1, 8));
          xs = __fadd_rn(xs, __shfl_down_sync(sub_mask, xs, 4, 8));
          xs = __fadd_rn(xs, __shfl_down_sync(sub_mask, xs, 2, 8));
          xs = __fadd_rn(xs, __shfl_down_sync(sub_mask, xs, 1, 8));
          if (sub_lane == 0U) {
            acc[r] = __fmaf_rn(sg, __fmaf_rn(og, xs, d), acc[r]);
          }
        }
      }
    }
    if (g + 1U < num_groups) __syncthreads();
  }

  if (row_active && sub_lane == 0U) {
    const float rs = RowScale(w, r_w);
    float* const y_dst = ma.y[proj];
    const std::uint64_t y_str = ma.y_stride[proj];
#pragma unroll
    for (int r = 0; r < kMaxRows; ++r) {
      if (static_cast<std::uint32_t>(r) < ma.rows) {
        y_dst[(static_cast<std::uint64_t>(r) * y_str) + local_out] = acc[r] * rs;
      }
    }
  }
}

template <bool kGlu>
Status LaunchFracQ4G256W4A16F32Impl(const Args& a, Stream stream) {
  auto* const s = static_cast<cudaStream_t>(stream);
  const bool small_n = a.outputs <= 1024U;
  const auto launch_vec = [&]<int kMaxR>() -> Status {
    if (small_n) {
      FracQ4G256W4A16F32VecKernel<kMaxR, kGlu, 4><<<Blocks(a.outputs, 4U), 32U, 0U, s>>>(a);
    } else {
      FracQ4G256W4A16F32VecKernel<kMaxR, kGlu, 16><<<Blocks(a.outputs, 16U), 128U, 0U, s>>>(a);
    }
    return Launched(kGlu ? "llmp.decode.frac_q4_w4a16_vec_glu" : "llmp.decode.frac_q4_w4a16_vec");
  };
  if (a.rows == 1U) return launch_vec.template operator()<1>();
  if (a.rows == 2U) return launch_vec.template operator()<2>();
  if (a.rows <= 4U) return launch_vec.template operator()<4>();
  if (a.rows <= 8U) return launch_vec.template operator()<8>();
  return launch_vec.template operator()<16>();
}

bool TryLaunchFracQ4G256W4A16F32Multi(const MultiArgs& a, Stream stream) {
  if (a.num_projs < 2U || a.num_projs > kMaxMultiProjs || a.permuted || a.rows == 0U ||
      a.rows > kMaxVectorRows || a.x == nullptr) {
    return false;
  }
  const std::uint32_t k = a.w[0].k;
  std::uint32_t total_outputs = 0U;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    if (!FracQ4G256W4A16F32Fits(a.w[i]) || a.w[i].k != k || a.outputs[i] == 0U ||
        a.y[i] == nullptr) {
      return false;
    }
    total_outputs += a.outputs[i];
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  const std::uint32_t grid = Blocks(total_outputs, 16U);
  if (a.rows == 1U) {
    FracQ4G256W4A16F32VecMultiKernel<1><<<grid, 128U, 0U, s>>>(a);
  } else if (a.rows == 2U) {
    FracQ4G256W4A16F32VecMultiKernel<2><<<grid, 128U, 0U, s>>>(a);
  } else if (a.rows <= 4U) {
    FracQ4G256W4A16F32VecMultiKernel<4><<<grid, 128U, 0U, s>>>(a);
  } else if (a.rows <= 8U) {
    FracQ4G256W4A16F32VecMultiKernel<8><<<grid, 128U, 0U, s>>>(a);
  } else {
    FracQ4G256W4A16F32VecMultiKernel<16><<<grid, 128U, 0U, s>>>(a);
  }
  return true;
}

// Single-launch in-CTA SMEM W4A8 GEMV (32 8-lane sub-warps = 32 output rows per
// 256-thread CTA) for wide single-row standalone projections up to 64M weights
// (e.g. Muse 1.5 q_proj, o_proj), avoiding a separate QuantizeFracQ4G256A8Kernel
// launch while streaming 128-byte uint4 weight groups and matching
// FracQ4AccumGroup bit-for-bit.
__global__ void __launch_bounds__(256) FracQ4G256W4A8GemvKernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  extern __shared__ __align__(16) std::uint8_t frac_smem[];
  const std::uint32_t k = a.w.k;
  const std::uint32_t num_groups = k >> 8U;
  const std::uint32_t k_i32 = k >> 2U;
  auto* const x_packed = reinterpret_cast<std::int32_t*>(frac_smem);
  auto* const sum_x_q = reinterpret_cast<std::int32_t*>(x_packed + k_i32);
  __shared__ float s_reduce[8];
  __shared__ std::uint32_t s_bad[8];
  __shared__ float s_x_scale;
  __shared__ std::uint32_t s_row_bad;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t warp = tid >> 5U;
  const bool x_align16 = (reinterpret_cast<std::uintptr_t>(a.x) & 15U) == 0U;

  float local_max = 0.0f;
  bool local_bad = false;
  if (x_align16) {
    const auto* const x4 = reinterpret_cast<const float4*>(a.x);
    for (std::uint32_t i = tid; i < k_i32; i += 256U) {
      const float4 v = __ldg(x4 + i);
      local_bad = local_bad || !(v.x == v.x && v.y == v.y && v.z == v.z && v.w == v.w) ||
                  isinf(v.x) || isinf(v.y) || isinf(v.z) || isinf(v.w);
      local_max =
          fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
  } else {
    for (std::uint32_t i = tid; i < k; i += 256U) {
      const float v = __ldg(a.x + i);
      local_bad = local_bad || !(v == v) || isinf(v);
      local_max = fmaxf(local_max, fabsf(v));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, off));
  }
  const std::uint32_t wbad = __ballot_sync(0xFFFFFFFFU, local_bad);
  if (lane == 0U) {
    s_reduce[warp] = local_max;
    s_bad[warp] = wbad;
  }
  __syncthreads();
  if (warp == 0U) {
    float v = (lane < 8U) ? s_reduce[lane] : 0.0f;
    std::uint32_t b = (lane < 8U) ? s_bad[lane] : 0U;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, off));
      b |= __shfl_xor_sync(0xFFFFFFFFU, b, off);
    }
    if (lane == 0U) {
      if (b != 0U) {
        s_x_scale = __uint_as_float((0x7FU << 24U) | (0xC0U << 16U));
        s_row_bad = 1U;
      } else {
        const float raw_s = fmaxf(v / 127.0f, ldexpf(1.0f, -24));
        s_x_scale = __half2float(__float2half_rn(raw_s));
        s_row_bad = 0U;
      }
    }
  }
  __syncthreads();
  const float sx = s_x_scale;
  const bool row_bad = s_row_bad != 0U;

  for (std::uint32_t g = warp; g < num_groups; g += 8U) {
    std::int32_t gsum = 0;
    const std::uint32_t xi = (g << 8U) + (lane << 3U);
    std::uint32_t even_u = 0U;
    std::uint32_t odd_u = 0U;
    if (!row_bad) {
      float vals[8];
      if (x_align16) {
        const float4 v0 = __ldg(reinterpret_cast<const float4*>(a.x + xi));
        const float4 v1 = __ldg(reinterpret_cast<const float4*>(a.x + xi + 4U));
        vals[0] = v0.x;
        vals[1] = v0.y;
        vals[2] = v0.z;
        vals[3] = v0.w;
        vals[4] = v1.x;
        vals[5] = v1.y;
        vals[6] = v1.z;
        vals[7] = v1.w;
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) vals[j] = __ldg(a.x + xi + static_cast<std::uint32_t>(j));
      }
      int q[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float qf = sx > 0.0f ? rintf(vals[j] / sx) : 0.0f;
        const int qi = max(-127, min(127, static_cast<int>(qf)));
        q[j] = qi;
        gsum += qi;
      }
      even_u = (static_cast<std::uint32_t>(q[0] & 0xFF)) |
               (static_cast<std::uint32_t>(q[2] & 0xFF) << 8U) |
               (static_cast<std::uint32_t>(q[4] & 0xFF) << 16U) |
               (static_cast<std::uint32_t>(q[6] & 0xFF) << 24U);
      odd_u = (static_cast<std::uint32_t>(q[1] & 0xFF)) |
              (static_cast<std::uint32_t>(q[3] & 0xFF) << 8U) |
              (static_cast<std::uint32_t>(q[5] & 0xFF) << 16U) |
              (static_cast<std::uint32_t>(q[7] & 0xFF) << 24U);
    }
    *reinterpret_cast<int2*>(x_packed + (g << 6U) + (lane << 1U)) =
        make_int2(static_cast<int>(even_u), static_cast<int>(odd_u));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      gsum += __shfl_xor_sync(0xFFFFFFFFU, gsum, off);
    }
    if (lane == 0U) sum_x_q[g] = gsum;
  }
  __syncthreads();

  const std::uint32_t sub_id = tid >> 3U;
  const std::uint32_t sub_lane = tid & 7U;
  const std::uint32_t sub_mask = 0xFFU << (tid & 24U);
  const std::uint32_t row_out = (blockIdx.x * 32U) + sub_id;
  if (row_out >= a.outputs) return;
  const std::uint32_t r = a.first + row_out;
  const std::uint8_t* const w_row = a.w.data + (static_cast<std::uint64_t>(r) * a.w.row_bytes);
  const auto* const s_row = reinterpret_cast<const unsigned short*>(
      a.w.scales + (static_cast<std::uint64_t>(r) * a.w.scale_row_bytes));
  const auto* const o_row = reinterpret_cast<const unsigned short*>(
      a.w.biases + (static_cast<std::uint64_t>(r) * a.w.scale_row_bytes));
  const bool w_align16 = ((reinterpret_cast<std::uintptr_t>(a.w.data) | a.w.row_bytes) & 15U) == 0U;
  float acc = 0.0f;
  for (std::uint32_t g = 0U; g < num_groups; ++g) {
    const uint4 wv =
        LoadFracQ4U4(w_row + (static_cast<std::uint64_t>(g) << 7U) + (sub_lane << 4U), w_align16);
    const auto* const xpr =
        reinterpret_cast<const std::uint32_t*>(x_packed) + (g << 6U) + (sub_lane << 3U);
    const uint4 xp0 = *reinterpret_cast<const uint4*>(xpr);
    const uint4 xp1 = *reinterpret_cast<const uint4*>(xpr + 4U);
    std::int32_t dot = FracQ4Dp4a32(wv, xp0, xp1);
    dot += __shfl_down_sync(sub_mask, dot, 4, 8);
    dot += __shfl_down_sync(sub_mask, dot, 2, 8);
    dot += __shfl_down_sync(sub_mask, dot, 1, 8);
    if (sub_lane == 0U) {
      const float sg = __half2float(__ushort_as_half(__ldg(s_row + g)));
      const float og = __half2float(__ushort_as_half(__ldg(o_row + g)));
      acc = FracQ4AccumGroup(acc, sg, og, sx, dot, sum_x_q[g]);
    }
  }
  if (sub_lane == 0U) {
    float v = acc * RowScale(a.w, r);
    if (a.c != nullptr) v += a.c[row_out];
    if (a.relu2) {
      const float p = fmaxf(v, 0.0f);
      v = p * p;
    }
    a.y[row_out] = v;
  }
#else
  (void)a;
#endif
}

// 16-way K-split W4A8 kernel (256 threads = 2 output rows * 16 8-lane K-subwarps
// per CTA) for narrow standalone projections (outputs <= 512, k <= 16384,
// rows = 1..16, e.g. Muse 1.5 kv_proj N=256 during decode and DFlash-2 verify).
// Each group term is staged as (sg * sx, og * sum_xq + dot) and reduced in
// g = 0 .. num_groups - 1 order with __fmaf_rn so output is 0.0F bit-exact with
// FracQ4G256W4A8VecKernel, FracQ4G256W4A8GemvKernel, and FracQ4G256W4A8MmaKernel.
template <int kMaxRows>
__global__ void __launch_bounds__(256)
    FracQ4G256W4A8SplitKKernel(const Args a, const std::int32_t* __restrict__ x_packed,
                               const std::int32_t* __restrict__ sum_xq,
                               const float* __restrict__ sx_in) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  __shared__ float2 sm_terms[2][kMaxRows][64];
  __shared__ float sm_sx[kMaxRows];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub_lane = tid & 7U;
  const std::uint32_t k_sub = (tid >> 3U) & 15U;
  const std::uint32_t out_slot = tid >> 7U;
  const std::uint32_t sub_mask = 0xFFU << (tid & 24U);
  const std::uint32_t k = a.w.k;
  const std::uint32_t num_groups = k >> 8U;
  const std::uint32_t k_i32 = k >> 2U;

  if (tid < a.rows) {
    sm_sx[tid] = __ldg(sx_in + tid);
  }
  __syncthreads();

  const std::uint32_t out_row = (blockIdx.x * 2U) + out_slot;
  if (out_row < a.outputs) {
    const std::uint32_t r_w = a.first + out_row;
    const std::uint8_t* const w_row = a.w.data + (static_cast<std::uint64_t>(r_w) * a.w.row_bytes);
    const auto* const s_row = reinterpret_cast<const unsigned short*>(
        a.w.scales + (static_cast<std::uint64_t>(r_w) * a.w.scale_row_bytes));
    const auto* const o_row = reinterpret_cast<const unsigned short*>(
        a.w.biases + (static_cast<std::uint64_t>(r_w) * a.w.scale_row_bytes));
    const bool w_align16 =
        ((reinterpret_cast<std::uintptr_t>(a.w.data) | a.w.row_bytes) & 15U) == 0U;

    for (std::uint32_t g = k_sub; g < num_groups; g += 16U) {
      const uint4 wv =
          LoadFracQ4U4(w_row + (static_cast<std::uint64_t>(g) << 7U) + (sub_lane << 4U), w_align16);
      const float sg = __half2float(__ushort_as_half(__ldg(s_row + g)));
      const float og = __half2float(__ushort_as_half(__ldg(o_row + g)));
#pragma unroll
      for (int r = 0; r < kMaxRows; ++r) {
        if (static_cast<std::uint32_t>(r) < a.rows) {
          const auto* const xpr = reinterpret_cast<const std::uint32_t*>(
              x_packed + (static_cast<std::uint64_t>(r) * k_i32) + (g << 6U) + (sub_lane << 3U));
          const uint4 xp0 = __ldg(reinterpret_cast<const uint4*>(xpr));
          const uint4 xp1 = __ldg(reinterpret_cast<const uint4*>(xpr + 4U));
          std::int32_t d = FracQ4Dp4a32(wv, xp0, xp1);
          d += __shfl_down_sync(sub_mask, d, 4, 8);
          d += __shfl_down_sync(sub_mask, d, 2, 8);
          d += __shfl_down_sync(sub_mask, d, 1, 8);
          if (sub_lane == 0U) {
            const std::int32_t sum_r =
                __ldg(sum_xq + (static_cast<std::uint64_t>(r) * num_groups) + g);
            const float scale = __fmul_rn(sg, sm_sx[r]);
            const float term = __fmaf_rn(og, __int2float_rn(sum_r), __int2float_rn(d));
            sm_terms[out_slot][r][g] = make_float2(scale, term);
          }
        }
      }
    }
  }
  __syncthreads();

  if (tid < (2U * a.rows)) {
    const std::uint32_t red_slot = tid / a.rows;
    const std::uint32_t red_r = tid % a.rows;
    const std::uint32_t red_out = (blockIdx.x * 2U) + red_slot;
    if (red_out < a.outputs) {
      float acc = 0.0f;
      for (std::uint32_t g = 0U; g < num_groups; ++g) {
        const float2 t = sm_terms[red_slot][red_r][g];
        acc = __fmaf_rn(t.x, t.y, acc);
      }
      float v = acc * RowScale(a.w, a.first + red_out);
      if (a.c != nullptr) {
        v += a.c[(static_cast<std::uint64_t>(red_r) * a.c_stride) + red_out];
      }
      if (a.relu2) {
        const float p = fmaxf(v, 0.0f);
        v = p * p;
      }
      a.y[(static_cast<std::uint64_t>(red_r) * a.y_stride) + red_out] = v;
    }
  }
#else
  (void)a;
  (void)x_packed;
  (void)sum_xq;
  (void)sx_in;
#endif
}

template <bool kGlu>
Status LaunchFracQ4G256W4A8Impl(const Args& a, Stream stream) {
  if (!FracQ4G256W4A8Fits(a.w) || a.rows == 0U || a.outputs == 0U || a.x == nullptr ||
      a.y == nullptr || a.x_bf16 != nullptr || a.y_bf16 != nullptr || a.order != nullptr ||
      !AffineDeviceHas(execution::kDp4a)) {
    return std::unexpected("frac_q4_w4a8: unsupported operand or device");
  }
  if constexpr (kGlu) {
    if (!FracQ4G256W4A8Fits(a.w2) || a.w2.k != a.w.k || (a.x2 != nullptr && a.x2 != a.x) ||
        a.order2 != nullptr) {
      return std::unexpected("frac_q4_w4a8_glu: mismatched gate/up operands");
    }
  }

  auto* const s = static_cast<cudaStream_t>(stream);
  const std::uint64_t need = FracQ4W4A8ScratchBytes(a.w.k, a.rows);
  const bool has_scratch = a.prepared != nullptr && a.prepared_bytes >= need &&
                           (reinterpret_cast<std::uintptr_t>(a.prepared) & 15U) == 0U;
  if constexpr (!kGlu) {
    if (a.rows == 1U && (a.outputs > 512U || !has_scratch) && a.w.k <= 32768U &&
        (static_cast<std::uint64_t>(a.outputs) * a.w.k <= (64ULL << 20U))) {
      const std::size_t smem_bytes =
          static_cast<std::size_t>(a.w.k) + ((static_cast<std::size_t>(a.w.k) >> 8U) * 4U);
      FracQ4G256W4A8GemvKernel<<<Blocks(a.outputs, 32U), 256U, smem_bytes, s>>>(a);
      return Launched("llmp.decode.frac_q4_w4a8_gemv");
    }
  }
  const bool use_mma = has_scratch && AffineDeviceHas(execution::kBf16Mma | execution::kInt8Mma) &&
                       a.rows > kMaxVectorRows;
  const bool small_n = a.outputs <= 1024U;
  const bool prequant = has_scratch;

  std::int32_t* x_packed = nullptr;
  std::int32_t* sum_xq = nullptr;
  float* sx = nullptr;
  if (prequant) {
    auto* const base = static_cast<std::uint8_t*>(a.prepared);
    const std::uint64_t xp_bytes = AffinePreparedAlign(static_cast<std::uint64_t>(a.rows) * a.w.k);
    const std::uint64_t sum_bytes =
        AffinePreparedAlign(static_cast<std::uint64_t>(a.rows) * (a.w.k / 256U) * 4U);
    x_packed = reinterpret_cast<std::int32_t*>(base);
    sum_xq = reinterpret_cast<std::int32_t*>(base + xp_bytes);
    sx = reinterpret_cast<float*>(base + xp_bytes + sum_bytes);
    const std::uint32_t q_grid = std::min<std::uint32_t>(a.rows, 65535U);
    QuantizeFracQ4G256A8Kernel<<<q_grid, 256U, 0U, s>>>(a.x, a.x_stride, a.rows, a.w.k, x_packed,
                                                        sum_xq, sx);
  }

  if (use_mma) {
    const auto* const xp_u8 = reinterpret_cast<const std::uint8_t*>(x_packed);
    const AffineDevice dev = AffineDeviceOf();
    const auto launch_mma = [&]<int kBM, int kStages>() -> Status {
      constexpr std::uint32_t kSmem = FracQ4MmaSharedBytes<kBM, kStages>();
      constexpr std::uint32_t kThreads = 256U;
      constexpr std::uint32_t kTileOut = kGlu ? (kFq4MmaBN / 2U) : kFq4MmaBN;
      const dim3 grid(Blocks(a.outputs, kTileOut), Blocks(a.rows, kBM));
      const std::uint32_t l2_group = AffineDensePipeL2Group(grid.y, kBM, a.w.k, dev);
      FracQ4G256W4A8MmaKernel<kBM, kStages, kGlu>
          <<<grid, kThreads, kSmem, s>>>(a, xp_u8, sum_xq, sx, l2_group);
      return Launched(kGlu ? "llmp.decode.frac_q4_w4a8_mma_glu" : "llmp.decode.frac_q4_w4a8_mma");
    };
    if (a.rows <= 48U) return launch_mma.template operator()<32, 3>();
    if (a.rows <= 256U) return launch_mma.template operator()<64, 3>();
    return launch_mma.template operator()<128, 3>();
  }

  if (a.rows > 16U) {
    // Fallback without scratch or SM80+ MMA: chunk in 16-row slices through VecKernel.
    for (std::uint32_t r0 = 0U; r0 < a.rows; r0 += 16U) {
      Args slice = a;
      slice.rows = std::min<std::uint32_t>(16U, a.rows - r0);
      slice.x = a.x + (static_cast<std::uint64_t>(r0) * a.x_stride);
      slice.y = a.y + (static_cast<std::uint64_t>(r0) * a.y_stride);
      if (a.c != nullptr) slice.c = a.c + (static_cast<std::uint64_t>(r0) * a.c_stride);
      const std::int32_t* const sl_xp =
          prequant ? (x_packed + (static_cast<std::uint64_t>(r0) * (a.w.k / 4U))) : nullptr;
      const std::int32_t* const sl_sum =
          prequant ? (sum_xq + (static_cast<std::uint64_t>(r0) * (a.w.k / 256U))) : nullptr;
      const float* const sl_sx = prequant ? (sx + r0) : nullptr;
      FracQ4G256W4A8VecKernel<16, kGlu, 16>
          <<<Blocks(slice.outputs, 16U), 128U, 0U, s>>>(slice, sl_xp, sl_sum, sl_sx);
    }
    return Launched(kGlu ? "llmp.decode.frac_q4_w4a8_vec_glu" : "llmp.decode.frac_q4_w4a8_vec");
  }

  if constexpr (!kGlu) {
    if (prequant && a.outputs <= 512U && a.w.k <= 16384U) {
      const std::uint32_t grid = Blocks(a.outputs, 2U);
      if (a.rows == 1U) {
        FracQ4G256W4A8SplitKKernel<1><<<grid, 256U, 0U, s>>>(a, x_packed, sum_xq, sx);
      } else if (a.rows == 2U) {
        FracQ4G256W4A8SplitKKernel<2><<<grid, 256U, 0U, s>>>(a, x_packed, sum_xq, sx);
      } else if (a.rows <= 4U) {
        FracQ4G256W4A8SplitKKernel<4><<<grid, 256U, 0U, s>>>(a, x_packed, sum_xq, sx);
      } else if (a.rows <= 8U) {
        FracQ4G256W4A8SplitKKernel<8><<<grid, 256U, 0U, s>>>(a, x_packed, sum_xq, sx);
      } else {
        FracQ4G256W4A8SplitKKernel<16><<<grid, 256U, 0U, s>>>(a, x_packed, sum_xq, sx);
      }
      return Launched("llmp.decode.frac_q4_w4a8_splitk");
    }
  }

  const auto launch_vec = [&]<int kMaxR>() -> Status {
    if (small_n) {
      FracQ4G256W4A8VecKernel<kMaxR, kGlu, 4>
          <<<Blocks(a.outputs, 4U), 32U, 0U, s>>>(a, x_packed, sum_xq, sx);
    } else {
      FracQ4G256W4A8VecKernel<kMaxR, kGlu, 16>
          <<<Blocks(a.outputs, 16U), 128U, 0U, s>>>(a, x_packed, sum_xq, sx);
    }
    return Launched(kGlu ? "llmp.decode.frac_q4_w4a8_vec_glu" : "llmp.decode.frac_q4_w4a8_vec");
  };
  if (a.rows == 1U) return launch_vec.template operator()<1>();
  if (a.rows == 2U) return launch_vec.template operator()<2>();
  if (a.rows <= 4U) return launch_vec.template operator()<4>();
  if (a.rows <= 8U) return launch_vec.template operator()<8>();
  return launch_vec.template operator()<16>();
}

bool TryLaunchFracQ4G256W4A8Multi(const MultiArgs& a, Stream stream) {
  if (a.num_projs < 2U || a.num_projs > kMaxMultiProjs || a.permuted || a.rows == 0U ||
      a.rows > kMaxVectorRows || a.x == nullptr || !AffineDeviceHas(execution::kDp4a)) {
    return false;
  }
  const std::uint32_t k = a.w[0].k;
  const std::uint64_t need = FracQ4W4A8ScratchBytes(k, a.rows);
  if (a.prepared == nullptr || a.prepared_bytes < need ||
      (reinterpret_cast<std::uintptr_t>(a.prepared) & 15U) != 0U) {
    return false;
  }
  std::uint32_t total_outputs = 0U;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    if (!FracQ4G256W4A8Fits(a.w[i]) || a.w[i].k != k || a.outputs[i] == 0U || a.y[i] == nullptr) {
      return false;
    }
    total_outputs += a.outputs[i];
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  auto* const base = static_cast<std::uint8_t*>(a.prepared);
  const std::uint64_t xp_bytes = AffinePreparedAlign(static_cast<std::uint64_t>(a.rows) * k);
  const std::uint64_t sum_bytes =
      AffinePreparedAlign(static_cast<std::uint64_t>(a.rows) * (k / 256U) * 4U);
  auto* const x_packed = reinterpret_cast<std::int32_t*>(base);
  auto* const sum_xq = reinterpret_cast<std::int32_t*>(base + xp_bytes);
  auto* const sx = reinterpret_cast<float*>(base + xp_bytes + sum_bytes);
  QuantizeFracQ4G256A8Kernel<<<a.rows, 256U, 0U, s>>>(a.x, a.x_stride, a.rows, k, x_packed, sum_xq,
                                                      sx);

  const std::uint32_t grid = Blocks(total_outputs, 16U);
  if (a.rows == 1U) {
    FracQ4G256W4A8VecMultiKernel<1><<<grid, 128U, 0U, s>>>(a, x_packed, sum_xq, sx);
  } else if (a.rows == 2U) {
    FracQ4G256W4A8VecMultiKernel<2><<<grid, 128U, 0U, s>>>(a, x_packed, sum_xq, sx);
  } else if (a.rows <= 4U) {
    FracQ4G256W4A8VecMultiKernel<4><<<grid, 128U, 0U, s>>>(a, x_packed, sum_xq, sx);
  } else if (a.rows <= 8U) {
    FracQ4G256W4A8VecMultiKernel<8><<<grid, 128U, 0U, s>>>(a, x_packed, sum_xq, sx);
  } else {
    FracQ4G256W4A8VecMultiKernel<16><<<grid, 128U, 0U, s>>>(a, x_packed, sum_xq, sx);
  }
  return true;
}


__global__ void __launch_bounds__(256) GatherColumnsKernel(const GatherColumnsArgs a) {
  for (std::uint32_t t = blockIdx.y; t < a.rows; t += gridDim.y) {
    const float* x = a.x + (static_cast<std::uint64_t>(t) * a.x_stride);
    float* out = a.out + (static_cast<std::uint64_t>(t) * a.k);
    for (std::uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x; i < a.k;
         i += gridDim.x * blockDim.x) {
      const std::uint32_t c = __ldg(a.order + i);
      out[i] = c < a.k ? __ldg(x + c) : 0.0f;  // an entry past K reads 0
    }
  }
}

__global__ void __launch_bounds__(256) GatherPairsKernel(const GatherPairsArgs a) {
  const std::uint32_t e = blockIdx.y;
  // Coherent non-__ldg loads for producer-written offsets/pair_rows/pair_out/x per RE-069.
  const std::int32_t lo = a.offsets[e];
  const std::int32_t hi = a.offsets[e + 1];
  const std::uint32_t begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
  const std::uint32_t end =
      hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
  const Operand& w = a.experts[e];
  const bool valid = w.k == a.k && w.input_order != nullptr;
  for (std::uint32_t p = begin + blockIdx.x; p < end; p += gridDim.x) {
    const std::int32_t r = __ldg(a.pair_rows + p);
    const bool ok = valid && r >= 0 && static_cast<std::uint32_t>(r) < a.x_rows;
    if (threadIdx.x == 0) a.out_rows[p] = ok ? static_cast<std::int32_t>(p) : -1;
    if (!ok) continue;
    const float* x = a.x + (static_cast<std::uint64_t>(r) * a.x_stride);
    float* out = a.out + (static_cast<std::uint64_t>(p) * a.k);
    for (std::uint32_t i = threadIdx.x; i < a.k; i += blockDim.x) {
      const std::uint32_t c = __ldg(w.input_order + i);
      out[i] = c < a.k ? __ldg(x + c) : 0.0f;
    }
  }
}

__device__ __forceinline__ uint4 LoadDequantCode128(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  uint4 out;
  asm volatile("ld.global.cs.L2::256B.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
               : "l"(ptr));
  return out;
#else
  return __ldcs(reinterpret_cast<const uint4*>(ptr));
#endif
}

template <class T>
__global__ void __launch_bounds__(256)
    DequantAffine4RowsKernel(const DequantRowsArgs a, const std::uint32_t group_shift,
                             const std::uint64_t zero_row) {
  const std::uint32_t chunks = a.w.k >> 5U;  // 32 weights (16 bytes) per thread
  const std::uint32_t tx = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (tx >= chunks) return;
  const std::uint32_t g = (tx << 5U) >> group_shift;
  const std::uint8_t scale_elem = a.w.scale_type & kAffineScaleElement;
  const std::uint32_t scale_stride = (scale_elem == 3U) ? 4U : 2U;
  const bool zero_point = (a.w.scale_type & kAffineZeroPoint) != 0U;
  const bool fractional_offset = (a.w.scale_type & kAffineFractionalOffset) != 0U;
  T* const out = static_cast<T*>(a.out);
  for (std::uint32_t r = blockIdx.y; r < a.rows; r += gridDim.y) {
    const std::uint32_t row = a.first + r;
    const std::uint64_t s_row_off =
        static_cast<std::uint64_t>(row) * static_cast<std::uint64_t>(a.w.scale_row_bytes);
    const float s = AffineScalar(
        AffineScalarBits(a.w.scales + s_row_off + (static_cast<std::uint64_t>(g) * scale_stride),
                         scale_elem),
        scale_elem);
    std::int32_t z = 0;
    float b = 0.0f;
    if (zero_point) {
      if (a.w.biases == nullptr) {
        z = 8;
      } else {
        const std::uint32_t zb =
            __ldg(a.w.biases + (static_cast<std::uint64_t>(row) * zero_row) + (g >> 1U));
        z = static_cast<std::int32_t>((g & 1U) != 0U ? ((zb >> 4U) & 15U) : (zb & 15U));
      }
    } else if (a.w.biases != nullptr) {
      b = AffineScalar(
          AffineScalarBits(a.w.biases + s_row_off + (static_cast<std::uint64_t>(g) * scale_stride),
                           scale_elem),
          scale_elem);
    }
    const uint4 codes =
        LoadDequantCode128(a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes) +
                           (static_cast<std::uint64_t>(tx) << 4U));
    const std::uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
    auto* const dst = reinterpret_cast<uint4*>(out + (static_cast<std::uint64_t>(r) * a.w.k) +
                                               (static_cast<std::uint64_t>(tx) << 5U));
    const auto pack_word = [&](std::uint32_t w) -> uint4 {
      std::uint32_t p[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const std::uint32_t byte_val = (w >> (8 * i)) & 0xFFU;
        const std::uint32_t q0 = byte_val & 15U;
        const std::uint32_t q1 = byte_val >> 4U;
        const float v0 = zero_point ? (s * static_cast<float>(static_cast<std::int32_t>(q0) - z))
                                    : (fractional_offset ? (static_cast<float>(q0) + b) * s
                                                         : fmaf(s, static_cast<float>(q0), b));
        const float v1 = zero_point ? (s * static_cast<float>(static_cast<std::int32_t>(q1) - z))
                                    : (fractional_offset ? (static_cast<float>(q1) + b) * s
                                                         : fmaf(s, static_cast<float>(q1), b));
        p[i] = decode::PackPair<T>(FromFloat<T>(v0), FromFloat<T>(v1));
      }
      return make_uint4(p[0], p[1], p[2], p[3]);
    };
    dst[0] = pack_word(words[0]);
    dst[1] = pack_word(words[1]);
    dst[2] = pack_word(words[2]);
    dst[3] = pack_word(words[3]);
  }
}

__global__ void __launch_bounds__(256) DequantNvfp4GgmlBlocksKernel(const DequantRowsArgs a) {
  const std::uint32_t blocks_per_row = a.w.k / kGgmlNvfp4Block;
  const std::uint32_t bx = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (bx >= blocks_per_row) return;
  auto* const out = static_cast<__nv_bfloat16*>(a.out);
  for (std::uint32_t r = blockIdx.y; r < a.rows; r += gridDim.y) {
    const std::uint32_t row = a.first + r;
    const std::uint8_t* const blk = a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes) +
                                    (static_cast<std::uint64_t>(bx) * kGgmlNvfp4BlockBytes);
    const std::uint32_t sc = __ldg(reinterpret_cast<const std::uint32_t*>(blk));
#if defined(LLMP_PRECISION_E2M1_CVT)
    __half2 s_all[4];
    constexpr std::uint32_t kSignBits = (0x80U << 24U) | (0x80U << 16U) | (0x80U << 8U) | 0x80U;
    if ((sc & kSignBits) == 0U) {
      const __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(sc), __NV_E4M3);
      const __half2_raw hi =
          __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(sc >> 16U), __NV_E4M3);
      s_all[0] = __half2(__half2_raw{lo.x, lo.x});
      s_all[1] = __half2(__half2_raw{lo.y, lo.y});
      s_all[2] = __half2(__half2_raw{hi.x, hi.x});
      s_all[3] = __half2(__half2_raw{hi.y, hi.y});
    } else {
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        s_all[sub] = __float2half2_rn(Ue4m3((sc >> (sub * 8)) & 0xFFU));
      }
    }
#endif
    auto* const dst = reinterpret_cast<uint4*>(out + (static_cast<std::uint64_t>(r) * a.w.k) +
                                               (static_cast<std::uint64_t>(bx) * kGgmlNvfp4Block));
    const auto* const words = reinterpret_cast<const std::uint32_t*>(blk + 4U);
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const std::uint32_t w0 = __ldg(words + (sub * 2));
      const std::uint32_t w1 = __ldg(words + (sub * 2) + 1);
      float lo_v[8];
      float hi_v[8];
#if defined(LLMP_PRECISION_E2M1_CVT)
      const __half2 s2 = s_all[sub];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f0 = __half22float2(__hmul2(precision::E2m1x2((w0 >> (8 * j)) & 0xFFU), s2));
        lo_v[j] = f0.x;
        hi_v[j] = f0.y;
        const float2 f1 = __half22float2(__hmul2(precision::E2m1x2((w1 >> (8 * j)) & 0xFFU), s2));
        lo_v[j + 4] = f1.x;
        hi_v[j + 4] = f1.y;
      }
#else
      const float s = Ue4m3((sc >> (sub * 8)) & 0xFFU);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const std::uint32_t b0 = (w0 >> (8 * j)) & 0xFFU;
        lo_v[j] = E2m1(b0 & 15U) * s;
        hi_v[j] = E2m1(b0 >> 4U) * s;
        const std::uint32_t b1 = (w1 >> (8 * j)) & 0xFFU;
        lo_v[j + 4] = E2m1(b1 & 15U) * s;
        hi_v[j + 4] = E2m1(b1 >> 4U) * s;
      }
#endif
      const auto pack2 = [](float a0, float a1) -> std::uint32_t {
        const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(a0, a1));
        std::uint32_t u = 0U;
        std::memcpy(&u, &b2, sizeof(u));
        return u;
      };
      dst[sub * 2] = make_uint4(pack2(lo_v[0], lo_v[1]), pack2(lo_v[2], lo_v[3]),
                                pack2(lo_v[4], lo_v[5]), pack2(lo_v[6], lo_v[7]));
      dst[(sub * 2) + 1] = make_uint4(pack2(hi_v[0], hi_v[1]), pack2(hi_v[2], hi_v[3]),
                                      pack2(hi_v[4], hi_v[5]), pack2(hi_v[6], hi_v[7]));
    }
  }
}

template <bool kAtoms>
__global__ void __launch_bounds__(256) DequantNvfp4PackedKernel(const DequantRowsArgs a) {
  const std::uint32_t segs = a.w.k / kSegment;
  const std::uint32_t seg = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (seg >= segs) return;
  auto* const out = static_cast<__nv_bfloat16*>(a.out);
  for (std::uint32_t r = blockIdx.y; r < a.rows; r += gridDim.y) {
    const std::uint32_t row = a.first + r;
    const float ts = a.w.tensor_scale != nullptr
                         ? (a.w.rows_per_scale > 0U ? RowScale(a.w, row) : __ldg(a.w.tensor_scale))
                         : 1.0f;
    const std::uint32_t sb =
        kAtoms ? Byte(a.w.scales + AtomOffset(row, seg, segs))
               : Byte(a.w.scales + (static_cast<std::uint64_t>(row) * segs) + seg);
    const uint2 c = __ldg(reinterpret_cast<const uint2*>(
        a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes) +
        (static_cast<std::uint64_t>(seg) * 8U)));
    const auto pack2 = [](float a0, float a1) -> std::uint32_t {
      const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(a0, a1));
      std::uint32_t u = 0U;
      std::memcpy(&u, &b2, sizeof(u));
      return u;
    };
    std::uint32_t p[8];
#if defined(LLMP_PRECISION_E2M1_CVT)
    __half2 s2;
    if ((sb & 0x80U) == 0U) {
      const __half_raw sh = __nv_cvt_fp8_to_halfraw(static_cast<unsigned char>(sb), __NV_E4M3);
      s2 = __half2(__half2_raw{sh.x, sh.x});
    } else {
      s2 = __float2half2_rn(Ue4m3(sb));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(__hmul2(precision::E2m1x2((c.x >> (8 * i)) & 0xFFU), s2));
      p[i] = pack2(f.x * ts, f.y * ts);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(__hmul2(precision::E2m1x2((c.y >> (8 * i)) & 0xFFU), s2));
      p[4 + i] = pack2(f.x * ts, f.y * ts);
    }
#else
    const float sb_f = Ue4m3(sb);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t pair = (c.x >> (8 * i)) & 0xFFU;
      p[i] = pack2((E2m1(pair & 15U) * sb_f) * ts, (E2m1(pair >> 4U) * sb_f) * ts);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t pair = (c.y >> (8 * i)) & 0xFFU;
      p[4 + i] = pack2((E2m1(pair & 15U) * sb_f) * ts, (E2m1(pair >> 4U) * sb_f) * ts);
    }
#endif
    auto* const dst = reinterpret_cast<uint4*>(out + (static_cast<std::uint64_t>(r) * a.w.k) +
                                               (static_cast<std::uint64_t>(seg) * kSegment));
    dst[0] = make_uint4(p[0], p[1], p[2], p[3]);
    dst[1] = make_uint4(p[4], p[5], p[6], p[7]);
  }
}

template <class T, class D>
__global__ void __launch_bounds__(256) DequantRowsKernel(const DequantRowsArgs a) {
  const std::uint32_t segs = a.w.k / kSegment;
  const std::uint64_t total = static_cast<std::uint64_t>(a.rows) * segs;
  T* out = static_cast<T*>(a.out);
  for (std::uint64_t i = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
       i < total; i += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
    const auto r = static_cast<std::uint32_t>(i / segs);
    const auto seg = static_cast<std::uint32_t>(i % segs);
    Values v;
    const std::uint32_t row = a.first + r;
    D::Load(a.w, row, seg, v);
    union {
      T h[kSegment];
      uint4 q[2];
    } packed;
    if constexpr (!PreScaledRowScale<D>::value) {
      if (a.w.tensor_scale != nullptr) {
        const float scale = RowScale(a.w, row);
#pragma unroll
        for (std::uint32_t j = 0; j < kSegment; ++j) packed.h[j] = FromFloat<T>(v[j] * scale);
      } else {
#pragma unroll
        for (std::uint32_t j = 0; j < kSegment; ++j) packed.h[j] = FromFloat<T>(v[j]);
      }
    } else {
#pragma unroll
      for (std::uint32_t j = 0; j < kSegment; ++j) packed.h[j] = FromFloat<T>(v[j]);
    }
    auto* o = reinterpret_cast<uint4*>(out + (static_cast<std::uint64_t>(r) * a.w.k) +
                                       (static_cast<std::uint64_t>(seg) * kSegment));
    o[0] = packed.q[0];
    o[1] = packed.q[1];
  }
}

template <class T>
__global__ void __launch_bounds__(256) ConvertInputPermutedKernel(const ConvertInputArgs a) {
  extern __shared__ std::uint16_t smem[];
  auto* const out = static_cast<T*>(a.out);
  const bool vec4_in = (a.k & 3U) == 0U && (a.x_stride & 3U) == 0U &&
                       ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) == 0U);
  const bool vec8_out = (a.k & 7U) == 0U &&
                        ((reinterpret_cast<std::uintptr_t>(a.order) & 15U) == 0U) &&
                        ((reinterpret_cast<std::uintptr_t>(out) & 15U) == 0U);
  for (std::uint32_t t = blockIdx.x; t < a.rows; t += gridDim.x) {
    const float* const x = a.x + (static_cast<std::uint64_t>(t) * a.x_stride);
    if (vec4_in) {
      const std::uint32_t n4 = a.k >> 2U;
      const auto* const x4 = reinterpret_cast<const float4*>(x);
      auto* const s2 = reinterpret_cast<uint2*>(smem);
      for (std::uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = __ldg(x4 + i);
        s2[i] = make_uint2(decode::PackPair<T>(v.x, v.y), decode::PackPair<T>(v.z, v.w));
      }
    } else {
      for (std::uint32_t i = threadIdx.x; i < a.k; i += blockDim.x) {
        const T v = FromFloat<T>(__ldg(x + i));
        std::uint16_t bits = 0U;
        std::memcpy(&bits, &v, sizeof(bits));
        smem[i] = bits;
      }
    }
    __syncthreads();
    T* const o = out + (static_cast<std::uint64_t>(t) * a.k);
    if (vec8_out) {
      const std::uint32_t n8 = a.k >> 3U;
      const auto* const ord4 = reinterpret_cast<const uint4*>(a.order);
      auto* const o4 = reinterpret_cast<uint4*>(o);
      const auto load_s = [&](std::uint32_t c) -> std::uint32_t {
        return c < a.k ? static_cast<std::uint32_t>(smem[c]) : 0U;
      };
      for (std::uint32_t i = threadIdx.x; i < n8; i += blockDim.x) {
        const uint4 ord0 = __ldg(ord4 + (i * 2U));
        const uint4 ord1 = __ldg(ord4 + (i * 2U) + 1U);
        const std::uint32_t p0 = load_s(ord0.x) | (load_s(ord0.y) << 16U);
        const std::uint32_t p1 = load_s(ord0.z) | (load_s(ord0.w) << 16U);
        const std::uint32_t p2 = load_s(ord1.x) | (load_s(ord1.y) << 16U);
        const std::uint32_t p3 = load_s(ord1.z) | (load_s(ord1.w) << 16U);
        o4[i] = make_uint4(p0, p1, p2, p3);
      }
    } else {
      auto* const o16 = reinterpret_cast<std::uint16_t*>(o);
      for (std::uint32_t i = threadIdx.x; i < a.k; i += blockDim.x) {
        const std::uint32_t c = __ldg(a.order + i);
        o16[i] = c < a.k ? smem[c] : std::uint16_t{0};
      }
    }
    if (t + gridDim.x < a.rows) __syncthreads();
  }
}

template <class T>
std::uint32_t ConvertPermutedOptin() {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return 0U;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v != 0) return v > 0 ? static_cast<std::uint32_t>(v) : 0U;
  }
  int optin = 0;
  const bool ok =
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
          cudaSuccess &&
      optin > 0 &&
      cudaFuncSetAttribute(ConvertInputPermutedKernel<T>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, optin) == cudaSuccess;
  if (device < 16) cache[device].store(ok ? optin : -1, std::memory_order_relaxed);
  return ok ? static_cast<std::uint32_t>(optin) : 0U;
}

__global__ void __launch_bounds__(256) PermuteBf16InputKernel(const PermuteBf16InputArgs a) {
  extern __shared__ std::uint16_t smem[];
  const auto* const in = static_cast<const std::uint16_t*>(a.x);
  auto* const out = static_cast<std::uint16_t*>(a.out);
  const bool vec8_in = (a.k & 7U) == 0U && ((reinterpret_cast<std::uintptr_t>(in) & 15U) == 0U);
  const bool vec8_out = (a.k & 7U) == 0U &&
                        ((reinterpret_cast<std::uintptr_t>(a.order) & 15U) == 0U) &&
                        ((reinterpret_cast<std::uintptr_t>(out) & 15U) == 0U);
  for (std::uint32_t t = blockIdx.x; t < a.rows; t += gridDim.x) {
    const std::uint16_t* const x = in + (static_cast<std::uint64_t>(t) * a.k);
    if (vec8_in) {
      const std::uint32_t n8 = a.k >> 3U;
      const auto* const x4 = reinterpret_cast<const uint4*>(x);
      auto* const s4 = reinterpret_cast<uint4*>(smem);
      for (std::uint32_t i = threadIdx.x; i < n8; i += blockDim.x) {
        s4[i] = __ldg(x4 + i);
      }
    } else {
      for (std::uint32_t i = threadIdx.x; i < a.k; i += blockDim.x) {
        smem[i] = __ldg(x + i);
      }
    }
    __syncthreads();
    std::uint16_t* const o = out + (static_cast<std::uint64_t>(t) * a.k);
    if (vec8_out) {
      const std::uint32_t n8 = a.k >> 3U;
      const auto* const ord4 = reinterpret_cast<const uint4*>(a.order);
      auto* const o4 = reinterpret_cast<uint4*>(o);
      const auto load_s = [&](std::uint32_t c) -> std::uint32_t {
        return c < a.k ? static_cast<std::uint32_t>(smem[c]) : 0U;
      };
      for (std::uint32_t i = threadIdx.x; i < n8; i += blockDim.x) {
        const uint4 ord0 = __ldg(ord4 + (i * 2U));
        const uint4 ord1 = __ldg(ord4 + (i * 2U) + 1U);
        const std::uint32_t p0 = load_s(ord0.x) | (load_s(ord0.y) << 16U);
        const std::uint32_t p1 = load_s(ord0.z) | (load_s(ord0.w) << 16U);
        const std::uint32_t p2 = load_s(ord1.x) | (load_s(ord1.y) << 16U);
        const std::uint32_t p3 = load_s(ord1.z) | (load_s(ord1.w) << 16U);
        o4[i] = make_uint4(p0, p1, p2, p3);
      }
    } else {
      for (std::uint32_t i = threadIdx.x; i < a.k; i += blockDim.x) {
        const std::uint32_t c = __ldg(a.order + i);
        o[i] = c < a.k ? smem[c] : std::uint16_t{0};
      }
    }
    if (t + gridDim.x < a.rows) __syncthreads();
  }
}

std::uint32_t PermuteBf16Optin() {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return 0U;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v != 0) return v > 0 ? static_cast<std::uint32_t>(v) : 0U;
  }
  int optin = 0;
  const bool ok =
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
          cudaSuccess &&
      optin > 0 &&
      cudaFuncSetAttribute(PermuteBf16InputKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           optin) == cudaSuccess;
  if (device < 16) cache[device].store(ok ? optin : -1, std::memory_order_relaxed);
  return ok ? static_cast<std::uint32_t>(optin) : 0U;
}

__global__ void __launch_bounds__(256) PermuteBf16InputDirectKernel(const PermuteBf16InputArgs a) {
  const auto* const in = static_cast<const std::uint16_t*>(a.x);
  auto* const out = static_cast<std::uint16_t*>(a.out);
  for (std::uint32_t t = blockIdx.y; t < a.rows; t += gridDim.y) {
    const std::uint16_t* const x = in + (static_cast<std::uint64_t>(t) * a.k);
    std::uint16_t* const o = out + (static_cast<std::uint64_t>(t) * a.k);
    for (std::uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x; i < a.k;
         i += gridDim.x * blockDim.x) {
      const std::uint32_t c = __ldg(a.order + i);
      o[i] = c < a.k ? __ldg(x + c) : std::uint16_t{0};
    }
  }
}

template <class T>
__global__ void __launch_bounds__(256) ConvertInputKernel(const ConvertInputArgs a) {
  T* out = static_cast<T*>(a.out);
  const bool vec4 = a.order == nullptr && (a.k & 3U) == 0U && (a.x_stride & 3U) == 0U &&
                    ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) == 0U) &&
                    ((reinterpret_cast<std::uintptr_t>(out) & 7U) == 0U);
  for (std::uint32_t t = blockIdx.y; t < a.rows; t += gridDim.y) {
    const float* x = a.x + (static_cast<std::uint64_t>(t) * a.x_stride);
    T* o = out + (static_cast<std::uint64_t>(t) * a.k);
    if (vec4) {
      const std::uint32_t n4 = a.k >> 2U;
      const auto* x4 = reinterpret_cast<const float4*>(x);
      auto* o2 = reinterpret_cast<uint2*>(o);
      for (std::uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x; i < n4;
           i += gridDim.x * blockDim.x) {
        const float4 v = __ldg(x4 + i);
        o2[i] = make_uint2(decode::PackPair<T>(v.x, v.y), decode::PackPair<T>(v.z, v.w));
      }
    } else {
      for (std::uint32_t i = (blockIdx.x * blockDim.x) + threadIdx.x; i < a.k;
           i += gridDim.x * blockDim.x) {
        const std::uint32_t c = a.order != nullptr ? __ldg(a.order + i) : i;
        o[i] = FromFloat<T>(c < a.k ? __ldg(x + c) : 0.0f);
      }
    }
  }
}


}  // namespace

Status LaunchDequantRows(const DequantRowsArgs& a, Stream stream) {
  if (a.rows == 0 || a.w.k == 0) return {};
  if (a.decoder == DecoderId::kQ1_0Blocks || a.decoder == DecoderId::kPq2_0Blocks) {
    return LaunchDequantRowsIq1(a, stream);
  }
  const std::uint64_t total = static_cast<std::uint64_t>(a.rows) * (a.w.k / kSegment);
  const auto blocks = static_cast<unsigned>(std::min<std::uint64_t>((total + 255U) / 256U, 65535U));
  auto* s = static_cast<cudaStream_t>(stream);
  if (a.decoder == DecoderId::kNvfp4GgmlBlocks) {
    if (a.f16) return std::unexpected("dequant rows: GGML NVFP4 decodes to BF16 only");
    if (a.w.tensor_scale == nullptr && (a.w.k % kGgmlNvfp4Block) == 0U &&
        (reinterpret_cast<std::uintptr_t>(a.w.data) & 3U) == 0U && (a.w.row_bytes & 3U) == 0U &&
        (reinterpret_cast<std::uintptr_t>(a.out) & 15U) == 0U) {
      const std::uint32_t blocks_per_row = a.w.k / kGgmlNvfp4Block;
      const dim3 grid((blocks_per_row + 255U) / 256U, min(a.rows, 65535U));
      DequantNvfp4GgmlBlocksKernel<<<grid, 256, 0, s>>>(a);
    } else {
      DequantRowsKernel<__nv_bfloat16, Nvfp4GgmlBlocks><<<blocks, 256, 0, s>>>(a);
    }
  } else if (a.decoder == DecoderId::kNvfp4Split) {
    if (a.f16) return std::unexpected("dequant rows: split NVFP4 decodes to BF16 only");
    if ((a.w.k % kSegment) == 0U && (reinterpret_cast<std::uintptr_t>(a.w.data) & 7U) == 0U &&
        (a.w.row_bytes & 7U) == 0U && (reinterpret_cast<std::uintptr_t>(a.out) & 15U) == 0U) {
      const std::uint32_t segs = a.w.k / kSegment;
      const dim3 grid((segs + 255U) / 256U, min(a.rows, 65535U));
      DequantNvfp4PackedKernel<false><<<grid, 256, 0, s>>>(a);
    } else {
      DequantRowsKernel<__nv_bfloat16, Nvfp4Split><<<blocks, 256, 0, s>>>(a);
    }
  } else if (a.decoder == DecoderId::kNvfp4Atoms) {
    if (a.f16) return std::unexpected("dequant rows: NVFP4 scale atoms decodes to BF16 only");
    if ((a.w.k % kSegment) == 0U && (reinterpret_cast<std::uintptr_t>(a.w.data) & 7U) == 0U &&
        (a.w.row_bytes & 7U) == 0U && (reinterpret_cast<std::uintptr_t>(a.out) & 15U) == 0U) {
      const std::uint32_t segs = a.w.k / kSegment;
      const dim3 grid((segs + 255U) / 256U, min(a.rows, 65535U));
      DequantNvfp4PackedKernel<true><<<grid, 256, 0, s>>>(a);
    } else {
      DequantRowsKernel<__nv_bfloat16, Nvfp4Atoms><<<blocks, 256, 0, s>>>(a);
    }
  } else if (a.decoder == DecoderId::kAffineSplit && a.w.bits == 4U && a.w.group >= 32U &&
             std::has_single_bit(a.w.group) && (a.w.k % 32U) == 0U && a.w.tensor_scale == nullptr &&
             (reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U &&
             (a.w.row_bytes & 15U) == 0U && (reinterpret_cast<std::uintptr_t>(a.out) & 15U) == 0U) {
    const std::uint32_t chunks = a.w.k >> 5U;
    const std::uint32_t group_shift = static_cast<std::uint32_t>(std::countr_zero(a.w.group));
    const std::uint64_t zero_row =
        (((static_cast<std::uint64_t>(a.w.k / a.w.group) * 4U) + 7U) / 8U);
    const dim3 grid((chunks + 255U) / 256U, min(a.rows, 65535U));
    if (a.f16) {
      DequantAffine4RowsKernel<__half><<<grid, 256, 0, s>>>(a, group_shift, zero_row);
    } else {
      DequantAffine4RowsKernel<__nv_bfloat16><<<grid, 256, 0, s>>>(a, group_shift, zero_row);
    }
  } else if (a.f16) {
    DequantRowsKernel<__half, AffineSplit><<<blocks, 256, 0, s>>>(a);
  } else {
    DequantRowsKernel<__nv_bfloat16, AffineSplit><<<blocks, 256, 0, s>>>(a);
  }
  return Launched("llmp.decode.dequant_rows");
}

Status LaunchConvertInput(const ConvertInputArgs& a, Stream stream) {
  if (a.k == 0 || a.rows == 0) return {};
  auto* s = static_cast<cudaStream_t>(stream);
  if (a.order != nullptr) {
    const std::uint64_t smem_bytes = static_cast<std::uint64_t>(a.k) * sizeof(std::uint16_t);
    const std::uint32_t max_smem =
        a.f16 ? ConvertPermutedOptin<__half>() : ConvertPermutedOptin<__nv_bfloat16>();
    if (smem_bytes <= max_smem) {
      const unsigned grid_x = min(a.rows, 65535U);
      if (a.f16) {
        ConvertInputPermutedKernel<__half>
            <<<grid_x, 256, static_cast<std::size_t>(smem_bytes), s>>>(a);
      } else {
        ConvertInputPermutedKernel<__nv_bfloat16>
            <<<grid_x, 256, static_cast<std::size_t>(smem_bytes), s>>>(a);
      }
      return Launched("llmp.decode.convert_input");
    }
  }
  const bool vec4 = a.order == nullptr && (a.k & 3U) == 0U && (a.x_stride & 3U) == 0U &&
                    ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) == 0U) &&
                    ((reinterpret_cast<std::uintptr_t>(a.out) & 7U) == 0U);
  const std::uint32_t items = vec4 ? (a.k >> 2U) : a.k;
  const dim3 grid(min((items + 255U) / 256U, 64U), min(a.rows, 65535U));
  if (a.f16) {
    ConvertInputKernel<__half><<<grid, 256, 0, s>>>(a);
  } else {
    ConvertInputKernel<__nv_bfloat16><<<grid, 256, 0, s>>>(a);
  }
  return Launched("llmp.decode.convert_input");
}

Status LaunchPermuteBf16Input(const PermuteBf16InputArgs& a, Stream stream) {
  if (a.k == 0 || a.rows == 0) return {};
  if (a.order == nullptr) return std::unexpected("permute_bf16_input: null order");
  auto* s = static_cast<cudaStream_t>(stream);
  const std::uint64_t smem_bytes = static_cast<std::uint64_t>(a.k) * sizeof(std::uint16_t);
  const std::uint32_t max_smem = PermuteBf16Optin();
  if (smem_bytes <= max_smem) {
    const unsigned grid_x = min(a.rows, 65535U);
    PermuteBf16InputKernel<<<grid_x, 256, static_cast<std::size_t>(smem_bytes), s>>>(a);
  } else {
    const dim3 grid(min((a.k + 255U) / 256U, 64U), min(a.rows, 65535U));
    PermuteBf16InputDirectKernel<<<grid, 256, 0, s>>>(a);
  }
  return Launched("llmp.decode.permute_bf16_input");
}

Status LaunchGatherColumns(const GatherColumnsArgs& a, Stream stream) {
  if (a.k == 0 || a.rows == 0) return {};
  const dim3 grid(min((a.k + 255U) / 256U, 64U), min(a.rows, 65535U));
  GatherColumnsKernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(a);
  return Launched("llmp.decode.gather_columns");
}

Status LaunchGatherPairs(const GatherPairsArgs& a, Stream stream) {
  if (a.experts_count == 0 || a.pairs == 0) return {};
  const dim3 grid(min(a.pairs, 64U), a.experts_count);
  GatherPairsKernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(a);
  return Launched("llmp.decode.gather_pairs");
}


bool FracQ4G256W4A8Fits(const Operand& w) {
  return w.bits == 4U && w.group == 256U && (w.scale_type & kAffineScaleElement) == 1U &&
         (w.scale_type & kAffineZeroPoint) == 0U && (w.scale_type & kAffineF16Tiles) == 0U &&
         (w.scale_type & kAffineFractionalOffset) != 0U && (w.scale_type & kAffineI8Inputs) != 0U &&
         w.data != nullptr && w.scales != nullptr && w.biases != nullptr &&
         w.input_order == nullptr && w.k >= 256U && (w.k % 256U) == 0U &&
         ((reinterpret_cast<std::uintptr_t>(w.data) | w.row_bytes) & 7U) == 0U &&
         ((reinterpret_cast<std::uintptr_t>(w.scales) | reinterpret_cast<std::uintptr_t>(w.biases) |
           w.scale_row_bytes) &
          1U) == 0U;
}
Status LaunchFracQ4G256W4A8(const Args& a, Stream stream) {
  return LaunchFracQ4G256W4A8Impl<false>(a, stream);
}
Status LaunchFracQ4G256W4A8Glu(const Args& a, Stream stream) {
  return LaunchFracQ4G256W4A8Impl<true>(a, stream);
}

namespace affine_dispatch {

bool TryLaunchAffineZpVec128(const Args& a, bool glu, Stream stream) {
  return glu ? llmp::kernels::decode::TryLaunchAffineZpVec128<true>(a, stream)
             : llmp::kernels::decode::TryLaunchAffineZpVec128<false>(a, stream);
}
bool TryLaunchAffineZpVec128Multi(const MultiArgs& a,
                                  const affine_common::AffineDevice& device, cudaStream_t s) {
  return llmp::kernels::decode::TryLaunchAffineZpVec128Multi(a, device, s);
}
bool TryLaunchAffineZpMmaSmallM(const Args& a, bool glu, Stream stream) {
  return glu ? llmp::kernels::decode::TryLaunchAffineZpMmaSmallM<true>(a, stream)
             : llmp::kernels::decode::TryLaunchAffineZpMmaSmallM<false>(a, stream);
}
bool TryLaunchAffineZpMmaMulti(const MultiArgs& a,
                               const affine_common::AffineDevice& device, cudaStream_t s) {
  return llmp::kernels::decode::TryLaunchAffineZpMmaMulti(a, device, s);
}
bool FracQ4G256W4A16F32Fits(const Operand& w) {
  return llmp::kernels::decode::FracQ4G256W4A16F32Fits(w);
}
Status LaunchFracQ4G256W4A16F32(const Args& a, bool glu, Stream stream) {
  return glu ? llmp::kernels::decode::LaunchFracQ4G256W4A16F32Impl<true>(a, stream)
             : llmp::kernels::decode::LaunchFracQ4G256W4A16F32Impl<false>(a, stream);
}
bool TryLaunchFracQ4G256W4A16F32Multi(const MultiArgs& a, Stream stream) {
  return llmp::kernels::decode::TryLaunchFracQ4G256W4A16F32Multi(a, stream);
}
Status LaunchFracQ4G256W4A8Impl(const Args& a, bool glu, Stream stream) {
  return glu ? llmp::kernels::decode::LaunchFracQ4G256W4A8Impl<true>(a, stream)
             : llmp::kernels::decode::LaunchFracQ4G256W4A8Impl<false>(a, stream);
}
bool TryLaunchFracQ4G256W4A8Multi(const MultiArgs& a, Stream stream) {
  return llmp::kernels::decode::TryLaunchFracQ4G256W4A8Multi(a, stream);
}

}  // namespace affine_dispatch
}  // namespace llmp::kernels::decode
