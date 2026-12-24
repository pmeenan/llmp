// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Dense pipelined affine MMA kernels (DensePipe, HcMix, F16Zp), small-M QMM, and BF16-IO vector kernels.

#include "kernels/decode/decode_affine_common.cuh"

namespace llmp::kernels::decode {

namespace {
using namespace affine_common;

// Direct-register BF16-input 4-bit bias-mode BF16 affine vector kernel for
// decode rows (1..4) with optional BF16 output (used by HcPrepMatch's hc_down
// and hc_up projections on MLX decode). Each lane processes 32 weights (16B
// uint4 codes = 1 group=32 or 1/2 group=64 block) per K-step; kSub16 uses
// 16-lane half-warps (16 rows/CTA) for short K <= 512 (e.g. hc_up K=320 in
// 1 pass), and 32-lane warps (4 warps/CTA = 128 threads) for long K so small-N
// projections (e.g. hc_down N=320 -> 80 CTAs) saturate all 48 SMs.
// Bit-exact row-invariant across kMaxRows; zero SMEM, zero cluster barriers.
template <bool kGrp32, bool kBf16Out, bool kSub16, int kMaxRows>
__global__ void __launch_bounds__(kSub16 ? 256 : 128, 2) AffineBf16IoVecKernel(const Args a) {
  DecodePdlSync();
  constexpr std::uint32_t kLanes = kSub16 ? 16U : 32U;
  constexpr std::uint32_t kRowsPerCta = kSub16 ? 16U : 4U;
  constexpr std::uint32_t kStep = kLanes * 32U;  // 512 (kSub16) or 1024
  const std::uint32_t group_id = threadIdx.x / kLanes;
  const std::uint32_t lane = threadIdx.x & (kLanes - 1U);
  const std::uint32_t out = (blockIdx.x * kRowsPerCta) + group_id;
  if (out >= a.outputs) {
    DecodePdlLc();
    return;
  }

  const std::uint32_t row = a.first + out;
  const std::uint8_t* const w_row = a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes);
  const std::uint8_t* const s_row =
      a.w.scales + (static_cast<std::uint64_t>(row) * a.w.scale_row_bytes);
  const std::uint8_t* const b_row =
      a.w.biases != nullptr ? a.w.biases + (static_cast<std::uint64_t>(row) * a.w.scale_row_bytes)
                            : nullptr;
  const auto* const x_base = static_cast<const __nv_bfloat16*>(a.x_bf16);

  float acc[kMaxRows];
#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) acc[r] = 0.0f;

  auto unpack8 = [](std::uint32_t packed, float sc, float bi, float (&w)[8]) {
    w[0] = fmaf(sc, static_cast<float>(packed & 15U), bi);
    w[1] = fmaf(sc, static_cast<float>((packed >> 4U) & 15U), bi);
    w[2] = fmaf(sc, static_cast<float>((packed >> 8U) & 15U), bi);
    w[3] = fmaf(sc, static_cast<float>((packed >> 12U) & 15U), bi);
    w[4] = fmaf(sc, static_cast<float>((packed >> 16U) & 15U), bi);
    w[5] = fmaf(sc, static_cast<float>((packed >> 20U) & 15U), bi);
    w[6] = fmaf(sc, static_cast<float>((packed >> 24U) & 15U), bi);
    w[7] = fmaf(sc, static_cast<float>((packed >> 28U) & 15U), bi);
  };
  auto dot8_w = [](const float (&w)[8], uint4 xv, float sum) -> float {
    return fmaf(
        __uint_as_float(xv.x << 16U), w[0],
        fmaf(__uint_as_float(xv.x & ~0xFFFFU), w[1],
             fmaf(__uint_as_float(xv.y << 16U), w[2],
                  fmaf(__uint_as_float(xv.y & ~0xFFFFU), w[3],
                       fmaf(__uint_as_float(xv.z << 16U), w[4],
                            fmaf(__uint_as_float(xv.z & ~0xFFFFU), w[5],
                                 fmaf(__uint_as_float(xv.w << 16U), w[6],
                                      fmaf(__uint_as_float(xv.w & ~0xFFFFU), w[7], sum))))))));
  };

  for (std::uint32_t k0 = 0U; k0 < a.w.k; k0 += kStep) {
    const std::uint32_t k = k0 + (lane * 32U);
    if (k < a.w.k) {
      const std::uint32_t g = k >> (kGrp32 ? 5U : 6U);
      const float sc = __uint_as_float(
          static_cast<std::uint32_t>(__ldg(reinterpret_cast<const std::uint16_t*>(s_row) + g))
          << 16U);
      const float bi = a.w.biases != nullptr
                           ? __uint_as_float(static_cast<std::uint32_t>(__ldg(
                                                 reinterpret_cast<const std::uint16_t*>(b_row) + g))
                                             << 16U)
                           : 0.0f;
      const uint4 codes = __ldg(reinterpret_cast<const uint4*>(w_row + (k >> 1U)));
      const std::uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float w[8];
        unpack8(words[q], sc, bi, w);
#pragma unroll
        for (int r = 0; r < kMaxRows; ++r) {
          if (static_cast<std::uint32_t>(r) < a.rows) {
            const auto* const xr =
                x_base + (static_cast<std::uint64_t>(r) * a.x_stride) + k + (q * 8U);
            const uint4 xv = *reinterpret_cast<const uint4*>(xr);
            acc[r] = dot8_w(w, xv, acc[r]);
          }
        }
      }
    }
  }
  DecodePdlLc();

#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) {
    if (static_cast<std::uint32_t>(r) < a.rows) {
      float sum = acc[r];
      const unsigned sync_mask =
          kSub16 ? ((threadIdx.x & 16U) != 0U ? ~0xFFFFU : 0xFFFFU) : 0xFFFFFFFFU;
#pragma unroll
      for (int mask = static_cast<int>(kLanes / 2U); mask > 0; mask >>= 1) {
        sum += __shfl_xor_sync(sync_mask, sum, mask);
      }
      if (lane == 0U) {
        if constexpr (kBf16Out) {
          static_cast<__nv_bfloat16*>(
              a.y_bf16)[(static_cast<std::uint64_t>(r) * a.y_stride) + out] = __float2bfloat16(sum);
        } else {
          a.y[(static_cast<std::uint64_t>(r) * a.y_stride) + out] = sum;
        }
      }
    }
  }
}

// W12A / W26A: 32-byte L1::no_allocate.L2::256B split-K BF16-I/O vector kernel for
// long-K small-N projections (e.g. hc_down K=10240, N=320 -> 320 CTAs x 4 warps
// = 26.7 warps/SM, zero wave tail). Uses AffineUnpack2F16 + 1-stage software
// pipelining + coherent scale/bias loads (0 PDL hazards). Bit-exact row-invariant.
template <bool kGrp32, bool kBf16Out, int kMaxRows>
__global__ void __launch_bounds__(128, 4) AffineBf16IoVec256SplitKKernel(const Args a) {
  const std::uint32_t out = blockIdx.x;
  if (out >= a.outputs) {
    DecodePdlLc();
    return;
  }
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t row = a.first + out;
  const std::uint8_t* const w_row = a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes);
  const std::uint8_t* const s_row =
      a.w.scales + (static_cast<std::uint64_t>(row) * a.w.scale_row_bytes);
  const std::uint8_t* const b_row =
      a.w.biases != nullptr ? a.w.biases + (static_cast<std::uint64_t>(row) * a.w.scale_row_bytes)
                            : nullptr;
  const auto* const x_base = static_cast<const __nv_bfloat16*>(a.x_bf16);
  const std::uint32_t groups64 = a.w.k >> 6U;

  if (tid < groups64 && (tid & 3U) == 0U) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(w_row + (static_cast<std::uint64_t>(tid) << 5U)));
  }
  if (tid == 0U && groups64 != 0U) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(s_row));
    if (b_row != nullptr) asm volatile("prefetch.global.L2 [%0];" ::"l"(b_row));
  }
  DecodePdlSync();

  auto load_chunk = [&](std::uint32_t g, AffineVec256& wc, std::uint32_t& s_bits,
                        std::uint32_t& b_bits) {
    wc = LoadAffine256NoAlloc(w_row + (static_cast<std::uint64_t>(g) << 5U));
    if constexpr (kGrp32) {
      s_bits = reinterpret_cast<const std::uint32_t*>(s_row)[g];
      b_bits = (b_row != nullptr) ? reinterpret_cast<const std::uint32_t*>(b_row)[g] : 0U;
    } else {
      s_bits = reinterpret_cast<const std::uint16_t*>(s_row)[g];
      b_bits = (b_row != nullptr) ? reinterpret_cast<const std::uint16_t*>(b_row)[g] : 0U;
    }
  };

  auto accum_half = [&](uint4 wv, std::uint32_t k_off, float sc, float bi, float (&acc)[kMaxRows]) {
    float sx[kMaxRows], qd[kMaxRows];
#pragma unroll
    for (int r = 0; r < kMaxRows; ++r) {
      sx[r] = 0.0f;
      qd[r] = 0.0f;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const std::uint32_t word = (q == 0) ? wv.x : (q == 1) ? wv.y : (q == 2) ? wv.z : wv.w;
      const float2 p0 = AffineUnpack2F16(word);
      const float2 p1 = AffineUnpack2F16(word >> 4U);
      const float2 p2 = AffineUnpack2F16(word >> 8U);
      const float2 p3 = AffineUnpack2F16(word >> 12U);
#pragma unroll
      for (int r = 0; r < kMaxRows; ++r) {
        if (static_cast<std::uint32_t>(r) < a.rows) {
          const uint4 xv = *reinterpret_cast<const uint4*>(
              x_base + (static_cast<std::uint64_t>(r) * a.x_stride) + k_off + (q * 8U));
          const float4 xa =
              make_float4(__uint_as_float(xv.x << 16U), __uint_as_float(xv.x & ~0xFFFFU),
                          __uint_as_float(xv.y << 16U), __uint_as_float(xv.y & ~0xFFFFU));
          const float4 xb =
              make_float4(__uint_as_float(xv.z << 16U), __uint_as_float(xv.z & ~0xFFFFU),
                          __uint_as_float(xv.w << 16U), __uint_as_float(xv.w & ~0xFFFFU));
          sx[r] += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
          float s0 = fmaf(p0.x, xa.x, 0.0f);
          float s1 = fmaf(p0.y, xb.x, 0.0f);
          s0 = fmaf(p1.x, xa.y, s0);
          s1 = fmaf(p1.y, xb.y, s1);
          s0 = fmaf(p2.x, xa.z, s0);
          s1 = fmaf(p2.y, xb.z, s1);
          s0 = fmaf(p3.x, xa.w, s0);
          s1 = fmaf(p3.y, xb.w, s1);
          qd[r] += s0 + s1;
        }
      }
    }
#pragma unroll
    for (int r = 0; r < kMaxRows; ++r) {
      if (static_cast<std::uint32_t>(r) < a.rows) {
        acc[r] = fmaf(sc, qd[r], fmaf(bi, sx[r], acc[r]));
      }
    }
  };

  float acc[kMaxRows];
#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) acc[r] = 0.0f;

  AffineVec256 wc_cur;
  std::uint32_t s_cur = 0U, b_cur = 0U;
  if (tid < groups64) load_chunk(tid, wc_cur, s_cur, b_cur);

  for (std::uint32_t g = tid; g < groups64; g += 128U) {
    AffineVec256 wc_nxt;
    std::uint32_t s_nxt = 0U, b_nxt = 0U;
    const std::uint32_t g_nxt = g + 128U;
    if (g_nxt < groups64) load_chunk(g_nxt, wc_nxt, s_nxt, b_nxt);

    const std::uint32_t k_off = g << 6U;
    if constexpr (kGrp32) {
      accum_half(wc_cur.lo, k_off, __uint_as_float(s_cur << 16U), __uint_as_float(b_cur << 16U),
                 acc);
      accum_half(wc_cur.hi, k_off + 32U, __uint_as_float(s_cur & ~0xFFFFU),
                 __uint_as_float(b_cur & ~0xFFFFU), acc);
    } else {
      const float sc = __uint_as_float(s_cur << 16U);
      const float bi = __uint_as_float(b_cur << 16U);
      accum_half(wc_cur.lo, k_off, sc, bi, acc);
      accum_half(wc_cur.hi, k_off + 32U, sc, bi, acc);
    }
    if (g_nxt < groups64) {
      wc_cur = wc_nxt;
      s_cur = s_nxt;
      b_cur = b_nxt;
    }
  }
  DecodePdlLc();

  __shared__ float red[4][kMaxRows];
#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) {
    if (static_cast<std::uint32_t>(r) < a.rows) {
      float sum = acc[r];
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, mask);
      }
      if (lane == 0U) red[warp][r] = sum;
    }
  }
  __syncthreads();
  if (tid == 0U) {
#pragma unroll
    for (int r = 0; r < kMaxRows; ++r) {
      if (static_cast<std::uint32_t>(r) < a.rows) {
        const float sum = ((red[0][r] + red[1][r]) + (red[2][r] + red[3][r]));
        if constexpr (kBf16Out) {
          static_cast<__nv_bfloat16*>(
              a.y_bf16)[(static_cast<std::uint64_t>(r) * a.y_stride) + out] = __float2bfloat16(sum);
        } else {
          a.y[(static_cast<std::uint64_t>(r) * a.y_stride) + out] = sum;
        }
      }
    }
  }
}

// W26A: Single-pass 8-lane sub-warp 256-bit streaming BF16-I/O kernel for short K <= 512
// (e.g. hc_up K=320, N=10240 -> 640 CTAs x 16 rows/CTA, kOuts=1). Issues weight loads
// before x SMEM staging + barrier so DRAM latency overlaps with x load, stages x_bf16
// (<= 4 KiB) + x_sum once per CTA in XOR-swizzled SMEM, uses LoadAffine256NoAlloc +
// AffineUnpack2F16.
template <bool kGrp32, bool kBf16Out, int kMaxRows>
__global__ void __launch_bounds__(128, 6) AffineBf16IoVec256ShortKKernel(const Args a) {
  __shared__ uint4 x_smem[kMaxRows][8][8];
  __shared__ float x_sum_smem[kMaxRows][16];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t sub_id = tid >> 3U;
  const std::uint32_t sub_lane = tid & 7U;
  const std::uint32_t out = (blockIdx.x * 16U) + sub_id;
  const std::uint32_t num_grps = a.w.k >> 6U;
  const bool row_active = (out < a.outputs);
  const bool lane_active = row_active && (sub_lane < num_grps);

  const std::uint32_t row = row_active ? (a.first + out) : 0U;
  const std::uint8_t* const w_row = a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes);
  const std::uint8_t* const s_row =
      a.w.scales + (static_cast<std::uint64_t>(row) * a.w.scale_row_bytes);
  const std::uint8_t* const b_row =
      a.w.biases != nullptr ? a.w.biases + (static_cast<std::uint64_t>(row) * a.w.scale_row_bytes)
                            : nullptr;

  if (lane_active && (sub_lane & 3U) == 0U) {
    asm volatile(
        "prefetch.global.L2 [%0];" ::"l"(w_row + (static_cast<std::uint64_t>(sub_lane) << 5U)));
    if (sub_lane == 0U) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(s_row));
      if (b_row != nullptr) asm volatile("prefetch.global.L2 [%0];" ::"l"(b_row));
    }
  }
  DecodePdlSync();

  // Issue weight/scale/bias loads immediately after DecodePdlSync() and BEFORE x_smem staging
  // + __syncthreads() so DRAM latency overlaps with x staging and the barrier.
  AffineVec256 wc;
  std::uint32_t s_bits = 0U;
  std::uint32_t b_bits = 0U;
  if (lane_active) {
    wc = LoadAffine256NoAlloc(w_row + (static_cast<std::uint64_t>(sub_lane) << 5U));
    if constexpr (kGrp32) {
      s_bits = reinterpret_cast<const std::uint32_t*>(s_row)[sub_lane];
      b_bits = (b_row != nullptr) ? reinterpret_cast<const std::uint32_t*>(b_row)[sub_lane] : 0U;
    } else {
      s_bits = reinterpret_cast<const std::uint16_t*>(s_row)[sub_lane];
      b_bits = (b_row != nullptr) ? reinterpret_cast<const std::uint16_t*>(b_row)[sub_lane] : 0U;
    }
  }

  const auto* const x_base = static_cast<const __nv_bfloat16*>(a.x_bf16);
  const std::uint32_t r_off = tid >> 6U;
  const std::uint32_t idx = tid & 63U;
  const std::uint32_t grp = idx >> 3U;
  const std::uint32_t vec = idx & 7U;
#pragma unroll
  for (int r0 = 0; r0 < kMaxRows; r0 += 2) {
    const std::uint32_t r = static_cast<std::uint32_t>(r0) + r_off;
    float s8 = 0.0f;
    if (r < a.rows && grp < num_grps) {
      const uint4 xv = *reinterpret_cast<const uint4*>(
          x_base + (static_cast<std::uint64_t>(r) * a.x_stride) + (idx * 8U));
      x_smem[r][grp][vec ^ grp] = xv;
      s8 = AffineSum8Bf16(xv);
    }
    s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 1);
    s8 += __shfl_xor_sync(0xFFFFFFFFU, s8, 2);
    if (r < a.rows && grp < num_grps && (vec & 3U) == 0U) {
      x_sum_smem[r][(grp << 1U) + (vec >> 2U)] = s8;
    }
  }
  __syncthreads();

  float acc[kMaxRows];
#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) acc[r] = 0.0f;

  if (lane_active) {
    auto compute_half = [&](int q_base, uint4 wv, float sc, float bi, std::uint32_t sum_idx) {
      float qd[kMaxRows];
#pragma unroll
      for (int r = 0; r < kMaxRows; ++r) qd[r] = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const std::uint32_t word = (q == 0) ? wv.x : (q == 1) ? wv.y : (q == 2) ? wv.z : wv.w;
        const float2 p0 = AffineUnpack2F16(word);
        const float2 p1 = AffineUnpack2F16(word >> 4U);
        const float2 p2 = AffineUnpack2F16(word >> 8U);
        const float2 p3 = AffineUnpack2F16(word >> 12U);
        const std::uint32_t swz = (static_cast<std::uint32_t>(q_base + q)) ^ sub_lane;
#pragma unroll
        for (int r = 0; r < kMaxRows; ++r) {
          if (static_cast<std::uint32_t>(r) < a.rows) {
            const uint4 xv = x_smem[r][sub_lane][swz];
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
            qd[r] += s0 + s1;
          }
        }
      }
#pragma unroll
      for (int r = 0; r < kMaxRows; ++r) {
        if (static_cast<std::uint32_t>(r) < a.rows) {
          acc[r] = fmaf(sc, qd[r], fmaf(bi, x_sum_smem[r][sum_idx], acc[r]));
        }
      }
    };

    if constexpr (kGrp32) {
      compute_half(0, wc.lo, __uint_as_float(s_bits << 16U), __uint_as_float(b_bits << 16U),
                   sub_lane << 1U);
      compute_half(4, wc.hi, __uint_as_float(s_bits & ~0xFFFFU), __uint_as_float(b_bits & ~0xFFFFU),
                   (sub_lane << 1U) + 1U);
    } else {
      const float sc = __uint_as_float(s_bits << 16U);
      const float bi = __uint_as_float(b_bits << 16U);
      compute_half(0, wc.lo, sc, bi, sub_lane << 1U);
      compute_half(4, wc.hi, sc, bi, (sub_lane << 1U) + 1U);
    }
  }
  DecodePdlLc();

#pragma unroll
  for (int r = 0; r < kMaxRows; ++r) {
    if (static_cast<std::uint32_t>(r) < a.rows) {
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], 4, 8);
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], 2, 8);
      acc[r] += __shfl_down_sync(0xFFFFFFFFU, acc[r], 1, 8);
      if (row_active && sub_lane == 0U) {
        if constexpr (kBf16Out) {
          static_cast<__nv_bfloat16*>(
              a.y_bf16)[(static_cast<std::uint64_t>(r) * a.y_stride) + out] =
              __float2bfloat16(acc[r]);
        } else {
          a.y[(static_cast<std::uint64_t>(r) * a.y_stride) + out] = acc[r];
        }
      }
    }
  }
}

template <bool kGlu>
bool TryLaunchAffineQmmSmallM(const Args& a, Stream stream);
template <bool kGrp32, bool kBf16Out>
bool TryLaunchAffineQmmSmallMBf16Io(const Args& a, cudaStream_t s);

template <bool kGrp32, bool kBf16Out>
Status LaunchAffineBf16IoVec(const Args& a, cudaStream_t s) {
  if (TryLaunchAffineQmmSmallMBf16Io<kGrp32, kBf16Out>(a, s)) {
    return Launched("llmp.decode.affine_bf16_io_vec");
  }
  const bool vec256_ok =
      ((a.w.k & 63U) == 0U) && ((reinterpret_cast<std::uintptr_t>(a.w.data) & 31U) == 0U) &&
      ((a.w.row_bytes & 31U) == 0U) &&
      (!kGrp32 ||
       (((reinterpret_cast<std::uintptr_t>(a.w.scales) & 3U) == 0U) &&
        ((a.w.scale_row_bytes & 3U) == 0U) &&
        (a.w.biases == nullptr || ((reinterpret_cast<std::uintptr_t>(a.w.biases) & 3U) == 0U))));
  bool ok = false;
  if (vec256_ok && a.w.k > 512U) {
    const dim3 grid(a.outputs);
    if (a.rows == 1U) {
      ok = AffineLaunch<128U>(AffineBf16IoVec256SplitKKernel<kGrp32, kBf16Out, 1>, grid, 0U, s, 1U,
                              a);
    } else if (a.rows == 2U) {
      ok = AffineLaunch<128U>(AffineBf16IoVec256SplitKKernel<kGrp32, kBf16Out, 2>, grid, 0U, s, 1U,
                              a);
    } else {
      ok = AffineLaunch<128U>(AffineBf16IoVec256SplitKKernel<kGrp32, kBf16Out, 4>, grid, 0U, s, 1U,
                              a);
    }
    if (!ok) return std::unexpected("llmp.decode.affine_bf16_io_vec: launch failed");
    return Launched("llmp.decode.affine_bf16_io_vec");
  }
  if (vec256_ok && a.w.k > 0U && a.w.k <= 512U) {
    const dim3 grid(Blocks(a.outputs, 16U));
    if (a.rows == 1U) {
      ok = AffineLaunch<128U>(AffineBf16IoVec256ShortKKernel<kGrp32, kBf16Out, 1>, grid, 0U, s, 1U,
                              a);
    } else if (a.rows == 2U) {
      ok = AffineLaunch<128U>(AffineBf16IoVec256ShortKKernel<kGrp32, kBf16Out, 2>, grid, 0U, s, 1U,
                              a);
    } else {
      ok = AffineLaunch<128U>(AffineBf16IoVec256ShortKKernel<kGrp32, kBf16Out, 4>, grid, 0U, s, 1U,
                              a);
    }
    if (!ok) return std::unexpected("llmp.decode.affine_bf16_io_vec: launch failed");
    return Launched("llmp.decode.affine_bf16_io_vec");
  }
  const bool sub16 = (a.w.k <= 512U);
  const dim3 grid(Blocks(a.outputs, sub16 ? 16U : 4U));
  if (sub16) {
    if (a.rows == 1U) {
      ok = AffineLaunch<256U>(AffineBf16IoVecKernel<kGrp32, kBf16Out, true, 1>, grid, 0U, s, 1U, a);
    } else if (a.rows == 2U) {
      ok = AffineLaunch<256U>(AffineBf16IoVecKernel<kGrp32, kBf16Out, true, 2>, grid, 0U, s, 1U, a);
    } else {
      ok = AffineLaunch<256U>(AffineBf16IoVecKernel<kGrp32, kBf16Out, true, 4>, grid, 0U, s, 1U, a);
    }
  } else {
    if (a.rows == 1U) {
      ok =
          AffineLaunch<128U>(AffineBf16IoVecKernel<kGrp32, kBf16Out, false, 1>, grid, 0U, s, 1U, a);
    } else if (a.rows == 2U) {
      ok =
          AffineLaunch<128U>(AffineBf16IoVecKernel<kGrp32, kBf16Out, false, 2>, grid, 0U, s, 1U, a);
    } else {
      ok =
          AffineLaunch<128U>(AffineBf16IoVecKernel<kGrp32, kBf16Out, false, 4>, grid, 0U, s, 1U, a);
    }
  }
  if (!ok) return std::unexpected("llmp.decode.affine_bf16_io_vec: launch failed");
  return Launched("llmp.decode.affine_bf16_io_vec");
}



// Q35-MLX-PF4 / F12-MLX-SPEED: 4-bit bias-mode BF16 affine dense prefill MMA kernel.
// 256x128x64 STAGES=2 (128x32/warp, 74 KiB smem, MT=8/NT=4, double-buffered af[2][4])
// for large M (rows >= 512) and 128x128x64 STAGES=4 (64x32/warp, 84 KiB smem) for
// smaller M, with conflict-free XOR-swizzled A and B codes, overlapped half-split
// uint4 scale/bias cache, cross-kk LdMatrix4 pipelining, direct-to-MMA HFMA2/F32
// decode, and L2-sized M-group swizzle.

template <int kBM, int kBN, int kStages, bool kBf16Scale = true>
constexpr std::uint32_t AffineDensePipeSharedBytes() {
  return static_cast<std::uint32_t>((kStages * kBM * kAfDenseBK * sizeof(__nv_bfloat16)) +
                                    (kStages * kBN * kAfDenseCodeStride) +
                                    (kStages * kBN * (kBf16Scale ? 1 : 2) * sizeof(uint2)));
}

template <int kBM, int kBN, int kStages, bool kBf16In, bool kBf16Scale, bool kBf16Out,
          bool kGlu = false, bool kZeroPoint = false>
__global__ void __launch_bounds__(kAfDenseThreads, (kBM == 128 && kStages == 2) ? 2 : 1)
    AffineDensePipeKernel(const Args a, const std::uint32_t l2_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kMt = (kBM / 2) / 16;  // 8 (128 rows/warp) or 4 (64 rows/warp)
  constexpr int kNt = (kBN / 4) / 8;   // 4 (32 cols/warp)
  constexpr int kSbRowStride = kBf16Scale ? 1 : 2;
  extern __shared__ __align__(16) std::uint8_t dense_smem[];
  auto* const as_base = reinterpret_cast<__nv_bfloat16*>(dense_smem);
  std::uint8_t* const b_codes_base =
      dense_smem + (kStages * kBM * kAfDenseBK * sizeof(__nv_bfloat16));
  auto* const b_sb_base =
      reinterpret_cast<uint2*>(b_codes_base + (kStages * kBN * kAfDenseCodeStride));
  const auto as_stage = [&](int stage) -> __nv_bfloat16* {
    return as_base + (stage * kBM * kAfDenseBK);
  };
  const auto bc_stage = [&](int stage) -> std::uint8_t* {
    return b_codes_base + (stage * kBN * kAfDenseCodeStride);
  };
  const auto sb_stage = [&](int stage) -> uint2* {
    return b_sb_base + (stage * kBN * kSbRowStride);
  };

  const Operand& w = a.w;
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
  const std::uint32_t n0 = tile_n * static_cast<std::uint32_t>(kGlu ? (kBN / 2) : kBN);
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = warp_id >> 2U;  // 0..1
  const std::uint32_t wn = warp_id & 3U;   // 0..3
  const std::uint32_t g = lane >> 2U;      // 0..7
  const std::uint32_t q = lane & 3U;       // 0..3

  const std::uint32_t steps = w.k / kAfDenseBK;
  const bool grp32 = (w.group == 32U);

  // B loader geometry: 2 threads/row (br = tid >> 1, half = tid & 1), 1 x 16B copy/thread.
  // For kGlu, each warp's 32 B rows hold 16 gate rows (nt = 0, 1) followed by
  // the same 16 up rows (nt = 2, 3) so SwiGLU runs purely in registers.
  const std::uint32_t br = tid >> 1U;
  const std::uint32_t half = tid & 1U;
  const bool b_up = kGlu && ((br & 16U) != 0U);
  const std::uint32_t bn = kGlu ? (n0 + ((br >> 5U) * 16U) + (br & 15U)) : (n0 + br);
  const bool b_live = bn < a.outputs;
  const Operand& bw = b_up ? a.w2 : a.w;
  const bool b_aligned16 =
      ((reinterpret_cast<std::uintptr_t>(bw.data) & 15U) == 0U) && ((bw.row_bytes & 15U) == 0U);
  const std::uint8_t b_elem = bw.scale_type & kAffineScaleElement;
  const std::uint32_t b_elem_bytes = (b_elem == 3U) ? 4U : 2U;
  const std::uint32_t b_row = (b_up ? a.first2 : a.first) + (b_live ? bn : 0U);
  const std::uint8_t* const b_row_data =
      bw.data + (static_cast<std::uint64_t>(b_row) * bw.row_bytes);
  const std::uint64_t b_scale_row =
      static_cast<std::uint64_t>(b_row) * static_cast<std::uint64_t>(bw.scale_row_bytes);

  // A loader geometry (kAfDenseBK == 64: 8 chunks of 8 BF16s/row, or 16 chunks of 4 F32s/row).
  const std::uint32_t arow0 = kBf16In ? (tid >> 3U) : (tid >> 4U);
  const std::uint32_t acol8 = kBf16In ? (tid & 7U) : ((tid & 15U) >> 1U);
  const std::uint32_t acol_f32 = (tid & 15U) * 4U;
  const std::uint32_t sub4 = (tid & 1U) * 4U;
  const auto* const x_bf16 = static_cast<const __nv_bfloat16*>(a.x_bf16);
  const bool a_full = (m0 + static_cast<std::uint32_t>(kBM)) <= a.rows;
  const __nv_bfloat16* const a_bf16_base =
      kBf16In ? (x_bf16 + (static_cast<std::uint64_t>(m0 + arow0) * a.x_stride) + (acol8 * 8U))
              : nullptr;
  const std::uint64_t a_stride32 = static_cast<std::uint64_t>(32U) * a.x_stride;

  // half == 0 caches 8 BF16 scales; half == 1 caches 8 BF16 biases (or handles zero-point).
  // Issued in issue_async and consumed in commit_sb after the current stage's MMAs.
  const std::uint64_t b_zero_row =
      kZeroPoint ? (((static_cast<std::uint64_t>(bw.k / bw.group) * 4U) + 7U) / 8U) : 0ULL;
  const std::uint8_t* const b_zp_ptr =
      (kZeroPoint && bw.biases != nullptr)
          ? (bw.biases + (static_cast<std::uint64_t>(b_row) * b_zero_row))
          : nullptr;
  const std::uint8_t* const sb_ptr =
      kZeroPoint ? bw.scales : ((half == 0U) ? bw.scales : bw.biases);
  const bool sb_vec8 = kBf16Scale && (bw.group == 128U || bw.group == 64U || bw.group == 32U) &&
                       ((bw.scale_row_bytes & 15U) == 0U) &&
                       ((reinterpret_cast<std::uintptr_t>(bw.scales) & 15U) == 0U) &&
                       (kZeroPoint || bw.biases == nullptr ||
                        ((reinterpret_cast<std::uintptr_t>(bw.biases) & 15U) == 0U));
  const bool grp128 = (bw.group == 128U);
  uint4 sb_cache = make_uint4(0U, 0U, 0U, 0U);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const bool stream_b = (grid_m <= 2U) && (static_cast<std::uint64_t>(a.outputs) * bw.row_bytes) >
                                              kAffineStreamWeightsBytes;
  const std::uint64_t l2_evict_policy = stream_b ? MakeL2EvictFirstPolicy() : 0ULL;
#else
  constexpr bool stream_b = false;
  constexpr std::uint64_t l2_evict_policy = 0ULL;
#endif

  auto issue_async = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * kAfDenseBK;
    // 1. B raw 4-bit codes via cp.async.cg (XOR-swizzled by (br >> 2) & 1 for 0 bank conflicts).
    const std::uint32_t swz_half = half ^ ((br >> 2U) & 1U);
    std::uint8_t* const b_dst = bc_stage(stage) + (br * kAfDenseCodeStride) + (swz_half * 16U);
    if (b_live) {
      const std::uint8_t* const b_src = b_row_data + (st * 32U) + (half * 16U);
      if (b_aligned16) {
        if (stream_b) {
          CpAsync16EvictFirst(b_dst, b_src, l2_evict_policy);
        } else {
          CpAsync16(b_dst, b_src);
        }
      } else {
        const uint2 lo = __ldg(reinterpret_cast<const uint2*>(b_src));
        const uint2 hi = __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
        *reinterpret_cast<uint2*>(b_dst) = lo;
        *reinterpret_cast<uint2*>(b_dst + 8U) = hi;
      }
    } else {
      *reinterpret_cast<uint4*>(b_dst) = make_uint4(0U, 0U, 0U, 0U);
    }
    // 2. A tile into XOR-swizzled smem (issued before scales so DMA starts immediately).
    __nv_bfloat16* const a_stage = as_stage(stage);
    if constexpr (kBf16In) {
      constexpr int kARows = kBM / 32;
      const __nv_bfloat16* a_src = a_bf16_base + k0;
      if (a_full) {
#pragma unroll
        for (int i = 0; i < kARows; ++i) {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          CpAsync16(a_stage + (r * kAfDenseBK) + (s_c8 * 8U), a_src);
          a_src += a_stride32;
        }
      } else {
#pragma unroll
        for (int i = 0; i < kARows; ++i) {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          __nv_bfloat16* const a_dst = a_stage + (r * kAfDenseBK) + (s_c8 * 8U);
          if (m0 + r < a.rows) {
            CpAsync16(a_dst, a_src);
          } else {
            *reinterpret_cast<uint4*>(a_dst) = make_uint4(0U, 0U, 0U, 0U);
          }
          a_src += a_stride32;
        }
      }
    } else {
      constexpr int kARows = kBM / 16;
#pragma unroll
      for (int i = 0; i < kARows; ++i) {
        const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 16U);
        const std::uint32_t s_c8 = acol8 ^ (r & 7U);
        __nv_bfloat16* const a_dst = a_stage + (r * kAfDenseBK) + (s_c8 * 8U) + sub4;
        const float4 v =
            (m0 + r < a.rows)
                ? __ldg(reinterpret_cast<const float4*>(
                      a.x + (static_cast<std::uint64_t>(m0 + r) * a.x_stride) + k0 + acol_f32))
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<uint2*>(a_dst) = make_uint2(decode::PackPair<__nv_bfloat16>(v.x, v.y),
                                                      decode::PackPair<__nv_bfloat16>(v.z, v.w));
      }
    }
    CpAsyncCommit();
    // 3. Issue non-blocking 8-group scale/bias uint4 load (overlapped with current stage's MMAs).
    if constexpr (kBf16Scale) {
      if (b_live && (!kZeroPoint || half == 0U) && sb_ptr != nullptr) {
        const bool vec8_ok = sb_vec8 && (grp32    ? (((st & ~3U) + 4U) <= steps)
                                         : grp128 ? ((((st >> 1U) & ~7U) + 8U) <= (steps >> 1U))
                                                  : (((st & ~7U) + 8U) <= steps));
        if (vec8_ok) {
          const std::uint32_t reload = grp32 ? (st & 3U) : (grp128 ? (st & 15U) : (st & 7U));
          if (reload == 0U) {
            const std::uint64_t at =
                b_scale_row +
                (static_cast<std::uint64_t>(grp32 ? (st * 2U) : (grp128 ? (st >> 1U) : st)) * 2U);
            sb_cache = stream_b ? LoadGlobalEvictFirstU4(sb_ptr + at, l2_evict_policy)
                                : __ldg(reinterpret_cast<const uint4*>(sb_ptr + at));
          }
        }
      }
    }
  };

  auto commit_sb = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * kAfDenseBK;
    uint2* const sb_dst = sb_stage(stage);
    if constexpr (kBf16Scale) {
      std::uint32_t packed = 0U;
      if constexpr (kZeroPoint) {
        if (half == 1U) {
          if (b_live) {
            if (b_zp_ptr == nullptr) {
              packed = Element2<__nv_bfloat16>::kMagic | 8U | (8U << 16U);  // 128 + 8 in each BF16
            } else if (grp32) {
              const std::uint32_t g0 = k0 / 32U;
              const std::uint32_t zb0 = __ldg(b_zp_ptr + (g0 >> 1U));
              const std::uint32_t z0 = (g0 & 1U) != 0U ? ((zb0 >> 4U) & 15U) : (zb0 & 15U);
              const std::uint32_t g1 = g0 + 1U;
              const std::uint32_t zb1 = __ldg(b_zp_ptr + (g1 >> 1U));
              const std::uint32_t z1 = (g1 & 1U) != 0U ? ((zb1 >> 4U) & 15U) : (zb1 & 15U);
              packed = Element2<__nv_bfloat16>::kMagic | z0 | (z1 << 16U);
            } else {
              const std::uint32_t grp = k0 / bw.group;
              const std::uint32_t zb = __ldg(b_zp_ptr + (grp >> 1U));
              const std::uint32_t z = (grp & 1U) != 0U ? ((zb >> 4U) & 15U) : (zb & 15U);
              packed = Element2<__nv_bfloat16>::kMagic | z | (z << 16U);
            }
          } else {
            packed = Element2<__nv_bfloat16>::kMagic;
          }
          reinterpret_cast<std::uint32_t*>(sb_dst)[(br * 2U) + 1U] = packed;
          return;
        }
      }
      if (b_live && sb_ptr != nullptr) {
        const bool vec8_ok = sb_vec8 && (grp32    ? (((st & ~3U) + 4U) <= steps)
                                         : grp128 ? ((((st >> 1U) & ~7U) + 8U) <= (steps >> 1U))
                                                  : (((st & ~7U) + 8U) <= steps));
        if (vec8_ok) {
          if (grp32) {
            const std::uint32_t widx = st & 3U;
            packed = (widx == 0U)   ? sb_cache.x
                     : (widx == 1U) ? sb_cache.y
                     : (widx == 2U) ? sb_cache.z
                                    : sb_cache.w;
          } else {
            const std::uint32_t idx = grp128 ? ((st >> 1U) & 7U) : (st & 7U);
            const std::uint32_t widx = idx >> 1U;
            const std::uint32_t sw = (widx == 0U)   ? sb_cache.x
                                     : (widx == 1U) ? sb_cache.y
                                     : (widx == 2U) ? sb_cache.z
                                                    : sb_cache.w;
            packed = SplatBf16Half(sw, (idx & 1U) != 0U);
          }
        } else {
          if (grp32) {
            const std::uint32_t g0 = k0 / 32U;
            const std::uint64_t at0 = b_scale_row + (static_cast<std::uint64_t>(g0) * 2U);
            const std::uint32_t v0 = AffineScalarBits(sb_ptr + at0, 2U);
            const std::uint32_t v1 = AffineScalarBits(sb_ptr + at0 + 2U, 2U);
            packed = v0 | (v1 << 16U);
          } else {
            const std::uint32_t grp = k0 / bw.group;
            const std::uint64_t at = b_scale_row + (static_cast<std::uint64_t>(grp) * 2U);
            const std::uint32_t v0 = AffineScalarBits(sb_ptr + at, 2U);
            packed = v0 | (v0 << 16U);
          }
        }
      }
      reinterpret_cast<std::uint32_t*>(sb_dst)[(br * 2U) + half] = packed;
    } else {
      if (grp32 || half == 0U) {
        if (b_live) {
          const std::uint32_t grp = (k0 + (half * 32U)) / bw.group;
          const std::uint64_t at = b_scale_row + (static_cast<std::uint64_t>(grp) * b_elem_bytes);
          const std::uint32_t s_bits = AffineScalarBits(bw.scales + at, b_elem);
          const float sv = AffineScalar(s_bits, b_elem);
          float bv = 0.0f;
          if constexpr (kZeroPoint) {
            std::uint32_t z = 8U;
            if (b_zp_ptr != nullptr) {
              const std::uint32_t zb = __ldg(b_zp_ptr + (grp >> 1U));
              z = (grp & 1U) != 0U ? ((zb >> 4U) & 15U) : (zb & 15U);
            }
            bv = -static_cast<float>(z) * sv;
          } else if (bw.biases != nullptr) {
            const std::uint32_t b_bits = AffineScalarBits(bw.biases + at, b_elem);
            bv = AffineScalar(b_bits, b_elem);
            if ((bw.scale_type & kAffineFractionalOffset) != 0U) bv *= sv;
          }
          sb_dst[(br * 2U) + half] = make_uint2(__float_as_uint(sv), __float_as_uint(bv));
        } else {
          sb_dst[(br * 2U) + half] = make_uint2(0U, 0U);
        }
      }
    }
  };

  float c[kMt][kNt][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
      for (int l = 0; l < 4; ++l) c[mt][nt][l] = 0.0f;

  // Prologue: prime kStages - 1 stages in flight.
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (static_cast<std::uint32_t>(s) < steps) {
      issue_async(static_cast<std::uint32_t>(s), s);
      commit_sb(static_cast<std::uint32_t>(s), s);
    } else {
      CpAsyncCommit();
    }
  }

  const std::uint32_t row_b_base = (wn * static_cast<std::uint32_t>(kBN / 4)) + g;
  const std::uint32_t b_swz = (g & 4U) << 2U;  // 0 for g=0..3, 16 for g=4..7
  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kBM / 2)) + (lane & 15U);
  const std::uint32_t lane_r7 = lane & 7U;
  const std::uint32_t lane_c8 = lane >> 4U;

  for (std::uint32_t st = 0; st < steps; ++st) {
    CpAsyncWait<kStages - 2>();
    __syncthreads();
    const std::uint32_t nxt_st = st + static_cast<std::uint32_t>(kStages - 1);
    const int nxt_stage = static_cast<int>(nxt_st % static_cast<std::uint32_t>(kStages));
    if (nxt_st < steps) {
      issue_async(nxt_st, nxt_stage);
    } else {
      CpAsyncCommit();
    }

    const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
    const __nv_bfloat16* const a_cur = as_stage(cur);
    const std::uint8_t* const bc_cur = bc_stage(cur);
    const uint2* const sb_cur = sb_stage(cur);

    uint2 sb_raw[kNt];
    uint2 sb[kNt];
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      if constexpr (kBf16Scale) {
        sb_raw[nt] = sb_cur[row_b_base + (static_cast<std::uint32_t>(nt) * 8U)];
        sb[nt] = grp32 ? make_uint2(SplatBf16Half(sb_raw[nt].x, false),
                                    SplatBf16Half(sb_raw[nt].y, false))
                       : sb_raw[nt];
      } else {
        sb[nt] = sb_cur[(row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * 2U];
      }
    }

    std::uint32_t af[2][4];
    {
      const std::uint32_t s_c8_0 = lane_c8 ^ lane_r7;
      LdMatrix4(af[0], a_cur + (a_row_base * kAfDenseBK) + (s_c8_0 * 8U));
    }

#pragma unroll
    for (int kk = 0; kk < kAfDenseBK; kk += 16) {
      if (grp32 && kk == 32) {
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          if constexpr (kBf16Scale) {
            sb[nt] =
                make_uint2(SplatBf16Half(sb_raw[nt].x, true), SplatBf16Half(sb_raw[nt].y, true));
          } else {
            sb[nt] = sb_cur[((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * 2U) + 1U];
          }
        }
      }
      const std::uint32_t s_c8 = ((static_cast<std::uint32_t>(kk) >> 3U) + lane_c8) ^ lane_r7;
      const std::uint32_t s_c8_nxt =
          ((static_cast<std::uint32_t>(kk + 16) >> 3U) + lane_c8) ^ lane_r7;
      const std::uint32_t boff = ((static_cast<std::uint32_t>(kk) >> 1U) + q) ^ b_swz;
      std::uint32_t b0[kNt];
      std::uint32_t b1[kNt];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t bidx =
            ((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * kAfDenseCodeStride) + boff;
        const std::uint32_t p0 = bc_cur[bidx];
        const std::uint32_t p1 = bc_cur[bidx + 4U];
        if constexpr (kBf16Scale) {
          if constexpr (kZeroPoint) {
            b0[nt] = AffineDecodePairBf16Zp(p0, sb[nt].x, sb[nt].y);
            b1[nt] = AffineDecodePairBf16Zp(p1, sb[nt].x, sb[nt].y);
          } else {
            b0[nt] = AffineDecodePairBf16(p0, sb[nt].x, sb[nt].y);
            b1[nt] = AffineDecodePairBf16(p1, sb[nt].x, sb[nt].y);
          }
        } else {
          const float sx = __uint_as_float(sb[nt].x);
          const float sy = __uint_as_float(sb[nt].y);
          b0[nt] = PackBf16PairF32(fmaf(sx, static_cast<float>(p0 & 15U), sy),
                                   fmaf(sx, static_cast<float>(p0 >> 4U), sy));
          b1[nt] = PackBf16PairF32(fmaf(sx, static_cast<float>(p1 & 15U), sy),
                                   fmaf(sx, static_cast<float>(p1 >> 4U), sy));
        }
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        if (mt + 1 < kMt) {
          LdMatrix4(af[(mt + 1) & 1],
                    a_cur +
                        ((a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U)) * kAfDenseBK) +
                        (s_c8 * 8U));
        } else if (kk + 16 < kAfDenseBK) {
          LdMatrix4(af[(mt + 1) & 1], a_cur + (a_row_base * kAfDenseBK) + (s_c8_nxt * 8U));
        }
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          Mma<__nv_bfloat16>(c[mt][nt], af[mt & 1], b0[nt], b1[nt]);
        }
      }
    }

    if (nxt_st < steps) {
      commit_sb(nxt_st, nxt_stage);
    }
  }
  CpAsyncWait<0>();
  __syncthreads();

  // Epilogue: vectorized float2 / packed BF16 stores where aligned.
  auto store_pair = [&](std::uint32_t row, std::uint32_t col, float v0, float v1) {
    if (row >= a.rows || col >= a.outputs) return;
    if constexpr (kBf16Out) {
      __nv_bfloat16* const dst = static_cast<__nv_bfloat16*>(a.y_bf16) +
                                 (static_cast<std::uint64_t>(row) * a.y_stride) + col;
      if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 3U) == 0U)) {
        *reinterpret_cast<std::uint32_t*>(dst) = PackBf16PairF32(v0, v1);
      } else {
        dst[0] = FromFloat<__nv_bfloat16>(v0);
        if (col + 1U < a.outputs) dst[1] = FromFloat<__nv_bfloat16>(v1);
      }
    } else {
      float* const dst = a.y + (static_cast<std::uint64_t>(row) * a.y_stride) + col;
      if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
        if (a.rows >= 512U) {
          __stcs(reinterpret_cast<float2*>(dst), make_float2(v0, v1));
        } else {
          *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
        }
      } else {
        dst[0] = v0;
        if (col + 1U < a.outputs) dst[1] = v1;
      }
    }
  };
  if constexpr (kGlu) {
#pragma unroll
    for (int nt = 0; nt < kNt / 2; ++nt) {
      const std::uint32_t col = n0 + (wn * static_cast<std::uint32_t>(kBN / 8)) +
                                (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
      const float rsg0 = (col < a.outputs) ? RowScale(a.w, a.first + col) : 1.0f;
      const float rsg1 = (col + 1U < a.outputs) ? RowScale(a.w, a.first + col + 1U) : 1.0f;
      const float rsu0 = (col < a.outputs) ? RowScale(a.w2, a.first2 + col) : 1.0f;
      const float rsu1 = (col + 1U < a.outputs) ? RowScale(a.w2, a.first2 + col + 1U) : 1.0f;
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const std::uint32_t r0 = m0 + (wm * static_cast<std::uint32_t>(kBM / 2)) +
                                 (static_cast<std::uint32_t>(mt) * 16U) + g;
        store_pair(r0, col, GgmlFastSwiGlu(c[mt][nt][0] * rsg0, c[mt][nt + (kNt / 2)][0] * rsu0),
                   GgmlFastSwiGlu(c[mt][nt][1] * rsg1, c[mt][nt + (kNt / 2)][1] * rsu1));
        store_pair(r0 + 8U, col,
                   GgmlFastSwiGlu(c[mt][nt][2] * rsg0, c[mt][nt + (kNt / 2)][2] * rsu0),
                   GgmlFastSwiGlu(c[mt][nt][3] * rsg1, c[mt][nt + (kNt / 2)][3] * rsu1));
      }
    }
  } else {
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      const std::uint32_t col = n0 + (wn * static_cast<std::uint32_t>(kBN / 4)) +
                                (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
      const float rs0 = (col < a.outputs) ? RowScale(w, a.first + col) : 1.0f;
      const float rs1 = (col + 1U < a.outputs) ? RowScale(w, a.first + col + 1U) : 1.0f;
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const std::uint32_t r0 = m0 + (wm * static_cast<std::uint32_t>(kBM / 2)) +
                                 (static_cast<std::uint32_t>(mt) * 16U) + g;
        store_pair(r0, col, c[mt][nt][0] * rs0, c[mt][nt][1] * rs1);
        store_pair(r0 + 8U, col, c[mt][nt][2] * rs0, c[mt][nt][3] * rs1);
      }
    }
  }
#else
  (void)a;
  (void)l2_group;
#endif
}

// W20B: Unified small-M (M = 1..16) contiguous-row register-direct Tensor-Core
// 4-bit bias-mode BF16-scale affine QMM kernels. Each 4 consecutive lanes
// (q = 0..3) issue a 128-byte contiguous L1::no_allocate.L2::256B weight burst
// along one output row (K_STEP = 256, rows g and g+8) and broadcast packed
// weight words directly to m16n8k16 BF16 MMA via intra-quad __shfl_sync with
// zero SMEM weight bounce. For M <= 8, kNWarps=1 split-K warps stride across K
// (512B contiguous per row across 4 warps) with zero __syncthreads() in the
// K-loop, 79 regs, and STACK:0.
inline constexpr int kQmmContigXStride =
    128 + 4;  // 128 uint32_t (256 BF16) + 4 pad (0 bank conflicts)

__device__ __forceinline__ std::uint32_t AffineUnpackCenterBf16(std::uint32_t byte_val) {
  constexpr std::uint32_t kMagic = Element2<__nv_bfloat16>::kMagic;
  constexpr std::uint32_t kCenter = kMagic | 8U | (8U << 16U);  // 128.0f + 8.0f in each BF16
  const std::uint32_t b = byte_val & 0xFFU;
  const std::uint32_t m_bits = (((b | (b << 12U)) & 0x000F000FU) | kMagic);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  std::uint32_t q_bits = 0U;
  asm("sub.rn.bf16x2 %0, %1, %2;\n" : "=r"(q_bits) : "r"(m_bits), "r"(kCenter));
  return q_bits;
#else
  __nv_bfloat162 m, ctr;
  memcpy(&m, &m_bits, 4);
  memcpy(&ctr, &kCenter, 4);
  const __nv_bfloat162 r = __hsub2(m, ctr);
  std::uint32_t out = 0U;
  memcpy(&out, &r, 4);
  return out;
#endif
}

template <int kTileM, int kNWarps, int kKWarps, bool kGrp32, bool kBf16In, bool kBf16Out, bool kGlu>
__global__ void __launch_bounds__((kNWarps * kKWarps) * 32,
                                  (kNWarps == 1 && kKWarps == 4 && kTileM <= 8 && !kGlu)
                                      ? 6
                                      : ((kNWarps == 1 && kKWarps == 2 && kTileM <= 8 && !kGlu)
                                             ? 8
                                             : 4)) AffineQmmVec256Kernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kMt = (kTileM + 7) / 8;
  constexpr int kBN = kNWarps * 16;
  constexpr int kWSlots = kGlu ? 32 : 16;
  constexpr int kSubG = kGrp32 ? 8 : 4;
  constexpr int kXBufs = (kNWarps == 1) ? kKWarps : 2;
  constexpr bool kDblBufW = (kNWarps > 1 && !(kTileM > 8 && kGrp32));
  constexpr bool kStridedK = (kNWarps == 1 && kKWarps > 1);
  union Smem {
    struct {
      std::uint32_t x[kXBufs][kTileM][kQmmContigXStride];
      float x_sum[kXBufs][kSubG][kTileM];
    } pipe;
    float red[kKWarps][kTileM][kWSlots];
  };
  __shared__ __align__(16) Smem sm;

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wn = (kNWarps == 1) ? 0U : warp;
  const std::uint32_t wk = (kKWarps == 1) ? 0U : warp;
  const std::uint32_t g = lane >> 2U;  // 0..7
  const std::uint32_t q = lane & 3U;   // 0..3
  const std::uint32_t shift = q << 3U;

  const std::uint32_t n0 = (blockIdx.x * static_cast<std::uint32_t>(kBN)) + (wn * 16U);
  const bool live0 = (n0 + g) < a.outputs;
  const bool live1 = (n0 + g + 8U) < a.outputs;

  const std::uint32_t r0 = a.first + (live0 ? (n0 + g) : 0U);
  const std::uint32_t r1 = a.first + (live1 ? (n0 + g + 8U) : 0U);
  const std::uint8_t* const w0_row = a.w.data + (static_cast<std::uint64_t>(r0) * a.w.row_bytes);
  const std::uint8_t* const s0_row =
      a.w.scales + (static_cast<std::uint64_t>(r0) * a.w.scale_row_bytes);
  const std::uint8_t* const b0_row =
      a.w.biases != nullptr ? a.w.biases + (static_cast<std::uint64_t>(r0) * a.w.scale_row_bytes)
                            : nullptr;
  const std::uint64_t w0_delta = static_cast<std::uint64_t>(r1 - r0) * a.w.row_bytes;
  const std::uint64_t s0_delta = static_cast<std::uint64_t>(r1 - r0) * a.w.scale_row_bytes;

  const std::uint32_t r2 = kGlu ? (a.first2 + (live0 ? (n0 + g) : 0U)) : 0U;
  const std::uint32_t r3 = kGlu ? (a.first2 + (live1 ? (n0 + g + 8U) : 0U)) : 0U;
  const std::uint8_t* const w2_row =
      kGlu ? (a.w2.data + (static_cast<std::uint64_t>(r2) * a.w2.row_bytes)) : nullptr;
  const std::uint8_t* const s2_row =
      kGlu ? (a.w2.scales + (static_cast<std::uint64_t>(r2) * a.w2.scale_row_bytes)) : nullptr;
  const std::uint8_t* const b2_row =
      (kGlu && a.w2.biases != nullptr)
          ? (a.w2.biases + (static_cast<std::uint64_t>(r2) * a.w2.scale_row_bytes))
          : nullptr;
  const std::uint64_t w2_delta =
      kGlu ? (static_cast<std::uint64_t>(r3 - r2) * a.w2.row_bytes) : 0ULL;
  const std::uint64_t s2_delta =
      kGlu ? (static_cast<std::uint64_t>(r3 - r2) * a.w2.scale_row_bytes) : 0ULL;

  const std::uint32_t total_g64 = a.w.k >> 6U;
  const std::uint32_t total_steps = (total_g64 + 3U) >> 2U;
  const std::uint32_t total_k_warps = gridDim.y * static_cast<std::uint32_t>(kKWarps);
  const std::uint32_t global_wk = (blockIdx.y * static_cast<std::uint32_t>(kKWarps)) + wk;
  const std::uint32_t st_begin =
      kStridedK ? global_wk : ((total_steps * global_wk) / total_k_warps);
  const std::uint32_t st_end =
      kStridedK ? total_steps : ((total_steps * (global_wk + 1U)) / total_k_warps);
  const std::uint32_t st_inc = kStridedK ? total_k_warps : 1U;
  if (st_begin < st_end && q == 0U) {
    const std::uint32_t g64 = st_begin * 4U;
    if (g64 < total_g64) {
      const std::uint64_t woff = static_cast<std::uint64_t>(g64) << 5U;
      if (live0) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(w0_row + woff));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(s0_row));
        if (b0_row != nullptr) asm volatile("prefetch.global.L2 [%0];" ::"l"(b0_row));
      }
      if (live1) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(w0_row + w0_delta + woff));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(s0_row + s0_delta));
        if (b0_row != nullptr) asm volatile("prefetch.global.L2 [%0];" ::"l"(b0_row + s0_delta));
      }
      if constexpr (kGlu) {
        if (live0) asm volatile("prefetch.global.L2 [%0];" ::"l"(w2_row + woff));
        if (live1) asm volatile("prefetch.global.L2 [%0];" ::"l"(w2_row + w2_delta + woff));
      }
    }
  }
  DecodePdlSync();
  const auto* const x_bf16 = static_cast<const __nv_bfloat16*>(a.x_bf16);

  auto load_pair = [&](std::uint32_t st, const std::uint8_t* wr, const std::uint8_t* sr,
                       const std::uint8_t* br, std::uint64_t wd, std::uint64_t sd, AffineVec256& w0,
                       AffineVec256& w1, std::uint32_t& sv0, std::uint32_t& bv0, std::uint32_t& sv1,
                       std::uint32_t& bv1) {
    const std::uint32_t g64 = (st * 4U) + q;
    if (g64 < total_g64) {
      const std::uint64_t woff = static_cast<std::uint64_t>(g64) << 5U;
      if (live0) {
        w0 = LoadAffine256NoAlloc(wr + woff);
        if constexpr (kGrp32) {
          sv0 = __ldg(reinterpret_cast<const std::uint32_t*>(sr) + g64);
          bv0 = (br != nullptr) ? __ldg(reinterpret_cast<const std::uint32_t*>(br) + g64) : 0U;
        } else {
          const std::uint16_t s16 = __ldg(reinterpret_cast<const std::uint16_t*>(sr) + g64);
          const std::uint16_t b16 =
              (br != nullptr) ? __ldg(reinterpret_cast<const std::uint16_t*>(br) + g64) : 0U;
          sv0 = static_cast<std::uint32_t>(s16) | (static_cast<std::uint32_t>(b16) << 16U);
          bv0 = 0U;
        }
      } else {
        w0.lo = make_uint4(0U, 0U, 0U, 0U);
        w0.hi = make_uint4(0U, 0U, 0U, 0U);
        sv0 = 0U;
        bv0 = 0U;
      }
      if (live1) {
        w1 = LoadAffine256NoAlloc(wr + wd + woff);
        if constexpr (kGrp32) {
          sv1 = __ldg(reinterpret_cast<const std::uint32_t*>(sr + sd) + g64);
          bv1 = (br != nullptr) ? __ldg(reinterpret_cast<const std::uint32_t*>(br + sd) + g64) : 0U;
        } else {
          const std::uint16_t s16 = __ldg(reinterpret_cast<const std::uint16_t*>(sr + sd) + g64);
          const std::uint16_t b16 =
              (br != nullptr) ? __ldg(reinterpret_cast<const std::uint16_t*>(br + sd) + g64) : 0U;
          sv1 = static_cast<std::uint32_t>(s16) | (static_cast<std::uint32_t>(b16) << 16U);
          bv1 = 0U;
        }
      } else {
        w1.lo = make_uint4(0U, 0U, 0U, 0U);
        w1.hi = make_uint4(0U, 0U, 0U, 0U);
        sv1 = 0U;
        bv1 = 0U;
      }
    } else {
      w0.lo = make_uint4(0U, 0U, 0U, 0U);
      w0.hi = make_uint4(0U, 0U, 0U, 0U);
      sv0 = 0U;
      bv0 = 0U;
      w1.lo = make_uint4(0U, 0U, 0U, 0U);
      w1.hi = make_uint4(0U, 0U, 0U, 0U);
      sv1 = 0U;
      bv1 = 0U;
    }
  };

  auto stage_x_row = [&](std::uint32_t x_slot, std::uint32_t xr, std::uint32_t xc,
                         std::uint32_t k0) {
    float sx = 0.0f;
    if (xr < a.rows) {
      const std::uint32_t k_idx = k0 + (xc * 8U);
      uint4 xv = make_uint4(0U, 0U, 0U, 0U);
      if (k_idx < a.w.k) {
        if constexpr (kBf16In) {
          xv = *reinterpret_cast<const uint4*>(
              x_bf16 + (static_cast<std::uint64_t>(xr) * a.x_stride) + k_idx);
          sx = AffineSum8Bf16(xv);
        } else {
          const float* const xp = a.x + (static_cast<std::uint64_t>(xr) * a.x_stride) + k_idx;
          const float4 v0 = *reinterpret_cast<const float4*>(xp);
          const float4 v1 = *reinterpret_cast<const float4*>(xp + 4U);
          xv = make_uint4(PackBf16PairF32(v0.x, v0.y), PackBf16PairF32(v0.z, v0.w),
                          PackBf16PairF32(v1.x, v1.y), PackBf16PairF32(v1.z, v1.w));
          sx = AffineSum8Bf16(xv);
        }
      }
      *reinterpret_cast<uint4*>(&sm.pipe.x[x_slot][xr][xc * 4U]) = xv;
    }
    sx += __shfl_xor_sync(0xFFFFFFFFU, sx, 1);
    sx += __shfl_xor_sync(0xFFFFFFFFU, sx, 2);
    if constexpr (!kGrp32) {
      sx += __shfl_xor_sync(0xFFFFFFFFU, sx, 4);
      if (xr < a.rows && (xc & 7U) == 0U) sm.pipe.x_sum[x_slot][xc >> 3U][xr] = sx;
    } else {
      if (xr < a.rows && (xc & 3U) == 0U) sm.pipe.x_sum[x_slot][xc >> 2U][xr] = sx;
    }
  };

  auto mma_accumulate = [&](std::uint32_t xs_idx, const AffineVec256& w0, const AffineVec256& w1,
                            std::uint32_t sv0, std::uint32_t bv0, std::uint32_t sv1,
                            std::uint32_t bv1, float (&acc)[kMt][4]) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const std::uint32_t sv0_h = __shfl_sync(0xFFFFFFFFU, sv0, h, 4);
      const std::uint32_t sv1_h = __shfl_sync(0xFFFFFFFFU, sv1, h, 4);
      std::uint32_t bv0_h = 0U;
      std::uint32_t bv1_h = 0U;
      if constexpr (kGrp32) {
        bv0_h = __shfl_sync(0xFFFFFFFFU, bv0, h, 4);
        bv1_h = __shfl_sync(0xFFFFFFFFU, bv1, h, 4);
      }
      auto run_half = [&](int sub, std::uint32_t wa0, std::uint32_t wb0, std::uint32_t wa1,
                          std::uint32_t wb1, std::uint32_t wc0, std::uint32_t wd0,
                          std::uint32_t wc1, std::uint32_t wd1, float (&part)[kMt][4]) {
        {
          const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, wa0, h, 4);
          const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, wb0, h, 4);
          const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, wa1, h, 4);
          const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, wb1, h, 4);
          const std::uint32_t af[4] = {
              AffineUnpackCenterBf16(u0 >> shift), AffineUnpackCenterBf16(v0 >> shift),
              AffineUnpackCenterBf16(u1 >> shift), AffineUnpackCenterBf16(v1 >> shift)};
          const std::uint32_t xoff =
              (static_cast<std::uint32_t>(h) * 32U) + (static_cast<std::uint32_t>(sub) * 16U) + q;
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            const std::uint32_t xr = (static_cast<std::uint32_t>(mt) * 8U) + g;
            const std::uint32_t xb0 = (xr < a.rows) ? sm.pipe.x[xs_idx][xr][xoff] : 0U;
            const std::uint32_t xb1 = (xr < a.rows) ? sm.pipe.x[xs_idx][xr][xoff + 4U] : 0U;
            Mma<__nv_bfloat16>(part[mt], af, xb0, xb1);
          }
        }
        {
          const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, wc0, h, 4);
          const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, wd0, h, 4);
          const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, wc1, h, 4);
          const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, wd1, h, 4);
          const std::uint32_t af[4] = {
              AffineUnpackCenterBf16(u0 >> shift), AffineUnpackCenterBf16(v0 >> shift),
              AffineUnpackCenterBf16(u1 >> shift), AffineUnpackCenterBf16(v1 >> shift)};
          const std::uint32_t xoff = (static_cast<std::uint32_t>(h) * 32U) +
                                     (static_cast<std::uint32_t>(sub) * 16U) + 8U + q;
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            const std::uint32_t xr = (static_cast<std::uint32_t>(mt) * 8U) + g;
            const std::uint32_t xb0 = (xr < a.rows) ? sm.pipe.x[xs_idx][xr][xoff] : 0U;
            const std::uint32_t xb1 = (xr < a.rows) ? sm.pipe.x[xs_idx][xr][xoff + 4U] : 0U;
            Mma<__nv_bfloat16>(part[mt], af, xb0, xb1);
          }
        }
      };

      if constexpr (kGrp32) {
        float part0[kMt][4];
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
          for (int l = 0; l < 4; ++l) part0[mt][l] = 0.0f;
        }
        run_half(0, w0.lo.x, w0.lo.y, w1.lo.x, w1.lo.y, w0.lo.z, w0.lo.w, w1.lo.z, w1.lo.w, part0);
        {
          const float s0 = __uint_as_float(sv0_h << 16U);
          const float o0 = fmaf(8.0f, s0, __uint_as_float(bv0_h << 16U));
          const float s1 = __uint_as_float(sv1_h << 16U);
          const float o1 = fmaf(8.0f, s1, __uint_as_float(bv1_h << 16U));
          const int sg = h * 2;
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
            const float sx0 = (t0 < a.rows) ? sm.pipe.x_sum[xs_idx][sg][t0] : 0.0f;
            const float sx1 = (t0 + 1U < a.rows) ? sm.pipe.x_sum[xs_idx][sg][t0 + 1U] : 0.0f;
            acc[mt][0] = fmaf(s0, part0[mt][0], fmaf(o0, sx0, acc[mt][0]));
            acc[mt][1] = fmaf(s0, part0[mt][1], fmaf(o0, sx1, acc[mt][1]));
            acc[mt][2] = fmaf(s1, part0[mt][2], fmaf(o1, sx0, acc[mt][2]));
            acc[mt][3] = fmaf(s1, part0[mt][3], fmaf(o1, sx1, acc[mt][3]));
          }
        }
        float part1[kMt][4];
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
          for (int l = 0; l < 4; ++l) part1[mt][l] = 0.0f;
        }
        run_half(1, w0.hi.x, w0.hi.y, w1.hi.x, w1.hi.y, w0.hi.z, w0.hi.w, w1.hi.z, w1.hi.w, part1);
        {
          const float s0 = __uint_as_float(sv0_h & ~0xFFFFU);
          const float o0 = fmaf(8.0f, s0, __uint_as_float(bv0_h & ~0xFFFFU));
          const float s1 = __uint_as_float(sv1_h & ~0xFFFFU);
          const float o1 = fmaf(8.0f, s1, __uint_as_float(bv1_h & ~0xFFFFU));
          const int sg = (h * 2) + 1;
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
            const float sx0 = (t0 < a.rows) ? sm.pipe.x_sum[xs_idx][sg][t0] : 0.0f;
            const float sx1 = (t0 + 1U < a.rows) ? sm.pipe.x_sum[xs_idx][sg][t0 + 1U] : 0.0f;
            acc[mt][0] = fmaf(s0, part1[mt][0], fmaf(o0, sx0, acc[mt][0]));
            acc[mt][1] = fmaf(s0, part1[mt][1], fmaf(o0, sx1, acc[mt][1]));
            acc[mt][2] = fmaf(s1, part1[mt][2], fmaf(o1, sx0, acc[mt][2]));
            acc[mt][3] = fmaf(s1, part1[mt][3], fmaf(o1, sx1, acc[mt][3]));
          }
        }
      } else {
        float part[kMt][4];
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
          for (int l = 0; l < 4; ++l) part[mt][l] = 0.0f;
        }
        run_half(0, w0.lo.x, w0.lo.y, w1.lo.x, w1.lo.y, w0.lo.z, w0.lo.w, w1.lo.z, w1.lo.w, part);
        run_half(1, w0.hi.x, w0.hi.y, w1.hi.x, w1.hi.y, w0.hi.z, w0.hi.w, w1.hi.z, w1.hi.w, part);
        const float s0 = __uint_as_float(sv0_h << 16U);
        const float o0 = fmaf(8.0f, s0, __uint_as_float(sv0_h & ~0xFFFFU));
        const float s1 = __uint_as_float(sv1_h << 16U);
        const float o1 = fmaf(8.0f, s1, __uint_as_float(sv1_h & ~0xFFFFU));
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
          const float sx0 = (t0 < a.rows) ? sm.pipe.x_sum[xs_idx][h][t0] : 0.0f;
          const float sx1 = (t0 + 1U < a.rows) ? sm.pipe.x_sum[xs_idx][h][t0 + 1U] : 0.0f;
          acc[mt][0] = fmaf(s0, part[mt][0], fmaf(o0, sx0, acc[mt][0]));
          acc[mt][1] = fmaf(s0, part[mt][1], fmaf(o0, sx1, acc[mt][1]));
          acc[mt][2] = fmaf(s1, part[mt][2], fmaf(o1, sx0, acc[mt][2]));
          acc[mt][3] = fmaf(s1, part[mt][3], fmaf(o1, sx1, acc[mt][3]));
        }
      }
    }
  };

  float acc0[kMt][4];
  float acc1[kMt][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      acc0[mt][l] = 0.0f;
      acc1[mt][l] = 0.0f;
    }
  }

  if (st_begin < st_end) {
    AffineVec256 w0_cur, w1_cur;
    std::uint32_t sv0_cur = 0U, bv0_cur = 0U, sv1_cur = 0U, bv1_cur = 0U;
    if constexpr (kDblBufW) {
      load_pair(st_begin, w0_row, s0_row, b0_row, w0_delta, s0_delta, w0_cur, w1_cur, sv0_cur,
                bv0_cur, sv1_cur, bv1_cur);
    }

    for (std::uint32_t st = st_begin; st < st_end; st += st_inc) {
      if constexpr (!kDblBufW) {
        load_pair(st, w0_row, s0_row, b0_row, w0_delta, s0_delta, w0_cur, w1_cur, sv0_cur, bv0_cur,
                  sv1_cur, bv1_cur);
      }
      const std::uint32_t k0 = st * 256U;
      const std::uint32_t xs_idx = (kNWarps == 1) ? wk : (st & 1U);
      if constexpr (kNWarps == 1) {
        for (std::uint32_t xr = 0U; xr < a.rows; ++xr) {
          stage_x_row(xs_idx, xr, lane, k0);
        }
        __syncwarp();
      } else {
#pragma unroll
        for (int r0 = 0; r0 < kTileM; r0 += 4) {
          stage_x_row(xs_idx, static_cast<std::uint32_t>(r0) + warp, lane, k0);
        }
        __syncthreads();
      }

      AffineVec256 w0_nxt, w1_nxt;
      std::uint32_t sv0_nxt = 0U, bv0_nxt = 0U, sv1_nxt = 0U, bv1_nxt = 0U;
      if constexpr (kDblBufW) {
        if (st + st_inc < st_end) {
          load_pair(st + st_inc, w0_row, s0_row, b0_row, w0_delta, s0_delta, w0_nxt, w1_nxt,
                    sv0_nxt, bv0_nxt, sv1_nxt, bv1_nxt);
        }
      }

      mma_accumulate(xs_idx, w0_cur, w1_cur, sv0_cur, bv0_cur, sv1_cur, bv1_cur, acc0);

      if constexpr (kGlu) {
        // Reuse the same weight registers for the up projection so kGlu stays register-lean.
        load_pair(st, w2_row, s2_row, b2_row, w2_delta, s2_delta, w0_cur, w1_cur, sv0_cur, bv0_cur,
                  sv1_cur, bv1_cur);
        mma_accumulate(xs_idx, w0_cur, w1_cur, sv0_cur, bv0_cur, sv1_cur, bv1_cur, acc1);
      }

      if constexpr (kDblBufW) {
        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
        sv0_cur = sv0_nxt;
        bv0_cur = bv0_nxt;
        sv1_cur = sv1_nxt;
        bv1_cur = bv1_nxt;
      }
    }
  }
  DecodePdlLc();

  auto emit_value = [&](std::uint32_t r, std::uint32_t t, float v0, float v1) {
    const std::uint32_t n = n0 + r;
    if (n >= a.outputs || t >= a.rows) return;
    float out_v;
    if constexpr (kGlu) {
      const float g_val = v0 * RowScale(a.w, a.first + n);
      const float u_val = v1 * RowScale(a.w2, a.first2 + n);
      out_v = (a.glu == 0U) ? GgmlFastSwiGlu(g_val, u_val)
                            : Glu(a.glu, g_val, u_val, a.limit, a.up_limit);
    } else {
      out_v = v0 * RowScale(a.w, a.first + n);
      if constexpr (!kBf16Out) {
        if (a.c != nullptr) out_v += a.c[(static_cast<std::uint64_t>(t) * a.c_stride) + n];
      }
    }
    if constexpr (kBf16Out) {
      static_cast<__nv_bfloat16*>(a.y_bf16)[(static_cast<std::uint64_t>(t) * a.y_stride) + n] =
          __float2bfloat16(out_v);
    } else {
      a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = out_v;
    }
  };

  if constexpr (kKWarps == 1) {
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
      emit_value(g, t0, acc0[mt][0], acc1[mt][0]);
      emit_value(g, t0 + 1U, acc0[mt][1], acc1[mt][1]);
      emit_value(g + 8U, t0, acc0[mt][2], acc1[mt][2]);
      emit_value(g + 8U, t0 + 1U, acc0[mt][3], acc1[mt][3]);
    }
  } else {
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
      if (t0 < static_cast<std::uint32_t>(kTileM)) {
        sm.red[wk][t0][g] = acc0[mt][0];
        sm.red[wk][t0][g + 8U] = acc0[mt][2];
        if constexpr (kGlu) {
          sm.red[wk][t0][16U + g] = acc1[mt][0];
          sm.red[wk][t0][24U + g] = acc1[mt][2];
        }
      }
      if (t0 + 1U < static_cast<std::uint32_t>(kTileM)) {
        sm.red[wk][t0 + 1U][g] = acc0[mt][1];
        sm.red[wk][t0 + 1U][g + 8U] = acc0[mt][3];
        if constexpr (kGlu) {
          sm.red[wk][t0 + 1U][16U + g] = acc1[mt][1];
          sm.red[wk][t0 + 1U][24U + g] = acc1[mt][3];
        }
      }
    }
    __syncthreads();
    if (wk == 0U) {
      for (std::uint32_t idx = lane; idx < a.rows * static_cast<std::uint32_t>(kWSlots);
           idx += 32U) {
        const std::uint32_t slot = idx % static_cast<std::uint32_t>(kWSlots);
        const std::uint32_t t = idx / static_cast<std::uint32_t>(kWSlots);
        if constexpr (kKWarps == 2) {
          sm.red[0][t][slot] = sm.red[0][t][slot] + sm.red[1][t][slot];
        } else {
          sm.red[0][t][slot] =
              (sm.red[0][t][slot] + sm.red[1][t][slot]) + (sm.red[2][t][slot] + sm.red[3][t][slot]);
        }
      }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (gridDim.y > 1U) {
      cg::cluster_group cluster = cg::this_cluster();
      cluster.sync();
      if (cluster.block_rank() == 0U && wk == 0U) {
        for (std::uint32_t idx = lane; idx < a.rows * 16U; idx += 32U) {
          const std::uint32_t r = idx & 15U;
          const std::uint32_t t = idx >> 4U;
          if (n0 + r >= a.outputs) continue;
          float v0 = sm.red[0][t][r];
          float v1 = kGlu ? sm.red[0][t][16U + r] : 0.0f;
          for (std::uint32_t b = 1U; b < gridDim.y; ++b) {
            const float* other = cluster.map_shared_rank(&sm.red[0][0][0], b);
            v0 += other[(t * static_cast<std::uint32_t>(kWSlots)) + r];
            if constexpr (kGlu) {
              v1 += other[(t * static_cast<std::uint32_t>(kWSlots)) + 16U + r];
            }
          }
          emit_value(r, t, v0, v1);
        }
      }
      cluster.sync();
      return;
    }
#endif
    if (wk == 0U) {
      __syncwarp();
      for (std::uint32_t idx = lane; idx < a.rows * 16U; idx += 32U) {
        const std::uint32_t r = idx & 15U;
        const std::uint32_t t = idx >> 4U;
        if (n0 + r >= a.outputs) continue;
        emit_value(r, t, sm.red[0][t][r], kGlu ? sm.red[0][t][16U + r] : 0.0f);
      }
    }
  }
#else
  (void)a;
#endif
}

template <int kTileM, int kNWarps, int kKWarps, bool kGrp32>
__global__ void __launch_bounds__((kNWarps * kKWarps) * 32,
                                  (kNWarps == 1 && kKWarps == 4 && kTileM <= 8)
                                      ? 6
                                      : ((kNWarps == 1 && kKWarps == 2 && kTileM <= 8) ? 8 : 4))
    AffineQmmVec256MultiKernel(const MultiArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  DecodePdlSync();
  constexpr int kMt = (kTileM + 7) / 8;
  constexpr int kBN = kNWarps * 16;
  constexpr int kSubG = kGrp32 ? 8 : 4;
  constexpr int kXBufs = (kNWarps == 1) ? kKWarps : 2;
  constexpr bool kDblBufW = (kNWarps > 1 && !(kTileM > 8 && kGrp32));
  constexpr bool kStridedK = (kNWarps == 1 && kKWarps > 1);
  union Smem {
    struct {
      std::uint32_t x[kXBufs][kTileM][kQmmContigXStride];
      float x_sum[kXBufs][kSubG][kTileM];
    } pipe;
    float red[kKWarps][kTileM][16];
  };
  __shared__ __align__(16) Smem sm;

  std::uint32_t proj = 0U;
  std::uint32_t tile = blockIdx.x;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    const std::uint32_t tiles =
        (a.outputs[i] + static_cast<std::uint32_t>(kBN - 1)) / static_cast<std::uint32_t>(kBN);
    if (tile < tiles) {
      proj = i;
      break;
    }
    tile -= tiles;
  }
  const Operand& p = a.w[proj];
  const std::uint32_t first = a.first[proj];
  const std::uint32_t outputs = a.outputs[proj];
  float* const y_base = a.y[proj];
  const std::uint64_t y_stride = a.y_stride[proj];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wn = (kNWarps == 1) ? 0U : warp;
  const std::uint32_t wk = (kKWarps == 1) ? 0U : warp;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;
  const std::uint32_t shift = q << 3U;

  const std::uint32_t n0 = (tile * static_cast<std::uint32_t>(kBN)) + (wn * 16U);
  const bool live0 = (n0 + g) < outputs;
  const bool live1 = (n0 + g + 8U) < outputs;
  const std::uint32_t r0 = first + (live0 ? (n0 + g) : 0U);
  const std::uint32_t r1 = first + (live1 ? (n0 + g + 8U) : 0U);

  const std::uint8_t* const w0_row = p.data + (static_cast<std::uint64_t>(r0) * p.row_bytes);
  const std::uint8_t* const s0_row =
      p.scales + (static_cast<std::uint64_t>(r0) * p.scale_row_bytes);
  const std::uint8_t* const b0_row =
      p.biases != nullptr ? p.biases + (static_cast<std::uint64_t>(r0) * p.scale_row_bytes)
                          : nullptr;
  const std::uint64_t w_delta = static_cast<std::uint64_t>(r1 - r0) * p.row_bytes;
  const std::uint64_t s_delta = static_cast<std::uint64_t>(r1 - r0) * p.scale_row_bytes;

  const std::uint32_t total_g64 = p.k >> 6U;
  const std::uint32_t total_steps = (total_g64 + 3U) >> 2U;
  const std::uint32_t st_begin =
      kStridedK ? wk : ((total_steps * wk) / static_cast<std::uint32_t>(kKWarps));
  const std::uint32_t st_end =
      kStridedK ? total_steps : ((total_steps * (wk + 1U)) / static_cast<std::uint32_t>(kKWarps));
  const std::uint32_t st_inc = kStridedK ? static_cast<std::uint32_t>(kKWarps) : 1U;

  auto load_w = [&](std::uint32_t st, AffineVec256& w0, AffineVec256& w1, std::uint32_t& sv0,
                    std::uint32_t& bv0, std::uint32_t& sv1, std::uint32_t& bv1) {
    const std::uint32_t g64 = (st * 4U) + q;
    if (g64 < total_g64) {
      const std::uint64_t woff = static_cast<std::uint64_t>(g64) << 5U;
      if (live0) {
        w0 = LoadAffine256NoAlloc(w0_row + woff);
        if constexpr (kGrp32) {
          sv0 = __ldg(reinterpret_cast<const std::uint32_t*>(s0_row) + g64);
          bv0 = (b0_row != nullptr) ? __ldg(reinterpret_cast<const std::uint32_t*>(b0_row) + g64)
                                    : 0U;
        } else {
          const std::uint16_t s16 = __ldg(reinterpret_cast<const std::uint16_t*>(s0_row) + g64);
          const std::uint16_t b16 =
              (b0_row != nullptr) ? __ldg(reinterpret_cast<const std::uint16_t*>(b0_row) + g64)
                                  : 0U;
          sv0 = static_cast<std::uint32_t>(s16) | (static_cast<std::uint32_t>(b16) << 16U);
          bv0 = 0U;
        }
      } else {
        w0.lo = make_uint4(0U, 0U, 0U, 0U);
        w0.hi = make_uint4(0U, 0U, 0U, 0U);
        sv0 = 0U;
        bv0 = 0U;
      }
      if (live1) {
        w1 = LoadAffine256NoAlloc(w0_row + w_delta + woff);
        if constexpr (kGrp32) {
          sv1 = __ldg(reinterpret_cast<const std::uint32_t*>(s0_row + s_delta) + g64);
          bv1 = (b0_row != nullptr)
                    ? __ldg(reinterpret_cast<const std::uint32_t*>(b0_row + s_delta) + g64)
                    : 0U;
        } else {
          const std::uint16_t s16 =
              __ldg(reinterpret_cast<const std::uint16_t*>(s0_row + s_delta) + g64);
          const std::uint16_t b16 =
              (b0_row != nullptr)
                  ? __ldg(reinterpret_cast<const std::uint16_t*>(b0_row + s_delta) + g64)
                  : 0U;
          sv1 = static_cast<std::uint32_t>(s16) | (static_cast<std::uint32_t>(b16) << 16U);
          bv1 = 0U;
        }
      } else {
        w1.lo = make_uint4(0U, 0U, 0U, 0U);
        w1.hi = make_uint4(0U, 0U, 0U, 0U);
        sv1 = 0U;
        bv1 = 0U;
      }
    } else {
      w0.lo = make_uint4(0U, 0U, 0U, 0U);
      w0.hi = make_uint4(0U, 0U, 0U, 0U);
      sv0 = 0U;
      bv0 = 0U;
      w1.lo = make_uint4(0U, 0U, 0U, 0U);
      w1.hi = make_uint4(0U, 0U, 0U, 0U);
      sv1 = 0U;
      bv1 = 0U;
    }
  };

  auto stage_x_row = [&](std::uint32_t x_slot, std::uint32_t xr, std::uint32_t xc,
                         std::uint32_t k0) {
    float sx = 0.0f;
    if (xr < a.rows) {
      const std::uint32_t k_idx = k0 + (xc * 8U);
      uint4 xv = make_uint4(0U, 0U, 0U, 0U);
      if (k_idx < p.k) {
        const float* const xp = a.x + (static_cast<std::uint64_t>(xr) * a.x_stride) + k_idx;
        const float4 v0 = *reinterpret_cast<const float4*>(xp);
        const float4 v1 = *reinterpret_cast<const float4*>(xp + 4U);
        xv = make_uint4(PackBf16PairF32(v0.x, v0.y), PackBf16PairF32(v0.z, v0.w),
                        PackBf16PairF32(v1.x, v1.y), PackBf16PairF32(v1.z, v1.w));
        sx = AffineSum8Bf16(xv);
      }
      *reinterpret_cast<uint4*>(&sm.pipe.x[x_slot][xr][xc * 4U]) = xv;
    }
    sx += __shfl_xor_sync(0xFFFFFFFFU, sx, 1);
    sx += __shfl_xor_sync(0xFFFFFFFFU, sx, 2);
    if constexpr (!kGrp32) {
      sx += __shfl_xor_sync(0xFFFFFFFFU, sx, 4);
      if (xr < a.rows && (xc & 7U) == 0U) sm.pipe.x_sum[x_slot][xc >> 3U][xr] = sx;
    } else {
      if (xr < a.rows && (xc & 3U) == 0U) sm.pipe.x_sum[x_slot][xc >> 2U][xr] = sx;
    }
  };

  float acc[kMt][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
    for (int l = 0; l < 4; ++l) acc[mt][l] = 0.0f;
  }

  if (st_begin < st_end) {
    AffineVec256 w0_cur, w1_cur;
    std::uint32_t sv0_cur = 0U, bv0_cur = 0U, sv1_cur = 0U, bv1_cur = 0U;
    if constexpr (kDblBufW) {
      load_w(st_begin, w0_cur, w1_cur, sv0_cur, bv0_cur, sv1_cur, bv1_cur);
    }

    for (std::uint32_t st = st_begin; st < st_end; st += st_inc) {
      if constexpr (!kDblBufW) {
        load_w(st, w0_cur, w1_cur, sv0_cur, bv0_cur, sv1_cur, bv1_cur);
      }
      const std::uint32_t k0 = st * 256U;
      const std::uint32_t xs_idx = (kNWarps == 1) ? wk : (st & 1U);
      if constexpr (kNWarps == 1) {
        for (std::uint32_t xr = 0U; xr < a.rows; ++xr) {
          stage_x_row(xs_idx, xr, lane, k0);
        }
        __syncwarp();
      } else {
#pragma unroll
        for (int r0 = 0; r0 < kTileM; r0 += 4) {
          stage_x_row(xs_idx, static_cast<std::uint32_t>(r0) + warp, lane, k0);
        }
        __syncthreads();
      }

      AffineVec256 w0_nxt, w1_nxt;
      std::uint32_t sv0_nxt = 0U, bv0_nxt = 0U, sv1_nxt = 0U, bv1_nxt = 0U;
      if constexpr (kDblBufW) {
        if (st + st_inc < st_end) {
          load_w(st + st_inc, w0_nxt, w1_nxt, sv0_nxt, bv0_nxt, sv1_nxt, bv1_nxt);
        }
      }

#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const std::uint32_t sv0_h = __shfl_sync(0xFFFFFFFFU, sv0_cur, h, 4);
        const std::uint32_t sv1_h = __shfl_sync(0xFFFFFFFFU, sv1_cur, h, 4);
        std::uint32_t bv0_h = 0U;
        std::uint32_t bv1_h = 0U;
        if constexpr (kGrp32) {
          bv0_h = __shfl_sync(0xFFFFFFFFU, bv0_cur, h, 4);
          bv1_h = __shfl_sync(0xFFFFFFFFU, bv1_cur, h, 4);
        }
        auto run_half = [&](int sub, std::uint32_t wa0, std::uint32_t wb0, std::uint32_t wa1,
                            std::uint32_t wb1, std::uint32_t wc0, std::uint32_t wd0,
                            std::uint32_t wc1, std::uint32_t wd1, float (&part)[kMt][4]) {
          {
            const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, wa0, h, 4);
            const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, wb0, h, 4);
            const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, wa1, h, 4);
            const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, wb1, h, 4);
            const std::uint32_t af[4] = {
                AffineUnpackCenterBf16(u0 >> shift), AffineUnpackCenterBf16(v0 >> shift),
                AffineUnpackCenterBf16(u1 >> shift), AffineUnpackCenterBf16(v1 >> shift)};
            const std::uint32_t xoff =
                (static_cast<std::uint32_t>(h) * 32U) + (static_cast<std::uint32_t>(sub) * 16U) + q;
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
              const std::uint32_t xr = (static_cast<std::uint32_t>(mt) * 8U) + g;
              const std::uint32_t xb0 = (xr < a.rows) ? sm.pipe.x[xs_idx][xr][xoff] : 0U;
              const std::uint32_t xb1 = (xr < a.rows) ? sm.pipe.x[xs_idx][xr][xoff + 4U] : 0U;
              Mma<__nv_bfloat16>(part[mt], af, xb0, xb1);
            }
          }
          {
            const std::uint32_t u0 = __shfl_sync(0xFFFFFFFFU, wc0, h, 4);
            const std::uint32_t u1 = __shfl_sync(0xFFFFFFFFU, wd0, h, 4);
            const std::uint32_t v0 = __shfl_sync(0xFFFFFFFFU, wc1, h, 4);
            const std::uint32_t v1 = __shfl_sync(0xFFFFFFFFU, wd1, h, 4);
            const std::uint32_t af[4] = {
                AffineUnpackCenterBf16(u0 >> shift), AffineUnpackCenterBf16(v0 >> shift),
                AffineUnpackCenterBf16(u1 >> shift), AffineUnpackCenterBf16(v1 >> shift)};
            const std::uint32_t xoff = (static_cast<std::uint32_t>(h) * 32U) +
                                       (static_cast<std::uint32_t>(sub) * 16U) + 8U + q;
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
              const std::uint32_t xr = (static_cast<std::uint32_t>(mt) * 8U) + g;
              const std::uint32_t xb0 = (xr < a.rows) ? sm.pipe.x[xs_idx][xr][xoff] : 0U;
              const std::uint32_t xb1 = (xr < a.rows) ? sm.pipe.x[xs_idx][xr][xoff + 4U] : 0U;
              Mma<__nv_bfloat16>(part[mt], af, xb0, xb1);
            }
          }
        };

        if constexpr (kGrp32) {
          float part0[kMt][4];
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
            for (int l = 0; l < 4; ++l) part0[mt][l] = 0.0f;
          }
          run_half(0, w0_cur.lo.x, w0_cur.lo.y, w1_cur.lo.x, w1_cur.lo.y, w0_cur.lo.z, w0_cur.lo.w,
                   w1_cur.lo.z, w1_cur.lo.w, part0);
          {
            const float s0 = __uint_as_float(sv0_h << 16U);
            const float o0 = fmaf(8.0f, s0, __uint_as_float(bv0_h << 16U));
            const float s1 = __uint_as_float(sv1_h << 16U);
            const float o1 = fmaf(8.0f, s1, __uint_as_float(bv1_h << 16U));
            const int sg = h * 2;
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
              const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
              const float sx0 = (t0 < a.rows) ? sm.pipe.x_sum[xs_idx][sg][t0] : 0.0f;
              const float sx1 = (t0 + 1U < a.rows) ? sm.pipe.x_sum[xs_idx][sg][t0 + 1U] : 0.0f;
              acc[mt][0] = fmaf(s0, part0[mt][0], fmaf(o0, sx0, acc[mt][0]));
              acc[mt][1] = fmaf(s0, part0[mt][1], fmaf(o0, sx1, acc[mt][1]));
              acc[mt][2] = fmaf(s1, part0[mt][2], fmaf(o1, sx0, acc[mt][2]));
              acc[mt][3] = fmaf(s1, part0[mt][3], fmaf(o1, sx1, acc[mt][3]));
            }
          }
          float part1[kMt][4];
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
            for (int l = 0; l < 4; ++l) part1[mt][l] = 0.0f;
          }
          run_half(1, w0_cur.hi.x, w0_cur.hi.y, w1_cur.hi.x, w1_cur.hi.y, w0_cur.hi.z, w0_cur.hi.w,
                   w1_cur.hi.z, w1_cur.hi.w, part1);
          {
            const float s0 = __uint_as_float(sv0_h & ~0xFFFFU);
            const float o0 = fmaf(8.0f, s0, __uint_as_float(bv0_h & ~0xFFFFU));
            const float s1 = __uint_as_float(sv1_h & ~0xFFFFU);
            const float o1 = fmaf(8.0f, s1, __uint_as_float(bv1_h & ~0xFFFFU));
            const int sg = (h * 2) + 1;
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
              const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
              const float sx0 = (t0 < a.rows) ? sm.pipe.x_sum[xs_idx][sg][t0] : 0.0f;
              const float sx1 = (t0 + 1U < a.rows) ? sm.pipe.x_sum[xs_idx][sg][t0 + 1U] : 0.0f;
              acc[mt][0] = fmaf(s0, part1[mt][0], fmaf(o0, sx0, acc[mt][0]));
              acc[mt][1] = fmaf(s0, part1[mt][1], fmaf(o0, sx1, acc[mt][1]));
              acc[mt][2] = fmaf(s1, part1[mt][2], fmaf(o1, sx0, acc[mt][2]));
              acc[mt][3] = fmaf(s1, part1[mt][3], fmaf(o1, sx1, acc[mt][3]));
            }
          }
        } else {
          float part[kMt][4];
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
            for (int l = 0; l < 4; ++l) part[mt][l] = 0.0f;
          }
          run_half(0, w0_cur.lo.x, w0_cur.lo.y, w1_cur.lo.x, w1_cur.lo.y, w0_cur.lo.z, w0_cur.lo.w,
                   w1_cur.lo.z, w1_cur.lo.w, part);
          run_half(1, w0_cur.hi.x, w0_cur.hi.y, w1_cur.hi.x, w1_cur.hi.y, w0_cur.hi.z, w0_cur.hi.w,
                   w1_cur.hi.z, w1_cur.hi.w, part);
          const float s0 = __uint_as_float(sv0_h << 16U);
          const float o0 = fmaf(8.0f, s0, __uint_as_float(sv0_h & ~0xFFFFU));
          const float s1 = __uint_as_float(sv1_h << 16U);
          const float o1 = fmaf(8.0f, s1, __uint_as_float(sv1_h & ~0xFFFFU));
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
            const float sx0 = (t0 < a.rows) ? sm.pipe.x_sum[xs_idx][h][t0] : 0.0f;
            const float sx1 = (t0 + 1U < a.rows) ? sm.pipe.x_sum[xs_idx][h][t0 + 1U] : 0.0f;
            acc[mt][0] = fmaf(s0, part[mt][0], fmaf(o0, sx0, acc[mt][0]));
            acc[mt][1] = fmaf(s0, part[mt][1], fmaf(o0, sx1, acc[mt][1]));
            acc[mt][2] = fmaf(s1, part[mt][2], fmaf(o1, sx0, acc[mt][2]));
            acc[mt][3] = fmaf(s1, part[mt][3], fmaf(o1, sx1, acc[mt][3]));
          }
        }
      }

      if constexpr (kDblBufW) {
        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
        sv0_cur = sv0_nxt;
        bv0_cur = bv0_nxt;
        sv1_cur = sv1_nxt;
        bv1_cur = bv1_nxt;
      }
    }
  }
  DecodePdlLc();

  const auto write_out = [&](std::uint32_t r, std::uint32_t t, float val) {
    const std::uint32_t n = n0 + r;
    if (n >= outputs || t >= a.rows) return;
    y_base[(static_cast<std::uint64_t>(t) * y_stride) + n] = val * RowScale(p, first + n);
  };
  if constexpr (kKWarps == 1) {
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
      write_out(g, t0, acc[mt][0]);
      write_out(g, t0 + 1U, acc[mt][1]);
      write_out(g + 8U, t0, acc[mt][2]);
      write_out(g + 8U, t0 + 1U, acc[mt][3]);
    }
  } else {
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t t0 = (static_cast<std::uint32_t>(mt) * 8U) + (2U * q);
      if (t0 < static_cast<std::uint32_t>(kTileM)) {
        sm.red[wk][t0][g] = acc[mt][0];
        sm.red[wk][t0][g + 8U] = acc[mt][2];
      }
      if (t0 + 1U < static_cast<std::uint32_t>(kTileM)) {
        sm.red[wk][t0 + 1U][g] = acc[mt][1];
        sm.red[wk][t0 + 1U][g + 8U] = acc[mt][3];
      }
    }
    __syncthreads();
    if (wk == 0U) {
      for (std::uint32_t idx = lane; idx < a.rows * 16U; idx += 32U) {
        const std::uint32_t r = idx & 15U;
        const std::uint32_t t = idx >> 4U;
        if (n0 + r >= outputs) continue;
        float v;
        if constexpr (kKWarps == 2) {
          v = sm.red[0][t][r] + sm.red[1][t][r];
        } else {
          v = (sm.red[0][t][r] + sm.red[1][t][r]) + (sm.red[2][t][r] + sm.red[3][t][r]);
        }
        write_out(r, t, v);
      }
    }
  }
#else
  (void)a;
#endif
}

std::uint32_t AffineQmmSplitKCluster(std::uint32_t n_tiles, std::uint32_t total_steps,
                                     const AffineDevice& device) {
  if (device.arch < 90 || device.sms < 1) return 1U;
  if (n_tiles >= static_cast<std::uint32_t>(device.sms)) return 1U;
  if (n_tiles * 4U <= static_cast<std::uint32_t>(device.sms) * 2U && total_steps >= 16U) {
    return 4U;
  }
  if (n_tiles * 2U <= static_cast<std::uint32_t>(device.sms) * 2U && total_steps >= 8U) {
    return 2U;
  }
  return 1U;
}

bool AffineQmmVec256Aligned(const Operand& w, bool grp32) {
  return ((reinterpret_cast<std::uintptr_t>(w.data) & 31U) == 0U) && ((w.row_bytes & 31U) == 0U) &&
         (!grp32 ||
          (((reinterpret_cast<std::uintptr_t>(w.scales) & 3U) == 0U) &&
           ((w.scale_row_bytes & 3U) == 0U) &&
           (w.biases == nullptr || ((reinterpret_cast<std::uintptr_t>(w.biases) & 3U) == 0U))));
}

template <bool kGrp32, bool kBf16Out>
bool TryLaunchAffineQmmSmallMBf16Io(const Args& a, cudaStream_t s) {
  const AffineDevice device = AffineDeviceOf();
  if (!device.mma || a.rows < 1U || a.rows > 16U || a.outputs == 0U || a.w.k <= 512U ||
      (a.w.k & 63U) != 0U || !AffineQmmVec256Aligned(a.w, kGrp32)) {
    return false;
  }
  const std::uint32_t total_steps = ((a.w.k >> 6U) + 3U) >> 2U;
  const bool use_splitk =
      (a.rows <= 8U && total_steps >= 4U) ||
      (device.sms > 0 && Blocks(a.outputs, 64U) < static_cast<std::uint32_t>(device.sms) &&
       a.w.k >= 512U);
  if (use_splitk) {
    const std::uint32_t n_tiles = Blocks(a.outputs, 16U);
    const std::uint32_t cluster = AffineQmmSplitKCluster(n_tiles, total_steps, device);
    const dim3 grid(n_tiles, cluster);
    if (a.rows <= 4U) {
      return AffineLaunch<128U>(AffineQmmVec256Kernel<4, 1, 4, kGrp32, true, kBf16Out, false>, grid,
                                0U, s, cluster, a);
    }
    if (a.rows <= 8U) {
      return AffineLaunch<128U>(AffineQmmVec256Kernel<8, 1, 4, kGrp32, true, kBf16Out, false>, grid,
                                0U, s, cluster, a);
    }
    return AffineLaunch<64U>(AffineQmmVec256Kernel<16, 1, 2, kGrp32, true, kBf16Out, false>, grid,
                             0U, s, cluster, a);
  }
  const dim3 grid(Blocks(a.outputs, 64U));
  if (a.rows <= 4U) {
    return AffineLaunch<128U>(AffineQmmVec256Kernel<4, 4, 1, kGrp32, true, kBf16Out, false>, grid,
                              0U, s, 1U, a);
  }
  if (a.rows <= 8U) {
    return AffineLaunch<128U>(AffineQmmVec256Kernel<8, 4, 1, kGrp32, true, kBf16Out, false>, grid,
                              0U, s, 1U, a);
  }
  return AffineLaunch<128U>(AffineQmmVec256Kernel<16, 4, 1, kGrp32, true, kBf16Out, false>, grid,
                            0U, s, 1U, a);
}

template <bool kGlu>
bool TryLaunchAffineQmmSmallM(const Args& a, Stream stream) {
  const AffineDevice device = AffineDeviceOf();
  if (!device.mma || a.rows < 3U || a.rows > 16U || a.outputs == 0U ||
      a.vector_path != VectorPath::kAutoRows || a.vector_split != 0U || a.vector_cluster != 0U ||
      a.vector_input != 0U || a.vector_mtile != 0U || !a.bf16_input_truncation ||
      a.order != nullptr || a.x == nullptr || (reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U ||
      (a.x_stride & 3U) != 0U) {
    return false;
  }
  if (!AffineBf16OffsetM1WeightFits4(a.w)) return false;
  const bool grp32 = (a.w.group == 32U);
  if (!AffineQmmVec256Aligned(a.w, grp32)) return false;
  if constexpr (kGlu) {
    if (!AffineBf16OffsetM1WeightFits4(a.w2) || a.w2.k != a.w.k || a.w2.group != a.w.group ||
        a.order2 != nullptr || (a.x2 != nullptr && a.x2 != a.x) ||
        !AffineQmmVec256Aligned(a.w2, grp32)) {
      return false;
    }
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  const std::uint32_t total_steps = ((a.w.k >> 6U) + 3U) >> 2U;
  const std::uint32_t n64 = Blocks(a.outputs, 64U);
  const bool use_splitk = kGlu || (a.rows <= 8U && total_steps >= 4U) ||
                          (device.sms > 0 && n64 < static_cast<std::uint32_t>(device.sms) &&
                           (total_steps >= 2U || a.w.k >= 4096U || (n64 <= 16U && a.w.k >= 2048U)));
  if (use_splitk) {
    const std::uint32_t n_tiles = Blocks(a.outputs, 16U);
    const std::uint32_t cluster = AffineQmmSplitKCluster(n_tiles, total_steps, device);
    const dim3 grid(n_tiles, cluster);
    if (a.rows <= 4U) {
      return grp32 ? AffineLaunch<128U>(AffineQmmVec256Kernel<4, 1, 4, true, false, false, kGlu>,
                                        grid, 0U, s, cluster, a)
                   : AffineLaunch<128U>(AffineQmmVec256Kernel<4, 1, 4, false, false, false, kGlu>,
                                        grid, 0U, s, cluster, a);
    }
    if (a.rows <= 8U) {
      return grp32 ? AffineLaunch<128U>(AffineQmmVec256Kernel<8, 1, 4, true, false, false, kGlu>,
                                        grid, 0U, s, cluster, a)
                   : AffineLaunch<128U>(AffineQmmVec256Kernel<8, 1, 4, false, false, false, kGlu>,
                                        grid, 0U, s, cluster, a);
    }
    return grp32 ? AffineLaunch<64U>(AffineQmmVec256Kernel<16, 1, 2, true, false, false, kGlu>,
                                     grid, 0U, s, cluster, a)
                 : AffineLaunch<64U>(AffineQmmVec256Kernel<16, 1, 2, false, false, false, kGlu>,
                                     grid, 0U, s, cluster, a);
  }
  const dim3 grid(n64);
  if (a.rows <= 4U) {
    return grp32 ? AffineLaunch<128U>(AffineQmmVec256Kernel<4, 4, 1, true, false, false, false>,
                                      grid, 0U, s, 1U, a)
                 : AffineLaunch<128U>(AffineQmmVec256Kernel<4, 4, 1, false, false, false, false>,
                                      grid, 0U, s, 1U, a);
  }
  if (a.rows <= 8U) {
    return grp32 ? AffineLaunch<128U>(AffineQmmVec256Kernel<8, 4, 1, true, false, false, false>,
                                      grid, 0U, s, 1U, a)
                 : AffineLaunch<128U>(AffineQmmVec256Kernel<8, 4, 1, false, false, false, false>,
                                      grid, 0U, s, 1U, a);
  }
  return grp32 ? AffineLaunch<128U>(AffineQmmVec256Kernel<16, 4, 1, true, false, false, false>,
                                    grid, 0U, s, 1U, a)
               : AffineLaunch<128U>(AffineQmmVec256Kernel<16, 4, 1, false, false, false, false>,
                                    grid, 0U, s, 1U, a);
}

bool TryLaunchAffineQmmSmallMMulti(const MultiArgs& a, const AffineDevice& device, cudaStream_t s) {
  if (!device.mma || a.rows < 3U || a.rows > 16U || a.permuted || !a.bf16_input_truncation ||
      a.x == nullptr || (reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U ||
      (a.x_stride & 3U) != 0U) {
    return false;
  }
  const std::uint32_t grp = a.w[0].group;
  const bool grp32 = (grp == 32U);
  const bool splitk_m8 = (a.rows <= 8U && a.w[0].k >= 1024U);
  const std::uint32_t tile_n = splitk_m8 ? 16U : 64U;
  std::uint32_t total_tiles = 0U;
  std::uint64_t total_codes = 0U;
  for (std::uint32_t i = 0U; i < a.num_projs; ++i) {
    if (!AffineBf16OffsetM1WeightFits4(a.w[i]) || a.w[i].k != a.w[0].k || a.w[i].group != grp ||
        a.outputs[i] == 0U || !AffineQmmVec256Aligned(a.w[i], grp32)) {
      return false;
    }
    total_tiles += (a.outputs[i] + tile_n - 1U) / tile_n;
    total_codes += (static_cast<std::uint64_t>(a.outputs[i]) * a.w[0].k) / 2U;
  }
  if (total_tiles == 0U) return false;
  if (a.rows > 4U && total_codes < AffineL2WorkingSetBytes(device)) return false;
  if (splitk_m8) {
    if (a.rows <= 4U) {
      return grp32 ? AffineLaunch<128U>(AffineQmmVec256MultiKernel<4, 1, 4, true>,
                                        dim3(total_tiles), 0U, s, 1U, a)
                   : AffineLaunch<64U>(AffineQmmVec256MultiKernel<4, 1, 2, false>,
                                       dim3(total_tiles), 0U, s, 1U, a);
    }
    return grp32 ? AffineLaunch<128U>(AffineQmmVec256MultiKernel<8, 1, 4, true>, dim3(total_tiles),
                                      0U, s, 1U, a)
                 : AffineLaunch<64U>(AffineQmmVec256MultiKernel<8, 1, 2, false>, dim3(total_tiles),
                                     0U, s, 1U, a);
  }
  if (a.rows <= 4U) {
    return grp32 ? AffineLaunch<128U>(AffineQmmVec256MultiKernel<4, 4, 1, true>, dim3(total_tiles),
                                      0U, s, 1U, a)
                 : AffineLaunch<128U>(AffineQmmVec256MultiKernel<4, 4, 1, false>, dim3(total_tiles),
                                      0U, s, 1U, a);
  }
  if (a.rows <= 8U) {
    return grp32 ? AffineLaunch<128U>(AffineQmmVec256MultiKernel<8, 4, 1, true>, dim3(total_tiles),
                                      0U, s, 1U, a)
                 : AffineLaunch<128U>(AffineQmmVec256MultiKernel<8, 4, 1, false>, dim3(total_tiles),
                                      0U, s, 1U, a);
  }
  return grp32 ? AffineLaunch<128U>(AffineQmmVec256MultiKernel<16, 4, 1, true>, dim3(total_tiles),
                                    0U, s, 1U, a)
               : AffineLaunch<128U>(AffineQmmVec256MultiKernel<16, 4, 1, false>, dim3(total_tiles),
                                    0U, s, 1U, a);
}

// GGML's CUDA Sigmoid(g) = 1 / (1 + expf(-g)) as llmp_fused.cu compiles it
// under -use_fast_math (mul.ftz by -log2(e), ex2.approx.ftz, add.ftz,
// rcp.approx.ftz), matching HcMixBf16Kernel bit-for-bit at 4 instructions.
__device__ __forceinline__ float GgmlFastSigmoid(float g) {
  float t, e, d, s;
  asm("mul.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
  asm("add.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(s) : "f"(d));
  return s;
}

// W13B: Fused 4-bit bias-mode BF16-scale affine hc_up + 4-stream HcMixBf16 epilogue.
// Each 128x128x64 (2-stage, 2 CTAs/SM) CTA tiles 32 output columns c0..c0+31 across
// all 4 HC streams simultaneously (128 weight rows = kBN). Within each warp wn (0..3),
// nt = 0..3 holds the exact same 8 columns c0 + wn*8 + 0..7 for streams k = 0..3, so
// every thread has all 4 stream gate accumulators in registers with zero shuffles and
// zero gate DRAM traffic.
template <int kBM, int kBN, int kStages, bool kBf16Out>
__global__ void __launch_bounds__(kAfDenseThreads, (kBM == 128 && kStages == 2) ? 2 : 1)
    AffineDensePipeHcMixKernel(const Args a, const std::uint32_t l2_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kMt = (kBM / 2) / 16;  // 4 (64 rows/warp)
  constexpr int kNt = (kBN / 4) / 8;   // 4 (one 8-col tile per HC stream k = 0..3)
  static_assert(kNt == 4, "AffineDensePipeHcMixKernel requires 4 HC streams");
  extern __shared__ __align__(16) std::uint8_t dense_smem[];
  auto* const as_base = reinterpret_cast<__nv_bfloat16*>(dense_smem);
  std::uint8_t* const b_codes_base =
      dense_smem + (kStages * kBM * kAfDenseBK * sizeof(__nv_bfloat16));
  auto* const b_sb_base =
      reinterpret_cast<uint2*>(b_codes_base + (kStages * kBN * kAfDenseCodeStride));
  const auto as_stage = [&](int stage) -> __nv_bfloat16* {
    return as_base + (stage * kBM * kAfDenseBK);
  };
  const auto bc_stage = [&](int stage) -> std::uint8_t* {
    return b_codes_base + (stage * kBN * kAfDenseCodeStride);
  };
  const auto sb_stage = [&](int stage) -> uint2* { return b_sb_base + (stage * kBN); };

  const Operand& w = a.w;
  const std::uint32_t width = a.outputs;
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
  const std::uint32_t c0 = tile_n * 32U;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = warp_id >> 2U;  // 0..1
  const std::uint32_t wn = warp_id & 3U;   // 0..3
  const std::uint32_t g = lane >> 2U;      // 0..7
  const std::uint32_t q = lane & 3U;       // 0..3

  const std::uint32_t steps = w.k / kAfDenseBK;
  const bool grp32 = (w.group == 32U);
  const bool grp128 = (w.group == 128U);

  // B loader: 2 threads/row (br = tid >> 1, half = tid & 1).
  // br layout within the CTA: warp_n = br >> 5 (0..3), stream_k = (br >> 3) & 3 (0..3),
  // sub_c = br & 7 (0..7). Thus warp wn's nt = 0..3 hold streams k = 0..3 for the same 8 cols.
  const std::uint32_t br = tid >> 1U;
  const std::uint32_t half = tid & 1U;
  const std::uint32_t wn_br = br >> 5U;
  const std::uint32_t stream_k = (br >> 3U) & 3U;
  const std::uint32_t c_col_b = c0 + (wn_br * 8U) + (br & 7U);
  const bool b_live = c_col_b < width;
  const std::uint32_t b_row = a.first + (b_live ? ((stream_k * width) + c_col_b) : 0U);
  const bool b_aligned16 =
      ((reinterpret_cast<std::uintptr_t>(w.data) & 15U) == 0U) && ((w.row_bytes & 15U) == 0U);
  const std::uint8_t* const b_row_data = w.data + (static_cast<std::uint64_t>(b_row) * w.row_bytes);
  const std::uint64_t b_scale_row =
      static_cast<std::uint64_t>(b_row) * static_cast<std::uint64_t>(w.scale_row_bytes);

  const std::uint32_t arow0 = tid >> 3U;
  const std::uint32_t acol8 = tid & 7U;
  const auto* const x_bf16 = static_cast<const __nv_bfloat16*>(a.x_bf16);
  const bool a_full = (m0 + static_cast<std::uint32_t>(kBM)) <= a.rows;
  const __nv_bfloat16* const a_bf16_base =
      x_bf16 + (static_cast<std::uint64_t>(m0 + arow0) * a.x_stride) + (acol8 * 8U);
  const std::uint64_t a_stride32 = static_cast<std::uint64_t>(32U) * a.x_stride;

  const std::uint8_t* const sb_ptr = (half == 0U) ? w.scales : w.biases;
  const bool sb_vec8 =
      (w.group == 128U || w.group == 64U || w.group == 32U) && ((w.scale_row_bytes & 15U) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(w.scales) & 15U) == 0U) &&
      (w.biases == nullptr || ((reinterpret_cast<std::uintptr_t>(w.biases) & 15U) == 0U));
  uint4 sb_cache = make_uint4(0U, 0U, 0U, 0U);

  auto issue_async = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * kAfDenseBK;
    const std::uint32_t swz_half = half ^ ((br >> 2U) & 1U);
    std::uint8_t* const b_dst = bc_stage(stage) + (br * kAfDenseCodeStride) + (swz_half * 16U);
    if (b_live) {
      const std::uint8_t* const b_src = b_row_data + (st * 32U) + (half * 16U);
      if (b_aligned16) {
        CpAsync16(b_dst, b_src);
      } else {
        const uint2 lo = __ldg(reinterpret_cast<const uint2*>(b_src));
        const uint2 hi = __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
        *reinterpret_cast<uint2*>(b_dst) = lo;
        *reinterpret_cast<uint2*>(b_dst + 8U) = hi;
      }
    } else {
      *reinterpret_cast<uint4*>(b_dst) = make_uint4(0U, 0U, 0U, 0U);
    }
    __nv_bfloat16* const a_stage = as_stage(stage);
    constexpr int kARows = kBM / 32;
    const __nv_bfloat16* a_src = a_bf16_base + k0;
    if (a_full) {
#pragma unroll
      for (int i = 0; i < kARows; ++i) {
        const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
        const std::uint32_t s_c8 = acol8 ^ (r & 7U);
        CpAsync16(a_stage + (r * kAfDenseBK) + (s_c8 * 8U), a_src);
        a_src += a_stride32;
      }
    } else {
#pragma unroll
      for (int i = 0; i < kARows; ++i) {
        const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
        const std::uint32_t s_c8 = acol8 ^ (r & 7U);
        __nv_bfloat16* const a_dst = a_stage + (r * kAfDenseBK) + (s_c8 * 8U);
        if (m0 + r < a.rows) {
          CpAsync16(a_dst, a_src);
        } else {
          *reinterpret_cast<uint4*>(a_dst) = make_uint4(0U, 0U, 0U, 0U);
        }
        a_src += a_stride32;
      }
    }
    CpAsyncCommit();
    if (b_live && sb_ptr != nullptr) {
      const bool vec8_ok = sb_vec8 && (grp32    ? (((st & ~3U) + 4U) <= steps)
                                       : grp128 ? ((((st >> 1U) & ~7U) + 8U) <= (steps >> 1U))
                                                : (((st & ~7U) + 8U) <= steps));
      if (vec8_ok) {
        const std::uint32_t reload = grp32 ? (st & 3U) : (grp128 ? (st & 15U) : (st & 7U));
        if (reload == 0U) {
          const std::uint64_t at =
              b_scale_row +
              (static_cast<std::uint64_t>(grp32 ? (st * 2U) : (grp128 ? (st >> 1U) : st)) * 2U);
          sb_cache = __ldg(reinterpret_cast<const uint4*>(sb_ptr + at));
        }
      }
    }
  };

  auto commit_sb = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * kAfDenseBK;
    uint2* const sb_dst = sb_stage(stage);
    std::uint32_t packed = 0U;
    if (b_live && sb_ptr != nullptr) {
      const bool vec8_ok = sb_vec8 && (grp32    ? (((st & ~3U) + 4U) <= steps)
                                       : grp128 ? ((((st >> 1U) & ~7U) + 8U) <= (steps >> 1U))
                                                : (((st & ~7U) + 8U) <= steps));
      if (vec8_ok) {
        if (grp32) {
          const std::uint32_t widx = st & 3U;
          packed = (widx == 0U)   ? sb_cache.x
                   : (widx == 1U) ? sb_cache.y
                   : (widx == 2U) ? sb_cache.z
                                  : sb_cache.w;
        } else {
          const std::uint32_t idx = grp128 ? ((st >> 1U) & 7U) : (st & 7U);
          const std::uint32_t widx = idx >> 1U;
          const std::uint32_t sw = (widx == 0U)   ? sb_cache.x
                                   : (widx == 1U) ? sb_cache.y
                                   : (widx == 2U) ? sb_cache.z
                                                  : sb_cache.w;
          packed = SplatBf16Half(sw, (idx & 1U) != 0U);
        }
      } else if (grp32) {
        const std::uint32_t g0 = k0 / 32U;
        const std::uint64_t at0 = b_scale_row + (static_cast<std::uint64_t>(g0) * 2U);
        const std::uint32_t v0 = AffineScalarBits(sb_ptr + at0, 2U);
        const std::uint32_t v1 = AffineScalarBits(sb_ptr + at0 + 2U, 2U);
        packed = v0 | (v1 << 16U);
      } else {
        const std::uint32_t grp = k0 / w.group;
        const std::uint64_t at = b_scale_row + (static_cast<std::uint64_t>(grp) * 2U);
        const std::uint32_t v0 = AffineScalarBits(sb_ptr + at, 2U);
        packed = v0 | (v0 << 16U);
      }
    }
    reinterpret_cast<std::uint32_t*>(sb_dst)[(br * 2U) + half] = packed;
  };

  float c[kMt][kNt][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
      for (int l = 0; l < 4; ++l) c[mt][nt][l] = 0.0f;

#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (static_cast<std::uint32_t>(s) < steps) {
      issue_async(static_cast<std::uint32_t>(s), s);
      commit_sb(static_cast<std::uint32_t>(s), s);
    } else {
      CpAsyncCommit();
    }
  }

  const std::uint32_t row_b_base = (wn * static_cast<std::uint32_t>(kBN / 4)) + g;
  const std::uint32_t b_swz = (g & 4U) << 2U;
  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kBM / 2)) + (lane & 15U);
  const std::uint32_t lane_r7 = lane & 7U;
  const std::uint32_t lane_c8 = lane >> 4U;

  for (std::uint32_t st = 0; st < steps; ++st) {
    CpAsyncWait<kStages - 2>();
    __syncthreads();
    const std::uint32_t nxt_st = st + static_cast<std::uint32_t>(kStages - 1);
    const int nxt_stage = static_cast<int>(nxt_st % static_cast<std::uint32_t>(kStages));
    if (nxt_st < steps) {
      issue_async(nxt_st, nxt_stage);
    } else {
      CpAsyncCommit();
    }

    const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
    const __nv_bfloat16* const a_cur = as_stage(cur);
    const std::uint8_t* const bc_cur = bc_stage(cur);
    const uint2* const sb_cur = sb_stage(cur);

    uint2 sb_raw[kNt];
    uint2 sb[kNt];
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      sb_raw[nt] = sb_cur[row_b_base + (static_cast<std::uint32_t>(nt) * 8U)];
      sb[nt] =
          grp32 ? make_uint2(SplatBf16Half(sb_raw[nt].x, false), SplatBf16Half(sb_raw[nt].y, false))
                : sb_raw[nt];
    }

    std::uint32_t af[2][4];
    {
      const std::uint32_t s_c8_0 = lane_c8 ^ lane_r7;
      LdMatrix4(af[0], a_cur + (a_row_base * kAfDenseBK) + (s_c8_0 * 8U));
    }

#pragma unroll
    for (int kk = 0; kk < kAfDenseBK; kk += 16) {
      if (grp32 && kk == 32) {
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          sb[nt] = make_uint2(SplatBf16Half(sb_raw[nt].x, true), SplatBf16Half(sb_raw[nt].y, true));
        }
      }
      const std::uint32_t s_c8 = ((static_cast<std::uint32_t>(kk) >> 3U) + lane_c8) ^ lane_r7;
      const std::uint32_t s_c8_nxt =
          ((static_cast<std::uint32_t>(kk + 16) >> 3U) + lane_c8) ^ lane_r7;
      const std::uint32_t boff = ((static_cast<std::uint32_t>(kk) >> 1U) + q) ^ b_swz;
      std::uint32_t b0[kNt];
      std::uint32_t b1[kNt];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t bidx =
            ((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * kAfDenseCodeStride) + boff;
        const std::uint32_t p0 = bc_cur[bidx];
        const std::uint32_t p1 = bc_cur[bidx + 4U];
        b0[nt] = AffineDecodePairBf16(p0, sb[nt].x, sb[nt].y);
        b1[nt] = AffineDecodePairBf16(p1, sb[nt].x, sb[nt].y);
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        if (mt + 1 < kMt) {
          LdMatrix4(af[(mt + 1) & 1],
                    a_cur +
                        ((a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U)) * kAfDenseBK) +
                        (s_c8 * 8U));
        } else if (kk + 16 < kAfDenseBK) {
          LdMatrix4(af[(mt + 1) & 1], a_cur + (a_row_base * kAfDenseBK) + (s_c8_nxt * 8U));
        }
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          Mma<__nv_bfloat16>(c[mt][nt], af[mt & 1], b0[nt], b1[nt]);
        }
      }
    }

    if (nxt_st < steps) {
      commit_sb(nxt_st, nxt_stage);
    }
  }
  CpAsyncWait<0>();
  __syncthreads();

  // Epilogue: 100% bit-identical to AffineDensePipeKernel(kBf16Out=true) + HcMixBf16Kernel.
  // Stage BF16 gate pairs through dense_smem (kBM * 4 * 16 * 4 = 32768 B <= 43008 B) so
  // each warp reads xn_bf16 and writes y_bf16 in contiguous 64-byte row bursts (8 threads x 8B)
  // instead of 16-byte strided fragments (2x DRAM sector efficiency on 168 MB xn_bf16 + 42 MB y).
  auto* const gate_smem = reinterpret_cast<std::uint32_t*>(dense_smem);
  const std::uint32_t col_pair = (wn * 4U) + q;  // 0..15 (each holds 2 BF16 cols)
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
    const std::uint32_t lr0 =
        (wm * static_cast<std::uint32_t>(kBM / 2)) + (static_cast<std::uint32_t>(mt) * 16U) + g;
    const std::uint32_t lr1 = lr0 + 8U;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      gate_smem[((lr0 * 4U) + static_cast<std::uint32_t>(k)) * 16U + col_pair] =
          PackBf16PairF32(c[mt][k][0], c[mt][k][1]);
      gate_smem[((lr1 * 4U) + static_cast<std::uint32_t>(k)) * 16U + col_pair] =
          PackBf16PairF32(c[mt][k][2], c[mt][k][3]);
    }
  }
  __syncthreads();

  const std::uint32_t col_chunk = tid & 7U;     // 0..7 (4 cols/thread -> 32 cols = 64B/row)
  const std::uint32_t row_in_pass = tid >> 3U;  // 0..31
  const std::uint32_t col = c0 + (col_chunk * 4U);
  if (col < width) {
    const auto* const xn_bf16 = static_cast<const __nv_bfloat16*>(a.hc_normed);
    const bool full4 = (col + 3U < width) &&
                       ((reinterpret_cast<std::uintptr_t>(xn_bf16) & 7U) == 0U) &&
                       ((width & 3U) == 0U);
    const bool y_aligned = kBf16Out ? (((reinterpret_cast<std::uintptr_t>(a.y_bf16) & 7U) == 0U) &&
                                       ((a.y_stride & 3U) == 0U))
                                    : (((reinterpret_cast<std::uintptr_t>(a.y) & 15U) == 0U) &&
                                       ((a.y_stride & 3U) == 0U));
#pragma unroll
    for (int pass = 0; pass < kBM / 32; ++pass) {
      const std::uint32_t lr = (static_cast<std::uint32_t>(pass) * 32U) + row_in_pass;
      const std::uint32_t row = m0 + lr;
      if (row >= a.rows) continue;
      const std::uint64_t xn_base = (static_cast<std::uint64_t>(row) * 4ULL * width) + col;
      if (full4) {
        uint2 xn_raw[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          xn_raw[k] = __ldcs(reinterpret_cast<const uint2*>(
              xn_bf16 + xn_base + (static_cast<std::uint64_t>(k) * width)));
        }
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const std::uint32_t g_off =
              ((lr * 4U) + static_cast<std::uint32_t>(k)) * 16U + (col_chunk * 2U);
          const std::uint32_t g01 = gate_smem[g_off];
          const std::uint32_t g23 = gate_smem[g_off + 1U];
          __nv_bfloat162 gb01, gb23, nb01, nb23;
          std::memcpy(&gb01, &g01, sizeof(gb01));
          std::memcpy(&gb23, &g23, sizeof(gb23));
          std::memcpy(&nb01, &xn_raw[k].x, sizeof(nb01));
          std::memcpy(&nb23, &xn_raw[k].y, sizeof(nb23));
          const float2 gf01 = __bfloat1622float2(gb01);
          const float2 gf23 = __bfloat1622float2(gb23);
          const float2 nf01 = __bfloat1622float2(nb01);
          const float2 nf23 = __bfloat1622float2(nb23);
          acc0 = fmaf(nf01.x, GgmlFastSigmoid(gf01.x), acc0);
          acc1 = fmaf(nf01.y, GgmlFastSigmoid(gf01.y), acc1);
          acc2 = fmaf(nf23.x, GgmlFastSigmoid(gf23.x), acc2);
          acc3 = fmaf(nf23.y, GgmlFastSigmoid(gf23.y), acc3);
        }
        acc0 *= 0.25f;
        acc1 *= 0.25f;
        acc2 *= 0.25f;
        acc3 *= 0.25f;
        if constexpr (kBf16Out) {
          auto* const dst = static_cast<__nv_bfloat16*>(a.y_bf16) +
                            (static_cast<std::uint64_t>(row) * a.y_stride) + col;
          if (y_aligned) {
            const uint2 out_v =
                make_uint2(PackBf16PairF32(acc0, acc1), PackBf16PairF32(acc2, acc3));
            __stcs(reinterpret_cast<uint2*>(dst), out_v);
          } else {
            dst[0] = FromFloat<__nv_bfloat16>(acc0);
            dst[1] = FromFloat<__nv_bfloat16>(acc1);
            dst[2] = FromFloat<__nv_bfloat16>(acc2);
            dst[3] = FromFloat<__nv_bfloat16>(acc3);
          }
        } else {
          float* const dst = a.y + (static_cast<std::uint64_t>(row) * a.y_stride) + col;
          const float4 out_v = make_float4(acc0, acc1, acc2, acc3);
          if (y_aligned) {
            __stcs(reinterpret_cast<float4*>(dst), out_v);
          } else {
            dst[0] = acc0;
            dst[1] = acc1;
            dst[2] = acc2;
            dst[3] = acc3;
          }
        }
      } else {
        for (std::uint32_t j = 0U; j < 4U && (col + j) < width; ++j) {
          float acc = 0.0f;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const std::uint32_t g_pair =
                gate_smem[((lr * 4U) + static_cast<std::uint32_t>(k)) * 16U + (col_chunk * 2U) +
                          (j >> 1U)];
            const std::uint16_t g16 =
                static_cast<std::uint16_t>((j & 1U) != 0U ? (g_pair >> 16U) : (g_pair & 0xFFFFU));
            __nv_bfloat16 gb;
            std::memcpy(&gb, &g16, sizeof(gb));
            const float gf = __bfloat162float(gb);
            const float nf = __bfloat162float(
                __ldg(xn_bf16 + xn_base + (static_cast<std::uint64_t>(k) * width) + j));
            acc = fmaf(nf, GgmlFastSigmoid(gf), acc);
          }
          acc *= 0.25f;
          if constexpr (kBf16Out) {
            static_cast<__nv_bfloat16*>(
                a.y_bf16)[(static_cast<std::uint64_t>(row) * a.y_stride) + col + j] =
                FromFloat<__nv_bfloat16>(acc);
          } else {
            a.y[(static_cast<std::uint64_t>(row) * a.y_stride) + col + j] = acc;
          }
        }
      }
    }
  }
#else
  (void)a;
  (void)l2_group;
#endif
}

__device__ __forceinline__ std::uint32_t AffineDecodePairF16Zp(std::uint32_t byte_val,
                                                               std::uint32_t s2_bits,
                                                               std::uint32_t ctr2_bits) {
  constexpr std::uint32_t kMagic = Element2<__half>::kMagic;  // 1024.0 in each F16 (ULP = 1.0)
  const std::uint32_t m_bits = (((byte_val | (byte_val << 12U)) & 0x000F000FU) | kMagic);
  __half2 m, ctr, s2;
  memcpy(&m, &m_bits, 4);
  memcpy(&ctr, &ctr2_bits, 4);
  memcpy(&s2, &s2_bits, 4);
  const __half2 r = __hmul2(__hsub2(m, ctr), s2);
  std::uint32_t out = 0U;
  memcpy(&out, &r, 4);
  return out;
}

template <int kBM, int kBN, int kStages, bool kDistinctX = false>
constexpr std::uint32_t AffineDensePipeF16ZpSharedBytes() {
  constexpr int kAInputs = kDistinctX ? 2 : 1;
  return static_cast<std::uint32_t>((kStages * kAInputs * kBM * kAfDenseBK * sizeof(__half)) +
                                    (kStages * kBN * kAfDenseCodeStride) +
                                    (kStages * kBN * sizeof(uint2)));
}

template <int kBM, int kBN, int kStages, bool kGlu = false, bool kDistinctX = false>
__global__ void __launch_bounds__(kAfDenseThreads,
                                  (kBM == 128 && kStages == 2 && !kDistinctX) ? 2 : 1)
    AffineDensePipeF16ZpKernel(const Args a, const std::uint32_t group_shift,
                               const std::uint64_t zero_row, const std::uint32_t l2_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(!kDistinctX || kGlu);
  constexpr int kMt = (kBM / 2) / 16;
  constexpr int kNt = (kBN / 4) / 8;
  constexpr int kAInputs = kDistinctX ? 2 : 1;
  extern __shared__ __align__(16) std::uint8_t dense_smem[];
  auto* const as_base = reinterpret_cast<__half*>(dense_smem);
  std::uint8_t* const b_codes_base =
      dense_smem + (kStages * kAInputs * kBM * kAfDenseBK * sizeof(__half));
  auto* const b_sb_base =
      reinterpret_cast<uint2*>(b_codes_base + (kStages * kBN * kAfDenseCodeStride));
  const auto as_stage = [&](int stage, int xin = 0) -> __half* {
    return as_base + (((stage * kAInputs) + xin) * kBM * kAfDenseBK);
  };
  const auto bc_stage = [&](int stage) -> std::uint8_t* {
    return b_codes_base + (stage * kBN * kAfDenseCodeStride);
  };
  const auto sb_stage = [&](int stage) -> uint2* { return b_sb_base + (stage * kBN); };

  const Operand& w = a.w;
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
  const std::uint32_t n0 = tile_n * static_cast<std::uint32_t>(kGlu ? (kBN / 2) : kBN);
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = warp_id >> 2U;
  const std::uint32_t wn = warp_id & 3U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t steps = w.k / kAfDenseBK;
  const std::uint32_t br = tid >> 1U;
  const std::uint32_t half = tid & 1U;
  const bool b_up = kGlu && ((br & 16U) != 0U);
  const std::uint32_t bn = kGlu ? (n0 + ((br >> 5U) * 16U) + (br & 15U)) : (n0 + br);
  const bool b_live = bn < a.outputs;
  const Operand& bw = b_up ? a.w2 : a.w;
  const bool b_aligned16 =
      ((reinterpret_cast<std::uintptr_t>(bw.data) & 15U) == 0U) && ((bw.row_bytes & 15U) == 0U);
  const std::uint32_t b_row = (b_up ? a.first2 : a.first) + (b_live ? bn : 0U);
  const std::uint8_t* const b_row_data =
      bw.data + (static_cast<std::uint64_t>(b_row) * bw.row_bytes);
  const std::uint8_t* const b_scale_ptr =
      bw.scales +
      (static_cast<std::uint64_t>(b_row) * static_cast<std::uint64_t>(bw.scale_row_bytes));
  const std::uint8_t* const b_zp_ptr =
      bw.biases != nullptr ? (bw.biases + (static_cast<std::uint64_t>(b_row) * zero_row)) : nullptr;

  const std::uint32_t arow0 = tid >> 3U;
  const std::uint32_t acol8 = tid & 7U;
  const auto* const x_f16 = static_cast<const __half*>(a.x_bf16);
  const auto* const x2_f16 = reinterpret_cast<const __half*>(a.x2);
  const bool a_full = (m0 + static_cast<std::uint32_t>(kBM)) <= a.rows;
  const __half* const a_f16_base =
      x_f16 + (static_cast<std::uint64_t>(m0 + arow0) * a.x_stride) + (acol8 * 8U);
  const __half* const a2_f16_base =
      kDistinctX ? (x2_f16 + (static_cast<std::uint64_t>(m0 + arow0) * a.x_stride) + (acol8 * 8U))
                 : nullptr;
  const std::uint64_t a_stride32 = static_cast<std::uint64_t>(32U) * a.x_stride;

  auto issue_loads = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * kAfDenseBK;
    const std::uint32_t swz_half = half ^ ((br >> 2U) & 1U);
    std::uint8_t* const b_dst = bc_stage(stage) + (br * kAfDenseCodeStride) + (swz_half * 16U);
    if (b_live) {
      const std::uint8_t* const b_src = b_row_data + (st * 32U) + (half * 16U);
      if (b_aligned16) {
        CpAsync16(b_dst, b_src);
      } else {
        const uint2 lo = __ldg(reinterpret_cast<const uint2*>(b_src));
        const uint2 hi = __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
        *reinterpret_cast<uint2*>(b_dst) = lo;
        *reinterpret_cast<uint2*>(b_dst + 8U) = hi;
      }
    } else {
      *reinterpret_cast<uint4*>(b_dst) = make_uint4(0U, 0U, 0U, 0U);
    }
    auto load_a_tile = [&](int xin, const __half* base_ptr) {
      __half* const a_stage = as_stage(stage, xin);
      constexpr int kARows = kBM / 32;
      const __half* a_src = base_ptr + k0;
      if (a_full) {
#pragma unroll
        for (int i = 0; i < kARows; ++i) {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          CpAsync16(a_stage + (r * kAfDenseBK) + (s_c8 * 8U), a_src);
          a_src += a_stride32;
        }
      } else {
#pragma unroll
        for (int i = 0; i < kARows; ++i) {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          __half* const a_dst = a_stage + (r * kAfDenseBK) + (s_c8 * 8U);
          if (m0 + r < a.rows) {
            CpAsync16(a_dst, a_src);
          } else {
            *reinterpret_cast<uint4*>(a_dst) = make_uint4(0U, 0U, 0U, 0U);
          }
          a_src += a_stride32;
        }
      }
    };
    load_a_tile(0, a_f16_base);
    if constexpr (kDistinctX) {
      load_a_tile(1, a2_f16_base);
    }
    CpAsyncCommit();
    if (half == 0U) {
      uint2* const sb_dst = sb_stage(stage);
      if (b_live) {
        const std::uint32_t grp = k0 >> group_shift;
        const std::uint32_t s_bits =
            __ldg(reinterpret_cast<const unsigned short*>(b_scale_ptr + (grp * 2U)));
        std::uint32_t z = 8U;
        if (b_zp_ptr != nullptr) {
          const std::uint32_t zb = __ldg(b_zp_ptr + (grp >> 1U));
          z = (grp & 1U) != 0U ? ((zb >> 4U) & 15U) : (zb & 15U);
        }
        constexpr std::uint32_t kMagic = Element2<__half>::kMagic;
        sb_dst[br] = make_uint2(s_bits | (s_bits << 16U), kMagic | z | (z << 16U));
      } else {
        sb_dst[br] = make_uint2(0U, 0x64006400U);
      }
    }
  };

  float c[kMt][kNt][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
      for (int l = 0; l < 4; ++l) c[mt][nt][l] = 0.0f;

#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (static_cast<std::uint32_t>(s) < steps) {
      issue_loads(static_cast<std::uint32_t>(s), s);
    } else {
      CpAsyncCommit();
    }
  }

  const std::uint32_t row_b_base = (wn * static_cast<std::uint32_t>(kBN / 4)) + g;
  const std::uint32_t b_swz = (g & 4U) << 2U;
  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kBM / 2)) + (lane & 15U);
  const std::uint32_t lane_r7 = lane & 7U;
  const std::uint32_t lane_c8 = lane >> 4U;

  for (std::uint32_t st = 0; st < steps; ++st) {
    CpAsyncWait<kStages - 2>();
    __syncthreads();
    const std::uint32_t nxt_st = st + static_cast<std::uint32_t>(kStages - 1);
    if (nxt_st < steps) {
      issue_loads(nxt_st, static_cast<int>(nxt_st % static_cast<std::uint32_t>(kStages)));
    } else {
      CpAsyncCommit();
    }

    const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
    const __half* const a_cur = as_stage(cur, 0);
    const __half* const a2_cur = kDistinctX ? as_stage(cur, 1) : nullptr;
    const std::uint8_t* const bc_cur = bc_stage(cur);
    const uint2* const sb_cur = sb_stage(cur);

    uint2 sb[kNt];
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      sb[nt] = sb_cur[row_b_base + (static_cast<std::uint32_t>(nt) * 8U)];
    }

#pragma unroll
    for (int kk = 0; kk < kAfDenseBK; kk += 16) {
      const std::uint32_t s_c8 = ((static_cast<std::uint32_t>(kk) >> 3U) + lane_c8) ^ lane_r7;
      std::uint32_t af[2][4];
      std::uint32_t af2[2][4];
      LdMatrix4(af[0], a_cur + (a_row_base * kAfDenseBK) + (s_c8 * 8U));
      if constexpr (kDistinctX) {
        LdMatrix4(af2[0], a2_cur + (a_row_base * kAfDenseBK) + (s_c8 * 8U));
      }
      const std::uint32_t boff = ((static_cast<std::uint32_t>(kk) >> 1U) + q) ^ b_swz;
      std::uint32_t b0[kNt];
      std::uint32_t b1[kNt];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t bidx =
            ((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * kAfDenseCodeStride) + boff;
        b0[nt] = AffineDecodePairF16Zp(bc_cur[bidx], sb[nt].x, sb[nt].y);
        b1[nt] = AffineDecodePairF16Zp(bc_cur[bidx + 4U], sb[nt].x, sb[nt].y);
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        if (mt + 1 < kMt) {
          const std::uint32_t a_off =
              ((a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U)) * kAfDenseBK) +
              (s_c8 * 8U);
          LdMatrix4(af[(mt + 1) & 1], a_cur + a_off);
          if constexpr (kDistinctX) {
            LdMatrix4(af2[(mt + 1) & 1], a2_cur + a_off);
          }
        }
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          if constexpr (kDistinctX) {
            Mma<__half>(c[mt][nt], (nt < kNt / 2) ? af[mt & 1] : af2[mt & 1], b0[nt], b1[nt]);
          } else {
            Mma<__half>(c[mt][nt], af[mt & 1], b0[nt], b1[nt]);
          }
        }
      }
    }
  }
  CpAsyncWait<0>();
  __syncthreads();

  auto store_pair = [&](std::uint32_t row, std::uint32_t col, float v0, float v1) {
    if (row >= a.rows || col >= a.outputs) return;
    float* const dst = a.y + (static_cast<std::uint64_t>(row) * a.y_stride) + col;
    if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
      if (a.rows >= 512U) {
        __stcs(reinterpret_cast<float2*>(dst), make_float2(v0, v1));
      } else {
        *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
      }
    } else {
      dst[0] = v0;
      if (col + 1U < a.outputs) dst[1] = v1;
    }
  };
  if constexpr (kGlu) {
#pragma unroll
    for (int nt = 0; nt < kNt / 2; ++nt) {
      const std::uint32_t col = n0 + (wn * static_cast<std::uint32_t>(kBN / 8)) +
                                (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
      const float rsg0 = (col < a.outputs) ? RowScale(a.w, a.first + col) : 1.0f;
      const float rsg1 = (col + 1U < a.outputs) ? RowScale(a.w, a.first + col + 1U) : 1.0f;
      const float rsu0 = (col < a.outputs) ? RowScale(a.w2, a.first2 + col) : 1.0f;
      const float rsu1 = (col + 1U < a.outputs) ? RowScale(a.w2, a.first2 + col + 1U) : 1.0f;
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const std::uint32_t r0 = m0 + (wm * static_cast<std::uint32_t>(kBM / 2)) +
                                 (static_cast<std::uint32_t>(mt) * 16U) + g;
        store_pair(r0, col, GgmlFastSwiGlu(c[mt][nt][0] * rsg0, c[mt][nt + (kNt / 2)][0] * rsu0),
                   GgmlFastSwiGlu(c[mt][nt][1] * rsg1, c[mt][nt + (kNt / 2)][1] * rsu1));
        store_pair(r0 + 8U, col,
                   GgmlFastSwiGlu(c[mt][nt][2] * rsg0, c[mt][nt + (kNt / 2)][2] * rsu0),
                   GgmlFastSwiGlu(c[mt][nt][3] * rsg1, c[mt][nt + (kNt / 2)][3] * rsu1));
      }
    }
  } else {
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      const std::uint32_t col = n0 + (wn * static_cast<std::uint32_t>(kBN / 4)) +
                                (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
      const float rs0 = (col < a.outputs) ? RowScale(w, a.first + col) : 1.0f;
      const float rs1 = (col + 1U < a.outputs) ? RowScale(w, a.first + col + 1U) : 1.0f;
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const std::uint32_t r0 = m0 + (wm * static_cast<std::uint32_t>(kBM / 2)) +
                                 (static_cast<std::uint32_t>(mt) * 16U) + g;
        store_pair(r0, col, c[mt][nt][0] * rs0, c[mt][nt][1] * rs1);
        store_pair(r0 + 8U, col, c[mt][nt][2] * rs0, c[mt][nt][3] * rs1);
      }
    }
  }
#else
  (void)a;
  (void)group_shift;
  (void)zero_row;
  (void)l2_group;
#endif
}

template <int kBM, int kBN, int kStages, bool kGlu = false, bool kDistinctX = false>
bool LaunchAffineDensePipeF16ZpInst(const Args& a, std::uint32_t group_shift,
                                    std::uint64_t zero_row, cudaStream_t s) {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  bool ok = false;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v < 0) return false;
    if (v > 0) ok = true;
  }
  constexpr std::uint32_t kSmem = AffineDensePipeF16ZpSharedBytes<kBM, kBN, kStages, kDistinctX>();
  if (!ok) {
    int optin = 0;
    ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
             cudaSuccess &&
         static_cast<std::uint32_t>(optin) >= kSmem &&
         cudaFuncSetAttribute(AffineDensePipeF16ZpKernel<kBM, kBN, kStages, kGlu, kDistinctX>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(kSmem)) == cudaSuccess;
    if (device < 16) cache[device].store(ok ? 1 : -1, std::memory_order_relaxed);
    if (!ok) (void)cudaGetLastError();
  }
  if (!ok) return false;
  const dim3 grid(Blocks(a.outputs, kGlu ? (kBN / 2) : kBN), Blocks(a.rows, kBM));
  const std::uint32_t l2_group = AffineDensePipeL2Group(grid.y, kBM, a.w.k, AffineDeviceOf());
  AffineDensePipeF16ZpKernel<kBM, kBN, kStages, kGlu, kDistinctX>
      <<<grid, kAfDenseThreads, kSmem, s>>>(a, group_shift, zero_row, l2_group);
  return true;
}



template <int kBM, int kBN, int kStages, bool kBf16In, bool kBf16Scale, bool kBf16Out,
          bool kGlu = false, bool kZeroPoint = false>
bool LaunchAffineDensePipeInst(const Args& a, cudaStream_t s) {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  bool ok = false;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v < 0) return false;
    if (v > 0) ok = true;
  }
  constexpr std::uint32_t kSmem = AffineDensePipeSharedBytes<kBM, kBN, kStages, kBf16Scale>();
  if (!ok) {
    int optin = 0;
    ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
             cudaSuccess &&
         static_cast<std::uint32_t>(optin) >= kSmem &&
         cudaFuncSetAttribute(AffineDensePipeKernel<kBM, kBN, kStages, kBf16In, kBf16Scale,
                                                    kBf16Out, kGlu, kZeroPoint>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(kSmem)) == cudaSuccess;
    if (device < 16) cache[device].store(ok ? 1 : -1, std::memory_order_relaxed);
    if (!ok) (void)cudaGetLastError();
  }
  if (!ok) return false;
  const dim3 grid(Blocks(a.outputs, kGlu ? (kBN / 2) : kBN), Blocks(a.rows, kBM));
  const std::uint32_t l2_group = AffineDensePipeL2Group(grid.y, kBM, a.w.k, AffineDeviceOf());
  AffineDensePipeKernel<kBM, kBN, kStages, kBf16In, kBf16Scale, kBf16Out, kGlu, kZeroPoint>
      <<<grid, kAfDenseThreads, kSmem, s>>>(a, l2_group);
  return true;
}

template <bool kIn, bool kScale, bool kOut, bool kGlu = false, bool kZeroPoint = false>
Status LaunchAffineDensePipeKind(const Args& a, bool wide_m, cudaStream_t s) {
  const char* const name =
      kGlu ? "llmp.decode.affine_dense_pipe_glu" : "llmp.decode.affine_dense_pipe";
  if (wide_m &&
      LaunchAffineDensePipeInst<kAfDenseBMWide, kAfDenseBN, 2, kIn, kScale, kOut, kGlu, kZeroPoint>(
          a, s)) {
    return Launched(name);
  }
  if (LaunchAffineDensePipeInst<kAfDenseBM, kAfDenseBN, 2, kIn, kScale, kOut, kGlu, kZeroPoint>(
          a, s)) {
    return Launched(name);
  }
  return std::unexpected("dense pipe: device lacks required shared memory");
}

template <int kBM, int kBN, int kStages, bool kBf16Out>
bool LaunchAffineDensePipeHcMixInst(const Args& a, cudaStream_t s) {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  bool ok = false;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v < 0) return false;
    if (v > 0) ok = true;
  }
  constexpr std::uint32_t kSmem = AffineDensePipeSharedBytes<kBM, kBN, kStages, true>();
  if (!ok) {
    int optin = 0;
    ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
             cudaSuccess &&
         static_cast<std::uint32_t>(optin) >= kSmem &&
         cudaFuncSetAttribute(AffineDensePipeHcMixKernel<kBM, kBN, kStages, kBf16Out>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(kSmem)) == cudaSuccess;
    if (device < 16) cache[device].store(ok ? 1 : -1, std::memory_order_relaxed);
    if (!ok) (void)cudaGetLastError();
  }
  if (!ok) return false;
  const dim3 grid(Blocks(a.outputs, 32U), Blocks(a.rows, kBM));
  const std::uint32_t l2_group = AffineDensePipeL2Group(grid.y, kBM, a.w.k, AffineDeviceOf());
  AffineDensePipeHcMixKernel<kBM, kBN, kStages, kBf16Out>
      <<<grid, kAfDenseThreads, kSmem, s>>>(a, l2_group);
  return true;
}


}  // namespace

bool AffineDensePipeFits(const Operand& w) {
  return w.bits == 4 && (w.scale_type & kAffineZeroPoint) == 0 &&
         (w.scale_type & kAffineF16Tiles) == 0 && (w.scale_type & kAffineI8Inputs) == 0 &&
         (w.group == 32U || (w.group >= affine_common::kAfDenseBK && (w.group % affine_common::kAfDenseBK) == 0U)) &&
         (w.k % affine_common::kAfDenseBK) == 0;
}
bool AffineDensePipeBf16Fits(const Operand& w) {
  return w.bits == 4 && (w.scale_type & kAffineF16Tiles) == 0 &&
         (w.scale_type & kAffineI8Inputs) == 0 &&
         (w.group == 32U || (w.group >= affine_common::kAfDenseBK && (w.group % affine_common::kAfDenseBK) == 0U)) &&
         (w.k % affine_common::kAfDenseBK) == 0;
}
bool AffineDensePipeF16ZpFits(const Operand& w) {
  return w.bits == 4U && (w.scale_type & kAffineZeroPoint) != 0U &&
         (w.scale_type & kAffineF16Tiles) != 0U && (w.scale_type & kAffineScaleElement) == 1U &&
         w.group >= affine_common::kAfDenseBK && (w.group % affine_common::kAfDenseBK) == 0U && std::has_single_bit(w.group) &&
         (w.k % affine_common::kAfDenseBK) == 0U;
}

Status LaunchAffineDensePipeF16Zp(const Args& a, Stream stream) {
  if (!AffineDensePipeF16ZpFits(a.w)) {
    return std::unexpected(
        "dense pipe f16 zp: requires 4-bit zero-point F16-scale affine with K multiple of 64");
  }
  if (a.rows == 0 || a.outputs == 0) return {};
  if (a.x_bf16 == nullptr || (reinterpret_cast<std::uintptr_t>(a.x_bf16) & 15U) != 0U ||
      (a.x_stride % 8U) != 0U) {
    return std::unexpected("dense pipe f16 zp: requires 16-byte aligned F16 input with stride % 8");
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  const std::uint32_t group_shift = static_cast<std::uint32_t>(std::countr_zero(a.w.group));
  const std::uint64_t zero_row = (((static_cast<std::uint64_t>(a.w.k / a.w.group) * 4U) + 7U) / 8U);
  // 256x128x64 (1 CTA/SM) beats 128x128x64 (2 CTAs/SM) at long K (>= 8192, e.g.
  // Llama-70B K=8192/28672: +4.5–10%), whereas 128x128x64 (2 CTAs/SM) beats
  // 256x128x64 at shorter K (< 8192, e.g. Qwen3.8 MLX K=2560/6144: +3.7–13.6%)
  // by overlapping prologue/epilogue and barrier stalls across 2 CTAs/SM.
  const bool wide_m =
      (a.rows >= 512U) && (a.w.k >= 8192U) &&
      (static_cast<std::uint64_t>(Blocks(a.rows, affine_common::kAfDenseBMWide)) * Blocks(a.outputs, affine_common::kAfDenseBN) >=
       2ULL * affine_common::AffineMinWideCtas(affine_common::AffineDeviceOf()));
  if (wide_m &&
      LaunchAffineDensePipeF16ZpInst<affine_common::kAfDenseBMWide, affine_common::kAfDenseBN, 2>(a, group_shift, zero_row, s)) {
    return Launched("llmp.decode.affine_dense_pipe_f16_zp");
  }
  if (LaunchAffineDensePipeF16ZpInst<affine_common::kAfDenseBM, affine_common::kAfDenseBN, 2>(a, group_shift, zero_row, s)) {
    return Launched("llmp.decode.affine_dense_pipe_f16_zp");
  }
  return std::unexpected("dense pipe f16 zp: device lacks required shared memory");
}

Status LaunchAffineDensePipeF16ZpGlu(const Args& a, Stream stream) {
  if (!AffineDensePipeF16ZpFits(a.w) || !AffineDensePipeF16ZpFits(a.w2) ||
      a.w2.group != a.w.group || a.w2.k != a.w.k) {
    return std::unexpected(
        "dense pipe f16 zp glu: requires matching 4-bit zero-point F16-scale affine weights");
  }
  if (a.rows == 0 || a.outputs == 0) return {};
  if (a.x_bf16 == nullptr || (reinterpret_cast<std::uintptr_t>(a.x_bf16) & 15U) != 0U ||
      (a.x_stride % 8U) != 0U) {
    return std::unexpected(
        "dense pipe f16 zp glu: requires 16-byte aligned F16 input with stride % 8");
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  const std::uint32_t group_shift = static_cast<std::uint32_t>(std::countr_zero(a.w.group));
  const std::uint64_t zero_row = (((static_cast<std::uint64_t>(a.w.k / a.w.group) * 4U) + 7U) / 8U);
  if (a.x2 != nullptr) {
    if ((reinterpret_cast<std::uintptr_t>(a.x2) & 15U) != 0U) {
      return std::unexpected("dense pipe f16 zp glu: requires 16-byte aligned second F16 input");
    }
    if (LaunchAffineDensePipeF16ZpInst<64, affine_common::kAfDenseBN, 2, true, true>(a, group_shift, zero_row,
                                                                      s)) {
      return Launched("llmp.decode.affine_dense_pipe_f16_zp_glu");
    }
    return std::unexpected("dense pipe f16 zp glu: device lacks required shared memory");
  }
  const bool wide_m = (a.rows >= 512U) && (a.w.k >= 8192U) &&
                      (static_cast<std::uint64_t>(Blocks(a.rows, affine_common::kAfDenseBMWide)) *
                           Blocks(a.outputs, affine_common::kAfDenseBN / 2) >=
                       affine_common::AffineMinWideCtas(affine_common::AffineDeviceOf()));
  if (wide_m && LaunchAffineDensePipeF16ZpInst<affine_common::kAfDenseBMWide, affine_common::kAfDenseBN, 2, true>(a, group_shift,
                                                                                    zero_row, s)) {
    return Launched("llmp.decode.affine_dense_pipe_f16_zp_glu");
  }
  if (LaunchAffineDensePipeF16ZpInst<affine_common::kAfDenseBM, affine_common::kAfDenseBN, 2, true>(a, group_shift, zero_row,
                                                                      s)) {
    return Launched("llmp.decode.affine_dense_pipe_f16_zp_glu");
  }
  return std::unexpected("dense pipe f16 zp glu: device lacks required shared memory");
}

Status LaunchAffineDensePipe(const Args& a, Stream stream) {
  if (!AffineDensePipeBf16Fits(a.w)) {
    return std::unexpected("dense pipe: requires 4-bit BF16 affine with K a multiple of 64");
  }
  if (a.rows == 0 || a.outputs == 0) return {};
  auto* const s = static_cast<cudaStream_t>(stream);
  const bool bf16_in = a.x_bf16 != nullptr;
  const bool frac_off = (a.w.scale_type & kAffineFractionalOffset) != 0U;
  const bool bf16_scale = !frac_off && (a.w.scale_type & kAffineScaleElement) == 2U;
  const bool bf16_out = a.y_bf16 != nullptr;
  const bool zp = (a.w.scale_type & kAffineZeroPoint) != 0U;
  if (!zp && bf16_in && bf16_scale && a.rows <= 4U && (a.w.group == 32U || a.w.group == 64U) &&
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(a.x_bf16) & 15U) == 0U) && ((a.x_stride & 7U) == 0U)) {
    const bool grp32 = (a.w.group == 32U);
    if (bf16_out) {
      return grp32 ? LaunchAffineBf16IoVec<true, true>(a, s)
                   : LaunchAffineBf16IoVec<false, true>(a, s);
    }
    return grp32 ? LaunchAffineBf16IoVec<true, false>(a, s)
                 : LaunchAffineBf16IoVec<false, false>(a, s);
  }
  // 256x128x64 (1 CTA/SM) beats 128x128x64 (2 CTAs/SM) at long K (>= 8192, e.g.
  // Llama-70B K=8192/28672: +4.5–10%), whereas 128x128x64 (2 CTAs/SM) beats
  // 256x128x64 at shorter K (< 8192, e.g. Qwen3.8 MLX K=2560/6144: +3.7–13.6%)
  // by overlapping prologue/epilogue and barrier stalls across 2 CTAs/SM.
  const bool wide_m =
      (a.rows >= 512U) && (a.w.k >= 8192U) &&
      (static_cast<std::uint64_t>(Blocks(a.rows, affine_common::kAfDenseBMWide)) * Blocks(a.outputs, affine_common::kAfDenseBN) >=
       2ULL * affine_common::AffineMinWideCtas(affine_common::AffineDeviceOf()));
  if (zp) {
    if (bf16_out) {
      if (bf16_in) {
        return bf16_scale ? LaunchAffineDensePipeKind<true, true, true, false, true>(a, wide_m, s)
                          : LaunchAffineDensePipeKind<true, false, true, false, true>(a, wide_m, s);
      }
      return std::unexpected("dense pipe zp: F32 input with BF16 output requires BF16 input");
    }
    if (bf16_in) {
      return bf16_scale ? LaunchAffineDensePipeKind<true, true, false, false, true>(a, wide_m, s)
                        : LaunchAffineDensePipeKind<true, false, false, false, true>(a, wide_m, s);
    }
    return bf16_scale ? LaunchAffineDensePipeKind<false, true, false, false, true>(a, wide_m, s)
                      : LaunchAffineDensePipeKind<false, false, false, false, true>(a, wide_m, s);
  }
  if (bf16_out) {
    if (bf16_in) {
      return bf16_scale ? LaunchAffineDensePipeKind<true, true, true>(a, wide_m, s)
                        : LaunchAffineDensePipeKind<true, false, true>(a, wide_m, s);
    }
    return bf16_scale ? LaunchAffineDensePipeKind<false, true, true>(a, wide_m, s)
                      : LaunchAffineDensePipeKind<false, false, true>(a, wide_m, s);
  }
  if (bf16_in) {
    return bf16_scale ? LaunchAffineDensePipeKind<true, true, false>(a, wide_m, s)
                      : LaunchAffineDensePipeKind<true, false, false>(a, wide_m, s);
  }
  return bf16_scale ? LaunchAffineDensePipeKind<false, true, false>(a, wide_m, s)
                    : LaunchAffineDensePipeKind<false, false, false>(a, wide_m, s);
}

Status LaunchAffineDensePipeGlu(const Args& a, Stream stream) {
  if (!AffineDensePipeFits(a.w) || !AffineDensePipeFits(a.w2) || a.w2.group != a.w.group ||
      a.w2.k != a.w.k ||
      (a.w.scale_type & kAffineScaleElement) != (a.w2.scale_type & kAffineScaleElement)) {
    return std::unexpected("dense pipe glu: requires matching 4-bit bias-mode BF16 affine weights");
  }
  if (a.rows == 0 || a.outputs == 0) return {};
  auto* const s = static_cast<cudaStream_t>(stream);
  const bool bf16_in = a.x_bf16 != nullptr;
  const bool frac_off = ((a.w.scale_type | a.w2.scale_type) & kAffineFractionalOffset) != 0U;
  const bool bf16_scale = !frac_off && (a.w.scale_type & kAffineScaleElement) == 2U;
  const bool bf16_out = a.y_bf16 != nullptr;
  const bool wide_m = (a.rows >= 512U) && (a.w.k >= 8192U) &&
                      (static_cast<std::uint64_t>(Blocks(a.rows, affine_common::kAfDenseBMWide)) *
                           Blocks(a.outputs, affine_common::kAfDenseBN / 2) >=
                       affine_common::AffineMinWideCtas(affine_common::AffineDeviceOf()));
  if (bf16_out) {
    if (bf16_in) {
      return bf16_scale ? LaunchAffineDensePipeKind<true, true, true, true>(a, wide_m, s)
                        : LaunchAffineDensePipeKind<true, false, true, true>(a, wide_m, s);
    }
    return bf16_scale ? LaunchAffineDensePipeKind<false, true, true, true>(a, wide_m, s)
                      : LaunchAffineDensePipeKind<false, false, true, true>(a, wide_m, s);
  }
  if (bf16_in) {
    return bf16_scale ? LaunchAffineDensePipeKind<true, true, false, true>(a, wide_m, s)
                      : LaunchAffineDensePipeKind<true, false, false, true>(a, wide_m, s);
  }
  return bf16_scale ? LaunchAffineDensePipeKind<false, true, false, true>(a, wide_m, s)
                    : LaunchAffineDensePipeKind<false, false, false, true>(a, wide_m, s);
}

Status LaunchAffineDensePipeHcMix(const Args& a, Stream stream) {
  if (!AffineDensePipeFits(a.w) || (a.w.scale_type & kAffineScaleElement) != 2U ||
      (a.w.scale_type & kAffineFractionalOffset) != 0U) {
    return std::unexpected("dense pipe hc_mix: requires 4-bit bias-mode BF16-scale affine weight");
  }
  if (a.rows == 0 || a.outputs == 0) return {};
  auto* const s = static_cast<cudaStream_t>(stream);
  const bool bf16_out = a.y_bf16 != nullptr;
  const bool ok = bf16_out ? LaunchAffineDensePipeHcMixInst<affine_common::kAfDenseBM, affine_common::kAfDenseBN, 2, true>(a, s)
                           : LaunchAffineDensePipeHcMixInst<affine_common::kAfDenseBM, affine_common::kAfDenseBN, 2, false>(a, s);
  if (!ok) return std::unexpected("dense pipe hc_mix: device lacks required shared memory");
  return Launched("llmp.decode.affine_dense_pipe_hc_mix");
}


namespace affine_dispatch {

Status LaunchAffineBf16IoVec(const Args& a, bool grp32, bool bf16_out, cudaStream_t s) {
  if (grp32) {
    return bf16_out ? llmp::kernels::decode::LaunchAffineBf16IoVec<true, true>(a, s)
                    : llmp::kernels::decode::LaunchAffineBf16IoVec<true, false>(a, s);
  }
  return bf16_out ? llmp::kernels::decode::LaunchAffineBf16IoVec<false, true>(a, s)
                  : llmp::kernels::decode::LaunchAffineBf16IoVec<false, false>(a, s);
}
bool TryLaunchAffineQmmSmallM(const Args& a, bool glu, Stream stream) {
  return glu ? llmp::kernels::decode::TryLaunchAffineQmmSmallM<true>(a, stream)
             : llmp::kernels::decode::TryLaunchAffineQmmSmallM<false>(a, stream);
}
bool TryLaunchAffineQmmSmallMMulti(const MultiArgs& a,
                                   const affine_common::AffineDevice& device, cudaStream_t s) {
  return llmp::kernels::decode::TryLaunchAffineQmmSmallMMulti(a, device, s);
}

}  // namespace affine_dispatch
}  // namespace llmp::kernels::decode
