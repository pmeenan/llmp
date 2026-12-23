// SPDX-FileCopyrightText: 2026 TensorFold contributors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Capability-gated CUDA kernels for TFQ6 (IH-4 SWAR + A8 Hadamard):
//   - Decode A8 `dp4a` GEMV (`kDp4a`: `__CUDA_ARCH__ >= 700`)
//   - Prefill A8 `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
//       (`kInt8Mma | kBf16Mma`: `__CUDA_ARCH__ >= 800`)
//   - Portable A16 FP32-accumulate fallback (every CUDA device, incl. sm_75)
//   - Grouped MoE forward supporting independent gate/up/down rates (1..12),
//     half-bit `rate_x2 = 1` specialization, fused activation, and weighted
//     scatter-reduce.
//
// Zero `arch == 121` or SKU checks; zero silent no-ops; CUDA-graph capturable.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <mutex>
#include <type_traits>

#include "execution/registry.h"
#include "kernels/decode/tfq6_common.cuh"
#include "kernels/decode/tfq6_moe.h"
#include "kernels/device/device_features.cuh"

namespace llmp::kernels::decode {
namespace {

namespace dev = tfq6_dev;

constexpr std::uint32_t kThreads = 256U;  // 8 warps = one 128-row block
constexpr std::uint32_t kWarps = 8U;

// Compile-time specialization for half-bit (`rate_x2 = 1`, the dominant
// TFQ-Micro rate), runtime-descriptor 1..2-LDG path for `rate_x2 = 2..12`.
template <int kRateMode>
__device__ __forceinline__ void DecodeDispatchMode(const std::uint32_t* __restrict__ tw,
                                                   const dev::LaneDesc& d, std::uint32_t lane,
                                                   std::uint32_t& pk_lo, std::uint32_t& pk_hi) {
  if constexpr (kRateMode == 0) {
    dev::DecodeStepsI8<1U>(tw, lane, pk_lo, pk_hi);
  } else if constexpr (kRateMode == 1) {
    dev::DecodeStepsI8Dyn<false>(tw, d, lane, pk_lo, pk_hi);
  } else {
    dev::DecodeStepsI8Dyn<true>(tw, d, lane, pk_lo, pk_hi);
  }
}

__device__ __forceinline__ bool ValidMatDesc(const Tfq6MatrixDesc& mat) {
  return mat.words != nullptr && mat.scales != nullptr && mat.rows > 0U && mat.cols > 0U &&
         (mat.rows % 128U) == 0U && (mat.cols % 128U) == 0U && mat.rate_x2 >= 1U &&
         mat.rate_x2 <= 12U && ((reinterpret_cast<std::uintptr_t>(mat.su) & 7U) == 0U) &&
         ((reinterpret_cast<std::uintptr_t>(mat.sv) & 7U) == 0U);
}

__device__ __forceinline__ bool ValidMatDescShape(const Tfq6MatrixDesc& mat, std::uint32_t out_dim,
                                                  std::uint32_t in_dim) {
  return ValidMatDesc(mat) && mat.rows == out_dim && mat.cols == in_dim;
}

// ---------------------------------------------------------------------------
// Single-row block matvec (128 output rows/CTA), batching 8 bc blocks at once
// so all 8 warps rotate/quantize in parallel (1 barrier per 8 bc blocks
// instead of 2 per bc block = 16x fewer barriers).
// ---------------------------------------------------------------------------
struct VecDp4aSm {
  alignas(16) float y[128U];
  alignas(16) std::uint32_t q[8U][32U];
  alignas(16) float xsc[8U];
};

struct VecA16Sm {
  alignas(16) float x[8U][128U];
  alignas(16) float y[128U];
};

template <int kRateMode>
__device__ __forceinline__ void BlockProjDp4a128Impl(const Tfq6MatrixDesc& mat, const float* x_row,
                                                     float* local_out, std::uint32_t br,
                                                     std::uint32_t warp, std::uint32_t lane,
                                                     VecDp4aSm& sm) {
  const std::uint32_t nbc = mat.cols / 128U;
  const dev::LaneDesc d = dev::MakeLaneDesc(mat.rate_x2, lane);
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t t = lane & 3U;
  const std::uint32_t tw_n = (kRateMode == 0) ? 4U : d.tw();
  const std::uint64_t row_w_stride = static_cast<std::uint64_t>(nbc) * (tw_n << 6U);
  const std::uint32_t* row_w = mat.words + (static_cast<std::uint64_t>(br) * row_w_stride);
  const std::uint16_t* row_sc = mat.scales + (static_cast<std::uint64_t>(br) * nbc);

  float acc_lo = 0.0F;
  float acc_hi = 0.0F;

  for (std::uint32_t bc_base = 0U; bc_base < nbc; bc_base += kWarps) {
    const std::uint32_t nb_c = min(kWarps, nbc - bc_base);
    if (warp < nb_c) {
      const std::uint32_t bc = bc_base + warp;
      const std::uint32_t col = (bc * 128U) + (lane * 4U);
      float4 vx = *reinterpret_cast<const float4*>(x_row + col);
      vx = dev::MulHalf4(vx, mat.su, col);
      dev::Fwht128Simd4(vx, lane);
      std::uint32_t pk = 0U;
      float xsc = 0.0F;
      dev::QuantA8Warp(vx, pk, xsc);
      sm.q[warp][lane] = pk;
      if (lane == 0U) sm.xsc[warp] = xsc;
    }
    __syncthreads();

    for (std::uint32_t bi = 0U; bi < nb_c; ++bi) {
      const std::uint32_t bc = bc_base + bi;
      const std::uint32_t* blk_w = row_w + (static_cast<std::uint64_t>(bc) * (tw_n << 6U));
      const float sc_tot =
          __half2float(*reinterpret_cast<const __half*>(&row_sc[bc])) * d.unit * sm.xsc[bi];
      std::int32_t dlo = 0;
      std::int32_t dhi = 0;
#pragma unroll
      for (std::uint32_t tc8 = 0U; tc8 < 8U; ++tc8) {
        std::uint32_t pk_lo = 0U;
        std::uint32_t pk_hi = 0U;
        DecodeDispatchMode<kRateMode>(blk_w + (((8U * tc8) + warp) * tw_n), d, lane, pk_lo, pk_hi);
        const std::uint32_t x_pk = sm.q[bi][(tc8 * 4U) + t];
        dlo = dev::Dp4aS8(pk_lo, x_pk, dlo);
        dhi = dev::Dp4aS8(pk_hi, x_pk, dhi);
      }
      dlo += __shfl_xor_sync(0xFFFFFFFFU, dlo, 1);
      dlo += __shfl_xor_sync(0xFFFFFFFFU, dlo, 2);
      dhi += __shfl_xor_sync(0xFFFFFFFFU, dhi, 1);
      dhi += __shfl_xor_sync(0xFFFFFFFFU, dhi, 2);
      acc_lo = fmaf(static_cast<float>(dlo), sc_tot, acc_lo);
      acc_hi = fmaf(static_cast<float>(dhi), sc_tot, acc_hi);
    }
    if ((bc_base + kWarps) < nbc) {
      __syncthreads();
    }
  }

  if (t == 0U) {
    sm.y[(warp * 16U) + g] = acc_lo;
    sm.y[(warp * 16U) + g + 8U] = acc_hi;
  }
  __syncthreads();
  if (warp == 0U) {
    float4 vy = *reinterpret_cast<const float4*>(sm.y + (lane * 4U));
    dev::Fwht128Simd4(vy, lane);
    const std::uint32_t out_col = (br * 128U) + (lane * 4U);
    vy = dev::MulHalf4(vy, mat.sv, out_col);
    *reinterpret_cast<float4*>(local_out + (lane * 4U)) = vy;
  }
  __syncthreads();
}

template <int kRateMode>
__device__ __forceinline__ void BlockProjA16128Impl(const Tfq6MatrixDesc& mat, const float* x_row,
                                                    float* local_out, std::uint32_t br,
                                                    std::uint32_t warp, std::uint32_t lane,
                                                    VecA16Sm& sm) {
  const std::uint32_t nbc = mat.cols / 128U;
  const dev::LaneDesc d = dev::MakeLaneDesc(mat.rate_x2, lane);
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t t = lane & 3U;
  const std::uint32_t tw_n = (kRateMode == 0) ? 4U : d.tw();
  const std::uint64_t row_w_stride = static_cast<std::uint64_t>(nbc) * (tw_n << 6U);
  const std::uint32_t* row_w = mat.words + (static_cast<std::uint64_t>(br) * row_w_stride);
  const std::uint16_t* row_sc = mat.scales + (static_cast<std::uint64_t>(br) * nbc);

  float acc_lo = 0.0F;
  float acc_hi = 0.0F;

  for (std::uint32_t bc_base = 0U; bc_base < nbc; bc_base += kWarps) {
    const std::uint32_t nb_c = min(kWarps, nbc - bc_base);
    if (warp < nb_c) {
      const std::uint32_t bc = bc_base + warp;
      const std::uint32_t col = (bc * 128U) + (lane * 4U);
      float4 vx = *reinterpret_cast<const float4*>(x_row + col);
      vx = dev::MulHalf4(vx, mat.su, col);
      dev::Fwht128Simd4(vx, lane);
      *reinterpret_cast<float4*>(sm.x[warp] + (lane * 4U)) = vx;
    }
    __syncthreads();

    for (std::uint32_t bi = 0U; bi < nb_c; ++bi) {
      const std::uint32_t bc = bc_base + bi;
      const std::uint32_t* blk_w = row_w + (static_cast<std::uint64_t>(bc) * (tw_n << 6U));
      const float fsc = __half2float(*reinterpret_cast<const __half*>(&row_sc[bc])) * d.unit;
      float blo = 0.0F;
      float bhi = 0.0F;
#pragma unroll
      for (std::uint32_t tc8 = 0U; tc8 < 8U; ++tc8) {
        std::uint32_t pk_lo = 0U;
        std::uint32_t pk_hi = 0U;
        DecodeDispatchMode<kRateMode>(blk_w + (((8U * tc8) + warp) * tw_n), d, lane, pk_lo, pk_hi);
        const float4 w_lo = dev::UnpackI8F4(pk_lo);
        const float4 w_hi = dev::UnpackI8F4(pk_hi);
        const float4 vx = *reinterpret_cast<const float4*>(sm.x[bi] + (tc8 * 16U) + (t * 4U));
        blo = fmaf(w_lo.x, vx.x, blo);
        blo = fmaf(w_lo.y, vx.y, blo);
        blo = fmaf(w_lo.z, vx.z, blo);
        blo = fmaf(w_lo.w, vx.w, blo);
        bhi = fmaf(w_hi.x, vx.x, bhi);
        bhi = fmaf(w_hi.y, vx.y, bhi);
        bhi = fmaf(w_hi.z, vx.z, bhi);
        bhi = fmaf(w_hi.w, vx.w, bhi);
      }
      acc_lo = fmaf(blo, fsc, acc_lo);
      acc_hi = fmaf(bhi, fsc, acc_hi);
    }
    if ((bc_base + kWarps) < nbc) {
      __syncthreads();
    }
  }

  acc_lo += __shfl_xor_sync(0xFFFFFFFFU, acc_lo, 1);
  acc_lo += __shfl_xor_sync(0xFFFFFFFFU, acc_lo, 2);
  acc_hi += __shfl_xor_sync(0xFFFFFFFFU, acc_hi, 1);
  acc_hi += __shfl_xor_sync(0xFFFFFFFFU, acc_hi, 2);
  if (t == 0U) {
    sm.y[(warp * 16U) + g] = acc_lo;
    sm.y[(warp * 16U) + g + 8U] = acc_hi;
  }
  __syncthreads();
  if (warp == 0U) {
    float4 vy = *reinterpret_cast<const float4*>(sm.y + (lane * 4U));
    dev::Fwht128Simd4(vy, lane);
    const std::uint32_t out_col = (br * 128U) + (lane * 4U);
    vy = dev::MulHalf4(vy, mat.sv, out_col);
    *reinterpret_cast<float4*>(local_out + (lane * 4U)) = vy;
  }
  __syncthreads();
}

// Compact single-bc A16 fallback (only needs 512 B x-scratch + 512 B y-scratch)
// so dp4a and A8 MMA kernels stay exact on `!mat.a8_eligible` matrices without
// bloating their shared memory or register footprint.
__device__ __forceinline__ void BlockProjA16Compact128(const Tfq6MatrixDesc& mat,
                                                       const float* x_row, float* local_out,
                                                       std::uint32_t br, std::uint32_t warp,
                                                       std::uint32_t lane, float* sm_x,
                                                       float* sm_y) {
  const std::uint32_t nbc = mat.cols / 128U;
  const dev::LaneDesc d = dev::MakeLaneDesc(mat.rate_x2, lane);
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t t = lane & 3U;
  const std::uint32_t tw_n = d.tw();
  const std::uint64_t row_w_stride = static_cast<std::uint64_t>(nbc) * (tw_n << 6U);
  const std::uint32_t* row_w = mat.words + (static_cast<std::uint64_t>(br) * row_w_stride);
  const std::uint16_t* row_sc = mat.scales + (static_cast<std::uint64_t>(br) * nbc);

  float acc_lo = 0.0F;
  float acc_hi = 0.0F;
  for (std::uint32_t bc = 0U; bc < nbc; ++bc) {
    if (warp == 0U) {
      const std::uint32_t col = (bc * 128U) + (lane * 4U);
      float4 vx = *reinterpret_cast<const float4*>(x_row + col);
      vx = dev::MulHalf4(vx, mat.su, col);
      dev::Fwht128Simd4(vx, lane);
      *reinterpret_cast<float4*>(sm_x + (lane * 4U)) = vx;
    }
    __syncthreads();
    const std::uint32_t* blk_w = row_w + (static_cast<std::uint64_t>(bc) * (tw_n << 6U));
    const float fsc = __half2float(*reinterpret_cast<const __half*>(&row_sc[bc])) * d.unit;
    float blo = 0.0F;
    float bhi = 0.0F;
    for (std::uint32_t tc8 = 0U; tc8 < 8U; ++tc8) {
      std::uint32_t pk_lo = 0U;
      std::uint32_t pk_hi = 0U;
      if (mat.rate_x2 <= 8U) {
        dev::DecodeStepsI8Dyn<false>(blk_w + (((8U * tc8) + warp) * tw_n), d, lane, pk_lo, pk_hi);
      } else {
        dev::DecodeStepsI8Dyn<true>(blk_w + (((8U * tc8) + warp) * tw_n), d, lane, pk_lo, pk_hi);
      }
      const float4 w_lo = dev::UnpackI8F4(pk_lo);
      const float4 w_hi = dev::UnpackI8F4(pk_hi);
      const float4 vx = *reinterpret_cast<const float4*>(sm_x + (tc8 * 16U) + (t * 4U));
      blo = fmaf(w_lo.x, vx.x, blo);
      blo = fmaf(w_lo.y, vx.y, blo);
      blo = fmaf(w_lo.z, vx.z, blo);
      blo = fmaf(w_lo.w, vx.w, blo);
      bhi = fmaf(w_hi.x, vx.x, bhi);
      bhi = fmaf(w_hi.y, vx.y, bhi);
      bhi = fmaf(w_hi.z, vx.z, bhi);
      bhi = fmaf(w_hi.w, vx.w, bhi);
    }
    acc_lo = fmaf(blo, fsc, acc_lo);
    acc_hi = fmaf(bhi, fsc, acc_hi);
    __syncthreads();
  }
  acc_lo += __shfl_xor_sync(0xFFFFFFFFU, acc_lo, 1);
  acc_lo += __shfl_xor_sync(0xFFFFFFFFU, acc_lo, 2);
  acc_hi += __shfl_xor_sync(0xFFFFFFFFU, acc_hi, 1);
  acc_hi += __shfl_xor_sync(0xFFFFFFFFU, acc_hi, 2);
  if (t == 0U) {
    sm_y[(warp * 16U) + g] = acc_lo;
    sm_y[(warp * 16U) + g + 8U] = acc_hi;
  }
  __syncthreads();
  if (warp == 0U) {
    float4 vy = *reinterpret_cast<const float4*>(sm_y + (lane * 4U));
    dev::Fwht128Simd4(vy, lane);
    const std::uint32_t out_col = (br * 128U) + (lane * 4U);
    vy = dev::MulHalf4(vy, mat.sv, out_col);
    *reinterpret_cast<float4*>(local_out + (lane * 4U)) = vy;
  }
  __syncthreads();
}

__device__ __forceinline__ void BlockProjDp4aToLocal128(const Tfq6MatrixDesc& mat,
                                                        const float* x_row, float* local_out,
                                                        std::uint32_t br, std::uint32_t warp,
                                                        std::uint32_t lane, VecDp4aSm& sm) {
  if (!mat.a8_eligible) {
    BlockProjA16Compact128(mat, x_row, local_out, br, warp, lane, reinterpret_cast<float*>(sm.q[0]),
                           sm.y);
    return;
  }
  if (mat.rate_x2 == 1U) {
    BlockProjDp4a128Impl<0>(mat, x_row, local_out, br, warp, lane, sm);
  } else if (mat.rate_x2 <= 8U) {
    BlockProjDp4a128Impl<1>(mat, x_row, local_out, br, warp, lane, sm);
  } else {
    BlockProjDp4a128Impl<2>(mat, x_row, local_out, br, warp, lane, sm);
  }
}

__device__ __forceinline__ void BlockProjA16ToLocal128(const Tfq6MatrixDesc& mat,
                                                       const float* x_row, float* local_out,
                                                       std::uint32_t br, std::uint32_t warp,
                                                       std::uint32_t lane, VecA16Sm& sm) {
  if (mat.rate_x2 == 1U) {
    BlockProjA16128Impl<0>(mat, x_row, local_out, br, warp, lane, sm);
  } else if (mat.rate_x2 <= 8U) {
    BlockProjA16128Impl<1>(mat, x_row, local_out, br, warp, lane, sm);
  } else {
    BlockProjA16128Impl<2>(mat, x_row, local_out, br, warp, lane, sm);
  }
}

// ---------------------------------------------------------------------------
// A8 mma.sync.aligned.m16n8k32.s8 tile helper (TILE_BM = 16, kBcBatch = 4)
// ---------------------------------------------------------------------------
constexpr std::uint32_t kMmaBcBatch = 4U;
struct A8MmaSm {
  alignas(16) std::uint8_t a8[kMmaBcBatch][16U * 144U];
  alignas(16) float xsc[kMmaBcBatch][16U];
  alignas(16) float y[16U][128U];
};

// Parallel warp-0 ballot scan for up to 16 matching slots for `eid`.
__device__ __forceinline__ void ScanExpertSlots(const std::int32_t* __restrict__ topk_ids,
                                                std::uint32_t num_slots, std::uint32_t eid,
                                                std::uint32_t& cursor, std::uint32_t* s_slots,
                                                std::uint32_t& s_nb, std::uint32_t& s_cursor) {
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  if (warp == 0U) {
    std::uint32_t nb = 0U;
    std::uint32_t cur = cursor;
    const auto target = static_cast<std::int32_t>(eid);
    while (cur < num_slots && nb < 16U) {
      const std::uint32_t idx = cur + lane;
      const bool hit = (idx < num_slots) && (topk_ids[idx] == target);
      unsigned mask = __ballot_sync(0xFFFFFFFFU, hit);
      const std::uint32_t need = 16U - nb;
      const auto hits = static_cast<std::uint32_t>(__popc(mask));
      if (hits <= need) {
        if (hit) {
          const auto off = static_cast<std::uint32_t>(__popc(mask & ((1U << lane) - 1U)));
          s_slots[nb + off] = idx;
        }
        nb += hits;
        cur += 32U;
      } else {
        // Fill exact remaining slots and stop cursor right after the 16th match.
        std::uint32_t last_lane = 0U;
        for (std::uint32_t k = 0U; k < need; ++k) {
          const auto bit = static_cast<std::uint32_t>(__ffs(static_cast<int>(mask)) - 1);
          if (lane == 0U) s_slots[nb + k] = cur + bit;
          last_lane = bit;
          mask &= (mask - 1U);
        }
        nb = 16U;
        cur += last_lane + 1U;
        break;
      }
    }
    if (lane == 0U) {
      s_nb = nb;
      s_cursor = cur;
    }
  }
  __syncthreads();
}

// When `slot_rows != nullptr`, gathers input row `slot_rows[rl] / row_div`
// (for MoE gate/up: `row_div = top_k`; for MoE down: `row_div = 1`).
// On architectures without `m16n8k32.s8` (`__CUDA_ARCH__ < 800`), falls back
// to exact per-row dp4a/ALU loops so there are zero silent no-ops.
template <int kRateMode>
__device__ __forceinline__ void BlockMatmulA8MmaTileImpl(
    const Tfq6MatrixDesc& mat, const float* x_base, std::uint32_t x_stride,
    const std::uint32_t* slot_rows, std::uint32_t row_div, std::uint32_t br, std::uint32_t nb,
    std::uint32_t warp, std::uint32_t lane, A8MmaSm& sm) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const std::uint32_t nbc = mat.cols / 128U;
  const dev::LaneDesc d = dev::MakeLaneDesc(mat.rate_x2, lane);
  const std::uint32_t tw_n = (kRateMode == 0) ? 4U : d.tw();
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t t = lane & 3U;
  const std::uint64_t row_w_stride = static_cast<std::uint64_t>(nbc) * (tw_n << 6U);
  const std::uint32_t* row_w = mat.words + (static_cast<std::uint64_t>(br) * row_w_stride);
  const std::uint16_t* row_sc = mat.scales + (static_cast<std::uint64_t>(br) * nbc);

  float acc[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

  for (std::uint32_t bc_base = 0U; bc_base < nbc; bc_base += kMmaBcBatch) {
    const std::uint32_t nb_c = min(kMmaBcBatch, nbc - bc_base);
    const std::uint32_t total_items = nb_c * nb;
    for (std::uint32_t item = warp; item < total_items; item += kWarps) {
      const std::uint32_t bi = item / nb;
      const std::uint32_t rl = item - (bi * nb);
      const std::uint32_t bc = bc_base + bi;
      const std::uint32_t src_row = slot_rows ? (slot_rows[rl] / row_div) : rl;
      const std::uint32_t col = (bc * 128U) + (lane * 4U);
      float4 vx = *reinterpret_cast<const float4*>(
          x_base + (static_cast<std::uint64_t>(src_row) * x_stride) + col);
      vx = dev::MulHalf4(vx, mat.su, col);
      dev::Fwht128Simd4(vx, lane);
      std::uint32_t pk = 0U;
      float sc = 0.0F;
      dev::QuantA8Warp(vx, pk, sc);
      *reinterpret_cast<std::uint32_t*>(sm.a8[bi] + (rl * 144U) + (lane * 4U)) = pk;
      if (lane == 0U) sm.xsc[bi][rl] = sc;
    }
    __syncthreads();

    for (std::uint32_t bi = 0U; bi < nb_c; ++bi) {
      const std::uint32_t bc = bc_base + bi;
      const std::uint32_t* blk_w = row_w + (static_cast<std::uint64_t>(bc) * (tw_n << 6U));
      const float fsc = __half2float(*reinterpret_cast<const __half*>(&row_sc[bc])) * d.unit;
      std::int32_t d0[4] = {0, 0, 0, 0};
      std::int32_t d1[4] = {0, 0, 0, 0};
#pragma unroll
      for (std::uint32_t tk = 0U; tk < 4U; ++tk) {
        std::uint32_t b_lo[2];
        std::uint32_t b_hi[2];
        DecodeDispatchMode<kRateMode>(blk_w + (((8U * (2U * tk)) + warp) * tw_n), d, lane, b_lo[0],
                                      b_hi[0]);
        DecodeDispatchMode<kRateMode>(blk_w + (((8U * ((2U * tk) + 1U)) + warp) * tw_n), d, lane,
                                      b_lo[1], b_hi[1]);
        const std::uint8_t* a0p = sm.a8[bi] + (g * 144U) + (tk * 32U) + (t * 4U);
        const std::uint8_t* a1p = a0p + (8U * 144U);
        const std::uint32_t a[4] = {
            *reinterpret_cast<const std::uint32_t*>(a0p),
            (g + 8U < nb) ? *reinterpret_cast<const std::uint32_t*>(a1p) : 0U,
            *reinterpret_cast<const std::uint32_t*>(a0p + 16U),
            (g + 8U < nb) ? *reinterpret_cast<const std::uint32_t*>(a1p + 16U) : 0U,
        };
        dev::MmaS8M16N8K32(d0, a, b_lo);
        dev::MmaS8M16N8K32(d1, a, b_hi);
      }
      const float sc0 = fsc * sm.xsc[bi][g];
      const float sc1 = fsc * ((g + 8U < nb) ? sm.xsc[bi][g + 8U] : 0.0F);
      acc[0] = fmaf(static_cast<float>(d0[0]), sc0, acc[0]);
      acc[1] = fmaf(static_cast<float>(d0[1]), sc0, acc[1]);
      acc[2] = fmaf(static_cast<float>(d0[2]), sc1, acc[2]);
      acc[3] = fmaf(static_cast<float>(d0[3]), sc1, acc[3]);
      acc[4] = fmaf(static_cast<float>(d1[0]), sc0, acc[4]);
      acc[5] = fmaf(static_cast<float>(d1[1]), sc0, acc[5]);
      acc[6] = fmaf(static_cast<float>(d1[2]), sc1, acc[6]);
      acc[7] = fmaf(static_cast<float>(d1[3]), sc1, acc[7]);
    }
    if ((bc_base + kMmaBcBatch) < nbc) {
      __syncthreads();
    }
  }

  const std::uint32_t c0 = (warp * 16U) + (t << 1U);
  if (g < nb) {
    sm.y[g][c0] = acc[0];
    sm.y[g][c0 + 1U] = acc[1];
    sm.y[g][c0 + 8U] = acc[4];
    sm.y[g][c0 + 9U] = acc[5];
  }
  if ((g + 8U) < nb) {
    sm.y[g + 8U][c0] = acc[2];
    sm.y[g + 8U][c0 + 1U] = acc[3];
    sm.y[g + 8U][c0 + 8U] = acc[6];
    sm.y[g + 8U][c0 + 9U] = acc[7];
  }
  __syncthreads();
  for (std::uint32_t rl = warp; rl < nb; rl += kWarps) {
    float4 vy = *reinterpret_cast<const float4*>(sm.y[rl] + (lane * 4U));
    dev::Fwht128Simd4(vy, lane);
    const std::uint32_t out_col = (br * 128U) + (lane * 4U);
    vy = dev::MulHalf4(vy, mat.sv, out_col);
    *reinterpret_cast<float4*>(sm.y[rl] + (lane * 4U)) = vy;
  }
  __syncthreads();
#else
  (void)mat;
  (void)x_base;
  (void)x_stride;
  (void)slot_rows;
  (void)row_div;
  (void)br;
  (void)nb;
  (void)warp;
  (void)lane;
  (void)sm;
#endif
}

__device__ __forceinline__ void BlockMatmulA8MmaTile(const Tfq6MatrixDesc& mat, const float* x_base,
                                                     std::uint32_t x_stride,
                                                     const std::uint32_t* slot_rows,
                                                     std::uint32_t row_div, std::uint32_t br,
                                                     std::uint32_t nb, std::uint32_t warp,
                                                     std::uint32_t lane, A8MmaSm& sm) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  if (!mat.a8_eligible) {
    float* sm_x = reinterpret_cast<float*>(sm.a8);
    float* sm_y = sm_x + 128U;
    for (std::uint32_t rl = 0U; rl < nb; ++rl) {
      const std::uint32_t src_row = slot_rows ? (slot_rows[rl] / row_div) : rl;
      BlockProjA16Compact128(mat, x_base + (static_cast<std::uint64_t>(src_row) * x_stride),
                             sm.y[rl], br, warp, lane, sm_x, sm_y);
    }
    return;
  }
  if (mat.rate_x2 == 1U) {
    BlockMatmulA8MmaTileImpl<0>(mat, x_base, x_stride, slot_rows, row_div, br, nb, warp, lane, sm);
  } else if (mat.rate_x2 <= 8U) {
    BlockMatmulA8MmaTileImpl<1>(mat, x_base, x_stride, slot_rows, row_div, br, nb, warp, lane, sm);
  } else {
    BlockMatmulA8MmaTileImpl<2>(mat, x_base, x_stride, slot_rows, row_div, br, nb, warp, lane, sm);
  }
#else
  VecDp4aSm& vsm = *reinterpret_cast<VecDp4aSm*>(sm.a8);
  for (std::uint32_t rl = 0U; rl < nb; ++rl) {
    const std::uint32_t src_row = slot_rows ? (slot_rows[rl] / row_div) : rl;
    BlockProjDp4aToLocal128(mat, x_base + (static_cast<std::uint64_t>(src_row) * x_stride),
                            sm.y[rl], br, warp, lane, vsm);
  }
#endif
}

// ---------------------------------------------------------------------------
// Global kernels: single matrix
// ---------------------------------------------------------------------------
template <bool kDp4a>
__global__ __launch_bounds__(kThreads, 4) void Tfq6MatMulVecKernel(Tfq6MatrixDesc mat,
                                                                   const float* __restrict__ x,
                                                                   float* __restrict__ y,
                                                                   std::uint32_t m) {
  __shared__ std::conditional_t<kDp4a, VecDp4aSm, VecA16Sm> sm;
  __shared__ float sm_out[128];

  const std::uint32_t row_m = blockIdx.x;
  const std::uint32_t br = blockIdx.y;
  if (row_m >= m) return;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;

  if constexpr (kDp4a) {
    BlockProjDp4aToLocal128(mat, x + (static_cast<std::uint64_t>(row_m) * mat.cols), sm_out, br,
                            warp, lane, sm);
  } else {
    BlockProjA16ToLocal128(mat, x + (static_cast<std::uint64_t>(row_m) * mat.cols), sm_out, br,
                           warp, lane, sm);
  }
  if (warp < 4U) {
    const std::uint32_t idx = (warp * 32U) + lane;
    y[(static_cast<std::uint64_t>(row_m) * mat.rows) + (br * 128U) + idx] = sm_out[idx];
  }
}

__global__ __launch_bounds__(kThreads, 3) void Tfq6MatMulA8MmaKernel(Tfq6MatrixDesc mat,
                                                                     const float* __restrict__ x,
                                                                     float* __restrict__ y,
                                                                     std::uint32_t m) {
  __shared__ A8MmaSm sm;
  const std::uint32_t m0 = blockIdx.x * 16U;
  const std::uint32_t br = blockIdx.y;
  if (m0 >= m) return;
  const std::uint32_t nb = min(16U, m - m0);
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;

  BlockMatmulA8MmaTile(mat, x + (static_cast<std::uint64_t>(m0) * mat.cols), mat.cols, nullptr, 1U,
                       br, nb, warp, lane, sm);
  for (std::uint32_t rl = warp; rl < nb; rl += kWarps) {
    *reinterpret_cast<float4*>(y + (static_cast<std::uint64_t>(m0 + rl) * mat.rows) + (br * 128U) +
                               (lane * 4U)) =
        *reinterpret_cast<const float4*>(sm.y[rl] + (lane * 4U));
  }
}

// ---------------------------------------------------------------------------
// Global kernels: grouped MoE decode (dp4a / A16 fallback)
// ---------------------------------------------------------------------------
template <bool kDp4a>
__global__ __launch_bounds__(kThreads, 4) void Tfq6MoeGateUpKernel(
    const Tfq6ExpertDesc* __restrict__ experts, std::uint32_t num_experts,
    const float* __restrict__ x, const std::int32_t* __restrict__ topk_ids,
    float* __restrict__ inter_buf, std::uint32_t num_slots, std::uint32_t top_k,
    std::uint32_t hidden_dim, std::uint32_t inter_dim, std::uint32_t act_mode, float act_p0,
    float act_p1) {
  const std::uint32_t slot = blockIdx.x;
  const std::uint32_t br = blockIdx.y;
  if (slot >= num_slots) return;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::int32_t eid = topk_ids[slot];
  if (eid < 0 || static_cast<std::uint32_t>(eid) >= num_experts ||
      !ValidMatDescShape(experts[eid].gate, inter_dim, hidden_dim) ||
      !ValidMatDescShape(experts[eid].up, inter_dim, hidden_dim)) {
    if (warp < 4U) {
      const std::uint32_t idx = (warp * 32U) + lane;
      inter_buf[(static_cast<std::uint64_t>(slot) * inter_dim) + (br * 128U) + idx] = nanf("");
    }
    return;
  }
  const Tfq6ExpertDesc& ex = experts[eid];
  const std::uint32_t tok = slot / top_k;
  const float* x_row = x + (static_cast<std::uint64_t>(tok) * hidden_dim);

  __shared__ std::conditional_t<kDp4a, VecDp4aSm, VecA16Sm> sm;
  __shared__ float sm_g[128];
  __shared__ float sm_u[128];

  if constexpr (kDp4a) {
    BlockProjDp4aToLocal128(ex.gate, x_row, sm_g, br, warp, lane, sm);
    BlockProjDp4aToLocal128(ex.up, x_row, sm_u, br, warp, lane, sm);
  } else {
    BlockProjA16ToLocal128(ex.gate, x_row, sm_g, br, warp, lane, sm);
    BlockProjA16ToLocal128(ex.up, x_row, sm_u, br, warp, lane, sm);
  }
  if (warp < 4U) {
    const std::uint32_t idx = (warp * 32U) + lane;
    inter_buf[(static_cast<std::uint64_t>(slot) * inter_dim) + (br * 128U) + idx] =
        dev::Activate(sm_g[idx], sm_u[idx], act_mode, act_p0, act_p1);
  }
}

template <bool kDp4a>
__global__ __launch_bounds__(kThreads, 4) void Tfq6MoeDownSlotsKernel(
    const Tfq6ExpertDesc* __restrict__ experts, std::uint32_t num_experts,
    const float* __restrict__ inter_buf, const std::int32_t* __restrict__ topk_ids,
    float* __restrict__ down_buf, std::uint32_t num_slots, std::uint32_t hidden_dim,
    std::uint32_t inter_dim) {
  const std::uint32_t slot = blockIdx.x;
  const std::uint32_t br = blockIdx.y;
  if (slot >= num_slots) return;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::int32_t eid = topk_ids[slot];
  if (eid < 0 || static_cast<std::uint32_t>(eid) >= num_experts ||
      !ValidMatDescShape(experts[eid].down, hidden_dim, inter_dim)) {
    if (warp < 4U) {
      const std::uint32_t idx = (warp * 32U) + lane;
      down_buf[(static_cast<std::uint64_t>(slot) * hidden_dim) + (br * 128U) + idx] = nanf("");
    }
    return;
  }
  __shared__ std::conditional_t<kDp4a, VecDp4aSm, VecA16Sm> sm;
  __shared__ float sm_d[128];
  const float* in_row = inter_buf + (static_cast<std::uint64_t>(slot) * inter_dim);
  if constexpr (kDp4a) {
    BlockProjDp4aToLocal128(experts[eid].down, in_row, sm_d, br, warp, lane, sm);
  } else {
    BlockProjA16ToLocal128(experts[eid].down, in_row, sm_d, br, warp, lane, sm);
  }
  if (warp < 4U) {
    const std::uint32_t idx = (warp * 32U) + lane;
    down_buf[(static_cast<std::uint64_t>(slot) * hidden_dim) + (br * 128U) + idx] = sm_d[idx];
  }
}

template <bool kDp4a>
__global__ __launch_bounds__(kThreads, 4) void Tfq6MoeDownReduceKernel(
    const Tfq6ExpertDesc* __restrict__ experts, std::uint32_t num_experts,
    const float* __restrict__ inter_buf, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, float* __restrict__ out, std::uint32_t num_tokens,
    std::uint32_t top_k, std::uint32_t hidden_dim, std::uint32_t inter_dim) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t br = blockIdx.y;
  if (tok >= num_tokens) return;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;

  __shared__ std::conditional_t<kDp4a, VecDp4aSm, VecA16Sm> sm;
  __shared__ float sm_d[128];
  __shared__ float sm_acc[128];

  if (warp < 4U) sm_acc[(warp * 32U) + lane] = 0.0F;
  __syncthreads();

  for (std::uint32_t k = 0U; k < top_k; ++k) {
    const std::uint32_t slot = (tok * top_k) + k;
    const std::int32_t eid = topk_ids[slot];
    if (eid < 0 || static_cast<std::uint32_t>(eid) >= num_experts ||
        !ValidMatDescShape(experts[eid].down, hidden_dim, inter_dim)) {
      if (warp < 4U) sm_acc[(warp * 32U) + lane] = nanf("");
      __syncthreads();
      continue;
    }
    const float w = topk_weights[slot];
    const float* in_row = inter_buf + (static_cast<std::uint64_t>(slot) * inter_dim);
    if constexpr (kDp4a) {
      BlockProjDp4aToLocal128(experts[eid].down, in_row, sm_d, br, warp, lane, sm);
    } else {
      BlockProjA16ToLocal128(experts[eid].down, in_row, sm_d, br, warp, lane, sm);
    }
    if (warp < 4U) {
      const std::uint32_t idx = (warp * 32U) + lane;
      sm_acc[idx] = fmaf(w, sm_d[idx], sm_acc[idx]);
    }
    __syncthreads();
  }
  if (warp < 4U) {
    const std::uint32_t idx = (warp * 32U) + lane;
    out[(static_cast<std::uint64_t>(tok) * hidden_dim) + (br * 128U) + idx] = sm_acc[idx];
  }
}

// ---------------------------------------------------------------------------
// Global kernels: grouped MoE prefill (`m16n8k32.s8`, reusing decoded weights
// across up to 16 tokens routed to the same expert, zero sort workspace)
// ---------------------------------------------------------------------------
// Multi-row-block (`kBrTile <= 2`) A8 m16n8k32.s8 tile helper: rotates and
// quantizes each `x`/`inter` tile into `sm.a8` ONCE and reuses it across
// `kBrTile` output row-blocks (`kBrTile`x fewer FWHT-128 + QuantA8 + input
// reads and `ScanExpertSlots` scans). When `kFuseAct` is true, reads `gate`
// from `out_base` (hot in L1/L2) and writes `Activate(gate, up)` in place.
template <int kRateMode, int kBrTile, bool kFuseAct = false>
__device__ __forceinline__ void BlockMatmulA8MmaTileMultiBrImpl(
    const Tfq6MatrixDesc& mat, const float* x_base, std::uint32_t x_stride,
    const std::uint32_t* slot_rows, std::uint32_t row_div, std::uint32_t br0, std::uint32_t n_br,
    std::uint32_t nb, std::uint32_t warp, std::uint32_t lane, A8MmaSm& sm, float* out_base,
    std::uint32_t out_stride, std::uint32_t out_row_div, std::uint32_t act_mode = 0U,
    float act_p0 = 0.0F, float act_p1 = 0.0F) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const std::uint32_t nbc = mat.cols / 128U;
  const dev::LaneDesc d = dev::MakeLaneDesc(mat.rate_x2, lane);
  const std::uint32_t tw_n = (kRateMode == 0) ? 4U : d.tw();
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t t = lane & 3U;
  const std::uint64_t row_w_stride = static_cast<std::uint64_t>(nbc) * (tw_n << 6U);
  const std::uint32_t* row_w0 = mat.words + (static_cast<std::uint64_t>(br0) * row_w_stride);
  const std::uint16_t* row_sc0 = mat.scales + (static_cast<std::uint64_t>(br0) * nbc);

  float acc[kBrTile][8];
#pragma unroll
  for (int b = 0; b < kBrTile; ++b) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[b][i] = 0.0F;
  }

  for (std::uint32_t bc_base = 0U; bc_base < nbc; bc_base += kMmaBcBatch) {
    const std::uint32_t nb_c = min(kMmaBcBatch, nbc - bc_base);
    const std::uint32_t total_items = nb_c * nb;
    for (std::uint32_t item = warp; item < total_items; item += kWarps) {
      const std::uint32_t bi = item / nb;
      const std::uint32_t rl = item - (bi * nb);
      const std::uint32_t bc = bc_base + bi;
      const std::uint32_t src_row = slot_rows ? (slot_rows[rl] / row_div) : rl;
      const std::uint32_t col = (bc * 128U) + (lane * 4U);
      float4 vx = *reinterpret_cast<const float4*>(
          x_base + (static_cast<std::uint64_t>(src_row) * x_stride) + col);
      vx = dev::MulHalf4(vx, mat.su, col);
      dev::Fwht128Simd4(vx, lane);
      std::uint32_t pk = 0U;
      float sc = 0.0F;
      dev::QuantA8Warp(vx, pk, sc);
      *reinterpret_cast<std::uint32_t*>(sm.a8[bi] + (rl * 144U) + (lane * 4U)) = pk;
      if (lane == 0U) sm.xsc[bi][rl] = sc;
    }
    __syncthreads();

    for (std::uint32_t bi = 0U; bi < nb_c; ++bi) {
      const std::uint32_t bc = bc_base + bi;
      const float xsc0 = sm.xsc[bi][g];
      const float xsc1 = (g + 8U < nb) ? sm.xsc[bi][g + 8U] : 0.0F;
#pragma unroll
      for (int b = 0; b < kBrTile; ++b) {
        if (b >= static_cast<int>(n_br)) break;
        const std::uint32_t* blk_w = row_w0 + (static_cast<std::uint64_t>(b) * row_w_stride) +
                                     (static_cast<std::uint64_t>(bc) * (tw_n << 6U));
        const float fsc =
            __half2float(*reinterpret_cast<const __half*>(&row_sc0[(b * nbc) + bc])) * d.unit;
        std::int32_t d0[4] = {0, 0, 0, 0};
        std::int32_t d1[4] = {0, 0, 0, 0};
#pragma unroll
        for (std::uint32_t tk = 0U; tk < 4U; ++tk) {
          std::uint32_t b_lo[2];
          std::uint32_t b_hi[2];
          DecodeDispatchMode<kRateMode>(blk_w + (((8U * (2U * tk)) + warp) * tw_n), d, lane,
                                        b_lo[0], b_hi[0]);
          DecodeDispatchMode<kRateMode>(blk_w + (((8U * ((2U * tk) + 1U)) + warp) * tw_n), d, lane,
                                        b_lo[1], b_hi[1]);
          const std::uint8_t* a0p = sm.a8[bi] + (g * 144U) + (tk * 32U) + (t * 4U);
          const std::uint8_t* a1p = a0p + (8U * 144U);
          const std::uint32_t a[4] = {
              *reinterpret_cast<const std::uint32_t*>(a0p),
              (g + 8U < nb) ? *reinterpret_cast<const std::uint32_t*>(a1p) : 0U,
              *reinterpret_cast<const std::uint32_t*>(a0p + 16U),
              (g + 8U < nb) ? *reinterpret_cast<const std::uint32_t*>(a1p + 16U) : 0U,
          };
          dev::MmaS8M16N8K32(d0, a, b_lo);
          dev::MmaS8M16N8K32(d1, a, b_hi);
        }
        const float sc0 = fsc * xsc0;
        const float sc1 = fsc * xsc1;
        acc[b][0] = fmaf(static_cast<float>(d0[0]), sc0, acc[b][0]);
        acc[b][1] = fmaf(static_cast<float>(d0[1]), sc0, acc[b][1]);
        acc[b][2] = fmaf(static_cast<float>(d0[2]), sc1, acc[b][2]);
        acc[b][3] = fmaf(static_cast<float>(d0[3]), sc1, acc[b][3]);
        acc[b][4] = fmaf(static_cast<float>(d1[0]), sc0, acc[b][4]);
        acc[b][5] = fmaf(static_cast<float>(d1[1]), sc0, acc[b][5]);
        acc[b][6] = fmaf(static_cast<float>(d1[2]), sc1, acc[b][6]);
        acc[b][7] = fmaf(static_cast<float>(d1[3]), sc1, acc[b][7]);
      }
    }
    if ((bc_base + kMmaBcBatch) < nbc) {
      __syncthreads();
    }
  }

  const std::uint32_t c0 = (warp * 16U) + (t << 1U);
#pragma unroll
  for (int b = 0; b < kBrTile; ++b) {
    if (b >= static_cast<int>(n_br)) break;
    if (g < nb) {
      sm.y[g][c0] = acc[b][0];
      sm.y[g][c0 + 1U] = acc[b][1];
      sm.y[g][c0 + 8U] = acc[b][4];
      sm.y[g][c0 + 9U] = acc[b][5];
    }
    if ((g + 8U) < nb) {
      sm.y[g + 8U][c0] = acc[b][2];
      sm.y[g + 8U][c0 + 1U] = acc[b][3];
      sm.y[g + 8U][c0 + 8U] = acc[b][6];
      sm.y[g + 8U][c0 + 9U] = acc[b][7];
    }
    __syncthreads();
    const std::uint32_t br = br0 + static_cast<std::uint32_t>(b);
    for (std::uint32_t rl = warp; rl < nb; rl += kWarps) {
      float4 vy = *reinterpret_cast<const float4*>(sm.y[rl] + (lane * 4U));
      dev::Fwht128Simd4(vy, lane);
      const std::uint32_t out_col = (br * 128U) + (lane * 4U);
      vy = dev::MulHalf4(vy, mat.sv, out_col);
      const std::uint32_t dst_row = slot_rows ? (slot_rows[rl] / out_row_div) : rl;
      float* dst = out_base + (static_cast<std::uint64_t>(dst_row) * out_stride) + out_col;
      if constexpr (kFuseAct) {
        const float4 gv = *reinterpret_cast<const float4*>(dst);
        float4 ov;
        ov.x = dev::Activate(gv.x, vy.x, act_mode, act_p0, act_p1);
        ov.y = dev::Activate(gv.y, vy.y, act_mode, act_p0, act_p1);
        ov.z = dev::Activate(gv.z, vy.z, act_mode, act_p0, act_p1);
        ov.w = dev::Activate(gv.w, vy.w, act_mode, act_p0, act_p1);
        *reinterpret_cast<float4*>(dst) = ov;
      } else {
        *reinterpret_cast<float4*>(dst) = vy;
      }
    }
    if ((b + 1) < static_cast<int>(n_br)) {
      __syncthreads();
    }
  }
  __syncthreads();
#else
  (void)mat;
  (void)x_base;
  (void)x_stride;
  (void)slot_rows;
  (void)row_div;
  (void)br0;
  (void)n_br;
  (void)nb;
  (void)warp;
  (void)lane;
  (void)sm;
  (void)out_base;
  (void)out_stride;
  (void)out_row_div;
  (void)act_mode;
  (void)act_p0;
  (void)act_p1;
#endif
}

__global__ __launch_bounds__(kThreads, 3) void Tfq6MoePrefillMmaGateUpKernel(
    const Tfq6ExpertDesc* __restrict__ experts, std::uint32_t num_experts,
    const float* __restrict__ x, const std::int32_t* __restrict__ topk_ids,
    float* __restrict__ inter_buf, std::uint32_t num_slots, std::uint32_t top_k,
    std::uint32_t hidden_dim, std::uint32_t inter_dim, std::uint32_t act_mode, float act_p0,
    float act_p1) {
  const std::uint32_t eid = blockIdx.x;
  const std::uint32_t br0 = blockIdx.y * 2U;
  const std::uint32_t gu_nbr = inter_dim / 128U;
  if (eid >= num_experts || br0 >= gu_nbr) return;
  const std::uint32_t n_br = min(2U, gu_nbr - br0);
  const Tfq6ExpertDesc& ex = experts[eid];
  const bool valid_expert = ValidMatDescShape(ex.gate, inter_dim, hidden_dim) &&
                            ValidMatDescShape(ex.up, inter_dim, hidden_dim);
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;

  __shared__ A8MmaSm sm;
  __shared__ std::uint32_t s_slots[16U];
  __shared__ std::uint32_t s_nb;
  __shared__ std::uint32_t s_cursor;

  std::uint32_t cursor = 0U;
  while (cursor < num_slots) {
    ScanExpertSlots(topk_ids, num_slots, eid, cursor, s_slots, s_nb, s_cursor);
    const std::uint32_t nb = s_nb;
    cursor = s_cursor;
    if (nb == 0U) break;
    if (!valid_expert) {
      const float qnan = nanf("");
      const float4 nan4 = make_float4(qnan, qnan, qnan, qnan);
      for (std::uint32_t b = 0U; b < n_br; ++b) {
        const std::uint32_t br = br0 + b;
        for (std::uint32_t rl = warp; rl < nb; rl += kWarps) {
          const std::uint32_t slot = s_slots[rl];
          *reinterpret_cast<float4*>(inter_buf + (static_cast<std::uint64_t>(slot) * inter_dim) +
                                     (br * 128U) + (lane * 4U)) = nan4;
        }
      }
      __syncthreads();
      continue;
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (ex.gate.a8_eligible) {
      if (ex.gate.rate_x2 == 1U) {
        BlockMatmulA8MmaTileMultiBrImpl<0, 2, false>(ex.gate, x, hidden_dim, s_slots, top_k, br0,
                                                     n_br, nb, warp, lane, sm, inter_buf, inter_dim,
                                                     1U);
      } else if (ex.gate.rate_x2 <= 8U) {
        BlockMatmulA8MmaTileMultiBrImpl<1, 2, false>(ex.gate, x, hidden_dim, s_slots, top_k, br0,
                                                     n_br, nb, warp, lane, sm, inter_buf, inter_dim,
                                                     1U);
      } else {
        BlockMatmulA8MmaTileMultiBrImpl<2, 2, false>(ex.gate, x, hidden_dim, s_slots, top_k, br0,
                                                     n_br, nb, warp, lane, sm, inter_buf, inter_dim,
                                                     1U);
      }
    } else {
      float* sm_x = reinterpret_cast<float*>(sm.a8);
      float* sm_y = sm_x + 128U;
      for (std::uint32_t b = 0U; b < n_br; ++b) {
        const std::uint32_t br = br0 + b;
        for (std::uint32_t rl = 0U; rl < nb; ++rl) {
          const std::uint32_t src_row = s_slots[rl] / top_k;
          BlockProjA16Compact128(ex.gate, x + (static_cast<std::uint64_t>(src_row) * hidden_dim),
                                 sm.y[rl], br, warp, lane, sm_x, sm_y);
        }
        for (std::uint32_t rl = warp; rl < nb; rl += kWarps) {
          const std::uint32_t slot = s_slots[rl];
          const std::uint32_t c = lane * 4U;
          *reinterpret_cast<float4*>(inter_buf + (static_cast<std::uint64_t>(slot) * inter_dim) +
                                     (br * 128U) + c) =
              *reinterpret_cast<const float4*>(sm.y[rl] + c);
        }
        __syncthreads();
      }
    }
    if (ex.up.a8_eligible) {
      if (ex.up.rate_x2 == 1U) {
        BlockMatmulA8MmaTileMultiBrImpl<0, 2, true>(ex.up, x, hidden_dim, s_slots, top_k, br0, n_br,
                                                    nb, warp, lane, sm, inter_buf, inter_dim, 1U,
                                                    act_mode, act_p0, act_p1);
      } else if (ex.up.rate_x2 <= 8U) {
        BlockMatmulA8MmaTileMultiBrImpl<1, 2, true>(ex.up, x, hidden_dim, s_slots, top_k, br0, n_br,
                                                    nb, warp, lane, sm, inter_buf, inter_dim, 1U,
                                                    act_mode, act_p0, act_p1);
      } else {
        BlockMatmulA8MmaTileMultiBrImpl<2, 2, true>(ex.up, x, hidden_dim, s_slots, top_k, br0, n_br,
                                                    nb, warp, lane, sm, inter_buf, inter_dim, 1U,
                                                    act_mode, act_p0, act_p1);
      }
    } else {
      float* sm_x = reinterpret_cast<float*>(sm.a8);
      float* sm_y = sm_x + 128U;
      for (std::uint32_t b = 0U; b < n_br; ++b) {
        const std::uint32_t br = br0 + b;
        for (std::uint32_t rl = 0U; rl < nb; ++rl) {
          const std::uint32_t src_row = s_slots[rl] / top_k;
          BlockProjA16Compact128(ex.up, x + (static_cast<std::uint64_t>(src_row) * hidden_dim),
                                 sm.y[rl], br, warp, lane, sm_x, sm_y);
        }
        for (std::uint32_t rl = warp; rl < nb; rl += kWarps) {
          const std::uint32_t slot = s_slots[rl];
          const std::uint32_t c = lane * 4U;
          float* dst = inter_buf + (static_cast<std::uint64_t>(slot) * inter_dim) + (br * 128U) + c;
          const float4 gv = *reinterpret_cast<const float4*>(dst);
          const float4 uv = *reinterpret_cast<const float4*>(sm.y[rl] + c);
          float4 ov;
          ov.x = dev::Activate(gv.x, uv.x, act_mode, act_p0, act_p1);
          ov.y = dev::Activate(gv.y, uv.y, act_mode, act_p0, act_p1);
          ov.z = dev::Activate(gv.z, uv.z, act_mode, act_p0, act_p1);
          ov.w = dev::Activate(gv.w, uv.w, act_mode, act_p0, act_p1);
          *reinterpret_cast<float4*>(dst) = ov;
        }
        __syncthreads();
      }
    }
#else
    for (std::uint32_t b = 0U; b < n_br; ++b) {
      const std::uint32_t br = br0 + b;
      BlockMatmulA8MmaTile(ex.gate, x, hidden_dim, s_slots, top_k, br, nb, warp, lane, sm);
      for (std::uint32_t rl = warp; rl < nb; rl += kWarps) {
        const std::uint32_t slot = s_slots[rl];
        const std::uint32_t c = lane * 4U;
        *reinterpret_cast<float4*>(inter_buf + (static_cast<std::uint64_t>(slot) * inter_dim) +
                                   (br * 128U) + c) =
            *reinterpret_cast<const float4*>(sm.y[rl] + c);
      }
      __syncthreads();
      BlockMatmulA8MmaTile(ex.up, x, hidden_dim, s_slots, top_k, br, nb, warp, lane, sm);
      for (std::uint32_t rl = warp; rl < nb; rl += kWarps) {
        const std::uint32_t slot = s_slots[rl];
        const std::uint32_t c = lane * 4U;
        float* dst = inter_buf + (static_cast<std::uint64_t>(slot) * inter_dim) + (br * 128U) + c;
        const float4 gv = *reinterpret_cast<const float4*>(dst);
        const float4 uv = *reinterpret_cast<const float4*>(sm.y[rl] + c);
        float4 ov;
        ov.x = dev::Activate(gv.x, uv.x, act_mode, act_p0, act_p1);
        ov.y = dev::Activate(gv.y, uv.y, act_mode, act_p0, act_p1);
        ov.z = dev::Activate(gv.z, uv.z, act_mode, act_p0, act_p1);
        ov.w = dev::Activate(gv.w, uv.w, act_mode, act_p0, act_p1);
        *reinterpret_cast<float4*>(dst) = ov;
      }
      __syncthreads();
    }
#endif
  }
}

__global__ __launch_bounds__(kThreads, 3) void Tfq6MoePrefillMmaDownKernel(
    const Tfq6ExpertDesc* __restrict__ experts, std::uint32_t num_experts,
    const float* __restrict__ inter_buf, const std::int32_t* __restrict__ topk_ids,
    float* __restrict__ down_buf, std::uint32_t num_slots, std::uint32_t hidden_dim,
    std::uint32_t inter_dim) {
  const std::uint32_t eid = blockIdx.x;
  const std::uint32_t br0 = blockIdx.y * 2U;
  const std::uint32_t d_nbr = hidden_dim / 128U;
  if (eid >= num_experts || br0 >= d_nbr) return;
  const std::uint32_t n_br = min(2U, d_nbr - br0);
  const Tfq6ExpertDesc& ex = experts[eid];
  const bool valid_expert = ValidMatDescShape(ex.down, hidden_dim, inter_dim);
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;

  __shared__ A8MmaSm sm;
  __shared__ std::uint32_t s_slots[16U];
  __shared__ std::uint32_t s_nb;
  __shared__ std::uint32_t s_cursor;

  std::uint32_t cursor = 0U;
  while (cursor < num_slots) {
    ScanExpertSlots(topk_ids, num_slots, eid, cursor, s_slots, s_nb, s_cursor);
    const std::uint32_t nb = s_nb;
    cursor = s_cursor;
    if (nb == 0U) break;
    if (!valid_expert) {
      const float qnan = nanf("");
      const float4 nan4 = make_float4(qnan, qnan, qnan, qnan);
      for (std::uint32_t b = 0U; b < n_br; ++b) {
        const std::uint32_t br = br0 + b;
        for (std::uint32_t rl = warp; rl < nb; rl += kWarps) {
          const std::uint32_t slot = s_slots[rl];
          *reinterpret_cast<float4*>(down_buf + (static_cast<std::uint64_t>(slot) * hidden_dim) +
                                     (br * 128U) + (lane * 4U)) = nan4;
        }
      }
      __syncthreads();
      continue;
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (!ex.down.a8_eligible) {
      float* sm_x = reinterpret_cast<float*>(sm.a8);
      float* sm_y = sm_x + 128U;
      for (std::uint32_t b = 0U; b < n_br; ++b) {
        const std::uint32_t br = br0 + b;
        for (std::uint32_t rl = 0U; rl < nb; ++rl) {
          const std::uint32_t slot = s_slots[rl];
          BlockProjA16Compact128(ex.down,
                                 inter_buf + (static_cast<std::uint64_t>(slot) * inter_dim),
                                 sm.y[rl], br, warp, lane, sm_x, sm_y);
        }
        for (std::uint32_t rl = warp; rl < nb; rl += kWarps) {
          const std::uint32_t slot = s_slots[rl];
          const std::uint32_t c = lane * 4U;
          *reinterpret_cast<float4*>(down_buf + (static_cast<std::uint64_t>(slot) * hidden_dim) +
                                     (br * 128U) + c) =
              *reinterpret_cast<const float4*>(sm.y[rl] + c);
        }
        __syncthreads();
      }
      continue;
    }
    if (ex.down.rate_x2 == 1U) {
      BlockMatmulA8MmaTileMultiBrImpl<0, 2>(ex.down, inter_buf, inter_dim, s_slots, 1U, br0, n_br,
                                            nb, warp, lane, sm, down_buf, hidden_dim, 1U);
    } else if (ex.down.rate_x2 <= 8U) {
      BlockMatmulA8MmaTileMultiBrImpl<1, 2>(ex.down, inter_buf, inter_dim, s_slots, 1U, br0, n_br,
                                            nb, warp, lane, sm, down_buf, hidden_dim, 1U);
    } else {
      BlockMatmulA8MmaTileMultiBrImpl<2, 2>(ex.down, inter_buf, inter_dim, s_slots, 1U, br0, n_br,
                                            nb, warp, lane, sm, down_buf, hidden_dim, 1U);
    }
#else
    for (std::uint32_t b = 0U; b < n_br; ++b) {
      const std::uint32_t br = br0 + b;
      BlockMatmulA8MmaTile(ex.down, inter_buf, inter_dim, s_slots, 1U, br, nb, warp, lane, sm);
      for (std::uint32_t rl = warp; rl < nb; rl += kWarps) {
        const std::uint32_t slot = s_slots[rl];
        const std::uint32_t c = lane * 4U;
        *reinterpret_cast<float4*>(down_buf + (static_cast<std::uint64_t>(slot) * hidden_dim) +
                                   (br * 128U) + c) =
            *reinterpret_cast<const float4*>(sm.y[rl] + c);
      }
      __syncthreads();
    }
#endif
  }
}

// Deterministic fixed-slot-order reduction (`k = 0..top_k-1`) over per-slot
// down outputs, eliminating float atomicAdd nondeterminism and memset.
__global__ void Tfq6MoeWeightedReduceKernel(const float* __restrict__ down_buf,
                                            const std::int32_t* __restrict__ topk_ids,
                                            const float* __restrict__ topk_weights,
                                            float* __restrict__ out, std::uint32_t num_experts,
                                            std::uint32_t num_tokens, std::uint32_t top_k,
                                            std::uint32_t hidden_dim) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t br = blockIdx.y;
  if (tok >= num_tokens) return;
  const std::uint32_t tid = threadIdx.x;
  if (tid >= 128U) return;
  const std::uint32_t col = (br * 128U) + tid;
  float acc = 0.0F;
  for (std::uint32_t k = 0U; k < top_k; ++k) {
    const std::uint32_t slot = (tok * top_k) + k;
    const std::int32_t eid = topk_ids[slot];
    if (eid < 0 || static_cast<std::uint32_t>(eid) >= num_experts) {
      acc = nanf("");
      continue;
    }
    acc = fmaf(topk_weights[slot], down_buf[(static_cast<std::uint64_t>(slot) * hidden_dim) + col],
               acc);
  }
  out[(static_cast<std::uint64_t>(tok) * hidden_dim) + col] = acc;
}

// Four consecutive output rows per lane. At rates 1..4 each lane's
// sixteen coarse steps occupy exactly R words. Only the preceding word
// crosses a lane boundary, and each 16-row record resets to kSeed.
struct alignas(16) QBlock {
  unsigned q[32];
  float scale;
  int bias[2];
};
static_assert(sizeof(QBlock) == 144);
struct DecodeArgs {
  const Tfq6ExpertDesc* experts;
  const int* ids;
  const float* x;
  const float* weights;
  float* gate;
  float* up;
  float* down;
  float* out;
  QBlock* input;
  QBlock* inter;
  unsigned* gu_ctr;
  unsigned* d_ctr;
  unsigned count, k, h, f, act;
  float p0, p1;
  __device__ const Tfq6ExpertDesc* expert(unsigned slot) const {
    int id = ids[slot];
    if (id < 0 || static_cast<unsigned>(id) >= count) return nullptr;
    const auto& e = experts[id];
    return ValidMatDescShape(e.gate, f, h) && ValidMatDescShape(e.up, f, h) &&
                   ValidMatDescShape(e.down, h, f)
               ? &e
               : nullptr;
  }
};

__device__ void QuantBlock(float4 v, const unsigned short* su, unsigned col, QBlock& block) {
  unsigned lane = threadIdx.x % 32;
  v = dev::MulHalf4(v, su, col);
  dev::Fwht128Simd4(v, lane);
  unsigned q;
  float scale;
  dev::QuantA8Warp(v, q, scale);
  block.q[lane] = q;
  int sum = dev::Dp4aS8(q, dev::kPackedOnes, 0);
  // Four lanes per column tile. Keep lane bit 2 (tile parity) separate.
#pragma unroll
  for (int d = 16; d; d /= 2)
    if (d != 4) sum += __shfl_down_sync(0xffffffffU, sum, d);
  if (!lane) block.scale = scale;
  if (lane == 0 || lane == 4) block.bias[lane / 4] = -30 * sum;
}

__device__ void WaitDecode() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
  asm volatile("" ::: "memory");
#endif
}

__global__ void Tfq6MoePrepInputKernel(DecodeArgs a) {
  WaitDecode();
  unsigned s = blockIdx.x, bc = blockIdx.y * 4 + threadIdx.x / 32;
  if (!blockIdx.z) {
    for (unsigned i = blockIdx.y * 128 + threadIdx.x; i < a.f / 128; i += gridDim.y * 128)
      a.gu_ctr[size_t(s) * (a.f / 128) + i] = 0;
    if (s % a.k == 0)
      for (unsigned i = blockIdx.y * 128 + threadIdx.x; i < a.h / 128; i += gridDim.y * 128)
        a.d_ctr[size_t(s / a.k) * (a.h / 128) + i] = 0;
  }
  if (bc >= a.h / 128) return;
  auto e = a.expert(s);
  if (!e) return;
  unsigned col = bc * 128 + threadIdx.x % 32 * 4;
  auto v = *reinterpret_cast<const float4*>(a.x + size_t(s / a.k) * a.h + col);
  QuantBlock(v, blockIdx.z ? e->up.su : e->gate.su, col,
             a.input[(size_t(s) * 2 + blockIdx.z) * (a.h / 128) + bc]);
}

// Warp pairs split the eight column tiles by parity. Each warp applies
// its own integer correction before scaling. Fine-bit rates carry their own offset.
template <int Rate>
__device__ __forceinline__ void ProjectRate(const Tfq6MatrixDesc& m, const QBlock* x,
                                            float* partial) {
  using T = dev::RateTraits<Rate>;
  constexpr int R = T::kS_c / 2;
  unsigned lane = threadIdx.x % 32;
  unsigned n = m.cols / 128;
  float acc[4] = {};
  for (unsigned bc = threadIdx.x / 64; bc < n; bc += 2) {
    size_t index = size_t(blockIdx.x) * n + bc;
    const unsigned* p = m.words + index * 256 * Rate + (threadIdx.x / 32 % 2) * 32 * Rate;
    int dot[4] = {};
    auto get = [&](const unsigned* ptr, unsigned* v) {
      if constexpr (Rate == 1)
        v[0] = __ldcs(ptr + lane);
      else if constexpr (Rate == 2) {
        auto u = __ldcs(reinterpret_cast<const uint2*>(ptr) + lane);
        v[0] = u.x;
        v[1] = u.y;
      } else if constexpr (Rate == 4) {
        auto u = __ldcs(reinterpret_cast<const uint4*>(ptr) + lane);
        v[0] = u.x;
        v[1] = u.y;
        v[2] = u.z;
        v[3] = u.w;
      } else {
#pragma unroll
        for (int j = 0; j < R; ++j) v[j] = __ldcs(ptr + lane / 4 * 4 * Rate + (lane % 4) * R + j);
      }
    };
    unsigned next[R];
    get(p, next);
#pragma unroll 2
    for (int tc = 0; tc < 4; ++tc, p += 64 * Rate) {
      [[maybe_unused]] const unsigned* tile = p + (lane / 4) * 4 * Rate;
      // Three-bit refinement uses three separate bit planes. At lower
      // rates each lane owns contiguous words in the refinement stream.
      unsigned fs[6];
      if constexpr (T::kFBits == 3) {
        for (int j = 0; j < 6; j++)
          fs[j] = __ldcs(tile + 4 * R + (lane % 4) * 2 + (j / 2) * 8 + j % 2);
      } else if constexpr (Rate > 4) {
        for (int j = 0; j < 2 * T::kFBits; j++)
          fs[j] = __ldcs(tile + 4 * R + (lane % 4) * 2 * T::kFBits + j);
      }
      unsigned w[R + 2];
#pragma unroll
      for (int j = 0; j < R; ++j) w[j + 1] = next[j];
      if (tc < 3) get(p + 64 * Rate, next);
      w[0] = __shfl_up_sync(0xffffffffU, w[R], 1);
      if (lane % 4 == 0) w[0] = dev::kSeed;
      w[R + 1] = 0;
      auto q = *reinterpret_cast<const uint4*>(x[bc].q + (2 * tc + threadIdx.x / 32 % 2) * 4);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        constexpr unsigned mask = dev::kNibbleMask;
        unsigned b = 14 + (i + 1) * 2 * R;
        unsigned z = __funnelshift_l(w[b / 32 + 1], w[b / 32], b % 32) >> 14;
        unsigned u = z * dev::M0Ph(i % 4), v = dev::Ror18_7(z) * dev::M1Ph(i % 4);
        unsigned packed = (u & mask) + ((u >> 4) & mask) + (v & mask) + ((v >> 4) & mask);
        if constexpr (Rate > 4) {
          constexpr int bits = T::kFBits;

          unsigned fine;
          if constexpr (T::kFBits == 3) {
            fine = 0;
            for (int j = 0; j < 3; j++)
              fine |= ((fs[2 * j + i / 8] >> (i % 8)) & dev::kPackedOnes) << j;
          } else
            fine = (fs[i / (8 / bits)] >> ((i % (8 / bits)) * bits)) &
                   (((1U << bits) - 1) * dev::kPackedOnes);
          packed = (packed * T::kAMul + fine * 2 * T::kBMul + T::kBiasByte * dev::kPackedOnes) ^
                   dev::kSignBits;
        }
        dot[i / 4] = dev::Dp4aS8(packed,
                                 i % 4 == 0   ? q.x
                                 : i % 4 == 1 ? q.y
                                 : i % 4 == 2 ? q.z
                                              : q.w,
                                 dot[i / 4]);
      }
    }
    float sc = __half2float(reinterpret_cast<const half*>(m.scales)[index]) *
               __uint_as_float(T::kUnitU32) * x[bc].scale;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      acc[i] = fmaf(float(dot[i] + (Rate <= 4 ? x[bc].bias[threadIdx.x / 32 % 2] : 0)), sc, acc[i]);
  }
  *reinterpret_cast<float4*>(partial + 4 * threadIdx.x) =
      make_float4(acc[0], acc[1], acc[2], acc[3]);
}

// High rates and unaligned inputs keep the general decoder and process two groups per warp.
__device__ __forceinline__ void Fine(const Tfq6MatrixDesc& m, const QBlock* x, float* partial) {
  unsigned lane = threadIdx.x % 32;
  auto d = dev::MakeLaneDesc(m.rate_x2, lane);
  unsigned n = m.cols / 128;
  for (unsigned g = threadIdx.x / 32; g < 8; g += 4) {
    float l = 0, h = 0;
    for (unsigned bc = 0; bc < n; ++bc) {
      size_t idx = size_t(blockIdx.x) * n + bc;
      int lo = 0, hi = 0;
#pragma unroll 1
      for (unsigned tc = 0; tc < 8; ++tc) {
        unsigned a, b;
        auto p = m.words + (idx * 64 + tc * 8 + g) * d.tw();
        if (m.rate_x2 > 8)
          dev::DecodeStepsI8Dyn<true>(p, d, lane, a, b);
        else
          dev::DecodeStepsI8Dyn<false>(p, d, lane, a, b);
        unsigned q = x[bc].q[tc * 4 + lane % 4];
        lo = dev::Dp4aS8(a, q, lo);
        hi = dev::Dp4aS8(b, q, hi);
      }
      for (int i = 1; i <= 2; i *= 2) {
        lo += __shfl_xor_sync(0xffffffffU, lo, i);
        hi += __shfl_xor_sync(0xffffffffU, hi, i);
      }
      float sc = __half2float(reinterpret_cast<const half*>(m.scales)[idx]) * d.unit * x[bc].scale;
      l = fmaf(float(lo), sc, l);
      h = fmaf(float(hi), sc, h);
    }
    if (lane % 4 == 0) {
      partial[g * 16 + lane / 4] = l;
      partial[g * 16 + lane / 4 + 8] = h;
    }
  }
}

__device__ __forceinline__ float4 Project(const Tfq6MatrixDesc& m, const QBlock* x) {
  __shared__ float4 part[128];
  auto p = reinterpret_cast<float*>(part);
  // Imported tiles are aligned. Direct callers may supply word-aligned views.
  const auto alignment = m.rate_x2 == 4 ? 16U : m.rate_x2 == 2 ? 8U : 4U;
  const auto rate = reinterpret_cast<std::uintptr_t>(m.words) % alignment == 0 ? m.rate_x2 : 0U;
  switch (rate) {
    case 1:
      ProjectRate<1>(m, x, p);
      break;
    case 2:
      ProjectRate<2>(m, x, p);
      break;
    case 3:
      ProjectRate<3>(m, x, p);
      break;
    case 4:
      ProjectRate<4>(m, x, p);
      break;
    case 5:
      ProjectRate<5>(m, x, p);
      break;
    case 6:
      ProjectRate<6>(m, x, p);
      break;
    case 7:
      ProjectRate<7>(m, x, p);
      break;
    case 8:
      ProjectRate<8>(m, x, p);
      break;
    case 9:
      ProjectRate<9>(m, x, p);
      break;
    case 10:
      ProjectRate<10>(m, x, p);
      break;
    default:
      Fine(m, x, p);
      break;
  }
  __syncthreads();
  unsigned lane = threadIdx.x;
  if (lane >= 32) return {};
  float4 v = part[lane];
  if (rate != 0 && rate <= 10) {
#pragma unroll
    for (int i = 1; i < 4; ++i) {
      auto t = part[lane + 32 * i];
      v.x += t.x;
      v.y += t.y;
      v.z += t.z;
      v.w += t.w;
    }
  }
  dev::Fwht128Simd4(v, lane);
  return dev::MulHalf4(v, m.sv, blockIdx.x * 128 + lane * 4);
}

// Only warp zero publishes data. All its lanes release their stores
// before lane zero increments the completion count.
__device__ bool Last(unsigned* ctr, unsigned count) {
  __threadfence();
  __syncwarp();
  unsigned done = threadIdx.x == 0 ? atomicAdd(ctr, 1U) : 0;
  const bool is_last = __shfl_sync(0xffffffffU, done, 0) == count - 1;
  if (is_last) __threadfence();
  return is_last;
}

__global__ __launch_bounds__(128, 6) void Tfq6MoeGateUpSplit(DecodeArgs a) {
  WaitDecode();
  unsigned s = blockIdx.y, br = blockIdx.x;
  auto e = a.expert(s);
  if (!e) return;
  auto v =
      Project(blockIdx.z ? e->up : e->gate, a.input + (size_t(s) * 2 + blockIdx.z) * (a.h / 128));
  if (threadIdx.x >= 32) return;
  unsigned col = br * 128 + threadIdx.x * 4;
  size_t off = size_t(s) * a.f + col;
  *reinterpret_cast<float4*>((blockIdx.z ? a.up : a.gate) + off) = v;
  size_t idx = size_t(s) * (a.f / 128) + br;
  if (!Last(a.gu_ctr + idx, 2)) return;

  float4 act;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float val = dev::Activate(reinterpret_cast<volatile float*>(a.gate)[off + j],
                              reinterpret_cast<volatile float*>(a.up)[off + j], a.act, a.p0, a.p1);
    if (j == 0)
      act.x = val;
    else if (j == 1)
      act.y = val;
    else if (j == 2)
      act.z = val;
    else
      act.w = val;
  }
  QuantBlock(act, e->down.su, col, a.inter[idx]);
}

__global__ __launch_bounds__(128, 6) void Tfq6MoeDownFinish(DecodeArgs a) {
  WaitDecode();
  unsigned s = blockIdx.y, br = blockIdx.x, tok = s / a.k;
  auto e = a.expert(s);
  float nan = nanf("");
  float4 v =
      e ? Project(e->down, a.inter + size_t(s) * (a.f / 128)) : make_float4(nan, nan, nan, nan);
  if (threadIdx.x >= 32) return;
  unsigned col = br * 128 + threadIdx.x * 4;
  *reinterpret_cast<float4*>(a.down + size_t(s) * a.h + col) = v;
  if (!Last(a.d_ctr + size_t(tok) * (a.h / 128) + br, a.k)) return;
  float4 out = {};
  for (unsigned k = 0; k < a.k; ++k) {
    unsigned slot = tok * a.k + k;
    const volatile float* p = a.down + size_t(slot) * a.h + col;
    float w = a.weights[slot];
    out.x = fmaf(w, p[0], out.x);
    out.y = fmaf(w, p[1], out.y);
    out.z = fmaf(w, p[2], out.z);
    out.w = fmaf(w, p[3], out.w);
  }
  *reinterpret_cast<float4*>(a.out + size_t(tok) * a.h + col) = out;
}

template <auto Kernel>
cudaError_t LaunchDecode(int device_id, dim3 grid, cudaStream_t stream, DecodeArgs a) {
  struct Eligibility {
    std::once_flag once;
    bool enabled = false;
  };
  static std::array<Eligibility, 64> cache{};
  auto probe = [device_id] {
    cudaFuncAttributes attr{};
    return device::SupportsPdl(device_id) && cudaFuncGetAttributes(&attr, Kernel) == cudaSuccess &&
           attr.binaryVersion >= 90 && attr.ptxVersion >= 90;
  };
  bool pdl;
  if (static_cast<unsigned>(device_id) < cache.size()) {
    auto& entry = cache[static_cast<unsigned>(device_id)];
    std::call_once(entry.once, [&] { entry.enabled = probe(); });
    pdl = entry.enabled;
  } else {
    pdl = probe();
  }
  if (pdl) {
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = dim3(128);
    config.stream = stream;
    config.attrs = &attribute;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, Kernel, a);
  }
  Kernel<<<grid, 128, 0, stream>>>(a);
  return cudaGetLastError();
}

// Packs strided routing tensors `[num_tokens, top_k]` into contiguous
// `[num_tokens * top_k]` buffers so the hot MoE kernels keep dense indexing.
__global__ void Tfq6PackRoutingKernel(const std::int32_t* __restrict__ src_ids,
                                      std::uint32_t ids_stride_elems,
                                      const float* __restrict__ src_weights,
                                      std::uint32_t weights_stride_elems,
                                      std::int32_t* __restrict__ dst_ids,
                                      float* __restrict__ dst_weights, std::uint32_t num_slots,
                                      std::uint32_t top_k) {
  const std::uint32_t slot = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (slot >= num_slots) return;
  const std::uint32_t tok = slot / top_k;
  const std::uint32_t k = slot - (tok * top_k);
  if (dst_ids != nullptr) {
    dst_ids[slot] = src_ids[(static_cast<std::uint64_t>(tok) * ids_stride_elems) + k];
  }
  if (dst_weights != nullptr) {
    dst_weights[slot] = src_weights[(static_cast<std::uint64_t>(tok) * weights_stride_elems) + k];
  }
}

}  // namespace

int LaunchTfq6PackRouting(const std::int32_t* src_ids, std::uint32_t ids_stride_elems,
                          const float* src_weights, std::uint32_t weights_stride_elems,
                          std::int32_t* dst_ids, float* dst_weights, std::uint32_t num_tokens,
                          std::uint32_t top_k, void* stream) {
  if (num_tokens == 0U || top_k == 0U) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (dst_ids == nullptr && dst_weights == nullptr) {
    return static_cast<int>(cudaSuccess);
  }
  if ((dst_ids != nullptr && (src_ids == nullptr || ids_stride_elems < top_k)) ||
      (dst_weights != nullptr && (src_weights == nullptr || weights_stride_elems < top_k))) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const std::uint64_t num_slots64 = static_cast<std::uint64_t>(num_tokens) * top_k;
  if (num_slots64 > 0xFFFFFFFFULL) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const auto num_slots = static_cast<std::uint32_t>(num_slots64);
  constexpr std::uint64_t kPackThreads = 256ULL;
  const auto blocks =
      static_cast<std::uint32_t>((num_slots64 + kPackThreads - 1ULL) / kPackThreads);
  Tfq6PackRoutingKernel<<<blocks, static_cast<std::uint32_t>(kPackThreads), 0,
                          static_cast<cudaStream_t>(stream)>>>(
      src_ids, ids_stride_elems, src_weights, weights_stride_elems, dst_ids, dst_weights, num_slots,
      top_k);
  return static_cast<int>(cudaPeekAtLastError());
}

bool ResolveTfq6Mode(int dev_id, Tfq6KernelMode requested, std::uint32_t rows_m,
                     Tfq6KernelMode& out_mode) {
  const bool has_dp4a = device::HasFeatures(dev_id, execution::kDp4a);
  const bool has_s8_mma = device::HasFeatures(dev_id, execution::kInt8Mma | execution::kBf16Mma);
  switch (requested) {
    case Tfq6KernelMode::kA16:
      out_mode = Tfq6KernelMode::kA16;
      return true;
    case Tfq6KernelMode::kA8Dp4a:
      if (!has_dp4a) return false;
      out_mode = Tfq6KernelMode::kA8Dp4a;
      return true;
    case Tfq6KernelMode::kA8Mma:
      if (!has_s8_mma) return false;
      out_mode = Tfq6KernelMode::kA8Mma;
      return true;
    case Tfq6KernelMode::kAuto:
      if (rows_m >= 16U && has_s8_mma) {
        out_mode = Tfq6KernelMode::kA8Mma;
      } else if (has_dp4a) {
        out_mode = Tfq6KernelMode::kA8Dp4a;
      } else {
        out_mode = Tfq6KernelMode::kA16;
      }
      return true;
  }
  return false;
}

int LaunchTfq6MatMul(int dev_id, const Tfq6MatrixDesc& mat, const float* x, float* y,
                     std::uint32_t m, Tfq6KernelMode mode, void* stream) {
  if (!mat.words || !mat.scales || !x || !y || m == 0U || mat.rows == 0U || mat.cols == 0U ||
      (mat.rows % 128U) != 0U || (mat.cols % 128U) != 0U || mat.rate_x2 < 1U || mat.rate_x2 > 12U ||
      ((reinterpret_cast<std::uintptr_t>(mat.su) & 7U) != 0U) ||
      ((reinterpret_cast<std::uintptr_t>(mat.sv) & 7U) != 0U)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const std::uint32_t nbr = mat.rows / 128U;
  if (nbr > 65535U) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  Tfq6KernelMode chosen = Tfq6KernelMode::kA16;
  if (!ResolveTfq6Mode(dev_id, mode, m, chosen)) {
    return static_cast<int>(cudaErrorNotSupported);
  }
  if (!mat.a8_eligible) {
    if (mode == Tfq6KernelMode::kA8Dp4a || mode == Tfq6KernelMode::kA8Mma) {
      return static_cast<int>(cudaErrorNotSupported);
    }
    chosen = Tfq6KernelMode::kA16;
  }
  const auto cu_stream = static_cast<cudaStream_t>(stream);
  if (chosen == Tfq6KernelMode::kA8Mma) {
    const dim3 grid((m + 15U) / 16U, nbr);
    Tfq6MatMulA8MmaKernel<<<grid, kThreads, 0, cu_stream>>>(mat, x, y, m);
  } else {
    const dim3 grid(m, nbr);
    if (chosen == Tfq6KernelMode::kA8Dp4a) {
      Tfq6MatMulVecKernel<true><<<grid, kThreads, 0, cu_stream>>>(mat, x, y, m);
    } else {
      Tfq6MatMulVecKernel<false><<<grid, kThreads, 0, cu_stream>>>(mat, x, y, m);
    }
  }
  return static_cast<int>(cudaPeekAtLastError());
}

int LaunchTfq6MoeForward(int dev_id, const Tfq6ExpertDesc* experts, std::uint32_t num_experts,
                         const float* x, const std::int32_t* topk_ids, const float* topk_weights,
                         float* inter_buf, float* down_buf, float* out, std::uint32_t num_tokens,
                         std::uint32_t top_k, std::uint32_t hidden_dim, std::uint32_t inter_dim,
                         Tfq6MoeActMode act_mode, float act_p0, float act_p1, Tfq6KernelMode mode,
                         void* stream, void* decode_scratch) {
  if (!experts || num_experts == 0U || !x || !topk_ids || !topk_weights || !inter_buf || !out ||
      num_tokens == 0U || top_k == 0U || hidden_dim == 0U || inter_dim == 0U ||
      (hidden_dim % 128U) != 0U || (inter_dim % 128U) != 0U || (hidden_dim / 128U) > 65535U ||
      (inter_dim / 128U) > 65535U) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const std::uint64_t num_slots64 = static_cast<std::uint64_t>(num_tokens) * top_k;
  if (num_slots64 > 0xFFFFFFFFULL) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const auto num_slots = static_cast<std::uint32_t>(num_slots64);
  Tfq6KernelMode chosen = Tfq6KernelMode::kA16;
  if (!ResolveTfq6Mode(dev_id, mode, num_tokens, chosen)) {
    return static_cast<int>(cudaErrorNotSupported);
  }
  const auto cu_stream = static_cast<cudaStream_t>(stream);
  // Consecutive CTAs walk one expert's output rows. Larger slot counts
  // require the original grid with slots along x (CUDA y limit 65535).
  if (UseTfq6SplitDecode(chosen, num_slots) && down_buf && decode_scratch) {
    const auto h = hidden_dim / 128U, f = inter_dim / 128U;
    auto input = static_cast<QBlock*>(decode_scratch);
    auto inter = input + num_slots64 * 2 * h;
    auto up =
        inter_dim <= hidden_dim ? down_buf : reinterpret_cast<float*>(inter + num_slots64 * f);
    auto ctr = reinterpret_cast<unsigned*>(inter + num_slots64 * f);
    if (inter_dim > hidden_dim) ctr += num_slots64 * inter_dim;
    DecodeArgs a{experts,
                 topk_ids,
                 x,
                 topk_weights,
                 inter_buf,
                 up,
                 down_buf,
                 out,
                 input,
                 inter,
                 ctr,
                 ctr + num_slots64 * f,
                 num_experts,
                 top_k,
                 hidden_dim,
                 inter_dim,
                 static_cast<unsigned>(act_mode),
                 act_p0,
                 act_p1};
    auto err =
        LaunchDecode<Tfq6MoePrepInputKernel>(dev_id, dim3(num_slots, (h + 3) / 4, 2), cu_stream, a);
    if (err == cudaSuccess)
      err = LaunchDecode<Tfq6MoeGateUpSplit>(dev_id, dim3(f, num_slots, 2), cu_stream, a);
    if (err == cudaSuccess)
      err = LaunchDecode<Tfq6MoeDownFinish>(dev_id, dim3(h, num_slots), cu_stream, a);
    return static_cast<int>(err);
  }
  if (chosen == Tfq6KernelMode::kA8Mma) {
    if (!down_buf) {
      return static_cast<int>(cudaErrorInvalidValue);
    }
    const std::uint32_t gu_nbr = inter_dim / 128U;
    const std::uint32_t d_nbr = hidden_dim / 128U;
    const dim3 gu_grid(num_experts, (gu_nbr + 1U) / 2U);
    Tfq6MoePrefillMmaGateUpKernel<<<gu_grid, kThreads, 0, cu_stream>>>(
        experts, num_experts, x, topk_ids, inter_buf, num_slots, top_k, hidden_dim, inter_dim,
        static_cast<std::uint32_t>(act_mode), act_p0, act_p1);
    if (const cudaError_t err = cudaPeekAtLastError(); err != cudaSuccess) {
      return static_cast<int>(err);
    }
    const dim3 d_grid(num_experts, (d_nbr + 1U) / 2U);
    Tfq6MoePrefillMmaDownKernel<<<d_grid, kThreads, 0, cu_stream>>>(
        experts, num_experts, inter_buf, topk_ids, down_buf, num_slots, hidden_dim, inter_dim);
    if (const cudaError_t err = cudaPeekAtLastError(); err != cudaSuccess) {
      return static_cast<int>(err);
    }
    const dim3 r_grid(num_tokens, d_nbr);
    Tfq6MoeWeightedReduceKernel<<<r_grid, 128U, 0, cu_stream>>>(
        down_buf, topk_ids, topk_weights, out, num_experts, num_tokens, top_k, hidden_dim);
    return static_cast<int>(cudaPeekAtLastError());
  }

  const bool use_dp4a = (chosen == Tfq6KernelMode::kA8Dp4a);
  const dim3 gu_grid(num_slots, inter_dim / 128U);
  if (use_dp4a) {
    Tfq6MoeGateUpKernel<true><<<gu_grid, kThreads, 0, cu_stream>>>(
        experts, num_experts, x, topk_ids, inter_buf, num_slots, top_k, hidden_dim, inter_dim,
        static_cast<std::uint32_t>(act_mode), act_p0, act_p1);
  } else {
    Tfq6MoeGateUpKernel<false><<<gu_grid, kThreads, 0, cu_stream>>>(
        experts, num_experts, x, topk_ids, inter_buf, num_slots, top_k, hidden_dim, inter_dim,
        static_cast<std::uint32_t>(act_mode), act_p0, act_p1);
  }
  if (const cudaError_t err = cudaPeekAtLastError(); err != cudaSuccess) {
    return static_cast<int>(err);
  }
  if (down_buf != nullptr) {
    const dim3 ds_grid(num_slots, hidden_dim / 128U);
    if (use_dp4a) {
      Tfq6MoeDownSlotsKernel<true><<<ds_grid, kThreads, 0, cu_stream>>>(
          experts, num_experts, inter_buf, topk_ids, down_buf, num_slots, hidden_dim, inter_dim);
    } else {
      Tfq6MoeDownSlotsKernel<false><<<ds_grid, kThreads, 0, cu_stream>>>(
          experts, num_experts, inter_buf, topk_ids, down_buf, num_slots, hidden_dim, inter_dim);
    }
    if (const cudaError_t err = cudaPeekAtLastError(); err != cudaSuccess) {
      return static_cast<int>(err);
    }
    const dim3 r_grid(num_tokens, hidden_dim / 128U);
    Tfq6MoeWeightedReduceKernel<<<r_grid, 128U, 0, cu_stream>>>(
        down_buf, topk_ids, topk_weights, out, num_experts, num_tokens, top_k, hidden_dim);
    return static_cast<int>(cudaPeekAtLastError());
  }
  const dim3 d_grid(num_tokens, hidden_dim / 128U);
  if (use_dp4a) {
    Tfq6MoeDownReduceKernel<true><<<d_grid, kThreads, 0, cu_stream>>>(
        experts, num_experts, inter_buf, topk_ids, topk_weights, out, num_tokens, top_k, hidden_dim,
        inter_dim);
  } else {
    Tfq6MoeDownReduceKernel<false><<<d_grid, kThreads, 0, cu_stream>>>(
        experts, num_experts, inter_buf, topk_ids, topk_weights, out, num_tokens, top_k, hidden_dim,
        inter_dim);
  }
  return static_cast<int>(cudaPeekAtLastError());
}

int Tfq6IsStreamCapturing(void* stream, bool& out_capturing) {
  out_capturing = false;
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  const cudaError_t err = cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &status);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return static_cast<int>(err);
  }
  out_capturing = (status != cudaStreamCaptureStatusNone);
  return 0;
}

void* Tfq6AllocPinned(std::size_t bytes) {
  if (bytes == 0U) return nullptr;
  void* ptr = nullptr;
  if (cudaMallocHost(&ptr, bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  return ptr;
}

void Tfq6FreePinned(void* ptr) {
  if (ptr != nullptr) {
    (void)cudaFreeHost(ptr);
  }
}

int UploadTfq6Experts(Tfq6ExpertDesc* dst, const Tfq6ExpertDesc* src, std::uint32_t count,
                      void* stream) {
  if (!dst || !src || count == 0U) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaError_t err =
      cudaMemcpyAsync(dst, src, static_cast<std::size_t>(count) * sizeof(Tfq6ExpertDesc),
                      cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream));
  return static_cast<int>(err);
}

}  // namespace llmp::kernels::decode
