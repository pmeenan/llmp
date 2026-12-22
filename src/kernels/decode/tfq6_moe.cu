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

#include <cstdint>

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
__device__ __forceinline__ void DecodeDispatch(const std::uint32_t* __restrict__ tw,
                                               std::uint32_t rate_x2, const dev::LaneDesc& d,
                                               std::uint32_t lane, std::uint32_t& pk_lo,
                                               std::uint32_t& pk_hi) {
  if (rate_x2 == 1U) {
    dev::DecodeStepsI8<1U>(tw, lane, pk_lo, pk_hi);
  } else if (rate_x2 <= 8U) {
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
// Portable A16 FP32-accumulate single-row block matvec (128 output rows/CTA)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void BlockProjToLocal128(const Tfq6MatrixDesc& mat, const float* x_row,
                                                    float* local_out, std::uint32_t br,
                                                    std::uint32_t warp, std::uint32_t lane,
                                                    bool use_dp4a, float (*sm_x)[128],
                                                    float (*sm_y)[128], std::uint32_t* sm_q,
                                                    float* sm_xsc) {
  const bool eff_dp4a = use_dp4a && mat.a8_eligible;
  const std::uint32_t nbc = mat.cols / 128U;
  const dev::LaneDesc d = dev::MakeLaneDesc(mat.rate_x2, lane);
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t t = lane & 3U;
  const std::uint64_t row_w_stride = static_cast<std::uint64_t>(nbc) * (d.tw() << 6U);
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
      if (eff_dp4a) {
        std::uint32_t pk = 0U;
        float xsc = 0.0F;
        dev::QuantA8Warp(vx, pk, xsc);
        sm_q[lane] = pk;
        if (lane == 0U) sm_xsc[0] = xsc;
      } else {
        *reinterpret_cast<float4*>(sm_x[0] + (lane * 4U)) = vx;
      }
    }
    __syncthreads();

    const std::uint32_t* blk_w = row_w + (static_cast<std::uint64_t>(bc) * (d.tw() << 6U));
    const float fsc = __half2float(*reinterpret_cast<const __half*>(&row_sc[bc])) * d.unit;
    if (eff_dp4a) {
      const float sc_tot = fsc * sm_xsc[0];
      std::int32_t dlo = 0;
      std::int32_t dhi = 0;
      for (std::uint32_t tc8 = 0U; tc8 < 8U; ++tc8) {
        std::uint32_t pk_lo = 0U;
        std::uint32_t pk_hi = 0U;
        DecodeDispatch(blk_w + (((8U * tc8) + warp) * d.tw()), mat.rate_x2, d, lane, pk_lo, pk_hi);
        const std::uint32_t x_pk = sm_q[(tc8 * 4U) + t];
        dlo = dev::Dp4aS8(pk_lo, x_pk, dlo);
        dhi = dev::Dp4aS8(pk_hi, x_pk, dhi);
      }
      dlo += __shfl_xor_sync(0xFFFFFFFFU, dlo, 1);
      dlo += __shfl_xor_sync(0xFFFFFFFFU, dlo, 2);
      dhi += __shfl_xor_sync(0xFFFFFFFFU, dhi, 1);
      dhi += __shfl_xor_sync(0xFFFFFFFFU, dhi, 2);
      acc_lo = fmaf(static_cast<float>(dlo), sc_tot, acc_lo);
      acc_hi = fmaf(static_cast<float>(dhi), sc_tot, acc_hi);
    } else {
      float blo = 0.0F;
      float bhi = 0.0F;
      for (std::uint32_t tc8 = 0U; tc8 < 8U; ++tc8) {
        std::uint32_t pk_lo = 0U;
        std::uint32_t pk_hi = 0U;
        DecodeDispatch(blk_w + (((8U * tc8) + warp) * d.tw()), mat.rate_x2, d, lane, pk_lo, pk_hi);
        const float4 w_lo = dev::UnpackI8F4(pk_lo);
        const float4 w_hi = dev::UnpackI8F4(pk_hi);
        const float4 vx = *reinterpret_cast<const float4*>(sm_x[0] + (tc8 * 16U) + (t * 4U));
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
    __syncthreads();
  }

  if (!eff_dp4a) {
    acc_lo += __shfl_xor_sync(0xFFFFFFFFU, acc_lo, 1);
    acc_lo += __shfl_xor_sync(0xFFFFFFFFU, acc_lo, 2);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFU, acc_hi, 1);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFU, acc_hi, 2);
  }
  if (t == 0U) {
    sm_y[0][(warp * 16U) + g] = acc_lo;
    sm_y[0][(warp * 16U) + g + 8U] = acc_hi;
  }
  __syncthreads();
  if (warp == 0U) {
    float4 vy = *reinterpret_cast<const float4*>(sm_y[0] + (lane * 4U));
    dev::Fwht128Simd4(vy, lane);
    const std::uint32_t out_col = (br * 128U) + (lane * 4U);
    vy = dev::MulHalf4(vy, mat.sv, out_col);
    *reinterpret_cast<float4*>(local_out + (lane * 4U)) = vy;
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------
// A8 mma.sync.aligned.m16n8k32.s8 tile helper (TILE_BM = 16)
// ---------------------------------------------------------------------------
struct A8MmaSm {
  alignas(16) std::uint8_t a8[16U * 144U];
  alignas(16) float xsc[16U];
  alignas(16) float y[16U][128U];
};

// When `slot_rows != nullptr`, gathers input row `slot_rows[rl] / row_div`
// (for MoE gate/up: `row_div = top_k`; for MoE down: `row_div = 1`).
// On architectures without `m16n8k32.s8` (`__CUDA_ARCH__ < 800`), falls back
// to exact per-row dp4a/ALU loops so there are zero silent no-ops.
__device__ __forceinline__ void BlockMatmulA8MmaTile(const Tfq6MatrixDesc& mat, const float* x_base,
                                                     std::uint32_t x_stride,
                                                     const std::uint32_t* slot_rows,
                                                     std::uint32_t row_div, std::uint32_t br,
                                                     std::uint32_t nb, std::uint32_t warp,
                                                     std::uint32_t lane, A8MmaSm& sm) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  if (!mat.a8_eligible) {
    for (std::uint32_t rl = 0U; rl < nb; ++rl) {
      const std::uint32_t src_row = slot_rows ? (slot_rows[rl] / row_div) : rl;
      BlockProjToLocal128(mat, x_base + (static_cast<std::uint64_t>(src_row) * x_stride), sm.y[rl],
                          br, warp, lane, /*use_dp4a=*/false,
                          reinterpret_cast<float (*)[128]>(sm.a8),
                          reinterpret_cast<float (*)[128]>(sm.a8 + 512U),
                          reinterpret_cast<std::uint32_t*>(sm.a8 + 1024U), sm.xsc);
    }
    return;
  }
  const std::uint32_t nbc = mat.cols / 128U;
  const dev::LaneDesc d = dev::MakeLaneDesc(mat.rate_x2, lane);
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t t = lane & 3U;
  const std::uint64_t row_w_stride = static_cast<std::uint64_t>(nbc) * (d.tw() << 6U);
  const std::uint32_t* row_w = mat.words + (static_cast<std::uint64_t>(br) * row_w_stride);
  const std::uint16_t* row_sc = mat.scales + (static_cast<std::uint64_t>(br) * nbc);

  float acc[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

  for (std::uint32_t bc = 0U; bc < nbc; ++bc) {
    for (std::uint32_t rl = warp; rl < 16U; rl += kWarps) {
      std::uint32_t pk = 0U;
      float sc = 0.0F;
      if (rl < nb) {
        const std::uint32_t src_row = slot_rows ? (slot_rows[rl] / row_div) : rl;
        const std::uint32_t col = (bc * 128U) + (lane * 4U);
        float4 vx = *reinterpret_cast<const float4*>(
            x_base + (static_cast<std::uint64_t>(src_row) * x_stride) + col);
        vx = dev::MulHalf4(vx, mat.su, col);
        dev::Fwht128Simd4(vx, lane);
        dev::QuantA8Warp(vx, pk, sc);
      }
      *reinterpret_cast<std::uint32_t*>(sm.a8 + (rl * 144U) + (lane * 4U)) = pk;
      if (lane == 0U) sm.xsc[rl] = sc;
    }
    __syncthreads();

    const std::uint32_t* blk_w = row_w + (static_cast<std::uint64_t>(bc) * (d.tw() << 6U));
    const float fsc = __half2float(*reinterpret_cast<const __half*>(&row_sc[bc])) * d.unit;
    std::int32_t d0[4] = {0, 0, 0, 0};
    std::int32_t d1[4] = {0, 0, 0, 0};
#pragma unroll
    for (std::uint32_t tk = 0U; tk < 4U; ++tk) {
      std::uint32_t b_lo[2];
      std::uint32_t b_hi[2];
      DecodeDispatch(blk_w + (((8U * (2U * tk)) + warp) * d.tw()), mat.rate_x2, d, lane, b_lo[0],
                     b_hi[0]);
      DecodeDispatch(blk_w + (((8U * ((2U * tk) + 1U)) + warp) * d.tw()), mat.rate_x2, d, lane,
                     b_lo[1], b_hi[1]);
      const std::uint8_t* a0p = sm.a8 + (g * 144U) + (tk * 32U) + (t * 4U);
      const std::uint8_t* a1p = a0p + (8U * 144U);
      const std::uint32_t a[4] = {
          *reinterpret_cast<const std::uint32_t*>(a0p),
          *reinterpret_cast<const std::uint32_t*>(a1p),
          *reinterpret_cast<const std::uint32_t*>(a0p + 16U),
          *reinterpret_cast<const std::uint32_t*>(a1p + 16U),
      };
      dev::MmaS8M16N8K32(d0, a, b_lo);
      dev::MmaS8M16N8K32(d1, a, b_hi);
    }
    const float sc0 = fsc * sm.xsc[g];
    const float sc1 = fsc * sm.xsc[g + 8U];
    acc[0] = fmaf(static_cast<float>(d0[0]), sc0, acc[0]);
    acc[1] = fmaf(static_cast<float>(d0[1]), sc0, acc[1]);
    acc[2] = fmaf(static_cast<float>(d0[2]), sc1, acc[2]);
    acc[3] = fmaf(static_cast<float>(d0[3]), sc1, acc[3]);
    acc[4] = fmaf(static_cast<float>(d1[0]), sc0, acc[4]);
    acc[5] = fmaf(static_cast<float>(d1[1]), sc0, acc[5]);
    acc[6] = fmaf(static_cast<float>(d1[2]), sc1, acc[6]);
    acc[7] = fmaf(static_cast<float>(d1[3]), sc1, acc[7]);
    __syncthreads();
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
  for (std::uint32_t rl = 0U; rl < nb; ++rl) {
    const std::uint32_t src_row = slot_rows ? (slot_rows[rl] / row_div) : rl;
    BlockProjToLocal128(mat, x_base + (static_cast<std::uint64_t>(src_row) * x_stride), sm.y[rl],
                        br, warp, lane, /*use_dp4a=*/true, reinterpret_cast<float (*)[128]>(sm.a8),
                        reinterpret_cast<float (*)[128]>(sm.a8 + 512U),
                        reinterpret_cast<std::uint32_t*>(sm.a8 + 1024U), sm.xsc);
  }
#endif
}

// ---------------------------------------------------------------------------
// Global kernels: single matrix
// ---------------------------------------------------------------------------
__global__ void Tfq6MatMulVecKernel(Tfq6MatrixDesc mat, const float* __restrict__ x,
                                    float* __restrict__ y, std::uint32_t m, bool use_dp4a) {
  __shared__ float sm_x[1][128];
  __shared__ float sm_y[1][128];
  __shared__ float sm_out[128];
  __shared__ std::uint32_t sm_q[32];
  __shared__ float sm_xsc[1];

  const std::uint32_t row_m = blockIdx.x;
  const std::uint32_t br = blockIdx.y;
  if (row_m >= m) return;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;

  BlockProjToLocal128(mat, x + (static_cast<std::uint64_t>(row_m) * mat.cols), sm_out, br, warp,
                      lane, use_dp4a, sm_x, sm_y, sm_q, sm_xsc);
  if (warp < 4U) {
    const std::uint32_t idx = (warp * 32U) + lane;
    y[(static_cast<std::uint64_t>(row_m) * mat.rows) + (br * 128U) + idx] = sm_out[idx];
  }
}

__global__ void Tfq6MatMulA8MmaKernel(Tfq6MatrixDesc mat, const float* __restrict__ x,
                                      float* __restrict__ y, std::uint32_t m) {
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
__global__ void Tfq6MoeGateUpKernel(const Tfq6ExpertDesc* __restrict__ experts,
                                    std::uint32_t num_experts, const float* __restrict__ x,
                                    const std::int32_t* __restrict__ topk_ids,
                                    float* __restrict__ inter_buf, std::uint32_t num_slots,
                                    std::uint32_t top_k, std::uint32_t hidden_dim,
                                    std::uint32_t inter_dim, std::uint32_t act_mode, float act_p0,
                                    float act_p1, bool use_dp4a) {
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

  __shared__ float sm_x[1][128];
  __shared__ float sm_y[1][128];
  __shared__ float sm_g[128];
  __shared__ float sm_u[128];
  __shared__ std::uint32_t sm_q[32];
  __shared__ float sm_xsc[1];

  BlockProjToLocal128(ex.gate, x_row, sm_g, br, warp, lane, use_dp4a, sm_x, sm_y, sm_q, sm_xsc);
  BlockProjToLocal128(ex.up, x_row, sm_u, br, warp, lane, use_dp4a, sm_x, sm_y, sm_q, sm_xsc);
  if (warp < 4U) {
    const std::uint32_t idx = (warp * 32U) + lane;
    inter_buf[(static_cast<std::uint64_t>(slot) * inter_dim) + (br * 128U) + idx] =
        dev::Activate(sm_g[idx], sm_u[idx], act_mode, act_p0, act_p1);
  }
}

__global__ void Tfq6MoeDownReduceKernel(
    const Tfq6ExpertDesc* __restrict__ experts, std::uint32_t num_experts,
    const float* __restrict__ inter_buf, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, float* __restrict__ out, std::uint32_t num_tokens,
    std::uint32_t top_k, std::uint32_t hidden_dim, std::uint32_t inter_dim, bool use_dp4a) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t br = blockIdx.y;
  if (tok >= num_tokens) return;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;

  __shared__ float sm_x[1][128];
  __shared__ float sm_y[1][128];
  __shared__ float sm_d[128];
  __shared__ float sm_acc[128];
  __shared__ std::uint32_t sm_q[32];
  __shared__ float sm_xsc[1];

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
    BlockProjToLocal128(experts[eid].down, in_row, sm_d, br, warp, lane, use_dp4a, sm_x, sm_y, sm_q,
                        sm_xsc);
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
__global__ void Tfq6MoePrefillMmaGateUpKernel(const Tfq6ExpertDesc* __restrict__ experts,
                                              std::uint32_t num_experts,
                                              const float* __restrict__ x,
                                              const std::int32_t* __restrict__ topk_ids,
                                              float* __restrict__ inter_buf,
                                              std::uint32_t num_slots, std::uint32_t top_k,
                                              std::uint32_t hidden_dim, std::uint32_t inter_dim,
                                              std::uint32_t act_mode, float act_p0, float act_p1) {
  const std::uint32_t eid = blockIdx.x;
  const std::uint32_t br = blockIdx.y;
  if (eid >= num_experts) return;
  const Tfq6ExpertDesc& ex = experts[eid];
  const bool valid_expert = ValidMatDescShape(ex.gate, inter_dim, hidden_dim) &&
                            ValidMatDescShape(ex.up, inter_dim, hidden_dim);
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;

  __shared__ A8MmaSm sm;
  __shared__ float sm_g[16U][128U];
  __shared__ std::uint32_t s_slots[16U];
  __shared__ std::uint32_t s_nb;
  __shared__ std::uint32_t s_cursor;

  std::uint32_t cursor = 0U;
  while (cursor < num_slots) {
    if (threadIdx.x == 0U) {
      std::uint32_t nb = 0U;
      while (cursor < num_slots && nb < 16U) {
        if (topk_ids[cursor] == static_cast<std::int32_t>(eid)) {
          s_slots[nb++] = cursor;
        }
        ++cursor;
      }
      s_nb = nb;
      s_cursor = cursor;
    }
    __syncthreads();
    const std::uint32_t nb = s_nb;
    cursor = s_cursor;
    if (nb == 0U) break;
    if (!valid_expert) {
      const float qnan = nanf("");
      const float4 nan4 = make_float4(qnan, qnan, qnan, qnan);
      for (std::uint32_t rl = warp; rl < nb; rl += kWarps) {
        const std::uint32_t slot = s_slots[rl];
        *reinterpret_cast<float4*>(inter_buf + (static_cast<std::uint64_t>(slot) * inter_dim) +
                                   (br * 128U) + (lane * 4U)) = nan4;
      }
      __syncthreads();
      continue;
    }

    BlockMatmulA8MmaTile(ex.gate, x, hidden_dim, s_slots, top_k, br, nb, warp, lane, sm);
    for (std::uint32_t rl = warp; rl < nb; rl += kWarps) {
      *reinterpret_cast<float4*>(sm_g[rl] + (lane * 4U)) =
          *reinterpret_cast<const float4*>(sm.y[rl] + (lane * 4U));
    }
    __syncthreads();
    BlockMatmulA8MmaTile(ex.up, x, hidden_dim, s_slots, top_k, br, nb, warp, lane, sm);
    for (std::uint32_t rl = warp; rl < nb; rl += kWarps) {
      const std::uint32_t slot = s_slots[rl];
      const std::uint32_t c = lane * 4U;
      const float4 gv = *reinterpret_cast<const float4*>(sm_g[rl] + c);
      const float4 uv = *reinterpret_cast<const float4*>(sm.y[rl] + c);
      float4 ov;
      ov.x = dev::Activate(gv.x, uv.x, act_mode, act_p0, act_p1);
      ov.y = dev::Activate(gv.y, uv.y, act_mode, act_p0, act_p1);
      ov.z = dev::Activate(gv.z, uv.z, act_mode, act_p0, act_p1);
      ov.w = dev::Activate(gv.w, uv.w, act_mode, act_p0, act_p1);
      *reinterpret_cast<float4*>(inter_buf + (static_cast<std::uint64_t>(slot) * inter_dim) +
                                 (br * 128U) + c) = ov;
    }
    __syncthreads();
  }
}

__global__ void Tfq6MoePrefillMmaDownKernel(const Tfq6ExpertDesc* __restrict__ experts,
                                            std::uint32_t num_experts,
                                            const float* __restrict__ inter_buf,
                                            const std::int32_t* __restrict__ topk_ids,
                                            float* __restrict__ down_buf, std::uint32_t num_slots,
                                            std::uint32_t hidden_dim, std::uint32_t inter_dim) {
  const std::uint32_t eid = blockIdx.x;
  const std::uint32_t br = blockIdx.y;
  if (eid >= num_experts) return;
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
    if (threadIdx.x == 0U) {
      std::uint32_t nb = 0U;
      while (cursor < num_slots && nb < 16U) {
        if (topk_ids[cursor] == static_cast<std::int32_t>(eid)) {
          s_slots[nb++] = cursor;
        }
        ++cursor;
      }
      s_nb = nb;
      s_cursor = cursor;
    }
    __syncthreads();
    const std::uint32_t nb = s_nb;
    cursor = s_cursor;
    if (nb == 0U) break;
    if (!valid_expert) {
      const float qnan = nanf("");
      const float4 nan4 = make_float4(qnan, qnan, qnan, qnan);
      for (std::uint32_t rl = warp; rl < nb; rl += kWarps) {
        const std::uint32_t slot = s_slots[rl];
        *reinterpret_cast<float4*>(down_buf + (static_cast<std::uint64_t>(slot) * hidden_dim) +
                                   (br * 128U) + (lane * 4U)) = nan4;
      }
      __syncthreads();
      continue;
    }

    BlockMatmulA8MmaTile(ex.down, inter_buf, inter_dim, s_slots, 1U, br, nb, warp, lane, sm);
    for (std::uint32_t rl = warp; rl < nb; rl += kWarps) {
      const std::uint32_t slot = s_slots[rl];
      const std::uint32_t c = lane * 4U;
      *reinterpret_cast<float4*>(down_buf + (static_cast<std::uint64_t>(slot) * hidden_dim) +
                                 (br * 128U) + c) = *reinterpret_cast<const float4*>(sm.y[rl] + c);
    }
    __syncthreads();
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

}  // namespace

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
    const bool use_dp4a = (chosen == Tfq6KernelMode::kA8Dp4a);
    Tfq6MatMulVecKernel<<<grid, kThreads, 0, cu_stream>>>(mat, x, y, m, use_dp4a);
  }
  return static_cast<int>(cudaPeekAtLastError());
}

int LaunchTfq6MoeForward(int dev_id, const Tfq6ExpertDesc* experts, std::uint32_t num_experts,
                         const float* x, const std::int32_t* topk_ids, const float* topk_weights,
                         float* inter_buf, float* down_buf, float* out, std::uint32_t num_tokens,
                         std::uint32_t top_k, std::uint32_t hidden_dim, std::uint32_t inter_dim,
                         Tfq6MoeActMode act_mode, float act_p0, float act_p1, Tfq6KernelMode mode,
                         void* stream) {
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
  if (chosen == Tfq6KernelMode::kA8Mma) {
    if (!down_buf) {
      return static_cast<int>(cudaErrorInvalidValue);
    }
    const dim3 gu_grid(num_experts, inter_dim / 128U);
    Tfq6MoePrefillMmaGateUpKernel<<<gu_grid, kThreads, 0, cu_stream>>>(
        experts, num_experts, x, topk_ids, inter_buf, num_slots, top_k, hidden_dim, inter_dim,
        static_cast<std::uint32_t>(act_mode), act_p0, act_p1);
    if (const cudaError_t err = cudaPeekAtLastError(); err != cudaSuccess) {
      return static_cast<int>(err);
    }
    const dim3 d_grid(num_experts, hidden_dim / 128U);
    Tfq6MoePrefillMmaDownKernel<<<d_grid, kThreads, 0, cu_stream>>>(
        experts, num_experts, inter_buf, topk_ids, down_buf, num_slots, hidden_dim, inter_dim);
    if (const cudaError_t err = cudaPeekAtLastError(); err != cudaSuccess) {
      return static_cast<int>(err);
    }
    const dim3 r_grid(num_tokens, hidden_dim / 128U);
    Tfq6MoeWeightedReduceKernel<<<r_grid, 128U, 0, cu_stream>>>(
        down_buf, topk_ids, topk_weights, out, num_experts, num_tokens, top_k, hidden_dim);
    return static_cast<int>(cudaPeekAtLastError());
  }

  const bool use_dp4a = (chosen == Tfq6KernelMode::kA8Dp4a);
  const dim3 gu_grid(num_slots, inter_dim / 128U);
  Tfq6MoeGateUpKernel<<<gu_grid, kThreads, 0, cu_stream>>>(
      experts, num_experts, x, topk_ids, inter_buf, num_slots, top_k, hidden_dim, inter_dim,
      static_cast<std::uint32_t>(act_mode), act_p0, act_p1, use_dp4a);
  if (const cudaError_t err = cudaPeekAtLastError(); err != cudaSuccess) {
    return static_cast<int>(err);
  }
  const dim3 d_grid(num_tokens, hidden_dim / 128U);
  Tfq6MoeDownReduceKernel<<<d_grid, kThreads, 0, cu_stream>>>(
      experts, num_experts, inter_buf, topk_ids, topk_weights, out, num_tokens, top_k, hidden_dim,
      inter_dim, use_dp4a);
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
