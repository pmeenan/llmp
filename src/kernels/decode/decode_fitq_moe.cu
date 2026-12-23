// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Heterogeneous mixed-code FITQ 1.0 & 2.0 MoE grouped & fused gate+up+GLU kernels.
//   - Warp-uniform `switch (desc.code)` sits outside the K-loop.
//   - Zero-SMEM Hadamard-128 warp fast path for FITQ 2.0 preparation (rot_in=128, blk=128).
//   - Fused single-read gate+up preparation when gate and up have distinct `in_signs`.
//   - Multi-pair prefill INT8 Tensor Core MMA (m16n8k32.s8, gated on kInt8Mma|kBf16Mma)
//     reuses decoded weight tiles across up to 32 routed pairs.
//   - Four plain8 rows per warp and one contiguous sector per eight lanes in decode.
//   - Register-only Hadamard-128/64 warp epilogue (zero SMEM barriers).
//   - 100% CUDA-graph capturable (device-resident group_offsets, row_indices, active_experts).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <expected>
#include <span>
#include <string>

#include "execution/registry.h"
#include "format/fitq.h"
#include "kernels/decode/decode_fitq.h"
#include "kernels/decode/decode_fitq_math.cuh"

namespace llmp::kernels::decode {
namespace {

constexpr std::uint64_t Align16(std::uint64_t v) { return (v + 15ULL) & ~15ULL; }
constexpr std::uint32_t kMoeVecBatch = 8U;

__device__ __forceinline__ float WarpReduceMaxMoe(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, mask));
  }
  return v;
}

__device__ __forceinline__ std::int32_t WarpReduceSumMoe(std::int32_t v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, mask);
  }
  return v;
}

__device__ __forceinline__ float WarpReduceSumMoeF32(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, mask);
  }
  return v;
}

__device__ __forceinline__ void WarpRotateQuant128(const float* src_row, std::uint64_t base,
                                                   const std::uint32_t* in_signs,
                                                   std::uint32_t lane, std::int8_t* dst_s8,
                                                   float* dst_scale, std::int32_t* dst_sum,
                                                   float* dst_xrot) {
  float v[4];
  const float4 raw = *reinterpret_cast<const float4*>(src_row + base + (lane << 2U));
  v[0] = raw.x;
  v[1] = raw.y;
  v[2] = raw.z;
  v[3] = raw.w;
  if (in_signs != nullptr) {
    const auto g0 = static_cast<std::uint32_t>(base + (lane << 2U));
    const std::uint32_t word = in_signs[g0 >> 5U] >> (g0 & 31U);
    v[0] = (word & 1U) ? -v[0] : v[0];
    v[1] = (word & 2U) ? -v[1] : v[1];
    v[2] = (word & 4U) ? -v[2] : v[2];
    v[3] = (word & 8U) ? -v[3] : v[3];
  }
  fitq_dev::Hadamard128Warp(v);
  if (dst_xrot != nullptr) {
    *reinterpret_cast<float4*>(dst_xrot + base + (lane << 2U)) =
        make_float4(v[0], v[1], v[2], v[3]);
  }
  if (dst_s8 == nullptr) return;
  float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  mx = WarpReduceMaxMoe(mx);
  const float s_x = fmaxf(1e-8F, mx) * (1.0F / 127.0F);
  const float inv_s = 1.0F / s_x;
  std::int32_t q[4];
  std::int32_t local_sum = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    std::int32_t qi = static_cast<std::int32_t>(rintf(v[i] * inv_s));
    qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
    q[i] = qi;
    local_sum += qi;
  }
  const std::uint32_t packed =
      (static_cast<std::uint8_t>(q[0])) |
      (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q[1])) << 8U) |
      (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q[2])) << 16U) |
      (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q[3])) << 24U);
  *reinterpret_cast<std::uint32_t*>(dst_s8 + base + (lane << 2U)) = packed;
  local_sum = WarpReduceSumMoe(local_sum);
  if (lane == 0U) {
    *dst_scale = s_x;
    *dst_sum = local_sum;
  }
}

// Zero-SMEM, zero-barrier preparation kernel for FITQ 2.0 (rot_in == 128, a8_block_size == 128).
// Grid: (num_groups, k_splits). Each warp handles independent (pair, 128-coord block) items.
__global__ void FitqMoePrepareWarp128Kernel(
    std::uint32_t experts, std::uint32_t num_groups, std::uint64_t k,
    const std::uint32_t* __restrict__ shared_in_signs, bool global_use_a8,
    const FitqExpertDesc* __restrict__ descs, const std::uint32_t* __restrict__ active_experts,
    const std::uint32_t* __restrict__ group_offsets, const std::int32_t* __restrict__ row_indices,
    const float* __restrict__ x, std::uint64_t x_rows, std::uint64_t x_stride,
    std::int8_t* __restrict__ a_s8, float* __restrict__ a_scale, std::int32_t* __restrict__ a_sum,
    float* __restrict__ x_rot) {
  const std::uint32_t g = blockIdx.x;
  if (g >= num_groups) return;
  const std::uint32_t e = active_experts ? active_experts[g] : g;
  if (e >= experts) return;
  const std::uint32_t p_begin = group_offsets[g];
  const std::uint32_t p_end = group_offsets[g + 1U];
  if (p_begin >= p_end) return;

  const FitqExpertDesc desc = descs[e];
  const bool need_a8 = global_use_a8 && (desc.a16_only == 0U);
  const bool need_xrot = !need_a8 && (x_rot != nullptr);
  const std::uint32_t* e_in_signs =
      desc.in_signs ? reinterpret_cast<const std::uint32_t*>(desc.in_signs) : shared_in_signs;

  const std::uint64_t n_blocks = k >> 7U;
  const std::uint64_t p_count = p_end - p_begin;
  const std::uint64_t total_work = p_count * n_blocks;
  const std::uint32_t nwarps = blockDim.x >> 5U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.y) * nwarps;
  const std::uint64_t start = static_cast<std::uint64_t>(blockIdx.y) * nwarps + warp;

  for (std::uint64_t wi = start; wi < total_work; wi += stride) {
    const std::uint64_t local_p = wi / n_blocks;
    const std::uint64_t b = wi - local_p * n_blocks;
    const std::uint64_t p = p_begin + local_p;
    const std::int32_t tok = row_indices[p];
    if (tok < 0 || static_cast<std::uint64_t>(tok) >= x_rows) continue;
    const float* src_row = x + static_cast<std::uint64_t>(tok) * x_stride;
    WarpRotateQuant128(src_row, b << 7U, e_in_signs, lane, need_a8 ? (a_s8 + p * k) : nullptr,
                       need_a8 ? (a_scale + p * n_blocks + b) : nullptr,
                       need_a8 ? (a_sum + p * n_blocks + b) : nullptr,
                       need_xrot ? (x_rot + p * k) : nullptr);
  }
}

// Fused single-read gate+up preparation for FITQ 2.0 (rot_in == 128, a8_block_size == 128)
// when gate and up have distinct `in_signs`. Loads x[tok] ONCE from DRAM and rotates both
// projections in registers with zero SMEM and zero __syncthreads().
__global__ void FitqMoePrepareGluWarp128Kernel(
    std::uint32_t experts, std::uint32_t num_groups, std::uint64_t k,
    const std::uint32_t* __restrict__ shared_g_in_signs,
    const std::uint32_t* __restrict__ shared_u_in_signs, bool global_use_a8,
    const FitqExpertDesc* __restrict__ g_descs, const FitqExpertDesc* __restrict__ u_descs,
    const std::uint32_t* __restrict__ active_experts,
    const std::uint32_t* __restrict__ group_offsets, const std::int32_t* __restrict__ row_indices,
    const float* __restrict__ x, std::uint64_t x_rows, std::uint64_t x_stride,
    std::int8_t* __restrict__ g_s8, float* __restrict__ g_scale, std::int32_t* __restrict__ g_sum,
    float* __restrict__ g_xrot, std::int8_t* __restrict__ u_s8, float* __restrict__ u_scale,
    std::int32_t* __restrict__ u_sum, float* __restrict__ u_xrot) {
  const std::uint32_t g = blockIdx.x;
  if (g >= num_groups) return;
  const std::uint32_t e = active_experts ? active_experts[g] : g;
  if (e >= experts) return;
  const std::uint32_t p_begin = group_offsets[g];
  const std::uint32_t p_end = group_offsets[g + 1U];
  if (p_begin >= p_end) return;

  const FitqExpertDesc gd = g_descs[e];
  const FitqExpertDesc ud = u_descs[e];
  const bool g_a8 = global_use_a8 && (gd.a16_only == 0U);
  const bool u_a8 = global_use_a8 && (ud.a16_only == 0U);
  const bool g_xr = !g_a8 && (g_xrot != nullptr);
  const bool u_xr = !u_a8 && (u_xrot != nullptr);
  const std::uint32_t* g_signs =
      gd.in_signs ? reinterpret_cast<const std::uint32_t*>(gd.in_signs) : shared_g_in_signs;
  const std::uint32_t* u_signs =
      ud.in_signs ? reinterpret_cast<const std::uint32_t*>(ud.in_signs) : shared_u_in_signs;

  const std::uint64_t n_blocks = k >> 7U;
  const std::uint64_t p_count = p_end - p_begin;
  const std::uint64_t total_work = p_count * n_blocks;
  const std::uint32_t nwarps = blockDim.x >> 5U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.y) * nwarps;
  const std::uint64_t start = static_cast<std::uint64_t>(blockIdx.y) * nwarps + warp;

  for (std::uint64_t wi = start; wi < total_work; wi += stride) {
    const std::uint64_t local_p = wi / n_blocks;
    const std::uint64_t b = wi - local_p * n_blocks;
    const std::uint64_t base = b << 7U;
    const std::uint64_t p = p_begin + local_p;
    const std::int32_t tok = row_indices[p];
    if (tok < 0 || static_cast<std::uint64_t>(tok) >= x_rows) continue;
    const float4 raw = *reinterpret_cast<const float4*>(
        x + static_cast<std::uint64_t>(tok) * x_stride + base + (lane << 2U));
    const auto g0 = static_cast<std::uint32_t>(base + (lane << 2U));

    // Helper lambda for gate/up using the single loaded float4 `raw`.
    const auto do_proj = [&](const std::uint32_t* signs, bool do_a8, bool do_xr,
                             std::int8_t* dst_s8, float* dst_scale, std::int32_t* dst_sum,
                             float* dst_xr) {
      float v[4] = {raw.x, raw.y, raw.z, raw.w};
      if (signs != nullptr) {
        const std::uint32_t word = signs[g0 >> 5U] >> (g0 & 31U);
        v[0] = (word & 1U) ? -v[0] : v[0];
        v[1] = (word & 2U) ? -v[1] : v[1];
        v[2] = (word & 4U) ? -v[2] : v[2];
        v[3] = (word & 8U) ? -v[3] : v[3];
      }
      fitq_dev::Hadamard128Warp(v);
      if (do_xr) {
        *reinterpret_cast<float4*>(dst_xr + p * k + base + (lane << 2U)) =
            make_float4(v[0], v[1], v[2], v[3]);
      }
      if (!do_a8) return;
      float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
      mx = WarpReduceMaxMoe(mx);
      const float s_x = fmaxf(1e-8F, mx) * (1.0F / 127.0F);
      const float inv_s = 1.0F / s_x;
      std::int32_t q[4];
      std::int32_t local_sum = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        std::int32_t qi = static_cast<std::int32_t>(rintf(v[i] * inv_s));
        qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
        q[i] = qi;
        local_sum += qi;
      }
      const std::uint32_t packed =
          (static_cast<std::uint8_t>(q[0])) |
          (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q[1])) << 8U) |
          (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q[2])) << 16U) |
          (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q[3])) << 24U);
      *reinterpret_cast<std::uint32_t*>(dst_s8 + p * k + base + (lane << 2U)) = packed;
      local_sum = WarpReduceSumMoe(local_sum);
      if (lane == 0U) {
        dst_scale[p * n_blocks + b] = s_x;
        dst_sum[p * n_blocks + b] = local_sum;
      }
    };

    do_proj(g_signs, g_a8, g_xr, g_s8, g_scale, g_sum, g_xrot);
    do_proj(u_signs, u_a8, u_xr, u_s8, u_scale, u_sum, u_xrot);
  }
}

// General per-pair input preparation (handles arbitrary rot_in in [64, 4096] and whole-vector A8).
// Grid: (num_groups, pair_splits) to parallelize across active pairs during prefill.
__global__ void FitqMoePreparePerPairKernel(
    std::uint32_t experts, std::uint32_t num_groups, std::uint64_t k, std::uint32_t rot_in,
    const std::uint32_t* __restrict__ shared_in_signs, std::uint32_t a8_block_size,
    bool global_use_a8, const FitqExpertDesc* __restrict__ descs,
    const std::uint32_t* __restrict__ active_experts,
    const std::uint32_t* __restrict__ group_offsets, const std::int32_t* __restrict__ row_indices,
    const float* __restrict__ x, std::uint64_t x_rows, std::uint64_t x_stride,
    std::int8_t* __restrict__ a_s8, float* __restrict__ a_scale, std::int32_t* __restrict__ a_sum,
    float* __restrict__ x_rot) {
  extern __shared__ __align__(16) float smem[];  // [max(rot_in, a8_block_size)]
  __shared__ float smax[32];
  __shared__ std::int32_t ssum[32];

  const std::uint32_t g = blockIdx.x;
  if (g >= num_groups) return;
  const std::uint32_t e = active_experts ? active_experts[g] : g;
  if (e >= experts) return;
  const std::uint32_t p_begin = group_offsets[g];
  const std::uint32_t p_end = group_offsets[g + 1U];
  if (p_begin >= p_end) return;

  const FitqExpertDesc desc = descs[e];
  const bool need_a8 = global_use_a8 && (desc.a16_only == 0U);
  const std::uint32_t* e_in_signs =
      desc.in_signs ? reinterpret_cast<const std::uint32_t*>(desc.in_signs) : shared_in_signs;
  const std::uint64_t n_blocks = a8_block_size > 0U ? (k / a8_block_size) : 1ULL;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t nwarps = blockDim.x >> 5U;

  for (std::uint32_t p = p_begin + blockIdx.y; p < p_end; p += gridDim.y) {
    const std::int32_t tok = row_indices[p];
    if (tok < 0 || static_cast<std::uint64_t>(tok) >= x_rows) continue;
    const float* src_row = x + static_cast<std::uint64_t>(tok) * x_stride;

    const bool need_xrot = (!need_a8 || a8_block_size == 0U) && (x_rot != nullptr);
    const std::uint32_t span = rot_in > 1U ? rot_in : (a8_block_size > 0U ? a8_block_size : 1U);
    if (rot_in > 1U) {
      if (need_a8 && a8_block_size == 0U && !need_xrot && rot_in >= 128U && rot_in == k) {
        for (std::uint32_t i = threadIdx.x; i < rot_in; i += blockDim.x) {
          smem[i] = src_row[i] * fitq_dev::LoadSign(e_in_signs, i);
        }
        __syncthreads();
        fitq_dev::HadamardPow2CtaFast(smem, rot_in, threadIdx.x, blockDim.x);
        float mx = 0.0F;
        for (std::uint32_t i = threadIdx.x; i < rot_in; i += blockDim.x) {
          mx = fmaxf(mx, fabsf(smem[i]));
        }
        mx = WarpReduceMaxMoe(mx);
        if (lane == 0U) smax[warp] = mx;
        __syncthreads();
        if (warp == 0U) {
          float v = lane < nwarps ? smax[lane] : 0.0F;
          v = WarpReduceMaxMoe(v);
          if (lane == 0U) smax[0] = fmaxf(1e-8F, v) * (1.0F / 127.0F);
        }
        __syncthreads();
        const float s_x = smax[0];
        const float inv_s = 1.0F / s_x;
        std::int32_t local_sum = 0;
        for (std::uint32_t i = threadIdx.x; i < rot_in; i += blockDim.x) {
          std::int32_t q = static_cast<std::int32_t>(rintf(smem[i] * inv_s));
          q = q < -127 ? -127 : (q > 127 ? 127 : q);
          a_s8[static_cast<std::uint64_t>(p) * k + i] = static_cast<std::int8_t>(q);
          local_sum += q;
        }
        local_sum = WarpReduceSumMoe(local_sum);
        if (lane == 0U) ssum[warp] = local_sum;
        __syncthreads();
        if (warp == 0U) {
          std::int32_t v = lane < nwarps ? ssum[lane] : 0;
          v = WarpReduceSumMoe(v);
          if (lane == 0U) {
            a_scale[p] = s_x;
            a_sum[p] = v;
          }
        }
        __syncthreads();
        continue;
      }
      const std::uint64_t n_rot_blks = k / rot_in;
      for (std::uint64_t rb = 0; rb < n_rot_blks; ++rb) {
        const std::uint64_t base = rb * rot_in;
        for (std::uint32_t i = threadIdx.x; i < rot_in; i += blockDim.x) {
          smem[i] = src_row[base + i] *
                    fitq_dev::LoadSign(e_in_signs, static_cast<std::uint32_t>(base + i));
        }
        __syncthreads();
        fitq_dev::HadamardPow2CtaFast(smem, rot_in, threadIdx.x, blockDim.x);
        if (need_xrot) {
          float* dst = x_rot + static_cast<std::uint64_t>(p) * k + base;
          for (std::uint32_t i = threadIdx.x; i < rot_in; i += blockDim.x) dst[i] = smem[i];
        }
        if (need_a8 && a8_block_size > 0U) {
          const std::uint32_t sub_blocks = rot_in / a8_block_size;
          for (std::uint32_t sb = warp; sb < sub_blocks; sb += nwarps) {
            const std::uint32_t off = sb * a8_block_size;
            float mx = 0.0F;
            for (std::uint32_t i = lane; i < a8_block_size; i += 32U) {
              mx = fmaxf(mx, fabsf(smem[off + i]));
            }
            mx = WarpReduceMaxMoe(mx);
            const float s_x = fmaxf(1e-8F, mx) * (1.0F / 127.0F);
            const float inv_s = 1.0F / s_x;
            std::int32_t local_sum = 0;
            const std::uint64_t g_base = base + off;
            for (std::uint32_t i = lane; i < a8_block_size; i += 32U) {
              std::int32_t q = static_cast<std::int32_t>(rintf(smem[off + i] * inv_s));
              q = q < -127 ? -127 : (q > 127 ? 127 : q);
              a_s8[static_cast<std::uint64_t>(p) * k + g_base + i] = static_cast<std::int8_t>(q);
              local_sum += q;
            }
            local_sum = WarpReduceSumMoe(local_sum);
            if (lane == 0U) {
              const std::uint64_t b_idx = g_base / a8_block_size;
              a_scale[static_cast<std::uint64_t>(p) * n_blocks + b_idx] = s_x;
              a_sum[static_cast<std::uint64_t>(p) * n_blocks + b_idx] = local_sum;
            }
          }
        }
        __syncthreads();
      }
    } else {
      if (need_xrot) {
        float* dst = x_rot + static_cast<std::uint64_t>(p) * k;
        for (std::uint64_t i = threadIdx.x; i < k; i += blockDim.x) dst[i] = src_row[i];
      }
      if (need_a8 && a8_block_size > 0U) {
        const std::uint64_t n_sub = k / a8_block_size;
        for (std::uint64_t b = 0; b < n_sub; ++b) {
          const std::uint64_t base = b * span;
          for (std::uint32_t i = threadIdx.x; i < a8_block_size; i += blockDim.x) {
            smem[i] = src_row[base + i];
          }
          __syncthreads();
          if (warp == 0U) {
            float mx = 0.0F;
            for (std::uint32_t i = lane; i < a8_block_size; i += 32U) {
              mx = fmaxf(mx, fabsf(smem[i]));
            }
            mx = WarpReduceMaxMoe(mx);
            const float s_x = fmaxf(1e-8F, mx) * (1.0F / 127.0F);
            const float inv_s = 1.0F / s_x;
            std::int32_t local_sum = 0;
            for (std::uint32_t i = lane; i < a8_block_size; i += 32U) {
              std::int32_t q = static_cast<std::int32_t>(rintf(smem[i] * inv_s));
              q = q < -127 ? -127 : (q > 127 ? 127 : q);
              a_s8[static_cast<std::uint64_t>(p) * k + base + i] = static_cast<std::int8_t>(q);
              local_sum += q;
            }
            local_sum = WarpReduceSumMoe(local_sum);
            if (lane == 0U) {
              a_scale[static_cast<std::uint64_t>(p) * n_blocks + b] = s_x;
              a_sum[static_cast<std::uint64_t>(p) * n_blocks + b] = local_sum;
            }
          }
          __syncthreads();
        }
      }
    }

    if (need_a8 && a8_block_size == 0U && x_rot != nullptr) {
      const float* xr = x_rot + static_cast<std::uint64_t>(p) * k;
      float mx = 0.0F;
      for (std::uint64_t i = threadIdx.x; i < k; i += blockDim.x) {
        mx = fmaxf(mx, fabsf(xr[i]));
      }
      mx = WarpReduceMaxMoe(mx);
      if (lane == 0U) smax[warp] = mx;
      __syncthreads();
      if (warp == 0U) {
        float v = lane < nwarps ? smax[lane] : 0.0F;
        v = WarpReduceMaxMoe(v);
        if (lane == 0U) smax[0] = fmaxf(1e-8F, v) * (1.0F / 127.0F);
      }
      __syncthreads();
      const float s_x = smax[0];
      const float inv_s = 1.0F / s_x;
      std::int32_t local_sum = 0;
      for (std::uint64_t i = threadIdx.x; i < k; i += blockDim.x) {
        std::int32_t q = static_cast<std::int32_t>(rintf(xr[i] * inv_s));
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        a_s8[static_cast<std::uint64_t>(p) * k + i] = static_cast<std::int8_t>(q);
        local_sum += q;
      }
      local_sum = WarpReduceSumMoe(local_sum);
      if (lane == 0U) ssum[warp] = local_sum;
      __syncthreads();
      if (warp == 0U) {
        std::int32_t v = lane < nwarps ? ssum[lane] : 0;
        v = WarpReduceSumMoe(v);
        if (lane == 0U) {
          a_scale[p] = s_x;
          a_sum[p] = v;
        }
      }
      __syncthreads();
    }
  }
}

// Computes one [m_count <= 32, bn] MMA tile for an expert's A8 matrix into `s_epi`.
// Warps share only the epilogue. Each warp decodes one B fragment per K step
// and reuses it across its m16n8k32 operations.
template <std::uint8_t kCodeId, unsigned kTiles>
__device__ __forceinline__ void ExpertMmaA8Tile(
    const std::uint32_t* streams, bool input_major, const void* s_row, bool scale_is_f32,
    float unit, std::uint64_t n, std::uint64_t k, std::uint64_t n_base, std::uint32_t bn,
    std::uint32_t a8_block_size, const std::int8_t* a_s8, const float* a_scale,
    const std::int32_t* a_sum, const std::int32_t* row_indices, std::uint64_t x_rows,
    bool indexed_by_pair, std::uint32_t p_mbase, std::uint32_t m_count, std::int8_t s_b[128][32],
    float* s_epi) {
  constexpr bool plain = fitq_dev::kCodes[kCodeId].family == fitq_dev::Family::kPlain8;
  constexpr float bias_c = plain ? 0.0F : fitq_dev::BiasC<kCodeId>();
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t gid = lane >> 2U;
  const std::uint32_t tid_in_g = lane & 3U;
  const std::uint64_t n_blocks = a8_block_size > 0U ? (k / a8_block_size) : 1ULL;
  const std::uint64_t blk_k = a8_block_size > 0U ? a8_block_size : k;

  // Reuse s_b[warp << 4][0..31] (512 B per warp >= 96 * 4 = 384 B) for warp-local tile words.
  auto* s_tw_warp = reinterpret_cast<std::uint32_t*>(&s_b[warp << 4U][0]);

  const auto load_act_row = [&](std::uint32_t r) -> std::int64_t {
    if (r >= m_count) return -1;
    const std::uint32_t p = p_mbase + r;
    const std::int32_t tok = row_indices[p];
    if (tok < 0 || static_cast<std::uint64_t>(tok) >= x_rows) return -1;
    return indexed_by_pair ? static_cast<std::int64_t>(p) : static_cast<std::int64_t>(tok);
  };
  std::int64_t act[kTiles][2];
#pragma unroll
  for (unsigned mt = 0; mt < kTiles; ++mt) {
    act[mt][0] = load_act_row(16U * mt + gid);
    act[mt][1] = load_act_row(16U * mt + gid + 8U);
  }
  float y_acc[kTiles][2][4] = {};
  for (std::uint64_t b = 0; b < n_blocks; ++b) {
    const std::uint64_t k_blk_start = b * blk_k;
    std::int32_t acc[kTiles][2][4] = {};
    for (std::uint64_t k_off = 0; k_off < blk_k; k_off += 32ULL) {
      const std::uint64_t gk = k_blk_start + k_off;
      const std::uint64_t c0 = gk + (tid_in_g << 2U);
      const std::uint64_t c1 = c0 + 16ULL;
      std::uint32_t b_frag[2][2] = {};
      fitq_dev::LoadMmaB<kCodeId>(streams, input_major, n, k, n_base + (warp << 4U), gk, s_tw_warp,
                                  b_frag);
#pragma unroll
      for (unsigned mt = 0; mt < kTiles; ++mt) {
        if (16U * mt >= m_count) continue;
        std::uint32_t a_frag[4];
        a_frag[0] = (act[mt][0] >= 0) ? __ldg(reinterpret_cast<const std::uint32_t*>(
                                            a_s8 + static_cast<std::uint64_t>(act[mt][0]) * k + c0))
                                      : 0U;
        a_frag[1] = (act[mt][1] >= 0) ? __ldg(reinterpret_cast<const std::uint32_t*>(
                                            a_s8 + static_cast<std::uint64_t>(act[mt][1]) * k + c0))
                                      : 0U;
        a_frag[2] = (act[mt][0] >= 0) ? __ldg(reinterpret_cast<const std::uint32_t*>(
                                            a_s8 + static_cast<std::uint64_t>(act[mt][0]) * k + c1))
                                      : 0U;
        a_frag[3] = (act[mt][1] >= 0) ? __ldg(reinterpret_cast<const std::uint32_t*>(
                                            a_s8 + static_cast<std::uint64_t>(act[mt][1]) * k + c1))
                                      : 0U;

#pragma unroll
        for (std::uint32_t nt8 = 0; nt8 < 2U; ++nt8) {
          fitq_dev::MmaM16N8K32S8(acc[mt][nt8], a_frag, b_frag[nt8], acc[mt][nt8]);
        }
      }
    }
#pragma unroll
    for (unsigned mt = 0; mt < kTiles; ++mt) {
      const float sx0 =
          act[mt][0] >= 0 ? a_scale[static_cast<std::uint64_t>(act[mt][0]) * n_blocks + b] : 0.0F;
      const float sx1 =
          act[mt][1] >= 0 ? a_scale[static_cast<std::uint64_t>(act[mt][1]) * n_blocks + b] : 0.0F;
      const float sa0 =
          act[mt][0] >= 0
              ? static_cast<float>(a_sum[static_cast<std::uint64_t>(act[mt][0]) * n_blocks + b])
              : 0.0F;
      const float sa1 =
          act[mt][1] >= 0
              ? static_cast<float>(a_sum[static_cast<std::uint64_t>(act[mt][1]) * n_blocks + b])
              : 0.0F;
#pragma unroll
      for (std::uint32_t nt8 = 0; nt8 < 2U; ++nt8) {
        y_acc[mt][nt8][0] =
            __fadd_rn(y_acc[mt][nt8][0],
                      __fmul_rn(sx0, __fmaf_rn(bias_c, sa0, static_cast<float>(acc[mt][nt8][0]))));
        y_acc[mt][nt8][1] =
            __fadd_rn(y_acc[mt][nt8][1],
                      __fmul_rn(sx0, __fmaf_rn(bias_c, sa0, static_cast<float>(acc[mt][nt8][1]))));
        y_acc[mt][nt8][2] =
            __fadd_rn(y_acc[mt][nt8][2],
                      __fmul_rn(sx1, __fmaf_rn(bias_c, sa1, static_cast<float>(acc[mt][nt8][2]))));
        y_acc[mt][nt8][3] =
            __fadd_rn(y_acc[mt][nt8][3],
                      __fmul_rn(sx1, __fmaf_rn(bias_c, sa1, static_cast<float>(acc[mt][nt8][3]))));
      }
    }
  }

#pragma unroll
  for (std::uint32_t nt8 = 0; nt8 < 2U; ++nt8) {
    const std::uint32_t ln0 = (warp << 4U) + (nt8 << 3U) + (tid_in_g << 1U);
    const std::uint32_t ln1 = ln0 + 1U;
    const float ws0 =
        n_base + ln0 < n ? unit * fitq_dev::LoadRowScale(
                                      s_row, static_cast<std::uint32_t>(n_base + ln0), scale_is_f32)
                         : 0.0F;
    const float ws1 =
        n_base + ln1 < n ? unit * fitq_dev::LoadRowScale(
                                      s_row, static_cast<std::uint32_t>(n_base + ln1), scale_is_f32)
                         : 0.0F;
#pragma unroll
    for (unsigned mt = 0; mt < kTiles; ++mt) {
      auto* tile = s_epi + 16U * mt * fitq_dev::MmaPitch(bn);
      tile[gid * fitq_dev::MmaPitch(bn) + ln0] = __fmul_rn(y_acc[mt][nt8][0], ws0);
      tile[gid * fitq_dev::MmaPitch(bn) + ln1] = __fmul_rn(y_acc[mt][nt8][1], ws1);
      tile[(gid + 8U) * fitq_dev::MmaPitch(bn) + ln0] = __fmul_rn(y_acc[mt][nt8][2], ws0);
      tile[(gid + 8U) * fitq_dev::MmaPitch(bn) + ln1] = __fmul_rn(y_acc[mt][nt8][3], ws1);
    }
  }
}

template <std::uint8_t kCodeId>
__device__ __forceinline__ float DotExpertA8Tile(const std::uint32_t* streams, bool input_major,
                                                 std::uint64_t nt, std::uint64_t kt,
                                                 std::uint64_t n_tile, std::uint32_t r_in_tile,
                                                 std::uint32_t c_half, std::uint32_t a8_block_size,
                                                 const std::int8_t* x_s8, const float* x_scale,
                                                 const std::int32_t* x_sum,
                                                 std::uint32_t* s_tw_warp) {
  constexpr fitq_dev::CodeMeta m_info = fitq_dev::kCodes[kCodeId];
  constexpr std::uint32_t kW = m_info.words_per_tile;
  constexpr float bias_c = fitq_dev::BiasC<kCodeId>();
  const std::uint64_t kt_per_blk = a8_block_size > 0U ? (a8_block_size >> 4U) : kt;
  const std::uint32_t t0 = (r_in_tile << 2U) | (c_half << 1U);
  const std::uint32_t t1 = t0 | 1U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint64_t tile_step = input_major ? (nt * kW) : kW;
  const std::uint32_t* tw = streams + (input_major ? n_tile : (n_tile * kt)) * kW;

  // Double-buffer in s_tw_warp[0..47] / [48..95] (reuses CTA s_b slice — zero extra SMEM!).
  if (lane < kW) s_tw_warp[lane] = __ldg(tw + lane);
  if constexpr (kW > 32U) {
    if (lane + 32U < kW) s_tw_warp[lane + 32U] = __ldg(tw + lane + 32U);
  }
  __syncwarp();

  std::uint32_t cur = 0U;
  float y_acc = 0.0F;
  std::int32_t acc = 0;
  std::uint64_t blk = 0;
  std::uint64_t kt_in_blk = 0;

  for (std::uint64_t kt_i = 0; kt_i < kt; ++kt_i) {
    std::uint32_t p0 = 0U, p1 = 0U;
    if (kt_i + 1ULL < kt) {
      const std::uint32_t* tw_next = tw + tile_step;
      if (lane < kW) p0 = __ldg(tw_next + lane);
      if constexpr (kW > 32U) {
        if (lane + 32U < kW) p1 = __ldg(tw_next + lane + 32U);
      }
    }
    const std::uint32_t* stw = s_tw_warp + cur * 48U;
    const std::int32_t w0 = fitq_dev::U8x4ToS8x4(fitq_dev::DecodeTileStepU8x4<kCodeId>(stw, t0));
    const std::int32_t w1 = fitq_dev::U8x4ToS8x4(fitq_dev::DecodeTileStepU8x4<kCodeId>(stw, t1));
    const std::int8_t* xp = x_s8 + (kt_i << 4U) + (c_half << 3U);
    acc = __dp4a(w0, *reinterpret_cast<const int*>(xp), acc);
    acc = __dp4a(w1, *reinterpret_cast<const int*>(xp + 4), acc);
    ++kt_in_blk;
    if (kt_in_blk == kt_per_blk) {
      const std::int32_t total = acc + __shfl_xor_sync(0xFFFFFFFFU, acc, 1);
      if (c_half == 0U) {
        y_acc = __fadd_rn(y_acc,
                          __fmul_rn(x_scale[blk], __fmaf_rn(bias_c, static_cast<float>(x_sum[blk]),
                                                            static_cast<float>(total))));
      }
      acc = 0;
      kt_in_blk = 0;
      ++blk;
    }
    if (kt_i + 1ULL < kt) {
      cur ^= 1U;
      std::uint32_t* dst = s_tw_warp + cur * 48U;
      if (lane < kW) dst[lane] = p0;
      if constexpr (kW > 32U) {
        if (lane + 32U < kW) dst[lane + 32U] = p1;
      }
      __syncwarp();
      tw += tile_step;
    }
  }
  // Ensure all lanes finish reading s_tw_warp before caller reuses it on the next pair.
  __syncwarp();
  return y_acc;
}

template <std::uint8_t kCodeId>
__device__ __forceinline__ void DotExpertA16BatchTile(
    const std::uint32_t* streams, bool input_major, std::uint64_t nt, std::uint64_t kt,
    std::uint64_t n_tile, std::uint32_t r_in_tile, std::uint32_t c_half, float w_scale,
    const float* x_rot, std::uint64_t k, const std::int32_t* row_indices, std::uint64_t x_rows,
    bool indexed_by_pair, std::uint32_t p_mbase, std::uint32_t m_count, float acc[kMoeVecBatch]) {
  constexpr fitq_dev::CodeMeta m_info = fitq_dev::kCodes[kCodeId];
  constexpr float centre = static_cast<float>(m_info.centre_256) * (1.0F / 256.0F);
  const std::uint32_t t0 = (r_in_tile << 2U) | (c_half << 1U);
  const std::uint32_t t1 = t0 | 1U;
#pragma unroll
  for (std::uint32_t mi = 0; mi < kMoeVecBatch; ++mi) acc[mi] = 0.0F;
  for (std::uint64_t kt_i = 0; kt_i < kt; ++kt_i) {
    const std::uint64_t tile_idx = input_major ? (kt_i * nt + n_tile) : (n_tile * kt + kt_i);
    const std::uint32_t* tw = streams + tile_idx * m_info.words_per_tile;
    const std::uint32_t u0 = fitq_dev::DecodeTileStepU8x4<kCodeId>(tw, t0);
    const std::uint32_t u1 = fitq_dev::DecodeTileStepU8x4<kCodeId>(tw, t1);
    float wv[8];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      wv[v] = (static_cast<float>((u0 >> (8 * v)) & 0xFFU) - centre) * w_scale;
      wv[v + 4] = (static_cast<float>((u1 >> (8 * v)) & 0xFFU) - centre) * w_scale;
    }
    const std::uint64_t k_off = (kt_i << 4U) + (c_half << 3U);
#pragma unroll
    for (std::uint32_t mi = 0; mi < kMoeVecBatch; ++mi) {
      if (mi < m_count) {
        const std::uint32_t p = p_mbase + mi;
        const std::int32_t tok = row_indices[p];
        if (tok >= 0 && static_cast<std::uint64_t>(tok) < x_rows) {
          const std::uint64_t ar =
              indexed_by_pair ? static_cast<std::uint64_t>(p) : static_cast<std::uint64_t>(tok);
          const float* xp = x_rot + ar * k + k_off;
#pragma unroll
          for (int v = 0; v < 8; ++v) acc[mi] = fmaf(wv[v], xp[v], acc[mi]);
        }
      }
    }
  }
#pragma unroll
  for (std::uint32_t mi = 0; mi < kMoeVecBatch; ++mi) {
    if (mi < m_count) acc[mi] += __shfl_xor_sync(0xFFFFFFFFU, acc[mi], 1);
  }
}

// Coalesced 1-warp-per-row plain8 expert projection into s_epi[0..m_count-1][0..bn-1] or y.
__device__ __forceinline__ void ComputeExpertPlain8(
    const FitqExpertDesc& desc, std::uint64_t n, std::uint64_t k, std::uint64_t n_base,
    std::uint32_t bn, bool expert_a8, std::uint32_t a8_block_size, const std::int8_t* a_s8,
    const float* a_scale, const float* x_rot, const std::int32_t* row_indices, std::uint64_t x_rows,
    bool indexed_by_pair, std::uint32_t p_mbase, std::uint32_t m_count, float* s_epi) {
  const auto* u8 = reinterpret_cast<const std::uint8_t*>(desc.streams);
  const bool scale_is_f32 = desc.scale_is_f32 != 0U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t nwarps = blockDim.x >> 5U;
  const std::uint64_t n_blocks = a8_block_size > 0U ? (k / a8_block_size) : 1ULL;
  const std::uint64_t blk_k = a8_block_size > 0U ? a8_block_size : k;
  const bool vec16 = expert_a8 && (blk_k % 16ULL == 0ULL) && (k % 16ULL == 0ULL) &&
                     ((reinterpret_cast<std::uintptr_t>(u8) & 15U) == 0U) &&
                     ((reinterpret_cast<std::uintptr_t>(a_s8) & 15U) == 0U);

  for (std::uint32_t ln = warp; ln < bn; ln += nwarps) {
    const std::uint64_t n_idx = n_base + ln;
    if (n_idx >= n) continue;
    const float w_scale =
        desc.unit *
        fitq_dev::LoadRowScale(desc.s_row, static_cast<std::uint32_t>(n_idx), scale_is_f32);
    if (expert_a8) {
      float y_acc[16] = {};
      for (std::uint64_t b = 0; b < n_blocks; ++b) {
        const std::uint64_t k0 = b * blk_k;
        std::int32_t acc[16] = {};
        const std::uint8_t* wrow = u8 + n_idx * k + k0;
        if (vec16) {
          for (std::uint64_t j = static_cast<std::uint64_t>(lane) * 16ULL; j < blk_k; j += 512ULL) {
            const uint4 w4 = *reinterpret_cast<const uint4*>(wrow + j);
            const std::int32_t ws0 = fitq_dev::U8x4ToS8x4(w4.x);
            const std::int32_t ws1 = fitq_dev::U8x4ToS8x4(w4.y);
            const std::int32_t ws2 = fitq_dev::U8x4ToS8x4(w4.z);
            const std::int32_t ws3 = fitq_dev::U8x4ToS8x4(w4.w);
            for (std::uint32_t mi = 0; mi < m_count; ++mi) {
              const std::uint32_t p = p_mbase + mi;
              const std::int32_t tok = row_indices[p];
              if (tok >= 0 && static_cast<std::uint64_t>(tok) < x_rows) {
                const std::uint64_t ar = indexed_by_pair ? static_cast<std::uint64_t>(p)
                                                         : static_cast<std::uint64_t>(tok);
                const int4 x4 = *reinterpret_cast<const int4*>(a_s8 + ar * k + k0 + j);
                acc[mi] = __dp4a(ws0, x4.x, acc[mi]);
                acc[mi] = __dp4a(ws1, x4.y, acc[mi]);
                acc[mi] = __dp4a(ws2, x4.z, acc[mi]);
                acc[mi] = __dp4a(ws3, x4.w, acc[mi]);
              }
            }
          }
        } else {
          for (std::uint64_t j = static_cast<std::uint64_t>(lane) * 4ULL; j < blk_k; j += 128ULL) {
            const std::int32_t ws =
                fitq_dev::U8x4ToS8x4(*reinterpret_cast<const std::uint32_t*>(wrow + j));
            for (std::uint32_t mi = 0; mi < m_count; ++mi) {
              const std::uint32_t p = p_mbase + mi;
              const std::int32_t tok = row_indices[p];
              if (tok >= 0 && static_cast<std::uint64_t>(tok) < x_rows) {
                const std::uint64_t ar = indexed_by_pair ? static_cast<std::uint64_t>(p)
                                                         : static_cast<std::uint64_t>(tok);
                acc[mi] =
                    __dp4a(ws, *reinterpret_cast<const int*>(a_s8 + ar * k + k0 + j), acc[mi]);
              }
            }
          }
        }
        for (std::uint32_t mi = 0; mi < m_count; ++mi) {
          const std::int32_t total = WarpReduceSumMoe(acc[mi]);
          if (lane == 0U) {
            const std::uint32_t p = p_mbase + mi;
            const std::int32_t tok = row_indices[p];
            if (tok >= 0 && static_cast<std::uint64_t>(tok) < x_rows) {
              const std::uint64_t ar =
                  indexed_by_pair ? static_cast<std::uint64_t>(p) : static_cast<std::uint64_t>(tok);
              y_acc[mi] = __fadd_rn(
                  y_acc[mi], __fmul_rn(a_scale[ar * n_blocks + b], static_cast<float>(total)));
            }
          }
        }
      }
      if (lane == 0U) {
        for (std::uint32_t mi = 0; mi < m_count; ++mi) {
          s_epi[mi * fitq_dev::MmaPitch(bn) + ln] = __fmul_rn(y_acc[mi], w_scale);
        }
      }
    } else {
      float acc[16] = {};
      const std::uint8_t* wrow = u8 + n_idx * k;
      for (std::uint64_t j = static_cast<std::uint64_t>(lane) * 4ULL; j < k; j += 128ULL) {
        float wv[4];
#pragma unroll
        for (int v = 0; v < 4; ++v) wv[v] = (static_cast<float>(wrow[j + v]) - 128.0F) * w_scale;
        for (std::uint32_t mi = 0; mi < m_count; ++mi) {
          const std::uint32_t p = p_mbase + mi;
          const std::int32_t tok = row_indices[p];
          if (tok >= 0 && static_cast<std::uint64_t>(tok) < x_rows) {
            const std::uint64_t ar =
                indexed_by_pair ? static_cast<std::uint64_t>(p) : static_cast<std::uint64_t>(tok);
            const float* xrow = x_rot + ar * k + j;
#pragma unroll
            for (int v = 0; v < 4; ++v) acc[mi] = fmaf(wv[v], xrow[v], acc[mi]);
          }
        }
      }
      for (std::uint32_t mi = 0; mi < m_count; ++mi) {
        const float total = WarpReduceSumMoeF32(acc[mi]);
        if (lane == 0U) s_epi[mi * fitq_dev::MmaPitch(bn) + ln] = total;
      }
    }
  }
}

// Compute one [m_count <= 32, bn] chunk of an expert projection into `s_epi` using:
//   - fast double-buffered __dp4a when m_count == 1
//   - m16n8k32.s8 Tensor Core MMA when m_count >= 2 and can_int8_mma
//   - batched A16 GEMV otherwise.
template <unsigned kTiles>
__device__ __forceinline__ void ComputeExpertTileToSmem(
    const FitqExpertDesc& desc, std::uint64_t n, std::uint64_t k, std::uint64_t n_base,
    std::uint32_t bn, bool expert_a8, bool can_int8_mma, std::uint32_t a8_block_size,
    const std::int8_t* a_s8, const float* a_scale, const std::int32_t* a_sum, const float* x_rot,
    const std::int32_t* row_indices, std::uint64_t x_rows, bool indexed_by_pair,
    std::uint32_t p_mbase, std::uint32_t m_count, std::int8_t s_b[128][32], float* s_epi) {
  if (desc.code == static_cast<std::uint8_t>(format::FitqCode::kPlain8)) {
    if (kTiles == 2U || (expert_a8 && can_int8_mma && m_count >= 2U)) {
      const auto plain_mma = [&]<unsigned tiles>() {
        ExpertMmaA8Tile<static_cast<std::uint8_t>(format::FitqCode::kPlain8), tiles>(
            static_cast<const std::uint32_t*>(desc.streams), false, desc.s_row,
            desc.scale_is_f32 != 0U, desc.unit, n, k, n_base, bn, a8_block_size, a_s8, a_scale,
            a_sum, row_indices, x_rows, indexed_by_pair, p_mbase, m_count, s_b, s_epi);
      };
      if (m_count <= 16U)
        plain_mma.template operator()<1U>();
      else
        plain_mma.template operator()<kTiles>();
      return;
    }
    ComputeExpertPlain8(desc, n, k, n_base, bn, expert_a8, a8_block_size, a_s8, a_scale, x_rot,
                        row_indices, x_rows, indexed_by_pair, p_mbase, m_count, s_epi);
    return;
  }
  const auto* streams = reinterpret_cast<const std::uint32_t*>(desc.streams);
  const bool scale_is_f32 = desc.scale_is_f32 != 0U;
  const bool input_major = desc.input_major != 0U;
  const std::uint64_t nt = n >> 4U;
  const std::uint64_t kt = k >> 4U;
  const std::uint64_t n_blocks = a8_block_size > 0U ? (k / a8_block_size) : 1ULL;

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t r_in_tile = lane >> 1U;
  const std::uint32_t c_half = lane & 1U;
  const std::uint64_t n_tile = (n_base >> 4U) + warp;
  const std::uint32_t local_n = (warp << 4U) + r_in_tile;
  const std::uint64_t n_idx = n_base + local_n;
  const bool row_valid = n_idx < n;
  const float w_scale =
      row_valid ? (desc.unit * fitq_dev::LoadRowScale(desc.s_row, static_cast<std::uint32_t>(n_idx),
                                                      scale_is_f32))
                : 0.0F;

  if (kTiles == 2U || (expert_a8 && can_int8_mma && m_count >= 2U)) {
    fitq_dev::DispatchFitqTrellisCodeDev(desc.code, [&](auto code_tag) {
      ExpertMmaA8Tile<decltype(code_tag)::value, kTiles>(
          streams, input_major, desc.s_row, scale_is_f32, desc.unit, n, k, n_base, bn,
          a8_block_size, a_s8, a_scale, a_sum, row_indices, x_rows, indexed_by_pair, p_mbase,
          m_count, s_b, s_epi);
    });
    return;
  }

  if (expert_a8 && m_count == 1U) {
    const std::uint32_t p = p_mbase;
    const std::int32_t tok = row_indices[p];
    float out_val = 0.0F;
    if (tok >= 0 && static_cast<std::uint64_t>(tok) < x_rows) {
      const std::uint64_t act_row =
          indexed_by_pair ? static_cast<std::uint64_t>(p) : static_cast<std::uint64_t>(tok);
      // Reuse s_b[warp << 4][0..31] (512 B per warp >= 2 * 48 * 4 = 384 B) for double-buffered
      // tiles.
      auto* s_tw_warp = reinterpret_cast<std::uint32_t*>(&s_b[warp << 4U][0]);
      if ((n_base + (warp << 4U)) < n) {
        float y_acc = 0.0F;
        fitq_dev::DispatchFitqTrellisCodeDev(desc.code, [&](auto code_tag) {
          y_acc = DotExpertA8Tile<decltype(code_tag)::value>(
              streams, input_major, nt, kt, n_tile, r_in_tile, c_half, a8_block_size,
              a_s8 + act_row * k, a_scale + act_row * n_blocks, a_sum + act_row * n_blocks,
              s_tw_warp);
        });
        out_val = __fmul_rn(y_acc, w_scale);
      }
    }
    if (c_half == 0U && row_valid) s_epi[local_n] = out_val;
    return;
  }

  // Fallback for multi-pair non-MMA A8 or A16: batch up to kMoeVecBatch pairs per weight decode.
  if (expert_a8) {
    for (std::uint32_t off = 0; off < m_count; ++off) {
      const std::uint32_t p = p_mbase + off;
      const std::int32_t tok = row_indices[p];
      float out_val = 0.0F;
      if (tok >= 0 && static_cast<std::uint64_t>(tok) < x_rows && (n_base + (warp << 4U)) < n) {
        const std::uint64_t act_row =
            indexed_by_pair ? static_cast<std::uint64_t>(p) : static_cast<std::uint64_t>(tok);
        auto* s_tw_warp = reinterpret_cast<std::uint32_t*>(&s_b[warp << 4U][0]);
        float y_acc = 0.0F;
        fitq_dev::DispatchFitqTrellisCodeDev(desc.code, [&](auto code_tag) {
          y_acc = DotExpertA8Tile<decltype(code_tag)::value>(
              streams, input_major, nt, kt, n_tile, r_in_tile, c_half, a8_block_size,
              a_s8 + act_row * k, a_scale + act_row * n_blocks, a_sum + act_row * n_blocks,
              s_tw_warp);
        });
        out_val = __fmul_rn(y_acc, w_scale);
      }
      if (c_half == 0U && row_valid) s_epi[off * fitq_dev::MmaPitch(bn) + local_n] = out_val;
    }
  } else {
    for (std::uint32_t off = 0; off < m_count; off += kMoeVecBatch) {
      const std::uint32_t chunk = min(kMoeVecBatch, m_count - off);
      float acc[kMoeVecBatch] = {};
      if (row_valid) {
        fitq_dev::DispatchFitqTrellisCodeDev(desc.code, [&](auto code_tag) {
          DotExpertA16BatchTile<decltype(code_tag)::value>(
              streams, input_major, nt, kt, n_tile, r_in_tile, c_half, w_scale, x_rot, k,
              row_indices, x_rows, indexed_by_pair, p_mbase + off, chunk, acc);
        });
      } else {
        for (std::uint32_t mi = 0; mi < chunk; ++mi) (void)__shfl_xor_sync(0xFFFFFFFFU, 0.0F, 1);
      }
      if (c_half == 0U && row_valid) {
        for (std::uint32_t mi = 0; mi < chunk; ++mi) {
          s_epi[(off + mi) * fitq_dev::MmaPitch(bn) + local_n] = acc[mi];
        }
      }
    }
  }
}

// Partition each expert's row tiles across grid.z so a popular expert
// cannot serialize a long prompt on just one CTA per column tile.
template <unsigned kTiles>
__global__ void __launch_bounds__(256, 2) FitqMoeGroupedKernel(
    std::uint32_t experts, std::uint32_t num_groups, std::uint64_t n, std::uint64_t k,
    std::uint32_t rot_out, const std::uint32_t* __restrict__ shared_out_signs,
    const FitqExpertDesc* __restrict__ descs, const std::uint32_t* __restrict__ active_experts,
    const std::uint32_t* __restrict__ group_offsets, const std::int32_t* __restrict__ row_indices,
    const std::int32_t* __restrict__ pair_out, std::uint64_t x_rows, bool use_a8,
    bool allow_int8_mma, bool indexed_by_pair, std::uint32_t a8_block_size,
    const std::int8_t* __restrict__ a_s8, const float* __restrict__ a_scale,
    const std::int32_t* __restrict__ a_sum, const float* __restrict__ x_rot, float* __restrict__ y,
    std::uint64_t y_stride) {
  __shared__ __align__(16) std::int8_t s_b[128][32];
  constexpr unsigned kRows = 16U * kTiles;
  extern __shared__ __align__(16) float s_epi[];  // [kRows][MmaPitch(bn)]

  const std::uint32_t g = blockIdx.y;
  if (g >= num_groups) return;
  const std::uint32_t e = active_experts ? active_experts[g] : g;
  if (e >= experts) return;
  const std::uint32_t p_begin = group_offsets[g];
  const std::uint32_t p_end = group_offsets[g + 1U];
  if (p_begin >= p_end) return;

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t nwarps = blockDim.x >> 5U;
  const std::uint32_t bn = nwarps << 4U;  // 128 for 8 warps, 64 for 4 warps
  const std::uint64_t n_base = static_cast<std::uint64_t>(blockIdx.x) * bn;
  if (n_base >= n) return;

  const FitqExpertDesc desc = descs[e];
  const bool expert_a8 = use_a8 && (desc.a16_only == 0U);
  if (!expert_a8 && x_rot == nullptr) __trap();
  const std::uint32_t* out_signs =
      desc.out_signs ? reinterpret_cast<const std::uint32_t*>(desc.out_signs) : shared_out_signs;

  const bool can_mma = allow_int8_mma && (k % 32ULL == 0ULL) &&
                       ((a8_block_size == 0U) || (a8_block_size % 32U == 0U));
  const std::uint32_t p_count = p_end - p_begin;

  for (std::uint64_t m_off = blockIdx.z * kRows; m_off < p_count; m_off += gridDim.z * kRows) {
    const std::uint32_t m_count = min(kRows, p_count - static_cast<unsigned>(m_off));
    const std::uint32_t p_mbase = p_begin + static_cast<unsigned>(m_off);

    ComputeExpertTileToSmem<kTiles>(desc, n, k, n_base, bn, expert_a8, can_mma, a8_block_size, a_s8,
                                    a_scale, a_sum, x_rot, row_indices, x_rows, indexed_by_pair,
                                    p_mbase, m_count, s_b, s_epi);
    __syncthreads();

    if (rot_out <= 1U) {
      for (std::uint32_t mr = 0; mr < m_count; ++mr) {
        const std::uint32_t p = p_mbase + mr;
        const std::uint64_t out_row =
            pair_out ? static_cast<std::uint64_t>(pair_out[p]) : static_cast<std::uint64_t>(p);
        for (std::uint32_t ln = threadIdx.x; ln < bn; ln += blockDim.x) {
          if (n_base + ln < n)
            y[out_row * y_stride + n_base + ln] = s_epi[mr * fitq_dev::MmaPitch(bn) + ln];
        }
      }
    } else if (rot_out == 128U && bn == 128U) {
      for (std::uint32_t mr = warp; mr < m_count; mr += nwarps) {
        const std::uint32_t p = p_mbase + mr;
        const std::uint64_t out_row =
            pair_out ? static_cast<std::uint64_t>(pair_out[p]) : static_cast<std::uint64_t>(p);
        fitq_dev::ApplyRotOutWarp128(s_epi + mr * fitq_dev::MmaPitch(bn), n_base, out_signs,
                                     y + out_row * y_stride);
      }
    } else if (rot_out == 64U && bn == 64U) {
      for (std::uint32_t mr = warp; mr < m_count; mr += nwarps) {
        const std::uint32_t p = p_mbase + mr;
        const std::uint64_t out_row =
            pair_out ? static_cast<std::uint64_t>(pair_out[p]) : static_cast<std::uint64_t>(p);
        fitq_dev::ApplyRotOutWarp64(s_epi + mr * fitq_dev::MmaPitch(bn), n_base, out_signs,
                                    y + out_row * y_stride);
      }
    } else {
      for (std::uint32_t mr = 0; mr < m_count; ++mr) {
        const std::uint32_t p = p_mbase + mr;
        const std::uint64_t out_row =
            pair_out ? static_cast<std::uint64_t>(pair_out[p]) : static_cast<std::uint64_t>(p);
        fitq_dev::ApplyRotOutEpilogueRow(s_epi + mr * fitq_dev::MmaPitch(bn), bn, n_base, n,
                                         rot_out, out_signs, y + out_row * y_stride);
        if (mr + 1U < m_count) __syncthreads();
      }
    }
    if (m_off + gridDim.z * kRows < p_count) __syncthreads();
  }
}

// Fused gate + up + R_out^{-1} + GLU activation MoE kernel.
template <unsigned kTiles>
__global__ void __launch_bounds__(256, 2) FitqMoeGluGroupedKernel(
    std::uint32_t experts, std::uint32_t num_groups, std::uint64_t n, std::uint64_t k,
    std::uint32_t rot_out, std::uint8_t glu_kind, float glu_limit, float glu_up_limit,
    const std::uint32_t* __restrict__ shared_g_out_signs,
    const std::uint32_t* __restrict__ shared_u_out_signs,
    const FitqExpertDesc* __restrict__ g_descs, const FitqExpertDesc* __restrict__ u_descs,
    const std::uint32_t* __restrict__ active_experts,
    const std::uint32_t* __restrict__ group_offsets, const std::int32_t* __restrict__ row_indices,
    const std::int32_t* __restrict__ pair_out, std::uint64_t x_rows, bool use_a8,
    bool allow_int8_mma, bool indexed_by_pair, std::uint32_t a8_block_size,
    const std::int8_t* __restrict__ g_s8, const float* __restrict__ g_scale,
    const std::int32_t* __restrict__ g_sum, const float* __restrict__ g_xrot,
    const std::int8_t* __restrict__ u_s8, const float* __restrict__ u_scale,
    const std::int32_t* __restrict__ u_sum, const float* __restrict__ u_xrot, float* __restrict__ y,
    std::uint64_t y_stride) {
  __shared__ __align__(16) std::int8_t s_b[128][32];
  constexpr unsigned kRows = 16U * kTiles;
  extern __shared__ __align__(
      16) float s_epi[];  // s_g[kRows][MmaPitch(bn)], then s_u[kRows][MmaPitch(bn)]

  const std::uint32_t g = blockIdx.y;
  if (g >= num_groups) return;
  const std::uint32_t e = active_experts ? active_experts[g] : g;
  if (e >= experts) return;
  const std::uint32_t p_begin = group_offsets[g];
  const std::uint32_t p_end = group_offsets[g + 1U];
  if (p_begin >= p_end) return;

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t nwarps = blockDim.x >> 5U;
  const std::uint32_t bn = nwarps << 4U;
  const std::uint64_t n_base = static_cast<std::uint64_t>(blockIdx.x) * bn;
  if (n_base >= n) return;

  float* s_g = s_epi;
  float* s_u = s_epi + kRows * fitq_dev::MmaPitch(bn);

  const FitqExpertDesc gd = g_descs[e];
  const FitqExpertDesc ud = u_descs[e];
  const bool g_a8 = use_a8 && (gd.a16_only == 0U);
  const bool u_a8 = use_a8 && (ud.a16_only == 0U);
  if ((!g_a8 && g_xrot == nullptr) || (!u_a8 && u_xrot == nullptr)) __trap();

  const std::uint32_t* g_out_signs =
      gd.out_signs ? reinterpret_cast<const std::uint32_t*>(gd.out_signs) : shared_g_out_signs;
  const std::uint32_t* u_out_signs =
      ud.out_signs ? reinterpret_cast<const std::uint32_t*>(ud.out_signs) : shared_u_out_signs;

  const bool can_mma = allow_int8_mma && (k % 32ULL == 0ULL) &&
                       ((a8_block_size == 0U) || (a8_block_size % 32U == 0U));
  const std::uint32_t p_count = p_end - p_begin;

  for (std::uint64_t m_off = blockIdx.z * kRows; m_off < p_count; m_off += gridDim.z * kRows) {
    const std::uint32_t m_count = min(kRows, p_count - static_cast<unsigned>(m_off));
    const std::uint32_t p_mbase = p_begin + static_cast<unsigned>(m_off);

    // 1. Gate projection -> s_g
    ComputeExpertTileToSmem<kTiles>(gd, n, k, n_base, bn, g_a8, can_mma, a8_block_size, g_s8,
                                    g_scale, g_sum, g_xrot, row_indices, x_rows, indexed_by_pair,
                                    p_mbase, m_count, s_b, s_g);
    __syncthreads();

    // 2. Up projection -> s_u (reuses s_b)
    ComputeExpertTileToSmem<kTiles>(ud, n, k, n_base, bn, u_a8, can_mma, a8_block_size, u_s8,
                                    u_scale, u_sum, u_xrot, row_indices, x_rows, indexed_by_pair,
                                    p_mbase, m_count, s_b, s_u);
    __syncthreads();

    // 3. Fused R_out^{-1} + GLU -> single write to global y.
    if (rot_out <= 1U) {
      for (std::uint32_t mr = 0; mr < m_count; ++mr) {
        const std::uint32_t p = p_mbase + mr;
        const std::uint64_t out_row =
            pair_out ? static_cast<std::uint64_t>(pair_out[p]) : static_cast<std::uint64_t>(p);
        for (std::uint32_t ln = threadIdx.x; ln < bn; ln += blockDim.x) {
          if (n_base + ln < n) {
            y[out_row * y_stride + n_base + ln] = fitq_dev::ApplyFitqGlu(
                glu_kind, s_g[mr * fitq_dev::MmaPitch(bn) + ln],
                s_u[mr * fitq_dev::MmaPitch(bn) + ln], glu_limit, glu_up_limit);
          }
        }
      }
    } else if (rot_out == 128U && bn == 128U) {
      for (std::uint32_t mr = warp; mr < m_count; mr += nwarps) {
        const std::uint32_t p = p_mbase + mr;
        const std::uint64_t out_row =
            pair_out ? static_cast<std::uint64_t>(pair_out[p]) : static_cast<std::uint64_t>(p);
        float gv[4];
        float uv[4];
        fitq_dev::ApplyRotOutWarp128ToReg(s_g + mr * fitq_dev::MmaPitch(bn), n_base, g_out_signs,
                                          gv);
        fitq_dev::ApplyRotOutWarp128ToReg(s_u + mr * fitq_dev::MmaPitch(bn), n_base, u_out_signs,
                                          uv);
        const std::uint32_t c = lane << 2U;
        float* dst = y + out_row * y_stride + n_base + c;
        const float r0 = fitq_dev::ApplyFitqGlu(glu_kind, gv[0], uv[0], glu_limit, glu_up_limit);
        const float r1 = fitq_dev::ApplyFitqGlu(glu_kind, gv[1], uv[1], glu_limit, glu_up_limit);
        const float r2 = fitq_dev::ApplyFitqGlu(glu_kind, gv[2], uv[2], glu_limit, glu_up_limit);
        const float r3 = fitq_dev::ApplyFitqGlu(glu_kind, gv[3], uv[3], glu_limit, glu_up_limit);
        if ((reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U) {
          *reinterpret_cast<float4*>(dst) = make_float4(r0, r1, r2, r3);
        } else {
          dst[0] = r0;
          dst[1] = r1;
          dst[2] = r2;
          dst[3] = r3;
        }
      }
    } else if (rot_out == 64U && bn == 64U) {
      for (std::uint32_t mr = warp; mr < m_count; mr += nwarps) {
        const std::uint32_t p = p_mbase + mr;
        const std::uint64_t out_row =
            pair_out ? static_cast<std::uint64_t>(pair_out[p]) : static_cast<std::uint64_t>(p);
        float gv[2];
        float uv[2];
        fitq_dev::ApplyRotOutWarp64ToReg(s_g + mr * fitq_dev::MmaPitch(bn), n_base, g_out_signs,
                                         gv);
        fitq_dev::ApplyRotOutWarp64ToReg(s_u + mr * fitq_dev::MmaPitch(bn), n_base, u_out_signs,
                                         uv);
        const std::uint32_t c = lane << 1U;
        float* dst = y + out_row * y_stride + n_base + c;
        dst[0] = fitq_dev::ApplyFitqGlu(glu_kind, gv[0], uv[0], glu_limit, glu_up_limit);
        dst[1] = fitq_dev::ApplyFitqGlu(glu_kind, gv[1], uv[1], glu_limit, glu_up_limit);
      }
    } else {
      for (std::uint32_t mr = 0; mr < m_count; ++mr) {
        const std::uint32_t p = p_mbase + mr;
        const std::uint64_t out_row =
            pair_out ? static_cast<std::uint64_t>(pair_out[p]) : static_cast<std::uint64_t>(p);
        float* g_row = s_g + mr * fitq_dev::MmaPitch(bn);
        float* u_row = s_u + mr * fitq_dev::MmaPitch(bn);
        for (std::uint32_t sub = 0; sub < bn && n_base + sub < n; sub += rot_out) {
          fitq_dev::HadamardBlockSmem(g_row + sub, rot_out, threadIdx.x, blockDim.x);
          fitq_dev::HadamardBlockSmem(u_row + sub, rot_out, threadIdx.x, blockDim.x);
          for (std::uint32_t ln = threadIdx.x; ln < rot_out; ln += blockDim.x) {
            const std::uint64_t gn = n_base + sub + ln;
            if (gn < n) {
              const float gv =
                  g_row[sub + ln] * fitq_dev::LoadSign(g_out_signs, static_cast<std::uint32_t>(gn));
              const float uv =
                  u_row[sub + ln] * fitq_dev::LoadSign(u_out_signs, static_cast<std::uint32_t>(gn));
              y[out_row * y_stride + gn] =
                  fitq_dev::ApplyFitqGlu(glu_kind, gv, uv, glu_limit, glu_up_limit);
            }
          }
          __syncthreads();
        }
      }
    }
    if (m_off + gridDim.z * kRows < p_count) __syncthreads();
  }
}

// Four rows per warp, with a 32-byte sector per row at each K step.
// A partial row tile still participates in the shuffle reductions.
__device__ __forceinline__ void DecodePlain8(const FitqExpertDesc& desc, std::uint64_t n,
                                             std::uint64_t k, std::uint64_t first,
                                             std::uint64_t blocks, std::uint32_t block_size,
                                             const std::int8_t* x, const float* scales,
                                             float* dst) {
  const auto* w = static_cast<const std::uint8_t*>(desc.streams);
  const std::uint64_t width = block_size ? block_size : k;
  const unsigned lane = threadIdx.x & 31U;
  for (unsigned i = lane >> 3U; i < 16U; i += 4U) {
    const auto row = first + i;
    float value = 0.0F;
    for (std::uint64_t b = 0; b < blocks; ++b) {
      int acc = 0;
      if (row < n) {
        for (std::uint64_t j = 4U * (lane & 7U); j < width; j += 32U) {
          const auto col = b * width + j;
          const int ws =
              fitq_dev::U8x4ToS8x4(*reinterpret_cast<const std::uint32_t*>(w + row * k + col));
          acc = __dp4a(ws, *reinterpret_cast<const int*>(x + col), acc);
        }
      }
#pragma unroll
      for (int mask = 4; mask > 0; mask >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFU, acc, mask);
      value = __fadd_rn(value, __fmul_rn(scales[b], static_cast<float>(acc)));
    }
    if ((lane & 7U) == 0U && row < n) {
      const float ws =
          desc.unit * fitq_dev::LoadRowScale(desc.s_row, static_cast<std::uint32_t>(row),
                                             desc.scale_is_f32 != 0U);
      dst[i] = __fmul_rn(value, ws);
    }
  }
}

// Assign each decode CTA one pair. The common one-pair-per-slot route
// needs two offset loads. Empty or repeated groups use upper_bound.
__device__ __forceinline__ std::uint32_t DecodeGroup(const std::uint32_t* offsets,
                                                     std::uint32_t groups, std::uint32_t p) {
  if (p < groups && offsets[p] <= p && p < offsets[p + 1U]) return p;
  std::uint32_t lo = 0;
  while (lo < groups) {
    const auto mid = lo + (groups - lo) / 2U;
    if (offsets[mid + 1U] <= p)
      lo = mid + 1U;
    else
      groups = mid;
  }
  return lo;
}

__global__ void __launch_bounds__(256, 3) FitqMoeDecodeA8Kernel(
    std::uint32_t experts, std::uint32_t num_groups, std::uint64_t n, std::uint64_t k,
    std::uint32_t rot_out, const std::uint32_t* __restrict__ shared_out_signs,
    const FitqExpertDesc* __restrict__ descs, const std::uint32_t* __restrict__ active_experts,
    const std::uint32_t* __restrict__ group_offsets, const std::int32_t* __restrict__ row_indices,
    const std::int32_t* __restrict__ pair_out, std::uint64_t x_rows, bool indexed_by_pair,
    std::uint32_t a8_block_size, const std::int8_t* __restrict__ a_s8,
    const float* __restrict__ a_scale, const std::int32_t* __restrict__ a_sum,
    float* __restrict__ y, std::uint64_t y_stride) {
  __shared__ std::uint32_t s_tw[8][96];  // per-warp double-buffered 48 uint32 tiles (3 KiB)
  __shared__ __align__(16) float s_epi[128];

  const std::uint32_t p = blockIdx.y;
  const std::uint32_t g = DecodeGroup(group_offsets, num_groups, p);
  if (g >= num_groups) return;
  const std::uint32_t e = active_experts ? active_experts[g] : g;
  if (e >= experts) return;

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t nwarps = blockDim.x >> 5U;
  const std::uint32_t bn = nwarps << 4U;
  const std::uint64_t n_base = static_cast<std::uint64_t>(blockIdx.x) * bn;
  if (n_base >= n) return;

  const FitqExpertDesc desc = descs[e];
  const std::uint32_t* out_signs =
      desc.out_signs ? reinterpret_cast<const std::uint32_t*>(desc.out_signs) : shared_out_signs;
  const bool scale_is_f32 = desc.scale_is_f32 != 0U;
  const bool input_major = desc.input_major != 0U;
  const std::uint64_t nt = n >> 4U;
  const std::uint64_t kt = k >> 4U;
  const std::uint64_t n_blocks = a8_block_size > 0U ? (k / a8_block_size) : 1ULL;
  const std::uint32_t r_in_tile = lane >> 1U;
  const std::uint32_t c_half = lane & 1U;
  const std::uint64_t n_tile = (n_base >> 4U) + warp;
  const std::uint32_t local_n = (warp << 4U) + r_in_tile;
  const std::uint64_t n_idx = n_base + local_n;
  const bool row_valid = n_idx < n;
  const float w_scale =
      row_valid ? (desc.unit * fitq_dev::LoadRowScale(desc.s_row, static_cast<std::uint32_t>(n_idx),
                                                      scale_is_f32))
                : 0.0F;

  {
    const std::int32_t tok = row_indices[p];
    const std::uint64_t out_row =
        pair_out ? static_cast<std::uint64_t>(pair_out[p]) : static_cast<std::uint64_t>(p);
    bool wrote_plain8 = false;
    float out_val = 0.0F;
    if (tok >= 0 && static_cast<std::uint64_t>(tok) < x_rows && (n_base + (warp << 4U)) < n) {
      const std::uint64_t ar =
          indexed_by_pair ? static_cast<std::uint64_t>(p) : static_cast<std::uint64_t>(tok);
      if (desc.code == static_cast<std::uint8_t>(format::FitqCode::kPlain8)) {
        DecodePlain8(desc, n, k, n_base + (warp << 4U), n_blocks, a8_block_size, a_s8 + ar * k,
                     a_scale + ar * n_blocks,
                     (rot_out <= 1U ? y + out_row * y_stride + n_base : s_epi) + (warp << 4U));
        wrote_plain8 = true;
      } else {
        float y_acc = 0.0F;
        fitq_dev::DispatchFitqTrellisCodeDev(desc.code, [&](auto code_tag) {
          y_acc = DotExpertA8Tile<decltype(code_tag)::value>(
              reinterpret_cast<const std::uint32_t*>(desc.streams), input_major, nt, kt, n_tile,
              r_in_tile, c_half, a8_block_size, a_s8 + ar * k, a_scale + ar * n_blocks,
              a_sum + ar * n_blocks, s_tw[warp]);
        });
        out_val = __fmul_rn(y_acc, w_scale);
      }
    }
    if (!wrote_plain8) {
      if (rot_out <= 1U) {
        if (c_half == 0U && row_valid) y[out_row * y_stride + n_idx] = out_val;
      } else {
        if (c_half == 0U && row_valid) s_epi[local_n] = out_val;
      }
    }
    if (rot_out > 1U) {
      __syncthreads();
      if (rot_out == 128U && bn == 128U) {
        if (warp == 0U)
          fitq_dev::ApplyRotOutWarp128(s_epi, n_base, out_signs, y + out_row * y_stride);
      } else if (rot_out == 64U && bn == 64U) {
        if (warp == 0U)
          fitq_dev::ApplyRotOutWarp64(s_epi, n_base, out_signs, y + out_row * y_stride);
      } else {
        fitq_dev::ApplyRotOutEpilogueRow(s_epi, bn, n_base, n, rot_out, out_signs,
                                         y + out_row * y_stride);
      }
    }
  }
}

// 16-warp (bn=128) or 8-warp (bn=64) parallel gate+up decode MoE GLU A8 kernel.
// Lower half of warps compute gate, upper half compute up simultaneously (single
// __syncthreads() before the shared epilogue).
__global__ void __launch_bounds__(512, 2) FitqMoeGluDecodeA8Kernel(
    std::uint32_t experts, std::uint32_t num_groups, std::uint64_t n, std::uint64_t k,
    std::uint32_t rot_out, std::uint8_t glu_kind, float glu_limit, float glu_up_limit,
    const std::uint32_t* __restrict__ shared_g_out_signs,
    const std::uint32_t* __restrict__ shared_u_out_signs,
    const FitqExpertDesc* __restrict__ g_descs, const FitqExpertDesc* __restrict__ u_descs,
    const std::uint32_t* __restrict__ active_experts,
    const std::uint32_t* __restrict__ group_offsets, const std::int32_t* __restrict__ row_indices,
    const std::int32_t* __restrict__ pair_out, std::uint64_t x_rows, bool indexed_by_pair,
    std::uint32_t a8_block_size, const std::int8_t* __restrict__ g_s8,
    const float* __restrict__ g_scale, const std::int32_t* __restrict__ g_sum,
    const std::int8_t* __restrict__ u_s8, const float* __restrict__ u_scale,
    const std::int32_t* __restrict__ u_sum, float* __restrict__ y, std::uint64_t y_stride) {
  __shared__ std::uint32_t s_tw[16][96];  // per-warp double-buffered 48 uint32 tiles (6 KiB)
  __shared__ __align__(16) float s_g[128];
  __shared__ __align__(16) float s_u[128];

  const std::uint32_t p = blockIdx.y;
  const std::uint32_t g = DecodeGroup(group_offsets, num_groups, p);
  if (g >= num_groups) return;
  const std::uint32_t e = active_experts ? active_experts[g] : g;
  if (e >= experts) return;

  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t total_warps = blockDim.x >> 5U;
  const std::uint32_t half_warps = total_warps >> 1U;
  const bool is_up = warp >= half_warps;
  const std::uint32_t lw = is_up ? (warp - half_warps) : warp;
  const std::uint32_t bn = half_warps << 4U;  // 128 for 16 warps, 64 for 8 warps
  const std::uint64_t n_base = static_cast<std::uint64_t>(blockIdx.x) * bn;
  if (n_base >= n) return;

  const FitqExpertDesc gd = g_descs[e];
  const FitqExpertDesc ud = u_descs[e];
  const FitqExpertDesc desc = is_up ? ud : gd;
  const std::uint32_t* g_out_signs =
      gd.out_signs ? reinterpret_cast<const std::uint32_t*>(gd.out_signs) : shared_g_out_signs;
  const std::uint32_t* u_out_signs =
      ud.out_signs ? reinterpret_cast<const std::uint32_t*>(ud.out_signs) : shared_u_out_signs;
  const std::int8_t* my_s8 = is_up ? u_s8 : g_s8;
  const float* my_scale = is_up ? u_scale : g_scale;
  const std::int32_t* my_sum = is_up ? u_sum : g_sum;
  float* my_smem = is_up ? s_u : s_g;

  const bool scale_is_f32 = desc.scale_is_f32 != 0U;
  const bool input_major = desc.input_major != 0U;
  const std::uint64_t nt = n >> 4U;
  const std::uint64_t kt = k >> 4U;
  const std::uint64_t n_blocks = a8_block_size > 0U ? (k / a8_block_size) : 1ULL;
  const std::uint32_t r_in_tile = lane >> 1U;
  const std::uint32_t c_half = lane & 1U;
  const std::uint64_t n_tile = (n_base >> 4U) + lw;
  const std::uint32_t local_n = (lw << 4U) + r_in_tile;
  const std::uint64_t n_idx = n_base + local_n;
  const bool row_valid = n_idx < n;
  const float w_scale =
      row_valid ? (desc.unit * fitq_dev::LoadRowScale(desc.s_row, static_cast<std::uint32_t>(n_idx),
                                                      scale_is_f32))
                : 0.0F;

  {
    const std::int32_t tok = row_indices[p];
    const std::uint64_t out_row =
        pair_out ? static_cast<std::uint64_t>(pair_out[p]) : static_cast<std::uint64_t>(p);
    bool wrote_plain8 = false;
    float out_val = 0.0F;
    if (tok >= 0 && static_cast<std::uint64_t>(tok) < x_rows && (n_base + (lw << 4U)) < n) {
      const std::uint64_t ar =
          indexed_by_pair ? static_cast<std::uint64_t>(p) : static_cast<std::uint64_t>(tok);
      if (desc.code == static_cast<std::uint8_t>(format::FitqCode::kPlain8)) {
        DecodePlain8(desc, n, k, n_base + (lw << 4U), n_blocks, a8_block_size, my_s8 + ar * k,
                     my_scale + ar * n_blocks, (my_smem) + (lw << 4U));
        wrote_plain8 = true;
      } else {
        float y_acc = 0.0F;
        fitq_dev::DispatchFitqTrellisCodeDev(desc.code, [&](auto code_tag) {
          y_acc = DotExpertA8Tile<decltype(code_tag)::value>(
              reinterpret_cast<const std::uint32_t*>(desc.streams), input_major, nt, kt, n_tile,
              r_in_tile, c_half, a8_block_size, my_s8 + ar * k, my_scale + ar * n_blocks,
              my_sum + ar * n_blocks, s_tw[warp]);
        });
        out_val = __fmul_rn(y_acc, w_scale);
      }
    }
    if (!wrote_plain8 && c_half == 0U && row_valid) {
      my_smem[local_n] = out_val;
    }
    __syncthreads();

    if (rot_out <= 1U) {
      for (std::uint32_t ln = threadIdx.x; ln < bn; ln += blockDim.x) {
        if (n_base + ln < n) {
          y[out_row * y_stride + n_base + ln] =
              fitq_dev::ApplyFitqGlu(glu_kind, s_g[ln], s_u[ln], glu_limit, glu_up_limit);
        }
      }
    } else if (rot_out == 128U && bn == 128U) {
      if (warp == 0U) {
        float gv[4];
        float uv[4];
        fitq_dev::ApplyRotOutWarp128ToReg(s_g, n_base, g_out_signs, gv);
        fitq_dev::ApplyRotOutWarp128ToReg(s_u, n_base, u_out_signs, uv);
        const std::uint32_t c = lane << 2U;
        float* dst = y + out_row * y_stride + n_base + c;
        const float r0 = fitq_dev::ApplyFitqGlu(glu_kind, gv[0], uv[0], glu_limit, glu_up_limit);
        const float r1 = fitq_dev::ApplyFitqGlu(glu_kind, gv[1], uv[1], glu_limit, glu_up_limit);
        const float r2 = fitq_dev::ApplyFitqGlu(glu_kind, gv[2], uv[2], glu_limit, glu_up_limit);
        const float r3 = fitq_dev::ApplyFitqGlu(glu_kind, gv[3], uv[3], glu_limit, glu_up_limit);
        if ((reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U) {
          *reinterpret_cast<float4*>(dst) = make_float4(r0, r1, r2, r3);
        } else {
          dst[0] = r0;
          dst[1] = r1;
          dst[2] = r2;
          dst[3] = r3;
        }
      }
    } else if (rot_out == 64U && bn == 64U) {
      if (warp == 0U) {
        float gv[2];
        float uv[2];
        fitq_dev::ApplyRotOutWarp64ToReg(s_g, n_base, g_out_signs, gv);
        fitq_dev::ApplyRotOutWarp64ToReg(s_u, n_base, u_out_signs, uv);
        const std::uint32_t c = lane << 1U;
        float* dst = y + out_row * y_stride + n_base + c;
        dst[0] = fitq_dev::ApplyFitqGlu(glu_kind, gv[0], uv[0], glu_limit, glu_up_limit);
        dst[1] = fitq_dev::ApplyFitqGlu(glu_kind, gv[1], uv[1], glu_limit, glu_up_limit);
      }
    } else {
      for (std::uint32_t sub = 0; sub < bn && n_base + sub < n; sub += rot_out) {
        fitq_dev::HadamardBlockSmem(s_g + sub, rot_out, threadIdx.x, blockDim.x);
        fitq_dev::HadamardBlockSmem(s_u + sub, rot_out, threadIdx.x, blockDim.x);
        for (std::uint32_t ln = threadIdx.x; ln < rot_out; ln += blockDim.x) {
          const std::uint64_t gn = n_base + sub + ln;
          if (gn < n) {
            const float gv =
                s_g[sub + ln] * fitq_dev::LoadSign(g_out_signs, static_cast<std::uint32_t>(gn));
            const float uv =
                s_u[sub + ln] * fitq_dev::LoadSign(u_out_signs, static_cast<std::uint32_t>(gn));
            y[out_row * y_stride + gn] =
                fitq_dev::ApplyFitqGlu(glu_kind, gv, uv, glu_limit, glu_up_limit);
          }
        }
        __syncthreads();
      }
    }
  }
}

void SplitMoeScratch(std::byte* base, std::uint64_t active_rows, std::uint64_t k,
                     std::uint16_t a8_block_size, bool use_a8, bool need_xrot, std::int8_t** a_s8,
                     float** a_scale, std::int32_t** a_sum, float** x_rot) {
  std::uint64_t off = 0;
  if (use_a8) {
    const std::uint64_t n_blocks = a8_block_size > 0U ? (k / a8_block_size) : 1ULL;
    const std::uint64_t s8_bytes = Align16(active_rows * k);
    const std::uint64_t scale_bytes = Align16(active_rows * n_blocks * sizeof(float));
    const std::uint64_t sum_bytes = Align16(active_rows * n_blocks * sizeof(std::int32_t));
    *a_s8 = reinterpret_cast<std::int8_t*>(base);
    *a_scale = reinterpret_cast<float*>(base + s8_bytes);
    *a_sum = reinterpret_cast<std::int32_t*>(base + s8_bytes + scale_bytes);
    off = s8_bytes + scale_bytes + sum_bytes;
  } else {
    *a_s8 = nullptr;
    *a_scale = nullptr;
    *a_sum = nullptr;
  }
  *x_rot = need_xrot ? reinterpret_cast<float*>(base + off) : nullptr;
}

}  // namespace

Status RunFitqMoeGrouped(const FitqMoeOperands& op, std::uint32_t device_features, Stream stream) {
  if (op.experts == 0 || op.pairs == 0 || op.n == 0 || op.k == 0) return {};
  if (!op.desc || !op.group_offsets || !op.row_indices || !op.x || !op.y || op.x_stride < op.k ||
      op.y_stride < op.n) {
    return std::unexpected("FITQ MoE grouped invalid arguments");
  }
  if ((op.k % 16U) != 0U || (op.n % 16U) != 0U) {
    return std::unexpected("FITQ MoE K and N must be multiples of 16");
  }
  const bool valid_rot_in =
      op.rot_in == 1U || (op.rot_in >= 64U && op.rot_in <= 4096U &&
                          (op.rot_in & (op.rot_in - 1U)) == 0U && (op.k % op.rot_in) == 0U);
  if (!valid_rot_in) {
    return std::unexpected("FITQ MoE rot_in must be 1 or a power of two in [64, 4096] dividing K");
  }
  if (!fitq_dev::IsValidFitqRotOut(op.rot_out) || (op.rot_out > 1U && op.n % op.rot_out != 0U)) {
    return std::unexpected("FITQ MoE rot_out must be 1 or a power of two in [2, 128] dividing N");
  }
  if (op.a8_block_size > 0U && (op.a8_block_size % 16U != 0U || op.k % op.a8_block_size != 0U ||
                                (op.rot_in > 1U && op.rot_in % op.a8_block_size != 0U))) {
    return std::unexpected("FITQ MoE a8_block_size must be a multiple of 16 dividing K and rot_in");
  }
  const std::uint32_t num_groups = op.num_groups > 0U ? op.num_groups : op.experts;
  const bool use_a8 = !op.a16_only && op.rot_in > 1U;
  const bool per_pair = op.per_expert_in_signs || op.mixed_a16;
  const bool fused_whole_a8 =
      use_a8 && op.a8_block_size == 0U && !op.mixed_a16 && op.rot_in >= 128U && op.rot_in == op.k;
  const bool need_xrot = !use_a8 || (op.a8_block_size == 0U && !fused_whole_a8) || op.mixed_a16;
  const std::uint64_t need = FitqMoeScratchBytes(op.x_rows, op.k, op.a8_block_size, !use_a8,
                                                 op.pairs, op.per_expert_in_signs, op.mixed_a16);
  if (!op.scratch || op.scratch_bytes < need) {
    return std::unexpected("FITQ MoE scratch buffer too small");
  }

  auto* base = reinterpret_cast<std::byte*>(op.scratch);
  const std::int8_t* a_s8 = nullptr;
  const float* a_scale = nullptr;
  const std::int32_t* a_sum = nullptr;
  const float* x_rot = nullptr;

  if (per_pair) {
    std::int8_t* mut_s8 = nullptr;
    float* mut_scale = nullptr;
    std::int32_t* mut_sum = nullptr;
    float* mut_xrot = nullptr;
    SplitMoeScratch(base, op.pairs, op.k, op.a8_block_size, use_a8, need_xrot, &mut_s8, &mut_scale,
                    &mut_sum, &mut_xrot);
    if (op.rot_in == 128U && op.a8_block_size == 128U &&
        (reinterpret_cast<std::uintptr_t>(op.x) & 15U) == 0U && (op.x_stride & 3U) == 0U) {
      const std::uint32_t k_splits = static_cast<std::uint32_t>(
          std::min<std::uint64_t>(std::max<std::uint64_t>(1ULL, op.k >> 7U), 4ULL));
      dim3 pgrid(num_groups, k_splits);
      FitqMoePrepareWarp128Kernel<<<pgrid, 128U, 0, static_cast<cudaStream_t>(stream)>>>(
          op.experts, num_groups, op.k, reinterpret_cast<const std::uint32_t*>(op.in_signs), use_a8,
          op.desc, op.active_experts, op.group_offsets, op.row_indices, op.x, op.x_rows,
          op.x_stride, mut_s8, mut_scale, mut_sum, mut_xrot);
    } else {
      const std::uint32_t span =
          op.rot_in > 1U ? op.rot_in : (op.a8_block_size > 0U ? op.a8_block_size : 1U);
      const std::uint32_t prep_threads =
          std::min<std::uint32_t>(256U, std::max<std::uint32_t>(64U, (span / 2U + 31U) & ~31U));
      const std::size_t prep_smem = span > 1U ? static_cast<std::size_t>(span) * sizeof(float) : 0;
      const std::uint32_t pair_splits = static_cast<std::uint32_t>(
          std::min<std::uint64_t>(8ULL, std::max<std::uint64_t>(1ULL, op.pairs / num_groups)));
      dim3 pgrid(num_groups, pair_splits);
      FitqMoePreparePerPairKernel<<<pgrid, prep_threads, prep_smem,
                                    static_cast<cudaStream_t>(stream)>>>(
          op.experts, num_groups, op.k, op.rot_in,
          reinterpret_cast<const std::uint32_t*>(op.in_signs), op.a8_block_size, use_a8, op.desc,
          op.active_experts, op.group_offsets, op.row_indices, op.x, op.x_rows, op.x_stride, mut_s8,
          mut_scale, mut_sum, mut_xrot);
    }
    const cudaError_t prep_err = cudaGetLastError();
    if (prep_err != cudaSuccess) return std::unexpected(cudaGetErrorString(prep_err));
    a_s8 = mut_s8;
    a_scale = mut_scale;
    a_sum = mut_sum;
    x_rot = mut_xrot;
  } else if (use_a8) {
    std::int8_t* mut_s8 = nullptr;
    float* mut_scale = nullptr;
    std::int32_t* mut_sum = nullptr;
    float* mut_xrot = nullptr;
    SplitMoeScratch(base, op.x_rows, op.k, op.a8_block_size, true, op.a8_block_size == 0U, &mut_s8,
                    &mut_scale, &mut_sum, &mut_xrot);
    auto st = RunFitqRotateAndQuantizeA8(op.x, op.x_rows, op.k, op.x_stride, op.rot_in, op.in_signs,
                                         op.a8_block_size, mut_s8, mut_scale, mut_sum, mut_xrot,
                                         device_features, stream);
    if (!st) return st;
    a_s8 = mut_s8;
    a_scale = mut_scale;
    a_sum = mut_sum;
  } else {
    auto* mut_xrot = reinterpret_cast<float*>(base);
    auto st = RunFitqRotateF32(op.x, op.x_rows, op.k, op.x_stride, op.rot_in, op.in_signs, mut_xrot,
                               device_features, stream);
    if (!st) return st;
    x_rot = mut_xrot;
  }

  constexpr std::uint32_t kInt8MmaSm80 = execution::kInt8Mma | execution::kBf16Mma;
  const bool allow_int8_mma = (device_features & kInt8MmaSm80) == kInt8MmaSm80;
  const std::uint32_t bn = op.rot_out == 64U ? 64U : 128U;
  const std::uint32_t threads = (bn >> 4U) * 32U;
  const std::size_t smem = 16ULL * fitq_dev::MmaPitch(bn) * sizeof(float);
  dim3 grid(static_cast<unsigned>((op.n + bn - 1U) / bn), num_groups);

  const bool can_decode_fast =
      (op.x_rows == 1ULL || op.single_token) && use_a8 && !op.mixed_a16 && op.pairs <= 65535ULL;
  if (can_decode_fast) {
    grid.y = static_cast<unsigned>(op.pairs);
    FitqMoeDecodeA8Kernel<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        op.experts, num_groups, op.n, op.k, op.rot_out,
        reinterpret_cast<const std::uint32_t*>(op.out_signs), op.desc, op.active_experts,
        op.group_offsets, op.row_indices, op.pair_out, op.x_rows, per_pair, op.a8_block_size, a_s8,
        a_scale, a_sum, op.y, op.y_stride);
  } else {
    const auto launch = [&]<unsigned kTiles>() {
      // Round up the mean number of tiles per group. The device loop
      // covers the tail even for extremely skewed routing.
      const auto wave = static_cast<std::uint64_t>(num_groups) * 16U * kTiles;
      grid.z = static_cast<unsigned>(std::min<std::uint64_t>(65535U, 1U + (op.pairs - 1U) / wave));
      FitqMoeGroupedKernel<kTiles>
          <<<grid, threads, kTiles * smem, static_cast<cudaStream_t>(stream)>>>(
              op.experts, num_groups, op.n, op.k, op.rot_out,
              reinterpret_cast<const std::uint32_t*>(op.out_signs), op.desc, op.active_experts,
              op.group_offsets, op.row_indices, op.pair_out, op.x_rows, use_a8, allow_int8_mma,
              per_pair, op.a8_block_size, a_s8, a_scale, a_sum, x_rot, op.y, op.y_stride);
    };
    if (use_a8 && !op.mixed_a16 && allow_int8_mma && op.k % 32U == 0U &&
        op.a8_block_size % 32U == 0U && op.pairs > 16U)
      launch.template operator()<2U>();
    else
      launch.template operator()<1U>();
  }
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return std::unexpected(cudaGetErrorString(err));
  return {};
}

Status RunFitqMoeGluGrouped(const FitqMoeGluOperands& op, std::uint32_t device_features,
                            Stream stream) {
  if (op.experts == 0 || op.pairs == 0 || op.n == 0 || op.k == 0) return {};
  if (!op.gate_desc || !op.up_desc || !op.group_offsets || !op.row_indices || !op.x || !op.y ||
      op.x_stride < op.k || op.y_stride < op.n) {
    return std::unexpected("FITQ MoE GLU invalid arguments");
  }
  if ((op.k % 16U) != 0U || (op.n % 16U) != 0U) {
    return std::unexpected("FITQ MoE GLU K and N must be multiples of 16");
  }
  const bool valid_rot_in =
      op.rot_in == 1U || (op.rot_in >= 64U && op.rot_in <= 4096U &&
                          (op.rot_in & (op.rot_in - 1U)) == 0U && (op.k % op.rot_in) == 0U);
  if (!valid_rot_in) {
    return std::unexpected("FITQ MoE GLU rot_in invalid");
  }
  if (!fitq_dev::IsValidFitqRotOut(op.rot_out) || (op.rot_out > 1U && op.n % op.rot_out != 0U)) {
    return std::unexpected("FITQ MoE GLU rot_out invalid");
  }
  if (op.a8_block_size > 0U && (op.a8_block_size % 16U != 0U || op.k % op.a8_block_size != 0U ||
                                (op.rot_in > 1U && op.rot_in % op.a8_block_size != 0U))) {
    return std::unexpected("FITQ MoE GLU a8_block_size invalid");
  }
  const std::uint32_t num_groups = op.num_groups > 0U ? op.num_groups : op.experts;
  const bool use_a8 = !op.a16_only && op.rot_in > 1U;
  const bool per_pair = op.per_expert_in_signs || op.mixed_a16;
  const bool fused_whole_a8 =
      use_a8 && op.a8_block_size == 0U && !op.mixed_a16 && op.rot_in >= 128U && op.rot_in == op.k;
  const bool need_xrot = !use_a8 || (op.a8_block_size == 0U && !fused_whole_a8) || op.mixed_a16;
  const std::uint64_t one_bytes = Align16(FitqMoeScratchBytes(
      op.x_rows, op.k, op.a8_block_size, !use_a8, op.pairs, op.per_expert_in_signs, op.mixed_a16));
  const std::uint64_t need = op.shared_gate_up_in_signs ? one_bytes : (2ULL * one_bytes);
  if (!op.scratch || op.scratch_bytes < need) {
    return std::unexpected("FITQ MoE GLU scratch buffer too small");
  }

  auto* base = reinterpret_cast<std::byte*>(op.scratch);
  const std::uint64_t act_rows = per_pair ? op.pairs : op.x_rows;
  std::int8_t* g_s8 = nullptr;
  float* g_scale = nullptr;
  std::int32_t* g_sum = nullptr;
  float* g_xrot = nullptr;
  SplitMoeScratch(base, act_rows, op.k, op.a8_block_size, use_a8, need_xrot, &g_s8, &g_scale,
                  &g_sum, &g_xrot);

  std::int8_t* u_s8 = g_s8;
  float* u_scale = g_scale;
  std::int32_t* u_sum = g_sum;
  float* u_xrot = g_xrot;
  if (!op.shared_gate_up_in_signs) {
    SplitMoeScratch(base + one_bytes, act_rows, op.k, op.a8_block_size, use_a8, need_xrot, &u_s8,
                    &u_scale, &u_sum, &u_xrot);
  }

  if (per_pair) {
    if (op.rot_in == 128U && op.a8_block_size == 128U &&
        (reinterpret_cast<std::uintptr_t>(op.x) & 15U) == 0U && (op.x_stride & 3U) == 0U) {
      const std::uint32_t k_splits = static_cast<std::uint32_t>(
          std::min<std::uint64_t>(std::max<std::uint64_t>(1ULL, op.k >> 7U), 4ULL));
      dim3 pgrid(num_groups, k_splits);
      if (op.shared_gate_up_in_signs) {
        FitqMoePrepareWarp128Kernel<<<pgrid, 128U, 0, static_cast<cudaStream_t>(stream)>>>(
            op.experts, num_groups, op.k, reinterpret_cast<const std::uint32_t*>(op.gate_in_signs),
            use_a8, op.gate_desc, op.active_experts, op.group_offsets, op.row_indices, op.x,
            op.x_rows, op.x_stride, g_s8, g_scale, g_sum, g_xrot);
      } else {
        FitqMoePrepareGluWarp128Kernel<<<pgrid, 128U, 0, static_cast<cudaStream_t>(stream)>>>(
            op.experts, num_groups, op.k, reinterpret_cast<const std::uint32_t*>(op.gate_in_signs),
            reinterpret_cast<const std::uint32_t*>(op.up_in_signs), use_a8, op.gate_desc,
            op.up_desc, op.active_experts, op.group_offsets, op.row_indices, op.x, op.x_rows,
            op.x_stride, g_s8, g_scale, g_sum, g_xrot, u_s8, u_scale, u_sum, u_xrot);
      }
    } else {
      const std::uint32_t span =
          op.rot_in > 1U ? op.rot_in : (op.a8_block_size > 0U ? op.a8_block_size : 1U);
      const std::uint32_t prep_threads =
          std::min<std::uint32_t>(256U, std::max<std::uint32_t>(64U, (span / 2U + 31U) & ~31U));
      const std::size_t prep_smem = span > 1U ? static_cast<std::size_t>(span) * sizeof(float) : 0;
      const std::uint32_t pair_splits = static_cast<std::uint32_t>(
          std::min<std::uint64_t>(8ULL, std::max<std::uint64_t>(1ULL, op.pairs / num_groups)));
      dim3 pgrid(num_groups, pair_splits);
      FitqMoePreparePerPairKernel<<<pgrid, prep_threads, prep_smem,
                                    static_cast<cudaStream_t>(stream)>>>(
          op.experts, num_groups, op.k, op.rot_in,
          reinterpret_cast<const std::uint32_t*>(op.gate_in_signs), op.a8_block_size, use_a8,
          op.gate_desc, op.active_experts, op.group_offsets, op.row_indices, op.x, op.x_rows,
          op.x_stride, g_s8, g_scale, g_sum, g_xrot);
      if (!op.shared_gate_up_in_signs) {
        FitqMoePreparePerPairKernel<<<pgrid, prep_threads, prep_smem,
                                      static_cast<cudaStream_t>(stream)>>>(
            op.experts, num_groups, op.k, op.rot_in,
            reinterpret_cast<const std::uint32_t*>(op.up_in_signs), op.a8_block_size, use_a8,
            op.up_desc, op.active_experts, op.group_offsets, op.row_indices, op.x, op.x_rows,
            op.x_stride, u_s8, u_scale, u_sum, u_xrot);
      }
    }
    const cudaError_t prep_err = cudaGetLastError();
    if (prep_err != cudaSuccess) return std::unexpected(cudaGetErrorString(prep_err));
  } else if (use_a8) {
    auto st = RunFitqRotateAndQuantizeA8(op.x, op.x_rows, op.k, op.x_stride, op.rot_in,
                                         op.gate_in_signs, op.a8_block_size, g_s8, g_scale, g_sum,
                                         g_xrot, device_features, stream);
    if (!st) return st;
    if (!op.shared_gate_up_in_signs) {
      auto st2 = RunFitqRotateAndQuantizeA8(op.x, op.x_rows, op.k, op.x_stride, op.rot_in,
                                            op.up_in_signs, op.a8_block_size, u_s8, u_scale, u_sum,
                                            u_xrot, device_features, stream);
      if (!st2) return st2;
    }
  } else {
    auto st = RunFitqRotateF32(op.x, op.x_rows, op.k, op.x_stride, op.rot_in, op.gate_in_signs,
                               g_xrot, device_features, stream);
    if (!st) return st;
    if (!op.shared_gate_up_in_signs) {
      auto st2 = RunFitqRotateF32(op.x, op.x_rows, op.k, op.x_stride, op.rot_in, op.up_in_signs,
                                  u_xrot, device_features, stream);
      if (!st2) return st2;
    }
  }

  constexpr std::uint32_t kInt8MmaSm80 = execution::kInt8Mma | execution::kBf16Mma;
  const bool allow_int8_mma = (device_features & kInt8MmaSm80) == kInt8MmaSm80;
  const std::uint32_t bn = op.rot_out == 64U ? 64U : 128U;
  const std::uint32_t threads = (bn >> 4U) * 32U;
  const std::size_t smem = 32ULL * fitq_dev::MmaPitch(bn) * sizeof(float);
  dim3 grid(static_cast<unsigned>((op.n + bn - 1U) / bn), num_groups);

  const bool can_decode_fast =
      (op.x_rows == 1ULL) && use_a8 && !op.mixed_a16 && op.pairs <= 65535ULL;
  if (can_decode_fast) {
    grid.y = static_cast<unsigned>(op.pairs);
    // Double thread count so gate and up execute simultaneously in separate warp halves.
    FitqMoeGluDecodeA8Kernel<<<grid, threads * 2U, 0, static_cast<cudaStream_t>(stream)>>>(
        op.experts, num_groups, op.n, op.k, op.rot_out, op.glu, op.limit, op.up_limit,
        reinterpret_cast<const std::uint32_t*>(op.gate_out_signs),
        reinterpret_cast<const std::uint32_t*>(op.up_out_signs), op.gate_desc, op.up_desc,
        op.active_experts, op.group_offsets, op.row_indices, op.pair_out, op.x_rows, per_pair,
        op.a8_block_size, g_s8, g_scale, g_sum, u_s8, u_scale, u_sum, op.y, op.y_stride);
  } else {
    const auto launch = [&]<unsigned kTiles>() {
      // Round up the mean number of tiles per group. The device loop
      // covers the tail even for extremely skewed routing.
      const auto wave = static_cast<std::uint64_t>(num_groups) * 16U * kTiles;
      grid.z = static_cast<unsigned>(std::min<std::uint64_t>(65535U, 1U + (op.pairs - 1U) / wave));
      FitqMoeGluGroupedKernel<kTiles>
          <<<grid, threads, kTiles * smem, static_cast<cudaStream_t>(stream)>>>(
              op.experts, num_groups, op.n, op.k, op.rot_out, op.glu, op.limit, op.up_limit,
              reinterpret_cast<const std::uint32_t*>(op.gate_out_signs),
              reinterpret_cast<const std::uint32_t*>(op.up_out_signs), op.gate_desc, op.up_desc,
              op.active_experts, op.group_offsets, op.row_indices, op.pair_out, op.x_rows, use_a8,
              allow_int8_mma, per_pair, op.a8_block_size, g_s8, g_scale, g_sum, g_xrot, u_s8,
              u_scale, u_sum, u_xrot, op.y, op.y_stride);
    };
    if (use_a8 && !op.mixed_a16 && allow_int8_mma && op.k % 32U == 0U &&
        op.a8_block_size % 32U == 0U && op.pairs > 16U)
      launch.template operator()<2U>();
    else
      launch.template operator()<1U>();
  }
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return std::unexpected(cudaGetErrorString(err));
  return {};
}

Status CheckFitqStreamNotCapturing(int device, Stream stream) {
  if (const cudaError_t err = cudaSetDevice(device); err != cudaSuccess) {
    return std::unexpected(std::string("FITQ MoE cudaSetDevice failed: ") +
                           cudaGetErrorString(err));
  }
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  if (const cudaError_t err = cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &status);
      err != cudaSuccess) {
    return std::unexpected(std::string("FITQ MoE cudaStreamIsCapturing failed: ") +
                           cudaGetErrorString(err));
  }
  if (status != cudaStreamCaptureStatusNone) {
    return std::unexpected(
        "FITQ MoE descriptor table cannot be allocated or uploaded inside a CUDA graph capture");
  }
  return {};
}

std::expected<void*, std::string> AllocateFitqExpertDescsDevice(int device, std::size_t bytes) {
  if (bytes == 0) return nullptr;
  if (const cudaError_t err = cudaSetDevice(device); err != cudaSuccess) {
    return std::unexpected(std::string("FITQ MoE cudaSetDevice failed: ") +
                           cudaGetErrorString(err));
  }
  void* d_ptr = nullptr;
  if (const cudaError_t err = cudaMalloc(&d_ptr, bytes); err != cudaSuccess) {
    return std::unexpected(std::string("FITQ MoE descriptor cudaMalloc failed: ") +
                           cudaGetErrorString(err));
  }
  return d_ptr;
}

void FreeFitqExpertDescsOnDevice(int device, void* device_ptr) {
  if (device_ptr != nullptr) {
    (void)cudaSetDevice(device);
    cudaFree(device_ptr);
  }
}

}  // namespace llmp::kernels::decode
