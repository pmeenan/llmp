// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Heterogeneous mixed-code FITQ 1.0 & 2.0 MoE grouped product kernel.
// Each expert reads its own 48-byte FitqExpertDesc (streams, s_row, in_signs,
// out_signs, unit, code, scale dtype, tile order, rotations, a16_only).
// Warp-uniform `switch (desc.code)` sits outside the K-loop so there is zero
// divergence inside the inner loop. Never silently executes A8 on an a16_only
// expert. 100% CUDA-graph capturable (device-resident group_offsets & row_indices).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <expected>
#include <span>
#include <string>

#include "format/fitq.h"
#include "kernels/decode/decode_fitq.h"
#include "kernels/decode/decode_fitq_math.cuh"

namespace llmp::kernels::decode {
namespace {

constexpr std::uint64_t Align16(std::uint64_t v) { return (v + 15ULL) & ~15ULL; }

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

// Per-pair input preparation when experts have distinct `in_signs` or mixed
// A8/A16 routes. Grid: (experts). Each active pair p in [group_offsets[e],
// group_offsets[e+1]) rotates x[row_indices[p]] with descs[e].in_signs (falling
// back to `shared_in_signs`) and writes either `x_rot[p]` (for A16-only experts
// or whole-vector staging) and/or `a_s8[p]`, `a_scale[p]`, `a_sum[p]` (for A8).
__global__ void FitqMoePreparePerPairKernel(
    std::uint32_t experts, std::uint32_t num_groups, std::uint64_t k, std::uint32_t rot_in,
    const std::uint32_t* __restrict__ shared_in_signs, std::uint32_t a8_block_size,
    bool global_use_a8, const FitqExpertDesc* __restrict__ descs,
    const std::uint32_t* __restrict__ active_experts,
    const std::uint32_t* __restrict__ group_offsets, const std::int32_t* __restrict__ row_indices,
    const float* __restrict__ x, std::uint64_t x_rows, std::uint64_t x_stride,
    std::int8_t* __restrict__ a_s8, float* __restrict__ a_scale, std::int32_t* __restrict__ a_sum,
    float* __restrict__ x_rot) {
  extern __shared__ float smem[];  // [max(rot_in, a8_block_size)]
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

  for (std::uint32_t p = p_begin; p < p_end; ++p) {
    const std::int32_t tok = row_indices[p];
    if (tok < 0 || static_cast<std::uint64_t>(tok) >= x_rows) continue;
    const float* src_row = x + static_cast<std::uint64_t>(tok) * x_stride;

    // Rotate each rot_in block and write x_rot[p] (when needed for A16 or whole-vector A8).
    const bool need_xrot = (!need_a8 || a8_block_size == 0U) && (x_rot != nullptr);
    const std::uint32_t span = rot_in > 1U ? rot_in : (a8_block_size > 0U ? a8_block_size : 1U);
    if (rot_in > 1U) {
      const std::uint64_t n_rot_blks = k / rot_in;
      for (std::uint64_t rb = 0; rb < n_rot_blks; ++rb) {
        const std::uint64_t base = rb * rot_in;
        for (std::uint32_t i = threadIdx.x; i < rot_in; i += blockDim.x) {
          smem[i] = src_row[base + i] *
                    fitq_dev::LoadSign(e_in_signs, static_cast<std::uint32_t>(base + i));
        }
        __syncthreads();
        fitq_dev::HadamardBlockSmem(smem, rot_in, threadIdx.x, blockDim.x);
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
              const float r = rintf(smem[off + i] * inv_s);
              std::int32_t q = static_cast<std::int32_t>(r);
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
              const float r = rintf(smem[i] * inv_s);
              std::int32_t q = static_cast<std::int32_t>(r);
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

    // Whole-vector A8 quantization from x_rot[p].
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
        const float r = rintf(xr[i] * inv_s);
        std::int32_t q = static_cast<std::int32_t>(r);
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

template <std::uint8_t kCodeId>
__device__ __forceinline__ float DotExpertA8Tile(const std::uint32_t* streams, bool input_major,
                                                 std::uint64_t nt, std::uint64_t kt,
                                                 std::uint64_t n_tile, std::uint32_t r_in_tile,
                                                 std::uint32_t c_half, std::uint32_t a8_block_size,
                                                 const std::int8_t* x_s8, const float* x_scale,
                                                 const std::int32_t* x_sum) {
  constexpr fitq_dev::CodeMeta m_info = fitq_dev::kCodes[kCodeId];
  constexpr float bias_c = fitq_dev::BiasC<kCodeId>();
  const std::uint64_t kt_per_blk = a8_block_size > 0U ? (a8_block_size >> 4U) : kt;
  const std::uint32_t t0 = (r_in_tile << 2U) | (c_half << 1U);
  const std::uint32_t t1 = t0 | 1U;

  float y_acc = 0.0F;
  std::int32_t acc = 0;
  std::uint64_t blk = 0;
  std::uint64_t kt_in_blk = 0;

  for (std::uint64_t kt_i = 0; kt_i < kt; ++kt_i) {
    const std::uint64_t tile_idx = input_major ? (kt_i * nt + n_tile) : (n_tile * kt + kt_i);
    const std::uint32_t* tw = streams + tile_idx * m_info.words_per_tile;
    const std::int32_t w0 = fitq_dev::U8x4ToS8x4(fitq_dev::DecodeTileStepU8x4<kCodeId>(tw, t0));
    const std::int32_t w1 = fitq_dev::U8x4ToS8x4(fitq_dev::DecodeTileStepU8x4<kCodeId>(tw, t1));
    const std::int8_t* xp = x_s8 + (kt_i << 4U) + (c_half << 3U);
    acc = __dp4a(w0, *reinterpret_cast<const int*>(xp), acc);
    acc = __dp4a(w1, *reinterpret_cast<const int*>(xp + 4), acc);
    ++kt_in_blk;
    if (kt_in_blk == kt_per_blk) {
      const std::int32_t total = acc + __shfl_xor_sync(0xFFFFFFFFU, acc, 1);
      if (c_half == 0U) {
        y_acc +=
            x_scale[blk] * (static_cast<float>(total) + bias_c * static_cast<float>(x_sum[blk]));
      }
      acc = 0;
      kt_in_blk = 0;
      ++blk;
    }
  }
  return y_acc;
}

template <std::uint8_t kCodeId>
__device__ __forceinline__ float DotExpertA16Tile(const std::uint32_t* streams, bool input_major,
                                                  std::uint64_t nt, std::uint64_t kt,
                                                  std::uint64_t n_tile, std::uint32_t r_in_tile,
                                                  std::uint32_t c_half, float w_scale,
                                                  const float* x_rot) {
  constexpr fitq_dev::CodeMeta m_info = fitq_dev::kCodes[kCodeId];
  constexpr float centre = static_cast<float>(m_info.centre_256) * (1.0F / 256.0F);
  const std::uint32_t t0 = (r_in_tile << 2U) | (c_half << 1U);
  const std::uint32_t t1 = t0 | 1U;
  float acc = 0.0F;
  for (std::uint64_t kt_i = 0; kt_i < kt; ++kt_i) {
    const std::uint64_t tile_idx = input_major ? (kt_i * nt + n_tile) : (n_tile * kt + kt_i);
    const std::uint32_t* tw = streams + tile_idx * m_info.words_per_tile;
    const std::uint32_t u0 = fitq_dev::DecodeTileStepU8x4<kCodeId>(tw, t0);
    const std::uint32_t u1 = fitq_dev::DecodeTileStepU8x4<kCodeId>(tw, t1);
    const float* xp = x_rot + (kt_i << 4U) + (c_half << 3U);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const float w0 = (static_cast<float>((u0 >> (8 * v)) & 0xFFU) - centre) * w_scale;
      const float w1 = (static_cast<float>((u1 >> (8 * v)) & 0xFFU) - centre) * w_scale;
      acc = fmaf(w0, xp[v], acc);
      acc = fmaf(w1, xp[v + 4], acc);
    }
  }
  return acc + __shfl_xor_sync(0xFFFFFFFFU, acc, 1);
}

// Grid: (ceil(n / bn), experts). Empty experts exit immediately (group_offsets[e] == [e+1]).
// Warp-uniform `switch (desc.code)` sits outside the K-loop!
__global__ void FitqMoeGroupedKernel(
    std::uint32_t experts, std::uint32_t num_groups, std::uint64_t n, std::uint64_t k,
    std::uint32_t rot_out, const std::uint32_t* __restrict__ shared_out_signs,
    const FitqExpertDesc* __restrict__ descs, const std::uint32_t* __restrict__ active_experts,
    const std::uint32_t* __restrict__ group_offsets, const std::int32_t* __restrict__ row_indices,
    const std::int32_t* __restrict__ pair_out, std::uint64_t x_rows, bool use_a8,
    bool indexed_by_pair, std::uint32_t a8_block_size, const std::int8_t* __restrict__ a_s8,
    const float* __restrict__ a_scale, const std::int32_t* __restrict__ a_sum,
    const float* __restrict__ x_rot, float* __restrict__ y, std::uint64_t y_stride) {
  extern __shared__ float smem[];  // [bn] when rot_out > 1
  const std::uint32_t g = blockIdx.y;
  if (g >= num_groups) return;
  const std::uint32_t e = active_experts ? active_experts[g] : g;
  if (e >= experts) return;
  const std::uint32_t p_begin = group_offsets[g];
  const std::uint32_t p_end = group_offsets[g + 1U];
  if (p_begin >= p_end) return;

  const std::uint32_t bn = blockDim.x >> 1U;
  const std::uint64_t n_base = static_cast<std::uint64_t>(blockIdx.x) * bn;
  if (n_base >= n) return;

  // Warp-uniform descriptor load.
  const FitqExpertDesc desc = descs[e];
  const bool scale_is_f32 = desc.scale_is_f32 != 0U;
  const bool input_major = desc.input_major != 0U;
  const bool expert_a8 = use_a8 && (desc.a16_only == 0U);
  if (!expert_a8 && x_rot == nullptr) {
    // Fail closed rather than silently executing A8 on an a16_only expert.
    __trap();
  }
  const std::uint32_t* out_signs =
      desc.out_signs ? reinterpret_cast<const std::uint32_t*>(desc.out_signs) : shared_out_signs;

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

  for (std::uint32_t p = p_begin; p < p_end; ++p) {
    const std::int32_t tok = row_indices[p];
    float out_val = 0.0F;
    if (tok >= 0 && static_cast<std::uint64_t>(tok) < x_rows) {
      const std::uint64_t act_row =
          indexed_by_pair ? static_cast<std::uint64_t>(p) : static_cast<std::uint64_t>(tok);
      if (desc.code == static_cast<std::uint8_t>(format::FitqCode::kPlain8)) {
        const auto* u8 = reinterpret_cast<const std::uint8_t*>(desc.streams);
        if (expert_a8) {
          const std::uint64_t blk_k = a8_block_size > 0U ? a8_block_size : k;
          float y_acc = 0.0F;
          for (std::uint64_t b = 0; b < n_blocks; ++b) {
            std::int32_t acc = 0;
            if (row_valid) {
              const std::uint8_t* wrow = u8 + n_idx * k + b * blk_k;
              const std::int8_t* xrow = a_s8 + act_row * k + b * blk_k;
              for (std::uint64_t j = c_half * 4ULL; j < blk_k; j += 8ULL) {
                const std::int32_t ws =
                    fitq_dev::U8x4ToS8x4(*reinterpret_cast<const std::uint32_t*>(wrow + j));
                acc = __dp4a(ws, *reinterpret_cast<const int*>(xrow + j), acc);
              }
            }
            const std::int32_t total = acc + __shfl_xor_sync(0xFFFFFFFFU, acc, 1);
            if (c_half == 0U && row_valid) {
              y_acc += a_scale[act_row * n_blocks + b] * static_cast<float>(total);
            }
          }
          out_val = y_acc * w_scale;
        } else {
          float acc = 0.0F;
          if (row_valid) {
            const std::uint8_t* wrow = u8 + n_idx * k;
            const float* xrow = x_rot + act_row * k;
            for (std::uint64_t j = c_half * 4ULL; j < k; j += 8ULL) {
#pragma unroll
              for (int v = 0; v < 4; ++v) {
                acc = fmaf((static_cast<float>(wrow[j + v]) - 128.0F) * w_scale, xrow[j + v], acc);
              }
            }
          }
          out_val = acc + __shfl_xor_sync(0xFFFFFFFFU, acc, 1);
        }
      } else {
        const auto* streams = reinterpret_cast<const std::uint32_t*>(desc.streams);
        if (expert_a8) {
          float y_acc = 0.0F;
          if (row_valid) {
            fitq_dev::DispatchFitqTrellisCodeDev(desc.code, [&](auto code_tag) {
              y_acc = DotExpertA8Tile<decltype(code_tag)::value>(
                  streams, input_major, nt, kt, n_tile, r_in_tile, c_half, a8_block_size,
                  a_s8 + act_row * k, a_scale + act_row * n_blocks, a_sum + act_row * n_blocks);
            });
          } else {
            const std::uint64_t kt_per_blk = a8_block_size > 0U ? (a8_block_size >> 4U) : kt;
            for (std::uint64_t kt_i = 0; kt_i < kt; ++kt_i) {
              if ((kt_i + 1ULL) % kt_per_blk == 0ULL) {
                (void)__shfl_xor_sync(0xFFFFFFFFU, 0, 1);
              }
            }
          }
          out_val = y_acc * w_scale;
        } else {
          if (row_valid) {
            fitq_dev::DispatchFitqTrellisCodeDev(desc.code, [&](auto code_tag) {
              out_val = DotExpertA16Tile<decltype(code_tag)::value>(streams, input_major, nt, kt,
                                                                    n_tile, r_in_tile, c_half,
                                                                    w_scale, x_rot + act_row * k);
            });
          } else {
            (void)__shfl_xor_sync(0xFFFFFFFFU, 0.0F, 1);
          }
        }
      }
    }

    const std::uint64_t out_row =
        pair_out ? static_cast<std::uint64_t>(pair_out[p]) : static_cast<std::uint64_t>(p);
    if (rot_out <= 1U) {
      if (row_valid && c_half == 0U) y[out_row * y_stride + n_idx] = out_val;
    } else {
      if (c_half == 0U) smem[local_n] = out_val;
      __syncthreads();
      fitq_dev::ApplyRotOutEpilogueRow(smem, bn, n_base, n, rot_out, out_signs,
                                       y + out_row * y_stride);
      if (p + 1U < p_end) __syncthreads();
    }
  }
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
  const std::uint64_t act_rows = per_pair ? op.pairs : op.x_rows;
  const bool need_xrot = !use_a8 || op.a8_block_size == 0U || op.mixed_a16;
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
    std::uint64_t off = 0;
    if (use_a8) {
      const std::uint64_t n_blocks = op.a8_block_size > 0U ? (op.k / op.a8_block_size) : 1ULL;
      const std::uint64_t s8_bytes = Align16(act_rows * op.k);
      const std::uint64_t scale_bytes = Align16(act_rows * n_blocks * sizeof(float));
      const std::uint64_t sum_bytes = Align16(act_rows * n_blocks * sizeof(std::int32_t));
      mut_s8 = reinterpret_cast<std::int8_t*>(base);
      mut_scale = reinterpret_cast<float*>(base + s8_bytes);
      mut_sum = reinterpret_cast<std::int32_t*>(base + s8_bytes + scale_bytes);
      off = s8_bytes + scale_bytes + sum_bytes;
    }
    if (need_xrot) {
      mut_xrot = reinterpret_cast<float*>(base + off);
    }
    const std::uint32_t span =
        op.rot_in > 1U ? op.rot_in : (op.a8_block_size > 0U ? op.a8_block_size : 1U);
    const std::uint32_t prep_threads =
        std::min<std::uint32_t>(256U, std::max<std::uint32_t>(64U, (span / 2U + 31U) & ~31U));
    const std::size_t prep_smem = span > 1U ? static_cast<std::size_t>(span) * sizeof(float) : 0;
    FitqMoePreparePerPairKernel<<<num_groups, prep_threads, prep_smem,
                                  static_cast<cudaStream_t>(stream)>>>(
        op.experts, num_groups, op.k, op.rot_in,
        reinterpret_cast<const std::uint32_t*>(op.in_signs), op.a8_block_size, use_a8, op.desc,
        op.active_experts, op.group_offsets, op.row_indices, op.x, op.x_rows, op.x_stride, mut_s8,
        mut_scale, mut_sum, mut_xrot);
    const cudaError_t prep_err = cudaGetLastError();
    if (prep_err != cudaSuccess) return std::unexpected(cudaGetErrorString(prep_err));
    a_s8 = mut_s8;
    a_scale = mut_scale;
    a_sum = mut_sum;
    x_rot = mut_xrot;
  } else if (use_a8) {
    const std::uint64_t n_blocks = op.a8_block_size > 0U ? (op.k / op.a8_block_size) : 1ULL;
    const std::uint64_t s8_bytes = Align16(op.x_rows * op.k);
    const std::uint64_t scale_bytes = Align16(op.x_rows * n_blocks * sizeof(float));
    const std::uint64_t sum_bytes = Align16(op.x_rows * n_blocks * sizeof(std::int32_t));
    auto* mut_s8 = reinterpret_cast<std::int8_t*>(base);
    auto* mut_scale = reinterpret_cast<float*>(base + s8_bytes);
    auto* mut_sum = reinterpret_cast<std::int32_t*>(base + s8_bytes + scale_bytes);
    auto* mut_xrot = op.a8_block_size == 0U
                         ? reinterpret_cast<float*>(base + s8_bytes + scale_bytes + sum_bytes)
                         : nullptr;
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

  const std::uint32_t bn = op.rot_out == 64U ? 64U : 128U;
  const std::uint32_t threads = bn * 2U;
  const std::size_t smem = op.rot_out > 1U ? static_cast<std::size_t>(bn) * sizeof(float) : 0;
  dim3 grid(static_cast<unsigned>((op.n + bn - 1U) / bn), num_groups);

  FitqMoeGroupedKernel<<<grid, threads, smem, static_cast<cudaStream_t>(stream)>>>(
      op.experts, num_groups, op.n, op.k, op.rot_out,
      reinterpret_cast<const std::uint32_t*>(op.out_signs), op.desc, op.active_experts,
      op.group_offsets, op.row_indices, op.pair_out, op.x_rows, use_a8, per_pair, op.a8_block_size,
      a_s8, a_scale, a_sum, x_rot, op.y, op.y_stride);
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
