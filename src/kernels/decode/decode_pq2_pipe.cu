// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Fused on-the-fly INT8 Tensor Core (mma.sync.m16n8k32.s32.s8.s8.s32) prefill
// pipeline for PQ2_0 weights.
// Quantizes input activations to block-32 INT8 in stride-4 order (matching
// PQ2_0's 2-bit-per-element byte packing), streams packed PQ2_0 blocks
// (34 B / 128 weights) directly into shared memory alongside cp.async INT8
// activations, and decodes 4 INT8 weights in 3 integer instructions right
// before mma.sync.m16n8k32. Eliminates full-weight BF16 DRAM dequantization
// and unlocks full-rate INT8 Tensor Cores on sm_80+ (4x BF16-FP32 on sm_86).

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <expected>
#include <string>

#include "kernels/decode/decoders.cuh"
#include "kernels/decode/launch.h"
#include "kernels/decode/templates.cuh"
#include "kernels/device/cuda_smem_cache.cuh"

namespace llmp::kernels::decode {
namespace {

inline constexpr int kPq2PipeBM = 128;
inline constexpr int kPq2PipeBN = 128;
inline constexpr int kPq2PipeBK = 128;  // 1 full 128-element PQ2_0 block per stage
inline constexpr int kPq2PipeThreads = 256;
inline constexpr int kPq2CodeStride = 32;  // 128 2-bit codes = 32 bytes
inline constexpr int kPq2ScaleBlocks = 4;  // 128 / 32 = 4 block-32 activation scales per stage

__device__ __forceinline__ void CpAsync16(void* to, const void* from) {
  const auto at = static_cast<std::uint32_t>(__cvta_generic_to_shared(to));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(at), "l"(from) : "memory");
}
__device__ __forceinline__ void CpAsyncCommit() {
  asm volatile("cp.async.commit_group;\n" : : : "memory");
}
template <int kPending>
__device__ __forceinline__ void CpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(kPending) : "memory");
}

__device__ __forceinline__ void MmaS8(int (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                      std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(d[0]), "r"(d[1]),
        "r"(d[2]), "r"(d[3]));
#else
  (void)d;
  (void)a;
  (void)b0;
  (void)b1;
#endif
}

// Decode 4 2-bit codes (in bits 0..1 of each byte, values 0..3) into 4 signed
// int8 weights in {-1, 0, +1, +2} without cross-byte borrow:
// (c + 0x7F) ^ 0x80 maps 0->0xFF(-1), 1->0x00(0), 2->0x01(+1), 3->0x02(+2).
__device__ __forceinline__ std::uint32_t Pq2Decode4S8(std::uint32_t word, std::uint32_t shift) {
  const std::uint32_t c = (word >> shift) & 0x03030303U;
  return (c + 0x7F7F7F7FU) ^ 0x80808080U;
}

template <bool kBf16In>
__global__ void __launch_bounds__(256)
    QuantizePq2Int8Kernel(const float* __restrict__ x_f32,
                          const __nv_bfloat16* __restrict__ x_bf16, std::uint64_t x_stride,
                          std::uint32_t rows, std::uint32_t k, std::uint32_t* __restrict__ q_out,
                          float* __restrict__ d_out) {
  // 8 threads per 32-element block -> 32 blocks per 256-thread CTA.
  const std::uint32_t blocks_per_row = k >> 5U;
  const std::uint64_t total_blocks = static_cast<std::uint64_t>(rows) * blocks_per_row;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t local_blk = tid >> 3U;  // 0..31
  const std::uint32_t sub = tid & 7U;         // 0..7 (each loads 4 consecutive elems)
  const std::uint32_t half = sub >> 2U;       // 0..1 (first 16 vs second 16 elems)
  const std::uint32_t t = sub & 3U;           // 0..3 within 4-thread transpose group
  const std::uint32_t group_base = tid & ~3U;

  for (std::uint64_t gblk = (static_cast<std::uint64_t>(blockIdx.x) * 32U) + local_blk;
       gblk < total_blocks; gblk += static_cast<std::uint64_t>(gridDim.x) * 32U) {
    const auto row = static_cast<std::uint32_t>(gblk / blocks_per_row);
    const auto blk = static_cast<std::uint32_t>(gblk % blocks_per_row);
    const std::uint32_t col = (blk << 5U) + (sub << 2U);

    float v0, v1, v2, v3;
    if constexpr (kBf16In) {
      const auto* const p = reinterpret_cast<const uint2*>(
          x_bf16 + (static_cast<std::uint64_t>(row) * x_stride) + col);
      const uint2 raw = __ldg(p);
      const auto* const h = reinterpret_cast<const __nv_bfloat16*>(&raw);
      v0 = __bfloat162float(h[0]);
      v1 = __bfloat162float(h[1]);
      v2 = __bfloat162float(h[2]);
      v3 = __bfloat162float(h[3]);
    } else {
      const float4 v = __ldg(reinterpret_cast<const float4*>(
          x_f32 + (static_cast<std::uint64_t>(row) * x_stride) + col));
      v0 = v.x;
      v1 = v.y;
      v2 = v.z;
      v3 = v.w;
    }

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 4, 8));

    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const auto q0 = static_cast<std::uint32_t>(static_cast<std::int8_t>(__float2int_rn(v0 * inv_d))) &
                    0xFFU;
    const auto q1 = static_cast<std::uint32_t>(static_cast<std::int8_t>(__float2int_rn(v1 * inv_d))) &
                    0xFFU;
    const auto q2 = static_cast<std::uint32_t>(static_cast<std::int8_t>(__float2int_rn(v2 * inv_d))) &
                    0xFFU;
    const auto q3 = static_cast<std::uint32_t>(static_cast<std::int8_t>(__float2int_rn(v3 * inv_d))) &
                    0xFFU;
    const std::uint32_t packed = q0 | (q1 << 8U) | (q2 << 16U) | (q3 << 24U);

    // Transpose 4x4 bytes across 4 threads so thread t gets {0+t, 4+t, 8+t, 12+t}.
    const std::uint32_t s0 = __shfl_sync(0xFFFFFFFFU, packed, group_base + 0U);
    const std::uint32_t s1 = __shfl_sync(0xFFFFFFFFU, packed, group_base + 1U);
    const std::uint32_t s2 = __shfl_sync(0xFFFFFFFFU, packed, group_base + 2U);
    const std::uint32_t s3 = __shfl_sync(0xFFFFFFFFU, packed, group_base + 3U);
    const std::uint32_t sh = t * 8U;
    const std::uint32_t transposed = (((s0 >> sh) & 0xFFU)) | (((s1 >> sh) & 0xFFU) << 8U) |
                                     (((s2 >> sh) & 0xFFU) << 16U) |
                                     (((s3 >> sh) & 0xFFU) << 24U);

    q_out[(gblk << 3U) + (half << 2U) + t] = transposed;
    if (sub == 0U) {
      d_out[gblk] = d;
    }
  }
}

template <int kBM, int kBN, int kStages>
constexpr std::uint32_t Pq2DenseInt8SharedBytes() {
  // A: kBM * kBK bytes (int8)
  // B codes: kBN * 32 bytes (uint8)
  // B scales: kBN * 4 bytes (float, pre-converted from f16)
  // A scales: kBM * 4 * 4 bytes (4 block-32 floats per row)
  return static_cast<std::uint32_t>((kStages * kBM * kPq2PipeBK) +
                                    (kStages * kBN * kPq2CodeStride) +
                                    (kStages * kBN * sizeof(float)) +
                                    (kStages * kBM * kPq2ScaleBlocks * sizeof(float)));
}

std::uint32_t Pq2DensePipeL2Group(std::uint32_t grid_m, std::uint32_t bm, std::uint32_t k) {
  static std::atomic<std::uint64_t> l2_cache[16] = {};
  std::uint64_t l2_bytes = 0;
  int device = 0;
  if (cudaGetDevice(&device) == cudaSuccess && device >= 0) {
    std::uint64_t cached = device < 16 ? l2_cache[device].load(std::memory_order_relaxed) : 0U;
    if (cached == 0U) {
      int l2 = 0;
      if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) != cudaSuccess || l2 < 0) {
        l2 = 0;
        (void)cudaGetLastError();
      }
      cached = static_cast<std::uint64_t>(l2) + 1U;
      if (device < 16) l2_cache[device].store(cached, std::memory_order_relaxed);
    }
    l2_bytes = cached - 1U;
  }
  const std::uint64_t budget = l2_bytes > 0U ? (l2_bytes * 2U) / 3U : (16ULL << 20U);
  const std::uint64_t tile_bytes = static_cast<std::uint64_t>(bm) * k;  // 1 B/elem INT8
  const std::uint32_t from_l2 =
      tile_bytes > 0U
          ? static_cast<std::uint32_t>(std::min<std::uint64_t>(grid_m, budget / tile_bytes))
          : grid_m;
  return std::max(std::min(grid_m, 4U), from_l2);
}

template <int kBM, int kBN, int kStages, int kMinBlocks = 1>
__global__ void __launch_bounds__(kPq2PipeThreads, kMinBlocks)
    Pq2_0DenseInt8PipeKernel(const Args a, const std::uint8_t* __restrict__ a_q8,
                             const float* __restrict__ a_d, const std::uint32_t l2_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kMt = (kBM / 2) / 16;  // 4 (64 rows/warp)
  constexpr int kNt = (kBN / 4) / 8;   // 4 (32 cols/warp)

  extern __shared__ __align__(16) std::uint8_t pipe_smem[];
  std::uint8_t* const as_base = pipe_smem;
  std::uint8_t* const bc_base = as_base + (kStages * kBM * kPq2PipeBK);
  auto* const bs_base = reinterpret_cast<float*>(bc_base + (kStages * kBN * kPq2CodeStride));
  auto* const ad_base = bs_base + (kStages * kBN);

  const auto as_stage = [&](int stage) -> std::uint8_t* {
    return as_base + (stage * kBM * kPq2PipeBK);
  };
  const auto bc_stage = [&](int stage) -> std::uint8_t* {
    return bc_base + (stage * kBN * kPq2CodeStride);
  };
  const auto bs_stage = [&](int stage) -> float* { return bs_base + (stage * kBN); };
  const auto ad_stage = [&](int stage) -> float* {
    return ad_base + (stage * kBM * kPq2ScaleBlocks);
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
  const std::uint32_t n0 = tile_n * static_cast<std::uint32_t>(kBN);
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = warp_id >> 2U;  // 0..1
  const std::uint32_t wn = warp_id & 3U;   // 0..3
  const std::uint32_t g = lane >> 2U;      // 0..7
  const std::uint32_t q = lane & 3U;       // 0..3

  const std::uint32_t steps = w.k / static_cast<std::uint32_t>(kPq2PipeBK);
  const std::uint32_t d_stride = w.k >> 5U;

  // A loader geometry: kBK=128 bytes = 8 chunks of 16 B/row -> 32 rows/pass, 4 passes for BM=128.
  const std::uint32_t arow0 = tid >> 3U;
  const std::uint32_t acol16 = tid & 7U;
  const bool a_full = (m0 + static_cast<std::uint32_t>(kBM)) <= a.rows;
  const std::uint8_t* const a_base_ptr =
      a_q8 + (static_cast<std::uint64_t>(m0 + arow0) * w.k) + (acol16 * 16U);
  const std::uint64_t a_stride32 = static_cast<std::uint64_t>(32U) * w.k;

  // A scale loader: 128 rows x 4 floats = 128 x float4 -> tid < 128 loads 1 row's float4!
  const bool ad_active = tid < static_cast<std::uint32_t>(kBM);
  const bool ad_live = ad_active && (m0 + tid < a.rows);
  const float* const ad_row_ptr =
      ad_live ? (a_d + (static_cast<std::uint64_t>(m0 + tid) * d_stride)) : nullptr;

  // B loader: tid >= 128 (threads 128..255) loads 1 row of 32 B codes + F16 scale!
  // Using threads 128..255 for B while threads 0..127 load A scales balances work across warps.
  const std::uint32_t br = tid - 128U;
  const bool b_active = tid >= 128U && br < static_cast<std::uint32_t>(kBN);
  const std::uint32_t bn = n0 + br;
  const bool b_live = b_active && (bn < a.outputs);
  const std::uint8_t* const b_row_data =
      b_live ? (w.data + (static_cast<std::uint64_t>(a.first + bn) * w.row_bytes)) : nullptr;

  auto issue_loads = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * static_cast<std::uint32_t>(kPq2PipeBK);
    // 1. A INT8 tile into XOR-swizzled smem via cp.async.cg.
    std::uint8_t* const a_stage = as_stage(stage);
    constexpr int kARows = kBM / 32;
    const std::uint8_t* a_src = a_base_ptr + k0;
    if (a_full) {
#pragma unroll
      for (int i = 0; i < kARows; ++i) {
        const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
        const std::uint32_t s_c16 = acol16 ^ (r & 7U);
        CpAsync16(a_stage + (r * kPq2PipeBK) + (s_c16 * 16U), a_src);
        a_src += a_stride32;
      }
    } else {
#pragma unroll
      for (int i = 0; i < kARows; ++i) {
        const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
        const std::uint32_t s_c16 = acol16 ^ (r & 7U);
        std::uint8_t* const a_dst = a_stage + (r * kPq2PipeBK) + (s_c16 * 16U);
        if (m0 + r < a.rows) {
          CpAsync16(a_dst, a_src);
        } else {
          *reinterpret_cast<uint4*>(a_dst) = make_uint4(0U, 0U, 0U, 0U);
        }
        a_src += a_stride32;
      }
    }
    // 2. A block-32 scales (float4 per row) via cp.async.cg.
    if (ad_active) {
      float* const ad_dst = ad_stage(stage) + (tid * kPq2ScaleBlocks);
      if (ad_live) {
        CpAsync16(ad_dst, ad_row_ptr + (st * kPq2ScaleBlocks));
      } else {
        *reinterpret_cast<float4*>(ad_dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
    CpAsyncCommit();

    // 3. B PQ2_0 block (2 B F16 scale + 32 B packed 2-bit codes).
    if (b_active) {
      std::uint8_t* const b_dst = bc_stage(stage) + (br * kPq2CodeStride);
      float* const s_dst = bs_stage(stage);
      if (b_live) {
        const std::uint8_t* const bp =
            b_row_data + (static_cast<std::uint64_t>(st) * kPq2_0BlockBytes);
        const std::uint16_t d_raw = __ldg(reinterpret_cast<const std::uint16_t*>(bp));
        s_dst[br] = __half2float(__ushort_as_half(d_raw));
        const auto* const qp = reinterpret_cast<const std::uint16_t*>(bp + 2U);
        std::uint32_t words[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          words[i] = static_cast<std::uint32_t>(__ldg(qp + (2 * i))) |
                     (static_cast<std::uint32_t>(__ldg(qp + (2 * i) + 1)) << 16U);
        }
        *reinterpret_cast<uint4*>(b_dst) = make_uint4(words[0], words[1], words[2], words[3]);
        *reinterpret_cast<uint4*>(b_dst + 16U) =
            make_uint4(words[4], words[5], words[6], words[7]);
      } else {
        s_dst[br] = 0.0f;
        *reinterpret_cast<uint4*>(b_dst) = make_uint4(0U, 0U, 0U, 0U);
        *reinterpret_cast<uint4*>(b_dst + 16U) = make_uint4(0U, 0U, 0U, 0U);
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
      issue_loads(static_cast<std::uint32_t>(s), s);
    } else {
      CpAsyncCommit();
    }
  }

  const std::uint32_t row_b_base = (wn * static_cast<std::uint32_t>(kBN / 4)) + g;
  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kBM / 2)) + (lane & 15U);
  const std::uint32_t lane_r7 = lane & 7U;
  const std::uint32_t lane_c16 = lane >> 4U;
  const std::uint32_t b_shift = q * 2U;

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
    const std::uint8_t* const a_cur = as_stage(cur);
    const std::uint8_t* const bc_cur = bc_stage(cur);
    const float* const bs_cur = bs_stage(cur);
    const float* const ad_cur = ad_stage(cur);

    // Preload B scales for the two output columns each lane owns in C (q*2 and q*2+1).
    float bw0[kNt];
    float bw1[kNt];
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      const std::uint32_t bcol = (wn * static_cast<std::uint32_t>(kBN / 4)) +
                                 (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
      bw0[nt] = bs_cur[bcol];
      bw1[nt] = bs_cur[bcol + 1U];
    }

#pragma unroll 1
    for (int kk = 0; kk < 4; ++kk) {
      const std::uint32_t s_c16 = ((static_cast<std::uint32_t>(kk) * 2U) + lane_c16) ^ lane_r7;
      std::uint32_t af[2][4];
      LdMatrix4(af[0], a_cur + (a_row_base * kPq2PipeBK) + (s_c16 * 16U));
      std::uint32_t b0[kNt];
      std::uint32_t b1[kNt];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t brow = row_b_base + (static_cast<std::uint32_t>(nt) * 8U);
        const uint2 words =
            *reinterpret_cast<const uint2*>(bc_cur + (brow * kPq2CodeStride) + (kk * 8));
        b0[nt] = Pq2Decode4S8(words.x, b_shift);
        b1[nt] = Pq2Decode4S8(words.y, b_shift);
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        if (mt + 1 < kMt) {
          LdMatrix4(af[(mt + 1) & 1],
                    a_cur +
                        ((a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U)) * kPq2PipeBK) +
                        (s_c16 * 16U));
        }
        const std::uint32_t r0 =
            (wm * static_cast<std::uint32_t>(kBM / 2)) + (static_cast<std::uint32_t>(mt) * 16U) + g;
        const float da0 = ad_cur[(r0 * kPq2ScaleBlocks) + kk];
        const float da1 = ad_cur[((r0 + 8U) * kPq2ScaleBlocks) + kk];
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          int acc[4] = {0, 0, 0, 0};
          MmaS8(acc, af[mt & 1], b0[nt], b1[nt]);
          c[mt][nt][0] = fmaf(__int2float_rn(acc[0]), da0 * bw0[nt], c[mt][nt][0]);
          c[mt][nt][1] = fmaf(__int2float_rn(acc[1]), da0 * bw1[nt], c[mt][nt][1]);
          c[mt][nt][2] = fmaf(__int2float_rn(acc[2]), da1 * bw0[nt], c[mt][nt][2]);
          c[mt][nt][3] = fmaf(__int2float_rn(acc[3]), da1 * bw1[nt], c[mt][nt][3]);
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
      *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
    } else {
      dst[0] = v0;
      if (col + 1U < a.outputs) dst[1] = v1;
    }
  };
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
#else
  (void)a;
  (void)a_q8;
  (void)a_d;
  (void)l2_group;
#endif
}

template <int kBM, int kBN, int kStages, int kMinBlocks = 1>
bool LaunchPq2Int8PipeInst(const Args& a, const std::uint8_t* a_q8, const float* a_d,
                           cudaStream_t s) {
  const std::uint32_t smem = Pq2DenseInt8SharedBytes<kBM, kBN, kStages>();
  if constexpr (Pq2DenseInt8SharedBytes<kBM, kBN, kStages>() > 48U * 1024U) {
    static device::PerDeviceMaxSmem smem_cache;
    const cudaError_t attr_err = smem_cache.EnsureCurrentDevice(
        Pq2_0DenseInt8PipeKernel<kBM, kBN, kStages, kMinBlocks>, static_cast<int>(smem));
    if (attr_err != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  const dim3 grid(Blocks(a.outputs, static_cast<std::uint32_t>(kBN)),
                  Blocks(a.rows, static_cast<std::uint32_t>(kBM)));
  const std::uint32_t l2_group = Pq2DensePipeL2Group(grid.y, kBM, a.w.k);
  Pq2_0DenseInt8PipeKernel<kBM, kBN, kStages, kMinBlocks>
      <<<grid, kPq2PipeThreads, smem, s>>>(a, a_q8, a_d, l2_group);
  return true;
}

}  // namespace

Status LaunchPq2_0DensePipe(const Args& a, Stream stream) {
  if (a.rows == 0 || a.outputs == 0 || a.w.k == 0) return {};
  if (a.prepared == nullptr) return std::unexpected("pq2 dense pipe: missing scratch");
  auto* s = static_cast<cudaStream_t>(stream);
  const std::uint64_t q_bytes =
      ((static_cast<std::uint64_t>(a.rows) * a.w.k + 255U) / 256U) * 256U;
  auto* const q_buf = static_cast<std::uint8_t*>(a.prepared);
  auto* const d_buf = reinterpret_cast<float*>(q_buf + q_bytes);

  const std::uint64_t total_blocks = static_cast<std::uint64_t>(a.rows) * (a.w.k >> 5U);
  const auto q_grid =
      static_cast<unsigned>(std::min<std::uint64_t>((total_blocks + 31U) / 32U, 65535U));
  if (a.x_bf16 != nullptr) {
    QuantizePq2Int8Kernel<true><<<q_grid, 256, 0, s>>>(
        nullptr, static_cast<const __nv_bfloat16*>(a.x_bf16), a.x_stride, a.rows, a.w.k,
        reinterpret_cast<std::uint32_t*>(q_buf), d_buf);
  } else {
    QuantizePq2Int8Kernel<false><<<q_grid, 256, 0, s>>>(
        a.x, nullptr, a.x_stride, a.rows, a.w.k, reinterpret_cast<std::uint32_t*>(q_buf), d_buf);
  }
  if (LaunchPq2Int8PipeInst<kPq2PipeBM, kPq2PipeBN, 2, 2>(a, q_buf, d_buf, s)) {
    return Launched("llmp.decode.pq2_dense_pipe");
  }
  if (LaunchPq2Int8PipeInst<kPq2PipeBM, kPq2PipeBN, 2, 1>(a, q_buf, d_buf, s)) {
    return Launched("llmp.decode.pq2_dense_pipe");
  }
  return std::unexpected("pq2 dense pipe: device shared memory insufficient");
}

}  // namespace llmp::kernels::decode
