// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// Block-quantized KV cache flash-attention (kv_quant.h FlashAttnVecQuant):
//   - GQA-packed split-K FP16 tensor-core MMA decode kernel (rows 1..15,
//     D 64/128, GQA >= 3, cells >= 1024) that packs up to 16 GQA query heads
//     per row into an m16 tile, dequantizes Bc=64 Q8_0/Q4_0 KV tiles on-chip
//     into a single reused 17 KiB shared-memory buffer (reading K and V ONCE
//     across all GQA heads!), and runs mma.sync.aligned.m16n8k16 with
//     wave-aligned split-K SM saturation and per-row mask skipping.
//   - On-chip dequant FP16 tensor-core MMA prefill kernel (rows >= 16, D 64/128)
//     that decodes Bc=32 KV tiles directly into shared memory (zero device-memory
//     expansion) and runs mma.sync.aligned.m16n8k16 with causal tile skipping.
//   - Pinned GGML vector kernel (fattn-vec.cuh) for short L2-resident decode
//     (cells < 1024 or GQA <= 2), D 256, and D 512.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <string>

#include "base/bytes.h"
#include "execution/registry.h"
#include "fattn-vec.cuh"
#include "kernels/device/float_formats.cuh"
#include "kernels/ggml/fattn_vec_plan.h"
#include "kernels/ggml/kv_quant.h"
#include "kernels/ggml/ops.h"

DECL_FATTN_VEC_CASE(64, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
DECL_FATTN_VEC_CASE(128, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
DECL_FATTN_VEC_CASE(256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
DECL_FATTN_VEC_CASE(512, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
DECL_FATTN_VEC_CASE(64, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);
DECL_FATTN_VEC_CASE(128, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);
DECL_FATTN_VEC_CASE(256, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);

namespace llmp::kernels::ggml {
namespace {

constexpr std::uint32_t kMaxDecodeSplits = 64;
constexpr std::uint32_t kMinCellsPerSplit = 128;

struct QuantAttnArgs {
  const char* q;
  const char* k;
  const char* v;
  const __half* mask;
  const float* sinks;
  float* out;
  float* partial;  // split-K buffer when splits > 1: [rows, heads, splits, D + 2]
  std::uint64_t q_nb1;
  std::uint64_t q_nb2;
  std::uint64_t k_nb1;
  std::uint64_t k_nb2;
  std::uint64_t v_nb1;
  std::uint64_t v_nb2;
  std::uint64_t mask_row_elems;
  std::uint32_t rows;
  std::uint32_t heads;
  std::uint32_t kv_heads;
  std::uint32_t gqa_ratio;
  std::uint32_t cells;
  std::uint32_t splits;
  float scale;
  float softcap;
};

__device__ __forceinline__ std::uint32_t PackHalf2U32(__half a, __half b) {
  const __half2 h = __halves2half2(a, b);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

__device__ __forceinline__ std::uint32_t PackFloat2ToHalf2U32(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void MmaM16N8K16(float& d0, float& d1, float& d2, float& d3,
                                            std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                                            std::uint32_t a3, std::uint32_t b0, std::uint32_t b1,
                                            float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
#endif

// Cooperatively dequantize kRows rows of Q8_0, Q4_0, Q4_1, or NVFP4 into
// smem[kRows][kDStride] using 128 threads (4 threads per 32-value chunk ->
// 32 chunks per iteration).
template <int D, int kRows, int kDStride, ggml_type kType>
__device__ __forceinline__ void DequantTileToSmem(const char* head_ptr, std::uint64_t row_stride,
                                                  std::uint32_t kv0, std::uint32_t c_end,
                                                  __half (*smem)[kDStride], int tid) {
  constexpr int kBlocksPerRow = D / 32;
  constexpr int kTotalBlocks = kRows * kBlocksPerRow;
  constexpr int kBlocksPerIter = 32;  // 128 threads / 4 threads per 32-value chunk
  const int blk_in_iter = tid >> 2;
  const int sub4 = tid & 3;

#pragma unroll
  for (int b0 = 0; b0 < kTotalBlocks; b0 += kBlocksPerIter) {
    const int bidx = b0 + blk_in_iter;
    const int kv_local = bidx / kBlocksPerRow;
    const int d_blk = bidx % kBlocksPerRow;
    const std::uint32_t c_idx = kv0 + kv_local;
    __half* dst = &smem[kv_local][d_blk * 32];
    if (c_idx >= c_end) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        reinterpret_cast<__half2*>(dst)[sub4 * 4 + j] = __floats2half2_rn(0.0f, 0.0f);
      }
      continue;
    }
    const char* row_ptr = head_ptr + c_idx * row_stride;
    if constexpr (kType == GGML_TYPE_Q8_0) {
      const auto* b = reinterpret_cast<const block_q8_0*>(row_ptr) + d_blk;
      const float d = __half2float(b->d);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const std::uint16_t w = reinterpret_cast<const std::uint16_t*>(b->qs)[sub4 * 4 + j];
        const float f0 = d * static_cast<float>(static_cast<std::int8_t>(w & 0xFFU));
        const float f1 = d * static_cast<float>(static_cast<std::int8_t>(w >> 8U));
        reinterpret_cast<__half2*>(dst)[sub4 * 4 + j] = __floats2half2_rn(f0, f1);
      }
    } else if constexpr (kType == GGML_TYPE_Q4_1) {
      const auto* b = reinterpret_cast<const block_q4_1*>(row_ptr) + d_blk;
      const auto* dm = reinterpret_cast<const __half*>(&b->dm);
      const float d = __half2float(dm[0]);
      const float m = __half2float(dm[1]);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const std::uint16_t w = reinterpret_cast<const std::uint16_t*>(b->qs)[sub4 * 2 + j];
        const float l0 = fmaf(d, static_cast<float>(w & 0x0FU), m);
        const float l1 = fmaf(d, static_cast<float>((w >> 8U) & 0x0FU), m);
        const float h0 = fmaf(d, static_cast<float>((w >> 4U) & 0x0FU), m);
        const float h1 = fmaf(d, static_cast<float>((w >> 12U) & 0x0FU), m);
        reinterpret_cast<__half2*>(dst)[sub4 * 2 + j] = __floats2half2_rn(l0, l1);
        reinterpret_cast<__half2*>(dst)[8 + sub4 * 2 + j] = __floats2half2_rn(h0, h1);
      }
    } else if constexpr (kType == GGML_TYPE_NVFP4) {
      // block_nvfp4: 64 values = 4 sub-blocks of 16 (4 UE4M3 scales + 32 code bytes).
      // Each 32-value d_blk covers 2 sub-blocks; sub4 handles 8 values (4 bytes) in one sub-block.
      const int nblk = d_blk >> 1;
      const int sb_local = sub4 >> 1;
      const int sb = ((d_blk & 1) << 1) + sb_local;
      const int k_off = (sub4 & 1) * 4;
      const auto* b = reinterpret_cast<const block_nvfp4*>(row_ptr) + nblk;
      const std::uint8_t s_byte = b->d[sb];
      __half* sb_dst = dst + (sb_local * 16);
#if defined(LLMP_PRECISION_E2M1_CVT)
      __half2 s2;
      if ((s_byte & 0x80U) == 0U) {
        const __half_raw sh = __nv_cvt_fp8_to_halfraw(s_byte, __NV_E4M3);
        s2 = __half2(__half2_raw{sh.x, sh.x});
      } else {
        s2 = __float2half2_rn(precision::Ue4m3(s_byte));
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const std::uint8_t q0 = b->qs[(sb * 8) + k_off + (2 * j)];
        const std::uint8_t q1 = b->qs[(sb * 8) + k_off + (2 * j) + 1];
        const __half2 p0 = __hmul2(precision::E2m1x2(q0), s2);
        const __half2 p1 = __hmul2(precision::E2m1x2(q1), s2);
        reinterpret_cast<__half2*>(sb_dst)[(sub4 & 1) * 2 + j] = __lows2half2(p0, p1);
        reinterpret_cast<__half2*>(sb_dst)[4 + (sub4 & 1) * 2 + j] = __highs2half2(p0, p1);
      }
#else
      const float scale = precision::Ue4m3(s_byte);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const std::uint8_t q0 = b->qs[(sb * 8) + k_off + (2 * j)];
        const std::uint8_t q1 = b->qs[(sb * 8) + k_off + (2 * j) + 1];
        const float l0 = precision::E2m1(q0 & 0x0FU) * scale;
        const float l1 = precision::E2m1(q1 & 0x0FU) * scale;
        const float h0 = precision::E2m1(q0 >> 4U) * scale;
        const float h1 = precision::E2m1(q1 >> 4U) * scale;
        reinterpret_cast<__half2*>(sb_dst)[(sub4 & 1) * 2 + j] = __floats2half2_rn(l0, l1);
        reinterpret_cast<__half2*>(sb_dst)[4 + (sub4 & 1) * 2 + j] = __floats2half2_rn(h0, h1);
      }
#endif
    } else {
      const auto* b = reinterpret_cast<const block_q4_0*>(row_ptr) + d_blk;
      const float d = __half2float(b->d);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const std::uint16_t w = reinterpret_cast<const std::uint16_t*>(b->qs)[sub4 * 2 + j];
        const float l0 = d * static_cast<float>(static_cast<int>(w & 0x0FU) - 8);
        const float l1 = d * static_cast<float>(static_cast<int>((w >> 8U) & 0x0FU) - 8);
        const float h0 = d * static_cast<float>(static_cast<int>((w >> 4U) & 0x0FU) - 8);
        const float h1 = d * static_cast<float>(static_cast<int>((w >> 12U) & 0x0FU) - 8);
        reinterpret_cast<__half2*>(dst)[sub4 * 2 + j] = __floats2half2_rn(l0, l1);
        reinterpret_cast<__half2*>(dst)[8 + sub4 * 2 + j] = __floats2half2_rn(h0, h1);
      }
    }
  }
}

// ----------------------------------------- GQA-Packed Split-K MMA Decode Kernel

// Per-row GQA-packed decode: each CTA handles ONE query row, ONE KV head, ONE
// split, and up to 16 GQA query heads (so distinct streams in C2/C4 skip each
// other's masked KV cells independently).
// 4 warps (128 threads) split Bc = 64 KV cells (16 cells/warp) per iteration,
// reusing one 17 KiB smem.kv[64][D+8] buffer for K then V (zero extra VRAM,
// zero register spills).
template <int D, ggml_type kType, bool kHasSoftcap>
__global__ void QuantDecodeMmaKernel(const __grid_constant__ QuantAttnArgs a) {
  ggml_cuda_pdl_sync();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kWarps = 4;
  constexpr int kBc = 64;
  constexpr int kDStride = D + 8;
  constexpr int kKSteps = D / 16;  // 4 (D64), 8 (D128)
  constexpr int kDTiles = D / 8;   // 8 (D64), 16 (D128)

  const std::uint32_t kv_head = blockIdx.x;
  const std::uint32_t split = blockIdx.y;
  const std::uint32_t gqa_tiles = (a.gqa_ratio + 15U) / 16U;
  const std::uint32_t row = blockIdx.z / gqa_tiles;
  const std::uint32_t gqa_base = (blockIdx.z % gqa_tiles) * 16U;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;        // 0..7
  const int tid_in_group = lane & 3;  // 0..3

  const std::uint32_t g0 = gqa_base + group;
  const std::uint32_t g1 = g0 + 8U;
  const bool valid0 = g0 < a.gqa_ratio;
  const bool valid1 = g1 < a.gqa_ratio;
  const std::uint32_t head0 = valid0 ? (kv_head * a.gqa_ratio + g0) : 0U;
  const std::uint32_t head1 = valid1 ? (kv_head * a.gqa_ratio + g1) : 0U;

  // Load Q fragments into registers once (pre-scaled by a.scale).
  std::uint32_t q_frag[kKSteps][4];
  const float* q_ptr0 =
      valid0 ? reinterpret_cast<const float*>(a.q + row * a.q_nb1 + head0 * a.q_nb2) : nullptr;
  const float* q_ptr1 =
      valid1 ? reinterpret_cast<const float*>(a.q + row * a.q_nb1 + head1 * a.q_nb2) : nullptr;
#pragma unroll
  for (int ks = 0; ks < kKSteps; ++ks) {
    const int k0 = ks * 16 + tid_in_group * 2;
    const int k1 = k0 + 8;
    if (q_ptr0 != nullptr) {
      q_frag[ks][0] = PackFloat2ToHalf2U32(q_ptr0[k0] * a.scale, q_ptr0[k0 + 1] * a.scale);
      q_frag[ks][2] = PackFloat2ToHalf2U32(q_ptr0[k1] * a.scale, q_ptr0[k1 + 1] * a.scale);
    } else {
      q_frag[ks][0] = 0U;
      q_frag[ks][2] = 0U;
    }
    if (q_ptr1 != nullptr) {
      q_frag[ks][1] = PackFloat2ToHalf2U32(q_ptr1[k0] * a.scale, q_ptr1[k0 + 1] * a.scale);
      q_frag[ks][3] = PackFloat2ToHalf2U32(q_ptr1[k1] * a.scale, q_ptr1[k1 + 1] * a.scale);
    } else {
      q_frag[ks][1] = 0U;
      q_frag[ks][3] = 0U;
    }
  }

  float o_acc[kDTiles][4];
#pragma unroll
  for (int dt = 0; dt < kDTiles; ++dt) {
    o_acc[dt][0] = 0.0f;
    o_acc[dt][1] = 0.0f;
    o_acc[dt][2] = 0.0f;
    o_acc[dt][3] = 0.0f;
  }
  float m0 = -INFINITY;
  float m1 = -INFINITY;
  float l0 = 0.0f;
  float l1 = 0.0f;

  // Union shared memory: reused for K tile, V tile, and final 4-warp merge.
  union SharedBuf {
    __half kv[kBc][kDStride];
    float merge[kWarps][8][D];
  };
  __shared__ SharedBuf smem;
  __shared__ float smem_m[kWarps][16];
  __shared__ float smem_l[kWarps][16];

  const std::uint32_t cells_per_split =
      ((a.cells + a.splits - 1) / a.splits + (kBc - 1)) & ~(kBc - 1);
  const std::uint32_t c_begin = split * cells_per_split;
  const std::uint32_t c_end = min(c_begin + cells_per_split, a.cells);

  const char* k_head_ptr = a.k + kv_head * a.k_nb2;
  const char* v_head_ptr = a.v + kv_head * a.v_nb2;
  const __half* mask_row = a.mask + row * a.mask_row_elems;
  const float inv_softcap = kHasSoftcap ? (1.0f / a.softcap) : 0.0f;

  for (std::uint32_t kv0 = c_begin; kv0 < c_end; kv0 += kBc) {
    // Fast single-row mask tile skip across [kv0, kv0 + 64).
    bool tile_visible = false;
    if (tid < kBc && (kv0 + tid) < c_end) {
      const float mv = __half2float(mask_row[kv0 + tid]);
      tile_visible = !(isinf(mv) && mv < 0.0f);
    }
    if (!__syncthreads_or(tile_visible)) {
      continue;
    }

    // 1. Dequantize 64 K rows into smem.kv.
    DequantTileToSmem<D, kBc, kDStride, kType>(k_head_ptr, a.k_nb1, kv0, c_end, smem.kv, tid);
    __syncthreads();

    // 2. Each warp computes S = Q @ K_warp^T for its 16 KV cells (2 n-tiles of 8).
    const int warp_kv_base = warp * 16;
    float s_acc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      s_acc[nt][0] = 0.0f;
      s_acc[nt][1] = 0.0f;
      s_acc[nt][2] = 0.0f;
      s_acc[nt][3] = 0.0f;
      const int kv_n = warp_kv_base + nt * 8 + group;
#pragma unroll
      for (int ks = 0; ks < kKSteps; ++ks) {
        const int k0 = ks * 16 + tid_in_group * 2;
        const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&smem.kv[kv_n][k0]);
        const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(&smem.kv[kv_n][k0 + 8]);
        MmaM16N8K16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3], q_frag[ks][0],
                    q_frag[ks][1], q_frag[ks][2], q_frag[ks][3], b0, b1, s_acc[nt][0], s_acc[nt][1],
                    s_acc[nt][2], s_acc[nt][3]);
      }
    }

    // 3. Softcap + mask + online softmax over warp's 16 KV cells.
    float row_max0 = -INFINITY;
    float row_max1 = -INFINITY;
    const __half* mask_p = mask_row + kv0 + warp_kv_base;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c0 = nt * 8 + tid_in_group * 2;
      const int c1 = c0 + 1;
      const float mb0 = (kv0 + warp_kv_base + c0) < c_end ? __half2float(mask_p[c0]) : -INFINITY;
      const float mb1 = (kv0 + warp_kv_base + c1) < c_end ? __half2float(mask_p[c1]) : -INFINITY;
      if constexpr (kHasSoftcap) {
        s_acc[nt][0] = a.softcap * tanhf(s_acc[nt][0] * inv_softcap);
        s_acc[nt][1] = a.softcap * tanhf(s_acc[nt][1] * inv_softcap);
        s_acc[nt][2] = a.softcap * tanhf(s_acc[nt][2] * inv_softcap);
        s_acc[nt][3] = a.softcap * tanhf(s_acc[nt][3] * inv_softcap);
      }
      s_acc[nt][0] = valid0 ? (s_acc[nt][0] + mb0) : -INFINITY;
      s_acc[nt][1] = valid0 ? (s_acc[nt][1] + mb1) : -INFINITY;
      s_acc[nt][2] = valid1 ? (s_acc[nt][2] + mb0) : -INFINITY;
      s_acc[nt][3] = valid1 ? (s_acc[nt][3] + mb1) : -INFINITY;
      row_max0 = fmaxf(row_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
      row_max1 = fmaxf(row_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
    }
    row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xFFFFFFFFU, row_max0, 1));
    row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xFFFFFFFFU, row_max0, 2));
    row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xFFFFFFFFU, row_max1, 1));
    row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xFFFFFFFFU, row_max1, 2));

    const float m0_new = fmaxf(m0, row_max0);
    const float m1_new = fmaxf(m1, row_max1);
    const float exp_old0 = (isinf(m0) || isinf(m0_new)) ? 0.0f : expf(m0 - m0_new);
    const float exp_old1 = (isinf(m1) || isinf(m1_new)) ? 0.0f : expf(m1 - m1_new);
    m0 = m0_new;
    m1 = m1_new;

#pragma unroll
    for (int dt = 0; dt < kDTiles; ++dt) {
      o_acc[dt][0] *= exp_old0;
      o_acc[dt][1] *= exp_old0;
      o_acc[dt][2] *= exp_old1;
      o_acc[dt][3] *= exp_old1;
    }

    const float p00 = (isinf(s_acc[0][0]) && s_acc[0][0] < 0.0f) ? 0.0f : expf(s_acc[0][0] - m0);
    const float p01 = (isinf(s_acc[0][1]) && s_acc[0][1] < 0.0f) ? 0.0f : expf(s_acc[0][1] - m0);
    const float p02 = (isinf(s_acc[0][2]) && s_acc[0][2] < 0.0f) ? 0.0f : expf(s_acc[0][2] - m1);
    const float p03 = (isinf(s_acc[0][3]) && s_acc[0][3] < 0.0f) ? 0.0f : expf(s_acc[0][3] - m1);
    const float p10 = (isinf(s_acc[1][0]) && s_acc[1][0] < 0.0f) ? 0.0f : expf(s_acc[1][0] - m0);
    const float p11 = (isinf(s_acc[1][1]) && s_acc[1][1] < 0.0f) ? 0.0f : expf(s_acc[1][1] - m0);
    const float p12 = (isinf(s_acc[1][2]) && s_acc[1][2] < 0.0f) ? 0.0f : expf(s_acc[1][2] - m1);
    const float p13 = (isinf(s_acc[1][3]) && s_acc[1][3] < 0.0f) ? 0.0f : expf(s_acc[1][3] - m1);

    float row_sum0 = (p00 + p01) + (p10 + p11);
    float row_sum1 = (p02 + p03) + (p12 + p13);
    row_sum0 += __shfl_xor_sync(0xFFFFFFFFU, row_sum0, 1);
    row_sum0 += __shfl_xor_sync(0xFFFFFFFFU, row_sum0, 2);
    row_sum1 += __shfl_xor_sync(0xFFFFFFFFU, row_sum1, 1);
    row_sum1 += __shfl_xor_sync(0xFFFFFFFFU, row_sum1, 2);
    l0 = l0 * exp_old0 + row_sum0;
    l1 = l1 * exp_old1 + row_sum1;

    const std::uint32_t pf0 = PackFloat2ToHalf2U32(p00, p01);
    const std::uint32_t pf1 = PackFloat2ToHalf2U32(p02, p03);
    const std::uint32_t pf2 = PackFloat2ToHalf2U32(p10, p11);
    const std::uint32_t pf3 = PackFloat2ToHalf2U32(p12, p13);

    // 4. Reuse smem.kv for 64 V rows, then O += P @ V_warp.
    __syncthreads();
    DequantTileToSmem<D, kBc, kDStride, kType>(v_head_ptr, a.v_nb1, kv0, c_end, smem.kv, tid);
    __syncthreads();

#pragma unroll
    for (int dt = 0; dt < kDTiles; ++dt) {
      const int d_col = dt * 8 + group;
      const int k0 = warp_kv_base + tid_in_group * 2;
      const std::uint32_t vb0 = PackHalf2U32(smem.kv[k0][d_col], smem.kv[k0 + 1][d_col]);
      const std::uint32_t vb1 = PackHalf2U32(smem.kv[k0 + 8][d_col], smem.kv[k0 + 9][d_col]);
      MmaM16N8K16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3], pf0, pf1, pf2, pf3, vb0,
                  vb1, o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
    }
    __syncthreads();
  }

  // Merge across the 4 warps in two 8-row passes reusing smem.merge[4][8][D].
  if (tid_in_group == 0) {
    smem_m[warp][group] = m0;
    smem_l[warp][group] = l0;
    smem_m[warp][group + 8] = m1;
    smem_l[warp][group + 8] = l1;
  }

  constexpr int kElemsPerLane = D / 32;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) {
      if (gqa_base + 8U >= a.gqa_ratio) break;
      __syncthreads();
    }
#pragma unroll
    for (int dt = 0; dt < kDTiles; ++dt) {
      const int d0 = dt * 8 + tid_in_group * 2;
      if (pass == 0) {
        smem.merge[warp][group][d0] = o_acc[dt][0];
        smem.merge[warp][group][d0 + 1] = o_acc[dt][1];
      } else {
        smem.merge[warp][group][d0] = o_acc[dt][2];
        smem.merge[warp][group][d0 + 1] = o_acc[dt][3];
      }
    }
    __syncthreads();

    // All 4 warps merge 2 rows each (8 rows total per pass).
#pragma unroll
    for (int sub_r = 0; sub_r < 2; ++sub_r) {
      const int local_r = warp * 2 + sub_r;
      const int m_idx = pass * 8 + local_r;
      const std::uint32_t g = gqa_base + static_cast<std::uint32_t>(m_idx);
      if (g >= a.gqa_ratio) continue;

      const std::uint32_t head = kv_head * a.gqa_ratio + g;
      float g_m = (a.splits == 1 && a.sinks != nullptr) ? a.sinks[head] : -INFINITY;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        g_m = fmaxf(g_m, smem_m[w][m_idx]);
      }
      float g_l =
          (a.splits == 1 && a.sinks != nullptr && !isinf(g_m)) ? expf(a.sinks[head] - g_m) : 0.0f;
      float w_scale[kWarps];
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        const float s =
            (smem_l[w][m_idx] > 0.0f && !isinf(g_m)) ? expf(smem_m[w][m_idx] - g_m) : 0.0f;
        w_scale[w] = s;
        g_l += smem_l[w][m_idx] * s;
      }

      if (a.splits == 1) {
        const float inv_l = g_l > 0.0f ? (1.0f / g_l) : 0.0f;
        float* dst = a.out + (std::uint64_t{row} * a.heads + head) * D;
#pragma unroll
        for (int e = 0; e < kElemsPerLane; ++e) {
          const int d = lane * kElemsPerLane + e;
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < kWarps; ++w) {
            sum = fmaf(smem.merge[w][local_r][d], w_scale[w], sum);
          }
          dst[d] = sum * inv_l;
        }
      } else {
        const std::uint64_t p_slot = (std::uint64_t{row} * a.heads + head) * a.splits + split;
        float* p_dst = a.partial + p_slot * (D + 2);
        if (lane == 0) {
          p_dst[0] = g_m;
          p_dst[1] = g_l;
        }
#pragma unroll
        for (int e = 0; e < kElemsPerLane; ++e) {
          const int d = lane * kElemsPerLane + e;
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < kWarps; ++w) {
            sum = fmaf(smem.merge[w][local_r][d], w_scale[w], sum);
          }
          p_dst[2 + d] = sum;
        }
      }
    }
  }
#else
  (void)a;
#endif
  ggml_cuda_pdl_lc();
}

template <int D>
__global__ void QuantDecodeCombineKernel(const float* partial, const float* sinks, float* out,
                                         std::uint32_t heads, std::uint32_t splits) {
  ggml_cuda_pdl_sync();
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t row = blockIdx.y;
  const int lane = threadIdx.x;
  constexpr int kElemsPerLane = D / 32;

  const std::uint64_t base_slot = (std::uint64_t{row} * heads + head) * splits;
  const float* p_base = partial + base_slot * (D + 2);

  float g_m = (sinks != nullptr) ? sinks[head] : -INFINITY;
  for (std::uint32_t s = 0; s < splits; ++s) {
    g_m = fmaxf(g_m, p_base[s * (D + 2) + 0]);
  }
  float g_l = (sinks != nullptr && !isinf(g_m)) ? expf(sinks[head] - g_m) : 0.0f;
  float acc[kElemsPerLane];
#pragma unroll
  for (int e = 0; e < kElemsPerLane; ++e) acc[e] = 0.0f;

  for (std::uint32_t s = 0; s < splits; ++s) {
    const float* ps = p_base + s * (D + 2);
    const float sm = ps[0];
    const float sl = ps[1];
    if (sl > 0.0f && !isinf(g_m)) {
      const float w = expf(sm - g_m);
      g_l += sl * w;
#pragma unroll
      for (int e = 0; e < kElemsPerLane; ++e) {
        acc[e] = fmaf(ps[2 + lane * kElemsPerLane + e], w, acc[e]);
      }
    }
  }

  const float inv_l = g_l > 0.0f ? (1.0f / g_l) : 0.0f;
  float* dst = out + (std::uint64_t{row} * heads + head) * D;
#pragma unroll
  for (int e = 0; e < kElemsPerLane; ++e) {
    dst[lane * kElemsPerLane + e] = acc[e] * inv_l;
  }
  ggml_cuda_pdl_lc();
}

// ------------------------------------- On-Chip Dequant Tensor-Core MMA Prefill

template <int D, ggml_type kType, bool kHasSoftcap>
__global__ void QuantPrefillMmaKernel(const __grid_constant__ QuantAttnArgs a) {
  ggml_cuda_pdl_sync();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kBr = 64;
  constexpr int kBc = 32;
  constexpr int kDStride = D + 8;
  constexpr int kKSteps = D / 16;   // 4 (D64), 8 (D128)
  constexpr int kDTiles = D / 8;    // 8 (D64), 16 (D128)
  constexpr int kNTiles = kBc / 8;  // 4

  const std::uint32_t q_tile = blockIdx.x;
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t kv_head = head / a.gqa_ratio;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int tid_in_group = lane & 3;

  const std::uint32_t q_row_base = q_tile * kBr;
  const std::uint32_t r0 = q_row_base + warp * 16 + group;
  const std::uint32_t r1 = r0 + 8;

  std::uint32_t q_frag[kKSteps][4];
  const float* q_ptr0 =
      (r0 < a.rows) ? reinterpret_cast<const float*>(a.q + r0 * a.q_nb1 + head * a.q_nb2) : nullptr;
  const float* q_ptr1 =
      (r1 < a.rows) ? reinterpret_cast<const float*>(a.q + r1 * a.q_nb1 + head * a.q_nb2) : nullptr;
#pragma unroll
  for (int ks = 0; ks < kKSteps; ++ks) {
    const int k0 = ks * 16 + tid_in_group * 2;
    const int k1 = k0 + 8;
    if (q_ptr0 != nullptr) {
      q_frag[ks][0] = PackFloat2ToHalf2U32(q_ptr0[k0] * a.scale, q_ptr0[k0 + 1] * a.scale);
      q_frag[ks][2] = PackFloat2ToHalf2U32(q_ptr0[k1] * a.scale, q_ptr0[k1 + 1] * a.scale);
    } else {
      q_frag[ks][0] = 0U;
      q_frag[ks][2] = 0U;
    }
    if (q_ptr1 != nullptr) {
      q_frag[ks][1] = PackFloat2ToHalf2U32(q_ptr1[k0] * a.scale, q_ptr1[k0 + 1] * a.scale);
      q_frag[ks][3] = PackFloat2ToHalf2U32(q_ptr1[k1] * a.scale, q_ptr1[k1 + 1] * a.scale);
    } else {
      q_frag[ks][1] = 0U;
      q_frag[ks][3] = 0U;
    }
  }

  float o_acc[kDTiles][4];
#pragma unroll
  for (int dt = 0; dt < kDTiles; ++dt) {
    o_acc[dt][0] = 0.0f;
    o_acc[dt][1] = 0.0f;
    o_acc[dt][2] = 0.0f;
    o_acc[dt][3] = 0.0f;
  }
  float m0 = -INFINITY;
  float m1 = -INFINITY;
  float l0 = 0.0f;
  float l1 = 0.0f;

  __shared__ __half smem_k[kBc][kDStride];
  __shared__ __half smem_v[kBc][kDStride];

  const char* k_head_ptr = a.k + kv_head * a.k_nb2;
  const char* v_head_ptr = a.v + kv_head * a.v_nb2;
  const float inv_softcap = kHasSoftcap ? (1.0f / a.softcap) : 0.0f;

  for (std::uint32_t kv0 = 0; kv0 < a.cells; kv0 += kBc) {
    bool tile_visible = false;
    {
      const std::uint32_t m_row_local = tid >> 1;
      const std::uint32_t m_col_half = (tid & 1) * 16;
      const std::uint32_t m_row = q_row_base + m_row_local;
      if (m_row < a.rows) {
        const __half* mp = a.mask + m_row * a.mask_row_elems + kv0 + m_col_half;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
          const float mv = __half2float(mp[c]);
          if (!(isinf(mv) && mv < 0.0f)) {
            tile_visible = true;
            break;
          }
        }
      }
    }
    if (!__syncthreads_or(tile_visible)) {
      continue;
    }

    DequantTileToSmem<D, kBc, kDStride, kType>(k_head_ptr, a.k_nb1, kv0, a.cells, smem_k, tid);
    DequantTileToSmem<D, kBc, kDStride, kType>(v_head_ptr, a.v_nb1, kv0, a.cells, smem_v, tid);
    __syncthreads();

    float s_acc[kNTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      s_acc[nt][0] = 0.0f;
      s_acc[nt][1] = 0.0f;
      s_acc[nt][2] = 0.0f;
      s_acc[nt][3] = 0.0f;
      const int kv_n = nt * 8 + group;
#pragma unroll
      for (int ks = 0; ks < kKSteps; ++ks) {
        const int k0 = ks * 16 + tid_in_group * 2;
        const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&smem_k[kv_n][k0]);
        const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(&smem_k[kv_n][k0 + 8]);
        MmaM16N8K16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3], q_frag[ks][0],
                    q_frag[ks][1], q_frag[ks][2], q_frag[ks][3], b0, b1, s_acc[nt][0], s_acc[nt][1],
                    s_acc[nt][2], s_acc[nt][3]);
      }
    }

    float row_max0 = -INFINITY;
    float row_max1 = -INFINITY;
    const __half* mask_p0 = (r0 < a.rows) ? (a.mask + r0 * a.mask_row_elems + kv0) : nullptr;
    const __half* mask_p1 = (r1 < a.rows) ? (a.mask + r1 * a.mask_row_elems + kv0) : nullptr;
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int c0 = nt * 8 + tid_in_group * 2;
      const int c1 = c0 + 1;
      if constexpr (kHasSoftcap) {
        s_acc[nt][0] = a.softcap * tanhf(s_acc[nt][0] * inv_softcap);
        s_acc[nt][1] = a.softcap * tanhf(s_acc[nt][1] * inv_softcap);
        s_acc[nt][2] = a.softcap * tanhf(s_acc[nt][2] * inv_softcap);
        s_acc[nt][3] = a.softcap * tanhf(s_acc[nt][3] * inv_softcap);
      }
      if (mask_p0 != nullptr) {
        s_acc[nt][0] += __half2float(mask_p0[c0]);
        s_acc[nt][1] += __half2float(mask_p0[c1]);
      } else {
        s_acc[nt][0] = -INFINITY;
        s_acc[nt][1] = -INFINITY;
      }
      if (mask_p1 != nullptr) {
        s_acc[nt][2] += __half2float(mask_p1[c0]);
        s_acc[nt][3] += __half2float(mask_p1[c1]);
      } else {
        s_acc[nt][2] = -INFINITY;
        s_acc[nt][3] = -INFINITY;
      }
      row_max0 = fmaxf(row_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
      row_max1 = fmaxf(row_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
    }
    row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xFFFFFFFFU, row_max0, 1));
    row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xFFFFFFFFU, row_max0, 2));
    row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xFFFFFFFFU, row_max1, 1));
    row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xFFFFFFFFU, row_max1, 2));

    const float m0_new = fmaxf(m0, row_max0);
    const float m1_new = fmaxf(m1, row_max1);
    const float exp_old0 = (isinf(m0) || isinf(m0_new)) ? 0.0f : expf(m0 - m0_new);
    const float exp_old1 = (isinf(m1) || isinf(m1_new)) ? 0.0f : expf(m1 - m1_new);
    m0 = m0_new;
    m1 = m1_new;

#pragma unroll
    for (int dt = 0; dt < kDTiles; ++dt) {
      o_acc[dt][0] *= exp_old0;
      o_acc[dt][1] *= exp_old0;
      o_acc[dt][2] *= exp_old1;
      o_acc[dt][3] *= exp_old1;
    }

    float row_sum0 = 0.0f;
    float row_sum1 = 0.0f;
    std::uint32_t p_frag[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int nt0 = ks * 2;
      const int nt1 = nt0 + 1;
      const float p00 =
          (isinf(s_acc[nt0][0]) && s_acc[nt0][0] < 0.0f) ? 0.0f : expf(s_acc[nt0][0] - m0);
      const float p01 =
          (isinf(s_acc[nt0][1]) && s_acc[nt0][1] < 0.0f) ? 0.0f : expf(s_acc[nt0][1] - m0);
      const float p02 =
          (isinf(s_acc[nt0][2]) && s_acc[nt0][2] < 0.0f) ? 0.0f : expf(s_acc[nt0][2] - m1);
      const float p03 =
          (isinf(s_acc[nt0][3]) && s_acc[nt0][3] < 0.0f) ? 0.0f : expf(s_acc[nt0][3] - m1);
      const float p10 =
          (isinf(s_acc[nt1][0]) && s_acc[nt1][0] < 0.0f) ? 0.0f : expf(s_acc[nt1][0] - m0);
      const float p11 =
          (isinf(s_acc[nt1][1]) && s_acc[nt1][1] < 0.0f) ? 0.0f : expf(s_acc[nt1][1] - m0);
      const float p12 =
          (isinf(s_acc[nt1][2]) && s_acc[nt1][2] < 0.0f) ? 0.0f : expf(s_acc[nt1][2] - m1);
      const float p13 =
          (isinf(s_acc[nt1][3]) && s_acc[nt1][3] < 0.0f) ? 0.0f : expf(s_acc[nt1][3] - m1);

      row_sum0 += (p00 + p01) + (p10 + p11);
      row_sum1 += (p02 + p03) + (p12 + p13);

      p_frag[ks][0] = PackFloat2ToHalf2U32(p00, p01);
      p_frag[ks][1] = PackFloat2ToHalf2U32(p02, p03);
      p_frag[ks][2] = PackFloat2ToHalf2U32(p10, p11);
      p_frag[ks][3] = PackFloat2ToHalf2U32(p12, p13);
    }
    row_sum0 += __shfl_xor_sync(0xFFFFFFFFU, row_sum0, 1);
    row_sum0 += __shfl_xor_sync(0xFFFFFFFFU, row_sum0, 2);
    row_sum1 += __shfl_xor_sync(0xFFFFFFFFU, row_sum1, 1);
    row_sum1 += __shfl_xor_sync(0xFFFFFFFFU, row_sum1, 2);
    l0 = l0 * exp_old0 + row_sum0;
    l1 = l1 * exp_old1 + row_sum1;

#pragma unroll
    for (int dt = 0; dt < kDTiles; ++dt) {
      const int d_col = dt * 8 + group;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k0 = ks * 16 + tid_in_group * 2;
        const std::uint32_t vb0 = PackHalf2U32(smem_v[k0][d_col], smem_v[k0 + 1][d_col]);
        const std::uint32_t vb1 = PackHalf2U32(smem_v[k0 + 8][d_col], smem_v[k0 + 9][d_col]);
        MmaM16N8K16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3], p_frag[ks][0],
                    p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb0, vb1, o_acc[dt][0],
                    o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
      }
    }
    __syncthreads();
  }

  if (a.sinks != nullptr) {
    const float sink = a.sinks[head];
    const float m0_new = fmaxf(m0, sink);
    const float m1_new = fmaxf(m1, sink);
    const float eo0 = (isinf(m0) || isinf(m0_new)) ? 0.0f : expf(m0 - m0_new);
    const float eo1 = (isinf(m1) || isinf(m1_new)) ? 0.0f : expf(m1 - m1_new);
    l0 = l0 * eo0 + (isinf(m0_new) ? 0.0f : expf(sink - m0_new));
    l1 = l1 * eo1 + (isinf(m1_new) ? 0.0f : expf(sink - m1_new));
#pragma unroll
    for (int dt = 0; dt < kDTiles; ++dt) {
      o_acc[dt][0] *= eo0;
      o_acc[dt][1] *= eo0;
      o_acc[dt][2] *= eo1;
      o_acc[dt][3] *= eo1;
    }
  }

  const float inv_l0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
  const float inv_l1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
  float* dst0 = (r0 < a.rows) ? (a.out + (std::uint64_t{r0} * a.heads + head) * D) : nullptr;
  float* dst1 = (r1 < a.rows) ? (a.out + (std::uint64_t{r1} * a.heads + head) * D) : nullptr;
#pragma unroll
  for (int dt = 0; dt < kDTiles; ++dt) {
    const int d0 = dt * 8 + tid_in_group * 2;
    if (dst0 != nullptr) {
      dst0[d0] = o_acc[dt][0] * inv_l0;
      dst0[d0 + 1] = o_acc[dt][1] * inv_l0;
    }
    if (dst1 != nullptr) {
      dst1[d0] = o_acc[dt][2] * inv_l1;
      dst1[d0 + 1] = o_acc[dt][3] * inv_l1;
    }
  }
#else
  (void)a;
#endif
  ggml_cuda_pdl_lc();
}

// ------------------------------------------------------------------ Dispatch

std::uint32_t ChooseDecodeSplits(std::uint32_t kv_heads, std::uint32_t z_tiles, std::uint32_t cells,
                                 int nsm) {
  const std::uint32_t base_blocks = std::max<std::uint32_t>(1, kv_heads * z_tiles);
  const std::uint32_t target_blocks = static_cast<std::uint32_t>(std::max(1, nsm) * 2);
  if (base_blocks >= target_blocks) {
    return 1;
  }
  // Wave-aligned split count (exact multiple of nsm when possible) to avoid tail waves.
  const std::uint32_t want = std::max<std::uint32_t>(1, target_blocks / base_blocks);
  const std::uint32_t max_by_cells = std::max<std::uint32_t>(1, cells / kMinCellsPerSplit);
  return std::min({want, max_by_cells, kMaxDecodeSplits});
}

bool HasF16Mma(int device_cc) {
  return GGML_CUDA_CC_IS_NVIDIA(device_cc) &&
         (execution::FeaturesForArch(static_cast<std::uint32_t>(device_cc / 10)) &
          execution::kF16Mma) != 0U;
}

constexpr bool Is4BitMmaOnly(ggml_type type) {
  return type == GGML_TYPE_Q4_1 || type == GGML_TYPE_NVFP4;
}

bool UseCustomDecode(const ggml_tensor* node, int device_cc) {
  if (!HasF16Mma(device_cc)) return false;
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const std::int64_t head = q->ne[0];
  const std::int64_t rows = q->ne[1];
  const std::int64_t gqa = q->ne[2] / k->ne[2];
  const std::int64_t cells = k->ne[1];
  // Q4_1 and NVFP4 have no pinned GGML vector kernel; always run native MMA.
  if (Is4BitMmaOnly(k->type)) {
    return rows >= 1 && rows < 16 && (head == 64 || head == 128);
  }
  // For Q8_0 KV multi-row decode (rows >= 2) with small GQA (<= 4), GGML's
  // dp4a flash_attn_ext_vec shares KV loads across column pairs and beats
  // QuantDecodeMmaKernel by 16-26% on GB10 and 30-44% on RTX 3080 Ti.
  if (k->type == GGML_TYPE_Q8_0 && rows >= 2 && gqa <= 4) {
    return false;
  }
  // Use GQA-packed split-K MMA decode when KV bandwidth dominates (long context
  // with GQA >= 3 so K/V sharing amortizes the MMA setup over 3x-16x heads).
  // Short L2-resident caches (< 1024 cells) stay on GGML's low-latency vector path.
  return rows >= 1 && rows < 16 && (head == 64 || head == 128) && gqa >= 3 && cells >= 1024;
}

bool UseCustomPrefill(std::int64_t head, std::int64_t rows, int device_cc) {
  return HasF16Mma(device_cc) && rows >= 16 && (head == 64 || head == 128);
}

std::uint64_t CustomDecodeScratch(const ggml_tensor* node, int nsm) {
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const std::int64_t head = q->ne[0];
  const auto rows = static_cast<std::uint32_t>(q->ne[1]);
  const auto heads = static_cast<std::uint32_t>(q->ne[2]);
  const auto kv_heads = static_cast<std::uint32_t>(k->ne[2]);
  const auto cells = static_cast<std::uint32_t>(k->ne[1]);
  const std::uint32_t gqa = heads / kv_heads;
  const std::uint32_t gqa_tiles = (gqa + 15U) / 16U;
  const std::uint32_t z_tiles = rows * gqa_tiles;
  const std::uint32_t splits = ChooseDecodeSplits(kv_heads, z_tiles, cells, nsm);
  if (splits <= 1) return 0;
  constexpr std::uint64_t kPoolBlock = 256;
  const std::uint64_t bytes =
      std::uint64_t{rows} * heads * splits * static_cast<std::uint64_t>(head + 2) * sizeof(float);
  return (bytes + kPoolBlock - 1) / kPoolBlock * kPoolBlock;
}

template <int D, ggml_type kType>
void RunCustomDecode(ggml_backend_cuda_context& context, ggml_tensor* node, int nsm) {
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  const ggml_tensor* sinks = node->src[4];

  QuantAttnArgs a{};
  a.q = static_cast<const char*>(q->data);
  a.k = static_cast<const char*>(k->data);
  a.v = static_cast<const char*>(v->data);
  a.mask = static_cast<const __half*>(mask->data);
  a.sinks = sinks != nullptr ? static_cast<const float*>(sinks->data) : nullptr;
  a.out = static_cast<float*>(node->data);
  a.q_nb1 = q->nb[1];
  a.q_nb2 = q->nb[2];
  a.k_nb1 = k->nb[1];
  a.k_nb2 = k->nb[2];
  a.v_nb1 = v->nb[1];
  a.v_nb2 = v->nb[2];
  a.mask_row_elems = mask->nb[1] / sizeof(__half);
  a.rows = static_cast<std::uint32_t>(q->ne[1]);
  a.heads = static_cast<std::uint32_t>(q->ne[2]);
  a.kv_heads = static_cast<std::uint32_t>(k->ne[2]);
  a.gqa_ratio = a.heads / a.kv_heads;
  a.cells = static_cast<std::uint32_t>(k->ne[1]);
  std::memcpy(&a.scale, node->op_params + 0, sizeof(float));
  std::memcpy(&a.softcap, node->op_params + 2, sizeof(float));

  const std::uint32_t gqa_tiles = (a.gqa_ratio + 15U) / 16U;
  const std::uint32_t z_tiles = a.rows * gqa_tiles;
  a.splits = ChooseDecodeSplits(a.kv_heads, z_tiles, a.cells, nsm);

  ggml_cuda_pool_alloc<float> partial_buf(context.pool());
  if (a.splits > 1) {
    const std::size_t floats =
        std::size_t{a.rows} * a.heads * a.splits * static_cast<std::size_t>(D + 2);
    partial_buf.alloc(floats);
    a.partial = partial_buf.get();
  }

  const dim3 grid(a.kv_heads, a.splits, z_tiles);
  const ggml_cuda_kernel_launch_params lp(grid, dim3(128), std::size_t{0}, context.stream());
  if constexpr (Is4BitMmaOnly(kType)) {
    ggml_cuda_kernel_launch(QuantDecodeMmaKernel<D, kType, false>, lp, a);
  } else if (a.softcap > 0.0f) {
    ggml_cuda_kernel_launch(QuantDecodeMmaKernel<D, kType, true>, lp, a);
  } else {
    ggml_cuda_kernel_launch(QuantDecodeMmaKernel<D, kType, false>, lp, a);
  }

  if (a.splits > 1) {
    const ggml_cuda_kernel_launch_params cp(dim3(a.heads, a.rows, 1), dim3(32), std::size_t{0},
                                            context.stream());
    ggml_cuda_kernel_launch(QuantDecodeCombineKernel<D>, cp, a.partial, a.sinks, a.out, a.heads,
                            a.splits);
  }
}

template <int D, ggml_type kType>
void RunCustomPrefill(ggml_backend_cuda_context& context, ggml_tensor* node) {
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  const ggml_tensor* sinks = node->src[4];

  QuantAttnArgs a{};
  a.q = static_cast<const char*>(q->data);
  a.k = static_cast<const char*>(k->data);
  a.v = static_cast<const char*>(v->data);
  a.mask = static_cast<const __half*>(mask->data);
  a.sinks = sinks != nullptr ? static_cast<const float*>(sinks->data) : nullptr;
  a.out = static_cast<float*>(node->data);
  a.q_nb1 = q->nb[1];
  a.q_nb2 = q->nb[2];
  a.k_nb1 = k->nb[1];
  a.k_nb2 = k->nb[2];
  a.v_nb1 = v->nb[1];
  a.v_nb2 = v->nb[2];
  a.mask_row_elems = mask->nb[1] / sizeof(__half);
  a.rows = static_cast<std::uint32_t>(q->ne[1]);
  a.heads = static_cast<std::uint32_t>(q->ne[2]);
  a.kv_heads = static_cast<std::uint32_t>(k->ne[2]);
  a.gqa_ratio = a.heads / a.kv_heads;
  a.cells = static_cast<std::uint32_t>(k->ne[1]);
  a.splits = 1;
  std::memcpy(&a.scale, node->op_params + 0, sizeof(float));
  std::memcpy(&a.softcap, node->op_params + 2, sizeof(float));

  const dim3 grid((a.rows + 63U) / 64U, a.heads, 1);
  const ggml_cuda_kernel_launch_params lp(grid, dim3(128), std::size_t{0}, context.stream());
  if constexpr (Is4BitMmaOnly(kType)) {
    ggml_cuda_kernel_launch(QuantPrefillMmaKernel<D, kType, false>, lp, a);
  } else if (a.softcap > 0.0f) {
    ggml_cuda_kernel_launch(QuantPrefillMmaKernel<D, kType, true>, lp, a);
  } else {
    ggml_cuda_kernel_launch(QuantPrefillMmaKernel<D, kType, false>, lp, a);
  }
}

// The occupancy of the specialization the upstream case will launch:
// ggml_cuda_flash_attn_ext_vec_case_impl's 128 threads, no dynamic shared
// memory (fattn-vec.cuh).
template <int kHead, ggml_type kType>
cudaError_t Occupancy(int threads, int columns, bool softcap, int* per_sm) {
  const auto query = [&]<int kColumns, bool kSoftcap>() {
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        per_sm, flash_attn_ext_vec<kHead, kColumns, kType, kType, kSoftcap, false, false>, threads,
        0);
  };
  if (columns == 1) {
    return softcap ? query.template operator()<1, true>() : query.template operator()<1, false>();
  }
  return softcap ? query.template operator()<2, true>() : query.template operator()<2, false>();
}

template <int kHead, ggml_type kType>
void RunCase(ggml_backend_cuda_context& context, ggml_tensor* node) {
  ggml_cuda_flash_attn_ext_vec_case<kHead, kType, kType>(context, node);
}

}  // namespace

std::expected<FlashAttnPlan, KernelFailure> PlanFlashAttnVecQuant(const LaunchContext& launch,
                                                                  const ggml_tensor* node) {
  if (auto checked = CheckFlashAttnVecQuant(node); !checked) {
    return std::unexpected(checked.error());
  }
  const ggml_tensor* q = node->src[0];
  const auto& device = ggml_cuda_info().devices[launch.device()];
  const ggml_type kv_type = node->src[1]->type;
  if (Is4BitMmaOnly(kv_type)) {
    if (!HasF16Mma(device.cc)) {
      return std::unexpected(
          KernelFailure{.error = KernelError::kRejected,
                        .detail = "Q4_1/NVFP4 attention requires FP16 MMA capability"});
    }
    FlashAttnPlan plan;
    plan.columns_per_block = 1;
    if (q->ne[1] < 16) {
      plan.scratch = CustomDecodeScratch(node, device.nsm);
    }
    return plan;
  }
  FlashAttnPlan plan;
  plan.columns_per_block = q->ne[1] == 1 ? 1 : 2;
  float softcap = 0;
  std::memcpy(&softcap, node->op_params + 2, sizeof(softcap));
  const int threads = ggml_cuda_fattn_vec_get_nthreads_host(device.cc);
  const bool q8 = node->src[1]->type == GGML_TYPE_Q8_0;
  int per_sm = 0;
  const bool capped = softcap != 0.0f;
  const std::int64_t head = q->ne[0];
  const auto occupancy_for = [&]<int kHead>() {
    return q8 ? Occupancy<kHead, GGML_TYPE_Q8_0>(threads, plan.columns_per_block, capped, &per_sm)
              : Occupancy<kHead, GGML_TYPE_Q4_0>(threads, plan.columns_per_block, capped, &per_sm);
  };
  const cudaError_t occupancy =
      head == 64    ? occupancy_for.template operator()<64>()
      : head == 128 ? occupancy_for.template operator()<128>()
      : head == 256
          ? occupancy_for.template operator()<256>()
          : Occupancy<512, GGML_TYPE_Q8_0>(threads, plan.columns_per_block, capped, &per_sm);
  if (occupancy != cudaSuccess || per_sm <= 0) {
    return std::unexpected(
        KernelFailure{.error = KernelError::kUnknown,
                      .detail = std::string("the vector kernel's occupancy query failed: ") +
                                cudaGetErrorString(occupancy)});
  }
  if (auto grid = detail::PlanVectorGrid(node, q->ne[0], per_sm, device.nsm, plan); !grid) {
    return std::unexpected(grid.error());
  }
  if (UseCustomDecode(node, device.cc)) {
    plan.scratch = std::max(plan.scratch, CustomDecodeScratch(node, device.nsm));
  }
  return plan;
}

std::expected<void, KernelFailure> FlashAttnVecQuant(LaunchContext& launch, ggml_tensor* node) {
  auto plan = PlanFlashAttnVecQuant(launch, node);
  if (!plan) {
    return std::unexpected(plan.error());
  }
  const auto& device = ggml_cuda_info().devices[launch.device()];
  const int nsm = device.nsm;
  const ggml_type kv_type = node->src[1]->type;
  const bool q8 = kv_type == GGML_TYPE_Q8_0;
  const std::int64_t head = node->src[0]->ne[0];
  const std::int64_t rows = node->src[0]->ne[1];

  if (Is4BitMmaOnly(kv_type)) {
    const bool nvfp4 = kv_type == GGML_TYPE_NVFP4;
    if (rows < 16) {
      return launch.Run(base::Bytes(plan->scratch),
                        [node, head, nvfp4, nsm](ggml_backend_cuda_context& context) {
                          if (head == 64) {
                            nvfp4 ? RunCustomDecode<64, GGML_TYPE_NVFP4>(context, node, nsm)
                                  : RunCustomDecode<64, GGML_TYPE_Q4_1>(context, node, nsm);
                          } else {
                            nvfp4 ? RunCustomDecode<128, GGML_TYPE_NVFP4>(context, node, nsm)
                                  : RunCustomDecode<128, GGML_TYPE_Q4_1>(context, node, nsm);
                          }
                        });
    }
    return launch.Run(base::Bytes(0), [node, head, nvfp4](ggml_backend_cuda_context& context) {
      if (head == 64) {
        nvfp4 ? RunCustomPrefill<64, GGML_TYPE_NVFP4>(context, node)
              : RunCustomPrefill<64, GGML_TYPE_Q4_1>(context, node);
      } else {
        nvfp4 ? RunCustomPrefill<128, GGML_TYPE_NVFP4>(context, node)
              : RunCustomPrefill<128, GGML_TYPE_Q4_1>(context, node);
      }
    });
  }

  if (UseCustomDecode(node, device.cc)) {
    return launch.Run(base::Bytes(plan->scratch),
                      [node, head, q8, nsm](ggml_backend_cuda_context& context) {
                        if (head == 64) {
                          q8 ? RunCustomDecode<64, GGML_TYPE_Q8_0>(context, node, nsm)
                             : RunCustomDecode<64, GGML_TYPE_Q4_0>(context, node, nsm);
                        } else {
                          q8 ? RunCustomDecode<128, GGML_TYPE_Q8_0>(context, node, nsm)
                             : RunCustomDecode<128, GGML_TYPE_Q4_0>(context, node, nsm);
                        }
                      });
  }

  if (UseCustomPrefill(head, rows, device.cc)) {
    return launch.Run(base::Bytes(0), [node, head, q8](ggml_backend_cuda_context& context) {
      if (head == 64) {
        q8 ? RunCustomPrefill<64, GGML_TYPE_Q8_0>(context, node)
           : RunCustomPrefill<64, GGML_TYPE_Q4_0>(context, node);
      } else {
        q8 ? RunCustomPrefill<128, GGML_TYPE_Q8_0>(context, node)
           : RunCustomPrefill<128, GGML_TYPE_Q4_0>(context, node);
      }
    });
  }

  void (*run)(ggml_backend_cuda_context&, ggml_tensor*) =
      head == 64 ? (q8 ? &RunCase<64, GGML_TYPE_Q8_0> : &RunCase<64, GGML_TYPE_Q4_0>)
      : head == 128
          ? (q8 ? &RunCase<128, GGML_TYPE_Q8_0> : &RunCase<128, GGML_TYPE_Q4_0>)
          : (head == 256 ? (q8 ? &RunCase<256, GGML_TYPE_Q8_0> : &RunCase<256, GGML_TYPE_Q4_0>)
                         : &RunCase<512, GGML_TYPE_Q8_0>);
  return launch.Run(base::Bytes(plan->scratch),
                    [node, run](ggml_backend_cuda_context& context) { run(context, node); });
}

}  // namespace llmp::kernels::ggml
