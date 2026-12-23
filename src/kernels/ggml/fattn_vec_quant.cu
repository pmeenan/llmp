// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// Block-quantized KV cache flash-attention (kv_quant.h FlashAttnVecQuant):
//   - GQA-packed split-K FP16 tensor-core MMA decode kernel (rows 1..15,
//     D 64/128, GQA >= 3, cells >= 1024 for Q8_0/Q4_0; all rows 1..16 for
//     Q4_1/NVFP4) that packs up to 16 GQA query heads per row into an m16 tile,
//     dequantizes KV tiles on-chip (Bc=32 for Q4_1/NVFP4 at 17.5 KiB declared
//     SMEM for 4 CTAs/SM at D=128; Bc=64 transposed-V for Q8_0; original
//     reused-smem.kv Bc=64 2-pass-merge body QuantDecodeMmaQ40Kernel for Q4_0),
//     and runs mma.sync.aligned.m16n8k16 with wave-aligned split-K SM saturation
//     and per-row mask skipping.
//   - GQA-packed multi-row verify MMA kernel (QuantVerifyGqaKernel, Bc=16,
//     8 warps/CTA, Q4_1/NVFP4 rows 2..16, GQA >= 4; tested/benchmarked directly,
//     not currently wired from components/attention.cc).
//   - Register-only D=128 4-bit decode kernel (QuantDecode4BitVecD128Kernel,
//     rows == 1, gqa == 1, FP32 Q*K dot product & online softmax accumulation).
//   - On-chip dequant FP16 tensor-core MMA prefill kernel (rows >= 16, D 64/128)
//     that decodes Bc=32 KV tiles directly into shared memory (zero device-memory
//     expansion) and runs mma.sync.aligned.m16n8k16 with causal tile skipping.
//   - Pinned GGML vector kernel (fattn-vec.cuh) for Q8_0/Q4_0 short L2-resident
//     decode (cells < 1024 or GQA <= 2), D 256, and D 512.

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

constexpr std::uint32_t kMaxDecodeSplits = 256;
constexpr std::uint32_t kMinCellsPerSplit = 128;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;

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

__device__ __forceinline__ std::uint32_t LoadU32Safe(const void* ptr) {
  const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
  if ((addr & 3U) == 0U) {
    return *reinterpret_cast<const std::uint32_t*>(ptr);
  }
  const auto* p = static_cast<const std::uint8_t*>(ptr);
  return std::uint32_t{p[0]} | (std::uint32_t{p[1]} << 8U) | (std::uint32_t{p[2]} << 16U) |
         (std::uint32_t{p[3]} << 24U);
}

// Convert two 4-bit unsigned integers (0..15) in low bytes of `lo`/`hi` into an
// exact __half2 using the IEEE FP16 magic offset 1024.0 (0x6400).
__device__ __forceinline__ __half2 NibblesToHalf2(std::uint32_t q0, std::uint32_t q1) {
  const std::uint32_t bits = (0x6400U | (q0 & 0x0FU)) | ((0x6400U | (q1 & 0x0FU)) << 16U);
  const __half2 biased = *reinterpret_cast<const __half2*>(&bits);
  const __half2 magic = __half2half2(__ushort_as_half(0x6400U));
  return __hsub2(biased, magic);
}

// Cooperatively dequantize kRows rows of Q8_0, Q4_0, Q4_1, or NVFP4 into
// smem[kRows][kDStride] using kThreads threads (4 threads per 32-value chunk).
template <int D, int kRows, int kDStride, ggml_type kType, int kThreads = 128>
__device__ __forceinline__ void DequantTileToSmem(const char* head_ptr, std::uint64_t row_stride,
                                                  std::uint32_t kv0, std::uint32_t c_end,
                                                  __half (*smem)[kDStride], int tid) {
  constexpr int kBlocksPerRow = D / 32;
  constexpr int kTotalBlocks = kRows * kBlocksPerRow;
  constexpr int kBlocksPerIter = kThreads / 4;
  const int blk_in_iter = tid >> 2;
  const int sub4 = tid & 3;

#pragma unroll
  for (int b0 = 0; b0 < kTotalBlocks; b0 += kBlocksPerIter) {
    const int bidx = b0 + blk_in_iter;
    if (bidx >= kTotalBlocks) break;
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
      // One 32-bit load fetches 4 bytes = 8 nibbles (4 low + 4 high); exact
      // FP16 magic unpack + __hfma2 avoids int->float and float->half2 overhead.
      const auto* b = reinterpret_cast<const block_q4_1*>(row_ptr) + d_blk;
      const std::uint32_t dm_bits = LoadU32Safe(&b->dm);
      const __half2 dm2 = *reinterpret_cast<const __half2*>(&dm_bits);
      const __half2 d2 = __low2half2(dm2);
      const __half2 m2 = __high2half2(dm2);
      const std::uint32_t w = LoadU32Safe(b->qs + (sub4 * 4));
      const __half2 l01 = __hfma2(NibblesToHalf2(w, w >> 8U), d2, m2);
      const __half2 l23 = __hfma2(NibblesToHalf2(w >> 16U, w >> 24U), d2, m2);
      const __half2 h01 = __hfma2(NibblesToHalf2(w >> 4U, w >> 12U), d2, m2);
      const __half2 h23 = __hfma2(NibblesToHalf2(w >> 20U, w >> 28U), d2, m2);
      auto* dst2 = reinterpret_cast<__half2*>(dst);
      dst2[sub4 * 2] = l01;
      dst2[sub4 * 2 + 1] = l23;
      dst2[8 + sub4 * 2] = h01;
      dst2[8 + sub4 * 2 + 1] = h23;
    } else if constexpr (kType == GGML_TYPE_NVFP4) {
      // block_nvfp4: 64 values = 4 sub-blocks of 16 (4 UE4M3 scales + 32 code bytes).
      // One 32-bit load fetches 4 contiguous bytes = 8 packed E2M1 codes.
      const int nblk = d_blk >> 1;
      const int sb_local = sub4 >> 1;
      const int sb = ((d_blk & 1) << 1) + sb_local;
      const int k_off = (sub4 & 1) * 4;
      const auto* b = reinterpret_cast<const block_nvfp4*>(row_ptr) + nblk;
      const std::uint8_t s_byte = b->d[sb];
      const std::uint32_t w = LoadU32Safe(b->qs + (sb * 8) + k_off);
      __half* sb_dst = dst + (sb_local * 16);
      auto* dst2 = reinterpret_cast<__half2*>(sb_dst);
#if defined(LLMP_PRECISION_E2M1_CVT)
      __half2 s2;
      if (__builtin_expect((s_byte & 0x80U) == 0U, 1)) {
        const __half_raw sh = __nv_cvt_fp8_to_halfraw(s_byte, __NV_E4M3);
        s2 = __half2(__half2_raw{sh.x, sh.x});
      } else {
        s2 = __float2half2_rn(precision::Ue4m3(s_byte));
      }
      const __half2 p0 = __hmul2(precision::E2m1x2(static_cast<std::uint8_t>(w)), s2);
      const __half2 p1 = __hmul2(precision::E2m1x2(static_cast<std::uint8_t>(w >> 8U)), s2);
      const __half2 p2 = __hmul2(precision::E2m1x2(static_cast<std::uint8_t>(w >> 16U)), s2);
      const __half2 p3 = __hmul2(precision::E2m1x2(static_cast<std::uint8_t>(w >> 24U)), s2);
      dst2[(sub4 & 1) * 2] = __lows2half2(p0, p1);
      dst2[4 + (sub4 & 1) * 2] = __highs2half2(p0, p1);
      dst2[(sub4 & 1) * 2 + 1] = __lows2half2(p2, p3);
      dst2[4 + (sub4 & 1) * 2 + 1] = __highs2half2(p2, p3);
#else
      const float scale = precision::Ue4m3(s_byte);
      const auto q0 = static_cast<std::uint8_t>(w);
      const auto q1 = static_cast<std::uint8_t>(w >> 8U);
      const auto q2 = static_cast<std::uint8_t>(w >> 16U);
      const auto q3 = static_cast<std::uint8_t>(w >> 24U);
      dst2[(sub4 & 1) * 2] = __floats2half2_rn(precision::E2m1(q0 & 0x0FU) * scale,
                                               precision::E2m1(q1 & 0x0FU) * scale);
      dst2[4 + (sub4 & 1) * 2] =
          __floats2half2_rn(precision::E2m1(q0 >> 4U) * scale, precision::E2m1(q1 >> 4U) * scale);
      dst2[(sub4 & 1) * 2 + 1] = __floats2half2_rn(precision::E2m1(q2 & 0x0FU) * scale,
                                                   precision::E2m1(q3 & 0x0FU) * scale);
      dst2[4 + (sub4 & 1) * 2 + 1] =
          __floats2half2_rn(precision::E2m1(q2 >> 4U) * scale, precision::E2m1(q3 >> 4U) * scale);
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

// Cooperatively dequantize kRows rows of V into transposed smem_vt[D][kTStride]
// so MMA P @ V reads contiguous __half2 pairs (LDS.32, zero bank conflicts).
// kTStride should be kRows + 2 (odd number of 32-bit words when kRows is even).
template <int D, int kRows, int kTStride, ggml_type kType, int kThreads = 128>
__device__ __forceinline__ void DequantTileToSmemTransposed(const char* head_ptr,
                                                            std::uint64_t row_stride,
                                                            std::uint32_t kv0, std::uint32_t c_end,
                                                            __half (*smem_vt)[kTStride], int tid) {
  constexpr int kBlocksPerRow = D / 32;
  constexpr int kTotalBlocks = kRows * kBlocksPerRow;
  constexpr int kBlocksPerIter = kThreads / 4;
  const int blk_in_iter = tid >> 2;
  const int sub4 = tid & 3;

#pragma unroll
  for (int b0 = 0; b0 < kTotalBlocks; b0 += kBlocksPerIter) {
    const int bidx = b0 + blk_in_iter;
    if (bidx >= kTotalBlocks) break;
    const int kv_local = bidx / kBlocksPerRow;
    const int d_blk = bidx % kBlocksPerRow;
    const int d_base = d_blk * 32;
    const std::uint32_t c_idx = kv0 + kv_local;
    if (c_idx >= c_end) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem_vt[d_base + sub4 * 8 + j][kv_local] = __float2half_rn(0.0f);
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
        smem_vt[d_base + sub4 * 8 + j * 2][kv_local] =
            __float2half_rn(d * static_cast<float>(static_cast<std::int8_t>(w & 0xFFU)));
        smem_vt[d_base + sub4 * 8 + j * 2 + 1][kv_local] =
            __float2half_rn(d * static_cast<float>(static_cast<std::int8_t>(w >> 8U)));
      }
    } else if constexpr (kType == GGML_TYPE_Q4_1) {
      const auto* b = reinterpret_cast<const block_q4_1*>(row_ptr) + d_blk;
      const std::uint32_t dm_bits = LoadU32Safe(&b->dm);
      const __half2 dm2 = *reinterpret_cast<const __half2*>(&dm_bits);
      const __half2 d2 = __low2half2(dm2);
      const __half2 m2 = __high2half2(dm2);
      const std::uint32_t w = LoadU32Safe(b->qs + (sub4 * 4));
      const __half2 l01 = __hfma2(NibblesToHalf2(w, w >> 8U), d2, m2);
      const __half2 l23 = __hfma2(NibblesToHalf2(w >> 16U, w >> 24U), d2, m2);
      const __half2 h01 = __hfma2(NibblesToHalf2(w >> 4U, w >> 12U), d2, m2);
      const __half2 h23 = __hfma2(NibblesToHalf2(w >> 20U, w >> 28U), d2, m2);
      const int d_lo = d_base + sub4 * 4;
      const int d_hi = d_base + 16 + sub4 * 4;
      smem_vt[d_lo + 0][kv_local] = __low2half(l01);
      smem_vt[d_lo + 1][kv_local] = __high2half(l01);
      smem_vt[d_lo + 2][kv_local] = __low2half(l23);
      smem_vt[d_lo + 3][kv_local] = __high2half(l23);
      smem_vt[d_hi + 0][kv_local] = __low2half(h01);
      smem_vt[d_hi + 1][kv_local] = __high2half(h01);
      smem_vt[d_hi + 2][kv_local] = __low2half(h23);
      smem_vt[d_hi + 3][kv_local] = __high2half(h23);
    } else if constexpr (kType == GGML_TYPE_NVFP4) {
      const int nblk = d_blk >> 1;
      const int sb_local = sub4 >> 1;
      const int sb = ((d_blk & 1) << 1) + sb_local;
      const int k_off = (sub4 & 1) * 4;
      const auto* b = reinterpret_cast<const block_nvfp4*>(row_ptr) + nblk;
      const std::uint8_t s_byte = b->d[sb];
      const std::uint32_t w = LoadU32Safe(b->qs + (sb * 8) + k_off);
      const int d_lo = d_base + sb_local * 16 + (sub4 & 1) * 4;
      const int d_hi = d_lo + 8;
#if defined(LLMP_PRECISION_E2M1_CVT)
      __half2 s2;
      if (__builtin_expect((s_byte & 0x80U) == 0U, 1)) {
        const __half_raw sh = __nv_cvt_fp8_to_halfraw(s_byte, __NV_E4M3);
        s2 = __half2(__half2_raw{sh.x, sh.x});
      } else {
        s2 = __float2half2_rn(precision::Ue4m3(s_byte));
      }
      const __half2 p0 = __hmul2(precision::E2m1x2(static_cast<std::uint8_t>(w)), s2);
      const __half2 p1 = __hmul2(precision::E2m1x2(static_cast<std::uint8_t>(w >> 8U)), s2);
      const __half2 p2 = __hmul2(precision::E2m1x2(static_cast<std::uint8_t>(w >> 16U)), s2);
      const __half2 p3 = __hmul2(precision::E2m1x2(static_cast<std::uint8_t>(w >> 24U)), s2);
      smem_vt[d_lo + 0][kv_local] = __low2half(p0);
      smem_vt[d_lo + 1][kv_local] = __low2half(p1);
      smem_vt[d_lo + 2][kv_local] = __low2half(p2);
      smem_vt[d_lo + 3][kv_local] = __low2half(p3);
      smem_vt[d_hi + 0][kv_local] = __high2half(p0);
      smem_vt[d_hi + 1][kv_local] = __high2half(p1);
      smem_vt[d_hi + 2][kv_local] = __high2half(p2);
      smem_vt[d_hi + 3][kv_local] = __high2half(p3);
#else
      const float scale = precision::Ue4m3(s_byte);
      const auto q0 = static_cast<std::uint8_t>(w);
      const auto q1 = static_cast<std::uint8_t>(w >> 8U);
      const auto q2 = static_cast<std::uint8_t>(w >> 16U);
      const auto q3 = static_cast<std::uint8_t>(w >> 24U);
      smem_vt[d_lo + 0][kv_local] = __float2half_rn(precision::E2m1(q0 & 0x0FU) * scale);
      smem_vt[d_lo + 1][kv_local] = __float2half_rn(precision::E2m1(q1 & 0x0FU) * scale);
      smem_vt[d_lo + 2][kv_local] = __float2half_rn(precision::E2m1(q2 & 0x0FU) * scale);
      smem_vt[d_lo + 3][kv_local] = __float2half_rn(precision::E2m1(q3 & 0x0FU) * scale);
      smem_vt[d_hi + 0][kv_local] = __float2half_rn(precision::E2m1(q0 >> 4U) * scale);
      smem_vt[d_hi + 1][kv_local] = __float2half_rn(precision::E2m1(q1 >> 4U) * scale);
      smem_vt[d_hi + 2][kv_local] = __float2half_rn(precision::E2m1(q2 >> 4U) * scale);
      smem_vt[d_hi + 3][kv_local] = __float2half_rn(precision::E2m1(q3 >> 4U) * scale);
#endif
    } else {
      const auto* b = reinterpret_cast<const block_q4_0*>(row_ptr) + d_blk;
      const float d = __half2float(b->d);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const std::uint16_t w = reinterpret_cast<const std::uint16_t*>(b->qs)[sub4 * 2 + j];
        const int d_lo = d_base + sub4 * 4 + j * 2;
        smem_vt[d_lo + 0][kv_local] =
            __float2half_rn(d * static_cast<float>(static_cast<int>(w & 0x0FU) - 8));
        smem_vt[d_lo + 1][kv_local] =
            __float2half_rn(d * static_cast<float>(static_cast<int>((w >> 8U) & 0x0FU) - 8));
        smem_vt[d_lo + 16][kv_local] =
            __float2half_rn(d * static_cast<float>(static_cast<int>((w >> 4U) & 0x0FU) - 8));
        smem_vt[d_lo + 17][kv_local] =
            __float2half_rn(d * static_cast<float>(static_cast<int>((w >> 12U) & 0x0FU) - 8));
      }
    }
  }
}

// ----------------------------------------- GQA-Packed Split-K MMA Decode Kernel

// Per-row GQA-packed decode: each CTA handles ONE query row, ONE KV head, ONE
// split, and up to 16 GQA query heads (so distinct streams in C2/C4 skip each
// other's masked KV cells independently).
// 4 warps (128 threads) split Bc KV cells (Bc=32 -> 8 cells/warp = 1 n-tile
// for Q4_1/NVFP4 with 17.5 KiB declared static SMEM at D=128 for 4 CTAs/SM;
// Bc=64 -> 16 cells/warp = 2 n-tiles for Q8_0/Q4_0 to preserve their existing
// split/tile behavior), with bank-conflict-free LDS.32 V loads from transposed
// smem_vt and 4-pass 4-row warp merge reusing smem.kv.
template <int D, ggml_type kType, bool kHasSoftcap>
__global__ void QuantDecodeMmaKernel(const __grid_constant__ QuantAttnArgs a) {
  ggml_cuda_pdl_sync();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kWarps = 4;
  constexpr bool kIs4Bit = (kType == GGML_TYPE_Q4_1 || kType == GGML_TYPE_NVFP4);
  constexpr int kBc = kIs4Bit ? 32 : 64;
  constexpr int kCellsPerWarp = kBc / kWarps;  // 8 (4-bit) or 16 (Q8_0/Q4_0)
  constexpr int kNTiles = kCellsPerWarp / 8;   // 1 (4-bit) or 2 (Q8_0/Q4_0)
  constexpr int kDStride = D + 8;
  constexpr int kTStride = kBc + 2;  // odd uint32 word stride (gcd(kTStride/2, 32) == 1)
  constexpr int kKSteps = D / 16;    // 4 (D64), 8 (D128)
  constexpr int kDTiles = D / 8;     // 8 (D64), 16 (D128)
  constexpr float kScoreLog = kHasSoftcap ? 1.0f : kLog2e;
  const float q_scale = a.scale * kScoreLog;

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

  // Load Q fragments into registers once (pre-scaled by a.scale * kScoreLog).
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
      q_frag[ks][0] = PackFloat2ToHalf2U32(q_ptr0[k0] * q_scale, q_ptr0[k0 + 1] * q_scale);
      q_frag[ks][2] = PackFloat2ToHalf2U32(q_ptr0[k1] * q_scale, q_ptr0[k1 + 1] * q_scale);
    } else {
      q_frag[ks][0] = 0U;
      q_frag[ks][2] = 0U;
    }
    if (q_ptr1 != nullptr) {
      q_frag[ks][1] = PackFloat2ToHalf2U32(q_ptr1[k0] * q_scale, q_ptr1[k0 + 1] * q_scale);
      q_frag[ks][3] = PackFloat2ToHalf2U32(q_ptr1[k1] * q_scale, q_ptr1[k1 + 1] * q_scale);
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

  // Compact shared memory (17,920 B declared at D=128 for Bc=32, 34,816 B for
  // Bc=64): K and transposed V stay resident simultaneously; warp merge reuses
  // smem.kv in four 4-row passes (8,192 B: float merge[4][4][D]).
  union SharedBuf {
    __half kv[kBc][kDStride];
    float merge[kWarps][4][D];
  };
  __shared__ SharedBuf smem;
  __align__(16) __shared__ __half smem_vt[D][kTStride];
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
    // Fast single-row mask tile skip across [kv0, kv0 + kBc).
    bool tile_visible = false;
    if (tid < kBc && (kv0 + tid) < c_end) {
      const float mv = __half2float(mask_row[kv0 + tid]);
      tile_visible = !(isinf(mv) && mv < 0.0f);
    }
    if (!__syncthreads_or(tile_visible)) {
      continue;
    }

    // 1. Dequantize kBc K rows and kBc transposed V rows before a single barrier.
    DequantTileToSmem<D, kBc, kDStride, kType>(k_head_ptr, a.k_nb1, kv0, c_end, smem.kv, tid);
    DequantTileToSmemTransposed<D, kBc, kTStride, kType>(v_head_ptr, a.v_nb1, kv0, c_end, smem_vt,
                                                         tid);
    __syncthreads();

    // 2. Each warp computes S = Q @ K_warp^T for its kCellsPerWarp KV cells.
    const int warp_kv_base = warp * kCellsPerWarp;
    float s_frag[kNTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
      const int kv_n = warp_kv_base + nt * 8 + group;
#pragma unroll
      for (int ks = 0; ks < kKSteps; ++ks) {
        const int k0 = ks * 16 + tid_in_group * 2;
        const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&smem.kv[kv_n][k0]);
        const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(&smem.kv[kv_n][k0 + 8]);
        MmaM16N8K16(s0, s1, s2, s3, q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3], b0,
                    b1, s0, s1, s2, s3);
      }
      s_frag[nt][0] = s0;
      s_frag[nt][1] = s1;
      s_frag[nt][2] = s2;
      s_frag[nt][3] = s3;
    }

    // 3. Softcap + mask + online softmax over warp's kCellsPerWarp KV cells.
    float row_max0 = -INFINITY;
    float row_max1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const __half* mask_p = mask_row + kv0 + warp_kv_base + nt * 8;
      const int c0 = tid_in_group * 2;
      const int c1 = c0 + 1;
      const float mb0 = (kv0 + warp_kv_base + nt * 8 + c0) < c_end
                            ? (__half2float(mask_p[c0]) * kScoreLog)
                            : -INFINITY;
      const float mb1 = (kv0 + warp_kv_base + nt * 8 + c1) < c_end
                            ? (__half2float(mask_p[c1]) * kScoreLog)
                            : -INFINITY;
      if constexpr (kHasSoftcap) {
        s_frag[nt][0] = a.softcap * tanhf(s_frag[nt][0] * inv_softcap);
        s_frag[nt][1] = a.softcap * tanhf(s_frag[nt][1] * inv_softcap);
        s_frag[nt][2] = a.softcap * tanhf(s_frag[nt][2] * inv_softcap);
        s_frag[nt][3] = a.softcap * tanhf(s_frag[nt][3] * inv_softcap);
      }
      s_frag[nt][0] = valid0 ? (s_frag[nt][0] + mb0) : -INFINITY;
      s_frag[nt][1] = valid0 ? (s_frag[nt][1] + mb1) : -INFINITY;
      s_frag[nt][2] = valid1 ? (s_frag[nt][2] + mb0) : -INFINITY;
      s_frag[nt][3] = valid1 ? (s_frag[nt][3] + mb1) : -INFINITY;
      row_max0 = fmaxf(row_max0, fmaxf(s_frag[nt][0], s_frag[nt][1]));
      row_max1 = fmaxf(row_max1, fmaxf(s_frag[nt][2], s_frag[nt][3]));
    }
    row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xFFFFFFFFU, row_max0, 1));
    row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xFFFFFFFFU, row_max0, 2));
    row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xFFFFFFFFU, row_max1, 1));
    row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xFFFFFFFFU, row_max1, 2));

    const auto fast_exp = [] __device__(float x) {
      if constexpr (kHasSoftcap) {
        return expf(x);
      } else {
        return exp2f(x);
      }
    };

    const float m0_new = fmaxf(m0, row_max0);
    const float m1_new = fmaxf(m1, row_max1);
    const float exp_old0 = (isinf(m0) || isinf(m0_new)) ? 0.0f : fast_exp(m0 - m0_new);
    const float exp_old1 = (isinf(m1) || isinf(m1_new)) ? 0.0f : fast_exp(m1 - m1_new);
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
    std::uint32_t pf[kNTiles][2];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const float p00 =
          (isinf(s_frag[nt][0]) && s_frag[nt][0] < 0.0f) ? 0.0f : fast_exp(s_frag[nt][0] - m0);
      const float p01 =
          (isinf(s_frag[nt][1]) && s_frag[nt][1] < 0.0f) ? 0.0f : fast_exp(s_frag[nt][1] - m0);
      const float p02 =
          (isinf(s_frag[nt][2]) && s_frag[nt][2] < 0.0f) ? 0.0f : fast_exp(s_frag[nt][2] - m1);
      const float p03 =
          (isinf(s_frag[nt][3]) && s_frag[nt][3] < 0.0f) ? 0.0f : fast_exp(s_frag[nt][3] - m1);
      row_sum0 += p00 + p01;
      row_sum1 += p02 + p03;
      pf[nt][0] = PackFloat2ToHalf2U32(p00, p01);
      pf[nt][1] = PackFloat2ToHalf2U32(p02, p03);
    }
    row_sum0 += __shfl_xor_sync(0xFFFFFFFFU, row_sum0, 1);
    row_sum0 += __shfl_xor_sync(0xFFFFFFFFU, row_sum0, 2);
    row_sum1 += __shfl_xor_sync(0xFFFFFFFFU, row_sum1, 1);
    row_sum1 += __shfl_xor_sync(0xFFFFFFFFU, row_sum1, 2);
    l0 = l0 * exp_old0 + row_sum0;
    l1 = l1 * exp_old1 + row_sum1;

    // 4. O += P @ V_warp via bank-conflict-free LDS.32 from transposed smem_vt.
    const int k_base = warp_kv_base + tid_in_group * 2;
#pragma unroll
    for (int dt = 0; dt < kDTiles; ++dt) {
      const int d_col = dt * 8 + group;
      if constexpr (kNTiles == 1) {
        const std::uint32_t vb0 = *reinterpret_cast<const std::uint32_t*>(&smem_vt[d_col][k_base]);
        MmaM16N8K16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3], pf[0][0], pf[0][1], 0U,
                    0U, vb0, 0U, o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
      } else {
        const std::uint32_t vb0 = *reinterpret_cast<const std::uint32_t*>(&smem_vt[d_col][k_base]);
        const std::uint32_t vb1 =
            *reinterpret_cast<const std::uint32_t*>(&smem_vt[d_col][k_base + 8]);
        MmaM16N8K16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3], pf[0][0], pf[0][1],
                    pf[1][0], pf[1][1], vb0, vb1, o_acc[dt][0], o_acc[dt][1], o_acc[dt][2],
                    o_acc[dt][3]);
      }
    }
    __syncthreads();
  }

  // Merge across the 4 warps in four 4-row passes reusing smem.merge[4][4][D].
  if (tid_in_group == 0) {
    smem_m[warp][group] = m0;
    smem_l[warp][group] = l0;
    smem_m[warp][group + 8] = m1;
    smem_l[warp][group + 8] = l1;
  }

  const auto fast_exp_end = [] __device__(float x) {
    if constexpr (kHasSoftcap) {
      return expf(x);
    } else {
      return exp2f(x);
    }
  };
  constexpr float kMToNat = kHasSoftcap ? 1.0f : kLn2;

  constexpr int kElemsPerLane = D / 32;
#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    if (static_cast<std::uint32_t>(pass * 4) + gqa_base >= a.gqa_ratio) break;
    if (pass > 0) __syncthreads();
    const int half_pass = pass >> 1;  // 0 for rows 0..7, 1 for rows 8..15
    const int sub_group_base = (pass & 1) * 4;
    if (group >= sub_group_base && group < sub_group_base + 4) {
      const int local_r = group - sub_group_base;
#pragma unroll
      for (int dt = 0; dt < kDTiles; ++dt) {
        const int d0 = dt * 8 + tid_in_group * 2;
        if (half_pass == 0) {
          smem.merge[warp][local_r][d0] = o_acc[dt][0];
          smem.merge[warp][local_r][d0 + 1] = o_acc[dt][1];
        } else {
          smem.merge[warp][local_r][d0] = o_acc[dt][2];
          smem.merge[warp][local_r][d0 + 1] = o_acc[dt][3];
        }
      }
    }
    __syncthreads();

    // Each of the 4 warps merges 1 row per pass (4 rows total per pass).
    const int local_r = warp;
    const int m_idx = pass * 4 + local_r;
    const std::uint32_t g = gqa_base + static_cast<std::uint32_t>(m_idx);
    if (g >= a.gqa_ratio) continue;

    const std::uint32_t head = kv_head * a.gqa_ratio + g;
    const float sink_scaled =
        (a.splits == 1 && a.sinks != nullptr) ? (a.sinks[head] * kScoreLog) : -INFINITY;
    float g_m = sink_scaled;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      g_m = fmaxf(g_m, smem_m[w][m_idx]);
    }
    float g_l = (a.splits == 1 && a.sinks != nullptr && !isinf(g_m))
                    ? fast_exp_end(sink_scaled - g_m)
                    : 0.0f;
    float w_scale[kWarps];
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float s =
          (smem_l[w][m_idx] > 0.0f && !isinf(g_m)) ? fast_exp_end(smem_m[w][m_idx] - g_m) : 0.0f;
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
        p_dst[0] = isinf(g_m) ? g_m : (g_m * kMToNat);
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

  __align__(4) __shared__ __half smem_k[kBc][kDStride];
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

// ----------------------- GQA-Packed Multi-Row Verify MMA Kernel (rows 2..16)
// Each CTA handles 1 KV head, 1 split, up to 16 GQA heads, and up to 8 verify
// rows (1 row per warp, 256 threads). All 8 warps share one smem_k[16][D+8] and
// transposed smem_vt[D][18] tile (8.75 KiB declared at D=128) plus per-thread
// uint4 smem_q (32 KiB; 40.75 KiB declared, 42,752 B ptxas), staying within
// 2 CTAs/SM and zero spills.
template <int D, ggml_type kType>
__global__ void __launch_bounds__(256, 2)
    QuantVerifyGqaKernel(const __grid_constant__ QuantAttnArgs a) {
  ggml_cuda_pdl_sync();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kWarps = 8;
  constexpr int kThreads = kWarps * 32;  // 256
  constexpr int kBc = 16;
  constexpr int kDStride = D + 8;
  constexpr int kTStride = kBc + 2;  // 18 halfs = 9 uint32 words (gcd(9,32)=1)
  constexpr int kKSteps = D / 16;
  constexpr int kDTiles = D / 8;
  constexpr int kNTiles = kBc / 8;  // 2
  const float q_scale = a.scale * kLog2e;

  const std::uint32_t kv_head = blockIdx.x;
  const std::uint32_t split = blockIdx.y;
  const std::uint32_t gqa_tiles = (a.gqa_ratio + 15U) / 16U;
  const std::uint32_t row_chunk = blockIdx.z / gqa_tiles;
  const std::uint32_t gqa_base = (blockIdx.z % gqa_tiles) * 16U;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..7 -> query row within chunk
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int tid_in_group = lane & 3;

  const std::uint32_t row = row_chunk * kWarps + static_cast<std::uint32_t>(warp);
  const bool row_valid = row < a.rows;
  const std::uint32_t g0 = gqa_base + group;
  const std::uint32_t g1 = g0 + 8U;
  const bool valid0 = row_valid && g0 < a.gqa_ratio;
  const bool valid1 = row_valid && g1 < a.gqa_ratio;
  const std::uint32_t head0 = valid0 ? (kv_head * a.gqa_ratio + g0) : 0U;
  const std::uint32_t head1 = valid1 ? (kv_head * a.gqa_ratio + g1) : 0U;

  // Keep Q fragments in per-thread LDS.128 slots (32 KiB at D=128) so the
  // kernel stays well under 128 regs/thread with zero local-memory spills at
  // 2 CTAs/SM (16 warps/SM) while remaining under the 48 KiB static SMEM limit.
  __align__(16) __shared__ uint4 smem_q[kKSteps][kThreads];
  const float* q_ptr0 =
      valid0 ? reinterpret_cast<const float*>(a.q + row * a.q_nb1 + head0 * a.q_nb2) : nullptr;
  const float* q_ptr1 =
      valid1 ? reinterpret_cast<const float*>(a.q + row * a.q_nb1 + head1 * a.q_nb2) : nullptr;
#pragma unroll
  for (int ks = 0; ks < kKSteps; ++ks) {
    const int k0 = ks * 16 + tid_in_group * 2;
    const int k1 = k0 + 8;
    uint4 qv{0U, 0U, 0U, 0U};
    if (q_ptr0 != nullptr) {
      qv.x = PackFloat2ToHalf2U32(q_ptr0[k0] * q_scale, q_ptr0[k0 + 1] * q_scale);
      qv.z = PackFloat2ToHalf2U32(q_ptr0[k1] * q_scale, q_ptr0[k1 + 1] * q_scale);
    }
    if (q_ptr1 != nullptr) {
      qv.y = PackFloat2ToHalf2U32(q_ptr1[k0] * q_scale, q_ptr1[k0 + 1] * q_scale);
      qv.w = PackFloat2ToHalf2U32(q_ptr1[k1] * q_scale, q_ptr1[k1 + 1] * q_scale);
    }
    smem_q[ks][tid] = qv;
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

  __align__(4) __shared__ __half smem_k[kBc][kDStride];
  __align__(16) __shared__ __half smem_vt[D][kTStride];

  const std::uint32_t cells_per_split =
      ((a.cells + a.splits - 1) / a.splits + (kBc - 1)) & ~(kBc - 1);
  const std::uint32_t c_begin = split * cells_per_split;
  const std::uint32_t c_end = min(c_begin + cells_per_split, a.cells);

  const char* k_head_ptr = a.k + kv_head * a.k_nb2;
  const char* v_head_ptr = a.v + kv_head * a.v_nb2;
  const __half* mask_row = row_valid ? (a.mask + row * a.mask_row_elems) : nullptr;

  for (std::uint32_t kv0 = c_begin; kv0 < c_end; kv0 += kBc) {
    // Tile visible if ANY active row sees ANY cell in [kv0, kv0 + kBc).
    bool tile_visible = false;
    if (row_valid && lane < kBc && (kv0 + lane) < c_end) {
      const float mv = __half2float(mask_row[kv0 + lane]);
      tile_visible = !(isinf(mv) && mv < 0.0f);
    }
    if (!__syncthreads_or(tile_visible)) {
      continue;
    }

    DequantTileToSmem<D, kBc, kDStride, kType, kThreads>(k_head_ptr, a.k_nb1, kv0, c_end, smem_k,
                                                         tid);
    DequantTileToSmemTransposed<D, kBc, kTStride, kType, kThreads>(v_head_ptr, a.v_nb1, kv0, c_end,
                                                                   smem_vt, tid);
    __syncthreads();

    if (row_valid) {
      float s_acc[kNTiles][4];
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        s_acc[nt][0] = 0.0f;
        s_acc[nt][1] = 0.0f;
        s_acc[nt][2] = 0.0f;
        s_acc[nt][3] = 0.0f;
      }
#pragma unroll
      for (int ks = 0; ks < kKSteps; ++ks) {
        const uint4 qv = smem_q[ks][tid];
        const int k0 = ks * 16 + tid_in_group * 2;
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
          const int kv_n = nt * 8 + group;
          const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&smem_k[kv_n][k0]);
          const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(&smem_k[kv_n][k0 + 8]);
          MmaM16N8K16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3], qv.x, qv.y, qv.z,
                      qv.w, b0, b1, s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
        }
      }

      float row_max0 = -INFINITY;
      float row_max1 = -INFINITY;
      const __half* mask_p = mask_row + kv0;
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        const int c0 = nt * 8 + tid_in_group * 2;
        const int c1 = c0 + 1;
        const float mb0 = (kv0 + c0) < c_end ? (__half2float(mask_p[c0]) * kLog2e) : -INFINITY;
        const float mb1 = (kv0 + c1) < c_end ? (__half2float(mask_p[c1]) * kLog2e) : -INFINITY;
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
      const float exp_old0 = (isinf(m0) || isinf(m0_new)) ? 0.0f : exp2f(m0 - m0_new);
      const float exp_old1 = (isinf(m1) || isinf(m1_new)) ? 0.0f : exp2f(m1 - m1_new);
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
      std::uint32_t p_frag[4];
      {
        const float p00 =
            (isinf(s_acc[0][0]) && s_acc[0][0] < 0.0f) ? 0.0f : exp2f(s_acc[0][0] - m0);
        const float p01 =
            (isinf(s_acc[0][1]) && s_acc[0][1] < 0.0f) ? 0.0f : exp2f(s_acc[0][1] - m0);
        const float p02 =
            (isinf(s_acc[0][2]) && s_acc[0][2] < 0.0f) ? 0.0f : exp2f(s_acc[0][2] - m1);
        const float p03 =
            (isinf(s_acc[0][3]) && s_acc[0][3] < 0.0f) ? 0.0f : exp2f(s_acc[0][3] - m1);
        const float p10 =
            (isinf(s_acc[1][0]) && s_acc[1][0] < 0.0f) ? 0.0f : exp2f(s_acc[1][0] - m0);
        const float p11 =
            (isinf(s_acc[1][1]) && s_acc[1][1] < 0.0f) ? 0.0f : exp2f(s_acc[1][1] - m0);
        const float p12 =
            (isinf(s_acc[1][2]) && s_acc[1][2] < 0.0f) ? 0.0f : exp2f(s_acc[1][2] - m1);
        const float p13 =
            (isinf(s_acc[1][3]) && s_acc[1][3] < 0.0f) ? 0.0f : exp2f(s_acc[1][3] - m1);

        row_sum0 = (p00 + p01) + (p10 + p11);
        row_sum1 = (p02 + p03) + (p12 + p13);

        p_frag[0] = PackFloat2ToHalf2U32(p00, p01);
        p_frag[1] = PackFloat2ToHalf2U32(p02, p03);
        p_frag[2] = PackFloat2ToHalf2U32(p10, p11);
        p_frag[3] = PackFloat2ToHalf2U32(p12, p13);
      }
      row_sum0 += __shfl_xor_sync(0xFFFFFFFFU, row_sum0, 1);
      row_sum0 += __shfl_xor_sync(0xFFFFFFFFU, row_sum0, 2);
      row_sum1 += __shfl_xor_sync(0xFFFFFFFFU, row_sum1, 1);
      row_sum1 += __shfl_xor_sync(0xFFFFFFFFU, row_sum1, 2);
      l0 = l0 * exp_old0 + row_sum0;
      l1 = l1 * exp_old1 + row_sum1;

      const int k0 = tid_in_group * 2;
#pragma unroll
      for (int dt = 0; dt < kDTiles; ++dt) {
        const int d_col = dt * 8 + group;
        const std::uint32_t vb0 = *reinterpret_cast<const std::uint32_t*>(&smem_vt[d_col][k0]);
        const std::uint32_t vb1 = *reinterpret_cast<const std::uint32_t*>(&smem_vt[d_col][k0 + 8]);
        MmaM16N8K16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3], p_frag[0], p_frag[1],
                    p_frag[2], p_frag[3], vb0, vb1, o_acc[dt][0], o_acc[dt][1], o_acc[dt][2],
                    o_acc[dt][3]);
      }
    }
    __syncthreads();
  }

  if (!row_valid) {
    ggml_cuda_pdl_lc();
    return;
  }

  const auto write_row = [&](bool valid, std::uint32_t head, float m_in, float l_in, int hi) {
    if (!valid) return;
    if (a.splits == 1) {
      float m = m_in;
      float l = l_in;
      float sink_eo = 1.0f;
      if (a.sinks != nullptr) {
        const float sink = a.sinks[head] * kLog2e;
        const float m_new = fmaxf(m, sink);
        sink_eo = (isinf(m) || isinf(m_new)) ? 0.0f : exp2f(m - m_new);
        l = l * sink_eo + (isinf(m_new) ? 0.0f : exp2f(sink - m_new));
        m = m_new;
      }
      const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
      float* dst = a.out + (std::uint64_t{row} * a.heads + head) * D;
#pragma unroll
      for (int dt = 0; dt < kDTiles; ++dt) {
        const int d0 = dt * 8 + tid_in_group * 2;
        dst[d0] = o_acc[dt][hi] * sink_eo * inv_l;
        dst[d0 + 1] = o_acc[dt][hi + 1] * sink_eo * inv_l;
      }
    } else {
      const std::uint64_t p_slot = (std::uint64_t{row} * a.heads + head) * a.splits + split;
      float* p_dst = a.partial + p_slot * (D + 2);
      if (tid_in_group == 0) {
        p_dst[0] = isinf(m_in) ? m_in : (m_in * kLn2);
        p_dst[1] = l_in;
      }
#pragma unroll
      for (int dt = 0; dt < kDTiles; ++dt) {
        const int d0 = dt * 8 + tid_in_group * 2;
        p_dst[2 + d0] = o_acc[dt][hi];
        p_dst[2 + d0 + 1] = o_acc[dt][hi + 1];
      }
    }
  };
  write_row(valid0, head0, m0, l0, 0);
  write_row(valid1, head1, m1, l1, 2);
#else
  (void)a;
#endif
  ggml_cuda_pdl_lc();
}

// ------------ Zero-SMEM Register-Only 4-bit Decode Kernel (D=128, rows=1, gqa=1)
// One warp (32 threads) processes one D=128 cell at a time with 4 contiguous
// elements per lane (two __half2s decoded from a single 32-bit load straight
// into registers). Q and the Q*K dot product stay in FP32 so high-dynamic-range
// finite inputs cannot overflow FP16 products to inf -> NaN; online softmax
// runs warp-independently with zero K/V shared memory and zero loop barriers.
template <ggml_type kType>
__global__ void QuantDecode4BitVecD128Kernel(const __grid_constant__ QuantAttnArgs a) {
  ggml_cuda_pdl_sync();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 128;
  constexpr int kWarps = 8;

  const std::uint32_t kv_head = blockIdx.x;
  const std::uint32_t split = blockIdx.y;
  const std::uint32_t head = kv_head * a.gqa_ratio + blockIdx.z;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d0 = lane * 4;
  const float q_scale = a.scale * kLog2e;

  const float* qp = reinterpret_cast<const float*>(a.q + head * a.q_nb2) + d0;
  const float qf0 = qp[0] * q_scale;
  const float qf1 = qp[1] * q_scale;
  const float qf2 = qp[2] * q_scale;
  const float qf3 = qp[3] * q_scale;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m = -INFINITY;
  float l = 0.0f;

  // Decode helper: reads this lane's 4 contiguous elements as two __half2s.
  const auto load4 = [lane] __device__(const char* row_ptr, __half2& out0, __half2& out1) {
    if constexpr (kType == GGML_TYPE_Q4_1) {
      const int d_blk = lane >> 3;  // 0..3
      const int sub8 = lane & 7;    // 0..7
      const auto* b = reinterpret_cast<const block_q4_1*>(row_ptr) + d_blk;
      const std::uint32_t dm_bits = LoadU32Safe(&b->dm);
      const __half2 dm2 = *reinterpret_cast<const __half2*>(&dm_bits);
      const __half2 d2 = __low2half2(dm2);
      const __half2 m2 = __high2half2(dm2);
      const std::uint32_t w = LoadU32Safe(b->qs + (sub8 & 3) * 4);
      const unsigned shift = static_cast<unsigned>((sub8 >> 2) * 4);
      out0 = __hfma2(NibblesToHalf2(w >> shift, w >> (shift + 8U)), d2, m2);
      out1 = __hfma2(NibblesToHalf2(w >> (shift + 16U), w >> (shift + 24U)), d2, m2);
    } else {
      const int nblk = lane >> 4;      // 0..1
      const int sb = (lane >> 2) & 3;  // 0..3
      const int sub4 = lane & 3;       // 0..3
      const auto* b = reinterpret_cast<const block_nvfp4*>(row_ptr) + nblk;
      const std::uint8_t s_byte = b->d[sb];
      const std::uint32_t w = LoadU32Safe(b->qs + (sb * 8) + ((sub4 & 1) * 4));
      const unsigned shift = static_cast<unsigned>((sub4 >> 1) * 4);
#if defined(LLMP_PRECISION_E2M1_CVT)
      __half2 s2;
      if (__builtin_expect((s_byte & 0x80U) == 0U, 1)) {
        const __half_raw sh = __nv_cvt_fp8_to_halfraw(s_byte, __NV_E4M3);
        s2 = __half2(__half2_raw{sh.x, sh.x});
      } else {
        s2 = __float2half2_rn(precision::Ue4m3(s_byte));
      }
      const std::uint8_t p0 =
          static_cast<std::uint8_t>(((w >> shift) & 0x0FU) | (((w >> (shift + 8U)) & 0x0FU) << 4U));
      const std::uint8_t p1 = static_cast<std::uint8_t>(((w >> (shift + 16U)) & 0x0FU) |
                                                        (((w >> (shift + 24U)) & 0x0FU) << 4U));
      out0 = __hmul2(precision::E2m1x2(p0), s2);
      out1 = __hmul2(precision::E2m1x2(p1), s2);
#else
      const float scale = precision::Ue4m3(s_byte);
      out0 = __floats2half2_rn(precision::E2m1((w >> shift) & 0x0FU) * scale,
                               precision::E2m1((w >> (shift + 8U)) & 0x0FU) * scale);
      out1 = __floats2half2_rn(precision::E2m1((w >> (shift + 16U)) & 0x0FU) * scale,
                               precision::E2m1((w >> (shift + 24U)) & 0x0FU) * scale);
#endif
    }
  };

  const std::uint32_t cells_per_split = (a.cells + a.splits - 1U) / a.splits;
  const std::uint32_t c_begin = split * cells_per_split;
  const std::uint32_t c_end = min(c_begin + cells_per_split, a.cells);
  const char* k_head_ptr = a.k + kv_head * a.k_nb2;
  const char* v_head_ptr = a.v + kv_head * a.v_nb2;

  const auto accum_cell = [&](float mv, const __half2& k0, const __half2& k1, const __half2& v0,
                              const __half2& v1) {
    const float2 kf0 = __half22float2(k0);
    const float2 kf1 = __half22float2(k1);
    float dot = fmaf(qf0, kf0.x, fmaf(qf1, kf0.y, fmaf(qf2, kf1.x, qf3 * kf1.y)));
    dot += __shfl_xor_sync(0xFFFFFFFFU, dot, 16);
    dot += __shfl_xor_sync(0xFFFFFFFFU, dot, 8);
    dot += __shfl_xor_sync(0xFFFFFFFFU, dot, 4);
    dot += __shfl_xor_sync(0xFFFFFFFFU, dot, 2);
    dot += __shfl_xor_sync(0xFFFFFFFFU, dot, 1);

    const float s = dot + mv * kLog2e;
    const float m_new = fmaxf(m, s);
    const float eo = (isinf(m) || isinf(m_new)) ? 0.0f : exp2f(m - m_new);
    const float p = exp2f(s - m_new);
    const float2 vf0 = __half22float2(v0);
    const float2 vf1 = __half22float2(v1);
    m = m_new;
    l = l * eo + p;
    o0 = fmaf(p, vf0.x, o0 * eo);
    o1 = fmaf(p, vf0.y, o1 * eo);
    o2 = fmaf(p, vf1.x, o2 * eo);
    o3 = fmaf(p, vf1.y, o3 * eo);
  };

  std::uint32_t c = c_begin + static_cast<std::uint32_t>(warp);
  for (; c + kWarps < c_end; c += kWarps * 2) {
    const float mv0 = __half2float(a.mask[c]);
    const float mv1 = __half2float(a.mask[c + kWarps]);
    const bool vis0 = !(isinf(mv0) && mv0 < 0.0f);
    const bool vis1 = !(isinf(mv1) && mv1 < 0.0f);
    __half2 k0a, k1a, v0a, v1a, k0b, k1b, v0b, v1b;
    if (vis0) {
      load4(k_head_ptr + std::uint64_t{c} * a.k_nb1, k0a, k1a);
      load4(v_head_ptr + std::uint64_t{c} * a.v_nb1, v0a, v1a);
    }
    if (vis1) {
      load4(k_head_ptr + std::uint64_t{c + kWarps} * a.k_nb1, k0b, k1b);
      load4(v_head_ptr + std::uint64_t{c + kWarps} * a.v_nb1, v0b, v1b);
    }
    if (vis0) accum_cell(mv0, k0a, k1a, v0a, v1a);
    if (vis1) accum_cell(mv1, k0b, k1b, v0b, v1b);
  }
  if (c < c_end) {
    const float mv0 = __half2float(a.mask[c]);
    if (!(isinf(mv0) && mv0 < 0.0f)) {
      __half2 k0a, k1a, v0a, v1a;
      load4(k_head_ptr + std::uint64_t{c} * a.k_nb1, k0a, k1a);
      load4(v_head_ptr + std::uint64_t{c} * a.v_nb1, v0a, v1a);
      accum_cell(mv0, k0a, k1a, v0a, v1a);
    }
  }

  __shared__ float smem_m[kWarps];
  __shared__ float smem_l[kWarps];
  __shared__ float smem_o[kWarps][D];

  if (lane == 0) {
    smem_m[warp] = m;
    smem_l[warp] = l;
  }
  smem_o[warp][d0 + 0] = o0;
  smem_o[warp][d0 + 1] = o1;
  smem_o[warp][d0 + 2] = o2;
  smem_o[warp][d0 + 3] = o3;
  __syncthreads();

  if (warp == 0) {
    const float sink_scaled =
        (a.splits == 1 && a.sinks != nullptr) ? (a.sinks[head] * kLog2e) : -INFINITY;
    float gm = sink_scaled;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) gm = fmaxf(gm, smem_m[w]);
    float gl = (a.splits == 1 && a.sinks != nullptr && !isinf(gm)) ? exp2f(sink_scaled - gm) : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (smem_l[w] > 0.0f && !isinf(gm)) {
        const float ws = exp2f(smem_m[w] - gm);
        gl += smem_l[w] * ws;
        acc0 = fmaf(smem_o[w][d0 + 0], ws, acc0);
        acc1 = fmaf(smem_o[w][d0 + 1], ws, acc1);
        acc2 = fmaf(smem_o[w][d0 + 2], ws, acc2);
        acc3 = fmaf(smem_o[w][d0 + 3], ws, acc3);
      }
    }
    if (a.splits == 1) {
      const float inv_l = gl > 0.0f ? (1.0f / gl) : 0.0f;
      float* dst = a.out + std::uint64_t{head} * D + d0;
      dst[0] = acc0 * inv_l;
      dst[1] = acc1 * inv_l;
      dst[2] = acc2 * inv_l;
      dst[3] = acc3 * inv_l;
    } else {
      float* pd = a.partial + (std::uint64_t{head} * a.splits + split) * (D + 2);
      if (lane == 0) {
        pd[0] = isinf(gm) ? gm : (gm * kLn2);
        pd[1] = gl;
      }
      pd[2 + d0 + 0] = acc0;
      pd[2 + d0 + 1] = acc1;
      pd[2 + d0 + 2] = acc2;
      pd[2 + d0 + 3] = acc3;
    }
  }
#else
  (void)a;
#endif
  ggml_cuda_pdl_lc();
}

// ------------------------------------------------------------------ Dispatch

std::uint32_t ChooseDecodeSplits(std::uint32_t kv_heads, std::uint32_t z_tiles, std::uint32_t cells,
                                 int nsm, ggml_type type) {
  const std::uint32_t base_blocks = std::max<std::uint32_t>(1, kv_heads * z_tiles);
  const bool is_4bit = (type == GGML_TYPE_Q4_1 || type == GGML_TYPE_NVFP4);
  const std::uint32_t mult = is_4bit ? ((cells >= 65536U) ? 8U : (cells >= 16384U ? 4U : 2U)) : 2U;
  const std::uint32_t max_splits = is_4bit ? kMaxDecodeSplits : 64U;
  const std::uint32_t target_blocks = static_cast<std::uint32_t>(std::max(1, nsm)) * mult;
  if (base_blocks >= target_blocks) {
    return 1;
  }
  const std::uint32_t want = std::max<std::uint32_t>(1, target_blocks / base_blocks);
  const std::uint32_t max_by_cells = std::max<std::uint32_t>(1, cells / kMinCellsPerSplit);
  return std::min({want, max_by_cells, max_splits});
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
    return rows >= 1 && rows <= 16 && (head == 64 || head == 128);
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
  const std::uint32_t z_tiles = (Is4BitMmaOnly(k->type) && rows >= 2 && rows <= 16 && gqa >= 4)
                                    ? (((rows + 7U) / 8U) * gqa_tiles)
                                    : (rows * gqa_tiles);
  const std::uint32_t splits = ChooseDecodeSplits(kv_heads, z_tiles, cells, nsm, k->type);
  if (splits <= 1) return 0;
  constexpr std::uint64_t kPoolBlock = 256;
  const std::uint64_t bytes =
      std::uint64_t{rows} * heads * splits * static_cast<std::uint64_t>(head + 2) * sizeof(float);
  return (bytes + kPoolBlock - 1) / kPoolBlock * kPoolBlock;
}

// Original reused-smem.kv Bc=64 2-pass-merge body kept exclusively for Q4_0
// after GB10 before/after timing (prem4-b4-rev3-gpu) showed the transposed-V
// 4-pass-merge body regressed Q4_0 by 5.2-9.2% at 8K-32K (and 8.0% at 1K gqa=16)
// while improving Q8_0 by 1.75x at 32K gqa=16.
template <int D, bool kHasSoftcap>
__global__ void QuantDecodeMmaQ40Kernel(const __grid_constant__ QuantAttnArgs a) {
  ggml_cuda_pdl_sync();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr ggml_type kType = GGML_TYPE_Q4_0;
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
  const int group = lane >> 2;
  const int tid_in_group = lane & 3;

  const std::uint32_t g0 = gqa_base + group;
  const std::uint32_t g1 = g0 + 8U;
  const bool valid0 = g0 < a.gqa_ratio;
  const bool valid1 = g1 < a.gqa_ratio;
  const std::uint32_t head0 = valid0 ? (kv_head * a.gqa_ratio + g0) : 0U;
  const std::uint32_t head1 = valid1 ? (kv_head * a.gqa_ratio + g1) : 0U;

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
    bool tile_visible = false;
    if (tid < kBc && (kv0 + tid) < c_end) {
      const float mv = __half2float(mask_row[kv0 + tid]);
      tile_visible = !(isinf(mv) && mv < 0.0f);
    }
    if (!__syncthreads_or(tile_visible)) {
      continue;
    }

    DequantTileToSmem<D, kBc, kDStride, kType>(k_head_ptr, a.k_nb1, kv0, c_end, smem.kv, tid);
    __syncthreads();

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

  const bool verify_4bit = Is4BitMmaOnly(kType) && a.rows >= 2 && a.rows <= 16 && a.gqa_ratio >= 4;
  const std::uint32_t gqa_tiles = (a.gqa_ratio + 15U) / 16U;
  const std::uint32_t z_tiles =
      verify_4bit ? (((a.rows + 7U) / 8U) * gqa_tiles) : (a.rows * gqa_tiles);
  a.splits = ChooseDecodeSplits(a.kv_heads, z_tiles, a.cells, nsm, kType);

  ggml_cuda_pool_alloc<float> partial_buf(context.pool());
  if (a.splits > 1) {
    const std::size_t floats =
        std::size_t{a.rows} * a.heads * a.splits * static_cast<std::size_t>(D + 2);
    partial_buf.alloc(floats);
    a.partial = partial_buf.get();
  }

  const dim3 grid(a.kv_heads, a.splits, z_tiles);
  if constexpr (Is4BitMmaOnly(kType)) {
    if (verify_4bit) {
      const ggml_cuda_kernel_launch_params lp(grid, dim3(256), std::size_t{0}, context.stream());
      ggml_cuda_kernel_launch(QuantVerifyGqaKernel<D, kType>, lp, a);
    } else if constexpr (D == 128) {
      if (a.rows == 1 && a.gqa_ratio <= 1) {
        const ggml_cuda_kernel_launch_params lp(grid, dim3(256), std::size_t{0}, context.stream());
        ggml_cuda_kernel_launch(QuantDecode4BitVecD128Kernel<kType>, lp, a);
      } else {
        const ggml_cuda_kernel_launch_params lp(grid, dim3(128), std::size_t{0}, context.stream());
        ggml_cuda_kernel_launch(QuantDecodeMmaKernel<D, kType, false>, lp, a);
      }
    } else {
      const ggml_cuda_kernel_launch_params lp(grid, dim3(128), std::size_t{0}, context.stream());
      ggml_cuda_kernel_launch(QuantDecodeMmaKernel<D, kType, false>, lp, a);
    }
  } else if constexpr (kType == GGML_TYPE_Q4_0) {
    const ggml_cuda_kernel_launch_params lp(grid, dim3(128), std::size_t{0}, context.stream());
    if (a.softcap > 0.0f) {
      ggml_cuda_kernel_launch(QuantDecodeMmaQ40Kernel<D, true>, lp, a);
    } else {
      ggml_cuda_kernel_launch(QuantDecodeMmaQ40Kernel<D, false>, lp, a);
    }
  } else {
    const ggml_cuda_kernel_launch_params lp(grid, dim3(128), std::size_t{0}, context.stream());
    if (a.softcap > 0.0f) {
      ggml_cuda_kernel_launch(QuantDecodeMmaKernel<D, kType, true>, lp, a);
    } else {
      ggml_cuda_kernel_launch(QuantDecodeMmaKernel<D, kType, false>, lp, a);
    }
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
    if (q->ne[1] <= 16) {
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
    if (rows <= 16) {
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
