// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Shared device helpers and epilogue for sm_80+ INT8 MMA GGUF
// kernels (Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, IQ4_XS).

#ifndef LLMP_KERNELS_GGML_Q4K_Q80_INT8_MMA_COMMON_CUH_
#define LLMP_KERNELS_GGML_Q4K_Q80_INT8_MMA_COMMON_CUH_

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "common.cuh"
#include "kernels/device/cuda_smem_cache.cuh"
#include "kernels/ggml/q4k_q80_int8_mma.cuh"
#include "unary.cuh"

namespace llmp::kernels::ggml::int8_mma_detail {

// Minimum CUDA architecture compiled into the INT8 MMA device kernels.
// Kept host-visible so ccache's host preprocessor hashes architecture unlocks
// distinctly from older sm_120-only object files.
inline constexpr int kInt8MmaMinCudaArch = 800;

constexpr int kQ40BlockBytes = sizeof(block_q4_0);      // 18 B (8 blocks = 144 B = 9 x 16 B)
constexpr int kQ41BlockBytes = sizeof(block_q4_1);      // 20 B (8 blocks = 160 B = 10 x 16 B)
constexpr int kQ50BlockBytes = sizeof(block_q5_0);      // 22 B (8 blocks = 176 B = 11 x 16 B)
constexpr int kQ51BlockBytes = sizeof(block_q5_1);      // 24 B (8 blocks = 192 B = 12 x 16 B)
constexpr int kQ2KBlockBytes = sizeof(block_q2_K);      // 84 B
constexpr int kQ3KBlockBytes = sizeof(block_q3_K);      // 110 B
constexpr int kQ4KBlockBytes = sizeof(block_q4_K);      // 144 B = 9 x 16 B
constexpr int kQ5KBlockBytes = sizeof(block_q5_K);      // 176 B = 11 x 16 B
constexpr int kQ6KBlockBytes = sizeof(block_q6_K);      // 210 B
constexpr int kQ80BlockBytes = sizeof(block_q8_0);      // 34 B
constexpr int kIq4NlBlockBytes = sizeof(block_iq4_nl);  // 18 B
constexpr int kIq4XsBlockBytes = sizeof(block_iq4_xs);  // 136 B
constexpr int kColYBytes = sizeof(block_q8_1_mmq);      // 144 B = 9 x 16 B

static_assert(kQ40BlockBytes == 18);
static_assert(kQ41BlockBytes == 20);
static_assert(kQ50BlockBytes == 22);
static_assert(kQ51BlockBytes == 24);
static_assert(kQ2KBlockBytes == 84);
static_assert(kQ3KBlockBytes == 110);
static_assert(kQ4KBlockBytes == 144);
static_assert(kQ5KBlockBytes == 176);
static_assert(kQ6KBlockBytes == 210);
static_assert(kQ80BlockBytes == 34);
static_assert(kIq4NlBlockBytes == 18);
static_assert(kIq4XsBlockBytes == 136);
static_assert(kColYBytes == 144);

constexpr bool IsSupportedInt8MmaType(ggml_type t) {
  return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1 || t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1 ||
         t == GGML_TYPE_Q2_K || t == GGML_TYPE_Q3_K || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K ||
         t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_IQ4_NL ||
         t == GGML_TYPE_IQ4_XS;
}

constexpr int BlockElementsOf(ggml_type t) {
  return (t == GGML_TYPE_Q8_0 || t == GGML_TYPE_IQ4_NL) ? QK8_0 : QK_K;
}

template <int kBM, int kBN, bool kIds, bool kGlu>
__host__ __device__ constexpr size_t IdsOffsetOf(size_t main_smem_no_ids) {
  constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
  constexpr size_t kEpilogueSmem =
      kGlu ? (2 * static_cast<size_t>(kBN) * (kOutRows + 4) * sizeof(float))
           : (kIds ? (static_cast<size_t>(kBN) * (kBM + 4) * sizeof(float)) : 0);
  const size_t base = main_smem_no_ids > kEpilogueSmem ? main_smem_no_ids : kEpilogueSmem;
  return (base + 15U) & ~size_t{15U};
}

template <int kBM, int kBN, bool kIds, bool kGlu>
__host__ __device__ constexpr size_t TotalSmemOf(size_t main_smem_no_ids) {
  return IdsOffsetOf<kBM, kBN, kIds, kGlu>(main_smem_no_ids) +
         (kIds ? static_cast<size_t>(kBN) * sizeof(int32_t) : 0);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

constexpr int kColYU4 = kColYBytes / 16;     // 9
constexpr int kColYU32 = kColYBytes / 4;     // 36
constexpr int kQ4KU4 = kQ4KBlockBytes / 16;  // 9
constexpr int kQ4KU32 = kQ4KBlockBytes / 4;  // 36
constexpr int kQ5KU4 = kQ5KBlockBytes / 16;  // 11
constexpr int kQ5KU32 = kQ5KBlockBytes / 4;  // 44

__device__ __forceinline__ void CpAsyncCg16(void* smem_ptr, const void* gmem_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr)
               : "memory");
}

__device__ __forceinline__ void CpAsyncCg16Partial(void* smem_ptr, const void* gmem_ptr,
                                                   int src_bytes) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr), "l"(gmem_ptr),
               "r"(src_bytes)
               : "memory");
}

__device__ __forceinline__ void CpAsyncCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kPending>
__device__ __forceinline__ void CpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}

__device__ __forceinline__ void MmaS8S8S32Zero(int32_t d[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                               uint32_t a3, uint32_t b0, uint32_t b1) {
  const int32_t zero = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(zero));
}

__device__ __forceinline__ void MmaS8S8S32ZeroK16(int32_t d[4], uint32_t a0, uint32_t a1,
                                                  uint32_t b0) {
  const int32_t zero = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a0), "r"(a1), "r"(b0), "r"(zero));
}

__device__ __forceinline__ uint32_t LoadUnalignedU32(const uint32_t* row_u32, uint32_t byte_off) {
  const uint32_t w = byte_off >> 2;
  const uint32_t bit_shift = (byte_off & 3U) << 3;
  const uint32_t lo = row_u32[w];
  const uint32_t hi = row_u32[w + 1];
  return __funnelshift_r(lo, hi, bit_shift);
}

// Unpacks 4 6-bit scales (ksc=0,1) or 4 6-bit mins (ksc=2,3) from block_q4_K/q5_K::scales[12].
__device__ __forceinline__ uint32_t UnpackQ4KScales(uint32_t s0, uint32_t s1, uint32_t s2,
                                                    int ksc) {
  if (ksc == 0) {
    return s0 & 0x3F3F3F3FU;
  }
  if (ksc == 1) {
    return (s2 & 0x0F0F0F0FU) | ((s0 >> 2) & 0x30303030U);
  }
  if (ksc == 2) {
    return s1 & 0x3F3F3F3FU;
  }
  return ((s2 >> 4) & 0x0F0F0F0FU) | ((s1 >> 2) & 0x30303030U);
}

// Bit-exact unsigned 8-bit integer [0, 255] -> float with zero I2F instructions.
__device__ __forceinline__ float FastU8ToF32(uint32_t v) {
  constexpr float kMagicFloat = 8388608.0f;  // 2^23
  const uint32_t magic_bits = __float_as_uint(kMagicFloat);
  return __uint_as_float(magic_bits | (v & 0xFFU)) - kMagicFloat;
}

// Extracts unsigned byte `kb` (0..3) from `sc` and `mn` (each byte in [0, 63])
// into half2(sc_kb, mn_kb) with zero I2F / F2FP instructions via FP16 magic-OR
// (1024.0h = 0x6400; 0x6400 | x = 1024.0 + x exact for x in [0, 1023]) + __hsub2.
__device__ __forceinline__ half2 UnpackScaleMinHalf2(uint32_t sc, uint32_t mn, int kb) {
  const half2 kMagic = __float2half2_rn(1024.0f);
  const uint32_t magic_bits = *reinterpret_cast<const uint32_t*>(&kMagic);
  const uint32_t shift = static_cast<uint32_t>(kb * 8);
  const uint32_t lo = (sc >> shift) & 0xFFU;
  const uint32_t hi = (mn >> shift) & 0xFFU;
  const uint32_t packed = magic_bits | lo | (hi << 16);
  return __hsub2(*reinterpret_cast<const half2*>(&packed), kMagic);
}

// Decodes 4 4-bit nibbles (packed in low 4 bits of each byte of `nib`) through
// GGML's signed int8 kvalues_iq4nl[16] table using two __byte_perm instructions.
__device__ __forceinline__ uint32_t DecodeIq4Nl4(uint32_t nib) {
  constexpr uint32_t kLut0 = 0xBFAD9881U;  // -127, -104, -83, -65
  constexpr uint32_t kLut1 = 0xF6EADDCFU;  //  -49,  -35, -22, -10
  constexpr uint32_t kLut2 = 0x26190D01U;  //    1,   13,  25,  38
  constexpr uint32_t kLut3 = 0x71594535U;  //   53,   69,  89, 113
  const uint32_t s1 = (nib & 0x000F000FU) | ((nib >> 4) & 0x00F000F0U);
  const uint32_t sel = ((s1 & 0x00FFU) | (s1 >> 8)) & 0x7777U;
  const uint32_t lo8 = __byte_perm(kLut0, kLut1, sel);
  const uint32_t hi8 = __byte_perm(kLut2, kLut3, sel);
  const uint32_t mask = ((nib & 0x08080808U) >> 3) * 0xFFU;
  return (lo8 & ~mask) | (hi8 & mask);
}

// Quantizes a column-major SMEM stage [kBN x kStageLd] of `kOutRows` features
// (32, 64, or 128) into block_q8_1_mmq (D4, DS4, or D2S6).
template <int kOutRows, int kBN, int kNumThreads>
__device__ __forceinline__ void QuantizeStageToQ8Mmq(const float* __restrict__ stage, int stage_ld,
                                                     void* __restrict__ q8_dst, int q8_dst_layout,
                                                     int row_base_global, int col_low, int col_diff,
                                                     int64_t ncols_dst, int warp_id, int lane) {
  block_q8_1_mmq* const q8_blocks = static_cast<block_q8_1_mmq*>(q8_dst);
  if constexpr (kOutRows >= 64) {
    // Each 16-lane half-warp quantizes one 64-feature chunk of one column (4 floats/lane),
    // matching mmq.cuh's exact D4 / DS4 / D2S6 layout.
    constexpr int kChunks = kOutRows / 64;
    const int half = lane >> 4;          // 0..1
    const int lane_in_half = lane & 15;  // 0..15
    const int hw_id = warp_id * 2 + half;
    constexpr int kHalfWarps = (kNumThreads / 32) * 2;
    for (int u0 = 0; u0 < kBN * kChunks; u0 += kHalfWarps) {
      const int u = u0 + hw_id;
      if (u >= kBN * kChunks) break;
      const int j = u / kChunks;
      const int chunk = u % kChunks;
      const int i = chunk * 64 + lane_in_half * 4;
      const bool active = j < col_diff;
      const float4 xi = active ? *reinterpret_cast<const float4*>(stage + j * stage_ld + i)
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
      if (q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, offset, 32));
        }
      } else {
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, offset, 32));
        }
      }
      const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
      char4 q;
      q.x = static_cast<signed char>(roundf(xi.x * d_inv));
      q.y = static_cast<signed char>(roundf(xi.y * d_inv));
      q.z = static_cast<signed char>(roundf(xi.z * d_inv));
      q.w = static_cast<signed char>(roundf(xi.w * d_inv));
      const float d = amax > 0.0f ? (1.0f / d_inv) : 0.0f;
      float s = 0.0f;
      if (q8_dst_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        int sum_q = static_cast<int>(q.x) + static_cast<int>(q.y) + static_cast<int>(q.z) +
                    static_cast<int>(q.w);
        if (q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
#pragma unroll
          for (int offset = 2; offset > 0; offset >>= 1) {
            sum_q += __shfl_xor_sync(0xFFFFFFFFU, sum_q, offset, 32);
          }
        } else {
#pragma unroll
          for (int offset = 4; offset > 0; offset >>= 1) {
            sum_q += __shfl_xor_sync(0xFFFFFFFFU, sum_q, offset, 32);
          }
        }
        s = d * static_cast<float>(sum_q);
      }
      if (active) {
        const int feature = row_base_global + i;
        const int k_block = feature / QK8_1_MMQ;
        const int iqs = feature % QK8_1_MMQ;
        const int64_t ib = static_cast<int64_t>(k_block) * ncols_dst + col_low + j;
        reinterpret_cast<char4*>(q8_blocks[ib].qs)[iqs / 4] = q;
        if (q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
          if (iqs % 16 == 0 && iqs < 96) {
            q8_blocks[ib].d2s6[2 + iqs / 16] = __float2half(s);
            if (iqs % 64 == 0) {
              q8_blocks[ib].d2s6[iqs / 64] = __float2half(d);
            }
          }
        } else if (iqs % 32 == 0) {
          if (q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
            q8_blocks[ib].ds4[iqs / 32] = make_half2(d, s);
          } else {
            q8_blocks[ib].d4[iqs / 32] = d;
          }
        }
      }
    }
  } else {
    // kOutRows == 32: each 8-lane quarter-warp quantizes 32 features (D4 or DS4).
    const int quarter = lane >> 3;
    const int lane_in_q = lane & 7;
    const int q_id = warp_id * 4 + quarter;
    constexpr int kQuartersPerBlock = (kNumThreads / 32) * 4;
    const int i = lane_in_q * 4;
    const int feature = row_base_global + i;
    const int k_block = feature / QK8_1_MMQ;
    const int iqs = feature % QK8_1_MMQ;
    for (int j0 = 0; j0 < kBN; j0 += kQuartersPerBlock) {
      const int j = j0 + q_id;
      const bool active = j < col_diff;
      const float4 xi = active ? *reinterpret_cast<const float4*>(stage + j * stage_ld + i)
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
#pragma unroll
      for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, offset, 32));
      }
      const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
      char4 q;
      q.x = static_cast<signed char>(roundf(xi.x * d_inv));
      q.y = static_cast<signed char>(roundf(xi.y * d_inv));
      q.z = static_cast<signed char>(roundf(xi.z * d_inv));
      q.w = static_cast<signed char>(roundf(xi.w * d_inv));
      const float d = amax > 0.0f ? (1.0f / d_inv) : 0.0f;
      float s = 0.0f;
      if (q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
        int sum_q = static_cast<int>(q.x) + static_cast<int>(q.y) + static_cast<int>(q.z) +
                    static_cast<int>(q.w);
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
          sum_q += __shfl_xor_sync(0xFFFFFFFFU, sum_q, offset, 32);
        }
        s = d * static_cast<float>(sum_q);
      }
      if (active) {
        const int64_t ib = static_cast<int64_t>(k_block) * ncols_dst + col_low + j;
        reinterpret_cast<char4*>(q8_blocks[ib].qs)[iqs / 4] = q;
        if (lane_in_q == 0) {
          if (q8_dst_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
            q8_blocks[ib].ds4[iqs / 32] = make_half2(d, s);
          } else {
            q8_blocks[ib].d4[iqs / 32] = d;
          }
        }
      }
    }
  }
}

// Shared epilogue for dense / batched-head / MoE, supporting optional residual
// add, fused gate+up GLU (`kGlu`), routed pair-GLU against precomputed F32
// `gate_f32` (`!kGlu && gate_f32 != nullptr`), and fused Q8_1_MMQ write-back.
template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kMTiles, int kNTiles,
          bool kIds, bool kGlu>
__device__ __forceinline__ void WriteEpilogue(
    const float acc[kMTiles][kNTiles][4], uint8_t* smem_raw, const int32_t* ids_dst_s,
    float* __restrict__ dst_plane, const float* __restrict__ add_plane,
    const float* __restrict__ gate_f32, void* __restrict__ q8_dst, int q8_dst_layout,
    ggml_glu_op glu_op, float glu_limit, bool dst_bf16, int row_base_global, int valid_rows,
    int col_low, int col_diff, int64_t ncols_dst, int64_t stride_col_dst, int64_t stride_col_add,
    int tid, int warp_id, int lane, int warp_m, int warp_n) {
  constexpr int kWarpM = kBM / kWarpsM;
  constexpr int kWarpN = kBN / kWarpsN;
  const int g = lane >> 2;
  const int l = lane & 3;
  const int warp_row0 = warp_m * kWarpM;
  const int warp_col0 = warp_n * kWarpN;

  if constexpr (!kGlu) {
    if (gate_f32 != nullptr) {
      if (q8_dst != nullptr) {
        constexpr int kStageLd = kBM + 4;
        float* const stage = reinterpret_cast<float*>(smem_raw);
        __syncthreads();
#pragma unroll
        for (int n = 0; n < kNTiles; ++n) {
          const int j0 = warp_col0 + n * 8 + l * 2;
          const int j1 = j0 + 1;
          const int64_t out_col0 = kIds ? (j0 < col_diff ? ids_dst_s[j0] : 0) : (col_low + j0);
          const int64_t out_col1 = kIds ? (j1 < col_diff ? ids_dst_s[j1] : 0) : (col_low + j1);
#pragma unroll
          for (int m = 0; m < kMTiles; ++m) {
            const int r0 = warp_row0 + m * 16 + g;
            const int r8 = r0 + 8;
            const int gr0 = row_base_global + r0;
            const int gr8 = row_base_global + r8;
            if (j0 < col_diff) {
              stage[j0 * kStageLd + r0] =
                  r0 < valid_rows
                      ? ggml_cuda_op_glu_single(glu_op, gate_f32[out_col0 * stride_col_dst + gr0],
                                                acc[m][n][0], glu_limit)
                      : 0.0f;
              stage[j0 * kStageLd + r8] =
                  r8 < valid_rows
                      ? ggml_cuda_op_glu_single(glu_op, gate_f32[out_col0 * stride_col_dst + gr8],
                                                acc[m][n][2], glu_limit)
                      : 0.0f;
            }
            if (j1 < col_diff) {
              stage[j1 * kStageLd + r0] =
                  r0 < valid_rows
                      ? ggml_cuda_op_glu_single(glu_op, gate_f32[out_col1 * stride_col_dst + gr0],
                                                acc[m][n][1], glu_limit)
                      : 0.0f;
              stage[j1 * kStageLd + r8] =
                  r8 < valid_rows
                      ? ggml_cuda_op_glu_single(glu_op, gate_f32[out_col1 * stride_col_dst + gr8],
                                                acc[m][n][3], glu_limit)
                      : 0.0f;
            }
          }
        }
        __syncthreads();
        QuantizeStageToQ8Mmq<kBM, kBN, kNumThreads>(stage, kStageLd, q8_dst, q8_dst_layout,
                                                    row_base_global, col_low, col_diff, ncols_dst,
                                                    warp_id, lane);
      } else {
#pragma unroll
        for (int n = 0; n < kNTiles; ++n) {
          const int j0 = warp_col0 + n * 8 + l * 2;
          const int j1 = j0 + 1;
          const int64_t out_col0 = kIds ? (j0 < col_diff ? ids_dst_s[j0] : 0) : (col_low + j0);
          const int64_t out_col1 = kIds ? (j1 < col_diff ? ids_dst_s[j1] : 0) : (col_low + j1);
#pragma unroll
          for (int m = 0; m < kMTiles; ++m) {
            const int r0 = warp_row0 + m * 16 + g;
            const int r8 = r0 + 8;
            const int gr0 = row_base_global + r0;
            const int gr8 = row_base_global + r8;
            if (j0 < col_diff) {
              if (r0 < valid_rows) {
                const int64_t k = out_col0 * stride_col_dst + gr0;
                dst_plane[k] =
                    ggml_cuda_op_glu_single(glu_op, gate_f32[k], acc[m][n][0], glu_limit);
              }
              if (r8 < valid_rows) {
                const int64_t k = out_col0 * stride_col_dst + gr8;
                dst_plane[k] =
                    ggml_cuda_op_glu_single(glu_op, gate_f32[k], acc[m][n][2], glu_limit);
              }
            }
            if (j1 < col_diff) {
              if (r0 < valid_rows) {
                const int64_t k = out_col1 * stride_col_dst + gr0;
                dst_plane[k] =
                    ggml_cuda_op_glu_single(glu_op, gate_f32[k], acc[m][n][1], glu_limit);
              }
              if (r8 < valid_rows) {
                const int64_t k = out_col1 * stride_col_dst + gr8;
                dst_plane[k] =
                    ggml_cuda_op_glu_single(glu_op, gate_f32[k], acc[m][n][3], glu_limit);
              }
            }
          }
        }
      }
      return;
    }

    if constexpr (kIds) {
      if (dst_bf16) {
        auto* const dst_b = reinterpret_cast<nv_bfloat16*>(dst_plane);
#pragma unroll
        for (int n = 0; n < kNTiles; ++n) {
          const int j0 = warp_col0 + n * 8 + l * 2;
          const int j1 = j0 + 1;
          const int64_t out_col0 = j0 < col_diff ? ids_dst_s[j0] : 0;
          const int64_t out_col1 = j1 < col_diff ? ids_dst_s[j1] : 0;
#pragma unroll
          for (int m = 0; m < kMTiles; ++m) {
            const int r0 = warp_row0 + m * 16 + g;
            const int r8 = r0 + 8;
            const int gr0 = row_base_global + r0;
            const int gr8 = row_base_global + r8;
            if (j0 < col_diff) {
              if (r0 < valid_rows) {
                float v = acc[m][n][0];
                if (add_plane != nullptr) v += add_plane[out_col0 * stride_col_add + gr0];
                dst_b[out_col0 * stride_col_dst + gr0] = __float2bfloat16_rn(v);
              }
              if (r8 < valid_rows) {
                float v = acc[m][n][2];
                if (add_plane != nullptr) v += add_plane[out_col0 * stride_col_add + gr8];
                dst_b[out_col0 * stride_col_dst + gr8] = __float2bfloat16_rn(v);
              }
            }
            if (j1 < col_diff) {
              if (r0 < valid_rows) {
                float v = acc[m][n][1];
                if (add_plane != nullptr) v += add_plane[out_col1 * stride_col_add + gr0];
                dst_b[out_col1 * stride_col_dst + gr0] = __float2bfloat16_rn(v);
              }
              if (r8 < valid_rows) {
                float v = acc[m][n][3];
                if (add_plane != nullptr) v += add_plane[out_col1 * stride_col_add + gr8];
                dst_b[out_col1 * stride_col_dst + gr8] = __float2bfloat16_rn(v);
              }
            }
          }
        }
        return;
      }
    }

#pragma unroll
    for (int n = 0; n < kNTiles; ++n) {
      const int j0 = warp_col0 + n * 8 + l * 2;
      const int j1 = j0 + 1;
      const int64_t out_col0 = kIds ? (j0 < col_diff ? ids_dst_s[j0] : 0) : (col_low + j0);
      const int64_t out_col1 = kIds ? (j1 < col_diff ? ids_dst_s[j1] : 0) : (col_low + j1);
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        const int r0 = warp_row0 + m * 16 + g;
        const int r8 = r0 + 8;
        const int gr0 = row_base_global + r0;
        const int gr8 = row_base_global + r8;
        if (j0 < col_diff) {
          if (r0 < valid_rows) {
            float v = acc[m][n][0];
            if (add_plane != nullptr) v += add_plane[out_col0 * stride_col_add + gr0];
            dst_plane[out_col0 * stride_col_dst + gr0] = v;
          }
          if (r8 < valid_rows) {
            float v = acc[m][n][2];
            if (add_plane != nullptr) v += add_plane[out_col0 * stride_col_add + gr8];
            dst_plane[out_col0 * stride_col_dst + gr8] = v;
          }
        }
        if (j1 < col_diff) {
          if (r0 < valid_rows) {
            float v = acc[m][n][1];
            if (add_plane != nullptr) v += add_plane[out_col1 * stride_col_add + gr0];
            dst_plane[out_col1 * stride_col_dst + gr0] = v;
          }
          if (r8 < valid_rows) {
            float v = acc[m][n][3];
            if (add_plane != nullptr) v += add_plane[out_col1 * stride_col_add + gr8];
            dst_plane[out_col1 * stride_col_dst + gr8] = v;
          }
        }
      }
    }
  } else {
    // kGlu == true: rows 0..kOutRows-1 are `up`, rows kOutRows..kBM-1 are `gate`.
    constexpr int kOutRows = kBM / 2;
    constexpr int kStageLd = kOutRows + 4;  // bank-conflict-free
    float* const stage_up = reinterpret_cast<float*>(smem_raw);
    float* const stage_gate = stage_up + static_cast<size_t>(kBN) * kStageLd;

    __syncthreads();
#pragma unroll
    for (int n = 0; n < kNTiles; ++n) {
      const int j0 = warp_col0 + n * 8 + l * 2;
      const int j1 = j0 + 1;
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        const int r0 = warp_row0 + m * 16 + g;
        const int r8 = r0 + 8;
        float* const dst_buf0 = (r0 < kOutRows) ? stage_up : stage_gate;
        const int lr0 = r0 & (kOutRows - 1);
        float* const dst_buf8 = (r8 < kOutRows) ? stage_up : stage_gate;
        const int lr8 = r8 & (kOutRows - 1);
        if (j0 < col_diff) {
          dst_buf0[j0 * kStageLd + lr0] = acc[m][n][0];
          dst_buf8[j0 * kStageLd + lr8] = acc[m][n][2];
        }
        if (j1 < col_diff) {
          dst_buf0[j1 * kStageLd + lr0] = acc[m][n][1];
          dst_buf8[j1 * kStageLd + lr8] = acc[m][n][3];
        }
      }
    }
    __syncthreads();

    if (q8_dst != nullptr) {
      // Apply GLU in-place into stage_up, then quantize via QuantizeStageToQ8Mmq.
      constexpr int kTotalOut = kBN * kOutRows;
#pragma unroll
      for (int idx = tid; idx < kTotalOut; idx += kNumThreads) {
        const int j = idx / kOutRows;
        const int r = idx % kOutRows;
        if (j < col_diff) {
          stage_up[j * kStageLd + r] =
              r < valid_rows ? ggml_cuda_op_glu_single(glu_op, stage_gate[j * kStageLd + r],
                                                       stage_up[j * kStageLd + r], glu_limit)
                             : 0.0f;
        }
      }
      __syncthreads();
      QuantizeStageToQ8Mmq<kOutRows, kBN, kNumThreads>(stage_up, kStageLd, q8_dst, q8_dst_layout,
                                                       row_base_global, col_low, col_diff,
                                                       ncols_dst, warp_id, lane);
    } else {
      constexpr int kTotalOut = kBN * kOutRows;
#pragma unroll
      for (int idx = tid; idx < kTotalOut; idx += kNumThreads) {
        const int j = idx / kOutRows;
        const int r = idx % kOutRows;
        if (j < col_diff && r < valid_rows) {
          const float up_v = stage_up[j * kStageLd + r];
          const float gt_v = stage_gate[j * kStageLd + r];
          const float act = ggml_cuda_op_glu_single(glu_op, gt_v, up_v, glu_limit);
          const int64_t out_col = kIds ? ids_dst_s[j] : (col_low + j);
          dst_plane[out_col * stride_col_dst + row_base_global + r] = act;
        }
      }
    }
  }
}

__device__ __forceinline__ int32_t MapIdsDstCol(int32_t flat, int dst_used, int dst_slots) {
  if (dst_used > 0 && dst_slots > dst_used) {
    return (flat / dst_used) * dst_slots + (flat % dst_used);
  }
  return flat;
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

inline int IdsDstSlotsOf(const mmq_args& args, int dst_used) {
  if (dst_used > 0 && args.nrows_dst > 0 &&
      args.stride_channel_dst > args.nrows_dst * static_cast<int64_t>(dst_used) &&
      args.stride_channel_dst % args.nrows_dst == 0) {
    return static_cast<int>(args.stride_channel_dst / args.nrows_dst);
  }
  return 0;
}

inline int64_t TotalXBytes(const mmq_args& args, int blocks_per_row, int block_bytes) {
  const int64_t row_span = (args.nrows_x - 1) * args.stride_row_x + blocks_per_row;
  const int64_t chan_span =
      args.nchannels_x > 1 ? (args.nchannels_x - 1) * args.stride_channel_x : 0;
  const int64_t samp_span = args.nsamples_x > 1 ? (args.nsamples_x - 1) * args.stride_sample_x : 0;
  return (samp_span + chan_span + row_span) * block_bytes;
}

cudaError_t LaunchQ2KInt8Mma(const mmq_args& args, bool has_ids, bool has_gate,
                             const float* gate_f32, ggml_glu_op glu_op, float glu_limit,
                             void* q8_dst, int q8_dst_layout, bool dst_bf16, int dst_used,
                             cudaStream_t stream);
cudaError_t LaunchQ3KInt8Mma(const mmq_args& args, bool has_ids, bool has_gate,
                             const float* gate_f32, ggml_glu_op glu_op, float glu_limit,
                             void* q8_dst, int q8_dst_layout, bool dst_bf16, int dst_used,
                             cudaStream_t stream);
cudaError_t LaunchQ5KInt8Mma(const mmq_args& args, bool has_ids, bool has_gate,
                             const float* gate_f32, ggml_glu_op glu_op, float glu_limit,
                             void* q8_dst, int q8_dst_layout, bool dst_bf16, int dst_used,
                             cudaStream_t stream);
cudaError_t LaunchQ6KInt8Mma(const mmq_args& args, bool has_ids, bool has_gate,
                             const float* gate_f32, ggml_glu_op glu_op, float glu_limit,
                             void* q8_dst, int q8_dst_layout, bool dst_bf16, int dst_used,
                             cudaStream_t stream);
cudaError_t LaunchIq4XsInt8Mma(const mmq_args& args, bool has_ids, bool has_gate,
                               const float* gate_f32, ggml_glu_op glu_op, float glu_limit,
                               void* q8_dst, int q8_dst_layout, bool dst_bf16, int dst_used,
                               cudaStream_t stream);
cudaError_t LaunchIq4NlInt8Mma(const mmq_args& args, bool has_ids, bool has_gate,
                               const float* gate_f32, ggml_glu_op glu_op, float glu_limit,
                               void* q8_dst, int q8_dst_layout, bool dst_bf16, int dst_used,
                               cudaStream_t stream);

}  // namespace llmp::kernels::ggml::int8_mma_detail

#endif  // LLMP_KERNELS_GGML_Q4K_Q80_INT8_MMA_COMMON_CUH_
