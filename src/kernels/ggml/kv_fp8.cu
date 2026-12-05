// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Opt-in FP8 (OCP E4M3, D-108 / W6) KV cache CUDA kernels:
//   SetRowsFp8       Warp-per-row vectorized float4 -> E4M3 uint32_t scattered
//                    store with RE-069-safe PDL (zero scratch).
//   KvDecodeFp8F16   Vectorized uint32_t -> uint2 (4x E4M3 -> 4x F16) decode
//                    for D=256/512 or non-MMA fallback (zero scratch).
//   FlashAttnVecFp8  Capability-gated (kF16Mma):
//                    - On-chip dequant Tensor-Core MMA prefill (Br=64, Bc=32,
//                      D=64/128, zero scratch)
//                    - GQA-packed split-K Tensor-Core MMA decode (Bc=64,
//                      D=64/128, GQA >= 3, cells >= 1024; 1x KV read per KV head)
//                    - Vector split-K fallback for D=256/512 and short decode.

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>

#include "base/bytes.h"
#include "common.cuh"
#include "execution/registry.h"
#include "kernels/ggml/kv_fp8.h"
#include "kernels/ggml/launch.h"

namespace llmp::kernels::ggml {
namespace {

constexpr int kStoreThreads = 256;
constexpr int kStoreWarpCtaThreads = 128;  // 4 warps/CTA
constexpr int kDecodeThreads = 256;
constexpr int kAttnWarps = 4;
constexpr int kAttnThreads = kAttnWarps * 32;
constexpr std::uint32_t kMaxFp8Splits = 32;
constexpr std::uint32_t kMaxMmaDecodeSplits = 64;
constexpr std::uint32_t kMinCellsPerSplit = 128;

__device__ __forceinline__ float2 Fp8x2ToFloat2(std::uint16_t raw) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
  return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

__device__ __forceinline__ std::uint8_t FloatToFp8(float v) {
  return static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ std::uint16_t Float2ToFp8x2(float2 v) {
  return static_cast<std::uint16_t>(__nv_cvt_float2_to_fp8x2(v, __NV_SATFINITE, __NV_E4M3));
}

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

// ------------------------------------------------------------------ SetRowsFp8

struct SetRowsFp8Params {
  const float* values;
  const void* ids;
  std::uint8_t* dst;
  std::uint64_t val_nb1;  // elements
  std::uint64_t val_nb2;
  std::uint64_t val_nb3;
  std::uint64_t ids_nb0;  // elements
  std::uint64_t ids_nb1;
  std::uint64_t ids_nb2;
  std::uint64_t dst_nb1;  // bytes
  std::uint64_t dst_nb2;
  std::uint64_t dst_nb3;
  uint3 rows_fd;
  uint3 planes_fd;
  uint3 ids_planes_fd;
  uint3 ids_batches_fd;
  std::uint32_t ne0;
  std::uint32_t rows;
  std::uint32_t planes;
  std::uint32_t ids_planes;
  std::uint32_t ids_batches;
  std::uint32_t total;
  std::uint32_t total_rows;
  bool ids64;
};

__global__ void SetRowsFp8WarpVec4Kernel(const __grid_constant__ SetRowsFp8Params p) {
  ggml_cuda_pdl_sync();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const std::uint32_t warps_per_cta = blockDim.x >> 5;
  const std::uint32_t flat = blockIdx.x * warps_per_cta + warp;
  if (flat < p.total_rows) {
    auto split = fast_div_modulo(flat, p.rows_fd);
    const std::uint32_t row = split.y;
    split = fast_div_modulo(split.x, p.planes_fd);
    const std::uint32_t plane = split.y;
    const std::uint32_t batch = split.x;
    const std::uint32_t ids_plane = fastmodulo(plane, p.ids_planes_fd);
    const std::uint32_t ids_batch = fastmodulo(batch, p.ids_batches_fd);
    const std::uint64_t id_off = row * p.ids_nb0 + ids_plane * p.ids_nb1 + ids_batch * p.ids_nb2;
    const std::int64_t dst_row = p.ids64 ? static_cast<const std::int64_t*>(p.ids)[id_off]
                                         : static_cast<const std::int32_t*>(p.ids)[id_off];

    const auto* v_row = reinterpret_cast<const float4*>(
        p.values + row * p.val_nb1 + plane * p.val_nb2 + batch * p.val_nb3);
    auto* d_row = reinterpret_cast<std::uint32_t*>(
        p.dst + dst_row * p.dst_nb1 + plane * p.dst_nb2 + batch * p.dst_nb3);
    const std::uint32_t quads = p.ne0 >> 2U;
    for (std::uint32_t q = lane; q < quads; q += 32U) {
      const float4 fv = v_row[q];
      const std::uint32_t lo = Float2ToFp8x2(make_float2(fv.x, fv.y));
      const std::uint32_t hi = Float2ToFp8x2(make_float2(fv.z, fv.w));
      d_row[q] = lo | (hi << 16U);
    }
  }
  ggml_cuda_pdl_lc();
}

__global__ void SetRowsFp8Kernel(const __grid_constant__ SetRowsFp8Params p) {
  ggml_cuda_pdl_sync();
  const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < p.total) {
    const std::uint32_t col = idx % p.ne0;
    const std::uint32_t rem0 = idx / p.ne0;
    const std::uint32_t row = rem0 % p.rows;
    const std::uint32_t rem1 = rem0 / p.rows;
    const std::uint32_t plane = rem1 % p.planes;
    const std::uint32_t batch = rem1 / p.planes;

    const std::uint32_t ids_plane = plane % p.ids_planes;
    const std::uint32_t ids_batch = batch % p.ids_batches;
    const std::uint64_t id_off = row * p.ids_nb0 + ids_plane * p.ids_nb1 + ids_batch * p.ids_nb2;
    const std::int64_t dst_row = p.ids64 ? static_cast<const std::int64_t*>(p.ids)[id_off]
                                         : static_cast<const std::int32_t*>(p.ids)[id_off];

    const float val = p.values[row * p.val_nb1 + plane * p.val_nb2 + batch * p.val_nb3 + col];
    p.dst[dst_row * p.dst_nb1 + plane * p.dst_nb2 + batch * p.dst_nb3 + col] = FloatToFp8(val);
  }
  ggml_cuda_pdl_lc();
}

// ------------------------------------------------------------- KvDecodeFp8F16

__global__ void KvDecodeFp8F16Vec4Kernel(const std::uint32_t* src, uint2* dst,
                                         std::uint32_t quads) {
  ggml_cuda_pdl_sync();
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < quads) {
    const std::uint32_t w = src[i];
    const __half2_raw h0 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(w & 0xFFFFU), __NV_E4M3);
    const __half2_raw h1 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(w >> 16U), __NV_E4M3);
    uint2 packed;
    packed.x = *reinterpret_cast<const std::uint32_t*>(&h0);
    packed.y = *reinterpret_cast<const std::uint32_t*>(&h1);
    dst[i] = packed;
  }
  ggml_cuda_pdl_lc();
}

__global__ void KvDecodeFp8F16Kernel(const std::uint16_t* src, __half2* dst, std::uint32_t pairs) {
  ggml_cuda_pdl_sync();
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < pairs) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(src[i], __NV_E4M3);
    dst[i] = *reinterpret_cast<const __half2*>(&h);
  }
  ggml_cuda_pdl_lc();
}

__global__ void KvDecodeFp8F16StridedKernel(const std::uint8_t* src, __half2* dst,
                                            std::uint32_t pairs_per_row, std::uint32_t ne1,
                                            std::uint32_t ne2, std::uint64_t nb1, std::uint64_t nb2,
                                            std::uint64_t nb3, std::uint32_t total_pairs) {
  ggml_cuda_pdl_sync();
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total_pairs) {
    const std::uint32_t p = i % pairs_per_row;
    const std::uint32_t row_flat = i / pairs_per_row;
    const std::uint32_t i1 = row_flat % ne1;
    const std::uint32_t rem = row_flat / ne1;
    const std::uint32_t i2 = rem % ne2;
    const std::uint32_t i3 = rem / ne2;
    const std::uint8_t* pair_ptr =
        src + i1 * nb1 + i2 * nb2 + i3 * nb3 + (static_cast<std::uint64_t>(p) * 2U);
    const std::uint16_t raw =
        static_cast<std::uint16_t>(pair_ptr[0]) | (static_cast<std::uint16_t>(pair_ptr[1]) << 8U);
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
    dst[i] = *reinterpret_cast<const __half2*>(&h);
  }
  ggml_cuda_pdl_lc();
}

// ------------------------------------------------------------ FlashAttnVecFp8

struct FlashAttnFp8Args {
  const char* q;
  const char* k;
  const char* v;
  const __half* mask;
  const float* sinks;
  float* out;
  float* partial;  // split-K buffer when splits > 1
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

// Cooperatively dequantize kRows rows of E4M3 FP8 into smem[kRows][kDStride]
// using 128 threads (4-byte uint32_t global loads -> 8-byte uint2 smem stores).
template <int D, int kRows, int kDStride>
__device__ __forceinline__ void DequantFp8TileToSmem(const char* head_ptr, std::uint64_t row_stride,
                                                     std::uint32_t kv0, std::uint32_t c_end,
                                                     __half (*smem)[kDStride], int tid) {
  constexpr int kWordsPerRow = D / 4;
  constexpr int kTotalWords = kRows * kWordsPerRow;
#pragma unroll
  for (int w = tid; w < kTotalWords; w += 128) {
    const int kv_local = w / kWordsPerRow;
    const int d4 = w % kWordsPerRow;
    const std::uint32_t c_idx = kv0 + kv_local;
    auto* dst = reinterpret_cast<uint2*>(&smem[kv_local][d4 * 4]);
    if (c_idx >= c_end) {
      *dst = make_uint2(0U, 0U);
      continue;
    }
    const std::uint32_t raw =
        reinterpret_cast<const std::uint32_t*>(head_ptr + c_idx * row_stride)[d4];
    const __half2_raw h0 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(raw & 0xFFFFU), __NV_E4M3);
    const __half2_raw h1 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(raw >> 16U), __NV_E4M3);
    *dst = make_uint2(*reinterpret_cast<const std::uint32_t*>(&h0),
                      *reinterpret_cast<const std::uint32_t*>(&h1));
  }
}

// ----------------------------------------- GQA-Packed Split-K MMA Decode Kernel

template <int D, bool kHasSoftcap>
__global__ void Fp8DecodeMmaKernel(const __grid_constant__ FlashAttnFp8Args a) {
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

    DequantFp8TileToSmem<D, kBc, kDStride>(k_head_ptr, a.k_nb1, kv0, c_end, smem.kv, tid);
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
    DequantFp8TileToSmem<D, kBc, kDStride>(v_head_ptr, a.v_nb1, kv0, c_end, smem.kv, tid);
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
      float g_l = (a.splits == 1 && a.sinks != nullptr && !isinf(g_m))
                      ? expf(a.sinks[head] - g_m)
                      : 0.0f;
      float w_scale[kWarps];
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        const float s = (smem_l[w][m_idx] > 0.0f && !isinf(g_m))
                            ? expf(smem_m[w][m_idx] - g_m)
                            : 0.0f;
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

// ------------------------------------- On-Chip Dequant Tensor-Core MMA Prefill

template <int D, bool kHasSoftcap>
__global__ void Fp8PrefillMmaKernel(const __grid_constant__ FlashAttnFp8Args a) {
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
  const float* q_ptr0 = (r0 < a.rows)
                            ? reinterpret_cast<const float*>(a.q + r0 * a.q_nb1 + head * a.q_nb2)
                            : nullptr;
  const float* q_ptr1 = (r1 < a.rows)
                            ? reinterpret_cast<const float*>(a.q + r1 * a.q_nb1 + head * a.q_nb2)
                            : nullptr;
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
          if (kv0 + m_col_half + c < a.cells) {
            const float mv = __half2float(mp[c]);
            if (!(isinf(mv) && mv < 0.0f)) {
              tile_visible = true;
              break;
            }
          }
        }
      }
    }
    if (!__syncthreads_or(tile_visible)) {
      continue;
    }

    DequantFp8TileToSmem<D, kBc, kDStride>(k_head_ptr, a.k_nb1, kv0, a.cells, smem_k, tid);
    DequantFp8TileToSmem<D, kBc, kDStride>(v_head_ptr, a.v_nb1, kv0, a.cells, smem_v, tid);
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
      const bool in0 = (kv0 + c0) < a.cells;
      const bool in1 = (kv0 + c1) < a.cells;
      if constexpr (kHasSoftcap) {
        s_acc[nt][0] = a.softcap * tanhf(s_acc[nt][0] * inv_softcap);
        s_acc[nt][1] = a.softcap * tanhf(s_acc[nt][1] * inv_softcap);
        s_acc[nt][2] = a.softcap * tanhf(s_acc[nt][2] * inv_softcap);
        s_acc[nt][3] = a.softcap * tanhf(s_acc[nt][3] * inv_softcap);
      }
      if (mask_p0 != nullptr) {
        s_acc[nt][0] = in0 ? (s_acc[nt][0] + __half2float(mask_p0[c0])) : -INFINITY;
        s_acc[nt][1] = in1 ? (s_acc[nt][1] + __half2float(mask_p0[c1])) : -INFINITY;
      } else {
        s_acc[nt][0] = -INFINITY;
        s_acc[nt][1] = -INFINITY;
      }
      if (mask_p1 != nullptr) {
        s_acc[nt][2] = in0 ? (s_acc[nt][2] + __half2float(mask_p1[c0])) : -INFINITY;
        s_acc[nt][3] = in1 ? (s_acc[nt][3] + __half2float(mask_p1[c1])) : -INFINITY;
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

// ------------------------------------------------ Scalar Vector Fallback Kernel

template <int D, bool kHasSoftcap>
__global__ void FlashAttnVecFp8Kernel(const __grid_constant__ FlashAttnFp8Args a) {
  ggml_cuda_pdl_sync();
  constexpr int kElemsPerLane = D / 32;
  constexpr int kPairsPerLane = kElemsPerLane / 2;

  const std::uint32_t head = blockIdx.x;
  const std::uint32_t row = blockIdx.y;
  const std::uint32_t split = blockIdx.z;
  const std::uint32_t kv_head = head / a.gqa_ratio;

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;

  const float* q_ptr = reinterpret_cast<const float*>(a.q + row * a.q_nb1 + head * a.q_nb2);
  float q_reg[kElemsPerLane];
#pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i) {
    q_reg[i] = q_ptr[lane * kElemsPerLane + i] * a.scale;
  }

  const std::uint32_t cells_per_split = (a.cells + a.splits - 1) / a.splits;
  const std::uint32_t c_begin = split * cells_per_split;
  const std::uint32_t c_end = min(c_begin + cells_per_split, a.cells);

  const char* k_head = a.k + kv_head * a.k_nb2;
  const char* v_head = a.v + kv_head * a.v_nb2;
  const __half* mask_row = a.mask + row * a.mask_row_elems;

  float m_val = -INFINITY;
  float l_val = 0.0F;
  float acc[kElemsPerLane];
#pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i) {
    acc[i] = 0.0F;
  }

  const float inv_softcap = kHasSoftcap ? (1.0F / a.softcap) : 0.0F;

  for (std::uint32_t c = c_begin + warp; c < c_end; c += kAttnWarps) {
    const float m_bias = __half2float(mask_row[c]);
    if (isinf(m_bias) && m_bias < 0.0F) {
      continue;
    }

    const auto* k_row = reinterpret_cast<const std::uint16_t*>(k_head + c * a.k_nb1);
    float dot = 0.0F;
#pragma unroll
    for (int p = 0; p < kPairsPerLane; ++p) {
      const float2 kv = Fp8x2ToFloat2(k_row[lane * kPairsPerLane + p]);
      dot = fmaf(q_reg[2 * p], kv.x, dot);
      dot = fmaf(q_reg[2 * p + 1], kv.y, dot);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset);
    }

    float score = dot;
    if constexpr (kHasSoftcap) {
      score = a.softcap * tanhf(score * inv_softcap);
    }
    score += m_bias;

    const float m_new = fmaxf(m_val, score);
    const float exp_old = isinf(m_val) ? 0.0F : expf(m_val - m_new);
    const float exp_cur = expf(score - m_new);
    l_val = l_val * exp_old + exp_cur;
    m_val = m_new;

    const auto* v_row = reinterpret_cast<const std::uint16_t*>(v_head + c * a.v_nb1);
#pragma unroll
    for (int p = 0; p < kPairsPerLane; ++p) {
      const float2 vv = Fp8x2ToFloat2(v_row[lane * kPairsPerLane + p]);
      acc[2 * p] = fmaf(exp_cur, vv.x, acc[2 * p] * exp_old);
      acc[2 * p + 1] = fmaf(exp_cur, vv.y, acc[2 * p + 1] * exp_old);
    }
  }

  __shared__ float smem_m[kAttnWarps];
  __shared__ float smem_l[kAttnWarps];
  __shared__ float smem_acc[kAttnWarps][D];

  if (lane == 0) {
    smem_m[warp] = m_val;
    smem_l[warp] = l_val;
  }
#pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i) {
    smem_acc[warp][lane * kElemsPerLane + i] = acc[i];
  }
  __syncthreads();

  if (warp == 0) {
    float g_m = (a.splits == 1 && a.sinks != nullptr) ? a.sinks[head] : -INFINITY;
#pragma unroll
    for (int w = 0; w < kAttnWarps; ++w) {
      g_m = fmaxf(g_m, smem_m[w]);
    }
    float g_l = (a.splits == 1 && a.sinks != nullptr && !isinf(g_m))
                    ? expf(a.sinks[head] - g_m)
                    : 0.0F;
    float w_scale[kAttnWarps];
#pragma unroll
    for (int w = 0; w < kAttnWarps; ++w) {
      const float s = (smem_l[w] > 0.0F && !isinf(g_m)) ? expf(smem_m[w] - g_m) : 0.0F;
      w_scale[w] = s;
      g_l += smem_l[w] * s;
    }

    if (a.splits == 1) {
      const float inv_l = g_l > 0.0F ? (1.0F / g_l) : 0.0F;
      float* dst = a.out + (std::uint64_t{row} * a.heads + head) * D;
#pragma unroll
      for (int i = 0; i < kElemsPerLane; ++i) {
        const int d = lane * kElemsPerLane + i;
        float sum = 0.0F;
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) {
          sum = fmaf(smem_acc[w][d], w_scale[w], sum);
        }
        dst[d] = sum * inv_l;
      }
    } else {
      const std::uint64_t slot = ((std::uint64_t{row} * a.heads + head) * a.splits + split);
      float* p_dst = a.partial + slot * (D + 2);
      if (lane == 0) {
        p_dst[0] = g_m;
        p_dst[1] = g_l;
      }
#pragma unroll
      for (int i = 0; i < kElemsPerLane; ++i) {
        const int d = lane * kElemsPerLane + i;
        float sum = 0.0F;
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) {
          sum = fmaf(smem_acc[w][d], w_scale[w], sum);
        }
        p_dst[2 + d] = sum;
      }
    }
  }
  ggml_cuda_pdl_lc();
}

template <int D>
__global__ void FlashAttnVecFp8CombineKernel(const float* partial, const float* sinks, float* out,
                                             std::uint32_t heads, std::uint32_t splits) {
  ggml_cuda_pdl_sync();
  constexpr int kElemsPerLane = D / 32;
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t row = blockIdx.y;
  const int lane = threadIdx.x;

  const std::uint64_t base_slot = (std::uint64_t{row} * heads + head) * splits;
  float g_m = sinks != nullptr ? sinks[head] : -INFINITY;
  for (std::uint32_t s = 0; s < splits; ++s) {
    g_m = fmaxf(g_m, partial[(base_slot + s) * (D + 2)]);
  }
  float g_l = (sinks != nullptr && !isinf(g_m)) ? expf(sinks[head] - g_m) : 0.0F;
  float acc[kElemsPerLane];
#pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i) acc[i] = 0.0F;

  for (std::uint32_t s = 0; s < splits; ++s) {
    const float* slot = partial + (base_slot + s) * (D + 2);
    const float sm = slot[0];
    const float sl = slot[1];
    if (sl <= 0.0F || isinf(g_m)) continue;
    const float sc = expf(sm - g_m);
    g_l += sl * sc;
#pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
      acc[i] = fmaf(slot[2 + lane * kElemsPerLane + i], sc, acc[i]);
    }
  }

  const float inv_l = g_l > 0.0F ? (1.0F / g_l) : 0.0F;
  float* dst = out + (std::uint64_t{row} * heads + head) * D;
#pragma unroll
  for (int i = 0; i < kElemsPerLane; ++i) {
    dst[lane * kElemsPerLane + i] = acc[i] * inv_l;
  }
  ggml_cuda_pdl_lc();
}

// ------------------------------------------------------------------ Dispatch

bool HasF16Mma(int device_cc) {
  return GGML_CUDA_CC_IS_NVIDIA(device_cc) &&
         (execution::FeaturesForArch(static_cast<std::uint32_t>(device_cc / 10)) &
          execution::kF16Mma) != 0U;
}

bool KvAligned4(const ggml_tensor* k, const ggml_tensor* v) {
  return (reinterpret_cast<std::uintptr_t>(k->data) & 3U) == 0U &&
         (reinterpret_cast<std::uintptr_t>(v->data) & 3U) == 0U && (k->nb[1] & 3U) == 0U &&
         (k->nb[2] & 3U) == 0U && (v->nb[1] & 3U) == 0U && (v->nb[2] & 3U) == 0U;
}

bool UseCustomFp8Prefill(const ggml_tensor* node, int device_cc) {
  if (!HasF16Mma(device_cc)) return false;
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const std::int64_t head = q->ne[0];
  const std::int64_t rows = q->ne[1];
  return rows >= 16 && (head == 64 || head == 128) && KvAligned4(k, v);
}

bool UseCustomFp8Decode(const ggml_tensor* node, int device_cc) {
  if (!HasF16Mma(device_cc)) return false;
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const std::int64_t head = q->ne[0];
  const std::int64_t rows = q->ne[1];
  const std::int64_t gqa = q->ne[2] / k->ne[2];
  const std::int64_t cells = k->ne[1];
  return rows >= 1 && rows < 16 && (head == 64 || head == 128) && gqa >= 3 && cells >= 1024 &&
         KvAligned4(k, v);
}

std::uint32_t ChooseMmaDecodeSplits(std::uint32_t kv_heads, std::uint32_t z_tiles,
                                    std::uint32_t cells, int nsm) {
  const std::uint32_t base_blocks = std::max<std::uint32_t>(1, kv_heads * z_tiles);
  const std::uint32_t target_blocks = static_cast<std::uint32_t>(std::max(1, nsm) * 2);
  if (base_blocks >= target_blocks) {
    return 1;
  }
  const std::uint32_t want = std::max<std::uint32_t>(1, target_blocks / base_blocks);
  const std::uint32_t max_by_cells = std::max<std::uint32_t>(1, cells / kMinCellsPerSplit);
  return std::min({want, max_by_cells, kMaxMmaDecodeSplits});
}

template <int D>
void LaunchFp8PrefillMma(const FlashAttnFp8Args& args, bool has_softcap, cudaStream_t stream) {
  const dim3 grid((args.rows + 63U) / 64U, args.heads, 1);
  const ggml_cuda_kernel_launch_params lp(grid, dim3(128), std::size_t{0}, stream);
  if (has_softcap) {
    ggml_cuda_kernel_launch(Fp8PrefillMmaKernel<D, true>, lp, args);
  } else {
    ggml_cuda_kernel_launch(Fp8PrefillMmaKernel<D, false>, lp, args);
  }
}

template <int D>
void LaunchFp8DecodeMma(const FlashAttnFp8Args& args, bool has_softcap, cudaStream_t stream) {
  const std::uint32_t gqa_tiles = (args.gqa_ratio + 15U) / 16U;
  const std::uint32_t z_tiles = args.rows * gqa_tiles;
  const dim3 grid(args.kv_heads, args.splits, z_tiles);
  const ggml_cuda_kernel_launch_params lp(grid, dim3(128), std::size_t{0}, stream);
  if (has_softcap) {
    ggml_cuda_kernel_launch(Fp8DecodeMmaKernel<D, true>, lp, args);
  } else {
    ggml_cuda_kernel_launch(Fp8DecodeMmaKernel<D, false>, lp, args);
  }
  if (args.splits > 1) {
    const ggml_cuda_kernel_launch_params cp(dim3(args.heads, args.rows, 1), dim3(32),
                                            std::size_t{0}, stream);
    ggml_cuda_kernel_launch(FlashAttnVecFp8CombineKernel<D>, cp, args.partial, args.sinks, args.out,
                            args.heads, args.splits);
  }
}

template <int D>
void LaunchAttnDim(const FlashAttnFp8Args& args, bool has_softcap, cudaStream_t stream) {
  const dim3 grid(args.heads, args.rows, args.splits);
  const ggml_cuda_kernel_launch_params lp(grid, dim3(kAttnThreads), std::size_t{0}, stream);
  if (has_softcap) {
    ggml_cuda_kernel_launch(FlashAttnVecFp8Kernel<D, true>, lp, args);
  } else {
    ggml_cuda_kernel_launch(FlashAttnVecFp8Kernel<D, false>, lp, args);
  }
  if (args.splits > 1) {
    const ggml_cuda_kernel_launch_params cp(dim3(args.heads, args.rows, 1), dim3(32),
                                            std::size_t{0}, stream);
    ggml_cuda_kernel_launch(FlashAttnVecFp8CombineKernel<D>, cp, args.partial, args.sinks, args.out,
                            args.heads, args.splits);
  }
}

}  // namespace

std::expected<void, KernelFailure> SetRowsFp8(LaunchContext& launch, ggml_tensor* node) {
  if (auto ok = CheckSetRowsFp8(node); !ok) return std::unexpected(ok.error());
  const ggml_tensor* values = node->src[0];
  const ggml_tensor* ids = node->src[1];
  const std::uint64_t id_elem = ggml_type_size(ids->type);
  const auto rows = static_cast<std::uint32_t>(values->ne[1]);
  const auto planes = static_cast<std::uint32_t>(values->ne[2]);
  const auto batches = static_cast<std::uint32_t>(values->ne[3]);
  const auto ids_planes = static_cast<std::uint32_t>(ids->ne[1]);
  const auto ids_batches = static_cast<std::uint32_t>(ids->ne[2]);
  const SetRowsFp8Params p{
      .values = static_cast<const float*>(values->data),
      .ids = ids->data,
      .dst = static_cast<std::uint8_t*>(node->data),
      .val_nb1 = values->nb[1] / sizeof(float),
      .val_nb2 = values->nb[2] / sizeof(float),
      .val_nb3 = values->nb[3] / sizeof(float),
      .ids_nb0 = ids->nb[0] / id_elem,
      .ids_nb1 = ids->nb[1] / id_elem,
      .ids_nb2 = ids->nb[2] / id_elem,
      .dst_nb1 = node->nb[1],
      .dst_nb2 = node->nb[2],
      .dst_nb3 = node->nb[3],
      .rows_fd = init_fastdiv_values(rows),
      .planes_fd = init_fastdiv_values(planes),
      .ids_planes_fd = init_fastdiv_values(ids_planes),
      .ids_batches_fd = init_fastdiv_values(ids_batches),
      .ne0 = static_cast<std::uint32_t>(values->ne[0]),
      .rows = rows,
      .planes = planes,
      .ids_planes = ids_planes,
      .ids_batches = ids_batches,
      .total = static_cast<std::uint32_t>(ggml_nelements(values)),
      .total_rows = rows * planes * batches,
      .ids64 = ids->type == GGML_TYPE_I64,
  };
  const bool warp_vec4 = (p.ne0 % 4U == 0U) &&
                         (reinterpret_cast<std::uintptr_t>(p.values) % alignof(float4) == 0U) &&
                         (values->nb[1] % sizeof(float4) == 0U) &&
                         (values->nb[2] % sizeof(float4) == 0U) &&
                         (values->nb[3] % sizeof(float4) == 0U) &&
                         (reinterpret_cast<std::uintptr_t>(p.dst) % 4U == 0U) &&
                         (node->nb[1] % 4U == 0U) && (node->nb[2] % 4U == 0U) &&
                         (node->nb[3] % 4U == 0U);
  return launch.Run(base::Bytes(0), [p, warp_vec4](ggml_backend_cuda_context& ctx) {
    if (warp_vec4) {
      constexpr std::uint32_t kWarpsPerCta = kStoreWarpCtaThreads / 32;
      const std::uint32_t blocks = (p.total_rows + kWarpsPerCta - 1U) / kWarpsPerCta;
      const ggml_cuda_kernel_launch_params lp(dim3(blocks), dim3(kStoreWarpCtaThreads), 0,
                                              ctx.stream());
      ggml_cuda_kernel_launch(SetRowsFp8WarpVec4Kernel, lp, p);
    } else {
      const std::uint32_t blocks = (p.total + kStoreThreads - 1U) / kStoreThreads;
      const ggml_cuda_kernel_launch_params lp(dim3(blocks), dim3(kStoreThreads), 0, ctx.stream());
      ggml_cuda_kernel_launch(SetRowsFp8Kernel, lp, p);
    }
  });
}

std::expected<void, KernelFailure> KvDecodeFp8F16(LaunchContext& launch, ggml_tensor* node) {
  if (auto ok = CheckKvDecodeFp8F16(node); !ok) return std::unexpected(ok.error());
  const ggml_tensor* src = node->src[0];
  const void* src_raw = src->data;
  void* dst_raw = node->src[1]->data;
  const bool contiguous = ggml_is_contiguous(src);
  const auto elements = static_cast<std::uint32_t>(ggml_nelements(src));
  const bool src_aligned2 = (reinterpret_cast<std::uintptr_t>(src_raw) & 1U) == 0U;
  const bool vec4 = contiguous && (elements % 4U == 0U) &&
                    (reinterpret_cast<std::uintptr_t>(src_raw) & 3U) == 0U &&
                    (reinterpret_cast<std::uintptr_t>(dst_raw) & 7U) == 0U;
  const std::uint32_t pairs = elements / 2U;
  const std::uint32_t pairs_per_row =
      contiguous ? pairs : static_cast<std::uint32_t>(src->ne[0] / 2);
  const std::uint32_t ne1 = contiguous ? 1U : static_cast<std::uint32_t>(src->ne[1]);
  const std::uint32_t ne2 = contiguous ? 1U : static_cast<std::uint32_t>(src->ne[2]);
  const std::uint64_t nb1 = contiguous ? 0U : src->nb[1];
  const std::uint64_t nb2 = contiguous ? 0U : src->nb[2];
  const std::uint64_t nb3 = contiguous ? 0U : src->nb[3];
  return launch.Run(
      base::Bytes(0), [src_raw, dst_raw, elements, contiguous, src_aligned2, vec4, pairs,
                       pairs_per_row, ne1, ne2, nb1, nb2, nb3](ggml_backend_cuda_context& ctx) {
        if (!contiguous || !src_aligned2) {
          const std::uint32_t blocks = (pairs + kDecodeThreads - 1U) / kDecodeThreads;
          const ggml_cuda_kernel_launch_params lp(dim3(blocks), dim3(kDecodeThreads), 0,
                                                  ctx.stream());
          ggml_cuda_kernel_launch(KvDecodeFp8F16StridedKernel, lp,
                                  static_cast<const std::uint8_t*>(src_raw),
                                  static_cast<__half2*>(dst_raw), pairs_per_row, ne1, ne2, nb1, nb2,
                                  nb3, pairs);
        } else if (vec4) {
          const std::uint32_t quads = elements / 4U;
          const std::uint32_t blocks = (quads + kDecodeThreads - 1U) / kDecodeThreads;
          const ggml_cuda_kernel_launch_params lp(dim3(blocks), dim3(kDecodeThreads), 0,
                                                  ctx.stream());
          ggml_cuda_kernel_launch(KvDecodeFp8F16Vec4Kernel, lp,
                                  static_cast<const std::uint32_t*>(src_raw),
                                  static_cast<uint2*>(dst_raw), quads);
        } else {
          const std::uint32_t blocks = (pairs + kDecodeThreads - 1U) / kDecodeThreads;
          const ggml_cuda_kernel_launch_params lp(dim3(blocks), dim3(kDecodeThreads), 0,
                                                  ctx.stream());
          ggml_cuda_kernel_launch(KvDecodeFp8F16Kernel, lp,
                                  static_cast<const std::uint16_t*>(src_raw),
                                  static_cast<__half2*>(dst_raw), pairs);
        }
      });
}

std::expected<FlashAttnFp8Plan, KernelFailure> DescribeFlashAttnVecFp8(const LaunchContext& launch,
                                                                       const ggml_tensor* node) {
  if (auto ok = CheckFlashAttnVecFp8(node); !ok) return std::unexpected(ok.error());
  const auto& device = ggml_cuda_info().devices[launch.device()];
  if (UseCustomFp8Prefill(node, device.cc)) {
    return FlashAttnFp8Plan{.splits = 1, .pool_bytes = 0};
  }
  const std::uint64_t heads = static_cast<std::uint64_t>(node->src[0]->ne[2]);
  const std::uint64_t kv_heads = static_cast<std::uint64_t>(node->src[1]->ne[2]);
  const std::uint64_t rows = static_cast<std::uint64_t>(node->src[0]->ne[1]);
  const std::uint64_t cells = static_cast<std::uint64_t>(node->src[1]->ne[1]);
  const std::uint64_t head = static_cast<std::uint64_t>(node->src[0]->ne[0]);
  const std::uint64_t base_blocks = heads * rows;
  std::uint32_t splits = 1;
  if (UseCustomFp8Decode(node, device.cc)) {
    const std::uint32_t gqa = static_cast<std::uint32_t>(heads / kv_heads);
    const std::uint32_t gqa_tiles = (gqa + 15U) / 16U;
    const std::uint32_t z_tiles = static_cast<std::uint32_t>(rows) * gqa_tiles;
    splits = ChooseMmaDecodeSplits(static_cast<std::uint32_t>(kv_heads), z_tiles,
                                   static_cast<std::uint32_t>(cells), device.nsm);
  } else {
    const std::uint32_t sms = std::max<std::uint32_t>(static_cast<std::uint32_t>(device.nsm), 1U);
    const std::uint64_t target_blocks = std::uint64_t{sms} * 2U;
    if (cells >= 2U * kMinCellsPerSplit && base_blocks < target_blocks) {
      const std::uint64_t by_sm = (target_blocks + base_blocks - 1) / base_blocks;
      const std::uint64_t by_cells = cells / kMinCellsPerSplit;
      splits = static_cast<std::uint32_t>(
          std::min<std::uint64_t>({by_sm, by_cells, std::uint64_t{kMaxFp8Splits}}));
      if (splits < 1) splits = 1;
    }
  }
  std::uint64_t pool_bytes = 0;
  if (splits > 1) {
    const std::uint64_t per_split_floats = head + 2U;
    const std::uint64_t total_bytes = base_blocks * splits * per_split_floats * sizeof(float);
    pool_bytes = ((total_bytes + 255U) / 256U) * 256U;
  }
  return FlashAttnFp8Plan{.splits = splits, .pool_bytes = pool_bytes};
}

std::expected<FlashAttnPlan, KernelFailure> PlanFlashAttnVecFp8(const LaunchContext& launch,
                                                                const ggml_tensor* node) {
  auto described = DescribeFlashAttnVecFp8(launch, node);
  if (!described) return std::unexpected(described.error());
  return FlashAttnPlan{.scratch = described->pool_bytes};
}

std::expected<void, KernelFailure> FlashAttnVecFp8(LaunchContext& launch, ggml_tensor* node) {
  auto plan = DescribeFlashAttnVecFp8(launch, node);
  if (!plan) return std::unexpected(plan.error());
  const auto& device = ggml_cuda_info().devices[launch.device()];
  const bool use_mma_prefill = UseCustomFp8Prefill(node, device.cc);
  const bool use_mma_decode = !use_mma_prefill && UseCustomFp8Decode(node, device.cc);
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  const ggml_tensor* v = node->src[2];
  const ggml_tensor* mask = node->src[3];
  const ggml_tensor* sinks = node->src[4];
  float scale = 0.0F;
  float softcap = 0.0F;
  std::memcpy(&scale, &node->op_params[0], sizeof(float));
  std::memcpy(&softcap, &node->op_params[2], sizeof(float));
  const std::int64_t head = q->ne[0];
  FlashAttnFp8Args args{
      .q = static_cast<const char*>(q->data),
      .k = static_cast<const char*>(k->data),
      .v = static_cast<const char*>(v->data),
      .mask = static_cast<const __half*>(mask->data),
      .sinks = sinks != nullptr ? static_cast<const float*>(sinks->data) : nullptr,
      .out = static_cast<float*>(node->data),
      .partial = nullptr,
      .q_nb1 = q->nb[1],
      .q_nb2 = q->nb[2],
      .k_nb1 = k->nb[1],
      .k_nb2 = k->nb[2],
      .v_nb1 = v->nb[1],
      .v_nb2 = v->nb[2],
      .mask_row_elems = mask->nb[1] / sizeof(__half),
      .rows = static_cast<std::uint32_t>(q->ne[1]),
      .heads = static_cast<std::uint32_t>(q->ne[2]),
      .kv_heads = static_cast<std::uint32_t>(k->ne[2]),
      .gqa_ratio = static_cast<std::uint32_t>(q->ne[2] / k->ne[2]),
      .cells = static_cast<std::uint32_t>(k->ne[1]),
      .splits = plan->splits,
      .scale = scale,
      .softcap = softcap,
  };
  const bool has_softcap = softcap > 0.0F;
  return launch.Run(
      base::Bytes(plan->pool_bytes),
      [args, head, has_softcap, use_mma_prefill, use_mma_decode,
       pool_bytes = plan->pool_bytes](ggml_backend_cuda_context& ctx) {
        FlashAttnFp8Args run_args = args;
        ggml_cuda_pool_alloc<float> scratch_alloc(ctx.pool(), pool_bytes / sizeof(float));
        if (pool_bytes > 0) {
          run_args.partial = scratch_alloc.get();
        }
        if (use_mma_prefill) {
          if (head == 64) {
            LaunchFp8PrefillMma<64>(run_args, has_softcap, ctx.stream());
          } else {
            LaunchFp8PrefillMma<128>(run_args, has_softcap, ctx.stream());
          }
          return;
        }
        if (use_mma_decode) {
          if (head == 64) {
            LaunchFp8DecodeMma<64>(run_args, has_softcap, ctx.stream());
          } else {
            LaunchFp8DecodeMma<128>(run_args, has_softcap, ctx.stream());
          }
          return;
        }
        switch (head) {
          case 64:
            LaunchAttnDim<64>(run_args, has_softcap, ctx.stream());
            break;
          case 128:
            LaunchAttnDim<128>(run_args, has_softcap, ctx.stream());
            break;
          case 256:
            LaunchAttnDim<256>(run_args, has_softcap, ctx.stream());
            break;
          case 512:
            LaunchAttnDim<512>(run_args, has_softcap, ctx.stream());
            break;
          default:
            break;
        }
      });
}

}  // namespace llmp::kernels::ggml
