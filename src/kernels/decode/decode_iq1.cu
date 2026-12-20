// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// Packed Q1_0 and IQ1_M under the shared product templates. IQ1_M's
// extraction ports ggml-quants.c:2676-2723 and the nibble table ordering
// from ggml-cuda/dequantize.cuh:385-407 at llama.cpp
// d81235049384534c167caea52b85a694f6103d14 (MIT). The table is included from
// that locked source, never generated or copied into llmpalooza.
// No GGML runtime dispatch or device-memory weight expansion.

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include <array>
#include <atomic>

#include "ggml-common.h"
#include "kernels/decode/decoders.cuh"
#include "kernels/decode/launch.h"
#include "kernels/decode/templates.cuh"

namespace llmp::kernels::decode {
namespace {

static_assert(QK1_0 == kQ1_0Block && sizeof(block_q1_0) == kQ1_0BlockBytes);
static_assert(QK_K == kIq1MBlock && sizeof(block_iq1_m) == kIq1MBlockBytes);
static_assert(QK_K == kTq1_0Block && sizeof(block_tq1_0) == kTq1_0BlockBytes);
static_assert(QK_K == kTq2_0Block && sizeof(block_tq2_0) == kTq2_0BlockBytes);

struct Q1_0Blocks {
  using Mma = __half;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const auto* b =
        p.data + row * p.row_bytes + static_cast<std::uint64_t>(seg / 8U) * kQ1_0BlockBytes;
    const float d =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
    const std::uint32_t bits =
        __ldg(reinterpret_cast<const unsigned short*>(b + 2 + (seg % 8U) * 2U));
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = (bits & (1U << i)) != 0 ? d : -d;
  }
};

struct Iq1MBlocks {
  static constexpr DecoderId kId = DecoderId::kIq1MBlocks;
  // Finite decoded values can exceed F16 (d * 15 * 1.125). A float
  // arithmetic trait omits MMA and makes grouped tiles use F32 FMA too.
  using Mma = float;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const auto* b =
        p.data + row * p.row_bytes + static_cast<std::uint64_t>(seg / 16U) * kIq1MBlockBytes;
    const auto* sc = reinterpret_cast<const unsigned short*>(b + 48);
    const std::uint32_t scale_bits = (__ldg(sc) >> 12U) | ((__ldg(sc + 1) >> 8U) & 0x00f0U) |
                                     ((__ldg(sc + 2) >> 4U) & 0x0f00U) | (__ldg(sc + 3) & 0xf000U);
    const std::uint32_t sub = seg % 16U;
    const float d =
        __half2float(__ushort_as_half(static_cast<unsigned short>(scale_bits))) *
        static_cast<float>(2U * ((__ldg(sc + sub / 4U) >> (3U * (sub % 4U))) & 7U) + 1U);
    const std::uint32_t high = Byte(b + 32 + sub);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const std::uint32_t h = high >> (4 * g);
      const std::uint32_t index = Byte(b + 2 * sub + g) | ((h & 7U) << 8U);
      const std::uint32_t grid = __ldg(iq1s_grid_gpu + index);
      const float delta = (h & 8U) != 0 ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const std::uint32_t code = (grid >> (8 * (j % 4) + 4 * (j / 4))) & 15U;
        v[8 * g + j] = d * (static_cast<float>(code) + delta);
      }
    }
  }
};

struct Tq1_0Blocks {
  using Mma = __half;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const auto* b =
        p.data + row * p.row_bytes + static_cast<std::uint64_t>(seg / 16U) * kTq1_0BlockBytes;
    const float d =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b + 52))));
    const std::uint32_t s = seg % 16U;
    const std::uint8_t pow3[5] = {1, 3, 9, 27, 27 * 3};
    if (s < 10U) {
      const std::uint32_t n = s / 2U;
      const auto* qs_seg = b + (s % 2U) * 16U;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const std::uint8_t q = static_cast<std::uint8_t>(Byte(qs_seg + i) * pow3[n]);
        const std::int32_t xi =
            static_cast<std::int32_t>((static_cast<std::uint16_t>(q) * 3U) >> 8U) - 1;
        v[i] = static_cast<float>(xi) * d;
      }
    } else if (s < 15U) {
      const std::uint32_t n = s - 10U;
      const auto* qs_seg = b + 32U;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const std::uint8_t q = static_cast<std::uint8_t>(Byte(qs_seg + i) * pow3[n]);
        const std::int32_t xi =
            static_cast<std::int32_t>((static_cast<std::uint16_t>(q) * 3U) >> 8U) - 1;
        v[i] = static_cast<float>(xi) * d;
      }
    } else {
      const auto* qh = b + 48U;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const std::uint32_t n = static_cast<std::uint32_t>(i / 4);
        const std::uint32_t j = static_cast<std::uint32_t>(i % 4);
        const std::uint8_t q = static_cast<std::uint8_t>(Byte(qh + j) * pow3[n]);
        const std::int32_t xi =
            static_cast<std::int32_t>((static_cast<std::uint16_t>(q) * 3U) >> 8U) - 1;
        v[i] = static_cast<float>(xi) * d;
      }
    }
  }
};

struct Tq2_0Blocks {
  using Mma = __half;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const auto* b =
        p.data + row * p.row_bytes + static_cast<std::uint64_t>(seg / 16U) * kTq2_0BlockBytes;
    const float d =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b + 64))));
    const std::uint32_t s = seg % 16U;
    const std::uint32_t j = (s / 8U) * 32U;
    const std::uint32_t shift = ((s / 2U) % 4U) * 2U;
    const std::uint32_t m_base = (s % 2U) * 16U;
    const auto* qs_seg = b + j + m_base;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const std::uint32_t q = (Byte(qs_seg + i) >> shift) & 3U;
      v[i] = static_cast<float>(static_cast<std::int32_t>(q) - 1) * d;
    }
  }
};

struct Pq2_0Blocks {
  using Mma = __half;
  __device__ static void Load(const Operand& p, std::uint32_t row, std::uint32_t seg, Values& v) {
    const auto* b =
        p.data + row * p.row_bytes + static_cast<std::uint64_t>(seg / 8U) * kPq2_0BlockBytes;
    const float d =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
    const auto* qs16 = reinterpret_cast<const unsigned short*>(b + 2U + (seg & 7U) * 4U);
    const std::uint32_t packed = static_cast<std::uint32_t>(__ldg(qs16)) |
                                 (static_cast<std::uint32_t>(__ldg(qs16 + 1)) << 16U);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const std::uint32_t q = (packed >> (2 * i)) & 3U;
      v[i] = static_cast<float>(static_cast<std::int32_t>(q) - 1) * d;
    }
  }
};

// Signed pair sum for Q1_0: bits (b0, b1) select (+-x0) + (+-x1) from precomputed
// p = x0 + x1 and m = x0 - x1 with one select and one sign-bit XOR.
__device__ __forceinline__ float Q1Pair(std::uint32_t pair_bits, float p, float m) {
  const float mag = (((pair_bits ^ (pair_bits >> 1U)) & 1U) != 0U) ? m : p;
  return (pair_bits & 1U) != 0U ? mag : -mag;
}

// Low-register multi-output Q1_0 vector product: keeps 16-bit sign masks and F16
// scales packed across `Outs` output rows per warp, sharing each input float4 load
// and pair sums (p01, m01, p23, m23) across all `Outs` rows. Identical per-row
// arithmetic across all Cols and Outs (row-invariant).
template <int Cols, int Outs>
__global__ void __launch_bounds__(kVectorWarps * 32) Q1_0VectorKernel(const Args a) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warps = blockDim.x >> 5U;
  const std::uint32_t n0 = ((blockIdx.x * warps) + (threadIdx.x >> 5U)) * Outs;
  if (n0 >= a.outputs) return;
  const std::uint32_t segs = a.w.k / kSegment;
  std::uint32_t row[Outs];
  const std::uint8_t* row_ptr[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    row[o] = a.first + min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    row_ptr[o] = a.w.data + static_cast<std::uint64_t>(row[o]) * a.w.row_bytes;
  }
  float acc[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) acc[o][t] = 0.0f;
  }
  for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(seg >> 3U) * kQ1_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((seg & 7U) * 2U);
    float d[Outs];
    std::uint32_t bits[Outs];
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint8_t* b = row_ptr[o] + blk_off;
      d[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
      bits[o] = __ldg(reinterpret_cast<const unsigned short*>(b + sub_off));
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const auto* xp = reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (seg * kSegment));
          const float4 xv = __ldg(xp + q);
          const float p01 = xv.x + xv.y;
          const float m01 = xv.x - xv.y;
          const float p23 = xv.z + xv.w;
          const float m23 = xv.z - xv.w;
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const std::uint32_t nib = (bits[o] >> (4 * q)) & 0xFU;
            const float s = Q1Pair(nib, p01, m01) + Q1Pair(nib >> 2U, p23, m23);
            acc[o][t] = fmaf(d[o], s, acc[o][t]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const float scale = RowScale(a.w, row[o]);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float s = WarpSum(acc[o][t]);
        if (lane == 0 && n < a.outputs) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = s * scale;
        }
      }
    }
  }
}

// Low-register multi-output Q1_0 fused GLU (gate + up sharing input a.x).
template <int Cols, int Outs>
__global__ void __launch_bounds__(kVectorWarps * 32) Q1_0VectorGluKernel(const Args a) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warps = blockDim.x >> 5U;
  const std::uint32_t n0 = ((blockIdx.x * warps) + (threadIdx.x >> 5U)) * Outs;
  if (n0 >= a.outputs) return;
  const std::uint32_t segs = a.w.k / kSegment;
  std::uint32_t grow[Outs];
  std::uint32_t urow[Outs];
  const std::uint8_t* gptr[Outs];
  const std::uint8_t* uptr[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t idx = min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    grow[o] = a.first + idx;
    urow[o] = a.first2 + idx;
    gptr[o] = a.w.data + static_cast<std::uint64_t>(grow[o]) * a.w.row_bytes;
    uptr[o] = a.w2.data + static_cast<std::uint64_t>(urow[o]) * a.w2.row_bytes;
  }
  float g[Outs][Cols];
  float u[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      g[o][t] = 0.0f;
      u[o][t] = 0.0f;
    }
  }
  for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(seg >> 3U) * kQ1_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((seg & 7U) * 2U);
    float dg[Outs];
    float du[Outs];
    std::uint32_t gbits[Outs];
    std::uint32_t ubits[Outs];
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint8_t* gb = gptr[o] + blk_off;
      const std::uint8_t* ub = uptr[o] + blk_off;
      dg[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb))));
      gbits[o] = __ldg(reinterpret_cast<const unsigned short*>(gb + sub_off));
      du[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub))));
      ubits[o] = __ldg(reinterpret_cast<const unsigned short*>(ub + sub_off));
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const auto* xp = reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (seg * kSegment));
          const float4 xv = __ldg(xp + q);
          const float p01 = xv.x + xv.y;
          const float m01 = xv.x - xv.y;
          const float p23 = xv.z + xv.w;
          const float m23 = xv.z - xv.w;
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const std::uint32_t gnib = (gbits[o] >> (4 * q)) & 0xFU;
            const std::uint32_t unib = (ubits[o] >> (4 * q)) & 0xFU;
            const float gs = Q1Pair(gnib, p01, m01) + Q1Pair(gnib >> 2U, p23, m23);
            const float us = Q1Pair(unib, p01, m01) + Q1Pair(unib >> 2U, p23, m23);
            g[o][t] = fmaf(dg[o], gs, g[o][t]);
            u[o][t] = fmaf(du[o], us, u[o][t]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const float gscale = RowScale(a.w, grow[o]);
    const float uscale = RowScale(a.w2, urow[o]);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float gs = WarpSum(g[o][t]);
        const float us = WarpSum(u[o][t]);
        if (lane == 0 && n < a.outputs) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] =
              Glu(a.glu, gs * gscale, us * uscale, a.limit);
        }
      }
    }
  }
}

__device__ __forceinline__ void UnpackPq2x4(std::uint32_t byte, float d, float (&w)[4]) {
  w[0] = static_cast<float>(static_cast<std::int32_t>(byte & 3U) - 1) * d;
  w[1] = static_cast<float>(static_cast<std::int32_t>((byte >> 2U) & 3U) - 1) * d;
  w[2] = static_cast<float>(static_cast<std::int32_t>((byte >> 4U) & 3U) - 1) * d;
  w[3] = static_cast<float>(static_cast<std::int32_t>((byte >> 6U) & 3U) - 1) * d;
}

// Low-register multi-output PQ2_0 vector product: loads 32-bit packed 2-bit codes
// via two aligned uint16_t loads, unpacks 4 weights per float4 chunk and reuses both
// unpacked weights across Cols and input float4s across Outs. Bit-identical to
// VectorKernel<Pq2_0Blocks> and row-invariant across all Cols and Outs.
template <int Cols, int Outs>
__global__ void __launch_bounds__(kVectorWarps * 32) Pq2_0VectorKernel(const Args a) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warps = blockDim.x >> 5U;
  const std::uint32_t n0 = ((blockIdx.x * warps) + (threadIdx.x >> 5U)) * Outs;
  if (n0 >= a.outputs) return;
  const std::uint32_t segs = a.w.k / kSegment;
  std::uint32_t row[Outs];
  const std::uint8_t* row_ptr[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    row[o] = a.first + min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    row_ptr[o] = a.w.data + static_cast<std::uint64_t>(row[o]) * a.w.row_bytes;
  }
  float acc[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) acc[o][t] = 0.0f;
  }
  for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(seg >> 3U) * kPq2_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((seg & 7U) * 4U);
    float d[Outs];
    std::uint32_t packed[Outs];
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint8_t* b = row_ptr[o] + blk_off;
      d[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
      const auto* qs16 = reinterpret_cast<const unsigned short*>(b + sub_off);
      packed[o] = static_cast<std::uint32_t>(__ldg(qs16)) |
                  (static_cast<std::uint32_t>(__ldg(qs16 + 1)) << 16U);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if constexpr (Cols <= 4) {
        float4 xv[Cols];
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const auto* xp = reinterpret_cast<const float4*>(
                a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (seg * kSegment));
            xv[t] = __ldg(xp + q);
          }
        }
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          float w4[4];
          UnpackPq2x4((packed[o] >> (8 * q)) & 0xFFU, d[o], w4);
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              float s = acc[o][t];
              s = fmaf(w4[0], xv[t].x, s);
              s = fmaf(w4[1], xv[t].y, s);
              s = fmaf(w4[2], xv[t].z, s);
              s = fmaf(w4[3], xv[t].w, s);
              acc[o][t] = s;
            }
          }
        }
      } else {
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const auto* xp = reinterpret_cast<const float4*>(
                a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (seg * kSegment));
            const float4 xv = __ldg(xp + q);
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              float w4[4];
              UnpackPq2x4((packed[o] >> (8 * q)) & 0xFFU, d[o], w4);
              float s = acc[o][t];
              s = fmaf(w4[0], xv.x, s);
              s = fmaf(w4[1], xv.y, s);
              s = fmaf(w4[2], xv.z, s);
              s = fmaf(w4[3], xv.w, s);
              acc[o][t] = s;
            }
          }
        }
      }
    }
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const float scale = RowScale(a.w, row[o]);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float s = WarpSum(acc[o][t]);
        if (lane == 0 && n < a.outputs) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = s * scale;
        }
      }
    }
  }
}

// Low-register multi-output PQ2_0 fused GLU (gate + up sharing input a.x).
template <int Cols, int Outs>
__global__ void __launch_bounds__(kVectorWarps * 32) Pq2_0VectorGluKernel(const Args a) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warps = blockDim.x >> 5U;
  const std::uint32_t n0 = ((blockIdx.x * warps) + (threadIdx.x >> 5U)) * Outs;
  if (n0 >= a.outputs) return;
  const std::uint32_t segs = a.w.k / kSegment;
  std::uint32_t grow[Outs];
  std::uint32_t urow[Outs];
  const std::uint8_t* gptr[Outs];
  const std::uint8_t* uptr[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t idx = min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    grow[o] = a.first + idx;
    urow[o] = a.first2 + idx;
    gptr[o] = a.w.data + static_cast<std::uint64_t>(grow[o]) * a.w.row_bytes;
    uptr[o] = a.w2.data + static_cast<std::uint64_t>(urow[o]) * a.w2.row_bytes;
  }
  float g[Outs][Cols];
  float u[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      g[o][t] = 0.0f;
      u[o][t] = 0.0f;
    }
  }
  for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(seg >> 3U) * kPq2_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((seg & 7U) * 4U);
    float dg[Outs];
    float du[Outs];
    std::uint32_t gpk[Outs];
    std::uint32_t upk[Outs];
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint8_t* gb = gptr[o] + blk_off;
      const std::uint8_t* ub = uptr[o] + blk_off;
      dg[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb))));
      const auto* gqs = reinterpret_cast<const unsigned short*>(gb + sub_off);
      gpk[o] = static_cast<std::uint32_t>(__ldg(gqs)) |
               (static_cast<std::uint32_t>(__ldg(gqs + 1)) << 16U);
      du[o] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub))));
      const auto* uqs = reinterpret_cast<const unsigned short*>(ub + sub_off);
      upk[o] = static_cast<std::uint32_t>(__ldg(uqs)) |
               (static_cast<std::uint32_t>(__ldg(uqs + 1)) << 16U);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if constexpr (Cols <= 4) {
        float4 xv[Cols];
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const auto* xp = reinterpret_cast<const float4*>(
                a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (seg * kSegment));
            xv[t] = __ldg(xp + q);
          }
        }
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          float wg[4];
          float wu[4];
          UnpackPq2x4((gpk[o] >> (8 * q)) & 0xFFU, dg[o], wg);
          UnpackPq2x4((upk[o] >> (8 * q)) & 0xFFU, du[o], wu);
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              float sg = g[o][t];
              sg = fmaf(wg[0], xv[t].x, sg);
              sg = fmaf(wg[1], xv[t].y, sg);
              sg = fmaf(wg[2], xv[t].z, sg);
              sg = fmaf(wg[3], xv[t].w, sg);
              g[o][t] = sg;
              float su = u[o][t];
              su = fmaf(wu[0], xv[t].x, su);
              su = fmaf(wu[1], xv[t].y, su);
              su = fmaf(wu[2], xv[t].z, su);
              su = fmaf(wu[3], xv[t].w, su);
              u[o][t] = su;
            }
          }
        }
      } else {
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const auto* xp = reinterpret_cast<const float4*>(
                a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (seg * kSegment));
            const float4 xv = __ldg(xp + q);
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              float wg[4];
              float wu[4];
              UnpackPq2x4((gpk[o] >> (8 * q)) & 0xFFU, dg[o], wg);
              UnpackPq2x4((upk[o] >> (8 * q)) & 0xFFU, du[o], wu);
              float sg = g[o][t];
              sg = fmaf(wg[0], xv.x, sg);
              sg = fmaf(wg[1], xv.y, sg);
              sg = fmaf(wg[2], xv.z, sg);
              sg = fmaf(wg[3], xv.w, sg);
              g[o][t] = sg;
              float su = u[o][t];
              su = fmaf(wu[0], xv.x, su);
              su = fmaf(wu[1], xv.y, su);
              su = fmaf(wu[2], xv.z, su);
              su = fmaf(wu[3], xv.w, su);
              u[o][t] = su;
            }
          }
        }
      }
    }
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const float gscale = RowScale(a.w, grow[o]);
    const float uscale = RowScale(a.w2, urow[o]);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float gs = WarpSum(g[o][t]);
        const float us = WarpSum(u[o][t]);
        if (lane == 0 && n < a.outputs) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] =
              Glu(a.glu, gs * gscale, us * uscale, a.limit);
        }
      }
    }
  }
}

template <int Cols, int Outs>
Status LaunchQ1_0VectorForm(const Args& a, Stream stream) {
  const std::uint32_t warps = (Outs >= 8 && a.outputs <= 2048U)   ? 2U
                              : (Outs >= 4 && a.outputs <= 1024U) ? 2U
                                                                  : 4U;
  Q1_0VectorKernel<Cols, Outs>
      <<<Blocks(a.outputs, warps * Outs), warps * 32U, 0, static_cast<cudaStream_t>(stream)>>>(a);
  return Launched("llmp.decode.vector");
}

Status LaunchQ1_0Vector(const Args& a, Stream stream) {
  if (a.rows <= 1) return LaunchQ1_0VectorForm<1, 8>(a, stream);
  if (a.rows <= 2) return LaunchQ1_0VectorForm<2, 8>(a, stream);
  if (a.rows <= 4) return LaunchQ1_0VectorForm<4, 8>(a, stream);
  if (a.rows <= 8) return LaunchQ1_0VectorForm<8, 2>(a, stream);
  return LaunchQ1_0VectorForm<16, 2>(a, stream);
}

template <int Cols, int Outs>
Status LaunchQ1_0VectorGluForm(const Args& a, Stream stream) {
  const std::uint32_t warps = (Outs >= 4 && a.outputs <= 1024U) ? 2U : 4U;
  Q1_0VectorGluKernel<Cols, Outs>
      <<<Blocks(a.outputs, warps * Outs), warps * 32U, 0, static_cast<cudaStream_t>(stream)>>>(a);
  return Launched("llmp.decode.vector_glu");
}

Status LaunchQ1_0VectorGlu(const Args& a, Stream stream) {
  if (a.x2 != nullptr && a.x2 != a.x) return LaunchVectorGlu<Q1_0Blocks, Q1_0Blocks>(a, stream);
  if (a.rows <= 1) return LaunchQ1_0VectorGluForm<1, 4>(a, stream);
  if (a.rows <= 2) return LaunchQ1_0VectorGluForm<2, 4>(a, stream);
  if (a.rows <= 4) return LaunchQ1_0VectorGluForm<4, 4>(a, stream);
  if (a.rows <= 8) return LaunchQ1_0VectorGluForm<8, 2>(a, stream);
  return LaunchQ1_0VectorGluForm<16, 1>(a, stream);
}

template <int Cols, int Outs>
Status LaunchPq2_0VectorForm(const Args& a, Stream stream) {
  const std::uint32_t warps = (Outs >= 8 && a.outputs <= 2048U)   ? 2U
                              : (Outs >= 4 && a.outputs <= 1024U) ? 2U
                                                                  : 4U;
  Pq2_0VectorKernel<Cols, Outs>
      <<<Blocks(a.outputs, warps * Outs), warps * 32U, 0, static_cast<cudaStream_t>(stream)>>>(a);
  return Launched("llmp.decode.vector");
}

Status LaunchPq2_0Vector(const Args& a, Stream stream) {
  if (a.rows <= 1) return LaunchPq2_0VectorForm<1, 8>(a, stream);
  if (a.rows <= 2) return LaunchPq2_0VectorForm<2, 4>(a, stream);
  if (a.rows <= 4) return LaunchPq2_0VectorForm<4, 4>(a, stream);
  if (a.rows <= 8) return LaunchPq2_0VectorForm<8, 2>(a, stream);
  return LaunchPq2_0VectorForm<16, 2>(a, stream);
}

template <int Cols, int Outs>
Status LaunchPq2_0VectorGluForm(const Args& a, Stream stream) {
  const std::uint32_t warps = (Outs >= 4 && a.outputs <= 1024U) ? 2U : 4U;
  Pq2_0VectorGluKernel<Cols, Outs>
      <<<Blocks(a.outputs, warps * Outs), warps * 32U, 0, static_cast<cudaStream_t>(stream)>>>(a);
  return Launched("llmp.decode.vector_glu");
}

Status LaunchPq2_0VectorGlu(const Args& a, Stream stream) {
  if (a.x2 != nullptr && a.x2 != a.x) return LaunchVectorGlu<Pq2_0Blocks, Pq2_0Blocks>(a, stream);
  if (a.rows <= 1) return LaunchPq2_0VectorGluForm<1, 4>(a, stream);
  if (a.rows <= 2) return LaunchPq2_0VectorGluForm<2, 4>(a, stream);
  if (a.rows <= 4) return LaunchPq2_0VectorGluForm<4, 4>(a, stream);
  if (a.rows <= 8) return LaunchPq2_0VectorGluForm<8, 2>(a, stream);
  return LaunchPq2_0VectorGluForm<16, 1>(a, stream);
}

// Two-launch block-32 INT8 activation quantization + dp4a for Q1_0 and PQ2_0 (F9b-SPEED):
// Launch 1 (QuantizeQ8_1Kernel) quantizes all input rows once into caller scratch (`a.prepared`)
// with 100% coalesced loads (1 warp per 32-element chunk). Launch 2 reads the L1/L2-resident
// quantized activations with zero shared memory and zero __syncthreads() barriers, streaming
// weights at full DRAM bandwidth across `Outs` output rows per warp (PDL-overlapped on sm_90+).
inline constexpr std::uint32_t kByteOnes = (1U << 24U) | (1U << 16U) | (1U << 8U) | 1U;
inline constexpr std::uint32_t kPq2Mask = (3U << 24U) | (3U << 16U) | (3U << 8U) | 3U;

constexpr std::uint64_t Align256U64(std::uint64_t b) { return ((b + 255U) / 256U) * 256U; }

__device__ __forceinline__ void Q8PdlSignal() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ void Q8PdlWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  asm volatile("" : : : "memory");
}

template <auto Kernel, class... LaunchArgs>
Status LaunchQ8Pdl(dim3 grid, dim3 block, cudaStream_t stream, const char* label,
                   LaunchArgs... args) {
  static std::array<std::atomic<int>, 16> pdl_by_device{};
  int dev = 0;
  bool use_pdl = false;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 &&
      static_cast<std::size_t>(dev) < pdl_by_device.size()) {
    int state = pdl_by_device[static_cast<std::size_t>(dev)].load(std::memory_order_relaxed);
    if (state == 0) {
      cudaFuncAttributes attrs{};
      const cudaError_t err = cudaFuncGetAttributes(&attrs, Kernel);
      if (err != cudaSuccess) {
        return std::unexpected(std::string(label) + ": " + cudaGetErrorString(err));
      }
      state = (attrs.binaryVersion >= 90 && attrs.ptxVersion >= 90) ? 2 : 1;
      pdl_by_device[static_cast<std::size_t>(dev)].store(state, std::memory_order_relaxed);
    }
    use_pdl = state == 2;
  } else {
    cudaFuncAttributes attrs{};
    const cudaError_t err = cudaFuncGetAttributes(&attrs, Kernel);
    if (err != cudaSuccess) {
      return std::unexpected(std::string(label) + ": " + cudaGetErrorString(err));
    }
    use_pdl = attrs.binaryVersion >= 90 && attrs.ptxVersion >= 90;
  }
  cudaError_t err = cudaSuccess;
  if (use_pdl) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.stream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;
    err = cudaLaunchKernelEx(&config, Kernel, args...);
  } else {
    void* params[] = {static_cast<void*>(&args)...};
    err = cudaLaunchKernel(reinterpret_cast<const void*>(Kernel), grid, block, params, 0, stream);
  }
  if (err != cudaSuccess)
    return std::unexpected(std::string(label) + ": " + cudaGetErrorString(err));
  return {};
}

template <bool kQ1BitTransposed>
__global__ void __launch_bounds__(128)
    QuantizeQ8_1Kernel(const float* x, std::uint32_t rows, std::uint64_t x_stride, std::uint32_t k,
                       int* __restrict__ qs_out, void* __restrict__ meta_out) {
  Q8PdlWait();
  Q8PdlSignal();
  constexpr std::uint32_t kFullMask = ~std::uint32_t{0};
  const std::uint32_t chunks = k >> 5U;
  const std::uint32_t warp_id = (blockIdx.x * (blockDim.x >> 5U)) + (threadIdx.x >> 5U);
  const std::uint32_t total = rows * chunks;
  if (warp_id >= total) return;
  const std::uint32_t t = warp_id / chunks;
  const std::uint32_t c = warp_id % chunks;
  const std::uint32_t lane = threadIdx.x & 31U;
  const float val = x[(static_cast<std::uint64_t>(t) * x_stride) + (c * 32U) + lane];
  float amax = fabsf(val);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(kFullMask, amax, off));
  }
  const float d8 = amax * (1.0f / 127.0f);
  const float inv_d8 = amax > 0.0f ? (127.0f / amax) : 0.0f;
  const int qi = __float2int_rn(val * inv_d8);
  const std::uint32_t b0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(qi));
  int* row_qs = qs_out + (static_cast<std::uint64_t>(t) * chunks * 8U) + (c * 8U);
  if constexpr (kQ1BitTransposed) {
    const std::uint32_t b1 = __shfl_down_sync(kFullMask, b0, 8);
    const std::uint32_t b2 = __shfl_down_sync(kFullMask, b0, 16);
    const std::uint32_t b3 = __shfl_down_sync(kFullMask, b0, 24);
    int sum_q = qi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sum_q += __shfl_xor_sync(kFullMask, sum_q, off);
    }
    if (lane < 8U) {
      row_qs[lane] = static_cast<int>(b0 | (b1 << 8U) | (b2 << 16U) | (b3 << 24U));
    }
    if (lane == 0U) {
      auto* d8_sum = static_cast<uint2*>(meta_out);
      d8_sum[(static_cast<std::uint64_t>(t) * chunks) + c] =
          make_uint2(__float_as_uint(d8), static_cast<std::uint32_t>(sum_q));
    }
  } else {
    // Pack 4-way stride-4 elements per 16-element half: {0,4,8,12}, {1,5,9,13},
    // {2,6,10,14}, {3,7,11,15} so PQ2_0 consumes ((w >> 2k) & 0x03030303u) directly
    // via dp4a and subtracts sum_q once: sum(q*(c-1)) = sum(q*c) - sum(q).
    const std::uint32_t b4 = __shfl_down_sync(kFullMask, b0, 4);
    const std::uint32_t b8 = __shfl_down_sync(kFullMask, b0, 8);
    const std::uint32_t b12 = __shfl_down_sync(kFullMask, b0, 12);
    int sum_q = qi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sum_q += __shfl_xor_sync(kFullMask, sum_q, off);
    }
    if ((lane & 12U) == 0U) {
      row_qs[((lane >> 4U) << 2U) | (lane & 3U)] =
          static_cast<int>(b0 | (b4 << 8U) | (b8 << 16U) | (b12 << 24U));
    }
    if (lane == 0U) {
      auto* d8_sum = static_cast<uint2*>(meta_out);
      d8_sum[(static_cast<std::uint64_t>(t) * chunks) + c] =
          make_uint2(__float_as_uint(d8), static_cast<std::uint32_t>(sum_q));
    }
  }
}

__device__ __forceinline__ int Q1Dot32(std::uint32_t q, const int4& q0, const int4& q1, int sum_q) {
  int s = 0;
  s = __dp4a(static_cast<int>((q >> 0U) & kByteOnes), q0.x, s);
  s = __dp4a(static_cast<int>((q >> 1U) & kByteOnes), q0.y, s);
  s = __dp4a(static_cast<int>((q >> 2U) & kByteOnes), q0.z, s);
  s = __dp4a(static_cast<int>((q >> 3U) & kByteOnes), q0.w, s);
  s = __dp4a(static_cast<int>((q >> 4U) & kByteOnes), q1.x, s);
  s = __dp4a(static_cast<int>((q >> 5U) & kByteOnes), q1.y, s);
  s = __dp4a(static_cast<int>((q >> 6U) & kByteOnes), q1.z, s);
  s = __dp4a(static_cast<int>((q >> 7U) & kByteOnes), q1.w, s);
  return (2 * s) - sum_q;
}

__device__ __forceinline__ int Pq2Dot32(std::uint32_t wlo, std::uint32_t whi, const int4& q0,
                                        const int4& q1, int sum_q) {
  int sumi = 0;
  sumi = __dp4a(static_cast<int>(wlo & kPq2Mask), q0.x, sumi);
  sumi = __dp4a(static_cast<int>((wlo >> 2U) & kPq2Mask), q0.y, sumi);
  sumi = __dp4a(static_cast<int>((wlo >> 4U) & kPq2Mask), q0.z, sumi);
  sumi = __dp4a(static_cast<int>((wlo >> 6U) & kPq2Mask), q0.w, sumi);
  sumi = __dp4a(static_cast<int>(whi & kPq2Mask), q1.x, sumi);
  sumi = __dp4a(static_cast<int>((whi >> 2U) & kPq2Mask), q1.y, sumi);
  sumi = __dp4a(static_cast<int>((whi >> 4U) & kPq2Mask), q1.z, sumi);
  sumi = __dp4a(static_cast<int>((whi >> 6U) & kPq2Mask), q1.w, sumi);
  return sumi - sum_q;
}

__device__ __forceinline__ void LoadPq2CodesSmem(const std::uint8_t* sb, std::uint32_t q_off,
                                                 std::uint32_t& wlo, std::uint32_t& whi) {
  const auto* qs16 = reinterpret_cast<const std::uint16_t*>(sb + q_off);
  wlo = static_cast<std::uint32_t>(qs16[0]) | (static_cast<std::uint32_t>(qs16[1]) << 16U);
  whi = static_cast<std::uint32_t>(qs16[2]) | (static_cast<std::uint32_t>(qs16[3]) << 16U);
}

// Note: `qs` and `d8_sum_in` are written by the preceding PDL primary kernel
// (`QuantizeQ8_1Kernel`). They must NOT be `const __restrict__` or read via `__ldg()`, because
// nvcc lowers `const __restrict__` kernel args to `LDG.E.*.CONSTANT` (`ld.global.nc`), which
// ptxas legally hoists above `cudaGridDependencySynchronize()` (`ACQBULK`).
// Every consumer kernel calls `Q8PdlWait()` once at entry before any global load so `ACQBULK`
// strictly precedes every access (pdl_audit clean).

template <int kRows, std::uint32_t kU4PerWarp>
__device__ __forceinline__ void LoadCoalescedRows(uint4* const (&dst)[kRows],
                                                  const uint4* const (&src)[kRows],
                                                  std::uint32_t tile_warps, std::uint32_t tid) {
  const std::uint32_t n_u4 = tile_warps * kU4PerWarp;
  if constexpr (kRows == 1) {
    if (tid < n_u4) dst[0][tid] = __ldg(src[0] + tid);
  } else if constexpr (kRows == 2) {
    if (tid < n_u4) {
      dst[0][tid] = __ldg(src[0] + tid);
    } else if (tid < 2U * n_u4) {
      dst[1][tid - n_u4] = __ldg(src[1] + (tid - n_u4));
    }
    if constexpr (2U * 4U * kU4PerWarp > 128U) {
      if (tid + 128U < 2U * n_u4) {
        dst[1][tid + 128U - n_u4] = __ldg(src[1] + (tid + 128U - n_u4));
      }
    }
  } else {
    static_assert(kRows == 4);
    if (n_u4 == 4U * kU4PerWarp) {
      constexpr std::uint32_t kFull = 4U * kU4PerWarp;
      constexpr std::uint32_t kTotal = 4U * kFull;
#pragma unroll
      for (std::uint32_t base = 0U; base < kTotal; base += 128U) {
        const std::uint32_t idx = base + tid;
        if (idx < kTotal) {
          const std::uint32_t r = idx / kFull;
          const std::uint32_t u = idx - (r * kFull);
          if (r == 0U) {
            dst[0][u] = __ldg(src[0] + u);
          } else if (r == 1U) {
            dst[1][u] = __ldg(src[1] + u);
          } else if (r == 2U) {
            dst[2][u] = __ldg(src[2] + u);
          } else {
            dst[3][u] = __ldg(src[3] + u);
          }
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        if (tid < n_u4) dst[r][tid] = __ldg(src[r] + tid);
      }
    }
  }
}

__device__ __forceinline__ int Q1Dot32Unpacked(int m0, int m1, int m2, int m3, int m4, int m5,
                                               int m6, int m7, const int4& q0, const int4& q1,
                                               int sum_q) {
  int s = 0;
  s = __dp4a(m0, q0.x, s);
  s = __dp4a(m1, q0.y, s);
  s = __dp4a(m2, q0.z, s);
  s = __dp4a(m3, q0.w, s);
  s = __dp4a(m4, q1.x, s);
  s = __dp4a(m5, q1.y, s);
  s = __dp4a(m6, q1.z, s);
  s = __dp4a(m7, q1.w, s);
  return (2 * s) - sum_q;
}

__device__ __forceinline__ int Pq2Dot32Unpacked(int tw0, int tw1, int tw2, int tw3, int tw4,
                                                int tw5, int tw6, int tw7, const int4& q0,
                                                const int4& q1, int sum_q) {
  int sumi = 0;
  sumi = __dp4a(tw0, q0.x, sumi);
  sumi = __dp4a(tw1, q0.y, sumi);
  sumi = __dp4a(tw2, q0.z, sumi);
  sumi = __dp4a(tw3, q0.w, sumi);
  sumi = __dp4a(tw4, q1.x, sumi);
  sumi = __dp4a(tw5, q1.y, sumi);
  sumi = __dp4a(tw6, q1.z, sumi);
  sumi = __dp4a(tw7, q1.w, sumi);
  return sumi - sum_q;
}

__device__ __forceinline__ void MmaS8M16N8K32(int (&d)[4], const std::uint32_t (&a)[4],
                                              const std::uint32_t (&b)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0), "r"(0), "r"(0),
        "r"(0));
#else
  (void)d;
  (void)a;
  (void)b;
#endif
}

// Multi-row (rows >= 5) INT8 Tensor Core (mma.sync.m16n8k32.s32.s8.s8.s32) Q1_0 vector product:
// 4 warps (128 threads) cooperatively stage 32 output rows (2 x 16 M-tiles) x 32 chunks
// (288 uint4s = 4608 B SMEM, union-overlapped with reduction buffer) via coalesced uint4 loads,
// sharing each loaded Q8_1 activation & metadata pair across both 16-output M-tiles (2x less
// activation L1/L2 traffic) while keeping REG <= 64 for high GB10 occupancy.
template <int BatchTiles>
__global__ void __launch_bounds__(128)
    Q1_0VectorQ8MmaKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  Q8PdlWait();
  constexpr int kMTiles = 2;
  constexpr std::uint32_t kOutTile = static_cast<std::uint32_t>(kMTiles) * 16U;
  const std::uint32_t n0 = blockIdx.x * kOutTile;
  if (n0 >= a.outputs) return;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wid = tid >> 5U;
  const std::uint32_t g = lane >> 2U;  // 0..7
  const std::uint32_t q = lane & 3U;   // 0..3
  const std::uint32_t chunks = a.w.k >> 5U;
  const auto* qs32 = reinterpret_cast<const std::uint32_t*>(qs);

  constexpr std::uint32_t kRowU4 = 9U;                       // 8 Q1_0 blocks = 144 B = 9 uint4s
  constexpr std::uint32_t kRowBytes = 8U * kQ1_0BlockBytes;  // 144 B
  constexpr std::uint32_t kTotalU4 = kOutTile * kRowU4;      // 288 uint4s
  __shared__ union {
    alignas(16) std::uint8_t bytes[kOutTile][kRowBytes];
    float red[4][kOutTile][BatchTiles * 8];
  } smem;

  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U);
  float acc[kMTiles][BatchTiles][4];
#pragma unroll
  for (int m = 0; m < kMTiles; ++m) {
#pragma unroll
    for (int bt = 0; bt < BatchTiles; ++bt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][bt][i] = 0.0f;
    }
  }

  std::uint32_t c_base = 0U;
  if (aligned16) {
    auto* s128 = reinterpret_cast<uint4*>(smem.bytes);
    while (c_base + 32U <= chunks) {
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kRowBytes;
#pragma unroll
      for (std::uint32_t base = 0U; base < kTotalU4; base += 128U) {
        const std::uint32_t idx = base + tid;
        if (idx < kTotalU4) {
          const std::uint32_t r = idx / kRowU4;
          const std::uint32_t u = idx - (r * kRowU4);
          const std::uint32_t row = a.first + min(n0 + r, a.outputs - 1U);
          const auto* p128 = reinterpret_cast<const uint4*>(
              a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes) + off);
          s128[idx] = __ldg(p128 + u);
        }
      }
      __syncthreads();
#pragma unroll
      for (std::uint32_t u = wid; u < 32U; u += 4U) {
        const std::uint32_t b_off = (u >> 2U) * kQ1_0BlockBytes;
        const std::uint32_t q_off = b_off + 2U + ((u & 3U) * 4U);
        const std::uint32_t c = c_base + u;
#pragma unroll
        for (int bt = 0; bt < BatchTiles; ++bt) {
          const std::uint32_t t_base = static_cast<std::uint32_t>(bt) * 8U;
          const std::uint32_t tb = t_base + g;
          std::uint32_t bf[2] = {0U, 0U};
          if (tb < a.rows) {
            const std::uint64_t bc = ((static_cast<std::uint64_t>(tb) * chunks) + c) * 8U;
            bf[0] = qs32[bc + q];
            bf[1] = qs32[bc + q + 4U];
          }
          const std::uint32_t t0 = t_base + (2U * q);
          const std::uint32_t t1 = t0 + 1U;
          float d8_0 = 0.0f;
          int sq0 = 0;
          if (t0 < a.rows) {
            const uint2 m0 = d8_sum_in[(static_cast<std::uint64_t>(t0) * chunks) + c];
            d8_0 = __uint_as_float(m0.x);
            sq0 = static_cast<int>(m0.y);
          }
          float d8_1 = 0.0f;
          int sq1 = 0;
          if (t1 < a.rows) {
            const uint2 m1 = d8_sum_in[(static_cast<std::uint64_t>(t1) * chunks) + c];
            d8_1 = __uint_as_float(m1.x);
            sq1 = static_cast<int>(m1.y);
          }
#pragma unroll
          for (int m = 0; m < kMTiles; ++m) {
            const std::uint32_t r0 = (static_cast<std::uint32_t>(m) * 16U) + g;
            const std::uint32_t r1 = r0 + 8U;
            const float d1_0 = __half2float(
                __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem.bytes[r0] + b_off)));
            const float d1_1 = __half2float(
                __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem.bytes[r1] + b_off)));
            const auto* qs16_0 = reinterpret_cast<const unsigned short*>(smem.bytes[r0] + q_off);
            const std::uint32_t wq0 = static_cast<std::uint32_t>(qs16_0[0]) |
                                      (static_cast<std::uint32_t>(qs16_0[1]) << 16U);
            const auto* qs16_1 = reinterpret_cast<const unsigned short*>(smem.bytes[r1] + q_off);
            const std::uint32_t wq1 = static_cast<std::uint32_t>(qs16_1[0]) |
                                      (static_cast<std::uint32_t>(qs16_1[1]) << 16U);
            const std::uint32_t af[4] = {(wq0 >> q) & kByteOnes, (wq1 >> q) & kByteOnes,
                                         (wq0 >> (q + 4U)) & kByteOnes,
                                         (wq1 >> (q + 4U)) & kByteOnes};
            int d[4];
            MmaS8M16N8K32(d, af, bf);
            if (t0 < a.rows) {
              acc[m][bt][0] =
                  fmaf(d1_0 * d8_0, static_cast<float>((2 * d[0]) - sq0), acc[m][bt][0]);
              acc[m][bt][2] =
                  fmaf(d1_1 * d8_0, static_cast<float>((2 * d[2]) - sq0), acc[m][bt][2]);
            }
            if (t1 < a.rows) {
              acc[m][bt][1] =
                  fmaf(d1_0 * d8_1, static_cast<float>((2 * d[1]) - sq1), acc[m][bt][1]);
              acc[m][bt][3] =
                  fmaf(d1_1 * d8_1, static_cast<float>((2 * d[3]) - sq1), acc[m][bt][3]);
            }
          }
        }
      }
      c_base += 32U;
      __syncthreads();
    }
  }
  for (std::uint32_t c = c_base + wid; c < chunks; c += 4U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kQ1_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((c & 3U) * 4U);
#pragma unroll
    for (int bt = 0; bt < BatchTiles; ++bt) {
      const std::uint32_t t_base = static_cast<std::uint32_t>(bt) * 8U;
      const std::uint32_t tb = t_base + g;
      std::uint32_t bf[2] = {0U, 0U};
      if (tb < a.rows) {
        const std::uint64_t bc = ((static_cast<std::uint64_t>(tb) * chunks) + c) * 8U;
        bf[0] = qs32[bc + q];
        bf[1] = qs32[bc + q + 4U];
      }
      const std::uint32_t t0 = t_base + (2U * q);
      const std::uint32_t t1 = t0 + 1U;
      float d8_0 = 0.0f;
      int sq0 = 0;
      if (t0 < a.rows) {
        const uint2 m0 = d8_sum_in[(static_cast<std::uint64_t>(t0) * chunks) + c];
        d8_0 = __uint_as_float(m0.x);
        sq0 = static_cast<int>(m0.y);
      }
      float d8_1 = 0.0f;
      int sq1 = 0;
      if (t1 < a.rows) {
        const uint2 m1 = d8_sum_in[(static_cast<std::uint64_t>(t1) * chunks) + c];
        d8_1 = __uint_as_float(m1.x);
        sq1 = static_cast<int>(m1.y);
      }
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        const std::uint32_t row0 =
            a.first + min(n0 + (static_cast<std::uint32_t>(m) * 16U) + g, a.outputs - 1U);
        const std::uint32_t row1 =
            a.first + min(n0 + (static_cast<std::uint32_t>(m) * 16U) + g + 8U, a.outputs - 1U);
        const std::uint8_t* b0 =
            a.w.data + (static_cast<std::uint64_t>(row0) * a.w.row_bytes) + blk_off;
        const std::uint8_t* b1 =
            a.w.data + (static_cast<std::uint64_t>(row1) * a.w.row_bytes) + blk_off;
        const float d1_0 =
            __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b0))));
        const auto* qs16_0 = reinterpret_cast<const unsigned short*>(b0 + sub_off);
        const std::uint32_t wq0 = static_cast<std::uint32_t>(__ldg(qs16_0)) |
                                  (static_cast<std::uint32_t>(__ldg(qs16_0 + 1)) << 16U);
        const float d1_1 =
            __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b1))));
        const auto* qs16_1 = reinterpret_cast<const unsigned short*>(b1 + sub_off);
        const std::uint32_t wq1 = static_cast<std::uint32_t>(__ldg(qs16_1)) |
                                  (static_cast<std::uint32_t>(__ldg(qs16_1 + 1)) << 16U);
        const std::uint32_t af[4] = {(wq0 >> q) & kByteOnes, (wq1 >> q) & kByteOnes,
                                     (wq0 >> (q + 4U)) & kByteOnes, (wq1 >> (q + 4U)) & kByteOnes};
        int d[4];
        MmaS8M16N8K32(d, af, bf);
        if (t0 < a.rows) {
          acc[m][bt][0] = fmaf(d1_0 * d8_0, static_cast<float>((2 * d[0]) - sq0), acc[m][bt][0]);
          acc[m][bt][2] = fmaf(d1_1 * d8_0, static_cast<float>((2 * d[2]) - sq0), acc[m][bt][2]);
        }
        if (t1 < a.rows) {
          acc[m][bt][1] = fmaf(d1_0 * d8_1, static_cast<float>((2 * d[1]) - sq1), acc[m][bt][1]);
          acc[m][bt][3] = fmaf(d1_1 * d8_1, static_cast<float>((2 * d[3]) - sq1), acc[m][bt][3]);
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < kMTiles; ++m) {
    const std::uint32_t r0 = (static_cast<std::uint32_t>(m) * 16U) + g;
    const std::uint32_t r1 = r0 + 8U;
#pragma unroll
    for (int bt = 0; bt < BatchTiles; ++bt) {
      const std::uint32_t t0 = (static_cast<std::uint32_t>(bt) * 8U) + (2U * q);
      smem.red[wid][r0][t0] = acc[m][bt][0];
      smem.red[wid][r0][t0 + 1U] = acc[m][bt][1];
      smem.red[wid][r1][t0] = acc[m][bt][2];
      smem.red[wid][r1][t0 + 1U] = acc[m][bt][3];
    }
  }
  __syncthreads();
  if (wid == 0U) {
#pragma unroll
    for (int m = 0; m < kMTiles; ++m) {
      const std::uint32_t r0 = (static_cast<std::uint32_t>(m) * 16U) + g;
      const std::uint32_t r1 = r0 + 8U;
      const std::uint32_t n_lo = n0 + r0;
      const std::uint32_t n_hi = n0 + r1;
      const float sc0 = n_lo < a.outputs ? RowScale(a.w, a.first + n_lo) : 1.0f;
      const float sc1 = n_hi < a.outputs ? RowScale(a.w, a.first + n_hi) : 1.0f;
#pragma unroll
      for (int bt = 0; bt < BatchTiles; ++bt) {
        const std::uint32_t t0 = (static_cast<std::uint32_t>(bt) * 8U) + (2U * q);
        const std::uint32_t t1 = t0 + 1U;
        if (t0 < a.rows) {
          if (n_lo < a.outputs) {
            const float s = smem.red[0][r0][t0] + smem.red[1][r0][t0] + smem.red[2][r0][t0] +
                            smem.red[3][r0][t0];
            a.y[(static_cast<std::uint64_t>(t0) * a.y_stride) + n_lo] = s * sc0;
          }
          if (n_hi < a.outputs) {
            const float s = smem.red[0][r1][t0] + smem.red[1][r1][t0] + smem.red[2][r1][t0] +
                            smem.red[3][r1][t0];
            a.y[(static_cast<std::uint64_t>(t0) * a.y_stride) + n_hi] = s * sc1;
          }
        }
        if (t1 < a.rows) {
          if (n_lo < a.outputs) {
            const float s = smem.red[0][r0][t1] + smem.red[1][r0][t1] + smem.red[2][r0][t1] +
                            smem.red[3][r0][t1];
            a.y[(static_cast<std::uint64_t>(t1) * a.y_stride) + n_lo] = s * sc0;
          }
          if (n_hi < a.outputs) {
            const float s = smem.red[0][r1][t1] + smem.red[1][r1][t1] + smem.red[2][r1][t1] +
                            smem.red[3][r1][t1];
            a.y[(static_cast<std::uint64_t>(t1) * a.y_stride) + n_hi] = s * sc1;
          }
        }
      }
    }
  }
}

// Multi-row (rows >= 2) INT8 Tensor Core Q1_0 fused GLU product (16 outputs/CTA, up to 128
// chunks/tile, 18 KiB union SMEM): coalesced per-warp 512 B bursts, block-hoisted scales.
template <int BatchTiles>
__global__ void __launch_bounds__(128)
    Q1_0VectorGluQ8MmaKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  Q8PdlWait();
  constexpr int kMTiles = 1;
  constexpr std::uint32_t kOutTile = 16U;
  const std::uint32_t n0 = blockIdx.x * kOutTile;
  if (n0 >= a.outputs) return;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wid = tid >> 5U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;
  const std::uint32_t chunks = a.w.k >> 5U;
  const auto* qs32 = reinterpret_cast<const std::uint32_t*>(qs);

  constexpr std::uint32_t kWarpBytes = 8U * kQ1_0BlockBytes;
  constexpr std::uint32_t kRowBytes = 4U * kWarpBytes;
  __shared__ union {
    struct {
      alignas(16) std::uint8_t g[kOutTile][kRowBytes];
      alignas(16) std::uint8_t u[kOutTile][kRowBytes];
    } w;
    struct {
      float g[4][kOutTile][BatchTiles * 8];
      float u[4][kOutTile][BatchTiles * 8];
    } red;
  } smem;

  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(a.w2.data) & 15U) == 0U) && ((a.w2.row_bytes & 15U) == 0U);
  float acc_g[kMTiles][BatchTiles][4];
  float acc_u[kMTiles][BatchTiles][4];
#pragma unroll
  for (int bt = 0; bt < BatchTiles; ++bt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc_g[0][bt][i] = 0.0f;
      acc_u[0][bt][i] = 0.0f;
    }
  }

  std::uint32_t c_base = 0U;
  if (aligned16) {
    while (c_base + 32U <= chunks) {
      const std::uint32_t rem_full = (chunks - c_base) & ~31U;
      const std::uint32_t tile_chunks = rem_full < 128U ? rem_full : 128U;
      const std::uint32_t row_u4 = (tile_chunks >> 5U) * 9U;
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
#pragma unroll
      for (std::uint32_t r0 = 0U; r0 < kOutTile; r0 += 4U) {
        const std::uint32_t r = r0 + wid;
        const std::uint32_t o = min(n0 + r, a.outputs - 1U);
        const auto* pg128 = reinterpret_cast<const uint4*>(
            a.w.data + (static_cast<std::uint64_t>(a.first + o) * a.w.row_bytes) + off);
        const auto* pu128 = reinterpret_cast<const uint4*>(
            a.w2.data + (static_cast<std::uint64_t>(a.first2 + o) * a.w2.row_bytes) + off);
        auto* sg128 = reinterpret_cast<uint4*>(smem.w.g[r]);
        auto* su128 = reinterpret_cast<uint4*>(smem.w.u[r]);
        if (lane < row_u4) {
          sg128[lane] = __ldg(pg128 + lane);
          su128[lane] = __ldg(pu128 + lane);
        }
        if (lane + 32U < row_u4) {
          sg128[lane + 32U] = __ldg(pg128 + lane + 32U);
          su128[lane + 32U] = __ldg(pu128 + lane + 32U);
        }
      }
      __syncthreads();
      const std::uint32_t tile_blocks = tile_chunks >> 2U;
      for (std::uint32_t blk = wid; blk < tile_blocks; blk += 4U) {
        const std::uint32_t b_off = blk * kQ1_0BlockBytes;
        const float dg0 = __half2float(
            __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem.w.g[g] + b_off)));
        const float dg1 = __half2float(
            __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem.w.g[g + 8U] + b_off)));
        const float du0 = __half2float(
            __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem.w.u[g] + b_off)));
        const float du1 = __half2float(
            __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem.w.u[g + 8U] + b_off)));
#pragma unroll
        for (std::uint32_t sub = 0U; sub < 4U; ++sub) {
          const std::uint32_t q_off = b_off + 2U + (sub * 4U);
          const auto* gqs0 = reinterpret_cast<const unsigned short*>(smem.w.g[g] + q_off);
          const std::uint32_t gq0 =
              static_cast<std::uint32_t>(gqs0[0]) | (static_cast<std::uint32_t>(gqs0[1]) << 16U);
          const auto* gqs1 = reinterpret_cast<const unsigned short*>(smem.w.g[g + 8U] + q_off);
          const std::uint32_t gq1 =
              static_cast<std::uint32_t>(gqs1[0]) | (static_cast<std::uint32_t>(gqs1[1]) << 16U);
          const std::uint32_t af_g[4] = {(gq0 >> q) & kByteOnes, (gq1 >> q) & kByteOnes,
                                         (gq0 >> (q + 4U)) & kByteOnes,
                                         (gq1 >> (q + 4U)) & kByteOnes};
          const auto* uqs0 = reinterpret_cast<const unsigned short*>(smem.w.u[g] + q_off);
          const std::uint32_t uq0 =
              static_cast<std::uint32_t>(uqs0[0]) | (static_cast<std::uint32_t>(uqs0[1]) << 16U);
          const auto* uqs1 = reinterpret_cast<const unsigned short*>(smem.w.u[g + 8U] + q_off);
          const std::uint32_t uq1 =
              static_cast<std::uint32_t>(uqs1[0]) | (static_cast<std::uint32_t>(uqs1[1]) << 16U);
          const std::uint32_t af_u[4] = {(uq0 >> q) & kByteOnes, (uq1 >> q) & kByteOnes,
                                         (uq0 >> (q + 4U)) & kByteOnes,
                                         (uq1 >> (q + 4U)) & kByteOnes};
          const std::uint32_t c = c_base + (blk * 4U) + sub;
#pragma unroll
          for (int bt = 0; bt < BatchTiles; ++bt) {
            const std::uint32_t t_base = static_cast<std::uint32_t>(bt) * 8U;
            const std::uint32_t tb = t_base + g;
            std::uint32_t bf[2] = {0U, 0U};
            if (tb < a.rows) {
              const std::uint64_t bc = ((static_cast<std::uint64_t>(tb) * chunks) + c) * 8U;
              bf[0] = qs32[bc + q];
              bf[1] = qs32[bc + q + 4U];
            }
            int dg_i[4];
            int du_i[4];
            MmaS8M16N8K32(dg_i, af_g, bf);
            MmaS8M16N8K32(du_i, af_u, bf);
            const std::uint32_t t0 = t_base + (2U * q);
            const std::uint32_t t1 = t0 + 1U;
            if (t0 < a.rows) {
              const uint2 m0 = d8_sum_in[(static_cast<std::uint64_t>(t0) * chunks) + c];
              const float d8_0 = __uint_as_float(m0.x);
              const int sq0 = static_cast<int>(m0.y);
              acc_g[0][bt][0] =
                  fmaf(dg0 * d8_0, static_cast<float>((2 * dg_i[0]) - sq0), acc_g[0][bt][0]);
              acc_g[0][bt][2] =
                  fmaf(dg1 * d8_0, static_cast<float>((2 * dg_i[2]) - sq0), acc_g[0][bt][2]);
              acc_u[0][bt][0] =
                  fmaf(du0 * d8_0, static_cast<float>((2 * du_i[0]) - sq0), acc_u[0][bt][0]);
              acc_u[0][bt][2] =
                  fmaf(du1 * d8_0, static_cast<float>((2 * du_i[2]) - sq0), acc_u[0][bt][2]);
            }
            if (t1 < a.rows) {
              const uint2 m1 = d8_sum_in[(static_cast<std::uint64_t>(t1) * chunks) + c];
              const float d8_1 = __uint_as_float(m1.x);
              const int sq1 = static_cast<int>(m1.y);
              acc_g[0][bt][1] =
                  fmaf(dg0 * d8_1, static_cast<float>((2 * dg_i[1]) - sq1), acc_g[0][bt][1]);
              acc_g[0][bt][3] =
                  fmaf(dg1 * d8_1, static_cast<float>((2 * dg_i[3]) - sq1), acc_g[0][bt][3]);
              acc_u[0][bt][1] =
                  fmaf(du0 * d8_1, static_cast<float>((2 * du_i[1]) - sq1), acc_u[0][bt][1]);
              acc_u[0][bt][3] =
                  fmaf(du1 * d8_1, static_cast<float>((2 * du_i[3]) - sq1), acc_u[0][bt][3]);
            }
          }
        }
      }
      c_base += tile_chunks;
      __syncthreads();
    }
  }
  for (std::uint32_t c = c_base + wid; c < chunks; c += 4U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kQ1_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((c & 3U) * 4U);
#pragma unroll
    for (int bt = 0; bt < BatchTiles; ++bt) {
      const std::uint32_t t_base = static_cast<std::uint32_t>(bt) * 8U;
      const std::uint32_t tb = t_base + g;
      std::uint32_t bf[2] = {0U, 0U};
      if (tb < a.rows) {
        const std::uint64_t bc = ((static_cast<std::uint64_t>(tb) * chunks) + c) * 8U;
        bf[0] = qs32[bc + q];
        bf[1] = qs32[bc + q + 4U];
      }
      const std::uint32_t t0 = t_base + (2U * q);
      const std::uint32_t t1 = t0 + 1U;
      float d8_0 = 0.0f;
      int sq0 = 0;
      if (t0 < a.rows) {
        const uint2 m0 = d8_sum_in[(static_cast<std::uint64_t>(t0) * chunks) + c];
        d8_0 = __uint_as_float(m0.x);
        sq0 = static_cast<int>(m0.y);
      }
      float d8_1 = 0.0f;
      int sq1 = 0;
      if (t1 < a.rows) {
        const uint2 m1 = d8_sum_in[(static_cast<std::uint64_t>(t1) * chunks) + c];
        d8_1 = __uint_as_float(m1.x);
        sq1 = static_cast<int>(m1.y);
      }
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        const std::uint32_t o0 =
            min(n0 + (static_cast<std::uint32_t>(m) * 16U) + g, a.outputs - 1U);
        const std::uint32_t o1 =
            min(n0 + (static_cast<std::uint32_t>(m) * 16U) + g + 8U, a.outputs - 1U);
        const std::uint8_t* gb0 =
            a.w.data + (static_cast<std::uint64_t>(a.first + o0) * a.w.row_bytes) + blk_off;
        const std::uint8_t* gb1 =
            a.w.data + (static_cast<std::uint64_t>(a.first + o1) * a.w.row_bytes) + blk_off;
        const float dg0 =
            __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb0))));
        const auto* gqs0 = reinterpret_cast<const unsigned short*>(gb0 + sub_off);
        const std::uint32_t gq0 = static_cast<std::uint32_t>(__ldg(gqs0)) |
                                  (static_cast<std::uint32_t>(__ldg(gqs0 + 1)) << 16U);
        const float dg1 =
            __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb1))));
        const auto* gqs1 = reinterpret_cast<const unsigned short*>(gb1 + sub_off);
        const std::uint32_t gq1 = static_cast<std::uint32_t>(__ldg(gqs1)) |
                                  (static_cast<std::uint32_t>(__ldg(gqs1 + 1)) << 16U);
        const std::uint32_t af_g[4] = {(gq0 >> q) & kByteOnes, (gq1 >> q) & kByteOnes,
                                       (gq0 >> (q + 4U)) & kByteOnes,
                                       (gq1 >> (q + 4U)) & kByteOnes};
        int dg_i[4];
        MmaS8M16N8K32(dg_i, af_g, bf);
        if (t0 < a.rows) {
          acc_g[m][bt][0] =
              fmaf(dg0 * d8_0, static_cast<float>((2 * dg_i[0]) - sq0), acc_g[m][bt][0]);
          acc_g[m][bt][2] =
              fmaf(dg1 * d8_0, static_cast<float>((2 * dg_i[2]) - sq0), acc_g[m][bt][2]);
        }
        if (t1 < a.rows) {
          acc_g[m][bt][1] =
              fmaf(dg0 * d8_1, static_cast<float>((2 * dg_i[1]) - sq1), acc_g[m][bt][1]);
          acc_g[m][bt][3] =
              fmaf(dg1 * d8_1, static_cast<float>((2 * dg_i[3]) - sq1), acc_g[m][bt][3]);
        }

        const std::uint8_t* ub0 =
            a.w2.data + (static_cast<std::uint64_t>(a.first2 + o0) * a.w2.row_bytes) + blk_off;
        const std::uint8_t* ub1 =
            a.w2.data + (static_cast<std::uint64_t>(a.first2 + o1) * a.w2.row_bytes) + blk_off;
        const float du0 =
            __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub0))));
        const auto* uqs0 = reinterpret_cast<const unsigned short*>(ub0 + sub_off);
        const std::uint32_t uq0 = static_cast<std::uint32_t>(__ldg(uqs0)) |
                                  (static_cast<std::uint32_t>(__ldg(uqs0 + 1)) << 16U);
        const float du1 =
            __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub1))));
        const auto* uqs1 = reinterpret_cast<const unsigned short*>(ub1 + sub_off);
        const std::uint32_t uq1 = static_cast<std::uint32_t>(__ldg(uqs1)) |
                                  (static_cast<std::uint32_t>(__ldg(uqs1 + 1)) << 16U);
        const std::uint32_t af_u[4] = {(uq0 >> q) & kByteOnes, (uq1 >> q) & kByteOnes,
                                       (uq0 >> (q + 4U)) & kByteOnes,
                                       (uq1 >> (q + 4U)) & kByteOnes};
        int du_i[4];
        MmaS8M16N8K32(du_i, af_u, bf);
        if (t0 < a.rows) {
          acc_u[m][bt][0] =
              fmaf(du0 * d8_0, static_cast<float>((2 * du_i[0]) - sq0), acc_u[m][bt][0]);
          acc_u[m][bt][2] =
              fmaf(du1 * d8_0, static_cast<float>((2 * du_i[2]) - sq0), acc_u[m][bt][2]);
        }
        if (t1 < a.rows) {
          acc_u[m][bt][1] =
              fmaf(du0 * d8_1, static_cast<float>((2 * du_i[1]) - sq1), acc_u[m][bt][1]);
          acc_u[m][bt][3] =
              fmaf(du1 * d8_1, static_cast<float>((2 * du_i[3]) - sq1), acc_u[m][bt][3]);
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < kMTiles; ++m) {
    const std::uint32_t r0 = (static_cast<std::uint32_t>(m) * 16U) + g;
    const std::uint32_t r1 = r0 + 8U;
#pragma unroll
    for (int bt = 0; bt < BatchTiles; ++bt) {
      const std::uint32_t t0 = (static_cast<std::uint32_t>(bt) * 8U) + (2U * q);
      smem.red.g[wid][r0][t0] = acc_g[m][bt][0];
      smem.red.g[wid][r0][t0 + 1U] = acc_g[m][bt][1];
      smem.red.g[wid][r1][t0] = acc_g[m][bt][2];
      smem.red.g[wid][r1][t0 + 1U] = acc_g[m][bt][3];
      smem.red.u[wid][r0][t0] = acc_u[m][bt][0];
      smem.red.u[wid][r0][t0 + 1U] = acc_u[m][bt][1];
      smem.red.u[wid][r1][t0] = acc_u[m][bt][2];
      smem.red.u[wid][r1][t0 + 1U] = acc_u[m][bt][3];
    }
  }
  __syncthreads();
  if (wid == 0U) {
#pragma unroll
    for (int m = 0; m < kMTiles; ++m) {
      const std::uint32_t r0 = (static_cast<std::uint32_t>(m) * 16U) + g;
      const std::uint32_t r1 = r0 + 8U;
      const std::uint32_t n_lo = n0 + r0;
      const std::uint32_t n_hi = n0 + r1;
      const float gsc0 = n_lo < a.outputs ? RowScale(a.w, a.first + n_lo) : 1.0f;
      const float usc0 = n_lo < a.outputs ? RowScale(a.w2, a.first2 + n_lo) : 1.0f;
      const float gsc1 = n_hi < a.outputs ? RowScale(a.w, a.first + n_hi) : 1.0f;
      const float usc1 = n_hi < a.outputs ? RowScale(a.w2, a.first2 + n_hi) : 1.0f;
#pragma unroll
      for (int bt = 0; bt < BatchTiles; ++bt) {
        const std::uint32_t t0 = (static_cast<std::uint32_t>(bt) * 8U) + (2U * q);
        const std::uint32_t t1 = t0 + 1U;
        if (t0 < a.rows) {
          if (n_lo < a.outputs) {
            const float gs = smem.red.g[0][r0][t0] + smem.red.g[1][r0][t0] + smem.red.g[2][r0][t0] +
                             smem.red.g[3][r0][t0];
            const float us = smem.red.u[0][r0][t0] + smem.red.u[1][r0][t0] + smem.red.u[2][r0][t0] +
                             smem.red.u[3][r0][t0];
            a.y[(static_cast<std::uint64_t>(t0) * a.y_stride) + n_lo] =
                Glu(a.glu, gs * gsc0, us * usc0, a.limit);
          }
          if (n_hi < a.outputs) {
            const float gs = smem.red.g[0][r1][t0] + smem.red.g[1][r1][t0] + smem.red.g[2][r1][t0] +
                             smem.red.g[3][r1][t0];
            const float us = smem.red.u[0][r1][t0] + smem.red.u[1][r1][t0] + smem.red.u[2][r1][t0] +
                             smem.red.u[3][r1][t0];
            a.y[(static_cast<std::uint64_t>(t0) * a.y_stride) + n_hi] =
                Glu(a.glu, gs * gsc1, us * usc1, a.limit);
          }
        }
        if (t1 < a.rows) {
          if (n_lo < a.outputs) {
            const float gs = smem.red.g[0][r0][t1] + smem.red.g[1][r0][t1] + smem.red.g[2][r0][t1] +
                             smem.red.g[3][r0][t1];
            const float us = smem.red.u[0][r0][t1] + smem.red.u[1][r0][t1] + smem.red.u[2][r0][t1] +
                             smem.red.u[3][r0][t1];
            a.y[(static_cast<std::uint64_t>(t1) * a.y_stride) + n_lo] =
                Glu(a.glu, gs * gsc0, us * usc0, a.limit);
          }
          if (n_hi < a.outputs) {
            const float gs = smem.red.g[0][r1][t1] + smem.red.g[1][r1][t1] + smem.red.g[2][r1][t1] +
                             smem.red.g[3][r1][t1];
            const float us = smem.red.u[0][r1][t1] + smem.red.u[1][r1][t1] + smem.red.u[2][r1][t1] +
                             smem.red.u[3][r1][t1];
            a.y[(static_cast<std::uint64_t>(t1) * a.y_stride) + n_hi] =
                Glu(a.glu, gs * gsc1, us * usc1, a.limit);
          }
        }
      }
    }
  }
}

// Multi-row (rows >= 5) INT8 Tensor Core PQ2_0 vector product (32 outputs/CTA, 32 chunks/tile,
// 8.5 KiB union SMEM): shares each activation + metadata load across 2 M-tiles.
template <int BatchTiles>
__global__ void __launch_bounds__(128)
    Pq2_0VectorQ8MmaKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  Q8PdlWait();
  constexpr int kMTiles = 2;
  constexpr std::uint32_t kOutTile = static_cast<std::uint32_t>(kMTiles) * 16U;
  const std::uint32_t n0 = blockIdx.x * kOutTile;
  if (n0 >= a.outputs) return;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wid = tid >> 5U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;
  const std::uint32_t chunks = a.w.k >> 5U;
  const auto* qs32 = reinterpret_cast<const std::uint32_t*>(qs);

  constexpr std::uint32_t kRowU4 = 17U;                       // 8 PQ2_0 blocks = 272 B = 17 uint4s
  constexpr std::uint32_t kRowBytes = 8U * kPq2_0BlockBytes;  // 272 B
  constexpr std::uint32_t kTotalU4 = kOutTile * kRowU4;       // 544 uint4s
  __shared__ union {
    alignas(16) std::uint8_t bytes[kOutTile][kRowBytes];
    float red[4][kOutTile][BatchTiles * 8];
  } smem;

  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U);
  float acc[kMTiles][BatchTiles][4];
#pragma unroll
  for (int m = 0; m < kMTiles; ++m) {
#pragma unroll
    for (int bt = 0; bt < BatchTiles; ++bt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[m][bt][i] = 0.0f;
    }
  }

  const std::uint32_t sh = q * 2U;
  std::uint32_t c_base = 0U;
  if (aligned16) {
    auto* s128 = reinterpret_cast<uint4*>(smem.bytes);
    while (c_base + 32U <= chunks) {
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kRowBytes;
#pragma unroll
      for (std::uint32_t base = 0U; base < kTotalU4; base += 128U) {
        const std::uint32_t idx = base + tid;
        if (idx < kTotalU4) {
          const std::uint32_t r = idx / kRowU4;
          const std::uint32_t u = idx - (r * kRowU4);
          const std::uint32_t row = a.first + min(n0 + r, a.outputs - 1U);
          const auto* p128 = reinterpret_cast<const uint4*>(
              a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes) + off);
          s128[idx] = __ldg(p128 + u);
        }
      }
      __syncthreads();
#pragma unroll
      for (std::uint32_t u = wid; u < 32U; u += 4U) {
        const std::uint32_t b_off = (u >> 2U) * kPq2_0BlockBytes;
        const std::uint32_t q_off = b_off + 2U + ((u & 3U) * 8U);
        const std::uint32_t c = c_base + u;
#pragma unroll
        for (int bt = 0; bt < BatchTiles; ++bt) {
          const std::uint32_t t_base = static_cast<std::uint32_t>(bt) * 8U;
          const std::uint32_t tb = t_base + g;
          std::uint32_t bf[2] = {0U, 0U};
          if (tb < a.rows) {
            const std::uint64_t bc = ((static_cast<std::uint64_t>(tb) * chunks) + c) * 8U;
            bf[0] = qs32[bc + q];
            bf[1] = qs32[bc + q + 4U];
          }
          const std::uint32_t t0 = t_base + (2U * q);
          const std::uint32_t t1 = t0 + 1U;
          float d8_0 = 0.0f;
          int sq0 = 0;
          if (t0 < a.rows) {
            const uint2 m0 = d8_sum_in[(static_cast<std::uint64_t>(t0) * chunks) + c];
            d8_0 = __uint_as_float(m0.x);
            sq0 = static_cast<int>(m0.y);
          }
          float d8_1 = 0.0f;
          int sq1 = 0;
          if (t1 < a.rows) {
            const uint2 m1 = d8_sum_in[(static_cast<std::uint64_t>(t1) * chunks) + c];
            d8_1 = __uint_as_float(m1.x);
            sq1 = static_cast<int>(m1.y);
          }
#pragma unroll
          for (int m = 0; m < kMTiles; ++m) {
            const std::uint32_t r0 = (static_cast<std::uint32_t>(m) * 16U) + g;
            const std::uint32_t r1 = r0 + 8U;
            const float d2_0 = __half2float(
                __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem.bytes[r0] + b_off)));
            const float d2_1 = __half2float(
                __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem.bytes[r1] + b_off)));
            std::uint32_t wlo0 = 0U, whi0 = 0U, wlo1 = 0U, whi1 = 0U;
            LoadPq2CodesSmem(smem.bytes[r0], q_off, wlo0, whi0);
            LoadPq2CodesSmem(smem.bytes[r1], q_off, wlo1, whi1);
            const std::uint32_t af[4] = {(wlo0 >> sh) & kPq2Mask, (wlo1 >> sh) & kPq2Mask,
                                         (whi0 >> sh) & kPq2Mask, (whi1 >> sh) & kPq2Mask};
            int d[4];
            MmaS8M16N8K32(d, af, bf);
            if (t0 < a.rows) {
              acc[m][bt][0] = fmaf(d2_0 * d8_0, static_cast<float>(d[0] - sq0), acc[m][bt][0]);
              acc[m][bt][2] = fmaf(d2_1 * d8_0, static_cast<float>(d[2] - sq0), acc[m][bt][2]);
            }
            if (t1 < a.rows) {
              acc[m][bt][1] = fmaf(d2_0 * d8_1, static_cast<float>(d[1] - sq1), acc[m][bt][1]);
              acc[m][bt][3] = fmaf(d2_1 * d8_1, static_cast<float>(d[3] - sq1), acc[m][bt][3]);
            }
          }
        }
      }
      c_base += 32U;
      __syncthreads();
    }
  }
  for (std::uint32_t c = c_base + wid; c < chunks; c += 4U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kPq2_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((c & 3U) * 8U);
#pragma unroll
    for (int bt = 0; bt < BatchTiles; ++bt) {
      const std::uint32_t t_base = static_cast<std::uint32_t>(bt) * 8U;
      const std::uint32_t tb = t_base + g;
      std::uint32_t bf[2] = {0U, 0U};
      if (tb < a.rows) {
        const std::uint64_t bc = ((static_cast<std::uint64_t>(tb) * chunks) + c) * 8U;
        bf[0] = qs32[bc + q];
        bf[1] = qs32[bc + q + 4U];
      }
      const std::uint32_t t0 = t_base + (2U * q);
      const std::uint32_t t1 = t0 + 1U;
      float d8_0 = 0.0f;
      int sq0 = 0;
      if (t0 < a.rows) {
        const uint2 m0 = d8_sum_in[(static_cast<std::uint64_t>(t0) * chunks) + c];
        d8_0 = __uint_as_float(m0.x);
        sq0 = static_cast<int>(m0.y);
      }
      float d8_1 = 0.0f;
      int sq1 = 0;
      if (t1 < a.rows) {
        const uint2 m1 = d8_sum_in[(static_cast<std::uint64_t>(t1) * chunks) + c];
        d8_1 = __uint_as_float(m1.x);
        sq1 = static_cast<int>(m1.y);
      }
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        const std::uint32_t row0 =
            a.first + min(n0 + (static_cast<std::uint32_t>(m) * 16U) + g, a.outputs - 1U);
        const std::uint32_t row1 =
            a.first + min(n0 + (static_cast<std::uint32_t>(m) * 16U) + g + 8U, a.outputs - 1U);
        const std::uint8_t* b0 =
            a.w.data + (static_cast<std::uint64_t>(row0) * a.w.row_bytes) + blk_off;
        const std::uint8_t* b1 =
            a.w.data + (static_cast<std::uint64_t>(row1) * a.w.row_bytes) + blk_off;
        const float d2_0 =
            __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b0))));
        const auto* qs16_0 = reinterpret_cast<const std::uint16_t*>(b0 + sub_off);
        const std::uint32_t wlo0 = static_cast<std::uint32_t>(__ldg(qs16_0 + 0)) |
                                   (static_cast<std::uint32_t>(__ldg(qs16_0 + 1)) << 16U);
        const std::uint32_t whi0 = static_cast<std::uint32_t>(__ldg(qs16_0 + 2)) |
                                   (static_cast<std::uint32_t>(__ldg(qs16_0 + 3)) << 16U);
        const float d2_1 =
            __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b1))));
        const auto* qs16_1 = reinterpret_cast<const std::uint16_t*>(b1 + sub_off);
        const std::uint32_t wlo1 = static_cast<std::uint32_t>(__ldg(qs16_1 + 0)) |
                                   (static_cast<std::uint32_t>(__ldg(qs16_1 + 1)) << 16U);
        const std::uint32_t whi1 = static_cast<std::uint32_t>(__ldg(qs16_1 + 2)) |
                                   (static_cast<std::uint32_t>(__ldg(qs16_1 + 3)) << 16U);
        const std::uint32_t af[4] = {(wlo0 >> sh) & kPq2Mask, (wlo1 >> sh) & kPq2Mask,
                                     (whi0 >> sh) & kPq2Mask, (whi1 >> sh) & kPq2Mask};
        int d[4];
        MmaS8M16N8K32(d, af, bf);
        if (t0 < a.rows) {
          acc[m][bt][0] = fmaf(d2_0 * d8_0, static_cast<float>(d[0] - sq0), acc[m][bt][0]);
          acc[m][bt][2] = fmaf(d2_1 * d8_0, static_cast<float>(d[2] - sq0), acc[m][bt][2]);
        }
        if (t1 < a.rows) {
          acc[m][bt][1] = fmaf(d2_0 * d8_1, static_cast<float>(d[1] - sq1), acc[m][bt][1]);
          acc[m][bt][3] = fmaf(d2_1 * d8_1, static_cast<float>(d[3] - sq1), acc[m][bt][3]);
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < kMTiles; ++m) {
    const std::uint32_t r0 = (static_cast<std::uint32_t>(m) * 16U) + g;
    const std::uint32_t r1 = r0 + 8U;
#pragma unroll
    for (int bt = 0; bt < BatchTiles; ++bt) {
      const std::uint32_t t0 = (static_cast<std::uint32_t>(bt) * 8U) + (2U * q);
      smem.red[wid][r0][t0] = acc[m][bt][0];
      smem.red[wid][r0][t0 + 1U] = acc[m][bt][1];
      smem.red[wid][r1][t0] = acc[m][bt][2];
      smem.red[wid][r1][t0 + 1U] = acc[m][bt][3];
    }
  }
  __syncthreads();
  if (wid == 0U) {
#pragma unroll
    for (int m = 0; m < kMTiles; ++m) {
      const std::uint32_t r0 = (static_cast<std::uint32_t>(m) * 16U) + g;
      const std::uint32_t r1 = r0 + 8U;
      const std::uint32_t n_lo = n0 + r0;
      const std::uint32_t n_hi = n0 + r1;
      const float sc0 = n_lo < a.outputs ? RowScale(a.w, a.first + n_lo) : 1.0f;
      const float sc1 = n_hi < a.outputs ? RowScale(a.w, a.first + n_hi) : 1.0f;
#pragma unroll
      for (int bt = 0; bt < BatchTiles; ++bt) {
        const std::uint32_t t0 = (static_cast<std::uint32_t>(bt) * 8U) + (2U * q);
        const std::uint32_t t1 = t0 + 1U;
        if (t0 < a.rows) {
          if (n_lo < a.outputs) {
            const float s = smem.red[0][r0][t0] + smem.red[1][r0][t0] + smem.red[2][r0][t0] +
                            smem.red[3][r0][t0];
            a.y[(static_cast<std::uint64_t>(t0) * a.y_stride) + n_lo] = s * sc0;
          }
          if (n_hi < a.outputs) {
            const float s = smem.red[0][r1][t0] + smem.red[1][r1][t0] + smem.red[2][r1][t0] +
                            smem.red[3][r1][t0];
            a.y[(static_cast<std::uint64_t>(t0) * a.y_stride) + n_hi] = s * sc1;
          }
        }
        if (t1 < a.rows) {
          if (n_lo < a.outputs) {
            const float s = smem.red[0][r0][t1] + smem.red[1][r0][t1] + smem.red[2][r0][t1] +
                            smem.red[3][r0][t1];
            a.y[(static_cast<std::uint64_t>(t1) * a.y_stride) + n_lo] = s * sc0;
          }
          if (n_hi < a.outputs) {
            const float s = smem.red[0][r1][t1] + smem.red[1][r1][t1] + smem.red[2][r1][t1] +
                            smem.red[3][r1][t1];
            a.y[(static_cast<std::uint64_t>(t1) * a.y_stride) + n_hi] = s * sc1;
          }
        }
      }
    }
  }
}

// Multi-row (rows >= 2) INT8 Tensor Core PQ2_0 fused GLU product (16 outputs/CTA, up to 64
// chunks/tile, 17 KiB union SMEM): coalesced per-warp 512 B bursts, block-hoisted scales.
template <int BatchTiles>
__global__ void __launch_bounds__(128)
    Pq2_0VectorGluQ8MmaKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  Q8PdlWait();
  constexpr int kMTiles = 1;
  constexpr std::uint32_t kOutTile = 16U;
  const std::uint32_t n0 = blockIdx.x * kOutTile;
  if (n0 >= a.outputs) return;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wid = tid >> 5U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;
  const std::uint32_t chunks = a.w.k >> 5U;
  const auto* qs32 = reinterpret_cast<const std::uint32_t*>(qs);

  constexpr std::uint32_t kWarpBytes = 8U * kPq2_0BlockBytes;
  constexpr std::uint32_t kRowBytes = 2U * kWarpBytes;
  __shared__ union {
    struct {
      alignas(16) std::uint8_t g[kOutTile][kRowBytes];
      alignas(16) std::uint8_t u[kOutTile][kRowBytes];
    } w;
    struct {
      float g[4][kOutTile][BatchTiles * 8];
      float u[4][kOutTile][BatchTiles * 8];
    } red;
  } smem;

  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(a.w2.data) & 15U) == 0U) && ((a.w2.row_bytes & 15U) == 0U);
  float acc_g[kMTiles][BatchTiles][4];
  float acc_u[kMTiles][BatchTiles][4];
#pragma unroll
  for (int bt = 0; bt < BatchTiles; ++bt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc_g[0][bt][i] = 0.0f;
      acc_u[0][bt][i] = 0.0f;
    }
  }

  const std::uint32_t sh = q * 2U;
  std::uint32_t c_base = 0U;
  if (aligned16) {
    while (c_base + 32U <= chunks) {
      const std::uint32_t rem_full = (chunks - c_base) & ~31U;
      const std::uint32_t tile_chunks = rem_full < 64U ? rem_full : 64U;
      const std::uint32_t row_u4 = (tile_chunks >> 5U) * 17U;
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
#pragma unroll
      for (std::uint32_t r0 = 0U; r0 < kOutTile; r0 += 4U) {
        const std::uint32_t r = r0 + wid;
        const std::uint32_t o = min(n0 + r, a.outputs - 1U);
        const auto* pg128 = reinterpret_cast<const uint4*>(
            a.w.data + (static_cast<std::uint64_t>(a.first + o) * a.w.row_bytes) + off);
        const auto* pu128 = reinterpret_cast<const uint4*>(
            a.w2.data + (static_cast<std::uint64_t>(a.first2 + o) * a.w2.row_bytes) + off);
        auto* sg128 = reinterpret_cast<uint4*>(smem.w.g[r]);
        auto* su128 = reinterpret_cast<uint4*>(smem.w.u[r]);
        if (lane < row_u4) {
          sg128[lane] = __ldg(pg128 + lane);
          su128[lane] = __ldg(pu128 + lane);
        }
        if (lane + 32U < row_u4) {
          sg128[lane + 32U] = __ldg(pg128 + lane + 32U);
          su128[lane + 32U] = __ldg(pu128 + lane + 32U);
        }
      }
      __syncthreads();
      const std::uint32_t tile_blocks = tile_chunks >> 2U;
      for (std::uint32_t blk = wid; blk < tile_blocks; blk += 4U) {
        const std::uint32_t b_off = blk * kPq2_0BlockBytes;
        const float dg0 = __half2float(
            __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem.w.g[g] + b_off)));
        const float dg1 = __half2float(
            __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem.w.g[g + 8U] + b_off)));
        const float du0 = __half2float(
            __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem.w.u[g] + b_off)));
        const float du1 = __half2float(
            __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem.w.u[g + 8U] + b_off)));
#pragma unroll
        for (std::uint32_t sub = 0U; sub < 4U; ++sub) {
          const std::uint32_t q_off = b_off + 2U + (sub * 8U);
          std::uint32_t gwlo0 = 0U, gwhi0 = 0U, gwlo1 = 0U, gwhi1 = 0U;
          LoadPq2CodesSmem(smem.w.g[g], q_off, gwlo0, gwhi0);
          LoadPq2CodesSmem(smem.w.g[g + 8U], q_off, gwlo1, gwhi1);
          const std::uint32_t af_g[4] = {(gwlo0 >> sh) & kPq2Mask, (gwlo1 >> sh) & kPq2Mask,
                                         (gwhi0 >> sh) & kPq2Mask, (gwhi1 >> sh) & kPq2Mask};
          std::uint32_t uwlo0 = 0U, uwhi0 = 0U, uwlo1 = 0U, uwhi1 = 0U;
          LoadPq2CodesSmem(smem.w.u[g], q_off, uwlo0, uwhi0);
          LoadPq2CodesSmem(smem.w.u[g + 8U], q_off, uwlo1, uwhi1);
          const std::uint32_t af_u[4] = {(uwlo0 >> sh) & kPq2Mask, (uwlo1 >> sh) & kPq2Mask,
                                         (uwhi0 >> sh) & kPq2Mask, (uwhi1 >> sh) & kPq2Mask};
          const std::uint32_t c = c_base + (blk * 4U) + sub;
#pragma unroll
          for (int bt = 0; bt < BatchTiles; ++bt) {
            const std::uint32_t t_base = static_cast<std::uint32_t>(bt) * 8U;
            const std::uint32_t tb = t_base + g;
            std::uint32_t bf[2] = {0U, 0U};
            if (tb < a.rows) {
              const std::uint64_t bc = ((static_cast<std::uint64_t>(tb) * chunks) + c) * 8U;
              bf[0] = qs32[bc + q];
              bf[1] = qs32[bc + q + 4U];
            }
            int dg_i[4];
            int du_i[4];
            MmaS8M16N8K32(dg_i, af_g, bf);
            MmaS8M16N8K32(du_i, af_u, bf);
            const std::uint32_t t0 = t_base + (2U * q);
            const std::uint32_t t1 = t0 + 1U;
            if (t0 < a.rows) {
              const uint2 m0 = d8_sum_in[(static_cast<std::uint64_t>(t0) * chunks) + c];
              const float d8_0 = __uint_as_float(m0.x);
              const int sq0 = static_cast<int>(m0.y);
              acc_g[0][bt][0] =
                  fmaf(dg0 * d8_0, static_cast<float>(dg_i[0] - sq0), acc_g[0][bt][0]);
              acc_g[0][bt][2] =
                  fmaf(dg1 * d8_0, static_cast<float>(dg_i[2] - sq0), acc_g[0][bt][2]);
              acc_u[0][bt][0] =
                  fmaf(du0 * d8_0, static_cast<float>(du_i[0] - sq0), acc_u[0][bt][0]);
              acc_u[0][bt][2] =
                  fmaf(du1 * d8_0, static_cast<float>(du_i[2] - sq0), acc_u[0][bt][2]);
            }
            if (t1 < a.rows) {
              const uint2 m1 = d8_sum_in[(static_cast<std::uint64_t>(t1) * chunks) + c];
              const float d8_1 = __uint_as_float(m1.x);
              const int sq1 = static_cast<int>(m1.y);
              acc_g[0][bt][1] =
                  fmaf(dg0 * d8_1, static_cast<float>(dg_i[1] - sq1), acc_g[0][bt][1]);
              acc_g[0][bt][3] =
                  fmaf(dg1 * d8_1, static_cast<float>(dg_i[3] - sq1), acc_g[0][bt][3]);
              acc_u[0][bt][1] =
                  fmaf(du0 * d8_1, static_cast<float>(du_i[1] - sq1), acc_u[0][bt][1]);
              acc_u[0][bt][3] =
                  fmaf(du1 * d8_1, static_cast<float>(du_i[3] - sq1), acc_u[0][bt][3]);
            }
          }
        }
      }
      c_base += tile_chunks;
      __syncthreads();
    }
  }
  for (std::uint32_t c = c_base + wid; c < chunks; c += 4U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kPq2_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((c & 3U) * 8U);
#pragma unroll
    for (int bt = 0; bt < BatchTiles; ++bt) {
      const std::uint32_t t_base = static_cast<std::uint32_t>(bt) * 8U;
      const std::uint32_t tb = t_base + g;
      std::uint32_t bf[2] = {0U, 0U};
      if (tb < a.rows) {
        const std::uint64_t bc = ((static_cast<std::uint64_t>(tb) * chunks) + c) * 8U;
        bf[0] = qs32[bc + q];
        bf[1] = qs32[bc + q + 4U];
      }
      const std::uint32_t t0 = t_base + (2U * q);
      const std::uint32_t t1 = t0 + 1U;
      float d8_0 = 0.0f;
      int sq0 = 0;
      if (t0 < a.rows) {
        const uint2 m0 = d8_sum_in[(static_cast<std::uint64_t>(t0) * chunks) + c];
        d8_0 = __uint_as_float(m0.x);
        sq0 = static_cast<int>(m0.y);
      }
      float d8_1 = 0.0f;
      int sq1 = 0;
      if (t1 < a.rows) {
        const uint2 m1 = d8_sum_in[(static_cast<std::uint64_t>(t1) * chunks) + c];
        d8_1 = __uint_as_float(m1.x);
        sq1 = static_cast<int>(m1.y);
      }
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        const std::uint32_t o0 =
            min(n0 + (static_cast<std::uint32_t>(m) * 16U) + g, a.outputs - 1U);
        const std::uint32_t o1 =
            min(n0 + (static_cast<std::uint32_t>(m) * 16U) + g + 8U, a.outputs - 1U);
        const std::uint8_t* gb0 =
            a.w.data + (static_cast<std::uint64_t>(a.first + o0) * a.w.row_bytes) + blk_off;
        const std::uint8_t* gb1 =
            a.w.data + (static_cast<std::uint64_t>(a.first + o1) * a.w.row_bytes) + blk_off;
        const float dg0 =
            __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb0))));
        const auto* gqs0 = reinterpret_cast<const std::uint16_t*>(gb0 + sub_off);
        const std::uint32_t gwlo0 = static_cast<std::uint32_t>(__ldg(gqs0 + 0)) |
                                    (static_cast<std::uint32_t>(__ldg(gqs0 + 1)) << 16U);
        const std::uint32_t gwhi0 = static_cast<std::uint32_t>(__ldg(gqs0 + 2)) |
                                    (static_cast<std::uint32_t>(__ldg(gqs0 + 3)) << 16U);
        const float dg1 =
            __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb1))));
        const auto* gqs1 = reinterpret_cast<const std::uint16_t*>(gb1 + sub_off);
        const std::uint32_t gwlo1 = static_cast<std::uint32_t>(__ldg(gqs1 + 0)) |
                                    (static_cast<std::uint32_t>(__ldg(gqs1 + 1)) << 16U);
        const std::uint32_t gwhi1 = static_cast<std::uint32_t>(__ldg(gqs1 + 2)) |
                                    (static_cast<std::uint32_t>(__ldg(gqs1 + 3)) << 16U);
        const std::uint32_t af_g[4] = {(gwlo0 >> sh) & kPq2Mask, (gwlo1 >> sh) & kPq2Mask,
                                       (gwhi0 >> sh) & kPq2Mask, (gwhi1 >> sh) & kPq2Mask};
        int dg_i[4];
        MmaS8M16N8K32(dg_i, af_g, bf);
        if (t0 < a.rows) {
          acc_g[m][bt][0] = fmaf(dg0 * d8_0, static_cast<float>(dg_i[0] - sq0), acc_g[m][bt][0]);
          acc_g[m][bt][2] = fmaf(dg1 * d8_0, static_cast<float>(dg_i[2] - sq0), acc_g[m][bt][2]);
        }
        if (t1 < a.rows) {
          acc_g[m][bt][1] = fmaf(dg0 * d8_1, static_cast<float>(dg_i[1] - sq1), acc_g[m][bt][1]);
          acc_g[m][bt][3] = fmaf(dg1 * d8_1, static_cast<float>(dg_i[3] - sq1), acc_g[m][bt][3]);
        }

        const std::uint8_t* ub0 =
            a.w2.data + (static_cast<std::uint64_t>(a.first2 + o0) * a.w2.row_bytes) + blk_off;
        const std::uint8_t* ub1 =
            a.w2.data + (static_cast<std::uint64_t>(a.first2 + o1) * a.w2.row_bytes) + blk_off;
        const float du0 =
            __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub0))));
        const auto* uqs0 = reinterpret_cast<const std::uint16_t*>(ub0 + sub_off);
        const std::uint32_t uwlo0 = static_cast<std::uint32_t>(__ldg(uqs0 + 0)) |
                                    (static_cast<std::uint32_t>(__ldg(uqs0 + 1)) << 16U);
        const std::uint32_t uwhi0 = static_cast<std::uint32_t>(__ldg(uqs0 + 2)) |
                                    (static_cast<std::uint32_t>(__ldg(uqs0 + 3)) << 16U);
        const float du1 =
            __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub1))));
        const auto* uqs1 = reinterpret_cast<const std::uint16_t*>(ub1 + sub_off);
        const std::uint32_t uwlo1 = static_cast<std::uint32_t>(__ldg(uqs1 + 0)) |
                                    (static_cast<std::uint32_t>(__ldg(uqs1 + 1)) << 16U);
        const std::uint32_t uwhi1 = static_cast<std::uint32_t>(__ldg(uqs1 + 2)) |
                                    (static_cast<std::uint32_t>(__ldg(uqs1 + 3)) << 16U);
        const std::uint32_t af_u[4] = {(uwlo0 >> sh) & kPq2Mask, (uwlo1 >> sh) & kPq2Mask,
                                       (uwhi0 >> sh) & kPq2Mask, (uwhi1 >> sh) & kPq2Mask};
        int du_i[4];
        MmaS8M16N8K32(du_i, af_u, bf);
        if (t0 < a.rows) {
          acc_u[m][bt][0] = fmaf(du0 * d8_0, static_cast<float>(du_i[0] - sq0), acc_u[m][bt][0]);
          acc_u[m][bt][2] = fmaf(du1 * d8_0, static_cast<float>(du_i[2] - sq0), acc_u[m][bt][2]);
        }
        if (t1 < a.rows) {
          acc_u[m][bt][1] = fmaf(du0 * d8_1, static_cast<float>(du_i[1] - sq1), acc_u[m][bt][1]);
          acc_u[m][bt][3] = fmaf(du1 * d8_1, static_cast<float>(du_i[3] - sq1), acc_u[m][bt][3]);
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < kMTiles; ++m) {
    const std::uint32_t r0 = (static_cast<std::uint32_t>(m) * 16U) + g;
    const std::uint32_t r1 = r0 + 8U;
#pragma unroll
    for (int bt = 0; bt < BatchTiles; ++bt) {
      const std::uint32_t t0 = (static_cast<std::uint32_t>(bt) * 8U) + (2U * q);
      smem.red.g[wid][r0][t0] = acc_g[m][bt][0];
      smem.red.g[wid][r0][t0 + 1U] = acc_g[m][bt][1];
      smem.red.g[wid][r1][t0] = acc_g[m][bt][2];
      smem.red.g[wid][r1][t0 + 1U] = acc_g[m][bt][3];
      smem.red.u[wid][r0][t0] = acc_u[m][bt][0];
      smem.red.u[wid][r0][t0 + 1U] = acc_u[m][bt][1];
      smem.red.u[wid][r1][t0] = acc_u[m][bt][2];
      smem.red.u[wid][r1][t0 + 1U] = acc_u[m][bt][3];
    }
  }
  __syncthreads();
  if (wid == 0U) {
#pragma unroll
    for (int m = 0; m < kMTiles; ++m) {
      const std::uint32_t r0 = (static_cast<std::uint32_t>(m) * 16U) + g;
      const std::uint32_t r1 = r0 + 8U;
      const std::uint32_t n_lo = n0 + r0;
      const std::uint32_t n_hi = n0 + r1;
      const float gsc0 = n_lo < a.outputs ? RowScale(a.w, a.first + n_lo) : 1.0f;
      const float usc0 = n_lo < a.outputs ? RowScale(a.w2, a.first2 + n_lo) : 1.0f;
      const float gsc1 = n_hi < a.outputs ? RowScale(a.w, a.first + n_hi) : 1.0f;
      const float usc1 = n_hi < a.outputs ? RowScale(a.w2, a.first2 + n_hi) : 1.0f;
#pragma unroll
      for (int bt = 0; bt < BatchTiles; ++bt) {
        const std::uint32_t t0 = (static_cast<std::uint32_t>(bt) * 8U) + (2U * q);
        const std::uint32_t t1 = t0 + 1U;
        if (t0 < a.rows) {
          if (n_lo < a.outputs) {
            const float gs = smem.red.g[0][r0][t0] + smem.red.g[1][r0][t0] + smem.red.g[2][r0][t0] +
                             smem.red.g[3][r0][t0];
            const float us = smem.red.u[0][r0][t0] + smem.red.u[1][r0][t0] + smem.red.u[2][r0][t0] +
                             smem.red.u[3][r0][t0];
            a.y[(static_cast<std::uint64_t>(t0) * a.y_stride) + n_lo] =
                Glu(a.glu, gs * gsc0, us * usc0, a.limit);
          }
          if (n_hi < a.outputs) {
            const float gs = smem.red.g[0][r1][t0] + smem.red.g[1][r1][t0] + smem.red.g[2][r1][t0] +
                             smem.red.g[3][r1][t0];
            const float us = smem.red.u[0][r1][t0] + smem.red.u[1][r1][t0] + smem.red.u[2][r1][t0] +
                             smem.red.u[3][r1][t0];
            a.y[(static_cast<std::uint64_t>(t0) * a.y_stride) + n_hi] =
                Glu(a.glu, gs * gsc1, us * usc1, a.limit);
          }
        }
        if (t1 < a.rows) {
          if (n_lo < a.outputs) {
            const float gs = smem.red.g[0][r0][t1] + smem.red.g[1][r0][t1] + smem.red.g[2][r0][t1] +
                             smem.red.g[3][r0][t1];
            const float us = smem.red.u[0][r0][t1] + smem.red.u[1][r0][t1] + smem.red.u[2][r0][t1] +
                             smem.red.u[3][r0][t1];
            a.y[(static_cast<std::uint64_t>(t1) * a.y_stride) + n_lo] =
                Glu(a.glu, gs * gsc0, us * usc0, a.limit);
          }
          if (n_hi < a.outputs) {
            const float gs = smem.red.g[0][r1][t1] + smem.red.g[1][r1][t1] + smem.red.g[2][r1][t1] +
                             smem.red.g[3][r1][t1];
            const float us = smem.red.u[0][r1][t1] + smem.red.u[1][r1][t1] + smem.red.u[2][r1][t1] +
                             smem.red.u[3][r1][t1];
            a.y[(static_cast<std::uint64_t>(t1) * a.y_stride) + n_hi] =
                Glu(a.glu, gs * gsc1, us * usc1, a.limit);
          }
        }
      }
    }
  }
}

// Zero-__syncthreads() multi-output-per-warp coalesced uint4 Q1_0 vector product for small
// batches (rows = 3..4, outputs > 128): 4 warps/CTA x Outs outputs/warp, 128-chunk full-warp
// burst (576 B/row = 36 uint4s) + 32-chunk coalesced remainder (zero scalar tail for all
// K % 1024 == 0). Shares each loaded Q8_1 activation across `Outs` outputs and each unpacked
// 1-bit mask across `Cols` batch rows.
template <int Cols, int Outs>
__global__ void __launch_bounds__(128)
    Q1_0VectorQ8WarpMultiKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  Q8PdlWait();
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t wid = threadIdx.x >> 5U;
  const std::uint32_t n0 = ((blockIdx.x * 4U) + wid) * static_cast<std::uint32_t>(Outs);
  if (n0 >= a.outputs) return;
  const std::uint32_t chunks = a.w.k >> 5U;
  std::uint32_t row[Outs];
  const std::uint8_t* row_ptr[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    row[o] = a.first + min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    row_ptr[o] = a.w.data + (static_cast<std::uint64_t>(row[o]) * a.w.row_bytes);
  }
  constexpr std::uint32_t kWarpBytes = 8U * kQ1_0BlockBytes;  // 144 B = 9 uint4s
  constexpr std::uint32_t kTileBytes = 4U * kWarpBytes;       // 576 B = 36 uint4s
  __shared__ alignas(16) std::uint8_t smem[4][Outs][kTileBytes];
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U);
  float acc[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) acc[o][t] = 0.0f;
  }
  const std::uint32_t b_off = (lane >> 2U) * kQ1_0BlockBytes;
  const std::uint32_t q_off = b_off + 2U + ((lane & 3U) * 4U);
  std::uint32_t c_base = 0U;
  if (aligned16) {
    for (; c_base + 128U <= chunks; c_base += 128U) {
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const auto* p128 = reinterpret_cast<const uint4*>(row_ptr[o] + off);
        auto* s128 = reinterpret_cast<uint4*>(smem[wid][o]);
        const uint4 v0 = __ldg(p128 + lane);
        uint4 v1{};
        if (lane < 4U) v1 = __ldg(p128 + 32U + lane);
        s128[lane] = v0;
        if (lane < 4U) s128[32U + lane] = v1;
      }
      __syncwarp();
#pragma unroll 1
      for (int u = 0; u < 4; ++u) {
        const std::uint32_t c = c_base + (static_cast<std::uint32_t>(u) * 32U) + lane;
        int4 a0[Cols];
        int4 a1[Cols];
        float d8[Cols];
        int sum_q[Cols];
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
            a0[t] = qs[tc * 2U];
            a1[t] = qs[(tc * 2U) + 1U];
            const uint2 meta = d8_sum_in[tc];
            d8[t] = __uint_as_float(meta.x);
            sum_q[t] = static_cast<int>(meta.y);
          }
        }
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          const std::uint8_t* sb = smem[wid][o] + (static_cast<std::uint32_t>(u) * kWarpBytes);
          const float d1 =
              __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sb + b_off)));
          const auto* qs16 = reinterpret_cast<const unsigned short*>(sb + q_off);
          const std::uint32_t q =
              static_cast<std::uint32_t>(qs16[0]) | (static_cast<std::uint32_t>(qs16[1]) << 16U);
          const int m0 = static_cast<int>((q >> 0U) & kByteOnes);
          const int m1 = static_cast<int>((q >> 1U) & kByteOnes);
          const int m2 = static_cast<int>((q >> 2U) & kByteOnes);
          const int m3 = static_cast<int>((q >> 3U) & kByteOnes);
          const int m4 = static_cast<int>((q >> 4U) & kByteOnes);
          const int m5 = static_cast<int>((q >> 5U) & kByteOnes);
          const int m6 = static_cast<int>((q >> 6U) & kByteOnes);
          const int m7 = static_cast<int>((q >> 7U) & kByteOnes);
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              const int dot =
                  Q1Dot32Unpacked(m0, m1, m2, m3, m4, m5, m6, m7, a0[t], a1[t], sum_q[t]);
              acc[o][t] = fmaf(d1 * d8[t], static_cast<float>(dot), acc[o][t]);
            }
          }
        }
      }
      __syncwarp();
    }
    for (; c_base + 32U <= chunks; c_base += 32U) {
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
      uint4 v[Outs];
      if (lane < 9U) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          v[o] = __ldg(reinterpret_cast<const uint4*>(row_ptr[o] + off) + lane);
        }
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          reinterpret_cast<uint4*>(smem[wid][o])[lane] = v[o];
        }
      }
      const std::uint32_t c = c_base + lane;
      int4 a0[Cols];
      int4 a1[Cols];
      float d8[Cols];
      int sum_q[Cols];
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          a0[t] = qs[tc * 2U];
          a1[t] = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          d8[t] = __uint_as_float(meta.x);
          sum_q[t] = static_cast<int>(meta.y);
        }
      }
      __syncwarp();
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint8_t* sb = smem[wid][o];
        const float d1 =
            __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sb + b_off)));
        const auto* qs16 = reinterpret_cast<const unsigned short*>(sb + q_off);
        const std::uint32_t q =
            static_cast<std::uint32_t>(qs16[0]) | (static_cast<std::uint32_t>(qs16[1]) << 16U);
        const int m0 = static_cast<int>((q >> 0U) & kByteOnes);
        const int m1 = static_cast<int>((q >> 1U) & kByteOnes);
        const int m2 = static_cast<int>((q >> 2U) & kByteOnes);
        const int m3 = static_cast<int>((q >> 3U) & kByteOnes);
        const int m4 = static_cast<int>((q >> 4U) & kByteOnes);
        const int m5 = static_cast<int>((q >> 5U) & kByteOnes);
        const int m6 = static_cast<int>((q >> 6U) & kByteOnes);
        const int m7 = static_cast<int>((q >> 7U) & kByteOnes);
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const int dot = Q1Dot32Unpacked(m0, m1, m2, m3, m4, m5, m6, m7, a0[t], a1[t], sum_q[t]);
            acc[o][t] = fmaf(d1 * d8[t], static_cast<float>(dot), acc[o][t]);
          }
        }
      }
      __syncwarp();
    }
  }
  for (std::uint32_t c = c_base + lane; c < chunks; c += 32U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kQ1_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((c & 3U) * 4U);
    int4 a0[Cols];
    int4 a1[Cols];
    float d8[Cols];
    int sum_q[Cols];
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
        a0[t] = qs[tc * 2U];
        a1[t] = qs[(tc * 2U) + 1U];
        const uint2 meta = d8_sum_in[tc];
        d8[t] = __uint_as_float(meta.x);
        sum_q[t] = static_cast<int>(meta.y);
      }
    }
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint8_t* b = row_ptr[o] + blk_off;
      const float d1 =
          __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
      const auto* qs16 = reinterpret_cast<const unsigned short*>(b + sub_off);
      const std::uint32_t q = static_cast<std::uint32_t>(__ldg(qs16)) |
                              (static_cast<std::uint32_t>(__ldg(qs16 + 1)) << 16U);
      const int m0 = static_cast<int>((q >> 0U) & kByteOnes);
      const int m1 = static_cast<int>((q >> 1U) & kByteOnes);
      const int m2 = static_cast<int>((q >> 2U) & kByteOnes);
      const int m3 = static_cast<int>((q >> 3U) & kByteOnes);
      const int m4 = static_cast<int>((q >> 4U) & kByteOnes);
      const int m5 = static_cast<int>((q >> 5U) & kByteOnes);
      const int m6 = static_cast<int>((q >> 6U) & kByteOnes);
      const int m7 = static_cast<int>((q >> 7U) & kByteOnes);
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const int dot = Q1Dot32Unpacked(m0, m1, m2, m3, m4, m5, m6, m7, a0[t], a1[t], sum_q[t]);
          acc[o][t] = fmaf(d1 * d8[t], static_cast<float>(dot), acc[o][t]);
        }
      }
    }
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const float scale = RowScale(a.w, row[o]);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float s = WarpSum(acc[o][t]);
        if (lane == 0U && n < a.outputs) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = s * scale;
        }
      }
    }
  }
}

// Zero-__syncthreads() 1-warp-per-output coalesced uint4 Q1_0 vector product (rows == 2,
// outputs > 128): 128-chunk full-warp burst + 32-chunk coalesced remainder + hoisted masks.
template <int Cols>
__global__ void __launch_bounds__(128)
    Q1_0VectorQ8WarpKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  Q8PdlWait();
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t wid = threadIdx.x >> 5U;
  const std::uint32_t n = (blockIdx.x * 4U) + wid;
  if (n >= a.outputs) return;
  const std::uint32_t chunks = a.w.k >> 5U;
  const std::uint32_t row = a.first + n;
  const std::uint8_t* row_ptr = a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes);
  constexpr std::uint32_t kWarpBytes = 8U * kQ1_0BlockBytes;  // 144 B = 9 uint4s
  constexpr std::uint32_t kTileBytes = 4U * kWarpBytes;       // 576 B = 36 uint4s
  __shared__ alignas(16) std::uint8_t smem[4][kTileBytes];
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U);
  float acc[Cols];
#pragma unroll
  for (int t = 0; t < Cols; ++t) acc[t] = 0.0f;
  const std::uint32_t b_off = (lane >> 2U) * kQ1_0BlockBytes;
  const std::uint32_t q_off = b_off + 2U + ((lane & 3U) * 4U);
  std::uint32_t c_base = 0U;
  if (aligned16) {
    auto* s128 = reinterpret_cast<uint4*>(smem[wid]);
    for (; c_base + 128U <= chunks; c_base += 128U) {
      const auto* p128 = reinterpret_cast<const uint4*>(
          row_ptr + (static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes));
      const uint4 v0 = __ldg(p128 + lane);
      uint4 v1{};
      if (lane < 4U) v1 = __ldg(p128 + 32U + lane);
      s128[lane] = v0;
      if (lane < 4U) s128[32U + lane] = v1;
      __syncwarp();
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const std::uint8_t* sb = smem[wid] + (static_cast<std::uint32_t>(u) * kWarpBytes);
        const float d1 =
            __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sb + b_off)));
        const auto* qs16 = reinterpret_cast<const unsigned short*>(sb + q_off);
        const std::uint32_t q =
            static_cast<std::uint32_t>(qs16[0]) | (static_cast<std::uint32_t>(qs16[1]) << 16U);
        const int m0 = static_cast<int>((q >> 0U) & kByteOnes);
        const int m1 = static_cast<int>((q >> 1U) & kByteOnes);
        const int m2 = static_cast<int>((q >> 2U) & kByteOnes);
        const int m3 = static_cast<int>((q >> 3U) & kByteOnes);
        const int m4 = static_cast<int>((q >> 4U) & kByteOnes);
        const int m5 = static_cast<int>((q >> 5U) & kByteOnes);
        const int m6 = static_cast<int>((q >> 6U) & kByteOnes);
        const int m7 = static_cast<int>((q >> 7U) & kByteOnes);
        const std::uint32_t c = c_base + (static_cast<std::uint32_t>(u) * 32U) + lane;
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
            const int4 q0 = qs[tc * 2U];
            const int4 q1 = qs[(tc * 2U) + 1U];
            const uint2 meta = d8_sum_in[tc];
            const int dot =
                Q1Dot32Unpacked(m0, m1, m2, m3, m4, m5, m6, m7, q0, q1, static_cast<int>(meta.y));
            acc[t] = fmaf(d1 * __uint_as_float(meta.x), static_cast<float>(dot), acc[t]);
          }
        }
      }
      __syncwarp();
    }
    for (; c_base + 32U <= chunks; c_base += 32U) {
      const auto* p128 = reinterpret_cast<const uint4*>(
          row_ptr + (static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes));
      if (lane < 9U) s128[lane] = __ldg(p128 + lane);
      __syncwarp();
      const std::uint8_t* sb = smem[wid];
      const float d1 =
          __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sb + b_off)));
      const auto* qs16 = reinterpret_cast<const unsigned short*>(sb + q_off);
      const std::uint32_t q =
          static_cast<std::uint32_t>(qs16[0]) | (static_cast<std::uint32_t>(qs16[1]) << 16U);
      const int m0 = static_cast<int>((q >> 0U) & kByteOnes);
      const int m1 = static_cast<int>((q >> 1U) & kByteOnes);
      const int m2 = static_cast<int>((q >> 2U) & kByteOnes);
      const int m3 = static_cast<int>((q >> 3U) & kByteOnes);
      const int m4 = static_cast<int>((q >> 4U) & kByteOnes);
      const int m5 = static_cast<int>((q >> 5U) & kByteOnes);
      const int m6 = static_cast<int>((q >> 6U) & kByteOnes);
      const int m7 = static_cast<int>((q >> 7U) & kByteOnes);
      const std::uint32_t c = c_base + lane;
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          const int4 q0 = qs[tc * 2U];
          const int4 q1 = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          const int dot =
              Q1Dot32Unpacked(m0, m1, m2, m3, m4, m5, m6, m7, q0, q1, static_cast<int>(meta.y));
          acc[t] = fmaf(d1 * __uint_as_float(meta.x), static_cast<float>(dot), acc[t]);
        }
      }
      __syncwarp();
    }
  }
  for (std::uint32_t c = c_base + lane; c < chunks; c += 32U) {
    const std::uint8_t* b = row_ptr + (static_cast<std::uint64_t>(c >> 2U) * kQ1_0BlockBytes);
    const float d1 =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
    const auto* qs16 = reinterpret_cast<const unsigned short*>(b + 2U + ((c & 3U) * 4U));
    const std::uint32_t q = static_cast<std::uint32_t>(__ldg(qs16)) |
                            (static_cast<std::uint32_t>(__ldg(qs16 + 1)) << 16U);
    const int m0 = static_cast<int>((q >> 0U) & kByteOnes);
    const int m1 = static_cast<int>((q >> 1U) & kByteOnes);
    const int m2 = static_cast<int>((q >> 2U) & kByteOnes);
    const int m3 = static_cast<int>((q >> 3U) & kByteOnes);
    const int m4 = static_cast<int>((q >> 4U) & kByteOnes);
    const int m5 = static_cast<int>((q >> 5U) & kByteOnes);
    const int m6 = static_cast<int>((q >> 6U) & kByteOnes);
    const int m7 = static_cast<int>((q >> 7U) & kByteOnes);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
        const int4 q0 = qs[tc * 2U];
        const int4 q1 = qs[(tc * 2U) + 1U];
        const uint2 meta = d8_sum_in[tc];
        const int dot =
            Q1Dot32Unpacked(m0, m1, m2, m3, m4, m5, m6, m7, q0, q1, static_cast<int>(meta.y));
        acc[t] = fmaf(d1 * __uint_as_float(meta.x), static_cast<float>(dot), acc[t]);
      }
    }
  }
  const float scale = RowScale(a.w, row);
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    if (static_cast<std::uint32_t>(t) < a.rows) {
      const float s = WarpSum(acc[t]);
      if (lane == 0U) a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = s * scale;
    }
  }
}

// Zero-__syncthreads() 1-warp-per-output coalesced uint4 Q1_0 fused GLU product (rows = 2..4,
// outputs > 128): 128-chunk full-warp burst + 32-chunk coalesced remainder (zero scalar tail
// for all K % 1024 == 0) with low register pressure (REG <= 56) for high GB10 occupancy.
template <int Cols>
__global__ void __launch_bounds__(128)
    Q1_0VectorGluQ8WarpKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  Q8PdlWait();
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t wid = threadIdx.x >> 5U;
  const std::uint32_t n = (blockIdx.x * 4U) + wid;
  if (n >= a.outputs) return;
  const std::uint32_t chunks = a.w.k >> 5U;
  const std::uint32_t grow = a.first + n;
  const std::uint32_t urow = a.first2 + n;
  const std::uint8_t* gp = a.w.data + (static_cast<std::uint64_t>(grow) * a.w.row_bytes);
  const std::uint8_t* up = a.w2.data + (static_cast<std::uint64_t>(urow) * a.w2.row_bytes);
  constexpr std::uint32_t kWarpBytes = 8U * kQ1_0BlockBytes;
  constexpr std::uint32_t kTileBytes = 4U * kWarpBytes;
  __shared__ alignas(16) std::uint8_t smem[4][2][kTileBytes];
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(a.w2.data) & 15U) == 0U) && ((a.w2.row_bytes & 15U) == 0U);
  float g[Cols];
  float u[Cols];
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    g[t] = 0.0f;
    u[t] = 0.0f;
  }
  const std::uint32_t b_off = (lane >> 2U) * kQ1_0BlockBytes;
  const std::uint32_t q_off = b_off + 2U + ((lane & 3U) * 4U);
  std::uint32_t c_base = 0U;
  if (aligned16) {
    auto* gs128 = reinterpret_cast<uint4*>(smem[wid][0]);
    auto* us128 = reinterpret_cast<uint4*>(smem[wid][1]);
    for (; c_base + 128U <= chunks; c_base += 128U) {
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
      const auto* gp128 = reinterpret_cast<const uint4*>(gp + off);
      const auto* up128 = reinterpret_cast<const uint4*>(up + off);
      const uint4 gv0 = __ldg(gp128 + lane);
      const uint4 uv0 = __ldg(up128 + lane);
      uint4 gv1{};
      uint4 uv1{};
      if (lane < 4U) {
        gv1 = __ldg(gp128 + 32U + lane);
        uv1 = __ldg(up128 + 32U + lane);
      }
      gs128[lane] = gv0;
      us128[lane] = uv0;
      if (lane < 4U) {
        gs128[32U + lane] = gv1;
        us128[32U + lane] = uv1;
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const std::uint8_t* gb = smem[wid][0] + (static_cast<std::uint32_t>(i) * kWarpBytes);
        const std::uint8_t* ub = smem[wid][1] + (static_cast<std::uint32_t>(i) * kWarpBytes);
        const float dg =
            __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(gb + b_off)));
        const auto* gqs = reinterpret_cast<const unsigned short*>(gb + q_off);
        const std::uint32_t gq =
            static_cast<std::uint32_t>(gqs[0]) | (static_cast<std::uint32_t>(gqs[1]) << 16U);
        const float du =
            __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(ub + b_off)));
        const auto* uqs = reinterpret_cast<const unsigned short*>(ub + q_off);
        const std::uint32_t uq =
            static_cast<std::uint32_t>(uqs[0]) | (static_cast<std::uint32_t>(uqs[1]) << 16U);
        const std::uint32_t c = c_base + (static_cast<std::uint32_t>(i) * 32U) + lane;
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
            const int4 q0 = qs[tc * 2U];
            const int4 q1 = qs[(tc * 2U) + 1U];
            const uint2 meta = d8_sum_in[tc];
            const float d8 = __uint_as_float(meta.x);
            const int sum_q = static_cast<int>(meta.y);
            g[t] = fmaf(dg * d8, static_cast<float>(Q1Dot32(gq, q0, q1, sum_q)), g[t]);
            u[t] = fmaf(du * d8, static_cast<float>(Q1Dot32(uq, q0, q1, sum_q)), u[t]);
          }
        }
      }
      __syncwarp();
    }
    for (; c_base + 32U <= chunks; c_base += 32U) {
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
      const auto* gp128 = reinterpret_cast<const uint4*>(gp + off);
      const auto* up128 = reinterpret_cast<const uint4*>(up + off);
      if (lane < 9U) {
        gs128[lane] = __ldg(gp128 + lane);
      } else if (lane < 18U) {
        us128[lane - 9U] = __ldg(up128 + (lane - 9U));
      }
      __syncwarp();
      const std::uint8_t* gb = smem[wid][0];
      const std::uint8_t* ub = smem[wid][1];
      const float dg =
          __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(gb + b_off)));
      const auto* gqs = reinterpret_cast<const unsigned short*>(gb + q_off);
      const std::uint32_t gq =
          static_cast<std::uint32_t>(gqs[0]) | (static_cast<std::uint32_t>(gqs[1]) << 16U);
      const float du =
          __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(ub + b_off)));
      const auto* uqs = reinterpret_cast<const unsigned short*>(ub + q_off);
      const std::uint32_t uq =
          static_cast<std::uint32_t>(uqs[0]) | (static_cast<std::uint32_t>(uqs[1]) << 16U);
      const std::uint32_t c = c_base + lane;
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          const int4 q0 = qs[tc * 2U];
          const int4 q1 = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          const float d8 = __uint_as_float(meta.x);
          const int sum_q = static_cast<int>(meta.y);
          g[t] = fmaf(dg * d8, static_cast<float>(Q1Dot32(gq, q0, q1, sum_q)), g[t]);
          u[t] = fmaf(du * d8, static_cast<float>(Q1Dot32(uq, q0, q1, sum_q)), u[t]);
        }
      }
      __syncwarp();
    }
  }
  for (std::uint32_t c = c_base + lane; c < chunks; c += 32U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kQ1_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((c & 3U) * 4U);
    const std::uint8_t* gb = gp + blk_off;
    const float dg =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb))));
    const auto* gqs = reinterpret_cast<const unsigned short*>(gb + sub_off);
    const std::uint32_t gq = static_cast<std::uint32_t>(__ldg(gqs)) |
                             (static_cast<std::uint32_t>(__ldg(gqs + 1)) << 16U);
    const std::uint8_t* ub = up + blk_off;
    const float du =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub))));
    const auto* uqs = reinterpret_cast<const unsigned short*>(ub + sub_off);
    const std::uint32_t uq = static_cast<std::uint32_t>(__ldg(uqs)) |
                             (static_cast<std::uint32_t>(__ldg(uqs + 1)) << 16U);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
        const int4 q0 = qs[tc * 2U];
        const int4 q1 = qs[(tc * 2U) + 1U];
        const uint2 meta = d8_sum_in[tc];
        const float d8 = __uint_as_float(meta.x);
        const int sum_q = static_cast<int>(meta.y);
        g[t] = fmaf(dg * d8, static_cast<float>(Q1Dot32(gq, q0, q1, sum_q)), g[t]);
        u[t] = fmaf(du * d8, static_cast<float>(Q1Dot32(uq, q0, q1, sum_q)), u[t]);
      }
    }
  }
  const float gscale = RowScale(a.w, grow);
  const float uscale = RowScale(a.w2, urow);
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    if (static_cast<std::uint32_t>(t) < a.rows) {
      const float gs = WarpSum(g[t]);
      const float us = WarpSum(u[t]);
      if (lane == 0U) {
        a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] =
            Glu(a.glu, gs * gscale, us * uscale, a.limit);
      }
    }
  }
}

// Zero-__syncthreads() multi-output-per-warp coalesced uint4 PQ2_0 vector product for small
// batches (rows = 3..4, outputs > 128): 4 warps/CTA x Outs outputs/warp, 64-chunk full-warp
// burst (544 B/row = 34 uint4s) + 32-chunk coalesced remainder (zero scalar tail for all
// K % 1024 == 0).
template <int Cols, int Outs>
__global__ void __launch_bounds__(128)
    Pq2_0VectorQ8WarpMultiKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  Q8PdlWait();
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t wid = threadIdx.x >> 5U;
  const std::uint32_t n0 = ((blockIdx.x * 4U) + wid) * static_cast<std::uint32_t>(Outs);
  if (n0 >= a.outputs) return;
  const std::uint32_t chunks = a.w.k >> 5U;
  std::uint32_t row[Outs];
  const std::uint8_t* row_ptr[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    row[o] = a.first + min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    row_ptr[o] = a.w.data + (static_cast<std::uint64_t>(row[o]) * a.w.row_bytes);
  }
  constexpr std::uint32_t kWarpBytes = 8U * kPq2_0BlockBytes;  // 272 B = 17 uint4s
  constexpr std::uint32_t kTileBytes = 2U * kWarpBytes;        // 544 B = 34 uint4s
  __shared__ alignas(16) std::uint8_t smem[4][Outs][kTileBytes];
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U);
  float acc[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) acc[o][t] = 0.0f;
  }
  const std::uint32_t b_off = (lane >> 2U) * kPq2_0BlockBytes;
  const std::uint32_t q_off = b_off + 2U + ((lane & 3U) * 8U);
  std::uint32_t c_base = 0U;
  if (aligned16) {
    for (; c_base + 64U <= chunks; c_base += 64U) {
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const auto* p128 = reinterpret_cast<const uint4*>(row_ptr[o] + off);
        auto* s128 = reinterpret_cast<uint4*>(smem[wid][o]);
        const uint4 v0 = __ldg(p128 + lane);
        uint4 v1{};
        if (lane < 2U) v1 = __ldg(p128 + 32U + lane);
        s128[lane] = v0;
        if (lane < 2U) s128[32U + lane] = v1;
      }
      __syncwarp();
#pragma unroll 1
      for (int u = 0; u < 2; ++u) {
        const std::uint32_t c = c_base + (static_cast<std::uint32_t>(u) * 32U) + lane;
        int4 a0[Cols];
        int4 a1[Cols];
        float d8[Cols];
        int sum_q[Cols];
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
            a0[t] = qs[tc * 2U];
            a1[t] = qs[(tc * 2U) + 1U];
            const uint2 meta = d8_sum_in[tc];
            d8[t] = __uint_as_float(meta.x);
            sum_q[t] = static_cast<int>(meta.y);
          }
        }
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          const std::uint8_t* sb = smem[wid][o] + (static_cast<std::uint32_t>(u) * kWarpBytes);
          const float d2 =
              __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sb + b_off)));
          std::uint32_t wlo = 0U;
          std::uint32_t whi = 0U;
          LoadPq2CodesSmem(sb, q_off, wlo, whi);
          const int tw0 = static_cast<int>(wlo & kPq2Mask);
          const int tw1 = static_cast<int>((wlo >> 2U) & kPq2Mask);
          const int tw2 = static_cast<int>((wlo >> 4U) & kPq2Mask);
          const int tw3 = static_cast<int>((wlo >> 6U) & kPq2Mask);
          const int tw4 = static_cast<int>(whi & kPq2Mask);
          const int tw5 = static_cast<int>((whi >> 2U) & kPq2Mask);
          const int tw6 = static_cast<int>((whi >> 4U) & kPq2Mask);
          const int tw7 = static_cast<int>((whi >> 6U) & kPq2Mask);
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              const int dot =
                  Pq2Dot32Unpacked(tw0, tw1, tw2, tw3, tw4, tw5, tw6, tw7, a0[t], a1[t], sum_q[t]);
              acc[o][t] = fmaf(d2 * d8[t], static_cast<float>(dot), acc[o][t]);
            }
          }
        }
      }
      __syncwarp();
    }
    if (c_base + 32U <= chunks) {
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
      uint4 v[Outs];
      if (lane < 17U) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          v[o] = __ldg(reinterpret_cast<const uint4*>(row_ptr[o] + off) + lane);
        }
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          reinterpret_cast<uint4*>(smem[wid][o])[lane] = v[o];
        }
      }
      const std::uint32_t c = c_base + lane;
      int4 a0[Cols];
      int4 a1[Cols];
      float d8[Cols];
      int sum_q[Cols];
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          a0[t] = qs[tc * 2U];
          a1[t] = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          d8[t] = __uint_as_float(meta.x);
          sum_q[t] = static_cast<int>(meta.y);
        }
      }
      __syncwarp();
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint8_t* sb = smem[wid][o];
        const float d2 =
            __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sb + b_off)));
        std::uint32_t wlo = 0U;
        std::uint32_t whi = 0U;
        LoadPq2CodesSmem(sb, q_off, wlo, whi);
        const int tw0 = static_cast<int>(wlo & kPq2Mask);
        const int tw1 = static_cast<int>((wlo >> 2U) & kPq2Mask);
        const int tw2 = static_cast<int>((wlo >> 4U) & kPq2Mask);
        const int tw3 = static_cast<int>((wlo >> 6U) & kPq2Mask);
        const int tw4 = static_cast<int>(whi & kPq2Mask);
        const int tw5 = static_cast<int>((whi >> 2U) & kPq2Mask);
        const int tw6 = static_cast<int>((whi >> 4U) & kPq2Mask);
        const int tw7 = static_cast<int>((whi >> 6U) & kPq2Mask);
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const int dot =
                Pq2Dot32Unpacked(tw0, tw1, tw2, tw3, tw4, tw5, tw6, tw7, a0[t], a1[t], sum_q[t]);
            acc[o][t] = fmaf(d2 * d8[t], static_cast<float>(dot), acc[o][t]);
          }
        }
      }
      c_base += 32U;
      __syncwarp();
    }
  }
  for (std::uint32_t c = c_base + lane; c < chunks; c += 32U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kPq2_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((c & 3U) * 8U);
    int4 a0[Cols];
    int4 a1[Cols];
    float d8[Cols];
    int sum_q[Cols];
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
        a0[t] = qs[tc * 2U];
        a1[t] = qs[(tc * 2U) + 1U];
        const uint2 meta = d8_sum_in[tc];
        d8[t] = __uint_as_float(meta.x);
        sum_q[t] = static_cast<int>(meta.y);
      }
    }
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint8_t* b = row_ptr[o] + blk_off;
      const float d2 =
          __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
      const auto* qs16 = reinterpret_cast<const std::uint16_t*>(b + sub_off);
      const std::uint32_t wlo = static_cast<std::uint32_t>(__ldg(qs16 + 0)) |
                                (static_cast<std::uint32_t>(__ldg(qs16 + 1)) << 16U);
      const std::uint32_t whi = static_cast<std::uint32_t>(__ldg(qs16 + 2)) |
                                (static_cast<std::uint32_t>(__ldg(qs16 + 3)) << 16U);
      const int tw0 = static_cast<int>(wlo & kPq2Mask);
      const int tw1 = static_cast<int>((wlo >> 2U) & kPq2Mask);
      const int tw2 = static_cast<int>((wlo >> 4U) & kPq2Mask);
      const int tw3 = static_cast<int>((wlo >> 6U) & kPq2Mask);
      const int tw4 = static_cast<int>(whi & kPq2Mask);
      const int tw5 = static_cast<int>((whi >> 2U) & kPq2Mask);
      const int tw6 = static_cast<int>((whi >> 4U) & kPq2Mask);
      const int tw7 = static_cast<int>((whi >> 6U) & kPq2Mask);
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const int dot =
              Pq2Dot32Unpacked(tw0, tw1, tw2, tw3, tw4, tw5, tw6, tw7, a0[t], a1[t], sum_q[t]);
          acc[o][t] = fmaf(d2 * d8[t], static_cast<float>(dot), acc[o][t]);
        }
      }
    }
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const float scale = RowScale(a.w, row[o]);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float s = WarpSum(acc[o][t]);
        if (lane == 0U && n < a.outputs) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = s * scale;
        }
      }
    }
  }
}

// Zero-__syncthreads() 1-warp-per-output coalesced uint4 PQ2_0 vector product (rows == 2, or
// rows = 3..4 with K > 8192): 8 warps/CTA, 64-chunk full-warp burst + 32-chunk coalesced tail.
template <int Cols>
__global__ void __launch_bounds__(256)
    Pq2_0VectorQ8WarpKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  Q8PdlWait();
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t wid = threadIdx.x >> 5U;
  const std::uint32_t n = (blockIdx.x * 8U) + wid;
  if (n >= a.outputs) return;
  const std::uint32_t chunks = a.w.k >> 5U;
  const std::uint32_t row = a.first + n;
  const std::uint8_t* row_ptr = a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes);
  constexpr std::uint32_t kWarpBytes = 8U * kPq2_0BlockBytes;  // 272 B = 17 uint4s
  constexpr std::uint32_t kTileBytes = 2U * kWarpBytes;        // 544 B = 34 uint4s
  __shared__ alignas(16) std::uint8_t smem[8][kTileBytes];
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U);
  float acc[Cols];
#pragma unroll
  for (int t = 0; t < Cols; ++t) acc[t] = 0.0f;
  const std::uint32_t b_off = (lane >> 2U) * kPq2_0BlockBytes;
  const std::uint32_t q_off = b_off + 2U + ((lane & 3U) * 8U);
  std::uint32_t c_base = 0U;
  if (aligned16) {
    auto* s128 = reinterpret_cast<uint4*>(smem[wid]);
    for (; c_base + 64U <= chunks; c_base += 64U) {
      const auto* p128 = reinterpret_cast<const uint4*>(
          row_ptr + (static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes));
      const uint4 v0 = __ldg(p128 + lane);
      uint4 v1{};
      if (lane < 2U) v1 = __ldg(p128 + 32U + lane);
      s128[lane] = v0;
      if (lane < 2U) s128[32U + lane] = v1;
      __syncwarp();
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const std::uint8_t* sb = smem[wid] + (static_cast<std::uint32_t>(u) * kWarpBytes);
        const float d2 =
            __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sb + b_off)));
        std::uint32_t wlo = 0U;
        std::uint32_t whi = 0U;
        LoadPq2CodesSmem(sb, q_off, wlo, whi);
        const int tw0 = static_cast<int>(wlo & kPq2Mask);
        const int tw1 = static_cast<int>((wlo >> 2U) & kPq2Mask);
        const int tw2 = static_cast<int>((wlo >> 4U) & kPq2Mask);
        const int tw3 = static_cast<int>((wlo >> 6U) & kPq2Mask);
        const int tw4 = static_cast<int>(whi & kPq2Mask);
        const int tw5 = static_cast<int>((whi >> 2U) & kPq2Mask);
        const int tw6 = static_cast<int>((whi >> 4U) & kPq2Mask);
        const int tw7 = static_cast<int>((whi >> 6U) & kPq2Mask);
        const std::uint32_t c = c_base + (static_cast<std::uint32_t>(u) * 32U) + lane;
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
            const int4 q0 = qs[tc * 2U];
            const int4 q1 = qs[(tc * 2U) + 1U];
            const uint2 meta = d8_sum_in[tc];
            const int dot = Pq2Dot32Unpacked(tw0, tw1, tw2, tw3, tw4, tw5, tw6, tw7, q0, q1,
                                             static_cast<int>(meta.y));
            acc[t] = fmaf(d2 * __uint_as_float(meta.x), static_cast<float>(dot), acc[t]);
          }
        }
      }
      __syncwarp();
    }
    if (c_base + 32U <= chunks) {
      const auto* p128 = reinterpret_cast<const uint4*>(
          row_ptr + (static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes));
      if (lane < 17U) s128[lane] = __ldg(p128 + lane);
      __syncwarp();
      const std::uint8_t* sb = smem[wid];
      const float d2 =
          __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sb + b_off)));
      std::uint32_t wlo = 0U;
      std::uint32_t whi = 0U;
      LoadPq2CodesSmem(sb, q_off, wlo, whi);
      const int tw0 = static_cast<int>(wlo & kPq2Mask);
      const int tw1 = static_cast<int>((wlo >> 2U) & kPq2Mask);
      const int tw2 = static_cast<int>((wlo >> 4U) & kPq2Mask);
      const int tw3 = static_cast<int>((wlo >> 6U) & kPq2Mask);
      const int tw4 = static_cast<int>(whi & kPq2Mask);
      const int tw5 = static_cast<int>((whi >> 2U) & kPq2Mask);
      const int tw6 = static_cast<int>((whi >> 4U) & kPq2Mask);
      const int tw7 = static_cast<int>((whi >> 6U) & kPq2Mask);
      const std::uint32_t c = c_base + lane;
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          const int4 q0 = qs[tc * 2U];
          const int4 q1 = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          const int dot = Pq2Dot32Unpacked(tw0, tw1, tw2, tw3, tw4, tw5, tw6, tw7, q0, q1,
                                           static_cast<int>(meta.y));
          acc[t] = fmaf(d2 * __uint_as_float(meta.x), static_cast<float>(dot), acc[t]);
        }
      }
      c_base += 32U;
    }
  }
  for (std::uint32_t c = c_base + lane; c < chunks; c += 32U) {
    const std::uint8_t* b = row_ptr + (static_cast<std::uint64_t>(c >> 2U) * kPq2_0BlockBytes);
    const float d2 =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
    const auto* qs16 = reinterpret_cast<const std::uint16_t*>(b + 2U + ((c & 3U) * 8U));
    const std::uint32_t wlo = static_cast<std::uint32_t>(__ldg(qs16 + 0)) |
                              (static_cast<std::uint32_t>(__ldg(qs16 + 1)) << 16U);
    const std::uint32_t whi = static_cast<std::uint32_t>(__ldg(qs16 + 2)) |
                              (static_cast<std::uint32_t>(__ldg(qs16 + 3)) << 16U);
    const int tw0 = static_cast<int>(wlo & kPq2Mask);
    const int tw1 = static_cast<int>((wlo >> 2U) & kPq2Mask);
    const int tw2 = static_cast<int>((wlo >> 4U) & kPq2Mask);
    const int tw3 = static_cast<int>((wlo >> 6U) & kPq2Mask);
    const int tw4 = static_cast<int>(whi & kPq2Mask);
    const int tw5 = static_cast<int>((whi >> 2U) & kPq2Mask);
    const int tw6 = static_cast<int>((whi >> 4U) & kPq2Mask);
    const int tw7 = static_cast<int>((whi >> 6U) & kPq2Mask);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
        const int4 q0 = qs[tc * 2U];
        const int4 q1 = qs[(tc * 2U) + 1U];
        const uint2 meta = d8_sum_in[tc];
        const int dot = Pq2Dot32Unpacked(tw0, tw1, tw2, tw3, tw4, tw5, tw6, tw7, q0, q1,
                                         static_cast<int>(meta.y));
        acc[t] = fmaf(d2 * __uint_as_float(meta.x), static_cast<float>(dot), acc[t]);
      }
    }
  }
  const float scale = RowScale(a.w, row);
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    if (static_cast<std::uint32_t>(t) < a.rows) {
      const float s = WarpSum(acc[t]);
      if (lane == 0U) a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = s * scale;
    }
  }
}

// Zero-__syncthreads() 1-warp-per-output coalesced uint4 PQ2_0 fused GLU product (rows = 1..4):
// 64-chunk full-warp burst + 32-chunk coalesced remainder, low register pressure.
template <int Cols, int Warps = 4>
__global__ void __launch_bounds__(Warps * 32)
    Pq2_0VectorGluQ8WarpKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  Q8PdlWait();
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t wid = threadIdx.x >> 5U;
  const std::uint32_t n = (blockIdx.x * static_cast<std::uint32_t>(Warps)) + wid;
  if (n >= a.outputs) return;
  const std::uint32_t chunks = a.w.k >> 5U;
  const std::uint32_t grow = a.first + n;
  const std::uint32_t urow = a.first2 + n;
  const std::uint8_t* gp = a.w.data + (static_cast<std::uint64_t>(grow) * a.w.row_bytes);
  const std::uint8_t* up = a.w2.data + (static_cast<std::uint64_t>(urow) * a.w2.row_bytes);
  constexpr std::uint32_t kWarpBytes = 8U * kPq2_0BlockBytes;
  constexpr std::uint32_t kTileBytes = 2U * kWarpBytes;
  __shared__ alignas(16) std::uint8_t smem[Warps][2][kTileBytes];
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(a.w2.data) & 15U) == 0U) && ((a.w2.row_bytes & 15U) == 0U);
  float g[Cols];
  float u[Cols];
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    g[t] = 0.0f;
    u[t] = 0.0f;
  }
  const std::uint32_t b_off = (lane >> 2U) * kPq2_0BlockBytes;
  const std::uint32_t q_off = b_off + 2U + ((lane & 3U) * 8U);
  std::uint32_t c_base = 0U;
  if (aligned16) {
    auto* gs128 = reinterpret_cast<uint4*>(smem[wid][0]);
    auto* us128 = reinterpret_cast<uint4*>(smem[wid][1]);
    for (; c_base + 64U <= chunks; c_base += 64U) {
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
      const auto* gp128 = reinterpret_cast<const uint4*>(gp + off);
      const auto* up128 = reinterpret_cast<const uint4*>(up + off);
      const uint4 gv0 = __ldg(gp128 + lane);
      const uint4 uv0 = __ldg(up128 + lane);
      uint4 gv1{};
      uint4 uv1{};
      if (lane < 2U) {
        gv1 = __ldg(gp128 + 32U + lane);
        uv1 = __ldg(up128 + 32U + lane);
      }
      gs128[lane] = gv0;
      us128[lane] = uv0;
      if (lane < 2U) {
        gs128[32U + lane] = gv1;
        us128[32U + lane] = uv1;
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const std::uint8_t* gb = smem[wid][0] + (static_cast<std::uint32_t>(i) * kWarpBytes);
        const std::uint8_t* ub = smem[wid][1] + (static_cast<std::uint32_t>(i) * kWarpBytes);
        const float dg =
            __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(gb + b_off)));
        std::uint32_t gwlo = 0U, gwhi = 0U;
        LoadPq2CodesSmem(gb, q_off, gwlo, gwhi);
        const float du =
            __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(ub + b_off)));
        std::uint32_t uwlo = 0U, uwhi = 0U;
        LoadPq2CodesSmem(ub, q_off, uwlo, uwhi);
        const std::uint32_t c = c_base + (static_cast<std::uint32_t>(i) * 32U) + lane;
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
            const int4 q0 = qs[tc * 2U];
            const int4 q1 = qs[(tc * 2U) + 1U];
            const uint2 meta = d8_sum_in[tc];
            const float d8 = __uint_as_float(meta.x);
            const int sum_q = static_cast<int>(meta.y);
            g[t] = fmaf(dg * d8, static_cast<float>(Pq2Dot32(gwlo, gwhi, q0, q1, sum_q)), g[t]);
            u[t] = fmaf(du * d8, static_cast<float>(Pq2Dot32(uwlo, uwhi, q0, q1, sum_q)), u[t]);
          }
        }
      }
      __syncwarp();
    }
    if (c_base + 32U <= chunks) {
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
      const auto* gp128 = reinterpret_cast<const uint4*>(gp + off);
      const auto* up128 = reinterpret_cast<const uint4*>(up + off);
      if (lane < 17U) {
        gs128[lane] = __ldg(gp128 + lane);
        us128[lane] = __ldg(up128 + lane);
      }
      __syncwarp();
      const std::uint8_t* gb = smem[wid][0];
      const std::uint8_t* ub = smem[wid][1];
      const float dg =
          __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(gb + b_off)));
      std::uint32_t gwlo = 0U, gwhi = 0U;
      LoadPq2CodesSmem(gb, q_off, gwlo, gwhi);
      const float du =
          __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(ub + b_off)));
      std::uint32_t uwlo = 0U, uwhi = 0U;
      LoadPq2CodesSmem(ub, q_off, uwlo, uwhi);
      const std::uint32_t c = c_base + lane;
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          const int4 q0 = qs[tc * 2U];
          const int4 q1 = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          const float d8 = __uint_as_float(meta.x);
          const int sum_q = static_cast<int>(meta.y);
          g[t] = fmaf(dg * d8, static_cast<float>(Pq2Dot32(gwlo, gwhi, q0, q1, sum_q)), g[t]);
          u[t] = fmaf(du * d8, static_cast<float>(Pq2Dot32(uwlo, uwhi, q0, q1, sum_q)), u[t]);
        }
      }
      c_base += 32U;
    }
  }
  for (std::uint32_t c = c_base + lane; c < chunks; c += 32U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kPq2_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((c & 3U) * 8U);
    const std::uint8_t* gb = gp + blk_off;
    const float dg =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb))));
    const auto* gqs = reinterpret_cast<const std::uint16_t*>(gb + sub_off);
    const std::uint32_t gwlo = static_cast<std::uint32_t>(__ldg(gqs + 0)) |
                               (static_cast<std::uint32_t>(__ldg(gqs + 1)) << 16U);
    const std::uint32_t gwhi = static_cast<std::uint32_t>(__ldg(gqs + 2)) |
                               (static_cast<std::uint32_t>(__ldg(gqs + 3)) << 16U);
    const std::uint8_t* ub = up + blk_off;
    const float du =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub))));
    const auto* uqs = reinterpret_cast<const std::uint16_t*>(ub + sub_off);
    const std::uint32_t uwlo = static_cast<std::uint32_t>(__ldg(uqs + 0)) |
                               (static_cast<std::uint32_t>(__ldg(uqs + 1)) << 16U);
    const std::uint32_t uwhi = static_cast<std::uint32_t>(__ldg(uqs + 2)) |
                               (static_cast<std::uint32_t>(__ldg(uqs + 3)) << 16U);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
        const int4 q0 = qs[tc * 2U];
        const int4 q1 = qs[(tc * 2U) + 1U];
        const uint2 meta = d8_sum_in[tc];
        const float d8 = __uint_as_float(meta.x);
        const int sum_q = static_cast<int>(meta.y);
        g[t] = fmaf(dg * d8, static_cast<float>(Pq2Dot32(gwlo, gwhi, q0, q1, sum_q)), g[t]);
        u[t] = fmaf(du * d8, static_cast<float>(Pq2Dot32(uwlo, uwhi, q0, q1, sum_q)), u[t]);
      }
    }
  }
  const float gscale = RowScale(a.w, grow);
  const float uscale = RowScale(a.w2, urow);
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    if (static_cast<std::uint32_t>(t) < a.rows) {
      const float gs = WarpSum(g[t]);
      const float us = WarpSum(u[t]);
      if (lane == 0U) {
        a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] =
            Glu(a.glu, gs * gscale, us * uscale, a.limit);
      }
    }
  }
}

// Zero-__syncthreads() multi-output warp-per-group coalesced uint4 PQ2_0 fused GLU product
// (rows = 3..4): 4 warps/CTA x Outs outputs/warp, hoisting Q8_1 activations across Outs outputs
// and both gate & up projections.
template <int Cols, int Outs>
__global__ void __launch_bounds__(128)
    Pq2_0VectorGluQ8WarpMultiKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  Q8PdlWait();
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t wid = threadIdx.x >> 5U;
  const std::uint32_t n0 = ((blockIdx.x * 4U) + wid) * static_cast<std::uint32_t>(Outs);
  if (n0 >= a.outputs) return;
  const std::uint32_t chunks = a.w.k >> 5U;
  std::uint32_t grow[Outs];
  std::uint32_t urow[Outs];
  const std::uint8_t* gp[Outs];
  const std::uint8_t* up[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t idx = min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    grow[o] = a.first + idx;
    urow[o] = a.first2 + idx;
    gp[o] = a.w.data + (static_cast<std::uint64_t>(grow[o]) * a.w.row_bytes);
    up[o] = a.w2.data + (static_cast<std::uint64_t>(urow[o]) * a.w2.row_bytes);
  }
  constexpr std::uint32_t kWarpBytes = 8U * kPq2_0BlockBytes;
  constexpr std::uint32_t kTileBytes = 2U * kWarpBytes;
  __shared__ alignas(16) std::uint8_t smem[4][Outs][2][kTileBytes];
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(a.w2.data) & 15U) == 0U) && ((a.w2.row_bytes & 15U) == 0U);
  float g[Outs][Cols];
  float u[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      g[o][t] = 0.0f;
      u[o][t] = 0.0f;
    }
  }
  const std::uint32_t b_off = (lane >> 2U) * kPq2_0BlockBytes;
  const std::uint32_t q_off = b_off + 2U + ((lane & 3U) * 8U);
  std::uint32_t c_base = 0U;
  if (aligned16) {
    for (; c_base + 64U <= chunks; c_base += 64U) {
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const auto* gp128 = reinterpret_cast<const uint4*>(gp[o] + off);
        const auto* up128 = reinterpret_cast<const uint4*>(up[o] + off);
        auto* gs128 = reinterpret_cast<uint4*>(smem[wid][o][0]);
        auto* us128 = reinterpret_cast<uint4*>(smem[wid][o][1]);
        const uint4 gv0 = __ldg(gp128 + lane);
        const uint4 uv0 = __ldg(up128 + lane);
        uint4 gv1{};
        uint4 uv1{};
        if (lane < 2U) {
          gv1 = __ldg(gp128 + 32U + lane);
          uv1 = __ldg(up128 + 32U + lane);
        }
        gs128[lane] = gv0;
        us128[lane] = uv0;
        if (lane < 2U) {
          gs128[32U + lane] = gv1;
          us128[32U + lane] = uv1;
        }
      }
      __syncwarp();
#pragma unroll 1
      for (int i = 0; i < 2; ++i) {
        const std::uint32_t c = c_base + (static_cast<std::uint32_t>(i) * 32U) + lane;
        int4 a0[Cols];
        int4 a1[Cols];
        float d8[Cols];
        int sum_q[Cols];
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
            a0[t] = qs[tc * 2U];
            a1[t] = qs[(tc * 2U) + 1U];
            const uint2 meta = d8_sum_in[tc];
            d8[t] = __uint_as_float(meta.x);
            sum_q[t] = static_cast<int>(meta.y);
          }
        }
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          const std::uint8_t* gb = smem[wid][o][0] + (static_cast<std::uint32_t>(i) * kWarpBytes);
          const std::uint8_t* ub = smem[wid][o][1] + (static_cast<std::uint32_t>(i) * kWarpBytes);
          const float dg =
              __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(gb + b_off)));
          std::uint32_t gwlo = 0U, gwhi = 0U;
          LoadPq2CodesSmem(gb, q_off, gwlo, gwhi);
          const float du =
              __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(ub + b_off)));
          std::uint32_t uwlo = 0U, uwhi = 0U;
          LoadPq2CodesSmem(ub, q_off, uwlo, uwhi);
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              g[o][t] =
                  fmaf(dg * d8[t], static_cast<float>(Pq2Dot32(gwlo, gwhi, a0[t], a1[t], sum_q[t])),
                       g[o][t]);
              u[o][t] =
                  fmaf(du * d8[t], static_cast<float>(Pq2Dot32(uwlo, uwhi, a0[t], a1[t], sum_q[t])),
                       u[o][t]);
            }
          }
        }
      }
      __syncwarp();
    }
    if (c_base + 32U <= chunks) {
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
      if (lane < 17U) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          reinterpret_cast<uint4*>(smem[wid][o][0])[lane] =
              __ldg(reinterpret_cast<const uint4*>(gp[o] + off) + lane);
          reinterpret_cast<uint4*>(smem[wid][o][1])[lane] =
              __ldg(reinterpret_cast<const uint4*>(up[o] + off) + lane);
        }
      }
      const std::uint32_t c = c_base + lane;
      int4 a0[Cols];
      int4 a1[Cols];
      float d8[Cols];
      int sum_q[Cols];
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          a0[t] = qs[tc * 2U];
          a1[t] = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          d8[t] = __uint_as_float(meta.x);
          sum_q[t] = static_cast<int>(meta.y);
        }
      }
      __syncwarp();
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint8_t* gb = smem[wid][o][0];
        const std::uint8_t* ub = smem[wid][o][1];
        const float dg =
            __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(gb + b_off)));
        std::uint32_t gwlo = 0U, gwhi = 0U;
        LoadPq2CodesSmem(gb, q_off, gwlo, gwhi);
        const float du =
            __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(ub + b_off)));
        std::uint32_t uwlo = 0U, uwhi = 0U;
        LoadPq2CodesSmem(ub, q_off, uwlo, uwhi);
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            g[o][t] =
                fmaf(dg * d8[t], static_cast<float>(Pq2Dot32(gwlo, gwhi, a0[t], a1[t], sum_q[t])),
                     g[o][t]);
            u[o][t] =
                fmaf(du * d8[t], static_cast<float>(Pq2Dot32(uwlo, uwhi, a0[t], a1[t], sum_q[t])),
                     u[o][t]);
          }
        }
      }
      c_base += 32U;
      __syncwarp();
    }
  }
  for (std::uint32_t c = c_base + lane; c < chunks; c += 32U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kPq2_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((c & 3U) * 8U);
    int4 a0[Cols];
    int4 a1[Cols];
    float d8[Cols];
    int sum_q[Cols];
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
        a0[t] = qs[tc * 2U];
        a1[t] = qs[(tc * 2U) + 1U];
        const uint2 meta = d8_sum_in[tc];
        d8[t] = __uint_as_float(meta.x);
        sum_q[t] = static_cast<int>(meta.y);
      }
    }
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint8_t* gb = gp[o] + blk_off;
      const float dg =
          __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb))));
      const auto* gqs = reinterpret_cast<const std::uint16_t*>(gb + sub_off);
      const std::uint32_t gwlo = static_cast<std::uint32_t>(__ldg(gqs + 0)) |
                                 (static_cast<std::uint32_t>(__ldg(gqs + 1)) << 16U);
      const std::uint32_t gwhi = static_cast<std::uint32_t>(__ldg(gqs + 2)) |
                                 (static_cast<std::uint32_t>(__ldg(gqs + 3)) << 16U);
      const std::uint8_t* ub = up[o] + blk_off;
      const float du =
          __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub))));
      const auto* uqs = reinterpret_cast<const std::uint16_t*>(ub + sub_off);
      const std::uint32_t uwlo = static_cast<std::uint32_t>(__ldg(uqs + 0)) |
                                 (static_cast<std::uint32_t>(__ldg(uqs + 1)) << 16U);
      const std::uint32_t uwhi = static_cast<std::uint32_t>(__ldg(uqs + 2)) |
                                 (static_cast<std::uint32_t>(__ldg(uqs + 3)) << 16U);
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          g[o][t] = fmaf(dg * d8[t],
                         static_cast<float>(Pq2Dot32(gwlo, gwhi, a0[t], a1[t], sum_q[t])), g[o][t]);
          u[o][t] = fmaf(du * d8[t],
                         static_cast<float>(Pq2Dot32(uwlo, uwhi, a0[t], a1[t], sum_q[t])), u[o][t]);
        }
      }
    }
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const float gscale = RowScale(a.w, grow[o]);
    const float uscale = RowScale(a.w2, urow[o]);
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float gs = WarpSum(g[o][t]);
        const float us = WarpSum(u[o][t]);
        if (lane == 0U && n < a.outputs) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] =
              Glu(a.glu, gs * gscale, us * uscale, a.limit);
        }
      }
    }
  }
}

// Multi-row (rows >= 2) 4-warp split-K Q1_0 vector product:
// Coalesced uint4 weight staging across `Outs` output rows (128 chunks/tile = 576 B/row),
// hoisted Q8_1 activation loads shared across `Outs` outputs (Cols <= 4), and hoisted
// 1-bit masks shared across all `Cols` batch rows. Bit-identical across all Cols and Outs.
template <int Cols, int Outs>
__global__ void __launch_bounds__(128)
    Q1_0VectorQ8MultiRowKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  Q8PdlWait();
  const std::uint32_t n0 = blockIdx.x * static_cast<std::uint32_t>(Outs);
  if (n0 >= a.outputs) return;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wid = tid >> 5U;
  const std::uint32_t chunks = a.w.k >> 5U;
  std::uint32_t row[Outs];
  const std::uint8_t* row_ptr[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    row[o] = a.first + min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    row_ptr[o] = a.w.data + (static_cast<std::uint64_t>(row[o]) * a.w.row_bytes);
  }
  constexpr std::uint32_t kWarpBytes = 8U * kQ1_0BlockBytes;  // 144 B = 9 uint4s
  constexpr std::uint32_t kTileBytes = 4U * kWarpBytes;       // 128 chunks = 576 B = 36 uint4s
  __shared__ alignas(16) std::uint8_t smem[Outs][kTileBytes];
  __shared__ float red[Outs][Cols][4];
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U);
  float acc[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) acc[o][t] = 0.0f;
  }
  std::uint32_t c_base = 0U;
  if (aligned16) {
    uint4* s128[Outs];
#pragma unroll
    for (int o = 0; o < Outs; ++o) s128[o] = reinterpret_cast<uint4*>(smem[o]);
    const std::uint32_t b_off = (tid >> 2U) * kQ1_0BlockBytes;
    const std::uint32_t q_off = b_off + 2U + ((tid & 3U) * 4U);
    while (c_base + 32U <= chunks) {
      const std::uint32_t rem_full = (chunks - c_base) & ~31U;
      const std::uint32_t tile_chunks = rem_full < 128U ? rem_full : 128U;
      const std::uint32_t tile_warps = tile_chunks >> 5U;
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
      const uint4* p128[Outs];
#pragma unroll
      for (int o = 0; o < Outs; ++o) p128[o] = reinterpret_cast<const uint4*>(row_ptr[o] + off);
      LoadCoalescedRows<Outs, 9U>(s128, p128, tile_warps, tid);
      __syncthreads();
      if (tid < tile_chunks) {
        const std::uint32_t c = c_base + tid;
        if constexpr (Cols <= 4) {
          int4 a0[Cols];
          int4 a1[Cols];
          float d8[Cols];
          int sum_q[Cols];
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
              a0[t] = qs[tc * 2U];
              a1[t] = qs[(tc * 2U) + 1U];
              const uint2 meta = d8_sum_in[tc];
              d8[t] = __uint_as_float(meta.x);
              sum_q[t] = static_cast<int>(meta.y);
            }
          }
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const float d1 = __half2float(
                __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem[o] + b_off)));
            const auto* qs16 = reinterpret_cast<const unsigned short*>(smem[o] + q_off);
            const std::uint32_t q =
                static_cast<std::uint32_t>(qs16[0]) | (static_cast<std::uint32_t>(qs16[1]) << 16U);
            const int m0 = static_cast<int>((q >> 0U) & kByteOnes);
            const int m1 = static_cast<int>((q >> 1U) & kByteOnes);
            const int m2 = static_cast<int>((q >> 2U) & kByteOnes);
            const int m3 = static_cast<int>((q >> 3U) & kByteOnes);
            const int m4 = static_cast<int>((q >> 4U) & kByteOnes);
            const int m5 = static_cast<int>((q >> 5U) & kByteOnes);
            const int m6 = static_cast<int>((q >> 6U) & kByteOnes);
            const int m7 = static_cast<int>((q >> 7U) & kByteOnes);
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (static_cast<std::uint32_t>(t) < a.rows) {
                const int dot =
                    Q1Dot32Unpacked(m0, m1, m2, m3, m4, m5, m6, m7, a0[t], a1[t], sum_q[t]);
                acc[o][t] = fmaf(d1 * d8[t], static_cast<float>(dot), acc[o][t]);
              }
            }
          }
        } else {
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const float d1 = __half2float(
                __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem[o] + b_off)));
            const auto* qs16 = reinterpret_cast<const unsigned short*>(smem[o] + q_off);
            const std::uint32_t q =
                static_cast<std::uint32_t>(qs16[0]) | (static_cast<std::uint32_t>(qs16[1]) << 16U);
            const int m0 = static_cast<int>((q >> 0U) & kByteOnes);
            const int m1 = static_cast<int>((q >> 1U) & kByteOnes);
            const int m2 = static_cast<int>((q >> 2U) & kByteOnes);
            const int m3 = static_cast<int>((q >> 3U) & kByteOnes);
            const int m4 = static_cast<int>((q >> 4U) & kByteOnes);
            const int m5 = static_cast<int>((q >> 5U) & kByteOnes);
            const int m6 = static_cast<int>((q >> 6U) & kByteOnes);
            const int m7 = static_cast<int>((q >> 7U) & kByteOnes);
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (static_cast<std::uint32_t>(t) < a.rows) {
                const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
                const int4 q0 = qs[tc * 2U];
                const int4 q1 = qs[(tc * 2U) + 1U];
                const uint2 meta = d8_sum_in[tc];
                const int dot = Q1Dot32Unpacked(m0, m1, m2, m3, m4, m5, m6, m7, q0, q1,
                                                static_cast<int>(meta.y));
                acc[o][t] = fmaf(d1 * __uint_as_float(meta.x), static_cast<float>(dot), acc[o][t]);
              }
            }
          }
        }
      }
      c_base += tile_chunks;
      if (c_base + 32U <= chunks) __syncthreads();
    }
  }
  for (std::uint32_t c = c_base + tid; c < chunks; c += 128U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kQ1_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((c & 3U) * 4U);
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint8_t* b = row_ptr[o] + blk_off;
      const float d1 =
          __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
      const auto* qs16 = reinterpret_cast<const unsigned short*>(b + sub_off);
      const std::uint32_t q = static_cast<std::uint32_t>(__ldg(qs16)) |
                              (static_cast<std::uint32_t>(__ldg(qs16 + 1)) << 16U);
      const int m0 = static_cast<int>((q >> 0U) & kByteOnes);
      const int m1 = static_cast<int>((q >> 1U) & kByteOnes);
      const int m2 = static_cast<int>((q >> 2U) & kByteOnes);
      const int m3 = static_cast<int>((q >> 3U) & kByteOnes);
      const int m4 = static_cast<int>((q >> 4U) & kByteOnes);
      const int m5 = static_cast<int>((q >> 5U) & kByteOnes);
      const int m6 = static_cast<int>((q >> 6U) & kByteOnes);
      const int m7 = static_cast<int>((q >> 7U) & kByteOnes);
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          const int4 q0 = qs[tc * 2U];
          const int4 q1 = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          const int dot =
              Q1Dot32Unpacked(m0, m1, m2, m3, m4, m5, m6, m7, q0, q1, static_cast<int>(meta.y));
          acc[o][t] = fmaf(d1 * __uint_as_float(meta.x), static_cast<float>(dot), acc[o][t]);
        }
      }
    }
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float s = WarpSum(acc[o][t]);
        if (lane == 0U) red[o][t][wid] = s;
      }
    }
  }
  __syncthreads();
  if (wid == 0U) {
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
      if (n < a.outputs) {
        const float scale = RowScale(a.w, row[o]);
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            float total = lane < 4U ? red[o][t][lane] : 0.0f;
            total += __shfl_xor_sync(~0U, total, 2);
            total += __shfl_xor_sync(~0U, total, 1);
            if (lane == 0U) {
              a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = total * scale;
            }
          }
        }
      }
    }
  }
}

// Multi-row (rows >= 2) 4-warp split-K Q1_0 fused GLU product.
template <int Cols, int Outs>
__global__ void __launch_bounds__(128)
    Q1_0VectorGluQ8MultiRowKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  Q8PdlWait();
  const std::uint32_t n0 = blockIdx.x * static_cast<std::uint32_t>(Outs);
  if (n0 >= a.outputs) return;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wid = tid >> 5U;
  const std::uint32_t chunks = a.w.k >> 5U;
  std::uint32_t grow[Outs];
  std::uint32_t urow[Outs];
  const std::uint8_t* gp[Outs];
  const std::uint8_t* up[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t idx = min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    grow[o] = a.first + idx;
    urow[o] = a.first2 + idx;
    gp[o] = a.w.data + (static_cast<std::uint64_t>(grow[o]) * a.w.row_bytes);
    up[o] = a.w2.data + (static_cast<std::uint64_t>(urow[o]) * a.w2.row_bytes);
  }
  constexpr std::uint32_t kWarpBytes = 8U * kQ1_0BlockBytes;
  constexpr std::uint32_t kTileBytes = 4U * kWarpBytes;
  __shared__ alignas(16) std::uint8_t smem[2 * Outs][kTileBytes];
  __shared__ float red_g[Outs][Cols][4];
  __shared__ float red_u[Outs][Cols][4];
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(a.w2.data) & 15U) == 0U) && ((a.w2.row_bytes & 15U) == 0U);
  float g[Outs][Cols];
  float u[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      g[o][t] = 0.0f;
      u[o][t] = 0.0f;
    }
  }
  std::uint32_t c_base = 0U;
  if (aligned16) {
    uint4* s128[2 * Outs];
#pragma unroll
    for (int r = 0; r < 2 * Outs; ++r) s128[r] = reinterpret_cast<uint4*>(smem[r]);
    const std::uint32_t b_off = (tid >> 2U) * kQ1_0BlockBytes;
    const std::uint32_t q_off = b_off + 2U + ((tid & 3U) * 4U);
    while (c_base + 32U <= chunks) {
      const std::uint32_t rem_full = (chunks - c_base) & ~31U;
      const std::uint32_t tile_chunks = rem_full < 128U ? rem_full : 128U;
      const std::uint32_t tile_warps = tile_chunks >> 5U;
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
      const uint4* p128[2 * Outs];
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        p128[2 * o] = reinterpret_cast<const uint4*>(gp[o] + off);
        p128[(2 * o) + 1] = reinterpret_cast<const uint4*>(up[o] + off);
      }
      LoadCoalescedRows<2 * Outs, 9U>(s128, p128, tile_warps, tid);
      __syncthreads();
      if (tid < tile_chunks) {
        const std::uint32_t c = c_base + tid;
        if constexpr (Cols <= 4) {
          int4 a0[Cols];
          int4 a1[Cols];
          float d8[Cols];
          int sum_q[Cols];
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
              a0[t] = qs[tc * 2U];
              a1[t] = qs[(tc * 2U) + 1U];
              const uint2 meta = d8_sum_in[tc];
              d8[t] = __uint_as_float(meta.x);
              sum_q[t] = static_cast<int>(meta.y);
            }
          }
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const std::uint8_t* gb = smem[2 * o];
            const std::uint8_t* ub = smem[(2 * o) + 1];
            const float dg = __half2float(
                __ushort_as_half(*reinterpret_cast<const unsigned short*>(gb + b_off)));
            const auto* gqs = reinterpret_cast<const unsigned short*>(gb + q_off);
            const std::uint32_t gq =
                static_cast<std::uint32_t>(gqs[0]) | (static_cast<std::uint32_t>(gqs[1]) << 16U);
            const int gm0 = static_cast<int>((gq >> 0U) & kByteOnes);
            const int gm1 = static_cast<int>((gq >> 1U) & kByteOnes);
            const int gm2 = static_cast<int>((gq >> 2U) & kByteOnes);
            const int gm3 = static_cast<int>((gq >> 3U) & kByteOnes);
            const int gm4 = static_cast<int>((gq >> 4U) & kByteOnes);
            const int gm5 = static_cast<int>((gq >> 5U) & kByteOnes);
            const int gm6 = static_cast<int>((gq >> 6U) & kByteOnes);
            const int gm7 = static_cast<int>((gq >> 7U) & kByteOnes);
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (static_cast<std::uint32_t>(t) < a.rows) {
                const int gdot =
                    Q1Dot32Unpacked(gm0, gm1, gm2, gm3, gm4, gm5, gm6, gm7, a0[t], a1[t], sum_q[t]);
                g[o][t] = fmaf(dg * d8[t], static_cast<float>(gdot), g[o][t]);
              }
            }
            const float du = __half2float(
                __ushort_as_half(*reinterpret_cast<const unsigned short*>(ub + b_off)));
            const auto* uqs = reinterpret_cast<const unsigned short*>(ub + q_off);
            const std::uint32_t uq =
                static_cast<std::uint32_t>(uqs[0]) | (static_cast<std::uint32_t>(uqs[1]) << 16U);
            const int um0 = static_cast<int>((uq >> 0U) & kByteOnes);
            const int um1 = static_cast<int>((uq >> 1U) & kByteOnes);
            const int um2 = static_cast<int>((uq >> 2U) & kByteOnes);
            const int um3 = static_cast<int>((uq >> 3U) & kByteOnes);
            const int um4 = static_cast<int>((uq >> 4U) & kByteOnes);
            const int um5 = static_cast<int>((uq >> 5U) & kByteOnes);
            const int um6 = static_cast<int>((uq >> 6U) & kByteOnes);
            const int um7 = static_cast<int>((uq >> 7U) & kByteOnes);
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (static_cast<std::uint32_t>(t) < a.rows) {
                const int udot =
                    Q1Dot32Unpacked(um0, um1, um2, um3, um4, um5, um6, um7, a0[t], a1[t], sum_q[t]);
                u[o][t] = fmaf(du * d8[t], static_cast<float>(udot), u[o][t]);
              }
            }
          }
        } else {
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const std::uint8_t* gb = smem[2 * o];
            const std::uint8_t* ub = smem[(2 * o) + 1];
            const float dg = __half2float(
                __ushort_as_half(*reinterpret_cast<const unsigned short*>(gb + b_off)));
            const auto* gqs = reinterpret_cast<const unsigned short*>(gb + q_off);
            const std::uint32_t gq =
                static_cast<std::uint32_t>(gqs[0]) | (static_cast<std::uint32_t>(gqs[1]) << 16U);
            const int gm0 = static_cast<int>((gq >> 0U) & kByteOnes);
            const int gm1 = static_cast<int>((gq >> 1U) & kByteOnes);
            const int gm2 = static_cast<int>((gq >> 2U) & kByteOnes);
            const int gm3 = static_cast<int>((gq >> 3U) & kByteOnes);
            const int gm4 = static_cast<int>((gq >> 4U) & kByteOnes);
            const int gm5 = static_cast<int>((gq >> 5U) & kByteOnes);
            const int gm6 = static_cast<int>((gq >> 6U) & kByteOnes);
            const int gm7 = static_cast<int>((gq >> 7U) & kByteOnes);
            const float du = __half2float(
                __ushort_as_half(*reinterpret_cast<const unsigned short*>(ub + b_off)));
            const auto* uqs = reinterpret_cast<const unsigned short*>(ub + q_off);
            const std::uint32_t uq =
                static_cast<std::uint32_t>(uqs[0]) | (static_cast<std::uint32_t>(uqs[1]) << 16U);
            const int um0 = static_cast<int>((uq >> 0U) & kByteOnes);
            const int um1 = static_cast<int>((uq >> 1U) & kByteOnes);
            const int um2 = static_cast<int>((uq >> 2U) & kByteOnes);
            const int um3 = static_cast<int>((uq >> 3U) & kByteOnes);
            const int um4 = static_cast<int>((uq >> 4U) & kByteOnes);
            const int um5 = static_cast<int>((uq >> 5U) & kByteOnes);
            const int um6 = static_cast<int>((uq >> 6U) & kByteOnes);
            const int um7 = static_cast<int>((uq >> 7U) & kByteOnes);
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (static_cast<std::uint32_t>(t) < a.rows) {
                const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
                const int4 q0 = qs[tc * 2U];
                const int4 q1 = qs[(tc * 2U) + 1U];
                const uint2 meta = d8_sum_in[tc];
                const float d8 = __uint_as_float(meta.x);
                const int sum_q = static_cast<int>(meta.y);
                g[o][t] = fmaf(dg * d8,
                               static_cast<float>(Q1Dot32Unpacked(gm0, gm1, gm2, gm3, gm4, gm5, gm6,
                                                                  gm7, q0, q1, sum_q)),
                               g[o][t]);
                u[o][t] = fmaf(du * d8,
                               static_cast<float>(Q1Dot32Unpacked(um0, um1, um2, um3, um4, um5, um6,
                                                                  um7, q0, q1, sum_q)),
                               u[o][t]);
              }
            }
          }
        }
      }
      c_base += tile_chunks;
      if (c_base + 32U <= chunks) __syncthreads();
    }
  }
  for (std::uint32_t c = c_base + tid; c < chunks; c += 128U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kQ1_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((c & 3U) * 4U);
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint8_t* gb = gp[o] + blk_off;
      const float dg =
          __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb))));
      const auto* gqs = reinterpret_cast<const unsigned short*>(gb + sub_off);
      const std::uint32_t gq = static_cast<std::uint32_t>(__ldg(gqs)) |
                               (static_cast<std::uint32_t>(__ldg(gqs + 1)) << 16U);
      const std::uint8_t* ub = up[o] + blk_off;
      const float du =
          __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub))));
      const auto* uqs = reinterpret_cast<const unsigned short*>(ub + sub_off);
      const std::uint32_t uq = static_cast<std::uint32_t>(__ldg(uqs)) |
                               (static_cast<std::uint32_t>(__ldg(uqs + 1)) << 16U);
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          const int4 q0 = qs[tc * 2U];
          const int4 q1 = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          const float d8 = __uint_as_float(meta.x);
          const int sum_q = static_cast<int>(meta.y);
          g[o][t] = fmaf(dg * d8, static_cast<float>(Q1Dot32(gq, q0, q1, sum_q)), g[o][t]);
          u[o][t] = fmaf(du * d8, static_cast<float>(Q1Dot32(uq, q0, q1, sum_q)), u[o][t]);
        }
      }
    }
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float gs = WarpSum(g[o][t]);
        const float us = WarpSum(u[o][t]);
        if (lane == 0U) {
          red_g[o][t][wid] = gs;
          red_u[o][t][wid] = us;
        }
      }
    }
  }
  __syncthreads();
  if (wid == 0U) {
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
      if (n < a.outputs) {
        const float gscale = RowScale(a.w, grow[o]);
        const float uscale = RowScale(a.w2, urow[o]);
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            float gs = lane < 4U ? red_g[o][t][lane] : 0.0f;
            float us = lane < 4U ? red_u[o][t][lane] : 0.0f;
            gs += __shfl_xor_sync(~0U, gs, 2);
            gs += __shfl_xor_sync(~0U, gs, 1);
            us += __shfl_xor_sync(~0U, us, 2);
            us += __shfl_xor_sync(~0U, us, 1);
            if (lane == 0U) {
              a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] =
                  Glu(a.glu, gs * gscale, us * uscale, a.limit);
            }
          }
        }
      }
    }
  }
}

// Multi-row (rows >= 2) 4-warp split-K PQ2_0 vector product:
// Coalesced uint4 weight staging across `Outs` output rows (128 chunks/tile = 1088 B/row),
// hoisted Q8_1 activation loads shared across `Outs` outputs (Cols <= 4), and hoisted
// 2-bit masks shared across all `Cols` batch rows. Bit-identical across all Cols and Outs.
template <int Cols, int Outs>
__global__ void __launch_bounds__(128)
    Pq2_0VectorQ8MultiRowKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  Q8PdlWait();
  const std::uint32_t n0 = blockIdx.x * static_cast<std::uint32_t>(Outs);
  if (n0 >= a.outputs) return;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wid = tid >> 5U;
  const std::uint32_t chunks = a.w.k >> 5U;
  std::uint32_t row[Outs];
  const std::uint8_t* row_ptr[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    row[o] = a.first + min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    row_ptr[o] = a.w.data + (static_cast<std::uint64_t>(row[o]) * a.w.row_bytes);
  }
  constexpr std::uint32_t kWarpBytes = 8U * kPq2_0BlockBytes;  // 272 B = 17 uint4s
  constexpr std::uint32_t kTileBytes = 4U * kWarpBytes;        // 128 chunks = 1088 B = 68 uint4s
  __shared__ alignas(16) std::uint8_t smem[Outs][kTileBytes];
  __shared__ float red[Outs][Cols][4];
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U);
  float acc[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) acc[o][t] = 0.0f;
  }
  std::uint32_t c_base = 0U;
  if (aligned16) {
    uint4* s128[Outs];
#pragma unroll
    for (int o = 0; o < Outs; ++o) s128[o] = reinterpret_cast<uint4*>(smem[o]);
    const std::uint32_t b_off = (tid >> 2U) * kPq2_0BlockBytes;
    const std::uint32_t q_off = b_off + 2U + ((tid & 3U) * 8U);
    while (c_base + 32U <= chunks) {
      const std::uint32_t rem_full = (chunks - c_base) & ~31U;
      const std::uint32_t tile_chunks = rem_full < 128U ? rem_full : 128U;
      const std::uint32_t tile_warps = tile_chunks >> 5U;
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
      const uint4* p128[Outs];
#pragma unroll
      for (int o = 0; o < Outs; ++o) p128[o] = reinterpret_cast<const uint4*>(row_ptr[o] + off);
      LoadCoalescedRows<Outs, 17U>(s128, p128, tile_warps, tid);
      __syncthreads();
      if (tid < tile_chunks) {
        const std::uint32_t c = c_base + tid;
        if constexpr (Cols <= 4) {
          int4 a0[Cols];
          int4 a1[Cols];
          float d8[Cols];
          int sum_q[Cols];
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
              a0[t] = qs[tc * 2U];
              a1[t] = qs[(tc * 2U) + 1U];
              const uint2 meta = d8_sum_in[tc];
              d8[t] = __uint_as_float(meta.x);
              sum_q[t] = static_cast<int>(meta.y);
            }
          }
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const float d2 = __half2float(
                __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem[o] + b_off)));
            std::uint32_t wlo = 0U;
            std::uint32_t whi = 0U;
            LoadPq2CodesSmem(smem[o], q_off, wlo, whi);
            const int tw0 = static_cast<int>(wlo & kPq2Mask);
            const int tw1 = static_cast<int>((wlo >> 2U) & kPq2Mask);
            const int tw2 = static_cast<int>((wlo >> 4U) & kPq2Mask);
            const int tw3 = static_cast<int>((wlo >> 6U) & kPq2Mask);
            const int tw4 = static_cast<int>(whi & kPq2Mask);
            const int tw5 = static_cast<int>((whi >> 2U) & kPq2Mask);
            const int tw6 = static_cast<int>((whi >> 4U) & kPq2Mask);
            const int tw7 = static_cast<int>((whi >> 6U) & kPq2Mask);
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (static_cast<std::uint32_t>(t) < a.rows) {
                const int dot = Pq2Dot32Unpacked(tw0, tw1, tw2, tw3, tw4, tw5, tw6, tw7, a0[t],
                                                 a1[t], sum_q[t]);
                acc[o][t] = fmaf(d2 * d8[t], static_cast<float>(dot), acc[o][t]);
              }
            }
          }
        } else {
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const float d2 = __half2float(
                __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem[o] + b_off)));
            std::uint32_t wlo = 0U;
            std::uint32_t whi = 0U;
            LoadPq2CodesSmem(smem[o], q_off, wlo, whi);
            const int tw0 = static_cast<int>(wlo & kPq2Mask);
            const int tw1 = static_cast<int>((wlo >> 2U) & kPq2Mask);
            const int tw2 = static_cast<int>((wlo >> 4U) & kPq2Mask);
            const int tw3 = static_cast<int>((wlo >> 6U) & kPq2Mask);
            const int tw4 = static_cast<int>(whi & kPq2Mask);
            const int tw5 = static_cast<int>((whi >> 2U) & kPq2Mask);
            const int tw6 = static_cast<int>((whi >> 4U) & kPq2Mask);
            const int tw7 = static_cast<int>((whi >> 6U) & kPq2Mask);
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (static_cast<std::uint32_t>(t) < a.rows) {
                const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
                const int4 q0 = qs[tc * 2U];
                const int4 q1 = qs[(tc * 2U) + 1U];
                const uint2 meta = d8_sum_in[tc];
                const int dot = Pq2Dot32Unpacked(tw0, tw1, tw2, tw3, tw4, tw5, tw6, tw7, q0, q1,
                                                 static_cast<int>(meta.y));
                acc[o][t] = fmaf(d2 * __uint_as_float(meta.x), static_cast<float>(dot), acc[o][t]);
              }
            }
          }
        }
      }
      c_base += tile_chunks;
      if (c_base + 32U <= chunks) __syncthreads();
    }
  }
  for (std::uint32_t c = c_base + tid; c < chunks; c += 128U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kPq2_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((c & 3U) * 8U);
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint8_t* b = row_ptr[o] + blk_off;
      const float d2 =
          __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
      const auto* qs16 = reinterpret_cast<const std::uint16_t*>(b + sub_off);
      const std::uint32_t wlo = static_cast<std::uint32_t>(__ldg(qs16 + 0)) |
                                (static_cast<std::uint32_t>(__ldg(qs16 + 1)) << 16U);
      const std::uint32_t whi = static_cast<std::uint32_t>(__ldg(qs16 + 2)) |
                                (static_cast<std::uint32_t>(__ldg(qs16 + 3)) << 16U);
      const int tw0 = static_cast<int>(wlo & kPq2Mask);
      const int tw1 = static_cast<int>((wlo >> 2U) & kPq2Mask);
      const int tw2 = static_cast<int>((wlo >> 4U) & kPq2Mask);
      const int tw3 = static_cast<int>((wlo >> 6U) & kPq2Mask);
      const int tw4 = static_cast<int>(whi & kPq2Mask);
      const int tw5 = static_cast<int>((whi >> 2U) & kPq2Mask);
      const int tw6 = static_cast<int>((whi >> 4U) & kPq2Mask);
      const int tw7 = static_cast<int>((whi >> 6U) & kPq2Mask);
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          const int4 q0 = qs[tc * 2U];
          const int4 q1 = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          const int dot = Pq2Dot32Unpacked(tw0, tw1, tw2, tw3, tw4, tw5, tw6, tw7, q0, q1,
                                           static_cast<int>(meta.y));
          acc[o][t] = fmaf(d2 * __uint_as_float(meta.x), static_cast<float>(dot), acc[o][t]);
        }
      }
    }
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float s = WarpSum(acc[o][t]);
        if (lane == 0U) red[o][t][wid] = s;
      }
    }
  }
  __syncthreads();
  if (wid == 0U) {
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
      if (n < a.outputs) {
        const float scale = RowScale(a.w, row[o]);
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            float total = lane < 4U ? red[o][t][lane] : 0.0f;
            total += __shfl_xor_sync(~0U, total, 2);
            total += __shfl_xor_sync(~0U, total, 1);
            if (lane == 0U) {
              a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = total * scale;
            }
          }
        }
      }
    }
  }
}

// Multi-row (rows >= 2) 4-warp split-K PQ2_0 fused GLU product.
template <int Cols, int Outs>
__global__ void __launch_bounds__(128)
    Pq2_0VectorGluQ8MultiRowKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  Q8PdlWait();
  const std::uint32_t n0 = blockIdx.x * static_cast<std::uint32_t>(Outs);
  if (n0 >= a.outputs) return;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wid = tid >> 5U;
  const std::uint32_t chunks = a.w.k >> 5U;
  std::uint32_t grow[Outs];
  std::uint32_t urow[Outs];
  const std::uint8_t* gp[Outs];
  const std::uint8_t* up[Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t idx = min(n0 + static_cast<std::uint32_t>(o), a.outputs - 1U);
    grow[o] = a.first + idx;
    urow[o] = a.first2 + idx;
    gp[o] = a.w.data + (static_cast<std::uint64_t>(grow[o]) * a.w.row_bytes);
    up[o] = a.w2.data + (static_cast<std::uint64_t>(urow[o]) * a.w2.row_bytes);
  }
  constexpr std::uint32_t kWarpBytes = 8U * kPq2_0BlockBytes;
  constexpr std::uint32_t kTileBytes = 4U * kWarpBytes;
  __shared__ alignas(16) std::uint8_t smem[2 * Outs][kTileBytes];
  __shared__ float red_g[Outs][Cols][4];
  __shared__ float red_u[Outs][Cols][4];
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(a.w2.data) & 15U) == 0U) && ((a.w2.row_bytes & 15U) == 0U);
  float g[Outs][Cols];
  float u[Outs][Cols];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      g[o][t] = 0.0f;
      u[o][t] = 0.0f;
    }
  }
  std::uint32_t c_base = 0U;
  if (aligned16) {
    uint4* s128[2 * Outs];
#pragma unroll
    for (int r = 0; r < 2 * Outs; ++r) s128[r] = reinterpret_cast<uint4*>(smem[r]);
    const std::uint32_t b_off = (tid >> 2U) * kPq2_0BlockBytes;
    const std::uint32_t q_off = b_off + 2U + ((tid & 3U) * 8U);
    while (c_base + 32U <= chunks) {
      const std::uint32_t rem_full = (chunks - c_base) & ~31U;
      const std::uint32_t tile_chunks = rem_full < 128U ? rem_full : 128U;
      const std::uint32_t tile_warps = tile_chunks >> 5U;
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
      const uint4* p128[2 * Outs];
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        p128[2 * o] = reinterpret_cast<const uint4*>(gp[o] + off);
        p128[(2 * o) + 1] = reinterpret_cast<const uint4*>(up[o] + off);
      }
      LoadCoalescedRows<2 * Outs, 17U>(s128, p128, tile_warps, tid);
      __syncthreads();
      if (tid < tile_chunks) {
        const std::uint32_t c = c_base + tid;
        if constexpr (Cols <= 4) {
          int4 a0[Cols];
          int4 a1[Cols];
          float d8[Cols];
          int sum_q[Cols];
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
              a0[t] = qs[tc * 2U];
              a1[t] = qs[(tc * 2U) + 1U];
              const uint2 meta = d8_sum_in[tc];
              d8[t] = __uint_as_float(meta.x);
              sum_q[t] = static_cast<int>(meta.y);
            }
          }
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const std::uint8_t* gb = smem[2 * o];
            const std::uint8_t* ub = smem[(2 * o) + 1];
            const float dg = __half2float(
                __ushort_as_half(*reinterpret_cast<const unsigned short*>(gb + b_off)));
            std::uint32_t gwlo = 0U;
            std::uint32_t gwhi = 0U;
            LoadPq2CodesSmem(gb, q_off, gwlo, gwhi);
            const int tg0 = static_cast<int>(gwlo & kPq2Mask);
            const int tg1 = static_cast<int>((gwlo >> 2U) & kPq2Mask);
            const int tg2 = static_cast<int>((gwlo >> 4U) & kPq2Mask);
            const int tg3 = static_cast<int>((gwlo >> 6U) & kPq2Mask);
            const int tg4 = static_cast<int>(gwhi & kPq2Mask);
            const int tg5 = static_cast<int>((gwhi >> 2U) & kPq2Mask);
            const int tg6 = static_cast<int>((gwhi >> 4U) & kPq2Mask);
            const int tg7 = static_cast<int>((gwhi >> 6U) & kPq2Mask);
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (static_cast<std::uint32_t>(t) < a.rows) {
                const int gdot = Pq2Dot32Unpacked(tg0, tg1, tg2, tg3, tg4, tg5, tg6, tg7, a0[t],
                                                  a1[t], sum_q[t]);
                g[o][t] = fmaf(dg * d8[t], static_cast<float>(gdot), g[o][t]);
              }
            }
            const float du = __half2float(
                __ushort_as_half(*reinterpret_cast<const unsigned short*>(ub + b_off)));
            std::uint32_t uwlo = 0U;
            std::uint32_t uwhi = 0U;
            LoadPq2CodesSmem(ub, q_off, uwlo, uwhi);
            const int tu0 = static_cast<int>(uwlo & kPq2Mask);
            const int tu1 = static_cast<int>((uwlo >> 2U) & kPq2Mask);
            const int tu2 = static_cast<int>((uwlo >> 4U) & kPq2Mask);
            const int tu3 = static_cast<int>((uwlo >> 6U) & kPq2Mask);
            const int tu4 = static_cast<int>(uwhi & kPq2Mask);
            const int tu5 = static_cast<int>((uwhi >> 2U) & kPq2Mask);
            const int tu6 = static_cast<int>((uwhi >> 4U) & kPq2Mask);
            const int tu7 = static_cast<int>((uwhi >> 6U) & kPq2Mask);
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (static_cast<std::uint32_t>(t) < a.rows) {
                const int udot = Pq2Dot32Unpacked(tu0, tu1, tu2, tu3, tu4, tu5, tu6, tu7, a0[t],
                                                  a1[t], sum_q[t]);
                u[o][t] = fmaf(du * d8[t], static_cast<float>(udot), u[o][t]);
              }
            }
          }
        } else {
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const std::uint8_t* gb = smem[2 * o];
            const std::uint8_t* ub = smem[(2 * o) + 1];
            const float dg = __half2float(
                __ushort_as_half(*reinterpret_cast<const unsigned short*>(gb + b_off)));
            std::uint32_t gwlo = 0U;
            std::uint32_t gwhi = 0U;
            LoadPq2CodesSmem(gb, q_off, gwlo, gwhi);
            const int tg0 = static_cast<int>(gwlo & kPq2Mask);
            const int tg1 = static_cast<int>((gwlo >> 2U) & kPq2Mask);
            const int tg2 = static_cast<int>((gwlo >> 4U) & kPq2Mask);
            const int tg3 = static_cast<int>((gwlo >> 6U) & kPq2Mask);
            const int tg4 = static_cast<int>(gwhi & kPq2Mask);
            const int tg5 = static_cast<int>((gwhi >> 2U) & kPq2Mask);
            const int tg6 = static_cast<int>((gwhi >> 4U) & kPq2Mask);
            const int tg7 = static_cast<int>((gwhi >> 6U) & kPq2Mask);
            const float du = __half2float(
                __ushort_as_half(*reinterpret_cast<const unsigned short*>(ub + b_off)));
            std::uint32_t uwlo = 0U;
            std::uint32_t uwhi = 0U;
            LoadPq2CodesSmem(ub, q_off, uwlo, uwhi);
            const int tu0 = static_cast<int>(uwlo & kPq2Mask);
            const int tu1 = static_cast<int>((uwlo >> 2U) & kPq2Mask);
            const int tu2 = static_cast<int>((uwlo >> 4U) & kPq2Mask);
            const int tu3 = static_cast<int>((uwlo >> 6U) & kPq2Mask);
            const int tu4 = static_cast<int>(uwhi & kPq2Mask);
            const int tu5 = static_cast<int>((uwhi >> 2U) & kPq2Mask);
            const int tu6 = static_cast<int>((uwhi >> 4U) & kPq2Mask);
            const int tu7 = static_cast<int>((uwhi >> 6U) & kPq2Mask);
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (static_cast<std::uint32_t>(t) < a.rows) {
                const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
                const int4 q0 = qs[tc * 2U];
                const int4 q1 = qs[(tc * 2U) + 1U];
                const uint2 meta = d8_sum_in[tc];
                const float d8 = __uint_as_float(meta.x);
                const int sum_q = static_cast<int>(meta.y);
                g[o][t] = fmaf(dg * d8,
                               static_cast<float>(Pq2Dot32Unpacked(tg0, tg1, tg2, tg3, tg4, tg5,
                                                                   tg6, tg7, q0, q1, sum_q)),
                               g[o][t]);
                u[o][t] = fmaf(du * d8,
                               static_cast<float>(Pq2Dot32Unpacked(tu0, tu1, tu2, tu3, tu4, tu5,
                                                                   tu6, tu7, q0, q1, sum_q)),
                               u[o][t]);
              }
            }
          }
        }
      }
      c_base += tile_chunks;
      if (c_base + 32U <= chunks) __syncthreads();
    }
  }
  for (std::uint32_t c = c_base + tid; c < chunks; c += 128U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kPq2_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((c & 3U) * 8U);
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint8_t* gb = gp[o] + blk_off;
      const float dg =
          __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb))));
      const auto* gqs = reinterpret_cast<const std::uint16_t*>(gb + sub_off);
      const std::uint32_t gwlo = static_cast<std::uint32_t>(__ldg(gqs + 0)) |
                                 (static_cast<std::uint32_t>(__ldg(gqs + 1)) << 16U);
      const std::uint32_t gwhi = static_cast<std::uint32_t>(__ldg(gqs + 2)) |
                                 (static_cast<std::uint32_t>(__ldg(gqs + 3)) << 16U);
      const std::uint8_t* ub = up[o] + blk_off;
      const float du =
          __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub))));
      const auto* uqs = reinterpret_cast<const std::uint16_t*>(ub + sub_off);
      const std::uint32_t uwlo = static_cast<std::uint32_t>(__ldg(uqs + 0)) |
                                 (static_cast<std::uint32_t>(__ldg(uqs + 1)) << 16U);
      const std::uint32_t uwhi = static_cast<std::uint32_t>(__ldg(uqs + 2)) |
                                 (static_cast<std::uint32_t>(__ldg(uqs + 3)) << 16U);
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint64_t tc = (static_cast<std::uint64_t>(t) * chunks) + c;
          const int4 q0 = qs[tc * 2U];
          const int4 q1 = qs[(tc * 2U) + 1U];
          const uint2 meta = d8_sum_in[tc];
          const float d8 = __uint_as_float(meta.x);
          const int sum_q = static_cast<int>(meta.y);
          g[o][t] = fmaf(dg * d8, static_cast<float>(Pq2Dot32(gwlo, gwhi, q0, q1, sum_q)), g[o][t]);
          u[o][t] = fmaf(du * d8, static_cast<float>(Pq2Dot32(uwlo, uwhi, q0, q1, sum_q)), u[o][t]);
        }
      }
    }
  }
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const float gs = WarpSum(g[o][t]);
        const float us = WarpSum(u[o][t]);
        if (lane == 0U) {
          red_g[o][t][wid] = gs;
          red_u[o][t][wid] = us;
        }
      }
    }
  }
  __syncthreads();
  if (wid == 0U) {
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
      if (n < a.outputs) {
        const float gscale = RowScale(a.w, grow[o]);
        const float uscale = RowScale(a.w2, urow[o]);
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            float gs = lane < 4U ? red_g[o][t][lane] : 0.0f;
            float us = lane < 4U ? red_u[o][t][lane] : 0.0f;
            gs += __shfl_xor_sync(~0U, gs, 2);
            gs += __shfl_xor_sync(~0U, gs, 1);
            us += __shfl_xor_sync(~0U, us, 2);
            us += __shfl_xor_sync(~0U, us, 1);
            if (lane == 0U) {
              a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] =
                  Glu(a.glu, gs * gscale, us * uscale, a.limit);
            }
          }
        }
      }
    }
  }
}

struct Q8ScratchViews {
  int* qs = nullptr;
  void* meta = nullptr;
};

Q8ScratchViews ViewsOfQ8Scratch(const Args& a) {
  auto* base = static_cast<std::byte*>(a.prepared);
  const std::uint64_t qs_bytes = Align256U64(static_cast<std::uint64_t>(a.rows) * a.w.k);
  return {.qs = reinterpret_cast<int*>(base), .meta = base + qs_bytes};
}

template <bool kQ1BitTransposed>
Status LaunchQuantizeQ8_1(const Args& a, const Q8ScratchViews& v, cudaStream_t s) {
  const std::uint32_t total_warps = a.rows * (a.w.k >> 5U);
  const std::uint32_t warps = total_warps <= 256U ? 2U : 4U;
  QuantizeQ8_1Kernel<kQ1BitTransposed><<<Blocks(total_warps, warps), warps * 32U, 0, s>>>(
      a.x, a.rows, a.x_stride, a.w.k, v.qs, v.meta);
  return Launched("llmp.decode.quantize_q8_1");
}

// Single-row (rows == 1) 4-warp-per-row split-K Q1_0 vector product:
// loads up to 256 chunks (64 blocks = 1152 bytes = 72 uint4s) per iteration in
// one coalesced uint4 burst with zero scalar tail for all K % 1024 == 0 and
// 4x higher SM warp occupancy on narrow outputs (e.g. N <= 128).
__global__ void __launch_bounds__(128)
    Q1_0VectorQ8RowKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  Q8PdlWait();
  const std::uint32_t n = blockIdx.x;
  if (n >= a.outputs) return;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wid = tid >> 5U;
  const std::uint32_t row = a.first + n;
  const std::uint8_t* row_ptr = a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes);
  const std::uint32_t chunks = a.w.k >> 5U;
  constexpr std::uint32_t kWarpBytes = 8U * kQ1_0BlockBytes;
  constexpr std::uint32_t kTileBytes = 8U * kWarpBytes;  // 256 chunks = 1152 bytes = 72 uint4s
  __shared__ alignas(16) std::uint8_t smem[kTileBytes];
  __shared__ float red[4];
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U);
  float acc = 0.0f;
  std::uint32_t c_base = 0U;
  if (aligned16) {
    auto* s128 = reinterpret_cast<uint4*>(smem);
    while (c_base + 32U <= chunks) {
      const std::uint32_t rem_full = (chunks - c_base) & ~31U;
      const std::uint32_t tile_chunks = rem_full < 256U ? rem_full : 256U;
      const std::uint32_t n_u4 = (tile_chunks >> 5U) * 9U;
      const auto* p128 = reinterpret_cast<const uint4*>(
          row_ptr + (static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes));
      if (tid < n_u4) s128[tid] = __ldg(p128 + tid);
      __syncthreads();
#pragma unroll
      for (std::uint32_t step = 0U; step < 256U; step += 128U) {
        const std::uint32_t local_c = step + tid;
        if (local_c < tile_chunks) {
          const std::uint32_t b_off = (local_c >> 2U) * kQ1_0BlockBytes;
          const std::uint32_t q_off = b_off + 2U + ((local_c & 3U) * 4U);
          const float d1 = __half2float(
              __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem + b_off)));
          const auto* qs16 = reinterpret_cast<const unsigned short*>(smem + q_off);
          const std::uint32_t q =
              static_cast<std::uint32_t>(qs16[0]) | (static_cast<std::uint32_t>(qs16[1]) << 16U);
          const std::uint32_t c = c_base + local_c;
          const int4 q0 = qs[static_cast<std::uint64_t>(c) * 2U];
          const int4 q1 = qs[(static_cast<std::uint64_t>(c) * 2U) + 1U];
          const uint2 meta = d8_sum_in[c];
          acc = fmaf(d1 * __uint_as_float(meta.x),
                     static_cast<float>(Q1Dot32(q, q0, q1, static_cast<int>(meta.y))), acc);
        }
      }
      c_base += tile_chunks;
      if (c_base + 32U <= chunks) __syncthreads();
    }
  }
  for (std::uint32_t c = c_base + tid; c < chunks; c += 128U) {
    const std::uint8_t* b = row_ptr + (static_cast<std::uint64_t>(c >> 2U) * kQ1_0BlockBytes);
    const float d1 =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
    const auto* qs16 = reinterpret_cast<const unsigned short*>(b + 2U + ((c & 3U) * 4U));
    const std::uint32_t q = static_cast<std::uint32_t>(__ldg(qs16)) |
                            (static_cast<std::uint32_t>(__ldg(qs16 + 1)) << 16U);
    const int4 q0 = qs[static_cast<std::uint64_t>(c) * 2U];
    const int4 q1 = qs[(static_cast<std::uint64_t>(c) * 2U) + 1U];
    const uint2 meta = d8_sum_in[c];
    acc = fmaf(d1 * __uint_as_float(meta.x),
               static_cast<float>(Q1Dot32(q, q0, q1, static_cast<int>(meta.y))), acc);
  }
  acc = WarpSum(acc);
  if (lane == 0U) red[wid] = acc;
  __syncthreads();
  if (wid == 0U) {
    float total = lane < 4U ? red[lane] : 0.0f;
    total += __shfl_xor_sync(~0U, total, 2);
    total += __shfl_xor_sync(~0U, total, 1);
    if (lane == 0U) {
      a.y[n] = total * RowScale(a.w, row);
    }
  }
}

// Single-row (rows == 1) 4-warp-per-row split-K Q1_0 fused GLU product.
__global__ void __launch_bounds__(128)
    Q1_0VectorGluQ8RowKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  Q8PdlWait();
  const std::uint32_t n = blockIdx.x;
  if (n >= a.outputs) return;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wid = tid >> 5U;
  const std::uint32_t grow = a.first + n;
  const std::uint32_t urow = a.first2 + n;
  const std::uint8_t* gp = a.w.data + (static_cast<std::uint64_t>(grow) * a.w.row_bytes);
  const std::uint8_t* up = a.w2.data + (static_cast<std::uint64_t>(urow) * a.w2.row_bytes);
  const std::uint32_t chunks = a.w.k >> 5U;
  constexpr std::uint32_t kWarpBytes = 8U * kQ1_0BlockBytes;
  constexpr std::uint32_t kTileBytes = 8U * kWarpBytes;
  __shared__ alignas(16) std::uint8_t smem[2][kTileBytes];
  __shared__ float red_g[4];
  __shared__ float red_u[4];
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(a.w2.data) & 15U) == 0U) && ((a.w2.row_bytes & 15U) == 0U);
  float g = 0.0f;
  float u = 0.0f;
  std::uint32_t c_base = 0U;
  if (aligned16) {
    auto* gs128 = reinterpret_cast<uint4*>(smem[0]);
    auto* us128 = reinterpret_cast<uint4*>(smem[1]);
    while (c_base + 32U <= chunks) {
      const std::uint32_t rem_full = (chunks - c_base) & ~31U;
      const std::uint32_t tile_chunks = rem_full < 256U ? rem_full : 256U;
      const std::uint32_t n_u4 = (tile_chunks >> 5U) * 9U;
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
      const auto* gp128 = reinterpret_cast<const uint4*>(gp + off);
      const auto* up128 = reinterpret_cast<const uint4*>(up + off);
      if (tid < n_u4) {
        gs128[tid] = __ldg(gp128 + tid);
        us128[tid] = __ldg(up128 + tid);
      }
      __syncthreads();
#pragma unroll
      for (std::uint32_t step = 0U; step < 256U; step += 128U) {
        const std::uint32_t local_c = step + tid;
        if (local_c < tile_chunks) {
          const std::uint32_t b_off = (local_c >> 2U) * kQ1_0BlockBytes;
          const std::uint32_t q_off = b_off + 2U + ((local_c & 3U) * 4U);
          const float dg = __half2float(
              __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem[0] + b_off)));
          const auto* gqs = reinterpret_cast<const unsigned short*>(smem[0] + q_off);
          const std::uint32_t gq =
              static_cast<std::uint32_t>(gqs[0]) | (static_cast<std::uint32_t>(gqs[1]) << 16U);
          const float du = __half2float(
              __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem[1] + b_off)));
          const auto* uqs = reinterpret_cast<const unsigned short*>(smem[1] + q_off);
          const std::uint32_t uq =
              static_cast<std::uint32_t>(uqs[0]) | (static_cast<std::uint32_t>(uqs[1]) << 16U);
          const std::uint32_t c = c_base + local_c;
          const int4 q0 = qs[static_cast<std::uint64_t>(c) * 2U];
          const int4 q1 = qs[(static_cast<std::uint64_t>(c) * 2U) + 1U];
          const uint2 meta = d8_sum_in[c];
          const float d8 = __uint_as_float(meta.x);
          const int sum_q = static_cast<int>(meta.y);
          g = fmaf(dg * d8, static_cast<float>(Q1Dot32(gq, q0, q1, sum_q)), g);
          u = fmaf(du * d8, static_cast<float>(Q1Dot32(uq, q0, q1, sum_q)), u);
        }
      }
      c_base += tile_chunks;
      if (c_base + 32U <= chunks) __syncthreads();
    }
  }
  for (std::uint32_t c = c_base + tid; c < chunks; c += 128U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kQ1_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((c & 3U) * 4U);
    const std::uint8_t* gb = gp + blk_off;
    const float dg =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb))));
    const auto* gqs = reinterpret_cast<const unsigned short*>(gb + sub_off);
    const std::uint32_t gq = static_cast<std::uint32_t>(__ldg(gqs)) |
                             (static_cast<std::uint32_t>(__ldg(gqs + 1)) << 16U);
    const std::uint8_t* ub = up + blk_off;
    const float du =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub))));
    const auto* uqs = reinterpret_cast<const unsigned short*>(ub + sub_off);
    const std::uint32_t uq = static_cast<std::uint32_t>(__ldg(uqs)) |
                             (static_cast<std::uint32_t>(__ldg(uqs + 1)) << 16U);
    const int4 q0 = qs[static_cast<std::uint64_t>(c) * 2U];
    const int4 q1 = qs[(static_cast<std::uint64_t>(c) * 2U) + 1U];
    const uint2 meta = d8_sum_in[c];
    const float d8 = __uint_as_float(meta.x);
    const int sum_q = static_cast<int>(meta.y);
    g = fmaf(dg * d8, static_cast<float>(Q1Dot32(gq, q0, q1, sum_q)), g);
    u = fmaf(du * d8, static_cast<float>(Q1Dot32(uq, q0, q1, sum_q)), u);
  }
  g = WarpSum(g);
  u = WarpSum(u);
  if (lane == 0U) {
    red_g[wid] = g;
    red_u[wid] = u;
  }
  __syncthreads();
  if (wid == 0U) {
    float gs = lane < 4U ? red_g[lane] : 0.0f;
    float us = lane < 4U ? red_u[lane] : 0.0f;
    gs += __shfl_xor_sync(~0U, gs, 2);
    gs += __shfl_xor_sync(~0U, gs, 1);
    us += __shfl_xor_sync(~0U, us, 2);
    us += __shfl_xor_sync(~0U, us, 1);
    if (lane == 0U) {
      a.y[n] = Glu(a.glu, gs * RowScale(a.w, grow), us * RowScale(a.w2, urow), a.limit);
    }
  }
}

template <int Cols, int Outs>
Status LaunchQ1_0VectorQ8Form(const Args& a, const Q8ScratchViews& v, cudaStream_t s) {
  return LaunchQ8Pdl<Q1_0VectorQ8MultiRowKernel<Cols, Outs>>(
      dim3(Blocks(a.outputs, static_cast<std::uint32_t>(Outs))), dim3(128U), s,
      "llmp.decode.vector_q8", a, reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
}

Status LaunchQ1_0VectorQ8Body(const Args& a, const Q8ScratchViews& v, cudaStream_t s) {
  if (a.rows <= 1) {
    return LaunchQ8Pdl<Q1_0VectorQ8RowKernel>(
        dim3(a.outputs), dim3(128U), s, "llmp.decode.vector_q8", a, reinterpret_cast<int4*>(v.qs),
        static_cast<uint2*>(v.meta));
  }
  if (a.outputs <= 128U) {
    if (a.rows <= 2) return LaunchQ1_0VectorQ8Form<2, 1>(a, v, s);
    if (a.rows <= 4) return LaunchQ1_0VectorQ8Form<4, 1>(a, v, s);
    if (a.rows <= 8) return LaunchQ1_0VectorQ8Form<8, 1>(a, v, s);
    return LaunchQ1_0VectorQ8Form<16, 1>(a, v, s);
  }
  if (a.rows <= 2) {
    return LaunchQ8Pdl<Q1_0VectorQ8WarpKernel<2>>(
        dim3(Blocks(a.outputs, 4U)), dim3(128U), s, "llmp.decode.vector_q8", a,
        reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
  }
  if (a.rows <= 4) {
    return LaunchQ8Pdl<Q1_0VectorQ8WarpMultiKernel<4, 4>>(
        dim3(Blocks(a.outputs, 16U)), dim3(128U), s, "llmp.decode.vector_q8", a,
        reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
  }
  if (a.rows <= 8) {
    return LaunchQ8Pdl<Q1_0VectorQ8MmaKernel<1>>(
        dim3(Blocks(a.outputs, 32U)), dim3(128U), s, "llmp.decode.vector_q8", a,
        reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
  }
  return LaunchQ8Pdl<Q1_0VectorQ8MmaKernel<2>>(
      dim3(Blocks(a.outputs, 32U)), dim3(128U), s, "llmp.decode.vector_q8", a,
      reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
}

Status LaunchQ1_0VectorQ8(const Args& a, Stream stream) {
  auto* s = static_cast<cudaStream_t>(stream);
  const auto v = ViewsOfQ8Scratch(a);
  if (auto ok = LaunchQuantizeQ8_1<true>(a, v, s); !ok) return ok;
  return LaunchQ1_0VectorQ8Body(a, v, s);
}

Status LaunchQ1_0PreparedVectorQ8(const Args& a, Stream stream) {
  auto* s = static_cast<cudaStream_t>(stream);
  const auto v = ViewsOfQ8Scratch(a);
  return LaunchQ1_0VectorQ8Body(a, v, s);
}

template <int Cols, int Outs>
Status LaunchQ1_0VectorGluQ8Form(const Args& a, const Q8ScratchViews& v, cudaStream_t s) {
  return LaunchQ8Pdl<Q1_0VectorGluQ8MultiRowKernel<Cols, Outs>>(
      dim3(Blocks(a.outputs, static_cast<std::uint32_t>(Outs))), dim3(128U), s,
      "llmp.decode.vector_glu_q8", a, reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
}

Status LaunchQ1_0VectorGluQ8(const Args& a, Stream stream) {
  if (a.x2 != nullptr && a.x2 != a.x) return LaunchVectorGlu<Q1_0Blocks, Q1_0Blocks>(a, stream);
  auto* s = static_cast<cudaStream_t>(stream);
  const auto v = ViewsOfQ8Scratch(a);
  if (auto ok = LaunchQuantizeQ8_1<true>(a, v, s); !ok) return ok;
  if (a.rows <= 1) {
    return LaunchQ8Pdl<Q1_0VectorGluQ8RowKernel>(
        dim3(a.outputs), dim3(128U), s, "llmp.decode.vector_glu_q8", a,
        reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
  }
  if (a.outputs <= 128U) {
    if (a.rows <= 2) return LaunchQ1_0VectorGluQ8Form<2, 1>(a, v, s);
    if (a.rows <= 4) return LaunchQ1_0VectorGluQ8Form<4, 1>(a, v, s);
    if (a.rows <= 8) return LaunchQ1_0VectorGluQ8Form<8, 1>(a, v, s);
    return LaunchQ1_0VectorGluQ8Form<16, 1>(a, v, s);
  }
  if (a.rows <= 2) {
    return LaunchQ8Pdl<Q1_0VectorGluQ8WarpKernel<2>>(
        dim3(Blocks(a.outputs, 4U)), dim3(128U), s, "llmp.decode.vector_glu_q8", a,
        reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
  }
  if (a.rows <= 4) {
    return LaunchQ8Pdl<Q1_0VectorGluQ8WarpKernel<4>>(
        dim3(Blocks(a.outputs, 4U)), dim3(128U), s, "llmp.decode.vector_glu_q8", a,
        reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
  }
  if (a.rows <= 8) {
    return LaunchQ8Pdl<Q1_0VectorGluQ8MmaKernel<1>>(
        dim3(Blocks(a.outputs, 16U)), dim3(128U), s, "llmp.decode.vector_glu_q8", a,
        reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
  }
  return LaunchQ8Pdl<Q1_0VectorGluQ8MmaKernel<2>>(
      dim3(Blocks(a.outputs, 16U)), dim3(128U), s, "llmp.decode.vector_glu_q8", a,
      reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
}

// Single-row (rows == 1) 4-warp-per-row split-K PQ2_0 vector product:
// loads up to 224 chunks (56 blocks = 1904 bytes = 119 uint4s <= 128) per
// iteration in one coalesced uint4 burst with zero scalar tail for all
// K % 1024 == 0 and 4x higher SM warp occupancy on narrow outputs (N <= 128).
__global__ void __launch_bounds__(128)
    Pq2_0VectorQ8RowKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  Q8PdlWait();
  const std::uint32_t n = blockIdx.x;
  if (n >= a.outputs) return;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wid = tid >> 5U;
  const std::uint32_t row = a.first + n;
  const std::uint8_t* row_ptr = a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes);
  const std::uint32_t chunks = a.w.k >> 5U;
  constexpr std::uint32_t kWarpBytes = 8U * kPq2_0BlockBytes;  // 32 chunks = 272 bytes = 17 uint4s
  constexpr std::uint32_t kTileWarps = 7U;                     // 7 * 17 = 119 uint4s <= 128
  constexpr std::uint32_t kTileChunks = kTileWarps * 32U;
  constexpr std::uint32_t kTileBytes = kTileWarps * kWarpBytes;
  __shared__ alignas(16) std::uint8_t smem[kTileBytes];
  __shared__ float red[4];
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U);
  float acc = 0.0f;
  std::uint32_t c_base = 0U;
  if (aligned16) {
    auto* s128 = reinterpret_cast<uint4*>(smem);
    while (c_base + 32U <= chunks) {
      const std::uint32_t rem_full = (chunks - c_base) & ~31U;
      const std::uint32_t tile_chunks = rem_full < kTileChunks ? rem_full : kTileChunks;
      const std::uint32_t n_u4 = (tile_chunks >> 5U) * 17U;
      const auto* p128 = reinterpret_cast<const uint4*>(
          row_ptr + (static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes));
      if (tid < n_u4) s128[tid] = __ldg(p128 + tid);
      __syncthreads();
#pragma unroll
      for (std::uint32_t step = 0U; step < kTileChunks; step += 128U) {
        const std::uint32_t local_c = step + tid;
        if (local_c < tile_chunks) {
          const std::uint32_t b_off = (local_c >> 2U) * kPq2_0BlockBytes;
          const std::uint32_t q_off = b_off + 2U + ((local_c & 3U) * 8U);
          const float d2 = __half2float(
              __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem + b_off)));
          std::uint32_t wlo = 0U;
          std::uint32_t whi = 0U;
          LoadPq2CodesSmem(smem, q_off, wlo, whi);
          const std::uint32_t c = c_base + local_c;
          const int4 q0 = qs[static_cast<std::uint64_t>(c) * 2U];
          const int4 q1 = qs[(static_cast<std::uint64_t>(c) * 2U) + 1U];
          const uint2 meta = d8_sum_in[c];
          acc = fmaf(d2 * __uint_as_float(meta.x),
                     static_cast<float>(Pq2Dot32(wlo, whi, q0, q1, static_cast<int>(meta.y))), acc);
        }
      }
      c_base += tile_chunks;
      if (c_base + 32U <= chunks) __syncthreads();
    }
  }
  for (std::uint32_t c = c_base + tid; c < chunks; c += 128U) {
    const std::uint8_t* b = row_ptr + (static_cast<std::uint64_t>(c >> 2U) * kPq2_0BlockBytes);
    const float d2 =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b))));
    const auto* qs16 = reinterpret_cast<const std::uint16_t*>(b + 2U + ((c & 3U) * 8U));
    const std::uint32_t wlo = static_cast<std::uint32_t>(__ldg(qs16 + 0)) |
                              (static_cast<std::uint32_t>(__ldg(qs16 + 1)) << 16U);
    const std::uint32_t whi = static_cast<std::uint32_t>(__ldg(qs16 + 2)) |
                              (static_cast<std::uint32_t>(__ldg(qs16 + 3)) << 16U);
    const int4 q0 = qs[static_cast<std::uint64_t>(c) * 2U];
    const int4 q1 = qs[(static_cast<std::uint64_t>(c) * 2U) + 1U];
    const uint2 meta = d8_sum_in[c];
    acc = fmaf(d2 * __uint_as_float(meta.x),
               static_cast<float>(Pq2Dot32(wlo, whi, q0, q1, static_cast<int>(meta.y))), acc);
  }
  acc = WarpSum(acc);
  if (lane == 0U) red[wid] = acc;
  __syncthreads();
  if (wid == 0U) {
    float total = lane < 4U ? red[lane] : 0.0f;
    total += __shfl_xor_sync(~0U, total, 2);
    total += __shfl_xor_sync(~0U, total, 1);
    if (lane == 0U) {
      a.y[n] = total * RowScale(a.w, row);
    }
  }
}

// Single-row (rows == 1) 4-warp-per-row split-K PQ2_0 fused GLU product.
__global__ void __launch_bounds__(128)
    Pq2_0VectorGluQ8RowKernel(const Args a, int4* qs, uint2* d8_sum_in) {
  Q8PdlWait();
  const std::uint32_t n = blockIdx.x;
  if (n >= a.outputs) return;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wid = tid >> 5U;
  const std::uint32_t grow = a.first + n;
  const std::uint32_t urow = a.first2 + n;
  const std::uint8_t* gp = a.w.data + (static_cast<std::uint64_t>(grow) * a.w.row_bytes);
  const std::uint8_t* up = a.w2.data + (static_cast<std::uint64_t>(urow) * a.w2.row_bytes);
  const std::uint32_t chunks = a.w.k >> 5U;
  constexpr std::uint32_t kWarpBytes = 8U * kPq2_0BlockBytes;
  constexpr std::uint32_t kTileWarps = 7U;
  constexpr std::uint32_t kTileChunks = kTileWarps * 32U;
  constexpr std::uint32_t kTileBytes = kTileWarps * kWarpBytes;
  __shared__ alignas(16) std::uint8_t smem[2][kTileBytes];
  __shared__ float red_g[4];
  __shared__ float red_u[4];
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.w.data) & 15U) == 0U) && ((a.w.row_bytes & 15U) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(a.w2.data) & 15U) == 0U) && ((a.w2.row_bytes & 15U) == 0U);
  float g = 0.0f;
  float u = 0.0f;
  std::uint32_t c_base = 0U;
  if (aligned16) {
    auto* gs128 = reinterpret_cast<uint4*>(smem[0]);
    auto* us128 = reinterpret_cast<uint4*>(smem[1]);
    while (c_base + 32U <= chunks) {
      const std::uint32_t rem_full = (chunks - c_base) & ~31U;
      const std::uint32_t tile_chunks = rem_full < kTileChunks ? rem_full : kTileChunks;
      const std::uint32_t n_u4 = (tile_chunks >> 5U) * 17U;
      const std::uint64_t off = static_cast<std::uint64_t>(c_base >> 5U) * kWarpBytes;
      const auto* gp128 = reinterpret_cast<const uint4*>(gp + off);
      const auto* up128 = reinterpret_cast<const uint4*>(up + off);
      if (tid < n_u4) {
        gs128[tid] = __ldg(gp128 + tid);
        us128[tid] = __ldg(up128 + tid);
      }
      __syncthreads();
#pragma unroll
      for (std::uint32_t step = 0U; step < kTileChunks; step += 128U) {
        const std::uint32_t local_c = step + tid;
        if (local_c < tile_chunks) {
          const std::uint32_t b_off = (local_c >> 2U) * kPq2_0BlockBytes;
          const std::uint32_t q_off = b_off + 2U + ((local_c & 3U) * 8U);
          const float dg = __half2float(
              __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem[0] + b_off)));
          std::uint32_t gwlo = 0U;
          std::uint32_t gwhi = 0U;
          LoadPq2CodesSmem(smem[0], q_off, gwlo, gwhi);
          const float du = __half2float(
              __ushort_as_half(*reinterpret_cast<const unsigned short*>(smem[1] + b_off)));
          std::uint32_t uwlo = 0U;
          std::uint32_t uwhi = 0U;
          LoadPq2CodesSmem(smem[1], q_off, uwlo, uwhi);
          const std::uint32_t c = c_base + local_c;
          const int4 q0 = qs[static_cast<std::uint64_t>(c) * 2U];
          const int4 q1 = qs[(static_cast<std::uint64_t>(c) * 2U) + 1U];
          const uint2 meta = d8_sum_in[c];
          const float d8 = __uint_as_float(meta.x);
          const int sum_q = static_cast<int>(meta.y);
          g = fmaf(dg * d8, static_cast<float>(Pq2Dot32(gwlo, gwhi, q0, q1, sum_q)), g);
          u = fmaf(du * d8, static_cast<float>(Pq2Dot32(uwlo, uwhi, q0, q1, sum_q)), u);
        }
      }
      c_base += tile_chunks;
      if (c_base + 32U <= chunks) __syncthreads();
    }
  }
  for (std::uint32_t c = c_base + tid; c < chunks; c += 128U) {
    const std::uint64_t blk_off = static_cast<std::uint64_t>(c >> 2U) * kPq2_0BlockBytes;
    const std::uint32_t sub_off = 2U + ((c & 3U) * 8U);
    const std::uint8_t* gb = gp + blk_off;
    const float dg =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(gb))));
    const auto* gqs = reinterpret_cast<const std::uint16_t*>(gb + sub_off);
    const std::uint32_t gwlo = static_cast<std::uint32_t>(__ldg(gqs + 0)) |
                               (static_cast<std::uint32_t>(__ldg(gqs + 1)) << 16U);
    const std::uint32_t gwhi = static_cast<std::uint32_t>(__ldg(gqs + 2)) |
                               (static_cast<std::uint32_t>(__ldg(gqs + 3)) << 16U);
    const std::uint8_t* ub = up + blk_off;
    const float du =
        __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(ub))));
    const auto* uqs = reinterpret_cast<const std::uint16_t*>(ub + sub_off);
    const std::uint32_t uwlo = static_cast<std::uint32_t>(__ldg(uqs + 0)) |
                               (static_cast<std::uint32_t>(__ldg(uqs + 1)) << 16U);
    const std::uint32_t uwhi = static_cast<std::uint32_t>(__ldg(uqs + 2)) |
                               (static_cast<std::uint32_t>(__ldg(uqs + 3)) << 16U);
    const int4 q0 = qs[static_cast<std::uint64_t>(c) * 2U];
    const int4 q1 = qs[(static_cast<std::uint64_t>(c) * 2U) + 1U];
    const uint2 meta = d8_sum_in[c];
    const float d8 = __uint_as_float(meta.x);
    const int sum_q = static_cast<int>(meta.y);
    g = fmaf(dg * d8, static_cast<float>(Pq2Dot32(gwlo, gwhi, q0, q1, sum_q)), g);
    u = fmaf(du * d8, static_cast<float>(Pq2Dot32(uwlo, uwhi, q0, q1, sum_q)), u);
  }
  g = WarpSum(g);
  u = WarpSum(u);
  if (lane == 0U) {
    red_g[wid] = g;
    red_u[wid] = u;
  }
  __syncthreads();
  if (wid == 0U) {
    float gs = lane < 4U ? red_g[lane] : 0.0f;
    float us = lane < 4U ? red_u[lane] : 0.0f;
    gs += __shfl_xor_sync(~0U, gs, 2);
    gs += __shfl_xor_sync(~0U, gs, 1);
    us += __shfl_xor_sync(~0U, us, 2);
    us += __shfl_xor_sync(~0U, us, 1);
    if (lane == 0U) {
      a.y[n] = Glu(a.glu, gs * RowScale(a.w, grow), us * RowScale(a.w2, urow), a.limit);
    }
  }
}

std::uint32_t QueryPq2SmCount() {
  static std::array<std::atomic<std::uint32_t>, 16> cached{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return 0U;
  if (static_cast<std::size_t>(dev) < cached.size()) {
    const std::uint32_t v = cached[static_cast<std::size_t>(dev)].load(std::memory_order_acquire);
    if (v != 0U) return v;
  }
  int sms = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
      sms <= 0) {
    (void)cudaGetLastError();
    return 0U;
  }
  const auto count = static_cast<std::uint32_t>(sms);
  if (static_cast<std::size_t>(dev) < cached.size()) {
    cached[static_cast<std::size_t>(dev)].store(count, std::memory_order_release);
  }
  return count;
}

template <int Cols, int Outs>
Status LaunchPq2_0VectorQ8Form(const Args& a, const Q8ScratchViews& v, cudaStream_t s) {
  return LaunchQ8Pdl<Pq2_0VectorQ8MultiRowKernel<Cols, Outs>>(
      dim3(Blocks(a.outputs, static_cast<std::uint32_t>(Outs))), dim3(128U), s,
      "llmp.decode.vector_q8", a, reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
}

Status LaunchPq2_0VectorQ8Body(const Args& a, const Q8ScratchViews& v, cudaStream_t s) {
  const std::uint32_t sms = QueryPq2SmCount();
  if (a.rows <= 1) {
    if (sms > 0U && a.outputs >= sms * 8U) {
      return LaunchQ8Pdl<Pq2_0VectorQ8WarpKernel<1>>(
          dim3(Blocks(a.outputs, 8U)), dim3(256U), s, "llmp.decode.vector_q8", a,
          reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
    }
    return LaunchQ8Pdl<Pq2_0VectorQ8RowKernel>(
        dim3(a.outputs), dim3(128U), s, "llmp.decode.vector_q8", a, reinterpret_cast<int4*>(v.qs),
        static_cast<uint2*>(v.meta));
  }
  if (a.outputs <= 128U) {
    if (a.rows <= 2) return LaunchPq2_0VectorQ8Form<2, 1>(a, v, s);
    if (a.rows <= 4) return LaunchPq2_0VectorQ8Form<4, 1>(a, v, s);
    if (a.rows <= 8) return LaunchPq2_0VectorQ8Form<8, 1>(a, v, s);
    return LaunchPq2_0VectorQ8Form<16, 1>(a, v, s);
  }
  if (a.rows <= 2) {
    return LaunchQ8Pdl<Pq2_0VectorQ8WarpKernel<2>>(
        dim3(Blocks(a.outputs, 8U)), dim3(256U), s, "llmp.decode.vector_q8", a,
        reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
  }
  if (a.rows <= 4) {
    if (a.w.k <= 8192U) {
      return LaunchQ8Pdl<Pq2_0VectorQ8WarpMultiKernel<4, 4>>(
          dim3(Blocks(a.outputs, 16U)), dim3(128U), s, "llmp.decode.vector_q8", a,
          reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
    }
    return LaunchQ8Pdl<Pq2_0VectorQ8WarpMultiKernel<4, 2>>(
        dim3(Blocks(a.outputs, 8U)), dim3(128U), s, "llmp.decode.vector_q8", a,
        reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
  }
  if (a.rows <= 8) {
    return LaunchQ8Pdl<Pq2_0VectorQ8MmaKernel<1>>(
        dim3(Blocks(a.outputs, 32U)), dim3(128U), s, "llmp.decode.vector_q8", a,
        reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
  }
  return LaunchQ8Pdl<Pq2_0VectorQ8MmaKernel<2>>(
      dim3(Blocks(a.outputs, 32U)), dim3(128U), s, "llmp.decode.vector_q8", a,
      reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
}

Status LaunchPq2_0VectorQ8(const Args& a, Stream stream) {
  auto* s = static_cast<cudaStream_t>(stream);
  const auto v = ViewsOfQ8Scratch(a);
  if (auto ok = LaunchQuantizeQ8_1<false>(a, v, s); !ok) return ok;
  return LaunchPq2_0VectorQ8Body(a, v, s);
}

Status LaunchPq2_0PreparedVectorQ8(const Args& a, Stream stream) {
  auto* s = static_cast<cudaStream_t>(stream);
  const auto v = ViewsOfQ8Scratch(a);
  return LaunchPq2_0VectorQ8Body(a, v, s);
}

template <int Cols, int Outs>
Status LaunchPq2_0VectorGluQ8Form(const Args& a, const Q8ScratchViews& v, cudaStream_t s) {
  return LaunchQ8Pdl<Pq2_0VectorGluQ8MultiRowKernel<Cols, Outs>>(
      dim3(Blocks(a.outputs, static_cast<std::uint32_t>(Outs))), dim3(128U), s,
      "llmp.decode.vector_glu_q8", a, reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
}

Status LaunchPq2_0VectorGluQ8(const Args& a, Stream stream) {
  if (a.x2 != nullptr && a.x2 != a.x) return LaunchVectorGlu<Pq2_0Blocks, Pq2_0Blocks>(a, stream);
  auto* s = static_cast<cudaStream_t>(stream);
  const auto v = ViewsOfQ8Scratch(a);
  if (auto ok = LaunchQuantizeQ8_1<false>(a, v, s); !ok) return ok;
  const std::uint32_t sms = QueryPq2SmCount();
  if (a.rows <= 1) {
    if (sms > 0U && a.outputs >= sms * 8U) {
      return LaunchQ8Pdl<Pq2_0VectorGluQ8WarpKernel<1, 8>>(
          dim3(Blocks(a.outputs, 8U)), dim3(256U), s, "llmp.decode.vector_glu_q8", a,
          reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
    }
    return LaunchQ8Pdl<Pq2_0VectorGluQ8RowKernel>(
        dim3(a.outputs), dim3(128U), s, "llmp.decode.vector_glu_q8", a,
        reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
  }
  if (a.outputs <= 128U) {
    if (a.rows <= 2) return LaunchPq2_0VectorGluQ8Form<2, 1>(a, v, s);
    if (a.rows <= 4) return LaunchPq2_0VectorGluQ8Form<4, 1>(a, v, s);
    if (a.rows <= 8) return LaunchPq2_0VectorGluQ8Form<8, 1>(a, v, s);
    return LaunchPq2_0VectorGluQ8Form<16, 1>(a, v, s);
  }
  if (a.rows <= 2) {
    return LaunchQ8Pdl<Pq2_0VectorGluQ8WarpKernel<2>>(
        dim3(Blocks(a.outputs, 4U)), dim3(128U), s, "llmp.decode.vector_glu_q8", a,
        reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
  }
  if (a.rows <= 4) {
    return LaunchQ8Pdl<Pq2_0VectorGluQ8WarpMultiKernel<4, 2>>(
        dim3(Blocks(a.outputs, 8U)), dim3(128U), s, "llmp.decode.vector_glu_q8", a,
        reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
  }
  if (a.rows <= 8) {
    return LaunchQ8Pdl<Pq2_0VectorGluQ8MmaKernel<1>>(
        dim3(Blocks(a.outputs, 16U)), dim3(128U), s, "llmp.decode.vector_glu_q8", a,
        reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
  }
  return LaunchQ8Pdl<Pq2_0VectorGluQ8MmaKernel<2>>(
      dim3(Blocks(a.outputs, 16U)), dim3(128U), s, "llmp.decode.vector_glu_q8", a,
      reinterpret_cast<int4*>(v.qs), static_cast<uint2*>(v.meta));
}

template <typename T>
__device__ __forceinline__ std::uint16_t Raw16(T v) {
  return *reinterpret_cast<const std::uint16_t*>(&v);
}

// Coalesced 8-element (16-byte uint4) per-thread dequantization for Q1_0 -> BF16/F16.
template <typename T>
__global__ void __launch_bounds__(256) DequantRowsQ1_0Kernel(const DequantRowsArgs a) {
  const std::uint32_t groups = a.w.k / 8U;
  const std::uint64_t total = static_cast<std::uint64_t>(a.rows) * groups;
  auto* out = static_cast<uint4*>(a.out);
  for (std::uint64_t i = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
       i < total; i += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
    const auto r = static_cast<std::uint32_t>(i / groups);
    const auto g = static_cast<std::uint32_t>(i % groups);
    const std::uint8_t* b = a.w.data + (static_cast<std::uint64_t>(a.first + r) * a.w.row_bytes) +
                            (static_cast<std::uint64_t>(g >> 4U) * kQ1_0BlockBytes);
    const std::uint16_t d_raw = __ldg(reinterpret_cast<const std::uint16_t*>(b));
    const std::uint16_t pos = std::is_same_v<T, __half>
                                  ? d_raw
                                  : Raw16(FromFloat<T>(__half2float(__ushort_as_half(d_raw))));
    const std::uint16_t neg = static_cast<std::uint16_t>(pos ^ 0x8000U);
    const std::uint32_t bits = Byte(b + 2U + (g & 15U));
    union {
      std::uint16_t h[8];
      uint4 q;
    } packed;
#pragma unroll
    for (std::uint32_t j = 0; j < 8U; ++j) {
      packed.h[j] = (bits & (1U << j)) != 0U ? pos : neg;
    }
    out[(static_cast<std::uint64_t>(r) * groups) + g] = packed.q;
  }
}

// Coalesced 8-element (16-byte uint4) per-thread dequantization for PQ2_0 -> BF16/F16.
template <typename T>
__global__ void __launch_bounds__(256) DequantRowsPq2_0Kernel(const DequantRowsArgs a) {
  const std::uint32_t groups = a.w.k / 8U;
  const std::uint64_t total = static_cast<std::uint64_t>(a.rows) * groups;
  auto* out = static_cast<uint4*>(a.out);
  for (std::uint64_t i = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
       i < total; i += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
    const auto r = static_cast<std::uint32_t>(i / groups);
    const auto g = static_cast<std::uint32_t>(i % groups);
    const std::uint8_t* b = a.w.data + (static_cast<std::uint64_t>(a.first + r) * a.w.row_bytes) +
                            (static_cast<std::uint64_t>(g >> 4U) * kPq2_0BlockBytes);
    const std::uint16_t d_raw = __ldg(reinterpret_cast<const std::uint16_t*>(b));
    const float d = __half2float(__ushort_as_half(d_raw));
    const std::uint16_t pos = std::is_same_v<T, __half> ? d_raw : Raw16(FromFloat<T>(d));
    const std::uint16_t neg = static_cast<std::uint16_t>(pos ^ 0x8000U);
    const std::uint16_t zero = Raw16(FromFloat<T>(0.0f * d));
    const std::uint16_t two = Raw16(FromFloat<T>(2.0f * d));
    const std::uint32_t codes =
        __ldg(reinterpret_cast<const std::uint16_t*>(b + 2U + ((g & 15U) * 2U)));
    union {
      std::uint16_t h[8];
      uint4 q;
    } packed;
#pragma unroll
    for (std::uint32_t j = 0; j < 8U; ++j) {
      const std::uint32_t c = (codes >> (2U * j)) & 3U;
      packed.h[j] = (c == 0U) ? neg : ((c == 1U) ? zero : ((c == 2U) ? pos : two));
    }
    out[(static_cast<std::uint64_t>(r) * groups) + g] = packed.q;
  }
}

constexpr DecoderKernels MakeQ1Kernels() {
  DecoderKernels k = KernelsOf<Q1_0Blocks>();
  k.by_template[static_cast<int>(Template::kVector)] = &LaunchQ1_0Vector;
  k.by_template[static_cast<int>(Template::kVectorGlu)] = &LaunchQ1_0VectorGlu;
  k.by_template[static_cast<int>(Template::kVectorQ8)] = &LaunchQ1_0VectorQ8;
  k.by_template[static_cast<int>(Template::kVectorGluQ8)] = &LaunchQ1_0VectorGluQ8;
  k.by_template[static_cast<int>(Template::kPreparedQ8Product)] = &LaunchQ1_0PreparedVectorQ8;
  return k;
}

constexpr DecoderKernels MakePq2Kernels() {
  DecoderKernels k = KernelsOf<Pq2_0Blocks>();
  k.by_template[static_cast<int>(Template::kVector)] = &LaunchPq2_0Vector;
  k.by_template[static_cast<int>(Template::kVectorGlu)] = &LaunchPq2_0VectorGlu;
  k.by_template[static_cast<int>(Template::kVectorQ8)] = &LaunchPq2_0VectorQ8;
  k.by_template[static_cast<int>(Template::kVectorGluQ8)] = &LaunchPq2_0VectorGluQ8;
  k.by_template[static_cast<int>(Template::kPreparedQ8Product)] = &LaunchPq2_0PreparedVectorQ8;
  return k;
}

constexpr DecoderKernels kQ1 = MakeQ1Kernels();
constexpr DecoderKernels kIq1 = KernelsOf<Iq1MBlocks>();
constexpr DecoderKernels kTq1 = KernelsOf<Tq1_0Blocks>();
constexpr DecoderKernels kTq2 = KernelsOf<Tq2_0Blocks>();
constexpr DecoderKernels kPq2 = MakePq2Kernels();

}  // namespace

Status LaunchQ1_0QuantizeQ8(const float* x, std::uint32_t rows, std::uint64_t x_stride,
                            std::uint32_t k, void* out, Stream stream) {
  Args a{};
  a.x = x;
  a.rows = rows;
  a.x_stride = x_stride;
  a.w.k = k;
  a.prepared = out;
  return LaunchQuantizeQ8_1<true>(a, ViewsOfQ8Scratch(a), static_cast<cudaStream_t>(stream));
}

Status LaunchPq2_0QuantizeQ8(const float* x, std::uint32_t rows, std::uint64_t x_stride,
                             std::uint32_t k, void* out, Stream stream) {
  Args a{};
  a.x = x;
  a.rows = rows;
  a.x_stride = x_stride;
  a.w.k = k;
  a.prepared = out;
  return LaunchQuantizeQ8_1<false>(a, ViewsOfQ8Scratch(a), static_cast<cudaStream_t>(stream));
}

Status LaunchDequantRowsIq1(const DequantRowsArgs& a, Stream stream) {
  if (a.rows == 0 || a.w.k == 0) return {};
  const std::uint64_t total = static_cast<std::uint64_t>(a.rows) * (a.w.k / 8U);
  const auto blocks = static_cast<unsigned>(std::min<std::uint64_t>((total + 255U) / 256U, 65535U));
  auto* s = static_cast<cudaStream_t>(stream);
  if (a.decoder == DecoderId::kQ1_0Blocks) {
    if (a.f16)
      DequantRowsQ1_0Kernel<__half><<<blocks, 256, 0, s>>>(a);
    else
      DequantRowsQ1_0Kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(a);
  } else if (a.decoder == DecoderId::kPq2_0Blocks) {
    if (a.f16)
      DequantRowsPq2_0Kernel<__half><<<blocks, 256, 0, s>>>(a);
    else
      DequantRowsPq2_0Kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(a);
  } else {
    return std::unexpected("dequant rows: unsupported iq1 decoder");
  }
  return Launched("llmp.decode.dequant_rows");
}

const DecoderKernels* Iq1Kernels(DecoderId id) {
  if (id == DecoderId::kQ1_0Blocks) return &kQ1;
  if (id == DecoderId::kIq1MBlocks) return &kIq1;
  if (id == DecoderId::kTq1_0Blocks) return &kTq1;
  if (id == DecoderId::kTq2_0Blocks) return &kTq2;
  if (id == DecoderId::kPq2_0Blocks) return &kPq2;
  return nullptr;
}

}  // namespace llmp::kernels::decode
