// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Block-FP8 (Fp8ScaledSplit) MoE grouped decode GEMV (plain & fused GLU) and
// native kHwFp8 Tensor-Core (m16n8k32.row.col.f32.e4m3.e4m3.f32) grouped
// prefill GEMM (plain & fused GLU).

#include "kernels/decode/decode_fp8_moe.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>

#include "kernels/decode/decoders.cuh"
#include "kernels/decode/sm86_kernels.h"
#include "kernels/decode/templates.cuh"

namespace llmp::kernels::decode {
namespace {

constexpr std::uint32_t kFp8MoeVecWarps = 4;
constexpr std::uint32_t kFp8MoePipeThreads = 256;
constexpr std::uint32_t kFp8MoePipeBN = 128;
constexpr std::uint32_t kFp8MoePipeBK = 64;

__device__ __forceinline__ uint4 LoadStream128(const std::uint8_t* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void UnpackE4m3x4Unscaled(std::uint32_t word, float (&out)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const __half2_raw h0 =
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(word & 0xFFFFU), __NV_E4M3);
  const __half2_raw h1 =
      __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(word >> 16U), __NV_E4M3);
  const float2 f0 = __half22float2(__half2(h0));
  const float2 f1 = __half22float2(__half2(h1));
  out[0] = f0.x;
  out[1] = f0.y;
  out[2] = f1.x;
  out[3] = f1.y;
#else
  UnpackE4m3x4(word, 1.0f, out);
#endif
}

__device__ __forceinline__ float4 LoadFloat4(const float* ptr, bool aligned16) {
  if (aligned16) return __ldg(reinterpret_cast<const float4*>(ptr));
  return make_float4(__ldg(ptr), __ldg(ptr + 1), __ldg(ptr + 2), __ldg(ptr + 3));
}

__host__ __device__ __forceinline__ bool IsBlock128Operand(const Operand& w) {
  return w.scale_row_bytes == 128U && w.pad == 128U && (w.k & 127U) == 0U &&
         (w.rows_per_scale == w.rows || (w.rows_per_scale & 127U) == 0U);
}

__host__ __device__ __forceinline__ bool IsPerTensorOperand(const Operand& w) {
  return w.rows_per_scale == w.scale_row_bytes && w.pad >= w.k;
}

__host__ __device__ __forceinline__ bool Fp8MmaOperandFits(const Operand& w) {
  return IsBlock128Operand(w) || IsPerTensorOperand(w);
}

// High-bandwidth streaming warp-level block-FP8 MoE GEMV (Regions=1) and
// fused Gate+Up+GLU MoE GEMV (Regions=2).
// - ld.global.cs.v4.u32 streaming loads for cold expert weight codes keep L2 clean.
// - 2-stage register double-buffering hides DRAM latency.
// - Unscaled per-segment accumulation applies the block scale once per 16 elements.
// - Shares F32 activation loads across Regions * Outs rows per warp.
template <int Cols, int Outs, int Regions>
__global__ void __launch_bounds__(kFp8MoeVecWarps * 32, (Cols <= 2 && Outs * Regions <= 4) ? 4 : 2)
    Fp8GroupedVectorKernel(const Args a) {
  static_assert(Outs == 1 || Outs == 2 || Outs == 4);
  static_assert(Regions == 1 || Regions == 2);

  const std::uint32_t e = blockIdx.y;
  const std::int32_t lo = __ldg(a.offsets + e);
  const std::int32_t hi = __ldg(a.offsets + e + 1);
  const std::uint32_t begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
  const std::uint32_t end =
      hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
  const std::uint32_t n0 = ((blockIdx.x * kFp8MoeVecWarps) + (threadIdx.x >> 5U)) *
                           static_cast<std::uint32_t>(Outs);
  if (begin >= end || n0 >= a.outputs) return;

  const Operand w0 = a.experts[e];
  if (w0.k != a.w.k || w0.rows != a.w.rows) return;
  Operand w1{};
  if constexpr (Regions == 2) {
    w1 = a.experts2[e];
    if (w1.k != a.w2.k || w1.rows != a.w2.rows) return;
  }

  const bool block128 = IsBlock128Operand(w0) &&
                        (Regions == 1 || IsBlock128Operand(w1)) &&
                        ((a.first & static_cast<std::uint32_t>(Outs - 1)) == 0U) &&
                        (Regions == 1 || ((a.first2 & static_cast<std::uint32_t>(Outs - 1)) == 0U));
  const bool per_tensor = !block128 && IsPerTensorOperand(w0) &&
                          (Regions == 1 || IsPerTensorOperand(w1));

  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t segs = w0.k / kSegment;
  const std::uint32_t grid_cols = w0.k >> 7U;
  const bool x_aligned16 =
      ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) == 0U) && ((a.x_stride & 3U) == 0U);

  const std::uint8_t* wdata[Regions][Outs];
  const float* wscale_row[Regions] = {};
  float pt_scale[Regions][Outs];
  std::uint32_t wrow[Regions][Outs];

#pragma unroll
  for (int reg = 0; reg < Regions; ++reg) {
    const Operand& op = (reg == 0) ? w0 : w1;
    const std::uint32_t first = (reg == 0) ? a.first : a.first2;
    const std::uint32_t r0 = first + min(n0, a.outputs - 1U);
    if (block128) {
      wscale_row[reg] = reinterpret_cast<const float*>(op.scales) +
                        (static_cast<std::uint64_t>(r0 >> 7U) * grid_cols);
    }
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
      const std::uint32_t r = first + (n < a.outputs ? n : (a.outputs - 1U));
      wrow[reg][o] = r;
      wdata[reg][o] = op.data + (static_cast<std::uint64_t>(r) * op.k);
      if (per_tensor) {
        const std::uint32_t proj = r < op.rows_per_scale ? 0U : (r / op.rows_per_scale);
        pt_scale[reg][o] = __ldg(reinterpret_cast<const float*>(op.scales) + proj);
      } else {
        pt_scale[reg][o] = 1.0f;
      }
    }
  }

  for (std::uint32_t m0 = begin; m0 < end; m0 += static_cast<std::uint32_t>(Cols)) {
    const float* xp[Cols];
    bool live[Cols];
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      const std::uint32_t m = m0 + static_cast<std::uint32_t>(t);
      const std::int32_t pr = m < end ? __ldg(a.pair_rows + m) : -1;
      live[t] = pr >= 0 && static_cast<std::uint32_t>(pr) < a.x_rows;
      xp[t] = live[t] ? a.x + (static_cast<std::uint64_t>(pr) * a.x_stride) : a.x;
    }

    float acc[Regions][Outs][Cols];
#pragma unroll
    for (int reg = 0; reg < Regions; ++reg)
#pragma unroll
      for (int o = 0; o < Outs; ++o)
#pragma unroll
        for (int t = 0; t < Cols; ++t) acc[reg][o][t] = 0.0f;

    if (block128 || per_tensor) {
      auto fetch_seg = [&](std::uint32_t seg, uint4 (&raw)[Regions][Outs], float (&sc)[Regions]) {
        const std::uint64_t byte_off = static_cast<std::uint64_t>(seg) * kSegment;
#pragma unroll
        for (int reg = 0; reg < Regions; ++reg) {
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            raw[reg][o] = LoadStream128(wdata[reg][o] + byte_off);
          }
          if (block128) {
            sc[reg] = __ldg(wscale_row[reg] + ((seg * kSegment) >> 7U));
          }
        }
      };

      if (lane < segs) {
        uint4 cur_raw[Regions][Outs];
        float cur_sc[Regions] = {};
        fetch_seg(lane, cur_raw, cur_sc);
        for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
          uint4 nxt_raw[Regions][Outs];
          float nxt_sc[Regions] = {};
          const std::uint32_t seg_next = seg + 32U;
          if (seg_next < segs) {
            fetch_seg(seg_next, nxt_raw, nxt_sc);
          }

          float seg_dot[Regions][Outs][Cols];
#pragma unroll
          for (int reg = 0; reg < Regions; ++reg)
#pragma unroll
            for (int o = 0; o < Outs; ++o)
#pragma unroll
              for (int t = 0; t < Cols; ++t) seg_dot[reg][o][t] = 0.0f;

#pragma unroll
          for (int q = 0; q < 4; ++q) {
            float4 xv[Cols];
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (live[t]) {
                xv[t] = LoadFloat4(xp[t] + (seg * kSegment) + (q * 4U), x_aligned16);
              }
            }
#pragma unroll
            for (int reg = 0; reg < Regions; ++reg) {
#pragma unroll
              for (int o = 0; o < Outs; ++o) {
                const std::uint32_t word =
                    q == 0 ? cur_raw[reg][o].x
                           : (q == 1 ? cur_raw[reg][o].y
                                     : (q == 2 ? cur_raw[reg][o].z : cur_raw[reg][o].w));
                float w4[4];
                UnpackE4m3x4Unscaled(word, w4);
#pragma unroll
                for (int t = 0; t < Cols; ++t) {
                  if (live[t]) {
                    float s = seg_dot[reg][o][t];
                    s = fmaf(w4[0], xv[t].x, s);
                    s = fmaf(w4[1], xv[t].y, s);
                    s = fmaf(w4[2], xv[t].z, s);
                    s = fmaf(w4[3], xv[t].w, s);
                    seg_dot[reg][o][t] = s;
                  }
                }
              }
            }
          }
#pragma unroll
          for (int reg = 0; reg < Regions; ++reg) {
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              const float s = block128 ? cur_sc[reg] : pt_scale[reg][o];
#pragma unroll
              for (int t = 0; t < Cols; ++t) {
                if (live[t]) {
                  acc[reg][o][t] = fmaf(seg_dot[reg][o][t], s, acc[reg][o][t]);
                }
              }
            }
          }

          if (seg_next < segs) {
#pragma unroll
            for (int reg = 0; reg < Regions; ++reg) {
              cur_sc[reg] = nxt_sc[reg];
#pragma unroll
              for (int o = 0; o < Outs; ++o) cur_raw[reg][o] = nxt_raw[reg][o];
            }
          }
        }
      }
    } else {
      for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
        Values v[Regions][Outs];
#pragma unroll
        for (int reg = 0; reg < Regions; ++reg) {
          const Operand& op = (reg == 0) ? w0 : w1;
#pragma unroll
          for (int o = 0; o < Outs; ++o) Fp8ScaledSplit::Load(op, wrow[reg][o], seg, v[reg][o]);
        }
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (!live[t]) continue;
          const float* xbase = xp[t] + (seg * kSegment);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 x = LoadFloat4(xbase + (q * 4U), x_aligned16);
#pragma unroll
            for (int reg = 0; reg < Regions; ++reg) {
#pragma unroll
              for (int o = 0; o < Outs; ++o) {
                float s = acc[reg][o][t];
                s = fmaf(v[reg][o][4 * q], x.x, s);
                s = fmaf(v[reg][o][(4 * q) + 1], x.y, s);
                s = fmaf(v[reg][o][(4 * q) + 2], x.z, s);
                s = fmaf(v[reg][o][(4 * q) + 3], x.w, s);
                acc[reg][o][t] = s;
              }
            }
          }
        }
      }
    }

#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (!live[t]) continue;
      const std::uint32_t m = m0 + static_cast<std::uint32_t>(t);
      std::uint32_t out = m;
      if (a.pair_out != nullptr) {
        const std::int32_t po = __ldg(a.pair_out + m);
        if (po < 0) continue;
        out = static_cast<std::uint32_t>(po);
      }
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
        if constexpr (Regions == 1) {
          const float s = WarpSum(acc[0][o][t]);
          if (lane == 0 && out < a.y_rows && n < a.outputs) {
            a.y[(static_cast<std::uint64_t>(out) * a.y_stride) + n] = s * RowScale(w0, wrow[0][o]);
          }
        } else {
          const float gs = WarpSum(acc[0][o][t]);
          const float us = WarpSum(acc[1][o][t]);
          if (lane == 0 && out < a.y_rows && n < a.outputs) {
            a.y[(static_cast<std::uint64_t>(out) * a.y_stride) + n] =
                GroupedGluEval(a, gs * RowScale(w0, wrow[0][o]), us * RowScale(w1, wrow[1][o]));
          }
        }
      }
    }
  }
}

template <int Cols, int Outs>
Status LaunchFp8GroupedVecPlain(const Args& a, cudaStream_t s) {
  const dim3 grid(Blocks(a.outputs, kFp8MoeVecWarps * static_cast<std::uint32_t>(Outs)),
                  a.experts_count);
  Fp8GroupedVectorKernel<Cols, Outs, 1><<<grid, kFp8MoeVecWarps * 32, 0, s>>>(a);
  return Launched("llmp.decode.grouped");
}

template <int Cols, int Outs>
Status LaunchFp8GroupedVecGlu(const Args& a, cudaStream_t s) {
  const dim3 grid(Blocks(a.outputs, kFp8MoeVecWarps * static_cast<std::uint32_t>(Outs)),
                  a.experts_count);
  Fp8GroupedVectorKernel<Cols, Outs, 2><<<grid, kFp8MoeVecWarps * 32, 0, s>>>(a);
  return Launched("llmp.decode.grouped_glu");
}

// ---------------------------------------------------------------------------
// Native kHwFp8 (sm_89+) Tensor-Core W8A8 Grouped MoE Prefill (m16n8k32)
// ---------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void Fp8MoeCpAsync16(void* smem_dst, const void* gmem_src) {
  const std::uint32_t dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(dst), "l"(gmem_src));
}

__device__ __forceinline__ void Fp8MoeCpAsyncCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void Fp8MoeCpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

__device__ __forceinline__ void Fp8MoeLdMatrix4(std::uint32_t (&r)[4], const void* smem_src) {
  const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_src));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void Fp8MoeMmaE4m3F32(float (&d)[4], const std::uint32_t (&a)[4],
                                                 std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// Per-row, per-128-element E4M3FN activation quantization matching
// fp8::Quantize (s = max(max|x|, 1e-10) / 448; NaN propagates via s = NaN).
__global__ void __launch_bounds__(256)
    QuantizeFp8GroupedInputKernel(const float* __restrict__ x, std::uint64_t x_stride,
                                  std::uint32_t rows, std::uint32_t k,
                                  std::uint8_t* __restrict__ a_q, float* __restrict__ a_sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const std::uint32_t groups = k >> 7U;
  const std::uint64_t total_groups = static_cast<std::uint64_t>(rows) * groups;
  const std::uint32_t warp_in_cta = threadIdx.x >> 5U;
  const std::uint32_t lane = threadIdx.x & 31U;
  const bool x_aligned16 =
      ((reinterpret_cast<std::uintptr_t>(x) & 15U) == 0U) && ((x_stride & 3U) == 0U);

  for (std::uint64_t g = (static_cast<std::uint64_t>(blockIdx.x) * 8U) + warp_in_cta;
       g < total_groups; g += static_cast<std::uint64_t>(gridDim.x) * 8U) {
    const auto row = static_cast<std::uint32_t>(g / groups);
    const auto grp = static_cast<std::uint32_t>(g % groups);
    const std::uint32_t col = (grp << 7U) + (lane << 2U);
    const float4 v = LoadFloat4(x + (static_cast<std::uint64_t>(row) * x_stride) + col, x_aligned16);
    const bool bad = !(isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w));
    const bool row_nan = __any_sync(0xFFFFFFFFU, bad);
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFU, m, off));
    }
    float s = fmaxf(m, 1e-10f) * (1.0f / 448.0f);
    std::uint32_t word = 0U;
    if (row_nan) {
      s = nanf("");
    } else {
      const float inv_s = 1.0f / s;
      const __nv_fp8x2_storage_t lo =
          __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv_s, v.y * inv_s), __NV_SATFINITE, __NV_E4M3);
      const __nv_fp8x2_storage_t hi =
          __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv_s, v.w * inv_s), __NV_SATFINITE, __NV_E4M3);
      word = static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16U);
    }
    *reinterpret_cast<std::uint32_t*>(a_q + (static_cast<std::uint64_t>(row) * k) + col) = word;
    if (lane == 0U) {
      a_sc[g] = s;
    }
  }
#else
  (void)x;
  (void)x_stride;
  (void)rows;
  (void)k;
  (void)a_q;
  (void)a_sc;
#endif
}

template <int kBM, int kStages>
constexpr std::uint32_t Fp8MmaGroupedSharedBytes() {
  return static_cast<std::uint32_t>((kStages * kBM * kFp8MoePipeBK) +
                                    (kStages * kFp8MoePipeBN * kFp8MoePipeBK) +
                                    (kStages * (kFp8MoePipeBN + kBM) * sizeof(float)));
}

// Multi-stage cp.async native FP8 Tensor-Core (m16n8k32.f32.e4m3.e4m3.f32)
// grouped MoE prefill kernel.
// - BM=64, kStages=3:  38.25 KiB SMEM (<= 48 KiB default, 2 CTAs/SM).
// - BM=128, kStages=2: 34.8 KiB SMEM  (<= 48 KiB default, 2 CTAs/SM).
// - Single unified loop over compacted GroupedTileDesc (when tile_descs !=
//   nullptr) or gridDim.y split over [offsets[e], offsets[e + 1]) otherwise.
template <int kBM, int kStages, bool kGlu>
__global__ void __launch_bounds__(kFp8MoePipeThreads, kBM == 64 ? 2 : 1)
    Fp8MmaGroupedPipeKernel(const Args a, const std::uint8_t* __restrict__ a_q,
                            const float* __restrict__ a_sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  static_assert(kBM == 64 || kBM == 128);
  constexpr int kMt = (kBM / 2) / 16;          // 2 (BM=64) or 4 (BM=128)
  constexpr int kNt = (kFp8MoePipeBN / 4) / 8; // 4
  constexpr int kATiles = kBM / 64;            // 1 or 2
  constexpr std::uint32_t kOutTileN = kGlu ? (kFp8MoePipeBN / 2) : kFp8MoePipeBN;

  __shared__ __align__(16) std::uint8_t as_base[kStages * kBM * kFp8MoePipeBK];
  __shared__ __align__(16) std::uint8_t bc_base[kStages * kFp8MoePipeBN * kFp8MoePipeBK];
  __shared__ __align__(16) float b_scales_base[kStages * kFp8MoePipeBN];
  __shared__ __align__(16) float a_scales_base[kStages * kBM];

  const auto as_stage = [&](int stage) -> std::uint8_t* {
    return as_base + (stage * kBM * kFp8MoePipeBK);
  };
  const auto bc_stage = [&](int stage) -> std::uint8_t* {
    return bc_base + (stage * kFp8MoePipeBN * kFp8MoePipeBK);
  };
  const auto sc_stage = [&](int stage) -> float* {
    return b_scales_base + (stage * kFp8MoePipeBN);
  };
  const auto asc_stage = [&](int stage) -> float* { return a_scales_base + (stage * kBM); };

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t n0 = blockIdx.x * kOutTileN;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = warp_id >> 2U;
  const std::uint32_t wn = warp_id & 3U;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t row0 = tid >> 2U;  // 0..63
  const std::uint32_t col16 = tid & 3U;  // 0..3

  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kBM / 2)) + (lane & 15U);
  const std::uint32_t a_lane_c16 = lane >> 4U;
  const std::uint32_t b_m = lane >> 3U;
  const std::uint32_t b_r_off = ((b_m >> 1U) * 8U) + (lane & 7U);
  const std::uint32_t b_lane_c16 = b_m & 1U;
  const std::uint32_t b_row_base = (wn * 32U) + b_r_off;

  const bool use_descs = (a.tile_descs != nullptr);
  std::uint32_t iter_idx = 0U;
  std::uint32_t iter_end = 0U;
  std::uint32_t iter_step = 1U;
  if (use_descs) {
    iter_idx = blockIdx.y;
    iter_end = __ldg(a.tile_count);
    iter_step = gridDim.y;
  } else {
    const std::uint32_t e = blockIdx.z;
    const std::int32_t lo = __ldg(a.offsets + e);
    const std::int32_t hi = __ldg(a.offsets + e + 1);
    const std::uint32_t begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
    iter_end = hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
    iter_idx = begin + (blockIdx.y * static_cast<std::uint32_t>(kBM));
    iter_step = gridDim.y * static_cast<std::uint32_t>(kBM);
  }
  if (iter_idx >= iter_end) return;

  for (; iter_idx < iter_end; iter_idx += iter_step) {
    std::uint32_t e = blockIdx.z;
    std::uint32_t m0 = iter_idx;
    std::uint32_t m_end = iter_end;
    if (use_descs) {
      const GroupedTileDesc d = a.tile_descs[iter_idx];
      if (d.m_count == 0U || d.group >= a.experts_count) continue;
      e = d.group;
      m0 = d.m_start;
      m_end = min(d.m_start + d.m_count, a.pairs);
    }

    const Operand w = a.experts[e];
    if (w.k != a.w.k || w.rows != a.w.rows) continue;
    Operand w2{};
    if constexpr (kGlu) {
      w2 = a.experts2[e];
      if (w2.k != a.w2.k || w2.rows != a.w2.rows) continue;
    }

    const std::uint32_t steps = w.k / kFp8MoePipeBK;
    const std::uint32_t grid_cols = w.k >> 7U;
    const bool per_tensor_w = IsPerTensorOperand(w);
    const bool per_tensor_w2 = kGlu ? IsPerTensorOperand(w2) : per_tensor_w;
    const bool w_aligned16 = ((reinterpret_cast<std::uintptr_t>(w.data) & 15U) == 0U) &&
                             (!kGlu || ((reinterpret_cast<std::uintptr_t>(w2.data) & 15U) == 0U));

    const std::uint8_t* a_row_ptr[kATiles];
#pragma unroll
    for (int i = 0; i < kATiles; ++i) {
      a_row_ptr[i] = nullptr;
      const std::uint32_t m = m0 + row0 + (static_cast<std::uint32_t>(i) * 64U);
      if (m < m_end) {
        const std::int32_t pr = __ldg(a.pair_rows + m);
        if (pr >= 0 && static_cast<std::uint32_t>(pr) < a.x_rows) {
          a_row_ptr[i] = a_q + (static_cast<std::uint64_t>(pr) * w.k) + (col16 * 16U);
        }
      }
    }

    const float* a_sc_row_ptr = nullptr;
    if (tid >= kFp8MoePipeBN && tid < static_cast<std::uint32_t>(kFp8MoePipeBN + kBM)) {
      const std::uint32_t r = tid - kFp8MoePipeBN;
      const std::uint32_t m = m0 + r;
      if (m < m_end) {
        const std::int32_t pr = __ldg(a.pair_rows + m);
        if (pr >= 0 && static_cast<std::uint32_t>(pr) < a.x_rows) {
          a_sc_row_ptr = a_sc + (static_cast<std::uint64_t>(pr) * grid_cols);
        }
      }
    }

    auto issue_loads = [&](std::uint32_t st, int stage) {
      const std::uint32_t k0 = st * kFp8MoePipeBK;
      std::uint8_t* const bc = bc_stage(stage);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const std::uint32_t r = row0 + (static_cast<std::uint32_t>(i) * 64U);
        const std::uint32_t swz_c16 = col16 ^ ((r >> 1U) & 3U);
        std::uint8_t* const b_dst = bc + (r * kFp8MoePipeBK) + (swz_c16 * 16U);
        const bool b_up = kGlu && ((r & 16U) != 0U);
        const std::uint32_t bn = kGlu ? (n0 + ((r >> 5U) * 16U) + (r & 15U)) : (n0 + r);
        if (bn < a.outputs) {
          const Operand& wb = b_up ? w2 : w;
          const std::uint32_t b_row = (b_up ? a.first2 : a.first) + bn;
          const std::uint8_t* const b_src =
              wb.data + (static_cast<std::uint64_t>(b_row) * wb.k) + k0 + (col16 * 16U);
          if (w_aligned16) {
            Fp8MoeCpAsync16(b_dst, b_src);
          } else {
            uint4 tmp;
            auto* const p = reinterpret_cast<std::uint8_t*>(&tmp);
#pragma unroll
            for (int b = 0; b < 16; ++b) p[b] = __ldg(b_src + b);
            *reinterpret_cast<uint4*>(b_dst) = tmp;
          }
        } else {
          *reinterpret_cast<uint4*>(b_dst) = make_uint4(0U, 0U, 0U, 0U);
        }
      }
      std::uint8_t* const as = as_stage(stage);
#pragma unroll
      for (int i = 0; i < kATiles; ++i) {
        const std::uint32_t r = row0 + (static_cast<std::uint32_t>(i) * 64U);
        const std::uint32_t swz_c16 = col16 ^ ((r >> 1U) & 3U);
        std::uint8_t* const a_dst = as + (r * kFp8MoePipeBK) + (swz_c16 * 16U);
        if (a_row_ptr[i] != nullptr) {
          Fp8MoeCpAsync16(a_dst, a_row_ptr[i] + k0);
        } else {
          *reinterpret_cast<uint4*>(a_dst) = make_uint4(0U, 0U, 0U, 0U);
        }
      }
      Fp8MoeCpAsyncCommit();
      if ((st & 1U) == 1U) {
        const std::uint32_t k_grp = st >> 1U;
        if (tid < kFp8MoePipeBN) {
          float sc = 0.0f;
          const bool b_up = kGlu && ((tid & 16U) != 0U);
          const std::uint32_t bn = kGlu ? (n0 + ((tid >> 5U) * 16U) + (tid & 15U)) : (n0 + tid);
          if (bn < a.outputs) {
            const Operand& wb = b_up ? w2 : w;
            const std::uint32_t b_row = (b_up ? a.first2 : a.first) + bn;
            float b_sc = 1.0f;
            const bool per_tensor_b = b_up ? per_tensor_w2 : per_tensor_w;
            if (per_tensor_b) {
              const std::uint32_t proj =
                  b_row < wb.rows_per_scale ? 0U : (b_row / wb.rows_per_scale);
              b_sc = __ldg(reinterpret_cast<const float*>(wb.scales) + proj);
            } else {
              b_sc = __ldg(reinterpret_cast<const float*>(wb.scales) +
                           (static_cast<std::uint64_t>(b_row >> 7U) * grid_cols) + k_grp);
            }
            sc = b_sc * RowScale(wb, b_row);
          }
          sc_stage(stage)[tid] = sc;
        } else if (tid < static_cast<std::uint32_t>(kFp8MoePipeBN + kBM)) {
          const std::uint32_t r = tid - kFp8MoePipeBN;
          asc_stage(stage)[r] = (a_sc_row_ptr != nullptr) ? __ldg(a_sc_row_ptr + k_grp) : 0.0f;
        }
      }
    };

    float c[kMt][kNt][4];
    float blk[kMt][kNt][4];
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
        for (int l = 0; l < 4; ++l) {
          c[mt][nt][l] = 0.0f;
          blk[mt][nt][l] = 0.0f;
        }

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
      if (static_cast<std::uint32_t>(s) < steps) {
        issue_loads(static_cast<std::uint32_t>(s), s);
      } else {
        Fp8MoeCpAsyncCommit();
      }
    }

    for (std::uint32_t st = 0; st < steps; ++st) {
      Fp8MoeCpAsyncWait<kStages - 2>();
      __syncthreads();
      const std::uint32_t nxt = st + static_cast<std::uint32_t>(kStages - 1);
      if (nxt < steps) {
        issue_loads(nxt, static_cast<int>(nxt % static_cast<std::uint32_t>(kStages)));
      } else {
        Fp8MoeCpAsyncCommit();
      }

      const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
      const std::uint8_t* const a_cur = as_stage(cur);
      const std::uint8_t* const bc_cur = bc_stage(cur);

#pragma unroll
      for (int kk = 0; kk < static_cast<int>(kFp8MoePipeBK); kk += 32) {
        const std::uint32_t c0 = static_cast<std::uint32_t>(kk) >> 4U;
        const std::uint32_t a_c16 = c0 + a_lane_c16;
        const std::uint32_t b_c16 = c0 + b_lane_c16;
        std::uint32_t af[2][4];
        std::uint32_t bf[2][4];
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          const std::uint32_t rb = b_row_base + (static_cast<std::uint32_t>(np) * 16U);
          const std::uint32_t b_swz = b_c16 ^ ((rb >> 1U) & 3U);
          Fp8MoeLdMatrix4(bf[np], bc_cur + (rb * kFp8MoePipeBK) + (b_swz * 16U));
        }
        {
          const std::uint32_t a_swz = a_c16 ^ ((a_row_base >> 1U) & 3U);
          Fp8MoeLdMatrix4(af[0], a_cur + (a_row_base * kFp8MoePipeBK) + (a_swz * 16U));
        }
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          if (mt + 1 < kMt) {
            const std::uint32_t ra_nxt = a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U);
            const std::uint32_t a_swz = a_c16 ^ ((ra_nxt >> 1U) & 3U);
            Fp8MoeLdMatrix4(af[(mt + 1) & 1], a_cur + (ra_nxt * kFp8MoePipeBK) + (a_swz * 16U));
          }
          Fp8MoeMmaE4m3F32(blk[mt][0], af[mt & 1], bf[0][0], bf[0][1]);
          Fp8MoeMmaE4m3F32(blk[mt][1], af[mt & 1], bf[0][2], bf[0][3]);
          Fp8MoeMmaE4m3F32(blk[mt][2], af[mt & 1], bf[1][0], bf[1][1]);
          Fp8MoeMmaE4m3F32(blk[mt][3], af[mt & 1], bf[1][2], bf[1][3]);
        }
      }

      if ((st & 1U) == 1U) {
        const float* const sc_cur = sc_stage(cur);
        const float* const asc_cur = asc_stage(cur);
        float2 bsc[kNt];
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          const std::uint32_t c_loc = (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
          bsc[nt] = *reinterpret_cast<const float2*>(sc_cur + c_loc);
        }
        float asc0[kMt];
        float asc1[kMt];
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          const std::uint32_t r0 =
              (wm * static_cast<std::uint32_t>(kBM / 2)) + (static_cast<std::uint32_t>(mt) * 16U) + g;
          asc0[mt] = asc_cur[r0];
          asc1[mt] = asc_cur[r0 + 8U];
        }
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
          for (int nt = 0; nt < kNt; ++nt) {
            c[mt][nt][0] = fmaf(blk[mt][nt][0], asc0[mt] * bsc[nt].x, c[mt][nt][0]);
            c[mt][nt][1] = fmaf(blk[mt][nt][1], asc0[mt] * bsc[nt].y, c[mt][nt][1]);
            c[mt][nt][2] = fmaf(blk[mt][nt][2], asc1[mt] * bsc[nt].x, c[mt][nt][2]);
            c[mt][nt][3] = fmaf(blk[mt][nt][3], asc1[mt] * bsc[nt].y, c[mt][nt][3]);
            blk[mt][nt][0] = 0.0f;
            blk[mt][nt][1] = 0.0f;
            blk[mt][nt][2] = 0.0f;
            blk[mt][nt][3] = 0.0f;
          }
        }
      }
    }
    Fp8MoeCpAsyncWait<0>();

    auto store_pair = [&](std::uint32_t m, std::uint32_t col, float v0, float v1) {
      if (m >= m_end || col >= a.outputs) return;
      std::uint32_t out = m;
      if (a.pair_out != nullptr) {
        const std::int32_t po = __ldg(a.pair_out + m);
        if (po < 0) return;
        out = static_cast<std::uint32_t>(po);
      }
      if (out >= a.y_rows) return;
      float* const dst = a.y + (static_cast<std::uint64_t>(out) * a.y_stride) + col;
      if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
        *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
      } else {
        dst[0] = v0;
        if (col + 1U < a.outputs) dst[1] = v1;
      }
    };

    if constexpr (kGlu) {
#pragma unroll
      for (int nt = 0; nt < kNt / 2; ++nt) {
        const std::uint32_t col = n0 + (wn * 16U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          const std::uint32_t m_r0 = m0 + (wm * static_cast<std::uint32_t>(kBM / 2)) +
                                     (static_cast<std::uint32_t>(mt) * 16U) + g;
          const auto& cg = c[mt][nt];
          const auto& cu = c[mt][nt + (kNt / 2)];
          store_pair(m_r0, col, GroupedGluEval(a, cg[0], cu[0]), GroupedGluEval(a, cg[1], cu[1]));
          store_pair(m_r0 + 8U, col, GroupedGluEval(a, cg[2], cu[2]),
                     GroupedGluEval(a, cg[3], cu[3]));
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t col = n0 + (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          const std::uint32_t m_r0 = m0 + (wm * static_cast<std::uint32_t>(kBM / 2)) +
                                     (static_cast<std::uint32_t>(mt) * 16U) + g;
          store_pair(m_r0, col, c[mt][nt][0], c[mt][nt][1]);
          store_pair(m_r0 + 8U, col, c[mt][nt][2], c[mt][nt][3]);
        }
      }
    }

    if (iter_idx + iter_step < iter_end) {
      __syncthreads();
    }
  }
#else
  (void)a;
  (void)a_q;
  (void)a_sc;
#endif
}

constexpr std::uint32_t Fp8GroupedSplitM(std::uint32_t pairs, std::uint32_t experts,
                                         std::uint32_t bm) {
  if (experts == 0) return 1;
  const std::uint64_t denom = static_cast<std::uint64_t>(bm) * experts;
  const std::uint64_t tiles = ((4ULL * pairs) + denom - 1ULL) / denom;
  return static_cast<std::uint32_t>(std::clamp<std::uint64_t>(tiles, 1ULL, 32ULL));
}

template <int kBM, int kStages, bool kGlu>
void LaunchFp8MmaGroupedInst(const Args& a, const std::uint8_t* a_q, const float* a_sc,
                             cudaStream_t s) {
  static_assert(Fp8MmaGroupedSharedBytes<kBM, kStages>() <= (48U * 1024U));
  constexpr std::uint32_t kOutTileN = kGlu ? (kFp8MoePipeBN / 2) : kFp8MoePipeBN;
  const std::uint32_t grid_n = Blocks(a.outputs, kOutTileN);
  if (a.tile_descs != nullptr && a.tile_m == static_cast<std::uint32_t>(kBM)) {
    const std::uint64_t max_tiles = MaxGroupedTiles(a.pairs, a.experts_count, kBM);
    if (max_tiles == 0) return;
    const std::uint32_t grid_y =
        static_cast<std::uint32_t>(std::min<std::uint64_t>(max_tiles, 65535ULL));
    const dim3 grid(grid_n, grid_y, 1U);
    Fp8MmaGroupedPipeKernel<kBM, kStages, kGlu><<<grid, kFp8MoePipeThreads, 0, s>>>(a, a_q, a_sc);
  } else {
    Args fallback = a;
    fallback.tile_descs = nullptr;
    fallback.tile_count = nullptr;
    const dim3 grid(grid_n, Fp8GroupedSplitM(a.pairs, a.experts_count, kBM), a.experts_count);
    Fp8MmaGroupedPipeKernel<kBM, kStages, kGlu>
        <<<grid, kFp8MoePipeThreads, 0, s>>>(fallback, a_q, a_sc);
  }
}

template <bool kGlu>
Status LaunchFp8MmaGroupedW8A8(const Args& a, cudaStream_t s) {
  const std::uint64_t q_bytes = ((static_cast<std::uint64_t>(a.x_rows) * a.w.k) + 255ULL) & ~255ULL;
  auto* const a_q = static_cast<std::uint8_t*>(a.prepared);
  auto* const a_sc = reinterpret_cast<float*>(a_q + q_bytes);

  const std::uint64_t groups = static_cast<std::uint64_t>(a.x_rows) * (a.w.k >> 7U);
  const std::uint32_t q_blocks =
      static_cast<std::uint32_t>(std::min<std::uint64_t>((groups + 7ULL) / 8ULL, 65535ULL));
  if (q_blocks > 0U) {
    QuantizeFp8GroupedInputKernel<<<q_blocks, 256, 0, s>>>(a.x, a.x_stride, a.x_rows, a.w.k, a_q,
                                                           a_sc);
  }

  const bool wide_m =
      (a.tile_descs != nullptr)
          ? (a.tile_m == kAffineGroupedPipeBMWide)
          : (a.experts_count != 0U &&
             a.pairs >= static_cast<std::uint64_t>(a.experts_count) * kAffineGroupedPipeWideMean);

  if (wide_m) {
    LaunchFp8MmaGroupedInst<128, 2, kGlu>(a, a_q, a_sc, s);
  } else {
    LaunchFp8MmaGroupedInst<64, 3, kGlu>(a, a_q, a_sc, s);
  }
  return Launched(kGlu ? "llmp.decode.grouped_glu" : "llmp.decode.grouped");
}

}  // namespace

Status LaunchFp8ScaledGrouped(const Args& a, Stream stream) {
  auto* const s = static_cast<cudaStream_t>(stream);
  // Decode (1..8 tokens): streaming warp-level block-FP8 MoE GEMV.
  if (a.rows >= 1 && a.rows <= 8 && (a.w.k % kSegment) == 0 &&
      (a.grouped_vector || a.rows <= GroupedVectorRows(DecoderId::kFp8ScaledSplit, a.w.k))) {
    if (a.rows == 1) return LaunchFp8GroupedVecPlain<1, 4>(a, s);
    if (a.rows == 2) return LaunchFp8GroupedVecPlain<2, 2>(a, s);
    return LaunchFp8GroupedVecPlain<4, 2>(a, s);
  }
  // Prefill (tile_rows == 64): native kHwFp8 W8A8 Tensor-Core grouped GEMM.
  if (a.fp8_w8a8 && a.tile_rows == 64 && Fp8MmaOperandFits(a.w) && a.prepared != nullptr &&
      a.prepared_bytes >= Fp8GroupedW8A8ScratchBytes(a.x_rows, a.w.k) && Fp8MmaImageSupported()) {
    return LaunchFp8MmaGroupedW8A8<false>(a, s);
  }
  // W8A16 prefill fallback: 2-stage double-buffered BF16 MMA GroupedPipeKernel.
  if (a.tile_rows == 64 && a.tile_form != 1U) {
    GroupedPipeKernel<Fp8ScaledSplit, false>
        <<<dim3(Blocks(a.outputs, 128U), a.experts_count,
                GroupedPipeSplit(a.pairs, a.experts_count)),
           256, 0, s>>>(a);
    return Launched("llmp.decode.grouped");
  }
  return LaunchGrouped<Fp8ScaledSplit>(a, stream);
}

Status LaunchFp8ScaledGroupedGlu(const Args& a, Stream stream) {
  auto* const s = static_cast<cudaStream_t>(stream);
  // Decode (1..8 tokens): streaming warp-level fused Gate+Up+GLU MoE GEMV.
  if (a.rows >= 1 && a.rows <= 8 && a.experts2 != nullptr && SupportedGroupedGlu(a.glu) &&
      (a.w.k % kSegment) == 0 &&
      (a.grouped_vector || a.rows <= GroupedVectorRows(DecoderId::kFp8ScaledSplit, a.w.k))) {
    if (a.rows == 1) return LaunchFp8GroupedVecGlu<1, 2>(a, s);
    if (a.rows == 2) return LaunchFp8GroupedVecGlu<2, 2>(a, s);
    return LaunchFp8GroupedVecGlu<4, 1>(a, s);
  }
  // Prefill (tile_rows == 64): native kHwFp8 W8A8 fused Gate+Up+GLU grouped GEMM.
  if (a.fp8_w8a8 && a.tile_rows == 64 && a.experts2 != nullptr && SupportedGroupedGlu(a.glu) &&
      Fp8MmaOperandFits(a.w) && Fp8MmaOperandFits(a.w2) && a.prepared != nullptr &&
      a.prepared_bytes >= Fp8GroupedW8A8ScratchBytes(a.x_rows, a.w.k) && Fp8MmaImageSupported()) {
    return LaunchFp8MmaGroupedW8A8<true>(a, s);
  }
  // W8A16 prefill fallback: 2-stage double-buffered BF16 MMA GroupedPipeKernel.
  if (a.tile_rows == 64 && a.experts2 != nullptr && SupportedGroupedGlu(a.glu)) {
    GroupedPipeKernel<Fp8ScaledSplit, true>
        <<<dim3(Blocks(a.outputs, 64U), a.experts_count,
                GroupedPipeSplit(a.pairs, a.experts_count)),
           256, 0, s>>>(a);
    return Launched("llmp.decode.grouped_glu");
  }
  return LaunchGroupedGlu<Fp8ScaledSplit>(a, stream);
}

}  // namespace llmp::kernels::decode
