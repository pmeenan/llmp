// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Block-FP8 (Fp8ScaledSplit) MoE grouped decode GEMV (plain & fused GLU) and
// native kHwFp8 Tensor-Core (m16n8k32.row.col.f32.e4m3.e4m3.f32) grouped
// prefill GEMM (plain & fused GLU).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>

#include "kernels/decode/decode_fp8_moe.h"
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
  return w.rows_per_scale == w.scale_row_bytes && w.pad >= w.k && (w.k & 63U) == 0U;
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
template <int Cols, int Outs, int Regions, bool kRelu2 = false>
__global__ void __launch_bounds__(kFp8MoeVecWarps * 32, (Cols <= 2 && Outs * Regions <= 4) ? 4 : 2)
    Fp8GroupedVectorKernel(const Args a) {
  static_assert(Outs == 1 || Outs == 2 || Outs == 4);
  static_assert(Regions == 1 || Regions == 2);
  static_assert(!kRelu2 || Regions == 1);

  const std::uint32_t e = blockIdx.y;
  const std::int32_t lo = __ldg(a.offsets + e);
  const std::int32_t hi = __ldg(a.offsets + e + 1);
  const std::uint32_t begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
  const std::uint32_t end =
      hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
  const std::uint32_t n0 =
      ((blockIdx.x * kFp8MoeVecWarps) + (threadIdx.x >> 5U)) * static_cast<std::uint32_t>(Outs);
  if (begin >= end || n0 >= a.outputs) return;

  const Operand w0 = a.experts[e];
  if (w0.k != a.w.k || w0.rows != a.w.rows) return;
  Operand w1{};
  if constexpr (Regions == 2) {
    w1 = a.experts2[e];
    if (w1.k != a.w2.k || w1.rows != a.w2.rows) return;
  }

  const bool block128 = IsBlock128Operand(w0) && (Regions == 1 || IsBlock128Operand(w1)) &&
                        ((a.first & static_cast<std::uint32_t>(Outs - 1)) == 0U) &&
                        (Regions == 1 || ((a.first2 & static_cast<std::uint32_t>(Outs - 1)) == 0U));
  const bool per_tensor =
      !block128 && IsPerTensorOperand(w0) && (Regions == 1 || IsPerTensorOperand(w1));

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
      auto fetch_seg = [&](std::uint32_t seg, uint4(&raw)[Regions][Outs], float (&sc)[Regions]) {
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
            float yv = s * RowScale(w0, wrow[0][o]);
            if constexpr (kRelu2) {
              yv = yv > 0.0f ? (yv * yv) : 0.0f;
            }
            a.y[(static_cast<std::uint64_t>(out) * a.y_stride) + n] = yv;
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

template <int Cols, int Outs, bool kRelu2 = false>
Status LaunchFp8GroupedVecPlain(const Args& a, cudaStream_t s) {
  const dim3 grid(Blocks(a.outputs, kFp8MoeVecWarps * static_cast<std::uint32_t>(Outs)),
                  a.experts_count);
  Fp8GroupedVectorKernel<Cols, Outs, 1, kRelu2><<<grid, kFp8MoeVecWarps * 32, 0, s>>>(a);
  return Launched(kRelu2 ? "llmp.decode.grouped_glu" : "llmp.decode.grouped");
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

__device__ __forceinline__ void Fp8MoeCpAsync4(void* smem_dst, const void* gmem_src) {
  const std::uint32_t dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" : : "r"(dst), "l"(gmem_src));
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

__device__ __forceinline__ void Fp8MoeRedAddF32(float* addr, float val) {
  asm volatile("red.global.add.f32 [%0], %1;\n" : : "l"(addr), "f"(val) : "memory");
}

__device__ __forceinline__ std::uint32_t Fp8MoePackBf16Pair(float a, float b) {
  const __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
  std::uint32_t out = 0U;
  memcpy(&out, &v, sizeof(out));
  return out;
}
#endif

// Initializes F32 y [outputs, y_rows] with shared * sigmoid(shared_gate)
// (or shared when shared_gate is null) for fused down + combine.
// Indexed per-row in 4-element chunks so no thread straddles a row boundary
// when outputs % 4 != 0.
__global__ void __launch_bounds__(256)
    Fp8MoeCombineInitKernel(const float* __restrict__ shared, const float* __restrict__ shared_gate,
                            float* __restrict__ y, std::uint32_t outputs, std::uint64_t y_stride,
                            std::uint32_t y_rows, std::uint32_t cols4) {
  const std::uint64_t idx4 = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const std::uint64_t total4 = static_cast<std::uint64_t>(y_rows) * cols4;
  if (idx4 >= total4) return;
  const std::uint64_t tok = idx4 / cols4;
  const std::uint32_t col = static_cast<std::uint32_t>((idx4 % cols4) * 4U);
  float gate = 1.0f;
  if (shared_gate != nullptr) {
    const float g = __ldg(shared_gate + tok);
    gate = 1.0f / (1.0f + expf(-g));
  }
  const float* const src = shared + (tok * outputs) + col;
  float* const dst = y + (tok * y_stride) + col;
  if ((col + 4U <= outputs) && ((reinterpret_cast<std::uintptr_t>(src) & 15U) == 0U) &&
      ((reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U)) {
    const float4 v = *reinterpret_cast<const float4*>(src);
    *reinterpret_cast<float4*>(dst) = make_float4(v.x * gate, v.y * gate, v.z * gate, v.w * gate);
  } else {
#pragma unroll
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      if (col + i < outputs) dst[i] = src[i] * gate;
    }
  }
}

// Per-row, per-128-element E4M3FN activation quantization matching
// fp8::Quantize (s = max(max|x|, 1e-10) / 448; NaN propagates via s = NaN).
__global__ void __launch_bounds__(256)
    QuantizeFp8GroupedInputKernel(const float* __restrict__ x, std::uint64_t x_stride,
                                  std::uint32_t rows, std::uint32_t k,
                                  std::uint8_t* __restrict__ a_q, float* __restrict__ a_sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const std::uint32_t groups = (k + 127U) >> 7U;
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
    const bool in_k = col < k;
    const float4 v =
        in_k ? LoadFloat4(x + (static_cast<std::uint64_t>(row) * x_stride) + col, x_aligned16)
             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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
    } else if (in_k) {
      const float inv_s = 1.0f / s;
      const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
          make_float2(v.x * inv_s, v.y * inv_s), __NV_SATFINITE, __NV_E4M3);
      const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
          make_float2(v.z * inv_s, v.w * inv_s), __NV_SATFINITE, __NV_E4M3);
      word = static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16U);
    }
    if (in_k) {
      *reinterpret_cast<std::uint32_t*>(a_q + (static_cast<std::uint64_t>(row) * k) + col) = word;
    }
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
__host__ __device__ constexpr std::uint32_t Fp8MmaGroupedSharedBytes() {
  return static_cast<std::uint32_t>((kStages * kBM * kFp8MoePipeBK) +
                                    (kStages * kFp8MoePipeBN * kFp8MoePipeBK) +
                                    (kStages * (kFp8MoePipeBN + kBM) * sizeof(float)));
}

enum class Fp8OutMode : std::uint8_t {
  kF32 = 0,
  kBf16 = 1,
  kQuantSorted = 2,
  kCombine = 3,
};

// Multi-stage cp.async native FP8 Tensor-Core (m16n8k32.f32.e4m3.e4m3.f32)
// grouped MoE prefill kernel:
// - BM=64, BN=128, BK=64, kStages=3: 38.25 KiB SMEM (<= 48 KiB default),
//   2 CTAs/SM, true multi-stage pipelining (cp.async.wait_group 1).
// - Async 4B cp.async.ca scale loads committed in the same async group as
//   data loads (zero synchronous __ldg stalls inside the K-loop).
// - Expert-panel AlongN L2 tile swizzling (4 consecutive M-tiles x all N-tiles)
//   for compacted GroupedTileDesc launches.
// - SMEM-staged coalesced epilogues:
//   * kF32:         512B (plain) / 256B (GLU) coalesced streaming F32 stores.
//   * kBf16:        256B coalesced streaming BF16 stores (plain).
//   * kQuantSorted: 2 x 64-col GLU halves -> SMEM-staged inline 128-col E4M3
//                   quantization -> 128B coalesced contiguous sorted (a_q, a_sc).
//   * kCombine:     128B coalesced red.global.add.f32 weighted scatter-add.
template <int kBM, int kStages, bool kGlu, Fp8OutMode kOutMode, bool kRelu2 = false>
__global__ void __launch_bounds__(kFp8MoePipeThreads, kBM == 64 ? 2 : 1)
    Fp8MmaGroupedPipeKernel(const Args a, const std::uint8_t* __restrict__ a_q,
                            const float* __restrict__ a_sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  static_assert(kBM == 64 || kBM == 128);
  static_assert(kStages >= 2);
  static_assert(kOutMode != Fp8OutMode::kQuantSorted || (kGlu && kBM == 64));
  static_assert(kOutMode != Fp8OutMode::kBf16 || !kGlu);
  static_assert(kOutMode != Fp8OutMode::kCombine || !kGlu);
  static_assert(!kRelu2 ||
                (!kGlu && (kOutMode == Fp8OutMode::kF32 || kOutMode == Fp8OutMode::kBf16)));

  constexpr int kMt = (kBM / 2) / 16;           // 2 (BM=64) or 4 (BM=128)
  constexpr int kNt = (kFp8MoePipeBN / 4) / 8;  // 4
  constexpr int kATiles = kBM / 64;             // 1 or 2
  constexpr std::uint32_t kOutTileN =
      (kGlu && kOutMode != Fp8OutMode::kQuantSorted) ? (kFp8MoePipeBN / 2) : kFp8MoePipeBN;

  constexpr std::uint32_t kAsBytes = static_cast<std::uint32_t>(kStages * kBM * kFp8MoePipeBK);
  constexpr std::uint32_t kBcBytes =
      static_cast<std::uint32_t>(kStages * kFp8MoePipeBN * kFp8MoePipeBK);
  constexpr std::uint32_t kBScBytes =
      static_cast<std::uint32_t>(kStages * kFp8MoePipeBN * sizeof(float));

  __shared__ __align__(16) std::uint8_t smem_raw[Fp8MmaGroupedSharedBytes<kBM, kStages>()];
  std::uint8_t* const as_base = smem_raw;
  std::uint8_t* const bc_base = as_base + kAsBytes;
  auto* const b_scales_base = reinterpret_cast<float*>(bc_base + kBcBytes);
  auto* const a_scales_base = reinterpret_cast<float*>(bc_base + kBcBytes + kBScBytes);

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
  const std::uint32_t grid_n = (a.outputs + kOutTileN - 1U) / kOutTileN;
  std::uint32_t actual_tiles = 0U;
  std::uint32_t iter_idx = 0U;
  std::uint32_t iter_end = 0U;
  std::uint32_t iter_step = 1U;
  if (use_descs) {
    actual_tiles = __ldg(a.tile_count);
    iter_end = actual_tiles * grid_n;
    iter_idx = (blockIdx.y * gridDim.x) + blockIdx.x;
    iter_step = gridDim.y * gridDim.x;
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
    std::uint32_t n0 = blockIdx.x * kOutTileN;
    if (use_descs) {
      // Expert-panel AlongN L2 tile swizzling: group kGroupM consecutive M-tiles
      // (typically belonging to the same expert) and sweep all grid_n N-tiles
      // so consecutive M-tiles reuse expert weights in L2 while all N-tiles
      // reuse the panel's activations in L2.
      constexpr std::uint32_t kGroupM = 4U;
      const std::uint32_t panel_size = kGroupM * grid_n;
      const std::uint32_t panel_id = iter_idx / panel_size;
      const std::uint32_t m_panel_base = panel_id * kGroupM;
      const std::uint32_t panel_m = min(kGroupM, actual_tiles - m_panel_base);
      const std::uint32_t in_panel = iter_idx - (panel_id * panel_size);
      const std::uint32_t n_tile = in_panel / panel_m;
      const std::uint32_t m_tile = m_panel_base + (in_panel % panel_m);
      n0 = n_tile * kOutTileN;
      const GroupedTileDesc d = a.tile_descs[m_tile];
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
    const std::uint32_t grid_cols = (w.k + 127U) >> 7U;
    const bool per_tensor_w = IsPerTensorOperand(w);
    const bool per_tensor_w2 = kGlu ? IsPerTensorOperand(w2) : per_tensor_w;
    const bool w_aligned16 = ((reinterpret_cast<std::uintptr_t>(w.data) & 15U) == 0U) &&
                             (!kGlu || ((reinterpret_cast<std::uintptr_t>(w2.data) & 15U) == 0U));
    const bool sorted_in = a.fp8_sorted_in;

    const std::uint8_t* a_row_ptr[kATiles];
#pragma unroll
    for (int i = 0; i < kATiles; ++i) {
      a_row_ptr[i] = nullptr;
      const std::uint32_t m = m0 + row0 + (static_cast<std::uint32_t>(i) * 64U);
      if (m < m_end) {
        if (sorted_in) {
          a_row_ptr[i] = a_q + (static_cast<std::uint64_t>(m) * w.k) + (col16 * 16U);
        } else {
          const std::int32_t pr = __ldg(a.pair_rows + m);
          if (pr >= 0 && static_cast<std::uint32_t>(pr) < a.x_rows) {
            a_row_ptr[i] = a_q + (static_cast<std::uint64_t>(pr) * w.k) + (col16 * 16U);
          }
        }
      }
    }

    const float* a_sc_row_ptr = nullptr;
    if (tid >= kFp8MoePipeBN && tid < static_cast<std::uint32_t>(kFp8MoePipeBN + kBM)) {
      const std::uint32_t r = tid - kFp8MoePipeBN;
      const std::uint32_t m = m0 + r;
      if (m < m_end) {
        if (sorted_in) {
          a_sc_row_ptr = a_sc + (static_cast<std::uint64_t>(m) * grid_cols);
        } else {
          const std::int32_t pr = __ldg(a.pair_rows + m);
          if (pr >= 0 && static_cast<std::uint32_t>(pr) < a.x_rows) {
            a_sc_row_ptr = a_sc + (static_cast<std::uint64_t>(pr) * grid_cols);
          }
        }
      }
    }

    // Runs the full pipelined K-loop for columns [n_sub, n_sub + (kGlu ? 64 : 128)).
    auto run_k_loop = [&](std::uint32_t n_sub, float (&c_out)[kMt][kNt][4]) {
      const float* b_scale_base = nullptr;
      std::uint32_t b_scale_step = 0U;
      if (tid < kFp8MoePipeBN) {
        const bool b_up = kGlu && ((tid & 16U) != 0U);
        const std::uint32_t bn = kGlu ? (n_sub + ((tid >> 5U) * 16U) + (tid & 15U)) : (n_sub + tid);
        if (bn < a.outputs) {
          const Operand& wb = b_up ? w2 : w;
          const std::uint32_t b_row = (b_up ? a.first2 : a.first) + bn;
          const bool per_tensor_b = b_up ? per_tensor_w2 : per_tensor_w;
          if (per_tensor_b) {
            const std::uint32_t proj = b_row < wb.rows_per_scale ? 0U : (b_row / wb.rows_per_scale);
            b_scale_base = reinterpret_cast<const float*>(wb.scales) + proj;
            b_scale_step = 0U;
          } else {
            b_scale_base = reinterpret_cast<const float*>(wb.scales) +
                           (static_cast<std::uint64_t>(b_row >> 7U) * grid_cols);
            b_scale_step = 1U;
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
          const std::uint32_t bn = kGlu ? (n_sub + ((r >> 5U) * 16U) + (r & 15U)) : (n_sub + r);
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
        if ((st & 1U) == 1U || (st + 1U == steps)) {
          const std::uint32_t k_grp = st >> 1U;
          if (tid < kFp8MoePipeBN) {
            if (b_scale_base != nullptr) {
              Fp8MoeCpAsync4(sc_stage(stage) + tid, b_scale_base + (k_grp * b_scale_step));
            } else {
              sc_stage(stage)[tid] = 0.0f;
            }
          } else if (tid < static_cast<std::uint32_t>(kFp8MoePipeBN + kBM)) {
            const std::uint32_t r = tid - kFp8MoePipeBN;
            if (a_sc_row_ptr != nullptr) {
              Fp8MoeCpAsync4(asc_stage(stage) + r, a_sc_row_ptr + k_grp);
            } else {
              asc_stage(stage)[r] = 0.0f;
            }
          }
        }
        Fp8MoeCpAsyncCommit();
      };

      float blk[kMt][kNt][4];
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
          for (int l = 0; l < 4; ++l) {
            c_out[mt][nt][l] = 0.0f;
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

        if ((st & 1U) == 1U || (st + 1U == steps)) {
          const float* const sc_cur = sc_stage(cur);
          const float* const asc_cur = asc_stage(cur);
          float2 bsc[kNt];
#pragma unroll
          for (int nt = 0; nt < kNt; ++nt) {
            const std::uint32_t c_loc =
                (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
            bsc[nt] = *reinterpret_cast<const float2*>(sc_cur + c_loc);
          }
          float asc0[kMt];
          float asc1[kMt];
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            const std::uint32_t r0 = (wm * static_cast<std::uint32_t>(kBM / 2)) +
                                     (static_cast<std::uint32_t>(mt) * 16U) + g;
            asc0[mt] = asc_cur[r0];
            asc1[mt] = asc_cur[r0 + 8U];
          }
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
              c_out[mt][nt][0] = fmaf(blk[mt][nt][0], asc0[mt] * bsc[nt].x, c_out[mt][nt][0]);
              c_out[mt][nt][1] = fmaf(blk[mt][nt][1], asc0[mt] * bsc[nt].y, c_out[mt][nt][1]);
              c_out[mt][nt][2] = fmaf(blk[mt][nt][2], asc1[mt] * bsc[nt].x, c_out[mt][nt][2]);
              c_out[mt][nt][3] = fmaf(blk[mt][nt][3], asc1[mt] * bsc[nt].y, c_out[mt][nt][3]);
              blk[mt][nt][0] = 0.0f;
              blk[mt][nt][1] = 0.0f;
              blk[mt][nt][2] = 0.0f;
              blk[mt][nt][3] = 0.0f;
            }
          }
        }
      }
      Fp8MoeCpAsyncWait<0>();
      __syncthreads();
    };

    const std::uint32_t tile_rows = min(m_end - m0, static_cast<std::uint32_t>(kBM));
    const std::uint32_t wm_off = wm * static_cast<std::uint32_t>(kBM / 2);

    if constexpr (kOutMode == Fp8OutMode::kQuantSorted) {
      // Pass 0: cols [n0, n0 + 64) -> save 16 GLU floats/thread in registers.
      float c[kMt][kNt][4];
      run_k_loop(n0, c);
      float glu0[kMt][kNt / 2][4];
#pragma unroll
      for (int nt = 0; nt < kNt / 2; ++nt) {
        const std::uint32_t col = (wn * 16U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
        const std::uint32_t n = n0 + col;
        const float rs_g0 = (n < a.outputs) ? RowScale(w, a.first + n) : 0.0f;
        const float rs_g1 = (n + 1U < a.outputs) ? RowScale(w, a.first + n + 1U) : 0.0f;
        const float rs_u0 = (n < a.outputs) ? RowScale(w2, a.first2 + n) : 0.0f;
        const float rs_u1 = (n + 1U < a.outputs) ? RowScale(w2, a.first2 + n + 1U) : 0.0f;
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          const auto& cg = c[mt][nt];
          const auto& cu = c[mt][nt + (kNt / 2)];
          glu0[mt][nt][0] = GroupedGluEval(a, cg[0] * rs_g0, cu[0] * rs_u0);
          glu0[mt][nt][1] = GroupedGluEval(a, cg[1] * rs_g1, cu[1] * rs_u1);
          glu0[mt][nt][2] = GroupedGluEval(a, cg[2] * rs_g0, cu[2] * rs_u0);
          glu0[mt][nt][3] = GroupedGluEval(a, cg[3] * rs_g1, cu[3] * rs_u1);
        }
      }

      // Pass 1: cols [n0 + 64, n0 + 128).
      const bool has_half1 = (n0 + 64U) < a.outputs;
      if (has_half1) {
        run_k_loop(n0 + 64U, c);
      }

      // Stage [kBM, 128] F32 in dead pipeline SMEM (+4 floats padding per row).
      constexpr std::uint32_t kStageCols = kFp8MoePipeBN + 4U;
      static_assert(static_cast<std::uint32_t>(kBM) * kStageCols * sizeof(float) <=
                    Fp8MmaGroupedSharedBytes<kBM, kStages>());
      auto* const smem_f32 = reinterpret_cast<float*>(smem_raw);
#pragma unroll
      for (int nt = 0; nt < kNt / 2; ++nt) {
        const std::uint32_t col = (wn * 16U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
        const std::uint32_t n1 = n0 + 64U + col;
        const float rs_g0 = (has_half1 && n1 < a.outputs) ? RowScale(w, a.first + n1) : 0.0f;
        const float rs_g1 =
            (has_half1 && (n1 + 1U) < a.outputs) ? RowScale(w, a.first + n1 + 1U) : 0.0f;
        const float rs_u0 = (has_half1 && n1 < a.outputs) ? RowScale(w2, a.first2 + n1) : 0.0f;
        const float rs_u1 =
            (has_half1 && (n1 + 1U) < a.outputs) ? RowScale(w2, a.first2 + n1 + 1U) : 0.0f;
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          const std::uint32_t r0 = wm_off + (static_cast<std::uint32_t>(mt) * 16U) + g;
          const std::uint32_t r1 = r0 + 8U;
          smem_f32[(r0 * kStageCols) + col] = glu0[mt][nt][0];
          smem_f32[(r0 * kStageCols) + col + 1U] = glu0[mt][nt][1];
          smem_f32[(r1 * kStageCols) + col] = glu0[mt][nt][2];
          smem_f32[(r1 * kStageCols) + col + 1U] = glu0[mt][nt][3];
          if (has_half1) {
            const auto& cg = c[mt][nt];
            const auto& cu = c[mt][nt + (kNt / 2)];
            smem_f32[(r0 * kStageCols) + 64U + col] =
                GroupedGluEval(a, cg[0] * rs_g0, cu[0] * rs_u0);
            smem_f32[(r0 * kStageCols) + 64U + col + 1U] =
                GroupedGluEval(a, cg[1] * rs_g1, cu[1] * rs_u1);
            smem_f32[(r1 * kStageCols) + 64U + col] =
                GroupedGluEval(a, cg[2] * rs_g0, cu[2] * rs_u0);
            smem_f32[(r1 * kStageCols) + 64U + col + 1U] =
                GroupedGluEval(a, cg[3] * rs_g1, cu[3] * rs_u1);
          } else {
            smem_f32[(r0 * kStageCols) + 64U + col] = 0.0f;
            smem_f32[(r0 * kStageCols) + 64U + col + 1U] = 0.0f;
            smem_f32[(r1 * kStageCols) + 64U + col] = 0.0f;
            smem_f32[(r1 * kStageCols) + 64U + col + 1U] = 0.0f;
          }
        }
      }
      __syncthreads();

      // Inline per-128-col E4M3 quantization matching QuantizeFp8GroupedInputKernel,
      // emitting coalesced 128B codes + FP32 scales + pair_out in contiguous sorted
      // order m = m0..m_end-1.
      const std::uint64_t out_q_bytes =
          ((static_cast<std::uint64_t>(a.pairs) * a.outputs) + 255ULL) & ~255ULL;
      const std::uint64_t out_sc_bytes =
          ((static_cast<std::uint64_t>(a.pairs) * (a.outputs >> 7U) * sizeof(float)) + 255ULL) &
          ~255ULL;
      auto* const out_q = reinterpret_cast<std::uint8_t*>(a.y);
      auto* const out_sc = reinterpret_cast<float*>(out_q + out_q_bytes);
      auto* const out_pair = reinterpret_cast<std::int32_t*>(out_q + out_q_bytes + out_sc_bytes);
      const std::uint32_t out_groups = a.outputs >> 7U;
      const std::uint32_t grp = n0 >> 7U;

      for (std::uint32_t r = warp_id; r < tile_rows; r += 8U) {
        const std::uint32_t m = m0 + r;
        const float4 v =
            *reinterpret_cast<const float4*>(smem_f32 + (r * kStageCols) + (lane << 2U));
        const bool bad = !(isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w));
        const bool row_nan = __any_sync(0xFFFFFFFFU, bad);
        float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFU, mx, off));
        }
        float s = fmaxf(mx, 1e-10f) * (1.0f / 448.0f);
        std::uint32_t word = 0U;
        if (row_nan) {
          s = nanf("");
        } else {
          const float inv_s = 1.0f / s;
          const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
              make_float2(v.x * inv_s, v.y * inv_s), __NV_SATFINITE, __NV_E4M3);
          const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
              make_float2(v.z * inv_s, v.w * inv_s), __NV_SATFINITE, __NV_E4M3);
          word = static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16U);
        }
        *reinterpret_cast<std::uint32_t*>(out_q + (static_cast<std::uint64_t>(m) * a.outputs) + n0 +
                                          (lane << 2U)) = word;
        if (lane == 0U) {
          out_sc[(static_cast<std::uint64_t>(m) * out_groups) + grp] = s;
          if (grp == 0U && a.pair_out != nullptr) {
            out_pair[m] = __ldg(a.pair_out + m);
          }
        }
      }
      if (iter_idx + iter_step < iter_end) {
        __syncthreads();
      }
      continue;
    }

    float c[kMt][kNt][4];
    run_k_loop(n0, c);

    if constexpr (kOutMode == Fp8OutMode::kCombine) {
      constexpr std::uint32_t kHalfM = static_cast<std::uint32_t>(kBM / 2);
      constexpr std::uint32_t kStageCols = kFp8MoePipeBN + 4U;
      static_assert(kHalfM * kStageCols * sizeof(float) <=
                    Fp8MmaGroupedSharedBytes<kBM, kStages>());
      auto* const smem_f32 = reinterpret_cast<float*>(smem_raw);
      auto row_weight = [&](std::uint32_t r) -> float {
        const std::uint32_t m = m0 + r;
        if (m >= m_end) return 0.0f;
        std::uint32_t slot = m;
        if (a.pair_out != nullptr) {
          const std::int32_t po = __ldg(a.pair_out + m);
          if (po < 0) return 0.0f;
          slot = static_cast<std::uint32_t>(po);
        }
        return (a.combine_weights != nullptr) ? __ldg(a.combine_weights + slot) : 1.0f;
      };
      const std::uint32_t n_halves = (tile_rows > kHalfM) ? 2U : 1U;
      for (std::uint32_t half_m = 0U; half_m < n_halves; ++half_m) {
        if (wm == half_m) {
          const std::uint32_t r_base = half_m * kHalfM;
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            const std::uint32_t sm_r0 = (static_cast<std::uint32_t>(mt) * 16U) + g;
            const std::uint32_t sm_r1 = sm_r0 + 8U;
            const float w0_wt = row_weight(r_base + sm_r0);
            const float w1_wt = row_weight(r_base + sm_r1);
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
              const std::uint32_t col =
                  (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
              const std::uint32_t n = n0 + col;
              const float s0 = (n < a.outputs) ? RowScale(w, a.first + n) : 0.0f;
              const float s1 = (n + 1U < a.outputs) ? RowScale(w, a.first + n + 1U) : 0.0f;
              smem_f32[(sm_r0 * kStageCols) + col] = c[mt][nt][0] * s0 * w0_wt;
              smem_f32[(sm_r0 * kStageCols) + col + 1U] = c[mt][nt][1] * s1 * w0_wt;
              smem_f32[(sm_r1 * kStageCols) + col] = c[mt][nt][2] * s0 * w1_wt;
              smem_f32[(sm_r1 * kStageCols) + col + 1U] = c[mt][nt][3] * s1 * w1_wt;
            }
          }
        }
        __syncthreads();
        constexpr std::uint32_t kRowsPerWarp = kHalfM / 8U;
        for (std::uint32_t dr = 0U; dr < kRowsPerWarp; ++dr) {
          const std::uint32_t sm_r = (warp_id * kRowsPerWarp) + dr;
          const std::uint32_t m = m0 + (half_m * kHalfM) + sm_r;
          if (m >= m_end) continue;
          std::uint32_t slot = m;
          if (a.pair_out != nullptr) {
            const std::int32_t po = __ldg(a.pair_out + m);
            if (po < 0) continue;
            slot = static_cast<std::uint32_t>(po);
          }
          const std::uint32_t tok = slot / a.combine_used;
          if (tok >= a.y_rows) continue;
          float* const row_dst = a.y + (static_cast<std::uint64_t>(tok) * a.y_stride) + n0;
          const float* const row_sm = smem_f32 + (sm_r * kStageCols);
#pragma unroll
          for (std::uint32_t qn = 0U; qn < 4U; ++qn) {
            const std::uint32_t col = (qn * 32U) + lane;
            if (n0 + col < a.outputs) {
              Fp8MoeRedAddF32(row_dst + col, row_sm[col]);
            }
          }
        }
        __syncthreads();
      }
      continue;
    }

    if constexpr (kOutMode == Fp8OutMode::kBf16) {
      constexpr std::uint32_t kSmCols = kFp8MoePipeBN + 8U;  // +16B bank-conflict-free padding
      static_assert(static_cast<std::uint32_t>(kBM) * kSmCols * sizeof(__nv_bfloat16) <=
                    Fp8MmaGroupedSharedBytes<kBM, kStages>());
      auto* const smem_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t col = (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
        const std::uint32_t n = n0 + col;
        const float rs0 = (n < a.outputs) ? RowScale(w, a.first + n) : 0.0f;
        const float rs1 = (n + 1U < a.outputs) ? RowScale(w, a.first + n + 1U) : 0.0f;
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          const std::uint32_t r0 = wm_off + (static_cast<std::uint32_t>(mt) * 16U) + g;
          float v0 = c[mt][nt][0] * rs0;
          float v1 = c[mt][nt][1] * rs1;
          float v2 = c[mt][nt][2] * rs0;
          float v3 = c[mt][nt][3] * rs1;
          if constexpr (kRelu2) {
            v0 = v0 > 0.0f ? (v0 * v0) : 0.0f;
            v1 = v1 > 0.0f ? (v1 * v1) : 0.0f;
            v2 = v2 > 0.0f ? (v2 * v2) : 0.0f;
            v3 = v3 > 0.0f ? (v3 * v3) : 0.0f;
          }
          *reinterpret_cast<std::uint32_t*>(smem_bf16 + (r0 * kSmCols) + col) =
              Fp8MoePackBf16Pair(v0, v1);
          *reinterpret_cast<std::uint32_t*>(smem_bf16 + ((r0 + 8U) * kSmCols) + col) =
              Fp8MoePackBf16Pair(v2, v3);
        }
      }
      __syncthreads();
      const bool full_n = (n0 + kFp8MoePipeBN) <= a.outputs;
      const bool stream_out = a.y_rows >= 512U;
      auto* const y_bf16_base = static_cast<__nv_bfloat16*>(a.y_bf16);
      for (std::uint32_t r = warp_id; r < tile_rows; r += 8U) {
        const std::uint32_t m = m0 + r;
        std::uint32_t out = m;
        if (a.pair_out != nullptr) {
          const std::int32_t po = __ldg(a.pair_out + m);
          if (po < 0) continue;
          out = static_cast<std::uint32_t>(po);
        }
        if (out >= a.y_rows) continue;
        __nv_bfloat16* const row_dst =
            y_bf16_base + (static_cast<std::uint64_t>(out) * a.y_stride) + n0;
        const __nv_bfloat16* const row_sm = smem_bf16 + (r * kSmCols);
        const std::uint32_t col = lane * 4U;
        if (full_n && ((reinterpret_cast<std::uintptr_t>(row_dst) & 7U) == 0U)) {
          const uint2 v = *reinterpret_cast<const uint2*>(row_sm + col);
          if (stream_out) {
            __stcs(reinterpret_cast<uint2*>(row_dst + col), v);
          } else {
            *reinterpret_cast<uint2*>(row_dst + col) = v;
          }
        } else {
#pragma unroll
          for (std::uint32_t j = 0U; j < 4U; ++j) {
            if (n0 + col + j < a.outputs) row_dst[col + j] = row_sm[col + j];
          }
        }
      }
      if (iter_idx + iter_step < iter_end) {
        __syncthreads();
      }
      continue;
    }

    // kF32: SMEM-staged half-tile coalesced F32 streaming stores (512B plain / 256B GLU).
    {
      constexpr std::uint32_t kHalfM = static_cast<std::uint32_t>(kBM / 2);
      constexpr std::uint32_t kStageCols = kOutTileN + 4U;
      static_assert(kHalfM * kStageCols * sizeof(float) <=
                    Fp8MmaGroupedSharedBytes<kBM, kStages>());
      auto* const smem_f32 = reinterpret_cast<float*>(smem_raw);
      const bool full_n = (n0 + kOutTileN) <= a.outputs;
      const bool stream_out = a.y_rows >= 512U;
      const std::uint32_t n_halves = (tile_rows > kHalfM) ? 2U : 1U;

      for (std::uint32_t half_m = 0U; half_m < n_halves; ++half_m) {
        if (wm == half_m) {
          if constexpr (kGlu) {
#pragma unroll
            for (int nt = 0; nt < kNt / 2; ++nt) {
              const std::uint32_t col =
                  (wn * 16U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
              const std::uint32_t n = n0 + col;
              const float rs_g0 = (n < a.outputs) ? RowScale(w, a.first + n) : 0.0f;
              const float rs_g1 = (n + 1U < a.outputs) ? RowScale(w, a.first + n + 1U) : 0.0f;
              const float rs_u0 = (n < a.outputs) ? RowScale(w2, a.first2 + n) : 0.0f;
              const float rs_u1 = (n + 1U < a.outputs) ? RowScale(w2, a.first2 + n + 1U) : 0.0f;
#pragma unroll
              for (int mt = 0; mt < kMt; ++mt) {
                const std::uint32_t sm_r0 = (static_cast<std::uint32_t>(mt) * 16U) + g;
                const std::uint32_t sm_r1 = sm_r0 + 8U;
                const auto& cg = c[mt][nt];
                const auto& cu = c[mt][nt + (kNt / 2)];
                smem_f32[(sm_r0 * kStageCols) + col] =
                    GroupedGluEval(a, cg[0] * rs_g0, cu[0] * rs_u0);
                smem_f32[(sm_r0 * kStageCols) + col + 1U] =
                    GroupedGluEval(a, cg[1] * rs_g1, cu[1] * rs_u1);
                smem_f32[(sm_r1 * kStageCols) + col] =
                    GroupedGluEval(a, cg[2] * rs_g0, cu[2] * rs_u0);
                smem_f32[(sm_r1 * kStageCols) + col + 1U] =
                    GroupedGluEval(a, cg[3] * rs_g1, cu[3] * rs_u1);
              }
            }
          } else {
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
              const std::uint32_t col =
                  (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
              const std::uint32_t n = n0 + col;
              const float rs0 = (n < a.outputs) ? RowScale(w, a.first + n) : 0.0f;
              const float rs1 = (n + 1U < a.outputs) ? RowScale(w, a.first + n + 1U) : 0.0f;
#pragma unroll
              for (int mt = 0; mt < kMt; ++mt) {
                const std::uint32_t sm_r0 = (static_cast<std::uint32_t>(mt) * 16U) + g;
                const std::uint32_t sm_r1 = sm_r0 + 8U;
                float v0 = c[mt][nt][0] * rs0;
                float v1 = c[mt][nt][1] * rs1;
                float v2 = c[mt][nt][2] * rs0;
                float v3 = c[mt][nt][3] * rs1;
                if constexpr (kRelu2) {
                  v0 = v0 > 0.0f ? (v0 * v0) : 0.0f;
                  v1 = v1 > 0.0f ? (v1 * v1) : 0.0f;
                  v2 = v2 > 0.0f ? (v2 * v2) : 0.0f;
                  v3 = v3 > 0.0f ? (v3 * v3) : 0.0f;
                }
                smem_f32[(sm_r0 * kStageCols) + col] = v0;
                smem_f32[(sm_r0 * kStageCols) + col + 1U] = v1;
                smem_f32[(sm_r1 * kStageCols) + col] = v2;
                smem_f32[(sm_r1 * kStageCols) + col + 1U] = v3;
              }
            }
          }
        }
        __syncthreads();
        constexpr std::uint32_t kRowsPerWarp = kHalfM / 8U;
        for (std::uint32_t dr = 0U; dr < kRowsPerWarp; ++dr) {
          const std::uint32_t sm_r = (warp_id * kRowsPerWarp) + dr;
          const std::uint32_t m = m0 + (half_m * kHalfM) + sm_r;
          if (m >= m_end) continue;
          std::uint32_t out = m;
          if (a.pair_out != nullptr) {
            const std::int32_t po = __ldg(a.pair_out + m);
            if (po < 0) continue;
            out = static_cast<std::uint32_t>(po);
          }
          if (out >= a.y_rows) continue;
          float* const row_dst = a.y + (static_cast<std::uint64_t>(out) * a.y_stride) + n0;
          const float* const row_sm = smem_f32 + (sm_r * kStageCols);
          if constexpr (kGlu) {
            const std::uint32_t col = lane * 2U;
            if (full_n && ((reinterpret_cast<std::uintptr_t>(row_dst) & 7U) == 0U)) {
              const float2 v = *reinterpret_cast<const float2*>(row_sm + col);
              if (stream_out) {
                __stcs(reinterpret_cast<float2*>(row_dst + col), v);
              } else {
                *reinterpret_cast<float2*>(row_dst + col) = v;
              }
            } else {
              if (n0 + col < a.outputs) row_dst[col] = row_sm[col];
              if (n0 + col + 1U < a.outputs) row_dst[col + 1U] = row_sm[col + 1U];
            }
          } else {
            const std::uint32_t col = lane * 4U;
            if (full_n && ((reinterpret_cast<std::uintptr_t>(row_dst) & 15U) == 0U)) {
              const float4 v = *reinterpret_cast<const float4*>(row_sm + col);
              if (stream_out) {
                __stcs(reinterpret_cast<float4*>(row_dst + col), v);
              } else {
                *reinterpret_cast<float4*>(row_dst + col) = v;
              }
            } else {
#pragma unroll
              for (std::uint32_t j = 0U; j < 4U; ++j) {
                if (n0 + col + j < a.outputs) row_dst[col + j] = row_sm[col + j];
              }
            }
          }
        }
        __syncthreads();
      }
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

template <int kBM, int kStages, bool kGlu, Fp8OutMode kOutMode, bool kRelu2 = false>
void LaunchFp8MmaGroupedInst(const Args& a, const std::uint8_t* a_q, const float* a_sc,
                             cudaStream_t s) {
  static_assert(Fp8MmaGroupedSharedBytes<kBM, kStages>() <= (48U * 1024U));
  constexpr std::uint32_t kOutTileN =
      (kGlu && kOutMode != Fp8OutMode::kQuantSorted) ? (kFp8MoePipeBN / 2) : kFp8MoePipeBN;
  const std::uint32_t grid_n = (a.outputs + kOutTileN - 1U) / kOutTileN;
  if (a.tile_descs != nullptr && a.tile_m == static_cast<std::uint32_t>(kBM)) {
    const std::uint64_t max_tiles = MaxGroupedTiles(a.pairs, a.experts_count, kBM);
    if (max_tiles == 0) return;
    const std::uint32_t grid_y =
        static_cast<std::uint32_t>(std::min<std::uint64_t>(max_tiles, 65535ULL));
    const dim3 grid(grid_n, grid_y, 1U);
    Fp8MmaGroupedPipeKernel<kBM, kStages, kGlu, kOutMode, kRelu2>
        <<<grid, kFp8MoePipeThreads, 0, s>>>(a, a_q, a_sc);
  } else {
    Args fallback = a;
    fallback.tile_descs = nullptr;
    fallback.tile_count = nullptr;
    const dim3 grid(grid_n, Fp8GroupedSplitM(a.pairs, a.experts_count, kBM), a.experts_count);
    Fp8MmaGroupedPipeKernel<kBM, kStages, kGlu, kOutMode, kRelu2>
        <<<grid, kFp8MoePipeThreads, 0, s>>>(fallback, a_q, a_sc);
  }
}

template <bool kGlu, Fp8OutMode kOutMode, bool kRelu2 = false>
Status LaunchFp8MmaGroupedW8A8(const Args& a, cudaStream_t s) {
  const std::uint8_t* a_q = nullptr;
  const float* a_sc = nullptr;
  if (a.fp8_sorted_in) {
    const std::uint64_t q_bytes =
        ((static_cast<std::uint64_t>(a.pairs) * a.w.k) + 255ULL) & ~255ULL;
    a_q = reinterpret_cast<const std::uint8_t*>(a.x);
    a_sc = reinterpret_cast<const float*>(a_q + q_bytes);
  } else {
    const std::uint64_t q_bytes =
        ((static_cast<std::uint64_t>(a.x_rows) * a.w.k) + 255ULL) & ~255ULL;
    auto* const q_dst = static_cast<std::uint8_t*>(a.prepared);
    auto* const sc_dst = reinterpret_cast<float*>(q_dst + q_bytes);
    const std::uint64_t groups = static_cast<std::uint64_t>(a.x_rows) * ((a.w.k + 127U) >> 7U);
    const std::uint32_t q_blocks =
        static_cast<std::uint32_t>(std::min<std::uint64_t>((groups + 7ULL) / 8ULL, 65535ULL));
    if (q_blocks > 0U) {
      QuantizeFp8GroupedInputKernel<<<q_blocks, 256, 0, s>>>(a.x, a.x_stride, a.x_rows, a.w.k,
                                                             q_dst, sc_dst);
    }
    a_q = q_dst;
    a_sc = sc_dst;
  }

  // BM=64, kStages=3 gives 2 CTAs/SM, true multi-stage pipelining (wait_group 1),
  // and 38.25 KiB SMEM (<= 48 KiB default) for all sm_89+ / sm_120+ GPUs.
  LaunchFp8MmaGroupedInst<64, 3, kGlu, kOutMode, kRelu2>(a, a_q, a_sc, s);
  return Launched(kOutMode == Fp8OutMode::kCombine
                      ? "llmp.decode.grouped_combine"
                      : ((kGlu || kRelu2) ? "llmp.decode.grouped_glu" : "llmp.decode.grouped"));
}

}  // namespace

Status LaunchFp8ScaledGrouped(const Args& a, Stream stream) {
  auto* const s = static_cast<cudaStream_t>(stream);
  // Decode (1..8 tokens) and 16-row verify batches (tile_rows == 16): streaming
  // warp-level block-FP8 MoE GEMV avoids slow unspecialized TileKernel<16>.
  // tile_form == 1 explicitly requests the TileKernel reference path.
  const bool vec_rows =
      (a.rows >= 1 && a.rows <= 8 &&
       (a.grouped_vector || a.rows <= GroupedVectorRows(DecoderId::kFp8ScaledSplit, a.w.k))) ||
      (a.rows == 0 && a.tile_rows == 16 && a.tile_form != 1U);
  if (a.y_bf16 == nullptr && !a.fp8_sorted_in && (a.w.k % kSegment) == 0 && vec_rows) {
    if (a.rows == 1) return LaunchFp8GroupedVecPlain<1, 4>(a, s);
    if (a.rows == 2) return LaunchFp8GroupedVecPlain<2, 2>(a, s);
    return LaunchFp8GroupedVecPlain<4, 2>(a, s);
  }
  // Prefill (tile_rows == 64): native kHwFp8 W8A8 Tensor-Core grouped GEMM.
  const bool have_input =
      a.fp8_sorted_in ||
      (a.prepared != nullptr && a.prepared_bytes >= Fp8GroupedW8A8ScratchBytes(a.x_rows, a.w.k));
  if (a.fp8_w8a8 && a.tile_rows == 64 && Fp8MmaOperandFits(a.w) && have_input &&
      Fp8MmaImageSupported()) {
    if (a.y_bf16 != nullptr) {
      return LaunchFp8MmaGroupedW8A8<false, Fp8OutMode::kBf16>(a, s);
    }
    return LaunchFp8MmaGroupedW8A8<false, Fp8OutMode::kF32>(a, s);
  }
  if (a.y_bf16 != nullptr || a.fp8_sorted_in) {
    return std::unexpected(
        "grouped: FP8 BF16 output or sorted FP8 input requires kHwFp8 W8A8 prefill path");
  }
  // W8A16 prefill fallback: 2-stage double-buffered BF16 MMA GroupedPipeKernel.
  if (a.tile_rows == 64 && a.tile_form != 1U) {
    GroupedPipeKernel<Fp8ScaledSplit, false><<<dim3(Blocks(a.outputs, 128U), a.experts_count,
                                                    GroupedPipeSplit(a.pairs, a.experts_count)),
                                               256, 0, s>>>(a);
    return Launched("llmp.decode.grouped");
  }
  return LaunchGrouped<Fp8ScaledSplit>(a, stream);
}

Status LaunchFp8ScaledGroupedGlu(const Args& a, Stream stream) {
  auto* const s = static_cast<cudaStream_t>(stream);
  // Ungated kRelu2 (ir::GluKind::kRelu2 == 7): up_proj + max(x, 0)^2 epilogue.
  if (a.glu == 7U && !a.fp8_sorted_out) {
    Args up_a = a;
    if (a.experts2 != nullptr) {
      up_a.experts = a.experts2;
      up_a.w = a.w2;
      up_a.first = a.first2;
    }
    const bool relu2_vec =
        (up_a.rows >= 1 && up_a.rows <= 8 &&
         (up_a.grouped_vector ||
          up_a.rows <= GroupedVectorRows(DecoderId::kFp8ScaledSplit, up_a.w.k))) ||
        (up_a.rows == 0 && up_a.tile_rows == 16 && up_a.tile_form != 1U);
    if (up_a.y_bf16 == nullptr && !up_a.fp8_sorted_in && (up_a.w.k % kSegment) == 0 && relu2_vec) {
      if (up_a.rows == 1) return LaunchFp8GroupedVecPlain<1, 4, true>(up_a, s);
      if (up_a.rows == 2) return LaunchFp8GroupedVecPlain<2, 2, true>(up_a, s);
      return LaunchFp8GroupedVecPlain<4, 2, true>(up_a, s);
    }
    const bool have_input =
        up_a.fp8_sorted_in ||
        (up_a.prepared != nullptr &&
         up_a.prepared_bytes >= Fp8GroupedW8A8ScratchBytes(up_a.x_rows, up_a.w.k));
    if (up_a.fp8_w8a8 && up_a.tile_rows == 64 && Fp8MmaOperandFits(up_a.w) && have_input &&
        Fp8MmaImageSupported()) {
      if (up_a.y_bf16 != nullptr) {
        return LaunchFp8MmaGroupedW8A8<false, Fp8OutMode::kBf16, true>(up_a, s);
      }
      return LaunchFp8MmaGroupedW8A8<false, Fp8OutMode::kF32, true>(up_a, s);
    }
    return std::unexpected("grouped relu2: requires vector decode rows or kHwFp8 W8A8 prefill");
  }
  // Decode (1..8 tokens): streaming warp-level fused Gate+Up+GLU MoE GEMV.
  if (!a.fp8_sorted_out && a.rows >= 1 && a.rows <= 8 && a.experts2 != nullptr &&
      SupportedGroupedGlu(a.glu) && (a.w.k % kSegment) == 0 &&
      (a.grouped_vector || a.rows <= GroupedVectorRows(DecoderId::kFp8ScaledSplit, a.w.k))) {
    if (a.rows == 1) return LaunchFp8GroupedVecGlu<1, 2>(a, s);
    if (a.rows == 2) return LaunchFp8GroupedVecGlu<2, 2>(a, s);
    return LaunchFp8GroupedVecGlu<4, 1>(a, s);
  }
  // Prefill (tile_rows == 64): native kHwFp8 W8A8 fused Gate+Up+GLU grouped GEMM.
  if (a.fp8_w8a8 && a.tile_rows == 64 && a.experts2 != nullptr && SupportedGroupedGlu(a.glu) &&
      Fp8MmaOperandFits(a.w) && Fp8MmaOperandFits(a.w2) && a.prepared != nullptr &&
      a.prepared_bytes >= Fp8GroupedW8A8ScratchBytes(a.x_rows, a.w.k) && Fp8MmaImageSupported()) {
    if (a.fp8_sorted_out) {
      if ((a.outputs & 127U) != 0U) {
        return std::unexpected(
            "grouped glu: sorted FP8 quantized output requires outputs to be a multiple of 128");
      }
      return LaunchFp8MmaGroupedW8A8<true, Fp8OutMode::kQuantSorted>(a, s);
    }
    return LaunchFp8MmaGroupedW8A8<true, Fp8OutMode::kF32>(a, s);
  }
  if (a.fp8_sorted_out) {
    return std::unexpected(
        "grouped glu: sorted FP8 quantized output requires kHwFp8 W8A8 prefill path");
  }
  // W8A16 prefill fallback: 2-stage double-buffered BF16 MMA GroupedPipeKernel.
  if (a.tile_rows == 64 && a.experts2 != nullptr && SupportedGroupedGlu(a.glu)) {
    GroupedPipeKernel<Fp8ScaledSplit, true><<<dim3(Blocks(a.outputs, 64U), a.experts_count,
                                                   GroupedPipeSplit(a.pairs, a.experts_count)),
                                              256, 0, s>>>(a);
    return Launched("llmp.decode.grouped_glu");
  }
  return LaunchGroupedGlu<Fp8ScaledSplit>(a, stream);
}

Status LaunchFp8ScaledGroupedCombine(const Args& a, Stream stream) {
  const bool have_input =
      a.fp8_sorted_in ||
      (a.prepared != nullptr && a.prepared_bytes >= Fp8GroupedW8A8ScratchBytes(a.x_rows, a.w.k));
  if (!a.fp8_w8a8 || a.tile_rows != 64 || !Fp8MmaOperandFits(a.w) || !have_input ||
      !Fp8MmaImageSupported() || a.y == nullptr || a.y_bf16 != nullptr || a.combine_used == 0 ||
      a.combine_weights == nullptr) {
    return std::unexpected("grouped combine: requires kHwFp8 W8A8 Fp8ScaledSplit at 64-row tiles");
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  const std::uint64_t total_elems = static_cast<std::uint64_t>(a.y_rows) * a.outputs;
  if (a.combine_shared != nullptr) {
    const std::uint32_t cols4 = (a.outputs + 3U) / 4U;
    const std::uint64_t total4 = static_cast<std::uint64_t>(a.y_rows) * cols4;
    constexpr std::uint32_t kInitThreads = 256U;
    const std::uint32_t blocks =
        static_cast<std::uint32_t>((total4 + kInitThreads - 1ULL) / kInitThreads);
    if (blocks > 0U) {
      Fp8MoeCombineInitKernel<<<blocks, kInitThreads, 0, s>>>(
          a.combine_shared, a.combine_shared_gate, a.y, a.outputs, a.y_stride, a.y_rows, cols4);
    }
  } else {
    const cudaError_t err =
        (a.y_stride == a.outputs)
            ? cudaMemsetAsync(a.y, 0, total_elems * sizeof(float), s)
            : cudaMemset2DAsync(a.y, static_cast<std::size_t>(a.y_stride) * sizeof(float), 0,
                                static_cast<std::size_t>(a.outputs) * sizeof(float), a.y_rows, s);
    if (err != cudaSuccess) {
      return std::unexpected(std::string("grouped combine: cudaMemsetAsync failed: ") +
                             cudaGetErrorString(err));
    }
  }
  return LaunchFp8MmaGroupedW8A8<false, Fp8OutMode::kCombine>(a, s);
}

}  // namespace llmp::kernels::decode
