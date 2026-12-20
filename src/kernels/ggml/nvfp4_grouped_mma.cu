// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// Native Blackwell (sm_120a/sm_121a) m16n8k64 NVFP4 Grouped MMA kernels
// (nvfp4_grouped_mma.cuh):
//   - Operand A = weights (m16 -> BN = 64/128 weight rows), reading CUTLASS
//     128x4 swizzled scale atoms directly via 16B cp.async.cg.
//   - Operand B = activations (n8 -> BM = 8/16/32 token slots), reading linear
//     [slots, K/16] UE4M3 scales directly via 4B cp.async.ca (zero 128-row
//     scale-atom padding, zero cudaMemsetAsync).
//   - Compacted M-tile worklist skipping m_e == 0 empty experts completely.
//   - 2-CTA/SM cp.async pipelined mainloop (<= 45 KiB SMEM, 0 register spills).
//   - Optional fused Gate+Up -> SwiGLU / GeGLU-tanh / softcap-SwiGLU / ReLU2
//     -> NVFP4 quantization epilogue directly into linear codes + linear scales.

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "common.cuh"
#include "kernels/device/cuda_smem_cache.cuh"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/moe_cutlass.h"
#include "kernels/ggml/nvfp4_grouped_mma.cuh"

namespace llmp::kernels::ggml::moe {
namespace {

constexpr int kThreads = 256;                          // 8 warps
constexpr int kBK = 256;                               // 4 x m16n8k64 steps per K-stage
constexpr int kBKBytes = kBK / 2;                      // 128 bytes of E2M1 codes per row
[[maybe_unused]] constexpr int kBKU4 = kBKBytes / 16;  // 8 uint4 chunks per row
constexpr int kKSteps = kBK / 64;                      // 4 scale steps per K-stage
[[maybe_unused]] constexpr int kSub = 16;              // NVFP4 block size

struct MTileDesc {
  std::int32_t expert;
  std::int32_t row_start;
  std::int32_t row_count;
};

constexpr std::size_t Round256(std::size_t bytes) { return (bytes + 255U) / 256U * 256U; }

int MaxMTiles(int groups, int slots, int bm) {
  if (groups <= 0 || slots <= 0 || bm <= 0) {
    return 1;
  }
  const int non_empty = std::min(groups, slots);
  return std::max(1, std::min(slots, non_empty + (slots / bm)));
}

// Compact M-tile worklist builder: emits only non-empty experts (m_e > 0).
__global__ void __launch_bounds__(kThreads)
    BuildMTileWorklistKernel(const std::int32_t* __restrict__ offsets, int groups, int bm,
                             std::int32_t* __restrict__ total_m_tiles,
                             MTileDesc* __restrict__ worklist) {
  __shared__ int warp_sums[8];
  __shared__ int chunk_base;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (tid == 0) {
    chunk_base = 0;
  }
  __syncthreads();
  for (int e0 = 0; e0 < groups; e0 += kThreads) {
    const int e = e0 + tid;
    int start_e = 0;
    int m_e = 0;
    int tiles_e = 0;
    if (e < groups) {
      start_e = offsets[e];
      m_e = offsets[e + 1] - start_e;
      if (m_e > 0) {
        tiles_e = (m_e + bm - 1) / bm;
      }
    }
    int v = tiles_e;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, v, off);
      if (lane >= off) {
        v += n;
      }
    }
    if (lane == 31) {
      warp_sums[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
      int w = (lane < 8) ? warp_sums[lane] : 0;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, w, off);
        if (lane >= off) {
          w += n;
        }
      }
      if (lane < 8) {
        warp_sums[lane] = w;
      }
    }
    __syncthreads();
    const int warp_off = (warp > 0) ? warp_sums[warp - 1] : 0;
    const int tile_off = chunk_base + warp_off + (v - tiles_e);
    for (int t = 0; t < tiles_e; ++t) {
      const int r0 = start_e + (t * bm);
      const int rc = min(bm, (start_e + m_e) - r0);
      worklist[tile_off + t] = MTileDesc{e, r0, rc};
    }
    __syncthreads();
    if (tid == 0) {
      chunk_base += warp_sums[7];
    }
    __syncthreads();
  }
  if (tid == 0) {
    *total_m_tiles = chunk_base;
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

__device__ __forceinline__ void CpAsyncCg16(void* smem_ptr, const void* gmem_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr)
               : "memory");
}

__device__ __forceinline__ void CpAsyncCg16Zero(void* smem_ptr, const void* gmem_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(smem_addr), "l"(gmem_ptr)
               : "memory");
}

__device__ __forceinline__ void CpAsyncCa4(void* smem_ptr, const void* gmem_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr), "l"(gmem_ptr)
               : "memory");
}

__device__ __forceinline__ void CpAsyncCa4Zero(void* smem_ptr, const void* gmem_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, 0;\n" ::"r"(smem_addr), "l"(gmem_ptr)
               : "memory");
}

__device__ __forceinline__ void CpAsyncCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kPending>
__device__ __forceinline__ void CpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}

// Blackwell sm_120a/sm_121a NVFP4 block-scaled MMA:
//   D[16, 8] (F32) += A[16, 64] (E2M1, 4x UE4M3) * B[8, 64]^T (E2M1, 4x UE4M3).
__device__ __forceinline__ void MmaNvfp4(float d[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sfa,
                                         uint32_t sfb) {
  const uint16_t bid_a = 0;
  const uint16_t tid_a = 0;
  const uint16_t bid_b = 0;
  const uint16_t tid_b = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1."
      "e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"(bid_a), "h"(tid_a),
        "r"(sfb), "h"(bid_b), "h"(tid_b));
}

__device__ __forceinline__ float Silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float Sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float GeluTanh(float x) {
  constexpr float kAlpha = 0.79788456080286535588f;
  constexpr float kBeta = 0.044715f;
  return 0.5f * x * (1.0f + tanhf(kAlpha * x * (1.0f + (kBeta * x * x))));
}

// GGML quantize_mmq_nvfp4's squared error search (MIT), matching llmp_moe.cu.
__device__ __forceinline__ float Nvfp4ScaleError(const float vals[kSub], const float inv_col_scale,
                                                 const float inv_scale, const float scale) {
  const float scale_dequant = 2.0f * scale;
  float err = 0.0f;
#pragma unroll
  for (int k = 0; k < kSub; k += 4) {
    const float v0 = vals[k + 0] * inv_col_scale;
    const float v1 = vals[k + 1] * inv_col_scale;
    const float v2 = vals[k + 2] * inv_col_scale;
    const float v3 = vals[k + 3] * inv_col_scale;
    const __nv_fp4x4_e2m1 q(
        make_float4(v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale));
    const __nv_fp4x4_storage_t q_storage = q.__x;
    const auto q_lo = static_cast<__nv_fp4x2_storage_t>(q_storage);
    const auto q_hi = static_cast<__nv_fp4x2_storage_t>(q_storage >> 8U);
    const __half2_raw hraw2_lo = __nv_cvt_fp4x2_to_halfraw2(q_lo, __NV_E2M1);
    const __half2_raw hraw2_hi = __nv_cvt_fp4x2_to_halfraw2(q_hi, __NV_E2M1);
    const float2 dq_lo = __half22float2(static_cast<__half2>(hraw2_lo));
    const float2 dq_hi = __half22float2(static_cast<__half2>(hraw2_hi));
    const float err0 = fabsf(v0) - fabsf(dq_lo.x) * scale_dequant;
    const float err1 = fabsf(v1) - fabsf(dq_lo.y) * scale_dequant;
    const float err2 = fabsf(v2) - fabsf(dq_hi.x) * scale_dequant;
    const float err3 = fabsf(v3) - fabsf(dq_hi.y) * scale_dequant;
    err = fmaf(err0, err0, err);
    err = fmaf(err1, err1, err);
    err = fmaf(err2, err2, err);
    err = fmaf(err3, err3, err);
  }
  return err;
}

__device__ __forceinline__ std::uint8_t QuantizeBlockLinear(const float vals[kSub],
                                                            float inv_col_scale, uint2& codes) {
  float amax_sub = 0.0f;
#pragma unroll
  for (int k = 0; k < kSub; ++k) {
    amax_sub = fmaxf(amax_sub, fabsf(vals[k] * inv_col_scale));
  }
  if (amax_sub == 0.0f) {
    codes = make_uint2(0u, 0u);
    return 0;
  }
  constexpr int kOffsets[5] = {0, -1, 1, -2, 2};
  const int first = static_cast<int>(ggml_cuda_fp32_to_ue4m3(amax_sub / 6.0f));
  auto code = static_cast<std::uint8_t>(first);
  float scale = ggml_cuda_ue4m3_to_fp32(code);
  float best = Nvfp4ScaleError(vals, inv_col_scale, scale > 0.0f ? 0.5f / scale : 0.0f, scale);
#pragma unroll
  for (int i = 1; i < 5; ++i) {
    const int test = first + kOffsets[i];
    if (test < 0 || test > 0x7e) {
      continue;
    }
    const float test_scale = ggml_cuda_ue4m3_to_fp32(static_cast<std::uint8_t>(test));
    const float err = Nvfp4ScaleError(vals, inv_col_scale,
                                      test_scale > 0.0f ? 0.5f / test_scale : 0.0f, test_scale);
    if (err < best) {
      best = err;
      code = static_cast<std::uint8_t>(test);
      scale = test_scale;
    }
  }
  const float inv_scale = scale > 0.0f ? 0.5f / scale : 0.0f;
  const float s = inv_col_scale * inv_scale;
  std::uint32_t words[2];
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    const __nv_fp4x4_e2m1 lo(make_float4(vals[(8 * w) + 0] * s, vals[(8 * w) + 1] * s,
                                         vals[(8 * w) + 2] * s, vals[(8 * w) + 3] * s));
    const __nv_fp4x4_e2m1 hi(make_float4(vals[(8 * w) + 4] * s, vals[(8 * w) + 5] * s,
                                         vals[(8 * w) + 6] * s, vals[(8 * w) + 7] * s));
    words[w] = static_cast<std::uint32_t>(lo.__x) | (static_cast<std::uint32_t>(hi.__x) << 16U);
  }
  codes = make_uint2(words[0], words[1]);
  return code;
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

// Stage SMEM layout helper for Nvfp4GroupedGemmKernel.
template <int kBN, int kBM>
struct GemmStageLayout {
  static constexpr std::size_t kWCodeBytes = static_cast<std::size_t>(kBN) * kBKBytes;
  static constexpr std::size_t kWScaleBytes = static_cast<std::size_t>(kKSteps) * 512U;
  static constexpr std::size_t kACodeBytes = static_cast<std::size_t>(kBM) * kBKBytes;
  static constexpr std::size_t kAScaleBytes = static_cast<std::size_t>(kBM) * kKSteps * 4U;
  static constexpr std::size_t kWScaleOff = kWCodeBytes;
  static constexpr std::size_t kACodeOff = kWScaleOff + kWScaleBytes;
  static constexpr std::size_t kAScaleOff = kACodeOff + kACodeBytes;
  static constexpr std::size_t kStageBytes = kAScaleOff + kAScaleBytes;
};

template <int kBN, int kBM, int kStages, int kMinBlocks, bool kOutF32>
__launch_bounds__(kThreads, kMinBlocks) __global__ void Nvfp4GroupedGemmKernel(
    const std::int32_t* __restrict__ total_m_tiles_ptr, const MTileDesc* __restrict__ worklist,
    const std::uint8_t* __restrict__ a_codes, const std::uint32_t* __restrict__ a_scales_u32,
    const std::uint8_t* __restrict__ weights, std::uint64_t expert_stride,
    std::uint64_t codes_offset, std::uint64_t scales_offset,
    const std::uint8_t* __restrict__ b_scales, std::uint64_t b_scales_stride,
    void* __restrict__ d_out, int n, int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr int kWarpsM = (kBM >= 16) ? 2 : 1;
  constexpr int kWarpsN = 8 / kWarpsM;
  static_assert(kWarpsN * kWarpsM == 8);
  constexpr int kWarpN = kBN / kWarpsN;
  constexpr int kWarpM = kBM / kWarpsM;
  static_assert(kWarpN >= 16 && (kWarpN % 16) == 0);
  static_assert(kWarpM >= 8 && (kWarpM % 8) == 0);
  constexpr int kNTiles = kWarpN / 16;
  constexpr int kMTiles = kWarpM / 8;

  using Layout = GemmStageLayout<kBN, kBM>;
  extern __shared__ std::uint8_t smem_raw[];

  const int total_m_tiles = *total_m_tiles_ptr;
  if (total_m_tiles <= 0) {
    return;
  }
  const int n_tiles = (n + kBN - 1) / kBN;
  const int total_tiles = total_m_tiles * n_tiles;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int l = lane & 3;
  const int warp_n = warp_id % kWarpsN;
  const int warp_m = warp_id / kWarpsN;
  const int warp_n0 = warp_n * kWarpN;
  const int warp_m0 = warp_m * kWarpM;

  const int k_code_bytes = k >> 1;
  const int k_atoms = k >> 6;
  const int num_k_stages = (k + kBK - 1) / kBK;

  for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles;
       tile_idx += static_cast<int>(gridDim.x)) {
    // Expert-major (m_tile outer, n_tile inner): all n_tiles of an m_tile run
    // concurrently so activations hit L2 across n_tiles, and consecutive
    // m_tiles of the same expert reuse the expert's weights in L2.
    const int m_tile_idx = tile_idx / n_tiles;
    const int n_tile_idx = tile_idx % n_tiles;
    const MTileDesc desc = worklist[m_tile_idx];
    const int e = desc.expert;
    const int row_start = desc.row_start;
    const int row_count = desc.row_count;
    const int n_base = n_tile_idx * kBN;
    const int valid_n = min(kBN, n - n_base);
    const int atom_group = n_base >> 7;
    const int atom_row_off = n_base & 127;

    const std::uint8_t* const w_expert = weights + (static_cast<std::uint64_t>(e) * expert_stride);
    const std::uint8_t* const w_codes = w_expert + codes_offset;
    const std::uint8_t* const w_scales =
        (b_scales != nullptr ? b_scales + (static_cast<std::uint64_t>(e) * b_scales_stride)
                             : w_expert) +
        scales_offset;

    auto issue_stage = [&](int k_stage, int buf_idx) {
      std::uint8_t* const stage =
          smem_raw + (static_cast<std::size_t>(buf_idx) * Layout::kStageBytes);
      std::uint8_t* const smem_wc = stage;
      std::uint8_t* const smem_ws = stage + Layout::kWScaleOff;
      std::uint8_t* const smem_ac = stage + Layout::kACodeOff;
      auto* const smem_as = reinterpret_cast<std::uint32_t*>(stage + Layout::kAScaleOff);

      const int k_step0 = k_stage * kKSteps;
      const int valid_k_steps = min(kKSteps, k_atoms - k_step0);
      const int k_byte0 = k_stage * kBKBytes;
      const int valid_k_bytes = valid_k_steps * 32;

      // Weight codes: kBN x 8 uint4 chunks with 16B XOR swizzle (c ^ (r & 7)).
      constexpr int kTotalWU4 = kBN * kBKU4;
#pragma unroll
      for (int idx = tid; idx < kTotalWU4; idx += kThreads) {
        const int r = idx >> 3;
        const int c = idx & 7;
        const int c_swiz = c ^ (r & 7);
        std::uint8_t* const dst_s = smem_wc + (r * kBKBytes) + (c_swiz * 16);
        if (r < valid_n && (c * 16) < valid_k_bytes) {
          const std::uint8_t* const src_g =
              w_codes +
              (static_cast<std::uint64_t>(n_base + r) * static_cast<std::uint64_t>(k_code_bytes)) +
              k_byte0 + (c * 16);
          CpAsyncCg16(dst_s, src_g);
        } else {
          CpAsyncCg16Zero(dst_s, w_codes);
        }
      }

      // Weight scale atoms: 4 atoms x 32 uint4 = 128 uint4 (2048 B).
      if (tid < 128) {
        const int s = tid >> 5;
        const int v = tid & 31;
        std::uint8_t* const dst_s = smem_ws + (tid * 16);
        if (s < valid_k_steps) {
          const std::uint8_t* const src_g =
              w_scales +
              (((static_cast<std::uint64_t>(atom_group) * static_cast<std::uint64_t>(k_atoms)) +
                static_cast<std::uint64_t>(k_step0 + s)) *
               512ULL) +
              (v * 16);
          CpAsyncCg16(dst_s, src_g);
        } else {
          CpAsyncCg16Zero(dst_s, w_scales);
        }
      }

      // Activation codes: kBM x 8 uint4 chunks with 16B XOR swizzle.
      constexpr int kTotalAU4 = kBM * kBKU4;
#pragma unroll
      for (int idx = tid; idx < kTotalAU4; idx += kThreads) {
        const int r = idx >> 3;
        const int c = idx & 7;
        const int c_swiz = c ^ (r & 7);
        std::uint8_t* const dst_s = smem_ac + (r * kBKBytes) + (c_swiz * 16);
        if (r < row_count && (c * 16) < valid_k_bytes) {
          const std::uint8_t* const src_g = a_codes +
                                            (static_cast<std::uint64_t>(row_start + r) *
                                             static_cast<std::uint64_t>(k_code_bytes)) +
                                            k_byte0 + (c * 16);
          CpAsyncCg16(dst_s, src_g);
        } else {
          CpAsyncCg16Zero(dst_s, a_codes);
        }
      }

      // Linear activation scales: kBM x 4 uint32_t (4B cp.async.ca).
      if (tid < kBM * kKSteps) {
        const int r = tid >> 2;
        const int s = tid & 3;
        if (r < row_count && s < valid_k_steps) {
          const std::uint32_t* const src_g =
              a_scales_u32 +
              (static_cast<std::uint64_t>(row_start + r) * static_cast<std::uint64_t>(k_atoms)) +
              k_step0 + s;
          CpAsyncCa4(&smem_as[tid], src_g);
        } else {
          CpAsyncCa4Zero(&smem_as[tid], a_scales_u32);
        }
      }

      CpAsyncCommit();
    };

    const int preload = min(kStages - 1, num_k_stages);
    for (int s = 0; s < preload; ++s) {
      issue_stage(s, s);
    }

    float acc[kNTiles][kMTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
      for (int mt = 0; mt < kMTiles; ++mt) {
        acc[nt][mt][0] = 0.0f;
        acc[nt][mt][1] = 0.0f;
        acc[nt][mt][2] = 0.0f;
        acc[nt][mt][3] = 0.0f;
      }
    }

    for (int k_stage = 0; k_stage < num_k_stages; ++k_stage) {
      const int next_stage = k_stage + (kStages - 1);
      if (next_stage < num_k_stages) {
        issue_stage(next_stage, next_stage % kStages);
        CpAsyncWait<kStages - 1>();
      } else {
        CpAsyncWait<0>();
      }
      __syncthreads();

      const int buf = k_stage % kStages;
      const std::uint8_t* const stage =
          smem_raw + (static_cast<std::size_t>(buf) * Layout::kStageBytes);
      const auto* const smem_wc = reinterpret_cast<const std::uint32_t*>(stage);
      const auto* const smem_ws =
          reinterpret_cast<const std::uint32_t*>(stage + Layout::kWScaleOff);
      const auto* const smem_ac = reinterpret_cast<const std::uint32_t*>(stage + Layout::kACodeOff);
      const auto* const smem_as =
          reinterpret_cast<const std::uint32_t*>(stage + Layout::kAScaleOff);

#pragma unroll
      for (int ks = 0; ks < kKSteps; ++ks) {
        const int c0 = ks * 2;
        const int c1 = c0 + 1;
        const int c0_swiz = c0 ^ g;
        const int c1_swiz = c1 ^ g;

        uint32_t a0[kNTiles], a1[kNTiles], a2[kNTiles], a3[kNTiles], sfa[kNTiles];
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
          const int r0 = warp_n0 + (nt * 16) + g;
          const int r8 = r0 + 8;
          const int rsc = atom_row_off + warp_n0 + (nt * 16) + g + ((lane & 1) * 8);
          a0[nt] = smem_wc[(r0 * 32) + (c0_swiz * 4) + l];
          a1[nt] = smem_wc[(r8 * 32) + (c0_swiz * 4) + l];
          a2[nt] = smem_wc[(r0 * 32) + (c1_swiz * 4) + l];
          a3[nt] = smem_wc[(r8 * 32) + (c1_swiz * 4) + l];
          sfa[nt] = smem_ws[(ks * 128) + ((rsc & 31) * 4) + ((rsc >> 5) & 3)];
        }

#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
          const int m0 = warp_m0 + (mt * 8) + g;
          const uint32_t b0 = smem_ac[(m0 * 32) + (c0_swiz * 4) + l];
          const uint32_t b1 = smem_ac[(m0 * 32) + (c1_swiz * 4) + l];
          const uint32_t sfb = smem_as[(m0 * kKSteps) + ks];
#pragma unroll
          for (int nt = 0; nt < kNTiles; ++nt) {
            MmaNvfp4(acc[nt][mt], a0[nt], a1[nt], a2[nt], a3[nt], b0, b1, sfa[nt], sfb);
          }
        }
      }
      // Ensure all warps finish reading this SMEM stage before the next
      // iteration's cp.async overwrites it (when kStages == 2).
      __syncthreads();
    }

    // Coalesced epilogue via SMEM transpose: [kBM, kBN] -> global D[row_start + r, n_base + c].
    __syncthreads();
    if constexpr (kOutF32) {
      constexpr int kStride = kBN + 4;
      auto* const smem_out = reinterpret_cast<float*>(smem_raw);
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        const int col0 = warp_n0 + (nt * 16) + g;
        const int col8 = col0 + 8;
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
          const int r0 = warp_m0 + (mt * 8) + (2 * l);
          const int r1 = r0 + 1;
          smem_out[(r0 * kStride) + col0] = acc[nt][mt][0];
          smem_out[(r1 * kStride) + col0] = acc[nt][mt][1];
          smem_out[(r0 * kStride) + col8] = acc[nt][mt][2];
          smem_out[(r1 * kStride) + col8] = acc[nt][mt][3];
        }
      }
      __syncthreads();
      auto* const dst = static_cast<float*>(d_out);
      if ((valid_n & 3) == 0 && (n & 3) == 0) {
        const int vecs_per_row = valid_n >> 2;
        const int total_vecs = row_count * vecs_per_row;
        for (int idx = tid; idx < total_vecs; idx += kThreads) {
          const int r = idx / vecs_per_row;
          const int c4 = idx % vecs_per_row;
          const float4 v = *reinterpret_cast<const float4*>(&smem_out[(r * kStride) + (c4 * 4)]);
          *reinterpret_cast<float4*>(dst + (static_cast<std::int64_t>(row_start + r) * n) + n_base +
                                     (c4 * 4)) = v;
        }
      } else {
        const int total_elems = row_count * valid_n;
        for (int idx = tid; idx < total_elems; idx += kThreads) {
          const int r = idx / valid_n;
          const int c = idx % valid_n;
          dst[(static_cast<std::int64_t>(row_start + r) * n) + n_base + c] =
              smem_out[(r * kStride) + c];
        }
      }
    } else {
      constexpr int kStride = kBN + 8;
      auto* const smem_out = reinterpret_cast<__nv_bfloat16*>(smem_raw);
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        const int col0 = warp_n0 + (nt * 16) + g;
        const int col8 = col0 + 8;
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
          const int r0 = warp_m0 + (mt * 8) + (2 * l);
          const int r1 = r0 + 1;
          smem_out[(r0 * kStride) + col0] = __float2bfloat16(acc[nt][mt][0]);
          smem_out[(r1 * kStride) + col0] = __float2bfloat16(acc[nt][mt][1]);
          smem_out[(r0 * kStride) + col8] = __float2bfloat16(acc[nt][mt][2]);
          smem_out[(r1 * kStride) + col8] = __float2bfloat16(acc[nt][mt][3]);
        }
      }
      __syncthreads();
      auto* const dst = static_cast<__nv_bfloat16*>(d_out);
      if ((valid_n & 7) == 0 && (n & 7) == 0) {
        const int vecs_per_row = valid_n >> 3;
        const int total_vecs = row_count * vecs_per_row;
        for (int idx = tid; idx < total_vecs; idx += kThreads) {
          const int r = idx / vecs_per_row;
          const int c8 = idx % vecs_per_row;
          const uint4 v = *reinterpret_cast<const uint4*>(&smem_out[(r * kStride) + (c8 * 8)]);
          *reinterpret_cast<uint4*>(dst + (static_cast<std::int64_t>(row_start + r) * n) + n_base +
                                    (c8 * 8)) = v;
        }
      } else {
        const int total_elems = row_count * valid_n;
        for (int idx = tid; idx < total_elems; idx += kThreads) {
          const int r = idx / valid_n;
          const int c = idx % valid_n;
          dst[(static_cast<std::int64_t>(row_start + r) * n) + n_base + c] =
              smem_out[(r * kStride) + c];
        }
      }
    }

    // Ensure epilogue SMEM reads finish before the next persistent tile writes SMEM.
    __syncthreads();
  }
#else
  (void)total_m_tiles_ptr;
  (void)worklist;
  (void)a_codes;
  (void)a_scales_u32;
  (void)weights;
  (void)expert_stride;
  (void)codes_offset;
  (void)scales_offset;
  (void)b_scales;
  (void)b_scales_stride;
  (void)d_out;
  (void)n;
  (void)k;
#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
}

// Stage SMEM layout for fused Gate+Up GLU+Quant kernel.
// For kRelu2 (!kGated): kBNHalf=128 (full 128-row tile, 1 scale atom = 2048 B).
// For gated GLU (kGated): gate (64 rows) + up (64 rows) + 2 scale atoms (4096 B).
template <bool kGated, int kBM>
struct GluStageLayout {
  static constexpr int kBNHalf = kGated ? 64 : 128;
  static constexpr int kWTotalRows = kGated ? (2 * kBNHalf) : kBNHalf;
  static constexpr std::size_t kWCodeBytes = static_cast<std::size_t>(kWTotalRows) * kBKBytes;
  static constexpr std::size_t kWScaleBytes =
      static_cast<std::size_t>(kGated ? 2 : 1) * static_cast<std::size_t>(kKSteps) * 512U;
  static constexpr std::size_t kACodeBytes = static_cast<std::size_t>(kBM) * kBKBytes;
  static constexpr std::size_t kAScaleBytes = static_cast<std::size_t>(kBM) * kKSteps * 4U;
  static constexpr std::size_t kWScaleOff = kWCodeBytes;
  static constexpr std::size_t kACodeOff = kWScaleOff + kWScaleBytes;
  static constexpr std::size_t kAScaleOff = kACodeOff + kACodeBytes;
  static constexpr std::size_t kStageBytes = kAScaleOff + kAScaleBytes;
};

template <bool kGated, int kBM>
__launch_bounds__(kThreads, kBM >= 64 ? 1 : 2) __global__ void Nvfp4GroupedGemmGluQuantKernel(
    const std::int32_t* __restrict__ total_m_tiles_ptr, const MTileDesc* __restrict__ worklist,
    const std::int32_t* __restrict__ offsets, const std::int32_t* __restrict__ out_sf_rows,
    const std::int32_t* __restrict__ token, const std::int32_t* __restrict__ position, int used,
    const std::uint8_t* __restrict__ a_codes, const std::uint32_t* __restrict__ a_scales_u32,
    const float* __restrict__ in_row_scales, const std::uint8_t* __restrict__ weights,
    std::uint64_t expert_stride, std::uint64_t codes_offset, std::uint64_t scales_offset,
    const std::uint8_t* __restrict__ b_scales, std::uint64_t b_scales_stride,
    const float* __restrict__ gate_scale, const float* __restrict__ up_scale,
    const float* __restrict__ slot_weights, float gate_cap, float up_cap, int glu_kind,
    std::uint8_t* __restrict__ out_codes, std::uint8_t* __restrict__ out_scales,
    float* __restrict__ out_row_scales, float* __restrict__ cta_y_buf, int ffn, int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  using Layout = GluStageLayout<kGated, kBM>;
  constexpr int kBNHalf = Layout::kBNHalf;  // 64 (gated) or 128 (relu2)
  constexpr int kStages = 2;
  constexpr int kWarpsN = 4;
  constexpr int kMSub = kBM / 16;        // 1 (BM=16), 2 (BM=32), or 4 (BM=64)
  constexpr int kNSub = kGated ? 1 : 2;  // 1 m16 gate + 1 m16 up, or 2 m16 up

  extern __shared__ std::uint8_t smem_raw[];
  __shared__ float s_g[kBM];
  __shared__ float s_amax[kBM];

  const int total_m_tiles = *total_m_tiles_ptr;
  if (total_m_tiles <= 0) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int l = lane & 3;
  const int warp_n = warp_id % kWarpsN;
  const int warp_m = warp_id / kWarpsN;
  const int warp_n0 = warp_n * (16 * kNSub);
  const int warp_m0 = warp_m * (8 * kMSub);

  const int k_code_bytes = k >> 1;
  const int k_atoms = k >> 6;
  const int num_k_stages = (k + kBK - 1) / kBK;
  const int n_tiles = (ffn + kBNHalf - 1) / kBNHalf;
  float* const y_tile =
      cta_y_buf + (static_cast<std::int64_t>(blockIdx.x) * static_cast<std::int64_t>(kBM) * ffn);

  for (int m_tile_idx = static_cast<int>(blockIdx.x); m_tile_idx < total_m_tiles;
       m_tile_idx += static_cast<int>(gridDim.x)) {
    const MTileDesc desc = worklist[m_tile_idx];
    const int e = desc.expert;
    const int row_start = desc.row_start;
    const int row_count = desc.row_count;

    // Preload per-row g = in_row_scales[row] (* slot_weight if present), init amax.
    if (tid < kBM) {
      s_amax[tid] = 0.0f;
      if (tid < row_count) {
        const int row = row_start + tid;
        float gv = in_row_scales[row];
        if (slot_weights != nullptr) {
          const int t = token[row];
          float w = nanf("");
          for (int j = 0; j < used; ++j) {
            if (position[(t * used) + j] == row) {
              w = slot_weights[(t * used) + j];
              break;
            }
          }
          gv *= w;
        }
        s_g[tid] = gv;
      } else {
        s_g[tid] = 0.0f;
      }
    }
    __syncthreads();

    const float gs = kGated ? gate_scale[e] : 0.0f;
    const float us = up_scale[e];
    const float inv_gc = gate_cap > 0.0f ? (1.0f / gate_cap) : 0.0f;
    const float inv_uc = up_cap > 0.0f ? (1.0f / up_cap) : 0.0f;

    const std::uint8_t* const w_expert = weights + (static_cast<std::uint64_t>(e) * expert_stride);
    const std::uint8_t* const w_codes = w_expert + codes_offset;
    const std::uint8_t* const w_scales =
        (b_scales != nullptr ? b_scales + (static_cast<std::uint64_t>(e) * b_scales_stride)
                             : w_expert) +
        scales_offset;

    for (int n_tile = 0; n_tile < n_tiles; ++n_tile) {
      const int n_base = n_tile * kBNHalf;
      const int valid_n = min(kBNHalf, ffn - n_base);
      const int n_base_g = n_base;
      const int n_base_u = kGated ? (ffn + n_base) : n_base;
      const int atom_grp_g = n_base_g >> 7;
      const int atom_off_g = n_base_g & 127;
      const int atom_grp_u = n_base_u >> 7;
      const int atom_off_u = n_base_u & 127;

      auto issue_stage = [&](int k_stage, int buf_idx) {
        std::uint8_t* const stage =
            smem_raw + (static_cast<std::size_t>(buf_idx) * Layout::kStageBytes);
        std::uint8_t* const smem_wc = stage;
        std::uint8_t* const smem_ws = stage + Layout::kWScaleOff;
        std::uint8_t* const smem_ac = stage + Layout::kACodeOff;
        auto* const smem_as = reinterpret_cast<std::uint32_t*>(stage + Layout::kAScaleOff);

        const int k_step0 = k_stage * kKSteps;
        const int valid_k_steps = min(kKSteps, k_atoms - k_step0);
        const int k_byte0 = k_stage * kBKBytes;
        const int valid_k_bytes = valid_k_steps * 32;

        // First half (64 rows of gate if gated, or 128 rows of up if ungated).
        constexpr int kFirstU4 = kBNHalf * kBKU4;  // 512 (gated) or 1024 (ungated)
#pragma unroll
        for (int idx = tid; idx < kFirstU4; idx += kThreads) {
          const int r = idx >> 3;
          const int c = idx & 7;
          const int c_swiz = c ^ (r & 7);
          std::uint8_t* const dst_s = smem_wc + (r * kBKBytes) + (c_swiz * 16);
          if (r < valid_n && (c * 16) < valid_k_bytes) {
            const std::uint8_t* const src_g = w_codes +
                                              (static_cast<std::uint64_t>(n_base_g + r) *
                                               static_cast<std::uint64_t>(k_code_bytes)) +
                                              k_byte0 + (c * 16);
            CpAsyncCg16(dst_s, src_g);
          } else {
            CpAsyncCg16Zero(dst_s, w_codes);
          }
        }
        // Second 64 rows (up, only when kGated)
        if constexpr (kGated) {
          std::uint8_t* const smem_wc_u = smem_wc + (kBNHalf * kBKBytes);
#pragma unroll
          for (int idx = tid; idx < kFirstU4; idx += kThreads) {
            const int r = idx >> 3;
            const int c = idx & 7;
            const int c_swiz = c ^ (r & 7);
            std::uint8_t* const dst_s = smem_wc_u + (r * kBKBytes) + (c_swiz * 16);
            if (r < valid_n && (c * 16) < valid_k_bytes) {
              const std::uint8_t* const src_g = w_codes +
                                                (static_cast<std::uint64_t>(n_base_u + r) *
                                                 static_cast<std::uint64_t>(k_code_bytes)) +
                                                k_byte0 + (c * 16);
              CpAsyncCg16(dst_s, src_g);
            } else {
              CpAsyncCg16Zero(dst_s, w_codes);
            }
          }
        }

        // Weight scale atoms: 128 uint4 for first half, +128 uint4 for up if gated.
        if (tid < 128) {
          const int s = tid >> 5;
          const int v = tid & 31;
          std::uint8_t* const dst_s = smem_ws + (tid * 16);
          if (s < valid_k_steps) {
            const std::uint8_t* const src_g =
                w_scales +
                (((static_cast<std::uint64_t>(atom_grp_g) * static_cast<std::uint64_t>(k_atoms)) +
                  static_cast<std::uint64_t>(k_step0 + s)) *
                 512ULL) +
                (v * 16);
            CpAsyncCg16(dst_s, src_g);
          } else {
            CpAsyncCg16Zero(dst_s, w_scales);
          }
        }
        if constexpr (kGated) {
          if (tid >= 128) {
            const int u_tid = tid - 128;
            const int s = u_tid >> 5;
            const int v = u_tid & 31;
            std::uint8_t* const dst_s = smem_ws + 2048 + (u_tid * 16);
            if (s < valid_k_steps) {
              const std::uint8_t* const src_g =
                  w_scales +
                  (((static_cast<std::uint64_t>(atom_grp_u) * static_cast<std::uint64_t>(k_atoms)) +
                    static_cast<std::uint64_t>(k_step0 + s)) *
                   512ULL) +
                  (v * 16);
              CpAsyncCg16(dst_s, src_g);
            } else {
              CpAsyncCg16Zero(dst_s, w_scales);
            }
          }
        }

        // Activation codes: kBM x 8 uint4 (128 for BM=16, 256 for BM=32, 512 for BM=64).
        constexpr int kAU4 = kBM * kBKU4;
#pragma unroll
        for (int idx = tid; idx < kAU4; idx += kThreads) {
          const int r = idx >> 3;
          const int c = idx & 7;
          const int c_swiz = c ^ (r & 7);
          std::uint8_t* const dst_s = smem_ac + (r * kBKBytes) + (c_swiz * 16);
          if (r < row_count && (c * 16) < valid_k_bytes) {
            const std::uint8_t* const src_g = a_codes +
                                              (static_cast<std::uint64_t>(row_start + r) *
                                               static_cast<std::uint64_t>(k_code_bytes)) +
                                              k_byte0 + (c * 16);
            CpAsyncCg16(dst_s, src_g);
          } else {
            CpAsyncCg16Zero(dst_s, a_codes);
          }
        }

        // Linear activation scales: kBM x 4 uint32_t (64 for BM=16, 128 for BM=32, 256 for BM=64).
        constexpr int kAScales = kBM * kKSteps;
#pragma unroll
        for (int idx = tid; idx < kAScales; idx += kThreads) {
          const int r = idx >> 2;
          const int s = idx & 3;
          if (r < row_count && s < valid_k_steps) {
            const std::uint32_t* const src_g =
                a_scales_u32 +
                (static_cast<std::uint64_t>(row_start + r) * static_cast<std::uint64_t>(k_atoms)) +
                k_step0 + s;
            CpAsyncCa4(&smem_as[idx], src_g);
          } else {
            CpAsyncCa4Zero(&smem_as[idx], a_scales_u32);
          }
        }

        CpAsyncCommit();
      };

      const int preload = min(kStages - 1, num_k_stages);
      for (int s = 0; s < preload; ++s) {
        issue_stage(s, s);
      }

      float acc_g[kNSub][kMSub][4] = {};
      float acc_u[kMSub][4] = {};

      for (int k_stage = 0; k_stage < num_k_stages; ++k_stage) {
        const int next_stage = k_stage + (kStages - 1);
        if (next_stage < num_k_stages) {
          issue_stage(next_stage, next_stage % kStages);
          CpAsyncWait<kStages - 1>();
        } else {
          CpAsyncWait<0>();
        }
        __syncthreads();

        const int buf = k_stage % kStages;
        const std::uint8_t* const stage =
            smem_raw + (static_cast<std::size_t>(buf) * Layout::kStageBytes);
        const auto* const smem_wc = reinterpret_cast<const std::uint32_t*>(stage);
        const auto* const smem_ws =
            reinterpret_cast<const std::uint32_t*>(stage + Layout::kWScaleOff);
        const auto* const smem_ac =
            reinterpret_cast<const std::uint32_t*>(stage + Layout::kACodeOff);
        const auto* const smem_as =
            reinterpret_cast<const std::uint32_t*>(stage + Layout::kAScaleOff);

#pragma unroll
        for (int ks = 0; ks < kKSteps; ++ks) {
          const int c0 = ks * 2;
          const int c1 = c0 + 1;
          const int c0_swiz = c0 ^ g;
          const int c1_swiz = c1 ^ g;

          uint32_t b0[kMSub];
          uint32_t b1[kMSub];
          uint32_t sfb[kMSub];
#pragma unroll
          for (int ms = 0; ms < kMSub; ++ms) {
            const int m0 = warp_m0 + (ms * 8) + g;
            b0[ms] = smem_ac[(m0 * 32) + (c0_swiz * 4) + l];
            b1[ms] = smem_ac[(m0 * 32) + (c1_swiz * 4) + l];
            sfb[ms] = smem_as[(m0 * kKSteps) + ks];
          }

#pragma unroll
          for (int ns = 0; ns < kNSub; ++ns) {
            const int r0 = warp_n0 + (ns * 16) + g;
            const int r8 = r0 + 8;
            const int rsc_g = atom_off_g + warp_n0 + (ns * 16) + g + ((lane & 1) * 8);
            const uint32_t ga0 = smem_wc[(r0 * 32) + (c0_swiz * 4) + l];
            const uint32_t ga1 = smem_wc[(r8 * 32) + (c0_swiz * 4) + l];
            const uint32_t ga2 = smem_wc[(r0 * 32) + (c1_swiz * 4) + l];
            const uint32_t ga3 = smem_wc[(r8 * 32) + (c1_swiz * 4) + l];
            const uint32_t sfa_g = smem_ws[(ks * 128) + ((rsc_g & 31) * 4) + ((rsc_g >> 5) & 3)];
#pragma unroll
            for (int ms = 0; ms < kMSub; ++ms) {
              MmaNvfp4(acc_g[ns][ms], ga0, ga1, ga2, ga3, b0[ms], b1[ms], sfa_g, sfb[ms]);
            }
          }

          if constexpr (kGated) {
            const auto* const smem_wc_u = smem_wc + (kBNHalf * 32);
            const auto* const smem_ws_u = smem_ws + 512;
            const int r0 = warp_n0 + g;
            const int r8 = r0 + 8;
            const int rsc_u = atom_off_u + warp_n0 + g + ((lane & 1) * 8);
            const uint32_t ua0 = smem_wc_u[(r0 * 32) + (c0_swiz * 4) + l];
            const uint32_t ua1 = smem_wc_u[(r8 * 32) + (c0_swiz * 4) + l];
            const uint32_t ua2 = smem_wc_u[(r0 * 32) + (c1_swiz * 4) + l];
            const uint32_t ua3 = smem_wc_u[(r8 * 32) + (c1_swiz * 4) + l];
            const uint32_t sfa_u = smem_ws_u[(ks * 128) + ((rsc_u & 31) * 4) + ((rsc_u >> 5) & 3)];
#pragma unroll
            for (int ms = 0; ms < kMSub; ++ms) {
              MmaNvfp4(acc_u[ms], ua0, ua1, ua2, ua3, b0[ms], b1[ms], sfa_u, sfb[ms]);
            }
          }
        }
        // Ensure all warps finish reading this SMEM stage before the next
        // iteration's cp.async overwrites it.
        __syncthreads();
      }

      // Compute GLU in registers and stage into SMEM [kBM, kBNHalf] -> coalesced write to y_tile.
      // Round GEMM accumulators through BF16 before GLU to match the unfused
      // BF16 intermediate path (keeping C1 fused vs C4 CUTLASS greedy-consistent).
      auto eval_act = [&](float gv, float uv, float row_g) -> float {
        const float g_bf = __bfloat162float(__float2bfloat16(gv));
        if constexpr (!kGated) {
          const float r = fmaxf((g_bf * row_g) * us, 0.0f);
          return r * r;
        } else {
          const float u_bf = __bfloat162float(__float2bfloat16(uv));
          if (glu_kind == static_cast<int>(Nvfp4GluKind::kGeGluTanh)) {
            return GeluTanh((g_bf * row_g) * gs) * ((u_bf * row_g) * us);
          } else if (gate_cap > 0.0f) {
            const float gate = (g_bf * row_g) * gs;
            const float up = (u_bf * row_g) * us;
            return (gate_cap * tanhf(gate * inv_gc) * Sigmoid(gate)) *
                   (up_cap * tanhf(up * inv_uc));
          } else {
            return Silu((g_bf * row_g) * gs) * ((u_bf * row_g) * us);
          }
        }
      };

      __syncthreads();
      constexpr int kEpiStride = kBNHalf + 4;
      auto* const smem_y = reinterpret_cast<float*>(smem_raw);
#pragma unroll
      for (int ns = 0; ns < kNSub; ++ns) {
        const int col0 = warp_n0 + (ns * 16) + g;
        const int col8 = col0 + 8;
#pragma unroll
        for (int ms = 0; ms < kMSub; ++ms) {
          const int r0 = warp_m0 + (ms * 8) + (2 * l);
          const int r1 = r0 + 1;
          const float u0 = kGated ? acc_u[ms][0] : 0.0f;
          const float u1 = kGated ? acc_u[ms][1] : 0.0f;
          const float u2 = kGated ? acc_u[ms][2] : 0.0f;
          const float u3 = kGated ? acc_u[ms][3] : 0.0f;
          smem_y[(r0 * kEpiStride) + col0] = eval_act(acc_g[ns][ms][0], u0, s_g[r0]);
          smem_y[(r1 * kEpiStride) + col0] = eval_act(acc_g[ns][ms][1], u1, s_g[r1]);
          smem_y[(r0 * kEpiStride) + col8] = eval_act(acc_g[ns][ms][2], u2, s_g[r0]);
          smem_y[(r1 * kEpiStride) + col8] = eval_act(acc_g[ns][ms][3], u3, s_g[r1]);
        }
      }
      __syncthreads();

      // Write coalesced float4s to y_tile and update per-row amax in SMEM.
      constexpr int kF4PerRow = kBNHalf / 4;              // 16 (gated) or 32 (relu2)
      constexpr int kRowsPerPass = kThreads / kF4PerRow;  // 16 (gated) or 8 (relu2)
      const int wr_base = tid / kF4PerRow;
      const int wc4 = tid & (kF4PerRow - 1);
#pragma unroll
      for (int pass = 0; pass < kBM / kRowsPerPass; ++pass) {
        const int wr = (pass * kRowsPerPass) + wr_base;
        float local_amax = 0.0f;
        if (wr < row_count && (wc4 * 4) < valid_n) {
          const float4 yv =
              *reinterpret_cast<const float4*>(&smem_y[(wr * kEpiStride) + (wc4 * 4)]);
          *reinterpret_cast<float4*>(y_tile + (static_cast<std::int64_t>(wr) * ffn) + n_base +
                                     (wc4 * 4)) = yv;
          local_amax = fmaxf(fmaxf(fabsf(yv.x), fabsf(yv.y)), fmaxf(fabsf(yv.z), fabsf(yv.w)));
        }
#pragma unroll
        for (int off = kF4PerRow / 2; off > 0; off >>= 1) {
          local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, off, kF4PerRow));
        }
        if (wc4 == 0 && wr < row_count) {
          s_amax[wr] = fmaxf(s_amax[wr], local_amax);
        }
      }
      __syncthreads();
    }

    // All n_tiles done for this M-tile: quantize each valid row directly into
    // out_codes [slots, ffn/2], out_scales (linear [slots, ffn/16] or CUTLASS
    // swizzled when out_sf_rows != nullptr), and out_row_scales [slots].
    if (tid < row_count) {
      out_row_scales[row_start + tid] = s_amax[tid] / (6.0f * 448.0f);
    }
    const int blocks_per_row = ffn / kSub;
    const int total_blocks = row_count * blocks_per_row;
    const int e_start = out_sf_rows != nullptr ? offsets[e] : 0;
    const int e_end = out_sf_rows != nullptr ? offsets[e + 1] : 0;
    const std::uint64_t sf_base =
        out_sf_rows != nullptr ? static_cast<std::uint64_t>(out_sf_rows[e]) : 0ULL;
    const std::uint64_t blocks_u = static_cast<std::uint64_t>(blocks_per_row);
    for (int idx = tid; idx < total_blocks; idx += kThreads) {
      const int r = idx / blocks_per_row;
      const int b = idx % blocks_per_row;
      const float row_scale = s_amax[r] / (6.0f * 448.0f);
      const float inv = row_scale > 0.0f ? (1.0f / row_scale) : 0.0f;
      const float* const src_row = y_tile + (static_cast<std::int64_t>(r) * ffn) + (b * kSub);
      float vals[kSub];
#pragma unroll
      for (int i = 0; i < kSub; i += 4) {
        const float4 v = *reinterpret_cast<const float4*>(src_row + i);
        vals[i + 0] = v.x;
        vals[i + 1] = v.y;
        vals[i + 2] = v.z;
        vals[i + 3] = v.w;
      }
      uint2 codes;
      const std::uint8_t scale = QuantizeBlockLinear(vals, inv, codes);
      const int out_row = row_start + r;
      *reinterpret_cast<uint2*>(out_codes + (static_cast<std::int64_t>(out_row) * (ffn / 2)) +
                                (b * 8)) = codes;
      if (out_sf_rows != nullptr) {
        const auto sf_row = sf_base + static_cast<std::uint64_t>(out_row - e_start);
        out_scales[SfOffset(sf_row, static_cast<std::uint64_t>(b), blocks_u)] = scale;
      } else {
        out_scales[(static_cast<std::int64_t>(out_row) * blocks_per_row) + b] = scale;
      }
    }
    // Zero CUTLASS 128-row scale-atom padding on the last M-tile of each expert
    // so downstream RunGroupedGemm never reads stale bytes (zero cudaMemsetAsync).
    if (out_sf_rows != nullptr && (row_start + row_count) == e_end) {
      const int m_e = e_end - e_start;
      const int padded_m_e = out_sf_rows[e + 1] - out_sf_rows[e];
      const int total_pad_blocks = (padded_m_e - m_e) * blocks_per_row;
      for (int idx = tid; idx < total_pad_blocks; idx += kThreads) {
        const int pr = idx / blocks_per_row;
        const int pb = idx % blocks_per_row;
        const auto sf_row = sf_base + static_cast<std::uint64_t>(m_e + pr);
        out_scales[SfOffset(sf_row, static_cast<std::uint64_t>(pb), blocks_u)] = 0;
      }
    }
    __syncthreads();
  }
#else
  (void)total_m_tiles_ptr;
  (void)worklist;
  (void)offsets;
  (void)out_sf_rows;
  (void)token;
  (void)position;
  (void)used;
  (void)a_codes;
  (void)a_scales_u32;
  (void)in_row_scales;
  (void)weights;
  (void)expert_stride;
  (void)codes_offset;
  (void)scales_offset;
  (void)b_scales;
  (void)b_scales_stride;
  (void)gate_scale;
  (void)up_scale;
  (void)slot_weights;
  (void)gate_cap;
  (void)up_cap;
  (void)glu_kind;
  (void)out_codes;
  (void)out_scales;
  (void)out_row_scales;
  (void)cta_y_buf;
  (void)ffn;
  (void)k;
#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
}

template <int kBN, int kBM, int kStages, int kMinBlocks, bool kOutF32>
int LaunchGemmConfig(const Nvfp4GroupedGemm& gemm, int sms, cudaStream_t stream) {
  auto* const base = static_cast<std::uint8_t*>(gemm.scratch);
  auto* const total_m_tiles = reinterpret_cast<std::int32_t*>(base);
  auto* const worklist = reinterpret_cast<MTileDesc*>(base + 256);

  BuildMTileWorklistKernel<<<1, kThreads, 0, stream>>>(gemm.offsets, gemm.groups, kBM,
                                                       total_m_tiles, worklist);
  if (cudaGetLastError() != cudaSuccess) {
    return -1;
  }

  const int n_tiles = (gemm.n + kBN - 1) / kBN;
  const int max_tiles = MaxMTiles(gemm.groups, gemm.slots, kBM) * n_tiles;
  const int persistent_ctas = std::max(1, sms * kMinBlocks);
  const int grid_x = std::min(max_tiles, persistent_ctas);
  constexpr std::size_t kSmem =
      static_cast<std::size_t>(kStages) * GemmStageLayout<kBN, kBM>::kStageBytes;

  Nvfp4GroupedGemmKernel<kBN, kBM, kStages, kMinBlocks, kOutF32>
      <<<static_cast<unsigned>(grid_x), kThreads, kSmem, stream>>>(
          total_m_tiles, worklist, static_cast<const std::uint8_t*>(gemm.a),
          static_cast<const std::uint32_t*>(gemm.a_scales),
          static_cast<const std::uint8_t*>(gemm.weights), gemm.expert_stride, gemm.codes_offset,
          gemm.scales_offset, static_cast<const std::uint8_t*>(gemm.b_scales), gemm.b_scales_stride,
          gemm.d, gemm.n, gemm.k);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

// Whether the active device runs this unit's block-scaled MMA kernels: its
// queried capability and this build's SM120-family SASS (BlockScaledMmaRuns),
// never its architecture.
bool ActiveDeviceRunsBlockScaledMma() {
  int dev = 0;
  int major = 0;
  int minor = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return BlockScaledMmaRuns(static_cast<std::uint32_t>((major * 10) + minor));
}

int SelectGluQuantBm(int groups, int slots, int force_bm) {
  if (force_bm == 16 || force_bm == 32 || force_bm == 64) {
    return force_bm;
  }
  const int avg_m = groups > 0 ? ((slots + groups - 1) / groups) : 16;
  // Measured GB10 crossover: BM=16 wins <=48, BM=32 wins 49..128 (2 CTAs/SM),
  // BM=64 wins >128 (1 CTA/SM, halves weight-read traffic).
  if (avg_m > 128) {
    return 64;
  }
  if (avg_m > 48) {
    return 32;
  }
  return 16;
}

}  // namespace

bool Nvfp4GroupedMmaAvailable() { return ActiveDeviceRunsBlockScaledMma(); }

std::size_t Nvfp4GroupedGemmScratch(int groups, int slots) {
  // Sized for the smallest BM (8) so any auto/forced BM fits.
  const int max_m_tiles = MaxMTiles(groups, slots, 8);
  return 256U + Round256(static_cast<std::size_t>(max_m_tiles) * sizeof(MTileDesc));
}

std::size_t Nvfp4GroupedGemmGluQuantScratch(int groups, int slots, int ffn, int sms, int force_bm) {
  (void)force_bm;
  // Size worklist for the smallest BM (16) and y_tile for max(BM=32, BM=64) so
  // scratch is strictly monotonic in slots and covers any auto/forced BM.
  const int max_m_tiles_16 = MaxMTiles(groups, slots, 16);
  const std::size_t worklist_bytes =
      256U + Round256(static_cast<std::size_t>(max_m_tiles_16) * sizeof(MTileDesc));
  const std::size_t y_rows_32 =
      static_cast<std::size_t>(std::min(MaxMTiles(groups, slots, 32), std::max(1, sms * 2))) * 32U;
  const std::size_t y_rows_64 =
      static_cast<std::size_t>(std::min(MaxMTiles(groups, slots, 64), std::max(1, sms))) * 64U;
  const std::size_t y_bytes = Round256(std::max(y_rows_32, y_rows_64) *
                                       static_cast<std::size_t>(std::max(1, ffn)) * sizeof(float));
  return worklist_bytes + y_bytes;
}

int RunNvfp4GroupedGemm(const Nvfp4GroupedGemm& gemm, int sms, void* stream) {
  if (!ActiveDeviceRunsBlockScaledMma()) {
    return 1;
  }
  if (gemm.groups <= 0 || gemm.slots <= 0 || gemm.n <= 0 || gemm.k <= 0 || (gemm.k % 64) != 0 ||
      gemm.offsets == nullptr || gemm.a == nullptr || gemm.a_scales == nullptr ||
      gemm.weights == nullptr || gemm.d == nullptr || gemm.scratch == nullptr) {
    return 1;
  }
  auto* const cuda_stream = static_cast<cudaStream_t>(stream);
  const int avg_m = (gemm.slots + gemm.groups - 1) / gemm.groups;
  int bm = gemm.force_bm;
  if (bm == 0) {
    // Measured GB10 crossover across Qwen3.8 (E=512), Gemma 4 (E=128), and
    // Nemotron (E=128): BM=8 wins <=24 (4% over CUTLASS), BM=16 wins 25..64
    // (4-11% over CUTLASS), BM=32 wins >64 (2-11% over CUTLASS).
    if (avg_m <= 24) {
      bm = 8;
    } else if (avg_m <= 64) {
      bm = 16;
    } else {
      bm = 32;
    }
  }
  int bn = gemm.force_bn;
  if (bn == 0) {
    // Use BN=64 only when BM=16 and n is small or wave count would be thin at BN=128.
    const int est_m_tiles = std::max(1, (gemm.slots + bm - 1) / bm);
    const int n_tiles_128 = (gemm.n + 127) / 128;
    if (bm == 16 && (gemm.n % 128) == 64 && (est_m_tiles * n_tiles_128) < sms * 2) {
      bn = 64;
    } else {
      bn = 128;
    }
  }
  const bool out_f32 = gemm.out_dtype == Nvfp4OutputDtype::kF32;

  if (bm == 8) {
    return out_f32 ? LaunchGemmConfig<128, 8, 2, 2, true>(gemm, sms, cuda_stream)
                   : LaunchGemmConfig<128, 8, 2, 2, false>(gemm, sms, cuda_stream);
  }
  if (bm == 16 && bn == 64) {
    return out_f32 ? LaunchGemmConfig<64, 16, 3, 2, true>(gemm, sms, cuda_stream)
                   : LaunchGemmConfig<64, 16, 3, 2, false>(gemm, sms, cuda_stream);
  }
  if (bm == 16) {
    return out_f32 ? LaunchGemmConfig<128, 16, 2, 2, true>(gemm, sms, cuda_stream)
                   : LaunchGemmConfig<128, 16, 2, 2, false>(gemm, sms, cuda_stream);
  }
  return out_f32 ? LaunchGemmConfig<128, 32, 2, 2, true>(gemm, sms, cuda_stream)
                 : LaunchGemmConfig<128, 32, 2, 2, false>(gemm, sms, cuda_stream);
}

int RunNvfp4GroupedGemmGluQuant(const Nvfp4GroupedGemmGluQuant& gemm, int sms, void* stream) {
  if (!ActiveDeviceRunsBlockScaledMma()) {
    return 1;
  }
  if (gemm.groups <= 0 || gemm.slots <= 0 || gemm.ffn <= 0 || (gemm.ffn % 64) != 0 || gemm.k <= 0 ||
      (gemm.k % 64) != 0 || gemm.offsets == nullptr || gemm.a == nullptr ||
      gemm.a_scales == nullptr || gemm.in_row_scales == nullptr || gemm.weights == nullptr ||
      gemm.up_scale == nullptr || gemm.out_codes == nullptr || gemm.out_scales == nullptr ||
      gemm.out_row_scales == nullptr || gemm.scratch == nullptr) {
    return 1;
  }
  if (gemm.glu_kind != Nvfp4GluKind::kSwiGlu && gemm.glu_kind != Nvfp4GluKind::kGeGluTanh &&
      gemm.glu_kind != Nvfp4GluKind::kRelu2) {
    return 1;
  }
  const bool valid_caps =
      (gemm.gate_cap == 0.0f && gemm.up_cap == 0.0f) ||
      (std::isfinite(gemm.gate_cap) && gemm.gate_cap > 0.0f && std::isfinite(gemm.up_cap) &&
       gemm.up_cap > 0.0f && gemm.glu_kind == Nvfp4GluKind::kSwiGlu);
  if (!valid_caps) {
    return 1;
  }
  const bool gated = gemm.glu_kind != Nvfp4GluKind::kRelu2;
  if (gated && gemm.gate_scale == nullptr) {
    return 1;
  }
  if (gemm.slot_weights != nullptr &&
      (gemm.token == nullptr || gemm.position == nullptr || gemm.used <= 0)) {
    return 1;
  }

  auto* const cuda_stream = static_cast<cudaStream_t>(stream);
  const int bm = SelectGluQuantBm(gemm.groups, gemm.slots, gemm.force_bm);
  auto* const base = static_cast<std::uint8_t*>(gemm.scratch);
  auto* const total_m_tiles = reinterpret_cast<std::int32_t*>(base);
  auto* const worklist = reinterpret_cast<MTileDesc*>(base + 256);
  const int max_m_tiles = MaxMTiles(gemm.groups, gemm.slots, bm);
  const std::size_t worklist_bytes =
      256U + Round256(static_cast<std::size_t>(max_m_tiles) * sizeof(MTileDesc));
  auto* const cta_y_buf = reinterpret_cast<float*>(base + worklist_bytes);

  BuildMTileWorklistKernel<<<1, kThreads, 0, cuda_stream>>>(gemm.offsets, gemm.groups, bm,
                                                            total_m_tiles, worklist);
  if (cudaGetLastError() != cudaSuccess) {
    return -1;
  }

  const int grid_x = std::min(max_m_tiles, std::max(1, sms * (bm >= 64 ? 1 : 2)));
  auto launch_glu = [&]<bool kG, int kB>() -> int {
    constexpr std::size_t kSmem = 2U * GluStageLayout<kG, kB>::kStageBytes;
    if constexpr (kSmem > 48U * 1024U) {
      static device::PerDeviceMaxSmem smem_cache;
      if (smem_cache.EnsureCurrentDevice(Nvfp4GroupedGemmGluQuantKernel<kG, kB>,
                                         static_cast<int>(kSmem)) != cudaSuccess) {
        return -2;
      }
    }
    Nvfp4GroupedGemmGluQuantKernel<kG, kB>
        <<<static_cast<unsigned>(grid_x), kThreads, kSmem, cuda_stream>>>(
            total_m_tiles, worklist, gemm.offsets, gemm.out_sf_rows, gemm.token, gemm.position,
            gemm.used, static_cast<const std::uint8_t*>(gemm.a),
            static_cast<const std::uint32_t*>(gemm.a_scales), gemm.in_row_scales,
            static_cast<const std::uint8_t*>(gemm.weights), gemm.expert_stride, gemm.codes_offset,
            gemm.scales_offset, static_cast<const std::uint8_t*>(gemm.b_scales),
            gemm.b_scales_stride, gemm.gate_scale, gemm.up_scale, gemm.slot_weights, gemm.gate_cap,
            gemm.up_cap, static_cast<int>(gemm.glu_kind),
            static_cast<std::uint8_t*>(gemm.out_codes), static_cast<std::uint8_t*>(gemm.out_scales),
            gemm.out_row_scales, cta_y_buf, gemm.ffn, gemm.k);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
  };
  if (gated) {
    if (bm == 64) {
      return launch_glu.template operator()<true, 64>();
    }
    return bm == 32 ? launch_glu.template operator()<true, 32>()
                    : launch_glu.template operator()<true, 16>();
  }
  if (bm == 64) {
    return launch_glu.template operator()<false, 64>();
  }
  return bm == 32 ? launch_glu.template operator()<false, 32>()
                  : launch_glu.template operator()<false, 16>();
}

}  // namespace llmp::kernels::ggml::moe
