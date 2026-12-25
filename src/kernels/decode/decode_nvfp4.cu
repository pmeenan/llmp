// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Every template over NVFP4's decoders: split, CUTLASS's scale atoms,
// row-interleaved and GGML's blocks, plus a 64x128x64 cp.async + direct-to-MMA
// grouped prefill pipe for W4A16 split and scale-atom NVFP4 experts.

#include <array>
#include <atomic>
#include <cstring>
#include <string>

#include "kernels/decode/decoders.cuh"
#include "kernels/decode/launch.h"
#include "kernels/decode/sm86_kernels.h"
#include "kernels/decode/templates.cuh"

namespace llmp::kernels::decode {
namespace {

inline constexpr int kNvPipeBM = 64;
inline constexpr int kNvPipeBMWide = 128;
inline constexpr int kNvPipeBN = 128;
inline constexpr int kNvPipeBK = 64;
inline constexpr int kNvPipeThreads = 256;
inline constexpr int kNvPipeCodeStride = 32;  // 32 B raw codes, XOR-swizzled (0 bank conflicts)

inline constexpr int kNvDenseBM = 128;
inline constexpr int kNvDenseBN = 128;
inline constexpr int kNvDenseBK = 64;
inline constexpr int kNvDenseThreads = 256;
inline constexpr int kNvDenseCodeStride = 32;

enum class Nvfp4Epilogue : std::uint8_t { kPlain, kRelu2, kGlu };

constexpr std::uint32_t NvGroupedPipeSplitM(std::uint32_t pairs, std::uint32_t experts,
                                            std::uint32_t bm) {
  if (experts == 0) return 1;
  const std::uint64_t tiles = ((4ULL * pairs) + (static_cast<std::uint64_t>(bm) * experts) - 1) /
                              (static_cast<std::uint64_t>(bm) * experts);
  return static_cast<std::uint32_t>(std::clamp<std::uint64_t>(tiles, 1, 32));
}

template <int kBM, int kBN, int kStages>
constexpr std::uint32_t Nvfp4DensePipeSharedBytes() {
  return static_cast<std::uint32_t>((kStages * kBM * kNvDenseBK * sizeof(__nv_bfloat16)) +
                                    (kStages * kBN * kNvDenseCodeStride) +
                                    (kStages * kBN * sizeof(std::uint32_t)));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void NvCpAsync16(void* to, const void* from) {
  const auto at = static_cast<std::uint32_t>(__cvta_generic_to_shared(to));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(at), "l"(from) : "memory");
}
__device__ __forceinline__ void NvCpAsyncCommit() {
  asm volatile("cp.async.commit_group;\n" : : : "memory");
}
template <int kPending>
__device__ __forceinline__ void NvCpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(kPending) : "memory");
}
#endif

__device__ __forceinline__ std::uint32_t PackBf16x2(float lo, float hi) {
  const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(lo, hi));
  std::uint32_t out = 0U;
  std::memcpy(&out, &b2, sizeof(out));
  return out;
}

#if defined(LLMP_PRECISION_E2M1_CVT)
__device__ __forceinline__ std::uint32_t Nvfp4DecodePairBf16Scaled(std::uint32_t byte_val,
                                                                   __half2 s_h2, float ts) {
  const float2 f = __half22float2(__hmul2(precision::E2m1x2(byte_val), s_h2));
  return PackBf16x2(f.x * ts, f.y * ts);
}
__device__ __forceinline__ void UnpackUe4m3x4Half2(std::uint32_t sc, __half2 out[4]) {
  constexpr std::uint32_t kUe4m3SignBits = (0x80U << 24U) | (0x80U << 16U) | (0x80U << 8U) | 0x80U;
  if ((sc & kUe4m3SignBits) == 0U) {
    const __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(sc), __NV_E4M3);
    const __half2_raw hi =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(sc >> 16U), __NV_E4M3);
    out[0] = __half2(__half2_raw{lo.x, lo.x});
    out[1] = __half2(__half2_raw{lo.y, lo.y});
    out[2] = __half2(__half2_raw{hi.x, hi.x});
    out[3] = __half2(__half2_raw{hi.y, hi.y});
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out[i] = __float2half2_rn(Ue4m3((sc >> (i * 8)) & 0xFFU));
    }
  }
}
#else
__device__ __forceinline__ float2 E2m1ByteToFloat2Unscaled(std::uint32_t byte_val) {
  // Every E2M1 nibble n is bit-exactly 2^14 * f16(((n & 8) << 12) | ((n & 7) << 9)),
  // including +/-0.0 and subnormal +/-0.5.
  const std::uint32_t h2_bits = (((byte_val & 0x08U) << 12U) | ((byte_val & 0x07U) << 9U)) |
                                (((byte_val & 0x80U) << 24U) | ((byte_val & 0x70U) << 21U));
  __half2 h2;
  std::memcpy(&h2, &h2_bits, sizeof(h2));
  return __half22float2(h2);
}
__device__ __forceinline__ std::uint32_t Nvfp4DecodePairBf16Scaled(std::uint32_t byte_val, float s,
                                                                   float ts) {
  const float2 f = E2m1ByteToFloat2Unscaled(byte_val);
  const float s14 = s * 16384.0f;
  return PackBf16x2((f.x * s14) * ts, (f.y * s14) * ts);
}
#endif

// Fused W4A16 weight-only NVFP4 dense prefill MMA kernel (128x128x64, 2x4 warps,
// 3-stage cp.async SMEM pipeline). Decodes e2m1 * e4m3 * tensor_scale directly
// to BF16 in registers before mma.m16n8k16.f32.bf16.bf16.f32, matching
// DequantNvfp4PackedKernel's BF16 operands bit-for-bit without materializing a
// transient BF16 weight buffer in DRAM.
std::uint32_t Nvfp4DensePipeL2Group(int device, std::uint32_t grid_m, std::uint32_t bm,
                                    std::uint32_t k) {
  static std::atomic<std::uint64_t> l2_cache[16] = {};
  std::uint64_t l2_bytes = 0;
  if (device >= 0) {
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
  const std::uint64_t tile_bytes = static_cast<std::uint64_t>(bm) * k * 2U;
  const std::uint32_t from_l2 =
      tile_bytes > 0U
          ? static_cast<std::uint32_t>(std::min<std::uint64_t>(grid_m, budget / tile_bytes))
          : grid_m;
  return std::max(std::min(grid_m, 4U), from_l2);
}

template <int kBM, int kBN, int kStages, bool kAtoms, bool kBf16In, bool kBf16Out>
__global__ void __launch_bounds__(kNvDenseThreads, 1)
    Nvfp4DensePipeKernel(const Args a, const std::uint32_t l2_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kMt = (kBM / 2) / 16;  // 4 (64 rows/warp)
  constexpr int kNt = (kBN / 4) / 8;   // 4 (32 cols/warp)
  extern __shared__ __align__(16) std::uint8_t dense_smem[];
  auto* const as_base = reinterpret_cast<__nv_bfloat16*>(dense_smem);
  std::uint8_t* const b_codes_base =
      dense_smem + (kStages * kBM * kNvDenseBK * sizeof(__nv_bfloat16));
  auto* const b_scales_base =
      reinterpret_cast<std::uint32_t*>(b_codes_base + (kStages * kBN * kNvDenseCodeStride));
  const auto as_stage = [&](int stage) -> __nv_bfloat16* {
    return as_base + (stage * kBM * kNvDenseBK);
  };
  const auto bc_stage = [&](int stage) -> std::uint8_t* {
    return b_codes_base + (stage * kBN * kNvDenseCodeStride);
  };
  const auto sc_stage = [&](int stage) -> std::uint32_t* { return b_scales_base + (stage * kBN); };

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

  const std::uint32_t steps = w.k / kNvDenseBK;
  const std::uint32_t k_blocks = w.k / kNvfp4Block;

  // B loader geometry: 2 threads/row (br = tid >> 1, half = tid & 1), 1 x 16B copy/thread.
  const std::uint32_t br = tid >> 1U;
  const std::uint32_t half = tid & 1U;
  const std::uint32_t bn = n0 + br;
  const bool b_live = bn < a.outputs;
  const std::uint32_t b_row = a.first + (b_live ? bn : 0U);
  const std::uint8_t* const b_row_data = w.data + (static_cast<std::uint64_t>(b_row) * w.row_bytes);
  const bool b_aligned16 =
      ((reinterpret_cast<std::uintptr_t>(w.data) & 15U) == 0U) && ((w.row_bytes & 15U) == 0U);

  // A loader geometry (kNvDenseBK == 64: 8 chunks of 8 BF16s/row, or 16 chunks of 4 F32s/row).
  const std::uint32_t arow0 = kBf16In ? (tid >> 3U) : (tid >> 4U);
  const std::uint32_t acol8 = kBf16In ? (tid & 7U) : ((tid & 15U) >> 1U);
  const std::uint32_t acol_f32 = (tid & 15U) * 4U;
  const std::uint32_t sub4 = (tid & 1U) * 4U;
  const auto* const x_bf16 = static_cast<const __nv_bfloat16*>(a.x_bf16);
  const bool a_full = (m0 + static_cast<std::uint32_t>(kBM)) <= a.rows;
  const __nv_bfloat16* const a_bf16_base =
      kBf16In ? (x_bf16 + (static_cast<std::uint64_t>(m0 + arow0) * a.x_stride) + (acol8 * 8U))
              : nullptr;
  const std::uint64_t a_stride32 = static_cast<std::uint64_t>(32U) * a.x_stride;

  const std::uint32_t row_b_base = (wn * 32U) + g;
  const std::uint32_t b_swz = ((row_b_base >> 2U) & 1U) * 16U;
  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kBM / 2)) + (lane & 15U);
  const std::uint32_t lane_c8 = lane >> 4U;
  const std::uint32_t lane_r7 = lane & 7U;

  // Per-B-row tensor scale loaded once before the K-loop (matches DequantNvfp4PackedKernel).
  float ts[kNt];
#pragma unroll
  for (int nt = 0; nt < kNt; ++nt) {
    const std::uint32_t col = n0 + row_b_base + (static_cast<std::uint32_t>(nt) * 8U);
    ts[nt] = (w.tensor_scale != nullptr && col < a.outputs)
                 ? (w.rows_per_scale > 0U ? RowScale(w, a.first + col) : __ldg(w.tensor_scale))
                 : 1.0f;
  }

  auto issue_loads = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * kNvDenseBK;
    // 1. B raw 4-bit codes via cp.async.cg (XOR-swizzled by (br >> 2) & 1 for 0 bank conflicts).
    const std::uint32_t swz_half = half ^ ((br >> 2U) & 1U);
    std::uint8_t* const b_dst = bc_stage(stage) + (br * kNvDenseCodeStride) + (swz_half * 16U);
    if (b_live) {
      const std::uint8_t* const b_src = b_row_data + (st * 32U) + (half * 16U);
      if (b_aligned16) {
        NvCpAsync16(b_dst, b_src);
      } else {
        const uint2 lo = __ldg(reinterpret_cast<const uint2*>(b_src));
        const uint2 hi = __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
        *reinterpret_cast<uint2*>(b_dst) = lo;
        *reinterpret_cast<uint2*>(b_dst + 8U) = hi;
      }
    } else {
      *reinterpret_cast<uint4*>(b_dst) = make_uint4(0U, 0U, 0U, 0U);
    }
    // 2. A tile into XOR-swizzled SMEM.
    __nv_bfloat16* const a_stage = as_stage(stage);
    if constexpr (kBf16In) {
      constexpr int kARows = kBM / 32;
      const __nv_bfloat16* a_src = a_bf16_base + k0;
      if (a_full) {
#pragma unroll
        for (int i = 0; i < kARows; ++i) {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          NvCpAsync16(a_stage + (r * kNvDenseBK) + (s_c8 * 8U), a_src);
          a_src += a_stride32;
        }
      } else {
#pragma unroll
        for (int i = 0; i < kARows; ++i) {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          __nv_bfloat16* const a_dst = a_stage + (r * kNvDenseBK) + (s_c8 * 8U);
          if (m0 + r < a.rows) {
            NvCpAsync16(a_dst, a_src);
          } else {
            *reinterpret_cast<uint4*>(a_dst) = make_uint4(0U, 0U, 0U, 0U);
          }
          a_src += a_stride32;
        }
      }
    } else {
      constexpr int kARows = kBM / 16;
#pragma unroll
      for (int i = 0; i < kARows; ++i) {
        const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 16U);
        const std::uint32_t s_c8 = acol8 ^ (r & 7U);
        __nv_bfloat16* const a_dst = a_stage + (r * kNvDenseBK) + (s_c8 * 8U) + sub4;
        if (m0 + r < a.rows) {
          const float4 v = __ldg(reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(m0 + r) * a.x_stride) + k0 + acol_f32));
          *reinterpret_cast<uint2*>(a_dst) = make_uint2(PackBf16x2(v.x, v.y), PackBf16x2(v.z, v.w));
        } else {
          *reinterpret_cast<uint2*>(a_dst) = make_uint2(0U, 0U);
        }
      }
    }
    NvCpAsyncCommit();
    // 3. B block scales (4 UE4M3 bytes = 1 uint32 per row, covering BK = 64).
    if (half == 0U) {
      std::uint32_t sc_word = 0U;
      if (b_live) {
        const std::uint32_t seg0 = st * 4U;
        const std::uint8_t* const sp =
            kAtoms ? (w.scales + AtomOffset(b_row, seg0, k_blocks))
                   : (w.scales + (static_cast<std::uint64_t>(b_row) * k_blocks) + seg0);
        if ((reinterpret_cast<std::uintptr_t>(sp) & 3U) == 0U) {
          sc_word = __ldg(reinterpret_cast<const std::uint32_t*>(sp));
        } else {
          sc_word =
              Byte(sp) | (Byte(sp + 1U) << 8U) | (Byte(sp + 2U) << 16U) | (Byte(sp + 3U) << 24U);
        }
      }
      sc_stage(stage)[br] = sc_word;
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
      NvCpAsyncCommit();
    }
  }

  for (std::uint32_t st = 0; st < steps; ++st) {
    NvCpAsyncWait<kStages - 2>();
    __syncthreads();
    const std::uint32_t nxt_st = st + static_cast<std::uint32_t>(kStages - 1);
    if (nxt_st < steps) {
      issue_loads(nxt_st, static_cast<int>(nxt_st % static_cast<std::uint32_t>(kStages)));
    } else {
      NvCpAsyncCommit();
    }

    const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
    const __nv_bfloat16* const a_cur = as_stage(cur);
    const std::uint8_t* const bc_cur = bc_stage(cur);
    const std::uint32_t* const sc_cur = sc_stage(cur);

    std::uint32_t sc_words[kNt];
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      sc_words[nt] = sc_cur[row_b_base + (static_cast<std::uint32_t>(nt) * 8U)];
    }
#if defined(LLMP_PRECISION_E2M1_CVT)
    __half2 s_all[kNt][4];
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      UnpackUe4m3x4Half2(sc_words[nt], s_all[nt]);
    }
#endif

#pragma unroll
    for (int kk = 0; kk < kNvDenseBK; kk += 16) {
      const int sb_idx = kk >> 4;
      const std::uint32_t s_c8 = ((static_cast<std::uint32_t>(kk) >> 3U) + lane_c8) ^ lane_r7;
      std::uint32_t af[2][4];
      LdMatrix4(af[0], a_cur + (a_row_base * kNvDenseBK) + (s_c8 * 8U));
      const std::uint32_t boff = ((static_cast<std::uint32_t>(kk) >> 1U) + q) ^ b_swz;
      std::uint32_t b0[kNt];
      std::uint32_t b1[kNt];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t bidx =
            ((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * kNvDenseCodeStride) + boff;
        const std::uint32_t p0 = bc_cur[bidx];
        const std::uint32_t p1 = bc_cur[bidx + 4U];
#if defined(LLMP_PRECISION_E2M1_CVT)
        b0[nt] = Nvfp4DecodePairBf16Scaled(p0, s_all[nt][sb_idx], ts[nt]);
        b1[nt] = Nvfp4DecodePairBf16Scaled(p1, s_all[nt][sb_idx], ts[nt]);
#else
        const float sv = Ue4m3((sc_words[nt] >> (sb_idx * 8)) & 0xFFU);
        b0[nt] = Nvfp4DecodePairBf16Scaled(p0, sv, ts[nt]);
        b1[nt] = Nvfp4DecodePairBf16Scaled(p1, sv, ts[nt]);
#endif
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        if (mt + 1 < kMt) {
          LdMatrix4(af[(mt + 1) & 1],
                    a_cur +
                        ((a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U)) * kNvDenseBK) +
                        (s_c8 * 8U));
        }
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          Mma<__nv_bfloat16>(c[mt][nt], af[mt & 1], b0[nt], b1[nt]);
        }
      }
    }
  }
  NvCpAsyncWait<0>();

  auto store_pair = [&](std::uint32_t row, std::uint32_t col, float v0, float v1) {
    if (row >= a.rows || col >= a.outputs) return;
    if constexpr (kBf16Out) {
      auto* const dst = static_cast<__nv_bfloat16*>(a.y_bf16) +
                        (static_cast<std::uint64_t>(row) * a.y_stride) + col;
      if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 3U) == 0U)) {
        *reinterpret_cast<std::uint32_t*>(dst) = PackBf16x2(v0, v1);
      } else {
        dst[0] = __float2bfloat16_rn(v0);
        if (col + 1U < a.outputs) dst[1] = __float2bfloat16_rn(v1);
      }
    } else {
      float* const dst = a.y + (static_cast<std::uint64_t>(row) * a.y_stride) + col;
      if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
        *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
      } else {
        dst[0] = v0;
        if (col + 1U < a.outputs) dst[1] = v1;
      }
    }
  };

#pragma unroll
  for (int nt = 0; nt < kNt; ++nt) {
    const std::uint32_t col = n0 + (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t r0 = m0 + (wm * static_cast<std::uint32_t>(kBM / 2)) +
                               (static_cast<std::uint32_t>(mt) * 16U) + g;
      store_pair(r0, col, c[mt][nt][0], c[mt][nt][1]);
      store_pair(r0 + 8U, col, c[mt][nt][2], c[mt][nt][3]);
    }
  }
#else
  (void)a;
  (void)l2_group;
#endif
}

template <int kBM, int kBN, int kStages, bool kAtoms, bool kBf16In, bool kBf16Out>
bool LaunchNvfp4DensePipeInst(const Args& a, cudaStream_t s) {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  bool ok = false;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v < 0) return false;
    if (v > 0) ok = true;
  }
  constexpr std::uint32_t kSmem = Nvfp4DensePipeSharedBytes<kBM, kBN, kStages>();
  if (!ok) {
    int optin = 0;
    ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
             cudaSuccess &&
         static_cast<std::uint32_t>(optin) >= kSmem &&
         cudaFuncSetAttribute(Nvfp4DensePipeKernel<kBM, kBN, kStages, kAtoms, kBf16In, kBf16Out>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(kSmem)) == cudaSuccess;
    if (device < 16) cache[device].store(ok ? 1 : -1, std::memory_order_relaxed);
  }
  if (!ok) return false;
  const dim3 grid(Blocks(a.outputs, kBN), Blocks(a.rows, kBM));
  const std::uint32_t l2_group = Nvfp4DensePipeL2Group(device, grid.y, kBM, a.w.k);
  Nvfp4DensePipeKernel<kBM, kBN, kStages, kAtoms, kBf16In, kBf16Out>
      <<<grid, kNvDenseThreads, kSmem, s>>>(a, l2_group);
  return true;
}

template <bool kAtoms, bool kBf16In, bool kBf16Out>
Status LaunchNvfp4DensePipeKind(const Args& a, cudaStream_t s) {
  if (LaunchNvfp4DensePipeInst<kNvDenseBM, kNvDenseBN, 3, kAtoms, kBf16In, kBf16Out>(a, s)) {
    return Launched("llmp.decode.nvfp4_dense_pipe");
  }
  if (LaunchNvfp4DensePipeInst<kNvDenseBM, kNvDenseBN, 2, kAtoms, kBf16In, kBf16Out>(a, s)) {
    return Launched("llmp.decode.nvfp4_dense_pipe");
  }
  return std::unexpected("nvfp4 dense pipe: device lacks required shared memory");
}

template <int kBM, int kStages, bool kAtoms, bool kBf16In = false, bool kBf16Out = false,
          Nvfp4Epilogue kEpilogue = Nvfp4Epilogue::kPlain>
__global__ void __launch_bounds__(kNvPipeThreads, 2) Nvfp4GroupedPipeKernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(kBM == 64 || kBM == 128);
  static_assert(kStages == 2 || kStages == 3);
  constexpr int kWarpM = (kBM == 128) ? 2 : 1;
  constexpr int kWarpN = 8 / kWarpM;
  constexpr int kMt = (kBM / kWarpM) / 16;       // 4 (64 rows/warp)
  constexpr int kNt = (kNvPipeBN / kWarpN) / 8;  // 2 (16 cols/warp) or 4 (32 cols/warp)
  constexpr std::uint32_t kWarpNCols = static_cast<std::uint32_t>(kNvPipeBN / kWarpN);
  // XOR-swizzled SMEM: BM=64 kStages=3 uses 37.5 KiB; BM=128 kStages=2 uses 41 KiB
  // (both <= 48 KiB default static SMEM -> 2 CTAs/SM).
  __shared__ __align__(16) __nv_bfloat16 as[kStages][kBM * kNvPipeBK];
  __shared__ __align__(16) std::uint8_t b_codes[kStages][kNvPipeBN * kNvPipeCodeStride];
  __shared__ __align__(16) std::uint32_t b_scales[kStages][kNvPipeBN];

  // Alternate eight gate and eight up columns within each warp. Both
  // accumulators of an output stay in the same lane through the epilogue.
  constexpr bool kGlu = kEpilogue == Nvfp4Epilogue::kGlu;
  constexpr unsigned kOutputs = kGlu ? kNvPipeBN / 2U : kNvPipeBN;
  const auto output_col = [](unsigned col) { return kGlu ? ((col >> 4U) * 8U + (col & 7U)) : col; };
  const bool use_descs = (a.tile_descs != nullptr);
  const std::uint32_t grid_n = (a.outputs + kOutputs - 1U) / kOutputs;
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

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = (kWarpM == 2) ? (warp_id >> 2U) : 0U;
  const std::uint32_t wn = (kWarpM == 2) ? (warp_id & 3U) : warp_id;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  const std::uint32_t br = tid >> 1U;
  const std::uint32_t half = tid & 1U;
  const std::uint32_t row_b_base = (wn * kWarpNCols) + g;
  const std::uint32_t b_swz = ((row_b_base >> 2U) & 1U) * 16U;
  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kBM / kWarpM)) + (lane & 15U);
  const std::uint32_t lane_c8 = lane >> 4U;
  const std::uint32_t lane_r7 = lane & 7U;

  const std::uint32_t arow0 = kBf16In ? (tid >> 3U) : (tid >> 4U);
  const std::uint32_t acol8 = kBf16In ? (tid & 7U) : ((tid & 15U) >> 1U);
  const std::uint32_t acol_f32 = (tid & 15U) * 4U;
  const std::uint32_t sub4 = (tid & 1U) * 4U;
  constexpr int kARows = kBf16In ? (kBM / 32) : (kBM / 16);

  for (; iter_idx < iter_end; iter_idx += iter_step) {
    std::uint32_t e = blockIdx.z;
    std::uint32_t m0 = iter_idx;
    std::uint32_t end = iter_end;
    std::uint32_t n0 = blockIdx.x * kOutputs;
    if (use_descs) {
      constexpr std::uint32_t kGroupM = 4U;
      const std::uint32_t panel_size = kGroupM * grid_n;
      const std::uint32_t panel_id = iter_idx / panel_size;
      const std::uint32_t m_panel_base = panel_id * kGroupM;
      const std::uint32_t panel_m = min(kGroupM, actual_tiles - m_panel_base);
      const std::uint32_t in_panel = iter_idx - (panel_id * panel_size);
      const std::uint32_t n_tile = in_panel / panel_m;
      const std::uint32_t m_tile = m_panel_base + (in_panel % panel_m);
      n0 = n_tile * kOutputs;
      const GroupedTileDesc d = a.tile_descs[m_tile];
      if (d.m_count == 0U || d.group >= a.experts_count) continue;
      e = d.group;
      m0 = d.m_start;
      end = min(d.m_start + d.m_count, a.pairs);
    }

    const bool use_up_table =
        (kGlu && (br & 8U)) || ((kEpilogue == Nvfp4Epilogue::kRelu2) && (a.experts2 != nullptr));
    const Operand w = use_up_table ? a.experts2[e] : a.experts[e];
    const Operand& w_fmt = use_up_table ? a.w2 : a.w;
    const std::uint32_t first_row = use_up_table ? a.first2 : a.first;
    // All warps must skip the same tile before the pipeline barriers.
    if constexpr (kGlu) {
      if (a.experts[e].k != a.w.k || a.experts[e].rows != a.w.rows || a.experts2[e].k != a.w2.k ||
          a.experts2[e].rows != a.w2.rows)
        continue;
    } else if (w.k != w_fmt.k || w.rows != w_fmt.rows)
      continue;
    const float gate_sc = kGlu && a.gate_scale ? __ldg(a.gate_scale + e) : 1.0f;
    const float up_sc = ((kGlu || kEpilogue == Nvfp4Epilogue::kRelu2) && a.up_scale != nullptr)
                            ? __ldg(a.up_scale + e)
                            : 1.0f;

    const std::uint32_t steps = w.k / kNvPipeBK;
    const std::uint32_t k_blocks = w.k / kNvfp4Block;
    const std::uint32_t bn = n0 + output_col(br);
    const bool b_live = bn < a.outputs;
    const std::uint32_t b_row = first_row + (b_live ? bn : 0U);
    const std::uint8_t* const b_data_base =
        w.data + (static_cast<std::uint64_t>(b_row) * w.row_bytes) + (half * 16U);
    const bool b_aligned16 =
        ((reinterpret_cast<std::uintptr_t>(w.data) & 15U) == 0U) && ((w.row_bytes & 15U) == 0U);

    float ts[kNt];
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      const std::uint32_t col = n0 + output_col(row_b_base + (static_cast<unsigned>(nt) * 8U));
      const Operand scale_w = kGlu ? ((nt & 1) ? a.experts2[e] : a.experts[e]) : w;
      const auto scale_first = kGlu ? ((nt & 1) ? a.first2 : a.first) : first_row;
      ts[nt] = (scale_w.tensor_scale != nullptr && col < a.outputs)
                   ? (scale_w.rows_per_scale > 0U ? RowScale(scale_w, scale_first + col)
                                                  : __ldg(scale_w.tensor_scale))
                   : 1.0f;
    }

    const float* xrow_f32[kARows];
    const __nv_bfloat16* xrow_bf16[kARows];
#pragma unroll
    for (int i = 0; i < kARows; ++i) {
      xrow_f32[i] = nullptr;
      xrow_bf16[i] = nullptr;
      const std::uint32_t step_r = kBf16In ? 32U : 16U;
      const std::uint32_t m = m0 + arow0 + (static_cast<std::uint32_t>(i) * step_r);
      if (m < end) {
        const std::int32_t pr = __ldg(a.pair_rows + m);
        if (pr >= 0 && static_cast<std::uint32_t>(pr) < a.x_rows) {
          if constexpr (kBf16In) {
            xrow_bf16[i] = static_cast<const __nv_bfloat16*>(a.x_bf16) +
                           (static_cast<std::uint64_t>(pr) * a.x_stride);
          } else {
            xrow_f32[i] = a.x + (static_cast<std::uint64_t>(pr) * a.x_stride);
          }
        }
      }
    }

    auto issue_loads = [&](std::uint32_t st, int stage) {
      const std::uint32_t k0 = st * kNvPipeBK;
      const std::uint32_t swz_half = half ^ ((br >> 2U) & 1U);
      std::uint8_t* const b_dst = &b_codes[stage][(br * kNvPipeCodeStride) + (swz_half * 16U)];
      if (b_live) {
        const std::uint8_t* const b_src = b_data_base + (st * 32U);
        if (b_aligned16) {
          NvCpAsync16(b_dst, b_src);
        } else {
          const uint2 lo_b = __ldg(reinterpret_cast<const uint2*>(b_src));
          const uint2 hi_b = __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
          *reinterpret_cast<uint2*>(b_dst) = lo_b;
          *reinterpret_cast<uint2*>(b_dst + 8U) = hi_b;
        }
      } else {
        *reinterpret_cast<uint4*>(b_dst) = make_uint4(0U, 0U, 0U, 0U);
      }
      __nv_bfloat16* const a_stage = as[stage];
#pragma unroll
      for (int i = 0; i < kARows; ++i) {
        if constexpr (kBf16In) {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          __nv_bfloat16* const a_dst = a_stage + (r * kNvPipeBK) + (s_c8 * 8U);
          if (xrow_bf16[i] != nullptr) {
            NvCpAsync16(a_dst, xrow_bf16[i] + k0 + (acol8 * 8U));
          } else {
            *reinterpret_cast<uint4*>(a_dst) = make_uint4(0U, 0U, 0U, 0U);
          }
        } else {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 16U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          __nv_bfloat16* const a_dst = a_stage + (r * kNvPipeBK) + (s_c8 * 8U) + sub4;
          if (xrow_f32[i] != nullptr) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(xrow_f32[i] + k0 + acol_f32));
            *reinterpret_cast<uint2*>(a_dst) =
                make_uint2(PackBf16x2(v.x, v.y), PackBf16x2(v.z, v.w));
          } else {
            *reinterpret_cast<uint2*>(a_dst) = make_uint2(0U, 0U);
          }
        }
      }
      NvCpAsyncCommit();
      if (half == 0U) {
        std::uint32_t sc_word = 0U;
        if (b_live) {
          const std::uint32_t seg0 = st * 4U;
          const std::uint8_t* const sp =
              kAtoms ? (w.scales + AtomOffset(b_row, seg0, k_blocks))
                     : (w.scales + (static_cast<std::uint64_t>(b_row) * k_blocks) + seg0);
          if ((reinterpret_cast<std::uintptr_t>(sp) & 3U) == 0U) {
            sc_word = __ldg(reinterpret_cast<const std::uint32_t*>(sp));
          } else {
            sc_word =
                Byte(sp) | (Byte(sp + 1U) << 8U) | (Byte(sp + 2U) << 16U) | (Byte(sp + 3U) << 24U);
          }
        }
        b_scales[stage][br] = sc_word;
      }
    };

    float c[kMt][kNt][4];
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt)
#pragma unroll
        for (int l = 0; l < 4; ++l) c[mt][nt][l] = 0.0f;

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
      if (static_cast<std::uint32_t>(s) < steps) {
        issue_loads(static_cast<std::uint32_t>(s), s);
      } else {
        NvCpAsyncCommit();
      }
    }

    for (std::uint32_t st = 0; st < steps; ++st) {
      NvCpAsyncWait<kStages - 2>();
      __syncthreads();
      const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
      const std::uint32_t nxt_st = st + static_cast<std::uint32_t>(kStages - 1);
      if (nxt_st < steps) {
        issue_loads(nxt_st, static_cast<int>(nxt_st % static_cast<std::uint32_t>(kStages)));
      } else {
        NvCpAsyncCommit();
      }

      const __nv_bfloat16* const a_cur = as[cur];
      const std::uint8_t* const bc_cur = b_codes[cur];
      const std::uint32_t* const sc_cur = b_scales[cur];

      std::uint32_t sc_words[kNt];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        sc_words[nt] = sc_cur[row_b_base + (static_cast<std::uint32_t>(nt) * 8U)];
      }
#if defined(LLMP_PRECISION_E2M1_CVT)
      __half2 s_all[kNt][4];
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        UnpackUe4m3x4Half2(sc_words[nt], s_all[nt]);
      }
#endif

#pragma unroll
      for (int kk = 0; kk < kNvPipeBK; kk += 16) {
        const int sb_idx = kk >> 4;
        const std::uint32_t s_c8 = ((static_cast<std::uint32_t>(kk) >> 3U) + lane_c8) ^ lane_r7;
        std::uint32_t af[2][4];
        LdMatrix4(af[0], a_cur + (a_row_base * kNvPipeBK) + (s_c8 * 8U));
        const std::uint32_t boff = ((static_cast<std::uint32_t>(kk) >> 1U) + q) ^ b_swz;
        std::uint32_t b0[kNt];
        std::uint32_t b1[kNt];
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          const std::uint32_t bidx =
              ((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * kNvPipeCodeStride) + boff;
          const std::uint32_t p0 = bc_cur[bidx];
          const std::uint32_t p1 = bc_cur[bidx + 4U];
#if defined(LLMP_PRECISION_E2M1_CVT)
          b0[nt] = Nvfp4DecodePairBf16Scaled(p0, s_all[nt][sb_idx], ts[nt]);
          b1[nt] = Nvfp4DecodePairBf16Scaled(p1, s_all[nt][sb_idx], ts[nt]);
#else
          const float sv = Ue4m3((sc_words[nt] >> (sb_idx * 8)) & 0xFFU);
          b0[nt] = Nvfp4DecodePairBf16Scaled(p0, sv, ts[nt]);
          b1[nt] = Nvfp4DecodePairBf16Scaled(p1, sv, ts[nt]);
#endif
        }
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          if (mt + 1 < kMt) {
            LdMatrix4(af[(mt + 1) & 1],
                      a_cur +
                          ((a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U)) * kNvPipeBK) +
                          (s_c8 * 8U));
          }
#pragma unroll
          for (int nt = 0; nt < kNt; ++nt) {
            Mma<__nv_bfloat16>(c[mt][nt], af[mt & 1], b0[nt], b1[nt]);
          }
        }
      }
    }
    NvCpAsyncWait<0>();
    __syncthreads();

    auto out_row = [&](std::uint32_t r) -> std::int64_t {
      const std::uint32_t m = m0 + r;
      if (m >= end) return -1;
      std::uint32_t out = m;
      if (a.pair_out != nullptr) {
        const std::int32_t po = __ldg(a.pair_out + m);
        if (po < 0) return -1;
        out = static_cast<std::uint32_t>(po);
      }
      return (out < a.y_rows) ? static_cast<std::int64_t>(out) : -1;
    };
    auto apply_epilogue = [&](float v) -> float {
      if constexpr (kEpilogue == Nvfp4Epilogue::kRelu2) {
        if (a.up_scale != nullptr) v *= up_sc;
        const float r = v > 0.0f ? v : 0.0f;
        return r * r;
      } else {
        return v;
      }
    };
    auto store_pair = [&](std::int64_t out, std::uint32_t col, float v0, float v1) {
      if (out < 0) return;
      const std::uint32_t n = n0 + col;
      if (n >= a.outputs) return;
      const float e0 = apply_epilogue(v0);
      const float e1 = apply_epilogue(v1);
      if constexpr (kBf16Out) {
        auto* const dst = static_cast<__nv_bfloat16*>(a.y_bf16) +
                          (static_cast<std::uint64_t>(out) * a.y_stride) + n;
        if ((n + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 3U) == 0U)) {
          *reinterpret_cast<std::uint32_t*>(dst) = PackBf16x2(e0, e1);
        } else {
          dst[0] = __float2bfloat16_rn(e0);
          if (n + 1U < a.outputs) dst[1] = __float2bfloat16_rn(e1);
        }
      } else {
        float* const dst = a.y + (static_cast<std::uint64_t>(out) * a.y_stride) + n;
        if ((n + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
          *reinterpret_cast<float2*>(dst) = make_float2(e0, e1);
        } else {
          dst[0] = e0;
          if (n + 1U < a.outputs) dst[1] = e1;
        }
      }
    };

    std::int64_t out_r0[kMt];
    std::int64_t out_r1[kMt];
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t r = (wm * static_cast<std::uint32_t>(kBM / kWarpM)) +
                              (static_cast<std::uint32_t>(mt) * 16U) + g;
      out_r0[mt] = out_row(r);
      out_r1[mt] = out_row(r + 8U);
    }

#pragma unroll
    for (int nt = 0; nt < kNt; nt += kGlu ? 2 : 1) {
      const unsigned col = output_col(wn * kWarpNCols + static_cast<unsigned>(nt) * 8U + q * 2U);
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const auto value = [&](int i) {
          if constexpr (kGlu) {
            const float gate = c[mt][nt][i] * gate_sc;
            const float up = c[mt][nt + 1][i] * up_sc;
            // The routed clamp kernel uses the same fast SiLU as plain
            // GGML SwiGLU after the two asymmetric clamps.
            if (a.glu == 3U)
              return GgmlFastSwiGlu(fminf(gate, a.limit), fmaxf(fminf(up, a.limit), -a.limit));
            return GroupedGluEval(a, gate, up);
          }
          return c[mt][nt][i];
        };
        store_pair(out_r0[mt], col, value(0), value(1));
        store_pair(out_r1[mt], col, value(2), value(3));
      }
    }
  }
#else
  (void)a;
#endif
}

// High-bandwidth grouped vector decode for NVFP4 (split and scale_atoms) at
// 1..8 decode tokens: early-exits empty experts before loading a.experts[e],
// processes 4 output rows per warp (32 rows/CTA = 1 CUTLASS scale-atom tile),
// hoists scale-row pointers out of the K loop, and double-buffers streaming
// evict-first code loads (LoadStream64) with hardware E2M1/E4M3 decode.
inline constexpr std::uint32_t kNvGVecWarps = 8;
inline constexpr int kNvGVecOuts = 4;

template <bool kAtoms, int Cols>
__global__ void __launch_bounds__(kNvGVecWarps * 32, Cols <= 2 ? 3 : 2)
    Nvfp4GroupedVectorKernel(const Args a) {
  const std::uint32_t e = blockIdx.y;
  const std::int32_t lo = __ldg(a.offsets + e);
  const std::int32_t hi = __ldg(a.offsets + e + 1);
  const std::uint32_t begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
  const std::uint32_t end =
      hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
  const std::uint32_t n0 =
      ((blockIdx.x * kNvGVecWarps) + (threadIdx.x >> 5U)) * static_cast<std::uint32_t>(kNvGVecOuts);
  if (begin >= end || n0 >= a.outputs) {
    return;
  }
  const Operand w = a.experts[e];
  if (w.k != a.w.k || w.rows != a.w.rows) {
    return;
  }
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t segs = w.k / kSegment;
  const std::uint32_t k_blocks = w.k / kNvfp4Block;
  constexpr std::uint64_t kScaleStep = kAtoms ? 4096ULL : 32ULL;

  const std::uint8_t* wdata[kNvGVecOuts];
  float rscale[kNvGVecOuts];
#pragma unroll
  for (int o = 0; o < kNvGVecOuts; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const std::uint32_t r = a.first + (n < a.outputs ? n : (a.outputs - 1U));
    wdata[o] = w.data + (static_cast<std::uint64_t>(r) * w.row_bytes);
    rscale[o] = RowScale(w, r);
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
    float acc[kNvGVecOuts][Cols];
#pragma unroll
    for (int o = 0; o < kNvGVecOuts; ++o) {
#pragma unroll
      for (int t = 0; t < Cols; ++t) acc[o][t] = 0.0f;
    }

    const std::uint8_t* ws[kNvGVecOuts];
#pragma unroll
    for (int o = 0; o < kNvGVecOuts; ++o) {
      const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
      const std::uint32_t r = a.first + (n < a.outputs ? n : (a.outputs - 1U));
      ws[o] = kAtoms ? (w.scales + AtomOffset(r, lane, k_blocks))
                     : (w.scales + (static_cast<std::uint64_t>(r) * k_blocks) + lane);
    }

    auto load_seg = [&](std::uint32_t seg, uint2(&out_c)[kNvGVecOuts], std::uint32_t& out_sp) {
      out_sp = 0U;
#pragma unroll
      for (int o = 0; o < kNvGVecOuts; ++o) {
        out_c[o] = LoadStream64(wdata[o] + (seg * 8U));
        const std::uint32_t sb = Byte(ws[o]);
        ws[o] += kScaleStep;
        out_sp |= sb << (8 * o);
      }
    };

    if (lane < segs) {
      uint2 cur_c[kNvGVecOuts];
      std::uint32_t cur_sp = 0U;
      load_seg(lane, cur_c, cur_sp);
      for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
        uint2 nxt_c[kNvGVecOuts];
        std::uint32_t nxt_sp = 0U;
        const std::uint32_t seg_next = seg + 32U;
        if (seg_next < segs) {
          load_seg(seg_next, nxt_c, nxt_sp);
        }
#if defined(LLMP_PRECISION_E2M1_CVT)
        __half2 sc[kNvGVecOuts];
#pragma unroll
        for (int o = 0; o < kNvGVecOuts; ++o) {
          sc[o] = Ue4m3Half2((cur_sp >> (8 * o)) & 0xFFU);
        }
#else
        float sc[kNvGVecOuts];
#pragma unroll
        for (int o = 0; o < kNvGVecOuts; ++o) {
          sc[o] = Ue4m3((cur_sp >> (8 * o)) & 0xFFU);
        }
#endif
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float4 xv[Cols];
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (live[t]) {
              xv[t] = __ldg(reinterpret_cast<const float4*>(xp[t] + (seg * kSegment)) + q);
            }
          }
#pragma unroll
          for (int o = 0; o < kNvGVecOuts; ++o) {
            const std::uint32_t word = (q < 2) ? cur_c[o].x : cur_c[o].y;
            const std::uint32_t b0 = (word >> (16 * (q & 1))) & 0xFFU;
            const std::uint32_t b1 = (word >> ((16 * (q & 1)) + 8)) & 0xFFU;
#if defined(LLMP_PRECISION_E2M1_CVT)
            const float2 f0 = __half22float2(__hmul2(precision::E2m1x2(b0), sc[o]));
            const float2 f1 = __half22float2(__hmul2(precision::E2m1x2(b1), sc[o]));
            const float w0 = f0.x * rscale[o];
            const float w1 = f0.y * rscale[o];
            const float w2 = f1.x * rscale[o];
            const float w3 = f1.y * rscale[o];
#else
            const float w0 = (E2m1(b0 & 15U) * sc[o]) * rscale[o];
            const float w1 = (E2m1(b0 >> 4U) * sc[o]) * rscale[o];
            const float w2 = (E2m1(b1 & 15U) * sc[o]) * rscale[o];
            const float w3 = (E2m1(b1 >> 4U) * sc[o]) * rscale[o];
#endif
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (live[t]) {
                float s = acc[o][t];
                s = fmaf(w0, xv[t].x, s);
                s = fmaf(w1, xv[t].y, s);
                s = fmaf(w2, xv[t].z, s);
                s = fmaf(w3, xv[t].w, s);
                acc[o][t] = s;
              }
            }
          }
        }
        if (seg_next < segs) {
#pragma unroll
          for (int o = 0; o < kNvGVecOuts; ++o) cur_c[o] = nxt_c[o];
          cur_sp = nxt_sp;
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
      for (int o = 0; o < kNvGVecOuts; ++o) {
        const float s = WarpSum(acc[o][t]);
        const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
        if (lane == 0 && out < a.y_rows && n < a.outputs) {
          a.y[(static_cast<std::uint64_t>(out) * a.y_stride) + n] = s;
        }
      }
    }
  }
}

template <bool kAtoms, int Cols>
Status LaunchNvfp4GroupedVectorForm(const Args& a, cudaStream_t s) {
  const dim3 grid(Blocks(a.outputs, kNvGVecWarps * static_cast<std::uint32_t>(kNvGVecOuts)),
                  a.experts_count);
  Nvfp4GroupedVectorKernel<kAtoms, Cols><<<grid, kNvGVecWarps * 32, 0, s>>>(a);
  return Launched("llmp.decode.grouped");
}

template <bool kAtoms, bool kBf16In, bool kBf16Out, Nvfp4Epilogue kEpilogue>
void LaunchNvfp4GroupedPipeInst(const Args& a, cudaStream_t s) {
  const std::uint32_t grid_n =
      Blocks(a.outputs, kEpilogue == Nvfp4Epilogue::kGlu ? kNvPipeBN / 2 : kNvPipeBN);
  if (a.tile_descs != nullptr && a.tile_m == static_cast<std::uint32_t>(kNvPipeBM)) {
    const std::uint64_t max_tiles = MaxGroupedTiles(a.pairs, a.experts_count, kNvPipeBM);
    if (max_tiles == 0) return;
    const dim3 grid(grid_n,
                    static_cast<std::uint32_t>(std::min<std::uint64_t>(max_tiles, 65535ULL)));
    Nvfp4GroupedPipeKernel<kNvPipeBM, 3, kAtoms, kBf16In, kBf16Out, kEpilogue>
        <<<grid, kNvPipeThreads, 0, s>>>(a);
    return;
  }
  if (a.tile_descs != nullptr && a.tile_m == static_cast<std::uint32_t>(kNvPipeBMWide)) {
    const std::uint64_t max_tiles = MaxGroupedTiles(a.pairs, a.experts_count, kNvPipeBMWide);
    if (max_tiles == 0) return;
    const dim3 grid(grid_n,
                    static_cast<std::uint32_t>(std::min<std::uint64_t>(max_tiles, 65535ULL)));
    Nvfp4GroupedPipeKernel<kNvPipeBMWide, 2, kAtoms, kBf16In, kBf16Out, kEpilogue>
        <<<grid, kNvPipeThreads, 0, s>>>(a);
    return;
  }
  Args fallback = a;
  fallback.tile_descs = nullptr;
  fallback.tile_count = nullptr;
  const bool wide_m = a.pairs >= static_cast<std::uint64_t>(a.experts_count) * 64U;
  if (wide_m) {
    const dim3 grid(grid_n, NvGroupedPipeSplitM(a.pairs, a.experts_count, kNvPipeBMWide),
                    a.experts_count);
    Nvfp4GroupedPipeKernel<kNvPipeBMWide, 2, kAtoms, kBf16In, kBf16Out, kEpilogue>
        <<<grid, kNvPipeThreads, 0, s>>>(fallback);
  } else {
    const dim3 grid(grid_n, GroupedPipeSplit(a.pairs, a.experts_count), a.experts_count);
    Nvfp4GroupedPipeKernel<kNvPipeBM, 3, kAtoms, kBf16In, kBf16Out, kEpilogue>
        <<<grid, kNvPipeThreads, 0, s>>>(fallback);
  }
}

template <class D, Nvfp4Epilogue kEpilogue>
Status LaunchNvfp4GroupedImpl(const Args& a, Stream stream) {
  const bool bf16_in = a.x_bf16 != nullptr;
  const bool bf16_out = a.y_bf16 != nullptr;
  constexpr bool kAtoms = std::is_same_v<D, Nvfp4Atoms>;
  auto* const s = static_cast<cudaStream_t>(stream);
  if constexpr (kEpilogue != Nvfp4Epilogue::kPlain) {
    if (a.tile_rows != 64 || (a.w.k % kNvPipeBK) != 0) {
      return std::unexpected(
          "grouped glu: nvfp4 requires 64-row tiles (rows_hint >= 17) and K % 64 == 0");
    }
    if (bf16_in && bf16_out) {
      LaunchNvfp4GroupedPipeInst<kAtoms, true, true, kEpilogue>(a, s);
    } else if (bf16_in) {
      LaunchNvfp4GroupedPipeInst<kAtoms, true, false, kEpilogue>(a, s);
    } else if (bf16_out) {
      LaunchNvfp4GroupedPipeInst<kAtoms, false, true, kEpilogue>(a, s);
    } else {
      LaunchNvfp4GroupedPipeInst<kAtoms, false, false, kEpilogue>(a, s);
    }
    return Launched("llmp.decode.grouped_glu");
  }
  if (bf16_in || bf16_out) {
    if (a.tile_rows != 64 || (a.w.k % kNvPipeBK) != 0) {
      return std::unexpected(
          "grouped: BF16 input/output on nvfp4 requires 64-row tiles and K % 64 == 0");
    }
    if (bf16_in && bf16_out) {
      LaunchNvfp4GroupedPipeInst<kAtoms, true, true, Nvfp4Epilogue::kPlain>(a, s);
    } else if (bf16_in) {
      LaunchNvfp4GroupedPipeInst<kAtoms, true, false, Nvfp4Epilogue::kPlain>(a, s);
    } else {
      LaunchNvfp4GroupedPipeInst<kAtoms, false, true, Nvfp4Epilogue::kPlain>(a, s);
    }
    return Launched("llmp.decode.grouped");
  }
  const bool grouped_vec =
      a.rows >= 1 && a.rows <= 8 && (a.w.k % kSegment) == 0 &&
      (a.grouped_vector || (a.rows <= GroupedVectorRowsOf<D>(a.w.k) && VectorOutsDevice()));
  if (grouped_vec) {
    if (a.rows == 1) return LaunchNvfp4GroupedVectorForm<kAtoms, 1>(a, s);
    if (a.rows == 2 || a.pairs <= a.experts_count) {
      return LaunchNvfp4GroupedVectorForm<kAtoms, 2>(a, s);
    }
    return LaunchNvfp4GroupedVectorForm<kAtoms, 4>(a, s);
  }
  if (a.tile_rows == 64 && (a.w.k % kNvPipeBK) == 0 && !grouped_vec &&
      PipeTaken(a.tile_form, true, VectorOutsDevice())) {
    LaunchNvfp4GroupedPipeInst<kAtoms, false, false, Nvfp4Epilogue::kPlain>(a, s);
    return Launched("llmp.decode.grouped");
  }
  return LaunchGrouped<D>(a, stream);
}

template <class D>
Status LaunchNvfp4Grouped(const Args& a, Stream stream) {
  return LaunchNvfp4GroupedImpl<D, Nvfp4Epilogue::kPlain>(a, stream);
}

template <class D>
Status LaunchNvfp4GroupedGlu(const Args& a, Stream stream) {
  // ir::GluKind::kRelu2 == 7 (ungated up_proj + relu(x)^2).
  if (a.glu == 7U) {
    return LaunchNvfp4GroupedImpl<D, Nvfp4Epilogue::kRelu2>(a, stream);
  }
  if (a.tile_rows == 64 && a.w.k % kNvPipeBK == 0 && a.experts2 != nullptr &&
      SupportedGroupedGlu(a.glu) &&
      (a.x_bf16 != nullptr ||
       ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) == 0U && a.x_stride % 4U == 0))) {
    return LaunchNvfp4GroupedImpl<D, Nvfp4Epilogue::kGlu>(a, stream);
  }
  return LaunchGroupedGlu<D>(a, stream);
}

// 53-bit double accumulation for the cold exact fallback path when
// tensor_scale or activations fall outside the F32-safe range.
inline constexpr float kNvSafeTsLo = 5.4210108624275222e-20f;  // 2^-64
inline constexpr float kNvSafeTsHi = 3.6893488147419103e+19f;  // 2^65
inline constexpr float kNvSafeXLo = 2.8421709430404007e-14f;   // 2^-45
inline constexpr float kNvSafeXHi = 262144.0f;                 // 2^18
inline constexpr float kNvTinyOut = 8.0779356694631609e-28f;   // 2^-90

__device__ __forceinline__ bool NvIsExtremeTs(float ts) {
  const float a = fabsf(ts);
  return (a != 0.0f && (a < kNvSafeTsLo || a > kNvSafeTsHi)) || !isfinite(ts);
}

__device__ __forceinline__ float NvTrackMaxX4(float mx, float4 v) {
  const float m01 = fmaxf(fabsf(v.x), fabsf(v.y));
  const float m23 = fmaxf(fabsf(v.z), fabsf(v.w));
  return fmaxf(mx, fmaxf(m01, m23));
}

__device__ __forceinline__ float NvWarpMax(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, offset));
  }
  return v;
}

__device__ __forceinline__ bool NvRowNeedsF64(bool ts_bad, float max_x, float s) {
  return ts_bad || (max_x > kNvSafeXHi) || (max_x > 0.0f && max_x < kNvSafeXLo) ||
         !isfinite(max_x) || !isfinite(s) || (max_x > 0.0f && fabsf(s) < kNvTinyOut);
}

__device__ __forceinline__ double WarpSumF64(double v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
  }
  return v;
}

template <bool kAtoms>
__device__ __noinline__ float Nvfp4WarpExactDotF64(const std::uint8_t* data,
                                                   const std::uint8_t* scales,
                                                   const float* tensor_scale, std::uint32_t k,
                                                   std::uint64_t row_bytes,
                                                   std::uint32_t rows_per_scale, std::uint32_t row,
                                                   const float* x_row, std::uint32_t lane) {
  const std::uint32_t segs = k / kSegment;
  const std::uint32_t k_blocks = k / kNvfp4Block;
  const std::uint8_t* const row_data = data + (static_cast<std::uint64_t>(row) * row_bytes);
  double acc = 0.0;
  for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
    const uint2 raw = *reinterpret_cast<const uint2*>(row_data + (seg * 8U));
    const std::uint8_t* const sp =
        kAtoms ? (scales + AtomOffset(row, seg, k_blocks))
               : (scales + (static_cast<std::uint64_t>(row) * k_blocks) + seg);
    const double sc = static_cast<double>(Ue4m3(Byte(sp)));
    const auto* const xp = reinterpret_cast<const float4*>(x_row + (seg * kSegment));
#pragma unroll 1
    for (int q = 0; q < 4; ++q) {
      const float4 xv = xp[q];
      const std::uint32_t word = (q < 2) ? raw.x : raw.y;
      const std::uint32_t b0 = (word >> (16 * (q & 1))) & 0xFFU;
      const std::uint32_t b1 = (word >> ((16 * (q & 1)) + 8)) & 0xFFU;
      acc = __fma_rn(static_cast<double>(E2m1(b0 & 15U)) * sc, static_cast<double>(xv.x), acc);
      acc = __fma_rn(static_cast<double>(E2m1(b0 >> 4U)) * sc, static_cast<double>(xv.y), acc);
      acc = __fma_rn(static_cast<double>(E2m1(b1 & 15U)) * sc, static_cast<double>(xv.z), acc);
      acc = __fma_rn(static_cast<double>(E2m1(b1 >> 4U)) * sc, static_cast<double>(xv.w), acc);
    }
  }
  const double sum = WarpSumF64(acc);
  const float ts_f = tensor_scale == nullptr
                         ? 1.0f
                         : (rows_per_scale > 0U ? __ldg(tensor_scale + (row / rows_per_scale))
                                                : __ldg(tensor_scale));
  return static_cast<float>(sum * static_cast<double>(ts_f));
}

template <bool kAtoms>
__device__ __forceinline__ float Nvfp4CallExactDotF64(const Operand& w, std::uint32_t row,
                                                      const float* x_row, std::uint32_t lane) {
  return Nvfp4WarpExactDotF64<kAtoms>(w.data, w.scales, w.tensor_scale, w.k, w.row_bytes,
                                      w.rows_per_scale, row, x_row, lane);
}

template <int Cols, int MyRows>
__device__ __forceinline__ void NvAccumulateTrackXWarp(const Args& a, std::uint32_t seg,
                                                       const Values& w, float (&acc)[Cols],
                                                       const float* x, std::uint32_t warp,
                                                       float (&my_max_x)[MyRows]) {
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    if (static_cast<std::uint32_t>(t) < a.rows) {
      const auto* xp = reinterpret_cast<const float4*>(
          x + (static_cast<std::uint64_t>(t) * a.x_stride) + (seg * kSegment));
      float s = acc[t];
      if ((static_cast<std::uint32_t>(t) & 7U) == warp) {
        float mx = my_max_x[t >> 3];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float4 xv = xp[q];
          mx = NvTrackMaxX4(mx, xv);
          s = fmaf(w[4 * q], xv.x, s);
          s = fmaf(w[(4 * q) + 1], xv.y, s);
          s = fmaf(w[(4 * q) + 2], xv.z, s);
          s = fmaf(w[(4 * q) + 3], xv.w, s);
        }
        my_max_x[t >> 3] = mx;
      } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float4 xv = xp[q];
          s = fmaf(w[4 * q], xv.x, s);
          s = fmaf(w[(4 * q) + 1], xv.y, s);
          s = fmaf(w[(4 * q) + 2], xv.z, s);
          s = fmaf(w[(4 * q) + 3], xv.w, s);
        }
      }
      acc[t] = s;
    }
  }
}

__device__ __forceinline__ float NvScanRowMaxX(const float* x_row, std::uint32_t segs,
                                               std::uint32_t lane) {
  float mx = 0.0f;
  for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
    const auto* xp = reinterpret_cast<const float4*>(x_row + (seg * kSegment));
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      mx = NvTrackMaxX4(mx, xp[q]);
    }
  }
  return mx;
}

template <class D>
__device__ __forceinline__ void NvLoadUnscaled(const Operand& p, std::uint32_t row,
                                               std::uint32_t seg, Values& v) {
  if constexpr (std::is_same_v<D, Nvfp4Atoms>) {
    const float s = Ue4m3(Byte(p.scales + AtomOffset(row, seg, p.k / kNvfp4Block)));
    Nvfp4Codes(p, row, seg, s, v);
  } else if constexpr (std::is_same_v<D, Nvfp4Split>) {
    const float s =
        Ue4m3(Byte(p.scales + (row * static_cast<std::uint64_t>(p.k / kNvfp4Block)) + seg));
    Nvfp4Codes(p, row, seg, s, v);
  } else {
    D::Load(p, row, seg, v);
  }
}

template <class D, int Cols, bool Pipelined>
__global__ void __launch_bounds__(kVectorWarps * 32) Nvfp4VectorSafeKernel(const Args a) {
  constexpr bool kAtoms = std::is_same_v<D, Nvfp4Atoms>;
  constexpr int kMyRows = (Cols + kVectorWarps - 1) / kVectorWarps;
  __shared__ float smem_max_x[Cols];
  DecodePdlSync();
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t n = (blockIdx.x * kVectorWarps) + warp;
  const bool active = n < a.outputs;
  const std::uint32_t row = active ? (a.first + n) : a.first;
  const float ts = active ? RowScale(a.w, row) : 1.0f;
  const bool extreme_ts = active && NvIsExtremeTs(ts);
  const std::uint32_t segs = a.w.k / kSegment;
  float acc[Cols];
#pragma unroll
  for (int t = 0; t < Cols; ++t) acc[t] = 0.0f;
  float my_max_x[kMyRows];
#pragma unroll
  for (int r = 0; r < kMyRows; ++r) my_max_x[r] = 0.0f;
  if (active && !extreme_ts) {
    constexpr int kDepth = Pipelined && Cols <= 4 ? 4 : 1;
    std::uint32_t seg = lane;
    if constexpr (kDepth > 1) {
      for (; seg + (32U * (kDepth - 1)) < segs; seg += 32U * kDepth) {
        Values w[kDepth];
#pragma unroll
        for (int u = 0; u < kDepth; ++u)
          NvLoadUnscaled<D>(a.w, row, seg + (32U * static_cast<std::uint32_t>(u)), w[u]);
#pragma unroll
        for (int u = 0; u < kDepth; ++u)
          NvAccumulateTrackXWarp<Cols, kMyRows>(a, seg + (32U * static_cast<std::uint32_t>(u)),
                                                w[u], acc, a.x, warp, my_max_x);
      }
    }
    for (; seg < segs; seg += 32U) {
      Values w;
      NvLoadUnscaled<D>(a.w, row, seg, w);
      NvAccumulateTrackXWarp<Cols, kMyRows>(a, seg, w, acc, a.x, warp, my_max_x);
    }
  } else {
#pragma unroll
    for (int r = 0; r < kMyRows; ++r) {
      const std::uint32_t t = warp + (static_cast<std::uint32_t>(r) * kVectorWarps);
      if (t < static_cast<std::uint32_t>(Cols) && t < a.rows) {
        my_max_x[r] = NvScanRowMaxX(a.x + (static_cast<std::uint64_t>(t) * a.x_stride), segs, lane);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kMyRows; ++r) {
    const std::uint32_t t = warp + (static_cast<std::uint32_t>(r) * kVectorWarps);
    if (t < static_cast<std::uint32_t>(Cols)) {
      const float mx = (t < a.rows) ? NvWarpMax(my_max_x[r]) : 0.0f;
      if (lane == 0) smem_max_x[t] = mx;
    }
  }
  __syncthreads();
  DecodePdlLc();
  if (!active) {
    return;
  }
  std::uint32_t dd_mask = 0U;
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    if (static_cast<std::uint32_t>(t) < a.rows) {
      const float mx = smem_max_x[t];
      constexpr bool kHoistTs = std::is_same_v<D, Nvfp4Atoms> || std::is_same_v<D, Nvfp4Split>;
      const float s =
          extreme_ts ? 0.0f : (kHoistTs ? __fmul_rn(WarpSum(acc[t]), ts) : WarpSum(acc[t]));
      if (NvRowNeedsF64(extreme_ts, mx, s)) {
        dd_mask |= 1U << static_cast<std::uint32_t>(t);
      } else if (lane == 0) {
        float out = s;
        if (a.c != nullptr) {
          out = __fadd_rn(out, a.c[(static_cast<std::uint64_t>(t) * a.c_stride) + n]);
        }
        if (a.relu2) {
          out = out > 0.0f ? __fmul_rn(out, out) : 0.0f;
        }
        a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = out;
      }
    }
  }
  if (dd_mask == 0U) {
    return;
  }
#pragma unroll 1
  for (int t = 0; t < Cols; ++t) {
    if (static_cast<std::uint32_t>(t) < a.rows &&
        (((dd_mask >> static_cast<std::uint32_t>(t)) & 1U) != 0U)) {
      const float s = Nvfp4CallExactDotF64<kAtoms>(
          a.w, row, a.x + (static_cast<std::uint64_t>(t) * a.x_stride), lane);
      if (lane == 0) {
        float out = s;
        if (a.c != nullptr) {
          out = __fadd_rn(out, a.c[(static_cast<std::uint64_t>(t) * a.c_stride) + n]);
        }
        if (a.relu2) {
          out = out > 0.0f ? __fmul_rn(out, out) : 0.0f;
        }
        a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = out;
      }
    }
  }
}

template <int Cols, int Outs, int Warps, int Regions = 1>
__global__ void __launch_bounds__(Warps * 32, (Warps == 4 && (Cols == 2 || Cols == 4) &&
                                               Outs <= 2 && Regions == 1)
                                                  ? 8
                                                  : (Warps == 4 ? 4 : (Warps == 2 ? 6 : 2)))
    Nvfp4SplitOutsSafeKernel(const Args a) {
  static_assert(Outs >= 1 && Outs <= 4 && Cols > 1);
  static_assert(Regions == 1 || Regions == 2);
  static_assert(Warps == 2 || Warps == 4 || Warps == kVectorWarps);
  constexpr bool kCoopX = (Cols == 4 || Cols == 8);
  constexpr std::uint32_t kTileSegs = 32U;
  constexpr std::uint32_t kTileVec4 = kTileSegs * 4U;
  constexpr int kTilePasses = static_cast<int>(kTileSegs / 32U);
  __shared__ __align__(16) float4 smem_x[kCoopX ? (Cols * kTileVec4) : 1];
  DecodePdlSync();
  if (a.outputs == 0U) {
    DecodePdlLc();
    return;
  }
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  constexpr std::uint32_t warps = static_cast<std::uint32_t>(Warps);
  const std::uint32_t n0 = ((blockIdx.x * warps) + warp) * Outs;
  const bool active = n0 < a.outputs;
  if constexpr (!kCoopX) {
    if (!active) {
      DecodePdlLc();
      return;
    }
  }
  const bool cold =
      (static_cast<std::uint64_t>(a.outputs) * a.w.row_bytes * Regions) > kColdWeightBytes;
  const std::uint32_t segs = a.w.k / kSegment;
  const std::uint32_t last_o =
      active ? min(static_cast<std::uint32_t>(Outs - 1), a.outputs - 1U - n0) : 0U;
  const std::uint32_t base_n = min(n0, a.outputs - 1U);
  const std::uint8_t* wdata_base[Regions];
  const std::uint8_t* wscale_base[Regions];
  const std::uint64_t nblocks = a.w.k / kNvfp4Block;
#pragma unroll
  for (int r = 0; r < Regions; ++r) {
    const Operand& p = (r == 0) ? a.w : a.w2;
    const std::uint32_t first = (r == 0) ? a.first : a.first2;
    const std::uint32_t base_row = first + base_n;
    wdata_base[r] = p.data + (static_cast<std::uint64_t>(base_row) * p.row_bytes);
    wscale_base[r] = p.scales + (static_cast<std::uint64_t>(base_row) * nblocks);
  }
  float acc[Regions][Outs][Cols];
#pragma unroll
  for (int r = 0; r < Regions; ++r) {
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
#pragma unroll
      for (int t = 0; t < Cols; ++t) acc[r][o][t] = 0.0f;
    }
  }
  float max_x[Cols];
#pragma unroll
  for (int t = 0; t < Cols; ++t) max_x[t] = 0.0f;
  std::uint32_t nz_w = 0U;

  const auto load_x_tile = [&](std::uint32_t tile_seg0) {
    if constexpr (kCoopX) {
      const std::uint32_t k0 = tile_seg0 * kSegment;
      const std::uint32_t rem_vec4 = (a.w.k > k0) ? min(kTileVec4, (a.w.k - k0) >> 2U) : 0U;
      constexpr std::uint32_t kThreads = Warps * 32U;
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const auto* src = reinterpret_cast<const float4*>(
              a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + k0);
#pragma unroll
          for (std::uint32_t f4 = threadIdx.x; f4 < kTileVec4; f4 += kThreads) {
            if (f4 < rem_vec4) {
              const float4 v = src[f4];
              smem_x[(static_cast<std::uint32_t>(t) * kTileVec4) + SwizzleX4(f4)] = v;
              max_x[t] = NvTrackMaxX4(max_x[t], v);
            }
          }
        }
      }
      __syncthreads();
    }
  };
  const auto read_x4 = [&](int t, std::uint32_t s, std::uint32_t local_seg, int q) -> float4 {
    if constexpr (kCoopX) {
      const std::uint32_t f4 = (local_seg * 4U) + static_cast<std::uint32_t>(q);
      return smem_x[(static_cast<std::uint32_t>(t) * kTileVec4) + SwizzleX4(f4)];
    } else {
      return __ldg(reinterpret_cast<const float4*>(
                       a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + (s * kSegment)) +
                   q);
    }
  };

  const auto fetch_seg = [&](std::uint32_t seg, uint2(&c)[Regions][Outs],
                             std::uint32_t (&sp)[Regions]) {
#pragma unroll
    for (int r = 0; r < Regions; ++r) {
      const Operand& p = (r == 0) ? a.w : a.w2;
      sp[r] = 0U;
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint64_t eff_o = min(static_cast<std::uint32_t>(o), last_o);
        const std::uint8_t* const ptr = wdata_base[r] + (eff_o * p.row_bytes) + (seg * 8U);
        const std::uint8_t* const sptr = wscale_base[r] + (eff_o * nblocks) + seg;
        c[r][o] = cold ? LoadStream64(ptr) : __ldg(reinterpret_cast<const uint2*>(ptr));
        sp[r] |= (cold ? LoadStream8(sptr) : Byte(sptr)) << (8 * o);
      }
    }
  };

  uint2 cur_c[Regions][Outs];
  std::uint32_t cur_sp[Regions];
#pragma unroll
  for (int r = 0; r < Regions; ++r) {
    cur_sp[r] = 0U;
  }
  if (active && lane < segs) {
    fetch_seg(lane, cur_c, cur_sp);
  }

  auto step = [&](std::uint32_t seg, std::uint32_t local_seg) {
    const std::uint32_t pref_seg = seg + 32U;
    uint2 nxt_c[Regions][Outs];
    std::uint32_t nxt_sp[Regions];
    if (pref_seg < segs) {
      fetch_seg(pref_seg, nxt_c, nxt_sp);
    }
#if defined(LLMP_PRECISION_E2M1_CVT)
    __half2 sc[Regions][Outs];
#pragma unroll
    for (int r = 0; r < Regions; ++r) {
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint32_t sb = (cur_sp[r] >> (8 * o)) & 0xFFU;
        if (sb >= 0x7FU || (sb != 0U && (((cur_c[r][o].x | cur_c[r][o].y) & 0x77777777U) != 0U))) {
          nz_w |= 1U << static_cast<std::uint32_t>((r * Outs) + o);
        }
        sc[r][o] = Ue4m3Half2(sb);
      }
    }
#else
    float sc[Regions][Outs];
#pragma unroll
    for (int r = 0; r < Regions; ++r) {
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint32_t sb = (cur_sp[r] >> (8 * o)) & 0xFFU;
        if (sb >= 0x7FU || (sb != 0U && (((cur_c[r][o].x | cur_c[r][o].y) & 0x77777777U) != 0U))) {
          nz_w |= 1U << static_cast<std::uint32_t>((r * Outs) + o);
        }
        sc[r][o] = Ue4m3(sb);
      }
    }
#endif
    constexpr bool kStreamX = (Regions == 1 && Outs <= 2 && (Cols == 2 || Cols == 4));
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if constexpr (kStreamX) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          const std::uint32_t word = (q < 2) ? cur_c[0][o].x : cur_c[0][o].y;
          const std::uint32_t b0 = (word >> (16 * (q & 1))) & 0xFFU;
          const std::uint32_t b1 = (word >> ((16 * (q & 1)) + 8)) & 0xFFU;
#if defined(LLMP_PRECISION_E2M1_CVT)
          const float2 f0 = __half22float2(__hmul2(precision::E2m1x2(b0), sc[0][o]));
          const float2 f1 = __half22float2(__hmul2(precision::E2m1x2(b1), sc[0][o]));
          const float w0 = f0.x;
          const float w1 = f0.y;
          const float w2 = f1.x;
          const float w3 = f1.y;
#else
          const float w0 = E2m1(b0 & 15U) * sc[0][o];
          const float w1 = E2m1(b0 >> 4U) * sc[0][o];
          const float w2 = E2m1(b1 & 15U) * sc[0][o];
          const float w3 = E2m1(b1 >> 4U) * sc[0][o];
#endif
#pragma unroll
          for (int t = 0; t < Cols; ++t) {
            if (static_cast<std::uint32_t>(t) < a.rows) {
              const float4 xvt = read_x4(t, seg, local_seg, q);
              if constexpr (!kCoopX) {
                if (o == 0) {
                  max_x[t] = NvTrackMaxX4(max_x[t], xvt);
                }
              }
              float s = acc[0][o][t];
              s = fmaf(w0, xvt.x, s);
              s = fmaf(w1, xvt.y, s);
              s = fmaf(w2, xvt.z, s);
              s = fmaf(w3, xvt.w, s);
              acc[0][o][t] = s;
            }
          }
        }
      } else {
        float4 xv[Cols];
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            xv[t] = read_x4(t, seg, local_seg, q);
            if constexpr (!kCoopX) {
              max_x[t] = NvTrackMaxX4(max_x[t], xv[t]);
            }
          }
        }
#pragma unroll
        for (int r = 0; r < Regions; ++r) {
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const std::uint32_t word = (q < 2) ? cur_c[r][o].x : cur_c[r][o].y;
            const std::uint32_t b0 = (word >> (16 * (q & 1))) & 0xFFU;
            const std::uint32_t b1 = (word >> ((16 * (q & 1)) + 8)) & 0xFFU;
#if defined(LLMP_PRECISION_E2M1_CVT)
            const float2 f0 = __half22float2(__hmul2(precision::E2m1x2(b0), sc[r][o]));
            const float2 f1 = __half22float2(__hmul2(precision::E2m1x2(b1), sc[r][o]));
            const float w0 = f0.x;
            const float w1 = f0.y;
            const float w2 = f1.x;
            const float w3 = f1.y;
#else
            const float w0 = E2m1(b0 & 15U) * sc[r][o];
            const float w1 = E2m1(b0 >> 4U) * sc[r][o];
            const float w2 = E2m1(b1 & 15U) * sc[r][o];
            const float w3 = E2m1(b1 >> 4U) * sc[r][o];
#endif
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              if (static_cast<std::uint32_t>(t) < a.rows) {
                float s = acc[r][o][t];
                s = fmaf(w0, xv[t].x, s);
                s = fmaf(w1, xv[t].y, s);
                s = fmaf(w2, xv[t].z, s);
                s = fmaf(w3, xv[t].w, s);
                acc[r][o][t] = s;
              }
            }
          }
        }
      }
    }
    if (pref_seg < segs) {
#pragma unroll
      for (int r = 0; r < Regions; ++r) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) cur_c[r][o] = nxt_c[r][o];
        cur_sp[r] = nxt_sp[r];
      }
    }
  };

  if constexpr (kCoopX) {
    for (std::uint32_t tile_seg0 = 0; tile_seg0 < segs; tile_seg0 += kTileSegs) {
      if (tile_seg0 > 0U) __syncthreads();
      load_x_tile(tile_seg0);
      if constexpr (kTilePasses == 1) {
        const std::uint32_t s = tile_seg0 + lane;
        if (active && s < segs) {
          step(s, lane);
        }
      } else {
#pragma unroll 1
        for (int pass = 0; pass < kTilePasses; ++pass) {
          const std::uint32_t local_seg = (static_cast<std::uint32_t>(pass) * 32U) + lane;
          const std::uint32_t s = tile_seg0 + local_seg;
          if (active && s < segs) {
            step(s, local_seg);
          }
        }
      }
    }
  } else {
    for (std::uint32_t s = lane; s < segs; s += 32U) {
      step(s, 0U);
    }
  }

  DecodePdlLc();
  float* const smem_max_x = reinterpret_cast<float*>(smem_x);
  if constexpr (kCoopX) {
    __syncthreads();
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      const float wmx = (static_cast<std::uint32_t>(t) < a.rows) ? NvWarpMax(max_x[t]) : 0.0f;
      if (lane == 0) smem_max_x[(warp * Cols) + t] = wmx;
    }
    __syncthreads();
  }
  if (!active) {
    return;
  }
  float warp_mx[Cols];
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    if constexpr (kCoopX) {
      float mx = 0.0f;
      if (static_cast<std::uint32_t>(t) < a.rows) {
#pragma unroll
        for (int w = 0; w < Warps; ++w) mx = fmaxf(mx, smem_max_x[(w * Cols) + t]);
      }
      warp_mx[t] = mx;
    } else {
      warp_mx[t] = (static_cast<std::uint32_t>(t) < a.rows) ? NvWarpMax(max_x[t]) : 0.0f;
    }
  }
  float rscale[Regions][Outs];
#pragma unroll
  for (int r = 0; r < Regions; ++r) {
    const Operand& p = (r == 0) ? a.w : a.w2;
    const std::uint32_t first = (r == 0) ? a.first : a.first2;
    const std::uint32_t base_row = first + base_n;
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      const std::uint32_t row_o = base_row + min(static_cast<std::uint32_t>(o), last_o);
      rscale[r][o] = RowScale(p, row_o);
    }
  }
  std::uint64_t dd_bits0 = 0ULL;
  std::uint64_t dd_bits1 = 0ULL;
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    const bool ts0_bad = (n < a.outputs) && NvIsExtremeTs(rscale[0][o]);
    const bool ts1_bad =
        (Regions == 2) && (n < a.outputs) && NvIsExtremeTs(rscale[Regions == 2 ? 1 : 0][o]);
    const bool nz0 = __any_sync(0xFFFFFFFFU, (nz_w & (1U << static_cast<std::uint32_t>(o))) != 0U);
    const bool nz1 =
        (Regions == 2) &&
        __any_sync(0xFFFFFFFFU, (nz_w & (1U << static_cast<std::uint32_t>(Outs + o))) != 0U);
    const bool zero_w0 = !nz0;
    const bool zero_w1 = (Regions == 2) && !nz1;
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (n < a.outputs && static_cast<std::uint32_t>(t) < a.rows) {
        const std::uint32_t shift = static_cast<std::uint32_t>((o * Cols) + t);
        const float s0 = ts0_bad ? 0.0f : __fmul_rn(WarpSum(acc[0][o][t]), rscale[0][o]);
        const bool need_dd0 = ts0_bad || (!(zero_w0 && isfinite(warp_mx[t]) && s0 == 0.0f) &&
                                          NvRowNeedsF64(false, warp_mx[t], s0));
        if (need_dd0) dd_bits0 |= 1ULL << shift;
        if constexpr (Regions == 1) {
          if (!need_dd0 && lane == 0) {
            float out = s0;
            if (a.c != nullptr) {
              out = __fadd_rn(out, a.c[(static_cast<std::uint64_t>(t) * a.c_stride) + n]);
            }
            if (a.relu2) {
              out = out > 0.0f ? __fmul_rn(out, out) : 0.0f;
            }
            a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = out;
          }
        } else {
          const float s1 = ts1_bad ? 0.0f : __fmul_rn(WarpSum(acc[1][o][t]), rscale[1][o]);
          const bool need_dd1 = ts1_bad || (!(zero_w1 && isfinite(warp_mx[t]) && s1 == 0.0f) &&
                                            NvRowNeedsF64(false, warp_mx[t], s1));
          if (need_dd1) dd_bits1 |= 1ULL << shift;
          if (lane == 0) {
            if (!need_dd0 && !need_dd1) {
              a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = Glu(a.glu, s0, s1, a.limit);
            } else if (!need_dd0) {
              a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = s0;
            } else if (!need_dd1) {
              a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = s1;
            }
          }
        }
      }
    }
  }
  if ((dd_bits0 | dd_bits1) == 0ULL) {
    return;
  }
#pragma unroll 1
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t n = n0 + static_cast<std::uint32_t>(o);
    if (n < a.outputs) {
#pragma unroll 1
      for (int t = 0; t < Cols; ++t) {
        if (static_cast<std::uint32_t>(t) < a.rows) {
          const std::uint32_t shift = static_cast<std::uint32_t>((o * Cols) + t);
          const bool need_dd0 = ((dd_bits0 >> shift) & 1ULL) != 0ULL;
          if constexpr (Regions == 1) {
            if (need_dd0) {
              const float s = Nvfp4CallExactDotF64<false>(
                  a.w, a.first + n, a.x + (static_cast<std::uint64_t>(t) * a.x_stride), lane);
              if (lane == 0) {
                float out = s;
                if (a.c != nullptr) {
                  out = __fadd_rn(out, a.c[(static_cast<std::uint64_t>(t) * a.c_stride) + n]);
                }
                if (a.relu2) {
                  out = out > 0.0f ? __fmul_rn(out, out) : 0.0f;
                }
                a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = out;
              }
            }
          } else {
            const bool need_dd1 = ((dd_bits1 >> shift) & 1ULL) != 0ULL;
            if (need_dd0 || need_dd1) {
              float v0 = 0.0f;
              float v1 = 0.0f;
              if (lane == 0 && !(need_dd0 && need_dd1)) {
                const float saved = a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n];
                if (need_dd0) {
                  v1 = saved;
                } else {
                  v0 = saved;
                }
              }
#pragma unroll 1
              for (int reg = 0; reg < 2; ++reg) {
                if ((reg == 0 && need_dd0) || (reg == 1 && need_dd1)) {
                  const Operand& op = (reg == 0) ? a.w : a.w2;
                  const std::uint32_t row_id = ((reg == 0) ? a.first : a.first2) + n;
                  const float* const x_ptr = a.x + (static_cast<std::uint64_t>(t) * a.x_stride);
                  const float val = Nvfp4CallExactDotF64<false>(op, row_id, x_ptr, lane);
                  if (reg == 0) {
                    v0 = val;
                  } else {
                    v1 = val;
                  }
                }
              }
              if (lane == 0) {
                a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = Glu(a.glu, v0, v1, a.limit);
              }
            }
          }
        }
      }
    }
  }
}

template <int Span, int Cols, int Outs, int Regions, int Depth, bool Staged = true,
          bool CoopX = false>
__global__ void __launch_bounds__(kVectorWarps * 32) Nvfp4StagedAtomsSafeKernel(const Args a) {
  static_assert(Span * 4 == kVectorWarps * Outs && Depth >= 1);
  static_assert(Regions == 1 || Regions == 2);
  static_assert(!CoopX || ((Cols == 2 || Cols == 4) && Depth <= 2 && Staged));
  using Traits = StagedAtomsTraits<Nvfp4Atoms>;
  DecodePdlSync();
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  float4* const smem_x = CoopX ? reinterpret_cast<float4*>(
                                     StagedScales() + StagedBytes<Nvfp4Atoms>(a.w.k, Span, Regions))
                               : nullptr;
  float max_x[Cols];
#pragma unroll
  for (int t = 0; t < Cols; ++t) max_x[t] = 0.0f;
  float max_x2[Cols];
#pragma unroll
  for (int t = 0; t < Cols; ++t) max_x2[t] = 0.0f;
  const auto load_x_tile = [&](std::uint32_t tile_seg0) {
    if constexpr (CoopX) {
      const std::uint32_t k0 = tile_seg0 * kSegment;
      const std::uint32_t rem_vec4 =
          (a.w.k > k0) ? min(static_cast<std::uint32_t>(kCoopXTileVec4), (a.w.k - k0) >> 2U) : 0U;
      const std::uint32_t f4 = threadIdx.x;
      if (f4 < rem_vec4) {
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          if (static_cast<std::uint32_t>(t) < a.rows) {
            const auto* src = reinterpret_cast<const float4*>(
                a.x + (static_cast<std::uint64_t>(t) * a.x_stride) + k0);
            const float4 v = src[f4];
            smem_x[(static_cast<std::uint32_t>(t) * kCoopXTileVec4) + SwizzleX4(f4)] = v;
            max_x[t] = NvTrackMaxX4(max_x[t], v);
          }
        }
      }
    }
  };
  const bool cold =
      (static_cast<std::uint64_t>(a.outputs) * a.w.row_bytes * Regions) > kColdWeightBytes;
  std::uint32_t n[Outs];
  const std::uint8_t* code[Regions][Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    n[o] = StagedOutput<Span>(blockIdx.x, warp + (kVectorWarps * static_cast<std::uint32_t>(o)));
#pragma unroll
    for (int r = 0; r < Regions; ++r) {
      const Operand& p = r == 0 ? a.w : a.w2;
      const std::uint32_t first = r == 0 ? a.first : a.first2;
      const std::uint32_t row = n[o] < a.outputs ? n[o] : 0U;
      code[r][o] = p.data + (static_cast<std::uint64_t>(first + row) * p.row_bytes);
    }
  }
  const std::uint32_t segs = a.w.k / kSegment;
  const std::uint32_t blocks = a.w.k / Traits::kScaleBlock;
  const std::uint8_t* scale[Regions][Outs];
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t slot = (n[o] % Span) + (Span * ((n[o] % kStagedRows) / 32U));
#pragma unroll
    for (int r = 0; r < Regions; ++r) {
      if constexpr (Staged) {
        scale[r][o] = StagedScales() + (((r * 4U * Span) + slot) * blocks);
      } else {
        scale[r][o] = nullptr;
      }
    }
  }
  struct Fetched {
    uint2 c;
    std::uint32_t s;
  };
  const auto fetch = [&]<bool Guarded>(std::uint32_t at, Fetched(&c)[Depth][Regions][Outs]) {
#pragma unroll
    for (int u = 0; u < Depth; ++u) {
      const std::uint32_t seg = at + (32U * static_cast<std::uint32_t>(u));
      const bool in = !Guarded || seg < segs;
#pragma unroll
      for (int r = 0; r < Regions; ++r) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          const bool in_o = in && (n[o] < a.outputs);
          if (in_o) {
            const std::uint8_t* ptr = code[r][o] + (seg * Traits::kSegBytes);
            c[u][r][o].c = cold ? LoadStream64(ptr) : __ldg(reinterpret_cast<const uint2*>(ptr));
          } else {
            c[u][r][o].c = make_uint2(0U, 0U);
          }
          if constexpr (!Staged) {
            const Operand& p = r == 0 ? a.w : a.w2;
            const std::uint32_t first = r == 0 ? a.first : a.first2;
            if (in_o) {
              const std::uint8_t* sp =
                  p.scales + AtomOffset(first + n[o], Traits::ScaleIndex(seg), blocks);
              c[u][r][o].s = cold ? LoadStream8(sp) : Byte(sp);
            } else {
              c[u][r][o].s = 0U;
            }
          }
        }
      }
    }
  };
  const std::uint32_t whole = (segs / 32U) / Depth;
  Fetched cur[Depth][Regions][Outs];
  if (whole > 0) {
    fetch.template operator()<false>(lane, cur);
  } else {
    fetch.template operator()<true>(lane, cur);
  }
  if constexpr (Staged) {
#pragma unroll
    for (int r = 0; r < Regions; ++r) {
      StageAtoms<Nvfp4Atoms, Span>(r == 0 ? a.w : a.w2, r == 0 ? a.first : a.first2, blockIdx.x,
                                   StagedScales() + StagedBytes<Nvfp4Atoms>(a.w.k, Span, r), cold);
    }
    if constexpr (CoopX) {
      load_x_tile(0U);
    }
    __syncthreads();
  }
  float acc[Regions][Outs][Cols];
#pragma unroll
  for (int r = 0; r < Regions; ++r) {
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
#pragma unroll
      for (int t = 0; t < Cols; ++t) acc[r][o][t] = 0.0f;
    }
  }
  const float* x2 = Regions == 2 && a.x2 != nullptr ? a.x2 : a.x;
  std::uint32_t nz_w = 0U;

  const auto scales = [&](std::uint32_t seg, const Fetched(&c)[Regions][Outs],
                          float (&sc)[Regions][Outs]) {
#pragma unroll
    for (int r = 0; r < Regions; ++r) {
#pragma unroll
      for (int o = 0; o < Outs; ++o) {
        const std::uint32_t sb = Staged ? static_cast<std::uint32_t>(scale[r][o][seg])
                                        : static_cast<std::uint32_t>(c[r][o].s);
        // Track only the scale byte so code words stay dead across scales();
        // sb == 0 covers exact +0.0 blocks while 0x7F..0xFF stay flagged nonzero.
        if (sb != 0U) {
          nz_w |= 1U << static_cast<std::uint32_t>((r * Outs) + o);
        }
        sc[r][o] = Traits::Scale(static_cast<std::uint8_t>(sb));
      }
    }
  };
  const auto load_xa = [&](int t, std::uint32_t seg, int q) -> float4 {
    const std::uint32_t row =
        static_cast<std::uint32_t>(t) < a.rows ? static_cast<std::uint32_t>(t) : 0U;
    if constexpr (CoopX) {
      const std::uint32_t local_seg = seg & (kCoopXTileSegs - 1U);
      const std::uint32_t f4 = (local_seg * 4U) + static_cast<std::uint32_t>(q);
      return smem_x[(row * kCoopXTileVec4) + SwizzleX4(f4)];
    } else {
      const std::uint64_t off = (static_cast<std::uint64_t>(row) * a.x_stride) + (seg * kSegment);
      return *(reinterpret_cast<const float4*>(a.x + off) + q);
    }
  };
  const auto sum = [&](std::uint32_t seg, const Fetched(&c)[Regions][Outs],
                       const float (&sc)[Regions][Outs]) {
    if constexpr (Regions * Outs >= 8) {
#if defined(LLMP_PRECISION_E2M1_CVT)
      __half2 sc2[Regions][Outs];
#pragma unroll
      for (int r = 0; r < Regions; ++r) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) sc2[r][o] = __float2half2_rn(sc[r][o]);
      }
#endif
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float4 xa[Cols];
        float4 xb[Cols];
#pragma unroll
        for (int t = 0; t < Cols; ++t) {
          xa[t] = load_xa(t, seg, q);
          if constexpr (!CoopX) {
            max_x[t] = NvTrackMaxX4(max_x[t], xa[t]);
          }
          if constexpr (Regions == 2) {
            if constexpr (CoopX) {
              xb[t] = xa[t];
            } else {
              const std::uint64_t row = static_cast<std::uint32_t>(t) < a.rows ? t : 0U;
              const std::uint64_t off = (row * a.x_stride) + (seg * kSegment);
              xb[t] = x2 != a.x ? *(reinterpret_cast<const float4*>(x2 + off) + q) : xa[t];
              if (x2 != a.x) {
                max_x2[t] = NvTrackMaxX4(max_x2[t], xb[t]);
              }
            }
          }
        }
#pragma unroll
        for (int r = 0; r < Regions; ++r) {
#pragma unroll
          for (int o = 0; o < Outs; ++o) {
            const std::uint32_t word = (q < 2) ? c[r][o].c.x : c[r][o].c.y;
            const std::uint32_t b0 = (word >> (16 * (q & 1))) & 0xFFU;
            const std::uint32_t b1 = (word >> ((16 * (q & 1)) + 8)) & 0xFFU;
#if defined(LLMP_PRECISION_E2M1_CVT)
            const float2 f0 = __half22float2(__hmul2(precision::E2m1x2(b0), sc2[r][o]));
            const float2 f1 = __half22float2(__hmul2(precision::E2m1x2(b1), sc2[r][o]));
            const float w0 = f0.x;
            const float w1 = f0.y;
            const float w2 = f1.x;
            const float w3 = f1.y;
#else
            const float w0 = E2m1(b0 & 15U) * sc[r][o];
            const float w1 = E2m1(b0 >> 4U) * sc[r][o];
            const float w2 = E2m1(b1 & 15U) * sc[r][o];
            const float w3 = E2m1(b1 >> 4U) * sc[r][o];
#endif
#pragma unroll
            for (int t = 0; t < Cols; ++t) {
              const float4 x = (r == 0) ? xa[t] : xb[t];
              float s = acc[r][o][t];
              s = fmaf(w0, x.x, s);
              s = fmaf(w1, x.y, s);
              s = fmaf(w2, x.z, s);
              s = fmaf(w3, x.w, s);
              acc[r][o][t] = s;
            }
          }
        }
      }
    } else {
      Values w[Regions][Outs];
#pragma unroll
      for (int r = 0; r < Regions; ++r) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) {
          Fp4Pairs(c[r][o].c.x, c[r][o].c.y, sc[r][o], w[r][o]);
        }
      }
#pragma unroll
      for (int t = 0; t < Cols; ++t) {
        const std::uint64_t row = static_cast<std::uint32_t>(t) < a.rows ? t : 0U;
        const std::uint64_t off = (row * a.x_stride) + (seg * kSegment);
        const auto* xq = reinterpret_cast<const float4*>(x2 + off);
        float mxa = CoopX ? 0.0f : max_x[t];
        float mxb = (!CoopX && Regions == 2) ? max_x2[t] : 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float4 xa = load_xa(t, seg, q);
          if constexpr (!CoopX) {
            mxa = NvTrackMaxX4(mxa, xa);
          }
          const float4 xb = (!CoopX && Regions == 2 && x2 != a.x) ? xq[q] : xa;
          if constexpr (!CoopX && Regions == 2) {
            if (x2 != a.x) mxb = NvTrackMaxX4(mxb, xb);
          }
#pragma unroll
          for (int r = 0; r < Regions; ++r) {
            const float4 x = r == 0 ? xa : xb;
#pragma unroll
            for (int o = 0; o < Outs; ++o) {
              float s = acc[r][o][t];
              s = fmaf(w[r][o][4 * q], x.x, s);
              s = fmaf(w[r][o][(4 * q) + 1], x.y, s);
              s = fmaf(w[r][o][(4 * q) + 2], x.z, s);
              s = fmaf(w[r][o][(4 * q) + 3], x.w, s);
              acc[r][o][t] = s;
            }
          }
        }
        if constexpr (!CoopX) {
          max_x[t] = mxa;
        }
        if constexpr (!CoopX && Regions == 2) {
          if (x2 != a.x) max_x2[t] = mxb;
        }
      }
    }
  };
  const auto group = [&](std::uint32_t at, const Fetched(&c)[Depth][Regions][Outs]) {
    if constexpr (Regions * Outs * Depth >= 16) {
#pragma unroll
      for (int u = 0; u < Depth; ++u) {
        const std::uint32_t seg = at + (32U * static_cast<std::uint32_t>(u));
        float sc[Regions][Outs];
        scales(seg, c[u], sc);
        sum(seg, c[u], sc);
      }
    } else {
      float sc[Depth][Regions][Outs];
#pragma unroll
      for (int u = 0; u < Depth; ++u)
        scales(at + (32U * static_cast<std::uint32_t>(u)), c[u], sc[u]);
#pragma unroll
      for (int u = 0; u < Depth; ++u) sum(at + (32U * static_cast<std::uint32_t>(u)), c[u], sc[u]);
    }
  };
  const auto take = [&](const Fetched(&from)[Depth][Regions][Outs],
                        Fetched(&to)[Depth][Regions][Outs]) {
#pragma unroll
    for (int u = 0; u < Depth; ++u) {
#pragma unroll
      for (int r = 0; r < Regions; ++r) {
#pragma unroll
        for (int o = 0; o < Outs; ++o) to[u][r][o] = from[u][r][o];
      }
    }
  };
  std::uint32_t at = lane;
  for (std::uint32_t g = 0; g + 1 < whole; ++g, at += 32U * Depth) {
    if constexpr (CoopX) {
      if (g > 0U && ((g * Depth) & 1U) == 0U) {
        __syncthreads();
        load_x_tile(g * 32U * Depth);
        __syncthreads();
      }
    }
    Fetched next[Depth][Regions][Outs];
    fetch.template operator()<false>(at + (32U * Depth), next);
    group(at, cur);
    take(next, cur);
  }
  if (whole > 0) {
    if constexpr (CoopX) {
      const std::uint32_t g = whole - 1U;
      if (g > 0U && ((g * Depth) & 1U) == 0U) {
        __syncthreads();
        load_x_tile(g * 32U * Depth);
        __syncthreads();
      }
    }
    Fetched next[Depth][Regions][Outs];
    fetch.template operator()<true>(at + (32U * Depth), next);
    group(at, cur);
    take(next, cur);
    at += 32U * Depth;
  }
  if constexpr (CoopX) {
    const std::uint32_t tail_seg0 = whole * 32U * Depth;
    if (tail_seg0 < segs && whole > 0U && ((whole * Depth) & 1U) == 0U) {
      __syncthreads();
      load_x_tile(tail_seg0);
      __syncthreads();
    }
  }
#pragma unroll
  for (int u = 0; u < Depth; ++u) {
    const std::uint32_t seg = at + (32U * static_cast<std::uint32_t>(u));
    if (seg < segs) {
      float sc[Regions][Outs];
      scales(seg, cur[u], sc);
      sum(seg, cur[u], sc);
    }
  }

  DecodePdlLc();
  float* const smem_max_x = reinterpret_cast<float*>(StagedScales());
  if constexpr (CoopX) {
    __syncthreads();
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      const float wmx = (static_cast<std::uint32_t>(t) < a.rows) ? NvWarpMax(max_x[t]) : 0.0f;
      if (lane == 0) smem_max_x[(warp * Cols) + t] = wmx;
    }
    __syncthreads();
  }
  float warp_mx[Cols];
  float warp_mx2[Cols];
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    if constexpr (CoopX) {
      float mx = 0.0f;
      if (static_cast<std::uint32_t>(t) < a.rows) {
#pragma unroll
        for (int w = 0; w < kVectorWarps; ++w) mx = fmaxf(mx, smem_max_x[(w * Cols) + t]);
      }
      warp_mx[t] = mx;
      warp_mx2[t] = mx;
    } else {
      warp_mx[t] = (static_cast<std::uint32_t>(t) < a.rows) ? NvWarpMax(max_x[t]) : 0.0f;
      warp_mx2[t] = (Regions == 2 && x2 != a.x && static_cast<std::uint32_t>(t) < a.rows)
                        ? NvWarpMax(max_x2[t])
                        : warp_mx[t];
    }
  }
  float rscale[Regions][Outs];
#pragma unroll
  for (int r = 0; r < Regions; ++r) {
    const Operand& p = r == 0 ? a.w : a.w2;
    const std::uint32_t first = r == 0 ? a.first : a.first2;
#pragma unroll
    for (int o = 0; o < Outs; ++o) {
      rscale[r][o] = n[o] < a.outputs ? RowScale(p, first + n[o]) : 1.0f;
    }
  }
  std::uint64_t dd_bits0 = 0ULL;
  std::uint64_t dd_bits1 = 0ULL;
#pragma unroll
  for (int o = 0; o < Outs; ++o) {
    if (n[o] >= a.outputs) continue;
    const bool ts0_bad = NvIsExtremeTs(rscale[0][o]);
    const bool ts1_bad = (Regions == 2) && NvIsExtremeTs(rscale[Regions == 2 ? 1 : 0][o]);
    const bool nz0 = __any_sync(0xFFFFFFFFU, (nz_w & (1U << static_cast<std::uint32_t>(o))) != 0U);
    const bool nz1 =
        (Regions == 2) &&
        __any_sync(0xFFFFFFFFU, (nz_w & (1U << static_cast<std::uint32_t>(Outs + o))) != 0U);
    const bool zero_w0 = !nz0;
    const bool zero_w1 = (Regions == 2) && !nz1;
#pragma unroll
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const std::uint32_t shift = static_cast<std::uint32_t>((o * Cols) + t);
        const float s0 = ts0_bad ? 0.0f : __fmul_rn(WarpSum(acc[0][o][t]), rscale[0][o]);
        const bool need_dd0 = ts0_bad || (!(zero_w0 && isfinite(warp_mx[t]) && s0 == 0.0f) &&
                                          NvRowNeedsF64(false, warp_mx[t], s0));
        if (need_dd0) dd_bits0 |= 1ULL << shift;
        if constexpr (Regions == 1) {
          if (!need_dd0 && lane == 0) {
            float out = s0;
            if (a.c != nullptr) {
              out = __fadd_rn(out, a.c[(static_cast<std::uint64_t>(t) * a.c_stride) + n[o]]);
            }
            if (a.relu2) {
              out = out > 0.0f ? __fmul_rn(out, out) : 0.0f;
            }
            a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n[o]] = out;
          }
        } else {
          const float s1 = ts1_bad ? 0.0f : __fmul_rn(WarpSum(acc[1][o][t]), rscale[1][o]);
          const bool need_dd1 = ts1_bad || (!(zero_w1 && isfinite(warp_mx2[t]) && s1 == 0.0f) &&
                                            NvRowNeedsF64(false, warp_mx2[t], s1));
          if (need_dd1) dd_bits1 |= 1ULL << shift;
          if (lane == 0) {
            if (!need_dd0 && !need_dd1) {
              a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n[o]] =
                  Glu(a.glu, s0, s1, a.limit);
            } else if (!need_dd0) {
              a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n[o]] = s0;
            } else if (!need_dd1) {
              a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n[o]] = s1;
            }
          }
        }
      }
    }
  }
  if ((dd_bits0 | dd_bits1) == 0ULL) {
    return;
  }
  // Pass 2 (cold exact F64): compute only F64-flagged outputs with a single inlined call site.
#pragma unroll 1
  for (int o = 0; o < Outs; ++o) {
    const std::uint32_t out_n =
        StagedOutput<Span>(blockIdx.x, warp + (kVectorWarps * static_cast<std::uint32_t>(o)));
    if (out_n >= a.outputs) continue;
#pragma unroll 1
    for (int t = 0; t < Cols; ++t) {
      if (static_cast<std::uint32_t>(t) < a.rows) {
        const std::uint32_t shift = static_cast<std::uint32_t>((o * Cols) + t);
        const bool need_dd0 = ((dd_bits0 >> shift) & 1ULL) != 0ULL;
        if constexpr (Regions == 1) {
          if (need_dd0) {
            float out = Nvfp4CallExactDotF64<true>(
                a.w, a.first + out_n, a.x + (static_cast<std::uint64_t>(t) * a.x_stride), lane);
            if (lane == 0) {
              if (a.c != nullptr) {
                out = __fadd_rn(out, a.c[(static_cast<std::uint64_t>(t) * a.c_stride) + out_n]);
              }
              if (a.relu2) {
                out = out > 0.0f ? __fmul_rn(out, out) : 0.0f;
              }
              a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + out_n] = out;
            }
          }
        } else {
          const bool need_dd1 = ((dd_bits1 >> shift) & 1ULL) != 0ULL;
          if (need_dd0 || need_dd1) {
            float v0 = 0.0f;
            float v1 = 0.0f;
            if (lane == 0 && !(need_dd0 && need_dd1)) {
              const float saved = a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + out_n];
              if (need_dd0) {
                v1 = saved;
              } else {
                v0 = saved;
              }
            }
#pragma unroll 1
            for (int reg = 0; reg < 2; ++reg) {
              if ((reg == 0 && need_dd0) || (reg == 1 && need_dd1)) {
                const Operand& op = (reg == 0) ? a.w : a.w2;
                const std::uint32_t row_id = ((reg == 0) ? a.first : a.first2) + out_n;
                const float* const x_ptr =
                    ((reg == 0) ? a.x : x2) + (static_cast<std::uint64_t>(t) * a.x_stride);
                const float val = Nvfp4CallExactDotF64<true>(op, row_id, x_ptr, lane);
                if (reg == 0) {
                  v0 = val;
                } else {
                  v1 = val;
                }
              }
            }
            if (lane == 0) {
              a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + out_n] =
                  Glu(a.glu, v0, v1, a.limit);
            }
          }
        }
      }
    }
  }
}

template <class D, int Cols>
__global__ void __launch_bounds__(kVectorWarps * 32) Nvfp4VectorGluSafeKernel(const Args a) {
  constexpr bool kAtoms = std::is_same_v<D, Nvfp4Atoms>;
  constexpr int kMyRows = (Cols + kVectorWarps - 1) / kVectorWarps;
  __shared__ float smem_max_x[Cols];
  __shared__ float smem_max_x2[Cols];
  DecodePdlSync();
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t warp = threadIdx.x >> 5U;
  const std::uint32_t n = (blockIdx.x * kVectorWarps) + warp;
  const bool active = n < a.outputs;
  const std::uint32_t gate_row = active ? (a.first + n) : a.first;
  const std::uint32_t up_row = active ? (a.first2 + n) : a.first2;
  const float ts_g = active ? RowScale(a.w, gate_row) : 1.0f;
  const float ts_u = active ? RowScale(a.w2, up_row) : 1.0f;
  const bool ts_g_bad = active && NvIsExtremeTs(ts_g);
  const bool ts_u_bad = active && NvIsExtremeTs(ts_u);
  const float* const x2 = a.x2 != nullptr ? a.x2 : a.x;
  const bool diff_x2 = x2 != a.x;
  const std::uint32_t segs = a.w.k / kSegment;
  float g[Cols];
  float u[Cols];
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    g[t] = 0.0f;
    u[t] = 0.0f;
  }
  float my_max_x[kMyRows];
  float my_max_x2[kMyRows];
#pragma unroll
  for (int r = 0; r < kMyRows; ++r) {
    my_max_x[r] = 0.0f;
    my_max_x2[r] = 0.0f;
  }
  if (active && !(ts_g_bad && ts_u_bad)) {
    if (!diff_x2) {
      for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
        Values w;
        NvLoadUnscaled<D>(a.w, gate_row, seg, w);
        NvAccumulateTrackXWarp<Cols, kMyRows>(a, seg, w, g, a.x, warp, my_max_x);
        NvLoadUnscaled<D>(a.w2, up_row, seg, w);
        Accumulate<Cols>(a, seg, w, u, a.x);
      }
    } else {
      for (std::uint32_t seg = lane; seg < segs; seg += 32U) {
        Values w;
        NvLoadUnscaled<D>(a.w, gate_row, seg, w);
        NvAccumulateTrackXWarp<Cols, kMyRows>(a, seg, w, g, a.x, warp, my_max_x);
        NvLoadUnscaled<D>(a.w2, up_row, seg, w);
        NvAccumulateTrackXWarp<Cols, kMyRows>(a, seg, w, u, x2, warp, my_max_x2);
      }
    }
  } else {
#pragma unroll
    for (int r = 0; r < kMyRows; ++r) {
      const std::uint32_t t = warp + (static_cast<std::uint32_t>(r) * kVectorWarps);
      if (t < static_cast<std::uint32_t>(Cols) && t < a.rows) {
        my_max_x[r] = NvScanRowMaxX(a.x + (static_cast<std::uint64_t>(t) * a.x_stride), segs, lane);
        if (diff_x2) {
          my_max_x2[r] =
              NvScanRowMaxX(x2 + (static_cast<std::uint64_t>(t) * a.x_stride), segs, lane);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kMyRows; ++r) {
    const std::uint32_t t = warp + (static_cast<std::uint32_t>(r) * kVectorWarps);
    if (t < static_cast<std::uint32_t>(Cols)) {
      const float mxg = (t < a.rows) ? NvWarpMax(my_max_x[r]) : 0.0f;
      if (lane == 0) smem_max_x[t] = mxg;
      if (diff_x2) {
        const float mxu = (t < a.rows) ? NvWarpMax(my_max_x2[r]) : 0.0f;
        if (lane == 0) smem_max_x2[t] = mxu;
      }
    }
  }
  __syncthreads();
  DecodePdlLc();
  if (!active) {
    return;
  }
  std::uint32_t dd_g_mask = 0U;
  std::uint32_t dd_u_mask = 0U;
#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    if (static_cast<std::uint32_t>(t) < a.rows) {
      const float mxg = smem_max_x[t];
      const float mxu = diff_x2 ? smem_max_x2[t] : mxg;
      constexpr bool kHoistTs = std::is_same_v<D, Nvfp4Atoms> || std::is_same_v<D, Nvfp4Split>;
      const float gv =
          ts_g_bad ? 0.0f : (kHoistTs ? __fmul_rn(WarpSum(g[t]), ts_g) : WarpSum(g[t]));
      const float uv =
          ts_u_bad ? 0.0f : (kHoistTs ? __fmul_rn(WarpSum(u[t]), ts_u) : WarpSum(u[t]));
      const bool dd_g = NvRowNeedsF64(ts_g_bad, mxg, gv);
      const bool dd_u = NvRowNeedsF64(ts_u_bad, mxu, uv);
      if (dd_g) dd_g_mask |= 1U << static_cast<std::uint32_t>(t);
      if (dd_u) dd_u_mask |= 1U << static_cast<std::uint32_t>(t);
      if (lane == 0) {
        if (!dd_g && !dd_u) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = Glu(a.glu, gv, uv, a.limit);
        } else if (!dd_g) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = gv;
        } else if (!dd_u) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = uv;
        }
      }
    }
  }
  if ((dd_g_mask | dd_u_mask) == 0U) {
    return;
  }
#pragma unroll 1
  for (int t = 0; t < Cols; ++t) {
    if (static_cast<std::uint32_t>(t) < a.rows) {
      const bool dd_g = ((dd_g_mask >> static_cast<std::uint32_t>(t)) & 1U) != 0U;
      const bool dd_u = ((dd_u_mask >> static_cast<std::uint32_t>(t)) & 1U) != 0U;
      if (dd_g || dd_u) {
        float v0 = 0.0f;
        float v1 = 0.0f;
        if (lane == 0 && !(dd_g && dd_u)) {
          const float saved = a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n];
          if (dd_g) {
            v1 = saved;
          } else {
            v0 = saved;
          }
        }
#pragma unroll 1
        for (int reg = 0; reg < 2; ++reg) {
          if ((reg == 0 && dd_g) || (reg == 1 && dd_u)) {
            const Operand& op = (reg == 0) ? a.w : a.w2;
            const std::uint32_t row_id = (reg == 0) ? gate_row : up_row;
            const float* const x_ptr =
                ((reg == 0) ? a.x : x2) + (static_cast<std::uint64_t>(t) * a.x_stride);
            const float val = Nvfp4CallExactDotF64<kAtoms>(op, row_id, x_ptr, lane);
            if (reg == 0) {
              v0 = val;
            } else {
              v1 = val;
            }
          }
        }
        if (lane == 0) {
          a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = Glu(a.glu, v0, v1, a.limit);
        }
      }
    }
  }
}

template <int Cols, int Outs, int Regions, int Depth>
Status LaunchNvfp4StagedAtomsSafe(const Args& a, Stream stream) {
  constexpr int kSpan = 2 * Outs;
  const dim3 grid(((a.outputs + kStagedRows - 1U) / kStagedRows) * (32U / kSpan));
  const dim3 block(kVectorWarps * 32);
  auto* const s = static_cast<cudaStream_t>(stream);
  const char* const what = Regions == 2
                               ? "llmp.decode.vector_glu"
                               : (Outs == 1 ? "llmp.decode.vector" : "llmp.decode.vector_outs");
  if (AtomScalesGlobal()) {
    return LaunchWithPdl(
        Nvfp4StagedAtomsSafeKernel<kSpan, Cols, Outs, Regions, Depth, false, false>, grid, block,
        AtomPadDiagnostic(), s, a, what);
  }
  const std::uint64_t scale_bytes = StagedBytes<Nvfp4Atoms>(a.w.k, kSpan, Regions);
  if constexpr ((Cols == 2 || Cols == 4) && Depth <= 2) {
    constexpr std::uint64_t kCoopXBytesCols =
        static_cast<std::uint64_t>(Cols) * kCoopXTileK * sizeof(float);
    if ((Regions == 1 || a.x2 == nullptr || a.x2 == a.x) &&
        (scale_bytes + kCoopXBytesCols) <= BlockSharedBytes()) {
      return LaunchWithPdl(
          Nvfp4StagedAtomsSafeKernel<kSpan, Cols, Outs, Regions, Depth, true, true>, grid, block,
          static_cast<std::size_t>(scale_bytes + kCoopXBytesCols), s, a, what);
    }
  }
  return LaunchWithPdl(Nvfp4StagedAtomsSafeKernel<kSpan, Cols, Outs, Regions, Depth, true, false>,
                       grid, block, static_cast<std::size_t>(scale_bytes), s, a, what);
}

template <int Cols, int Outs, int Regions>
Status LaunchNvfp4StagedAtomsSafeDepth(const Args& a, Stream stream) {
  switch (AtomDepthDiagnostic()) {
    case 1:
      return LaunchNvfp4StagedAtomsSafe<Cols, Outs, Regions, 1>(a, stream);
    case 2:
      return LaunchNvfp4StagedAtomsSafe<Cols, Outs, Regions, 2>(a, stream);
    case 4:
      return LaunchNvfp4StagedAtomsSafe<Cols, Outs, Regions, 4>(a, stream);
    case 8:
      return LaunchNvfp4StagedAtomsSafe<Cols, Outs, Regions, 8>(a, stream);
    default:
      break;
  }
  const bool one_wave =
      ((a.outputs + kStagedRows - 1U) / kStagedRows) * (32U / (2U * Outs)) < kStagedDepth1Blocks;
  if (!one_wave && (Cols == 1 || VectorOutsDevice())) {
    return LaunchNvfp4StagedAtomsSafe<Cols, Outs, Regions, kStagedDepth>(a, stream);
  }
  return LaunchNvfp4StagedAtomsSafe<Cols, Outs, Regions, 1>(a, stream);
}

std::uint32_t Nvfp4DeviceSmCount() {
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

template <int Cols, int Regions>
std::optional<Status> TryLaunchNvfp4StagedAtomsSafe(const Args& a, Stream stream) {
  const int forced = AtomOutsDiagnostic();
  int outs = forced >= 0 ? forced : StagedAtomsOuts(Cols, a.w.k);
  const bool staged_scales = !AtomScalesGlobal();
  if (forced < 0) {
    if (Regions == 2 && Cols == 4 && outs > 2) outs = 2;
    // At multi-row plain products (Cols == 2 or 4, Regions == 1), Outs=2
    // halves per-block scale SMEM and register pressure while doubling grid
    // blocks so every projection fills multiple waves at Depth=2 (measured on
    // GB10: plain C2 20.19 -> 17.76 ms, C3 22.14 -> 21.71 ms, C4 24.48 -> 24.05 ms).
    const bool narrow_outs4 = (Regions == 1 && (Cols == 2 || Cols == 4) && outs == 4 &&
                               StagedAtomsFit<Nvfp4Atoms>(a, 4, 1, staged_scales, true));
    if (narrow_outs4) outs = 2;
    while (outs > 1 && !StagedAtomsFit<Nvfp4Atoms>(a, 2 * outs, Regions, staged_scales, true))
      outs /= 2;
    if (Regions == 2 && Cols <= 2 && outs == 1) return std::nullopt;
    if (outs == 2) {
      const std::uint32_t nsm = Nvfp4DeviceSmCount();
      if (nsm > 0U && (((a.outputs + kStagedRows - 1U) / kStagedRows) * (32U / 4U)) < (2U * nsm) &&
          StagedAtomsFit<Nvfp4Atoms>(a, 2, Regions, staged_scales, true)) {
        outs = 1;
      }
    }
  }
  if (outs <= 0 || a.rows == 0 ||
      !StagedAtomsFit<Nvfp4Atoms>(a, 2 * outs, Regions, staged_scales, true)) {
    return std::nullopt;
  }
  if (outs == 4) return LaunchNvfp4StagedAtomsSafeDepth<Cols, 4, Regions>(a, stream);
  if (outs == 2) return LaunchNvfp4StagedAtomsSafeDepth<Cols, 2, Regions>(a, stream);
  return LaunchNvfp4StagedAtomsSafeDepth<Cols, 1, Regions>(a, stream);
}

template <class D, int Cols>
Status LaunchNvfp4VectorSafeCols(const Args& a, Stream stream) {
  auto* const s = static_cast<cudaStream_t>(stream);
  if constexpr (std::is_same_v<D, Nvfp4Atoms>) {
    if (auto staged = TryLaunchNvfp4StagedAtomsSafe<Cols, 1>(a, stream)) return *staged;
  }
  if constexpr (std::is_same_v<D, Nvfp4Split> && (Cols == 2 || Cols == 4)) {
    constexpr VectorOutsForm kShort = VectorOutsOf<Nvfp4Split>(Cols, false);
    constexpr VectorOutsForm kLong = VectorOutsOf<Nvfp4Split>(Cols, true);
    constexpr std::uint32_t kMinBlocks =
        Cols == 4 ? kVectorOutsMinBlocksCols4 : kVectorOutsMinBlocks;
    const auto wide = [&](int outs) {
      const std::uint32_t warps = VectorOutsWarps<Nvfp4Split, Cols>(a.outputs);
      const bool row_match =
          Cols == 4 ? (a.rows == 3U || a.rows == 4U) : (a.rows == static_cast<std::uint32_t>(Cols));
      return row_match &&
             Blocks(a.outputs, warps * static_cast<std::uint32_t>(outs)) >= kMinBlocks &&
             VectorOutsDevice();
    };
    const auto launch_outs = [&]<int Outs>() -> Status {
      if constexpr (Cols == 2 || Cols == 4) {
        if (VectorOutsWarps<Nvfp4Split, Cols>(a.outputs) == 2U) {
          return LaunchWithPdl(Nvfp4SplitOutsSafeKernel<Cols, Outs, 2>,
                               dim3(Blocks(a.outputs, 2U * Outs)), dim3(2U * 32U), 0, s, a,
                               "llmp.decode.vector_outs");
        }
        return LaunchWithPdl(Nvfp4SplitOutsSafeKernel<Cols, Outs, 4>,
                             dim3(Blocks(a.outputs, 4U * Outs)), dim3(4U * 32U), 0, s, a,
                             "llmp.decode.vector_outs");
      } else {
        return LaunchWithPdl(Nvfp4SplitOutsSafeKernel<Cols, Outs, kVectorWarps>,
                             dim3(Blocks(a.outputs, kVectorWarps * Outs)), dim3(kVectorWarps * 32U),
                             0, s, a, "llmp.decode.vector_outs");
      }
    };
    if (a.w.k >= kPipelinedVectorK) {
      if constexpr (kLong.outs > 1) {
        if (wide(kLong.outs)) return launch_outs.template operator()<kLong.outs>();
      }
    } else {
      if constexpr (kShort.outs > 1) {
        if (wide(kShort.outs)) return launch_outs.template operator()<kShort.outs>();
      }
    }
  }
  if constexpr (std::is_same_v<D, Nvfp4Split> && Cols == 8) {
    const std::uint32_t warps = a.outputs <= 2048U ? 2U : 4U;
    if (a.rows >= 5U && a.rows <= 8U &&
        Blocks(a.outputs, warps * 2U) >= kVectorOutsMinBlocksCols4 && VectorOutsDevice()) {
      if (warps == 2U) {
        return LaunchWithPdl(Nvfp4SplitOutsSafeKernel<8, 2, 2, 1>, dim3(Blocks(a.outputs, 2U * 2U)),
                             dim3(2U * 32U), 0, s, a, "llmp.decode.vector_outs");
      }
      return LaunchWithPdl(Nvfp4SplitOutsSafeKernel<8, 2, 4, 1>, dim3(Blocks(a.outputs, 4U * 2U)),
                           dim3(4U * 32U), 0, s, a, "llmp.decode.vector_outs");
    }
  }
  const dim3 grid(Blocks(a.outputs, kVectorWarps));
  const dim3 block(kVectorWarps * 32);
  if constexpr (Cols <= 4) {
    if (a.w.k >= kPipelinedVectorK) {
      return LaunchWithPdl(Nvfp4VectorSafeKernel<D, Cols, true>, grid, block, 0, s, a,
                           "llmp.decode.vector");
    }
  }
  return LaunchWithPdl(Nvfp4VectorSafeKernel<D, Cols, false>, grid, block, 0, s, a,
                       "llmp.decode.vector");
}

template <class D>
Status LaunchNvfp4Vector(const Args& a, Stream stream) {
  if (auto r = TryLaunchNvfp4Sm86Vector(a, std::is_same_v<D, Nvfp4Atoms>, stream)) return *r;
  if (a.rows <= 1) return LaunchNvfp4VectorSafeCols<D, 1>(a, stream);
  if (a.rows <= 2) return LaunchNvfp4VectorSafeCols<D, 2>(a, stream);
  if (a.rows <= 4) return LaunchNvfp4VectorSafeCols<D, 4>(a, stream);
  if (a.rows <= 8) return LaunchNvfp4VectorSafeCols<D, 8>(a, stream);
  return LaunchNvfp4VectorSafeCols<D, 16>(a, stream);
}

template <class D>
Status LaunchNvfp4VectorGlu(const Args& a, Stream stream) {
  if constexpr (std::is_same_v<D, Nvfp4Atoms>) {
    if (a.rows >= 1 && a.rows <= kStagedGluMaxRows) {
      if (a.rows <= 1) {
        if (auto staged = TryLaunchNvfp4StagedAtomsSafe<1, 2>(a, stream)) return *staged;
      } else if (a.rows <= 2) {
        if (auto staged = TryLaunchNvfp4StagedAtomsSafe<2, 2>(a, stream)) return *staged;
      } else {
        if (auto staged = TryLaunchNvfp4StagedAtomsSafe<4, 2>(a, stream)) return *staged;
      }
    }
  }
  const dim3 grid(Blocks(a.outputs, kVectorWarps));
  const dim3 block(kVectorWarps * 32);
  auto* const s = static_cast<cudaStream_t>(stream);
  if constexpr (std::is_same_v<D, Nvfp4Split>) {
    if ((a.rows == 3U || a.rows == 4U) && (a.x2 == nullptr || a.x2 == a.x) &&
        Blocks(a.outputs, 4U * 2U) >= kVectorOutsMinBlocksCols4 && VectorOutsDevice()) {
      return LaunchWithPdl(Nvfp4SplitOutsSafeKernel<4, 2, 4, 2>, dim3(Blocks(a.outputs, 4U * 2U)),
                           dim3(4U * 32U), 0, s, a, "llmp.decode.vector_glu");
    }
  }
  if (a.rows <= 1) {
    return LaunchWithPdl(Nvfp4VectorGluSafeKernel<D, 1>, grid, block, 0, s, a,
                         "llmp.decode.vector_glu");
  }
  if (a.rows <= 2) {
    return LaunchWithPdl(Nvfp4VectorGluSafeKernel<D, 2>, grid, block, 0, s, a,
                         "llmp.decode.vector_glu");
  }
  if (a.rows <= 4) {
    return LaunchWithPdl(Nvfp4VectorGluSafeKernel<D, 4>, grid, block, 0, s, a,
                         "llmp.decode.vector_glu");
  }
  if (a.rows <= 8) {
    return LaunchWithPdl(Nvfp4VectorGluSafeKernel<D, 8>, grid, block, 0, s, a,
                         "llmp.decode.vector_glu");
  }
  return LaunchWithPdl(Nvfp4VectorGluSafeKernel<D, 16>, grid, block, 0, s, a,
                       "llmp.decode.vector_glu");
}

template <class D>
constexpr DecoderKernels Nvfp4CustomKernels() {
  DecoderKernels k;
  k.by_template[static_cast<int>(Template::kVector)] = &LaunchNvfp4Vector<D>;
  k.by_template[static_cast<int>(Template::kVectorGlu)] = &LaunchNvfp4VectorGlu<D>;
  k.by_template[static_cast<int>(Template::kMatrix)] = &LaunchMatrix<D, true>;
  k.by_template[static_cast<int>(Template::kMatrixFma)] = &LaunchMatrix<D, false>;
  k.by_template[static_cast<int>(Template::kGrouped)] = &LaunchNvfp4Grouped<D>;
  k.by_template[static_cast<int>(Template::kGroupedGlu)] = &LaunchNvfp4GroupedGlu<D>;
  k.by_template[static_cast<int>(Template::kRows)] = &LaunchRows<D>;
  return k;
}

constexpr DecoderKernels Nvfp4SplitKernels() { return Nvfp4CustomKernels<Nvfp4Split>(); }

constexpr DecoderKernels Nvfp4AtomsKernels() { return Nvfp4CustomKernels<Nvfp4Atoms>(); }

// Raw-compressed 4-stage pipelined GEMV for GGML block_nvfp4 (1-2 rows) with
// Blackwell PDL (Programmatic Dependent Launch):
// - Prefetches the first 4 compressed weight segments into L2 before
//   cudaGridDependencySynchronize(), overlapping weight prefetches with the
//   preceding kernel's tail wave without issuing LDG before ACQBULK (RE-069),
//   and triggers programmatic launch completion before the final warp
//   reduction/store.
// - Preserves VectorKernel<Nvfp4GgmlBlocks>'s exact arithmetic and fmaf order
//   bit-for-bit across all batch sizes (rows >= 3 use LaunchVector).
__device__ __forceinline__ void NvPdlSignal() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ void NvPdlWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  asm volatile("" : : : "memory");
}

template <auto Kernel, class... LaunchArgs>
Status LaunchNvPdl(dim3 grid, dim3 block, cudaStream_t stream, const char* label,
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
  if (err != cudaSuccess) {
    return std::unexpected(std::string(label) + ": " + cudaGetErrorString(err));
  }
  return {};
}

__device__ __forceinline__ void DecodeNvfp4GgmlSeg(std::uint32_t sc, std::uint32_t w0,
                                                   std::uint32_t w1, std::uint32_t sub_shift,
                                                   float ts, Values& v) {
  const std::uint32_t sb = (sc >> sub_shift) & 0xFFU;
#if defined(LLMP_PRECISION_E2M1_CVT)
  __half2 s2;
  if ((sb & 0x80U) == 0U) {
    const __half_raw sh = __nv_cvt_fp8_to_halfraw(static_cast<unsigned char>(sb), __NV_E4M3);
    s2 = __half2(__half2_raw{sh.x, sh.x});
  } else {
    s2 = __float2half2_rn(Ue4m3(sb));
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f0 = __half22float2(__hmul2(precision::E2m1x2((w0 >> (8 * j)) & 0xFFU), s2));
    v[j] = f0.x * ts;
    v[j + 8] = f0.y * ts;
    const float2 f1 = __half22float2(__hmul2(precision::E2m1x2((w1 >> (8 * j)) & 0xFFU), s2));
    v[j + 4] = f1.x * ts;
    v[j + 12] = f1.y * ts;
  }
#else
  const float s = Ue4m3(sb);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const std::uint32_t b0 = (w0 >> (8 * j)) & 0xFFU;
    v[j] = (E2m1(b0 & 15U) * s) * ts;
    v[j + 8] = (E2m1(b0 >> 4U) * s) * ts;
    const std::uint32_t b1 = (w1 >> (8 * j)) & 0xFFU;
    v[j + 4] = (E2m1(b1 & 15U) * s) * ts;
    v[j + 12] = (E2m1(b1 >> 4U) * s) * ts;
  }
#endif
}

template <int Cols>
__global__ void __launch_bounds__(kVectorWarps * 32) Nvfp4GgmlVectorKernel(const Args a) {
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t n = (blockIdx.x * kVectorWarps) + (threadIdx.x >> 5U);
  const std::uint32_t row = a.first + n;
  const std::uint32_t segs = a.w.k / kSegment;
  const std::uint8_t* const row_data = a.w.data + (static_cast<std::uint64_t>(row) * a.w.row_bytes);
  const std::uint32_t sub = lane & 3U;
  const std::uint32_t sub_shift = sub * 8U;
  const std::uint32_t code_off = 4U + (sub * 8U);

  constexpr int kPipe = 4;
  if (n < a.outputs) {
#pragma unroll
    for (int u = 0; u < kPipe; ++u) {
      const std::uint32_t pseg = lane + (32U * static_cast<std::uint32_t>(u));
      if (pseg < segs && sub == 0U) {
        const std::uint8_t* const blk =
            row_data + (static_cast<std::uint64_t>(pseg >> 2U) * kGgmlNvfp4BlockBytes);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(blk));
      }
    }
  }
  NvPdlWait();
  if (n >= a.outputs) {
    NvPdlSignal();
    return;
  }

  const float scale =
      a.w.tensor_scale != nullptr ? a.w.tensor_scale[row / a.w.rows_per_scale] : 1.0f;

  float acc[Cols];
#pragma unroll
  for (int t = 0; t < Cols; ++t) acc[t] = 0.0f;

  struct RawSeg {
    std::uint32_t sc;
    std::uint32_t w0;
    std::uint32_t w1;
  };
  // Coherent loads (no __ldg) so NVCC cannot hoist LDG.E.CONSTANT above ACQBULK (RE-069).
  const auto fetch = [&](std::uint32_t seg) -> RawSeg {
    const std::uint8_t* const blk =
        row_data + (static_cast<std::uint64_t>(seg >> 2U) * kGgmlNvfp4BlockBytes);
    const auto* const c = reinterpret_cast<const std::uint32_t*>(blk + code_off);
    return {
        .sc = *reinterpret_cast<const std::uint32_t*>(blk),
        .w0 = c[0],
        .w1 = c[1],
    };
  };
  const auto consume = [&](std::uint32_t seg, const RawSeg& raw) {
    Values v;
    DecodeNvfp4GgmlSeg(raw.sc, raw.w0, raw.w1, sub_shift, scale, v);
    Accumulate<Cols>(a, seg, v, acc, a.x);
  };

  std::uint32_t seg = lane;
  for (; seg + (32U * (kPipe - 1)) < segs; seg += 32U * kPipe) {
    RawSeg raw[kPipe];
#pragma unroll
    for (int u = 0; u < kPipe; ++u) raw[u] = fetch(seg + (32U * static_cast<std::uint32_t>(u)));
#pragma unroll
    for (int u = 0; u < kPipe; ++u) consume(seg + (32U * static_cast<std::uint32_t>(u)), raw[u]);
  }
  for (; seg < segs; seg += 32U) {
    const RawSeg raw = fetch(seg);
    consume(seg, raw);
  }
  NvPdlSignal();

#pragma unroll
  for (int t = 0; t < Cols; ++t) {
    if (static_cast<std::uint32_t>(t) < a.rows) {
      const float s = WarpSum(acc[t]);
      if (lane == 0) {
        a.y[(static_cast<std::uint64_t>(t) * a.y_stride) + n] = s;
      }
    }
  }
}

Status LaunchNvfp4GgmlVector(const Args& a, Stream stream) {
  if (a.rows <= 2U && a.w.k >= 2048U && (a.w.k % kGgmlNvfp4Block) == 0U &&
      (reinterpret_cast<std::uintptr_t>(a.w.data) & 3U) == 0U && (a.w.row_bytes & 3U) == 0U) {
    auto* const s = static_cast<cudaStream_t>(stream);
    const dim3 grid(Blocks(a.outputs, kVectorWarps));
    const dim3 block(kVectorWarps * 32U);
    if (a.rows <= 1U) {
      return LaunchNvPdl<&Nvfp4GgmlVectorKernel<1>>(grid, block, s, "llmp.decode.vector", a);
    }
    return LaunchNvPdl<&Nvfp4GgmlVectorKernel<2>>(grid, block, s, "llmp.decode.vector", a);
  }
  return LaunchVector<Nvfp4GgmlBlocks>(a, stream);
}

constexpr DecoderKernels Nvfp4GgmlBlocksKernels() {
  DecoderKernels k = KernelsOf<Nvfp4GgmlBlocks>();
  k.by_template[static_cast<int>(Template::kVector)] = &LaunchNvfp4GgmlVector;
  return k;
}

constexpr DecoderKernels kSplit = Nvfp4SplitKernels();
constexpr DecoderKernels kAtoms = Nvfp4AtomsKernels();
constexpr DecoderKernels kInterleaved = KernelsOf<Nvfp4Interleaved>();
constexpr DecoderKernels kGgmlBlocks = Nvfp4GgmlBlocksKernels();

}  // namespace

bool Nvfp4DensePipeFits(const Operand& w) { return (w.k > 0U) && ((w.k % kNvDenseBK) == 0U); }

Status LaunchNvfp4DensePipe(const Args& a, Stream stream) {
  if (!Nvfp4DensePipeFits(a.w)) {
    return std::unexpected("nvfp4 dense pipe: K must be a positive multiple of 64");
  }
  const bool atoms = (a.tile_form == 1U);
  const bool bf16_in = a.x_bf16 != nullptr;
  const bool bf16_out = a.y_bf16 != nullptr;
  auto* const s = static_cast<cudaStream_t>(stream);
  if (atoms) {
    if (bf16_in && bf16_out) return LaunchNvfp4DensePipeKind<true, true, true>(a, s);
    if (bf16_in) return LaunchNvfp4DensePipeKind<true, true, false>(a, s);
    if (bf16_out) return LaunchNvfp4DensePipeKind<true, false, true>(a, s);
    return LaunchNvfp4DensePipeKind<true, false, false>(a, s);
  }
  if (bf16_in && bf16_out) return LaunchNvfp4DensePipeKind<false, true, true>(a, s);
  if (bf16_in) return LaunchNvfp4DensePipeKind<false, true, false>(a, s);
  if (bf16_out) return LaunchNvfp4DensePipeKind<false, false, true>(a, s);
  return LaunchNvfp4DensePipeKind<false, false, false>(a, s);
}

const DecoderKernels* Nvfp4Kernels(DecoderId id) {
  switch (id) {
    case DecoderId::kNvfp4Split:
      return &kSplit;
    case DecoderId::kNvfp4Atoms:
      return &kAtoms;
    case DecoderId::kNvfp4Interleaved:
      return &kInterleaved;
    case DecoderId::kNvfp4GgmlBlocks:
      return &kGgmlBlocks;
    default:
      return nullptr;
  }
}

}  // namespace llmp::kernels::decode
