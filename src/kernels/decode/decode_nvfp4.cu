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

enum class Nvfp4Epilogue : std::uint8_t { kPlain, kRelu2 };

constexpr std::uint32_t NvGroupedPipeSplitM(std::uint32_t pairs, std::uint32_t experts,
                                            std::uint32_t bm) {
  if (experts == 0) return 1;
  const std::uint64_t tiles =
      ((4ULL * pairs) + (static_cast<std::uint64_t>(bm) * experts) - 1) /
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
    const __half2_raw lo =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<std::uint16_t>(sc), __NV_E4M3);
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
  const std::uint32_t h2_bits =
      (((byte_val & 0x08U) << 12U) | ((byte_val & 0x07U) << 9U)) |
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
  const std::uint8_t* const b_row_data =
      w.data + (static_cast<std::uint64_t>(b_row) * w.row_bytes);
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
          *reinterpret_cast<uint2*>(a_dst) =
              make_uint2(PackBf16x2(v.x, v.y), PackBf16x2(v.z, v.w));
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
          sc_word = Byte(sp) | (Byte(sp + 1U) << 8U) | (Byte(sp + 2U) << 16U) |
                    (Byte(sp + 3U) << 24U);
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
      auto* const dst =
          static_cast<__nv_bfloat16*>(a.y_bf16) + (static_cast<std::uint64_t>(row) * a.y_stride) +
          col;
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
      const std::uint32_t r0 =
          m0 + (wm * static_cast<std::uint32_t>(kBM / 2)) + (static_cast<std::uint32_t>(mt) * 16U) +
          g;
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
         cudaFuncSetAttribute(
             Nvfp4DensePipeKernel<kBM, kBN, kStages, kAtoms, kBf16In, kBf16Out>,
             cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem)) == cudaSuccess;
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

template <int kBM, bool kAtoms, bool kBf16In = false, bool kBf16Out = false,
          Nvfp4Epilogue kEpilogue = Nvfp4Epilogue::kPlain>
__global__ void __launch_bounds__(kNvPipeThreads) Nvfp4GroupedPipeKernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kWarpM = (kBM == 128) ? 2 : 1;
  constexpr int kWarpN = 8 / kWarpM;
  constexpr int kMt = (kBM / kWarpM) / 16;       // 4 (64 rows/warp)
  constexpr int kNt = (kNvPipeBN / kWarpN) / 8;  // 2 (16 cols/warp) or 4 (32 cols/warp)
  constexpr std::uint32_t kWarpNCols = static_cast<std::uint32_t>(kNvPipeBN / kWarpN);
  // 2-stage XOR-swizzled SMEM: 25 KiB for BM=64, 41 KiB (<= 48 KiB, 2 CTAs/SM on GB10) for BM=128.
  __shared__ __align__(16) __nv_bfloat16 as[2][kBM * kNvPipeBK];
  __shared__ __align__(16) std::uint8_t b_codes[2][kNvPipeBN * kNvPipeCodeStride];
  __shared__ __align__(16) std::uint32_t b_scales[2][kNvPipeBN];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t n0 = blockIdx.x * kNvPipeBN;
  const std::uint32_t e = blockIdx.z;
  const std::int32_t lo = __ldg(a.offsets + e);
  const std::int32_t hi = __ldg(a.offsets + e + 1);
  const std::uint32_t begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
  const std::uint32_t end =
      hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
  if (begin + (blockIdx.y * static_cast<std::uint32_t>(kBM)) >= end) return;
  const bool use_up_table = (kEpilogue == Nvfp4Epilogue::kRelu2) && (a.experts2 != nullptr);
  const Operand w = use_up_table ? a.experts2[e] : a.experts[e];
  const Operand& w_fmt = use_up_table ? a.w2 : a.w;
  const std::uint32_t first_row = use_up_table ? a.first2 : a.first;
  if (w.k != w_fmt.k || w.rows != w_fmt.rows) return;
  const float up_sc =
      (kEpilogue == Nvfp4Epilogue::kRelu2 && a.up_scale != nullptr) ? __ldg(a.up_scale + e) : 1.0f;

  const std::uint32_t steps = w.k / kNvPipeBK;
  const std::uint32_t k_blocks = w.k / kNvfp4Block;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = (kWarpM == 2) ? (warp_id >> 2U) : 0U;
  const std::uint32_t wn = (kWarpM == 2) ? (warp_id & 3U) : warp_id;
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  // B loader mapping: 2 threads per weight row, each loading 16 bytes (32 4-bit codes).
  const std::uint32_t br = tid >> 1U;
  const std::uint32_t half = tid & 1U;
  const std::uint32_t bn = n0 + br;
  const bool b_live = bn < a.outputs;
  const std::uint32_t b_row = first_row + (b_live ? bn : 0U);
  const std::uint8_t* const b_data_base =
      w.data + (static_cast<std::uint64_t>(b_row) * w.row_bytes) + (half * 16U);
  const bool b_aligned16 =
      ((reinterpret_cast<std::uintptr_t>(w.data) & 15U) == 0U) && ((w.row_bytes & 15U) == 0U);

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

  // Per-B-row tensor scale loaded once before the M/K loops (matches Nvfp4DensePipeKernel).
  float ts[kNt];
#pragma unroll
  for (int nt = 0; nt < kNt; ++nt) {
    const std::uint32_t col = n0 + row_b_base + (static_cast<std::uint32_t>(nt) * 8U);
    ts[nt] = (w.tensor_scale != nullptr && col < a.outputs)
                 ? (w.rows_per_scale > 0U ? RowScale(w, first_row + col) : __ldg(w.tensor_scale))
                 : 1.0f;
  }

  for (std::uint32_t m0 = begin + (blockIdx.y * static_cast<std::uint32_t>(kBM)); m0 < end;
       m0 += gridDim.y * static_cast<std::uint32_t>(kBM)) {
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
            xrow_bf16[i] =
                static_cast<const __nv_bfloat16*>(a.x_bf16) +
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
      std::uint8_t* const b_dst =
          &b_codes[stage][(br * kNvPipeCodeStride) + (swz_half * 16U)];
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
            sc_word = Byte(sp) | (Byte(sp + 1U) << 8U) | (Byte(sp + 2U) << 16U) |
                      (Byte(sp + 3U) << 24U);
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

    issue_loads(0, 0);

    for (std::uint32_t st = 0; st < steps; ++st) {
      NvCpAsyncWait<0>();
      __syncthreads();
      const int cur = static_cast<int>(st & 1U);
      const int nxt = cur ^ 1;
      if (st + 1U < steps) {
        issue_loads(st + 1U, nxt);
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
        auto* const dst =
            static_cast<__nv_bfloat16*>(a.y_bf16) + (static_cast<std::uint64_t>(out) * a.y_stride) +
            n;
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
      const std::uint32_t r =
          (wm * static_cast<std::uint32_t>(kBM / kWarpM)) + (static_cast<std::uint32_t>(mt) * 16U) +
          g;
      out_r0[mt] = out_row(r);
      out_r1[mt] = out_row(r + 8U);
    }

#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      const std::uint32_t col = (wn * kWarpNCols) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        store_pair(out_r0[mt], col, c[mt][nt][0], c[mt][nt][1]);
        store_pair(out_r1[mt], col, c[mt][nt][2], c[mt][nt][3]);
      }
    }
  }
#else
  (void)a;
#endif
}

// High-bandwidth grouped vector decode for NVFP4 (split and scale_atoms) at
// 1..4 decode tokens: early-exits empty experts before loading a.experts[e],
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
  const std::uint32_t n0 = ((blockIdx.x * kNvGVecWarps) + (threadIdx.x >> 5U)) *
                           static_cast<std::uint32_t>(kNvGVecOuts);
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

    auto load_seg = [&](std::uint32_t seg, uint2 (&out_c)[kNvGVecOuts], std::uint32_t& out_sp) {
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
  const bool wide_m = a.pairs >= static_cast<std::uint64_t>(a.experts_count) * 64U;
  if (wide_m) {
    const dim3 grid(Blocks(a.outputs, kNvPipeBN),
                    NvGroupedPipeSplitM(a.pairs, a.experts_count, kNvPipeBMWide), a.experts_count);
    Nvfp4GroupedPipeKernel<kNvPipeBMWide, kAtoms, kBf16In, kBf16Out, kEpilogue>
        <<<grid, kNvPipeThreads, 0, s>>>(a);
  } else {
    const dim3 grid(Blocks(a.outputs, kNvPipeBN), GroupedPipeSplit(a.pairs, a.experts_count),
                    a.experts_count);
    Nvfp4GroupedPipeKernel<kNvPipeBM, kAtoms, kBf16In, kBf16Out, kEpilogue>
        <<<grid, kNvPipeThreads, 0, s>>>(a);
  }
}

template <class D, Nvfp4Epilogue kEpilogue>
Status LaunchNvfp4GroupedImpl(const Args& a, Stream stream) {
  const bool bf16_in = a.x_bf16 != nullptr;
  const bool bf16_out = a.y_bf16 != nullptr;
  constexpr bool kAtoms = std::is_same_v<D, Nvfp4Atoms>;
  auto* const s = static_cast<cudaStream_t>(stream);
  if constexpr (kEpilogue == Nvfp4Epilogue::kRelu2) {
    if (a.tile_rows != 64 || (a.w.k % kNvPipeBK) != 0) {
      return std::unexpected(
          "grouped relu2: nvfp4 requires 64-row tiles (rows_hint >= 17) and K % 64 == 0");
    }
    if (bf16_in && bf16_out) {
      LaunchNvfp4GroupedPipeInst<kAtoms, true, true, Nvfp4Epilogue::kRelu2>(a, s);
    } else if (bf16_in) {
      LaunchNvfp4GroupedPipeInst<kAtoms, true, false, Nvfp4Epilogue::kRelu2>(a, s);
    } else if (bf16_out) {
      LaunchNvfp4GroupedPipeInst<kAtoms, false, true, Nvfp4Epilogue::kRelu2>(a, s);
    } else {
      LaunchNvfp4GroupedPipeInst<kAtoms, false, false, Nvfp4Epilogue::kRelu2>(a, s);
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
  if (a.rows >= 1 && a.rows <= 4 && (a.w.k % kSegment) == 0 &&
      (a.grouped_vector || (a.rows <= GroupedVectorRowsOf<D>(a.w.k) && VectorOutsDevice()))) {
    if (a.rows == 1) return LaunchNvfp4GroupedVectorForm<kAtoms, 1>(a, s);
    if (a.rows == 2) return LaunchNvfp4GroupedVectorForm<kAtoms, 2>(a, s);
    return LaunchNvfp4GroupedVectorForm<kAtoms, 4>(a, s);
  }
  if (a.tile_rows == 64 && (a.w.k % kNvPipeBK) == 0 &&
      !(a.rows >= 1 && a.rows <= 4 &&
        (a.grouped_vector || (a.rows <= GroupedVectorRowsOf<D>(a.w.k) && VectorOutsDevice()))) &&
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
  return LaunchGroupedGlu<D>(a, stream);
}

template <class D>
Status LaunchNvfp4Vector(const Args& a, Stream stream) {
  if (auto r = TryLaunchNvfp4Sm86Vector(a, std::is_same_v<D, Nvfp4Atoms>, stream)) return *r;
  return LaunchVector<D>(a, stream);
}

constexpr DecoderKernels Nvfp4SplitKernels() {
  DecoderKernels k = KernelsOf<Nvfp4Split>();
  k.by_template[static_cast<int>(Template::kVector)] = &LaunchNvfp4Vector<Nvfp4Split>;
  k.by_template[static_cast<int>(Template::kGrouped)] = &LaunchNvfp4Grouped<Nvfp4Split>;
  k.by_template[static_cast<int>(Template::kGroupedGlu)] = &LaunchNvfp4GroupedGlu<Nvfp4Split>;
  return k;
}

constexpr DecoderKernels Nvfp4AtomsKernels() {
  DecoderKernels k = KernelsOf<Nvfp4Atoms>();
  k.by_template[static_cast<int>(Template::kVector)] = &LaunchNvfp4Vector<Nvfp4Atoms>;
  k.by_template[static_cast<int>(Template::kGrouped)] = &LaunchNvfp4Grouped<Nvfp4Atoms>;
  k.by_template[static_cast<int>(Template::kGroupedGlu)] = &LaunchNvfp4GroupedGlu<Nvfp4Atoms>;
  return k;
}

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

bool Nvfp4DensePipeFits(const Operand& w) {
  return (w.k > 0U) && ((w.k % kNvDenseBK) == 0U);
}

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
