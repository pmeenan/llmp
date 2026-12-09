// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Fused on-the-fly BF16 MMA prefill pipeline for Q1_0 weights.
// Streams packed Q1_0 blocks (18 B / 128 weights) directly into shared memory
// alongside cp.async BF16 activations, decoding 2-element BF16 pairs into
// registers right before mma.sync.m16n8k16.f32.bf16. Eliminates the full-weight
// DRAM dequantization write + cuBLAS read pass.

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <expected>
#include <string>

#include "kernels/decode/decoders.cuh"
#include "kernels/decode/launch.h"
#include "kernels/decode/templates.cuh"
#include "kernels/device/cuda_smem_cache.cuh"

namespace llmp::kernels::decode {
namespace {

inline constexpr int kIq1PipeBM = 128;
inline constexpr int kIq1PipeBMWide = 256;
inline constexpr int kIq1PipeBN = 128;
inline constexpr int kIq1PipeBK = 64;
inline constexpr int kIq1PipeThreads = 256;
inline constexpr int kQ1CodeStride = 8;

__device__ __forceinline__ void CpAsync16(void* to, const void* from) {
  const auto at = static_cast<std::uint32_t>(__cvta_generic_to_shared(to));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(at), "l"(from) : "memory");
}
__device__ __forceinline__ void CpAsyncCommit() {
  asm volatile("cp.async.commit_group;\n" : : : "memory");
}
template <int kPending>
__device__ __forceinline__ void CpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(kPending) : "memory");
}

__device__ __forceinline__ std::uint16_t RawBf16(float v) {
  const __nv_bfloat16 b = FromFloat<__nv_bfloat16>(v);
  return *reinterpret_cast<const std::uint16_t*>(&b);
}

__device__ __forceinline__ std::uint32_t Q1PairBf16(std::uint32_t bits2, std::uint32_t pos_pair) {
  const std::uint32_t sign = (((~bits2) & 1U) << 15U) | (((~bits2) & 2U) << 30U);
  return pos_pair ^ sign;
}

template <int kBM, int kBN, int kStages>
constexpr std::uint32_t Iq1DensePipeSharedBytes() {
  return static_cast<std::uint32_t>((kStages * kBM * kIq1PipeBK * sizeof(__nv_bfloat16)) +
                                    (kStages * kBN * kQ1CodeStride) +
                                    (kStages * kBN * sizeof(std::uint16_t)));
}

std::uint32_t Iq1DensePipeL2Group(std::uint32_t grid_m, std::uint32_t bm, std::uint32_t k) {
  static std::atomic<std::uint64_t> l2_cache[16] = {};
  std::uint64_t l2_bytes = 0;
  int device = 0;
  if (cudaGetDevice(&device) == cudaSuccess && device >= 0) {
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

template <int kBM, int kBN, int kStages, bool kBf16In>
__global__ void __launch_bounds__(kIq1PipeThreads, 1)
    Iq1DensePipeKernel(const Args a, const std::uint32_t l2_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kMt = (kBM / 2) / 16;  // 8 (128 rows/warp) or 4 (64 rows/warp)
  constexpr int kNt = (kBN / 4) / 8;   // 4 (32 cols/warp)

  extern __shared__ __align__(16) std::uint8_t pipe_smem[];
  auto* const as_base = reinterpret_cast<__nv_bfloat16*>(pipe_smem);
  std::uint8_t* const bc_base = pipe_smem + (kStages * kBM * kIq1PipeBK * sizeof(__nv_bfloat16));
  auto* const bs_base = reinterpret_cast<std::uint16_t*>(bc_base + (kStages * kBN * kQ1CodeStride));

  const auto as_stage = [&](int stage) -> __nv_bfloat16* {
    return as_base + (stage * kBM * kIq1PipeBK);
  };
  const auto bc_stage = [&](int stage) -> std::uint8_t* {
    return bc_base + (stage * kBN * kQ1CodeStride);
  };
  const auto bs_stage = [&](int stage) -> std::uint16_t* { return bs_base + (stage * kBN); };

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

  const std::uint32_t steps = w.k / static_cast<std::uint32_t>(kIq1PipeBK);

  // A loader geometry (kIq1PipeBK == 64: 8 chunks of 8 BF16s/row, or 16 chunks of 4 F32s/row).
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

  // B loader geometry: Q1_0 (8 B codes/row): tid < 128 loads 1 row (d + 8 B codes = 4 x uint16_t).
  const std::uint32_t br = tid;
  const bool b_active = tid < static_cast<std::uint32_t>(kBN);
  const std::uint32_t bn = n0 + br;
  const bool b_live = b_active && (bn < a.outputs);
  const std::uint8_t* const b_row_data =
      b_live ? (w.data + (static_cast<std::uint64_t>(a.first + bn) * w.row_bytes)) : nullptr;

  auto issue_loads = [&](std::uint32_t st, int stage) {
    const std::uint32_t k0 = st * static_cast<std::uint32_t>(kIq1PipeBK);
    // 1. A tile into XOR-swizzled smem via cp.async.cg (start DMA first).
    __nv_bfloat16* const a_stage = as_stage(stage);
    if constexpr (kBf16In) {
      constexpr int kARows = kBM / 32;
      const __nv_bfloat16* a_src = a_bf16_base + k0;
      if (a_full) {
#pragma unroll
        for (int i = 0; i < kARows; ++i) {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          CpAsync16(a_stage + (r * kIq1PipeBK) + (s_c8 * 8U), a_src);
          a_src += a_stride32;
        }
      } else {
#pragma unroll
        for (int i = 0; i < kARows; ++i) {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          __nv_bfloat16* const a_dst = a_stage + (r * kIq1PipeBK) + (s_c8 * 8U);
          if (m0 + r < a.rows) {
            CpAsync16(a_dst, a_src);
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
        __nv_bfloat16* const a_dst = a_stage + (r * kIq1PipeBK) + (s_c8 * 8U) + sub4;
        const float4 v =
            (m0 + r < a.rows)
                ? __ldg(reinterpret_cast<const float4*>(
                      a.x + (static_cast<std::uint64_t>(m0 + r) * a.x_stride) + k0 + acol_f32))
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<uint2*>(a_dst) = make_uint2(decode::PackPair<__nv_bfloat16>(v.x, v.y),
                                                      decode::PackPair<__nv_bfloat16>(v.z, v.w));
      }
    }
    CpAsyncCommit();

    // 2. B raw codes & F16 scale (128-element block shared across st=2*blk and st=2*blk+1).
    if (b_active) {
      std::uint8_t* const b_dst = bc_stage(stage) + (br * kQ1CodeStride);
      std::uint16_t* const s_dst = bs_stage(stage);
      if (b_live) {
        const std::uint32_t blk = st >> 1U;
        const std::uint32_t half = st & 1U;
        const std::uint8_t* const bp =
            b_row_data + (static_cast<std::uint64_t>(blk) * kQ1_0BlockBytes);
        const std::uint16_t d_raw = __ldg(reinterpret_cast<const std::uint16_t*>(bp));
        s_dst[br] = RawBf16(__half2float(__ushort_as_half(d_raw)));
        const auto* const qp = reinterpret_cast<const std::uint16_t*>(
            bp + 2U + (half * static_cast<std::uint32_t>(kQ1CodeStride)));
        const std::uint32_t lo = static_cast<std::uint32_t>(__ldg(qp + 0)) |
                                 (static_cast<std::uint32_t>(__ldg(qp + 1)) << 16U);
        const std::uint32_t hi = static_cast<std::uint32_t>(__ldg(qp + 2)) |
                                 (static_cast<std::uint32_t>(__ldg(qp + 3)) << 16U);
        *reinterpret_cast<uint2*>(b_dst) = make_uint2(lo, hi);
      } else {
        s_dst[br] = 0U;
        *reinterpret_cast<uint2*>(b_dst) = make_uint2(0U, 0U);
      }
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
      CpAsyncCommit();
    }
  }

  const std::uint32_t row_b_base = (wn * static_cast<std::uint32_t>(kBN / 4)) + g;
  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kBM / 2)) + (lane & 15U);
  const std::uint32_t lane_r7 = lane & 7U;
  const std::uint32_t lane_c8 = lane >> 4U;

  for (std::uint32_t st = 0; st < steps; ++st) {
    CpAsyncWait<kStages - 2>();
    __syncthreads();
    const std::uint32_t nxt_st = st + static_cast<std::uint32_t>(kStages - 1);
    if (nxt_st < steps) {
      issue_loads(nxt_st, static_cast<int>(nxt_st % static_cast<std::uint32_t>(kStages)));
    } else {
      CpAsyncCommit();
    }

    const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
    const __nv_bfloat16* const a_cur = as_stage(cur);
    const std::uint8_t* const bc_cur = bc_stage(cur);
    const std::uint16_t* const bs_cur = bs_stage(cur);

    std::uint32_t q1_pos_pair[kNt];
    uint2 bcode[kNt];
#pragma unroll
    for (int nt = 0; nt < kNt; ++nt) {
      const std::uint32_t brow = row_b_base + (static_cast<std::uint32_t>(nt) * 8U);
      const std::uint32_t pos = static_cast<std::uint32_t>(bs_cur[brow]);
      q1_pos_pair[nt] = pos | (pos << 16U);
      bcode[nt] = *reinterpret_cast<const uint2*>(bc_cur + (brow * kQ1CodeStride));
    }

#pragma unroll
    for (int kk = 0; kk < kIq1PipeBK; kk += 16) {
      const std::uint32_t s_c8 = ((static_cast<std::uint32_t>(kk) >> 3U) + lane_c8) ^ lane_r7;
      std::uint32_t af[2][4];
      LdMatrix4(af[0], a_cur + (a_row_base * kIq1PipeBK) + (s_c8 * 8U));
      std::uint32_t b0[kNt];
      std::uint32_t b1[kNt];
      const std::uint32_t bit_base = (static_cast<std::uint32_t>(kk & 16) + (q * 2U));
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t word = (kk < 32) ? bcode[nt].x : bcode[nt].y;
        const std::uint32_t bits0 = (word >> bit_base) & 3U;
        const std::uint32_t bits1 = (word >> (bit_base + 8U)) & 3U;
        b0[nt] = Q1PairBf16(bits0, q1_pos_pair[nt]);
        b1[nt] = Q1PairBf16(bits1, q1_pos_pair[nt]);
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        if (mt + 1 < kMt) {
          LdMatrix4(af[(mt + 1) & 1],
                    a_cur +
                        ((a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U)) * kIq1PipeBK) +
                        (s_c8 * 8U));
        }
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          Mma<__nv_bfloat16>(c[mt][nt], af[mt & 1], b0[nt], b1[nt]);
        }
      }
    }
  }
  CpAsyncWait<0>();
  __syncthreads();

  auto store_pair = [&](std::uint32_t row, std::uint32_t col, float v0, float v1) {
    if (row >= a.rows || col >= a.outputs) return;
    float* const dst = a.y + (static_cast<std::uint64_t>(row) * a.y_stride) + col;
    if ((col + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
      if (a.rows >= 512U) {
        __stcs(reinterpret_cast<float2*>(dst), make_float2(v0, v1));
      } else {
        *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
      }
    } else {
      dst[0] = v0;
      if (col + 1U < a.outputs) dst[1] = v1;
    }
  };
#pragma unroll
  for (int nt = 0; nt < kNt; ++nt) {
    const std::uint32_t col = n0 + (wn * static_cast<std::uint32_t>(kBN / 4)) +
                              (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
    const float rs0 = (col < a.outputs) ? RowScale(w, a.first + col) : 1.0f;
    const float rs1 = (col + 1U < a.outputs) ? RowScale(w, a.first + col + 1U) : 1.0f;
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t r0 = m0 + (wm * static_cast<std::uint32_t>(kBM / 2)) +
                               (static_cast<std::uint32_t>(mt) * 16U) + g;
      store_pair(r0, col, c[mt][nt][0] * rs0, c[mt][nt][1] * rs1);
      store_pair(r0 + 8U, col, c[mt][nt][2] * rs0, c[mt][nt][3] * rs1);
    }
  }
#else
  (void)a;
  (void)l2_group;
#endif
}

template <int kBM, int kBN, int kStages, bool kBf16In>
bool LaunchIq1DensePipeInst(const Args& a, cudaStream_t s) {
  const std::uint32_t smem = Iq1DensePipeSharedBytes<kBM, kBN, kStages>();
  if constexpr (Iq1DensePipeSharedBytes<kBM, kBN, kStages>() > 48U * 1024U) {
    static device::PerDeviceMaxSmem smem_cache;
    const cudaError_t attr_err = smem_cache.EnsureCurrentDevice(
        Iq1DensePipeKernel<kBM, kBN, kStages, kBf16In>, static_cast<int>(smem));
    if (attr_err != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  const dim3 grid(Blocks(a.outputs, static_cast<std::uint32_t>(kBN)),
                  Blocks(a.rows, static_cast<std::uint32_t>(kBM)));
  const std::uint32_t l2_group = Iq1DensePipeL2Group(grid.y, kBM, a.w.k);
  Iq1DensePipeKernel<kBM, kBN, kStages, kBf16In><<<grid, kIq1PipeThreads, smem, s>>>(a, l2_group);
  return true;
}

template <bool kBf16In>
Status LaunchIq1DensePipeKind(const Args& a, bool wide_m, cudaStream_t s) {
  if (wide_m && LaunchIq1DensePipeInst<kIq1PipeBMWide, kIq1PipeBN, 2, kBf16In>(a, s)) {
    return Launched("llmp.decode.iq1_dense_pipe");
  }
  if (LaunchIq1DensePipeInst<kIq1PipeBM, kIq1PipeBN, 4, kBf16In>(a, s)) {
    return Launched("llmp.decode.iq1_dense_pipe");
  }
  if (LaunchIq1DensePipeInst<kIq1PipeBM, kIq1PipeBN, 2, kBf16In>(a, s)) {
    return Launched("llmp.decode.iq1_dense_pipe");
  }
  return std::unexpected("iq1 dense pipe: device shared memory insufficient");
}

}  // namespace

Status LaunchIq1DensePipe(const Args& a, Stream stream) {
  if (a.rows == 0 || a.outputs == 0 || a.w.k == 0) return {};
  auto* s = static_cast<cudaStream_t>(stream);
  const bool bf16_in = a.x_bf16 != nullptr;
  const bool wide_m = a.rows >= 1024U;
  return bf16_in ? LaunchIq1DensePipeKind<true>(a, wide_m, s)
                 : LaunchIq1DensePipeKind<false>(a, wide_m, s);
}

}  // namespace llmp::kernels::decode
