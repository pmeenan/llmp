// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Grouped/MoE affine kernels (GroupedPipe, MoeCombineInit, GroupedVector, BiasVector, GroupedVector256).

#include "kernels/decode/decode_affine_common.cuh"

namespace llmp::kernels::decode {

namespace {
using namespace affine_common;

__global__ void AffineMoeCombineInitKernel(const float* __restrict__ shared,
                                           const float* __restrict__ shared_gate,
                                           float* __restrict__ out, std::uint32_t width,
                                           std::uint64_t out_stride, std::uint64_t total_elems) {
  const std::uint64_t idx4 = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const std::uint64_t elem = idx4 * 4ULL;
  if (elem >= total_elems) return;
  const bool vec4_aligned = (out_stride == width) && ((width & 3U) == 0U) &&
                            ((reinterpret_cast<std::uintptr_t>(out) & 15U) == 0U) &&
                            ((reinterpret_cast<std::uintptr_t>(shared) & 15U) == 0U);
  if (vec4_aligned && (elem + 4ULL) <= total_elems) {
    const float4 sv = __ldg(reinterpret_cast<const float4*>(shared + elem));
    float4 acc = sv;
    if (shared_gate != nullptr) {
      const std::uint32_t tok = static_cast<std::uint32_t>(elem / width);
      const float g = 1.0f / (1.0f + __expf(-__ldg(shared_gate + tok)));
      acc = make_float4(sv.x * g, sv.y * g, sv.z * g, sv.w * g);
    }
    *reinterpret_cast<float4*>(out + elem) = acc;
  } else {
    for (std::uint64_t i = elem; i < elem + 4ULL && i < total_elems; ++i) {
      const std::uint32_t tok = static_cast<std::uint32_t>(i / width);
      const std::uint32_t col = static_cast<std::uint32_t>(i % width);
      float v = __ldg(shared + i);
      if (shared_gate != nullptr) {
        const float g = 1.0f / (1.0f + __expf(-__ldg(shared_gate + tok)));
        v *= g;
      }
      out[(static_cast<std::uint64_t>(tok) * out_stride) + col] = v;
    }
  }
}


template <int kBM, int kStages, bool kGlu, bool kBf16In = false, bool kBf16Scale = true,
          bool kBf16Out = false, bool kCombine = false, int kBits = 4>
__global__ void __launch_bounds__(kAfPipeThreads,
                                  (kBM == 128 && (kStages > 2 || kBits == 8)) ? 1 : 2)
    AffineGroupedPipeKernel(const Args a) {
  static_assert(kBits == 4 || kBits == 5 || kBits == 6 || kBits == 8);
  constexpr int kMt = (kBM / 2) / 16;  // 4 (64 M-rows/warp) for BM=128, 2 (32 M-rows/warp) for 64
  constexpr int kNt = 4;               // 32 N-cols/warp (4 warps along N)
  constexpr int kSbRowStride = kBf16Scale ? 1 : 2;
  constexpr std::uint32_t kStageBytes = static_cast<std::uint32_t>(8 * kBits);
  constexpr std::uint32_t kCodeStride = static_cast<std::uint32_t>(AffinePipeCodeStride<kBits>());
  extern __shared__ __align__(16) std::uint8_t grouped_smem[];
  auto* const as_base = reinterpret_cast<__nv_bfloat16*>(grouped_smem);
  std::uint8_t* const b_codes_base =
      grouped_smem + (kStages * kBM * kAfPipeBK * sizeof(__nv_bfloat16));
  auto* const b_sb_base =
      reinterpret_cast<uint2*>(b_codes_base + (kStages * kAfPipeBN * kCodeStride));
  const auto as_stage = [&](int stage) -> __nv_bfloat16* {
    return as_base + (stage * kBM * kAfPipeBK);
  };
  const auto bc_stage = [&](int stage) -> std::uint8_t* {
    return b_codes_base + (stage * kAfPipeBN * kCodeStride);
  };
  const auto sb_stage = [&](int stage) -> uint2* {
    return b_sb_base + (stage * kAfPipeBN * kSbRowStride);
  };

  const bool use_tiles = (a.tile_descs != nullptr && a.tile_count != nullptr &&
                          a.tile_m == static_cast<std::uint32_t>(kBM));
  std::uint32_t iter = 0;
  std::uint32_t iter_end = 0;
  std::uint32_t iter_step = 1;
  std::uint32_t sparse_e = 0;
  std::uint32_t sparse_end = 0;
  if (use_tiles) {
    const std::uint32_t total_tiles = __ldg(a.tile_count);
    if (blockIdx.y >= total_tiles) return;
    iter = blockIdx.y;
    iter_end = total_tiles;
    iter_step = gridDim.y;
  } else {
    sparse_e = blockIdx.z;
    const std::int32_t lo = __ldg(a.offsets + sparse_e);
    const std::int32_t hi = __ldg(a.offsets + sparse_e + 1);
    const std::uint32_t begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
    sparse_end = hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
    iter = begin + (blockIdx.y * static_cast<std::uint32_t>(kBM));
    if (iter >= sparse_end) return;
    iter_end = sparse_end;
    iter_step = gridDim.y * static_cast<std::uint32_t>(kBM);
  }

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t n_tile =
      (kCombine && use_tiles) ? ((blockIdx.z * gridDim.x) + blockIdx.x) : blockIdx.x;
  const std::uint32_t n0 = n_tile * (kGlu ? kAfPipeBN / 2 : kAfPipeBN);
  if (kCombine && use_tiles && n0 >= a.outputs) return;
  const std::uint32_t warp_id = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wm = warp_id >> 2U;  // 0..1 (2 warps along M)
  const std::uint32_t wn = warp_id & 3U;   // 0..3 (4 warps along N)
  const std::uint32_t g = lane >> 2U;      // 0..7
  const std::uint32_t q = lane & 3U;       // 0..3

  // B loader geometry: 2 threads/row (br = tid >> 1, half = tid & 1), 16B copy/thread.
  // For kGlu, each warp's 32 B rows hold 16 gate rows (nt = 0, 1) followed by
  // the same 16 up rows (nt = 2, 3) so SwiGLU runs purely in registers.
  const std::uint32_t br = tid >> 1U;
  const std::uint32_t half = tid & 1U;
  const bool b_up = kGlu && ((br & 16U) != 0U);
  const std::uint32_t bn = kGlu ? (n0 + ((br >> 5U) * 16U) + (br & 15U)) : (n0 + br);
  const bool b_live = bn < a.outputs;
  const std::uint32_t b_row = (b_up ? a.first2 : a.first) + (b_live ? bn : 0U);
  const std::uint32_t swz_half = half ^ ((br >> 2U) & 1U);
  const std::uint32_t swz8 = (br >> 1U) & 3U;

  // A loader geometry (kAfPipeBK == 64: 8 chunks of 8 BF16s/row, or 16 chunks of 4 F32s/row).
  const std::uint32_t arow0 = kBf16In ? (tid >> 3U) : (tid >> 4U);
  const std::uint32_t acol8 = kBf16In ? (tid & 7U) : ((tid & 15U) >> 1U);
  const std::uint32_t acol_f32 = (tid & 15U) * 4U;
  const std::uint32_t sub4 = (tid & 1U) * 4U;

  // Consumer indices for XOR-swizzled A and B tiles.
  const std::uint32_t row_b_base = (wn * 32U) + g;
  const std::uint32_t b_swz = (g & 4U) << 2U;           // 0 for g=0..3, 16 for g=4..7 (4-bit)
  const std::uint32_t b_swz8 = ((g >> 1U) & 3U) << 4U;  // 16B chunk XOR swizzle (8-bit)
  const std::uint32_t a_row_base = (wm * static_cast<std::uint32_t>(kBM / 2)) + (lane & 15U);
  const std::uint32_t lane_r7 = lane & 7U;
  const std::uint32_t lane_c8 = lane >> 4U;

  constexpr int kARowsBf16 = kBM / 32;
  constexpr int kARowsF32 = kBM / 16;

  for (; iter < iter_end; iter += iter_step) {
    std::uint32_t e = sparse_e;
    std::uint32_t m0 = iter;
    std::uint32_t end = sparse_end;
    if (use_tiles) {
      const uint4 td = __ldg(reinterpret_cast<const uint4*>(a.tile_descs + iter));
      e = td.x;
      if (e >= a.experts_count) continue;
      m0 = min(td.y, a.pairs);
      end = m0 + min(td.z, a.pairs - m0);
      if (m0 >= end) continue;
    }
    const Operand w = a.experts[e];
    if (w.k != a.w.k || w.rows != a.w.rows || w.bits != static_cast<std::uint8_t>(kBits)) continue;
    Operand w2{};
    if constexpr (kGlu) {
      w2 = a.experts2[e];
      if (w2.k != a.w2.k || w2.rows != a.w2.rows || w2.bits != static_cast<std::uint8_t>(kBits)) {
        continue;
      }
    }

    const std::uint32_t steps = w.k / kAfPipeBK;
    const bool grp32 = (w.group == 32U);
    const bool active_wm = (wm == 0U) || ((end - m0) > static_cast<std::uint32_t>(kBM / 2));
    const Operand bw = b_up ? w2 : w;
    const std::uint8_t* const b_row_start =
        bw.data + (static_cast<std::uint64_t>(b_row) * bw.row_bytes);
    const std::uint8_t* const b_data_base = b_row_start + (half * 16U);
    const std::uintptr_t bw_base = reinterpret_cast<std::uintptr_t>(bw.data);
    const std::uintptr_t bw_end = bw_base + (static_cast<std::uint64_t>(bw.rows) * bw.row_bytes);
    const bool bw_al8 = (bw_base & 7U) == 0U;
    const bool b_aligned16 = ((bw_base & 15U) == 0U) && ((bw.row_bytes & 15U) == 0U);
    const bool w_al8 = (reinterpret_cast<std::uintptr_t>(w.data) & 7U) == 0U;
    const std::uint32_t sh5_base0 =
        (kBits == 5 && w_al8)
            ? (((reinterpret_cast<std::uintptr_t>(w.data) >> 3U) ^ ((a.first + n0 + g) & steps)) &
               1U)
            : 0U;
    const bool w2_al8 = kGlu && ((reinterpret_cast<std::uintptr_t>(w2.data) & 7U) == 0U);
    const std::uint32_t sh5_base2 =
        (kBits == 5 && kGlu && w2_al8)
            ? (((reinterpret_cast<std::uintptr_t>(w2.data) >> 3U) ^ ((a.first2 + n0 + g) & steps)) &
               1U)
            : 0U;
    const std::uint8_t b_elem = bw.scale_type & kAffineScaleElement;
    const std::uint64_t b_scale_row =
        static_cast<std::uint64_t>(b_row) * static_cast<std::uint64_t>(bw.scale_row_bytes);
    const std::uint32_t b_elem_bytes = (b_elem == 3U) ? 4U : 2U;
    const std::uint8_t* const sb_ptr = (half == 0U) ? bw.scales : bw.biases;
    const bool sb_vec8 =
        kBf16Scale && (bw.group == 64U || bw.group == 32U) && ((bw.scale_row_bytes & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(bw.scales) & 15U) == 0U) &&
        (bw.biases == nullptr || ((reinterpret_cast<std::uintptr_t>(bw.biases) & 15U) == 0U));
    const float* xrow[kARowsF32];
    const __nv_bfloat16* xrow_bf16[kARowsBf16];
    if constexpr (kBf16In) {
      const auto* const x_base = static_cast<const __nv_bfloat16*>(a.x_bf16);
#pragma unroll
      for (int i = 0; i < kARowsBf16; ++i) {
        xrow_bf16[i] = nullptr;
        const std::uint32_t m = m0 + arow0 + (static_cast<std::uint32_t>(i) * 32U);
        if (m < end) {
          const std::int32_t pr = __ldg(a.pair_rows + m);
          if (pr >= 0 && static_cast<std::uint32_t>(pr) < a.x_rows) {
            xrow_bf16[i] = x_base + (static_cast<std::uint64_t>(pr) * a.x_stride);
          }
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < kARowsF32; ++i) {
        xrow[i] = nullptr;
        const std::uint32_t m = m0 + arow0 + (static_cast<std::uint32_t>(i) * 16U);
        if (m < end) {
          const std::int32_t pr = __ldg(a.pair_rows + m);
          if (pr >= 0 && static_cast<std::uint32_t>(pr) < a.x_rows) {
            xrow[i] = a.x + (static_cast<std::uint64_t>(pr) * a.x_stride);
          }
        }
      }
    }

    // Prologue L2 prefetch for L2-cold expert weights and scales/biases on longer K
    // (steps >= 16, e.g. K=2560; skipped on short K=640 where prologue stalls st=0 DMA).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (b_live && steps >= 16U) {
      const std::uint32_t pf_st0 = half * 2U;  // st=0 (half=0), st=2 (half=1)
      asm volatile("prefetch.global.L2 [%0];" : : "l"(b_row_start + (pf_st0 * kStageBytes)));
      asm volatile("prefetch.global.L2 [%0];" : : "l"(b_row_start + ((pf_st0 + 4U) * kStageBytes)));
      if constexpr (kBf16Scale) {
        if (sb_ptr != nullptr && sb_vec8) {
          asm volatile("prefetch.global.L2 [%0];" : : "l"(sb_ptr + b_scale_row));
          asm volatile("prefetch.global.L2 [%0];" : : "l"(sb_ptr + b_scale_row + 16U));
        }
      }
    }
#endif

    // half == 0 caches 8 BF16 scales; half == 1 caches 8 BF16 biases (4 regs/thread, 2x fewer
    // grp32 loads). Issued in issue_async and consumed in commit_sb after the current stage's MMAs.
    uint4 sb_cache = make_uint4(0U, 0U, 0U, 0U);

    auto issue_async = [&](std::uint32_t st, int stage) {
      const std::uint32_t k0 = st * kAfPipeBK;
      // 1. B raw kBits codes via cp.async.cg into smem (XOR-swizzled for 4/8-bit, flat 48B for
      // 5/6).
      std::uint8_t* const b_dst_row = bc_stage(stage) + (br * kCodeStride);
      if constexpr (kBits == 4) {
        std::uint8_t* const b_dst = b_dst_row + (swz_half * 16U);
        if (b_live) {
          const std::uint8_t* const b_src = b_data_base + (st * 32U);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          if (b_aligned16) {
            CpAsync16(b_dst, b_src);
          } else {
            const uint2 lo = __ldg(reinterpret_cast<const uint2*>(b_src));
            const uint2 hi = __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
            *reinterpret_cast<uint2*>(b_dst) = lo;
            *reinterpret_cast<uint2*>(b_dst + 8U) = hi;
          }
#else
          const uint2 lo = __ldg(reinterpret_cast<const uint2*>(b_src));
          const uint2 hi = __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
          *reinterpret_cast<uint2*>(b_dst) = lo;
          *reinterpret_cast<uint2*>(b_dst + 8U) = hi;
#endif
        } else {
          *reinterpret_cast<uint4*>(b_dst) = make_uint4(0U, 0U, 0U, 0U);
        }
      } else if constexpr (kBits == 5) {
        if (b_live) {
          const std::uint8_t* const b_src = b_row_start + (static_cast<std::uint64_t>(st) * 40U);
          if (bw_al8) {
            const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(b_src);
            const std::uint32_t sh = static_cast<std::uint32_t>(addr & 8U);
            const std::uintptr_t aligned_addr = addr & ~std::uintptr_t{15U};
            const bool cp_ok = (aligned_addr >= bw_base) && ((aligned_addr + 48U) <= bw_end);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (cp_ok) {
              const auto* const aligned_src = reinterpret_cast<const std::uint8_t*>(aligned_addr);
              CpAsync16(b_dst_row + (half * 16U), aligned_src + (half * 16U));
              if (half == 0U) {
                CpAsync16(b_dst_row + 32U, aligned_src + 32U);
              }
            } else {
              if (half == 0U) {
                *reinterpret_cast<uint2*>(b_dst_row + sh) =
                    __ldg(reinterpret_cast<const uint2*>(b_src));
                *reinterpret_cast<uint2*>(b_dst_row + sh + 16U) =
                    __ldg(reinterpret_cast<const uint2*>(b_src + 16U));
                *reinterpret_cast<uint2*>(b_dst_row + sh + 32U) =
                    __ldg(reinterpret_cast<const uint2*>(b_src + 32U));
              } else {
                *reinterpret_cast<uint2*>(b_dst_row + sh + 8U) =
                    __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
                *reinterpret_cast<uint2*>(b_dst_row + sh + 24U) =
                    __ldg(reinterpret_cast<const uint2*>(b_src + 24U));
              }
            }
#else
            (void)cp_ok;
            if (half == 0U) {
              *reinterpret_cast<uint2*>(b_dst_row + sh) =
                  __ldg(reinterpret_cast<const uint2*>(b_src));
              *reinterpret_cast<uint2*>(b_dst_row + sh + 16U) =
                  __ldg(reinterpret_cast<const uint2*>(b_src + 16U));
              *reinterpret_cast<uint2*>(b_dst_row + sh + 32U) =
                  __ldg(reinterpret_cast<const uint2*>(b_src + 32U));
            } else {
              *reinterpret_cast<uint2*>(b_dst_row + sh + 8U) =
                  __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
              *reinterpret_cast<uint2*>(b_dst_row + sh + 24U) =
                  __ldg(reinterpret_cast<const uint2*>(b_src + 24U));
            }
#endif
          } else {
            const auto* const s16 = reinterpret_cast<const std::uint16_t*>(b_src);
            auto* const d16 = reinterpret_cast<std::uint16_t*>(b_dst_row);
#pragma unroll
            for (std::uint32_t j = 0U; j < 10U; ++j) {
              d16[(half * 10U) + j] = __ldg(s16 + (half * 10U) + j);
            }
          }
        } else {
          *reinterpret_cast<uint4*>(b_dst_row + (half * 16U)) = make_uint4(0U, 0U, 0U, 0U);
          if (half == 0U) {
            *reinterpret_cast<uint4*>(b_dst_row + 32U) = make_uint4(0U, 0U, 0U, 0U);
          }
        }
      } else if constexpr (kBits == 6) {
        if (b_live) {
          const std::uint8_t* const b_src = b_row_start + (static_cast<std::uint64_t>(st) * 48U);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          if (b_aligned16) {
            CpAsync16(b_dst_row + (half * 16U), b_src + (half * 16U));
            if (half == 0U) {
              CpAsync16(b_dst_row + 32U, b_src + 32U);
            }
          } else if (bw_al8) {
            if (half == 0U) {
              *reinterpret_cast<uint2*>(b_dst_row) = __ldg(reinterpret_cast<const uint2*>(b_src));
              *reinterpret_cast<uint2*>(b_dst_row + 8U) =
                  __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
              *reinterpret_cast<uint2*>(b_dst_row + 32U) =
                  __ldg(reinterpret_cast<const uint2*>(b_src + 32U));
              *reinterpret_cast<uint2*>(b_dst_row + 40U) =
                  __ldg(reinterpret_cast<const uint2*>(b_src + 40U));
            } else {
              *reinterpret_cast<uint2*>(b_dst_row + 16U) =
                  __ldg(reinterpret_cast<const uint2*>(b_src + 16U));
              *reinterpret_cast<uint2*>(b_dst_row + 24U) =
                  __ldg(reinterpret_cast<const uint2*>(b_src + 24U));
            }
          } else {
            const auto* const s16 = reinterpret_cast<const std::uint16_t*>(b_src);
            auto* const d16 = reinterpret_cast<std::uint16_t*>(b_dst_row);
#pragma unroll
            for (std::uint32_t j = 0U; j < 12U; ++j) {
              d16[(half * 12U) + j] = __ldg(s16 + (half * 12U) + j);
            }
          }
#else
          const auto* const s16 = reinterpret_cast<const std::uint16_t*>(b_src);
          auto* const d16 = reinterpret_cast<std::uint16_t*>(b_dst_row);
#pragma unroll
          for (std::uint32_t j = 0U; j < 12U; ++j) {
            d16[(half * 12U) + j] = __ldg(s16 + (half * 12U) + j);
          }
#endif
        } else {
          *reinterpret_cast<uint4*>(b_dst_row + (half * 16U)) = make_uint4(0U, 0U, 0U, 0U);
          if (half == 0U) {
            *reinterpret_cast<uint4*>(b_dst_row + 32U) = make_uint4(0U, 0U, 0U, 0U);
          }
        }
      } else {  // kBits == 8
        const std::uint32_t swz_a = half ^ swz8;
        const std::uint32_t swz_b = (half + 2U) ^ swz8;
        if (b_live) {
          const std::uint8_t* const b_src = b_row_start + (static_cast<std::uint64_t>(st) * 64U);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          if (b_aligned16) {
            CpAsync16(b_dst_row + (swz_a * 16U), b_src + (half * 16U));
            CpAsync16(b_dst_row + (swz_b * 16U), b_src + ((half + 2U) * 16U));
          } else {
            const std::uint8_t* const src_a = b_src + (half * 16U);
            const std::uint8_t* const src_b = b_src + ((half + 2U) * 16U);
            *reinterpret_cast<uint2*>(b_dst_row + (swz_a * 16U)) =
                __ldg(reinterpret_cast<const uint2*>(src_a));
            *reinterpret_cast<uint2*>(b_dst_row + (swz_a * 16U) + 8U) =
                __ldg(reinterpret_cast<const uint2*>(src_a + 8U));
            *reinterpret_cast<uint2*>(b_dst_row + (swz_b * 16U)) =
                __ldg(reinterpret_cast<const uint2*>(src_b));
            *reinterpret_cast<uint2*>(b_dst_row + (swz_b * 16U) + 8U) =
                __ldg(reinterpret_cast<const uint2*>(src_b + 8U));
          }
#else
          const std::uint8_t* const src_a = b_src + (half * 16U);
          const std::uint8_t* const src_b = b_src + ((half + 2U) * 16U);
          *reinterpret_cast<uint2*>(b_dst_row + (swz_a * 16U)) =
              __ldg(reinterpret_cast<const uint2*>(src_a));
          *reinterpret_cast<uint2*>(b_dst_row + (swz_a * 16U) + 8U) =
              __ldg(reinterpret_cast<const uint2*>(src_a + 8U));
          *reinterpret_cast<uint2*>(b_dst_row + (swz_b * 16U)) =
              __ldg(reinterpret_cast<const uint2*>(src_b));
          *reinterpret_cast<uint2*>(b_dst_row + (swz_b * 16U) + 8U) =
              __ldg(reinterpret_cast<const uint2*>(src_b + 8U));
#endif
        } else {
          *reinterpret_cast<uint4*>(b_dst_row + (swz_a * 16U)) = make_uint4(0U, 0U, 0U, 0U);
          *reinterpret_cast<uint4*>(b_dst_row + (swz_b * 16U)) = make_uint4(0U, 0U, 0U, 0U);
        }
      }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      // Zero-register L2 prefetch for L2-cold expert weights:
      // 8 K-steps ahead on long K, 4 K-steps ahead on short K.
      if (b_live && half == 0U) {
        if (steps >= 16U) {
          if (((st & 3U) == 0U) && (st + 8U) < steps) {
            asm volatile("prefetch.global.L2 [%0];"
                         :
                         : "l"(b_row_start + (static_cast<std::uint64_t>(st + 8U) * kStageBytes)));
          }
        } else if ((st + 4U) < steps) {
          asm volatile("prefetch.global.L2 [%0];"
                       :
                       : "l"(b_row_start + (static_cast<std::uint64_t>(st + 4U) * kStageBytes)));
        }
      }
#endif
      // 2. A tile into XOR-swizzled smem.
      __nv_bfloat16* const a_stage = as_stage(stage);
      if constexpr (kBf16In) {
#pragma unroll
        for (int i = 0; i < kARowsBf16; ++i) {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 32U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          __nv_bfloat16* const a_dst = a_stage + (r * kAfPipeBK) + (s_c8 * 8U);
          if (xrow_bf16[i] != nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            CpAsync16(a_dst, xrow_bf16[i] + k0 + (acol8 * 8U));
            if (acol8 == 0U && (st + 2U) < steps) {
              asm volatile("prefetch.global.L2 [%0];"
                           :
                           : "l"(xrow_bf16[i] + k0 + (2U * kAfPipeBK)));
            }
#else
            *reinterpret_cast<uint4*>(a_dst) =
                __ldg(reinterpret_cast<const uint4*>(xrow_bf16[i] + k0 + (acol8 * 8U)));
#endif
          } else {
            *reinterpret_cast<uint4*>(a_dst) = make_uint4(0U, 0U, 0U, 0U);
          }
        }
      } else {
#pragma unroll
        for (int i = 0; i < kARowsF32; ++i) {
          const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 16U);
          const std::uint32_t s_c8 = acol8 ^ (r & 7U);
          __nv_bfloat16* const a_dst = a_stage + (r * kAfPipeBK) + (s_c8 * 8U) + sub4;
          const float4 v = (xrow[i] != nullptr)
                               ? __ldg(reinterpret_cast<const float4*>(xrow[i] + k0 + acol_f32))
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          *reinterpret_cast<uint2*>(a_dst) = make_uint2(decode::PackPair<__nv_bfloat16>(v.x, v.y),
                                                        decode::PackPair<__nv_bfloat16>(v.z, v.w));
        }
      }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      CpAsyncCommit();
#endif
      // 3. Issue non-blocking 8-group scale/bias uint4 load (overlaps with current stage's MMAs).
      if constexpr (kBf16Scale) {
        if (b_live && sb_ptr != nullptr) {
          const bool vec8_ok =
              sb_vec8 && (grp32 ? (((st & ~3U) + 4U) <= steps) : (((st & ~7U) + 8U) <= steps));
          if (vec8_ok) {
            const std::uint32_t reload = grp32 ? (st & 3U) : (st & 7U);
            if (reload == 0U) {
              const std::uint64_t at =
                  b_scale_row + (static_cast<std::uint64_t>(grp32 ? (st * 2U) : st) * 2U);
              sb_cache = __ldg(reinterpret_cast<const uint4*>(sb_ptr + at));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
              if (st + (grp32 ? 8U : 16U) <= steps) {
                asm volatile("prefetch.global.L2 [%0];" : : "l"(sb_ptr + at + 16U));
              }
#endif
            }
          }
        }
      }
    };

    auto commit_sb = [&](std::uint32_t st, int stage) {
      const std::uint32_t k0 = st * kAfPipeBK;
      uint2* const sb_dst = sb_stage(stage);
      if constexpr (kBf16Scale) {
        std::uint32_t packed = 0U;
        if (b_live && sb_ptr != nullptr) {
          const bool vec8_ok =
              sb_vec8 && (grp32 ? (((st & ~3U) + 4U) <= steps) : (((st & ~7U) + 8U) <= steps));
          if (vec8_ok) {
            if (grp32) {
              const std::uint32_t widx = st & 3U;
              packed = (widx == 0U)   ? sb_cache.x
                       : (widx == 1U) ? sb_cache.y
                       : (widx == 2U) ? sb_cache.z
                                      : sb_cache.w;
            } else {
              const std::uint32_t idx = st & 7U;
              const std::uint32_t widx = idx >> 1U;
              const std::uint32_t sw = (widx == 0U)   ? sb_cache.x
                                       : (widx == 1U) ? sb_cache.y
                                       : (widx == 2U) ? sb_cache.z
                                                      : sb_cache.w;
              packed = SplatBf16Half(sw, (idx & 1U) != 0U);
            }
          } else {
            if (grp32) {
              const std::uint32_t g0 = k0 / 32U;
              const std::uint64_t at0 = b_scale_row + (static_cast<std::uint64_t>(g0) * 2U);
              const std::uint32_t v0 = AffineScalarBits(sb_ptr + at0, 2U);
              const std::uint32_t v1 = AffineScalarBits(sb_ptr + at0 + 2U, 2U);
              packed = v0 | (v1 << 16U);
            } else {
              const std::uint32_t grp = k0 / bw.group;
              const std::uint64_t at = b_scale_row + (static_cast<std::uint64_t>(grp) * 2U);
              const std::uint32_t v0 = AffineScalarBits(sb_ptr + at, 2U);
              packed = v0 | (v0 << 16U);
            }
          }
        }
        reinterpret_cast<std::uint32_t*>(sb_dst)[(br * 2U) + half] = packed;
      } else {
        if (grp32 || half == 0U) {
          if (b_live) {
            const std::uint32_t grp = (k0 + (half * 32U)) / bw.group;
            const std::uint64_t at = b_scale_row + (static_cast<std::uint64_t>(grp) * b_elem_bytes);
            const float sv = AffineScalar(AffineScalarBits(bw.scales + at, b_elem), b_elem);
            const float bv = (bw.biases != nullptr)
                                 ? AffineScalar(AffineScalarBits(bw.biases + at, b_elem), b_elem)
                                 : 0.0f;
            sb_dst[(br * 2U) + half] = make_uint2(__float_as_uint(sv), __float_as_uint(bv));
          } else {
            sb_dst[(br * 2U) + half] = make_uint2(0U, 0U);
          }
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
        issue_async(static_cast<std::uint32_t>(s), s);
        commit_sb(static_cast<std::uint32_t>(s), s);
      } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        CpAsyncCommit();
#endif
      }
    }

    for (std::uint32_t st = 0; st < steps; ++st) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      CpAsyncWait<kStages - 2>();
#endif
      __syncthreads();
      const std::uint32_t nxt_st = st + static_cast<std::uint32_t>(kStages - 1);
      const int nxt_stage = static_cast<int>(nxt_st % static_cast<std::uint32_t>(kStages));
      if (nxt_st < steps) {
        issue_async(nxt_st, nxt_stage);
      } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        CpAsyncCommit();
#endif
      }

      if (active_wm) {
        const int cur = static_cast<int>(st % static_cast<std::uint32_t>(kStages));
        const __nv_bfloat16* const a_cur = as_stage(cur);
        const std::uint8_t* const bc_cur = bc_stage(cur);
        const uint2* const sb_cur = sb_stage(cur);

        uint2 sb_raw[kNt];
        uint2 sb[kNt];
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          if constexpr (kBf16Scale) {
            sb_raw[nt] = sb_cur[row_b_base + (static_cast<std::uint32_t>(nt) * 8U)];
            sb[nt] = grp32 ? make_uint2(SplatBf16Half(sb_raw[nt].x, false),
                                        SplatBf16Half(sb_raw[nt].y, false))
                           : sb_raw[nt];
          } else {
            sb[nt] = sb_cur[(row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * 2U];
          }
        }

        std::uint32_t af[2][4];
        {
          const std::uint32_t s_c8_0 = lane_c8 ^ lane_r7;
          LdMatrix4(af[0], a_cur + (a_row_base * kAfPipeBK) + (s_c8_0 * 8U));
        }

#pragma unroll
        for (int kk = 0; kk < kAfPipeBK; kk += 16) {
          if (grp32 && kk == 32) {
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
              if constexpr (kBf16Scale) {
                sb[nt] = make_uint2(SplatBf16Half(sb_raw[nt].x, true),
                                    SplatBf16Half(sb_raw[nt].y, true));
              } else {
                sb[nt] = sb_cur[((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * 2U) + 1U];
              }
            }
          }
          const std::uint32_t s_c8 = ((static_cast<std::uint32_t>(kk) >> 3U) + lane_c8) ^ lane_r7;
          const std::uint32_t s_c8_nxt =
              ((static_cast<std::uint32_t>(kk + 16) >> 3U) + lane_c8) ^ lane_r7;
          std::uint32_t b0[kNt];
          std::uint32_t b1[kNt];
          if constexpr (kBits == 4) {
            const std::uint32_t boff = ((static_cast<std::uint32_t>(kk) >> 1U) + q) ^ b_swz;
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
              const std::uint32_t bidx =
                  ((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * kCodeStride) + boff;
              const std::uint32_t p0 = bc_cur[bidx];
              const std::uint32_t p1 = bc_cur[bidx + 4U];
              if constexpr (kBf16Scale) {
                b0[nt] = AffineDecodePairBf16(p0, sb[nt].x, sb[nt].y);
                b1[nt] = AffineDecodePairBf16(p1, sb[nt].x, sb[nt].y);
              } else {
                const float sx = __uint_as_float(sb[nt].x);
                const float sy = __uint_as_float(sb[nt].y);
                b0[nt] =
                    decode::PackPair<__nv_bfloat16>(fmaf(sx, static_cast<float>(p0 & 15U), sy),
                                                    fmaf(sx, static_cast<float>(p0 >> 4U), sy));
                b1[nt] =
                    decode::PackPair<__nv_bfloat16>(fmaf(sx, static_cast<float>(p1 & 15U), sy),
                                                    fmaf(sx, static_cast<float>(p1 >> 4U), sy));
              }
            }
          } else if constexpr (kBits == 5) {
            const std::uint32_t boff5 = ((static_cast<std::uint32_t>(kk) >> 4U) * 10U) + q;
            const std::uint32_t shift5 = q * 2U;
            const std::uint32_t sh5_0 = w_al8 ? ((sh5_base0 ^ (st & 1U)) << 3U) : 0U;
            const std::uint32_t sh5_2 = (kGlu && w2_al8) ? ((sh5_base2 ^ (st & 1U)) << 3U) : 0U;
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
              const std::uint32_t sh = (kGlu && nt >= 2) ? sh5_2 : sh5_0;
              const std::uint32_t bidx =
                  ((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * kCodeStride) + sh + boff5;
              const std::uint32_t r0 = (static_cast<std::uint32_t>(bc_cur[bidx]) |
                                        (static_cast<std::uint32_t>(bc_cur[bidx + 1U]) << 8U)) >>
                                       shift5;
              const std::uint32_t r1 = (static_cast<std::uint32_t>(bc_cur[bidx + 5U]) |
                                        (static_cast<std::uint32_t>(bc_cur[bidx + 6U]) << 8U)) >>
                                       shift5;
              const std::uint32_t q0_lo = r0 & 31U;
              const std::uint32_t q0_hi = (r0 >> 5U) & 31U;
              const std::uint32_t q1_lo = r1 & 31U;
              const std::uint32_t q1_hi = (r1 >> 5U) & 31U;
              if constexpr (kBf16Scale) {
                b0[nt] = AffineDecodePairBf16Codes(q0_lo, q0_hi, sb[nt].x, sb[nt].y);
                b1[nt] = AffineDecodePairBf16Codes(q1_lo, q1_hi, sb[nt].x, sb[nt].y);
              } else {
                const float sx = __uint_as_float(sb[nt].x);
                const float sy = __uint_as_float(sb[nt].y);
                b0[nt] = decode::PackPair<__nv_bfloat16>(fmaf(sx, static_cast<float>(q0_lo), sy),
                                                         fmaf(sx, static_cast<float>(q0_hi), sy));
                b1[nt] = decode::PackPair<__nv_bfloat16>(fmaf(sx, static_cast<float>(q1_lo), sy),
                                                         fmaf(sx, static_cast<float>(q1_hi), sy));
              }
            }
          } else if constexpr (kBits == 6) {
            const std::uint32_t boff6 =
                ((static_cast<std::uint32_t>(kk) >> 4U) * 12U) + ((q * 3U) >> 1U);
            const std::uint32_t shift6 = (q & 1U) * 4U;
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
              const std::uint32_t bidx =
                  ((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * kCodeStride) + boff6;
              const std::uint32_t r0 = (static_cast<std::uint32_t>(bc_cur[bidx]) |
                                        (static_cast<std::uint32_t>(bc_cur[bidx + 1U]) << 8U)) >>
                                       shift6;
              const std::uint32_t r1 = (static_cast<std::uint32_t>(bc_cur[bidx + 6U]) |
                                        (static_cast<std::uint32_t>(bc_cur[bidx + 7U]) << 8U)) >>
                                       shift6;
              const std::uint32_t q0_lo = r0 & 63U;
              const std::uint32_t q0_hi = (r0 >> 6U) & 63U;
              const std::uint32_t q1_lo = r1 & 63U;
              const std::uint32_t q1_hi = (r1 >> 6U) & 63U;
              if constexpr (kBf16Scale) {
                b0[nt] = AffineDecodePairBf16Codes(q0_lo, q0_hi, sb[nt].x, sb[nt].y);
                b1[nt] = AffineDecodePairBf16Codes(q1_lo, q1_hi, sb[nt].x, sb[nt].y);
              } else {
                const float sx = __uint_as_float(sb[nt].x);
                const float sy = __uint_as_float(sb[nt].y);
                b0[nt] = decode::PackPair<__nv_bfloat16>(fmaf(sx, static_cast<float>(q0_lo), sy),
                                                         fmaf(sx, static_cast<float>(q0_hi), sy));
                b1[nt] = decode::PackPair<__nv_bfloat16>(fmaf(sx, static_cast<float>(q1_lo), sy),
                                                         fmaf(sx, static_cast<float>(q1_hi), sy));
              }
            }
          } else {  // kBits == 8: exact F32 decode + PackBf16PairF32 (128+q drops LSBs in BF16!)
            const std::uint32_t boff8 = (static_cast<std::uint32_t>(kk) + (q * 2U)) ^ b_swz8;
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
              const std::uint32_t bidx =
                  ((row_b_base + (static_cast<std::uint32_t>(nt) * 8U)) * kCodeStride) + boff8;
              const std::uint32_t p0 = *reinterpret_cast<const std::uint16_t*>(bc_cur + bidx);
              const std::uint32_t p1 = *reinterpret_cast<const std::uint16_t*>(bc_cur + bidx + 8U);
              const float sx =
                  kBf16Scale ? __uint_as_float(sb[nt].x << 16U) : __uint_as_float(sb[nt].x);
              const float sy =
                  kBf16Scale ? __uint_as_float(sb[nt].y << 16U) : __uint_as_float(sb[nt].y);
              b0[nt] = PackBf16PairF32(fmaf(sx, static_cast<float>(p0 & 0xFFU), sy),
                                       fmaf(sx, static_cast<float>(p0 >> 8U), sy));
              b1[nt] = PackBf16PairF32(fmaf(sx, static_cast<float>(p1 & 0xFFU), sy),
                                       fmaf(sx, static_cast<float>(p1 >> 8U), sy));
            }
          }
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            if (mt + 1 < kMt) {
              LdMatrix4(
                  af[(mt + 1) & 1],
                  a_cur + ((a_row_base + (static_cast<std::uint32_t>(mt + 1) * 16U)) * kAfPipeBK) +
                      (s_c8 * 8U));
            } else if (kk + 16 < kAfPipeBK) {
              LdMatrix4(af[(mt + 1) & 1], a_cur + (a_row_base * kAfPipeBK) + (s_c8_nxt * 8U));
            }
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
              Mma<__nv_bfloat16>(c[mt][nt], af[mt & 1], b0[nt], b1[nt]);
            }
          }
        }
      }

      if (nxt_st < steps) {
        commit_sb(nxt_st, nxt_stage);
      }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    CpAsyncWait<0>();
#endif
    __syncthreads();

    if constexpr (kCombine) {
      // Stage kBM/2 rows x 128 F32 outputs at a time through the K-loop's SMEM
      // (16.5 KiB for BM=64, 33.0 KiB for BM=128; fits inside every stage config)
      // so all 32 lanes of each warp issue 100%-coalesced 128 B REDG.E.ADD.F32
      // reductions directly into F32 a.y (pre-initialized with shared expert or 0).
      // Full 23-bit F32 accumulation eliminates the 7-bit BF16 atomicAdd rounding
      // drift across 10 experts x 48 layers.
      constexpr std::uint32_t kHalfM = static_cast<std::uint32_t>(kBM / 2);
      constexpr std::uint32_t kStageCols = kAfPipeBN + 4U;  // 132 floats (bank-conflict-free)
      static_assert(kHalfM * kStageCols * sizeof(float) <=
                    AffineGroupedPipeSharedBytes<kBM, kStages, kBf16Scale, kBits>());
      auto* const smem_f32 = reinterpret_cast<float*>(grouped_smem);
      auto row_weight = [&](std::uint32_t r) -> float {
        const std::uint32_t m = m0 + r;
        if (m >= end) return 0.0f;
        std::uint32_t slot = m;
        if (a.pair_out != nullptr) {
          const std::int32_t po = __ldg(a.pair_out + m);
          if (po < 0) return 0.0f;
          slot = static_cast<std::uint32_t>(po);
        }
        return (a.combine_weights != nullptr) ? __ldg(a.combine_weights + slot) : 1.0f;
      };
      const std::uint32_t n_halves = ((end - m0) > kHalfM) ? 2U : 1U;
      for (std::uint32_t half_m = 0U; half_m < n_halves; ++half_m) {
        if (wm == half_m) {
          const std::uint32_t r_base = half_m * kHalfM;
#pragma unroll
          for (int mt = 0; mt < kMt; ++mt) {
            const std::uint32_t sm_r0 = (static_cast<std::uint32_t>(mt) * 16U) + g;
            const std::uint32_t sm_r1 = sm_r0 + 8U;
            const float w0 = row_weight(r_base + sm_r0);
            const float w1 = row_weight(r_base + sm_r1);
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
              const std::uint32_t col =
                  (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
              const std::uint32_t n = n0 + col;
              const float s0 = (n < a.outputs) ? RowScale(w, a.first + n) : 0.0f;
              const float s1 = (n + 1U < a.outputs) ? RowScale(w, a.first + n + 1U) : 0.0f;
              smem_f32[(sm_r0 * kStageCols) + col] = c[mt][nt][0] * s0 * w0;
              smem_f32[(sm_r0 * kStageCols) + col + 1U] = c[mt][nt][1] * s1 * w0;
              smem_f32[(sm_r1 * kStageCols) + col] = c[mt][nt][2] * s0 * w1;
              smem_f32[(sm_r1 * kStageCols) + col + 1U] = c[mt][nt][3] * s1 * w1;
            }
          }
        }
        __syncthreads();
        // 8 warps drain all kHalfM staged rows (kHalfM / 8 rows/warp), 4 passes of
        // 32 lanes x 4 B = 128 B coalesced F32 reductions per row.
        constexpr std::uint32_t kRowsPerWarp = kHalfM / 8U;
        for (std::uint32_t dr = 0U; dr < kRowsPerWarp; ++dr) {
          const std::uint32_t sm_r = (warp_id * kRowsPerWarp) + dr;
          const std::uint32_t m = m0 + (half_m * kHalfM) + sm_r;
          if (m >= end) continue;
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
              RedAddF32(row_dst + col, row_sm[col]);
            }
          }
        }
        __syncthreads();
      }
      continue;
    }

    // Coalesced SMEM-staged BF16 epilogue: turns 16 B half-sector scattered stores
    // into 128 B (GLU) / 256 B (plain) full-cacheline streaming stores per row.
    if constexpr (kBf16Out) {
      constexpr std::uint32_t kOutCols =
          static_cast<std::uint32_t>(kGlu ? (kAfPipeBN / 2) : kAfPipeBN);
      constexpr std::uint32_t kSmCols = kOutCols + 8U;  // +16 B bank-conflict-free padding
      static_assert(static_cast<std::uint32_t>(kBM) * kSmCols * sizeof(__nv_bfloat16) <=
                    AffineGroupedPipeSharedBytes<kBM, kStages, kBf16Scale, kBits>());
      auto* const smem_bf16 = reinterpret_cast<__nv_bfloat16*>(grouped_smem);
      const std::uint32_t wm_off = wm * static_cast<std::uint32_t>(kBM / 2);
      const std::uint32_t tile_rows = min(end - m0, static_cast<std::uint32_t>(kBM));
      if (active_wm) {
        if constexpr (kGlu) {
#pragma unroll
          for (int nt = 0; nt < kNt / 2; ++nt) {
            const std::uint32_t col = (wn * 16U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
            const std::uint32_t n = n0 + col;
            const float rs_g0 = (n < a.outputs) ? RowScale(w, a.first + n) : 1.0f;
            const float rs_g1 = (n + 1U < a.outputs) ? RowScale(w, a.first + n + 1U) : 1.0f;
            const float rs_u0 = (n < a.outputs) ? RowScale(w2, a.first2 + n) : 1.0f;
            const float rs_u1 = (n + 1U < a.outputs) ? RowScale(w2, a.first2 + n + 1U) : 1.0f;
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
              const std::uint32_t r0 = wm_off + (static_cast<std::uint32_t>(mt) * 16U) + g;
              const auto& cg = c[mt][nt];
              const auto& cu = c[mt][nt + (kNt / 2)];
              *reinterpret_cast<std::uint32_t*>(smem_bf16 + (r0 * kSmCols) + col) =
                  PackBf16PairF32(GgmlFastSwiGlu(cg[0] * rs_g0, cu[0] * rs_u0),
                                  GgmlFastSwiGlu(cg[1] * rs_g1, cu[1] * rs_u1));
              *reinterpret_cast<std::uint32_t*>(smem_bf16 + ((r0 + 8U) * kSmCols) + col) =
                  PackBf16PairF32(GgmlFastSwiGlu(cg[2] * rs_g0, cu[2] * rs_u0),
                                  GgmlFastSwiGlu(cg[3] * rs_g1, cu[3] * rs_u1));
            }
          }
        } else {
#pragma unroll
          for (int nt = 0; nt < kNt; ++nt) {
            const std::uint32_t col = (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
            const std::uint32_t n = n0 + col;
            const float rs0 = (n < a.outputs) ? RowScale(w, a.first + n) : 1.0f;
            const float rs1 = (n + 1U < a.outputs) ? RowScale(w, a.first + n + 1U) : 1.0f;
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
              const std::uint32_t r0 = wm_off + (static_cast<std::uint32_t>(mt) * 16U) + g;
              *reinterpret_cast<std::uint32_t*>(smem_bf16 + (r0 * kSmCols) + col) =
                  PackBf16PairF32(c[mt][nt][0] * rs0, c[mt][nt][1] * rs1);
              *reinterpret_cast<std::uint32_t*>(smem_bf16 + ((r0 + 8U) * kSmCols) + col) =
                  PackBf16PairF32(c[mt][nt][2] * rs0, c[mt][nt][3] * rs1);
            }
          }
        }
      }
      __syncthreads();
      const bool full_n = (n0 + kOutCols) <= a.outputs;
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
        if constexpr (kGlu) {
          const std::uint32_t col = lane * 2U;
          if (full_n && ((reinterpret_cast<std::uintptr_t>(row_dst) & 3U) == 0U)) {
            const std::uint32_t v = *reinterpret_cast<const std::uint32_t*>(row_sm + col);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (stream_out) {
              __stcs(reinterpret_cast<std::uint32_t*>(row_dst + col), v);
            } else {
              *reinterpret_cast<std::uint32_t*>(row_dst + col) = v;
            }
#else
            *reinterpret_cast<std::uint32_t*>(row_dst + col) = v;
#endif
          } else {
            if (n0 + col < a.outputs) row_dst[col] = row_sm[col];
            if (n0 + col + 1U < a.outputs) row_dst[col + 1U] = row_sm[col + 1U];
          }
        } else {
          const std::uint32_t col = lane * 4U;
          if (full_n && ((reinterpret_cast<std::uintptr_t>(row_dst) & 7U) == 0U)) {
            const uint2 v = *reinterpret_cast<const uint2*>(row_sm + col);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (stream_out) {
              __stcs(reinterpret_cast<uint2*>(row_dst + col), v);
            } else {
              *reinterpret_cast<uint2*>(row_dst + col) = v;
            }
#else
            *reinterpret_cast<uint2*>(row_dst + col) = v;
#endif
          } else {
#pragma unroll
            for (std::uint32_t j = 0U; j < 4U; ++j) {
              if (n0 + col + j < a.outputs) row_dst[col + j] = row_sm[col + j];
            }
          }
        }
      }
      __syncthreads();
      continue;
    }

    if (!active_wm) continue;

    // Epilogue: hoist pair_out lookup per row and write packed pairs where aligned.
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
    auto store_pair = [&](std::int64_t out, std::uint32_t col, float v0, float v1) {
      if (out < 0) return;
      const std::uint32_t n = n0 + col;
      if (n >= a.outputs) return;
      if constexpr (kBf16Out) {
        __nv_bfloat16* const dst = static_cast<__nv_bfloat16*>(a.y_bf16) +
                                   (static_cast<std::uint64_t>(out) * a.y_stride) + n;
        if ((n + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 3U) == 0U)) {
          *reinterpret_cast<std::uint32_t*>(dst) = PackBf16PairF32(v0, v1);
        } else {
          dst[0] = FromFloat<__nv_bfloat16>(v0);
          if (n + 1U < a.outputs) dst[1] = FromFloat<__nv_bfloat16>(v1);
        }
      } else {
        float* const dst = a.y + (static_cast<std::uint64_t>(out) * a.y_stride) + n;
        if ((n + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          if (a.y_rows >= 512U) {
            __stcs(reinterpret_cast<float2*>(dst), make_float2(v0, v1));
          } else {
            *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
          }
#else
          *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
#endif
        } else {
          dst[0] = v0;
          if (n + 1U < a.outputs) dst[1] = v1;
        }
      }
    };

    std::int64_t out_r0[kMt];
    std::int64_t out_r1[kMt];
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const std::uint32_t r =
          (wm * static_cast<std::uint32_t>(kBM / 2)) + (static_cast<std::uint32_t>(mt) * 16U) + g;
      out_r0[mt] = out_row(r);
      out_r1[mt] = out_row(r + 8U);
    }

    if constexpr (kGlu) {
#pragma unroll
      for (int nt = 0; nt < kNt / 2; ++nt) {
        const std::uint32_t col = (wn * 16U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
        const std::uint32_t n = n0 + col;
        const float rs_g0 = (n < a.outputs) ? RowScale(w, a.first + n) : 1.0f;
        const float rs_g1 = (n + 1U < a.outputs) ? RowScale(w, a.first + n + 1U) : 1.0f;
        const float rs_u0 = (n < a.outputs) ? RowScale(w2, a.first2 + n) : 1.0f;
        const float rs_u1 = (n + 1U < a.outputs) ? RowScale(w2, a.first2 + n + 1U) : 1.0f;
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          const auto& cg = c[mt][nt];
          const auto& cu = c[mt][nt + (kNt / 2)];
          store_pair(out_r0[mt], col, GgmlFastSwiGlu(cg[0] * rs_g0, cu[0] * rs_u0),
                     GgmlFastSwiGlu(cg[1] * rs_g1, cu[1] * rs_u1));
          store_pair(out_r1[mt], col, GgmlFastSwiGlu(cg[2] * rs_g0, cu[2] * rs_u0),
                     GgmlFastSwiGlu(cg[3] * rs_g1, cu[3] * rs_u1));
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) {
        const std::uint32_t col = (wn * 32U) + (static_cast<std::uint32_t>(nt) * 8U) + (q * 2U);
        const std::uint32_t n = n0 + col;
        const float rs0 = (n < a.outputs) ? RowScale(w, a.first + n) : 1.0f;
        const float rs1 = (n + 1U < a.outputs) ? RowScale(w, a.first + n + 1U) : 1.0f;
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          store_pair(out_r0[mt], col, c[mt][nt][0] * rs0, c[mt][nt][1] * rs1);
          store_pair(out_r1[mt], col, c[mt][nt][2] * rs0, c[mt][nt][3] * rs1);
        }
      }
    }
  }
}

inline constexpr std::uint32_t kAfGVecThreads = 256;

__device__ __forceinline__ float AffineDot8(std::uint32_t word, float4 xa, float4 xb) {
  return AffineM1Dot8(word, xa, xb);
}

__device__ __forceinline__ float AffineLoadScalar(const std::uint8_t* base, std::uint64_t row_off,
                                                  std::uint32_t grp, std::uint8_t elem) {
  const std::uint32_t eb = (elem == 3U) ? 4U : 2U;
  return AffineScalar(
      AffineScalarBits(base + row_off + (static_cast<std::uint64_t>(grp) * eb), elem), elem);
}

__device__ __forceinline__ float AffineLoadBf16G32Coal(const std::uint8_t* base,
                                                       std::uint64_t row_off, std::uint32_t grp) {
  const std::uint32_t sp =
      __ldg(reinterpret_cast<const std::uint32_t*>(base + row_off) + (grp >> 1U));
  return __uint_as_float((grp & 1U) != 0U ? (sp & ~0xFFFFU) : (sp << 16U));
}

__device__ __forceinline__ uint4 AffineLoad16(const std::uint8_t* ptr, bool aligned16) {
  if (aligned16) return __ldg(reinterpret_cast<const uint4*>(ptr));
  const uint2 lo = __ldg(reinterpret_cast<const uint2*>(ptr));
  const uint2 hi = __ldg(reinterpret_cast<const uint2*>(ptr + 8U));
  return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

template <int kBits>
struct AffineCodes32 {
  std::uint32_t w[kBits];
};

template <>
struct AffineCodes32<4> {
  uint4 v;
};

template <int kBits>
__device__ __forceinline__ AffineCodes32<kBits> LoadAffineCodes32(const std::uint8_t* ptr,
                                                                  bool aligned16) {
  static_assert(kBits == 4 || kBits == 5 || kBits == 6 || kBits == 8);
  AffineCodes32<kBits> out;
  if constexpr (kBits == 4) {
    out.v = AffineLoad16(ptr, aligned16);
  } else if constexpr (kBits == 5) {
    const auto* const p4 = reinterpret_cast<const std::uint32_t*>(ptr);
#pragma unroll
    for (int i = 0; i < 5; ++i) out.w[i] = __ldg(p4 + i);
  } else if constexpr (kBits == 6) {
    if ((reinterpret_cast<std::uintptr_t>(ptr) & 7U) == 0U) {
      const auto* const p8 = reinterpret_cast<const uint2*>(ptr);
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const uint2 v = __ldg(p8 + i);
        out.w[2 * i] = v.x;
        out.w[(2 * i) + 1] = v.y;
      }
    } else {
      const auto* const p4 = reinterpret_cast<const std::uint32_t*>(ptr);
#pragma unroll
      for (int i = 0; i < 6; ++i) out.w[i] = __ldg(p4 + i);
    }
  } else {
    const uint4 lo = AffineLoad16(ptr, aligned16);
    const uint4 hi = AffineLoad16(ptr + 16U, aligned16);
    out.w[0] = lo.x;
    out.w[1] = lo.y;
    out.w[2] = lo.z;
    out.w[3] = lo.w;
    out.w[4] = hi.x;
    out.w[5] = hi.y;
    out.w[6] = hi.z;
    out.w[7] = hi.w;
  }
  return out;
}

// Fast 4/5/6/8-bit bias-mode affine grouped vector kernel for 1..4 decode tokens:
// 32-weight loads per lane with 1-iter register prefetch, up to
// kMaxCols matched pairs per expert sharing a single weight read pass, LOP3
// FP16 nibble/code unpack (0 I2F), coalesced uint scale/bias loads for group=32,
// PDL (coherent non-__ldg loads for offsets/pair_rows/pair_out/x per RE-069),
// and 16-lane half-warps at K == 512 so every lane is utilized.
template <bool kGlu, bool kSub16, int kMaxCols, int kBits = 4>
__global__ void __launch_bounds__(kAfGVecThreads, 2) AffineGroupedVectorKernel(const Args a) {
  static_assert(kBits == 4 || kBits == 5 || kBits == 6 || kBits == 8);
  using Codes = AffineCodes32<kBits>;
  constexpr std::uint64_t kChunkBytes = static_cast<std::uint64_t>(4U * kBits);
  DecodePdlSync();
  const std::uint32_t e = blockIdx.y;
  const Operand w = a.experts[e];
  if (w.k != a.w.k || w.rows != a.w.rows || w.bits != static_cast<std::uint8_t>(kBits)) {
    DecodePdlLc();
    return;
  }
  Operand w2{};
  if constexpr (kGlu) {
    w2 = a.experts2[e];
    if (w2.k != a.w2.k || w2.rows != a.w2.rows || w2.bits != static_cast<std::uint8_t>(kBits)) {
      DecodePdlLc();
      return;
    }
  }
  constexpr std::uint32_t kWidth = kSub16 ? 16U : 32U;
  constexpr std::uint32_t kOuts = kGlu ? 1U : 2U;
  constexpr std::uint32_t kSubsPerBlock = kAfGVecThreads / kWidth;
  const std::uint32_t sub = threadIdx.x / kWidth;
  const std::uint32_t lane = threadIdx.x & (kWidth - 1U);
  const std::uint32_t n0 = ((blockIdx.x * kSubsPerBlock) + sub) * kOuts;
  if (n0 >= a.outputs) {
    DecodePdlLc();
    return;
  }

  const std::uint32_t chunks = w.k >> 5U;  // 32 weights (16 bytes) per chunk
  const std::uint32_t group0 = w.group;
  const std::uint8_t elem_g = w.scale_type & kAffineScaleElement;
  const std::uint32_t row0 = a.first + n0;
  const std::uint64_t srow0 =
      static_cast<std::uint64_t>(row0) * static_cast<std::uint64_t>(w.scale_row_bytes);
  const std::uint8_t* const data0 = w.data + (static_cast<std::uint64_t>(row0) * w.row_bytes);
  const std::uint8_t* const scales0 = w.scales + srow0;
  const std::uint8_t* const biases0 = (w.biases != nullptr) ? (w.biases + srow0) : nullptr;
  const bool al16_0 = ((reinterpret_cast<std::uintptr_t>(data0) & 15U) == 0U);
  const bool coal_s0 =
      (group0 == 32U) && (elem_g == 2U) && ((reinterpret_cast<std::uintptr_t>(scales0) & 3U) == 0U);
  const bool coal_b0 = (biases0 != nullptr) && (group0 == 32U) && (elem_g == 2U) &&
                       ((reinterpret_cast<std::uintptr_t>(biases0) & 3U) == 0U);
  const float rscale0 = RowScale(w, row0);

  // Second weight row: up projection for kGlu, or adjacent output n0 + 1 for !kGlu.
  const bool has1 = kGlu || (n0 + 1U < a.outputs);
  const Operand& w1 = kGlu ? w2 : w;
  const std::uint32_t group1 = w1.group;
  const std::uint32_t row1 = kGlu ? (a.first2 + n0) : (a.first + (has1 ? (n0 + 1U) : n0));
  const std::uint8_t elem1 = w1.scale_type & kAffineScaleElement;
  const std::uint64_t srow1 =
      static_cast<std::uint64_t>(row1) * static_cast<std::uint64_t>(w1.scale_row_bytes);
  const std::uint8_t* const data1 = w1.data + (static_cast<std::uint64_t>(row1) * w1.row_bytes);
  const std::uint8_t* const scales1 = w1.scales + srow1;
  const std::uint8_t* const biases1 = (w1.biases != nullptr) ? (w1.biases + srow1) : nullptr;
  const bool al16_1 = ((reinterpret_cast<std::uintptr_t>(data1) & 15U) == 0U);
  const bool coal_s1 =
      (group1 == 32U) && (elem1 == 2U) && ((reinterpret_cast<std::uintptr_t>(scales1) & 3U) == 0U);
  const bool coal_b1 = (biases1 != nullptr) && (group1 == 32U) && (elem1 == 2U) &&
                       ((reinterpret_cast<std::uintptr_t>(biases1) & 3U) == 0U);
  const float rscale1 = RowScale(w1, row1);

  const auto group_of = [](std::uint32_t c, std::uint32_t g) -> std::uint32_t {
    if (g == 32U) return c;
    if (g == 64U) return c >> 1U;
    if (g == 128U) return c >> 2U;
    return (c << 5U) / g;
  };
  const auto load_weights = [&](std::uint32_t c, Codes& c0, float& s0, float& b0, Codes& c1,
                                float& s1, float& b1) {
    const std::uint32_t grp0 = group_of(c, group0);
    c0 = LoadAffineCodes32<kBits>(data0 + (static_cast<std::uint64_t>(c) * kChunkBytes), al16_0);
    s0 = coal_s0 ? AffineLoadBf16G32Coal(scales0, 0ULL, grp0)
                 : AffineLoadScalar(scales0, 0ULL, grp0, elem_g);
    b0 = (biases0 != nullptr) ? (coal_b0 ? AffineLoadBf16G32Coal(biases0, 0ULL, grp0)
                                         : AffineLoadScalar(biases0, 0ULL, grp0, elem_g))
                              : 0.0f;
    const std::uint32_t grp1 = kGlu ? group_of(c, group1) : grp0;
    c1 = LoadAffineCodes32<kBits>(data1 + (static_cast<std::uint64_t>(c) * kChunkBytes), al16_1);
    s1 = coal_s1 ? AffineLoadBf16G32Coal(scales1, 0ULL, grp1)
                 : AffineLoadScalar(scales1, 0ULL, grp1, elem1);
    b1 = (biases1 != nullptr) ? (coal_b1 ? AffineLoadBf16G32Coal(biases1, 0ULL, grp1)
                                         : AffineLoadScalar(biases1, 0ULL, grp1, elem1))
                              : 0.0f;
  };

  const std::int32_t lo = a.offsets[e];
  const std::int32_t hi = a.offsets[e + 1];
  const std::uint32_t begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
  const std::uint32_t end =
      hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
  if (begin >= end) {
    DecodePdlLc();
    return;
  }

  bool lc_triggered = false;

  for (std::uint32_t m = begin; m < end; m += static_cast<std::uint32_t>(kMaxCols)) {
    const float* xp[kMaxCols];
    std::uint32_t out_row[kMaxCols];
    bool valid[kMaxCols];
    int active_cols = 0;
#pragma unroll
    for (int col = 0; col < kMaxCols; ++col) {
      xp[col] = nullptr;
      out_row[col] = 0U;
      valid[col] = false;
      const std::uint32_t pm = m + static_cast<std::uint32_t>(col);
      if (pm < end) {
        const std::int32_t pr = a.pair_rows[pm];
        if (pr >= 0 && static_cast<std::uint32_t>(pr) < a.x_rows) {
          std::uint32_t out = pm;
          bool out_ok = true;
          if (a.pair_out != nullptr) {
            const std::int32_t po = a.pair_out[pm];
            if (po < 0) {
              out_ok = false;
            } else {
              out = static_cast<std::uint32_t>(po);
            }
          }
          if (out_ok) {
            xp[col] = a.x + (static_cast<std::uint64_t>(pr) * a.x_stride);
            out_row[col] = out;
            valid[col] = true;
            ++active_cols;
          }
        }
      }
    }
    if (active_cols == 0) continue;

    float acc0[kMaxCols];
    float acc1[kMaxCols];
#pragma unroll
    for (int col = 0; col < kMaxCols; ++col) {
      acc0[col] = 0.0f;
      acc1[col] = 0.0f;
    }

    if (lane < chunks) {
      Codes c0;
      Codes c1;
      float s0 = 0.0f;
      float b0 = 0.0f;
      float s1 = 0.0f;
      float b1 = 0.0f;
      if constexpr (!kSub16) {
        load_weights(lane, c0, s0, b0, c1, s1, b1);
      }

      for (std::uint32_t c = lane; c < chunks; c += kWidth) {
        Codes nc0;
        Codes nc1;
        float ns0 = 0.0f;
        float nb0 = 0.0f;
        float ns1 = 0.0f;
        float nb1 = 0.0f;
        if constexpr (kSub16) {
          load_weights(c, c0, s0, b0, c1, s1, b1);
        } else {
          const std::uint32_t next_c = c + kWidth;
          if (next_c < chunks) {
            load_weights(next_c, nc0, ns0, nb0, nc1, ns1, nb1);
          }
        }
#pragma unroll
        for (int col = 0; col < kMaxCols; ++col) {
          if (!valid[col]) continue;
          const auto* const x4 = reinterpret_cast<const float4*>(xp[col] + (c << 5U));
          float sx = 0.0f;
          float q0 = 0.0f;
          float q1 = 0.0f;
          if constexpr (kBits == 4) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float4 xa = x4[2 * q];
              const float4 xb = x4[(2 * q) + 1];
              const std::uint32_t w0q = (q == 0)   ? c0.v.x
                                        : (q == 1) ? c0.v.y
                                        : (q == 2) ? c0.v.z
                                                   : c0.v.w;
              const std::uint32_t w1q = (q == 0)   ? c1.v.x
                                        : (q == 1) ? c1.v.y
                                        : (q == 2) ? c1.v.z
                                                   : c1.v.w;
              sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
              q0 += AffineDot8(w0q, xa, xb);
              q1 += AffineDot8(w1q, xa, xb);
            }
          } else {
            sx = AffineSum32(x4);
            q0 = AffineDot32Words<kBits>(c0.w, x4);
            q1 = AffineDot32Words<kBits>(c1.w, x4);
          }
          acc0[col] = fmaf(s0, q0, fmaf(b0, sx, acc0[col]));
          acc1[col] = fmaf(s1, q1, fmaf(b1, sx, acc1[col]));
        }
        if constexpr (!kSub16) {
          c0 = nc0;
          s0 = ns0;
          b0 = nb0;
          c1 = nc1;
          s1 = ns1;
          b1 = nb1;
        }
      }
    }

    if (m + static_cast<std::uint32_t>(kMaxCols) >= end) {
      DecodePdlLc();
      lc_triggered = true;
    }

    const std::uint32_t mask = kSub16 ? (0x0000FFFFU << (threadIdx.x & 16U)) : 0xFFFFFFFFU;
#pragma unroll
    for (int col = 0; col < kMaxCols; ++col) {
      if (!valid[col]) continue;
      if constexpr (!kSub16) {
        acc0[col] += __shfl_down_sync(mask, acc0[col], 16, static_cast<int>(kWidth));
        acc1[col] += __shfl_down_sync(mask, acc1[col], 16, static_cast<int>(kWidth));
      }
      acc0[col] += __shfl_down_sync(mask, acc0[col], 8, static_cast<int>(kWidth));
      acc0[col] += __shfl_down_sync(mask, acc0[col], 4, static_cast<int>(kWidth));
      acc0[col] += __shfl_down_sync(mask, acc0[col], 2, static_cast<int>(kWidth));
      acc0[col] += __shfl_down_sync(mask, acc0[col], 1, static_cast<int>(kWidth));
      acc1[col] += __shfl_down_sync(mask, acc1[col], 8, static_cast<int>(kWidth));
      acc1[col] += __shfl_down_sync(mask, acc1[col], 4, static_cast<int>(kWidth));
      acc1[col] += __shfl_down_sync(mask, acc1[col], 2, static_cast<int>(kWidth));
      acc1[col] += __shfl_down_sync(mask, acc1[col], 1, static_cast<int>(kWidth));
      if (lane == 0U && out_row[col] < a.y_rows) {
        const float v0 = acc0[col] * rscale0;
        const float v1 = acc1[col] * rscale1;
        if constexpr (kGlu) {
          a.y[(static_cast<std::uint64_t>(out_row[col]) * a.y_stride) + n0] =
              GgmlFastSwiGlu(v0, v1);
        } else {
          a.y[(static_cast<std::uint64_t>(out_row[col]) * a.y_stride) + n0] = v0;
          if (has1) {
            a.y[(static_cast<std::uint64_t>(out_row[col]) * a.y_stride) + n0 + 1U] = v1;
          }
        }
      }
    }
  }
  if (!lc_triggered) DecodePdlLc();
}

// Fast dense 4-bit bias-mode affine vector kernel for 1..4 decode rows (e.g.
// small dense projections & MoE shared experts below tensor-core thresholds):
// 128-bit weight loads shared across all kRows rows in registers, exact F32
// arithmetic, bit-exact D-092 row invariance across batch sizes.
template <int kRows, bool kGlu, bool kHalfWarp>
__global__ void __launch_bounds__(kAfGVecThreads) AffineBiasVectorKernel(const Args a) {
  DecodePdlSync();
  constexpr std::uint32_t kWidth = kHalfWarp ? 16U : 32U;
  constexpr std::uint32_t kOuts = kGlu ? 1U : 2U;
  constexpr std::uint32_t kSubsPerBlock = kAfGVecThreads / kWidth;
  const std::uint32_t sub = threadIdx.x / kWidth;
  const std::uint32_t lane = threadIdx.x & (kWidth - 1U);
  const std::uint32_t n0 = ((blockIdx.x * kSubsPerBlock) + sub) * kOuts;
  if (n0 >= a.outputs) {
    DecodePdlLc();
    return;
  }

  const Operand& w = a.w;
  const std::uint32_t chunks = w.k >> 5U;
  const std::uint8_t elem_g = w.scale_type & kAffineScaleElement;
  const std::uint32_t row0 = a.first + n0;
  const std::uint64_t srow0 =
      static_cast<std::uint64_t>(row0) * static_cast<std::uint64_t>(w.scale_row_bytes);
  const std::uint8_t* const data0 = w.data + (static_cast<std::uint64_t>(row0) * w.row_bytes);
  const bool al16_0 = ((reinterpret_cast<std::uintptr_t>(data0) & 15U) == 0U);
  const float rscale0 = RowScale(w, row0);

  const bool has1 = kGlu || (n0 + 1U < a.outputs);
  const Operand& w1 = kGlu ? a.w2 : a.w;
  const std::uint32_t row1 = kGlu ? (a.first2 + n0) : (a.first + (has1 ? (n0 + 1U) : n0));
  const std::uint8_t elem1 = w1.scale_type & kAffineScaleElement;
  const std::uint64_t srow1 =
      static_cast<std::uint64_t>(row1) * static_cast<std::uint64_t>(w1.scale_row_bytes);
  const std::uint8_t* const data1 = w1.data + (static_cast<std::uint64_t>(row1) * w1.row_bytes);
  const bool al16_1 = ((reinterpret_cast<std::uintptr_t>(data1) & 15U) == 0U);
  const float rscale1 = RowScale(w1, row1);

  float acc0[kRows];
  float acc1[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    acc0[r] = 0.0f;
    acc1[r] = 0.0f;
  }

  for (std::uint32_t c = lane; c < chunks; c += kWidth) {
    const std::uint32_t grp0 = (c << 5U) / w.group;
    const uint4 c0 = AffineLoad16(data0 + (c << 4U), al16_0);
    const float s0 = AffineLoadScalar(w.scales, srow0, grp0, elem_g);
    const float b0 = (w.biases != nullptr) ? AffineLoadScalar(w.biases, srow0, grp0, elem_g) : 0.0f;
    const std::uint32_t grp1 = (c << 5U) / w1.group;
    const uint4 c1 = AffineLoad16(data1 + (c << 4U), al16_1);
    const float s1 = AffineLoadScalar(w1.scales, srow1, grp1, elem1);
    const float b1 =
        (w1.biases != nullptr) ? AffineLoadScalar(w1.biases, srow1, grp1, elem1) : 0.0f;
    const std::uint32_t w0_arr[4] = {c0.x, c0.y, c0.z, c0.w};
    const std::uint32_t w1_arr[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const auto* const x4 = reinterpret_cast<const float4*>(
          a.x + (static_cast<std::uint64_t>(r) * a.x_stride) + (c << 5U));
      float sx = 0.0f;
      float q0 = 0.0f;
      float q1 = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa = x4[2 * q];
        const float4 xb = x4[(2 * q) + 1];
        sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
        q0 += AffineDot8(w0_arr[q], xa, xb);
        q1 += AffineDot8(w1_arr[q], xa, xb);
      }
      acc0[r] = fmaf(s0, q0, fmaf(b0, sx, acc0[r]));
      acc1[r] = fmaf(s1, q1, fmaf(b1, sx, acc1[r]));
    }
  }
  DecodePdlLc();

  const std::uint32_t mask = kHalfWarp ? (0x0000FFFFU << (threadIdx.x & 16U)) : 0xFFFFFFFFU;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    if constexpr (!kHalfWarp) {
      acc0[r] += __shfl_down_sync(mask, acc0[r], 16, static_cast<int>(kWidth));
      acc1[r] += __shfl_down_sync(mask, acc1[r], 16, static_cast<int>(kWidth));
    }
    acc0[r] += __shfl_down_sync(mask, acc0[r], 8, static_cast<int>(kWidth));
    acc0[r] += __shfl_down_sync(mask, acc0[r], 4, static_cast<int>(kWidth));
    acc0[r] += __shfl_down_sync(mask, acc0[r], 2, static_cast<int>(kWidth));
    acc0[r] += __shfl_down_sync(mask, acc0[r], 1, static_cast<int>(kWidth));
    acc1[r] += __shfl_down_sync(mask, acc1[r], 8, static_cast<int>(kWidth));
    acc1[r] += __shfl_down_sync(mask, acc1[r], 4, static_cast<int>(kWidth));
    acc1[r] += __shfl_down_sync(mask, acc1[r], 2, static_cast<int>(kWidth));
    acc1[r] += __shfl_down_sync(mask, acc1[r], 1, static_cast<int>(kWidth));
    if (lane == 0) {
      const float v0 = acc0[r] * rscale0;
      const float v1 = acc1[r] * rscale1;
      if constexpr (kGlu) {
        a.y[(static_cast<std::uint64_t>(r) * a.y_stride) + n0] = GgmlFastSwiGlu(v0, v1);
      } else {
        a.y[(static_cast<std::uint64_t>(r) * a.y_stride) + n0] = v0;
        if (has1) a.y[(static_cast<std::uint64_t>(r) * a.y_stride) + n0 + 1U] = v1;
      }
    }
  }
}

// 8-warp split-K PDL kernel for tiny-N bias-mode affine projections (e.g.
// shared_expert_gate N=1, K=2560): utilizes all 256 threads/CTA with zero
// redundant second-row loads and overlaps via PDL.
template <int kRows>
__global__ void __launch_bounds__(kAfGVecThreads) AffineBiasVectorSmallNKernel(const Args a) {
  DecodePdlSync();
  const std::uint32_t out = blockIdx.x;
  if (out >= a.outputs) {
    DecodePdlLc();
    return;
  }
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5U;
  const std::uint32_t lane = tid & 31U;
  const Operand& w = a.w;
  const std::uint32_t chunks = w.k >> 5U;
  const std::uint8_t elem_g = w.scale_type & kAffineScaleElement;
  const std::uint32_t row0 = a.first + out;
  const std::uint64_t srow0 =
      static_cast<std::uint64_t>(row0) * static_cast<std::uint64_t>(w.scale_row_bytes);
  const std::uint8_t* const data0 = w.data + (static_cast<std::uint64_t>(row0) * w.row_bytes);
  const bool al16_0 = ((reinterpret_cast<std::uintptr_t>(data0) & 15U) == 0U);
  const float rscale0 = RowScale(w, row0);

  float acc[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) acc[r] = 0.0f;

  for (std::uint32_t c = tid; c < chunks; c += kAfGVecThreads) {
    const std::uint32_t grp0 = (c << 5U) / w.group;
    const uint4 c0 = AffineLoad16(data0 + (c << 4U), al16_0);
    const float s0 = AffineLoadScalar(w.scales, srow0, grp0, elem_g);
    const float b0 = (w.biases != nullptr) ? AffineLoadScalar(w.biases, srow0, grp0, elem_g) : 0.0f;
    const std::uint32_t w0_arr[4] = {c0.x, c0.y, c0.z, c0.w};
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const auto* const x4 = reinterpret_cast<const float4*>(
          a.x + (static_cast<std::uint64_t>(r) * a.x_stride) + (c << 5U));
      float sx = 0.0f;
      float q0 = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 xa = x4[2 * q];
        const float4 xb = x4[(2 * q) + 1];
        sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
        q0 += AffineDot8(w0_arr[q], xa, xb);
      }
      acc[r] = fmaf(s0, q0, fmaf(b0, sx, acc[r]));
    }
  }
  DecodePdlLc();

  __shared__ float red[kAfGVecThreads / 32U][kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    float v = acc[r];
    v += __shfl_down_sync(0xFFFFFFFFU, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFU, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFU, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFU, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFU, v, 1);
    if (lane == 0U) red[warp][r] = v;
  }
  __syncthreads();
  if (tid == 0U) {
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      float sum = 0.0f;
#pragma unroll
      for (std::uint32_t wp = 0U; wp < (kAfGVecThreads / 32U); ++wp) {
        sum += red[wp][r];
      }
      a.y[(static_cast<std::uint64_t>(r) * a.y_stride) + out] = sum * rscale0;
    }
  }
}

template <bool kGlu>
bool TryLaunchAffineBiasVector(const Args& a, Stream stream) {
  if (a.c != nullptr || a.rows < 1U || a.rows > 4U || a.outputs == 0U || a.w.bits != 4U ||
      !AffineGroupedVectorFits(a.w))
    return false;
  if ((reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U || (a.x_stride & 3U) != 0U) return false;
  if constexpr (kGlu) {
    if (a.glu != 0U || (a.x2 != nullptr && a.x2 != a.x) || a.w2.bits != 4U ||
        !AffineGroupedVectorFits(a.w2) || a.w2.k != a.w.k)
      return false;
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  const auto run = [&]<int kRows>() -> bool {
    if constexpr (!kGlu) {
      if (a.outputs <= 4U && a.w.k >= 1024U) {
        return AffineLaunch<kAfGVecThreads>(AffineBiasVectorSmallNKernel<kRows>, dim3(a.outputs),
                                            0U, s, 1U, a);
      }
    }
    constexpr std::uint32_t kOuts = kGlu ? 1U : 2U;
    if (a.w.k < 1024U) {
      return AffineLaunch<kAfGVecThreads>(AffineBiasVectorKernel<kRows, kGlu, true>,
                                          dim3(Blocks(a.outputs, (kAfGVecThreads / 16U) * kOuts)),
                                          0U, s, 1U, a);
    }
    return AffineLaunch<kAfGVecThreads>(AffineBiasVectorKernel<kRows, kGlu, false>,
                                        dim3(Blocks(a.outputs, (kAfGVecThreads / 32U) * kOuts)), 0U,
                                        s, 1U, a);
  };
  if (a.rows == 1U) return run.template operator()<1>();
  if (a.rows == 2U) return run.template operator()<2>();
  if (a.rows == 3U) return run.template operator()<3>();
  return run.template operator()<4>();
}


template <int kBM, int kStages, bool kGlu, bool kBf16In, bool kBf16Scale, bool kBf16Out,
          bool kCombine = false, int kBits = 4>
bool LaunchAffineGroupedPipeKernelInst(const Args& a, dim3 grid, cudaStream_t s) {
  static std::atomic<int> cache[16] = {};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  bool ok = false;
  if (device < 16) {
    const int v = cache[device].load(std::memory_order_relaxed);
    if (v < 0) return false;
    if (v > 0) ok = true;
  }
  constexpr std::uint32_t kSmem = AffineGroupedPipeSharedBytes<kBM, kStages, kBf16Scale, kBits>();
  if (!ok) {
    int optin = 0;
    ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) ==
             cudaSuccess &&
         static_cast<std::uint32_t>(optin) >= kSmem &&
         cudaFuncSetAttribute(AffineGroupedPipeKernel<kBM, kStages, kGlu, kBf16In, kBf16Scale,
                                                      kBf16Out, kCombine, kBits>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(kSmem)) == cudaSuccess;
    if (device < 16) cache[device].store(ok ? 1 : -1, std::memory_order_relaxed);
  }
  if (!ok) {
    (void)cudaGetLastError();
    return false;
  }
  AffineGroupedPipeKernel<kBM, kStages, kGlu, kBf16In, kBf16Scale, kBf16Out, kCombine, kBits>
      <<<grid, kAfPipeThreads, kSmem, s>>>(a);
  return true;
}

template <bool kGlu, bool kBf16In, bool kBf16Out, bool kCombine, int kBits>
bool LaunchAffineGroupedPipeBits(const Args& a, cudaStream_t s) {
  constexpr std::uint32_t kOutTile = kGlu ? (kAfPipeBN / 2) : kAfPipeBN;
  const std::uint32_t tile_m =
      (a.tile_descs != nullptr && a.tile_count != nullptr &&
       (a.tile_m == kAffineGroupedPipeBM || a.tile_m == kAffineGroupedPipeBMWide))
          ? a.tile_m
          : AffineGroupedPipeTileM(a.pairs, a.experts_count);
  const bool wide_m = (tile_m == kAffineGroupedPipeBMWide);
  const bool use_tiles = (a.tile_descs != nullptr && a.tile_count != nullptr && a.tile_m == tile_m);
  const std::uint32_t n_blocks = Blocks(a.outputs, kOutTile);
  const bool bf16_scale = (a.w.scale_type & kAffineScaleElement) == 2U &&
                          (!kGlu || (a.w2.scale_type & kAffineScaleElement) == 2U);
  auto make_tile_grid = [&](std::uint32_t max_tiles) -> dim3 {
    if constexpr (kCombine) {
      // Keep the active F32 atomic output slice within ~5/6 of device L2 cache
      // (20 MiB on 24 MiB GB10 -> 4 groups of 5 N-tiles at T=8192, W=2560;
      // 5 MiB on 6 MiB RTX 3080 Ti).
      const std::uint64_t l2_slice_bytes = AffineL2AtomicSliceBytes(AffineDeviceOf());
      const std::uint64_t tile_bytes =
          static_cast<std::uint64_t>(kAfPipeBN) * a.y_rows * sizeof(float);
      const std::uint32_t n_group =
          tile_bytes > 0U
              ? static_cast<std::uint32_t>(std::clamp<std::uint64_t>(
                    l2_slice_bytes / tile_bytes, 1ULL, static_cast<std::uint64_t>(n_blocks)))
              : n_blocks;
      const std::uint32_t gz = (n_blocks + n_group - 1U) / n_group;
      return dim3(n_group, max_tiles, gz);
    }
    return dim3(n_blocks, max_tiles, 1U);
  };
  if (wide_m) {
    const dim3 grid =
        use_tiles
            ? make_tile_grid(static_cast<std::uint32_t>(std::min<std::uint64_t>(
                  MaxGroupedTiles(a.pairs, a.experts_count, kAffineGroupedPipeBMWide), 65535U)))
            : dim3(n_blocks, GroupedPipeSplitM(a.pairs, a.experts_count, kAfPipeBMWide),
                   a.experts_count);
    if (grid.y == 0) return true;
    if (bf16_scale) {
      return LaunchAffineGroupedPipeKernelInst<kAfPipeBMWide, 2, kGlu, kBf16In, true, kBf16Out,
                                               kCombine, kBits>(a, grid, s);
    }
    return LaunchAffineGroupedPipeKernelInst<kAfPipeBMWide, 2, kGlu, kBf16In, false, kBf16Out,
                                             kCombine, kBits>(a, grid, s);
  }
  const dim3 grid =
      use_tiles ? make_tile_grid(static_cast<std::uint32_t>(std::min<std::uint64_t>(
                      MaxGroupedTiles(a.pairs, a.experts_count, kAffineGroupedPipeBM), 65535U)))
                : dim3(n_blocks, GroupedPipeSplit(a.pairs, a.experts_count), a.experts_count);
  if (grid.y == 0) return true;
  if constexpr (kBits == 8) {
    // 8-bit BM=64 kStages=2 uses 34,816 B (36,864 B F32 scales) -> 2 CTAs/SM on 101 KiB SMEM
    // (kStages=3 would exceed 50 KiB and drop occupancy to 1 CTA/SM).
    if (bf16_scale) {
      return LaunchAffineGroupedPipeKernelInst<kAfPipeBM, 2, kGlu, kBf16In, true, kBf16Out,
                                               kCombine, kBits>(a, grid, s);
    }
    return LaunchAffineGroupedPipeKernelInst<kAfPipeBM, 2, kGlu, kBf16In, false, kBf16Out, kCombine,
                                             kBits>(a, grid, s);
  } else {
    if (bf16_scale) {
      if (LaunchAffineGroupedPipeKernelInst<kAfPipeBM, 3, kGlu, kBf16In, true, kBf16Out, kCombine,
                                            kBits>(a, grid, s)) {
        return true;
      }
      return LaunchAffineGroupedPipeKernelInst<kAfPipeBM, 2, kGlu, kBf16In, true, kBf16Out,
                                               kCombine, kBits>(a, grid, s);
    }
    if (LaunchAffineGroupedPipeKernelInst<kAfPipeBM, 3, kGlu, kBf16In, false, kBf16Out, kCombine,
                                          kBits>(a, grid, s)) {
      return true;
    }
    return LaunchAffineGroupedPipeKernelInst<kAfPipeBM, 2, kGlu, kBf16In, false, kBf16Out, kCombine,
                                             kBits>(a, grid, s);
  }
}

template <bool kGlu, bool kBf16In, bool kBf16Out, bool kCombine = false>
bool LaunchAffineGroupedPipeInst(const Args& a, cudaStream_t s) {
  switch (a.w.bits) {
    case 4U:
      return LaunchAffineGroupedPipeBits<kGlu, kBf16In, kBf16Out, kCombine, 4>(a, s);
    case 5U:
      return LaunchAffineGroupedPipeBits<kGlu, kBf16In, kBf16Out, kCombine, 5>(a, s);
    case 6U:
      return LaunchAffineGroupedPipeBits<kGlu, kBf16In, kBf16Out, kCombine, 6>(a, s);
    case 8U:
      return LaunchAffineGroupedPipeBits<kGlu, kBf16In, kBf16Out, kCombine, 8>(a, s);
    default:
      return false;
  }
}

__device__ __forceinline__ AffineVec256 AffineLoad32(const std::uint8_t* ptr, bool aligned32) {
  if (aligned32) return LoadAffine256NoAlloc(ptr);
  // MakeOperand guarantees 8-byte alignment for weight data.
  const auto* const p8 = reinterpret_cast<const uint2*>(ptr);
  const uint2 v0 = __ldg(p8);
  const uint2 v1 = __ldg(p8 + 1);
  const uint2 v2 = __ldg(p8 + 2);
  const uint2 v3 = __ldg(p8 + 3);
  return AffineVec256{make_uint4(v0.x, v0.y, v1.x, v1.y), make_uint4(v2.x, v2.y, v3.x, v3.y)};
}

__device__ __forceinline__ std::uint32_t AffineLoadU32Pair(const std::uint8_t* base,
                                                           std::uint32_t idx, bool aligned4) {
  if (aligned4) return __ldg(reinterpret_cast<const std::uint32_t*>(base) + idx);
  const auto* const p16 = reinterpret_cast<const std::uint16_t*>(base) + (idx * 2U);
  return static_cast<std::uint32_t>(__ldg(p16)) |
         (static_cast<std::uint32_t>(__ldg(p16 + 1U)) << 16U);
}

__device__ __forceinline__ void AffinePrefetchL2(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("prefetch.global.L2 [%0];" : : "l"(ptr));
#else
  (void)ptr;
#endif
}

template <int kBits>
__device__ __forceinline__ AffineCodes64<kBits> LoadAffineCodes64Slow(const std::uint8_t* ptr) {
  static_assert(kBits == 4 || kBits == 5 || kBits == 6 || kBits == 8);
  AffineCodes64<kBits> out;
  if constexpr (kBits == 4) {
    out.v = AffineLoad32(ptr, false);
  } else {
    if ((reinterpret_cast<std::uintptr_t>(ptr) & 7U) == 0U) {
      const auto* const p8 = reinterpret_cast<const uint2*>(ptr);
#pragma unroll
      for (int i = 0; i < kBits; ++i) {
        const uint2 v = __ldg(p8 + i);
        out.w[2 * i] = v.x;
        out.w[(2 * i) + 1] = v.y;
      }
    } else {
      const auto* const p4 = reinterpret_cast<const std::uint32_t*>(ptr);
#pragma unroll
      for (int i = 0; i < 2 * kBits; ++i) {
        out.w[i] = __ldg(p4 + i);
      }
    }
  }
  return out;
}

// M3.7 W5/W12A/W24A + M3.8 W2-10: 64-weight/lane L1::no_allocate.L2::256B
// grouped vector kernel for 4/5/6/8-bit bias-mode BF16 affine MoE (group=32
// and group=64) at 1..4 decode tokens. 128 threads/CTA x 4 CTAs/SM (16
// warps/SM, <=128 regs, STACK:0), 4 weight rows per warp/half-warp on the
// dominant single-slot path (kGlu: 2 outputs = 2 gate + 2 up; plain: 4
// outputs) with next-step L2 prefetch on codes/scales/biases, and a fast
// aligned 2-row x 2-slot unpack-once path on multi-slot experts.
inline constexpr std::uint32_t kAfGVec256Threads = 128U;

template <bool kGlu, bool kGrp32, std::uint32_t kWidth, int kMaxCols, int kBits = 4>
__global__ void __launch_bounds__(kAfGVec256Threads, 4) AffineGroupedVector256Kernel(const Args a) {
  static_assert(kBits == 4 || kBits == 5 || kBits == 6 || kBits == 8);
  static_assert(kWidth == 8U || kWidth == 16U || kWidth == 32U);
  using Codes = AffineCodes64<kBits>;
  constexpr std::uint64_t kStepBytes = static_cast<std::uint64_t>(8U * kBits);
  constexpr std::uintptr_t kAlignMask = (kBits == 4) ? 31U : (kBits == 5) ? 7U : 15U;
  DecodePdlSync();
  const std::uint32_t e = blockIdx.y;
  constexpr std::uint32_t kOuts = kGlu ? 2U : 4U;
  constexpr std::uint32_t kSubsPerBlock = kAfGVec256Threads / kWidth;
  const std::uint32_t sub = threadIdx.x / kWidth;
  const std::uint32_t lane = threadIdx.x & (kWidth - 1U);
  const std::uint32_t n0 = ((blockIdx.x * kSubsPerBlock) + sub) * kOuts;
  if (n0 >= a.outputs) {
    DecodePdlLc();
    return;
  }

  // Coherent non-__ldg loads for producer-written offsets/pair_rows/pair_out/x per RE-069.
  const std::int32_t lo = a.offsets[e];
  const std::int32_t hi = a.offsets[e + 1];
  const std::uint32_t begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
  const std::uint32_t end =
      hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
  if (begin >= end) {
    DecodePdlLc();
    return;
  }

  const std::uint32_t groups64 = a.w.k >> 6U;  // 64 weights (8 * kBits bytes) per lane step
  bool all_aligned = false;
  {
    const Operand w = a.experts[e];
    if (w.k != a.w.k || w.rows != a.w.rows || w.bits != static_cast<std::uint8_t>(kBits)) {
      DecodePdlLc();
      return;
    }
    all_aligned =
        (((reinterpret_cast<std::uintptr_t>(w.data) | w.row_bytes) & kAlignMask) == 0U) &&
        (!kGrp32 ||
         ((((reinterpret_cast<std::uintptr_t>(w.scales) | w.scale_row_bytes) & 3U) == 0U) &&
          (w.biases == nullptr ||
           (((reinterpret_cast<std::uintptr_t>(w.biases) | w.scale_row_bytes) & 3U) == 0U))));
    if constexpr (kGlu) {
      const Operand w2 = a.experts2[e];
      if (w2.k != a.w2.k || w2.rows != a.w2.rows || w2.bits != static_cast<std::uint8_t>(kBits)) {
        DecodePdlLc();
        return;
      }
      all_aligned =
          all_aligned &&
          (((reinterpret_cast<std::uintptr_t>(w2.data) | w2.row_bytes) & kAlignMask) == 0U) &&
          (!kGrp32 ||
           ((((reinterpret_cast<std::uintptr_t>(w2.scales) | w2.scale_row_bytes) & 3U) == 0U) &&
            (w2.biases == nullptr ||
             (((reinterpret_cast<std::uintptr_t>(w2.biases) | w2.scale_row_bytes) & 3U) == 0U))));
    }
  }
  const std::uint32_t mask = (kWidth == 8U)    ? (0x000000FFU << (threadIdx.x & 24U))
                             : (kWidth == 16U) ? (0x0000FFFFU << (threadIdx.x & 16U))
                                               : 0xFFFFFFFFU;

  // 4 logical weight rows per warp/half-warp with a single CTA-uniform
  // per-expert alignment predicate (1 branch per expert, zero inner diamonds):
  //   kGlu:  [gate(n0), up(n0), gate(n0+1), up(n0+1)]
  //   plain: [row(n0), row(n0+1), row(n0+2), row(n0+3)]
  // Read Operand fields from L1-cached a.experts[e] / a.experts2[e] inside the
  // load/prefetch helpers so 10+ pointer/stride regs are not kept live across
  // q=0..7 (keeps REG <= 128, STACK:0, 4 CTAs/SM).
  const auto load_codes_fast = [&](const Operand* ops, std::uint32_t row,
                                   std::uint32_t g) -> Codes {
    const std::uint8_t* const data = ops[e].data;
    const std::uint32_t row_bytes = ops[e].row_bytes;
    return LoadAffineCodes64NoAlloc<kBits>(data + (static_cast<std::uint64_t>(row) * row_bytes) +
                                           (static_cast<std::uint64_t>(g) * kStepBytes));
  };
  const auto load_sb_fast = [&](const Operand* ops, std::uint32_t row, std::uint32_t g,
                                std::uint32_t& sba, std::uint32_t& sbb) {
    const std::uint8_t* const scales = ops[e].scales;
    const std::uint8_t* const biases = ops[e].biases;
    const std::uint32_t scale_row_bytes = ops[e].scale_row_bytes;
    const std::uint64_t srow =
        static_cast<std::uint64_t>(row) * static_cast<std::uint64_t>(scale_row_bytes);
    const std::uint8_t* const sp = scales + srow;
    const std::uint8_t* const bp = (biases != nullptr) ? (biases + srow) : nullptr;
    if constexpr (kGrp32) {
      sba = __ldg(reinterpret_cast<const std::uint32_t*>(sp) + g);
      sbb = (bp != nullptr) ? __ldg(reinterpret_cast<const std::uint32_t*>(bp) + g) : 0U;
    } else {
      const std::uint32_t sv = __ldg(reinterpret_cast<const std::uint16_t*>(sp) + g);
      const std::uint32_t bv =
          (bp != nullptr) ? __ldg(reinterpret_cast<const std::uint16_t*>(bp) + g) : 0U;
      sba = sv | (bv << 16U);
      sbb = 0U;
    }
  };
  const auto prefetch_fast = [&](const Operand* ops, std::uint32_t row, std::uint32_t ng) {
    const std::uint8_t* const data = ops[e].data;
    const std::uint32_t row_bytes = ops[e].row_bytes;
    AffinePrefetchL2(data + (static_cast<std::uint64_t>(row) * row_bytes) +
                     (static_cast<std::uint64_t>(ng) * kStepBytes));
    const std::uint8_t* const scales = ops[e].scales;
    const std::uint8_t* const biases = ops[e].biases;
    const std::uint32_t scale_row_bytes = ops[e].scale_row_bytes;
    const std::uint64_t srow =
        static_cast<std::uint64_t>(row) * static_cast<std::uint64_t>(scale_row_bytes);
    const std::uint64_t soff = static_cast<std::uint64_t>(ng) << (kGrp32 ? 2U : 1U);
    AffinePrefetchL2(scales + srow + soff);
    if (biases != nullptr) {
      AffinePrefetchL2(biases + srow + soff);
    }
  };
  const auto load_row_slow = [&](const Operand* ops, std::uint32_t row, std::uint32_t g, Codes& c,
                                 std::uint32_t& sba, std::uint32_t& sbb) {
    const std::uint8_t* const data = ops[e].data;
    const std::uint32_t row_bytes = ops[e].row_bytes;
    const std::uint8_t* const scales = ops[e].scales;
    const std::uint8_t* const biases = ops[e].biases;
    const std::uint32_t scale_row_bytes = ops[e].scale_row_bytes;
    const std::uint8_t* const dptr = data + (static_cast<std::uint64_t>(row) * row_bytes) +
                                     (static_cast<std::uint64_t>(g) * kStepBytes);
    c = LoadAffineCodes64Slow<kBits>(dptr);
    const std::uint64_t srow =
        static_cast<std::uint64_t>(row) * static_cast<std::uint64_t>(scale_row_bytes);
    const std::uint8_t* const sp = scales + srow;
    const std::uint8_t* const bp = (biases != nullptr) ? (biases + srow) : nullptr;
    if constexpr (kGrp32) {
      sba = AffineLoadU32Pair(sp, g, false);
      sbb = (bp != nullptr) ? AffineLoadU32Pair(bp, g, false) : 0U;
    } else {
      const std::uint32_t sv = __ldg(reinterpret_cast<const std::uint16_t*>(sp) + g);
      const std::uint32_t bv =
          (bp != nullptr) ? __ldg(reinterpret_cast<const std::uint16_t*>(bp) + g) : 0U;
      sba = sv | (bv << 16U);
      sbb = 0U;
    }
  };

  const auto reduce_sub = [&](float v) -> float {
    if constexpr (kWidth == 32U) {
      v += __shfl_down_sync(mask, v, 16, 32);
    }
    if constexpr (kWidth >= 16U) {
      v += __shfl_down_sync(mask, v, 8, static_cast<int>(kWidth));
    }
    v += __shfl_down_sync(mask, v, 4, static_cast<int>(kWidth));
    v += __shfl_down_sync(mask, v, 2, static_cast<int>(kWidth));
    v += __shfl_down_sync(mask, v, 1, static_cast<int>(kWidth));
    return v;
  };

  if (end - begin == 1U && all_aligned) {
    const std::int32_t pr = a.pair_rows[begin];
    if (pr < 0 || static_cast<std::uint32_t>(pr) >= a.x_rows) {
      DecodePdlLc();
      return;
    }
    if (a.pair_out != nullptr && a.pair_out[begin] < 0) {
      DecodePdlLc();
      return;
    }
    const float* const xp = a.x + (static_cast<std::uint64_t>(pr) * a.x_stride);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (lane < groups64) {
      if constexpr (kBits == 4) {
        for (std::uint32_t g = lane; g < groups64; g += kWidth) {
          const std::uint32_t o0 = n0;
          const std::uint32_t o1 = (n0 + 1U < a.outputs) ? (n0 + 1U) : n0;
          Codes c[4];
          std::uint32_t sba[4], sbb[4];
          if constexpr (kGlu) {
            c[0] = load_codes_fast(a.experts, a.first + o0, g);
            load_sb_fast(a.experts, a.first + o0, g, sba[0], sbb[0]);
            c[1] = load_codes_fast(a.experts2, a.first2 + o0, g);
            load_sb_fast(a.experts2, a.first2 + o0, g, sba[1], sbb[1]);
            c[2] = load_codes_fast(a.experts, a.first + o1, g);
            load_sb_fast(a.experts, a.first + o1, g, sba[2], sbb[2]);
            c[3] = load_codes_fast(a.experts2, a.first2 + o1, g);
            load_sb_fast(a.experts2, a.first2 + o1, g, sba[3], sbb[3]);
            const std::uint32_t ng = g + kWidth;
            if (ng < groups64) {
              prefetch_fast(a.experts, a.first + o0, ng);
              prefetch_fast(a.experts2, a.first2 + o0, ng);
              prefetch_fast(a.experts, a.first + o1, ng);
              prefetch_fast(a.experts2, a.first2 + o1, ng);
            }
          } else {
            const std::uint32_t o2 = (n0 + 2U < a.outputs) ? (n0 + 2U) : n0;
            const std::uint32_t o3 = (n0 + 3U < a.outputs) ? (n0 + 3U) : n0;
            c[0] = load_codes_fast(a.experts, a.first + o0, g);
            load_sb_fast(a.experts, a.first + o0, g, sba[0], sbb[0]);
            c[1] = load_codes_fast(a.experts, a.first + o1, g);
            load_sb_fast(a.experts, a.first + o1, g, sba[1], sbb[1]);
            c[2] = load_codes_fast(a.experts, a.first + o2, g);
            load_sb_fast(a.experts, a.first + o2, g, sba[2], sbb[2]);
            c[3] = load_codes_fast(a.experts, a.first + o3, g);
            load_sb_fast(a.experts, a.first + o3, g, sba[3], sbb[3]);
            const std::uint32_t ng = g + kWidth;
            if (ng < groups64) {
              prefetch_fast(a.experts, a.first + o0, ng);
              prefetch_fast(a.experts, a.first + o1, ng);
              prefetch_fast(a.experts, a.first + o2, ng);
              prefetch_fast(a.experts, a.first + o3, ng);
            }
          }
          const auto* const x4 = reinterpret_cast<const float4*>(xp + (g << 6U));
          if constexpr (kGrp32) {
            float sx0 = 0.0f;
            float qd0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float4 xa = x4[2 * q];
              const float4 xb = x4[(2 * q) + 1];
              sx0 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                const std::uint32_t wq = (q == 0)   ? c[r].v.lo.x
                                         : (q == 1) ? c[r].v.lo.y
                                         : (q == 2) ? c[r].v.lo.z
                                                    : c[r].v.lo.w;
                qd0[r] += AffineDot8(wq, xa, xb);
              }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              acc[r] = fmaf(__uint_as_float(sba[r] << 16U), qd0[r],
                            fmaf(__uint_as_float(sbb[r] << 16U), sx0, acc[r]));
            }
            float sx1 = 0.0f;
            float qd1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float4 xa = x4[8 + (2 * q)];
              const float4 xb = x4[8 + (2 * q) + 1];
              sx1 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                const std::uint32_t wq = (q == 0)   ? c[r].v.hi.x
                                         : (q == 1) ? c[r].v.hi.y
                                         : (q == 2) ? c[r].v.hi.z
                                                    : c[r].v.hi.w;
                qd1[r] += AffineDot8(wq, xa, xb);
              }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              acc[r] = fmaf(__uint_as_float(sba[r] & ~0xFFFFU), qd1[r],
                            fmaf(__uint_as_float(sbb[r] & ~0xFFFFU), sx1, acc[r]));
            }
          } else {
            float sx = 0.0f;
            float qd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int q = 0; q < 8; ++q) {
              const float4 xa = x4[2 * q];
              const float4 xb = x4[(2 * q) + 1];
              sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                const std::uint32_t wq = (q == 0)   ? c[r].v.lo.x
                                         : (q == 1) ? c[r].v.lo.y
                                         : (q == 2) ? c[r].v.lo.z
                                         : (q == 3) ? c[r].v.lo.w
                                         : (q == 4) ? c[r].v.hi.x
                                         : (q == 5) ? c[r].v.hi.y
                                         : (q == 6) ? c[r].v.hi.z
                                                    : c[r].v.hi.w;
                qd[r] += AffineDot8(wq, xa, xb);
              }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              acc[r] = fmaf(__uint_as_float(sba[r] << 16U), qd[r],
                            fmaf(__uint_as_float(sba[r] & ~0xFFFFU), sx, acc[r]));
            }
          }
        }
      } else {
        // 5/6/8-bit: process 2 rows at a time to keep REG <= 128, STACK:0, 4 CTAs/SM.
        const Operand* const ops1 = kGlu ? a.experts2 : a.experts;
        for (std::uint32_t g = lane; g < groups64; g += kWidth) {
          const auto* const x4 = reinterpret_cast<const float4*>(xp + (g << 6U));
          const float sx0 = AffineSum32(x4);
          const float sx1 = AffineSum32(x4 + 8);
          const std::uint32_t ng = g + kWidth;
#pragma unroll
          for (std::uint32_t pair = 0U; pair < 2U; ++pair) {
            const std::uint32_t pn = n0 + (kGlu ? pair : (pair * 2U));
            const std::uint32_t o0 = (pn < a.outputs) ? pn : n0;
            const std::uint32_t o1 = kGlu ? o0 : ((pn + 1U < a.outputs) ? (pn + 1U) : n0);
            const std::uint32_t r0 = a.first + o0;
            const std::uint32_t r1 = kGlu ? (a.first2 + o0) : (a.first + o1);
            const Codes c0 = load_codes_fast(a.experts, r0, g);
            std::uint32_t sba0 = 0U, sbb0 = 0U;
            load_sb_fast(a.experts, r0, g, sba0, sbb0);
            const Codes c1 = load_codes_fast(ops1, r1, g);
            std::uint32_t sba1 = 0U, sbb1 = 0U;
            load_sb_fast(ops1, r1, g, sba1, sbb1);
            if (pair == 0U) {
              const std::uint32_t pn1 = n0 + (kGlu ? 1U : 2U);
              const std::uint32_t o2 = (pn1 < a.outputs) ? pn1 : n0;
              const std::uint32_t o3 = kGlu ? o2 : ((pn1 + 1U < a.outputs) ? (pn1 + 1U) : n0);
              prefetch_fast(a.experts, a.first + o2, g);
              prefetch_fast(ops1, kGlu ? (a.first2 + o2) : (a.first + o3), g);
            }
            if (ng < groups64) {
              prefetch_fast(a.experts, r0, ng);
              prefetch_fast(ops1, r1, ng);
            }
            const float q0a = AffineDot32Half<kBits>(c0, 0, x4);
            const float q1a = AffineDot32Half<kBits>(c1, 0, x4);
            const float q0b = AffineDot32Half<kBits>(c0, 1, x4 + 8);
            const float q1b = AffineDot32Half<kBits>(c1, 1, x4 + 8);
            if constexpr (kGrp32) {
              acc[pair * 2U] = fmaf(__uint_as_float(sba0 << 16U), q0a,
                                    fmaf(__uint_as_float(sbb0 << 16U), sx0, acc[pair * 2U]));
              acc[(pair * 2U) + 1U] =
                  fmaf(__uint_as_float(sba1 << 16U), q1a,
                       fmaf(__uint_as_float(sbb1 << 16U), sx0, acc[(pair * 2U) + 1U]));
              acc[pair * 2U] = fmaf(__uint_as_float(sba0 & ~0xFFFFU), q0b,
                                    fmaf(__uint_as_float(sbb0 & ~0xFFFFU), sx1, acc[pair * 2U]));
              acc[(pair * 2U) + 1U] =
                  fmaf(__uint_as_float(sba1 & ~0xFFFFU), q1b,
                       fmaf(__uint_as_float(sbb1 & ~0xFFFFU), sx1, acc[(pair * 2U) + 1U]));
            } else {
              acc[pair * 2U] =
                  fmaf(__uint_as_float(sba0 << 16U), q0a + q0b,
                       fmaf(__uint_as_float(sba0 & ~0xFFFFU), sx0 + sx1, acc[pair * 2U]));
              acc[(pair * 2U) + 1U] =
                  fmaf(__uint_as_float(sba1 << 16U), q1a + q1b,
                       fmaf(__uint_as_float(sba1 & ~0xFFFFU), sx0 + sx1, acc[(pair * 2U) + 1U]));
            }
          }
        }
      }
    }
    const std::uint32_t out_row = (lane == 0U && a.pair_out != nullptr)
                                      ? static_cast<std::uint32_t>(a.pair_out[begin])
                                      : begin;
    DecodePdlLc();
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[r] = reduce_sub(acc[r]);
    if (lane == 0U && out_row < a.y_rows) {
      const std::uint64_t y_base_off = static_cast<std::uint64_t>(out_row) * a.y_stride;
      if constexpr (kGlu) {
        a.y[y_base_off + n0] = GgmlFastSwiGlu(acc[0] * RowScale(a.experts[e], a.first + n0),
                                              acc[1] * RowScale(a.experts2[e], a.first2 + n0));
        if (n0 + 1U < a.outputs) {
          a.y[y_base_off + n0 + 1U] =
              GgmlFastSwiGlu(acc[2] * RowScale(a.experts[e], a.first + n0 + 1U),
                             acc[3] * RowScale(a.experts2[e], a.first2 + n0 + 1U));
        }
      } else {
        a.y[y_base_off + n0] = acc[0] * RowScale(a.experts[e], a.first + n0);
        if (n0 + 1U < a.outputs)
          a.y[y_base_off + n0 + 1U] = acc[1] * RowScale(a.experts[e], a.first + n0 + 1U);
        if (n0 + 2U < a.outputs)
          a.y[y_base_off + n0 + 2U] = acc[2] * RowScale(a.experts[e], a.first + n0 + 2U);
        if (n0 + 3U < a.outputs)
          a.y[y_base_off + n0 + 3U] = acc[3] * RowScale(a.experts[e], a.first + n0 + 3U);
      }
    }
    return;
  }

  if (all_aligned) {
    // Fast aligned multi-slot path: 2 rows x 2 slots at a time using
    // LoadAffine256NoAlloc + next-step L2 prefetch while preserving STACK:0
    // and 4 CTAs/SM.
    const Operand* const ops1 = kGlu ? a.experts2 : a.experts;
    for (std::uint32_t m = begin; m < end; m += 2U) {
      const std::int32_t pr0_raw = a.pair_rows[m];
      const bool valid0 = pr0_raw >= 0 && static_cast<std::uint32_t>(pr0_raw) < a.x_rows &&
                          (a.pair_out == nullptr || a.pair_out[m] >= 0);
      bool valid1 = false;
      std::int32_t pr1_raw = -1;
      if (m + 1U < end) {
        pr1_raw = a.pair_rows[m + 1U];
        valid1 = pr1_raw >= 0 && static_cast<std::uint32_t>(pr1_raw) < a.x_rows &&
                 (a.pair_out == nullptr || a.pair_out[m + 1U] >= 0);
      }
      if (!valid0 && !valid1) continue;
      const float* const xp0 =
          valid0 ? (a.x + (static_cast<std::uint64_t>(pr0_raw) * a.x_stride)) : a.x;
      const float* const xp1 =
          valid1 ? (a.x + (static_cast<std::uint64_t>(pr1_raw) * a.x_stride)) : xp0;

      for (std::uint32_t pair = 0U; pair < 2U; ++pair) {
        const std::uint32_t pn = n0 + (kGlu ? pair : (pair * 2U));
        if (pn >= a.outputs) break;
        const bool has1 = kGlu || (pn + 1U < a.outputs);
        const std::uint32_t row0 = a.first + pn;
        const std::uint32_t row1 = kGlu ? (a.first2 + pn) : (a.first + (has1 ? (pn + 1U) : pn));

        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
        if (lane < groups64) {
          for (std::uint32_t g = lane; g < groups64; g += kWidth) {
            const Codes c0 = load_codes_fast(a.experts, row0, g);
            std::uint32_t sba0 = 0U, sbb0 = 0U;
            load_sb_fast(a.experts, row0, g, sba0, sbb0);
            const Codes c1 = load_codes_fast(ops1, row1, g);
            std::uint32_t sba1 = 0U, sbb1 = 0U;
            load_sb_fast(ops1, row1, g, sba1, sbb1);
            const std::uint32_t ng = g + kWidth;
            if (ng < groups64) {
              prefetch_fast(a.experts, row0, ng);
              prefetch_fast(ops1, row1, ng);
            }
            const auto* const x4_0 = reinterpret_cast<const float4*>(xp0 + (g << 6U));
            const auto* const x4_1 = reinterpret_cast<const float4*>(xp1 + (g << 6U));
            if constexpr (kBits == 4) {
              if constexpr (kGrp32) {
                if (valid0) {
                  float sx0 = 0.0f, q00 = 0.0f, q10 = 0.0f;
#pragma unroll
                  for (int q = 0; q < 4; ++q) {
                    const float4 xa = x4_0[2 * q];
                    const float4 xb = x4_0[(2 * q) + 1];
                    sx0 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                    const std::uint32_t wq0 = (q == 0)   ? c0.v.lo.x
                                              : (q == 1) ? c0.v.lo.y
                                              : (q == 2) ? c0.v.lo.z
                                                         : c0.v.lo.w;
                    const std::uint32_t wq1 = (q == 0)   ? c1.v.lo.x
                                              : (q == 1) ? c1.v.lo.y
                                              : (q == 2) ? c1.v.lo.z
                                                         : c1.v.lo.w;
                    q00 += AffineDot8(wq0, xa, xb);
                    q10 += AffineDot8(wq1, xa, xb);
                  }
                  a00 = fmaf(__uint_as_float(sba0 << 16U), q00,
                             fmaf(__uint_as_float(sbb0 << 16U), sx0, a00));
                  a10 = fmaf(__uint_as_float(sba1 << 16U), q10,
                             fmaf(__uint_as_float(sbb1 << 16U), sx0, a10));
                  float sx1 = 0.0f, r00 = 0.0f, r10 = 0.0f;
#pragma unroll
                  for (int q = 0; q < 4; ++q) {
                    const float4 xa = x4_0[8 + (2 * q)];
                    const float4 xb = x4_0[8 + (2 * q) + 1];
                    sx1 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                    const std::uint32_t wq0 = (q == 0)   ? c0.v.hi.x
                                              : (q == 1) ? c0.v.hi.y
                                              : (q == 2) ? c0.v.hi.z
                                                         : c0.v.hi.w;
                    const std::uint32_t wq1 = (q == 0)   ? c1.v.hi.x
                                              : (q == 1) ? c1.v.hi.y
                                              : (q == 2) ? c1.v.hi.z
                                                         : c1.v.hi.w;
                    r00 += AffineDot8(wq0, xa, xb);
                    r10 += AffineDot8(wq1, xa, xb);
                  }
                  a00 = fmaf(__uint_as_float(sba0 & ~0xFFFFU), r00,
                             fmaf(__uint_as_float(sbb0 & ~0xFFFFU), sx1, a00));
                  a10 = fmaf(__uint_as_float(sba1 & ~0xFFFFU), r10,
                             fmaf(__uint_as_float(sbb1 & ~0xFFFFU), sx1, a10));
                }
                if (valid1) {
                  float sx0 = 0.0f, q01 = 0.0f, q11 = 0.0f;
#pragma unroll
                  for (int q = 0; q < 4; ++q) {
                    const float4 xa = x4_1[2 * q];
                    const float4 xb = x4_1[(2 * q) + 1];
                    sx0 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                    const std::uint32_t wq0 = (q == 0)   ? c0.v.lo.x
                                              : (q == 1) ? c0.v.lo.y
                                              : (q == 2) ? c0.v.lo.z
                                                         : c0.v.lo.w;
                    const std::uint32_t wq1 = (q == 0)   ? c1.v.lo.x
                                              : (q == 1) ? c1.v.lo.y
                                              : (q == 2) ? c1.v.lo.z
                                                         : c1.v.lo.w;
                    q01 += AffineDot8(wq0, xa, xb);
                    q11 += AffineDot8(wq1, xa, xb);
                  }
                  a01 = fmaf(__uint_as_float(sba0 << 16U), q01,
                             fmaf(__uint_as_float(sbb0 << 16U), sx0, a01));
                  a11 = fmaf(__uint_as_float(sba1 << 16U), q11,
                             fmaf(__uint_as_float(sbb1 << 16U), sx0, a11));
                  float sx1 = 0.0f, r01 = 0.0f, r11 = 0.0f;
#pragma unroll
                  for (int q = 0; q < 4; ++q) {
                    const float4 xa = x4_1[8 + (2 * q)];
                    const float4 xb = x4_1[8 + (2 * q) + 1];
                    sx1 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                    const std::uint32_t wq0 = (q == 0)   ? c0.v.hi.x
                                              : (q == 1) ? c0.v.hi.y
                                              : (q == 2) ? c0.v.hi.z
                                                         : c0.v.hi.w;
                    const std::uint32_t wq1 = (q == 0)   ? c1.v.hi.x
                                              : (q == 1) ? c1.v.hi.y
                                              : (q == 2) ? c1.v.hi.z
                                                         : c1.v.hi.w;
                    r01 += AffineDot8(wq0, xa, xb);
                    r11 += AffineDot8(wq1, xa, xb);
                  }
                  a01 = fmaf(__uint_as_float(sba0 & ~0xFFFFU), r01,
                             fmaf(__uint_as_float(sbb0 & ~0xFFFFU), sx1, a01));
                  a11 = fmaf(__uint_as_float(sba1 & ~0xFFFFU), r11,
                             fmaf(__uint_as_float(sbb1 & ~0xFFFFU), sx1, a11));
                }
              } else {
                if (valid0) {
                  float sx = 0.0f, q00 = 0.0f, q10 = 0.0f;
#pragma unroll
                  for (int q = 0; q < 8; ++q) {
                    const float4 xa = x4_0[2 * q];
                    const float4 xb = x4_0[(2 * q) + 1];
                    sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                    const std::uint32_t wq0 = (q == 0)   ? c0.v.lo.x
                                              : (q == 1) ? c0.v.lo.y
                                              : (q == 2) ? c0.v.lo.z
                                              : (q == 3) ? c0.v.lo.w
                                              : (q == 4) ? c0.v.hi.x
                                              : (q == 5) ? c0.v.hi.y
                                              : (q == 6) ? c0.v.hi.z
                                                         : c0.v.hi.w;
                    const std::uint32_t wq1 = (q == 0)   ? c1.v.lo.x
                                              : (q == 1) ? c1.v.lo.y
                                              : (q == 2) ? c1.v.lo.z
                                              : (q == 3) ? c1.v.lo.w
                                              : (q == 4) ? c1.v.hi.x
                                              : (q == 5) ? c1.v.hi.y
                                              : (q == 6) ? c1.v.hi.z
                                                         : c1.v.hi.w;
                    q00 += AffineDot8(wq0, xa, xb);
                    q10 += AffineDot8(wq1, xa, xb);
                  }
                  a00 = fmaf(__uint_as_float(sba0 << 16U), q00,
                             fmaf(__uint_as_float(sba0 & ~0xFFFFU), sx, a00));
                  a10 = fmaf(__uint_as_float(sba1 << 16U), q10,
                             fmaf(__uint_as_float(sba1 & ~0xFFFFU), sx, a10));
                }
                if (valid1) {
                  float sx = 0.0f, q01 = 0.0f, q11 = 0.0f;
#pragma unroll
                  for (int q = 0; q < 8; ++q) {
                    const float4 xa = x4_1[2 * q];
                    const float4 xb = x4_1[(2 * q) + 1];
                    sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                    const std::uint32_t wq0 = (q == 0)   ? c0.v.lo.x
                                              : (q == 1) ? c0.v.lo.y
                                              : (q == 2) ? c0.v.lo.z
                                              : (q == 3) ? c0.v.lo.w
                                              : (q == 4) ? c0.v.hi.x
                                              : (q == 5) ? c0.v.hi.y
                                              : (q == 6) ? c0.v.hi.z
                                                         : c0.v.hi.w;
                    const std::uint32_t wq1 = (q == 0)   ? c1.v.lo.x
                                              : (q == 1) ? c1.v.lo.y
                                              : (q == 2) ? c1.v.lo.z
                                              : (q == 3) ? c1.v.lo.w
                                              : (q == 4) ? c1.v.hi.x
                                              : (q == 5) ? c1.v.hi.y
                                              : (q == 6) ? c1.v.hi.z
                                                         : c1.v.hi.w;
                    q01 += AffineDot8(wq0, xa, xb);
                    q11 += AffineDot8(wq1, xa, xb);
                  }
                  a01 = fmaf(__uint_as_float(sba0 << 16U), q01,
                             fmaf(__uint_as_float(sba0 & ~0xFFFFU), sx, a01));
                  a11 = fmaf(__uint_as_float(sba1 << 16U), q11,
                             fmaf(__uint_as_float(sba1 & ~0xFFFFU), sx, a11));
                }
              }
            } else {
              if (valid0) {
                const float sx0 = AffineSum32(x4_0);
                const float q00 = AffineDot32Half<kBits>(c0, 0, x4_0);
                const float q10 = AffineDot32Half<kBits>(c1, 0, x4_0);
                const float sx1 = AffineSum32(x4_0 + 8);
                const float r00 = AffineDot32Half<kBits>(c0, 1, x4_0 + 8);
                const float r10 = AffineDot32Half<kBits>(c1, 1, x4_0 + 8);
                if constexpr (kGrp32) {
                  a00 = fmaf(__uint_as_float(sba0 << 16U), q00,
                             fmaf(__uint_as_float(sbb0 << 16U), sx0, a00));
                  a10 = fmaf(__uint_as_float(sba1 << 16U), q10,
                             fmaf(__uint_as_float(sbb1 << 16U), sx0, a10));
                  a00 = fmaf(__uint_as_float(sba0 & ~0xFFFFU), r00,
                             fmaf(__uint_as_float(sbb0 & ~0xFFFFU), sx1, a00));
                  a10 = fmaf(__uint_as_float(sba1 & ~0xFFFFU), r10,
                             fmaf(__uint_as_float(sbb1 & ~0xFFFFU), sx1, a10));
                } else {
                  a00 = fmaf(__uint_as_float(sba0 << 16U), q00 + r00,
                             fmaf(__uint_as_float(sba0 & ~0xFFFFU), sx0 + sx1, a00));
                  a10 = fmaf(__uint_as_float(sba1 << 16U), q10 + r10,
                             fmaf(__uint_as_float(sba1 & ~0xFFFFU), sx0 + sx1, a10));
                }
              }
              if (valid1) {
                const float sx0 = AffineSum32(x4_1);
                const float q01 = AffineDot32Half<kBits>(c0, 0, x4_1);
                const float q11 = AffineDot32Half<kBits>(c1, 0, x4_1);
                const float sx1 = AffineSum32(x4_1 + 8);
                const float r01 = AffineDot32Half<kBits>(c0, 1, x4_1 + 8);
                const float r11 = AffineDot32Half<kBits>(c1, 1, x4_1 + 8);
                if constexpr (kGrp32) {
                  a01 = fmaf(__uint_as_float(sba0 << 16U), q01,
                             fmaf(__uint_as_float(sbb0 << 16U), sx0, a01));
                  a11 = fmaf(__uint_as_float(sba1 << 16U), q11,
                             fmaf(__uint_as_float(sbb1 << 16U), sx0, a11));
                  a01 = fmaf(__uint_as_float(sba0 & ~0xFFFFU), r01,
                             fmaf(__uint_as_float(sbb0 & ~0xFFFFU), sx1, a01));
                  a11 = fmaf(__uint_as_float(sba1 & ~0xFFFFU), r11,
                             fmaf(__uint_as_float(sbb1 & ~0xFFFFU), sx1, a11));
                } else {
                  a01 = fmaf(__uint_as_float(sba0 << 16U), q01 + r01,
                             fmaf(__uint_as_float(sba0 & ~0xFFFFU), sx0 + sx1, a01));
                  a11 = fmaf(__uint_as_float(sba1 << 16U), q11 + r11,
                             fmaf(__uint_as_float(sba1 & ~0xFFFFU), sx0 + sx1, a11));
                }
              }
            }
          }
        }
        const float rscale0 = (lane == 0U) ? RowScale(a.experts[e], row0) : 1.0f;
        const float rscale1 = (lane == 0U) ? RowScale(ops1[e], row1) : 1.0f;
        if (valid0) {
          const float v0 = reduce_sub(a00) * rscale0;
          const float v1 = reduce_sub(a10) * rscale1;
          if (lane == 0U) {
            const std::uint32_t out_r =
                (a.pair_out != nullptr) ? static_cast<std::uint32_t>(a.pair_out[m]) : m;
            if (out_r < a.y_rows) {
              const std::uint64_t y_off = (static_cast<std::uint64_t>(out_r) * a.y_stride) + pn;
              if constexpr (kGlu) {
                a.y[y_off] = GgmlFastSwiGlu(v0, v1);
              } else {
                a.y[y_off] = v0;
                if (has1) a.y[y_off + 1U] = v1;
              }
            }
          }
        }
        if (valid1) {
          const float v0 = reduce_sub(a01) * rscale0;
          const float v1 = reduce_sub(a11) * rscale1;
          if (lane == 0U) {
            const std::uint32_t pm = m + 1U;
            const std::uint32_t out_r =
                (a.pair_out != nullptr) ? static_cast<std::uint32_t>(a.pair_out[pm]) : pm;
            if (out_r < a.y_rows) {
              const std::uint64_t y_off = (static_cast<std::uint64_t>(out_r) * a.y_stride) + pn;
              if constexpr (kGlu) {
                a.y[y_off] = GgmlFastSwiGlu(v0, v1);
              } else {
                a.y[y_off] = v0;
                if (has1) a.y[y_off + 1U] = v1;
              }
            }
          }
        }
      }
    }
    DecodePdlLc();
    return;
  }

  for (std::uint32_t m = begin; m < end; m += static_cast<std::uint32_t>(kMaxCols)) {
    std::int32_t pr_arr[kMaxCols];
    int active_cols = 0;
#pragma unroll
    for (int col = 0; col < kMaxCols; ++col) {
      pr_arr[col] = -1;
      const std::uint32_t pm = m + static_cast<std::uint32_t>(col);
      if (pm < end) {
        const std::int32_t pr = a.pair_rows[pm];
        if (pr >= 0 && static_cast<std::uint32_t>(pr) < a.x_rows) {
          if (a.pair_out == nullptr || a.pair_out[pm] >= 0) {
            pr_arr[col] = pr;
            ++active_cols;
          }
        }
      }
    }
    if (active_cols == 0) continue;

    for (std::uint32_t pair = 0U; pair < 2U; ++pair) {
      const std::uint32_t pn = n0 + (kGlu ? pair : (pair * 2U));
      if (pn >= a.outputs) break;
      const bool has1 = kGlu || (pn + 1U < a.outputs);
      const std::uint32_t row0 = a.first + pn;
      const std::uint32_t row1 = kGlu ? (a.first2 + pn) : (a.first + (has1 ? (pn + 1U) : pn));

      float acc0[kMaxCols];
      float acc1[kMaxCols];
#pragma unroll
      for (int col = 0; col < kMaxCols; ++col) {
        acc0[col] = 0.0f;
        acc1[col] = 0.0f;
      }

      const auto accum_row_slow = [&](const Operand* ops, std::uint32_t row,
                                      float (&acc)[kMaxCols]) {
        if (lane >= groups64) return;
        for (std::uint32_t g = lane; g < groups64; g += kWidth) {
          Codes c;
          std::uint32_t sba = 0U, sbb = 0U;
          load_row_slow(ops, row, g, c, sba, sbb);
#pragma unroll
          for (int col = 0; col < kMaxCols; ++col) {
            if (pr_arr[col] < 0) continue;
            const auto* const x4 = reinterpret_cast<const float4*>(
                a.x + (static_cast<std::uint64_t>(pr_arr[col]) * a.x_stride) + (g << 6U));
            if constexpr (kBits == 4) {
              if constexpr (kGrp32) {
                float sx0 = 0.0f, q0 = 0.0f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  const float4 xa = x4[2 * q];
                  const float4 xb = x4[(2 * q) + 1];
                  const std::uint32_t wq = (q == 0)   ? c.v.lo.x
                                           : (q == 1) ? c.v.lo.y
                                           : (q == 2) ? c.v.lo.z
                                                      : c.v.lo.w;
                  sx0 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                  q0 += AffineDot8(wq, xa, xb);
                }
                acc[col] = fmaf(__uint_as_float(sba << 16U), q0,
                                fmaf(__uint_as_float(sbb << 16U), sx0, acc[col]));
                float sx1 = 0.0f, r0 = 0.0f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  const float4 xa = x4[8 + (2 * q)];
                  const float4 xb = x4[8 + (2 * q) + 1];
                  const std::uint32_t wq = (q == 0)   ? c.v.hi.x
                                           : (q == 1) ? c.v.hi.y
                                           : (q == 2) ? c.v.hi.z
                                                      : c.v.hi.w;
                  sx1 += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                  r0 += AffineDot8(wq, xa, xb);
                }
                acc[col] = fmaf(__uint_as_float(sba & ~0xFFFFU), r0,
                                fmaf(__uint_as_float(sbb & ~0xFFFFU), sx1, acc[col]));
              } else {
                float sx = 0.0f, q0 = 0.0f;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                  const float4 xa = x4[2 * q];
                  const float4 xb = x4[(2 * q) + 1];
                  const std::uint32_t wq = (q == 0)   ? c.v.lo.x
                                           : (q == 1) ? c.v.lo.y
                                           : (q == 2) ? c.v.lo.z
                                           : (q == 3) ? c.v.lo.w
                                           : (q == 4) ? c.v.hi.x
                                           : (q == 5) ? c.v.hi.y
                                           : (q == 6) ? c.v.hi.z
                                                      : c.v.hi.w;
                  sx += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                  q0 += AffineDot8(wq, xa, xb);
                }
                acc[col] = fmaf(__uint_as_float(sba << 16U), q0,
                                fmaf(__uint_as_float(sba & ~0xFFFFU), sx, acc[col]));
              }
            } else {
              const float sx0 = AffineSum32(x4);
              const float q0 = AffineDot32Half<kBits>(c, 0, x4);
              const float sx1 = AffineSum32(x4 + 8);
              const float r0 = AffineDot32Half<kBits>(c, 1, x4 + 8);
              if constexpr (kGrp32) {
                acc[col] = fmaf(__uint_as_float(sba << 16U), q0,
                                fmaf(__uint_as_float(sbb << 16U), sx0, acc[col]));
                acc[col] = fmaf(__uint_as_float(sba & ~0xFFFFU), r0,
                                fmaf(__uint_as_float(sbb & ~0xFFFFU), sx1, acc[col]));
              } else {
                acc[col] = fmaf(__uint_as_float(sba << 16U), q0 + r0,
                                fmaf(__uint_as_float(sba & ~0xFFFFU), sx0 + sx1, acc[col]));
              }
            }
          }
        }
      };
      accum_row_slow(a.experts, row0, acc0);
      if (has1) {
        accum_row_slow(kGlu ? a.experts2 : a.experts, row1, acc1);
      }

      const float rscale0 = (lane == 0U) ? RowScale(a.experts[e], row0) : 1.0f;
      const float rscale1 =
          (lane == 0U) ? RowScale(kGlu ? a.experts2[e] : a.experts[e], row1) : 1.0f;
#pragma unroll
      for (int col = 0; col < kMaxCols; ++col) {
        if (pr_arr[col] < 0) continue;
        const float v0 = reduce_sub(acc0[col]) * rscale0;
        const float v1 = reduce_sub(acc1[col]) * rscale1;
        if (lane == 0U) {
          const std::uint32_t pm = m + static_cast<std::uint32_t>(col);
          const std::uint32_t out_r =
              (a.pair_out != nullptr) ? static_cast<std::uint32_t>(a.pair_out[pm]) : pm;
          if (out_r < a.y_rows) {
            const std::uint64_t y_off = (static_cast<std::uint64_t>(out_r) * a.y_stride) + pn;
            if constexpr (kGlu) {
              a.y[y_off] = GgmlFastSwiGlu(v0, v1);
            } else {
              a.y[y_off] = v0;
              if (has1) a.y[y_off + 1U] = v1;
            }
          }
        }
      }
    }
  }
  DecodePdlLc();
}

template <bool kGlu, int kBits>
bool LaunchAffineGroupedVectorBits(const Args& a, cudaStream_t s) {
  const bool bf16_bias =
      (a.w.scale_type & kAffineScaleElement) == 2U && (a.w.scale_type & kAffineZeroPoint) == 0U &&
      (a.w.group == 32U || a.w.group == 64U) &&
      (!kGlu || ((a.w2.scale_type & kAffineScaleElement) == 2U &&
                 (a.w2.scale_type & kAffineZeroPoint) == 0U && a.w2.group == a.w.group));
  if (bf16_bias) {
    constexpr std::uint32_t kOuts256 = kGlu ? 2U : 4U;
    const bool grp32 = (a.w.group == 32U);
    const std::uint32_t width = (a.w.k <= 512U) ? 8U : (a.w.k <= 1024U) ? 16U : 32U;
    const dim3 grid(Blocks(a.outputs, (kAfGVec256Threads / width) * kOuts256), a.experts_count);
    const auto run256 = [&]<bool kG32, int kMaxCols>() -> bool {
      if (width == 8U) {
        return AffineLaunch<kAfGVec256Threads>(
            AffineGroupedVector256Kernel<kGlu, kG32, 8U, kMaxCols, kBits>, grid, 0U, s, 1U, a);
      }
      if (width == 16U) {
        return AffineLaunch<kAfGVec256Threads>(
            AffineGroupedVector256Kernel<kGlu, kG32, 16U, kMaxCols, kBits>, grid, 0U, s, 1U, a);
      }
      return AffineLaunch<kAfGVec256Threads>(
          AffineGroupedVector256Kernel<kGlu, kG32, 32U, kMaxCols, kBits>, grid, 0U, s, 1U, a);
    };
    if (grp32) {
      if (a.rows <= 1U) return run256.template operator()<true, 1>();
      if (a.rows == 2U) return run256.template operator()<true, 2>();
      return run256.template operator()<true, 4>();
    }
    if (a.rows <= 1U) return run256.template operator()<false, 1>();
    if (a.rows == 2U) return run256.template operator()<false, 2>();
    return run256.template operator()<false, 4>();
  }
  constexpr std::uint32_t kOuts = kGlu ? 1U : 2U;
  const bool sub16 = (a.w.k < 1024U);
  const dim3 grid(Blocks(a.outputs, (kAfGVecThreads / (sub16 ? 16U : 32U)) * kOuts),
                  a.experts_count);
  const auto run = [&]<int kMaxCols>() -> bool {
    if (sub16) {
      return AffineLaunch<kAfGVecThreads>(AffineGroupedVectorKernel<kGlu, true, kMaxCols, kBits>,
                                          grid, 0U, s, 1U, a);
    }
    return AffineLaunch<kAfGVecThreads>(AffineGroupedVectorKernel<kGlu, false, kMaxCols, kBits>,
                                        grid, 0U, s, 1U, a);
  };
  if (a.rows <= 1U) return run.template operator()<1>();
  if (a.rows == 2U) return run.template operator()<2>();
  return run.template operator()<4>();
}

template <bool kGlu>
bool LaunchAffineGroupedVector(const Args& a, cudaStream_t s) {
  if (a.x == nullptr || (reinterpret_cast<std::uintptr_t>(a.x) & 15U) != 0U ||
      (a.x_stride & 3U) != 0U) {
    return false;
  }
  if constexpr (kGlu) {
    if (a.w2.bits != a.w.bits) return false;
  }
  switch (a.w.bits) {
    case 4U:
      return LaunchAffineGroupedVectorBits<kGlu, 4>(a, s);
    case 5U:
      return LaunchAffineGroupedVectorBits<kGlu, 5>(a, s);
    case 6U:
      return LaunchAffineGroupedVectorBits<kGlu, 6>(a, s);
    case 8U:
      return LaunchAffineGroupedVectorBits<kGlu, 8>(a, s);
    default:
      return false;
  }
}

Status LaunchAffineGrouped(const Args& a, Stream stream) {
  const bool bf16_in = a.x_bf16 != nullptr;
  const bool bf16_out = a.y_bf16 != nullptr;
  if (bf16_in || bf16_out) {
    if (a.tile_rows != 64 || !AffineGroupedPipeFits(a.w)) {
      return std::unexpected(
          "grouped: BF16 input/output requires 4/5/6/8-bit bias-mode BF16 affine at 64-row tiles");
    }
    auto* const s = static_cast<cudaStream_t>(stream);
    bool launched = false;
    if (bf16_in && bf16_out) {
      launched = LaunchAffineGroupedPipeInst<false, true, true>(a, s);
    } else if (bf16_in) {
      launched = LaunchAffineGroupedPipeInst<false, true, false>(a, s);
    } else {
      launched = LaunchAffineGroupedPipeInst<false, false, true>(a, s);
    }
    if (!launched) {
      return std::unexpected("grouped: device lacks required shared memory for BF16 affine pipe");
    }
    return Launched("llmp.decode.grouped");
  }
  if ((a.w.scale_type & kAffineF16Tiles) != 0) return LaunchGrouped<AffineSplitF16>(a, stream);
  if (a.rows >= 1 && a.rows <= 4 && !a.grouped_vector &&
      a.rows <= GroupedVectorRowsOf<AffineSplit>(a.w.k) && AffineGroupedVectorFits(a.w)) {
    if (LaunchAffineGroupedVector<false>(a, static_cast<cudaStream_t>(stream))) {
      return Launched("llmp.decode.grouped");
    }
  }
  if (a.tile_rows == 64 &&
      !(a.rows >= 1 && a.rows <= 4 &&
        (a.grouped_vector || a.rows <= GroupedVectorRowsOf<AffineSplit>(a.w.k))) &&
      PipeTaken(a.tile_form, true, VectorOutsDevice()) && AffineGroupedPipeFits(a.w)) {
    if (LaunchAffineGroupedPipeInst<false, false, false>(a, static_cast<cudaStream_t>(stream))) {
      return Launched("llmp.decode.grouped");
    }
  }
  return LaunchGrouped<AffineSplit>(a, stream);
}
Status LaunchAffineGroupedGlu(const Args& a, Stream stream) {
  const bool bf16_in = a.x_bf16 != nullptr;
  const bool bf16_out = a.y_bf16 != nullptr;
  if (bf16_in || bf16_out) {
    if (a.tile_rows != 64 || a.experts2 == nullptr || a.glu != 0 || !AffineGroupedPipeFits(a.w) ||
        !AffineGroupedPipeFits(a.w2) || a.w2.bits != a.w.bits || a.w2.group != a.w.group ||
        a.w2.k != a.w.k) {
      return std::unexpected(
          "grouped glu: BF16 input/output requires 4/5/6/8-bit bias-mode BF16 affine SwiGLU at "
          "64-row tiles");
    }
    auto* const s = static_cast<cudaStream_t>(stream);
    bool launched = false;
    if (bf16_in && bf16_out) {
      launched = LaunchAffineGroupedPipeInst<true, true, true>(a, s);
    } else if (bf16_in) {
      launched = LaunchAffineGroupedPipeInst<true, true, false>(a, s);
    } else {
      launched = LaunchAffineGroupedPipeInst<true, false, true>(a, s);
    }
    if (!launched) {
      return std::unexpected(
          "grouped glu: device lacks required shared memory for BF16 affine pipe");
    }
    return Launched("llmp.decode.grouped_glu");
  }
  if ((a.w.scale_type & kAffineF16Tiles) != 0) return LaunchGroupedGlu<AffineSplitF16>(a, stream);
  if (a.rows >= 1 && a.rows <= 4 && a.experts2 != nullptr && a.glu == 0 && !a.grouped_vector &&
      a.rows <= GroupedVectorRowsOf<AffineSplit>(a.w.k) && AffineGroupedVectorFits(a.w) &&
      AffineGroupedVectorFits(a.w2) && a.w2.bits == a.w.bits) {
    if (LaunchAffineGroupedVector<true>(a, static_cast<cudaStream_t>(stream))) {
      return Launched("llmp.decode.grouped_glu");
    }
  }
  if (a.rows >= 1 && a.rows <= 4 && a.experts2 != nullptr && a.glu == 0 &&
      (a.grouped_vector || a.rows <= GroupedVectorRowsOf<AffineSplit>(a.w.k))) {
    return LaunchGroupedGlu<AffineSplit>(a, stream);
  }
  if (a.tile_rows == 64 && a.experts2 != nullptr && a.glu == 0 && AffineGroupedPipeFits(a.w) &&
      AffineGroupedPipeFits(a.w2) && a.w2.bits == a.w.bits && a.w2.group == a.w.group &&
      a.w2.k == a.w.k) {
    if (LaunchAffineGroupedPipeInst<true, false, false>(a, static_cast<cudaStream_t>(stream))) {
      return Launched("llmp.decode.grouped_glu");
    }
  }
  return LaunchGroupedGlu<AffineSplit>(a, stream);
}

Status LaunchAffineGroupedCombine(const Args& a, Stream stream) {
  if (a.tile_rows != 64 || !AffineGroupedPipeFits(a.w) || a.y == nullptr || a.y_bf16 != nullptr ||
      a.combine_used == 0 || a.combine_weights == nullptr) {
    return std::unexpected(
        "grouped combine: requires 4/5/6/8-bit bias-mode affine at 64-row tiles");
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  const std::uint64_t total_elems = static_cast<std::uint64_t>(a.y_rows) * a.outputs;
  if (a.combine_shared != nullptr) {
    const std::uint64_t total4 = (total_elems + 3ULL) / 4ULL;
    constexpr std::uint32_t kInitThreads = 256U;
    const std::uint32_t blocks =
        static_cast<std::uint32_t>((total4 + kInitThreads - 1ULL) / kInitThreads);
    if (blocks > 0U) {
      AffineMoeCombineInitKernel<<<blocks, kInitThreads, 0, s>>>(
          a.combine_shared, a.combine_shared_gate, a.y, a.outputs, a.y_stride, total_elems);
    }
  } else {
    const cudaError_t err =
        (a.y_stride == a.outputs)
            ? cudaMemsetAsync(a.y, 0, total_elems * sizeof(float), s)
            : cudaMemset2DAsync(a.y, static_cast<std::size_t>(a.y_stride) * sizeof(float), 0,
                                static_cast<std::size_t>(a.outputs) * sizeof(float), a.y_rows, s);
    if (err != cudaSuccess) {
      return std::unexpected(
          std::format("grouped combine: cudaMemsetAsync failed: {}", cudaGetErrorString(err)));
    }
  }
  const bool bf16_in = a.x_bf16 != nullptr;
  const bool launched = bf16_in ? LaunchAffineGroupedPipeInst<false, true, false, true>(a, s)
                                : LaunchAffineGroupedPipeInst<false, false, false, true>(a, s);
  if (!launched) {
    return std::unexpected("grouped combine: device lacks required shared memory for affine pipe");
  }
  return Launched("llmp.decode.grouped_combine");
}

}  // namespace

bool AffineGroupedPipeFits(const Operand& w) {
  return (w.bits == 4 || w.bits == 5 || w.bits == 6 || w.bits == 8) &&
         (w.scale_type & kAffineZeroPoint) == 0 && (w.scale_type & kAffineF16Tiles) == 0 &&
         (w.scale_type & kAffineFractionalOffset) == 0 &&
         (w.group == 32U || (w.group >= affine_common::kAfPipeBK && (w.group % affine_common::kAfPipeBK) == 0U)) &&
         (w.k % affine_common::kAfPipeBK) == 0;
}

Status LaunchAffineGroupedVector(const Args& a, bool glu, Stream stream) {
  if (!affine_common::AffineGroupedVectorFits(a.w) || a.outputs == 0U || a.experts == nullptr ||
      a.experts_count == 0U) {
    return std::unexpected("grouped vector: unsupported affine weight or empty geometry");
  }
  if (glu && (a.glu != 0U || !affine_common::AffineGroupedVectorFits(a.w2) || a.w2.bits != a.w.bits ||
              a.experts2 == nullptr || a.w2.k != a.w.k)) {
    return std::unexpected("grouped vector glu: unsupported up weight");
  }
  auto* const s = static_cast<cudaStream_t>(stream);
  const bool ok =
      glu ? LaunchAffineGroupedVector<true>(a, s) : LaunchAffineGroupedVector<false>(a, s);
  if (!ok) return std::unexpected("grouped vector: launch failed");
  return Launched(glu ? "llmp.decode.grouped_glu" : "llmp.decode.grouped");
}

namespace affine_dispatch {

bool TryLaunchAffineBiasVector(const Args& a, bool glu, Stream stream) {
  return glu ? llmp::kernels::decode::TryLaunchAffineBiasVector<true>(a, stream)
             : llmp::kernels::decode::TryLaunchAffineBiasVector<false>(a, stream);
}
Status LaunchAffineGrouped(const Args& a, Stream stream) {
  return llmp::kernels::decode::LaunchAffineGrouped(a, stream);
}
Status LaunchAffineGroupedGlu(const Args& a, Stream stream) {
  return llmp::kernels::decode::LaunchAffineGroupedGlu(a, stream);
}
Status LaunchAffineGroupedCombine(const Args& a, Stream stream) {
  return llmp::kernels::decode::LaunchAffineGroupedCombine(a, stream);
}

}  // namespace affine_dispatch
}  // namespace llmp::kernels::decode
