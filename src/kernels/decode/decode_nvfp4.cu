// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Every template over NVFP4's decoders: split, CUTLASS's scale atoms,
// row-interleaved and GGML's blocks, plus a 64x128x64 cp.async + direct-to-MMA
// grouped prefill pipe for W4A16 split and scale-atom NVFP4 experts.

#include <cstring>

#include "kernels/decode/decoders.cuh"
#include "kernels/decode/launch.h"
#include "kernels/decode/templates.cuh"

namespace llmp::kernels::decode {
namespace {

inline constexpr int kNvPipeBM = 64;
inline constexpr int kNvPipeBN = 128;
inline constexpr int kNvPipeBK = 64;
inline constexpr int kNvPipeThreads = 256;
inline constexpr int kNvPipeAStride = kNvPipeBK + 8;  // 72 BF16s (144 B): ldmatrix conflict-free
inline constexpr int kNvPipeCodeStride = 48;          // 32 B codes + 16 B pad: 16 B aligned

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
__device__ __forceinline__ std::uint32_t Nvfp4DecodePairBf16(std::uint32_t byte_val,
                                                             __half2 s_h2) {
  const float2 f = __half22float2(__hmul2(precision::E2m1x2(byte_val), s_h2));
  return PackBf16x2(f.x, f.y);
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
__device__ __forceinline__ std::uint32_t Nvfp4DecodePairBf16(std::uint32_t byte_val, float s) {
  return PackBf16x2(E2m1(byte_val & 15U) * s, E2m1(byte_val >> 4U) * s);
}
#endif

template <bool kAtoms, bool kBf16In = false, bool kBf16Out = false>
__global__ void __launch_bounds__(kNvPipeThreads) Nvfp4GroupedPipeKernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ __align__(16) __nv_bfloat16 as[2][kNvPipeBM][kNvPipeAStride];
  __shared__ __align__(16) std::uint8_t b_codes[2][kNvPipeBN][kNvPipeCodeStride];
  __shared__ __align__(16) std::uint32_t b_scales[2][kNvPipeBN];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t n0 = blockIdx.x * kNvPipeBN;
  const std::uint32_t e = blockIdx.z;
  const std::int32_t lo = __ldg(a.offsets + e);
  const std::int32_t hi = __ldg(a.offsets + e + 1);
  const std::uint32_t begin = lo < 0 ? 0U : min(static_cast<std::uint32_t>(lo), a.pairs);
  const std::uint32_t end =
      hi < 0 ? begin : max(begin, min(static_cast<std::uint32_t>(hi), a.pairs));
  if (begin + (blockIdx.y * kNvPipeBM) >= end) return;
  const Operand w = a.experts[e];
  if (w.k != a.w.k || w.rows != a.w.rows) return;

  const std::uint32_t steps = w.k / kNvPipeBK;
  const std::uint32_t k_blocks = w.k / kNvfp4Block;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wn = tid >> 5U;  // 8 warps along N (16 outputs/warp)
  const std::uint32_t g = lane >> 2U;
  const std::uint32_t q = lane & 3U;

  // B loader mapping: 2 threads per weight row, each loading 16 bytes (32 4-bit codes).
  const std::uint32_t br = tid >> 1U;
  const std::uint32_t half = tid & 1U;
  const std::uint32_t bn = n0 + br;
  const bool b_live = bn < a.outputs;
  const std::uint32_t b_row = a.first + (b_live ? bn : 0U);
  const std::uint8_t* const b_data_base =
      w.data + (static_cast<std::uint64_t>(b_row) * w.row_bytes) + (half * 16U);
  const bool b_aligned16 =
      ((reinterpret_cast<std::uintptr_t>(w.data) & 15U) == 0U) && ((w.row_bytes & 15U) == 0U);

  const std::uint32_t a_ld = (lane & 15U) * kNvPipeAStride + ((lane >> 4U) * 8U);
  const std::uint32_t row_b0 = (wn * 16U) + g;
  const std::uint32_t row_b1 = row_b0 + 8U;

  const std::uint32_t acol = (tid & 15U) * 4U;
  const std::uint32_t arow0 = tid >> 4U;

  for (std::uint32_t m0 = begin + (blockIdx.y * kNvPipeBM); m0 < end; m0 += gridDim.y * kNvPipeBM) {
    const float* xrow_f32[4];
    const __nv_bfloat16* xrow_bf16[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      xrow_f32[i] = nullptr;
      xrow_bf16[i] = nullptr;
      const std::uint32_t m = m0 + arow0 + (static_cast<std::uint32_t>(i) * 16U);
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

    float4 av[4];
    uint2 av_bf16[4];
    std::uint32_t sc_word = 0U;
    uint2 b_fallback[2];

    auto issue_loads = [&](std::uint32_t st, int stage) {
      const std::uint32_t k0 = st * kNvPipeBK;
      std::uint8_t* const b_dst = &b_codes[stage][br][half * 16U];
      if (b_live) {
        const std::uint8_t* const b_src = b_data_base + (st * 32U);
        if (b_aligned16) {
          NvCpAsync16(b_dst, b_src);
        } else {
          b_fallback[0] = __ldg(reinterpret_cast<const uint2*>(b_src));
          b_fallback[1] = __ldg(reinterpret_cast<const uint2*>(b_src + 8U));
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if constexpr (kBf16In) {
          av_bf16[i] = (xrow_bf16[i] != nullptr)
                           ? __ldg(reinterpret_cast<const uint2*>(xrow_bf16[i] + k0 + acol))
                           : make_uint2(0U, 0U);
        } else {
          av[i] = (xrow_f32[i] != nullptr)
                      ? __ldg(reinterpret_cast<const float4*>(xrow_f32[i] + k0 + acol))
                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
      if (half == 0U && b_live) {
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
      NvCpAsyncCommit();
    };

    auto commit_stage = [&](int stage) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const std::uint32_t r = arow0 + (static_cast<std::uint32_t>(i) * 16U);
        if constexpr (kBf16In) {
          *reinterpret_cast<uint2*>(&as[stage][r][acol]) = av_bf16[i];
        } else {
          *reinterpret_cast<uint2*>(&as[stage][r][acol]) =
              make_uint2(PackBf16x2(av[i].x, av[i].y), PackBf16x2(av[i].z, av[i].w));
        }
      }
      std::uint8_t* const b_dst = &b_codes[stage][br][half * 16U];
      if (!b_live) {
        *reinterpret_cast<uint4*>(b_dst) = make_uint4(0U, 0U, 0U, 0U);
      } else if (!b_aligned16) {
        *reinterpret_cast<uint2*>(b_dst) = b_fallback[0];
        *reinterpret_cast<uint2*>(b_dst + 8U) = b_fallback[1];
      }
      if (half == 0U) {
        b_scales[stage][br] = b_live ? sc_word : 0U;
      }
    };

    float c[4][2][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int l = 0; l < 4; ++l) c[mt][nt][l] = 0.0f;

    issue_loads(0, 0);
    commit_stage(0);
    NvCpAsyncWait<0>();
    __syncthreads();

    for (std::uint32_t st = 0; st < steps; ++st) {
      const int cur = static_cast<int>(st & 1U);
      const int nxt = cur ^ 1;
      if (st + 1U < steps) issue_loads(st + 1U, nxt);

      const std::uint32_t sc0 = b_scales[cur][row_b0];
      const std::uint32_t sc1 = b_scales[cur][row_b1];
      const std::uint8_t* const bc0 = b_codes[cur][row_b0];
      const std::uint8_t* const bc1 = b_codes[cur][row_b1];
#if defined(LLMP_PRECISION_E2M1_CVT)
      __half2 s0_all[4];
      __half2 s1_all[4];
      UnpackUe4m3x4Half2(sc0, s0_all);
      UnpackUe4m3x4Half2(sc1, s1_all);
#endif
      const std::uint32_t q_shift = q * 8U;

#pragma unroll
      for (int kk = 0; kk < kNvPipeBK; kk += 16) {
        const int sb_idx = kk >> 4;
#if defined(LLMP_PRECISION_E2M1_CVT)
        const __half2 s0 = s0_all[sb_idx];
        const __half2 s1 = s1_all[sb_idx];
#else
        const float s0 = Ue4m3((sc0 >> (sb_idx * 8)) & 0xFFU);
        const float s1 = Ue4m3((sc1 >> (sb_idx * 8)) & 0xFFU);
#endif
        const int boff = kk >> 1;
        const uint2 w0 = *reinterpret_cast<const uint2*>(bc0 + boff);
        const uint2 w1 = *reinterpret_cast<const uint2*>(bc1 + boff);
        const std::uint32_t b0_0 = Nvfp4DecodePairBf16((w0.x >> q_shift) & 0xFFU, s0);
        const std::uint32_t b1_0 = Nvfp4DecodePairBf16((w0.y >> q_shift) & 0xFFU, s0);
        const std::uint32_t b0_1 = Nvfp4DecodePairBf16((w1.x >> q_shift) & 0xFFU, s1);
        const std::uint32_t b1_1 = Nvfp4DecodePairBf16((w1.y >> q_shift) & 0xFFU, s1);

        std::uint32_t af[2][4];
        LdMatrix4(af[0], &as[cur][0][0] + a_ld + kk);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          if (mt + 1 < 4) {
            LdMatrix4(af[(mt + 1) & 1],
                      &as[cur][0][0] + a_ld + ((mt + 1) * 16 * kNvPipeAStride) + kk);
          }
          Mma<__nv_bfloat16>(c[mt][0], af[mt & 1], b0_0, b1_0);
          Mma<__nv_bfloat16>(c[mt][1], af[mt & 1], b0_1, b1_1);
        }
      }

      if (st + 1U < steps) {
        commit_stage(nxt);
        NvCpAsyncWait<0>();
      }
      __syncthreads();
    }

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
        auto* const dst =
            static_cast<__nv_bfloat16*>(a.y_bf16) + (static_cast<std::uint64_t>(out) * a.y_stride) +
            n;
        if ((n + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 3U) == 0U)) {
          *reinterpret_cast<std::uint32_t*>(dst) = PackBf16x2(v0, v1);
        } else {
          dst[0] = __float2bfloat16_rn(v0);
          if (n + 1U < a.outputs) dst[1] = __float2bfloat16_rn(v1);
        }
      } else {
        float* const dst = a.y + (static_cast<std::uint64_t>(out) * a.y_stride) + n;
        if ((n + 1U < a.outputs) && ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U)) {
          *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
        } else {
          dst[0] = v0;
          if (n + 1U < a.outputs) dst[1] = v1;
        }
      }
    };

    const std::uint32_t col0 = (wn * 16U) + (q * 2U);
    const std::uint32_t col1 = col0 + 8U;
    const std::uint32_t n_0 = n0 + col0;
    const std::uint32_t n_1 = n0 + col1;
    const float rs00 = (n_0 < a.outputs) ? RowScale(w, a.first + n_0) : 1.0f;
    const float rs01 = (n_0 + 1U < a.outputs) ? RowScale(w, a.first + n_0 + 1U) : 1.0f;
    const float rs10 = (n_1 < a.outputs) ? RowScale(w, a.first + n_1) : 1.0f;
    const float rs11 = (n_1 + 1U < a.outputs) ? RowScale(w, a.first + n_1 + 1U) : 1.0f;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      const std::uint32_t r = (static_cast<std::uint32_t>(mt) * 16U) + g;
      const std::int64_t out0 = out_row(r);
      const std::int64_t out1 = out_row(r + 8U);
      store_pair(out0, col0, c[mt][0][0] * rs00, c[mt][0][1] * rs01);
      store_pair(out1, col0, c[mt][0][2] * rs00, c[mt][0][3] * rs01);
      store_pair(out0, col1, c[mt][1][0] * rs10, c[mt][1][1] * rs11);
      store_pair(out1, col1, c[mt][1][2] * rs10, c[mt][1][3] * rs11);
    }
  }
#else
  (void)a;
#endif
}

template <class D>
Status LaunchNvfp4Grouped(const Args& a, Stream stream) {
  const bool bf16_in = a.x_bf16 != nullptr;
  const bool bf16_out = a.y_bf16 != nullptr;
  constexpr bool kAtoms = std::is_same_v<D, Nvfp4Atoms>;
  if (bf16_in || bf16_out) {
    if (a.tile_rows != 64 || (a.w.k % kNvPipeBK) != 0) {
      return std::unexpected(
          "grouped: BF16 input/output on nvfp4 requires 64-row tiles and K % 64 == 0");
    }
    const dim3 grid(Blocks(a.outputs, kNvPipeBN), GroupedPipeSplit(a.pairs, a.experts_count),
                    a.experts_count);
    auto* const s = static_cast<cudaStream_t>(stream);
    if (bf16_in && bf16_out) {
      Nvfp4GroupedPipeKernel<kAtoms, true, true><<<grid, kNvPipeThreads, 0, s>>>(a);
    } else if (bf16_in) {
      Nvfp4GroupedPipeKernel<kAtoms, true, false><<<grid, kNvPipeThreads, 0, s>>>(a);
    } else {
      Nvfp4GroupedPipeKernel<kAtoms, false, true><<<grid, kNvPipeThreads, 0, s>>>(a);
    }
    return Launched("llmp.decode.grouped");
  }
  if (a.tile_rows == 64 && (a.w.k % kNvPipeBK) == 0 &&
      !(a.rows >= 1 && a.rows <= 4 &&
        (a.grouped_vector || (a.rows <= GroupedVectorRowsOf<D>(a.w.k) && VectorOutsDevice()))) &&
      PipeTaken(a.tile_form, true, VectorOutsDevice())) {
    Nvfp4GroupedPipeKernel<kAtoms, false, false>
        <<<dim3(Blocks(a.outputs, kNvPipeBN), GroupedPipeSplit(a.pairs, a.experts_count),
                a.experts_count),
           kNvPipeThreads, 0, static_cast<cudaStream_t>(stream)>>>(a);
    return Launched("llmp.decode.grouped");
  }
  return LaunchGrouped<D>(a, stream);
}

constexpr DecoderKernels Nvfp4SplitKernels() {
  DecoderKernels k = KernelsOf<Nvfp4Split>();
  k.by_template[static_cast<int>(Template::kGrouped)] = &LaunchNvfp4Grouped<Nvfp4Split>;
  return k;
}

constexpr DecoderKernels Nvfp4AtomsKernels() {
  DecoderKernels k = KernelsOf<Nvfp4Atoms>();
  k.by_template[static_cast<int>(Template::kGrouped)] = &LaunchNvfp4Grouped<Nvfp4Atoms>;
  return k;
}

constexpr DecoderKernels kSplit = Nvfp4SplitKernels();
constexpr DecoderKernels kAtoms = Nvfp4AtomsKernels();
constexpr DecoderKernels kInterleaved = KernelsOf<Nvfp4Interleaved>();
constexpr DecoderKernels kGgmlBlocks = KernelsOf<Nvfp4GgmlBlocks>();

}  // namespace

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
