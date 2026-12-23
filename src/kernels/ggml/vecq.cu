// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// llmp.vecq (llmp_ops.h): the quantized vector products over Q8_1
// activations that every GGML-encoded family's decode uses (dense rows,
// routed experts, grouped matrices, with or without a GLU), and llmp.q8_1,
// the activations' quantization they read. None reproduces GGML's
// arithmetic bit for bit (the owner's policy, 2026-09-28: speed first,
// correctness judged coarsely against llama.cpp); each is deterministic (no
// atomics, fixed summation orders), so a model's own runs, swaps and
// restores still repeat bit for bit.
//
// llmp.vecq's body is GGML's MMVQ loop (mmvq.cu at llama.cpp b29c606e2,
// MIT): the same per-block vec_dot_*_q8_1 functions over Q8_1 activations,
// each thread striding the row's blocks, a shared-memory reduction over
// the warps and a warp reduction. What differs is what a block reads once:
// all of a chunk's tokens for a dense row, and for routed experts one
// block per distinct (expert, row block) of the chunk, which computes every
// token that selected the expert. A token's partial sums are the same
// whatever other tokens share the read.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/ggml_support.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/vecq.h"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

namespace llmp::kernels::ggml {
namespace {

// ---------------------------------------------------------------- vecq

using VecDot = float (*)(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                         const int& kbx, const int& iqs);

constexpr __device__ VecDot DotOf(ggml_type type) {
  switch (type) {
    case GGML_TYPE_Q4_0:
      return vec_dot_q4_0_q8_1;
    case GGML_TYPE_Q4_1:
      return vec_dot_q4_1_q8_1;
    case GGML_TYPE_Q5_0:
      return vec_dot_q5_0_q8_1;
    case GGML_TYPE_Q5_1:
      return vec_dot_q5_1_q8_1;
    case GGML_TYPE_Q8_0:
      return vec_dot_q8_0_q8_1;
    case GGML_TYPE_Q2_K:
      return vec_dot_q2_K_q8_1;
    case GGML_TYPE_IQ2_XXS:
      return vec_dot_iq2_xxs_q8_1;
    case GGML_TYPE_MXFP4:
      return vec_dot_mxfp4_q8_1;
    case GGML_TYPE_Q4_K:
      return vec_dot_q4_K_q8_1;
    case GGML_TYPE_Q5_K:
      return vec_dot_q5_K_q8_1;
    case GGML_TYPE_Q6_K:
      return vec_dot_q6_K_q8_1;
    case GGML_TYPE_IQ2_XS:
      return vec_dot_iq2_xs_q8_1;
    case GGML_TYPE_IQ3_XXS:
      return vec_dot_iq3_xxs_q8_1;
    // The community GGUFs' low-bit types (the generic per-token path).
    case GGML_TYPE_Q3_K:
      return vec_dot_q3_K_q8_1;
    case GGML_TYPE_IQ2_S:
      return vec_dot_iq2_s_q8_1;
    case GGML_TYPE_IQ3_S:
      return vec_dot_iq3_s_q8_1;
    case GGML_TYPE_IQ4_NL:
      return vec_dot_iq4_nl_q8_1;
    case GGML_TYPE_IQ4_XS:
      return vec_dot_iq4_xs_q8_1;
    default:
      return nullptr;
  }
}

constexpr __host__ __device__ int VdrOf(ggml_type type) {
  switch (type) {
    case GGML_TYPE_Q4_0:
      return VDR_Q4_0_Q8_1_MMVQ;
    case GGML_TYPE_Q4_1:
      return VDR_Q4_1_Q8_1_MMVQ;
    case GGML_TYPE_Q5_0:
      return VDR_Q5_0_Q8_1_MMVQ;
    case GGML_TYPE_Q5_1:
      return VDR_Q5_1_Q8_1_MMVQ;
    case GGML_TYPE_Q8_0:
      return VDR_Q8_0_Q8_1_MMVQ;
    case GGML_TYPE_Q2_K:
      return VDR_Q2_K_Q8_1_MMVQ;
    case GGML_TYPE_IQ2_XXS:
      return VDR_IQ2_XXS_Q8_1_MMVQ;
    case GGML_TYPE_MXFP4:
      return VDR_MXFP4_Q8_1_MMVQ;
    case GGML_TYPE_Q4_K:
      return VDR_Q4_K_Q8_1_MMVQ;
    case GGML_TYPE_Q5_K:
      return VDR_Q5_K_Q8_1_MMVQ;
    case GGML_TYPE_Q6_K:
      return VDR_Q6_K_Q8_1_MMVQ;
    case GGML_TYPE_IQ2_XS:
      return VDR_IQ2_XS_Q8_1_MMVQ;
    case GGML_TYPE_IQ3_XXS:
      return VDR_IQ3_XXS_Q8_1_MMVQ;
    case GGML_TYPE_Q3_K:
      return VDR_Q3_K_Q8_1_MMVQ;
    case GGML_TYPE_IQ2_S:
      return VDR_IQ2_S_Q8_1_MMVQ;
    case GGML_TYPE_IQ3_S:
      return VDR_IQ3_S_Q8_1_MMVQ;
    case GGML_TYPE_IQ4_NL:
      return VDR_IQ4_NL_Q8_1_MMVQ;
    case GGML_TYPE_IQ4_XS:
      return VDR_IQ4_XS_Q8_1_MMVQ;
    default:
      return 1;
  }
}

constexpr int kMaxPairs = 256;  // CheckVecQ: used · tokens <= 256

// The types GGML's MMVQ prefetches into L2 on the GB10 (the pinned mmvq.cu's
// mmvq_should_prefetch, of the types here: all but IQ1_M, which llmp.vecq
// does not compute). Upstream prefetches only when built for the DGX Spark
// (its measured gain on every type listed; on higher-bandwidth parts the
// extra requests cost more than they save). Every image here carries both
// forms; the host picks the prefetching one (kPrefetch) for a device of the
// measured profile (Prefetching: IntegratedBlockScaledDevice, where memory
// bandwidth decides and integrated memory is the queried fact that separates
// it).
[[maybe_unused]] constexpr __host__ __device__ bool Prefetches(ggml_type type) {
  switch (type) {
    case GGML_TYPE_Q4_0:
    case GGML_TYPE_Q5_0:
    case GGML_TYPE_Q8_0:
    case GGML_TYPE_MXFP4:
    case GGML_TYPE_Q2_K:
    case GGML_TYPE_IQ2_XXS:
    case GGML_TYPE_IQ2_XS:
    case GGML_TYPE_IQ2_S:
    case GGML_TYPE_IQ3_XXS:
    case GGML_TYPE_IQ3_S:
    case GGML_TYPE_Q3_K:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
    case GGML_TYPE_IQ4_NL:
    case GGML_TYPE_IQ4_XS:
      return true;
    default:
      return false;
  }
}
[[maybe_unused]] constexpr __device__ bool ShortWarpPrefetch(ggml_type type) {
  return type == GGML_TYPE_Q2_K || type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
         type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S;
}
// Whether this launch takes the prefetching kernels (kPrefetch).
bool Prefetching() { return internal::IntegratedBlockScaledDevice(ggml_cuda_get_device()); }
// The weights' first blocks fetched into L2 before the dependency wait:
// only where programmatic dependent launch exists (upstream's Hopper-and-
// newer condition), since without it the kernel before has already drained.
constexpr __device__ bool PrefetchesBeforeWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
  return true;
#else
  return false;
#endif
}

__device__ __forceinline__ float Glu(int glu, float gate, float up, float limit) {
  if (glu == static_cast<int>(VecQGlu::kGeGlu)) {
    return ggml_cuda_op_gelu_single(gate) * up;
  }
  const bool oai = glu == static_cast<int>(VecQGlu::kSwiGluOai);
  if (oai || glu == static_cast<int>(VecQGlu::kSwigluClamp)) {
    gate = fminf(gate, limit);
    up = fmaxf(fminf(up, limit), -limit);
  }
  const float act = gate / (1.0f + expf(-(oai ? 1.702f : 1.0f) * gate));
  return act * (oai ? (up + 1.0f) : up);
}

// Cold-weight streaming loads for large single-use matrices (> 4 MiB, e.g.
// 262K-vocab lm_head): on Blackwell (sm_120+), use L1 cache-streaming (.cs)
// with L2::evict_first policy so streaming the lm_head does not flush resident
// layer weights and KV cache out of L2 between autoregressive draft passes.
__device__ __forceinline__ std::uint64_t MakeL2EvictFirstPolicy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL
  std::uint64_t policy = 0ULL;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
  return policy;
#else
  return 0ULL;
#endif
}

__device__ __forceinline__ std::uint16_t LoadU16Cold(const void* ptr, std::uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL
  std::uint16_t val = 0U;
  asm volatile("ld.global.cs.L2::cache_hint.u16 %0, [%1], %2;\n"
               : "=h"(val)
               : "l"(ptr), "l"(policy));
  return val;
#else
  (void)policy;
  return *static_cast<const std::uint16_t*>(ptr);
#endif
}

__device__ __forceinline__ int LoadIntB2Cold(const void* x, int i32, std::uint64_t policy) {
  const auto* x16 = static_cast<const std::uint16_t*>(x) + (2 * i32);
  const std::uint32_t lo = LoadU16Cold(x16 + 0, policy);
  const std::uint32_t hi = LoadU16Cold(x16 + 1, policy);
  return static_cast<int>(lo | (hi << 16U));
}

__device__ __forceinline__ half LoadHalfCold(const half* ptr, std::uint64_t policy) {
  const std::uint16_t bits = LoadU16Cold(ptr, policy);
  half h;
  memcpy(&h, &bits, sizeof(h));
  return h;
}

__device__ __forceinline__ std::int8_t LoadS8Cold(const std::int8_t* ptr, std::uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL
  std::uint32_t val = 0U;
  asm volatile("ld.global.cs.L2::cache_hint.s8 %0, [%1], %2;\n"
               : "=r"(val)
               : "l"(ptr), "l"(policy));
  return static_cast<std::int8_t>(val);
#else
  (void)policy;
  return *ptr;
#endif
}

// The live tokens' (m of P) dot products over one weight block, row i of
// `acc`: GGML's vec_dot_*_q8_1 of (kbx, kqs) for each token, the weights
// loaded and decoded once for IQ2_XS, IQ3_XXS, Q8_0, MXFP4, Q4_K, Q5_K,
// Q6_K and the legacy Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL formats; each token's
// arithmetic is the single-token function's.
template <ggml_type type, int P, int R, bool kColdWeights = false>
__device__ __forceinline__ void DotMulti(const void* vx, const block_q8_1* const (&y)[P], int kby,
                                         int kbx, int kqs, int m, float (&acc)[P][R], int i,
                                         std::uint64_t l2_policy = 0ULL) {
  if constexpr (type == GGML_TYPE_IQ2_XS) {
    const block_iq2_xs* bq2 = static_cast<const block_iq2_xs*>(vx) + kbx;
    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, kqs + 0), get_int_b2(bq2->qs, kqs + 1));
    const auto* q2 = reinterpret_cast<const std::uint16_t*>(&q2_packed);
    const int ls0 = bq2->scales[kqs / 2] & 0x0F;
    const int ls1 = bq2->scales[kqs / 2] >> 4;
    int gl[4];
    int gh[4];
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
      const uint2 grid_pos = (reinterpret_cast<const uint2*>(iq2xs_grid))[q2[l0 / 2] & 0x1FF];
      const std::uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
      const int signs0 = __vcmpne4(signs & 0x08040201, 0);
      gl[l0 / 2] = __vsub4(grid_pos.x ^ signs0, signs0);
      const int signs1 = __vcmpne4(signs & 0x80402010, 0);
      gh[l0 / 2] = __vsub4(grid_pos.y ^ signs1, signs1);
    }
    const float dw = __half2float(bq2->d);
#pragma unroll
    for (int j = 0; j < P; ++j) {
      if (P <= 4 || j < m) {
        const block_q8_1* b8 = &y[j][kby] + (kqs / 2);
        int sumi0 = 0;
        int sumi1 = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
          const int u0 = get_int_b4(b8->qs, l0 + 0);
          const int u1 = get_int_b4(b8->qs, l0 + 1);
          if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(gl[l0 / 2], u0, sumi0);
            sumi0 = ggml_cuda_dp4a(gh[l0 / 2], u1, sumi0);
          } else {
            sumi1 = ggml_cuda_dp4a(gl[l0 / 2], u0, sumi1);
            sumi1 = ggml_cuda_dp4a(gh[l0 / 2], u1, sumi1);
          }
        }
        const int sumi = ((sumi0 * ls0) + (sumi1 * ls1) + ((sumi0 + sumi1) / 2)) / 4;
        const float d = dw * __low2float(b8->ds);
        acc[j][i] += d * static_cast<float>(sumi);
      }
    }
  } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
    const block_iq3_xxs* bq3 = static_cast<const block_iq3_xxs*>(vx) + kbx;
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, kqs), get_int_b2(bq3->qs, kqs + 1));
    const auto* q3 = reinterpret_cast<const std::uint8_t*>(&q3_packed);
    const std::uint32_t aux32 = get_int_b2(bq3->qs, (QK_K / 16) + (kqs / 2));
    int gl[4];
    int gh[4];
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
      const int2 grid_pos = make_int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
      const std::uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
      const int signs0 = __vcmpne4(signs & 0x08040201, 0);
      gl[l0 / 2] = __vsub4(grid_pos.x ^ signs0, signs0);
      const int signs1 = __vcmpne4(signs & 0x80402010, 0);
      gh[l0 / 2] = __vsub4(grid_pos.y ^ signs1, signs1);
    }
    const int ls = static_cast<int>(aux32 >> 28);
    const float dw = __half2float(bq3->d);
#pragma unroll
    for (int j = 0; j < P; ++j) {
      if (P <= 4 || j < m) {
        const block_q8_1* b8 = &y[j][kby] + (kqs / 2);
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
          sumi = ggml_cuda_dp4a(gl[l0 / 2], get_int_b4(b8->qs, l0 + 0), sumi);
          sumi = ggml_cuda_dp4a(gh[l0 / 2], get_int_b4(b8->qs, l0 + 1), sumi);
        }
        sumi = ((ls * sumi) + (sumi / 2)) / 2;
        const float d = dw * __low2float(b8->ds);
        acc[j][i] += d * static_cast<float>(sumi);
      }
    }
  } else if constexpr (type == GGML_TYPE_IQ2_S) {
    const block_iq2_s* bq2 = static_cast<const block_iq2_s*>(vx) + kbx;
    const int qs_packed = get_int_b2(bq2->qs, kqs / 2);
    const auto* qs = reinterpret_cast<const std::uint8_t*>(&qs_packed);
    const int qh = bq2->qh[kqs / 2];
    const int signs_packed_32 = get_int_b2(bq2->qs, (QK_K / 32) + (kqs / 2));
    const auto* signs_packed_8 = reinterpret_cast<const std::uint8_t*>(&signs_packed_32);
    const int ls0 = bq2->scales[kqs / 2] & 0x0F;
    const int ls1 = bq2->scales[kqs / 2] >> 4;
    const float dw = __half2float(bq2->d);
    int gl[4];
    int gh[4];
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
      const int* grid_pos =
          reinterpret_cast<const int*>(iq2s_grid + (qs[l0 / 2] | (((qh >> l0) & 0x03) << 8)));
      const int signs0 = __vcmpne4(
          ((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21),
          0x00000000);
      const int signs1 = __vcmpne4(
          ((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17),
          0x00000000);
      gl[l0 / 2] = __vsub4(grid_pos[0] ^ signs0, signs0);
      gh[l0 / 2] = __vsub4(grid_pos[1] ^ signs1, signs1);
    }
#pragma unroll
    for (int j = 0; j < P; ++j) {
      if (P <= 4 || j < m) {
        const block_q8_1* b8 = &y[j][kby] + (kqs / 2);
        int sumi0 = 0;
        int sumi1 = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
          const int u0 = get_int_b4(b8->qs, l0 + 0);
          const int u1 = get_int_b4(b8->qs, l0 + 1);
          if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(gl[l0 / 2], u0, sumi0);
            sumi0 = ggml_cuda_dp4a(gh[l0 / 2], u1, sumi0);
          } else {
            sumi1 = ggml_cuda_dp4a(gl[l0 / 2], u0, sumi1);
            sumi1 = ggml_cuda_dp4a(gh[l0 / 2], u1, sumi1);
          }
        }
        const int sumi = ((sumi0 * ls0) + (sumi1 * ls1) + ((sumi0 + sumi1) / 2)) / 4;
        const float d = dw * __low2float(b8->ds);
        acc[j][i] += d * static_cast<float>(sumi);
      }
    }
  } else if constexpr (type == GGML_TYPE_IQ3_S) {
    const block_iq3_s* bq3 = static_cast<const block_iq3_s*>(vx) + kbx;
    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, kqs + 0), get_int_b2(bq3->qs, kqs + 1));
    const auto* qs = reinterpret_cast<const std::uint8_t*>(&qs_packed);
    const int qh = bq3->qh[kqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, kqs / 2);
    const auto* signs_packed_8 = reinterpret_cast<const std::uint8_t*>(&signs_packed_32);
    const int ls = 1 + (2 * ((bq3->scales[kqs / 4] >> ((kqs << 1) & 0x04)) & 0x0F));
    const float dw = __half2float(bq3->d);
    int gl[4];
    int gh[4];
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
      const int2 grid_pos = make_int2(iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                      iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
      const int signs0 = __vcmpne4(
          ((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21),
          0x00000000);
      const int signs1 = __vcmpne4(
          ((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17),
          0x00000000);
      gl[l0 / 2] = __vsub4(grid_pos.x ^ signs0, signs0);
      gh[l0 / 2] = __vsub4(grid_pos.y ^ signs1, signs1);
    }
#pragma unroll
    for (int j = 0; j < P; ++j) {
      if (P <= 4 || j < m) {
        const block_q8_1* b8 = &y[j][kby] + (kqs / 2);
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
          sumi = ggml_cuda_dp4a(gl[l0 / 2], get_int_b4(b8->qs, l0 + 0), sumi);
          sumi = ggml_cuda_dp4a(gh[l0 / 2], get_int_b4(b8->qs, l0 + 1), sumi);
        }
        sumi *= ls;
        const float d = dw * __low2float(b8->ds);
        acc[j][i] += d * static_cast<float>(sumi);
      }
    }
  } else if constexpr (type == GGML_TYPE_Q4_0) {
    // GGML's original helper arithmetic; only weight loads move outside
    // the token loop. Each column keeps its own activation sums/scales.
    const auto* b = static_cast<const block_q4_0*>(vx) + kbx;
    int v[VDR_Q4_0_Q8_1_MMVQ];
#pragma unroll
    for (int l = 0; l < VDR_Q4_0_Q8_1_MMVQ; ++l) {
      v[l] = get_int_b2(b->qs, kqs + l);
    }
    const auto scale = b->d;
#pragma unroll
    for (int j = 0; j < P; ++j) {
      if (P <= 4 || j < m) {
        const auto* b8 = &y[j][kby];
        int u[2 * VDR_Q4_0_Q8_1_MMVQ];
#pragma unroll
        for (int l = 0; l < VDR_Q4_0_Q8_1_MMVQ; ++l) {
          u[2 * l] = get_int_b4(b8->qs, kqs + l);
          u[2 * l + 1] = get_int_b4(b8->qs, kqs + l + QI4_0);
        }
        acc[j][i] += vec_dot_q4_0_q8_1_impl<VDR_Q4_0_Q8_1_MMVQ>(v, u, scale, b8->ds);
      }
    }
  } else if constexpr (type == GGML_TYPE_Q4_1) {
    // GGML's original helper arithmetic; only weight loads move outside
    // the token loop. Each column keeps its own activation sums/scales.
    const auto* b = static_cast<const block_q4_1*>(vx) + kbx;
    int v[VDR_Q4_1_Q8_1_MMVQ];
#pragma unroll
    for (int l = 0; l < VDR_Q4_1_Q8_1_MMVQ; ++l) {
      v[l] = get_int_b4(b->qs, kqs + l);
    }
    const auto scale = b->dm;
#pragma unroll
    for (int j = 0; j < P; ++j) {
      if (P <= 4 || j < m) {
        const auto* b8 = &y[j][kby];
        int u[2 * VDR_Q4_1_Q8_1_MMVQ];
#pragma unroll
        for (int l = 0; l < VDR_Q4_1_Q8_1_MMVQ; ++l) {
          u[2 * l] = get_int_b4(b8->qs, kqs + l);
          u[2 * l + 1] = get_int_b4(b8->qs, kqs + l + QI4_1);
        }
        acc[j][i] += vec_dot_q4_1_q8_1_impl<VDR_Q4_1_Q8_1_MMVQ>(v, u, scale, b8->ds);
      }
    }
  } else if constexpr (type == GGML_TYPE_Q5_0) {
    // GGML's original helper arithmetic; only weight loads move outside
    // the token loop. Each column keeps its own activation sums/scales.
    const auto* b = static_cast<const block_q5_0*>(vx) + kbx;
    int vl[VDR_Q5_0_Q8_1_MMVQ];
    int vh[VDR_Q5_0_Q8_1_MMVQ];
#pragma unroll
    for (int l = 0; l < VDR_Q5_0_Q8_1_MMVQ; ++l) {
      vl[l] = get_int_b2(b->qs, kqs + l);
      vh[l] = get_int_b2(b->qh, 0) >> (4 * (kqs + l));
    }
    const auto scale = b->d;
#pragma unroll
    for (int j = 0; j < P; ++j) {
      if (P <= 4 || j < m) {
        const auto* b8 = &y[j][kby];
        int u[2 * VDR_Q5_0_Q8_1_MMVQ];
#pragma unroll
        for (int l = 0; l < VDR_Q5_0_Q8_1_MMVQ; ++l) {
          u[2 * l] = get_int_b4(b8->qs, kqs + l);
          u[2 * l + 1] = get_int_b4(b8->qs, kqs + l + QI5_0);
        }
        acc[j][i] += vec_dot_q5_0_q8_1_impl<VDR_Q5_0_Q8_1_MMVQ>(vl, vh, u, scale, b8->ds);
      }
    }
  } else if constexpr (type == GGML_TYPE_Q5_1) {
    // GGML's original helper arithmetic; weight loads and 5-bit unpacking move
    // outside the token loop so P=4 passes decode each weight block once into
    // registers (bit-exact with vec_dot_q5_1_q8_1).
    const auto* b = static_cast<const block_q5_1*>(vx) + kbx;
    const int qh = get_int_b4(b->qh, 0);
    int vi0[VDR_Q5_1_Q8_1_MMVQ];
    int vi1[VDR_Q5_1_Q8_1_MMVQ];
#pragma unroll
    for (int l = 0; l < VDR_Q5_1_Q8_1_MMVQ; ++l) {
      const int vl = get_int_b4(b->qs, kqs + l);
      const int vh = qh >> (4 * (kqs + l));
      const int vh0 = vh & 0x0F;
      const int vh1 = (vh >> 16) & 0x0F;
      int v0 = (vl >> 0) & 0x0F0F0F0F;
      v0 |= ((vh0 >> 0) & 1) << 4;
      v0 |= ((vh0 >> 1) & 1) << 12;
      v0 |= ((vh0 >> 2) & 1) << 20;
      v0 |= ((vh0 >> 3) & 1) << 28;
      vi0[l] = v0;

      int v1 = (vl >> 4) & 0x0F0F0F0F;
      v1 |= ((vh1 >> 0) & 1) << 4;
      v1 |= ((vh1 >> 1) & 1) << 12;
      v1 |= ((vh1 >> 2) & 1) << 20;
      v1 |= ((vh1 >> 3) & 1) << 28;
      vi1[l] = v1;
    }
    const half2 dm = b->dm;
#pragma unroll
    for (int j = 0; j < P; ++j) {
      if (P <= 4 || j < m) {
        const auto* b8 = &y[j][kby];
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < VDR_Q5_1_Q8_1_MMVQ; ++l) {
          sumi = ggml_cuda_dp4a(vi0[l], get_int_b4(b8->qs, kqs + l), sumi);
          sumi = ggml_cuda_dp4a(vi1[l], get_int_b4(b8->qs, kqs + l + QI5_1), sumi);
        }
#ifdef FAST_FP16_AVAILABLE
        const float2 tmp = __half22float2(__hmul2(dm, b8->ds));
        const float d5d8 = tmp.x;
        const float m5s8 = tmp.y;
#else
        const float2 dmf = __half22float2(dm);
        const float2 ds8f = __half22float2(b8->ds);
        const float d5d8 = dmf.x * ds8f.x;
        const float m5s8 = dmf.y * ds8f.y;
#endif
        acc[j][i] += (static_cast<float>(sumi) * d5d8) + (m5s8 / (QI5_1 / VDR_Q5_1_Q8_1_MMVQ));
      }
    }
  } else if constexpr (type == GGML_TYPE_IQ4_NL) {
    const auto* b = static_cast<const block_iq4_nl*>(vx) + kbx;
    int2 v[VDR_IQ4_NL_Q8_1_MMVQ];
#pragma unroll
    for (int l = 0; l < VDR_IQ4_NL_Q8_1_MMVQ; ++l) {
      v[l] = get_int_from_table_16(get_int_b2(b->qs, kqs + l), kvalues_iq4nl);
    }
    const float dw = __half2float(b->d);
#pragma unroll
    for (int j = 0; j < P; ++j) {
      if (P <= 4 || j < m) {
        const auto* b8 = &y[j][kby];
        const int* q8 = reinterpret_cast<const int*>(b8->qs) + kqs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < VDR_IQ4_NL_Q8_1_MMVQ; ++l) {
          sumi = ggml_cuda_dp4a(v[l].x, q8[l], sumi);
          sumi = ggml_cuda_dp4a(v[l].y, q8[l + 4], sumi);
        }
        const float d = dw * __low2float(b8->ds);
        acc[j][i] += d * static_cast<float>(sumi);
      }
    }
  } else if constexpr (type == GGML_TYPE_Q8_0) {
    const block_q8_0* bq8_0 = static_cast<const block_q8_0*>(vx) + kbx;
    int v[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
    for (int l = 0; l < VDR_Q8_0_Q8_1_MMVQ; ++l) {
      if constexpr (kColdWeights) {
        v[l] = LoadIntB2Cold(bq8_0->qs, kqs + l, l2_policy);
      } else {
        v[l] = get_int_b2(bq8_0->qs, kqs + l);
      }
    }
    const float d8_0 =
        kColdWeights ? __half2float(LoadHalfCold(&bq8_0->d, l2_policy)) : float(bq8_0->d);
#pragma unroll
    for (int j = 0; j < P; ++j) {
      if (P <= 4 || j < m) {
        const block_q8_1* b8 = &y[j][kby];
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < VDR_Q8_0_Q8_1_MMVQ; ++l) {
          sumi = ggml_cuda_dp4a(v[l], get_int_b4(b8->qs, kqs + l), sumi);
        }
        const float d8_1 = __low2half(b8->ds);
        acc[j][i] += d8_0 * d8_1 * static_cast<float>(sumi);
      }
    }
  } else if constexpr (type == GGML_TYPE_MXFP4) {
    const block_mxfp4* bq4 = static_cast<const block_mxfp4*>(vx) + kbx;
    const auto* p8 = reinterpret_cast<const std::uint8_t*>(bq4->qs) + (4 * kqs);
    const auto addr = reinterpret_cast<std::uintptr_t>(p8);
    int q4_0 = 0;
    int q4_1 = 0;
    if ((addr & 3U) == 0U) {
      const auto* i32 = reinterpret_cast<const int*>(p8);
      q4_0 = i32[0];
      q4_1 = i32[1];
    } else if (kqs == 0 && (addr & 3U) == 1U) {
      // p8 - 1 == &bq4->e (offset 0 of this 17-byte block_mxfp4); u32[0..2]
      // reads bytes 0..11 strictly within [*bq4].
      const auto* u32 = reinterpret_cast<const std::uint32_t*>(addr & ~std::uintptr_t{3});
      const std::uint32_t w0 = u32[0];
      const std::uint32_t w1 = u32[1];
      const std::uint32_t w2 = u32[2];
      q4_0 = static_cast<int>(__funnelshift_r(w0, w1, 8U));
      q4_1 = static_cast<int>(__funnelshift_r(w1, w2, 8U));
    } else {
      q4_0 = get_int_b1(bq4->qs, kqs + 0);
      q4_1 = get_int_b1(bq4->qs, kqs + 1);
    }
    int2 v[VDR_MXFP4_Q8_1_MMVQ];
    v[0] = get_int_from_table_16(q4_0, kvalues_mxfp4);
    v[1] = get_int_from_table_16(q4_1, kvalues_mxfp4);
    const float e = ggml_cuda_e8m0_to_fp32(bq4->e) * 0.5f;
#pragma unroll
    for (int j = 0; j < P; ++j) {
      if (P <= 4 || j < m) {
        const block_q8_1* b8 = &y[j][kby];
        const int* q8 = reinterpret_cast<const int*>(b8->qs) + kqs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < VDR_MXFP4_Q8_1_MMVQ; ++l) {
          sumi = ggml_cuda_dp4a(v[l].x, q8[l + 0], sumi);
          sumi = ggml_cuda_dp4a(v[l].y, q8[l + 4], sumi);
        }
        const float d = e * __low2float(b8->ds);
        acc[j][i] += d * static_cast<float>(sumi);
      }
    }
  } else if constexpr (type == GGML_TYPE_Q4_K) {
    const auto* bq4_K = static_cast<const block_q4_K*>(vx) + kbx;
    const int bq8_offset = QR4_K * ((kqs / 2) / (QI8_1 / 2));
    const int* q4 =
        reinterpret_cast<const int*>(bq4_K->qs + (16 * bq8_offset) + (4 * ((kqs / 2) % 4)));
    int v[2];
    v[0] = q4[0];
    v[1] = q4[4];
    const auto* scales = reinterpret_cast<const std::uint16_t*>(bq4_K->scales);
    const int j_idx = bq8_offset / 2;
    const int jm = j_idx & 1;
    const std::uint32_t s0 = scales[jm + 0];
    const std::uint32_t s2 = scales[jm + 2];
    const std::uint32_t s4 = scales[jm + 4];
    const std::uint32_t hi = static_cast<std::uint32_t>(-static_cast<std::int32_t>(j_idx >= 2));
    std::uint16_t aux[2];
    aux[0] = static_cast<std::uint16_t>(((s0 & 0x3f3fU) & ~hi) |
                                        ((((s4 >> 0U) & 0x0f0fU) | ((s0 & 0xc0c0U) >> 2U)) & hi));
    aux[1] = static_cast<std::uint16_t>(((s2 & 0x3f3fU) & ~hi) |
                                        ((((s4 >> 4U) & 0x0f0fU) | ((s2 & 0xc0c0U) >> 2U)) & hi));
    const auto* sc = reinterpret_cast<const std::uint8_t*>(aux);
    const std::uint8_t* mins = sc + 2;
    const half2 dm = bq4_K->dm;
#pragma unroll
    for (int j = 0; j < P; ++j) {
      if (P <= 4 || j < m) {
        int u[2 * QR4_K];
        float d8[QR4_K];
#pragma unroll
        for (int ii = 0; ii < QR4_K; ++ii) {
          const block_q8_1* bq8i = &y[j][kby] + bq8_offset + ii;
          d8[ii] = __low2float(bq8i->ds);
          const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((kqs / 2) % 4);
          u[(2 * ii) + 0] = q8[0];
          u[(2 * ii) + 1] = q8[4];
        }
        acc[j][i] += vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, mins, dm, d8);
      }
    }
  } else if constexpr (type == GGML_TYPE_Q5_K) {
    const auto* bq5_K = static_cast<const block_q5_K*>(vx) + kbx;
    const int bq8_offset = QR5_K * ((kqs / 2) / (QI8_1 / 2));
    const int* ql =
        reinterpret_cast<const int*>(bq5_K->qs + (16 * bq8_offset) + (4 * ((kqs / 2) % 4)));
    const int* qh = reinterpret_cast<const int*>(bq5_K->qh + (4 * ((kqs / 2) % 4)));
    int vl[2];
    int vh[2];
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;
    const auto* scales = reinterpret_cast<const std::uint16_t*>(bq5_K->scales);
    const int j_idx = bq8_offset / 2;
    const int jm = j_idx & 1;
    const std::uint32_t s0 = scales[jm + 0];
    const std::uint32_t s2 = scales[jm + 2];
    const std::uint32_t s4 = scales[jm + 4];
    const std::uint32_t hi = static_cast<std::uint32_t>(-static_cast<std::int32_t>(j_idx >= 2));
    std::uint16_t aux[2];
    aux[0] = static_cast<std::uint16_t>(((s0 & 0x3f3fU) & ~hi) |
                                        ((((s4 >> 0U) & 0x0f0fU) | ((s0 & 0xc0c0U) >> 2U)) & hi));
    aux[1] = static_cast<std::uint16_t>(((s2 & 0x3f3fU) & ~hi) |
                                        ((((s4 >> 4U) & 0x0f0fU) | ((s2 & 0xc0c0U) >> 2U)) & hi));
    const auto* sc = reinterpret_cast<const std::uint8_t*>(aux);
    const std::uint8_t* mins = sc + 2;
    const half2 dm = bq5_K->dm;
#pragma unroll
    for (int j = 0; j < P; ++j) {
      if (P <= 4 || j < m) {
        int u[2 * QR5_K];
        float d8[QR5_K];
#pragma unroll
        for (int ii = 0; ii < QR5_K; ++ii) {
          const block_q8_1* bq8i = &y[j][kby] + bq8_offset + ii;
          d8[ii] = __low2float(bq8i->ds);
          const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((kqs / 2) % 4);
          u[(2 * ii) + 0] = q8[0];
          u[(2 * ii) + 1] = q8[4];
        }
        acc[j][i] += vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, u, sc, mins, dm, d8);
      }
    }
  } else if constexpr (type == GGML_TYPE_Q6_K) {
    const auto* bq6_K = static_cast<const block_q6_K*>(vx) + kbx;
    const int bq8_offset = (2 * QR6_K * (kqs / (QI6_K / 2))) + ((kqs % (QI6_K / 2)) / (QI6_K / 4));
    const int scale_offset =
        ((QI6_K / 4) * (kqs / (QI6_K / 2))) + ((kqs % (QI6_K / 2)) / (QI6_K / 8));
    const int vh_shift = 2 * ((kqs % (QI6_K / 2)) / (QI6_K / 4));
    int vl[VDR_Q6_K_Q8_1_MMVQ];
    int vh[VDR_Q6_K_Q8_1_MMVQ];
#pragma unroll
    for (int l = 0; l < VDR_Q6_K_Q8_1_MMVQ; ++l) {
      const int qh_idx = ((QI6_K / 4) * (kqs / (QI6_K / 2))) + (kqs % (QI6_K / 4)) + l;
      if constexpr (kColdWeights) {
        vl[l] = LoadIntB2Cold(bq6_K->ql, kqs + l, l2_policy);
        vh[l] = LoadIntB2Cold(bq6_K->qh, qh_idx, l2_policy) >> vh_shift;
      } else {
        vl[l] = get_int_b2(bq6_K->ql, kqs + l);
        vh[l] = get_int_b2(bq6_K->qh, qh_idx) >> vh_shift;
      }
    }
    std::int8_t scales_cold[5];
    if constexpr (kColdWeights) {
      scales_cold[0] = LoadS8Cold(bq6_K->scales + scale_offset, l2_policy);
      scales_cold[4] = LoadS8Cold(bq6_K->scales + scale_offset + 4, l2_policy);
    }
    const std::int8_t* scales = kColdWeights ? scales_cold : (bq6_K->scales + scale_offset);
    const float d6 = __half2float(kColdWeights ? LoadHalfCold(&bq6_K->d, l2_policy) : bq6_K->d);
#pragma unroll
    for (int j = 0; j < P; ++j) {
      if (P <= 4 || j < m) {
        int u[VDR_Q6_K_Q8_1_MMVQ * QR6_K];
        float d8[QR6_K];
#pragma unroll
        for (int ii = 0; ii < QR6_K; ++ii) {
#pragma unroll
          for (int l = 0; l < VDR_Q6_K_Q8_1_MMVQ; ++l) {
            u[(VDR_Q6_K_Q8_1_MMVQ * ii) + l] =
                get_int_b4((&y[j][kby])[bq8_offset + (2 * ii)].qs, (kqs % QI8_1) + l);
          }
          d8[ii] = __low2float((&y[j][kby])[bq8_offset + (2 * ii)].ds);
        }
        acc[j][i] += vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, d6, d8);
      }
    }
  } else if constexpr (type == GGML_TYPE_Q2_K) {
    const auto* bq2_K = static_cast<const block_q2_K*>(vx) + kbx;
    const int bq8_offset = QR2_K * (kqs / QI8_1);
    const int iqs8 = kqs % QI8_1;
    int v[VDR_Q2_K_Q8_1_MMVQ];
#pragma unroll
    for (int l = 0; l < VDR_Q2_K_Q8_1_MMVQ; ++l) {
      v[l] = get_int_b4(bq2_K->qs, kqs + l);
    }
    const int sc_shift = 8 * (iqs8 / (QI8_1 / 2));
    int scales[2];
    scales[0] = get_int_b4(bq2_K->scales, 2 * (kqs / QI8_1) + 0) >> sc_shift;
    scales[1] = get_int_b4(bq2_K->scales, 2 * (kqs / QI8_1) + 1) >> sc_shift;
    const float2 dm2f = __half22float2(bq2_K->dm);
    if constexpr (P == 1) {
      float sumf_d = 0.0f;
      float sumf_m = 0.0f;
#pragma unroll
      for (int ii = 0; ii < QR2_K; ++ii) {
        const int sc = scales[ii / 2] >> (16 * (ii % 2));
        const block_q8_1* b8 = &y[0][kby] + bq8_offset + ii;
        int sumi_d = 0;
        int sumi_m = 0;
#pragma unroll
        for (int l = 0; l < VDR_Q2_K_Q8_1_MMVQ; ++l) {
          const int vi = (v[l] >> (2 * ii)) & 0x03030303;
          const int u = get_int_b4(b8->qs, iqs8 + l);
          sumi_d = ggml_cuda_dp4a(vi, u, sumi_d);
          sumi_m = ggml_cuda_dp4a(0x01010101, u, sumi_m);
        }
        const float d8 = __low2float(b8->ds);
        sumf_d += d8 * (sumi_d * (sc & 0xF));
        sumf_m += d8 * (sumi_m * ((sc >> 4) & 0xF));
      }
      acc[0][i] += (dm2f.x * sumf_d) - (dm2f.y * sumf_m);
    } else {
      int vi[QR2_K][VDR_Q2_K_Q8_1_MMVQ];
      int sc_d[QR2_K];
      int sc_m[QR2_K];
#pragma unroll
      for (int ii = 0; ii < QR2_K; ++ii) {
        const int sc = scales[ii / 2] >> (16 * (ii % 2));
        sc_d[ii] = sc & 0xF;
        sc_m[ii] = (sc >> 4) & 0xF;
#pragma unroll
        for (int l = 0; l < VDR_Q2_K_Q8_1_MMVQ; ++l) {
          vi[ii][l] = (v[l] >> (2 * ii)) & 0x03030303;
        }
      }
#pragma unroll
      for (int j = 0; j < P; ++j) {
        if (P <= 4 || j < m) {
          float sumf_d = 0.0f;
          float sumf_m = 0.0f;
#pragma unroll
          for (int ii = 0; ii < QR2_K; ++ii) {
            const block_q8_1* b8 = &y[j][kby] + bq8_offset + ii;
            int sumi_d = 0;
            int sumi_m = 0;
#pragma unroll
            for (int l = 0; l < VDR_Q2_K_Q8_1_MMVQ; ++l) {
              const int u = get_int_b4(b8->qs, iqs8 + l);
              sumi_d = ggml_cuda_dp4a(vi[ii][l], u, sumi_d);
              sumi_m = ggml_cuda_dp4a(0x01010101, u, sumi_m);
            }
            const float d8 = __low2float(b8->ds);
            sumf_d += d8 * (sumi_d * sc_d[ii]);
            sumf_m += d8 * (sumi_m * sc_m[ii]);
          }
          acc[j][i] += (dm2f.x * sumf_d) - (dm2f.y * sumf_m);
        }
      }
    }
  } else if constexpr (type == GGML_TYPE_Q3_K) {
    const auto* bq3_K = static_cast<const block_q3_K*>(vx) + kbx;
    const int bq8_offset = QR3_K * (kqs / (QI3_K / 2));
    const int iqs8 = kqs % QI8_1;
    int vl[VDR_Q3_K_Q8_1_MMVQ];
    int vh[VDR_Q3_K_Q8_1_MMVQ];
#pragma unroll
    for (int l = 0; l < VDR_Q3_K_Q8_1_MMVQ; ++l) {
      vl[l] = get_int_b2(bq3_K->qs, kqs + l);
      vh[l] = get_int_b2(bq3_K->hmask, iqs8 + l) >> bq8_offset;
    }
    const int sc_shift = (8 * (iqs8 / (QI8_1 / 2))) + (4 * (kqs / (QI3_K / 2)));
    int scales[3];
#pragma unroll
    for (int l = 0; l < 3; ++l) {
      scales[l] = get_int_b2(bq3_K->scales, l) >> sc_shift;
    }
    const float d3 = __half2float(bq3_K->d);
    if constexpr (P == 1) {
      float sumf = 0.0f;
#pragma unroll
      for (int ii = 0; ii < QR3_K; ++ii) {
        const int sc_low = (scales[ii / 2] >> (16 * (ii % 2))) & 0x0F;
        const int sc_high = (scales[2] >> ((16 * (ii % 2)) + (2 * (ii / 2)))) & 0x03;
        const int sc = (sc_low | (sc_high << 4)) - 32;
        const block_q8_1* b8 = &y[0][kby] + bq8_offset + ii;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < VDR_Q3_K_Q8_1_MMVQ; ++l) {
          const int vil = (vl[l] >> (2 * ii)) & 0x03030303;
          const int vih = ((vh[l] >> ii) << 2) & 0x04040404;
          const int q3 = __vsub4(vil | vih, 0x04040404);
          sumi = ggml_cuda_dp4a(q3, get_int_b4(b8->qs, iqs8 + l), sumi);
        }
        sumf += __low2float(b8->ds) * static_cast<float>(sumi * sc);
      }
      acc[0][i] += d3 * sumf;
    } else {
      int q3[QR3_K][VDR_Q3_K_Q8_1_MMVQ];
      int sc[QR3_K];
#pragma unroll
      for (int ii = 0; ii < QR3_K; ++ii) {
        const int sc_low = (scales[ii / 2] >> (16 * (ii % 2))) & 0x0F;
        const int sc_high = (scales[2] >> ((16 * (ii % 2)) + (2 * (ii / 2)))) & 0x03;
        sc[ii] = (sc_low | (sc_high << 4)) - 32;
#pragma unroll
        for (int l = 0; l < VDR_Q3_K_Q8_1_MMVQ; ++l) {
          const int vil = (vl[l] >> (2 * ii)) & 0x03030303;
          const int vih = ((vh[l] >> ii) << 2) & 0x04040404;
          q3[ii][l] = __vsub4(vil | vih, 0x04040404);
        }
      }
#pragma unroll
      for (int j = 0; j < P; ++j) {
        if (P <= 4 || j < m) {
          float sumf = 0.0f;
#pragma unroll
          for (int ii = 0; ii < QR3_K; ++ii) {
            const block_q8_1* b8 = &y[j][kby] + bq8_offset + ii;
            int sumi = 0;
#pragma unroll
            for (int l = 0; l < VDR_Q3_K_Q8_1_MMVQ; ++l) {
              sumi = ggml_cuda_dp4a(q3[ii][l], get_int_b4(b8->qs, iqs8 + l), sumi);
            }
            sumf += __low2float(b8->ds) * static_cast<float>(sumi * sc[ii]);
          }
          acc[j][i] += d3 * sumf;
        }
      }
    }
  } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
    const auto* bq2 = static_cast<const block_iq2_xxs*>(vx) + kbx;
    const std::uint32_t q2 = static_cast<std::uint32_t>(get_int_b2(bq2->qs, kqs));
    const std::uint32_t aux32 = static_cast<std::uint32_t>(get_int_b2(bq2->qs, kqs + 1));
    const int ls = static_cast<int>(aux32 >> 27) | 1;
    const float dw = __half2float(bq2->d);
    if constexpr (P == 1) {
      const block_q8_1* b8 = &y[0][kby] + (kqs / 2);
      int sumi = 0;
#pragma unroll
      for (int k0 = 0; k0 < 8; k0 += 2) {
        const std::uint32_t idx = (q2 >> (4 * k0)) & 0xFFU;
        const uint2 grid_pos = __ldg(reinterpret_cast<const uint2*>(iq2xxs_grid) + idx);
        const std::uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int gl = __vsub4(grid_pos.x ^ signs0, signs0);
        sumi = ggml_cuda_dp4a(gl, get_int_b4(b8->qs, k0 + 0), sumi);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int gh = __vsub4(grid_pos.y ^ signs1, signs1);
        sumi = ggml_cuda_dp4a(gh, get_int_b4(b8->qs, k0 + 1), sumi);
      }
      sumi = sumi * ls / 8;
      const float d = dw * __low2float(b8->ds);
      acc[0][i] += d * static_cast<float>(sumi);
    } else {
      int gl[4];
      int gh[4];
#pragma unroll
      for (int k0 = 0; k0 < 8; k0 += 2) {
        const std::uint32_t idx = (q2 >> (4 * k0)) & 0xFFU;
        const uint2 grid_pos = __ldg(reinterpret_cast<const uint2*>(iq2xxs_grid) + idx);
        const std::uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        gl[k0 / 2] = __vsub4(grid_pos.x ^ signs0, signs0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        gh[k0 / 2] = __vsub4(grid_pos.y ^ signs1, signs1);
      }
#pragma unroll
      for (int j = 0; j < P; ++j) {
        if (P <= 4 || j < m) {
          const block_q8_1* b8 = &y[j][kby] + (kqs / 2);
          int sumi = 0;
#pragma unroll
          for (int k0 = 0; k0 < 8; k0 += 2) {
            sumi = ggml_cuda_dp4a(gl[k0 / 2], get_int_b4(b8->qs, k0 + 0), sumi);
            sumi = ggml_cuda_dp4a(gh[k0 / 2], get_int_b4(b8->qs, k0 + 1), sumi);
          }
          sumi = sumi * ls / 8;
          const float d = dw * __low2float(b8->ds);
          acc[j][i] += d * static_cast<float>(sumi);
        }
      }
    }
  } else {
    constexpr VecDot dot = DotOf(type);
#pragma unroll
    for (int j = 0; j < P; ++j) {
      if (P <= 4 || j < m) {
        acc[j][i] += dot(vx, &y[j][kby], kbx, kqs);
      }
    }
  }
}

// Rows R, warps W, tokens a pass P. kWarpRows: each warp computes its own R
// rows (a block covers W · R rows), its lanes striding the row's blocks;
// else the block's W warps stride R rows' blocks together and reduce
// through shared memory, as GGML's MMVQ does. Each (token, row) sum takes
// the same arithmetic whatever else the block computes.
template <ggml_type type, int R, int W, int P, bool kGlu, bool kWarpRows, bool kBias = false,
          bool kColdWeights = false, bool kPrefetch = false>
__launch_bounds__(W * 32, (kWarpRows && W == 4 && P == 2 && !kGlu)
                              ? 6
                              : ((kWarpRows && W == 4 && P == 4 && !kGlu) ? 5 : 1)) __global__
    void VecQKernel(const VecQDesc a) {
  constexpr int qk = ggml_cuda_type_traits<type>::qk;
  constexpr int qi = ggml_cuda_type_traits<type>::qi;
  constexpr int vdr = VdrOf(type);
  constexpr int threads = kWarpRows ? 32 : W * 32;  // striding a row's blocks
  constexpr int blocks_per_iter = vdr * threads / qi;
  constexpr int kShared = kWarpRows || W == 1 ? 1 : W - 1;

  __shared__ int pairs[kMaxPairs];  // token << 8 | slot
  __shared__ int count;
  __shared__ int shared_expert;
  __shared__ float partial[kShared][kGlu ? 2 : 1][kWarpRows ? 1 : P][kWarpRows ? 1 : R][32];

  const int tid = (32 * static_cast<int>(threadIdx.y)) + static_cast<int>(threadIdx.x);
  const int stride_id = kWarpRows ? static_cast<int>(threadIdx.x) : tid;
  const int row0 = kWarpRows
                       ? R * ((static_cast<int>(blockIdx.x) * W) + static_cast<int>(threadIdx.y))
                       : R * static_cast<int>(blockIdx.x);
  const auto* wbase = static_cast<const char*>(a.w);
  const auto* gbase = static_cast<const char*>(a.g);
  const auto* ybase = static_cast<const block_q8_1*>(a.y);
  const int nrows = a.nrows;
  float* const dst_base = a.dst;
  const int dst_token = a.dst_token;
  // Launched as a programmatic dependent (PDL, as GGML's kernels are): a
  // dense product's weights depend on no earlier kernel, so the thread's
  // first blocks are fetched into L2 while the kernel before drains; then
  // wait for it before reading anything it wrote.
  // Dense and grouped products name their matrix by grid row y (a
  // group's, at the group stride).
  const int dense_expert = static_cast<int>(blockIdx.y);
  if (!kColdWeights && PrefetchesBeforeWait() && a.ids == nullptr && (!kWarpRows || row0 < nrows)) {
    const int kbx0 = stride_id / (qi / vdr);
    if (kbx0 < a.ncols_x / qk) {
      const int base = (dense_expert * a.stride_expert) + (row0 * a.stride_row);
#pragma unroll
      for (int i = 0; i < R; ++i) {
        const std::size_t at = static_cast<std::size_t>(base + (i * a.stride_row) + kbx0) *
                               ggml_cuda_type_traits<type>::bs;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(wbase + at));
        if constexpr (kGlu) {
          asm volatile("prefetch.global.L2 [%0];" ::"l"(gbase + at));
        }
      }
    }
  }
  ggml_cuda_pdl_sync();
  int expert = 0;
  if (a.ids == nullptr) {
    // Dense (one slot), or grouped: slot g's weights are matrix g.
    expert = dense_expert;
    if (tid < a.tokens) {
      pairs[tid] = (tid << 8) | expert;
    }
    if (tid == 0) {
      count = a.tokens;
    }
  } else {
    // One block per distinct expert of the chunk (and row block): the
    // first (token, slot) pair naming it computes every pair that does.
    // The first warp scans the pairs 32 at a time (a wave's 16 rows name
    // up to 128; one thread's serial scan of them cost more than the
    // short rows' products), keeping them in pair order.
    const int s = static_cast<int>(blockIdx.y);
    expert = a.ids[((s / a.used) * a.ids_stride) + (s % a.used)];
    const bool valid_expert = expert >= 0 && (a.n_experts <= 0 || expert < a.n_experts);
    // Overlap the cold routed expert weight fetch into L2 with warp 0's slot
    // scan instead of leaving warps 1..W-1 idle until __syncthreads.
    if constexpr (!kColdWeights && kPrefetch && Prefetches(type)) {
      const int kbx0 = stride_id / (qi / vdr);
      if (valid_expert && (!kWarpRows || row0 < nrows) && kbx0 < a.ncols_x / qk) {
        const int kqs0 = vdr * (stride_id % (qi / vdr));
        const std::size_t lane_off =
            (kWarpRows && ShortWarpPrefetch(type)) ? static_cast<std::size_t>(kqs0) * 4U : 0U;
        const int base = (expert * a.stride_expert) + (row0 * a.stride_row);
#pragma unroll
        for (int i = 0; i < R; ++i) {
          if (row0 + i < nrows) {
            const std::size_t at = (static_cast<std::size_t>(base + (i * a.stride_row) + kbx0) *
                                    ggml_cuda_type_traits<type>::bs) +
                                   lane_off;
            asm volatile("prefetch.global.L2 [%0];" ::"l"(wbase + at));
            if constexpr (kGlu) {
              asm volatile("prefetch.global.L2 [%0];" ::"l"(gbase + at));
            }
          }
        }
      }
    }
    if (threadIdx.y == 0) {
      const int lane = static_cast<int>(threadIdx.x);
      const int total = a.tokens * a.used;
      int n = 0;
      bool owner = true;
      for (int base = 0; base < total && owner; base += 32) {
        const int s2 = base + lane;
        const int t = s2 / a.used;
        const int k = s2 % a.used;
        const bool match = s2 < total && a.ids[(t * a.ids_stride) + k] == expert;
        const unsigned ballot = __ballot_sync(0xffffffffU, match);
        if (n == 0 && ballot != 0) {
          // The first pair naming the expert owns it.
          owner = base + __ffs(static_cast<int>(ballot)) - 1 == s;
        }
        if (owner && match) {
          pairs[n + __popc(ballot & ((1U << lane) - 1U))] = (t << 8) | k;
        }
        n += __popc(ballot);
      }
      if (lane == 0) {
        count = owner ? n : 0;
      }
    }
  }
  if (tid == 0) {
    if constexpr (kBias) {
      shared_expert = expert;
    }
  }
  __syncthreads();
  const int n = count;
  if (n == 0 || (kWarpRows && row0 >= nrows)) {
    return;  // no later barrier in the warp form
  }
  if (expert < 0 || (a.n_experts > 0 && expert >= a.n_experts)) {
    ggml_cuda_pdl_lc();
    if (kWarpRows || threadIdx.y == 0) {
      const float qnan = nanf("");
      const int lane = static_cast<int>(threadIdx.x);
      for (int idx = 0; idx < n; ++idx) {
        const int pr = pairs[idx];
        float* dst = dst_base + ((pr >> 8) * dst_token) + ((pr & 0xff) * a.dst_slot) + row0;
        if (lane < R && row0 + lane < nrows) {
          dst[lane] = qnan;
        }
      }
    }
    return;
  }
  const int blocks_per_row = a.ncols_x / qk;
  const int kbx_offset = (expert * a.stride_expert) + (row0 * a.stride_row);
  const std::uint64_t l2_policy = kColdWeights ? MakeL2EvictFirstPolicy() : 0ULL;

  if constexpr (P > 1 && kWarpRows) {
    if (n == 1) {
      // Single-pair routed fast path (88-93% of active experts at C4):
      // specializes DotMulti<type, 1, R> with zero j < m predication and 1/4
      // the accumulator / unpacked-grid register footprint, preserving the
      // exact same dp4a + fmaf K-order (memcmp == 0 bit-identical).
      const int pr0 = pairs[0];
      const block_q8_1* y1[1] = {ybase + ((pr0 >> 8) * a.y_token) + ((pr0 & 0xff) * a.y_slot)};
      float tmp1[1][R] = {};
      float tmpg1[1][R] = {};
      for (int kbx = stride_id / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (stride_id % (qi / vdr));
        if constexpr (!kColdWeights && kPrefetch && Prefetches(type)) {
          constexpr int kAheadIters = ShortWarpPrefetch(type) ? 1 : 2;
          const int ahead = kbx + (kAheadIters * blocks_per_iter);
          if (ahead < blocks_per_row) {
            const std::size_t lane_off =
                ShortWarpPrefetch(type) ? static_cast<std::size_t>(kqs) * 4U : 0U;
#pragma unroll
            for (int i = 0; i < R; ++i) {
              const std::size_t at =
                  (static_cast<std::size_t>(kbx_offset + (i * a.stride_row) + ahead) *
                   ggml_cuda_type_traits<type>::bs) +
                  lane_off;
              asm volatile("prefetch.global.L2 [%0];" ::"l"(wbase + at));
              if constexpr (kGlu) {
                asm volatile("prefetch.global.L2 [%0];" ::"l"(gbase + at));
              }
            }
          }
        }
#pragma unroll
        for (int i = 0; i < R; ++i) {
          DotMulti<type, 1, R, kColdWeights>(wbase, y1, kby, kbx_offset + (i * a.stride_row) + kbx,
                                             kqs, 1, tmp1, i, l2_policy);
          if constexpr (kGlu) {
            DotMulti<type, 1, R, kColdWeights>(
                gbase, y1, kby, kbx_offset + (i * a.stride_row) + kbx, kqs, 1, tmpg1, i, l2_policy);
          }
        }
      }
      ggml_cuda_pdl_lc();
      float* dst = dst_base + ((pr0 >> 8) * dst_token) + ((pr0 & 0xff) * a.dst_slot) + row0;
#pragma unroll
      for (int i = 0; i < R; ++i) {
        float up = warp_reduce_sum<32>(tmp1[0][i]);
        float gate = 0.0f;
        if constexpr (kGlu) {
          gate = warp_reduce_sum<32>(tmpg1[0][i]);
        }
        if (static_cast<int>(threadIdx.x) == i && row0 + i < nrows) {
          if constexpr (kBias) {
            if (a.w_bias != nullptr) {
              up += a.w_bias[(shared_expert * a.bias_expert) + row0 + i];
            }
          }
          float value = up;
          if constexpr (kGlu) {
            if constexpr (kBias) {
              if (a.g_bias != nullptr) {
                gate += a.g_bias[(shared_expert * a.bias_expert) + row0 + i];
              }
            }
            value = Glu(a.glu, gate, up, a.limit);
          }
          dst[i] = value;
        }
      }
      return;
    }
  }

  for (int p = 0; p < n; p += P) {
    const int m = min(P, n - p);
    const block_q8_1* y[P];
#pragma unroll
    for (int j = 0; j < P; ++j) {
      const int pr = pairs[p + min(j, m - 1)];
      y[j] = ybase + ((pr >> 8) * a.y_token) + ((pr & 0xff) * a.y_slot);
    }
    float tmp[P][R] = {};
    float tmpg[kGlu ? P : 1][R] = {};
    for (int kbx = stride_id / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
      const int kby = kbx * (qk / QK8_1);
      const int kqs = vdr * (stride_id % (qi / vdr));
      if constexpr (!kColdWeights && kPrefetch && Prefetches(type)) {
        // GGML's MMVQ on the GB10: start the weight loads ahead into L2.
        // For short 2-bit warp-row loops (2-4 iters for Q2_K/IQ2_XXS), prefetch
        // 1 iteration ahead at the lane's byte offset so both cache sectors of
        // the 66/84-byte block are warmed before the next iteration.
        constexpr int kAheadIters = (kWarpRows && ShortWarpPrefetch(type)) ? 1 : 2;
        const int ahead = kbx + (kAheadIters * blocks_per_iter);
        if (ahead < blocks_per_row) {
          const std::size_t lane_off =
              (kWarpRows && ShortWarpPrefetch(type)) ? static_cast<std::size_t>(kqs) * 4U : 0U;
#pragma unroll
          for (int i = 0; i < R; ++i) {
            const std::size_t at =
                (static_cast<std::size_t>(kbx_offset + (i * a.stride_row) + ahead) *
                 ggml_cuda_type_traits<type>::bs) +
                lane_off;
            asm volatile("prefetch.global.L2 [%0];" ::"l"(wbase + at));
            if constexpr (kGlu) {
              asm volatile("prefetch.global.L2 [%0];" ::"l"(gbase + at));
            }
          }
        }
      }
#pragma unroll
      for (int i = 0; i < R; ++i) {
        DotMulti<type, P, R, kColdWeights>(wbase, y, kby, kbx_offset + (i * a.stride_row) + kbx,
                                           kqs, m, tmp, i, l2_policy);
        if constexpr (kGlu) {
          DotMulti<type, P, R, kColdWeights>(gbase, y, kby, kbx_offset + (i * a.stride_row) + kbx,
                                             kqs, m, tmpg, i, l2_policy);
        }
      }
    }
    // The weights are read: the next kernel may launch (it waits for this
    // one's writes at its own ggml_cuda_pdl_sync).
    ggml_cuda_pdl_lc();
    if constexpr (kWarpRows) {
#pragma unroll
      for (int j = 0; j < P; ++j) {
        if (j >= m) {
          continue;
        }
        const int pr = pairs[p + j];
        float* dst = dst_base + ((pr >> 8) * dst_token) + ((pr & 0xff) * a.dst_slot) + row0;
#pragma unroll
        for (int i = 0; i < R; ++i) {
          float up = warp_reduce_sum<32>(tmp[j][i]);
          float gate = 0.0f;
          if constexpr (kGlu) {
            gate = warp_reduce_sum<32>(tmpg[j][i]);
          }
          if (static_cast<int>(threadIdx.x) == i && row0 + i < nrows) {
            if constexpr (kBias) {
              if (a.w_bias != nullptr) {
                up += a.w_bias[(shared_expert * a.bias_expert) + row0 + i];
              }
            }
            float value = up;
            if constexpr (kGlu) {
              if constexpr (kBias) {
                if (a.g_bias != nullptr) {
                  gate += a.g_bias[(shared_expert * a.bias_expert) + row0 + i];
                }
              }
              value = Glu(a.glu, gate, up, a.limit);
            }
            dst[i] = value;
          }
        }
      }
    } else {
      if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < P; ++j) {
#pragma unroll
          for (int i = 0; i < R; ++i) {
            partial[threadIdx.y - 1][0][j][i][threadIdx.x] = tmp[j][i];
            if constexpr (kGlu) {
              partial[threadIdx.y - 1][1][j][i][threadIdx.x] = tmpg[j][i];
            }
          }
        }
      }
      __syncthreads();
      if (threadIdx.y == 0) {
#pragma unroll
        for (int j = 0; j < P; ++j) {
          if (j >= m) {
            continue;
          }
          const int pr = pairs[p + j];
          float* dst = dst_base + ((pr >> 8) * dst_token) + ((pr & 0xff) * a.dst_slot) + row0;
#pragma unroll
          for (int i = 0; i < R; ++i) {
#pragma unroll
            for (int l = 0; l < W - 1; ++l) {
              tmp[j][i] += partial[l][0][j][i][threadIdx.x];
              if constexpr (kGlu) {
                tmpg[j][i] += partial[l][1][j][i][threadIdx.x];
              }
            }
            tmp[j][i] = warp_reduce_sum<32>(tmp[j][i]);
            if constexpr (kGlu) {
              tmpg[j][i] = warp_reduce_sum<32>(tmpg[j][i]);
            }
            if (static_cast<int>(threadIdx.x) == i && row0 + i < nrows) {
              float up = tmp[j][i];
              if constexpr (kBias) {
                if (a.w_bias != nullptr) {
                  up += a.w_bias[(shared_expert * a.bias_expert) + row0 + i];
                }
              }
              if constexpr (kGlu) {
                float gate = tmpg[j][i];
                if constexpr (kBias) {
                  if (a.g_bias != nullptr) {
                    gate += a.g_bias[(shared_expert * a.bias_expert) + row0 + i];
                  }
                }
                dst[i] = Glu(a.glu, gate, up, a.limit);
              } else {
                dst[i] = up;
              }
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

// Direct Q8_1 GLU epilogue kernel: each CTA computes 32 contiguous output rows
// across 4 warps (8 rows per warp, R=1 per K-pass for low register pressure
// and high SM occupancy), reduces each GLU output in registers into 32-element
// SMEM slots, and packs block_q8_1 directly via warp_reduce_max / warp_reduce_sum
// (bit-exact with quantize_q8_1), eliminating both the F32 intermediate DRAM
// round-trip and standalone QuantizeQ8_1 launch.
template <ggml_type type, int P, bool kPrefetch>
__launch_bounds__(128, 2) __global__ void VecQGluQ8Kernel(const VecQDesc a) {
  constexpr int qk = ggml_cuda_type_traits<type>::qk;
  constexpr int qi = ggml_cuda_type_traits<type>::qi;
  constexpr int vdr = VdrOf(type);
  constexpr int blocks_per_iter = vdr * 32 / qi;

  __shared__ int pairs[kMaxPairs];  // token << 8 | slot
  __shared__ int count;
  __shared__ int shared_expert;
  __shared__ float glu_vals[P][QK8_1];

  const int warp = static_cast<int>(threadIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int tid = (32 * warp) + lane;
  const int row_block = static_cast<int>(blockIdx.x);
  const int row0_cta = row_block * QK8_1;
  const int warp_row0 = row0_cta + (warp * 8);
  const auto* wbase = static_cast<const char*>(a.w);
  const auto* gbase = static_cast<const char*>(a.g);
  const auto* ybase = static_cast<const block_q8_1*>(a.y);
  auto* q8_dst = static_cast<block_q8_1*>(a.q8_dst);

  const int dense_expert = static_cast<int>(blockIdx.y);
  if (PrefetchesBeforeWait() && a.ids == nullptr) {
    const int kbx0 = lane / (qi / vdr);
    if (kbx0 < a.ncols_x / qk) {
      const int base = (dense_expert * a.stride_expert) + (warp_row0 * a.stride_row);
      const std::size_t at =
          static_cast<std::size_t>(base + kbx0) * ggml_cuda_type_traits<type>::bs;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(wbase + at));
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gbase + at));
    }
  }
  ggml_cuda_pdl_sync();
  int expert = 0;
  if (a.ids == nullptr) {
    expert = dense_expert;
    if (tid < a.tokens) {
      pairs[tid] = (tid << 8) | expert;
    }
    if (tid == 0) {
      count = a.tokens;
    }
  } else {
    const int s = static_cast<int>(blockIdx.y);
    expert = a.ids[((s / a.used) * a.ids_stride) + (s % a.used)];
    const bool valid_expert = expert >= 0 && (a.n_experts <= 0 || expert < a.n_experts);
    if constexpr (kPrefetch && Prefetches(type)) {
      const int kbx0 = lane / (qi / vdr);
      if (valid_expert && kbx0 < a.ncols_x / qk) {
        const int kqs0 = vdr * (lane % (qi / vdr));
        const std::size_t lane_off =
            ShortWarpPrefetch(type) ? static_cast<std::size_t>(kqs0) * 4U : 0U;
        const int base = (expert * a.stride_expert) + (warp_row0 * a.stride_row);
        const std::size_t at =
            (static_cast<std::size_t>(base + kbx0) * ggml_cuda_type_traits<type>::bs) + lane_off;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(wbase + at));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(gbase + at));
      }
    }
    if (warp == 0) {
      const int total = a.tokens * a.used;
      int n = 0;
      bool owner = true;
      for (int base = 0; base < total && owner; base += 32) {
        const int s2 = base + lane;
        const int t = s2 / a.used;
        const int k = s2 % a.used;
        const bool match = s2 < total && a.ids[(t * a.ids_stride) + k] == expert;
        const unsigned ballot = __ballot_sync(0xffffffffU, match);
        if (n == 0 && ballot != 0) {
          owner = base + __ffs(static_cast<int>(ballot)) - 1 == s;
        }
        if (owner && match) {
          pairs[n + __popc(ballot & ((1U << lane) - 1U))] = (t << 8) | k;
        }
        n += __popc(ballot);
      }
      if (lane == 0) {
        count = owner ? n : 0;
      }
    }
  }
  if (tid == 0) {
    shared_expert = expert;
  }
  __syncthreads();
  const int n = count;
  if (n == 0) {
    ggml_cuda_pdl_lc();
    return;
  }
  const auto emit_q8_row = [&](int j, int pr) {
    const float xi = glu_vals[j][lane];
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);
    const float d = amax / 127.0f;
    const std::int8_t q = d == 0.0f ? 0 : static_cast<std::int8_t>(roundf(xi / d));
    const int sum = warp_reduce_sum<QK8_1>(static_cast<int>(q));
    block_q8_1* dst_row = q8_dst + ((pr >> 8) * a.q8_token) + ((pr & 0xff) * a.q8_slot);
    dst_row[row_block].qs[lane] = q;
    if (lane == 0) {
      dst_row[row_block].ds = make_half2(d, d * static_cast<float>(sum));
    }
    if (row_block + 1 == static_cast<int>(gridDim.x) &&
        a.q8_row_blocks > static_cast<int>(gridDim.x)) {
      for (int tb = static_cast<int>(gridDim.x); tb < a.q8_row_blocks; ++tb) {
        dst_row[tb].qs[lane] = 0;
        if (lane == 0) {
          dst_row[tb].ds = make_half2(0.0f, 0.0f);
        }
      }
    }
  };
  if (expert < 0 || (a.n_experts > 0 && expert >= a.n_experts)) {
    ggml_cuda_pdl_lc();
    if (warp == 0) {
      const float qnan = nanf("");
      for (int idx = 0; idx < n; ++idx) {
        const int pr = pairs[idx];
        block_q8_1* dst_row = q8_dst + ((pr >> 8) * a.q8_token) + ((pr & 0xff) * a.q8_slot);
        dst_row[row_block].qs[lane] = 0;
        if (lane == 0) {
          dst_row[row_block].ds = make_half2(qnan, qnan);
        }
        if (row_block + 1 == static_cast<int>(gridDim.x) &&
            a.q8_row_blocks > static_cast<int>(gridDim.x)) {
          for (int tb = static_cast<int>(gridDim.x); tb < a.q8_row_blocks; ++tb) {
            dst_row[tb].qs[lane] = 0;
            if (lane == 0) {
              dst_row[tb].ds = make_half2(0.0f, 0.0f);
            }
          }
        }
      }
    }
    return;
  }

  const int blocks_per_row = a.ncols_x / qk;
  const int expert_offset = expert * a.stride_expert;

  if constexpr (P == 1) {
    const int pr0 = pairs[0];
    const block_q8_1* y1[1] = {ybase + ((pr0 >> 8) * a.y_token) + ((pr0 & 0xff) * a.y_slot)};
    for (int rc = 0; rc < 4; ++rc) {
      const int row0 = warp_row0 + (rc * 2);
      const int kbx_offset = expert_offset + (row0 * a.stride_row);
      float tmp1[1][2] = {};
      float tmpg1[1][2] = {};
      for (int kbx = lane / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (lane % (qi / vdr));
        if constexpr (kPrefetch && Prefetches(type)) {
          constexpr int kAheadIters = ShortWarpPrefetch(type) ? 1 : 2;
          const int ahead = kbx + (kAheadIters * blocks_per_iter);
          if (ahead < blocks_per_row) {
            const std::size_t lane_off =
                ShortWarpPrefetch(type) ? static_cast<std::size_t>(kqs) * 4U : 0U;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              const std::size_t at =
                  (static_cast<std::size_t>(kbx_offset + (i * a.stride_row) + ahead) *
                   ggml_cuda_type_traits<type>::bs) +
                  lane_off;
              asm volatile("prefetch.global.L2 [%0];" ::"l"(wbase + at));
              asm volatile("prefetch.global.L2 [%0];" ::"l"(gbase + at));
            }
          }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          DotMulti<type, 1, 2, false>(wbase, y1, kby, kbx_offset + (i * a.stride_row) + kbx, kqs, 1,
                                      tmp1, i, 0ULL);
          DotMulti<type, 1, 2, false>(gbase, y1, kby, kbx_offset + (i * a.stride_row) + kbx, kqs, 1,
                                      tmpg1, i, 0ULL);
        }
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        float up = warp_reduce_sum<32>(tmp1[0][i]);
        float gate = warp_reduce_sum<32>(tmpg1[0][i]);
        if (lane == i) {
          if (a.w_bias != nullptr) {
            up += a.w_bias[(shared_expert * a.bias_expert) + row0 + i];
          }
          if (a.g_bias != nullptr) {
            gate += a.g_bias[(shared_expert * a.bias_expert) + row0 + i];
          }
          glu_vals[0][(warp * 8) + (rc * 2) + i] = Glu(a.glu, gate, up, a.limit);
        }
      }
    }
    __syncthreads();
    ggml_cuda_pdl_lc();
    if (warp == 0) {
      emit_q8_row(0, pr0);
    }
    return;
  } else {
    if (n == 1) {
      const int pr0 = pairs[0];
      const block_q8_1* y1[1] = {ybase + ((pr0 >> 8) * a.y_token) + ((pr0 & 0xff) * a.y_slot)};
      for (int rc = 0; rc < 4; ++rc) {
        const int row0 = warp_row0 + (rc * 2);
        const int kbx_offset = expert_offset + (row0 * a.stride_row);
        float tmp1[1][2] = {};
        float tmpg1[1][2] = {};
        for (int kbx = lane / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
          const int kby = kbx * (qk / QK8_1);
          const int kqs = vdr * (lane % (qi / vdr));
          if constexpr (kPrefetch && Prefetches(type)) {
            constexpr int kAheadIters = ShortWarpPrefetch(type) ? 1 : 2;
            const int ahead = kbx + (kAheadIters * blocks_per_iter);
            if (ahead < blocks_per_row) {
              const std::size_t lane_off =
                  ShortWarpPrefetch(type) ? static_cast<std::size_t>(kqs) * 4U : 0U;
#pragma unroll
              for (int i = 0; i < 2; ++i) {
                const std::size_t at =
                    (static_cast<std::size_t>(kbx_offset + (i * a.stride_row) + ahead) *
                     ggml_cuda_type_traits<type>::bs) +
                    lane_off;
                asm volatile("prefetch.global.L2 [%0];" ::"l"(wbase + at));
                asm volatile("prefetch.global.L2 [%0];" ::"l"(gbase + at));
              }
            }
          }
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            DotMulti<type, 1, 2, false>(wbase, y1, kby, kbx_offset + (i * a.stride_row) + kbx, kqs,
                                        1, tmp1, i, 0ULL);
            DotMulti<type, 1, 2, false>(gbase, y1, kby, kbx_offset + (i * a.stride_row) + kbx, kqs,
                                        1, tmpg1, i, 0ULL);
          }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          float up = warp_reduce_sum<32>(tmp1[0][i]);
          float gate = warp_reduce_sum<32>(tmpg1[0][i]);
          if (lane == i) {
            if (a.w_bias != nullptr) {
              up += a.w_bias[(shared_expert * a.bias_expert) + row0 + i];
            }
            if (a.g_bias != nullptr) {
              gate += a.g_bias[(shared_expert * a.bias_expert) + row0 + i];
            }
            glu_vals[0][(warp * 8) + (rc * 2) + i] = Glu(a.glu, gate, up, a.limit);
          }
        }
      }
      __syncthreads();
      ggml_cuda_pdl_lc();
      if (warp == 0) {
        emit_q8_row(0, pr0);
      }
      return;
    }

    for (int p = 0; p < n; p += P) {
      const int m = min(P, n - p);
      const block_q8_1* y[P];
#pragma unroll
      for (int j = 0; j < P; ++j) {
        const int pr = pairs[p + (j < m ? j : 0)];
        y[j] = ybase + ((pr >> 8) * a.y_token) + ((pr & 0xff) * a.y_slot);
      }
      for (int rc = 0; rc < 4; ++rc) {
        const int row0 = warp_row0 + (rc * 2);
        const int kbx_offset = expert_offset + (row0 * a.stride_row);
        float tmp[P][2] = {};
        float tmpg[P][2] = {};
        for (int kbx = lane / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
          const int kby = kbx * (qk / QK8_1);
          const int kqs = vdr * (lane % (qi / vdr));
          if constexpr (kPrefetch && Prefetches(type)) {
            constexpr int kAheadIters = ShortWarpPrefetch(type) ? 1 : 2;
            const int ahead = kbx + (kAheadIters * blocks_per_iter);
            if (ahead < blocks_per_row) {
              const std::size_t lane_off =
                  ShortWarpPrefetch(type) ? static_cast<std::size_t>(kqs) * 4U : 0U;
#pragma unroll
              for (int i = 0; i < 2; ++i) {
                const std::size_t at =
                    (static_cast<std::size_t>(kbx_offset + (i * a.stride_row) + ahead) *
                     ggml_cuda_type_traits<type>::bs) +
                    lane_off;
                asm volatile("prefetch.global.L2 [%0];" ::"l"(wbase + at));
                asm volatile("prefetch.global.L2 [%0];" ::"l"(gbase + at));
              }
            }
          }
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            DotMulti<type, P, 2, false>(wbase, y, kby, kbx_offset + (i * a.stride_row) + kbx, kqs,
                                        m, tmp, i, 0ULL);
            DotMulti<type, P, 2, false>(gbase, y, kby, kbx_offset + (i * a.stride_row) + kbx, kqs,
                                        m, tmpg, i, 0ULL);
          }
        }
#pragma unroll
        for (int j = 0; j < P; ++j) {
          if (j >= m) continue;
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            float up = warp_reduce_sum<32>(tmp[j][i]);
            float gate = warp_reduce_sum<32>(tmpg[j][i]);
            if (lane == i) {
              if (a.w_bias != nullptr) {
                up += a.w_bias[(shared_expert * a.bias_expert) + row0 + i];
              }
              if (a.g_bias != nullptr) {
                gate += a.g_bias[(shared_expert * a.bias_expert) + row0 + i];
              }
              glu_vals[j][(warp * 8) + (rc * 2) + i] = Glu(a.glu, gate, up, a.limit);
            }
          }
        }
      }
      __syncthreads();
      if (p + P >= n) {
        ggml_cuda_pdl_lc();
      }
      if (warp < m) {
        emit_q8_row(warp, pairs[p + warp]);
      }
      if (p + P < n) {
        __syncthreads();
      }
    }
  }
}

template <ggml_type type>
void LaunchGluQ8Typed(const VecQDesc& d, cudaStream_t stream) {
  const unsigned y_grid =
      d.ids != nullptr ? static_cast<unsigned>(d.tokens * d.used) : static_cast<unsigned>(d.used);
  const dim3 grid(static_cast<unsigned>(d.nrows / QK8_1), y_grid);
  const dim3 block(32U, 4U);
  const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
  if (d.tokens == 1 && (d.ids == nullptr || d.used == 1)) {
    ggml_cuda_kernel_launch(
        Prefetching() ? VecQGluQ8Kernel<type, 1, true> : VecQGluQ8Kernel<type, 1, false>, params,
        d);
  } else {
    ggml_cuda_kernel_launch(
        Prefetching() ? VecQGluQ8Kernel<type, 4, true> : VecQGluQ8Kernel<type, 4, false>, params,
        d);
  }
}

// M=16, N=8/16, K=32 INT8 Tensor-Core (mma.sync.aligned.m16n8k32) kernel for
// dense Q4_K and Q5_K products at 1..16 tokens (with optional fused GLU).
// Each of 4 warps independently double-buffers 16 rows x 2 contiguous
// K-super-blocks (288 B/row for Q4_K, 352 B/row for Q5_K) into warp-private,
// bank-conflict-free padded shared memory via 100%-active 128-bit cp.async.cg
// (9 vectors/lane for Q4_K, 11 for Q5_K) with zero __syncthreads() in the
// entire K-loop and L2 prefetch ahead. For kMaxTokens=16 (9..16 tokens), two
// m16n8k32 tiles share each loaded/unpacked weight block in a single weight
// pass. Fixed 4-warp reduction at the end keeps outputs deterministic and
// bit-exact row-invariant across tokens 1..16.
template <ggml_type type, bool kGlu, int kMaxTokens, bool kPrefetch>
__launch_bounds__(128, 2) __global__ void VecQMmaKernel(const VecQDesc a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K);
  static_assert(kMaxTokens == 8 || kMaxTokens == 16);
  constexpr int kNTiles = kMaxTokens / 8;
  constexpr int kBlockBytes = ggml_cuda_type_traits<type>::bs;
  constexpr int kBlockVecs = kBlockBytes / 16;        // 9 (Q4_K) or 11 (Q5_K)
  constexpr int kWarpBlocks = 2;                      // 2 contiguous K-blocks/warp/iter
  constexpr int kRowVecs = kWarpBlocks * kBlockVecs;  // 18 (Q4_K) or 22 (Q5_K)
  // +1 uint4 (16 B = 4 banks) per row makes row stride % 32 == 12 (Q4_K) or
  // 28 (Q5_K), so rows 0..7 hit 8 distinct 4-bank groups (0 bank conflicts).
  constexpr int kRowStrideVecs = kRowVecs + 1;
  constexpr int kVecsPerLane = kBlockVecs;             // (16 * kRowVecs) / 32 == kBlockVecs
  constexpr int qk = ggml_cuda_type_traits<type>::qk;  // 256

  union SmemUnion {
    alignas(16) uint4 w[4][2][16][kRowStrideVecs];
    float red[4][kGlu ? 2 : 1][16][kMaxTokens];
  };
  __shared__ SmemUnion smem;

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = (warp * 32) + lane;
  const int row0 = 16 * static_cast<int>(blockIdx.x);
  const int blocks_per_row = a.ncols_x / qk;
  const int tokens = a.tokens;
  const auto* wbase = static_cast<const char*>(a.w);
  const auto* gbase = static_cast<const char*>(a.g);
  const auto* ybase = static_cast<const block_q8_1*>(a.y);

  const int group = lane >> 2;  // 0..7
  const int t = lane & 3;       // 0..3

  // Linearly prefetch this block's 16-row weight slab into L2 (128 B stride x
  // 128 threads = 16 KiB/step) before the PDL wait so DRAM fetches stream in
  // sequential bursts while the upstream kernel finishes.
  const std::size_t row_bytes = static_cast<std::size_t>(a.stride_row) * kBlockBytes;
  const std::size_t slab_bytes = 16 * row_bytes;
  constexpr std::size_t kPrefetchCap = 128U * 1024U;
  if constexpr (PrefetchesBeforeWait()) {
    const std::size_t pf_limit = slab_bytes < kPrefetchCap ? slab_bytes : kPrefetchCap;
    const char* w_slab = wbase + (static_cast<std::size_t>(row0) * row_bytes);
    for (std::size_t off = static_cast<std::size_t>(tid) * 128U; off < pf_limit;
         off += 128U * 128U) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(w_slab + off));
    }
    if constexpr (kGlu) {
      const char* g_slab = gbase + (static_cast<std::size_t>(row0) * row_bytes);
      for (std::size_t off = static_cast<std::size_t>(tid) * 128U; off < pf_limit;
           off += 128U * 128U) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(g_slab + off));
      }
    }
  }

  // Wait for upstream producer (PDL) before issuing global loads.
  ggml_cuda_pdl_sync();

  // Precompute per-lane (row, vec) offsets and shared destination addresses
  // once outside the K-loop so each cp.async step is a constant pointer add.
  std::size_t lane_off_bytes[kVecsPerLane];
  std::uint32_t saddr_b0[kVecsPerLane];
  std::uint32_t saddr_b1[kVecsPerLane];
  int lane_v[kVecsPerLane];
#pragma unroll
  for (int i = 0; i < kVecsPerLane; ++i) {
    const int idx = (i * 32) + lane;
    const int r = idx / kRowVecs;
    const int v = idx - (r * kRowVecs);
    lane_v[i] = v;
    lane_off_bytes[i] =
        (static_cast<std::size_t>(row0 + r) * row_bytes) + (static_cast<std::size_t>(v) * 16U);
    saddr_b0[i] = static_cast<std::uint32_t>(__cvta_generic_to_shared(&smem.w[warp][0][r][v]));
    saddr_b1[i] = static_cast<std::uint32_t>(__cvta_generic_to_shared(&smem.w[warp][1][r][v]));
  }

  // Warp-private 128-bit cp.async.cg of 16 rows x min(2, blocks_per_row - kbx)
  // K-blocks into smem.w[warp][buf]. All 32 lanes are 100% active on full
  // 2-block tiles (9 instructions/lane for Q4_K, 11 for Q5_K).
  auto issue_warp_load = [&](int buf, const char* mat_base, int kbx) {
    const char* k_base = mat_base + (static_cast<std::size_t>(kbx) * kBlockBytes);
    const std::uint32_t* saddr = (buf == 0) ? saddr_b0 : saddr_b1;
    const bool full = (kbx + 1) < blocks_per_row;
    if (full) {
#pragma unroll
      for (int i = 0; i < kVecsPerLane; ++i) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :
                     : "r"(saddr[i]), "l"(k_base + lane_off_bytes[i])
                     : "memory");
      }
    } else if (kbx < blocks_per_row) {
#pragma unroll
      for (int i = 0; i < kVecsPerLane; ++i) {
        if (lane_v[i] < kBlockVecs) {
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                       :
                       : "r"(saddr[i]), "l"(k_base + lane_off_bytes[i])
                       : "memory");
        }
      }
    }
    asm volatile("cp.async.commit_group;\n" : : : "memory");
  };

  auto prefetch_ahead = [&](const char* mat_base, int kbx) {
    if constexpr (kPrefetch && Prefetches(type)) {
      if (kbx < blocks_per_row) {
        const int r = lane & 15;
        const int line_off = (lane >> 4) * 128;
        const std::size_t at =
            ((static_cast<std::size_t>(row0 + r) * a.stride_row + static_cast<std::size_t>(kbx)) *
             kBlockBytes) +
            line_off;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(mat_base + at));
      }
    }
  };

  auto unpack_scales = [](const std::uint8_t* sc_ptr, float (&sc)[8], float (&mn)[8]) {
    const auto* s32 = reinterpret_cast<const std::uint32_t*>(sc_ptr);
    const std::uint32_t w0 = s32[0];
    const std::uint32_t w1 = s32[1];
    const std::uint32_t w2 = s32[2];
    sc[0] = static_cast<float>(w0 & 63U);
    sc[1] = static_cast<float>((w0 >> 8U) & 63U);
    sc[2] = static_cast<float>((w0 >> 16U) & 63U);
    sc[3] = static_cast<float>((w0 >> 24U) & 63U);
    mn[0] = static_cast<float>(w1 & 63U);
    mn[1] = static_cast<float>((w1 >> 8U) & 63U);
    mn[2] = static_cast<float>((w1 >> 16U) & 63U);
    mn[3] = static_cast<float>((w1 >> 24U) & 63U);
    sc[4] = static_cast<float>((w2 & 0x0FU) | (((w0 >> 6U) & 0x03U) << 4U));
    sc[5] = static_cast<float>(((w2 >> 8U) & 0x0FU) | (((w0 >> 14U) & 0x03U) << 4U));
    sc[6] = static_cast<float>(((w2 >> 16U) & 0x0FU) | (((w0 >> 22U) & 0x03U) << 4U));
    sc[7] = static_cast<float>(((w2 >> 24U) & 0x0FU) | (((w0 >> 30U) & 0x03U) << 4U));
    mn[4] = static_cast<float>(((w2 >> 4U) & 0x0FU) | (((w1 >> 6U) & 0x03U) << 4U));
    mn[5] = static_cast<float>(((w2 >> 12U) & 0x0FU) | (((w1 >> 14U) & 0x03U) << 4U));
    mn[6] = static_cast<float>(((w2 >> 20U) & 0x0FU) | (((w1 >> 22U) & 0x03U) << 4U));
    mn[7] = static_cast<float>(((w2 >> 28U) & 0x0FU) | (((w1 >> 30U) & 0x03U) << 4U));
  };

  auto compute_warp_tile = [&](int buf, int kbx0, float* acc) {
#pragma unroll
    for (int sub = 0; sub < kWarpBlocks; ++sub) {
      const int kbx = kbx0 + sub;
      if (kbx >= blocks_per_row) {
        continue;
      }
      const auto* ptrA =
          reinterpret_cast<const std::uint8_t*>(smem.w[warp][buf][group]) + (sub * kBlockBytes);
      const auto* ptrB =
          reinterpret_cast<const std::uint8_t*>(smem.w[warp][buf][group + 8]) + (sub * kBlockBytes);

      const half2 dmA = *reinterpret_cast<const half2*>(ptrA);
      const half2 dmB = *reinterpret_cast<const half2*>(ptrB);
      const float dA = __low2float(dmA);
      const float dminA = __high2float(dmA);
      const float dB = __low2float(dmB);
      const float dminB = __high2float(dmB);

      float scA[8], mnA[8], scB[8], mnB[8];
      unpack_scales(ptrA + 4, scA, mnA);
      unpack_scales(ptrB + 4, scB, mnB);

      std::uint32_t qhA0 = 0, qhA1 = 0, qhB0 = 0, qhB1 = 0;
      const std::uint32_t* qsA = nullptr;
      const std::uint32_t* qsB = nullptr;
      if constexpr (type == GGML_TYPE_Q5_K) {
        const auto* qhA = reinterpret_cast<const std::uint32_t*>(ptrA + 16);
        const auto* qhB = reinterpret_cast<const std::uint32_t*>(ptrB + 16);
        qhA0 = qhA[t];
        qhA1 = qhA[t + 4];
        qhB0 = qhB[t];
        qhB1 = qhB[t + 4];
        qsA = reinterpret_cast<const std::uint32_t*>(ptrA + 48);
        qsB = reinterpret_cast<const std::uint32_t*>(ptrB + 48);
      } else {
        qsA = reinterpret_cast<const std::uint32_t*>(ptrA + 16);
        qsB = reinterpret_cast<const std::uint32_t*>(ptrB + 16);
      }

      const int kby = kbx * (qk / QK8_1);
      float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
      float sm0 = 0.0f, sm1 = 0.0f, sm2 = 0.0f, sm3 = 0.0f;
      float sd4 = 0.0f, sd5 = 0.0f, sd6 = 0.0f, sd7 = 0.0f;
      float sm4 = 0.0f, sm5 = 0.0f, sm6 = 0.0f, sm7 = 0.0f;
#pragma unroll
      for (int chunk = 0; chunk < 4; ++chunk) {
        const std::uint32_t qA0 = qsA[(8 * chunk) + t];
        const std::uint32_t qA1 = qsA[(8 * chunk) + t + 4];
        const std::uint32_t qB0 = qsB[(8 * chunk) + t];
        const std::uint32_t qB1 = qsB[(8 * chunk) + t + 4];

#pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
          const int sb = (2 * chunk) + half_idx;
          std::uint32_t a0 = (half_idx == 0 ? qA0 : (qA0 >> 4U)) & 0x0F0F0F0FU;
          std::uint32_t a1 = (half_idx == 0 ? qB0 : (qB0 >> 4U)) & 0x0F0F0F0FU;
          std::uint32_t a2 = (half_idx == 0 ? qA1 : (qA1 >> 4U)) & 0x0F0F0F0FU;
          std::uint32_t a3 = (half_idx == 0 ? qB1 : (qB1 >> 4U)) & 0x0F0F0F0FU;
          if constexpr (type == GGML_TYPE_Q5_K) {
            a0 |= ((qhA0 >> sb) & 0x01010101U) << 4U;
            a1 |= ((qhB0 >> sb) & 0x01010101U) << 4U;
            a2 |= ((qhA1 >> sb) & 0x01010101U) << 4U;
            a3 |= ((qhB1 >> sb) & 0x01010101U) << 4U;
          }
          {
            int b0 = 0, b1 = 0;
            unsigned ds_bits = 0;
            if (group < tokens) {
              const block_q8_1* b8 = ybase + (group * a.y_token) + kby + sb;
              const int* q8 = reinterpret_cast<const int*>(b8->qs);
              b0 = q8[t];
              b1 = q8[t + 4];
              const half2 ds = b8->ds;
              ds_bits = *reinterpret_cast<const unsigned*>(&ds);
            }
            const unsigned u0 = __shfl_sync(0xFFFFFFFFU, ds_bits, (2 * t) * 4);
            const unsigned u1 = __shfl_sync(0xFFFFFFFFU, ds_bits, ((2 * t) + 1) * 4);
            const half2 h0 = *reinterpret_cast<const half2*>(&u0);
            const half2 h1 = *reinterpret_cast<const half2*>(&u1);
            const float d8_0 = __low2float(h0);
            const float s8_0 = __high2float(h0);
            const float d8_1 = __low2float(h1);
            const float s8_1 = __high2float(h1);
            int d0, d1, d2, d3;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0),
                  "r"(0));
            sd0 = fmaf(scA[sb], d8_0 * static_cast<float>(d0), sd0);
            sd1 = fmaf(scA[sb], d8_1 * static_cast<float>(d1), sd1);
            sd2 = fmaf(scB[sb], d8_0 * static_cast<float>(d2), sd2);
            sd3 = fmaf(scB[sb], d8_1 * static_cast<float>(d3), sd3);
            sm0 = fmaf(mnA[sb], s8_0, sm0);
            sm1 = fmaf(mnA[sb], s8_1, sm1);
            sm2 = fmaf(mnB[sb], s8_0, sm2);
            sm3 = fmaf(mnB[sb], s8_1, sm3);
          }
          if constexpr (kNTiles == 2) {
            int b0 = 0, b1 = 0;
            unsigned ds_bits = 0;
            if (group + 8 < tokens) {
              const block_q8_1* b8 = ybase + ((group + 8) * a.y_token) + kby + sb;
              const int* q8 = reinterpret_cast<const int*>(b8->qs);
              b0 = q8[t];
              b1 = q8[t + 4];
              const half2 ds = b8->ds;
              ds_bits = *reinterpret_cast<const unsigned*>(&ds);
            }
            const unsigned u0 = __shfl_sync(0xFFFFFFFFU, ds_bits, (2 * t) * 4);
            const unsigned u1 = __shfl_sync(0xFFFFFFFFU, ds_bits, ((2 * t) + 1) * 4);
            const half2 h0 = *reinterpret_cast<const half2*>(&u0);
            const half2 h1 = *reinterpret_cast<const half2*>(&u1);
            const float d8_0 = __low2float(h0);
            const float s8_0 = __high2float(h0);
            const float d8_1 = __low2float(h1);
            const float s8_1 = __high2float(h1);
            int d0, d1, d2, d3;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0),
                  "r"(0));
            sd4 = fmaf(scA[sb], d8_0 * static_cast<float>(d0), sd4);
            sd5 = fmaf(scA[sb], d8_1 * static_cast<float>(d1), sd5);
            sd6 = fmaf(scB[sb], d8_0 * static_cast<float>(d2), sd6);
            sd7 = fmaf(scB[sb], d8_1 * static_cast<float>(d3), sd7);
            sm4 = fmaf(mnA[sb], s8_0, sm4);
            sm5 = fmaf(mnA[sb], s8_1, sm5);
            sm6 = fmaf(mnB[sb], s8_0, sm6);
            sm7 = fmaf(mnB[sb], s8_1, sm7);
          }
        }
      }
      acc[0] = fmaf(-dminA, sm0, fmaf(dA, sd0, acc[0]));
      acc[1] = fmaf(-dminA, sm1, fmaf(dA, sd1, acc[1]));
      acc[2] = fmaf(-dminB, sm2, fmaf(dB, sd2, acc[2]));
      acc[3] = fmaf(-dminB, sm3, fmaf(dB, sd3, acc[3]));
      if constexpr (kNTiles == 2) {
        acc[4] = fmaf(-dminA, sm4, fmaf(dA, sd4, acc[4]));
        acc[5] = fmaf(-dminA, sm5, fmaf(dA, sd5, acc[5]));
        acc[6] = fmaf(-dminB, sm6, fmaf(dB, sd6, acc[6]));
        acc[7] = fmaf(-dminB, sm7, fmaf(dB, sd7, acc[7]));
      }
    }
  };

  float acc_w[4 * kNTiles] = {};
  float acc_g[kGlu ? (4 * kNTiles) : 1] = {};

  const int kbx_init = warp * kWarpBlocks;
  if constexpr (!kGlu) {
    if (kbx_init < blocks_per_row) {
      issue_warp_load(0, wbase, kbx_init);
    }
    int cur = 0;
    for (int kbx = kbx_init; kbx < blocks_per_row; kbx += 4 * kWarpBlocks) {
      const int next_kbx = kbx + (4 * kWarpBlocks);
      const int next_buf = cur ^ 1;
      if (slab_bytes > kPrefetchCap) {
        prefetch_ahead(wbase, kbx + (8 * kWarpBlocks));
      }
      if (next_kbx < blocks_per_row) {
        issue_warp_load(next_buf, wbase, next_kbx);
        asm volatile("cp.async.wait_group 1;\n" : : : "memory");
      } else {
        asm volatile("cp.async.wait_group 0;\n" : : : "memory");
      }
      __syncwarp();
      compute_warp_tile(cur, kbx, acc_w);
      __syncwarp();
      cur = next_buf;
    }
  } else {
    if (kbx_init < blocks_per_row) {
      issue_warp_load(0, wbase, kbx_init);
      issue_warp_load(1, gbase, kbx_init);
    }
    for (int kbx = kbx_init; kbx < blocks_per_row; kbx += 4 * kWarpBlocks) {
      const int next_kbx = kbx + (4 * kWarpBlocks);
      if (slab_bytes > kPrefetchCap) {
        prefetch_ahead(wbase, next_kbx);
      }
      asm volatile("cp.async.wait_group 1;\n" : : : "memory");
      __syncwarp();
      compute_warp_tile(0, kbx, acc_w);
      __syncwarp();
      if (next_kbx < blocks_per_row) {
        issue_warp_load(0, wbase, next_kbx);
        if (slab_bytes > kPrefetchCap) {
          prefetch_ahead(gbase, next_kbx);
        }
        asm volatile("cp.async.wait_group 1;\n" : : : "memory");
      } else {
        asm volatile("cp.async.wait_group 0;\n" : : : "memory");
      }
      __syncwarp();
      compute_warp_tile(1, kbx, acc_g);
      if (next_kbx < blocks_per_row) {
        __syncwarp();
        issue_warp_load(1, gbase, next_kbx);
      }
    }
  }

  ggml_cuda_pdl_lc();

  // Reuse shared memory for the final 4-warp reduction after the K-loop.
  __syncthreads();
  smem.red[warp][0][group][2 * t] = acc_w[0];
  smem.red[warp][0][group][(2 * t) + 1] = acc_w[1];
  smem.red[warp][0][group + 8][2 * t] = acc_w[2];
  smem.red[warp][0][group + 8][(2 * t) + 1] = acc_w[3];
  if constexpr (kNTiles == 2) {
    smem.red[warp][0][group][8 + (2 * t)] = acc_w[4];
    smem.red[warp][0][group][8 + (2 * t) + 1] = acc_w[5];
    smem.red[warp][0][group + 8][8 + (2 * t)] = acc_w[6];
    smem.red[warp][0][group + 8][8 + (2 * t) + 1] = acc_w[7];
  }
  if constexpr (kGlu) {
    smem.red[warp][1][group][2 * t] = acc_g[0];
    smem.red[warp][1][group][(2 * t) + 1] = acc_g[1];
    smem.red[warp][1][group + 8][2 * t] = acc_g[2];
    smem.red[warp][1][group + 8][(2 * t) + 1] = acc_g[3];
    if constexpr (kNTiles == 2) {
      smem.red[warp][1][group][8 + (2 * t)] = acc_g[4];
      smem.red[warp][1][group][8 + (2 * t) + 1] = acc_g[5];
      smem.red[warp][1][group + 8][8 + (2 * t)] = acc_g[6];
      smem.red[warp][1][group + 8][8 + (2 * t) + 1] = acc_g[7];
    }
  }
  __syncthreads();

  const int out_row = tid >> 3;
  const int out_tok_lo = tid & 7;
#pragma unroll
  for (int tile = 0; tile < kNTiles; ++tile) {
    const int out_tok = (tile * 8) + out_tok_lo;
    if (out_tok < tokens) {
      const float up = smem.red[0][0][out_row][out_tok] + smem.red[1][0][out_row][out_tok] +
                       smem.red[2][0][out_row][out_tok] + smem.red[3][0][out_row][out_tok];
      float val = up;
      if constexpr (kGlu) {
        const float gate = smem.red[0][1][out_row][out_tok] + smem.red[1][1][out_row][out_tok] +
                           smem.red[2][1][out_row][out_tok] + smem.red[3][1][out_row][out_tok];
        val = Glu(a.glu, gate, up, a.limit);
      }
      a.dst[(out_tok * a.dst_token) + row0 + out_row] = val;
    }
  }
#else
  (void)a;
#endif
}

// INT8 Tensor Core (mma.sync.m16n8k16.s8) kernel for dense Q6_K products at
// 1..16 tokens (with optional fused GLU). Each 16-element Q6_K sub-block maps
// 1:1 to an m16n8k16 tile with zero min-subtraction and coalesced 16 B ql/qh
// reads across lanes t = 0..3. For kMaxTokens=16 (9..16 tokens), two m16n8k16
// tiles share each loaded/unpacked Q6_K block in a single weight pass. Fixed
// 4-warp K-reduction keeps outputs deterministic and bit-exact row-invariant
// across tokens 1..16.
template <bool kGlu, int kMaxTokens, bool kPrefetch>
__launch_bounds__(128, 2) __global__ void VecQMmaQ6KKernel(const VecQDesc a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(kMaxTokens == 8 || kMaxTokens == 16);
  constexpr int kNTiles = kMaxTokens / 8;
  constexpr int kBlockBytes = ggml_cuda_type_traits<GGML_TYPE_Q6_K>::bs;  // 210
  constexpr int qk = ggml_cuda_type_traits<GGML_TYPE_Q6_K>::qk;           // 256

  __shared__ float red[4][kGlu ? 2 : 1][16][kMaxTokens];

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = (warp * 32) + lane;
  const int row0 = 16 * static_cast<int>(blockIdx.x);
  const int blocks_per_row = a.ncols_x / qk;
  const int tokens = a.tokens;
  const auto* wbase = static_cast<const char*>(a.w);
  const auto* gbase = static_cast<const char*>(a.g);
  const auto* ybase = static_cast<const block_q8_1*>(a.y);

  const int group = lane >> 2;  // 0..7
  const int t = lane & 3;       // 0..3

  const std::size_t row_bytes = static_cast<std::size_t>(a.stride_row) * kBlockBytes;
  const std::size_t slab_bytes = 16 * row_bytes;
  constexpr std::size_t kPrefetchCap = 128U * 1024U;
  if constexpr (PrefetchesBeforeWait()) {
    const std::size_t pf_limit = slab_bytes < kPrefetchCap ? slab_bytes : kPrefetchCap;
    const char* w_slab = wbase + (static_cast<std::size_t>(row0) * row_bytes);
    for (std::size_t off = static_cast<std::size_t>(tid) * 128U; off < pf_limit;
         off += 128U * 128U) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(w_slab + off));
    }
    if constexpr (kGlu) {
      const char* g_slab = gbase + (static_cast<std::size_t>(row0) * row_bytes);
      for (std::size_t off = static_cast<std::size_t>(tid) * 128U; off < pf_limit;
           off += 128U * 128U) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(g_slab + off));
      }
    }
  }
  ggml_cuda_pdl_sync();

  auto pack_q6 = [](std::uint32_t ql_w, std::uint32_t qh_w, unsigned ql_shift,
                    unsigned qh_shift) -> std::uint32_t {
    const std::uint32_t u =
        ((ql_w >> ql_shift) & 0x0F0F0F0FU) | (((qh_w >> qh_shift) & 0x03030303U) << 4U);
    const std::uint32_t neg = (u & 0x20202020U) ^ 0x20202020U;
    return (u & 0x1F1F1F1FU) | (neg * 7U);
  };

  auto compute_block = [&](const block_q6_K* bA, const block_q6_K* bB, int kby, float* acc) {
    const float dA = __half2float(bA->d);
    const float dB = __half2float(bB->d);
    float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
    float sd4 = 0.0f, sd5 = 0.0f, sd6 = 0.0f, sd7 = 0.0f;
#pragma unroll
    for (int half_128 = 0; half_128 < 2; ++half_128) {
      const std::uint8_t* qlA = bA->ql + (64 * half_128);
      const std::uint8_t* qlB = bB->ql + (64 * half_128);
      const std::uint8_t* qhA = bA->qh + (32 * half_128);
      const std::uint8_t* qhB = bB->qh + (32 * half_128);
      const std::uint32_t qhA0 = static_cast<std::uint32_t>(get_int_b2(qhA, t));
      const std::uint32_t qhA1 = static_cast<std::uint32_t>(get_int_b2(qhA + 16, t));
      const std::uint32_t qhB0 = static_cast<std::uint32_t>(get_int_b2(qhB, t));
      const std::uint32_t qhB1 = static_cast<std::uint32_t>(get_int_b2(qhB + 16, t));
      const std::uint32_t qlA00 = static_cast<std::uint32_t>(get_int_b2(qlA, t));
      const std::uint32_t qlA01 = static_cast<std::uint32_t>(get_int_b2(qlA + 16, t));
      const std::uint32_t qlA10 = static_cast<std::uint32_t>(get_int_b2(qlA + 32, t));
      const std::uint32_t qlA11 = static_cast<std::uint32_t>(get_int_b2(qlA + 48, t));
      const std::uint32_t qlB00 = static_cast<std::uint32_t>(get_int_b2(qlB, t));
      const std::uint32_t qlB01 = static_cast<std::uint32_t>(get_int_b2(qlB + 16, t));
      const std::uint32_t qlB10 = static_cast<std::uint32_t>(get_int_b2(qlB + 32, t));
      const std::uint32_t qlB11 = static_cast<std::uint32_t>(get_int_b2(qlB + 48, t));

#pragma unroll
      for (int quad = 0; quad < 4; ++quad) {
        int b0_0 = 0, b0_1 = 0;
        unsigned ds_bits = 0;
        if (group < tokens) {
          const block_q8_1* b8 = ybase + (group * a.y_token) + kby + (4 * half_128) + quad;
          const int* q8 = reinterpret_cast<const int*>(b8->qs);
          b0_0 = q8[t];
          b0_1 = q8[t + 4];
          const half2 ds = b8->ds;
          ds_bits = *reinterpret_cast<const unsigned*>(&ds);
        }
        const unsigned u0 = __shfl_sync(0xFFFFFFFFU, ds_bits, (2 * t) * 4);
        const unsigned u1 = __shfl_sync(0xFFFFFFFFU, ds_bits, ((2 * t) + 1) * 4);
        const float d8_0 = __low2float(*reinterpret_cast<const half2*>(&u0));
        const float d8_1 = __low2float(*reinterpret_cast<const half2*>(&u1));

        int b1_0 = 0, b1_1 = 0;
        float d8_2 = 0.0f, d8_3 = 0.0f;
        if constexpr (kNTiles == 2) {
          unsigned ds_bits1 = 0;
          if (group + 8 < tokens) {
            const block_q8_1* b8 = ybase + ((group + 8) * a.y_token) + kby + (4 * half_128) + quad;
            const int* q8 = reinterpret_cast<const int*>(b8->qs);
            b1_0 = q8[t];
            b1_1 = q8[t + 4];
            const half2 ds = b8->ds;
            ds_bits1 = *reinterpret_cast<const unsigned*>(&ds);
          }
          const unsigned u2 = __shfl_sync(0xFFFFFFFFU, ds_bits1, (2 * t) * 4);
          const unsigned u3 = __shfl_sync(0xFFFFFFFFU, ds_bits1, ((2 * t) + 1) * 4);
          d8_2 = __low2float(*reinterpret_cast<const half2*>(&u2));
          d8_3 = __low2float(*reinterpret_cast<const half2*>(&u3));
        }

        const unsigned ql_shift = (quad >= 2) ? 4U : 0U;
        const unsigned qh_shift = 2U * static_cast<unsigned>(quad);
        const std::uint32_t wA0 = (quad & 1) == 0 ? qlA00 : qlA10;
        const std::uint32_t wA1 = (quad & 1) == 0 ? qlA01 : qlA11;
        const std::uint32_t wB0 = (quad & 1) == 0 ? qlB00 : qlB10;
        const std::uint32_t wB1 = (quad & 1) == 0 ? qlB01 : qlB11;

        const int sb0 = (8 * half_128) + (2 * quad);
        {
          const std::uint32_t a0 = pack_q6(wA0, qhA0, ql_shift, qh_shift);
          const std::uint32_t a1 = pack_q6(wB0, qhB0, ql_shift, qh_shift);
          const float scA = static_cast<float>(bA->scales[sb0]);
          const float scB = static_cast<float>(bB->scales[sb0]);
          {
            int d0, d1, d2, d3;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
                : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                : "r"(a0), "r"(a1), "r"(b0_0), "r"(0), "r"(0), "r"(0), "r"(0));
            sd0 = fmaf(scA, d8_0 * static_cast<float>(d0), sd0);
            sd1 = fmaf(scA, d8_1 * static_cast<float>(d1), sd1);
            sd2 = fmaf(scB, d8_0 * static_cast<float>(d2), sd2);
            sd3 = fmaf(scB, d8_1 * static_cast<float>(d3), sd3);
          }
          if constexpr (kNTiles == 2) {
            int d0, d1, d2, d3;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
                : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                : "r"(a0), "r"(a1), "r"(b1_0), "r"(0), "r"(0), "r"(0), "r"(0));
            sd4 = fmaf(scA, d8_2 * static_cast<float>(d0), sd4);
            sd5 = fmaf(scA, d8_3 * static_cast<float>(d1), sd5);
            sd6 = fmaf(scB, d8_2 * static_cast<float>(d2), sd6);
            sd7 = fmaf(scB, d8_3 * static_cast<float>(d3), sd7);
          }
        }
        {
          const std::uint32_t a0 = pack_q6(wA1, qhA1, ql_shift, qh_shift);
          const std::uint32_t a1 = pack_q6(wB1, qhB1, ql_shift, qh_shift);
          const float scA = static_cast<float>(bA->scales[sb0 + 1]);
          const float scB = static_cast<float>(bB->scales[sb0 + 1]);
          {
            int d0, d1, d2, d3;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
                : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                : "r"(a0), "r"(a1), "r"(b0_1), "r"(0), "r"(0), "r"(0), "r"(0));
            sd0 = fmaf(scA, d8_0 * static_cast<float>(d0), sd0);
            sd1 = fmaf(scA, d8_1 * static_cast<float>(d1), sd1);
            sd2 = fmaf(scB, d8_0 * static_cast<float>(d2), sd2);
            sd3 = fmaf(scB, d8_1 * static_cast<float>(d3), sd3);
          }
          if constexpr (kNTiles == 2) {
            int d0, d1, d2, d3;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
                : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                : "r"(a0), "r"(a1), "r"(b1_1), "r"(0), "r"(0), "r"(0), "r"(0));
            sd4 = fmaf(scA, d8_2 * static_cast<float>(d0), sd4);
            sd5 = fmaf(scA, d8_3 * static_cast<float>(d1), sd5);
            sd6 = fmaf(scB, d8_2 * static_cast<float>(d2), sd6);
            sd7 = fmaf(scB, d8_3 * static_cast<float>(d3), sd7);
          }
        }
      }
    }
    acc[0] = fmaf(dA, sd0, acc[0]);
    acc[1] = fmaf(dA, sd1, acc[1]);
    acc[2] = fmaf(dB, sd2, acc[2]);
    acc[3] = fmaf(dB, sd3, acc[3]);
    if constexpr (kNTiles == 2) {
      acc[4] = fmaf(dA, sd4, acc[4]);
      acc[5] = fmaf(dA, sd5, acc[5]);
      acc[6] = fmaf(dB, sd6, acc[6]);
      acc[7] = fmaf(dB, sd7, acc[7]);
    }
  };

  float acc_w[4 * kNTiles] = {};
  float acc_g[kGlu ? (4 * kNTiles) : 1] = {};
  const auto* w_rowA =
      static_cast<const block_q6_K*>(a.w) + (static_cast<std::size_t>(row0 + group) * a.stride_row);
  const auto* w_rowB = w_rowA + (static_cast<std::size_t>(8) * a.stride_row);
  const auto* g_rowA = kGlu ? (static_cast<const block_q6_K*>(a.g) +
                               (static_cast<std::size_t>(row0 + group) * a.stride_row))
                            : nullptr;
  const auto* g_rowB = kGlu ? (g_rowA + (static_cast<std::size_t>(8) * a.stride_row)) : nullptr;

  for (int kbx = warp; kbx < blocks_per_row; kbx += 4) {
    if constexpr (kPrefetch && Prefetches(GGML_TYPE_Q6_K)) {
      if (slab_bytes > kPrefetchCap && kbx + 4 < blocks_per_row) {
        const int r = lane & 15;
        const int line_off = (lane >> 4) * 128;
        const std::size_t at = ((static_cast<std::size_t>(row0 + r) * a.stride_row +
                                 static_cast<std::size_t>(kbx + 4)) *
                                kBlockBytes) +
                               line_off;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(wbase + at));
        if constexpr (kGlu) {
          asm volatile("prefetch.global.L2 [%0];" ::"l"(gbase + at));
        }
      }
    }
    const int kby = kbx * (qk / QK8_1);
    compute_block(w_rowA + kbx, w_rowB + kbx, kby, acc_w);
    if constexpr (kGlu) {
      compute_block(g_rowA + kbx, g_rowB + kbx, kby, acc_g);
    }
  }

  ggml_cuda_pdl_lc();

  red[warp][0][group][2 * t] = acc_w[0];
  red[warp][0][group][(2 * t) + 1] = acc_w[1];
  red[warp][0][group + 8][2 * t] = acc_w[2];
  red[warp][0][group + 8][(2 * t) + 1] = acc_w[3];
  if constexpr (kNTiles == 2) {
    red[warp][0][group][8 + (2 * t)] = acc_w[4];
    red[warp][0][group][8 + (2 * t) + 1] = acc_w[5];
    red[warp][0][group + 8][8 + (2 * t)] = acc_w[6];
    red[warp][0][group + 8][8 + (2 * t) + 1] = acc_w[7];
  }
  if constexpr (kGlu) {
    red[warp][1][group][2 * t] = acc_g[0];
    red[warp][1][group][(2 * t) + 1] = acc_g[1];
    red[warp][1][group + 8][2 * t] = acc_g[2];
    red[warp][1][group + 8][(2 * t) + 1] = acc_g[3];
    if constexpr (kNTiles == 2) {
      red[warp][1][group][8 + (2 * t)] = acc_g[4];
      red[warp][1][group][8 + (2 * t) + 1] = acc_g[5];
      red[warp][1][group + 8][8 + (2 * t)] = acc_g[6];
      red[warp][1][group + 8][8 + (2 * t) + 1] = acc_g[7];
    }
  }
  __syncthreads();

  const int out_row = tid >> 3;
  const int out_tok_lo = tid & 7;
#pragma unroll
  for (int tile = 0; tile < kNTiles; ++tile) {
    const int out_tok = (tile * 8) + out_tok_lo;
    if (out_tok < tokens) {
      const float up = red[0][0][out_row][out_tok] + red[1][0][out_row][out_tok] +
                       red[2][0][out_row][out_tok] + red[3][0][out_row][out_tok];
      float val = up;
      if constexpr (kGlu) {
        const float gate = red[0][1][out_row][out_tok] + red[1][1][out_row][out_tok] +
                           red[2][1][out_row][out_tok] + red[3][1][out_row][out_tok];
        val = Glu(a.glu, gate, up, a.limit);
      }
      a.dst[(out_tok * a.dst_token) + row0 + out_row] = val;
    }
  }
#else
  (void)a;
#endif
}

struct Variant {
  const char* name;
  int rows;
  int warps;
  int pass;
  bool warp_rows;
};

// The configurations built. The default picks among them by shape
// (DefaultVariant), from measurements on the GB10 (benchmarks/vecq_bench.cc).
constexpr Variant kVariants[] = {
    {"block r1 w4 p1", 1, 4, 1, false},     {"block r1 w8 p1", 1, 8, 1, false},
    {"block r2 w4 p1", 2, 4, 1, false},     {"warp r1 w4 p1", 1, 4, 1, true},
    {"warp r2 w4 p1", 2, 4, 1, true},       {"warp r4 w2 p1", 4, 2, 1, true},
    {"block r1 w4 p4", 1, 4, 4, false},     {"block r2 w4 p4", 2, 4, 4, false},
    {"warp r2 w4 p4", 2, 4, 4, true},       {"warp r1 w4 p4", 1, 4, 4, true},
    {"block r4 w4 p1", 4, 4, 1, false},     {"block r1 w8 p4", 1, 8, 4, false},
    {"warp r4 w2 p4", 4, 2, 4, true},       {"block r4 w4 p4", 4, 4, 4, false},
    {"block r2 w2 p4", 2, 2, 4, false},     {"block r1 w2 p4", 1, 2, 4, false},
    {"mma m16n8 w4 p16", 16, 4, 16, false}, {"block r1 w4 p16", 1, 4, 16, false},
    {"warp r2 w4 p2", 2, 4, 2, true},
};

// The four-token sibling of each one-token configuration: the same rows,
// warps and form, so every token's sums take the one-token launch's
// arithmetic bit for bit (each (token, row) sum is independent of the
// others a pass computes), while a pass reads each weight block once for
// four tokens. A wave of one-row steps (SetVecQOneToken) takes it for its
// dense products without a GLU (RunVecQ).
int FourTokenSibling(int variant) {
  switch (variant) {
    case 0:
      return 6;
    case 1:
      return 11;
    case 2:
      return 7;
    case 3:
      return 9;
    case 4:
      return 8;
    case 5:
      return 12;
    case 10:
      return 13;
    default:
      return variant;  // already four tokens a pass
  }
}

// The two-token sibling of a one-token warp-rows configuration for sparse
// routed MoE (tokens * used * 4 <= n_experts): halves the accumulator register
// footprint so P=2 fits at 6 blocks/SM (24 warps/SM, <=85 regs) while any rare
// expert with n > 2 cleanly takes ceil(n / 2) passes with identical arithmetic.
int TwoTokenSibling(int variant) {
  if (variant == 4) {
    return 18;
  }
  return FourTokenSibling(variant);
}
constexpr int kVariantCount = static_cast<int>(sizeof(kVariants) / sizeof(kVariants[0]));

template <ggml_type type, int R, int W, int P, bool kWarpRows>
void Launch(const VecQDesc& d, cudaStream_t stream) {
  // Routed: a block row per (token, slot) pair, most of which find their
  // expert owned by another; dense: one; grouped: one per group.
  const int slots = d.ids != nullptr ? d.used * d.tokens : d.used;
  const int rows_per_block = kWarpRows ? R * W : R;
  const dim3 grid(static_cast<unsigned>((d.nrows + rows_per_block - 1) / rows_per_block),
                  static_cast<unsigned>(slots));
  const dim3 block(32, W);
  const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
  const bool has_bias = d.w_bias != nullptr || d.g_bias != nullptr;
  if constexpr (P == 1) {
    if (has_bias) {
      if (d.g != nullptr) {
        ggml_cuda_kernel_launch(
            Prefetching() ? VecQKernel<type, R, W, P, true, kWarpRows, true, false, true>
                          : VecQKernel<type, R, W, P, true, kWarpRows, true, false, false>,
            params, d);
      } else {
        ggml_cuda_kernel_launch(
            Prefetching() ? VecQKernel<type, R, W, P, false, kWarpRows, true, false, true>
                          : VecQKernel<type, R, W, P, false, kWarpRows, true, false, false>,
            params, d);
      }
      return;
    }
  }
  if (d.g != nullptr) {
    ggml_cuda_kernel_launch(Prefetching()
                                ? VecQKernel<type, R, W, P, true, kWarpRows, false, false, true>
                                : VecQKernel<type, R, W, P, true, kWarpRows, false, false, false>,
                            params, d);
  } else {
    if constexpr ((type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q6_K) && !kWarpRows && W == 4 &&
                  (R == 4 || R == 1) && (P == 1 || P == 4 || P == 16)) {
      using base::operator""_MiB;
      const base::Bytes weight_bytes(static_cast<std::uint64_t>(d.nrows) *
                                     static_cast<std::uint64_t>(d.stride_row) *
                                     static_cast<std::uint64_t>(ggml_cuda_type_traits<type>::bs));
      if (d.ids == nullptr && d.tokens <= P && weight_bytes > 4_MiB) {
        ggml_cuda_kernel_launch(Prefetching()
                                    ? VecQKernel<type, R, W, P, false, false, false, true, true>
                                    : VecQKernel<type, R, W, P, false, false, false, true, false>,
                                params, d);
        return;
      }
    }
    ggml_cuda_kernel_launch(Prefetching()
                                ? VecQKernel<type, R, W, P, false, kWarpRows, false, false, true>
                                : VecQKernel<type, R, W, P, false, kWarpRows, false, false, false>,
                            params, d);
  }
}

template <ggml_type type>
void LaunchVariant(const VecQDesc& d, int variant, cudaStream_t stream) {
  switch (variant) {
    case 0:
      Launch<type, 1, 4, 1, false>(d, stream);
      break;
    case 1:
      Launch<type, 1, 8, 1, false>(d, stream);
      break;
    case 2:
      Launch<type, 2, 4, 1, false>(d, stream);
      break;
    case 3:
      Launch<type, 1, 4, 1, true>(d, stream);
      break;
    case 4:
      Launch<type, 2, 4, 1, true>(d, stream);
      break;
    case 5:
      Launch<type, 4, 2, 1, true>(d, stream);
      break;
    case 6:
      Launch<type, 1, 4, 4, false>(d, stream);
      break;
    case 7:
      Launch<type, 2, 4, 4, false>(d, stream);
      break;
    case 8:
      Launch<type, 2, 4, 4, true>(d, stream);
      break;
    case 9:
      Launch<type, 1, 4, 4, true>(d, stream);
      break;
    case 10:
      Launch<type, 4, 4, 1, false>(d, stream);
      break;
    case 11:
      Launch<type, 1, 8, 4, false>(d, stream);
      break;
    case 12:
      Launch<type, 4, 2, 4, true>(d, stream);
      break;
    case 13:
      Launch<type, 4, 4, 4, false>(d, stream);
      break;
    case 14:
      Launch<type, 2, 2, 4, false>(d, stream);
      break;
    case 15:
      Launch<type, 1, 2, 4, false>(d, stream);
      break;
    case 16:
      if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        const dim3 grid(static_cast<unsigned>(d.nrows / 16), 1U);
        const dim3 block(32U, 4U);
        const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
        if (d.tokens <= 8) {
          if (d.g != nullptr) {
            ggml_cuda_kernel_launch(Prefetching() ? VecQMmaKernel<type, true, 8, true>
                                                  : VecQMmaKernel<type, true, 8, false>,
                                    params, d);
          } else {
            ggml_cuda_kernel_launch(Prefetching() ? VecQMmaKernel<type, false, 8, true>
                                                  : VecQMmaKernel<type, false, 8, false>,
                                    params, d);
          }
        } else {
          if (d.g != nullptr) {
            ggml_cuda_kernel_launch(Prefetching() ? VecQMmaKernel<type, true, 16, true>
                                                  : VecQMmaKernel<type, true, 16, false>,
                                    params, d);
          } else {
            ggml_cuda_kernel_launch(Prefetching() ? VecQMmaKernel<type, false, 16, true>
                                                  : VecQMmaKernel<type, false, 16, false>,
                                    params, d);
          }
        }
      } else if constexpr (type == GGML_TYPE_Q6_K) {
        const dim3 grid(static_cast<unsigned>(d.nrows / 16), 1U);
        const dim3 block(32U, 4U);
        const ggml_cuda_kernel_launch_params params(grid, block, 0, stream);
        if (d.tokens <= 8) {
          if (d.g != nullptr) {
            ggml_cuda_kernel_launch(
                Prefetching() ? VecQMmaQ6KKernel<true, 8, true> : VecQMmaQ6KKernel<true, 8, false>,
                params, d);
          } else {
            ggml_cuda_kernel_launch(Prefetching() ? VecQMmaQ6KKernel<false, 8, true>
                                                  : VecQMmaQ6KKernel<false, 8, false>,
                                    params, d);
          }
        } else {
          if (d.g != nullptr) {
            ggml_cuda_kernel_launch(Prefetching() ? VecQMmaQ6KKernel<true, 16, true>
                                                  : VecQMmaQ6KKernel<true, 16, false>,
                                    params, d);
          } else {
            ggml_cuda_kernel_launch(Prefetching() ? VecQMmaQ6KKernel<false, 16, true>
                                                  : VecQMmaQ6KKernel<false, 16, false>,
                                    params, d);
          }
        }
      }
      break;
    case 17:
      if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K ||
                    type == GGML_TYPE_Q8_0) {
        Launch<type, 1, 4, 16, false>(d, stream);
      }
      break;
    case 18:
      Launch<type, 2, 4, 2, true>(d, stream);
      break;
    default:
      return;
  }
}

template <ggml_type type>
int LanesPerRow(int k) {
  constexpr int qk = ggml_cuda_type_traits<type>::qk;
  constexpr int qi = ggml_cuda_type_traits<type>::qi;
  return (k / qk) * (qi / VdrOf(type));
}

int LanesPerRowOf(ggml_type type, int k) {
  switch (type) {
    case GGML_TYPE_Q4_0:
      return LanesPerRow<GGML_TYPE_Q4_0>(k);
    case GGML_TYPE_Q4_1:
      return LanesPerRow<GGML_TYPE_Q4_1>(k);
    case GGML_TYPE_Q5_0:
      return LanesPerRow<GGML_TYPE_Q5_0>(k);
    case GGML_TYPE_Q5_1:
      return LanesPerRow<GGML_TYPE_Q5_1>(k);
    case GGML_TYPE_Q8_0:
      return LanesPerRow<GGML_TYPE_Q8_0>(k);
    case GGML_TYPE_Q2_K:
      return LanesPerRow<GGML_TYPE_Q2_K>(k);
    case GGML_TYPE_IQ2_XXS:
      return LanesPerRow<GGML_TYPE_IQ2_XXS>(k);
    case GGML_TYPE_MXFP4:
      return LanesPerRow<GGML_TYPE_MXFP4>(k);
    case GGML_TYPE_Q4_K:
      return LanesPerRow<GGML_TYPE_Q4_K>(k);
    case GGML_TYPE_Q5_K:
      return LanesPerRow<GGML_TYPE_Q5_K>(k);
    case GGML_TYPE_Q6_K:
      return LanesPerRow<GGML_TYPE_Q6_K>(k);
    case GGML_TYPE_IQ2_XS:
      return LanesPerRow<GGML_TYPE_IQ2_XS>(k);
    case GGML_TYPE_IQ3_XXS:
      return LanesPerRow<GGML_TYPE_IQ3_XXS>(k);
    case GGML_TYPE_Q3_K:
      return LanesPerRow<GGML_TYPE_Q3_K>(k);
    case GGML_TYPE_IQ2_S:
      return LanesPerRow<GGML_TYPE_IQ2_S>(k);
    case GGML_TYPE_IQ3_S:
      return LanesPerRow<GGML_TYPE_IQ3_S>(k);
    case GGML_TYPE_IQ4_NL:
      return LanesPerRow<GGML_TYPE_IQ4_NL>(k);
    case GGML_TYPE_IQ4_XS:
      return LanesPerRow<GGML_TYPE_IQ4_XS>(k);
    default:
      return 0;
  }
}

// Incumbent GB10 scalar MMVQ schedule (pinned mmvq.cu d812350):
// calc_nwarps, should_use_small_k and should_halve_iters. LanesPerRowOf
// uses that source's qk/qi/VDR traits; these are encoding rules, not model
// or measured-shape eligibility. The caller restricts this to GB10/no IDs.
int ScalarMmvqVariant(ggml_type type, const VecQDesc& d) {
  const int lanes = LanesPerRowOf(type, d.ncols_x);
  // Upstream excludes these two IQ types from small-K on Turing and newer.
  if (lanes < 128 && type != GGML_TYPE_IQ3_XXS && type != GGML_TYPE_IQ3_S) {
    // R batches independent rows, without changing a row's partial sums.
    // For an output tail use R=1, avoiding upstream's padded weight reads.
    return d.nrows % 4 == 0 ? 10 : 0;
  }
  // The GB10 table only doubles these encodings' baseline four warps.
  switch (type) {
    case GGML_TYPE_Q4_0:
    case GGML_TYPE_Q4_1:
    case GGML_TYPE_Q5_0:
    case GGML_TYPE_Q5_1:
    case GGML_TYPE_Q8_0:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
    case GGML_TYPE_IQ4_NL: {
      const int trips = (lanes + 127) / 128;
      const int wide_trips = (trips + 1) / 2;
      const int idle = 2 * wide_trips - trips;
      return idle * 8 <= 2 * wide_trips ? 1 : 0;
    }
    default:
      return 0;
  }
}

// The default schedule for a shape: the first row of kSchedules that the
// launch matches. The rows are measured data (benchmarks/vecq_bench.cc on
// the GB10; docs/experiments/dsv4-decode/ and qwen38-gguf/), not model
// names: a device class, the product's form, its token count, its weight
// encodings, whether it has a GLU, its rows' length in 128-lane passes (and
// whether they are whole 256-value steps) and the output rows it needs.
enum class SchedDevice : std::uint8_t { kAny, kGb10, kAmperePlus };
enum class SchedForm : std::uint8_t {
  kDense,    // no ids (one matrix, or grouped matrices)
  kOneSlot,  // dense with one matrix
  kGrouped,  // dense with 2..256 grouped matrices
  kRouted,   // ids
};
enum class SchedGlu : std::uint8_t { kAny, kWith, kWithout };
// Weight encodings, as a bit set by ggml_type.
constexpr std::uint64_t Types(std::initializer_list<ggml_type> types) {
  std::uint64_t bits = 0;
  for (const ggml_type t : types) bits |= std::uint64_t{1} << static_cast<unsigned>(t);
  return bits;
}
constexpr std::uint64_t kAnyType = ~std::uint64_t{0};
constexpr std::uint64_t kKQuants = Types({GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K});
// The low-bit types of the community GGUFs' routed experts.
constexpr std::uint64_t kGgufExperts =
    Types({GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q3_K});
constexpr int kScalarMmvq = -2;  // ScalarMmvqVariant: upstream's one-column schedule

struct Schedule {
  SchedDevice device = SchedDevice::kAny;
  SchedForm form = SchedForm::kDense;
  int tokens_min = 1, tokens_max = INT32_MAX;
  std::uint64_t types = kAnyType;
  SchedGlu glu = SchedGlu::kAny;
  int passes_min = 0, passes_max = INT32_MAX;  // the row's 128-lane passes
  bool unaligned = false;                      // rows not whole 256-value steps only
  int rows_multiple = 1;                       // output rows a multiple of this
  int rows_min = 0;                            // minimum output rows
  int variant = 0;
};

// In order; the last row of each form takes the rest.
constexpr Schedule kSchedules[] = {
    // GB10 single-token wide dense Q4_K / Q5_K GLU (e.g. Qwen3.8-27B 5120x17408
    // gate+up): 128-bit cp.async.cg double-buffered SMEM + INT8 Tensor-Core MMA
    // hits ~227.7 GB/s (440 us, 96.9% of GB10 peak) vs 205.2 GB/s (489 us) for
    // scalar VecQGluQ8Kernel, while keeping bit-exact row-invariant 4-warp K-order.
    {.device = SchedDevice::kGb10,
     .form = SchedForm::kOneSlot,
     .tokens_min = 1,
     .tokens_max = 1,
     .types = Types({GGML_TYPE_Q4_K, GGML_TYPE_Q5_K}),
     .glu = SchedGlu::kWith,
     .passes_max = 6,
     .rows_multiple = 16,
     .variant = 16},
    // Ampere+ (sm_80+, including GB10 and RTX 3080 Ti) dense Q4_K / Q5_K / Q6_K
    // at 2..16 tokens (multiples of 16 output rows): m16n8k32 / m16n8k16 INT8
    // Tensor-Core kernel with coalesced 128-bit weight loads, prologue linear
    // L2 prefetch, single weight pass through 16 tokens, and fixed 4-warp
    // K-reduction order. Per-device passes/min_rows gating is applied in
    // DefaultVariant so GB10 thresholds stay unchanged while sm_86 unlocks from
    // N >= 2048 and K <= 12288.
    {.device = SchedDevice::kAmperePlus,
     .form = SchedForm::kOneSlot,
     .tokens_min = 2,
     .tokens_max = 16,
     .types = Types({GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}),
     .passes_max = 8,
     .rows_multiple = 16,
     .variant = 16},
    // Large Q8_0 / Q6_K / Q5_K / Q4_K / Q4_0 single-token dense projections
    // (e.g. 128K-262K-vocab lm_head): on GB10, 4 rows per CTA with 4 warps
    // (variant 10: block r4 w4 p1 + evict_first) preserves the 4-warp K-reduction
    // tree; on non-GB10 (e.g. sm_86), warp r4 w2 p1 (variant 5) saturates 842-847
    // GB/s at t=1 and pairs via FourTokenSibling(5)==12 (warp r4 w2 p4) to hit
    // 818-825 GB/s at t=4 (vs 522 GB/s for block r4 w4 p4).
    {.device = SchedDevice::kGb10,
     .form = SchedForm::kOneSlot,
     .tokens_max = 1,
     .types =
         Types({GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_K, GGML_TYPE_Q4_0}),
     .glu = SchedGlu::kWithout,
     .rows_multiple = 4,
     .rows_min = 65536,
     .variant = 10},
    {.device = SchedDevice::kAny,
     .form = SchedForm::kOneSlot,
     .tokens_max = 1,
     .types =
         Types({GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_K, GGML_TYPE_Q4_0}),
     .glu = SchedGlu::kWithout,
     .rows_multiple = 8,
     .rows_min = 65536,
     .variant = 5},
    {.device = SchedDevice::kAny,
     .form = SchedForm::kOneSlot,
     .tokens_max = 1,
     .types =
         Types({GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_K, GGML_TYPE_Q4_0}),
     .glu = SchedGlu::kWithout,
     .rows_multiple = 4,
     .rows_min = 65536,
     .variant = 10},
    // Multi-token sibling (2..8 tokens) for wide dense projections (e.g. 262K
    // lm_head in multi-owner C2/C4 draft/decode): 4 rows per CTA with 4 warps
    // and 4 tokens per pass (variant 13: block r4 w4 p4 + evict_first),
    // preserving the exact 4-warp K-reduction tree of variant 0 / 7 / 10.
    {.device = SchedDevice::kGb10,
     .form = SchedForm::kOneSlot,
     .tokens_min = 2,
     .tokens_max = 8,
     .types =
         Types({GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_K, GGML_TYPE_Q4_0}),
     .glu = SchedGlu::kWithout,
     .rows_multiple = 4,
     .rows_min = 65536,
     .variant = 13},
    // Grouped GB10 products (e.g. absorbed MLA w_kb / w_vb): warp-rows (8 rows
    // per CTA, 0 SMEM reduction, all 4 warps active on short K=192..512) with
    // P=1 at 1 token (v4/v3) and P=4 at 2..8 tokens (v8/v9). FourTokenSibling(4)
    // == 8 preserves bit-identical C1/C2/C4 reduction order.
    {.device = SchedDevice::kGb10,
     .form = SchedForm::kGrouped,
     .tokens_max = 1,
     .rows_multiple = 2,
     .variant = 4},
    {.device = SchedDevice::kGb10, .form = SchedForm::kGrouped, .tokens_max = 1, .variant = 3},
    {.device = SchedDevice::kGb10,
     .form = SchedForm::kGrouped,
     .tokens_min = 2,
     .tokens_max = 8,
     .rows_multiple = 2,
     .variant = 8},
    {.device = SchedDevice::kGb10,
     .form = SchedForm::kGrouped,
     .tokens_min = 2,
     .tokens_max = 8,
     .variant = 9},
    // The GB10's one-column dense products: four warps a row (variant 0), matching
    // the 4-warp reduction order of multi-column VecQ (variant 7) and MMVQ at
    // 2..4 columns so C1/C2/C4 stay bit-exact through downstream Q8_1 quantizations.
    {.device = SchedDevice::kGb10, .tokens_max = 1, .variant = 0},
    // Its multi-column schedule: four warps reduce columns 2..8 (four a pass:
    // one pass of eight measured slower, the second pass's weights coming from
    // L2; docs/experiments/vecq-columns) so columns 1..8 share the exact same
    // 4-warp reduction tree as 1-column VecQ (variant 0) and 9..32-column
    // MMVQ (nwarps=4), two output rows a block (odd row counts the one-row
    // tail-safe form). Grouped and routed work keep their own.
    {.device = SchedDevice::kGb10,
     .form = SchedForm::kOneSlot,
     .tokens_min = 2,
     .tokens_max = 8,
     .rows_multiple = 2,
     .variant = 7},
    {.device = SchedDevice::kGb10,
     .form = SchedForm::kOneSlot,
     .tokens_min = 2,
     .tokens_max = 8,
     .variant = 6},
    // Narrow or long-K GB10 dense K-quants & Q8_0 at 9..16 tokens (C4 verify):
    // single weight pass across all 16 tokens with 4 warps (bit-exact with
    // 1-column variant 0 and 2..8-column variant 7 / MMVQ).
    {.device = SchedDevice::kGb10,
     .form = SchedForm::kOneSlot,
     .tokens_min = 9,
     .tokens_max = 16,
     .types = kKQuants | Types({GGML_TYPE_Q8_0}),
     .variant = 17},
    // Routed GGUF experts at one token: short-K (<= 1 pass, e.g. IQ2_S K=2560
    // = 80 lanes) uses warp r1 w4 p1 (v3) so all 32 lanes work with zero SMEM
    // reduction; down uses two rows a warp (v4), longer-K gate+up keeps v0.
    {.form = SchedForm::kRouted,
     .tokens_max = 1,
     .types = kGgufExperts,
     .glu = SchedGlu::kWithout,
     .rows_multiple = 2,
     .variant = 4},
    {.form = SchedForm::kRouted,
     .tokens_max = 1,
     .types = kGgufExperts,
     .passes_max = 1,
     .variant = 3},
    {.form = SchedForm::kRouted, .tokens_max = 1, .types = kGgufExperts, .variant = 0},
    // Dense rows shorter than one pass and not whole 256-value steps (320-
    // and 640-value rows): four rows a block.
    {.tokens_max = 1, .passes_max = 1, .unaligned = true, .rows_multiple = 4, .variant = 10},
    // Routed products:
    // - Multi-token routed products (T >= 2) share expert weight reads across up
    //   to 4 tokens per pass (P=4) using warp-rows (no shared-memory reduction):
    //   warp r2 w4 p4 (v8) or warp r1 w4 p4 (v9) for odd row counts.
    //   On GB10 this beats P=1 by 5-17% across MXFP4, Q4_K and Q8_0 MoEs.
    // - One-token routed products: K-quant GLU and MXFP4 use warp r2 w4 p1 (v4);
    //   other one-token routed products keep block r2 w4 p1 (v2).
    {.form = SchedForm::kRouted,
     .tokens_min = 2,
     .types = Types({GGML_TYPE_IQ2_XXS}),
     .rows_multiple = 2,
     .variant = 8},
    {.form = SchedForm::kRouted,
     .tokens_min = 2,
     .types = Types({GGML_TYPE_IQ2_XXS}),
     .variant = 9},
    {.form = SchedForm::kRouted,
     .tokens_max = 1,
     .types = Types({GGML_TYPE_IQ2_XXS}),
     .variant = 3},
    {.form = SchedForm::kRouted,
     .tokens_max = 1,
     .types = Types({GGML_TYPE_Q2_K}),
     .rows_multiple = 2,
     .variant = 4},
    {.form = SchedForm::kRouted, .tokens_max = 1, .types = Types({GGML_TYPE_Q2_K}), .variant = 3},
    {.form = SchedForm::kRouted,
     .tokens_min = 2,
     .types =
         Types({GGML_TYPE_MXFP4, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_0,
                GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
                GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL}) |
         kKQuants,
     .rows_multiple = 2,
     .variant = 8},
    {.form = SchedForm::kRouted,
     .tokens_min = 2,
     .types =
         Types({GGML_TYPE_MXFP4, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_0,
                GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
                GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL}) |
         kKQuants,
     .variant = 9},
    {.form = SchedForm::kRouted,
     .tokens_max = 1,
     .types = kKQuants,
     .rows_multiple = 2,
     .variant = 4},
    {.form = SchedForm::kRouted,
     .tokens_max = 1,
     .types = Types({GGML_TYPE_MXFP4}),
     .rows_multiple = 2,
     .variant = 4},
    {.form = SchedForm::kRouted, .tokens_max = 1, .types = Types({GGML_TYPE_MXFP4}), .variant = 3},
    {.form = SchedForm::kRouted, .rows_multiple = 2, .variant = 4},
    {.form = SchedForm::kRouted, .variant = 0},
    // Dense, one token (non-GB10, e.g. sm_86): four warps/CTA beats eight
    // warps/CTA by 22-43% on K-quants. warp r2 w4 p1 (variant 4) gives 2x
    // activation reuse, zero SMEM reduction, and pairs via FourTokenSibling(4)==8
    // (warp r2 w4 p4) for bit-exact multi-owner C2/C4 decode (614 GB/s on Q6_K
    // 8192x2048, 729 GB/s on Q8_0 2048x8192 GLU); long-K non-K-quants (e.g. Q8_0
    // K=8192) split each row across 4 warps (variant 0 -> FourTokenSibling 6).
    {.tokens_max = 1, .types = kKQuants, .rows_multiple = 8, .variant = 4},
    {.tokens_max = 1, .passes_max = 2, .rows_multiple = 8, .variant = 4},
    {.tokens_max = 1, .passes_max = 2, .rows_multiple = 4, .variant = 3},
    {.tokens_max = 1, .variant = 0},
    // Dense, several tokens (non-GB10, e.g. sm_86): always share weight reads
    // across up to 4 tokens per pass (P=4). warp r2 w4 p4 (variant 8, zero
    // SMEM reduction, 2x activation reuse across 2 rows/warp) saturates sm_86
    // GDDR6X (821 GB/s on Q8_0 2048x128256, 614 GB/s on Q6_K 8192x2048);
    // odd row counts fall back to warp r1 w4 p4 (variant 9) or block r1 w4 p4
    // (variant 6).
    {.rows_multiple = 8, .variant = 8},
    {.rows_multiple = 4, .variant = 9},
    {.variant = 6},
};

bool OnGb10() {
  const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
  return GGML_CUDA_CC_IS_NVIDIA(cc) &&
         ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_BLACKWELL;
}

bool OnAmperePlus() {
  const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
  return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE;
}

int DefaultVariant(ggml_type type, const VecQDesc& d) {
  const bool routed = d.ids != nullptr;
  const bool has_bias = d.w_bias != nullptr || d.g_bias != nullptr;
  const int lanes = LanesPerRowOf(type, d.ncols_x);
  const int passes = (lanes + 127) / 128;
  const std::uint64_t bit = std::uint64_t{1} << static_cast<unsigned>(type);
  // The device is asked only when a row needs it (dense, up to 8 tokens).
  std::optional<bool> gb10;
  for (const Schedule& r : kSchedules) {
    const bool form = r.form == SchedForm::kRouted    ? routed
                      : r.form == SchedForm::kOneSlot ? !routed && d.used == 1
                      : r.form == SchedForm::kGrouped ? !routed && d.used > 1
                                                      : !routed;
    if (!form || d.tokens < r.tokens_min || d.tokens > r.tokens_max || (r.types & bit) == 0 ||
        (r.glu == SchedGlu::kWith && d.g == nullptr) ||
        (r.glu == SchedGlu::kWithout && d.g != nullptr) || passes < r.passes_min ||
        passes > r.passes_max || (r.unaligned && d.ncols_x % 256 == 0) ||
        d.nrows % r.rows_multiple != 0 || d.nrows < r.rows_min ||
        (has_bias && r.variant >= 0 && kVariants[r.variant].pass != 1)) {
      continue;
    }
    if (r.variant == 16) {
      if (!gb10) gb10 = OnGb10();
      if (*gb10 && passes > 6) {
        continue;
      }
      const int min_rows = *gb10
                               ? ((type == GGML_TYPE_Q6_K)
                                      ? 32768
                                      : ((d.g != nullptr || type == GGML_TYPE_Q5_K) ? 4096 : 8192))
                               : ((type == GGML_TYPE_Q6_K && d.g == nullptr) ? 32768 : 2048);
      const bool aligned =
          (type == GGML_TYPE_Q6_K)
              ? ((reinterpret_cast<std::uintptr_t>(d.w) & 1U) == 0 &&
                 (d.g == nullptr || (reinterpret_cast<std::uintptr_t>(d.g) & 1U) == 0))
              : ((reinterpret_cast<std::uintptr_t>(d.w) & 15U) == 0 &&
                 (d.g == nullptr || (reinterpret_cast<std::uintptr_t>(d.g) & 15U) == 0));
      if (d.nrows < min_rows || !aligned) {
        continue;
      }
    }
    if (r.device == SchedDevice::kGb10) {
      if (!gb10) gb10 = OnGb10();
      if (!*gb10) continue;
    } else if (r.device == SchedDevice::kAmperePlus) {
      if (!OnAmperePlus()) continue;
    }
    if (r.variant == 8 && routed && d.tokens >= 2 && !has_bias && d.n_experts > 0 &&
        (static_cast<std::int64_t>(d.tokens) * d.used * 4) <= d.n_experts) {
      return 18;
    }
    return r.variant == kScalarMmvq ? ScalarMmvqVariant(type, d) : r.variant;
  }
  return 0;
}

}  // namespace

int VecQVariants() { return kVariantCount; }

std::string VecQVariantName(int variant) {
  return variant >= 0 && variant < kVariantCount ? kVariants[variant].name : "default";
}

bool LaunchVecQ(ggml_type type, const VecQDesc& d, int variant, cudaStream_t stream) {
  if (variant < 0) {
    variant = DefaultVariant(type, d);
  }
  if (variant >= kVariantCount) {
    return false;
  }
  const Variant& v = kVariants[variant];
  // A block reads whole rows: R rows from row0 must exist.
  if (d.nrows % v.rows != 0) {
    return false;
  }
  // Routed bias epilogue is only instantiated for P == 1 variants.
  if ((d.w_bias != nullptr || d.g_bias != nullptr) && v.pass != 1) {
    return false;
  }
  if (variant == 16) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool mma_type =
        type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
    const bool aligned =
        (type == GGML_TYPE_Q6_K)
            ? ((reinterpret_cast<std::uintptr_t>(d.w) & 1U) == 0 &&
               (d.g == nullptr || (reinterpret_cast<std::uintptr_t>(d.g) & 1U) == 0))
            : ((reinterpret_cast<std::uintptr_t>(d.w) & 15U) == 0 &&
               (d.g == nullptr || (reinterpret_cast<std::uintptr_t>(d.g) & 15U) == 0));
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || !mma_type || d.ids != nullptr ||
        d.used != 1 || d.tokens < 1 || d.tokens > 16 || !aligned) {
      return false;
    }
  }
  if (variant == 17) {
    const bool p16_type = type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
                          type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0;
    if (!p16_type || d.ids != nullptr || d.used != 1 || d.tokens < 1 || d.tokens > 16) {
      return false;
    }
  }
  switch (type) {
    case GGML_TYPE_Q4_0:
      LaunchVariant<GGML_TYPE_Q4_0>(d, variant, stream);
      break;
    case GGML_TYPE_Q4_1:
      LaunchVariant<GGML_TYPE_Q4_1>(d, variant, stream);
      break;
    case GGML_TYPE_Q5_0:
      LaunchVariant<GGML_TYPE_Q5_0>(d, variant, stream);
      break;
    case GGML_TYPE_Q5_1:
      LaunchVariant<GGML_TYPE_Q5_1>(d, variant, stream);
      break;
    case GGML_TYPE_Q8_0:
      LaunchVariant<GGML_TYPE_Q8_0>(d, variant, stream);
      break;
    case GGML_TYPE_Q2_K:
      LaunchVariant<GGML_TYPE_Q2_K>(d, variant, stream);
      break;
    case GGML_TYPE_IQ2_XXS:
      LaunchVariant<GGML_TYPE_IQ2_XXS>(d, variant, stream);
      break;
    case GGML_TYPE_MXFP4:
      LaunchVariant<GGML_TYPE_MXFP4>(d, variant, stream);
      break;
    case GGML_TYPE_Q4_K:
      LaunchVariant<GGML_TYPE_Q4_K>(d, variant, stream);
      break;
    case GGML_TYPE_Q5_K:
      LaunchVariant<GGML_TYPE_Q5_K>(d, variant, stream);
      break;
    case GGML_TYPE_Q6_K:
      LaunchVariant<GGML_TYPE_Q6_K>(d, variant, stream);
      break;
    case GGML_TYPE_IQ2_XS:
      LaunchVariant<GGML_TYPE_IQ2_XS>(d, variant, stream);
      break;
    case GGML_TYPE_IQ3_XXS:
      LaunchVariant<GGML_TYPE_IQ3_XXS>(d, variant, stream);
      break;
    case GGML_TYPE_Q3_K:
      LaunchVariant<GGML_TYPE_Q3_K>(d, variant, stream);
      break;
    case GGML_TYPE_IQ2_S:
      LaunchVariant<GGML_TYPE_IQ2_S>(d, variant, stream);
      break;
    case GGML_TYPE_IQ3_S:
      LaunchVariant<GGML_TYPE_IQ3_S>(d, variant, stream);
      break;
    case GGML_TYPE_IQ4_NL:
      LaunchVariant<GGML_TYPE_IQ4_NL>(d, variant, stream);
      break;
    case GGML_TYPE_IQ4_XS:
      LaunchVariant<GGML_TYPE_IQ4_XS>(d, variant, stream);
      break;
    default:
      return false;
  }
  return true;
}
bool LaunchVecQGluQ8(ggml_type type, const VecQDesc& d, cudaStream_t stream) {
  if (d.g == nullptr || d.q8_dst == nullptr || d.nrows <= 0 || d.nrows % QK8_1 != 0) {
    return false;
  }
  switch (type) {
    case GGML_TYPE_Q4_0:
      LaunchGluQ8Typed<GGML_TYPE_Q4_0>(d, stream);
      break;
    case GGML_TYPE_Q4_1:
      LaunchGluQ8Typed<GGML_TYPE_Q4_1>(d, stream);
      break;
    case GGML_TYPE_Q5_0:
      LaunchGluQ8Typed<GGML_TYPE_Q5_0>(d, stream);
      break;
    case GGML_TYPE_Q5_1:
      LaunchGluQ8Typed<GGML_TYPE_Q5_1>(d, stream);
      break;
    case GGML_TYPE_Q8_0:
      LaunchGluQ8Typed<GGML_TYPE_Q8_0>(d, stream);
      break;
    case GGML_TYPE_Q2_K:
      LaunchGluQ8Typed<GGML_TYPE_Q2_K>(d, stream);
      break;
    case GGML_TYPE_IQ2_XXS:
      LaunchGluQ8Typed<GGML_TYPE_IQ2_XXS>(d, stream);
      break;
    case GGML_TYPE_MXFP4:
      LaunchGluQ8Typed<GGML_TYPE_MXFP4>(d, stream);
      break;
    case GGML_TYPE_Q4_K:
      LaunchGluQ8Typed<GGML_TYPE_Q4_K>(d, stream);
      break;
    case GGML_TYPE_Q5_K:
      LaunchGluQ8Typed<GGML_TYPE_Q5_K>(d, stream);
      break;
    case GGML_TYPE_Q6_K:
      LaunchGluQ8Typed<GGML_TYPE_Q6_K>(d, stream);
      break;
    case GGML_TYPE_IQ2_XS:
      LaunchGluQ8Typed<GGML_TYPE_IQ2_XS>(d, stream);
      break;
    case GGML_TYPE_IQ3_XXS:
      LaunchGluQ8Typed<GGML_TYPE_IQ3_XXS>(d, stream);
      break;
    case GGML_TYPE_Q3_K:
      LaunchGluQ8Typed<GGML_TYPE_Q3_K>(d, stream);
      break;
    case GGML_TYPE_IQ2_S:
      LaunchGluQ8Typed<GGML_TYPE_IQ2_S>(d, stream);
      break;
    case GGML_TYPE_IQ3_S:
      LaunchGluQ8Typed<GGML_TYPE_IQ3_S>(d, stream);
      break;
    case GGML_TYPE_IQ4_NL:
      LaunchGluQ8Typed<GGML_TYPE_IQ4_NL>(d, stream);
      break;
    case GGML_TYPE_IQ4_XS:
      LaunchGluQ8Typed<GGML_TYPE_IQ4_XS>(d, stream);
      break;
    default:
      return false;
  }
  return true;
}

std::expected<void, KernelFailure> RunVecQGluQ8(LaunchContext& launch, ggml_tensor* vecq,
                                                ggml_tensor* q8_out) {
  if (auto checked = CheckVecQGluQ8(vecq, q8_out); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [vecq, q8_out](ggml_backend_cuda_context& context) {
    const ggml_tensor* w = vecq->src[0];
    const ggml_tensor* q8_in = vecq->src[1];
    const bool routed = vecq->src[2] != nullptr && vecq->src[2]->type == GGML_TYPE_I32;
    const ggml_tensor* ids = routed ? vecq->src[2] : nullptr;
    const int tokens = LlmpOpInt(vecq, 0);
    const bool per_slot = LlmpOpInt(vecq, 1) != 0;
    const int glu = LlmpOpInt(vecq, 2);
    const int bias_flags = LlmpOpInt(vecq, 5);
    const ggml_tensor* gate = nullptr;
    const ggml_tensor* w_bias = nullptr;
    const ggml_tensor* g_bias = nullptr;
    if (routed) {
      int next_src = 3;
      if (glu != 0) gate = vecq->src[next_src++];
      if ((bias_flags & 1) != 0) w_bias = vecq->src[next_src++];
      if ((bias_flags & 2) != 0) g_bias = vecq->src[next_src++];
    } else {
      gate = vecq->src[2];
    }
    const auto type_size = static_cast<std::size_t>(ggml_type_size(w->type));
    const std::int64_t k = w->ne[0];
    const std::int64_t n = w->ne[1];
    const std::int64_t y_row =
        (k + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING * MATRIX_ROW_PADDING / QK8_1;
    const std::int64_t q8_row =
        (n + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING * MATRIX_ROW_PADDING / QK8_1;
    const bool grouped = !routed && w->ne[2] > 1;
    const int used = routed ? static_cast<int>(ids->ne[0]) : static_cast<int>(w->ne[2]);
    const bool slotted = routed || grouped;
    VecQDesc a;
    a.w = w->data;
    a.g = gate != nullptr ? gate->data : nullptr;
    a.y = q8_in->data;
    a.ids = routed ? static_cast<const std::int32_t*>(ids->data) : nullptr;
    a.dst = nullptr;
    a.ncols_x = static_cast<int>(k);
    a.nrows = static_cast<int>(n);
    a.stride_row = static_cast<int>(w->nb[1] / type_size);
    a.stride_expert = static_cast<int>(w->nb[2] / type_size);
    a.y_token = static_cast<int>(per_slot ? y_row * used : y_row);
    a.y_slot = static_cast<int>(per_slot ? y_row : 0);
    a.ids_stride = routed ? static_cast<int>(ids->nb[1] / sizeof(std::int32_t)) : 0;
    a.used = used;
    a.tokens = tokens;
    a.n_experts = static_cast<int>(w->ne[2]);
    a.glu = glu;
    a.limit = LlmpOpFloat(vecq, 3);
    a.w_bias = w_bias != nullptr ? static_cast<const float*>(w_bias->data) : nullptr;
    a.g_bias = g_bias != nullptr ? static_cast<const float*>(g_bias->data) : nullptr;
    const ggml_tensor* any_bias = w_bias != nullptr ? w_bias : g_bias;
    a.bias_expert = any_bias != nullptr ? static_cast<int>(any_bias->nb[1] / sizeof(float)) : 0;
    a.q8_dst = q8_out->data;
    a.q8_row_blocks = static_cast<int>(q8_row);
    a.q8_token = static_cast<int>(slotted ? q8_row * used : q8_row);
    a.q8_slot = static_cast<int>(slotted ? q8_row : 0);
    if (!LaunchVecQGluQ8(w->type, a, context.stream())) {
      ggml_cuda_error("LaunchVecQGluQ8", __func__, __FILE__, __LINE__,
                      "llmp.vecq.glu_q8 refused a node its check admitted");
    }
  });
}

std::expected<void, KernelFailure> RunQuantizeQ8(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckQuantizeQ8(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const std::int64_t k = x->ne[0];
    const std::int64_t padded =
        (k + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING * MATRIX_ROW_PADDING;
    const auto f = [](std::size_t bytes) {
      return static_cast<std::int64_t>(bytes / sizeof(float));
    };
    quantize_row_q8_1_cuda(static_cast<const float*>(x->data), GGML_TYPE_F32, node->data, k,
                           f(x->nb[1]), f(x->nb[2]), f(x->nb[2]) * x->ne[2], padded, x->ne[1],
                           x->ne[2], 1, context.stream());
  });
}

std::expected<void, KernelFailure> RunVecQ(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckVecQ(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* w = node->src[0];
    const ggml_tensor* q8 = node->src[1];
    const bool routed = node->src[2] != nullptr && node->src[2]->type == GGML_TYPE_I32;
    const ggml_tensor* ids = routed ? node->src[2] : nullptr;
    const int tokens = LlmpOpInt(node, 0);
    const bool per_slot = LlmpOpInt(node, 1) != 0;
    const int glu = LlmpOpInt(node, 2);
    const int bias_flags = LlmpOpInt(node, 5);
    const ggml_tensor* gate = nullptr;
    const ggml_tensor* w_bias = nullptr;
    const ggml_tensor* g_bias = nullptr;
    if (routed) {
      int next_src = 3;
      if (glu != 0) gate = node->src[next_src++];
      if ((bias_flags & 1) != 0) w_bias = node->src[next_src++];
      if ((bias_flags & 2) != 0) g_bias = node->src[next_src++];
    } else {
      gate = node->src[2];
    }
    const auto type_size = static_cast<std::size_t>(ggml_type_size(w->type));
    const std::int64_t k = w->ne[0];
    const std::int64_t y_row = (k + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING *
                               MATRIX_ROW_PADDING / QK8_1;  // Q8_1 blocks a row
    const bool grouped = !routed && w->ne[2] > 1;
    const int used = routed ? static_cast<int>(ids->ne[0]) : static_cast<int>(w->ne[2]);
    VecQDesc a;
    a.w = w->data;
    a.g = gate != nullptr ? gate->data : nullptr;
    a.y = q8->data;
    a.ids = routed ? static_cast<const std::int32_t*>(ids->data) : nullptr;
    a.dst = static_cast<float*>(node->data);
    a.ncols_x = static_cast<int>(k);
    a.nrows = static_cast<int>(w->ne[1]);
    a.stride_row = static_cast<int>(w->nb[1] / type_size);
    a.stride_expert = static_cast<int>(w->nb[2] / type_size);
    a.y_token = static_cast<int>(per_slot ? y_row * used : y_row);
    a.y_slot = static_cast<int>(per_slot ? y_row : 0);
    a.ids_stride = routed ? static_cast<int>(ids->nb[1] / sizeof(std::int32_t)) : 0;
    a.used = used;
    a.tokens = tokens;
    a.n_experts = static_cast<int>(w->ne[2]);
    const bool slotted = routed || grouped;
    a.dst_token =
        static_cast<int>(slotted ? node->nb[2] / sizeof(float) : node->nb[1] / sizeof(float));
    a.dst_slot = static_cast<int>(slotted ? node->nb[1] / sizeof(float) : 0);
    a.glu = glu;
    a.limit = LlmpOpFloat(node, 3);
    a.w_bias = w_bias != nullptr ? static_cast<const float*>(w_bias->data) : nullptr;
    a.g_bias = g_bias != nullptr ? static_cast<const float*>(g_bias->data) : nullptr;
    const ggml_tensor* any_bias = w_bias != nullptr ? w_bias : g_bias;
    a.bias_expert = any_bias != nullptr ? static_cast<int>(any_bias->nb[1] / sizeof(float)) : 0;
    int variant = -1;
    if (VecQOneToken(node)) {
      // The configuration a one-token product of this shape takes
      // (SetVecQOneToken): each token's sums are its one-token product's
      // bit for bit. Dense products without a GLU and unbiased routed
      // MXFP4/IQ2_XXS/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL
      // products (`tokens >= 2`) take four tokens a pass, each weight block
      // read once for up to four tokens; other routed/GLU products keep one
      // token a pass.
      VecQDesc one = a;
      one.tokens = 1;
      variant = DefaultVariant(w->type, one);
      const bool routed_p4 =
          routed && a.tokens >= 2 && a.w_bias == nullptr && a.g_bias == nullptr &&
          (w->type == GGML_TYPE_MXFP4 || w->type == GGML_TYPE_IQ2_XXS ||
           w->type == GGML_TYPE_IQ2_XS || w->type == GGML_TYPE_IQ2_S ||
           w->type == GGML_TYPE_IQ3_XXS || w->type == GGML_TYPE_IQ3_S ||
           w->type == GGML_TYPE_Q2_K || w->type == GGML_TYPE_Q3_K || w->type == GGML_TYPE_Q4_K ||
           w->type == GGML_TYPE_Q5_K || w->type == GGML_TYPE_Q6_K || w->type == GGML_TYPE_Q8_0 ||
           w->type == GGML_TYPE_Q4_0 || w->type == GGML_TYPE_Q4_1 || w->type == GGML_TYPE_Q5_0 ||
           w->type == GGML_TYPE_Q5_1 || w->type == GGML_TYPE_IQ4_NL);
      if ((!routed && a.w_bias == nullptr && a.g_bias == nullptr) || routed_p4) {
        const bool routed_sparse_p2 =
            routed_p4 && a.n_experts > 0 &&
            (static_cast<std::int64_t>(a.tokens) * a.used * 4) <= a.n_experts;
        if (!routed && !grouped && gate == nullptr && a.tokens >= 9 && variant == 0 &&
            (w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K || w->type == GGML_TYPE_Q6_K ||
             w->type == GGML_TYPE_Q8_0)) {
          variant = 17;
        } else if (routed_sparse_p2) {
          variant = TwoTokenSibling(variant);
        } else {
          variant = FourTokenSibling(variant);
        }
      }
    }
    if (!LaunchVecQ(w->type, a, variant, context.stream())) {
      // CheckVecQ admits only what the default launches.
      ggml_cuda_error("LaunchVecQ", __func__, __FILE__, __LINE__,
                      "llmp.vecq refused a node its check admitted");
    }
  });
}

namespace {

struct VecQSiblingsDesc {
  const void* w[kVecQSiblingsMax]{};
  float* dst[kVecQSiblingsMax]{};
  const void* y = nullptr;
  int nrows[kVecQSiblingsMax]{};
  int stride_row[kVecQSiblingsMax]{};
  int dst_token[kVecQSiblingsMax]{};
  int block_end[kVecQSiblingsMax]{};
  ggml_type type[kVecQSiblingsMax]{};
  int n_sibs = 0;
  int ncols_x = 0;
  int y_token = 0;
  int tokens = 0;
};

template <ggml_type type, int R, int P, bool kPrefetch>
__device__ __forceinline__ void VecQSiblingsBody(const char* wbase, const block_q8_1* ybase,
                                                 float* dst_base, int ncols_x, int nrows,
                                                 int stride_row, int y_token, int dst_token,
                                                 int tokens, int row0,
                                                 float (&partial)[3][P][R][32]) {
  constexpr int qk = ggml_cuda_type_traits<type>::qk;
  constexpr int qi = ggml_cuda_type_traits<type>::qi;
  constexpr int vdr = VdrOf(type);
  constexpr int kWarps = 4;
  constexpr int threads = kWarps * 32;
  constexpr int blocks_per_iter = vdr * threads / qi;

  const int tid = (32 * static_cast<int>(threadIdx.y)) + static_cast<int>(threadIdx.x);
  const int blocks_per_row = ncols_x / qk;
  const int kbx_offset = row0 * stride_row;

  for (int p = 0; p < tokens; p += P) {
    const int m = min(P, tokens - p);
    const block_q8_1* yp[P];
#pragma unroll
    for (int j = 0; j < P; ++j) {
      const int tok = p + (j < m ? j : 0);
      yp[j] = ybase + (tok * y_token);
    }
    float tmp[P][R] = {};
    for (int kbx = tid / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
      const int kby = kbx * (qk / QK8_1);
      const int kqs = vdr * (tid % (qi / vdr));
      if constexpr (kPrefetch && Prefetches(type)) {
        const int ahead = kbx + (2 * blocks_per_iter);
        if (ahead < blocks_per_row) {
#pragma unroll
          for (int i = 0; i < R; ++i) {
            if (row0 + i < nrows) {
              const std::size_t at =
                  static_cast<std::size_t>(kbx_offset + (i * stride_row) + ahead) *
                  ggml_cuda_type_traits<type>::bs;
              asm volatile("prefetch.global.L2 [%0];" ::"l"(wbase + at));
            }
          }
        }
      }
#pragma unroll
      for (int i = 0; i < R; ++i) {
        if (row0 + i < nrows) {
          DotMulti<type, P, R, false>(wbase, yp, kby, kbx_offset + (i * stride_row) + kbx, kqs, m,
                                      tmp, i, 0ULL);
        }
      }
    }
    if (p + P >= tokens) {
      ggml_cuda_pdl_lc();
    }
    if (threadIdx.y > 0) {
#pragma unroll
      for (int j = 0; j < P; ++j) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
          partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
        }
      }
    }
    __syncthreads();
    if (threadIdx.y == 0) {
#pragma unroll
      for (int j = 0; j < P; ++j) {
        if (j >= m) continue;
        float* dst = dst_base + ((p + j) * dst_token) + row0;
#pragma unroll
        for (int i = 0; i < R; ++i) {
#pragma unroll
          for (int l = 0; l < kWarps - 1; ++l) {
            tmp[j][i] += partial[l][j][i][threadIdx.x];
          }
          tmp[j][i] = warp_reduce_sum<32>(tmp[j][i]);
          if (static_cast<int>(threadIdx.x) == i && row0 + i < nrows) {
            dst[i] = tmp[j][i];
          }
        }
      }
    }
    if (p + P < tokens) {
      __syncthreads();
    }
  }
}

template <ggml_type type, int R, int P, bool kPrefetch>
__launch_bounds__(128, 1) __global__ void VecQSiblingsKernel(const VecQSiblingsDesc a) {
  constexpr int qk = ggml_cuda_type_traits<type>::qk;
  constexpr int qi = ggml_cuda_type_traits<type>::qi;
  constexpr int vdr = VdrOf(type);
  __shared__ float partial[3][P][R][32];

  const int bid = static_cast<int>(blockIdx.x);
  int s = 0;
  int local_bid = bid;
  if (bid >= a.block_end[0]) {
    if (a.n_sibs == 2 || bid < a.block_end[1]) {
      s = 1;
      local_bid = bid - a.block_end[0];
    } else {
      s = 2;
      local_bid = bid - a.block_end[1];
    }
  }
  const int row0 = R * local_bid;
  const auto* wbase = static_cast<const char*>(a.w[s]);
  const int nrows = a.nrows[s];
  const int stride_row = a.stride_row[s];

  if constexpr (PrefetchesBeforeWait()) {
    const int tid = (32 * static_cast<int>(threadIdx.y)) + static_cast<int>(threadIdx.x);
    const int kbx0 = tid / (qi / vdr);
    if (kbx0 < a.ncols_x / qk) {
#pragma unroll
      for (int i = 0; i < R; ++i) {
        if (row0 + i < nrows) {
          const std::size_t at = static_cast<std::size_t>(((row0 + i) * stride_row) + kbx0) *
                                 ggml_cuda_type_traits<type>::bs;
          asm volatile("prefetch.global.L2 [%0];" ::"l"(wbase + at));
        }
      }
    }
  }
  ggml_cuda_pdl_sync();

  VecQSiblingsBody<type, R, P, kPrefetch>(wbase, static_cast<const block_q8_1*>(a.y), a.dst[s],
                                          a.ncols_x, nrows, stride_row, a.y_token, a.dst_token[s],
                                          a.tokens, row0, partial);
}

template <int R, int P, bool kPrefetch>
__launch_bounds__(128, 1) __global__ void VecQSiblingsKQuantKernel(const VecQSiblingsDesc a) {
  __shared__ float partial[3][P][R][32];

  const int bid = static_cast<int>(blockIdx.x);
  int s = 0;
  int local_bid = bid;
  if (bid >= a.block_end[0]) {
    if (a.n_sibs == 2 || bid < a.block_end[1]) {
      s = 1;
      local_bid = bid - a.block_end[0];
    } else {
      s = 2;
      local_bid = bid - a.block_end[1];
    }
  }
  const int row0 = R * local_bid;
  const auto* wbase = static_cast<const char*>(a.w[s]);
  const auto* ybase = static_cast<const block_q8_1*>(a.y);
  float* const dst_base = a.dst[s];
  const int nrows = a.nrows[s];
  const int stride_row = a.stride_row[s];
  const int dst_token = a.dst_token[s];
  const ggml_type t = a.type[s];

  ggml_cuda_pdl_sync();

  switch (t) {
    case GGML_TYPE_Q4_K:
      VecQSiblingsBody<GGML_TYPE_Q4_K, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                        stride_row, a.y_token, dst_token, a.tokens,
                                                        row0, partial);
      break;
    case GGML_TYPE_Q5_K:
      VecQSiblingsBody<GGML_TYPE_Q5_K, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                        stride_row, a.y_token, dst_token, a.tokens,
                                                        row0, partial);
      break;
    case GGML_TYPE_Q6_K:
      VecQSiblingsBody<GGML_TYPE_Q6_K, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                        stride_row, a.y_token, dst_token, a.tokens,
                                                        row0, partial);
      break;
    case GGML_TYPE_Q8_0:
      VecQSiblingsBody<GGML_TYPE_Q8_0, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                        stride_row, a.y_token, dst_token, a.tokens,
                                                        row0, partial);
      break;
    default:
      break;
  }
}

template <int R, int P, bool kPrefetch>
__launch_bounds__(128, 1) __global__ void VecQSiblingsMixedKernel(const VecQSiblingsDesc a) {
  __shared__ float partial[3][P][R][32];

  const int bid = static_cast<int>(blockIdx.x);
  int s = 0;
  int local_bid = bid;
  if (bid >= a.block_end[0]) {
    if (a.n_sibs == 2 || bid < a.block_end[1]) {
      s = 1;
      local_bid = bid - a.block_end[0];
    } else {
      s = 2;
      local_bid = bid - a.block_end[1];
    }
  }
  const int row0 = R * local_bid;
  const auto* wbase = static_cast<const char*>(a.w[s]);
  const auto* ybase = static_cast<const block_q8_1*>(a.y);
  float* const dst_base = a.dst[s];
  const int nrows = a.nrows[s];
  const int stride_row = a.stride_row[s];
  const int dst_token = a.dst_token[s];
  const ggml_type t = a.type[s];

  ggml_cuda_pdl_sync();

  switch (t) {
    case GGML_TYPE_Q4_0:
      VecQSiblingsBody<GGML_TYPE_Q4_0, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                        stride_row, a.y_token, dst_token, a.tokens,
                                                        row0, partial);
      break;
    case GGML_TYPE_Q4_1:
      VecQSiblingsBody<GGML_TYPE_Q4_1, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                        stride_row, a.y_token, dst_token, a.tokens,
                                                        row0, partial);
      break;
    case GGML_TYPE_Q5_0:
      VecQSiblingsBody<GGML_TYPE_Q5_0, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                        stride_row, a.y_token, dst_token, a.tokens,
                                                        row0, partial);
      break;
    case GGML_TYPE_Q5_1:
      VecQSiblingsBody<GGML_TYPE_Q5_1, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                        stride_row, a.y_token, dst_token, a.tokens,
                                                        row0, partial);
      break;
    case GGML_TYPE_Q8_0:
      VecQSiblingsBody<GGML_TYPE_Q8_0, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                        stride_row, a.y_token, dst_token, a.tokens,
                                                        row0, partial);
      break;
    case GGML_TYPE_MXFP4:
      VecQSiblingsBody<GGML_TYPE_MXFP4, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                         stride_row, a.y_token, dst_token, a.tokens,
                                                         row0, partial);
      break;
    case GGML_TYPE_Q2_K:
      VecQSiblingsBody<GGML_TYPE_Q2_K, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                        stride_row, a.y_token, dst_token, a.tokens,
                                                        row0, partial);
      break;
    case GGML_TYPE_Q3_K:
      VecQSiblingsBody<GGML_TYPE_Q3_K, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                        stride_row, a.y_token, dst_token, a.tokens,
                                                        row0, partial);
      break;
    case GGML_TYPE_Q4_K:
      VecQSiblingsBody<GGML_TYPE_Q4_K, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                        stride_row, a.y_token, dst_token, a.tokens,
                                                        row0, partial);
      break;
    case GGML_TYPE_Q5_K:
      VecQSiblingsBody<GGML_TYPE_Q5_K, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                        stride_row, a.y_token, dst_token, a.tokens,
                                                        row0, partial);
      break;
    case GGML_TYPE_Q6_K:
      VecQSiblingsBody<GGML_TYPE_Q6_K, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                        stride_row, a.y_token, dst_token, a.tokens,
                                                        row0, partial);
      break;
    case GGML_TYPE_IQ2_XXS:
      VecQSiblingsBody<GGML_TYPE_IQ2_XXS, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                           stride_row, a.y_token, dst_token,
                                                           a.tokens, row0, partial);
      break;
    case GGML_TYPE_IQ2_XS:
      VecQSiblingsBody<GGML_TYPE_IQ2_XS, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                          stride_row, a.y_token, dst_token,
                                                          a.tokens, row0, partial);
      break;
    case GGML_TYPE_IQ2_S:
      VecQSiblingsBody<GGML_TYPE_IQ2_S, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                         stride_row, a.y_token, dst_token, a.tokens,
                                                         row0, partial);
      break;
    case GGML_TYPE_IQ3_XXS:
      VecQSiblingsBody<GGML_TYPE_IQ3_XXS, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                           stride_row, a.y_token, dst_token,
                                                           a.tokens, row0, partial);
      break;
    case GGML_TYPE_IQ3_S:
      VecQSiblingsBody<GGML_TYPE_IQ3_S, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                         stride_row, a.y_token, dst_token, a.tokens,
                                                         row0, partial);
      break;
    case GGML_TYPE_IQ4_NL:
      VecQSiblingsBody<GGML_TYPE_IQ4_NL, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                          stride_row, a.y_token, dst_token,
                                                          a.tokens, row0, partial);
      break;
    case GGML_TYPE_IQ4_XS:
      VecQSiblingsBody<GGML_TYPE_IQ4_XS, R, P, kPrefetch>(wbase, ybase, dst_base, a.ncols_x, nrows,
                                                          stride_row, a.y_token, dst_token,
                                                          a.tokens, row0, partial);
      break;
    default:
      break;
  }
}

template <int R, int P>
bool LaunchVecQSiblingsHomogeneous(ggml_type type, const VecQSiblingsDesc& d,
                                   const ggml_cuda_kernel_launch_params& params) {
  switch (type) {
    case GGML_TYPE_Q4_0:
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKernel<GGML_TYPE_Q4_0, R, P, true>
                                            : VecQSiblingsKernel<GGML_TYPE_Q4_0, R, P, false>,
                              params, d);
      return true;
    case GGML_TYPE_Q4_1:
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKernel<GGML_TYPE_Q4_1, R, P, true>
                                            : VecQSiblingsKernel<GGML_TYPE_Q4_1, R, P, false>,
                              params, d);
      return true;
    case GGML_TYPE_Q5_0:
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKernel<GGML_TYPE_Q5_0, R, P, true>
                                            : VecQSiblingsKernel<GGML_TYPE_Q5_0, R, P, false>,
                              params, d);
      return true;
    case GGML_TYPE_Q5_1:
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKernel<GGML_TYPE_Q5_1, R, P, true>
                                            : VecQSiblingsKernel<GGML_TYPE_Q5_1, R, P, false>,
                              params, d);
      return true;
    case GGML_TYPE_Q8_0:
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKernel<GGML_TYPE_Q8_0, R, P, true>
                                            : VecQSiblingsKernel<GGML_TYPE_Q8_0, R, P, false>,
                              params, d);
      return true;
    case GGML_TYPE_MXFP4:
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKernel<GGML_TYPE_MXFP4, R, P, true>
                                            : VecQSiblingsKernel<GGML_TYPE_MXFP4, R, P, false>,
                              params, d);
      return true;
    case GGML_TYPE_Q2_K:
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKernel<GGML_TYPE_Q2_K, R, P, true>
                                            : VecQSiblingsKernel<GGML_TYPE_Q2_K, R, P, false>,
                              params, d);
      return true;
    case GGML_TYPE_Q3_K:
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKernel<GGML_TYPE_Q3_K, R, P, true>
                                            : VecQSiblingsKernel<GGML_TYPE_Q3_K, R, P, false>,
                              params, d);
      return true;
    case GGML_TYPE_Q4_K:
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKernel<GGML_TYPE_Q4_K, R, P, true>
                                            : VecQSiblingsKernel<GGML_TYPE_Q4_K, R, P, false>,
                              params, d);
      return true;
    case GGML_TYPE_Q5_K:
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKernel<GGML_TYPE_Q5_K, R, P, true>
                                            : VecQSiblingsKernel<GGML_TYPE_Q5_K, R, P, false>,
                              params, d);
      return true;
    case GGML_TYPE_Q6_K:
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKernel<GGML_TYPE_Q6_K, R, P, true>
                                            : VecQSiblingsKernel<GGML_TYPE_Q6_K, R, P, false>,
                              params, d);
      return true;
    case GGML_TYPE_IQ2_XXS:
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKernel<GGML_TYPE_IQ2_XXS, R, P, true>
                                            : VecQSiblingsKernel<GGML_TYPE_IQ2_XXS, R, P, false>,
                              params, d);
      return true;
    case GGML_TYPE_IQ2_XS:
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKernel<GGML_TYPE_IQ2_XS, R, P, true>
                                            : VecQSiblingsKernel<GGML_TYPE_IQ2_XS, R, P, false>,
                              params, d);
      return true;
    case GGML_TYPE_IQ2_S:
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKernel<GGML_TYPE_IQ2_S, R, P, true>
                                            : VecQSiblingsKernel<GGML_TYPE_IQ2_S, R, P, false>,
                              params, d);
      return true;
    case GGML_TYPE_IQ3_XXS:
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKernel<GGML_TYPE_IQ3_XXS, R, P, true>
                                            : VecQSiblingsKernel<GGML_TYPE_IQ3_XXS, R, P, false>,
                              params, d);
      return true;
    case GGML_TYPE_IQ3_S:
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKernel<GGML_TYPE_IQ3_S, R, P, true>
                                            : VecQSiblingsKernel<GGML_TYPE_IQ3_S, R, P, false>,
                              params, d);
      return true;
    case GGML_TYPE_IQ4_NL:
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKernel<GGML_TYPE_IQ4_NL, R, P, true>
                                            : VecQSiblingsKernel<GGML_TYPE_IQ4_NL, R, P, false>,
                              params, d);
      return true;
    case GGML_TYPE_IQ4_XS:
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKernel<GGML_TYPE_IQ4_XS, R, P, true>
                                            : VecQSiblingsKernel<GGML_TYPE_IQ4_XS, R, P, false>,
                              params, d);
      return true;
    default:
      return false;
  }
}

}  // namespace

std::expected<void, KernelFailure> RunVecQSiblings(LaunchContext& launch,
                                                   std::span<ggml_tensor* const> nodes) {
  if (auto checked = CheckVecQSiblings(nodes); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [nodes](ggml_backend_cuda_context& context) {
    constexpr int kRowsPerBlock = 2;
    const ggml_tensor* lead = nodes[0];
    const ggml_tensor* q8 = lead->src[1];
    const std::int64_t k = lead->src[0]->ne[0];
    const std::int64_t y_row =
        (k + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING * MATRIX_ROW_PADDING / QK8_1;
    VecQSiblingsDesc d{};
    d.y = q8->data;
    d.n_sibs = static_cast<int>(nodes.size());
    d.ncols_x = static_cast<int>(k);
    d.y_token = static_cast<int>(y_row);
    d.tokens = LlmpOpInt(lead, 0);
    bool homogeneous = true;
    bool all_kquant_or_q8 = true;
    const ggml_type lead_type = lead->src[0]->type;
    int total_blocks = 0;
    for (std::size_t s = 0; s < nodes.size(); ++s) {
      const ggml_tensor* w = nodes[s]->src[0];
      const auto type_size = static_cast<std::size_t>(ggml_type_size(w->type));
      d.w[s] = w->data;
      d.dst[s] = static_cast<float*>(nodes[s]->data);
      d.nrows[s] = static_cast<int>(w->ne[1]);
      d.stride_row[s] = static_cast<int>(w->nb[1] / type_size);
      d.dst_token[s] = static_cast<int>(nodes[s]->nb[1] / sizeof(float));
      d.type[s] = w->type;
      if (w->type != lead_type) homogeneous = false;
      if (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_Q6_K &&
          w->type != GGML_TYPE_Q8_0) {
        all_kquant_or_q8 = false;
      }
      total_blocks += (d.nrows[s] + kRowsPerBlock - 1) / kRowsPerBlock;
      d.block_end[s] = total_blocks;
    }
    const ggml_cuda_kernel_launch_params params(dim3(static_cast<unsigned>(total_blocks)),
                                                dim3(32, 4), 0, context.stream());
    if (homogeneous) {
      const bool ok = d.tokens == 1
                          ? LaunchVecQSiblingsHomogeneous<kRowsPerBlock, 1>(lead_type, d, params)
                          : LaunchVecQSiblingsHomogeneous<kRowsPerBlock, 4>(lead_type, d, params);
      if (!ok) {
        ggml_cuda_error("LaunchVecQSiblings", __func__, __FILE__, __LINE__,
                        "llmp.vecq.siblings refused a weight type its check admitted");
      }
    } else if (all_kquant_or_q8) {
      if (d.tokens == 1) {
        ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKQuantKernel<kRowsPerBlock, 1, true>
                                              : VecQSiblingsKQuantKernel<kRowsPerBlock, 1, false>,
                                params, d);
      } else {
        ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsKQuantKernel<kRowsPerBlock, 4, true>
                                              : VecQSiblingsKQuantKernel<kRowsPerBlock, 4, false>,
                                params, d);
      }
    } else if (d.tokens == 1) {
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsMixedKernel<kRowsPerBlock, 1, true>
                                            : VecQSiblingsMixedKernel<kRowsPerBlock, 1, false>,
                              params, d);
    } else {
      ggml_cuda_kernel_launch(Prefetching() ? VecQSiblingsMixedKernel<kRowsPerBlock, 4, true>
                                            : VecQSiblingsMixedKernel<kRowsPerBlock, 4, false>,
                              params, d);
    }
  });
}

}  // namespace llmp::kernels::ggml
