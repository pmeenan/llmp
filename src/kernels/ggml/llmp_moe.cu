// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// The routed experts over the CUTLASS layout (llmp_ops.h, moe_layout.h):
// routing, NVFP4 activation quantization, the gate/up SwiGLU and its
// quantization, the sorted rows' weighted sum and decode's vector
// products. The activation quantization repeats GGML's
// quantize_mmq_nvfp4 (ggml-cuda/quantize.cu at llama.cpp b29c606e2, MIT): a
// row scale of amax / (6 · 448), each 16-value block's E4M3 scale searched
// over five codes around amax / 6 for the least squared error
// (nvfp4_native_scale_error, copied below), E2M1 codes by CUDA's
// conversion; so the codes and scales are those GGML's MMQ multiplies, only
// laid out for CUTLASS. The file builds with GGML's device flags
// (-use_fast_math), as its functions do.

#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <format>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/device/float_formats.cuh"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/moe_cutlass.h"
#include "kernels/ggml/moe_layout.h"
#include "kernels/ggml/mxfp8_cutlass.h"
#include "kernels/ggml/mxfp8_quant.cuh"
#include "kernels/ggml/nvfp4_cutlass.h"
#include "kernels/ggml/nvfp4_grouped_mma.cuh"
#include "kernels/ggml/ops_ext.h"
#include "vecdotq.cuh"

namespace llmp::kernels::ggml {
namespace {

std::unexpected<KernelFailure> Refused(std::string detail) {
  return std::unexpected(
      KernelFailure{.error = KernelError::kRejected, .detail = std::move(detail)});
}

constexpr int kSub = 16;  // values an E4M3 block scale covers

struct Route {
  const std::int32_t* offsets;
  const std::int32_t* scale_rows;
  const std::int32_t* position;
  const std::int32_t* token;
  const std::int32_t* expert;
  std::int32_t* counts;
  int experts;
  int used;
  int tokens;
  int chunks;
};

Route RouteOf(const ggml_tensor* route) {
  const moe::RouteLayout layout{
      .experts = LlmpOpInt(route, 0),
      .slots = static_cast<std::int64_t>(LlmpOpInt(route, 1)) * LlmpOpInt(route, 2),
      .chunks = (LlmpOpInt(route, 2) + moe::kRouteChunk - 1) / moe::kRouteChunk};
  auto* base = static_cast<std::int32_t*>(route->data);
  return {.offsets = base + layout.offsets(),
          .scale_rows = base + layout.scale_rows(),
          .position = base + layout.position(),
          .token = base + layout.token(),
          .expert = base + layout.expert(),
          .counts = base + layout.counts(),
          .experts = static_cast<int>(layout.experts),
          .used = LlmpOpInt(route, 1),
          .tokens = LlmpOpInt(route, 2),
          .chunks = static_cast<int>(layout.chunks)};
}

// ------------------------------------------------------------------ routing

// Each block counts its chunk's tokens' ids per expert.
__global__ void RouteCount(const std::int32_t* __restrict__ ids, int ids_stride, Route r) {
  extern __shared__ int hist[];
  for (int e = static_cast<int>(threadIdx.x); e < r.experts; e += blockDim.x) {
    hist[e] = 0;
  }
  __syncthreads();
  const int c = static_cast<int>(blockIdx.x);
  const int t0 = c * static_cast<int>(moe::kRouteChunk);
  const int t1 = min(t0 + static_cast<int>(moe::kRouteChunk), r.tokens);
  const int n = (t1 - t0) * r.used;
  for (int i = static_cast<int>(threadIdx.x); i < n; i += blockDim.x) {
    const int t = t0 + (i / r.used);
    const int e = ids[(static_cast<std::int64_t>(t) * ids_stride) + (i % r.used)];
    if (e >= 0 && e < r.experts) {
      atomicAdd(&hist[e], 1);
    }
  }
  __syncthreads();
  for (int e = static_cast<int>(threadIdx.x); e < r.experts; e += blockDim.x) {
    r.counts[(static_cast<std::int64_t>(c) * r.experts) + e] = hist[e];
  }
}

// One block: each expert's chunk counts become the chunks' bases, then the
// experts' offsets and scale rows.
__global__ void RouteScan(Route r) {
  extern __shared__ int total[];
  for (int e = static_cast<int>(threadIdx.x); e < r.experts; e += blockDim.x) {
    int running = 0;
    for (int c = 0; c < r.chunks; ++c) {
      std::int32_t* at = r.counts + (static_cast<std::int64_t>(c) * r.experts) + e;
      const int v = *at;
      *at = running;
      running += v;
    }
    total[e] = running;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    auto* offsets = const_cast<std::int32_t*>(r.offsets);
    auto* scale_rows = const_cast<std::int32_t*>(r.scale_rows);
    offsets[0] = 0;
    scale_rows[0] = 0;
    const int rows = static_cast<int>(moe::kScaleRows);
    for (int e = 0; e < r.experts; ++e) {
      offsets[e + 1] = offsets[e] + total[e];
      scale_rows[e + 1] = scale_rows[e] + ((total[e] + rows - 1) / rows * rows);
    }
  }
}

// Each block's first thread places its chunk's slots in token order.
__global__ void RouteAssign(const std::int32_t* __restrict__ ids, int ids_stride, Route r) {
  extern __shared__ int placed[];
  for (int e = static_cast<int>(threadIdx.x); e < r.experts; e += blockDim.x) {
    placed[e] = 0;
  }
  __syncthreads();
  if (threadIdx.x != 0) {
    return;
  }
  const int c = static_cast<int>(blockIdx.x);
  const int t0 = c * static_cast<int>(moe::kRouteChunk);
  const int t1 = min(t0 + static_cast<int>(moe::kRouteChunk), r.tokens);
  auto* position = const_cast<std::int32_t*>(r.position);
  auto* token = const_cast<std::int32_t*>(r.token);
  auto* expert = const_cast<std::int32_t*>(r.expert);
  for (int t = t0; t < t1; ++t) {
    for (int j = 0; j < r.used; ++j) {
      const int slot = (t * r.used) + j;
      const int e = ids[(static_cast<std::int64_t>(t) * ids_stride) + j];
      if (e < 0 || e >= r.experts) {
        position[slot] = -1;
        continue;
      }
      const int row =
          r.offsets[e] + r.counts[(static_cast<std::int64_t>(c) * r.experts) + e] + placed[e]++;
      position[slot] = row;
      token[row] = t;
      expert[row] = e;
    }
  }
}

// ------------------------------------------------------------------ quantization

#if defined(BLACKWELL_MMA_AVAILABLE)
// quantize.cu's nvfp4_native_scale_error (GGML, MIT), unchanged: the
// squared error of a block quantized at `scale`.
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

// quantize_mmq_nvfp4's block step: the E4M3 scale code and the 16 E2M1
// codes (element 2i in the low nibble of byte i) of `vals` under the row's
// inverse scale.
__device__ __forceinline__ std::uint8_t QuantizeBlock(const float vals[kSub], float inv_col_scale,
                                                      uint2& codes) {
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

// A row's amax over its k values in `row` (shared or global), reduced over
// the block as quantize_mmq_nvfp4 reduces it (a max is order-free).
__device__ float BlockAmax(const float* row, int k, float* warp_amax) {
  float amax = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < k; i += blockDim.x) {
    amax = fmaxf(amax, fabsf(row[i]));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, 32));
  }
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int warp = static_cast<int>(threadIdx.x) / 32;
  if (lane == 0) {
    warp_amax[warp] = amax;
  }
  __syncthreads();
  if (warp == 0) {
    amax = lane < static_cast<int>(blockDim.x / 32) ? warp_amax[lane] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, 32));
    }
    if (lane == 0) {
      warp_amax[0] = amax / (6.0f * 448.0f);
    }
  }
  __syncthreads();
  return warp_amax[0];
}
#endif  // defined(BLACKWELL_MMA_AVAILABLE)

struct Quantized {
  std::uint8_t* codes;
  std::uint8_t* scales;
  float* row_scales;
  int k;
};

Quantized QuantizedOf(void* base, const moe::QuantLayout& q) {
  auto* b = static_cast<std::uint8_t*>(base);
  return {.codes = b + q.codes(),
          .scales = b + q.scales(),
          .row_scales = reinterpret_cast<float*>(b + q.row_scales()),
          .k = static_cast<int>(q.k)};
}

// Whether the prefill MoE gate+up+GLU+quant path uses the fused native
// Blackwell NVFP4 grouped MMA kernel (RunNvfp4GroupedGemmGluQuant) with linear
// [slots, K/16] a1 activation scales (zero BF16 d1 intermediate DRAM write+read
// and zero a1 scale-atom cudaMemsetAsync) instead of CUTLASS 128x128x256 +
// GluQuantizeRows.
// Decoupled from down_proj (UseNvfp4DownGemm): when fused gate+up runs above
// kNvfp4DownGemmMaxAvgM, it writes CUTLASS-swizzled a2 scales directly (with
// padded tail rows zeroed in-kernel) so down_proj can run CUTLASS RunGroupedGemm.
// Requires experts >= 32 (so small-E unit tests reading swizzled a1 scale
// atoms stay on CUTLASS).
constexpr std::int64_t kNvfp4FusedGateUpMaxAvgM = 256;
constexpr std::int64_t kNvfp4DownGemmMaxAvgM = 64;

// Whether the persistent CTA y_tile staging buffer (sms * 64 * ffn * 4 B) fits
// within half of the active device's L2 cache so fused gate+up+GLU+quant stays
// L2-resident at avg_m > 64 (e.g. Qwen4 6 MiB, Qwen3.8 7.5 MiB, Gemma4 8.25 MiB
// on 24 MiB L2; wide ungated layers like ffn=1856 at 21.75 MiB spill to DRAM
// and stay on CUTLASS above avg_m = 64).
bool FusedGluFitsL2Budget(int ffn) {
  if (ffn <= 0) {
    return true;
  }
  int dev = 0;
  int sms = 0;
  int l2_bytes = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev) != cudaSuccess || sms <= 0 ||
      l2_bytes <= 0) {
    return false;
  }
  const std::int64_t y_tile_bytes = static_cast<std::int64_t>(sms) * 64LL *
                                    static_cast<std::int64_t>(ffn) *
                                    static_cast<std::int64_t>(sizeof(float));
  return y_tile_bytes <= (static_cast<std::int64_t>(l2_bytes) / 2LL);
}

bool UseNvfp4FusedGateUp(int experts, int used, int tokens, int ffn) {
  if (!moe::Nvfp4GroupedMmaAvailable() || experts < 32 || used <= 0 || tokens <= 0) {
    return false;
  }
  const std::int64_t slots = static_cast<std::int64_t>(used) * static_cast<std::int64_t>(tokens);
  const std::int64_t max_avg_m =
      FusedGluFitsL2Budget(ffn) ? kNvfp4FusedGateUpMaxAvgM : kNvfp4DownGemmMaxAvgM;
  return slots <= static_cast<std::int64_t>(experts) * max_avg_m;
}

bool UseNvfp4DownGemm(int experts, int used, int tokens) {
  if (!moe::Nvfp4GroupedMmaAvailable() || experts < 32 || used <= 0 || tokens <= 0) {
    return false;
  }
  const std::int64_t slots = static_cast<std::int64_t>(used) * static_cast<std::int64_t>(tokens);
  return slots <= static_cast<std::int64_t>(experts) * kNvfp4DownGemmMaxAvgM;
}

bool IsNvfp4FusedGateUpGemm(const ggml_tensor* node) {
  if (node == nullptr || LlmpOpOf(node) != LlmpOp::kMoeGemm ||
      LlmpOpOf(node->src[0]) != LlmpOp::kMoeQuantize) {
    return false;
  }
  return UseNvfp4FusedGateUp(LlmpOpInt(node, 0), LlmpOpInt(node, 1), LlmpOpInt(node, 2),
                             LlmpOpInt(node->src[0], 4));
}

#if defined(BLACKWELL_MMA_AVAILABLE)
// Writes one quantized row's block (codes and scale) into sorted row `row`
// of expert e, either in CUTLASS swizzled scale-atom layout or linear
// [slots, k/16] layout for nvfp4_grouped_mma.
template <bool kLinearScales = false>
__device__ __forceinline__ void PutBlock(const Quantized& out, const Route& r, int row, int e,
                                         int block, uint2 codes, std::uint8_t scale) {
  *reinterpret_cast<uint2*>(out.codes + (static_cast<std::int64_t>(row) * (out.k / 2)) +
                            (block * 8)) = codes;
  if constexpr (kLinearScales) {
    out.scales[(static_cast<std::int64_t>(row) * (out.k / kSub)) + block] = scale;
  } else {
    const auto scale_row = static_cast<std::uint64_t>(r.scale_rows[e] + (row - r.offsets[e]));
    out.scales[moe::SfOffset(scale_row, static_cast<std::uint64_t>(block),
                             static_cast<std::uint64_t>(out.k / kSub))] = scale;
  }
}
#endif  // defined(BLACKWELL_MMA_AVAILABLE)

// One token a block: its row scale, then each block quantized once and
// written to the token's sorted rows.
template <bool kLinearScales = false>
__global__ void __launch_bounds__(128)
    QuantizeRows(const float* __restrict__ x, Route r, Quantized out) {
#if defined(BLACKWELL_MMA_AVAILABLE)
  __shared__ float warp_amax[4];
  const int t = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* row = x + (static_cast<std::int64_t>(t) * out.k);
  const auto* row4 = reinterpret_cast<const float4*>(row);
  const int n4 = out.k >> 2;
  float amax = 0.0f;
  for (int i = tid; i < n4; i += 128) {
    const float4 v = row4[i];
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, 32));
  }
  if (lane == 0) {
    warp_amax[warp] = amax;
  }
  __syncthreads();
  const float bmax = fmaxf(fmaxf(warp_amax[0], warp_amax[1]), fmaxf(warp_amax[2], warp_amax[3]));
  const float row_scale = bmax / (6.0f * 448.0f);
  const float inv = row_scale > 0.0f ? 1.0f / row_scale : 0.0f;
  for (int j = tid; j < r.used; j += 128) {
    const int p = r.position[(t * r.used) + j];
    if (p >= 0) {
      out.row_scales[p] = row_scale;
    }
  }
  for (int b = tid; b < out.k / kSub; b += 128) {
    float vals[kSub];
#pragma unroll
    for (int i = 0; i < kSub; i += 4) {
      const float4 v = *reinterpret_cast<const float4*>(row + (b * kSub) + i);
      vals[i] = v.x;
      vals[i + 1] = v.y;
      vals[i + 2] = v.z;
      vals[i + 3] = v.w;
    }
    uint2 codes;
    const std::uint8_t scale = QuantizeBlock(vals, inv, codes);
    for (int j = 0; j < r.used; ++j) {
      const int p = r.position[(t * r.used) + j];
      if (p >= 0) {
        PutBlock<kLinearScales>(out, r, p, r.expert[p], b, codes, scale);
      }
    }
  }
#endif
}

// The dense products' quantization (llmp.nvfp4.gemm): one row a block, as
// QuantizeRows quantizes a token, into the rows' codes and scale atoms,
// and alpha[row] = its row scale times the weight's tensor scale (the
// GEMM's epilogue); a padded row's alpha and scales 0 (its block of the
// grid of PaddedRows(rows) blocks writes them, never stale bytes).
__global__ void QuantizeDenseRows(const float* __restrict__ x, std::int64_t x_stride, int rows,
                                  const float* __restrict__ tensor_scale, std::uint8_t* codes,
                                  std::uint8_t* scales, float* alpha, int k) {
#if defined(BLACKWELL_MMA_AVAILABLE)
  __shared__ float warp_amax[32];
  const int t = static_cast<int>(blockIdx.x);
  if (t >= rows) {
    if (threadIdx.x == 0) {
      alpha[t] = 0.0f;
    }
    for (int b = static_cast<int>(threadIdx.x); b < k / kSub; b += blockDim.x) {
      scales[moe::SfOffset(static_cast<std::uint64_t>(t), static_cast<std::uint64_t>(b),
                           static_cast<std::uint64_t>(k / kSub))] = 0;
    }
    return;
  }
  const float* row = x + (static_cast<std::int64_t>(t) * x_stride);
  const float row_scale = BlockAmax(row, k, warp_amax);
  const float inv = row_scale > 0.0f ? 1.0f / row_scale : 0.0f;
  if (threadIdx.x == 0) {
    alpha[t] = row_scale * *tensor_scale;
  }
  for (int b = static_cast<int>(threadIdx.x); b < k / kSub; b += blockDim.x) {
    float vals[kSub];
#pragma unroll
    for (int i = 0; i < kSub; i += 4) {
      const float4 v = *reinterpret_cast<const float4*>(row + (b * kSub) + i);
      vals[i] = v.x;
      vals[i + 1] = v.y;
      vals[i + 2] = v.z;
      vals[i + 3] = v.w;
    }
    uint2 c;
    const std::uint8_t scale = QuantizeBlock(vals, inv, c);
    *reinterpret_cast<uint2*>(codes + (static_cast<std::int64_t>(t) * (k / 2)) + (b * 8)) = c;
    scales[moe::SfOffset(static_cast<std::uint64_t>(t), static_cast<std::uint64_t>(b),
                         static_cast<std::uint64_t>(k / kSub))] = scale;
  }
#endif
}

// A dense NVFP4 weight's split block scales (n rows of k / 16 E4M3 bytes)
// into the scale atoms CUTLASS's block-scaled GEMM reads (moe_cutlass.h
// SfOffset over the padded rows; a padded row's scales zero). A block
// moves one 128-row group's run of up to 16 atoms (64 blocks of 16
// values), which is 8 KiB contiguous in the atoms: it reads each row's 16
// words (a word a row's 4 blocks; k a multiple of 64) coalesced into
// shared memory and writes the atoms coalesced. An atom's word q holds row
// (q % 4) · 32 + q / 4 of its group.
inline constexpr unsigned kAtomRunWords = 16;  // atoms a block, words a row
__global__ void SplitScalesToAtoms(const std::uint32_t* __restrict__ split,
                                   std::uint32_t* __restrict__ atoms, std::uint32_t n,
                                   std::uint32_t words) {
  __shared__ std::uint32_t tile[128][kAtomRunWords + 1];
  const std::uint32_t group = blockIdx.y;
  const std::uint32_t first = blockIdx.x * kAtomRunWords;  // the run's first atom column
  const std::uint32_t run = min(kAtomRunWords, words - first);
  for (std::uint32_t w = threadIdx.x; w < 128U * kAtomRunWords; w += blockDim.x) {
    const std::uint32_t r = w / kAtomRunWords, c = w % kAtomRunWords;
    const std::uint32_t row = (group * 128U) + r;
    tile[r][c] =
        (row < n && c < run) ? split[(static_cast<std::uint64_t>(row) * words) + first + c] : 0U;
  }
  __syncthreads();
  std::uint32_t* out = atoms + ((static_cast<std::uint64_t>(group) * words + first) * 128U);
  for (std::uint32_t o = threadIdx.x; o < 128U * run; o += blockDim.x) {
    const std::uint32_t q = o % 128U;
    out[o] = tile[((q % 4U) * 32U) + (q / 4U)][o / 128U];
  }
}

__device__ __forceinline__ float Silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float Sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float GeluTanh(float x) {
  constexpr float kAlpha = 0.79788456080286535588f;
  constexpr float kBeta = 0.044715f;
  return 0.5f * x * (1.0f + tanhf(kAlpha * x * (1.0f + (kBeta * x * x))));
}

[[maybe_unused]] __device__ __forceinline__ float4 LoadBf16x4(const __nv_bfloat16* p) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
  const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
  return make_float4(__low2float(lo), __high2float(lo), __low2float(hi), __high2float(hi));
}

// One sorted row a block: silu/gelu_tanh(gate · g · s_gate[e]) · (up · g ·
// s_up[e]), then quantized as its row. With slot weights (input-scaled
// routing), g is times the row's slot's weight: its input's quantization is
// the token's (scale-invariant per row), so this is the product of w · x up
// to rounding.
template <bool kLinearScales = false>
__global__ void __launch_bounds__(128)
    GluQuantizeRows(const __nv_bfloat16* __restrict__ d, const float* __restrict__ g_in,
                    const float* __restrict__ gate_scale, const float* __restrict__ up_scale,
                    const float* __restrict__ slot_weights, float gate_cap, float up_cap,
                    int glu_kind, Route r, Quantized out) {
#if defined(BLACKWELL_MMA_AVAILABLE)
  extern __shared__ float act[];
  __shared__ float warp_amax[4];
  __shared__ float s_g;
  const int row = static_cast<int>(blockIdx.x);
  if (row >= r.offsets[r.experts]) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int f = out.k;
  const int n4 = f >> 2;
  const int e = r.expert[row];
  float g = g_in[row];
  if (slot_weights != nullptr) {
    if (tid == 0) {
      // The slot that placed this row (RouteAssign: position[slot] == row).
      const int t = r.token[row];
      float w = __uint_as_float(0x7fc00000u);
      for (int j = 0; j < r.used; ++j) {
        if (r.position[(t * r.used) + j] == row) {
          w = slot_weights[(t * r.used) + j];
          break;
        }
      }
      s_g = g * w;
    }
    __syncthreads();
    g = s_g;
  }
  const float gs = gate_scale[e];
  const float us = up_scale[e];
  auto* act4 = reinterpret_cast<float4*>(act);
  float amax = 0.0f;
  if (glu_kind == static_cast<int>(MoeGluKind::kRelu2)) {
    const __nv_bfloat16* dr_u = d + (static_cast<std::int64_t>(row) * f);
    for (int i4 = tid; i4 < n4; i4 += 128) {
      const float4 raw = LoadBf16x4(dr_u + (i4 * 4));
      const float r0 = fmaxf((raw.x * g) * us, 0.0f);
      const float r1 = fmaxf((raw.y * g) * us, 0.0f);
      const float r2 = fmaxf((raw.z * g) * us, 0.0f);
      const float r3 = fmaxf((raw.w * g) * us, 0.0f);
      const float4 y = make_float4(r0 * r0, r1 * r1, r2 * r2, r3 * r3);
      act4[i4] = y;
      amax = fmaxf(amax, fmaxf(fmaxf(y.x, y.y), fmaxf(y.z, y.w)));
    }
  } else if (glu_kind == static_cast<int>(MoeGluKind::kGeGluTanh)) {
    const __nv_bfloat16* dr = d + (static_cast<std::int64_t>(row) * 2 * f);
    for (int i4 = tid; i4 < n4; i4 += 128) {
      const float4 gv = LoadBf16x4(dr + (i4 * 4));
      const float4 uv = LoadBf16x4(dr + f + (i4 * 4));
      const float4 y = make_float4(GeluTanh((gv.x * g) * gs) * ((uv.x * g) * us),
                                   GeluTanh((gv.y * g) * gs) * ((uv.y * g) * us),
                                   GeluTanh((gv.z * g) * gs) * ((uv.z * g) * us),
                                   GeluTanh((gv.w * g) * gs) * ((uv.w * g) * us));
      act4[i4] = y;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
    }
  } else if (gate_cap > 0.0f) {
    const __nv_bfloat16* dr = d + (static_cast<std::int64_t>(row) * 2 * f);
    const float inv_gc = 1.0f / gate_cap;
    const float inv_uc = 1.0f / up_cap;
    for (int i4 = tid; i4 < n4; i4 += 128) {
      const float4 gv = LoadBf16x4(dr + (i4 * 4));
      const float4 uv = LoadBf16x4(dr + f + (i4 * 4));
      const auto cap_glu = [&](float gr, float ur) {
        const float gate = (gr * g) * gs;
        const float up = (ur * g) * us;
        return (gate_cap * tanhf(gate * inv_gc) * Sigmoid(gate)) * (up_cap * tanhf(up * inv_uc));
      };
      const float4 y = make_float4(cap_glu(gv.x, uv.x), cap_glu(gv.y, uv.y), cap_glu(gv.z, uv.z),
                                   cap_glu(gv.w, uv.w));
      act4[i4] = y;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
    }
  } else {
    const __nv_bfloat16* dr = d + (static_cast<std::int64_t>(row) * 2 * f);
    for (int i4 = tid; i4 < n4; i4 += 128) {
      const float4 gv = LoadBf16x4(dr + (i4 * 4));
      const float4 uv = LoadBf16x4(dr + f + (i4 * 4));
      const float4 y = make_float4(
          Silu((gv.x * g) * gs) * ((uv.x * g) * us), Silu((gv.y * g) * gs) * ((uv.y * g) * us),
          Silu((gv.z * g) * gs) * ((uv.z * g) * us), Silu((gv.w * g) * gs) * ((uv.w * g) * us));
      act4[i4] = y;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, 32));
  }
  if (lane == 0) {
    warp_amax[warp] = amax;
  }
  __syncthreads();
  const float bmax = fmaxf(fmaxf(warp_amax[0], warp_amax[1]), fmaxf(warp_amax[2], warp_amax[3]));
  const float row_scale = bmax / (6.0f * 448.0f);
  const float inv = row_scale > 0.0f ? 1.0f / row_scale : 0.0f;
  if (tid == 0) {
    out.row_scales[row] = row_scale;
  }
  for (int b = tid; b < f / kSub; b += 128) {
    float vals[kSub];
#pragma unroll
    for (int i = 0; i < kSub; i += 4) {
      const float4 v = *reinterpret_cast<const float4*>(act + (b * kSub) + i);
      vals[i] = v.x;
      vals[i + 1] = v.y;
      vals[i + 2] = v.z;
      vals[i + 3] = v.w;
    }
    uint2 codes;
    const std::uint8_t scale = QuantizeBlock(vals, inv, codes);
    PutBlock<kLinearScales>(out, r, row, e, b, codes, scale);
  }
#endif
}

// ------------------------------------------------------------------ combination

// Σ_j ((d_j · g_j) · s_down[e_j]) · w_j in expert order, plus shared ·
// sigmoid(shared gate): llmp.moe.combine's arithmetic over the sorted
// rows, four columns a thread. Null weights or shared gate: each 1 (an
// exact product), as llmp.moe.combine's.
__global__ void CombineSorted(const __nv_bfloat16* __restrict__ d, const float* __restrict__ g,
                              const float* __restrict__ down_scale,
                              const float* __restrict__ weights, const float4* __restrict__ shared,
                              const float* __restrict__ shared_gate, float4* __restrict__ dst,
                              Route r, int width4, std::int64_t total4) {
  const std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i >= total4) {
    return;
  }
  const std::int64_t t = i / width4;
  const std::int64_t c4 = i % width4;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int j = 0; j < r.used; ++j) {
    const int p = r.position[(t * r.used) + j];
    const float nan = __uint_as_float(0x7fc00000u);
    const float ds = p >= 0 ? down_scale[r.expert[p]] : nan;
    const float gj = p >= 0 ? g[p] : nan;
    const float w = weights != nullptr ? weights[(t * r.used) + j] : 1.0f;
    float4 v = make_float4(nan, nan, nan, nan);
    if (p >= 0) {
      const uint2 raw = *reinterpret_cast<const uint2*>(
          d + (static_cast<std::int64_t>(p) * width4 * 4) + (c4 * 4));
      const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
      const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
      v = make_float4(__low2float(lo), __high2float(lo), __low2float(hi), __high2float(hi));
    }
    const float4 e = make_float4(__fmul_rn((v.x * gj) * ds, w), __fmul_rn((v.y * gj) * ds, w),
                                 __fmul_rn((v.z * gj) * ds, w), __fmul_rn((v.w * gj) * ds, w));
    acc = j == 0 ? e : make_float4(acc.x + e.x, acc.y + e.y, acc.z + e.z, acc.w + e.w);
  }
  if (shared != nullptr) {
    const float sg = shared_gate != nullptr ? Sigmoid(shared_gate[t]) : 1.0f;
    const float4 s = shared[i];
    acc = make_float4(acc.x + __fmul_rn(s.x, sg), acc.y + __fmul_rn(s.y, sg),
                      acc.z + __fmul_rn(s.z, sg), acc.w + __fmul_rn(s.w, sg));
  }
  dst[i] = acc;
}

// Block-per-token CombineSorted for width % 8 == 0 and used <= 32:
// caches per-token routing metadata in SMEM once per token, streams 16-byte
// uint4 BF16 loads (8 columns/load), and uses PDL with coherent non-__restrict__
// inputs. Bit-identical to CombineSorted.
__global__ void __launch_bounds__(256)
    CombineSortedBlock(const __nv_bfloat16* d, const float* g, const float* down_scale,
                       const float* weights, const float4* shared, const float* shared_gate,
                       float4* dst, Route r, int width8) {
  __shared__ int s_pos[32];
  __shared__ float s_gj[32];
  __shared__ float s_ds[32];
  __shared__ float s_w[32];
  __shared__ float s_sg;
  ggml_cuda_pdl_sync();
  const std::int64_t t = static_cast<std::int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const float nan = __uint_as_float(0x7fc00000u);
  if (tid < r.used) {
    const int p = r.position[(t * r.used) + tid];
    s_pos[tid] = p;
    s_ds[tid] = p >= 0 ? down_scale[r.expert[p]] : nan;
    s_gj[tid] = p >= 0 ? g[p] : nan;
    s_w[tid] = weights != nullptr ? weights[(t * r.used) + tid] : 1.0f;
  }
  if (tid == 0) {
    s_sg = (shared != nullptr && shared_gate != nullptr) ? Sigmoid(shared_gate[t]) : 1.0f;
  }
  __syncthreads();
  const std::int64_t width = static_cast<std::int64_t>(width8) * 8;
  const std::int64_t row4 = t * (static_cast<std::int64_t>(width8) * 2);
  const float sg = s_sg;
  ggml_cuda_pdl_lc();
  for (int c8 = tid; c8 < width8; c8 += 256) {
    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int j = 0; j < r.used; ++j) {
      const int p = s_pos[j];
      const float ds = s_ds[j];
      const float gj = s_gj[j];
      const float w = s_w[j];
      float4 v0 = make_float4(nan, nan, nan, nan);
      float4 v1 = make_float4(nan, nan, nan, nan);
      if (p >= 0) {
        const uint4 raw = *reinterpret_cast<const uint4*>(
            d + (static_cast<std::int64_t>(p) * width) + (static_cast<std::int64_t>(c8) * 8));
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&raw.w);
        v0 = make_float4(__low2float(b0), __high2float(b0), __low2float(b1), __high2float(b1));
        v1 = make_float4(__low2float(b2), __high2float(b2), __low2float(b3), __high2float(b3));
      }
      const float4 e0 = make_float4(__fmul_rn((v0.x * gj) * ds, w), __fmul_rn((v0.y * gj) * ds, w),
                                    __fmul_rn((v0.z * gj) * ds, w), __fmul_rn((v0.w * gj) * ds, w));
      const float4 e1 = make_float4(__fmul_rn((v1.x * gj) * ds, w), __fmul_rn((v1.y * gj) * ds, w),
                                    __fmul_rn((v1.z * gj) * ds, w), __fmul_rn((v1.w * gj) * ds, w));
      acc0 = j == 0 ? e0 : make_float4(acc0.x + e0.x, acc0.y + e0.y, acc0.z + e0.z, acc0.w + e0.w);
      acc1 = j == 0 ? e1 : make_float4(acc1.x + e1.x, acc1.y + e1.y, acc1.z + e1.z, acc1.w + e1.w);
    }
    const std::int64_t out0 = row4 + (static_cast<std::int64_t>(c8) * 2);
    if (shared != nullptr) {
      const float4 s0 = shared[out0];
      const float4 s1 = shared[out0 + 1];
      acc0 = make_float4(acc0.x + __fmul_rn(s0.x, sg), acc0.y + __fmul_rn(s0.y, sg),
                         acc0.z + __fmul_rn(s0.z, sg), acc0.w + __fmul_rn(s0.w, sg));
      acc1 = make_float4(acc1.x + __fmul_rn(s1.x, sg), acc1.y + __fmul_rn(s1.y, sg),
                         acc1.z + __fmul_rn(s1.z, sg), acc1.w + __fmul_rn(s1.w, sg));
    }
    dst[out0] = acc0;
    dst[out0 + 1] = acc1;
  }
}

// ------------------------------------------------------------------ decode

constexpr int kMatched = 8;
constexpr int kMaxGemvSlots = kMoeGemvMaxSlots;  // CheckMoeGemv: t * used <= kMoeGemvMaxSlots
static_assert(kMaxGemvSlots > 0 && (kMaxGemvSlots % 32) == 0);
constexpr int kGemvVec4MinBlocks = 112;

struct MoeExpertGroup {
  int expert;
  int count;
  std::uint16_t slots[kMatched];
};

struct GemvArgs {
  const std::uint8_t* weights;
  std::uint64_t stride;
  int experts;
  std::uint64_t codes;
  std::uint64_t scales;
  const std::uint8_t* weight_scales;
  std::uint64_t scales_stride;
  bool split_scales;
  bool codes_32b_aligned;
  int row0;
  int n;
  int k;
  const float* x;
  std::int64_t x_slot;   // floats between slots' inputs (0: one input a token)
  std::int64_t x_token;  // floats between tokens' inputs
  const int4* xq;        // pre-quantized x blocks [x_rows, blocks] (null: quantize inline)
  const float* xd;       // pre-quantized x block scales [x_rows, blocks]
  const int* num_groups;
  const MoeExpertGroup* groups;
  const std::int32_t* ids;
  int ids_stride;
  int used;
  const float* gate_scale;  // the SwiGLU form's per-expert scales
  const float* up_scale;
  // The SwiGLU form's slot weights [used, t] (or null): input-scaled
  // routing's, each slot's gate and up sums times its weight (the 8-bit
  // quantization of x is scale-invariant per block, up to rounding).
  const float* slot_weights;
  float gate_cap;
  float up_cap;
  int glu_kind;
  float* y;
  int4* y_xq;  // non-null: quantize up-proj outputs directly for down-proj
  float* y_xd;
};

// The GLU form's output of a gate and up sum of slot `slot`.
__device__ __forceinline__ float GemvSwiglu(const GemvArgs& a, int slot, int e, float gate,
                                            float up) {
  if (a.slot_weights != nullptr) {
    const float w = a.slot_weights[slot];
    gate *= w;
    up *= w;
  }
  const float g = gate * a.gate_scale[e];
  const float u = up * a.up_scale[e];
  if (a.glu_kind == static_cast<int>(MoeGluKind::kGeGluTanh)) {
    return GeluTanh(g) * u;
  }
  if (a.gate_cap > 0.0f) {
    return (a.gate_cap * tanhf(g / a.gate_cap) * Sigmoid(g)) * (a.up_cap * tanhf(u / a.up_cap));
  }
  return Silu(g) * u;
}

constexpr int kGemvRows = 4;  // weight rows a warp computes, reusing its x

// The weight rows' outputs a warp writes: all of them, or in the SwiGLU
// form half (each gate row with its up row, n rows further).
template <bool kGlu>
constexpr int kGemvOutputs = kGlu ? kGemvRows / 2 : kGemvRows;

// Quantizes one 16-value block of x to 8 bits (scale amax / 127, rounded as
// quantize_q8_1 rounds), its even and odd elements packed apart, as the
// code table returns them. When kLdg is false, uses plain global loads so
// NVCC cannot hoist invariant loads above ggml_cuda_pdl_sync() (RE-069).
template <bool kLdg = true>
__device__ __forceinline__ void QuantizeXBlock(const float* x, int b, int4& out_q, float& out_d) {
  const float4* xv = reinterpret_cast<const float4*>(x + (b * kSub));
  const auto load4 = [&](int i) -> float4 {
    if constexpr (kLdg) {
      return __ldg(xv + i);
    } else {
      return xv[i];
    }
  };
  const float4 x0 = load4(0);
  const float4 x1 = load4(1);
  const float4 x2 = load4(2);
  const float4 x3 = load4(3);
  float amax = 0.0f;
  amax = fmaxf(amax, fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w))));
  amax = fmaxf(amax, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
  amax = fmaxf(amax, fmaxf(fmaxf(fabsf(x2.x), fabsf(x2.y)), fmaxf(fabsf(x2.z), fabsf(x2.w))));
  amax = fmaxf(amax, fmaxf(fmaxf(fabsf(x3.x), fabsf(x3.y)), fmaxf(fabsf(x3.z), fabsf(x3.w))));
  const float d = amax / 127.0f;
  const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
  const auto q8 = [&](float v) {
    return static_cast<std::uint32_t>(
        static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v * inv_d))));
  };
  const int even0 =
      static_cast<int>(q8(x0.x) | (q8(x0.z) << 8U) | (q8(x1.x) << 16U) | (q8(x1.z) << 24U));
  const int odd0 =
      static_cast<int>(q8(x0.y) | (q8(x0.w) << 8U) | (q8(x1.y) << 16U) | (q8(x1.w) << 24U));
  const int even1 =
      static_cast<int>(q8(x2.x) | (q8(x2.z) << 8U) | (q8(x3.x) << 16U) | (q8(x3.z) << 24U));
  const int odd1 =
      static_cast<int>(q8(x2.y) | (q8(x2.w) << 8U) | (q8(x3.y) << 16U) | (q8(x3.w) << 24U));
  out_q = make_int4(even0, odd0, even1, odd1);
  out_d = d;
}

// Pre-quantizes each unique input row of a GemvExperts call once into pool
// scratch (bit-for-bit identical to QuantizeXBlock) AND builds the compact
// deduplicated MoeExpertGroup table in one extra block (blockIdx.x == x_rows),
// chained via PDL ahead of GemvExperts so GemvExperts never recomputes
// MUFU.RCP + 16x roundf or the warp-0 leader scan / __syncthreads() per CTA.
// Plain loads + no __restrict__ on x/ids keep RE-069 clean.
__global__ void __launch_bounds__(128)
    QuantizeMoeGemvInputsKernel(const float* x, std::int64_t x_slot, std::int64_t x_token, int used,
                                int blocks, int x_rows, const std::int32_t* ids, int ids_stride,
                                int slots, int experts, int max_matched, int4* __restrict__ out_q,
                                float* __restrict__ out_d, int* __restrict__ out_num_groups,
                                MoeExpertGroup* __restrict__ out_groups) {
  const int blk = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  ggml_cuda_pdl_sync();
  ggml_cuda_pdl_lc();
  if (blk == 0) {
    __shared__ int sh_ids[kMaxGemvSlots];
    for (int s = tid; s < slots; s += 128) {
      sh_ids[s] = ids[(static_cast<std::int64_t>(s / used) * ids_stride) + (s % used)];
    }
    if (slots <= 256) {
      __shared__ int sh_warp_leaders[8];
      __shared__ int sh_group_of[256];
      __shared__ int sh_count[256];
      __syncthreads();
      const int lane = tid & 31;
      const int warp = tid >> 5;
      int e_arr[2];
      int sub_rank_arr[2];
      int leader_arr[2];
      bool active_arr[2];
      bool is_leader_arr[2];
      std::uint32_t lead_mask_arr[2];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int s = tid + (p * 128);
        const bool active = s < slots;
        const int e = active ? sh_ids[s] : -1;
        int rank = 0;
        int leader_s = s;
        if (active && e >= 0 && e < experts) {
          for (int j = 0; j < s; ++j) {
            if (sh_ids[j] == e) {
              if ((rank % max_matched) == 0) {
                leader_s = j;
              }
              ++rank;
            }
          }
        }
        const int sub_rank = (active && e >= 0 && e < experts) ? (rank % max_matched) : 0;
        const bool is_leader = active && (sub_rank == 0);
        const std::uint32_t lead_mask = __ballot_sync(0xffffffffu, is_leader);
        if (lane == 0) {
          sh_warp_leaders[(p * 4) + warp] = __popc(lead_mask);
        }
        e_arr[p] = e;
        sub_rank_arr[p] = sub_rank;
        leader_arr[p] = leader_s;
        active_arr[p] = active;
        is_leader_arr[p] = is_leader;
        lead_mask_arr[p] = lead_mask;
      }
      __syncthreads();
      if (tid == 0) {
        int sum = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          const int c = sh_warp_leaders[w];
          sh_warp_leaders[w] = sum;
          sum += c;
        }
        *out_num_groups = sum;
      }
      __syncthreads();
      int my_group_arr[2];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int s = tid + (p * 128);
        const int my_group = sh_warp_leaders[(p * 4) + warp] +
                             __popc(lead_mask_arr[p] & ((1u << static_cast<unsigned>(lane)) - 1u));
        my_group_arr[p] = my_group;
        if (is_leader_arr[p]) {
          sh_group_of[s] = my_group;
          sh_count[my_group] = 0;
          out_groups[my_group].expert = e_arr[p];
        }
      }
      __syncthreads();
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int s = tid + (p * 128);
        if (active_arr[p]) {
          const int g = is_leader_arr[p] ? my_group_arr[p] : sh_group_of[leader_arr[p]];
          out_groups[g].slots[sub_rank_arr[p]] = static_cast<std::uint16_t>(s);
          atomicAdd(&sh_count[g], 1);
        }
      }
      __syncthreads();
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        if (is_leader_arr[p]) {
          out_groups[my_group_arr[p]].count = sh_count[my_group_arr[p]];
        }
      }
      return;
    }
    __shared__ std::uint32_t sh_done[kMaxGemvSlots / 32];
    if (tid < kMaxGemvSlots / 32) {
      sh_done[tid] = 0u;
    }
    __syncthreads();
    if (tid < 32) {
      int ng = 0;
      for (int s = 0; s < slots; ++s) {
        const int w_idx = s >> 5;
        const std::uint32_t bit = 1u << (s & 31);
        if ((sh_done[w_idx] & bit) != 0u) {
          continue;
        }
        const int e = sh_ids[s];
        if (e < 0 || e >= experts) {
          if (tid == 0) {
            out_groups[ng].expert = e;
            out_groups[ng].count = 1;
            out_groups[ng].slots[0] = static_cast<std::uint16_t>(s);
            sh_done[w_idx] |= bit;
          }
          __syncwarp();
          ++ng;
          continue;
        }
        int found = 0;
        for (int base = s & ~31; base < slots && found < max_matched; base += 32) {
          const int idx = base + tid;
          const std::uint32_t done_mask = sh_done[base >> 5];
          const bool match = (idx >= s) && (idx < slots) && ((done_mask & (1u << tid)) == 0u) &&
                             (sh_ids[idx] == e);
          const std::uint32_t m_ballot = __ballot_sync(0xffffffffu, match);
          if (m_ballot == 0u) {
            continue;
          }
          const int rank = found + __popc(m_ballot & ((1u << tid) - 1u));
          const bool take = match && (rank < max_matched);
          if (take) {
            out_groups[ng].slots[rank] = static_cast<std::uint16_t>(idx);
          }
          const std::uint32_t taken_ballot = __ballot_sync(0xffffffffu, take);
          if (tid == 0) {
            sh_done[base >> 5] = done_mask | taken_ballot;
          }
          __syncwarp();
          found += __popc(taken_ballot);
        }
        if (tid == 0) {
          out_groups[ng].expert = e;
          out_groups[ng].count = found;
        }
        ++ng;
      }
      if (tid == 0) {
        *out_num_groups = ng;
      }
    }
    return;
  }
  const int row = blk - 1;
  if (row >= x_rows) {
    return;
  }
  const float* x_row = x_slot == 0 ? (x + (static_cast<std::int64_t>(row) * x_token))
                                   : (x + ((static_cast<std::int64_t>(row / used) * x_token) +
                                           (static_cast<std::int64_t>(row % used) * x_slot)));
  int4* q_row = out_q + (static_cast<std::int64_t>(row) * blocks);
  float* d_row = out_d + (static_cast<std::int64_t>(row) * blocks);
  for (int b = tid; b < blocks; b += 128) {
    int4 xq;
    float d;
    QuantizeXBlock<false>(x_row, b, xq, d);
    q_row[b] = xq;
    d_row[b] = d;
  }
}

// Cap on dynamic shared memory for cached quantized x blocks (32 KiB fits
// inside the default 48 KiB per-block budget with room for multi-block
// occupancy).
constexpr std::size_t kGemvMaxSmemBytes = 32768;

__device__ __forceinline__ uint2 LoadExpertCodesEvictFirst(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL
  uint2 out;
  asm volatile("ld.global.cs.L2::256B.v2.b32 {%0, %1}, [%2];"
               : "=r"(out.x), "=r"(out.y)
               : "l"(ptr));
  return out;
#else
  return __ldcs(reinterpret_cast<const uint2*>(ptr));
#endif
}

struct alignas(32) ExpertCodes256 {
  std::uint32_t w[8];
};

__device__ __forceinline__ ExpertCodes256 LoadExpertCodes256(const void* ptr, bool aligned_32b) {
  ExpertCodes256 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL
  if (aligned_32b) {
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.L2::256B.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(out.w[0]), "=r"(out.w[1]), "=r"(out.w[2]), "=r"(out.w[3]), "=r"(out.w[4]),
          "=r"(out.w[5]), "=r"(out.w[6]), "=r"(out.w[7])
        : "l"(ptr));
    return out;
  }
  const auto* p = reinterpret_cast<const uint4*>(ptr);
  asm volatile("ld.global.cs.L2::256B.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(out.w[0]), "=r"(out.w[1]), "=r"(out.w[2]), "=r"(out.w[3])
               : "l"(p));
  asm volatile("ld.global.cs.L2::256B.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(out.w[4]), "=r"(out.w[5]), "=r"(out.w[6]), "=r"(out.w[7])
               : "l"(p + 1));
  return out;
#else
  (void)aligned_32b;
  const auto* p = reinterpret_cast<const uint4*>(ptr);
  const uint4 lo = __ldcs(p);
  const uint4 hi = __ldcs(p + 1);
  out.w[0] = lo.x;
  out.w[1] = lo.y;
  out.w[2] = lo.z;
  out.w[3] = lo.w;
  out.w[4] = hi.x;
  out.w[5] = hi.y;
  out.w[6] = hi.z;
  out.w[7] = hi.w;
  return out;
#endif
}

// Row-invariant base pointer for a weight row's E4M3 scales. For 4-block quads
// (b = 4*g + 0..3), all four scales are contiguous at scale_row_base + g * stride
// (stride = 4 for split_scales, 512 for CUTLASS scale atoms), eliminating the
// runtime split_scales branch and SfOffset() arithmetic from the inner K loop.
__device__ __forceinline__ const std::uint8_t* ScaleRowBase(const std::uint8_t* scales_base,
                                                            std::uint64_t srow,
                                                            std::uint64_t blocks,
                                                            bool split_scales) {
  if (split_scales) {
    return scales_base + (srow * blocks);
  }
  return scales_base +
         ((((srow / 128) * (blocks / 4)) * 512) + ((srow % 32) * 16) + (((srow % 128) / 32) * 4));
}

__device__ __forceinline__ float Nvfp4DotBlock(std::uint32_t q_lo, std::uint32_t q_hi,
                                               std::uint8_t s_byte, const int4& xq, float d,
                                               float acc) {
  const int2 lo = get_int_from_table_16(static_cast<int>(q_lo), kvalues_mxfp4);
  const int2 hi = get_int_from_table_16(static_cast<int>(q_hi), kvalues_mxfp4);
  const float sc = ggml_cuda_ue4m3_to_fp32(s_byte);
  int dot = ggml_cuda_dp4a(lo.x, xq.x, 0);
  dot = ggml_cuda_dp4a(lo.y, xq.y, dot);
  dot = ggml_cuda_dp4a(hi.x, xq.z, dot);
  dot = ggml_cuda_dp4a(hi.y, xq.w, dot);
  return fmaf(static_cast<float>(dot), sc * d, acc);
}

// One warp kGemvRows weight rows of one slot, as GGML's MMVQ computes an
// NVFP4 product (vec_dot_nvfp4_q8_1): each lane its 16-value blocks of x,
// quantized to 8 bits once for the rows (a scale a block), the codes
// through GGML's value table, 8-bit dot products, times the block's two
// scales; then the warp sums. The SwiGLU form takes gate rows n0.. and up
// rows n + n0.. and writes silu(gate · s_gate[e]) · (up · s_up[e]), as
// llmp.moe.glu does. When kVec4 is true (blocks >= kGemvVec4MinBlocks), each
// lane processes 4 consecutive blocks per iteration using 256-bit streaming
// loads (v8.b32) and 32-bit 4-scale loads, matching GemvExperts bit for bit.
// Launched as a programmatic dependent (PDL): the expert ids are the
// routing's output, so it waits before anything, but its blocks are placed
// while the kernel before drains; it lets the next launch once its weights
// are read.
template <bool kGlu, bool kVec4>
__global__ void __launch_bounds__(256, 3) Gemv(GemvArgs a) {
  constexpr int kRows = kGemvRows;
  constexpr int kOutputs = kGemvOutputs<kGlu>;
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int n0 =
      ((static_cast<int>(blockIdx.x) * 8) + (static_cast<int>(threadIdx.x) / 32)) * kOutputs;
  const int slot = static_cast<int>(blockIdx.y);  // t · used + j
  ggml_cuda_pdl_sync();
  const int t = slot / a.used;
  const int j = slot % a.used;
  const int e = a.ids[(static_cast<std::int64_t>(t) * a.ids_stride) + j];
  if (e < 0 || e >= a.experts) {
    if (n0 < a.n) {
      float* out = a.y + (static_cast<std::int64_t>(slot) * a.n) + n0;
      const int rows = min(kOutputs, a.n - n0);
      if (lane < rows) {
        out[lane] = __uint_as_float(0x7fc00000u);
      }
    }
    return;
  }
  if (n0 >= a.n) {
    return;
  }
  const float* x = a.x + (t * a.x_token) + (j * a.x_slot);
  const int blocks = a.k / kSub;
  float* out = a.y + (static_cast<std::int64_t>(slot) * a.n) + n0;
  const int rows = min(kOutputs, a.n - n0);
  const std::uint8_t* w = a.weights + (static_cast<std::uint64_t>(e) * a.stride);
  const auto row0 = static_cast<std::uint64_t>(a.row0 + n0);
  const std::uint8_t* codes = w + a.codes + (row0 * static_cast<std::uint64_t>(a.k / 2));
  const std::uint8_t* scales =
      a.weight_scales != nullptr
          ? a.weight_scales + (static_cast<std::uint64_t>(e) * a.scales_stride) + a.scales
          : w + a.scales;
  if constexpr (kVec4) {
    const int quads = blocks / 4;
    const std::uint64_t scale_g_stride = a.split_scales ? 4ULL : 512ULL;
    const auto dot_row = [&](int rr) -> float {
      const std::uint8_t* c_row = codes + (static_cast<std::int64_t>(rr) * (a.k / 2));
      const std::uint8_t* s_row = ScaleRowBase(scales, row0 + static_cast<std::uint64_t>(rr),
                                               static_cast<std::uint64_t>(blocks), a.split_scales);
      float acc = 0.0f;
#pragma unroll 1
      for (int g = lane; g < quads; g += 32) {
        const ExpertCodes256 q =
            LoadExpertCodes256(c_row + (static_cast<std::int64_t>(g) * 32), a.codes_32b_aligned);
        const std::uint32_t s4 = __ldg(reinterpret_cast<const std::uint32_t*>(
            s_row + (static_cast<std::uint64_t>(g) * scale_g_stride)));
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          int4 xq;
          float d;
          QuantizeXBlock<false>(x, (4 * g) + sub, xq, d);
          const auto sb =
              static_cast<std::uint8_t>((s4 >> (8U * static_cast<std::uint32_t>(sub))) & 0xffU);
          acc = Nvfp4DotBlock(q.w[2 * sub], q.w[(2 * sub) + 1], sb, xq, d, acc);
        }
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, offset, 32);
      }
      return acc;
    };
#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
      const int rr0 = kGlu ? min(half, rows - 1) : min(half * 2, rows - 1);
      const int rr1 = kGlu ? (min(half, rows - 1) + a.n) : min((half * 2) + 1, rows - 1);
      const float acc0 = dot_row(rr0);
      const float acc1 = dot_row(rr1);
      if (half == 1) {
        ggml_cuda_pdl_lc();
      }
      if (lane == 0) {
        if constexpr (kGlu) {
          if (half < rows) {
            out[half] = GemvSwiglu(a, slot, e, acc0, acc1);
          }
        } else {
          const auto write_out = [&](int r_out, float val) {
            if (r_out < rows) {
              if (a.glu_kind == static_cast<int>(MoeGluKind::kRelu2)) {
                float u = val;
                if (a.slot_weights != nullptr) {
                  u *= a.slot_weights[slot];
                }
                u *= a.up_scale[e];
                const float rv = fmaxf(u, 0.0f);
                out[r_out] = rv * rv;
              } else {
                out[r_out] = val;
              }
            }
          };
          write_out(half * 2, acc0);
          write_out((half * 2) + 1, acc1);
        }
      }
    }
    return;
  }
  float sum[kRows] = {};
  {
    const std::uint8_t* code_row[kRows];
    const std::uint8_t* scale_row[kRows];
    const std::uint64_t scale_lane_off =
        a.split_scales
            ? static_cast<std::uint64_t>(lane)
            : ((static_cast<std::uint64_t>(lane >> 2) << 9) + static_cast<std::uint64_t>(lane & 3));
    const std::uint64_t scale_step = a.split_scales ? 32ULL : 4096ULL;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const int rr = min(r % kOutputs, rows - 1) + (kGlu && r >= kOutputs ? a.n : 0);
      code_row[r] = codes + (static_cast<std::int64_t>(rr) * (a.k / 2));
      scale_row[r] = ScaleRowBase(scales, row0 + static_cast<std::uint64_t>(rr),
                                  static_cast<std::uint64_t>(blocks), a.split_scales) +
                     scale_lane_off;
    }
    for (int b = lane; b < blocks; b += 32) {
      uint2 qs[kRows];
      std::uint32_t ss_packed = 0;
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        qs[r] = LoadExpertCodesEvictFirst(code_row[r] + (b * 8));
        const std::uint8_t s = __ldg(scale_row[r]);
        scale_row[r] += scale_step;
        ss_packed |= static_cast<std::uint32_t>(s) << (8U * static_cast<std::uint32_t>(r));
      }
      int4 xq;
      float d;
      QuantizeXBlock<false>(x, b, xq, d);
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const auto s =
            static_cast<std::uint8_t>((ss_packed >> (8U * static_cast<std::uint32_t>(r))) & 0xffU);
        sum[r] = Nvfp4DotBlock(qs[r].x, qs[r].y, s, xq, d, sum[r]);
      }
    }
  }
  ggml_cuda_pdl_lc();
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], offset, 32);
    }
  }
  if (lane != 0) {
    return;
  }
#pragma unroll
  for (int r = 0; r < kOutputs; ++r) {
    if (r < rows) {
      if constexpr (kGlu) {
        out[r] = GemvSwiglu(a, slot, e, sum[r], sum[r + kOutputs]);
      } else if (a.glu_kind == static_cast<int>(MoeGluKind::kRelu2)) {
        float u = sum[r];
        if (a.slot_weights != nullptr) {
          u *= a.slot_weights[slot];
        }
        u *= a.up_scale[e];
        const float rv = fmaxf(u, 0.0f);
        out[r] = rv * rv;
      } else {
        out[r] = sum[r];
      }
    }
  }
}

// The expert-major form of Gemv, for several tokens: each distinct expert's
// weight rows are read once for every slot that chose it. QuantizeMoeGemvInputsKernel
// pre-builds the compact MoeExpertGroup table (num_groups <= slots) so every CTA
// skips the warp-0 leader scan and __syncthreads(), and dead CTAs (slot >= num_groups)
// exit immediately. Each slot's output is Gemv's to the bit: the same lanes' blocks,
// the same 8-bit quantization of x, dot products, scales and warp sums.
// Uses 4 weight rows a warp (32 rows a 256-thread block = one 32-row CUTLASS
// scale-atom group), keeping sm_121a at 3-4 CTAs/SM with STACK:0.
constexpr int kExpertGemvRows = 4;

template <bool kGlu>
constexpr int kExpertGemvOutputs = kGlu ? kExpertGemvRows / 2 : kExpertGemvRows;

// Whether a wave of `tokens` tokens, each choosing `used` of `experts`,
// takes the expert-major form: from 2 tokens on (C2/C4 decode and multi-token
// verify waves), GemvExperts uses 0 B dynamic SMEM for <= 4 tokens and
// deduplicates shared experts across tokens instead of Gemv's evict-first
// loads preventing L2 reuse.
constexpr std::int64_t kMoeGemvExpertMajorTokens = 2;
constexpr double kMoeGemvSharedReads = 0.05;
// LLMP_DIAGNOSTIC_MOE_GEMV_MAJOR_TOKENS (ops_ext.h): 0 this policy.
int moe_gemv_major_tokens_override = 0;
double MoeGemvSharedReads(std::int64_t experts, std::int64_t used, std::int64_t tokens) {
  if (experts <= 0 || used <= 0 || used > experts || tokens <= 1) return 0.0;
  const double e = static_cast<double>(experts);
  const double miss = std::pow(1.0 - (static_cast<double>(used) / e), static_cast<double>(tokens));
  return 1.0 - (e * (1.0 - miss) / static_cast<double>(used * tokens));
}
bool MoeGemvExpertMajor(std::int64_t experts, std::int64_t used, std::int64_t tokens) {
  if (const int forced = moe_gemv_major_tokens_override; forced > 0) return tokens >= forced;
  return tokens >= kMoeGemvExpertMajorTokens ||
         MoeGemvSharedReads(experts, used, tokens) >= kMoeGemvSharedReads;
}

template <bool kGlu, int kTiles, int kMaxMatched, bool kSmemX, bool kVec4, bool kQuantOut = false>
__global__ void __launch_bounds__(256, (!kSmemX && kMaxMatched <= 4) ? 3 : 2)
    GemvExperts(GemvArgs a) {
  constexpr int kRows = kExpertGemvRows;
  constexpr int kOutputs = kExpertGemvOutputs<kGlu>;
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int warp = static_cast<int>(threadIdx.x) / 32;
  const int tile0 = static_cast<int>(blockIdx.x) * kTiles;
  const int group_idx = static_cast<int>(blockIdx.y);
  ggml_cuda_pdl_sync();
  if (group_idx >= *a.num_groups) {
    return;
  }
  const MoeExpertGroup* grp = a.groups + group_idx;
  const int e = grp->expert;
  const int m_count = grp->count;
  if (e < 0 || e >= a.experts) {
    const int bad_slot = static_cast<int>(grp->slots[0]);
    if constexpr (kQuantOut) {
      const int tid = static_cast<int>(threadIdx.x);
      for (int tile = tile0; tile < tile0 + kTiles; ++tile) {
        const int tile_n0 = tile * 8 * kOutputs;
        if (tile_n0 >= a.n) {
          break;
        }
        const int sub_blocks = min((8 * kOutputs) / kSub, (a.n - tile_n0) / kSub);
        if (tid < sub_blocks) {
          const int blk_idx = (tile_n0 / kSub) + tid;
          const std::int64_t out_idx =
              (static_cast<std::int64_t>(bad_slot) * (a.n / kSub)) + blk_idx;
          a.y_xq[out_idx] = make_int4(0, 0, 0, 0);
          a.y_xd[out_idx] = __uint_as_float(0x7fc00000u);
        }
      }
      return;
    } else {
      for (int tile = tile0; tile < tile0 + kTiles; ++tile) {
        const int n0 = ((tile * 8) + warp) * kOutputs;
        if (n0 >= a.n) {
          break;
        }
        const int rows = min(kOutputs, a.n - n0);
        if (lane < rows) {
          a.y[(static_cast<std::int64_t>(bad_slot) * a.n) + n0 + lane] =
              __uint_as_float(0x7fc00000u);
        }
      }
      return;
    }
  }
  const int blocks = a.k / kSub;
  const auto x_base_of = [&](int s) -> int { return (a.x_slot == 0 ? (s / a.used) : s) * blocks; };
  __shared__ __align__(
      16) float sh_qout[kQuantOut ? kMaxMatched : 1][kQuantOut ? (8 * kOutputs) : 1];
  const auto flush_qout = [&](int tile_n0, int m_cnt) {
    if constexpr (kQuantOut) {
      __syncthreads();
      const int tid = static_cast<int>(threadIdx.x);
      const int sub_blocks = min((8 * kOutputs) / kSub, (a.n - tile_n0) / kSub);
      const int total_sub = m_cnt * sub_blocks;
      if (tid < total_sub) {
        const int m = tid / sub_blocks;
        const int sb = tid % sub_blocks;
        const int s = static_cast<int>(grp->slots[m]);
        const int blk_idx = (tile_n0 / kSub) + sb;
        int4 xq;
        float d;
        QuantizeXBlock<false>(&sh_qout[m][sb * kSub], 0, xq, d);
        const std::int64_t out_idx = (static_cast<std::int64_t>(s) * (a.n / kSub)) + blk_idx;
        a.y_xq[out_idx] = xq;
        a.y_xd[out_idx] = d;
      }
      if constexpr (kTiles > 1) {
        __syncthreads();
      }
    }
  };
  if (m_count == 1) {
    // Fast path for unshared experts: read pre-quantized x blocks directly
    // from L1/L2 without any __syncthreads() barrier or multi-matched pressure.
    const int x_base = x_base_of(static_cast<int>(grp->slots[0]));
    const std::uint8_t* w = a.weights + (static_cast<std::uint64_t>(e) * a.stride);
    const std::uint8_t* scales_base =
        a.weight_scales != nullptr
            ? a.weight_scales + (static_cast<std::uint64_t>(e) * a.scales_stride) + a.scales
            : w + a.scales;
    for (int tile = tile0; tile < tile0 + kTiles; ++tile) {
      const int tile_n0 = tile * 8 * kOutputs;
      if (tile_n0 >= a.n) {
        break;
      }
      const int n0 = tile_n0 + (warp * kOutputs);
      if (n0 < a.n) {
        const int rows = min(kOutputs, a.n - n0);
        const auto row0 = static_cast<std::uint64_t>(a.row0 + n0);
        const std::uint8_t* codes = w + a.codes + (row0 * static_cast<std::uint64_t>(a.k / 2));
        if constexpr (kVec4) {
          const int quads = blocks / 4;
          const std::uint64_t scale_g_stride = a.split_scales ? 4ULL : 512ULL;
          const auto dot_row = [&](int rr) -> float {
            const std::uint8_t* c_row = codes + (static_cast<std::int64_t>(rr) * (a.k / 2));
            const std::uint8_t* s_row =
                ScaleRowBase(scales_base, row0 + static_cast<std::uint64_t>(rr),
                             static_cast<std::uint64_t>(blocks), a.split_scales);
            float acc = 0.0f;
#pragma unroll 1
            for (int g = lane; g < quads; g += 32) {
              const ExpertCodes256 q = LoadExpertCodes256(
                  c_row + (static_cast<std::int64_t>(g) * 32), a.codes_32b_aligned);
              const std::uint32_t s4 = __ldg(reinterpret_cast<const std::uint32_t*>(
                  s_row + (static_cast<std::uint64_t>(g) * scale_g_stride)));
              const int b0 = 4 * g;
#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                const int4 xq = a.xq[x_base + b0 + sub];
                const float d = a.xd[x_base + b0 + sub];
                const auto sb = static_cast<std::uint8_t>(
                    (s4 >> (8U * static_cast<std::uint32_t>(sub))) & 0xffU);
                acc = Nvfp4DotBlock(q.w[2 * sub], q.w[(2 * sub) + 1], sb, xq, d, acc);
              }
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
              acc += __shfl_xor_sync(0xffffffffu, acc, offset, 32);
            }
            return acc;
          };
          if constexpr (kGlu) {
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
              const int rr0 = min(half, rows - 1);
              const float acc0 = dot_row(rr0);
              const float acc1 = dot_row(rr0 + a.n);
              if (half == 1 &&
                  (tile == tile0 + kTiles - 1 || ((((tile + 1) * 8) + warp) * kOutputs) >= a.n)) {
                ggml_cuda_pdl_lc();
              }
              if (lane == 0 && half < rows) {
                const int s0 = static_cast<int>(grp->slots[0]);
                a.y[(static_cast<std::int64_t>(s0) * a.n) + n0 + half] =
                    GemvSwiglu(a, s0, e, acc0, acc1);
              }
            }
          } else {
#pragma unroll 1
            for (int r = 0; r < kRows; ++r) {
              const int rr = min(r, rows - 1);
              const float acc = dot_row(rr);
              if (r == kRows - 1 &&
                  (tile == tile0 + kTiles - 1 || ((((tile + 1) * 8) + warp) * kOutputs) >= a.n)) {
                ggml_cuda_pdl_lc();
              }
              if (lane == 0 && r < rows) {
                const int s0 = static_cast<int>(grp->slots[0]);
                float* out = a.y + (static_cast<std::int64_t>(s0) * a.n) + n0;
                if (a.glu_kind == static_cast<int>(MoeGluKind::kRelu2)) {
                  float u = acc;
                  if (a.slot_weights != nullptr) {
                    u *= a.slot_weights[s0];
                  }
                  u *= a.up_scale[e];
                  const float rv = fmaxf(u, 0.0f);
                  out[r] = rv * rv;
                } else {
                  out[r] = acc;
                }
              }
            }
          }
          continue;
        }
        float sum1[kRows] = {};
        {
          const std::uint8_t* code_row[kRows];
          const std::uint8_t* scale_row[kRows];
          const std::uint64_t scale_lane_off = a.split_scales
                                                   ? static_cast<std::uint64_t>(lane)
                                                   : ((static_cast<std::uint64_t>(lane >> 2) << 9) +
                                                      static_cast<std::uint64_t>(lane & 3));
          const std::uint64_t scale_step = a.split_scales ? 32ULL : 4096ULL;
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            const int rr = min(r % kOutputs, rows - 1) + (kGlu && r >= kOutputs ? a.n : 0);
            code_row[r] = codes + (static_cast<std::int64_t>(rr) * (a.k / 2));
            scale_row[r] = ScaleRowBase(scales_base, row0 + static_cast<std::uint64_t>(rr),
                                        static_cast<std::uint64_t>(blocks), a.split_scales) +
                           scale_lane_off;
          }
          const auto load_w = [&](int b, uint2(&out_qs)[kRows], std::uint32_t& out_ss) {
            out_ss = 0;
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
              out_qs[r] = LoadExpertCodesEvictFirst(code_row[r] + (b * 8));
              const std::uint8_t s_byte = __ldg(scale_row[r]);
              scale_row[r] += scale_step;
              out_ss |= static_cast<std::uint32_t>(s_byte) << (8U * static_cast<std::uint32_t>(r));
            }
          };
          if constexpr (kTiles <= 2) {
            if (lane < blocks) {
              uint2 qs[kRows];
              std::uint32_t ss_packed = 0;
              load_w(lane, qs, ss_packed);
              for (int b = lane; b < blocks; b += 32) {
                const int4 xq = a.xq[x_base + b];
                const float d = a.xd[x_base + b];
                uint2 nxt_qs[kRows];
                std::uint32_t nxt_ss = 0;
                const int b_next = b + 32;
                if (b_next < blocks) {
                  load_w(b_next, nxt_qs, nxt_ss);
                }
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                  const auto sb = static_cast<std::uint8_t>(
                      (ss_packed >> (8U * static_cast<std::uint32_t>(r))) & 0xffU);
                  sum1[r] = Nvfp4DotBlock(qs[r].x, qs[r].y, sb, xq, d, sum1[r]);
                }
                if (b_next < blocks) {
#pragma unroll
                  for (int r = 0; r < kRows; ++r) {
                    qs[r] = nxt_qs[r];
                  }
                  ss_packed = nxt_ss;
                }
              }
            }
          } else {
            for (int b = lane; b < blocks; b += 32) {
              uint2 qs[kRows];
              std::uint32_t ss_packed = 0;
              load_w(b, qs, ss_packed);
              const int4 xq = a.xq[x_base + b];
              const float d = a.xd[x_base + b];
#pragma unroll
              for (int r = 0; r < kRows; ++r) {
                const auto sb = static_cast<std::uint8_t>(
                    (ss_packed >> (8U * static_cast<std::uint32_t>(r))) & 0xffU);
                sum1[r] = Nvfp4DotBlock(qs[r].x, qs[r].y, sb, xq, d, sum1[r]);
              }
            }
          }
        }
        if (tile == tile0 + kTiles - 1 || ((((tile + 1) * 8) + warp) * kOutputs) >= a.n) {
          ggml_cuda_pdl_lc();
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
#pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) {
            sum1[r] += __shfl_xor_sync(0xffffffffu, sum1[r], offset, 32);
          }
        }
        if (lane == 0) {
          const int s0 = static_cast<int>(grp->slots[0]);
          float* out = kQuantOut ? &sh_qout[0][warp * kOutputs]
                                 : (a.y + (static_cast<std::int64_t>(s0) * a.n) + n0);
#pragma unroll
          for (int r = 0; r < kOutputs; ++r) {
            if (r < rows) {
              if constexpr (kGlu) {
                out[r] = GemvSwiglu(a, s0, e, sum1[r], sum1[r + kOutputs]);
              } else if (a.glu_kind == static_cast<int>(MoeGluKind::kRelu2)) {
                float u = sum1[r];
                if (a.slot_weights != nullptr) {
                  u *= a.slot_weights[s0];
                }
                u *= a.up_scale[e];
                const float rv = fmaxf(u, 0.0f);
                out[r] = rv * rv;
              } else {
                out[r] = sum1[r];
              }
            }
          }
        }
      }
      if constexpr (kQuantOut) {
        flush_qout(tile_n0, 1);
      }
    }
    return;
  }
  if constexpr (!kSmemX) {
    if (m_count == 2) {
      // Register-hoisted fast path for pairs of slots sharing an expert when
      // running with 0 B dynamic SMEM: read each weight row once and dot against
      // both pre-quantized activation rows with zero redundant E2M1/E4M3 decode.
      const int x0_base = x_base_of(static_cast<int>(grp->slots[0]));
      const int x1_base = x_base_of(static_cast<int>(grp->slots[1]));
      const std::uint8_t* w = a.weights + (static_cast<std::uint64_t>(e) * a.stride);
      const std::uint8_t* scales_base =
          a.weight_scales != nullptr
              ? a.weight_scales + (static_cast<std::uint64_t>(e) * a.scales_stride) + a.scales
              : w + a.scales;
#pragma unroll 1
      for (int tile = tile0; tile < tile0 + kTiles; ++tile) {
        const int tile_n0 = tile * 8 * kOutputs;
        if (tile_n0 >= a.n) {
          break;
        }
        const int n0 = tile_n0 + (warp * kOutputs);
        if (n0 < a.n) {
          const int rows = min(kOutputs, a.n - n0);
          const int row0 = a.row0 + n0;
          const std::uint8_t* codes =
              w + a.codes +
              (static_cast<std::uint64_t>(row0) * static_cast<std::uint64_t>(a.k / 2));
          if constexpr (kVec4) {
            const int quads = blocks / 4;
            const std::uint64_t scale_g_stride = a.split_scales ? 4ULL : 512ULL;
            const auto dot_row_pair = [&](int rr, float& out0, float& out1) {
              const std::uint8_t* c_row = codes + (static_cast<std::int64_t>(rr) * (a.k / 2));
              const std::uint8_t* s_row =
                  ScaleRowBase(scales_base, static_cast<std::uint64_t>(row0 + rr),
                               static_cast<std::uint64_t>(blocks), a.split_scales);
              float a0 = 0.0f;
              float a1 = 0.0f;
#pragma unroll 1
              for (int g = lane; g < quads; g += 32) {
                const ExpertCodes256 q = LoadExpertCodes256(
                    c_row + (static_cast<std::int64_t>(g) * 32), a.codes_32b_aligned);
                const std::uint32_t s4 = __ldg(reinterpret_cast<const std::uint32_t*>(
                    s_row + (static_cast<std::uint64_t>(g) * scale_g_stride)));
                const int b0 = 4 * g;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                  const int2 lo =
                      get_int_from_table_16(static_cast<int>(q.w[2 * sub]), kvalues_mxfp4);
                  const int2 hi =
                      get_int_from_table_16(static_cast<int>(q.w[(2 * sub) + 1]), kvalues_mxfp4);
                  const float sc = ggml_cuda_ue4m3_to_fp32(static_cast<std::uint8_t>(
                      (s4 >> (8U * static_cast<std::uint32_t>(sub))) & 0xffU));
                  {
                    const int4 xq0 = a.xq[x0_base + b0 + sub];
                    const float d0 = a.xd[x0_base + b0 + sub];
                    int dot0 = ggml_cuda_dp4a(lo.x, xq0.x, 0);
                    dot0 = ggml_cuda_dp4a(lo.y, xq0.y, dot0);
                    dot0 = ggml_cuda_dp4a(hi.x, xq0.z, dot0);
                    dot0 = ggml_cuda_dp4a(hi.y, xq0.w, dot0);
                    a0 = fmaf(static_cast<float>(dot0), sc * d0, a0);
                  }
                  {
                    const int4 xq1 = a.xq[x1_base + b0 + sub];
                    const float d1 = a.xd[x1_base + b0 + sub];
                    int dot1 = ggml_cuda_dp4a(lo.x, xq1.x, 0);
                    dot1 = ggml_cuda_dp4a(lo.y, xq1.y, dot1);
                    dot1 = ggml_cuda_dp4a(hi.x, xq1.z, dot1);
                    dot1 = ggml_cuda_dp4a(hi.y, xq1.w, dot1);
                    a1 = fmaf(static_cast<float>(dot1), sc * d1, a1);
                  }
                }
              }
#pragma unroll
              for (int offset = 16; offset > 0; offset >>= 1) {
                a0 += __shfl_xor_sync(0xffffffffu, a0, offset, 32);
                a1 += __shfl_xor_sync(0xffffffffu, a1, offset, 32);
              }
              out0 = a0;
              out1 = a1;
            };
            if constexpr (kGlu) {
#pragma unroll 1
              for (int half = 0; half < 2; ++half) {
                const int rr0 = min(half, rows - 1);
                float g0, g1, u0, u1;
                dot_row_pair(rr0, g0, g1);
                dot_row_pair(rr0 + a.n, u0, u1);
                if (half == 1 &&
                    (tile == tile0 + kTiles - 1 || ((((tile + 1) * 8) + warp) * kOutputs) >= a.n)) {
                  ggml_cuda_pdl_lc();
                }
                if (lane == 0 && half < rows) {
                  const int s0 = static_cast<int>(grp->slots[0]);
                  const int s1 = static_cast<int>(grp->slots[1]);
                  a.y[(static_cast<std::int64_t>(s0) * a.n) + n0 + half] =
                      GemvSwiglu(a, s0, e, g0, u0);
                  a.y[(static_cast<std::int64_t>(s1) * a.n) + n0 + half] =
                      GemvSwiglu(a, s1, e, g1, u1);
                }
              }
            } else {
#pragma unroll 1
              for (int r = 0; r < kRows; ++r) {
                const int rr = min(r, rows - 1);
                float v0, v1;
                dot_row_pair(rr, v0, v1);
                if (r == kRows - 1 &&
                    (tile == tile0 + kTiles - 1 || ((((tile + 1) * 8) + warp) * kOutputs) >= a.n)) {
                  ggml_cuda_pdl_lc();
                }
                if (lane == 0 && r < rows) {
                  const auto write_one = [&](int s, float val) {
                    float* out = a.y + (static_cast<std::int64_t>(s) * a.n) + n0;
                    if (a.glu_kind == static_cast<int>(MoeGluKind::kRelu2)) {
                      float u = val;
                      if (a.slot_weights != nullptr) {
                        u *= a.slot_weights[s];
                      }
                      u *= a.up_scale[e];
                      const float rv = fmaxf(u, 0.0f);
                      out[r] = rv * rv;
                    } else {
                      out[r] = val;
                    }
                  };
                  write_one(static_cast<int>(grp->slots[0]), v0);
                  write_one(static_cast<int>(grp->slots[1]), v1);
                }
              }
            }
            continue;
          }
          float sum0[kRows] = {};
          float sum1[kRows] = {};
          {
            const std::uint8_t* code_row[kRows];
            const std::uint8_t* scale_row[kRows];
            const std::uint64_t scale_lane_off =
                a.split_scales ? static_cast<std::uint64_t>(lane)
                               : ((static_cast<std::uint64_t>(lane >> 2) << 9) +
                                  static_cast<std::uint64_t>(lane & 3));
            const std::uint64_t scale_step = a.split_scales ? 32ULL : 4096ULL;
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
              const int rr = min(r % kOutputs, rows - 1) + (kGlu && r >= kOutputs ? a.n : 0);
              code_row[r] = codes + (static_cast<std::int64_t>(rr) * (a.k / 2));
              scale_row[r] = ScaleRowBase(scales_base, static_cast<std::uint64_t>(row0 + rr),
                                          static_cast<std::uint64_t>(blocks), a.split_scales) +
                             scale_lane_off;
            }
            const auto load_w = [&](int b, uint2(&out_qs)[kRows], std::uint32_t& out_ss) {
              out_ss = 0;
#pragma unroll
              for (int r = 0; r < kRows; ++r) {
                out_qs[r] = LoadExpertCodesEvictFirst(code_row[r] + (b * 8));
                const std::uint8_t s = __ldg(scale_row[r]);
                scale_row[r] += scale_step;
                out_ss |= static_cast<std::uint32_t>(s) << (8U * static_cast<std::uint32_t>(r));
              }
            };
            if (lane < blocks) {
              uint2 qs[kRows];
              std::uint32_t ss_packed = 0;
              load_w(lane, qs, ss_packed);
              for (int b = lane; b < blocks; b += 32) {
                const int4 xq0 = a.xq[x0_base + b];
                const float d0 = a.xd[x0_base + b];
                const int4 xq1 = a.xq[x1_base + b];
                const float d1 = a.xd[x1_base + b];
                uint2 nxt_qs[kRows];
                std::uint32_t nxt_ss = 0;
                const int b_next = b + 32;
                if (b_next < blocks) {
                  load_w(b_next, nxt_qs, nxt_ss);
                }
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                  const int2 lo = get_int_from_table_16(static_cast<int>(qs[r].x), kvalues_mxfp4);
                  const int2 hi = get_int_from_table_16(static_cast<int>(qs[r].y), kvalues_mxfp4);
                  const float sc = ggml_cuda_ue4m3_to_fp32(static_cast<std::uint8_t>(
                      (ss_packed >> (8U * static_cast<std::uint32_t>(r))) & 0xffU));
                  int dot0 = ggml_cuda_dp4a(lo.x, xq0.x, 0);
                  dot0 = ggml_cuda_dp4a(lo.y, xq0.y, dot0);
                  dot0 = ggml_cuda_dp4a(hi.x, xq0.z, dot0);
                  dot0 = ggml_cuda_dp4a(hi.y, xq0.w, dot0);
                  sum0[r] = fmaf(static_cast<float>(dot0), sc * d0, sum0[r]);
                  int dot1 = ggml_cuda_dp4a(lo.x, xq1.x, 0);
                  dot1 = ggml_cuda_dp4a(lo.y, xq1.y, dot1);
                  dot1 = ggml_cuda_dp4a(hi.x, xq1.z, dot1);
                  dot1 = ggml_cuda_dp4a(hi.y, xq1.w, dot1);
                  sum1[r] = fmaf(static_cast<float>(dot1), sc * d1, sum1[r]);
                }
                if (b_next < blocks) {
#pragma unroll
                  for (int r = 0; r < kRows; ++r) {
                    qs[r] = nxt_qs[r];
                  }
                  ss_packed = nxt_ss;
                }
              }
            }
          }
          if (tile == tile0 + kTiles - 1 || ((((tile + 1) * 8) + warp) * kOutputs) >= a.n) {
            ggml_cuda_pdl_lc();
          }
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
              sum0[r] += __shfl_xor_sync(0xffffffffu, sum0[r], offset, 32);
              sum1[r] += __shfl_xor_sync(0xffffffffu, sum1[r], offset, 32);
            }
          }
          if (lane == 0) {
            const int pair_slots[2] = {static_cast<int>(grp->slots[0]),
                                       static_cast<int>(grp->slots[1])};
            for (int m = 0; m < 2; ++m) {
              const int s = pair_slots[m];
              float* out = kQuantOut ? &sh_qout[m][warp * kOutputs]
                                     : (a.y + (static_cast<std::int64_t>(s) * a.n) + n0);
#pragma unroll
              for (int r = 0; r < kOutputs; ++r) {
                if (r < rows) {
                  const float v0 = m == 0 ? sum0[r] : sum1[r];
                  if constexpr (kGlu) {
                    const float v1 = m == 0 ? sum0[r + kOutputs] : sum1[r + kOutputs];
                    out[r] = GemvSwiglu(a, s, e, v0, v1);
                  } else if (a.glu_kind == static_cast<int>(MoeGluKind::kRelu2)) {
                    float u = v0;
                    if (a.slot_weights != nullptr) {
                      u *= a.slot_weights[s];
                    }
                    u *= a.up_scale[e];
                    const float rv = fmaxf(u, 0.0f);
                    out[r] = rv * rv;
                  } else {
                    out[r] = v0;
                  }
                }
              }
            }
          }
        }
        if constexpr (kQuantOut) {
          flush_qout(tile_n0, 2);
        }
      }
      return;
    }
  }
  if constexpr (!kSmemX && kMaxMatched == 4) {
    // For m_count == 3..4 in the 0 B dynamic SMEM T<=4 kernel, compute 1 weight
    // row per pass in kVec4 (4 accumulator regs) and 2 weight rows per pass in
    // !kVec4 so the entire kernel stays <= 80 regs with STACK:0 (3 CTAs/SM) on
    // both sm_121a and sm_86. Bit-identical to the 4-row pass.
    const std::uint8_t* w = a.weights + (static_cast<std::uint64_t>(e) * a.stride);
    const std::uint8_t* scales =
        a.weight_scales != nullptr
            ? a.weight_scales + (static_cast<std::uint64_t>(e) * a.scales_stride) + a.scales
            : w + a.scales;
    __shared__ int sh_xbase[8][kMaxMatched];
    if (lane < m_count) {
      sh_xbase[warp][lane] = x_base_of(static_cast<int>(grp->slots[lane]));
    }
    __syncwarp();
    for (int tile = tile0; tile < tile0 + kTiles; ++tile) {
      const int tile_n0 = tile * 8 * kOutputs;
      if (tile_n0 >= a.n) {
        break;
      }
      const int n0 = tile_n0 + (warp * kOutputs);
      if (n0 < a.n) {
        const int rows = min(kOutputs, a.n - n0);
        const int row0 = a.row0 + n0;
        const std::uint8_t* codes =
            w + a.codes + (static_cast<std::uint64_t>(row0) * static_cast<std::uint64_t>(a.k / 2));
        if constexpr (kVec4) {
          const int quads = blocks / 4;
          const std::uint32_t scale_g_stride = a.split_scales ? 4U : 512U;
          const auto dot_row_m = [&](int rr, float (&out_sum)[kMaxMatched]) {
#pragma unroll
            for (int m = 0; m < kMaxMatched; ++m) {
              out_sum[m] = 0.0f;
            }
            const std::uint8_t* c_row = codes + (static_cast<std::int64_t>(rr) * (a.k / 2));
            const std::uint8_t* s_row =
                ScaleRowBase(scales, static_cast<std::uint64_t>(row0 + rr),
                             static_cast<std::uint64_t>(blocks), a.split_scales);
#pragma unroll 1
            for (int g = lane; g < quads; g += 32) {
              const ExpertCodes256 q = LoadExpertCodes256(
                  c_row + (static_cast<std::uint32_t>(g) * 32U), a.codes_32b_aligned);
              const std::uint32_t s4 = __ldg(reinterpret_cast<const std::uint32_t*>(
                  s_row + (static_cast<std::uint32_t>(g) * scale_g_stride)));
              const int b0 = 4 * g;
#pragma unroll
              for (int m = 0; m < kMaxMatched; ++m) {
                if (m < m_count) {
                  const int x_base = sh_xbase[warp][m];
                  float acc = out_sum[m];
#pragma unroll
                  for (int sub = 0; sub < 4; ++sub) {
                    const int4 xqm = a.xq[x_base + b0 + sub];
                    const float dm = a.xd[x_base + b0 + sub];
                    const auto sb = static_cast<std::uint8_t>(
                        (s4 >> (8U * static_cast<std::uint32_t>(sub))) & 0xffU);
                    acc = Nvfp4DotBlock(q.w[2 * sub], q.w[(2 * sub) + 1], sb, xqm, dm, acc);
                  }
                  out_sum[m] = acc;
                }
              }
            }
#pragma unroll
            for (int m = 0; m < kMaxMatched; ++m) {
              if (m < m_count) {
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                  out_sum[m] += __shfl_xor_sync(0xffffffffu, out_sum[m], offset, 32);
                }
              }
            }
          };
          if constexpr (kGlu) {
            __shared__ float sh_gate[8][kMaxMatched];
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
              const int rr0 = min(half, rows - 1);
              float sum_r[kMaxMatched];
              dot_row_m(rr0, sum_r);
              if (lane == 0) {
#pragma unroll
                for (int m = 0; m < kMaxMatched; ++m) {
                  sh_gate[warp][m] = sum_r[m];
                }
              }
              dot_row_m(rr0 + a.n, sum_r);
              if (half == 1 &&
                  (tile == tile0 + kTiles - 1 || ((((tile + 1) * 8) + warp) * kOutputs) >= a.n)) {
                ggml_cuda_pdl_lc();
              }
              if (lane == 0 && half < rows) {
#pragma unroll
                for (int m = 0; m < kMaxMatched; ++m) {
                  if (m < m_count) {
                    const int s = static_cast<int>(grp->slots[m]);
                    a.y[(static_cast<std::int64_t>(s) * a.n) + n0 + half] =
                        GemvSwiglu(a, s, e, sh_gate[warp][m], sum_r[m]);
                  }
                }
              }
            }
          } else {
#pragma unroll 1
            for (int r = 0; r < kRows; ++r) {
              const int rr = min(r, rows - 1);
              float sum_r[kMaxMatched];
              dot_row_m(rr, sum_r);
              if (r == kRows - 1 &&
                  (tile == tile0 + kTiles - 1 || ((((tile + 1) * 8) + warp) * kOutputs) >= a.n)) {
                ggml_cuda_pdl_lc();
              }
              if (lane == 0 && r < rows) {
                const bool is_relu2 = a.glu_kind == static_cast<int>(MoeGluKind::kRelu2);
                const float u_sc = is_relu2 ? a.up_scale[e] : 1.0f;
                const auto write_m = [&](int m, float val) {
                  if (m < m_count) {
                    const int s = static_cast<int>(grp->slots[m]);
                    float out_v = val;
                    if (is_relu2) {
                      if (a.slot_weights != nullptr) {
                        out_v *= a.slot_weights[s];
                      }
                      out_v *= u_sc;
                      const float rv = fmaxf(out_v, 0.0f);
                      out_v = rv * rv;
                    }
                    a.y[(static_cast<std::int64_t>(s) * a.n) + n0 + r] = out_v;
                  }
                };
                write_m(0, sum_r[0]);
                write_m(1, sum_r[1]);
                write_m(2, sum_r[2]);
                write_m(3, sum_r[3]);
              }
            }
          }
        } else {
          constexpr int kPassRows = 2;
          static_assert(kRows == 2 * kPassRows);
          const std::uint64_t scale_lane_off = a.split_scales
                                                   ? static_cast<std::uint64_t>(lane)
                                                   : ((static_cast<std::uint64_t>(lane >> 2) << 9) +
                                                      static_cast<std::uint64_t>(lane & 3));
          const std::uint64_t scale_step = a.split_scales ? 32ULL : 4096ULL;
#pragma unroll 1
          for (int pass = 0; pass < 2; ++pass) {
            float sum_m[kMaxMatched][kPassRows];
#pragma unroll
            for (int m = 0; m < kMaxMatched; ++m) {
#pragma unroll
              for (int r = 0; r < kPassRows; ++r) {
                sum_m[m][r] = 0.0f;
              }
            }
            {
              const std::uint8_t* code_row[kPassRows];
              const std::uint8_t* scale_row[kPassRows];
#pragma unroll
              for (int r = 0; r < kPassRows; ++r) {
                const int rr = kGlu ? (min(pass, rows - 1) + (r == 1 ? a.n : 0))
                                    : min((2 * pass) + r, rows - 1);
                code_row[r] = codes + (static_cast<std::int64_t>(rr) * (a.k / 2));
                scale_row[r] = ScaleRowBase(scales, static_cast<std::uint64_t>(row0 + rr),
                                            static_cast<std::uint64_t>(blocks), a.split_scales) +
                               scale_lane_off;
              }
              const auto load_w = [&](int b, uint2(&out_qs)[kPassRows], std::uint32_t& out_ss) {
                out_ss = 0;
#pragma unroll
                for (int r = 0; r < kPassRows; ++r) {
                  out_qs[r] = LoadExpertCodesEvictFirst(code_row[r] + (b * 8));
                  const std::uint8_t s = __ldg(scale_row[r]);
                  scale_row[r] += scale_step;
                  out_ss |= static_cast<std::uint32_t>(s) << (8U * static_cast<std::uint32_t>(r));
                }
              };
              if (lane < blocks) {
                uint2 qs[kPassRows];
                std::uint32_t ss_packed = 0;
                load_w(lane, qs, ss_packed);
                for (int b = lane; b < blocks; b += 32) {
                  uint2 nxt_qs[kPassRows];
                  std::uint32_t nxt_ss = 0;
                  const int b_next = b + 32;
                  if (b_next < blocks) {
                    load_w(b_next, nxt_qs, nxt_ss);
                  }
#pragma unroll
                  for (int r = 0; r < kPassRows; ++r) {
                    const int2 lo_r =
                        get_int_from_table_16(static_cast<int>(qs[r].x), kvalues_mxfp4);
                    const int2 hi_r =
                        get_int_from_table_16(static_cast<int>(qs[r].y), kvalues_mxfp4);
                    const float sc_r = ggml_cuda_ue4m3_to_fp32(static_cast<std::uint8_t>(
                        (ss_packed >> (8U * static_cast<std::uint32_t>(r))) & 0xffU));
#pragma unroll
                    for (int m = 0; m < kMaxMatched; ++m) {
                      if (m < m_count) {
                        const int x_base = sh_xbase[warp][m];
                        const int4 xqm = a.xq[x_base + b];
                        const float dm = a.xd[x_base + b];
                        int dot = ggml_cuda_dp4a(lo_r.x, xqm.x, 0);
                        dot = ggml_cuda_dp4a(lo_r.y, xqm.y, dot);
                        dot = ggml_cuda_dp4a(hi_r.x, xqm.z, dot);
                        dot = ggml_cuda_dp4a(hi_r.y, xqm.w, dot);
                        sum_m[m][r] = fmaf(static_cast<float>(dot), sc_r * dm, sum_m[m][r]);
                      }
                    }
                  }
                  if (b_next < blocks) {
#pragma unroll
                    for (int r = 0; r < kPassRows; ++r) {
                      qs[r] = nxt_qs[r];
                    }
                    ss_packed = nxt_ss;
                  }
                }
              }
            }
            if (pass == 1 &&
                (tile == tile0 + kTiles - 1 || ((((tile + 1) * 8) + warp) * kOutputs) >= a.n)) {
              ggml_cuda_pdl_lc();
            }
#pragma unroll
            for (int m = 0; m < kMaxMatched; ++m) {
              if (m < m_count) {
#pragma unroll
                for (int r = 0; r < kPassRows; ++r) {
#pragma unroll
                  for (int offset = 16; offset > 0; offset >>= 1) {
                    sum_m[m][r] += __shfl_xor_sync(0xffffffffu, sum_m[m][r], offset, 32);
                  }
                }
                if (lane == 0) {
                  const int s = static_cast<int>(grp->slots[m]);
                  float* out = kQuantOut ? &sh_qout[m][warp * kOutputs]
                                         : (a.y + (static_cast<std::int64_t>(s) * a.n) + n0);
                  if constexpr (kGlu) {
                    if (pass < rows) {
                      out[pass] = GemvSwiglu(a, s, e, sum_m[m][0], sum_m[m][1]);
                    }
                  } else {
#pragma unroll
                    for (int r = 0; r < kPassRows; ++r) {
                      const int out_r = (2 * pass) + r;
                      if (out_r < rows) {
                        if (a.glu_kind == static_cast<int>(MoeGluKind::kRelu2)) {
                          float u = sum_m[m][r];
                          if (a.slot_weights != nullptr) {
                            u *= a.slot_weights[s];
                          }
                          u *= a.up_scale[e];
                          const float rv = fmaxf(u, 0.0f);
                          out[out_r] = rv * rv;
                        } else {
                          out[out_r] = sum_m[m][r];
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
      if constexpr (kQuantOut) {
        flush_qout(tile_n0, m_count);
      }
    }
    return;
  }
  if constexpr (kSmemX || kMaxMatched > 4) {
    extern __shared__ __align__(16) std::uint8_t smem[];
    int4* sh_xq = nullptr;
    float* sh_d = nullptr;
    if constexpr (kSmemX) {
      const int total_blocks = m_count * blocks;
      sh_xq = reinterpret_cast<int4*>(smem);
      sh_d =
          reinterpret_cast<float*>(smem + (static_cast<std::size_t>(total_blocks) * sizeof(int4)));
      for (int idx = static_cast<int>(threadIdx.x); idx < total_blocks; idx += 256) {
        const int m = idx / blocks;
        const int b = idx % blocks;
        const std::int64_t x_base = x_base_of(static_cast<int>(grp->slots[m]));
        sh_xq[idx] = a.xq[x_base + b];
        sh_d[idx] = a.xd[x_base + b];
      }
      __syncthreads();
    }
    // kTiles consecutive output tiles an expert: one x load for all.
    const std::uint8_t* w = a.weights + (static_cast<std::uint64_t>(e) * a.stride);
    const std::uint8_t* scales =
        a.weight_scales != nullptr
            ? a.weight_scales + (static_cast<std::uint64_t>(e) * a.scales_stride) + a.scales
            : w + a.scales;
    for (int tile = tile0; tile < tile0 + kTiles; ++tile) {
      const int tile_n0 = tile * 8 * kOutputs;
      if (tile_n0 >= a.n) {
        break;
      }
      const int n0 = tile_n0 + (warp * kOutputs);
      if (n0 < a.n) {
        const int rows = min(kOutputs, a.n - n0);
        const int row0 = a.row0 + n0;
        const std::uint8_t* codes =
            w + a.codes + (static_cast<std::uint64_t>(row0) * static_cast<std::uint64_t>(a.k / 2));
        if constexpr (kVec4) {
          const int quads = blocks / 4;
          const std::uint64_t scale_g_stride = a.split_scales ? 4ULL : 512ULL;
#pragma unroll 1
          for (int half = 0; half < 2; ++half) {
            float sum_h[kMaxMatched][2];
#pragma unroll
            for (int m = 0; m < kMaxMatched; ++m) {
              sum_h[m][0] = 0.0f;
              sum_h[m][1] = 0.0f;
            }
            const int rr0 = kGlu ? min(half, rows - 1) : min(half * 2, rows - 1);
            const int rr1 = kGlu ? (min(half, rows - 1) + a.n) : min((half * 2) + 1, rows - 1);
            const std::uint8_t* code_r0 = codes + (static_cast<std::int64_t>(rr0) * (a.k / 2));
            const std::uint8_t* code_r1 = codes + (static_cast<std::int64_t>(rr1) * (a.k / 2));
            const std::uint8_t* scale_r0 =
                ScaleRowBase(scales, static_cast<std::uint64_t>(row0 + rr0),
                             static_cast<std::uint64_t>(blocks), a.split_scales);
            const std::uint8_t* scale_r1 =
                ScaleRowBase(scales, static_cast<std::uint64_t>(row0 + rr1),
                             static_cast<std::uint64_t>(blocks), a.split_scales);
            const auto accum_row = [&](const std::uint8_t* c_row, const std::uint8_t* s_row, int g,
                                       int b0, auto&& out_col) {
              const ExpertCodes256 q = LoadExpertCodes256(
                  c_row + (static_cast<std::int64_t>(g) * 32), a.codes_32b_aligned);
              const std::uint32_t s4 = __ldg(reinterpret_cast<const std::uint32_t*>(
                  s_row + (static_cast<std::uint64_t>(g) * scale_g_stride)));
#pragma unroll
              for (int sub = 0; sub < 4; ++sub) {
                const int2 lo =
                    get_int_from_table_16(static_cast<int>(q.w[2 * sub]), kvalues_mxfp4);
                const int2 hi =
                    get_int_from_table_16(static_cast<int>(q.w[(2 * sub) + 1]), kvalues_mxfp4);
                const float sc = ggml_cuda_ue4m3_to_fp32(static_cast<std::uint8_t>(
                    (s4 >> (8U * static_cast<std::uint32_t>(sub))) & 0xffU));
#pragma unroll
                for (int m = 0; m < kMaxMatched; ++m) {
                  if (m < m_count) {
                    int4 xqm;
                    float dm;
                    if constexpr (kSmemX) {
                      xqm = sh_xq[(m * blocks) + b0 + sub];
                      dm = sh_d[(m * blocks) + b0 + sub];
                    } else {
                      const int x_base = x_base_of(static_cast<int>(grp->slots[m]));
                      xqm = a.xq[x_base + b0 + sub];
                      dm = a.xd[x_base + b0 + sub];
                    }
                    int dot = ggml_cuda_dp4a(lo.x, xqm.x, 0);
                    dot = ggml_cuda_dp4a(lo.y, xqm.y, dot);
                    dot = ggml_cuda_dp4a(hi.x, xqm.z, dot);
                    dot = ggml_cuda_dp4a(hi.y, xqm.w, dot);
                    out_col(m) = fmaf(static_cast<float>(dot), sc * dm, out_col(m));
                  }
                }
              }
            };
#pragma unroll 1
            for (int g = lane; g < quads; g += 32) {
              const int b0 = 4 * g;
              accum_row(code_r0, scale_r0, g, b0, [&](int m) -> float& { return sum_h[m][0]; });
              accum_row(code_r1, scale_r1, g, b0, [&](int m) -> float& { return sum_h[m][1]; });
            }
            if (half == 1 &&
                (tile == tile0 + kTiles - 1 || ((((tile + 1) * 8) + warp) * kOutputs) >= a.n)) {
              ggml_cuda_pdl_lc();
            }
#pragma unroll
            for (int m = 0; m < kMaxMatched; ++m) {
              if (m < m_count) {
#pragma unroll
                for (int p = 0; p < 2; ++p) {
#pragma unroll
                  for (int offset = 16; offset > 0; offset >>= 1) {
                    sum_h[m][p] += __shfl_xor_sync(0xffffffffu, sum_h[m][p], offset, 32);
                  }
                }
                if (lane == 0) {
                  const int s = static_cast<int>(grp->slots[m]);
                  float* out = a.y + (static_cast<std::int64_t>(s) * a.n) + n0;
                  if constexpr (kGlu) {
                    if (half < rows) {
                      out[half] = GemvSwiglu(a, s, e, sum_h[m][0], sum_h[m][1]);
                    }
                  } else {
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                      const int r_out = (half * 2) + p;
                      if (r_out < rows) {
                        if (a.glu_kind == static_cast<int>(MoeGluKind::kRelu2)) {
                          float u = sum_h[m][p];
                          if (a.slot_weights != nullptr) {
                            u *= a.slot_weights[s];
                          }
                          u *= a.up_scale[e];
                          const float rv = fmaxf(u, 0.0f);
                          out[r_out] = rv * rv;
                        } else {
                          out[r_out] = sum_h[m][p];
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        } else {
          float sum[kMaxMatched][kRows];
#pragma unroll
          for (int m = 0; m < kMaxMatched; ++m) {
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
              sum[m][r] = 0.0f;
            }
          }
          {
            const std::uint8_t* code_row[kRows];
            const std::uint8_t* scale_row[kRows];
            const std::uint64_t scale_lane_off =
                a.split_scales ? static_cast<std::uint64_t>(lane)
                               : ((static_cast<std::uint64_t>(lane >> 2) << 9) +
                                  static_cast<std::uint64_t>(lane & 3));
            const std::uint64_t scale_step = a.split_scales ? 32ULL : 4096ULL;
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
              const int rr = min(r % kOutputs, rows - 1) + (kGlu && r >= kOutputs ? a.n : 0);
              code_row[r] = codes + (static_cast<std::int64_t>(rr) * (a.k / 2));
              scale_row[r] = ScaleRowBase(scales, static_cast<std::uint64_t>(row0 + rr),
                                          static_cast<std::uint64_t>(blocks), a.split_scales) +
                             scale_lane_off;
            }
            for (int b = lane; b < blocks; b += 32) {
              uint2 qs[kRows];
              std::uint32_t ss_packed = 0;
#pragma unroll
              for (int r = 0; r < kRows; ++r) {
                qs[r] = LoadExpertCodesEvictFirst(code_row[r] + (b * 8));
                const std::uint8_t s = __ldg(scale_row[r]);
                scale_row[r] += scale_step;
                ss_packed |= static_cast<std::uint32_t>(s) << (8U * static_cast<std::uint32_t>(r));
              }
              if constexpr (kSmemX) {
                int2 lo[kRows];
                int2 hi[kRows];
                float sc[kRows];
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                  lo[r] = get_int_from_table_16(static_cast<int>(qs[r].x), kvalues_mxfp4);
                  hi[r] = get_int_from_table_16(static_cast<int>(qs[r].y), kvalues_mxfp4);
                  sc[r] = ggml_cuda_ue4m3_to_fp32(static_cast<std::uint8_t>(
                      (ss_packed >> (8U * static_cast<std::uint32_t>(r))) & 0xffU));
                }
#pragma unroll
                for (int m = 0; m < kMaxMatched; ++m) {
                  if (m < m_count) {
                    const int4 xqm = sh_xq[(m * blocks) + b];
                    const float dm = sh_d[(m * blocks) + b];
#pragma unroll
                    for (int r = 0; r < kRows; ++r) {
                      int dot = ggml_cuda_dp4a(lo[r].x, xqm.x, 0);
                      dot = ggml_cuda_dp4a(lo[r].y, xqm.y, dot);
                      dot = ggml_cuda_dp4a(hi[r].x, xqm.z, dot);
                      dot = ggml_cuda_dp4a(hi[r].y, xqm.w, dot);
                      sum[m][r] = fmaf(static_cast<float>(dot), sc[r] * dm, sum[m][r]);
                    }
                  }
                }
              } else {
#pragma unroll
                for (int m = 0; m < kMaxMatched; ++m) {
                  if (m < m_count) {
                    const std::int64_t x_base = x_base_of(static_cast<int>(grp->slots[m]));
                    const int4 xqm = a.xq[x_base + b];
                    const float dm = a.xd[x_base + b];
#pragma unroll
                    for (int r = 0; r < kRows; ++r) {
                      const auto sb = static_cast<std::uint8_t>(
                          (ss_packed >> (8U * static_cast<std::uint32_t>(r))) & 0xffU);
                      sum[m][r] = Nvfp4DotBlock(qs[r].x, qs[r].y, sb, xqm, dm, sum[m][r]);
                    }
                  }
                }
              }
            }
          }
          if (tile == tile0 + kTiles - 1 || ((((tile + 1) * 8) + warp) * kOutputs) >= a.n) {
            ggml_cuda_pdl_lc();
          }
#pragma unroll
          for (int m = 0; m < kMaxMatched; ++m) {
            if (m < m_count) {
#pragma unroll
              for (int r = 0; r < kRows; ++r) {
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                  sum[m][r] += __shfl_xor_sync(0xffffffffu, sum[m][r], offset, 32);
                }
              }
              if (lane == 0) {
                const int s = static_cast<int>(grp->slots[m]);
                float* out = kQuantOut ? &sh_qout[m][warp * kOutputs]
                                       : (a.y + (static_cast<std::int64_t>(s) * a.n) + n0);
#pragma unroll
                for (int r = 0; r < kOutputs; ++r) {
                  if (r < rows) {
                    if constexpr (kGlu) {
                      out[r] = GemvSwiglu(a, s, e, sum[m][r], sum[m][r + kOutputs]);
                    } else if (a.glu_kind == static_cast<int>(MoeGluKind::kRelu2)) {
                      float u = sum[m][r];
                      if (a.slot_weights != nullptr) {
                        u *= a.slot_weights[s];
                      }
                      u *= a.up_scale[e];
                      const float rv = fmaxf(u, 0.0f);
                      out[r] = rv * rv;
                    } else {
                      out[r] = sum[m][r];
                    }
                  }
                }
              }
            }
          }
        }
      }
      if constexpr (kQuantOut) {
        flush_qout(tile_n0, m_count);
      }
    }
  }
}

unsigned Blocks(std::int64_t items, int threads) {
  return static_cast<unsigned>((items + threads - 1) / threads);
}

}  // namespace

// ------------------------------------------------------------------ launchers

std::expected<void, KernelFailure> RunMoeRoute(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMoeRoute(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const Route r = RouteOf(node);
    const ggml_tensor* ids = node->src[0];
    const auto* id = static_cast<const std::int32_t*>(ids->data);
    const int stride = static_cast<int>(ids->nb[1] / sizeof(std::int32_t));
    const std::size_t shared = static_cast<std::size_t>(r.experts) * sizeof(int);
    // Rows no slot reaches (ids outside the experts) keep token and expert
    // -1.
    (void)cudaMemsetAsync(const_cast<std::int32_t*>(r.token), 0xff,
                          2 * sizeof(std::int32_t) * static_cast<std::size_t>(r.used) *
                              static_cast<std::size_t>(r.tokens),
                          context.stream());
    RouteCount<<<static_cast<unsigned>(r.chunks), 256, shared, context.stream()>>>(id, stride, r);
    RouteScan<<<1, 512, shared, context.stream()>>>(r);
    RouteAssign<<<static_cast<unsigned>(r.chunks), 128, shared, context.stream()>>>(id, stride, r);
  });
}

std::expected<void, KernelFailure> RunMoeQuantize(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMoeQuantize(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const Route r = RouteOf(node->src[1]);
    const moe::QuantLayout q{
        .k = static_cast<std::uint64_t>(LlmpOpInt(node, 3)),
        .slots = static_cast<std::uint64_t>(r.used) * static_cast<std::uint64_t>(r.tokens),
        .experts = static_cast<std::uint64_t>(r.experts)};
    const Quantized out = QuantizedOf(node->data, q);
    if (UseNvfp4FusedGateUp(r.experts, r.used, r.tokens, LlmpOpInt(node, 4))) {
      QuantizeRows<true><<<static_cast<unsigned>(r.tokens), 128, 0, context.stream()>>>(
          static_cast<const float*>(node->src[0]->data), r, out);
    } else {
      // The padding rows' scales are zero, never stale bytes.
      (void)cudaMemsetAsync(out.scales, 0, q.row_scales() - q.scales(), context.stream());
      QuantizeRows<false><<<static_cast<unsigned>(r.tokens), 128, 0, context.stream()>>>(
          static_cast<const float*>(node->src[0]->data), r, out);
    }
  });
}

template <bool kLinearScales = false>
__global__ void __launch_bounds__(128)
    QuantizeRowsNorm(const float* x, const float* __restrict__ weight, std::int64_t x_row,
                     float eps, Route r, Quantized out) {
#if defined(BLACKWELL_MMA_AVAILABLE)
  extern __shared__ float s_row[];
  __shared__ float warp_tmp[4];
  __shared__ int s_pos[32];
  __shared__ int s_exp[32];
  ggml_cuda_pdl_sync();
  const int t = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n4 = out.k >> 2;
  const bool cache_route = r.used <= 32;
  if (cache_route && tid < r.used) {
    const int p = r.position[(t * r.used) + tid];
    s_pos[tid] = p;
    s_exp[tid] = p >= 0 ? r.expert[p] : -1;
  }
  const auto* x4 = reinterpret_cast<const float4*>(x + (static_cast<std::int64_t>(t) * x_row));
  const auto* w4 = reinterpret_cast<const float4*>(weight);
  auto* s4 = reinterpret_cast<float4*>(s_row);

  // Single-pass register + SMEM cache for x: first 6 float4s per thread stay
  // in registers via unrolled compile-time indices (STACK:0, covers k <= 3072
  // with zero SMEM traffic for x); wider rows spill remaining chunks into
  // s_row (already allocated for out.k floats). Bit-identical.
  float4 cached[6];
  float sum = 0.0f;
#pragma unroll
  for (int iter = 0; iter < 6; ++iter) {
    const int i = tid + (iter * 128);
    if (i < n4) {
      const float4 v = x4[i];
      cached[iter] = v;
      sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  }
  for (int i = tid + (6 * 128); i < n4; i += 128) {
    const float4 v = x4[i];
    s4[i] = v;
    sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
  if (lane == 0) warp_tmp[warp] = sum;
  __syncthreads();
  const float total = warp_tmp[0] + warp_tmp[1] + warp_tmp[2] + warp_tmp[3];
  __syncthreads();
  const float norm_scale = rsqrtf((total / static_cast<float>(out.k)) + eps);

  float amax = 0.0f;
#pragma unroll
  for (int iter = 0; iter < 6; ++iter) {
    const int i = tid + (iter * 128);
    if (i < n4) {
      const float4 xv = cached[iter];
      const float4 wv = w4[i];
      const float4 y = make_float4(norm_scale * xv.x * wv.x, norm_scale * xv.y * wv.y,
                                   norm_scale * xv.z * wv.z, norm_scale * xv.w * wv.w);
      s4[i] = y;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
    }
  }
  for (int i = tid + (6 * 128); i < n4; i += 128) {
    const float4 xv = s4[i];
    const float4 wv = w4[i];
    const float4 y = make_float4(norm_scale * xv.x * wv.x, norm_scale * xv.y * wv.y,
                                 norm_scale * xv.z * wv.z, norm_scale * xv.w * wv.w);
    s4[i] = y;
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  if (lane == 0) warp_tmp[warp] = amax;
  __syncthreads();
  const float bmax = fmaxf(fmaxf(warp_tmp[0], warp_tmp[1]), fmaxf(warp_tmp[2], warp_tmp[3]));
  const float row_scale = bmax / (6.0f * 448.0f);
  const float inv = row_scale > 0.0f ? 1.0f / row_scale : 0.0f;
  ggml_cuda_pdl_lc();
  for (int j = tid; j < r.used; j += 128) {
    const int p = cache_route ? s_pos[j] : r.position[(t * r.used) + j];
    if (p >= 0) out.row_scales[p] = row_scale;
  }
  for (int b = tid; b < out.k / kSub; b += 128) {
    float vals[kSub];
#pragma unroll
    for (int i = 0; i < kSub; i += 4) {
      const float4 v = *reinterpret_cast<const float4*>(s_row + (b * kSub) + i);
      vals[i] = v.x;
      vals[i + 1] = v.y;
      vals[i + 2] = v.z;
      vals[i + 3] = v.w;
    }
    uint2 codes;
    const std::uint8_t scale = QuantizeBlock(vals, inv, codes);
    for (int j = 0; j < r.used; ++j) {
      const int p = cache_route ? s_pos[j] : r.position[(t * r.used) + j];
      if (p >= 0) {
        const int e = cache_route ? s_exp[j] : r.expert[p];
        PutBlock<kLinearScales>(out, r, p, e, b, codes, scale);
      }
    }
  }
#endif
}

std::expected<void, KernelFailure> RunRmsNormMulMoeQuantize(LaunchContext& launch,
                                                            ggml_tensor* norm, ggml_tensor* mul,
                                                            ggml_tensor* quantize) {
  if (auto checked = CheckRmsNormMulMoeQuantize(norm, mul, quantize); !checked) return checked;
  return launch.Run(base::Bytes(0), [norm, mul, quantize](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = norm->src[0];
    const ggml_tensor* w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    float eps = 0.0f;
    std::memcpy(&eps, norm->op_params, sizeof(float));
    const Route r = RouteOf(quantize->src[1]);
    const moe::QuantLayout q{
        .k = static_cast<std::uint64_t>(LlmpOpInt(quantize, 3)),
        .slots = static_cast<std::uint64_t>(r.used) * static_cast<std::uint64_t>(r.tokens),
        .experts = static_cast<std::uint64_t>(r.experts)};
    const Quantized out = QuantizedOf(quantize->data, q);
    const ggml_cuda_kernel_launch_params p(dim3(static_cast<unsigned>(r.tokens)), dim3(128),
                                           q.k * sizeof(float), context.stream());
    if (UseNvfp4FusedGateUp(r.experts, r.used, r.tokens, LlmpOpInt(quantize, 4))) {
      ggml_cuda_kernel_launch(QuantizeRowsNorm<true>, p, static_cast<const float*>(x->data),
                              static_cast<const float*>(w->data),
                              static_cast<std::int64_t>(x->nb[1] / sizeof(float)), eps, r, out);
    } else {
      (void)cudaMemsetAsync(out.scales, 0, q.row_scales() - q.scales(), context.stream());
      ggml_cuda_kernel_launch(QuantizeRowsNorm<false>, p, static_cast<const float*>(x->data),
                              static_cast<const float*>(w->data),
                              static_cast<std::int64_t>(x->nb[1] / sizeof(float)), eps, r, out);
    }
  });
}

std::expected<std::uint64_t, KernelFailure> PlanMoeGemm(const LaunchContext& launch,
                                                        const ggml_tensor* node) {
  if (auto checked = CheckMoeGemm(node); !checked) {
    return std::unexpected(checked.error());
  }
  const auto& device = ggml_cuda_info().devices[launch.device()];
  if (!BlockScaledMmaRuns(static_cast<std::uint32_t>(device.cc / 10)) ||
      !moe::GroupedGemmAvailable()) {
    return Refused("the NVFP4 grouped GEMM needs block-scaled MMA and its SASS for this device");
  }
  const int experts = LlmpOpInt(node, 0);
  const int used = LlmpOpInt(node, 1);
  const int tokens = LlmpOpInt(node, 2);
  const int slots = used * tokens;
  std::uint64_t scratch = static_cast<std::uint64_t>(moe::GroupedGemmScratch(experts, device.nsm));
  if (moe::Nvfp4GroupedMmaAvailable() && experts >= 32) {
    scratch =
        std::max(scratch, static_cast<std::uint64_t>(moe::Nvfp4GroupedGemmScratch(experts, slots)));
    if (LlmpOpOf(node->src[0]) == LlmpOp::kMoeQuantize) {
      // Gate+up MoeGemm is fused into RunMoeGluQuantize whenever
      // UseNvfp4FusedGateUp is active; always include fused scratch here so
      // startup pool sizing (at max prefill_chunk) covers smaller chunks too.
      const std::uint64_t fused_scratch = static_cast<std::uint64_t>(
          moe::Nvfp4GroupedGemmGluQuantScratch(experts, slots, LlmpOpInt(node, 4), device.nsm));
      scratch = std::max(scratch, fused_scratch);
    }
  }
  return scratch;
}

std::expected<void, KernelFailure> RunMoeGemm(LaunchContext& launch, ggml_tensor* node) {
  auto scratch = PlanMoeGemm(launch, node);
  if (!scratch) {
    return std::unexpected(scratch.error());
  }
  if (IsNvfp4FusedGateUpGemm(node)) {
    // Fused into RunMoeGluQuantize (RunNvfp4GroupedGemmGluQuant), skipping the
    // BF16 [slots, 2*ffn] intermediate DRAM write and read.
    return {};
  }
  const int sms = ggml_cuda_info().devices[launch.device()].nsm;
  int status = 0;
  auto ran = launch.Run(base::Bytes(*scratch), [&](ggml_backend_cuda_context& context) {
    ggml_cuda_pool_alloc<std::uint8_t> pool(context.pool(), *scratch);
    const Route r = RouteOf(node->src[1]);
    const moe::QuantLayout q{
        .k = static_cast<std::uint64_t>(LlmpOpInt(node, 3)),
        .slots = static_cast<std::uint64_t>(r.used) * static_cast<std::uint64_t>(r.tokens),
        .experts = static_cast<std::uint64_t>(r.experts)};
    const auto* a = static_cast<const std::uint8_t*>(node->src[0]->data);
    const ggml_tensor* weights = node->src[2];
    const ggml_tensor* weight_scales = node->src[3];
    if (LlmpOpOf(node->src[0]) != LlmpOp::kMoeQuantize &&
        UseNvfp4DownGemm(r.experts, r.used, r.tokens)) {
      const moe::Nvfp4GroupedGemm gemm{
          .groups = r.experts,
          .slots = r.used * r.tokens,
          .n = LlmpOpInt(node, 4),
          .k = LlmpOpInt(node, 3),
          .offsets = r.offsets,
          .a = a + q.codes(),
          .a_scales = a + q.scales(),
          .weights = weights->data,
          .expert_stride = weights->nb[1],
          .codes_offset = static_cast<std::uint64_t>(LlmpOpInt(node, 5)),
          .scales_offset = static_cast<std::uint64_t>(LlmpOpInt(node, 6)),
          .b_scales = weight_scales != nullptr ? weight_scales->data : nullptr,
          .b_scales_stride = weight_scales != nullptr ? weight_scales->nb[1] : 0,
          .d = node->data,
          .out_dtype = moe::Nvfp4OutputDtype::kBf16,
          .scratch = pool.get()};
      status = moe::RunNvfp4GroupedGemm(gemm, sms, context.stream());
      if (status < 0) {
        const std::string what =
            std::format("the NVFP4 grouped MMA failed after queuing (status {})", -status);
        ggml_cuda_error("moe::RunNvfp4GroupedGemm", __func__, __FILE__, __LINE__, what.c_str());
      }
      return;
    }
    const moe::GroupedGemm gemm{
        .groups = r.experts,
        .n = LlmpOpInt(node, 4),
        .k = LlmpOpInt(node, 3),
        .offsets = r.offsets,
        .sf_rows = r.scale_rows,
        .a = a + q.codes(),
        .a_scales = a + q.scales(),
        .weights = weights->data,
        .expert_stride = weights->nb[1],
        .codes_offset = static_cast<std::uint64_t>(LlmpOpInt(node, 5)),
        .scales_offset = static_cast<std::uint64_t>(LlmpOpInt(node, 6)),
        .b_scales = weight_scales != nullptr ? weight_scales->data : nullptr,
        .b_scales_stride = weight_scales != nullptr ? weight_scales->nb[1] : 0,
        .d = node->data,
        .scratch = pool.get()};
    status = moe::RunGroupedGemm(gemm, sms, context.stream());
    if (status < 0) {
      // Work was queued: recorded for LaunchContext::End, which faults.
      const std::string what =
          std::format("the CUTLASS grouped GEMM failed after queuing (status {})", -status - 1);
      ggml_cuda_error("moe::RunGroupedGemm", __func__, __FILE__, __LINE__, what.c_str());
    }
  });
  if (!ran) {
    return ran;
  }
  if (status > 0) {
    return Refused(std::format("CUTLASS refused the grouped GEMM (status {})", status - 1));
  }
  return {};
}

namespace {

nvfp4::RowsLayout DenseRowsOf(const ggml_tensor* node) {
  return {.k = static_cast<std::uint64_t>(LlmpOpInt(node, 0)),
          .rows = static_cast<std::uint64_t>(LlmpOpInt(node, 2))};
}

// The weight's transient scale atoms in the GEMM's workspace, after the
// rows' (RowsLayout::bytes()); none when the weight stores atoms.
std::uint64_t WeightAtomBytes(const ggml_tensor* node) {
  if (LlmpOpInt(node, 3) != 0) return 0;
  const auto n = static_cast<std::uint64_t>(LlmpOpInt(node, 1));
  const auto k = static_cast<std::uint64_t>(LlmpOpInt(node, 0));
  return nvfp4::RowsLayout::Align(nvfp4::PaddedRows(n) * (k / nvfp4::kBlock));
}

nvfp4::Gemm DenseGemmOf(const ggml_tensor* node, const std::uint8_t* rows,
                        const std::uint8_t* weight_atoms) {
  const nvfp4::RowsLayout q = DenseRowsOf(node);
  return {.m = LlmpOpInt(node, 2),
          .n = LlmpOpInt(node, 1),
          .k = LlmpOpInt(node, 0),
          .a = rows == nullptr ? nullptr : rows + q.codes(),
          .a_scales = rows == nullptr ? nullptr : rows + q.scales(),
          .b = node->src[1]->data,
          .b_scales = weight_atoms,
          .alpha = rows == nullptr ? nullptr : reinterpret_cast<const float*>(rows + q.alpha()),
          .d = static_cast<float*>(node->data)};
}

}  // namespace

std::expected<std::uint64_t, KernelFailure> PlanNvfp4Gemm(const LaunchContext& launch,
                                                          const ggml_tensor* node) {
  if (auto checked = CheckNvfp4Gemm(node); !checked) {
    return std::unexpected(checked.error());
  }
  const auto& device = ggml_cuda_info().devices[launch.device()];
  if (!BlockScaledMmaRuns(static_cast<std::uint32_t>(device.cc / 10)) || !nvfp4::Available()) {
    return Refused("the NVFP4 W4A4 GEMM needs block-scaled MMA and its SASS for this device");
  }
  return DenseRowsOf(node).bytes() + WeightAtomBytes(node) +
         nvfp4::Scratch(DenseGemmOf(node, nullptr, nullptr), device.nsm, launch.device());
}

std::expected<void, KernelFailure> RunNvfp4Gemm(LaunchContext& launch, ggml_tensor* node) {
  auto scratch = PlanNvfp4Gemm(launch, node);
  if (!scratch) {
    return std::unexpected(scratch.error());
  }
  const int sms = ggml_cuda_info().devices[launch.device()].nsm;
  int status = 0;
  auto ran = launch.Run(base::Bytes(*scratch), [&](ggml_backend_cuda_context& context) {
    ggml_cuda_pool_alloc<std::uint8_t> pool(context.pool(), *scratch);
    const nvfp4::RowsLayout q = DenseRowsOf(node);
    std::uint8_t* rows = pool.get();
    const ggml_tensor* x = node->src[0];
    const int t = LlmpOpInt(node, 2);
    QuantizeDenseRows<<<static_cast<unsigned>(nvfp4::PaddedRows(q.rows)), 128, 0,
                        context.stream()>>>(
        static_cast<const float*>(x->data), static_cast<std::int64_t>(x->nb[1] / sizeof(float)), t,
        static_cast<const float*>(node->src[3]->data), rows + q.codes(), rows + q.scales(),
        reinterpret_cast<float*>(rows + q.alpha()), static_cast<int>(q.k));
    // A weight stored in scale atoms (format::Layout::kScaleAtoms: a
    // declared W4A4 matrix's import relayout) is read as it is; split
    // scales move into this call's atoms (an execution workspace).
    std::uint8_t* workspace = rows + q.bytes();
    const std::uint8_t* weight_atoms = workspace;
    if (LlmpOpInt(node, 3) != 0) {
      weight_atoms = static_cast<const std::uint8_t*>(node->src[2]->data);
    } else {
      const auto n = static_cast<std::uint32_t>(LlmpOpInt(node, 1));
      const auto words = static_cast<std::uint32_t>(q.k / nvfp4::kBlock / 4U);
      const dim3 grid((words + kAtomRunWords - 1U) / kAtomRunWords,
                      static_cast<unsigned>(nvfp4::PaddedRows(n) / nvfp4::kAtomRows));
      SplitScalesToAtoms<<<grid, 256, 0, context.stream()>>>(
          static_cast<const std::uint32_t*>(node->src[2]->data),
          reinterpret_cast<std::uint32_t*>(workspace), n, words);
    }
    nvfp4::Gemm gemm = DenseGemmOf(node, rows, weight_atoms);
    gemm.scratch = workspace + WeightAtomBytes(node);
    status = nvfp4::Run(gemm, sms, context.stream(), context.device);
    if (status < 0) {
      // Work was queued: recorded for LaunchContext::End, which faults.
      const std::string what =
          std::format("the CUTLASS NVFP4 GEMM failed after queuing (status {})", -status - 1);
      ggml_cuda_error("nvfp4::Run", __func__, __FILE__, __LINE__, what.c_str());
    }
  });
  if (!ran) {
    return ran;
  }
  if (status > 0) {
    return Refused(std::format("CUTLASS refused the NVFP4 GEMM (status {})", status - 1));
  }
  return {};
}

std::expected<void, KernelFailure> RunMoeGluQuantize(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMoeGluQuantize(node); !checked) {
    return checked;
  }
  const ggml_tensor* d1 = node->src[0];
  if (IsNvfp4FusedGateUpGemm(d1) && d1->src[0] == node->src[1] && d1->src[1] == node->src[2]) {
    if (auto d1_ok = CheckMoeGemm(d1); !d1_ok) {
      return d1_ok;
    }
    const auto& device = ggml_cuda_info().devices[launch.device()];
    if (!BlockScaledMmaRuns(static_cast<std::uint32_t>(device.cc / 10)) ||
        !moe::GroupedGemmAvailable()) {
      return Refused("the NVFP4 grouped GEMM needs block-scaled MMA and its SASS for this device");
    }
    const int experts = LlmpOpInt(node, 0);
    const int used = LlmpOpInt(node, 1);
    const int tokens = LlmpOpInt(node, 2);
    const int ffn = LlmpOpInt(node, 3);
    const int slots = used * tokens;
    const std::uint64_t scratch = static_cast<std::uint64_t>(
        moe::Nvfp4GroupedGemmGluQuantScratch(experts, slots, ffn, device.nsm));
    int status = 0;
    auto ran = launch.Run(base::Bytes(scratch), [&](ggml_backend_cuda_context& context) {
      ggml_cuda_pool_alloc<std::uint8_t> pool(context.pool(), scratch);
      const Route r = RouteOf(node->src[2]);
      const auto slots_u = static_cast<std::uint64_t>(slots);
      const auto experts_u = static_cast<std::uint64_t>(experts);
      const moe::QuantLayout q{
          .k = static_cast<std::uint64_t>(ffn), .slots = slots_u, .experts = experts_u};
      const moe::QuantLayout in{.k = static_cast<std::uint64_t>(LlmpOpInt(node->src[1], 3)),
                                .slots = slots_u,
                                .experts = experts_u};
      const Quantized out = QuantizedOf(node->data, q);
      const Quantized a = QuantizedOf(node->src[1]->data, in);
      const ggml_tensor* weights = d1->src[2];
      const ggml_tensor* weight_scales = d1->src[3];
      const moe::Nvfp4GroupedGemmGluQuant gemm{
          .groups = r.experts,
          .slots = slots,
          .ffn = ffn,
          .k = LlmpOpInt(d1, 3),
          .offsets = r.offsets,
          .token = r.token,
          .position = r.position,
          .used = r.used,
          .a = a.codes,
          .a_scales = a.scales,
          .in_row_scales = a.row_scales,
          .weights = weights->data,
          .expert_stride = weights->nb[1],
          .codes_offset = static_cast<std::uint64_t>(LlmpOpInt(d1, 5)),
          .scales_offset = static_cast<std::uint64_t>(LlmpOpInt(d1, 6)),
          .b_scales = weight_scales != nullptr ? weight_scales->data : nullptr,
          .b_scales_stride = weight_scales != nullptr ? weight_scales->nb[1] : 0,
          .gate_scale = static_cast<const float*>(node->src[3]->data),
          .up_scale = static_cast<const float*>(node->src[4]->data),
          .slot_weights =
              node->src[5] != nullptr ? static_cast<const float*>(node->src[5]->data) : nullptr,
          .gate_cap = LlmpOpFloat(node, 4),
          .up_cap = LlmpOpFloat(node, 5),
          .glu_kind = static_cast<moe::Nvfp4GluKind>(LlmpOpInt(node, 6)),
          .out_codes = out.codes,
          .out_scales = out.scales,
          .out_sf_rows = UseNvfp4DownGemm(r.experts, r.used, r.tokens) ? nullptr : r.scale_rows,
          .out_row_scales = out.row_scales,
          .scratch = pool.get()};
      status = moe::RunNvfp4GroupedGemmGluQuant(gemm, device.nsm, context.stream());
      if (status < 0) {
        const std::string what = std::format(
            "the fused NVFP4 grouped MMA GLU+quant failed after queuing (status {})", -status);
        ggml_cuda_error("moe::RunNvfp4GroupedGemmGluQuant", __func__, __FILE__, __LINE__,
                        what.c_str());
      }
    });
    if (!ran) {
      return ran;
    }
    if (status > 0) {
      return Refused(std::format("fused NVFP4 grouped MMA GLU+quant refused (status {})", status));
    }
    return {};
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const Route r = RouteOf(node->src[2]);
    const auto slots = static_cast<std::uint64_t>(r.used) * static_cast<std::uint64_t>(r.tokens);
    const auto experts = static_cast<std::uint64_t>(r.experts);
    const moe::QuantLayout q{
        .k = static_cast<std::uint64_t>(LlmpOpInt(node, 3)), .slots = slots, .experts = experts};
    const moe::QuantLayout in{.k = static_cast<std::uint64_t>(LlmpOpInt(node->src[1], 3)),
                              .slots = slots,
                              .experts = experts};
    const Quantized out = QuantizedOf(node->data, q);
    const Quantized a = QuantizedOf(node->src[1]->data, in);
    if (UseNvfp4DownGemm(r.experts, r.used, r.tokens)) {
      GluQuantizeRows<true>
          <<<static_cast<unsigned>(slots), 128, q.k * sizeof(float), context.stream()>>>(
              static_cast<const __nv_bfloat16*>(node->src[0]->data), a.row_scales,
              static_cast<const float*>(node->src[3]->data),
              static_cast<const float*>(node->src[4]->data),
              node->src[5] != nullptr ? static_cast<const float*>(node->src[5]->data) : nullptr,
              LlmpOpFloat(node, 4), LlmpOpFloat(node, 5), LlmpOpInt(node, 6), r, out);
    } else {
      (void)cudaMemsetAsync(out.scales, 0, q.row_scales() - q.scales(), context.stream());
      GluQuantizeRows<false>
          <<<static_cast<unsigned>(slots), 128, q.k * sizeof(float), context.stream()>>>(
              static_cast<const __nv_bfloat16*>(node->src[0]->data), a.row_scales,
              static_cast<const float*>(node->src[3]->data),
              static_cast<const float*>(node->src[4]->data),
              node->src[5] != nullptr ? static_cast<const float*>(node->src[5]->data) : nullptr,
              LlmpOpFloat(node, 4), LlmpOpFloat(node, 5), LlmpOpInt(node, 6), r, out);
    }
  });
}

std::expected<void, KernelFailure> RunMoeCombineSorted(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMoeCombineSorted(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const Route r = RouteOf(node->src[2]);
    const moe::QuantLayout in{
        .k = static_cast<std::uint64_t>(LlmpOpInt(node->src[1], 3)),
        .slots = static_cast<std::uint64_t>(r.used) * static_cast<std::uint64_t>(r.tokens),
        .experts = static_cast<std::uint64_t>(r.experts)};
    const Quantized a = QuantizedOf(node->src[1]->data, in);
    // Unweighted, ungated or shared-less (LlmpOpInt 3, 4, 5): those slots
    // left out.
    int at = 4;
    const ggml_tensor* weights = LlmpOpInt(node, 3) == 1 ? nullptr : node->src[at++];
    const ggml_tensor* shared = LlmpOpInt(node, 5) == 1 ? nullptr : node->src[at++];
    const ggml_tensor* gate = LlmpOpInt(node, 4) == 1 ? nullptr : node->src[at];
    const auto* d_ptr = static_cast<const __nv_bfloat16*>(node->src[0]->data);
    const auto* ds_ptr = static_cast<const float*>(node->src[3]->data);
    const auto* w_ptr = weights != nullptr ? static_cast<const float*>(weights->data) : nullptr;
    const auto* sh_ptr = shared != nullptr ? static_cast<const float4*>(shared->data) : nullptr;
    const auto* g_ptr = gate != nullptr ? static_cast<const float*>(gate->data) : nullptr;
    auto* dst_ptr = static_cast<float4*>(node->data);
    const bool block_ok =
        (node->ne[0] % 8 == 0) && r.used <= 32 && r.tokens > 0 &&
        (reinterpret_cast<std::uintptr_t>(d_ptr) & 15U) == 0 &&
        (reinterpret_cast<std::uintptr_t>(dst_ptr) & 15U) == 0 &&
        (sh_ptr == nullptr || (reinterpret_cast<std::uintptr_t>(sh_ptr) & 15U) == 0);
    if (block_ok) {
      const ggml_cuda_kernel_launch_params lp(dim3(static_cast<unsigned>(r.tokens)), dim3(256), 0,
                                              context.stream());
      ggml_cuda_kernel_launch(CombineSortedBlock, lp, d_ptr, a.row_scales, ds_ptr, w_ptr, sh_ptr,
                              g_ptr, dst_ptr, r, static_cast<int>(node->ne[0] / 8));
      return;
    }
    const std::int64_t total4 = ggml_nelements(node) / 4;
    CombineSorted<<<Blocks(total4, 256), 256, 0, context.stream()>>>(
        d_ptr, a.row_scales, ds_ptr, w_ptr, sh_ptr, g_ptr, dst_ptr, r,
        static_cast<int>(node->ne[0] / 4), total4);
  });
}

namespace {

struct MoeGemvScratchLayout {
  std::uint64_t xd_offset;
  std::uint64_t num_groups_offset;
  std::uint64_t groups_offset;
  std::uint64_t total_bytes;
};

MoeGemvScratchLayout MoeGemvScratchOf(const ggml_tensor* x, const ggml_tensor* ids) {
  const auto blocks = static_cast<std::uint64_t>(x->ne[0] / kSub);
  const auto slots = static_cast<std::uint64_t>(ids->ne[0] * ids->ne[1]);
  const auto x_rows = x->ne[1] == 1 ? static_cast<std::uint64_t>(ids->ne[1]) : slots;
  const auto align16 = [](std::uint64_t v) { return (v + 15ULL) & ~15ULL; };
  const std::uint64_t xd_off = align16(x_rows * blocks * sizeof(int4));
  const std::uint64_t ng_off = xd_off + align16(x_rows * blocks * sizeof(float));
  const std::uint64_t grp_off = ng_off + 16ULL;
  const std::uint64_t total = grp_off + align16(slots * sizeof(MoeExpertGroup));
  return {.xd_offset = xd_off,
          .num_groups_offset = ng_off,
          .groups_offset = grp_off,
          .total_bytes = total};
}

MoeGemvScratchLayout MoeGemvPreQuantLayout(std::uint64_t dim, std::uint64_t slots) {
  const auto blocks = dim / kSub;
  const auto align16 = [](std::uint64_t v) { return (v + 15ULL) & ~15ULL; };
  const std::uint64_t xd_off = align16(slots * blocks * sizeof(int4));
  const std::uint64_t ng_off = xd_off + align16(slots * blocks * sizeof(float));
  const std::uint64_t grp_off = ng_off + 16ULL;
  const std::uint64_t total = grp_off + align16(slots * sizeof(MoeExpertGroup));
  return {.xd_offset = xd_off,
          .num_groups_offset = ng_off,
          .groups_offset = grp_off,
          .total_bytes = total};
}

}  // namespace

std::expected<std::uint64_t, KernelFailure> PlanMoeGemv(const LaunchContext&,
                                                        const ggml_tensor* node) {
  if (auto checked = CheckMoeGemv(node); !checked) {
    return std::unexpected(checked.error());
  }
  const bool sep_scales = IsMoeGemvSeparateScales(node);
  const ggml_tensor* w = node->src[0];
  const ggml_tensor* x = sep_scales ? node->src[2] : node->src[1];
  const ggml_tensor* ids = sep_scales ? node->src[3] : node->src[2];
  if (!MoeGemvExpertMajor(w->ne[1], ids->ne[0], ids->ne[1]) || IsMoeGemvPreQuantIn(node)) {
    return 0;
  }
  return MoeGemvScratchOf(x, ids).total_bytes;
}

std::expected<void, KernelFailure> RunMoeGemv(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMoeGemv(node); !checked) {
    return checked;
  }
  const bool sep_scales = IsMoeGemvSeparateScales(node);
  const ggml_tensor* w_check = node->src[0];
  const ggml_tensor* x_check = sep_scales ? node->src[2] : node->src[1];
  const ggml_tensor* ids_check = sep_scales ? node->src[3] : node->src[2];
  const bool expert_major = MoeGemvExpertMajor(w_check->ne[1], ids_check->ne[0], ids_check->ne[1]);
  const bool prequant_out = expert_major && IsMoeGemvPreQuantOut(node);
  const bool prequant_in = expert_major && IsMoeGemvPreQuantIn(node);
  const MoeGemvScratchLayout layout = (expert_major && !prequant_in)
                                          ? MoeGemvScratchOf(x_check, ids_check)
                                          : MoeGemvScratchLayout{};
  const std::uint64_t scratch = layout.total_bytes;
  return launch.Run(base::Bytes(scratch), [node, expert_major, prequant_out, prequant_in,
                                           layout](ggml_backend_cuda_context& context) {
    const bool sep_scales = IsMoeGemvSeparateScales(node);
    const bool relu2 = IsMoeGemvRelu2(node);
    const bool glu = IsMoeGemvSwiglu(node);
    const ggml_tensor* w = node->src[0];
    const ggml_tensor* ws = sep_scales ? node->src[1] : nullptr;
    const ggml_tensor* x = sep_scales ? node->src[2] : node->src[1];
    const ggml_tensor* ids = sep_scales ? node->src[3] : node->src[2];
    const ggml_tensor* gate_scale = glu ? node->src[3] : nullptr;
    const ggml_tensor* up_scale = glu ? node->src[4] : (relu2 ? node->src[4] : nullptr);
    const ggml_tensor* slot_weights =
        (glu || (relu2 && (LlmpOpInt(node, 7) & 4) != 0)) ? node->src[5] : nullptr;
    const auto f = [](std::size_t bytes) { return static_cast<std::int64_t>(bytes / 4); };
    const auto codes_off = static_cast<std::uint64_t>(LlmpOpInt(node, 2));
    const bool codes_32b_aligned =
        ((reinterpret_cast<std::uintptr_t>(w->data) | static_cast<std::uintptr_t>(w->nb[1]) |
          static_cast<std::uintptr_t>(codes_off)) &
         31U) == 0U;
    GemvArgs a{
        .weights = static_cast<const std::uint8_t*>(w->data),
        .stride = w->nb[1],
        .experts = static_cast<int>(w->ne[1]),
        .codes = codes_off,
        .scales = static_cast<std::uint64_t>(LlmpOpInt(node, 3)),
        .weight_scales = ws != nullptr ? static_cast<const std::uint8_t*>(ws->data) : nullptr,
        .scales_stride = ws != nullptr ? ws->nb[1] : 0,
        .split_scales = IsMoeGemvSplitScales(node),
        .codes_32b_aligned = codes_32b_aligned,
        .row0 = LlmpOpInt(node, 0),
        .n = static_cast<int>(node->ne[0]),
        .k = static_cast<int>(x->ne[0]),
        .x = static_cast<const float*>(x->data),
        .x_slot = x->ne[1] == 1 ? 0 : f(x->nb[1]),
        .x_token = f(x->nb[2]),
        .xq = nullptr,
        .xd = nullptr,
        .num_groups = nullptr,
        .groups = nullptr,
        .ids = static_cast<const std::int32_t*>(ids->data),
        .ids_stride = static_cast<int>(ids->nb[1] / sizeof(std::int32_t)),
        .used = static_cast<int>(ids->ne[0]),
        .gate_scale = gate_scale != nullptr ? static_cast<const float*>(gate_scale->data) : nullptr,
        .up_scale = up_scale != nullptr ? static_cast<const float*>(up_scale->data) : nullptr,
        .slot_weights =
            slot_weights != nullptr ? static_cast<const float*>(slot_weights->data) : nullptr,
        .gate_cap = glu ? LlmpOpFloat(node, 4) : 0.0f,
        .up_cap = glu ? LlmpOpFloat(node, 5) : 0.0f,
        .glu_kind = (glu || relu2) ? LlmpOpInt(node, 6) : 0,
        .y = static_cast<float*>(node->data),
        .y_xq = nullptr,
        .y_xd = nullptr};
    const auto blocks = static_cast<std::size_t>(a.k / kSub);
    // Measured on GB10 (aeb3373c): kVec4 (4 blocks/lane) regressed C1/decode_8k
    // -1.7% to -3.0% across lightning-30b, super-120b, and qwen3.8-fn-mo due to
    // warp-lane imbalance (quads=29/42) and higher register pressure, while
    // pre-grouped MoeExpertGroup + hoisted ScaleRowBase on !kVec4 win cleanly.
    constexpr bool vec4 = false;
    (void)kGemvVec4MinBlocks;
    const std::size_t per_x_smem = blocks * (sizeof(int4) + sizeof(float));
    if (expert_major) {
      const int slots = static_cast<int>(ids->ne[0] * ids->ne[1]);
      const int x_rows = static_cast<int>(x->ne[1] == 1 ? ids->ne[1] : slots);
      const bool pair_tokens = ids->ne[1] <= 2;
      const bool small_match = ids->ne[1] <= 4;
      const int group_cap = pair_tokens ? 2 : (small_match ? 4 : kMatched);
      ggml_cuda_pool_alloc<std::uint8_t> pool(context.pool());
      if (prequant_in) {
        const auto* in_bytes = static_cast<const std::uint8_t*>(x->data);
        const MoeGemvScratchLayout pq = MoeGemvPreQuantLayout(static_cast<std::uint64_t>(a.k),
                                                              static_cast<std::uint64_t>(slots));
        a.xq = reinterpret_cast<const int4*>(in_bytes);
        a.xd = reinterpret_cast<const float*>(in_bytes + pq.xd_offset);
        a.num_groups = reinterpret_cast<const int*>(in_bytes + pq.num_groups_offset);
        a.groups = reinterpret_cast<const MoeExpertGroup*>(in_bytes + pq.groups_offset);
      } else {
        pool.alloc(layout.total_bytes);
        auto* xq = reinterpret_cast<int4*>(pool.get());
        auto* xd = reinterpret_cast<float*>(pool.get() + layout.xd_offset);
        int* num_groups = nullptr;
        MoeExpertGroup* groups = nullptr;
        if (prequant_out) {
          auto* out_bytes = static_cast<std::uint8_t*>(node->data);
          const MoeGemvScratchLayout pq = MoeGemvPreQuantLayout(static_cast<std::uint64_t>(a.n),
                                                                static_cast<std::uint64_t>(slots));
          a.y_xq = reinterpret_cast<int4*>(out_bytes);
          a.y_xd = reinterpret_cast<float*>(out_bytes + pq.xd_offset);
          num_groups = reinterpret_cast<int*>(out_bytes + pq.num_groups_offset);
          groups = reinterpret_cast<MoeExpertGroup*>(out_bytes + pq.groups_offset);
        } else {
          num_groups = reinterpret_cast<int*>(pool.get() + layout.num_groups_offset);
          groups = reinterpret_cast<MoeExpertGroup*>(pool.get() + layout.groups_offset);
        }
        const ggml_cuda_kernel_launch_params qp(dim3(static_cast<unsigned>(x_rows + 1)), dim3(128),
                                                0, context.stream());
        ggml_cuda_kernel_launch(QuantizeMoeGemvInputsKernel, qp, a.x, a.x_slot, a.x_token, a.used,
                                static_cast<int>(blocks), x_rows, a.ids, a.ids_stride, slots,
                                a.experts, group_cap, xq, xd, num_groups, groups);
        a.xq = xq;
        a.xd = xd;
        a.num_groups = num_groups;
        a.groups = groups;
      }

      const int expert_outputs = glu ? kExpertGemvOutputs<true> : kExpertGemvOutputs<false>;
      const std::int64_t expert_per_block = 8LL * expert_outputs;
      const dim3 expert_grid(
          static_cast<unsigned>((node->ne[0] + expert_per_block - 1) / expert_per_block),
          static_cast<unsigned>(slots));
      // At <= 4 tokens (C1-C4 decode), keep dynamic SMEM at 0 B so occupancy
      // stays high and the low-register m_count == 2 and 3..4 fast paths run.
      // For short K (k <= 512, blocks <= 32), group 2 tiles per CTA to double
      // work per block; wider multi-token verify waves group 2/4 tiles.
      const bool short_k = !glu && blocks <= 32;
      const bool multi_tile_small = short_k || (!pair_tokens && slots >= 40);
      unsigned tiles = 1U;
      if (small_match || expert_grid.x <= 64) {
        tiles = multi_tile_small ? 2U : 1U;
      } else {
        tiles = glu ? 2U : 4U;
      }
      const dim3 tiled((expert_grid.x + tiles - 1) / tiles, expert_grid.y);
      const int max_m = std::min<int>(slots, group_cap);
      const std::size_t smem = static_cast<std::size_t>(max_m) * per_x_smem;
      const std::size_t block_smem = ggml_cuda_info().devices[context.device].smpb;
      const bool use_smem =
          !small_match && ((3U * smem <= block_smem) || (smem <= kGemvMaxSmemBytes));
      const ggml_cuda_kernel_launch_params p(tiled, dim3(256), use_smem ? smem : 0,
                                             context.stream());
      auto launch_experts = [&](auto glu_tag, auto tile_tag, auto match_tag, auto vec4_tag) {
        constexpr bool kG = decltype(glu_tag)::value;
        constexpr int kT = decltype(tile_tag)::value;
        constexpr int kM = decltype(match_tag)::value;
        constexpr bool kV4 = decltype(vec4_tag)::value;
        if constexpr (kM > 4) {
          if (use_smem) {
            if (prequant_out) {
              ggml_cuda_kernel_launch(GemvExperts<kG, kT, kM, true, kV4, true>, p, a);
            } else {
              ggml_cuda_kernel_launch(GemvExperts<kG, kT, kM, true, kV4, false>, p, a);
            }
            return;
          }
        }
        if (prequant_out) {
          ggml_cuda_kernel_launch(GemvExperts<kG, kT, kM, false, kV4, true>, p, a);
        } else {
          ggml_cuda_kernel_launch(GemvExperts<kG, kT, kM, false, kV4, false>, p, a);
        }
      };
      auto dispatch_glu = [&](auto glu_tag, auto vec4_tag) {
        constexpr bool kG = decltype(glu_tag)::value;
        constexpr bool kV4 = decltype(vec4_tag)::value;
        if (pair_tokens) {
          if constexpr (!kG && !kV4) {
            if (tiles == 2U) {
              launch_experts(glu_tag, std::integral_constant<int, 2>{},
                             std::integral_constant<int, 2>{}, vec4_tag);
              return;
            }
          }
          launch_experts(glu_tag, std::integral_constant<int, 1>{},
                         std::integral_constant<int, 2>{}, vec4_tag);
        } else if (small_match) {
          if constexpr (!kV4) {
            if (tiles == 2U) {
              launch_experts(glu_tag, std::integral_constant<int, 2>{},
                             std::integral_constant<int, 4>{}, vec4_tag);
              return;
            }
          }
          launch_experts(glu_tag, std::integral_constant<int, 1>{},
                         std::integral_constant<int, 4>{}, vec4_tag);
        } else if (tiles == 4U) {
          if constexpr (!kG) {
            launch_experts(glu_tag, std::integral_constant<int, 4>{},
                           std::integral_constant<int, kMatched>{}, vec4_tag);
          }
        } else if (tiles == 2U) {
          launch_experts(glu_tag, std::integral_constant<int, 2>{},
                         std::integral_constant<int, kMatched>{}, vec4_tag);
        } else {
          launch_experts(glu_tag, std::integral_constant<int, 1>{},
                         std::integral_constant<int, kMatched>{}, vec4_tag);
        }
      };
      if (glu) {
        if (vec4) {
          dispatch_glu(std::true_type{}, std::true_type{});
        } else {
          dispatch_glu(std::true_type{}, std::false_type{});
        }
      } else {
        if (vec4) {
          dispatch_glu(std::false_type{}, std::true_type{});
        } else {
          dispatch_glu(std::false_type{}, std::false_type{});
        }
      }
      return;
    }
    const int outputs = glu ? kGemvOutputs<true> : kGemvOutputs<false>;
    const std::int64_t per_block = 8LL * outputs;
    const dim3 grid(static_cast<unsigned>((node->ne[0] + per_block - 1) / per_block),
                    static_cast<unsigned>(ids->ne[0] * ids->ne[1]));
    // Per-slot Gemv keeps x quantization inline (in the shadow of the DRAM
    // weight loads, avoiding a __syncthreads() barrier ahead of the first load).
    const ggml_cuda_kernel_launch_params params(grid, dim3(256), 0, context.stream());
    if (glu) {
      if (vec4) {
        ggml_cuda_kernel_launch(Gemv<true, true>, params, a);
      } else {
        ggml_cuda_kernel_launch(Gemv<true, false>, params, a);
      }
    } else {
      if (vec4) {
        ggml_cuda_kernel_launch(Gemv<false, true>, params, a);
      } else {
        ggml_cuda_kernel_launch(Gemv<false, false>, params, a);
      }
    }
  });
}

void SetMoeGemvMajorTokensOverride(int tokens) { moe_gemv_major_tokens_override = tokens; }

int MoeGemvMajorTokensOverride() { return moe_gemv_major_tokens_override; }

void ApplyMoeGemvDiagnosticEnvironment() {
  static std::once_flag once;
  std::call_once(once, [] {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): once, before this process's first launch
    const char* text = std::getenv("LLMP_DIAGNOSTIC_MOE_GEMV_MAJOR_TOKENS");
    if (text == nullptr) return;
    int tokens = 0;
    const std::string_view view(text);
    const auto parsed = std::from_chars(view.data(), view.data() + view.size(), tokens);
    if (view.empty() || parsed.ec != std::errc{} || parsed.ptr != view.data() + view.size() ||
        tokens < 0 || tokens > static_cast<int>(kMoeGemvWaveTokens) + 1) {
      // A mistyped A/B arm must not silently run the default form.
      std::fprintf(stderr, "LLMP_DIAGNOSTIC_MOE_GEMV_MAJOR_TOKENS='%s' is 0 (the policy) or 1-%d\n",
                   text, static_cast<int>(kMoeGemvWaveTokens) + 1);
      std::abort();
    }
    moe_gemv_major_tokens_override = tokens;
  });
}

// ------------------------------------------------ MXFP8 routed-expert GEMM

namespace {

__global__ void Mxfp8MoeQuantizeBroadcastKernel(const float* __restrict__ x, Route r,
                                                std::uint8_t* __restrict__ codes,
                                                std::uint8_t* __restrict__ scales, int k) {
  const int t = static_cast<int>(blockIdx.x);
  const int blocks = k / 32;
  const float* row = x + (static_cast<std::int64_t>(t) * k);
  for (int b = static_cast<int>(threadIdx.x); b < blocks; b += blockDim.x) {
    float4 v[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = *reinterpret_cast<const float4*>(row + (b * 32) + (i * 4));
      amax = fmaxf(amax,
                   fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
    }
    const std::uint32_t sc = mxfp8::ScaleCode(amax);
    const float inv = mxfp8::InverseScale(sc);
    uint4 lo, hi;
    lo.x = mxfp8::Pack4(v[0].x, v[0].y, v[0].z, v[0].w, inv);
    lo.y = mxfp8::Pack4(v[1].x, v[1].y, v[1].z, v[1].w, inv);
    lo.z = mxfp8::Pack4(v[2].x, v[2].y, v[2].z, v[2].w, inv);
    lo.w = mxfp8::Pack4(v[3].x, v[3].y, v[3].z, v[3].w, inv);
    hi.x = mxfp8::Pack4(v[4].x, v[4].y, v[4].z, v[4].w, inv);
    hi.y = mxfp8::Pack4(v[5].x, v[5].y, v[5].z, v[5].w, inv);
    hi.z = mxfp8::Pack4(v[6].x, v[6].y, v[6].z, v[6].w, inv);
    hi.w = mxfp8::Pack4(v[7].x, v[7].y, v[7].z, v[7].w, inv);
    for (int j = 0; j < r.used; ++j) {
      const int p = r.position[(t * r.used) + j];
      if (p < 0) continue;
      auto* dst = reinterpret_cast<uint4*>(codes + (static_cast<std::int64_t>(p) * k) + (b * 32));
      dst[0] = lo;
      dst[1] = hi;
      const int e = r.expert[p];
      const auto scale_row = static_cast<std::uint64_t>(r.scale_rows[e] + (p - r.offsets[e]));
      scales[moe::SfOffset(scale_row, static_cast<std::uint64_t>(b),
                           static_cast<std::uint64_t>(blocks))] = static_cast<std::uint8_t>(sc);
    }
  }
}

__global__ void Mxfp8MoeQuantizePerSlotKernel(const float* __restrict__ x, Route r,
                                              std::uint8_t* __restrict__ codes,
                                              std::uint8_t* __restrict__ scales, int k) {
  const int slot = static_cast<int>(blockIdx.x);
  const int p = r.position[slot];
  if (p < 0) return;
  const int e = r.expert[p];
  const int blocks = k / 32;
  const float* row = x + (static_cast<std::int64_t>(slot) * k);
  const auto scale_row = static_cast<std::uint64_t>(r.scale_rows[e] + (p - r.offsets[e]));
  for (int b = static_cast<int>(threadIdx.x); b < blocks; b += blockDim.x) {
    float4 v[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = *reinterpret_cast<const float4*>(row + (b * 32) + (i * 4));
      amax = fmaxf(amax,
                   fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
    }
    const std::uint32_t sc = mxfp8::ScaleCode(amax);
    const float inv = mxfp8::InverseScale(sc);
    uint4 lo, hi;
    lo.x = mxfp8::Pack4(v[0].x, v[0].y, v[0].z, v[0].w, inv);
    lo.y = mxfp8::Pack4(v[1].x, v[1].y, v[1].z, v[1].w, inv);
    lo.z = mxfp8::Pack4(v[2].x, v[2].y, v[2].z, v[2].w, inv);
    lo.w = mxfp8::Pack4(v[3].x, v[3].y, v[3].z, v[3].w, inv);
    hi.x = mxfp8::Pack4(v[4].x, v[4].y, v[4].z, v[4].w, inv);
    hi.y = mxfp8::Pack4(v[5].x, v[5].y, v[5].z, v[5].w, inv);
    hi.z = mxfp8::Pack4(v[6].x, v[6].y, v[6].z, v[6].w, inv);
    hi.w = mxfp8::Pack4(v[7].x, v[7].y, v[7].z, v[7].w, inv);
    auto* dst = reinterpret_cast<uint4*>(codes + (static_cast<std::int64_t>(p) * k) + (b * 32));
    dst[0] = lo;
    dst[1] = hi;
    scales[moe::SfOffset(scale_row, static_cast<std::uint64_t>(b),
                         static_cast<std::uint64_t>(blocks))] = static_cast<std::uint8_t>(sc);
  }
}

__global__ void Mxfp8MoeSwizzleKernel(const std::uint8_t* __restrict__ src, std::size_t src_pitch,
                                      std::uint8_t* __restrict__ dst, int n, int padded_n,
                                      int blocks, int experts) {
  const std::int64_t per_expert = static_cast<std::int64_t>(padded_n) * blocks;
  const std::int64_t total = per_expert * experts;
  const std::int64_t idx = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (idx >= total) return;
  const std::int64_t e = idx / per_expert;
  const std::int64_t rem = idx % per_expert;
  const int row = static_cast<int>(rem / blocks);
  const int b = static_cast<int>(rem % blocks);
  const std::uint8_t val = row < n ? src[(static_cast<std::size_t>(e) * src_pitch) +
                                         (static_cast<std::size_t>(row) * blocks) + b]
                                   : std::uint8_t{0};
  dst[(e * per_expert) + static_cast<std::int64_t>(moe::SfOffset(
                             static_cast<std::uint64_t>(row), static_cast<std::uint64_t>(b),
                             static_cast<std::uint64_t>(blocks)))] = val;
}

__device__ __forceinline__ float ApplyMxfp8Glu(float g, float u, int glu_kind, float gate_cap,
                                               float inv_gc, float up_cap, float inv_uc) {
  if (glu_kind == static_cast<int>(MoeGluKind::kGeGluTanh)) {
    return GeluTanh(g) * u;
  }
  if (gate_cap > 0.0f) {
    return (gate_cap * tanhf(g * inv_gc) * Sigmoid(g)) * (up_cap * tanhf(u * inv_uc));
  }
  return Silu(g) * u;
}

__global__ void Mxfp8MoeGluQuantizeKernel(const float* __restrict__ d,
                                          const float* __restrict__ slot_weights, float gate_cap,
                                          float up_cap, int glu_kind, Route r,
                                          std::uint8_t* __restrict__ codes,
                                          std::uint8_t* __restrict__ scales, int f) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= r.offsets[r.experts]) return;
  const int tid = static_cast<int>(threadIdx.x);
  float w = 1.0f;
  if (slot_weights != nullptr) {
    __shared__ float s_w;
    if (tid == 0) {
      const int t = r.token[row];
      float sw = __uint_as_float(0x7fc00000u);
      for (int j = 0; j < r.used; ++j) {
        if (r.position[(t * r.used) + j] == row) {
          sw = slot_weights[(t * r.used) + j];
          break;
        }
      }
      s_w = sw;
    }
    __syncthreads();
    w = s_w;
  }
  const int e = r.expert[row];
  const int blocks = f / 32;
  const auto scale_row = static_cast<std::uint64_t>(r.scale_rows[e] + (row - r.offsets[e]));
  const float inv_gc = gate_cap > 0.0f ? 1.0f / gate_cap : 0.0f;
  const float inv_uc = up_cap > 0.0f ? 1.0f / up_cap : 0.0f;
  const bool relu2 = glu_kind == static_cast<int>(MoeGluKind::kRelu2);
  const float* d_row = relu2 ? (d + (static_cast<std::int64_t>(row) * f))
                             : (d + (static_cast<std::int64_t>(row) * 2 * f));
  for (int b = tid; b < blocks; b += static_cast<int>(blockDim.x)) {
    float4 v[8];
    float amax = 0.0f;
    if (relu2) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float4 u = *reinterpret_cast<const float4*>(d_row + (b * 32) + (i * 4));
        const float r0 = fmaxf(u.x * w, 0.0f);
        const float r1 = fmaxf(u.y * w, 0.0f);
        const float r2 = fmaxf(u.z * w, 0.0f);
        const float r3 = fmaxf(u.w * w, 0.0f);
        v[i] = make_float4(r0 * r0, r1 * r1, r2 * r2, r3 * r3);
        amax = fmaxf(amax, fmaxf(fmaxf(v[i].x, v[i].y), fmaxf(v[i].z, v[i].w)));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float4 g = *reinterpret_cast<const float4*>(d_row + (b * 32) + (i * 4));
        const float4 u = *reinterpret_cast<const float4*>(d_row + f + (b * 32) + (i * 4));
        v[i] = make_float4(
            ApplyMxfp8Glu(g.x * w, u.x * w, glu_kind, gate_cap, inv_gc, up_cap, inv_uc),
            ApplyMxfp8Glu(g.y * w, u.y * w, glu_kind, gate_cap, inv_gc, up_cap, inv_uc),
            ApplyMxfp8Glu(g.z * w, u.z * w, glu_kind, gate_cap, inv_gc, up_cap, inv_uc),
            ApplyMxfp8Glu(g.w * w, u.w * w, glu_kind, gate_cap, inv_gc, up_cap, inv_uc));
        amax = fmaxf(
            amax, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
      }
    }
    const std::uint32_t sc = mxfp8::ScaleCode(amax);
    const float inv = mxfp8::InverseScale(sc);
    uint4 lo, hi;
    lo.x = mxfp8::Pack4(v[0].x, v[0].y, v[0].z, v[0].w, inv);
    lo.y = mxfp8::Pack4(v[1].x, v[1].y, v[1].z, v[1].w, inv);
    lo.z = mxfp8::Pack4(v[2].x, v[2].y, v[2].z, v[2].w, inv);
    lo.w = mxfp8::Pack4(v[3].x, v[3].y, v[3].z, v[3].w, inv);
    hi.x = mxfp8::Pack4(v[4].x, v[4].y, v[4].z, v[4].w, inv);
    hi.y = mxfp8::Pack4(v[5].x, v[5].y, v[5].z, v[5].w, inv);
    hi.z = mxfp8::Pack4(v[6].x, v[6].y, v[6].z, v[6].w, inv);
    hi.w = mxfp8::Pack4(v[7].x, v[7].y, v[7].z, v[7].w, inv);
    auto* dst = reinterpret_cast<uint4*>(codes + (static_cast<std::int64_t>(row) * f) + (b * 32));
    dst[0] = lo;
    dst[1] = hi;
    scales[moe::SfOffset(scale_row, static_cast<std::uint64_t>(b),
                         static_cast<std::uint64_t>(blocks))] = static_cast<std::uint8_t>(sc);
  }
}

__global__ void Mxfp8MoeCombineSortedKernel(const float4* __restrict__ d,
                                            const float* __restrict__ weights,
                                            const float4* __restrict__ shared,
                                            const float* __restrict__ shared_gate,
                                            float4* __restrict__ dst, Route r, int width4,
                                            std::int64_t total4) {
  const std::int64_t i = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i >= total4) return;
  const std::int64_t t = i / width4;
  const std::int64_t c4 = i % width4;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int j = 0; j < r.used; ++j) {
    const int p = r.position[(t * r.used) + j];
    const float nan = __uint_as_float(0x7fc00000u);
    const float w = weights != nullptr ? weights[(t * r.used) + j] : 1.0f;
    const float4 v =
        p >= 0 ? d[(static_cast<std::int64_t>(p) * width4) + c4] : make_float4(nan, nan, nan, nan);
    const float4 e =
        make_float4(__fmul_rn(v.x, w), __fmul_rn(v.y, w), __fmul_rn(v.z, w), __fmul_rn(v.w, w));
    acc = j == 0 ? e : make_float4(acc.x + e.x, acc.y + e.y, acc.z + e.z, acc.w + e.w);
  }
  if (shared != nullptr) {
    const float sg = shared_gate != nullptr ? Sigmoid(shared_gate[t]) : 1.0f;
    const float4 s = shared[i];
    acc = make_float4(acc.x + __fmul_rn(s.x, sg), acc.y + __fmul_rn(s.y, sg),
                      acc.z + __fmul_rn(s.z, sg), acc.w + __fmul_rn(s.w, sg));
  }
  dst[i] = acc;
}

__global__ void Mxfp8MoeUnsortKernel(const float4* __restrict__ d, Route r,
                                     float4* __restrict__ out, int n4, std::int64_t total4) {
  const std::int64_t idx = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (idx >= total4) return;
  const int c = static_cast<int>(idx % n4);
  const int slot = static_cast<int>(idx / n4);
  const int p = r.position[slot];
  const float nan = __uint_as_float(0x7fc00000u);
  out[idx] = p >= 0 ? d[(static_cast<std::int64_t>(p) * n4) + c] : make_float4(nan, nan, nan, nan);
}

}  // namespace

std::expected<void, KernelFailure> RunMxfp8MoeQuantize(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMxfp8MoeQuantize(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const Route r = RouteOf(node->src[1]);
    const int k = LlmpOpInt(node, 3);
    const mxfp8::GroupedRowsLayout q{
        .k = static_cast<std::uint64_t>(k),
        .slots = static_cast<std::uint64_t>(r.used) * static_cast<std::uint64_t>(r.tokens),
        .experts = static_cast<std::uint64_t>(r.experts)};
    auto* base = static_cast<std::uint8_t*>(node->data);
    auto* codes = base + q.codes();
    auto* scales = base + q.scales();
    (void)cudaMemsetAsync(scales, 0, q.scale_bytes(), context.stream());
    const bool broadcast = node->src[0]->ne[1] == 1;
    if (broadcast) {
      Mxfp8MoeQuantizeBroadcastKernel<<<static_cast<unsigned>(r.tokens), 128, 0,
                                        context.stream()>>>(
          static_cast<const float*>(node->src[0]->data), r, codes, scales, k);
    } else {
      Mxfp8MoeQuantizePerSlotKernel<<<static_cast<unsigned>(r.used * r.tokens), 128, 0,
                                      context.stream()>>>(
          static_cast<const float*>(node->src[0]->data), r, codes, scales, k);
    }
  });
}

std::expected<void, KernelFailure> RunMxfp8MoeSwizzle(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMxfp8MoeSwizzle(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* scales = node->src[0];
    const int n = LlmpOpInt(node, 0);
    const int k = LlmpOpInt(node, 1);
    const int padded_n = static_cast<int>(mxfp8::PaddedRows(static_cast<std::uint64_t>(n)));
    const int blocks = k / 32;
    const int experts = static_cast<int>(scales->ne[1]);
    const std::int64_t total = static_cast<std::int64_t>(padded_n) * blocks * experts;
    constexpr int threads = 256;
    Mxfp8MoeSwizzleKernel<<<static_cast<unsigned>((total + threads - 1) / threads), threads, 0,
                            context.stream()>>>(
        static_cast<const std::uint8_t*>(scales->data), scales->nb[1],
        static_cast<std::uint8_t*>(node->data), n, padded_n, blocks, experts);
  });
}

std::expected<std::uint64_t, KernelFailure> PlanMxfp8MoeGemm(const LaunchContext& launch,
                                                             const ggml_tensor* node) {
  if (auto checked = CheckMxfp8MoeGemm(node); !checked) {
    return std::unexpected(checked.error());
  }
  const auto& device = ggml_cuda_info().devices[launch.device()];
  if (!BlockScaledMmaRuns(static_cast<std::uint32_t>(device.cc / 10), execution::kHwFp8) ||
      !mxfp8::GroupedGemmAvailable()) {
    return Refused("the MXFP8 grouped GEMM needs block-scaled MMA and its SASS for this device");
  }
  return static_cast<std::uint64_t>(
      mxfp8::GroupedGemmScratch(LlmpOpInt(node, 0), device.nsm, launch.device()));
}

std::expected<void, KernelFailure> RunMxfp8MoeGemm(LaunchContext& launch, ggml_tensor* node) {
  auto scratch = PlanMxfp8MoeGemm(launch, node);
  if (!scratch) return std::unexpected(scratch.error());
  const int sms = ggml_cuda_info().devices[launch.device()].nsm;
  int status = 0;
  auto ran = launch.Run(base::Bytes(*scratch), [&](ggml_backend_cuda_context& context) {
    ggml_cuda_pool_alloc<std::uint8_t> pool(context.pool(), *scratch);
    const Route r = RouteOf(node->src[1]);
    const int k = LlmpOpInt(node, 3);
    const int n = LlmpOpInt(node, 4);
    const mxfp8::GroupedRowsLayout q{
        .k = static_cast<std::uint64_t>(k),
        .slots = static_cast<std::uint64_t>(r.used) * static_cast<std::uint64_t>(r.tokens),
        .experts = static_cast<std::uint64_t>(r.experts)};
    const auto* a = static_cast<const std::uint8_t*>(node->src[0]->data);
    const ggml_tensor* codes = node->src[2];
    const ggml_tensor* scales = node->src[3];
    const mxfp8::GroupedGemm gemm{.groups = r.experts,
                                  .n = n,
                                  .k = k,
                                  .offsets = r.offsets,
                                  .sf_rows = r.scale_rows,
                                  .a = a + q.codes(),
                                  .a_scales = a + q.scales(),
                                  .b = codes->data,
                                  .b_stride = codes->nb[1],
                                  .b_scales = scales->data,
                                  .b_scales_stride = scales->nb[1],
                                  .d = node->data,
                                  .scratch = pool.get()};
    status = mxfp8::RunGroupedGemm(gemm, sms, context.stream(), context.device);
    if (status < 0) {
      const std::string what = std::format(
          "the CUTLASS MXFP8 grouped GEMM failed after queuing (status {})", -status - 1);
      ggml_cuda_error("mxfp8::RunGroupedGemm", __func__, __FILE__, __LINE__, what.c_str());
    }
  });
  if (!ran) return ran;
  if (status > 0) {
    return Refused(std::format("CUTLASS refused the MXFP8 grouped GEMM (status {})", status - 1));
  }
  return {};
}

std::expected<void, KernelFailure> RunMxfp8MoeUnsort(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMxfp8MoeUnsort(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const Route r = RouteOf(node->src[1]);
    const int n4 = static_cast<int>(node->ne[0] / 4);
    const std::int64_t total4 = static_cast<std::int64_t>(n4) * r.used * r.tokens;
    constexpr int threads = 256;
    Mxfp8MoeUnsortKernel<<<static_cast<unsigned>((total4 + threads - 1) / threads), threads, 0,
                           context.stream()>>>(static_cast<const float4*>(node->src[0]->data), r,
                                               static_cast<float4*>(node->data), n4, total4);
  });
}

std::expected<void, KernelFailure> RunMxfp8MoeGluQuantize(LaunchContext& launch,
                                                          ggml_tensor* node) {
  if (auto checked = CheckMxfp8MoeGluQuantize(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const Route r = RouteOf(node->src[1]);
    const int f = LlmpOpInt(node, 3);
    const auto slots = static_cast<std::uint64_t>(r.used) * static_cast<std::uint64_t>(r.tokens);
    const mxfp8::GroupedRowsLayout q{.k = static_cast<std::uint64_t>(f),
                                     .slots = slots,
                                     .experts = static_cast<std::uint64_t>(r.experts)};
    auto* base = static_cast<std::uint8_t*>(node->data);
    auto* codes = base + q.codes();
    auto* scales = base + q.scales();
    (void)cudaMemsetAsync(scales, 0, q.scale_bytes(), context.stream());
    const float* slot_weights =
        LlmpOpInt(node, 7) != 0 ? static_cast<const float*>(node->src[2]->data) : nullptr;
    Mxfp8MoeGluQuantizeKernel<<<static_cast<unsigned>(slots), 128, 0, context.stream()>>>(
        static_cast<const float*>(node->src[0]->data), slot_weights, LlmpOpFloat(node, 4),
        LlmpOpFloat(node, 5), LlmpOpInt(node, 6), r, codes, scales, f);
  });
}

std::expected<void, KernelFailure> RunMxfp8MoeCombineSorted(LaunchContext& launch,
                                                            ggml_tensor* node) {
  if (auto checked = CheckMxfp8MoeCombineSorted(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const Route r = RouteOf(node->src[1]);
    int at = 2;
    const ggml_tensor* weights = LlmpOpInt(node, 3) == 1 ? nullptr : node->src[at++];
    const ggml_tensor* shared = LlmpOpInt(node, 5) == 1 ? nullptr : node->src[at++];
    const ggml_tensor* gate = LlmpOpInt(node, 4) == 1 ? nullptr : node->src[at];
    const std::int64_t total4 = ggml_nelements(node) / 4;
    Mxfp8MoeCombineSortedKernel<<<Blocks(total4, 256), 256, 0, context.stream()>>>(
        static_cast<const float4*>(node->src[0]->data),
        weights != nullptr ? static_cast<const float*>(weights->data) : nullptr,
        shared != nullptr ? static_cast<const float4*>(shared->data) : nullptr,
        gate != nullptr ? static_cast<const float*>(gate->data) : nullptr,
        static_cast<float4*>(node->data), r, static_cast<int>(node->ne[0] / 4), total4);
  });
}

// ------------------------------------------------ MXFP8 routed-expert GEMV

namespace {

__device__ __forceinline__ uint4 LoadMxfp8CodesEvictFirst(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL
  uint4 out;
  asm volatile("ld.global.cs.L2::256B.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
               : "l"(ptr));
  return out;
#else
  return __ldcs(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ float Mxfp8Dot4(std::uint32_t word, float4 x, float dot) {
  const float2 lo = precision::E4m3x2(static_cast<std::uint16_t>(word & 0xffffu));
  const float2 hi = precision::E4m3x2(static_cast<std::uint16_t>(word >> 16));
  dot = fmaf(lo.x, x.x, dot);
  dot = fmaf(lo.y, x.y, dot);
  dot = fmaf(hi.x, x.z, dot);
  dot = fmaf(hi.y, x.w, dot);
  return dot;
}

__device__ __forceinline__ float Mxfp8Dot16(uint4 q, const float4* xv) {
  float dot = 0.0f;
  dot = Mxfp8Dot4(q.x, xv[0], dot);
  dot = Mxfp8Dot4(q.y, xv[1], dot);
  dot = Mxfp8Dot4(q.z, xv[2], dot);
  dot = Mxfp8Dot4(q.w, xv[3], dot);
  return dot;
}

struct Mxfp8MoeGemvArgs {
  const std::uint8_t* __restrict__ codes;
  const std::uint8_t* __restrict__ scales;
  std::size_t codes_stride;
  std::size_t scales_stride;
  // Plain coherent pointers (not __restrict__): PDL-read after ggml_cuda_pdl_sync().
  const float* x;
  const std::int32_t* ids;
  const int* num_groups;
  const MoeExpertGroup* groups;
  const float* slot_weights;
  float* y;
  int n;
  int k;
  int experts;
  int used;
  int ids_stride;
  float gate_cap;
  float up_cap;
  int glu_kind;
  bool x_per_slot;
};

// Single-CTA wave-0 expert-group builder for MXFP8 MoE decode GEMV (tokens >= 2):
// mirrors QuantizeMoeGemvInputsKernel's 128-thread parallel SMEM grouping for
// slots <= 128 and warp-0 bitmap fallback for 128 < slots <= kMaxGemvSlots.
// Plain coherent ids pointer keeps RE-069 clean across PDL.
__global__ void __launch_bounds__(128)
    Mxfp8MoeBuildGroupsKernel(const std::int32_t* ids, int ids_stride, int used, int slots,
                              int experts, int max_matched, int* __restrict__ out_num_groups,
                              MoeExpertGroup* __restrict__ out_groups) {
  const int tid = static_cast<int>(threadIdx.x);
  ggml_cuda_pdl_sync();
  ggml_cuda_pdl_lc();
  __shared__ int sh_ids[kMaxGemvSlots];
  for (int s = tid; s < slots; s += 128) {
    sh_ids[s] = ids[(static_cast<std::int64_t>(s / used) * ids_stride) + (s % used)];
  }
  if (slots <= 128) {
    __shared__ int sh_warp_leaders[4];
    __shared__ int sh_group_of[128];
    __shared__ int sh_count[128];
    __syncthreads();
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool active = tid < slots;
    const int e = active ? sh_ids[tid] : -1;
    int rank = 0;
    int leader_tid = tid;
    if (active && e >= 0 && e < experts) {
      for (int j = 0; j < tid; ++j) {
        if (sh_ids[j] == e) {
          if ((rank % max_matched) == 0) {
            leader_tid = j;
          }
          ++rank;
        }
      }
    }
    const int sub_rank = (active && e >= 0 && e < experts) ? (rank % max_matched) : 0;
    const bool is_leader = active && (sub_rank == 0);
    const std::uint32_t lead_mask = __ballot_sync(0xffffffffu, is_leader);
    if (lane == 0) {
      sh_warp_leaders[warp] = __popc(lead_mask);
    }
    __syncthreads();
    if (tid == 0) {
      const int w0 = sh_warp_leaders[0];
      const int w1 = sh_warp_leaders[1];
      const int w2 = sh_warp_leaders[2];
      const int w3 = sh_warp_leaders[3];
      sh_warp_leaders[0] = 0;
      sh_warp_leaders[1] = w0;
      sh_warp_leaders[2] = w0 + w1;
      sh_warp_leaders[3] = w0 + w1 + w2;
      *out_num_groups = w0 + w1 + w2 + w3;
    }
    __syncthreads();
    const int my_group =
        sh_warp_leaders[warp] + __popc(lead_mask & ((1u << static_cast<unsigned>(lane)) - 1u));
    if (is_leader) {
      sh_group_of[tid] = my_group;
      sh_count[my_group] = 0;
      out_groups[my_group].expert = e;
    }
    __syncthreads();
    if (active) {
      const int g = is_leader ? my_group : sh_group_of[leader_tid];
      out_groups[g].slots[sub_rank] = static_cast<std::uint16_t>(tid);
      atomicAdd(&sh_count[g], 1);
    }
    __syncthreads();
    if (is_leader) {
      out_groups[my_group].count = sh_count[my_group];
    }
    return;
  }
  __shared__ std::uint32_t sh_done[kMaxGemvSlots / 32];
  if (tid < kMaxGemvSlots / 32) {
    sh_done[tid] = 0u;
  }
  __syncthreads();
  if (tid < 32) {
    int ng = 0;
    for (int s = 0; s < slots; ++s) {
      const int w_idx = s >> 5;
      const std::uint32_t bit = 1u << (s & 31);
      if ((sh_done[w_idx] & bit) != 0u) {
        continue;
      }
      const int e = sh_ids[s];
      if (e < 0 || e >= experts) {
        if (tid == 0) {
          out_groups[ng].expert = e;
          out_groups[ng].count = 1;
          out_groups[ng].slots[0] = static_cast<std::uint16_t>(s);
          sh_done[w_idx] |= bit;
        }
        __syncwarp();
        ++ng;
        continue;
      }
      int found = 0;
      for (int base = s & ~31; base < slots && found < max_matched; base += 32) {
        const int idx = base + tid;
        const std::uint32_t done_mask = sh_done[base >> 5];
        const bool match =
            (idx >= s) && (idx < slots) && ((done_mask & (1u << tid)) == 0u) && (sh_ids[idx] == e);
        const std::uint32_t m_ballot = __ballot_sync(0xffffffffu, match);
        if (m_ballot == 0u) {
          continue;
        }
        const int rank = found + __popc(m_ballot & ((1u << tid) - 1u));
        const bool take = match && (rank < max_matched);
        if (take) {
          out_groups[ng].slots[rank] = static_cast<std::uint16_t>(idx);
        }
        const std::uint32_t taken_ballot = __ballot_sync(0xffffffffu, take);
        if (tid == 0) {
          sh_done[base >> 5] = done_mask | taken_ballot;
        }
        __syncwarp();
        found += __popc(taken_ballot);
      }
      if (tid == 0) {
        out_groups[ng].expert = e;
        out_groups[ng].count = found;
      }
      ++ng;
    }
    if (tid == 0) {
      *out_num_groups = ng;
    }
  }
}

// Expert-major slot-deduplicated MXFP8 decode GEMV for tokens <= 16 (0 B SMEM).
// Each warp computes 4 output rows (32 rows per 256-thread CTA = one CUTLASS scale-atom
// group) over split or scale-atom expert scales directly in place, with 2-stage v_next
// software prefetch across all m_count = 1..4 paths. Each slot's arithmetic is identical
// across kMaxMatched and m_count (row-invariant across C1..C16).
template <int kMaxMatched, bool kAtoms, bool kRelu2 = false>
__global__ void __launch_bounds__(256, kMaxMatched == 1 ? 4 : (kMaxMatched == 2 ? 3 : 2))
    Mxfp8MoeGemvExperts(Mxfp8MoeGemvArgs a) {
  constexpr int kRows = 4;
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int warp = static_cast<int>(threadIdx.x) / 32;
  const int n0 = ((static_cast<int>(blockIdx.x) * 8) + warp) * kRows;
  const int g = static_cast<int>(blockIdx.y);

  ggml_cuda_pdl_sync();

  int e = -1;
  int m_count = 1;
  int grp_slots[kMaxMatched];
  if constexpr (kMaxMatched == 1) {
    e = a.ids[(static_cast<std::int64_t>(g / a.used) * a.ids_stride) + (g % a.used)];
    grp_slots[0] = g;
  } else {
    if (g >= *a.num_groups) {
      return;
    }
    const MoeExpertGroup grp = a.groups[g];
    e = grp.expert;
    m_count = grp.count;
#pragma unroll
    for (int m = 0; m < kMaxMatched; ++m) {
      grp_slots[m] = static_cast<int>(grp.slots[m]);
    }
  }

  if (n0 >= a.n) {
    return;
  }
  const int rows = min(kRows, a.n - n0);
  if (e < 0 || e >= a.experts) {
    if (lane < rows) {
      a.y[(static_cast<std::int64_t>(grp_slots[0]) * a.n) + n0 + lane] =
          __uint_as_float(0x7fc00000u);
    }
    return;
  }

  const int vectors = a.k / 16;
  const int blocks = a.k / 32;
  const std::uint8_t* e_codes = a.codes + (static_cast<std::size_t>(e) * a.codes_stride) +
                                (static_cast<std::size_t>(n0) * a.k);
  const std::uint8_t* e_scales = a.scales + (static_cast<std::size_t>(e) * a.scales_stride);
  const auto x_row_of = [&](int s) -> const float* {
    return a.x + (static_cast<std::int64_t>(a.x_per_slot ? s : (s / a.used)) * a.k);
  };
  const auto load_scale = [&](int rr, int b) -> std::uint8_t {
    const auto srow = static_cast<std::uint64_t>(n0 + rr);
    if constexpr (kAtoms) {
      return __ldg(e_scales + moe::SfOffset(srow, static_cast<std::uint64_t>(b),
                                            static_cast<std::uint64_t>(blocks)));
    } else {
      return __ldg(e_scales + (srow * static_cast<std::uint64_t>(blocks)) +
                   static_cast<std::uint64_t>(b));
    }
  };
  const auto load_vec = [&](int v, uint4(&qs)[kRows], float (&scs)[kRows]) {
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const int rr = min(r, rows - 1);
      qs[r] = LoadMxfp8CodesEvictFirst(e_codes + (static_cast<std::int64_t>(rr) * a.k) +
                                       (static_cast<std::int64_t>(v) * 16));
      scs[r] = precision::E8m0(load_scale(rr, v / 2));
    }
  };

  if (m_count == 1) {
    const int s0 = grp_slots[0];
    const float* x0_row = x_row_of(s0);
    float sum[kRows] = {};
    if (lane < vectors) {
      uint4 qs[kRows];
      float scs[kRows];
      load_vec(lane, qs, scs);
      for (int v = lane; v < vectors; v += 32) {
        const int v_next = v + 32;
        uint4 nxt_qs[kRows];
        float nxt_scs[kRows];
        if (v_next < vectors) {
          load_vec(v_next, nxt_qs, nxt_scs);
        }
        const auto* xv =
            reinterpret_cast<const float4*>(x0_row + (static_cast<std::int64_t>(v) * 16));
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          sum[r] = fmaf(Mxfp8Dot16(qs[r], xv), scs[r], sum[r]);
        }
        if (v_next < vectors) {
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            qs[r] = nxt_qs[r];
            scs[r] = nxt_scs[r];
          }
        }
      }
    }
    ggml_cuda_pdl_lc();
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], offset, 32);
      }
    }
    if (lane == 0) {
      float* out = a.y + (static_cast<std::int64_t>(s0) * a.n) + n0;
      const float sw = (kRelu2 && a.slot_weights != nullptr) ? a.slot_weights[s0] : 1.0f;
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        if (r < rows) {
          if constexpr (kRelu2) {
            const float rv = fmaxf(sum[r] * sw, 0.0f);
            out[r] = rv * rv;
          } else {
            out[r] = sum[r];
          }
        }
      }
    }
    return;
  }

  if constexpr (kMaxMatched >= 2) {
    if (m_count == 2) {
      const int s0 = grp_slots[0];
      const int s1 = grp_slots[1];
      const float* x0_row = x_row_of(s0);
      const float* x1_row = x_row_of(s1);
      float sum0[kRows] = {};
      float sum1[kRows] = {};
      if (lane < vectors) {
        uint4 qs[kRows];
        float scs[kRows];
        load_vec(lane, qs, scs);
        for (int v = lane; v < vectors; v += 32) {
          const int v_next = v + 32;
          uint4 nxt_qs[kRows];
          float nxt_scs[kRows];
          if (v_next < vectors) {
            load_vec(v_next, nxt_qs, nxt_scs);
          }
          const auto* xv0 =
              reinterpret_cast<const float4*>(x0_row + (static_cast<std::int64_t>(v) * 16));
          const auto* xv1 =
              reinterpret_cast<const float4*>(x1_row + (static_cast<std::int64_t>(v) * 16));
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            sum0[r] = fmaf(Mxfp8Dot16(qs[r], xv0), scs[r], sum0[r]);
            sum1[r] = fmaf(Mxfp8Dot16(qs[r], xv1), scs[r], sum1[r]);
          }
          if (v_next < vectors) {
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
              qs[r] = nxt_qs[r];
              scs[r] = nxt_scs[r];
            }
          }
        }
      }
      ggml_cuda_pdl_lc();
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          sum0[r] += __shfl_xor_sync(0xffffffffu, sum0[r], offset, 32);
          sum1[r] += __shfl_xor_sync(0xffffffffu, sum1[r], offset, 32);
        }
      }
      if (lane == 0) {
        float* out0 = a.y + (static_cast<std::int64_t>(s0) * a.n) + n0;
        float* out1 = a.y + (static_cast<std::int64_t>(s1) * a.n) + n0;
        const float sw0 = (kRelu2 && a.slot_weights != nullptr) ? a.slot_weights[s0] : 1.0f;
        const float sw1 = (kRelu2 && a.slot_weights != nullptr) ? a.slot_weights[s1] : 1.0f;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          if (r < rows) {
            if constexpr (kRelu2) {
              const float r0 = fmaxf(sum0[r] * sw0, 0.0f);
              const float r1 = fmaxf(sum1[r] * sw1, 0.0f);
              out0[r] = r0 * r0;
              out1[r] = r1 * r1;
            } else {
              out0[r] = sum0[r];
              out1[r] = sum1[r];
            }
          }
        }
      }
      return;
    }
  }

  if constexpr (kMaxMatched == 4) {
    const float* x_rows[kMaxMatched];
#pragma unroll
    for (int m = 0; m < kMaxMatched; ++m) {
      x_rows[m] = (m < m_count) ? x_row_of(grp_slots[m]) : a.x;
    }
    float sum[kMaxMatched][kRows];
#pragma unroll
    for (int m = 0; m < kMaxMatched; ++m) {
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        sum[m][r] = 0.0f;
      }
    }
    if (lane < vectors) {
      uint4 qs[kRows];
      float scs[kRows];
      load_vec(lane, qs, scs);
      for (int v = lane; v < vectors; v += 32) {
        const int v_next = v + 32;
        uint4 nxt_qs[kRows];
        float nxt_scs[kRows];
        if (v_next < vectors) {
          load_vec(v_next, nxt_qs, nxt_scs);
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
#pragma unroll
          for (int m = 0; m < kMaxMatched; ++m) {
            if (m < m_count) {
              const auto* xv =
                  reinterpret_cast<const float4*>(x_rows[m] + (static_cast<std::int64_t>(v) * 16));
              sum[m][r] = fmaf(Mxfp8Dot16(qs[r], xv), scs[r], sum[m][r]);
            }
          }
        }
        if (v_next < vectors) {
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            qs[r] = nxt_qs[r];
            scs[r] = nxt_scs[r];
          }
        }
      }
    }
    ggml_cuda_pdl_lc();
#pragma unroll
    for (int m = 0; m < kMaxMatched; ++m) {
      if (m < m_count) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
#pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) {
            sum[m][r] += __shfl_xor_sync(0xffffffffu, sum[m][r], offset, 32);
          }
        }
        if (lane == 0) {
          float* out = a.y + (static_cast<std::int64_t>(grp_slots[m]) * a.n) + n0;
          const float sw =
              (kRelu2 && a.slot_weights != nullptr) ? a.slot_weights[grp_slots[m]] : 1.0f;
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            if (r < rows) {
              if constexpr (kRelu2) {
                const float rv = fmaxf(sum[m][r] * sw, 0.0f);
                out[r] = rv * rv;
              } else {
                out[r] = sum[m][r];
              }
            }
          }
        }
      }
    }
  }
}

// Expert-major slot-deduplicated MXFP8 decode GEMV with fused gated GLU epilogue
// (SwiGLU / SwiGluSoftcap / GeGluTanh) over stacked gate_up [k, 2*f, experts].
// Each warp computes 2 gate + 2 up rows = 4 weight rows per warp (16 output elements
// per 256-thread CTA), sharing each input load x across both gate and up rows.
template <int kMaxMatched, bool kAtoms>
__global__ void __launch_bounds__(256, kMaxMatched == 1 ? 4 : (kMaxMatched == 2 ? 3 : 2))
    Mxfp8MoeGemvGluExperts(Mxfp8MoeGemvArgs a) {
  constexpr int kPairs = 2;
  constexpr int kRows = 2 * kPairs;
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int warp = static_cast<int>(threadIdx.x) / 32;
  const int n0 = ((static_cast<int>(blockIdx.x) * 8) + warp) * kPairs;
  const int g = static_cast<int>(blockIdx.y);

  ggml_cuda_pdl_sync();

  int e = -1;
  int m_count = 1;
  int grp_slots[kMaxMatched];
  if constexpr (kMaxMatched == 1) {
    e = a.ids[(static_cast<std::int64_t>(g / a.used) * a.ids_stride) + (g % a.used)];
    grp_slots[0] = g;
  } else {
    if (g >= *a.num_groups) {
      return;
    }
    const MoeExpertGroup grp = a.groups[g];
    e = grp.expert;
    m_count = grp.count;
#pragma unroll
    for (int m = 0; m < kMaxMatched; ++m) {
      grp_slots[m] = static_cast<int>(grp.slots[m]);
    }
  }

  if (n0 >= a.n) {
    return;
  }
  const int rows = min(kPairs, a.n - n0);
  if (e < 0 || e >= a.experts) {
    if (lane < rows) {
      a.y[(static_cast<std::int64_t>(grp_slots[0]) * a.n) + n0 + lane] =
          __uint_as_float(0x7fc00000u);
    }
    return;
  }

  const int vectors = a.k / 16;
  const int blocks = a.k / 32;
  const std::uint8_t* e_codes = a.codes + (static_cast<std::size_t>(e) * a.codes_stride);
  const std::uint8_t* e_scales = a.scales + (static_cast<std::size_t>(e) * a.scales_stride);
  const auto x_row_of = [&](int s) -> const float* {
    return a.x + (static_cast<std::int64_t>(a.x_per_slot ? s : (s / a.used)) * a.k);
  };
  const auto load_scale = [&](int srow_int, int b) -> std::uint8_t {
    const auto srow = static_cast<std::uint64_t>(srow_int);
    if constexpr (kAtoms) {
      return __ldg(e_scales + moe::SfOffset(srow, static_cast<std::uint64_t>(b),
                                            static_cast<std::uint64_t>(blocks)));
    } else {
      return __ldg(e_scales + (srow * static_cast<std::uint64_t>(blocks)) +
                   static_cast<std::uint64_t>(b));
    }
  };
  const auto load_vec = [&](int v, uint4(&qs)[kRows], float (&scs)[kRows]) {
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
      const int rr = min(p, rows - 1);
      const int g_row = n0 + rr;
      const int u_row = a.n + n0 + rr;
      qs[p] = LoadMxfp8CodesEvictFirst(e_codes + (static_cast<std::int64_t>(g_row) * a.k) +
                                       (static_cast<std::int64_t>(v) * 16));
      scs[p] = precision::E8m0(load_scale(g_row, v / 2));
      qs[kPairs + p] = LoadMxfp8CodesEvictFirst(e_codes + (static_cast<std::int64_t>(u_row) * a.k) +
                                                (static_cast<std::int64_t>(v) * 16));
      scs[kPairs + p] = precision::E8m0(load_scale(u_row, v / 2));
    }
  };
  const float inv_gc = a.gate_cap > 0.0f ? 1.0f / a.gate_cap : 0.0f;
  const float inv_uc = a.up_cap > 0.0f ? 1.0f / a.up_cap : 0.0f;

  if (m_count == 1) {
    const int s0 = grp_slots[0];
    const float* x0_row = x_row_of(s0);
    float sum[kRows] = {};
    if (lane < vectors) {
      uint4 qs[kRows];
      float scs[kRows];
      load_vec(lane, qs, scs);
      for (int v = lane; v < vectors; v += 32) {
        const int v_next = v + 32;
        uint4 nxt_qs[kRows];
        float nxt_scs[kRows];
        if (v_next < vectors) {
          load_vec(v_next, nxt_qs, nxt_scs);
        }
        const auto* xv =
            reinterpret_cast<const float4*>(x0_row + (static_cast<std::int64_t>(v) * 16));
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          sum[r] = fmaf(Mxfp8Dot16(qs[r], xv), scs[r], sum[r]);
        }
        if (v_next < vectors) {
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            qs[r] = nxt_qs[r];
            scs[r] = nxt_scs[r];
          }
        }
      }
    }
    ggml_cuda_pdl_lc();
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], offset, 32);
      }
    }
    if (lane == 0) {
      float* out = a.y + (static_cast<std::int64_t>(s0) * a.n) + n0;
      const float sw = a.slot_weights != nullptr ? a.slot_weights[s0] : 1.0f;
#pragma unroll
      for (int p = 0; p < kPairs; ++p) {
        if (p < rows) {
          out[p] = ApplyMxfp8Glu(sum[p] * sw, sum[kPairs + p] * sw, a.glu_kind, a.gate_cap, inv_gc,
                                 a.up_cap, inv_uc);
        }
      }
    }
    return;
  }

  if constexpr (kMaxMatched >= 2) {
    if (m_count == 2) {
      const int s0 = grp_slots[0];
      const int s1 = grp_slots[1];
      const float* x0_row = x_row_of(s0);
      const float* x1_row = x_row_of(s1);
      float sum0[kRows] = {};
      float sum1[kRows] = {};
      if (lane < vectors) {
        uint4 qs[kRows];
        float scs[kRows];
        load_vec(lane, qs, scs);
        for (int v = lane; v < vectors; v += 32) {
          const int v_next = v + 32;
          uint4 nxt_qs[kRows];
          float nxt_scs[kRows];
          if (v_next < vectors) {
            load_vec(v_next, nxt_qs, nxt_scs);
          }
          const auto* xv0 =
              reinterpret_cast<const float4*>(x0_row + (static_cast<std::int64_t>(v) * 16));
          const auto* xv1 =
              reinterpret_cast<const float4*>(x1_row + (static_cast<std::int64_t>(v) * 16));
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            sum0[r] = fmaf(Mxfp8Dot16(qs[r], xv0), scs[r], sum0[r]);
            sum1[r] = fmaf(Mxfp8Dot16(qs[r], xv1), scs[r], sum1[r]);
          }
          if (v_next < vectors) {
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
              qs[r] = nxt_qs[r];
              scs[r] = nxt_scs[r];
            }
          }
        }
      }
      ggml_cuda_pdl_lc();
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          sum0[r] += __shfl_xor_sync(0xffffffffu, sum0[r], offset, 32);
          sum1[r] += __shfl_xor_sync(0xffffffffu, sum1[r], offset, 32);
        }
      }
      if (lane == 0) {
        float* out0 = a.y + (static_cast<std::int64_t>(s0) * a.n) + n0;
        float* out1 = a.y + (static_cast<std::int64_t>(s1) * a.n) + n0;
        const float sw0 = a.slot_weights != nullptr ? a.slot_weights[s0] : 1.0f;
        const float sw1 = a.slot_weights != nullptr ? a.slot_weights[s1] : 1.0f;
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
          if (p < rows) {
            out0[p] = ApplyMxfp8Glu(sum0[p] * sw0, sum0[kPairs + p] * sw0, a.glu_kind, a.gate_cap,
                                    inv_gc, a.up_cap, inv_uc);
            out1[p] = ApplyMxfp8Glu(sum1[p] * sw1, sum1[kPairs + p] * sw1, a.glu_kind, a.gate_cap,
                                    inv_gc, a.up_cap, inv_uc);
          }
        }
      }
      return;
    }
  }

  if constexpr (kMaxMatched == 4) {
    const float* x_rows[kMaxMatched];
#pragma unroll
    for (int m = 0; m < kMaxMatched; ++m) {
      x_rows[m] = (m < m_count) ? x_row_of(grp_slots[m]) : a.x;
    }
    float sum[kMaxMatched][kRows];
#pragma unroll
    for (int m = 0; m < kMaxMatched; ++m) {
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        sum[m][r] = 0.0f;
      }
    }
    if (lane < vectors) {
      uint4 qs[kRows];
      float scs[kRows];
      load_vec(lane, qs, scs);
      for (int v = lane; v < vectors; v += 32) {
        const int v_next = v + 32;
        uint4 nxt_qs[kRows];
        float nxt_scs[kRows];
        if (v_next < vectors) {
          load_vec(v_next, nxt_qs, nxt_scs);
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
#pragma unroll
          for (int m = 0; m < kMaxMatched; ++m) {
            if (m < m_count) {
              const auto* xv =
                  reinterpret_cast<const float4*>(x_rows[m] + (static_cast<std::int64_t>(v) * 16));
              sum[m][r] = fmaf(Mxfp8Dot16(qs[r], xv), scs[r], sum[m][r]);
            }
          }
        }
        if (v_next < vectors) {
#pragma unroll
          for (int r = 0; r < kRows; ++r) {
            qs[r] = nxt_qs[r];
            scs[r] = nxt_scs[r];
          }
        }
      }
    }
    ggml_cuda_pdl_lc();
#pragma unroll
    for (int m = 0; m < kMaxMatched; ++m) {
      if (m < m_count) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
#pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) {
            sum[m][r] += __shfl_xor_sync(0xffffffffu, sum[m][r], offset, 32);
          }
        }
        if (lane == 0) {
          float* out = a.y + (static_cast<std::int64_t>(grp_slots[m]) * a.n) + n0;
          const float sw = a.slot_weights != nullptr ? a.slot_weights[grp_slots[m]] : 1.0f;
#pragma unroll
          for (int p = 0; p < kPairs; ++p) {
            if (p < rows) {
              out[p] = ApplyMxfp8Glu(sum[m][p] * sw, sum[m][kPairs + p] * sw, a.glu_kind,
                                     a.gate_cap, inv_gc, a.up_cap, inv_uc);
            }
          }
        }
      }
    }
  }
}

struct Mxfp8MoeGemvScratchLayout {
  std::uint64_t groups_offset = 0;
  std::uint64_t total_bytes = 0;
};

Mxfp8MoeGemvScratchLayout Mxfp8MoeGemvScratchOf(const ggml_tensor* ids) {
  if (ids->ne[1] <= 1) {
    return {};
  }
  const auto align256 = [](std::uint64_t bytes) { return ((bytes + 255ULL) / 256ULL) * 256ULL; };
  const auto slots = static_cast<std::uint64_t>(ids->ne[0] * ids->ne[1]);
  const std::uint64_t groups_off = align256(sizeof(int));
  const std::uint64_t total = groups_off + align256(slots * sizeof(MoeExpertGroup));
  return {.groups_offset = groups_off, .total_bytes = total};
}

}  // namespace

std::expected<std::uint64_t, KernelFailure> PlanMxfp8MoeGemv(const LaunchContext&,
                                                             const ggml_tensor* node) {
  if (auto checked = CheckMxfp8MoeGemv(node); !checked) {
    return std::unexpected(checked.error());
  }
  return Mxfp8MoeGemvScratchOf(node->src[3]).total_bytes;
}

std::expected<void, KernelFailure> RunMxfp8MoeGemv(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMxfp8MoeGemv(node); !checked) return checked;
  const Mxfp8MoeGemvScratchLayout layout = Mxfp8MoeGemvScratchOf(node->src[3]);
  return launch.Run(
      base::Bytes(layout.total_bytes), [node, layout](ggml_backend_cuda_context& context) {
        const ggml_tensor* codes = node->src[0];
        const ggml_tensor* scales = node->src[1];
        const ggml_tensor* x = node->src[2];
        const ggml_tensor* ids = node->src[3];
        const bool atoms = LlmpOpInt(node, 0) == 1;
        const int glu_mode = LlmpOpInt(node, 1);
        const bool gated_glu = glu_mode == 1 || glu_mode == 2;
        const bool relu2 = glu_mode == 3;
        const float* slot_weights =
            LlmpOpInt(node, 4) != 0 ? static_cast<const float*>(node->src[4]->data) : nullptr;
        const int n = static_cast<int>(node->ne[0]);
        const int k = static_cast<int>(x->ne[0]);
        const int experts = static_cast<int>(codes->ne[1]);
        const int used = static_cast<int>(ids->ne[0]);
        const int tokens = static_cast<int>(ids->ne[1]);
        const int slots = used * tokens;
        const int ids_stride = static_cast<int>(ids->nb[1] / sizeof(std::int32_t));
        Mxfp8MoeGemvArgs args{.codes = static_cast<const std::uint8_t*>(codes->data),
                              .scales = static_cast<const std::uint8_t*>(scales->data),
                              .codes_stride = codes->nb[1],
                              .scales_stride = scales->nb[1],
                              .x = static_cast<const float*>(x->data),
                              .ids = static_cast<const std::int32_t*>(ids->data),
                              .num_groups = nullptr,
                              .groups = nullptr,
                              .slot_weights = slot_weights,
                              .y = static_cast<float*>(node->data),
                              .n = n,
                              .k = k,
                              .experts = experts,
                              .used = used,
                              .ids_stride = ids_stride,
                              .gate_cap = LlmpOpFloat(node, 2),
                              .up_cap = LlmpOpFloat(node, 3),
                              .glu_kind = glu_mode > 0 ? (glu_mode - 1) : 0,
                              .x_per_slot = x->ne[1] != 1};
        const std::uint64_t cta_rows = gated_glu ? 16ULL : 32ULL;
        const dim3 grid(
            static_cast<unsigned>((static_cast<std::uint64_t>(n) + cta_rows - 1ULL) / cta_rows),
            static_cast<unsigned>(slots));
        const ggml_cuda_kernel_launch_params p(grid, dim3(256), 0, context.stream());
        auto launch_for = [&](auto matched_tag, auto atoms_tag) {
          constexpr int kM = decltype(matched_tag)::value;
          constexpr bool kA = decltype(atoms_tag)::value;
          if (gated_glu) {
            ggml_cuda_kernel_launch(Mxfp8MoeGemvGluExperts<kM, kA>, p, args);
          } else if (relu2) {
            ggml_cuda_kernel_launch(Mxfp8MoeGemvExperts<kM, kA, true>, p, args);
          } else {
            ggml_cuda_kernel_launch(Mxfp8MoeGemvExperts<kM, kA, false>, p, args);
          }
        };
        auto dispatch_atoms = [&](auto matched_tag) {
          if (atoms) {
            launch_for(matched_tag, std::true_type{});
          } else {
            launch_for(matched_tag, std::false_type{});
          }
        };
        if (tokens == 1) {
          dispatch_atoms(std::integral_constant<int, 1>{});
          return;
        }
        ggml_cuda_pool_alloc<std::uint8_t> pool(context.pool(), layout.total_bytes);
        auto* num_groups = reinterpret_cast<int*>(pool.get());
        auto* groups = reinterpret_cast<MoeExpertGroup*>(pool.get() + layout.groups_offset);
        const int max_matched = tokens <= 2 ? 2 : 4;
        const ggml_cuda_kernel_launch_params gp(dim3(1), dim3(128), 0, context.stream());
        ggml_cuda_kernel_launch(Mxfp8MoeBuildGroupsKernel, gp, args.ids, args.ids_stride, used,
                                slots, experts, max_matched, num_groups, groups);
        args.num_groups = num_groups;
        args.groups = groups;
        if (tokens <= 2) {
          dispatch_atoms(std::integral_constant<int, 2>{});
        } else {
          dispatch_atoms(std::integral_constant<int, 4>{});
        }
      });
}

}  // namespace llmp::kernels::ggml
