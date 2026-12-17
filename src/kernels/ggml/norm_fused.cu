// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/norm_fused.h"
#include "kernels/ggml/validate_util.h"
#include "norm.cuh"
#include "rope.cuh"

namespace llmp::kernels::ggml {
namespace {

__device__ __forceinline__ float WarpSumNorm(float v) {
#pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

inline float ReadNormEps(const ggml_tensor* norm) {
  float eps = 0.0f;
  std::memcpy(&eps, norm->op_params, sizeof(eps));
  return eps;
}

__device__ __forceinline__ void StoreQ8BlockQuarterWarp(float4 y4, block_q8_1* q8_row, int q_idx,
                                                        int quarter_lane) {
  const unsigned qmask = 0xffu << (static_cast<unsigned>(threadIdx.x) & 24u);
  float amax = fmaxf(fmaxf(fabsf(y4.x), fabsf(y4.y)), fmaxf(fabsf(y4.z), fabsf(y4.w)));
#pragma unroll
  for (int offset = 4; offset >= 1; offset >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, offset, 8));
  }
  const float d = amax / 127.0f;
  char4 q;
  if (d == 0.0f) {
    q = make_char4(0, 0, 0, 0);
  } else {
    q.x = static_cast<signed char>(roundf(y4.x / d));
    q.y = static_cast<signed char>(roundf(y4.y / d));
    q.z = static_cast<signed char>(roundf(y4.z / d));
    q.w = static_cast<signed char>(roundf(y4.w / d));
  }
  int sum_q = static_cast<int>(q.x) + static_cast<int>(q.y) + static_cast<int>(q.z) +
              static_cast<int>(q.w);
#pragma unroll
  for (int offset = 4; offset >= 1; offset >>= 1) {
    sum_q += __shfl_xor_sync(qmask, sum_q, offset, 8);
  }
  reinterpret_cast<char4*>(q8_row[q_idx].qs)[quarter_lane] = q;
  if (quarter_lane == 0) {
    q8_row[q_idx].ds = make_half2(d, d * static_cast<float>(sum_q));
  }
}

__device__ __forceinline__ void ZeroPaddingQ8Blocks(block_q8_1* q8_row, int valid_blocks,
                                                    int padded_blocks, int tid) {
  const int pad_blocks = padded_blocks - valid_blocks;
  if (pad_blocks <= 0) return;
  const int total_u32 = pad_blocks * 9;  // sizeof(block_q8_1) == 36 B == 9 u32
  uint32_t* const pad_u32 = reinterpret_cast<uint32_t*>(q8_row + valid_blocks);
  for (int idx = tid; idx < total_u32; idx += 256) {
    pad_u32[idx] = 0U;
  }
}

// Single-pass register-cached PDL RmsNormMul -> block_q8_1 (16-byte aligned,
// width % 32 == 0, width <= 8192). Each 8-lane quarter-warp holds 32
// consecutive floats per iteration = 1 exact block_q8_1.
template <int kVpt, bool kWriteMul>
__global__ void __launch_bounds__(256)
    RmsNormMulQ8Vec256Kernel(const float* x, const float* weight, float* mul_dst,
                             block_q8_1* q8_dst, int width, int padded_blocks, std::int64_t x_row,
                             float eps, bool preload_weight) {
  ggml_cuda_pdl_lc();
  __shared__ float s_sum[8];
  const std::int64_t row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int quarter_lane = tid & 7;
  const int q_base = tid >> 3;  // 0..31
  const int n4 = width >> 2;
  const auto* x4 = reinterpret_cast<const float4*>(x + (row * x_row));
  const auto* w4 = reinterpret_cast<const float4*>(weight);
  auto* m4 = reinterpret_cast<float4*>(mul_dst + (row * width));
  block_q8_1* const q8_row = q8_dst + (row * padded_blocks);

  if (preload_weight && (tid & 7) == 0) {
#pragma unroll
    for (int k = 0; k < kVpt; ++k) {
      const int i = tid + (k * 256);
      if (i < n4) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(w4 + i));
      }
    }
  }

  ggml_cuda_pdl_sync();

  float4 xv[kVpt];
  float4 wv[kVpt];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < kVpt; ++k) {
    const int i = tid + (k * 256);
    if (i < n4) {
      const float4 v = x4[i];
      xv[k] = v;
      wv[k] = w4[i];
      ss = fmaf(v.x, v.x, ss);
      ss = fmaf(v.y, v.y, ss);
      ss = fmaf(v.z, v.z, ss);
      ss = fmaf(v.w, v.w, ss);
    }
  }

  ss = WarpSumNorm(ss);
  if (lane == 0) {
    s_sum[tid >> 5] = ss;
  }
  __syncthreads();

  float total = s_sum[lane & 7];
#pragma unroll
  for (int offset = 4; offset >= 1; offset >>= 1) {
    total += __shfl_xor_sync(0xffffffffu, total, offset);
  }
  const float scale = rsqrtf(fmaf(total, 1.0f / static_cast<float>(width), eps));
  const int valid_blocks = width >> 5;

#pragma unroll
  for (int k = 0; k < kVpt; ++k) {
    const int i = tid + (k * 256);
    const int q_idx = q_base + (k * 32);
    if (q_idx < valid_blocks) {
      const float4 y4 = make_float4((scale * xv[k].x) * wv[k].x, (scale * xv[k].y) * wv[k].y,
                                    (scale * xv[k].z) * wv[k].z, (scale * xv[k].w) * wv[k].w);
      if constexpr (kWriteMul) {
        m4[i] = y4;
      }
      StoreQ8BlockQuarterWarp(y4, q8_row, q_idx, quarter_lane);
    }
  }

  ZeroPaddingQ8Blocks(q8_row, valid_blocks, padded_blocks, tid);
}

// Single-pass register-cached PDL Add + RmsNormMul -> block_q8_1.
template <int kVpt, bool kWriteMul>
__global__ void __launch_bounds__(256)
    AddRmsNormMulQ8Vec256Kernel(const float* a, const float* b, const float* weight, float* add_dst,
                                float* mul_dst, block_q8_1* q8_dst, int width, int padded_blocks,
                                std::int64_t a_row, std::int64_t b_row, float eps,
                                bool preload_weight) {
  ggml_cuda_pdl_lc();
  __shared__ float s_sum[8];
  const std::int64_t row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int quarter_lane = tid & 7;
  const int q_base = tid >> 3;
  const int n4 = width >> 2;
  const auto* a4 = reinterpret_cast<const float4*>(a + (row * a_row));
  const auto* b4 = reinterpret_cast<const float4*>(b + (row * b_row));
  const auto* w4 = reinterpret_cast<const float4*>(weight);
  auto* h4 = reinterpret_cast<float4*>(add_dst + (row * width));
  auto* m4 = reinterpret_cast<float4*>(mul_dst + (row * width));
  block_q8_1* const q8_row = q8_dst + (row * padded_blocks);

  if (preload_weight && (tid & 7) == 0) {
#pragma unroll
    for (int k = 0; k < kVpt; ++k) {
      const int i = tid + (k * 256);
      if (i < n4) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(w4 + i));
      }
    }
  }

  ggml_cuda_pdl_sync();

  float4 hv[kVpt];
  float4 wv[kVpt];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < kVpt; ++k) {
    const int i = tid + (k * 256);
    if (i < n4) {
      const float4 av = a4[i];
      const float4 bv = b4[i];
      wv[k] = w4[i];
      const float4 h = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
      hv[k] = h;
      h4[i] = h;
      ss = fmaf(h.x, h.x, ss);
      ss = fmaf(h.y, h.y, ss);
      ss = fmaf(h.z, h.z, ss);
      ss = fmaf(h.w, h.w, ss);
    }
  }

  ss = WarpSumNorm(ss);
  if (lane == 0) {
    s_sum[tid >> 5] = ss;
  }
  __syncthreads();

  float total = s_sum[lane & 7];
#pragma unroll
  for (int offset = 4; offset >= 1; offset >>= 1) {
    total += __shfl_xor_sync(0xffffffffu, total, offset);
  }
  const float scale = rsqrtf(fmaf(total, 1.0f / static_cast<float>(width), eps));
  const int valid_blocks = width >> 5;

#pragma unroll
  for (int k = 0; k < kVpt; ++k) {
    const int i = tid + (k * 256);
    const int q_idx = q_base + (k * 32);
    if (q_idx < valid_blocks) {
      const float4 y4 = make_float4((scale * hv[k].x) * wv[k].x, (scale * hv[k].y) * wv[k].y,
                                    (scale * hv[k].z) * wv[k].z, (scale * hv[k].w) * wv[k].w);
      if constexpr (kWriteMul) {
        m4[i] = y4;
      }
      StoreQ8BlockQuarterWarp(y4, q8_row, q_idx, quarter_lane);
    }
  }

  ZeroPaddingQ8Blocks(q8_row, valid_blocks, padded_blocks, tid);
}

// General 2-pass 256-thread fallback for width > 8192 or non-16B-aligned rows.
template <bool kHasAdd, bool kWriteMul>
__global__ void __launch_bounds__(256)
    RmsNormMulQ8GeneralKernel(const float* a, const float* b, const float* weight, float* add_dst,
                              float* mul_dst, block_q8_1* q8_dst, int width, int padded_blocks,
                              std::int64_t a_row, std::int64_t b_row, float eps) {
  ggml_cuda_pdl_lc();
  __shared__ float s_sum[8];
  const std::int64_t row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int quarter_lane = tid & 7;
  const int q_base = tid >> 3;
  const float* const ap = a + (row * a_row);
  const float* const bp = kHasAdd ? (b + (row * b_row)) : nullptr;
  float* const hp = kHasAdd ? (add_dst + (row * width)) : nullptr;
  float* const mp = mul_dst + (row * width);
  block_q8_1* const q8_row = q8_dst + (row * padded_blocks);

  ggml_cuda_pdl_sync();

  float ss = 0.0f;
  for (int i = tid; i < width; i += 256) {
    const float v = kHasAdd ? (ap[i] + bp[i]) : ap[i];
    if constexpr (kHasAdd) {
      hp[i] = v;
    }
    ss = fmaf(v, v, ss);
  }
  ss = WarpSumNorm(ss);
  if (lane == 0) {
    s_sum[tid >> 5] = ss;
  }
  __syncthreads();

  float total = s_sum[lane & 7];
#pragma unroll
  for (int offset = 4; offset >= 1; offset >>= 1) {
    total += __shfl_xor_sync(0xffffffffu, total, offset);
  }
  const float scale = rsqrtf(fmaf(total, 1.0f / static_cast<float>(width), eps));
  const int valid_blocks = width >> 5;
  const float* const src_row = kHasAdd ? hp : ap;

  for (int q_idx = q_base; q_idx < valid_blocks; q_idx += 32) {
    const int base = (q_idx << 5) + (quarter_lane << 2);
    const float4 y4 = make_float4((scale * src_row[base + 0]) * weight[base + 0],
                                  (scale * src_row[base + 1]) * weight[base + 1],
                                  (scale * src_row[base + 2]) * weight[base + 2],
                                  (scale * src_row[base + 3]) * weight[base + 3]);
    if constexpr (kWriteMul) {
      mp[base + 0] = y4.x;
      mp[base + 1] = y4.y;
      mp[base + 2] = y4.z;
      mp[base + 3] = y4.w;
    }
    StoreQ8BlockQuarterWarp(y4, q8_row, q_idx, quarter_lane);
  }

  ZeroPaddingQ8Blocks(q8_row, valid_blocks, padded_blocks, tid);
}

template <bool kWriteMul>
void DispatchRmsNormMulQ8(ggml_backend_cuda_context& ctx, const ggml_tensor* x,
                          const ggml_tensor* weight, ggml_tensor* mul, ggml_tensor* q8, float eps) {
  const auto grid = static_cast<unsigned>(x->ne[1]);
  const auto width = static_cast<int>(x->ne[0]);
  const int padded = (width + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING * MATRIX_ROW_PADDING;
  const int padded_blocks = padded / QK8_1;
  const auto x_row = static_cast<std::int64_t>(x->nb[1] / sizeof(float));
  const auto* xp = static_cast<const float*>(x->data);
  const auto* wp = static_cast<const float*>(weight->data);
  auto* mp = static_cast<float*>(mul->data);
  auto* qp = static_cast<block_q8_1*>(q8->data);

  const bool aligned = detail::AlignedEverywhere(x, 16) && detail::AlignedEverywhere(weight, 16) &&
                       (!kWriteMul || (reinterpret_cast<std::uintptr_t>(mul->data) & 15U) == 0);
  const bool preload_weight = weight->op == GGML_OP_NONE && weight->view_src == nullptr &&
                              (weight->flags & GGML_TENSOR_FLAG_INPUT) == 0;
  const ggml_cuda_kernel_launch_params lp(dim3(grid), dim3(256), 0, ctx.stream());
  if (aligned && width <= 8192) {
    const int k_vpt = ((width >> 2) + 255) >> 8;
    switch (k_vpt) {
      case 1:
        ggml_cuda_kernel_launch(RmsNormMulQ8Vec256Kernel<1, kWriteMul>, lp, xp, wp, mp, qp, width,
                                padded_blocks, x_row, eps, preload_weight);
        return;
      case 2:
        ggml_cuda_kernel_launch(RmsNormMulQ8Vec256Kernel<2, kWriteMul>, lp, xp, wp, mp, qp, width,
                                padded_blocks, x_row, eps, preload_weight);
        return;
      case 3:
        ggml_cuda_kernel_launch(RmsNormMulQ8Vec256Kernel<3, kWriteMul>, lp, xp, wp, mp, qp, width,
                                padded_blocks, x_row, eps, preload_weight);
        return;
      case 4:
        ggml_cuda_kernel_launch(RmsNormMulQ8Vec256Kernel<4, kWriteMul>, lp, xp, wp, mp, qp, width,
                                padded_blocks, x_row, eps, preload_weight);
        return;
      case 5:
        ggml_cuda_kernel_launch(RmsNormMulQ8Vec256Kernel<5, kWriteMul>, lp, xp, wp, mp, qp, width,
                                padded_blocks, x_row, eps, preload_weight);
        return;
      case 6:
        ggml_cuda_kernel_launch(RmsNormMulQ8Vec256Kernel<6, kWriteMul>, lp, xp, wp, mp, qp, width,
                                padded_blocks, x_row, eps, preload_weight);
        return;
      case 7:
        ggml_cuda_kernel_launch(RmsNormMulQ8Vec256Kernel<7, kWriteMul>, lp, xp, wp, mp, qp, width,
                                padded_blocks, x_row, eps, preload_weight);
        return;
      case 8:
        ggml_cuda_kernel_launch(RmsNormMulQ8Vec256Kernel<8, kWriteMul>, lp, xp, wp, mp, qp, width,
                                padded_blocks, x_row, eps, preload_weight);
        return;
      default:
        break;
    }
  }
  ggml_cuda_kernel_launch(RmsNormMulQ8GeneralKernel<false, kWriteMul>, lp, xp, nullptr, wp, nullptr,
                          mp, qp, width, padded_blocks, x_row, std::int64_t{0}, eps);
}

template <bool kWriteMul>
void DispatchAddRmsNormMulQ8(ggml_backend_cuda_context& ctx, ggml_tensor* add,
                             const ggml_tensor* weight, ggml_tensor* mul, ggml_tensor* q8,
                             float eps) {
  const ggml_tensor* a = add->src[0];
  const ggml_tensor* b = add->src[1];
  const auto grid = static_cast<unsigned>(add->ne[1]);
  const auto width = static_cast<int>(add->ne[0]);
  const int padded = (width + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING * MATRIX_ROW_PADDING;
  const int padded_blocks = padded / QK8_1;
  const auto a_row = static_cast<std::int64_t>(a->nb[1] / sizeof(float));
  const auto b_row = static_cast<std::int64_t>(b->nb[1] / sizeof(float));
  const auto* ap = static_cast<const float*>(a->data);
  const auto* bp = static_cast<const float*>(b->data);
  const auto* wp = static_cast<const float*>(weight->data);
  auto* hp = static_cast<float*>(add->data);
  auto* mp = static_cast<float*>(mul->data);
  auto* qp = static_cast<block_q8_1*>(q8->data);

  const bool aligned = detail::AlignedEverywhere(a, 16) && detail::AlignedEverywhere(b, 16) &&
                       detail::AlignedEverywhere(weight, 16) &&
                       (reinterpret_cast<std::uintptr_t>(add->data) & 15U) == 0 &&
                       (!kWriteMul || (reinterpret_cast<std::uintptr_t>(mul->data) & 15U) == 0);
  const bool preload_weight = weight->op == GGML_OP_NONE && weight->view_src == nullptr &&
                              (weight->flags & GGML_TENSOR_FLAG_INPUT) == 0;
  const ggml_cuda_kernel_launch_params lp(dim3(grid), dim3(256), 0, ctx.stream());
  if (aligned && width <= 8192) {
    const int k_vpt = ((width >> 2) + 255) >> 8;
    switch (k_vpt) {
      case 1:
        ggml_cuda_kernel_launch(AddRmsNormMulQ8Vec256Kernel<1, kWriteMul>, lp, ap, bp, wp, hp, mp,
                                qp, width, padded_blocks, a_row, b_row, eps, preload_weight);
        return;
      case 2:
        ggml_cuda_kernel_launch(AddRmsNormMulQ8Vec256Kernel<2, kWriteMul>, lp, ap, bp, wp, hp, mp,
                                qp, width, padded_blocks, a_row, b_row, eps, preload_weight);
        return;
      case 3:
        ggml_cuda_kernel_launch(AddRmsNormMulQ8Vec256Kernel<3, kWriteMul>, lp, ap, bp, wp, hp, mp,
                                qp, width, padded_blocks, a_row, b_row, eps, preload_weight);
        return;
      case 4:
        ggml_cuda_kernel_launch(AddRmsNormMulQ8Vec256Kernel<4, kWriteMul>, lp, ap, bp, wp, hp, mp,
                                qp, width, padded_blocks, a_row, b_row, eps, preload_weight);
        return;
      case 5:
        ggml_cuda_kernel_launch(AddRmsNormMulQ8Vec256Kernel<5, kWriteMul>, lp, ap, bp, wp, hp, mp,
                                qp, width, padded_blocks, a_row, b_row, eps, preload_weight);
        return;
      case 6:
        ggml_cuda_kernel_launch(AddRmsNormMulQ8Vec256Kernel<6, kWriteMul>, lp, ap, bp, wp, hp, mp,
                                qp, width, padded_blocks, a_row, b_row, eps, preload_weight);
        return;
      case 7:
        ggml_cuda_kernel_launch(AddRmsNormMulQ8Vec256Kernel<7, kWriteMul>, lp, ap, bp, wp, hp, mp,
                                qp, width, padded_blocks, a_row, b_row, eps, preload_weight);
        return;
      case 8:
        ggml_cuda_kernel_launch(AddRmsNormMulQ8Vec256Kernel<8, kWriteMul>, lp, ap, bp, wp, hp, mp,
                                qp, width, padded_blocks, a_row, b_row, eps, preload_weight);
        return;
      default:
        break;
    }
  }
  ggml_cuda_kernel_launch(RmsNormMulQ8GeneralKernel<true, kWriteMul>, lp, ap, bp, wp, hp, mp, qp,
                          width, padded_blocks, a_row, b_row, eps);
}

}  // namespace

std::expected<void, KernelFailure> RunGemmaNormRope(LaunchContext& launch, ggml_tensor* norm,
                                                    ggml_tensor* mul, ggml_tensor* rope) {
  if (auto r = CheckGemmaNormRope(norm, mul, rope); !r) return r;
  const bool one_token = NormRopeOneToken(norm);
  return launch.Run(
      base::Bytes(0), [norm, mul, rope, one_token](ggml_backend_cuda_context& context) {
        ggml_cuda_op_rms_norm_mul_rope_fused(context, norm, mul, rope, nullptr, one_token);
      });
}

std::expected<void, KernelFailure> RunGemmaNormAdd(LaunchContext& launch, ggml_tensor* norm,
                                                   ggml_tensor* mul, ggml_tensor* add) {
  if (auto r = CheckGemmaNormAdd(norm, mul, add); !r) return r;
  return launch.Run(base::Bytes(0), [norm, mul, add](ggml_backend_cuda_context& context) {
    ggml_cuda_op_rms_norm_fused_add(context, norm, mul, add);
  });
}

std::expected<void, KernelFailure> RunRmsNormMulQ8(LaunchContext& launch, ggml_tensor* norm,
                                                   ggml_tensor* mul, ggml_tensor* q8,
                                                   bool write_mul) {
  if (auto r = CheckRmsNormMulQ8(norm, mul, q8); !r) return r;
  return launch.Run(base::Bytes(0), [norm, mul, q8, write_mul](ggml_backend_cuda_context& ctx) {
    const ggml_tensor* x = norm->src[0];
    const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    const float eps = ReadNormEps(norm);
    if (write_mul) {
      DispatchRmsNormMulQ8<true>(ctx, x, weight, mul, q8, eps);
    } else {
      DispatchRmsNormMulQ8<false>(ctx, x, weight, mul, q8, eps);
    }
  });
}

std::expected<void, KernelFailure> RunAddRmsNormMulQ8(LaunchContext& launch, ggml_tensor* add,
                                                      ggml_tensor* norm, ggml_tensor* mul,
                                                      ggml_tensor* q8, bool write_mul) {
  if (auto r = CheckAddRmsNormMulQ8(add, norm, mul, q8); !r) return r;
  return launch.Run(base::Bytes(0),
                    [add, norm, mul, q8, write_mul](ggml_backend_cuda_context& ctx) {
                      const ggml_tensor* weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
                      const float eps = ReadNormEps(norm);
                      if (write_mul) {
                        DispatchAddRmsNormMulQ8<true>(ctx, add, weight, mul, q8, eps);
                      } else {
                        DispatchAddRmsNormMulQ8<false>(ctx, add, weight, mul, q8, eps);
                      }
                    });
}

}  // namespace llmp::kernels::ggml
