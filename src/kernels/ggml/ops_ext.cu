// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// The elementwise, row, routing, recurrent and DeepSeek V4 operations of
// ops_ext.h over GGML's launchers. PlanTopK is a recorded copy of what
// ggml_cuda_op_top_k draws from the pool in llmpalooza's build, which has no
// CUB (third_party/patches/ggml/0001): top_k_radix_cuda's state and
// histograms for rows over 1,024, else the bitonic argsort's full indices
// (top-k.cu:175-181 and 262-268 at llama.cpp b29c606e2).

#include <algorithm>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <string>
#include <utility>

#include "add-id.cuh"
#include "argsort.cuh"
#include "base/bytes.h"
#include "binbcast.cuh"
#include "clamp.cuh"
#include "common.cuh"
#include "concat.cuh"
#include "conv2d.cuh"
#include "dsv4-hc.cuh"
#include "fill.cuh"
#include "fwht.cuh"
#include "gated_delta_net.cuh"
#include "getrows.cuh"
#include "kernels/ggml/binary_shift.h"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/legacy_row_geometry.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/rope_scaled.cuh"
#include "kernels/ggml/validate.h"
#include "kernels/ggml/validate_ext.h"
#include "lightning-indexer.cuh"
#include "pad.cuh"
#include "pad_reflect_1d.cuh"
#include "rope.cuh"
#include "scale.cuh"
#include "set-rows.cuh"
#include "ssm-conv.cuh"
#include "sumrows.cuh"
#include "top-k.cuh"
#include "unary.cuh"
#include "upscale.cuh"

// PlanTopK sizes the paths of a build without CUB (patches/ggml/0001).
#if defined(GGML_CUDA_USE_CUB)
#error "llmpalooza's GGML build takes no CUB; PlanTopK sizes the radix and bitonic paths"
#endif

namespace llmp::kernels::ggml {
namespace {

std::unexpected<KernelFailure> Rejected(std::string detail) {
  return std::unexpected(
      KernelFailure{.error = KernelError::kRejected, .detail = std::move(detail)});
}

const ggml_cuda_device_info::cuda_device_info& Device(const LaunchContext& launch) {
  return ggml_cuda_info().devices[launch.device()];
}

using Launcher = void (*)(ggml_backend_cuda_context&, ggml_tensor*);

// The upstream launcher for a node CheckUnary accepts.
Launcher UnaryLauncher(const ggml_tensor* node) {
  if (node->op == GGML_OP_SQRT) {
    return &ggml_cuda_op_sqrt;
  }
  if (node->op == GGML_OP_SIN) {
    return &ggml_cuda_op_sin;
  }
  if (node->op == GGML_OP_COS) {
    return &ggml_cuda_op_cos;
  }
  if (node->op == GGML_OP_LOG) {
    return &ggml_cuda_op_log;
  }
  switch (ggml_get_unary_op(node)) {
    case GGML_UNARY_OP_ABS:
      return &ggml_cuda_op_abs;
    case GGML_UNARY_OP_SGN:
      return &ggml_cuda_op_sgn;
    case GGML_UNARY_OP_NEG:
      return &ggml_cuda_op_neg;
    case GGML_UNARY_OP_SILU:
      return &ggml_cuda_op_silu;
    case GGML_UNARY_OP_GELU:
      return &ggml_cuda_op_gelu;
    case GGML_UNARY_OP_GELU_ERF:
      return &ggml_cuda_op_gelu_erf;
    case GGML_UNARY_OP_TANH:
      return &ggml_cuda_op_tanh;
    case GGML_UNARY_OP_RELU:
      return &ggml_cuda_op_relu;
    case GGML_UNARY_OP_SIGMOID:
      return &ggml_cuda_op_sigmoid;
    case GGML_UNARY_OP_EXP:
      return &ggml_cuda_op_exp;
    case GGML_UNARY_OP_SOFTPLUS:
      return &ggml_cuda_op_softplus;
    default:
      return nullptr;
  }
}

// Checks, then runs one scratch-free launcher over the node.
std::expected<void, KernelFailure> RunChecked(LaunchContext& launch, ggml_tensor* node,
                                              std::expected<void, KernelFailure> checked,
                                              Launcher launcher) {
  if (!checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node, launcher](ggml_backend_cuda_context& context) {
    launcher(context, node);
  });
}

__device__ __forceinline__ float ReduceBlockSum256(float val, float* shared) {
  val = warp_reduce_sum(val);
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) shared[wid] = val;
  __syncthreads();
  val = (threadIdx.x < 8) ? shared[threadIdx.x] : 0.0f;
  if (wid == 0) {
    val = warp_reduce_sum<8>(val);
    if (lane == 0) shared[8] = val;
  }
  __syncthreads();
  return shared[8];
}

template <bool kXIsBf16 = false>
__global__ void __launch_bounds__(256)
    LayerNormModulateRows4096Kernel(const void* __restrict__ x_in,
                                    const float* __restrict__ side_whc,
                                    const float* __restrict__ side_vec0,
                                    const float* __restrict__ side_vec1, int side_split_row,
                                    float* __restrict__ dst_rows,
                                    nv_bfloat16* __restrict__ dst_bf16, int rows, float eps,
                                    int period) {
  __shared__ float shared[9];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const std::size_t row_off = static_cast<std::size_t>(row) * 4096;
  const float* s_vec =
      (side_vec0 != nullptr) ? (row % period < side_split_row ? side_vec0 : side_vec1) : nullptr;

  float reg_x[4][4];
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = tid * 4 + k * 1024;
    float4 v4;
    if constexpr (kXIsBf16) {
      const uint2 xp =
          *reinterpret_cast<const uint2*>(static_cast<const nv_bfloat16*>(x_in) + row_off + c);
      const float2 x01 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&xp.x));
      const float2 x23 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&xp.y));
      v4 = make_float4(x01.x, x01.y, x23.x, x23.y);
    } else {
      v4 = *reinterpret_cast<const float4*>(static_cast<const float*>(x_in) + row_off + c);
    }
    reg_x[k][0] = v4.x;
    reg_x[k][1] = v4.y;
    reg_x[k][2] = v4.z;
    reg_x[k][3] = v4.w;
    sum += (v4.x + v4.y) + (v4.z + v4.w);
  }
  const float mean = ReduceBlockSum256(sum, shared) * (1.0f / 4096.0f);

  float var = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float d = reg_x[k][j] - mean;
      var += d * d;
    }
  }
  const float inv_std = rsqrtf(ReduceBlockSum256(var, shared) * (1.0f / 4096.0f) + eps);

  float* dst = dst_rows != nullptr ? (dst_rows + row_off) : nullptr;
  nv_bfloat16* dst_b = dst_bf16 != nullptr ? (dst_bf16 + row_off) : nullptr;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = tid * 4 + k * 1024;
    float4 s4;
    if (s_vec != nullptr) {
      s4 = *reinterpret_cast<const float4*>(s_vec + c);
    } else {
      const std::size_t r_sz = static_cast<std::size_t>(row);
      const std::size_t rows_sz = static_cast<std::size_t>(rows);
      s4.x = side_whc[r_sz + rows_sz * (c + 0)];
      s4.y = side_whc[r_sz + rows_sz * (c + 1)];
      s4.z = side_whc[r_sz + rows_sz * (c + 2)];
      s4.w = side_whc[r_sz + rows_sz * (c + 3)];
    }
    const float o0 = (reg_x[k][0] - mean) * inv_std * (s4.x + 1.0f);
    const float o1 = (reg_x[k][1] - mean) * inv_std * (s4.y + 1.0f);
    const float o2 = (reg_x[k][2] - mean) * inv_std * (s4.z + 1.0f);
    const float o3 = (reg_x[k][3] - mean) * inv_std * (s4.w + 1.0f);
    if (dst != nullptr) {
      *reinterpret_cast<float4*>(dst + c) = make_float4(o0, o1, o2, o3);
    }
    if (dst_b != nullptr) {
      const nv_bfloat162 b01 = __floats2bfloat162_rn(o0, o1);
      const nv_bfloat162 b23 = __floats2bfloat162_rn(o2, o3);
      uint2 packed;
      packed.x = *reinterpret_cast<const unsigned int*>(&b01);
      packed.y = *reinterpret_cast<const unsigned int*>(&b23);
      *reinterpret_cast<uint2*>(dst_b + c) = packed;
    }
  }
}

__global__ void __launch_bounds__(256) LayerNormModulateShiftRows4096Kernel(
    const float* __restrict__ x_in, const float* __restrict__ side_vec0,
    const float* __restrict__ side_vec1, int side_split_row, const float* __restrict__ shift_in,
    std::size_t shift_row_stride, float* __restrict__ dst_rows, nv_bfloat16* __restrict__ dst_bf16,
    int rows, float eps, int period) {
  __shared__ float shared[9];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const std::size_t row_off = static_cast<std::size_t>(row) * kModulateRowWidth;
  const float* s_vec = (row % period < side_split_row) ? side_vec0 : side_vec1;
  const float* shift_row = shift_in + static_cast<std::size_t>(row) * shift_row_stride;

  float reg_x[4][4];
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = tid * 4 + k * 1024;
    const float4 v4 = *reinterpret_cast<const float4*>(x_in + row_off + c);
    reg_x[k][0] = v4.x;
    reg_x[k][1] = v4.y;
    reg_x[k][2] = v4.z;
    reg_x[k][3] = v4.w;
    sum += (v4.x + v4.y) + (v4.z + v4.w);
  }
  const float mean =
      ReduceBlockSum256(sum, shared) * (1.0f / static_cast<float>(kModulateRowWidth));

  float var = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float d = reg_x[k][j] - mean;
      var += d * d;
    }
  }
  const float inv_std =
      rsqrtf(ReduceBlockSum256(var, shared) * (1.0f / static_cast<float>(kModulateRowWidth)) + eps);

  float* dst = dst_rows != nullptr ? (dst_rows + row_off) : nullptr;
  nv_bfloat16* dst_b = dst_bf16 != nullptr ? (dst_bf16 + row_off) : nullptr;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = tid * 4 + k * 1024;
    const float4 s4 = *reinterpret_cast<const float4*>(s_vec + c);
    const float4 sh4 = *reinterpret_cast<const float4*>(shift_row + c);
    const float o0 = (reg_x[k][0] - mean) * inv_std * (s4.x + 1.0f) + sh4.x;
    const float o1 = (reg_x[k][1] - mean) * inv_std * (s4.y + 1.0f) + sh4.y;
    const float o2 = (reg_x[k][2] - mean) * inv_std * (s4.z + 1.0f) + sh4.z;
    const float o3 = (reg_x[k][3] - mean) * inv_std * (s4.w + 1.0f) + sh4.w;
    if (dst != nullptr) {
      *reinterpret_cast<float4*>(dst + c) = make_float4(o0, o1, o2, o3);
    }
    if (dst_b != nullptr) {
      const nv_bfloat162 b01 = __floats2bfloat162_rn(o0, o1);
      const nv_bfloat162 b23 = __floats2bfloat162_rn(o2, o3);
      uint2 packed;
      packed.x = *reinterpret_cast<const unsigned int*>(&b01);
      packed.y = *reinterpret_cast<const unsigned int*>(&b23);
      *reinterpret_cast<uint2*>(dst_b + c) = packed;
    }
  }
}

__global__ void __launch_bounds__(256) MulAddLayerNormModulateShiftRows4096Kernel(
    const float* mul_a, const float* mul_b, const float* carry, float* res_out,
    const float* __restrict__ side_vec0, const float* __restrict__ side_vec1, int side_split_row,
    const float* __restrict__ shift_in, std::size_t shift_row_stride, float* __restrict__ dst_rows,
    nv_bfloat16* __restrict__ dst_bf16, int rows, float eps, int period) {
  __shared__ float shared[9];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const std::size_t row_off = static_cast<std::size_t>(row) * kModulateRowWidth;
  const float* s_vec = (row % period < side_split_row) ? side_vec0 : side_vec1;
  const float* shift_row = shift_in + static_cast<std::size_t>(row) * shift_row_stride;

  float reg_x[4][4];
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = tid * 4 + k * 1024;
    const float4 va = *reinterpret_cast<const float4*>(mul_a + row_off + c);
    const float4 vb = *reinterpret_cast<const float4*>(mul_b + row_off + c);
    const float4 vc = *reinterpret_cast<const float4*>(carry + row_off + c);
    const float4 vx = make_float4(fmaf(va.x, vb.x, vc.x), fmaf(va.y, vb.y, vc.y),
                                  fmaf(va.z, vb.z, vc.z), fmaf(va.w, vb.w, vc.w));
    *reinterpret_cast<float4*>(res_out + row_off + c) = vx;
    reg_x[k][0] = vx.x;
    reg_x[k][1] = vx.y;
    reg_x[k][2] = vx.z;
    reg_x[k][3] = vx.w;
    sum += (vx.x + vx.y) + (vx.z + vx.w);
  }
  const float mean =
      ReduceBlockSum256(sum, shared) * (1.0f / static_cast<float>(kModulateRowWidth));

  float var = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float d = reg_x[k][j] - mean;
      var += d * d;
    }
  }
  const float inv_std =
      rsqrtf(ReduceBlockSum256(var, shared) * (1.0f / static_cast<float>(kModulateRowWidth)) + eps);

  float* dst = dst_rows != nullptr ? (dst_rows + row_off) : nullptr;
  nv_bfloat16* dst_b = dst_bf16 != nullptr ? (dst_bf16 + row_off) : nullptr;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = tid * 4 + k * 1024;
    const float4 s4 = *reinterpret_cast<const float4*>(s_vec + c);
    const float4 sh4 = *reinterpret_cast<const float4*>(shift_row + c);
    const float o0 = (reg_x[k][0] - mean) * inv_std * (s4.x + 1.0f) + sh4.x;
    const float o1 = (reg_x[k][1] - mean) * inv_std * (s4.y + 1.0f) + sh4.y;
    const float o2 = (reg_x[k][2] - mean) * inv_std * (s4.z + 1.0f) + sh4.z;
    const float o3 = (reg_x[k][3] - mean) * inv_std * (s4.w + 1.0f) + sh4.w;
    if (dst != nullptr) {
      *reinterpret_cast<float4*>(dst + c) = make_float4(o0, o1, o2, o3);
    }
    if (dst_b != nullptr) {
      const nv_bfloat162 b01 = __floats2bfloat162_rn(o0, o1);
      const nv_bfloat162 b23 = __floats2bfloat162_rn(o2, o3);
      uint2 packed;
      packed.x = *reinterpret_cast<const unsigned int*>(&b01);
      packed.y = *reinterpret_cast<const unsigned int*>(&b23);
      *reinterpret_cast<uint2*>(dst_b + c) = packed;
    }
  }
}

__global__ void LayerNormModulateRowsKernel(const float* __restrict__ x_in,
                                            const float* __restrict__ side_whc,
                                            const float* __restrict__ side_vec0,
                                            const float* __restrict__ side_vec1, int side_split_row,
                                            float* __restrict__ dst_rows,
                                            nv_bfloat16* __restrict__ dst_bf16, int cols, int rows,
                                            float eps, int period) {
  extern __shared__ float s_x[];
  __shared__ float shared[9];
  const int row = blockIdx.x;
  if (row >= rows) return;
  float* dst = dst_rows != nullptr ? (dst_rows + static_cast<std::size_t>(row) * cols) : nullptr;
  nv_bfloat16* dst_b =
      dst_bf16 != nullptr ? (dst_bf16 + static_cast<std::size_t>(row) * cols) : nullptr;
  const float* s_vec =
      (side_vec0 != nullptr) ? (row % period < side_split_row ? side_vec0 : side_vec1) : nullptr;
  const bool cache_x = (cols <= 8192);
  float sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += 256) {
    const float v = x_in[static_cast<std::size_t>(row) * cols + c];
    if (cache_x) s_x[c] = v;
    sum += v;
  }
  const float mean = ReduceBlockSum256(sum, shared) / static_cast<float>(cols);

  float var = 0.0f;
  for (int c = threadIdx.x; c < cols; c += 256) {
    const float v = cache_x ? s_x[c] : x_in[static_cast<std::size_t>(row) * cols + c];
    const float d = v - mean;
    var += d * d;
  }
  const float inv_std = rsqrtf(ReduceBlockSum256(var, shared) / static_cast<float>(cols) + eps);

  for (int c = threadIdx.x; c < cols; c += 256) {
    const float v = cache_x ? s_x[c] : x_in[static_cast<std::size_t>(row) * cols + c];
    const float s =
        (s_vec != nullptr)
            ? __ldg(&s_vec[c])
            : side_whc[static_cast<std::size_t>(row) + static_cast<std::size_t>(rows) * c];
    const float out_v = (v - mean) * inv_std * (s + 1.0f);
    if (dst != nullptr) dst[c] = out_v;
    if (dst_b != nullptr) dst_b[c] = __float2bfloat16(out_v);
  }
}

template <bool kBranchIsBf16 = false, bool kCarryIsBf16 = false, bool kOutRowsIsBf16 = false>
__global__ void __launch_bounds__(256) GatedResidualLayerNormModulateRows4096Kernel(
    const void* __restrict__ carry_rows, const void* __restrict__ branch_rows,
    const float* __restrict__ gate_whc, const float* __restrict__ gate_vec0,
    const float* __restrict__ gate_vec1, int gate_split_row, void* __restrict__ residual_out,
    const float* __restrict__ side_whc, const float* __restrict__ side_vec0,
    const float* __restrict__ side_vec1, int side_split_row, float* __restrict__ norm_dst_rows,
    nv_bfloat16* __restrict__ dst_bf16, int rows, float eps, int period) {
  __shared__ float shared[9];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const std::size_t row_off = static_cast<std::size_t>(row) * 4096;
  const int image_row = row % period;
  const float* g_vec =
      (gate_vec0 != nullptr) ? (image_row < gate_split_row ? gate_vec0 : gate_vec1) : nullptr;
  const float* s_vec =
      (side_vec0 != nullptr) ? (image_row < side_split_row ? side_vec0 : side_vec1) : nullptr;

  float reg_u[4][4];
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = tid * 4 + k * 1024;
    float4 c4;
    if constexpr (kCarryIsBf16) {
      const uint2 cp = *reinterpret_cast<const uint2*>(static_cast<const nv_bfloat16*>(carry_rows) +
                                                       row_off + c);
      const float2 c01 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&cp.x));
      const float2 c23 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&cp.y));
      c4 = make_float4(c01.x, c01.y, c23.x, c23.y);
    } else {
      c4 = *reinterpret_cast<const float4*>(static_cast<const float*>(carry_rows) + row_off + c);
    }
    float4 b4;
    if constexpr (kBranchIsBf16) {
      const uint2 bp = *reinterpret_cast<const uint2*>(
          static_cast<const nv_bfloat16*>(branch_rows) + row_off + c);
      const float2 b01 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&bp.x));
      const float2 b23 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&bp.y));
      b4 = make_float4(b01.x, b01.y, b23.x, b23.y);
    } else {
      b4 = *reinterpret_cast<const float4*>(static_cast<const float*>(branch_rows) + row_off + c);
    }
    float4 g4;
    if (g_vec != nullptr) {
      g4 = *reinterpret_cast<const float4*>(g_vec + c);
    } else {
      const std::size_t r_sz = static_cast<std::size_t>(row);
      const std::size_t rows_sz = static_cast<std::size_t>(rows);
      g4.x = gate_whc[r_sz + rows_sz * (c + 0)];
      g4.y = gate_whc[r_sz + rows_sz * (c + 1)];
      g4.z = gate_whc[r_sz + rows_sz * (c + 2)];
      g4.w = gate_whc[r_sz + rows_sz * (c + 3)];
    }
    const float u0 = c4.x + b4.x * tanhf(g4.x);
    const float u1 = c4.y + b4.y * tanhf(g4.y);
    const float u2 = c4.z + b4.z * tanhf(g4.z);
    const float u3 = c4.w + b4.w * tanhf(g4.w);
    if constexpr (kOutRowsIsBf16) {
      const nv_bfloat162 u01 = __floats2bfloat162_rn(u0, u1);
      const nv_bfloat162 u23 = __floats2bfloat162_rn(u2, u3);
      uint2 up;
      up.x = *reinterpret_cast<const unsigned int*>(&u01);
      up.y = *reinterpret_cast<const unsigned int*>(&u23);
      *reinterpret_cast<uint2*>(static_cast<nv_bfloat16*>(residual_out) + row_off + c) = up;
    } else {
      *reinterpret_cast<float4*>(static_cast<float*>(residual_out) + row_off + c) =
          make_float4(u0, u1, u2, u3);
    }
    reg_u[k][0] = u0;
    reg_u[k][1] = u1;
    reg_u[k][2] = u2;
    reg_u[k][3] = u3;
    sum += (u0 + u1) + (u2 + u3);
  }
  const float mean = ReduceBlockSum256(sum, shared) * (1.0f / 4096.0f);

  float var = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float d = reg_u[k][j] - mean;
      var += d * d;
    }
  }
  const float inv_std = rsqrtf(ReduceBlockSum256(var, shared) * (1.0f / 4096.0f) + eps);

  float* dst = norm_dst_rows != nullptr ? (norm_dst_rows + row_off) : nullptr;
  nv_bfloat16* dst_b = dst_bf16 != nullptr ? (dst_bf16 + row_off) : nullptr;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = tid * 4 + k * 1024;
    float4 s4;
    if (s_vec != nullptr) {
      s4 = *reinterpret_cast<const float4*>(s_vec + c);
    } else {
      const std::size_t r_sz = static_cast<std::size_t>(row);
      const std::size_t rows_sz = static_cast<std::size_t>(rows);
      s4.x = side_whc[r_sz + rows_sz * (c + 0)];
      s4.y = side_whc[r_sz + rows_sz * (c + 1)];
      s4.z = side_whc[r_sz + rows_sz * (c + 2)];
      s4.w = side_whc[r_sz + rows_sz * (c + 3)];
    }
    const float o0 = (reg_u[k][0] - mean) * inv_std * (s4.x + 1.0f);
    const float o1 = (reg_u[k][1] - mean) * inv_std * (s4.y + 1.0f);
    const float o2 = (reg_u[k][2] - mean) * inv_std * (s4.z + 1.0f);
    const float o3 = (reg_u[k][3] - mean) * inv_std * (s4.w + 1.0f);
    if (dst != nullptr) {
      *reinterpret_cast<float4*>(dst + c) = make_float4(o0, o1, o2, o3);
    }
    if (dst_b != nullptr) {
      const nv_bfloat162 b01 = __floats2bfloat162_rn(o0, o1);
      const nv_bfloat162 b23 = __floats2bfloat162_rn(o2, o3);
      uint2 packed;
      packed.x = *reinterpret_cast<const unsigned int*>(&b01);
      packed.y = *reinterpret_cast<const unsigned int*>(&b23);
      *reinterpret_cast<uint2*>(dst_b + c) = packed;
    }
  }
}

// A BF16 residual (kOutIsBf16) only with the row cached (cols <= 8192):
// the norm reads the unrounded sum.
template <bool kBranchIsBf16 = false, bool kCarryIsBf16 = false, bool kOutIsBf16 = false>
__global__ void GatedResidualLayerNormModulateRowsKernel(
    const void* __restrict__ carry_rows, const void* __restrict__ branch_rows,
    const float* __restrict__ gate_whc, const float* __restrict__ gate_vec0,
    const float* __restrict__ gate_vec1, int gate_split_row, void* __restrict__ residual_out,
    const float* __restrict__ side_whc, const float* __restrict__ side_vec0,
    const float* __restrict__ side_vec1, int side_split_row, float* __restrict__ norm_dst_rows,
    nv_bfloat16* __restrict__ dst_bf16, int cols, int rows, float eps, int period) {
  extern __shared__ float s_x[];
  __shared__ float shared[9];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int image_row = row % period;
  const std::size_t row_off = static_cast<std::size_t>(row) * cols;
  float* u_row = kOutIsBf16 ? nullptr : static_cast<float*>(residual_out) + row_off;
  nv_bfloat16* u_row_bf16 =
      kOutIsBf16 ? static_cast<nv_bfloat16*>(residual_out) + row_off : nullptr;
  float* dst = norm_dst_rows != nullptr ? (norm_dst_rows + row_off) : nullptr;
  nv_bfloat16* dst_b = dst_bf16 != nullptr ? (dst_bf16 + row_off) : nullptr;
  const float* g_vec =
      (gate_vec0 != nullptr) ? (image_row < gate_split_row ? gate_vec0 : gate_vec1) : nullptr;
  const float* s_vec =
      (side_vec0 != nullptr) ? (image_row < side_split_row ? side_vec0 : side_vec1) : nullptr;
  const bool cache_x = (cols <= 8192);

  float sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += 256) {
    const float g =
        (g_vec != nullptr)
            ? __ldg(&g_vec[c])
            : gate_whc[static_cast<std::size_t>(row) + static_cast<std::size_t>(rows) * c];
    const float b_val =
        kBranchIsBf16 ? __bfloat162float(static_cast<const nv_bfloat16*>(branch_rows)[row_off + c])
                      : static_cast<const float*>(branch_rows)[row_off + c];
    const float carry =
        kCarryIsBf16 ? __bfloat162float(static_cast<const nv_bfloat16*>(carry_rows)[row_off + c])
                     : static_cast<const float*>(carry_rows)[row_off + c];
    const float u = carry + b_val * tanhf(g);
    if constexpr (kOutIsBf16) {
      u_row_bf16[c] = __float2bfloat16(u);
    } else {
      u_row[c] = u;
    }
    if (cache_x) s_x[c] = u;
    sum += u;
  }
  const float mean = ReduceBlockSum256(sum, shared) / static_cast<float>(cols);

  float var = 0.0f;
  for (int c = threadIdx.x; c < cols; c += 256) {
    const float u = cache_x ? s_x[c] : (kOutIsBf16 ? __bfloat162float(u_row_bf16[c]) : u_row[c]);
    const float d = u - mean;
    var += d * d;
  }
  const float inv_std = rsqrtf(ReduceBlockSum256(var, shared) / static_cast<float>(cols) + eps);

  for (int c = threadIdx.x; c < cols; c += 256) {
    const float u = cache_x ? s_x[c] : (kOutIsBf16 ? __bfloat162float(u_row_bf16[c]) : u_row[c]);
    const float s =
        (s_vec != nullptr)
            ? __ldg(&s_vec[c])
            : side_whc[static_cast<std::size_t>(row) + static_cast<std::size_t>(rows) * c];
    const float out_v = (u - mean) * inv_std * (s + 1.0f);
    if (dst != nullptr) dst[c] = out_v;
    if (dst_b != nullptr) dst_b[c] = __float2bfloat16(out_v);
  }
}

__global__ void RmsNormMulRope3dKernel(const void* __restrict__ x_in, bool x_is_bf16,
                                       const void* __restrict__ weight, bool weight_is_bf16,
                                       float eps, const std::int32_t* __restrict__ pos0,
                                       const std::int32_t* __restrict__ pos1,
                                       const std::int32_t* __restrict__ pos2, int d0, int d1,
                                       int d2, float freq_base, bool neox, void* __restrict__ dst,
                                       bool dst_is_f16, int dim, int heads, int rows, int out_rows,
                                       bool transpose_out, bool dst_is_bf16 = false) {
  __shared__ float s_sin[256];
  __shared__ float s_cos[256];
  __shared__ float s_w0[256];
  __shared__ float s_w1[256];
  __shared__ int s_c0[256];
  __shared__ int s_c1[256];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * 32 + tx;
  const int row = blockIdx.x;
  if (row >= out_rows) return;
  if (row >= rows) {
    if (dst_is_f16) {
      auto* y_h = static_cast<half*>(dst);
      for (int head = ty; head < heads; head += 8) {
        const std::size_t out_base =
            transpose_out
                ? static_cast<std::size_t>(dim) *
                      (static_cast<std::size_t>(row) + static_cast<std::size_t>(out_rows) * head)
                : static_cast<std::size_t>(dim) *
                      (static_cast<std::size_t>(head) + static_cast<std::size_t>(heads) * row);
        for (int c = tx; c < dim; c += 32) {
          y_h[out_base + c] = __ushort_as_half(0x0000U);
        }
      }
    }
    return;
  }

  const int half_dim = dim / 2;
  const int half0 = d0 / 2;
  const int half1 = d1 / 2;
  const std::int32_t p0_val = pos0[row];
  const std::int32_t p1_val = pos1[row];
  const std::int32_t p2_val = pos2[row];

  for (int pair = tid; pair < half_dim; pair += 256) {
    int axis_dim = d0;
    int local_pair = pair;
    int offset = 0;
    std::int32_t p = p0_val;
    if (pair >= half0 + half1) {
      axis_dim = d2;
      local_pair = pair - (half0 + half1);
      offset = d0 + d1;
      p = p2_val;
    } else if (pair >= half0) {
      axis_dim = d1;
      local_pair = pair - half0;
      offset = d0;
      p = p1_val;
    }
    const float angle =
        static_cast<float>(p) *
        powf(freq_base, -static_cast<float>(2 * local_pair) / static_cast<float>(axis_dim));
    float sin_a = 0.0f;
    float cos_a = 1.0f;
    sincosf(angle, &sin_a, &cos_a);
    const int c0 = offset + (neox ? local_pair : 2 * local_pair);
    const int c1 = c0 + (neox ? axis_dim / 2 : 1);
    const float w0 = weight_is_bf16 ? __bfloat162float(static_cast<const nv_bfloat16*>(weight)[c0])
                                    : static_cast<const float*>(weight)[c0];
    const float w1 = weight_is_bf16 ? __bfloat162float(static_cast<const nv_bfloat16*>(weight)[c1])
                                    : static_cast<const float*>(weight)[c1];
    s_sin[pair] = sin_a;
    s_cos[pair] = cos_a;
    s_w0[pair] = w0;
    s_w1[pair] = w1;
    s_c0[pair] = c0;
    s_c1[pair] = c1;
  }
  __syncthreads();

  for (int head = ty; head < heads; head += 8) {
    const std::size_t in_base =
        static_cast<std::size_t>(dim) *
        (static_cast<std::size_t>(head) + static_cast<std::size_t>(heads) * row);
    const std::size_t out_base =
        transpose_out ? static_cast<std::size_t>(dim) * (static_cast<std::size_t>(row) +
                                                         static_cast<std::size_t>(out_rows) * head)
                      : in_base;

    float sum_sq = 0.0f;
    if (x_is_bf16) {
      const auto* x_b = static_cast<const nv_bfloat16*>(x_in) + in_base;
      for (int c = tx; c < dim; c += 32) {
        const float v = __bfloat162float(x_b[c]);
        sum_sq += v * v;
      }
    } else {
      const auto* x_f = static_cast<const float*>(x_in) + in_base;
      for (int c = tx; c < dim; c += 32) {
        const float v = x_f[c];
        sum_sq += v * v;
      }
    }
    sum_sq = warp_reduce_sum(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);

    for (int pair = tx; pair < half_dim; pair += 32) {
      const int c0 = s_c0[pair];
      const int c1 = s_c1[pair];
      const float sin_a = s_sin[pair];
      const float cos_a = s_cos[pair];
      const float x0 = x_is_bf16
                           ? __bfloat162float(static_cast<const nv_bfloat16*>(x_in)[in_base + c0])
                           : static_cast<const float*>(x_in)[in_base + c0];
      const float x1 = x_is_bf16
                           ? __bfloat162float(static_cast<const nv_bfloat16*>(x_in)[in_base + c1])
                           : static_cast<const float*>(x_in)[in_base + c1];
      const float a = x0 * inv_rms * s_w0[pair];
      const float b = x1 * inv_rms * s_w1[pair];
      const float o0 = a * cos_a - b * sin_a;
      const float o1 = a * sin_a + b * cos_a;
      if (dst_is_f16) {
        auto* y_h = static_cast<half*>(dst) + out_base;
        y_h[c0] = __float2half_rn(o0);
        y_h[c1] = __float2half_rn(o1);
      } else if (dst_is_bf16) {
        auto* y_b = static_cast<nv_bfloat16*>(dst) + out_base;
        y_b[c0] = __float2bfloat16_rn(o0);
        y_b[c1] = __float2bfloat16_rn(o1);
      } else {
        auto* y_f = static_cast<float*>(dst) + out_base;
        y_f[c0] = o0;
        y_f[c1] = o1;
      }
    }
  }
}

// llmp.image.gated_residual_split: an element a thread over rows [C, R]
// (each image's, `period` rows, of [C, R, N]): carry + branch · tanh(gate
// of its row's range).
template <bool kBranchBf16, bool kCarryBf16>
__global__ void GatedResidualSplitKernel(const void* __restrict__ carry,
                                         const void* __restrict__ branch,
                                         const float* __restrict__ a, const float* __restrict__ b,
                                         int split, float* __restrict__ out, int cols,
                                         std::int64_t n, int period) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int c = static_cast<int>(i % cols);
  const std::int64_t row = i / cols;
  const float g = row % period < split ? a[c] : b[c];
  const float x = kBranchBf16 ? __bfloat162float(static_cast<const nv_bfloat16*>(branch)[i])
                              : static_cast<const float*>(branch)[i];
  const float y = kCarryBf16 ? __bfloat162float(static_cast<const nv_bfloat16*>(carry)[i])
                             : static_cast<const float*>(carry)[i];
  out[i] = y + x * tanhf(g);
}

// llmp.image.rope_table: a row a block, a pair a thread: the pair's cos and
// sin of its section's angle, at [row][pair] (the layout
// FlashForwardBf16RowMajorKernel reads its rotation from).
__global__ void RopeTableKernel(const std::int32_t* __restrict__ pos0,
                                const std::int32_t* __restrict__ pos1,
                                const std::int32_t* __restrict__ pos2, int d0, int d1, int d2,
                                float freq_base, int dim, float* __restrict__ table) {
  const int row = blockIdx.x;
  const int half0 = d0 / 2;
  const int half1 = d1 / 2;
  for (int pair = static_cast<int>(threadIdx.x); pair < dim / 2;
       pair += static_cast<int>(blockDim.x)) {
    int axis_dim = d0;
    int local_pair = pair;
    std::int32_t p = pos0[row];
    if (pair >= half0 + half1) {
      axis_dim = d2;
      local_pair = pair - (half0 + half1);
      p = pos2[row];
    } else if (pair >= half0) {
      axis_dim = d1;
      local_pair = pair - half0;
      p = pos1[row];
    }
    const float angle =
        static_cast<float>(p) *
        powf(freq_base, -static_cast<float>(2 * local_pair) / static_cast<float>(axis_dim));
    float sin_a = 0.0f;
    float cos_a = 1.0f;
    sincosf(angle, &sin_a, &cos_a);
    *reinterpret_cast<float2*>(table + static_cast<std::size_t>(row) * dim + 2 * pair) =
        make_float2(cos_a, sin_a);
  }
}

__device__ __forceinline__ float GeluTanh(float x) {
  constexpr float kCoefA = 0.044715f;
  constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876f;
  return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * x * (1.0f + kCoefA * x * x)));
}

__global__ void GeGluToBf16Vec8Kernel(const uint4* __restrict__ gate, const uint4* __restrict__ up,
                                      uint4* __restrict__ dst_bf16, std::int64_t chunks) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= chunks) return;
  const uint4 g_vec = gate[idx];
  const uint4 u_vec = up[idx];
  const auto* g_pairs = reinterpret_cast<const nv_bfloat162*>(&g_vec);
  const auto* u_pairs = reinterpret_cast<const nv_bfloat162*>(&u_vec);
  uint4 out_vec;
  auto* out_pairs = reinterpret_cast<nv_bfloat162*>(&out_vec);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 g2 = __bfloat1622float2(g_pairs[i]);
    const float2 u2 = __bfloat1622float2(u_pairs[i]);
    out_pairs[i] = __floats2bfloat162_rn(GeluTanh(g2.x) * u2.x, GeluTanh(g2.y) * u2.y);
  }
  dst_bf16[idx] = out_vec;
}

template <typename InT>
__global__ void GeGluToBf16ScalarKernel(const InT* __restrict__ gate, const InT* __restrict__ up,
                                        nv_bfloat16* __restrict__ dst_bf16, std::int64_t n) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float g0;
  float u0;
  if constexpr (std::is_same_v<InT, nv_bfloat16>) {
    g0 = __bfloat162float(gate[i]);
    u0 = __bfloat162float(up[i]);
  } else {
    g0 = gate[i];
    u0 = up[i];
  }
  dst_bf16[i] = __float2bfloat16_rn(GeluTanh(g0) * u0);
}

template <typename InT>
__global__ void GeGluToBf16Kernel(const InT* __restrict__ gate, const InT* __restrict__ up,
                                  nv_bfloat16* __restrict__ dst_bf16, std::int64_t n) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t base = idx * 2;
  if (base + 1 < n) {
    float2 g2;
    float2 u2;
    if constexpr (std::is_same_v<InT, nv_bfloat16>) {
      g2 = __bfloat1622float2(reinterpret_cast<const nv_bfloat162*>(gate)[idx]);
      u2 = __bfloat1622float2(reinterpret_cast<const nv_bfloat162*>(up)[idx]);
    } else {
      g2 = reinterpret_cast<const float2*>(gate)[idx];
      u2 = reinterpret_cast<const float2*>(up)[idx];
    }
    reinterpret_cast<nv_bfloat162*>(dst_bf16)[idx] =
        __floats2bfloat162_rn(GeluTanh(g2.x) * u2.x, GeluTanh(g2.y) * u2.y);
  } else if (base < n) {
    float g0;
    float u0;
    if constexpr (std::is_same_v<InT, nv_bfloat16>) {
      g0 = __bfloat162float(gate[base]);
      u0 = __bfloat162float(up[base]);
    } else {
      g0 = gate[base];
      u0 = up[base];
    }
    dst_bf16[base] = __float2bfloat16(GeluTanh(g0) * u0);
  }
}

__global__ void SwiGluToBf16Vec8Kernel(const uint4* __restrict__ gate, const uint4* __restrict__ up,
                                       uint4* __restrict__ dst_bf16, std::int64_t chunks) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= chunks) return;
  const uint4 g_vec = gate[idx];
  const uint4 u_vec = up[idx];
  const auto* g_pairs = reinterpret_cast<const nv_bfloat162*>(&g_vec);
  const auto* u_pairs = reinterpret_cast<const nv_bfloat162*>(&u_vec);
  uint4 out_vec;
  auto* out_pairs = reinterpret_cast<nv_bfloat162*>(&out_vec);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 g2 = __bfloat1622float2(g_pairs[i]);
    const float2 u2 = __bfloat1622float2(u_pairs[i]);
    const float v0 = (g2.x / (1.0f + expf(-g2.x))) * u2.x;
    const float v1 = (g2.y / (1.0f + expf(-g2.y))) * u2.y;
    out_pairs[i] = __floats2bfloat162_rn(v0, v1);
  }
  dst_bf16[idx] = out_vec;
}

__global__ void SwiGluToBf16F32Vec4Kernel(const float4* __restrict__ gate,
                                          const float4* __restrict__ up, uint2* __restrict__ dst,
                                          std::int64_t n4) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += stride) {
    const float4 g = gate[i];
    const float4 u = up[i];
    const float v0 = (g.x / (1.0f + __expf(-g.x))) * u.x;
    const float v1 = (g.y / (1.0f + __expf(-g.y))) * u.y;
    const float v2 = (g.z / (1.0f + __expf(-g.z))) * u.z;
    const float v3 = (g.w / (1.0f + __expf(-g.w))) * u.w;
    nv_bfloat162 p0 = __floats2bfloat162_rn(v0, v1);
    nv_bfloat162 p1 = __floats2bfloat162_rn(v2, v3);
    dst[i] = make_uint2(*reinterpret_cast<const std::uint32_t*>(&p0),
                        *reinterpret_cast<const std::uint32_t*>(&p1));
  }
}

template <typename InT>
__global__ void SwiGluToBf16Kernel(const InT* __restrict__ gate, const InT* __restrict__ up,
                                   nv_bfloat16* __restrict__ dst_bf16, std::int64_t n) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t base = idx * 2;
  if (base + 1 < n) {
    float2 g2;
    float2 u2;
    if constexpr (std::is_same_v<InT, nv_bfloat16>) {
      g2 = __bfloat1622float2(reinterpret_cast<const nv_bfloat162*>(gate)[idx]);
      u2 = __bfloat1622float2(reinterpret_cast<const nv_bfloat162*>(up)[idx]);
    } else {
      g2 = reinterpret_cast<const float2*>(gate)[idx];
      u2 = reinterpret_cast<const float2*>(up)[idx];
    }
    const float v0 = (g2.x / (1.0f + expf(-g2.x))) * u2.x;
    const float v1 = (g2.y / (1.0f + expf(-g2.y))) * u2.y;
    reinterpret_cast<nv_bfloat162*>(dst_bf16)[idx] = __floats2bfloat162_rn(v0, v1);
  } else if (base < n) {
    float g0;
    float u0;
    if constexpr (std::is_same_v<InT, nv_bfloat16>) {
      g0 = __bfloat162float(gate[base]);
      u0 = __bfloat162float(up[base]);
    } else {
      g0 = gate[base];
      u0 = up[base];
    }
    dst_bf16[base] = __float2bfloat16((g0 / (1.0f + expf(-g0))) * u0);
  }
}

__global__ void GeGluToF16Vec8Kernel(const uint4* __restrict__ gate, const uint4* __restrict__ up,
                                     uint4* __restrict__ dst_f16, std::int64_t chunks) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= chunks) return;
  const uint4 g_vec = gate[idx];
  const uint4 u_vec = up[idx];
  const auto* g_pairs = reinterpret_cast<const __half2*>(&g_vec);
  const auto* u_pairs = reinterpret_cast<const __half2*>(&u_vec);
  uint4 out_vec;
  auto* out_pairs = reinterpret_cast<__half2*>(&out_vec);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 g2 = __half22float2(g_pairs[i]);
    const float2 u2 = __half22float2(u_pairs[i]);
    out_pairs[i] = __floats2half2_rn(GeluTanh(g2.x) * u2.x, GeluTanh(g2.y) * u2.y);
  }
  dst_f16[idx] = out_vec;
}

template <typename InT>
__global__ void GeGluToF16ScalarKernel(const InT* __restrict__ gate, const InT* __restrict__ up,
                                       __half* __restrict__ dst_f16, std::int64_t n) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float g0;
  float u0;
  if constexpr (std::is_same_v<InT, __half>) {
    g0 = __half2float(gate[i]);
    u0 = __half2float(up[i]);
  } else {
    g0 = gate[i];
    u0 = up[i];
  }
  dst_f16[i] = __float2half_rn(GeluTanh(g0) * u0);
}

template <typename InT>
__global__ void GeGluToF16Kernel(const InT* __restrict__ gate, const InT* __restrict__ up,
                                 __half* __restrict__ dst_f16, std::int64_t n) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t base = idx * 2;
  if (base + 1 < n) {
    float2 g2;
    float2 u2;
    if constexpr (std::is_same_v<InT, __half>) {
      g2 = __half22float2(reinterpret_cast<const __half2*>(gate)[idx]);
      u2 = __half22float2(reinterpret_cast<const __half2*>(up)[idx]);
    } else {
      g2 = reinterpret_cast<const float2*>(gate)[idx];
      u2 = reinterpret_cast<const float2*>(up)[idx];
    }
    reinterpret_cast<__half2*>(dst_f16)[idx] =
        __floats2half2_rn(GeluTanh(g2.x) * u2.x, GeluTanh(g2.y) * u2.y);
  } else if (base < n) {
    float g0;
    float u0;
    if constexpr (std::is_same_v<InT, __half>) {
      g0 = __half2float(gate[base]);
      u0 = __half2float(up[base]);
    } else {
      g0 = gate[base];
      u0 = up[base];
    }
    dst_f16[base] = __float2half_rn(GeluTanh(g0) * u0);
  }
}

__global__ void SwiGluToF16Vec8Kernel(const uint4* __restrict__ gate, const uint4* __restrict__ up,
                                      uint4* __restrict__ dst_f16, std::int64_t chunks) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= chunks) return;
  const uint4 g_vec = gate[idx];
  const uint4 u_vec = up[idx];
  const auto* g_pairs = reinterpret_cast<const __half2*>(&g_vec);
  const auto* u_pairs = reinterpret_cast<const __half2*>(&u_vec);
  uint4 out_vec;
  auto* out_pairs = reinterpret_cast<__half2*>(&out_vec);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 g2 = __half22float2(g_pairs[i]);
    const float2 u2 = __half22float2(u_pairs[i]);
    const float v0 = (g2.x / (1.0f + expf(-g2.x))) * u2.x;
    const float v1 = (g2.y / (1.0f + expf(-g2.y))) * u2.y;
    out_pairs[i] = __floats2half2_rn(v0, v1);
  }
  dst_f16[idx] = out_vec;
}

template <typename InT>
__global__ void SwiGluToF16ScalarKernel(const InT* __restrict__ gate, const InT* __restrict__ up,
                                        __half* __restrict__ dst_f16, std::int64_t n) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float g0;
  float u0;
  if constexpr (std::is_same_v<InT, __half>) {
    g0 = __half2float(gate[i]);
    u0 = __half2float(up[i]);
  } else {
    g0 = gate[i];
    u0 = up[i];
  }
  dst_f16[i] = __float2half_rn((g0 / (1.0f + expf(-g0))) * u0);
}

template <typename InT>
__global__ void SwiGluToF16Kernel(const InT* __restrict__ gate, const InT* __restrict__ up,
                                  __half* __restrict__ dst_f16, std::int64_t n) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t base = idx * 2;
  if (base + 1 < n) {
    float2 g2;
    float2 u2;
    if constexpr (std::is_same_v<InT, __half>) {
      g2 = __half22float2(reinterpret_cast<const __half2*>(gate)[idx]);
      u2 = __half22float2(reinterpret_cast<const __half2*>(up)[idx]);
    } else {
      g2 = reinterpret_cast<const float2*>(gate)[idx];
      u2 = reinterpret_cast<const float2*>(up)[idx];
    }
    const float v0 = (g2.x / (1.0f + expf(-g2.x))) * u2.x;
    const float v1 = (g2.y / (1.0f + expf(-g2.y))) * u2.y;
    reinterpret_cast<__half2*>(dst_f16)[idx] = __floats2half2_rn(v0, v1);
  } else if (base < n) {
    float g0;
    float u0;
    if constexpr (std::is_same_v<InT, __half>) {
      g0 = __half2float(gate[base]);
      u0 = __half2float(up[base]);
    } else {
      g0 = gate[base];
      u0 = up[base];
    }
    dst_f16[base] = __float2half_rn((g0 / (1.0f + expf(-g0))) * u0);
  }
}

template <bool kSilu>
__global__ void SpatialChannelNormF32Kernel(const float* __restrict__ x_whc,
                                            const float* __restrict__ gamma,
                                            float* __restrict__ dst_whc, int channels,
                                            std::int64_t pixels, float eps_sq, float scale) {
  const std::int64_t p = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= pixels) return;
  float sum_sq = 0.0f;
  for (int c = 0; c < channels; ++c) {
    const float v = x_whc[p + pixels * c];
    sum_sq += v * v;
  }
  const float inv_norm = rsqrtf(fmaxf(sum_sq, eps_sq));
  for (int c = 0; c < channels; ++c) {
    const std::int64_t idx = p + pixels * c;
    float v = ((x_whc[idx] * inv_norm) * scale) * __ldg(&gamma[c]);
    if constexpr (kSilu) {
      v = v / (1.0f + expf(-v));
    }
    dst_whc[idx] = v;
  }
}

// A tile of 32 pixels a block, its channels dealt over the block's kWarps
// warps (warp w takes channels w, w + kWarps, ...): each lane holds its
// pixel's share of the channels in registers, so the input is read once.
// The partial sums of squares meet in shared memory, added in warp order.
template <bool kSilu, int kWarps, int kPerLane>
__global__ void __launch_bounds__(kWarps * 32)
    SpatialChannelNormTiledF32Kernel(const float* __restrict__ x_whc,
                                     const float* __restrict__ gamma, float* __restrict__ dst_whc,
                                     int channels, std::int64_t pixels, float eps_sq, float scale) {
  __shared__ float partial[kWarps][32];
  const int lane = static_cast<int>(threadIdx.x & 31U);
  const int warp = static_cast<int>(threadIdx.x >> 5U);
  const std::int64_t p = static_cast<std::int64_t>(blockIdx.x) * 32 + lane;
  const bool live = p < pixels;
  float v[kPerLane];
  float sum_sq = 0.0f;
#pragma unroll
  for (int k = 0; k < kPerLane; ++k) {
    const int c = warp + kWarps * k;
    v[k] = live && c < channels ? x_whc[p + pixels * c] : 0.0f;
    sum_sq += v[k] * v[k];
  }
  partial[warp][lane] = sum_sq;
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) total += partial[w][lane];
  const float inv_norm = rsqrtf(fmaxf(total, eps_sq));
  if (!live) return;
#pragma unroll
  for (int k = 0; k < kPerLane; ++k) {
    const int c = warp + kWarps * k;
    if (c >= channels) break;
    float y = ((v[k] * inv_norm) * scale) * __ldg(&gamma[c]);
    if constexpr (kSilu) {
      y = y / (1.0f + expf(-y));
    }
    dst_whc[p + pixels * c] = y;
  }
}

template <int kWarps, int kPerLane>
void LaunchChannelNormTiled(bool silu, unsigned tiles, cudaStream_t stream, const float* x,
                            const float* gamma, float* dst, int channels, std::int64_t pixels,
                            float eps_sq, float scale) {
  if (silu) {
    SpatialChannelNormTiledF32Kernel<true, kWarps, kPerLane>
        <<<tiles, kWarps * 32, 0, stream>>>(x, gamma, dst, channels, pixels, eps_sq, scale);
  } else {
    SpatialChannelNormTiledF32Kernel<false, kWarps, kPerLane>
        <<<tiles, kWarps * 32, 0, stream>>>(x, gamma, dst, channels, pixels, eps_sq, scale);
  }
}

__global__ void DupUpAddF32Kernel(const float* __restrict__ x, const float* __restrict__ sc,
                                  float* __restrict__ dst, int out_w, int out_h, int out_c, int ft,
                                  int repeats) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total = static_cast<std::int64_t>(out_w) * out_h * out_c;
  if (idx >= total) return;
  const int ox = static_cast<int>(idx % out_w);
  const std::int64_t rem = idx / out_w;
  const int oy = static_cast<int>(rem % out_h);
  const int oc = static_cast<int>(rem / out_h);
  const int sc_w = out_w >> 1;
  const int sc_h = out_h >> 1;
  const int src_c = (((oc * ft + ft - 1) * 2 + (oy & 1)) * 2 + (ox & 1)) / repeats;
  const std::int64_t sc_idx = (ox >> 1) + static_cast<std::int64_t>(sc_w) *
                                              ((oy >> 1) + static_cast<std::int64_t>(sc_h) * src_c);
  dst[idx] = x[idx] + sc[sc_idx];
}

__global__ void AddBiasWhcF32Kernel(float* __restrict__ dst_whc, const void* __restrict__ bias,
                                    bool bias_bf16, std::int64_t pixels, int channels) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t total = pixels * channels;
  if (idx >= total) return;
  const int c = static_cast<int>(idx / pixels);
  const float b = bias_bf16 ? __bfloat162float(static_cast<const nv_bfloat16*>(bias)[c])
                            : __ldg(&static_cast<const float*>(bias)[c]);
  dst_whc[idx] += b;
}

__global__ void WidenBf16ToF32Kernel(const nv_bfloat16* __restrict__ src, float* __restrict__ dst,
                                     std::int64_t n) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n;
       idx += stride) {
    dst[idx] = __bfloat162float(src[idx]);
  }
}

bool Aligned16(std::initializer_list<const void*> pointers) {
  return std::ranges::all_of(
      pointers, [](const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; });
}

__device__ float ConvWeight(const void* data, bool bf16, std::uint64_t index) {
  return bf16 ? __bfloat162float(static_cast<const nv_bfloat16*>(data)[index])
              : static_cast<const float*>(data)[index];
}

__global__ void Conv2dStridedKernel(
    const void* weight, bool weight_bf16, std::uint64_t w0, std::uint64_t w1, std::uint64_t w2,
    std::uint64_t w3, const float* input, std::uint64_t x1, std::uint64_t x2, std::uint64_t x3,
    const void* bias, bool bias_bf16, std::uint64_t b0, float* output, std::int64_t width,
    std::int64_t height, std::int64_t input_width, std::int64_t input_height,
    std::int64_t out_channels, std::int64_t images, std::int64_t kw, std::int64_t kh,
    std::int64_t in_channels, std::int64_t stride, std::int64_t padding, std::int64_t dilation,
    std::uint64_t total) {
  for (std::uint64_t index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total; index += static_cast<std::uint64_t>(gridDim.x) * blockDim.x) {
    std::uint64_t remaining = index;
    const auto ox = static_cast<std::int64_t>(remaining % static_cast<std::uint64_t>(width));
    remaining /= static_cast<std::uint64_t>(width);
    const auto oy = static_cast<std::int64_t>(remaining % static_cast<std::uint64_t>(height));
    remaining /= static_cast<std::uint64_t>(height);
    const auto oc = static_cast<std::int64_t>(remaining % static_cast<std::uint64_t>(out_channels));
    const auto batch =
        static_cast<std::int64_t>(remaining / static_cast<std::uint64_t>(out_channels));
    if (batch >= images) return;
    float sum = 0.0F;
    for (std::int64_t ic = 0; ic < in_channels; ++ic) {
      for (std::int64_t ky = 0; ky < kh; ++ky) {
        const std::int64_t iy = oy * stride + ky * dilation - padding;
        if (iy < 0 || iy >= input_height) continue;
        for (std::int64_t kx = 0; kx < kw; ++kx) {
          const std::int64_t ix = ox * stride + kx * dilation - padding;
          if (ix < 0 || ix >= input_width) continue;
          const auto wi = static_cast<std::uint64_t>(kx) * w0 +
                          static_cast<std::uint64_t>(ky) * w1 +
                          static_cast<std::uint64_t>(ic) * w2 + static_cast<std::uint64_t>(oc) * w3;
          const auto xi = static_cast<std::uint64_t>(ix) + static_cast<std::uint64_t>(iy) * x1 +
                          static_cast<std::uint64_t>(ic) * x2 +
                          static_cast<std::uint64_t>(batch) * x3;
          sum = fmaf(ConvWeight(weight, weight_bf16, wi), input[xi], sum);
        }
      }
    }
    output[index] = sum + ConvWeight(bias, bias_bf16, static_cast<std::uint64_t>(oc) * b0);
  }
}

__global__ void Conv2dStridedTiledKernel(
    const void* __restrict__ weight, bool weight_bf16, bool w_contig, std::uint64_t w0,
    std::uint64_t w1, std::uint64_t w2, std::uint64_t w3, const float* __restrict__ input,
    std::uint64_t x1, std::uint64_t x2, std::uint64_t x3, const void* __restrict__ bias,
    bool bias_bf16, std::uint64_t b0, float* __restrict__ output, std::int64_t width,
    std::int64_t height, std::int64_t input_width, std::int64_t input_height,
    std::int64_t out_channels, std::int64_t kw, std::int64_t kh, std::int64_t in_channels,
    std::int64_t stride, std::int64_t padding, std::int64_t dilation) {
  constexpr int kBp = 16;
  constexpr int kBc = 64;
  constexpr int kBk = 32;
  __shared__ float s_x[kBp][kBk + 1];
  __shared__ float s_w[kBc][kBk + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int ty = tid >> 4;  // 0..15 (pixel)
  const int tx = tid & 15;  // 0..15 (4 out channels per thread)
  const std::int64_t p0 = static_cast<std::int64_t>(blockIdx.x) * kBp;
  const std::int64_t c0 = static_cast<std::int64_t>(blockIdx.y) * kBc;
  const std::int64_t batch = static_cast<std::int64_t>(blockIdx.z);
  const std::int64_t pixels = width * height;
  const std::int64_t k_plane = kw * kh;
  const std::int64_t k_total = in_channels * k_plane;

  float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  for (std::int64_t k0 = 0; k0 < k_total; k0 += kBk) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256;
      const int p_loc = idx >> 5;
      const int k_loc = idx & 31;
      const std::int64_t p = p0 + p_loc;
      const std::int64_t k = k0 + k_loc;
      float val = 0.0F;
      if (p < pixels && k < k_total) {
        const std::int64_t oy = p / width;
        const std::int64_t ox = p - oy * width;
        const std::int64_t ic = k / k_plane;
        const std::int64_t rem = k - ic * k_plane;
        const std::int64_t ky = rem / kw;
        const std::int64_t kx = rem - ky * kw;
        const std::int64_t iy = oy * stride + ky * dilation - padding;
        const std::int64_t ix = ox * stride + kx * dilation - padding;
        if (iy >= 0 && iy < input_height && ix >= 0 && ix < input_width) {
          const auto xi = static_cast<std::uint64_t>(ix) + static_cast<std::uint64_t>(iy) * x1 +
                          static_cast<std::uint64_t>(ic) * x2 +
                          static_cast<std::uint64_t>(batch) * x3;
          val = input[xi];
        }
      }
      s_x[p_loc][k_loc] = val;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = tid + i * 256;
      const int c_loc = idx >> 5;
      const int k_loc = idx & 31;
      const std::int64_t oc = c0 + c_loc;
      const std::int64_t k = k0 + k_loc;
      float val = 0.0F;
      if (oc < out_channels && k < k_total) {
        std::uint64_t wi = 0;
        if (w_contig) {
          wi = static_cast<std::uint64_t>(oc) * static_cast<std::uint64_t>(k_total) +
               static_cast<std::uint64_t>(k);
        } else {
          const std::int64_t ic = k / k_plane;
          const std::int64_t rem = k - ic * k_plane;
          const std::int64_t ky = rem / kw;
          const std::int64_t kx = rem - ky * kw;
          wi = static_cast<std::uint64_t>(kx) * w0 + static_cast<std::uint64_t>(ky) * w1 +
               static_cast<std::uint64_t>(ic) * w2 + static_cast<std::uint64_t>(oc) * w3;
        }
        val = ConvWeight(weight, weight_bf16, wi);
      }
      s_w[c_loc][k_loc] = val;
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < kBk; ++kk) {
      const float xv = s_x[ty][kk];
      acc[0] = fmaf(xv, s_w[tx + 0][kk], acc[0]);
      acc[1] = fmaf(xv, s_w[tx + 16][kk], acc[1]);
      acc[2] = fmaf(xv, s_w[tx + 32][kk], acc[2]);
      acc[3] = fmaf(xv, s_w[tx + 48][kk], acc[3]);
    }
    __syncthreads();
  }

  const std::int64_t p = p0 + ty;
  if (p < pixels) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const std::int64_t oc = c0 + tx + j * 16;
      if (oc < out_channels) {
        const std::uint64_t out_idx =
            (static_cast<std::uint64_t>(batch) * static_cast<std::uint64_t>(out_channels) +
             static_cast<std::uint64_t>(oc)) *
                static_cast<std::uint64_t>(pixels) +
            static_cast<std::uint64_t>(p);
        output[out_idx] = acc[j] + ConvWeight(bias, bias_bf16, static_cast<std::uint64_t>(oc) * b0);
      }
    }
  }
}

__global__ void ClampF32Vec4Kernel(const float4* src, float4* dst, float lo, float hi,
                                   std::int64_t n4) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += stride) {
    const float4 v = src[i];
    dst[i] = float4{fminf(fmaxf(v.x, lo), hi), fminf(fmaxf(v.y, lo), hi), fminf(fmaxf(v.z, lo), hi),
                    fminf(fmaxf(v.w, lo), hi)};
  }
}

constexpr int kGroupNormMaxPartials = 64;

__device__ __forceinline__ double WarpReduceSumF64(double val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

__global__ void GroupNormStatsKernel(const float* __restrict__ x, double* __restrict__ partials,
                                     std::int64_t group_elems, int k_blocks, bool vec4) {
  const std::int64_t gi = static_cast<std::int64_t>(blockIdx.y);
  const int blk = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const float* grp_x = x + gi * group_elems;
  float sum = 0.0f;
  float sq = 0.0f;
  const std::int64_t stride = static_cast<std::int64_t>(k_blocks) * 256;
  if (vec4) {
    const std::int64_t n4 = group_elems >> 2;
    const auto* grp_x4 = reinterpret_cast<const float4*>(grp_x);
    for (std::int64_t i = static_cast<std::int64_t>(blk) * 256 + tid; i < n4; i += stride) {
      const float4 v = grp_x4[i];
      sum += (v.x + v.y) + (v.z + v.w);
      sq += fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
    }
  } else {
    for (std::int64_t i = static_cast<std::int64_t>(blk) * 256 + tid; i < group_elems;
         i += stride) {
      const float v = grp_x[i];
      sum += v;
      sq = fmaf(v, v, sq);
    }
  }
  double d_sum = WarpReduceSumF64(static_cast<double>(sum));
  double d_sq = WarpReduceSumF64(static_cast<double>(sq));
  __shared__ double s_sum[8];
  __shared__ double s_sq[8];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
    s_sum[warp] = d_sum;
    s_sq[warp] = d_sq;
  }
  __syncthreads();
  if (warp == 0) {
    double ws = (lane < 8) ? s_sum[lane] : 0.0;
    double wq = (lane < 8) ? s_sq[lane] : 0.0;
    ws = WarpReduceSumF64(ws);
    wq = WarpReduceSumF64(wq);
    if (lane == 0) {
      const std::int64_t out_idx = (gi * k_blocks + blk) * 2;
      partials[out_idx] = ws;
      partials[out_idx + 1] = wq;
    }
  }
}

template <bool kSilu>
__global__ void GroupNormApplyKernel(const float* __restrict__ x, const float* __restrict__ weight,
                                     const float* __restrict__ bias,
                                     const double* __restrict__ partials, float* __restrict__ y,
                                     std::int64_t plane, int cpg, int groups, int k_blocks,
                                     int k_apply, float eps, bool vec4) {
  const std::int64_t gi = static_cast<std::int64_t>(blockIdx.y);
  const int blk = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int g = static_cast<int>(gi % groups);

  double d_sum = 0.0;
  double d_sq = 0.0;
  if (tid < k_blocks) {
    const std::int64_t p_idx = (gi * k_blocks + tid) * 2;
    d_sum = partials[p_idx];
    d_sq = partials[p_idx + 1];
  }
  d_sum = WarpReduceSumF64(d_sum);
  d_sq = WarpReduceSumF64(d_sq);
  __shared__ double s_sum[8];
  __shared__ double s_sq[8];
  __shared__ float s_mean;
  __shared__ float s_inv_std;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
    s_sum[warp] = d_sum;
    s_sq[warp] = d_sq;
  }
  __syncthreads();
  if (tid == 0) {
    double total_sum = 0.0;
    double total_sq = 0.0;
    const int active_warps = (k_blocks + 31) >> 5;
    for (int w = 0; w < active_warps; ++w) {
      total_sum += s_sum[w];
      total_sq += s_sq[w];
    }
    const double n = static_cast<double>(plane * static_cast<std::int64_t>(cpg));
    const double mean = total_sum / n;
    const double var = fmax((total_sq / n) - (mean * mean), 0.0);
    s_mean = static_cast<float>(mean);
    s_inv_std = static_cast<float>(1.0 / sqrt(var + static_cast<double>(eps)));
  }
  __syncthreads();

  const float mean = s_mean;
  const float inv_std = s_inv_std;
  const std::int64_t stride = static_cast<std::int64_t>(k_apply) * 256;
  const std::int64_t start = static_cast<std::int64_t>(blk) * 256 + tid;
  for (int ci = 0; ci < cpg; ++ci) {
    const int c = g * cpg + ci;
    const float scale = inv_std * weight[c];
    const float shift = bias[c] - mean * scale;
    const std::int64_t ch_off = (gi * cpg + ci) * plane;
    if (vec4) {
      const std::int64_t n4 = plane >> 2;
      const auto* x4 = reinterpret_cast<const float4*>(x + ch_off);
      auto* y4 = reinterpret_cast<float4*>(y + ch_off);
      for (std::int64_t i = start; i < n4; i += stride) {
        const float4 v = x4[i];
        float a = fmaf(v.x, scale, shift);
        float b = fmaf(v.y, scale, shift);
        float c_v = fmaf(v.z, scale, shift);
        float d = fmaf(v.w, scale, shift);
        if constexpr (kSilu) {
          a /= (1.0f + expf(-a));
          b /= (1.0f + expf(-b));
          c_v /= (1.0f + expf(-c_v));
          d /= (1.0f + expf(-d));
        }
        y4[i] = float4{a, b, c_v, d};
      }
    } else {
      const float* xc = x + ch_off;
      float* yc = y + ch_off;
      for (std::int64_t i = start; i < plane; i += stride) {
        float v = fmaf(xc[i], scale, shift);
        if constexpr (kSilu) {
          v /= (1.0f + expf(-v));
        }
        yc[i] = v;
      }
    }
  }
}

}  // namespace

std::expected<void, KernelFailure> MulMatHadamard(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMulMatHadamard(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    // CheckMulMatHadamard admits only what the transform takes, so it
    // always reports that it ran (fwht.cu:61-101).
    const bool ran = ggml_cuda_op_fwht(context, node->src[1], node);
    if (!ran) {
      ggml_cuda_error("ggml_cuda_op_fwht", __func__, __FILE__, __LINE__,
                      "the Hadamard transform refused a node its check admitted");
    }
  });
}

std::expected<void, KernelFailure> Unary(LaunchContext& launch, ggml_tensor* node) {
  auto checked = CheckUnary(node);
  return RunChecked(launch, node, checked, checked ? UnaryLauncher(node) : nullptr);
}

// GGML's direct kernel alone (patch 0033): F32 arithmetic, no pool draw.
// Its launcher, ggml_cuda_op_conv2d, stages F16 operands for an implicit
// GEMM where tensor-core MMA exists, which is no F32 convolution (RE-119).
std::expected<void, KernelFailure> Conv2dF32(LaunchContext& launch, ggml_tensor* node) {
  return RunChecked(launch, node, CheckConv2dF32(node), &ggml_cuda_op_conv2d_direct);
}
std::expected<void, KernelFailure> Conv2dStrided(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckConv2dStrided(node); !checked) return checked;
  const ggml_tensor* w = node->src[0];
  const ggml_tensor* x = node->src[1];
  const ggml_tensor* b = node->src[2];
  return launch.Run(base::Bytes(0), [node, w, x, b](ggml_backend_cuda_context& context) {
    const std::int64_t pixels = node->ne[0] * node->ne[1];
    const std::int64_t out_channels = node->ne[2];
    const std::int64_t images = node->ne[3];
    const std::int64_t k_total = w->ne[0] * w->ne[1] * w->ne[2];
    const std::uint64_t w0 = w->nb[0] / ggml_type_size(w->type);
    const std::uint64_t w1 = w->nb[1] / ggml_type_size(w->type);
    const std::uint64_t w2 = w->nb[2] / ggml_type_size(w->type);
    const std::uint64_t w3 = w->nb[3] / ggml_type_size(w->type);
    const bool w_contig = w0 == 1 && w1 == static_cast<std::uint64_t>(w->ne[0]) &&
                          w2 == static_cast<std::uint64_t>(w->ne[0] * w->ne[1]) &&
                          w3 == static_cast<std::uint64_t>(k_total);
    if (pixels >= 16 && out_channels >= 16 && k_total >= 16) {
      const dim3 grid(static_cast<unsigned>((pixels + 15) / 16),
                      static_cast<unsigned>((out_channels + 63) / 64),
                      static_cast<unsigned>(images));
      Conv2dStridedTiledKernel<<<grid, 256, 0, context.stream()>>>(
          w->data, w->type == GGML_TYPE_BF16, w_contig, w0, w1, w2, w3,
          static_cast<const float*>(x->data), x->nb[1] / sizeof(float), x->nb[2] / sizeof(float),
          x->nb[3] / sizeof(float), b->data, b->type == GGML_TYPE_BF16,
          b->nb[0] / ggml_type_size(b->type), static_cast<float*>(node->data), node->ne[0],
          node->ne[1], x->ne[0], x->ne[1], out_channels, w->ne[0], w->ne[1], w->ne[2],
          LlmpOpInt(node, 0), LlmpOpInt(node, 1), LlmpOpInt(node, 2));
    } else {
      const std::uint64_t total = static_cast<std::uint64_t>(pixels) *
                                  static_cast<std::uint64_t>(out_channels) *
                                  static_cast<std::uint64_t>(images);
      const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
      Conv2dStridedKernel<<<blocks, 256, 0, context.stream()>>>(
          w->data, w->type == GGML_TYPE_BF16, w0, w1, w2, w3, static_cast<const float*>(x->data),
          x->nb[1] / sizeof(float), x->nb[2] / sizeof(float), x->nb[3] / sizeof(float), b->data,
          b->type == GGML_TYPE_BF16, b->nb[0] / ggml_type_size(b->type),
          static_cast<float*>(node->data), node->ne[0], node->ne[1], x->ne[0], x->ne[1],
          out_channels, images, w->ne[0], w->ne[1], w->ne[2], LlmpOpInt(node, 0),
          LlmpOpInt(node, 1), LlmpOpInt(node, 2), total);
    }
    CUDA_CHECK(cudaGetLastError());
  });
}
std::expected<void, KernelFailure> UpsampleNearest(LaunchContext& launch, ggml_tensor* node) {
  return RunChecked(launch, node, CheckUpsampleNearest(node), &ggml_cuda_op_upscale);
}
std::expected<void, KernelFailure> Pad(LaunchContext& launch, ggml_tensor* node) {
  return RunChecked(launch, node, CheckPad(node), &ggml_cuda_op_pad);
}
std::expected<void, KernelFailure> PadReflect1d(LaunchContext& launch, ggml_tensor* node) {
  return RunChecked(launch, node, CheckPadReflect1d(node), &ggml_cuda_op_pad_reflect_1d);
}

std::expected<void, KernelFailure> Scale(LaunchContext& launch, ggml_tensor* node) {
  return RunChecked(launch, node, CheckScale(node), &ggml_cuda_op_scale);
}

std::expected<void, KernelFailure> Clamp(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckClamp(node); !checked) return checked;
  const ggml_tensor* src = node->src[0];
  const std::int64_t elems = ggml_nelements(node);
  if (src != nullptr && elems > 0 && src->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
      ggml_is_contiguous(src) && ggml_is_contiguous(node) && (elems & 3) == 0 &&
      (reinterpret_cast<std::uintptr_t>(src->data) & 15U) == 0 &&
      (reinterpret_cast<std::uintptr_t>(node->data) & 15U) == 0) {
    float lo = 0.0F;
    float hi = 0.0F;
    std::memcpy(&lo, node->op_params, sizeof(float));
    std::memcpy(&hi, node->op_params + 1, sizeof(float));
    return launch.Run(base::Bytes(0), [src, node, lo, hi, elems](ggml_backend_cuda_context& ctx) {
      const std::int64_t n4 = elems / 4;
      const unsigned blocks =
          static_cast<unsigned>(std::min<std::int64_t>((n4 + 255) / 256, 65535));
      ClampF32Vec4Kernel<<<blocks, 256, 0, ctx.stream()>>>(
          reinterpret_cast<const float4*>(src->data), reinterpret_cast<float4*>(node->data), lo, hi,
          n4);
      CUDA_CHECK(cudaGetLastError());
    });
  }
  return RunChecked(launch, node, std::expected<void, KernelFailure>{}, &ggml_cuda_op_clamp);
}

std::expected<void, KernelFailure> Fill(LaunchContext& launch, ggml_tensor* node) {
  return RunChecked(launch, node, CheckFill(node), &ggml_cuda_op_fill);
}

std::expected<void, KernelFailure> Repeat(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckRepeat(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    ggml_tensor dst = *node;
    ggml_tensor s0 = *node->src[0];
    dst.src[0] = &s0;
    while ((dst.ne[1] > 1 || dst.ne[2] > 1 || dst.ne[3] > 1) && CanShiftLeft(dst) &&
           CanShiftLeft(s0)) {
      ShiftLeftOne(dst);
      ShiftLeftOne(s0);
    }
    ggml_cuda_op_repeat(context, &dst);
  });
}

std::expected<void, KernelFailure> Sub(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckBinary(node, GGML_OP_SUB); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    ggml_tensor dst = *node;
    ggml_tensor s0 = *node->src[0];
    ggml_tensor s1 = *node->src[1];
    ShiftBinaryLeft(dst, s0, s1);
    ggml_cuda_op_sub(context, &dst);
  });
}

std::expected<void, KernelFailure> Div(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckBinary(node, GGML_OP_DIV); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    ggml_tensor dst = *node;
    ggml_tensor s0 = *node->src[0];
    ggml_tensor s1 = *node->src[1];
    ShiftBinaryLeft(dst, s0, s1);
    ggml_cuda_op_div(context, &dst);
  });
}

std::expected<void, KernelFailure> Concat(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckConcat(node); !checked) {
    return checked;
  }
  if (IsInPlaceContiguousDim1Concat(node)) {
    return {};
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    ggml_tensor dst = *node;
    ggml_tensor s0 = *node->src[0];
    ggml_tensor s1 = *node->src[1];
    dst.src[0] = &s0;
    dst.src[1] = &s1;
    while (dst.op_params[0] > 0 && (dst.ne[1] > 1 || dst.ne[2] > 1 || dst.ne[3] > 1) &&
           CanShiftLeft(dst) && CanShiftLeft(s0) && CanShiftLeft(s1)) {
      ShiftLeftOne(dst);
      ShiftLeftOne(s0);
      ShiftLeftOne(s1);
      --dst.op_params[0];
    }
    ggml_cuda_op_concat(context, &dst);
  });
}

std::expected<void, KernelFailure> SumRows(LaunchContext& launch, ggml_tensor* node) {
  return RunChecked(launch, node, CheckSumRows(node), &ggml_cuda_op_sum_rows);
}

std::expected<void, KernelFailure> SwiGluClamp(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSwiGluClamp(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    if (node->src[1] != nullptr) {
      ggml_tensor dst = *node;
      ggml_tensor s0 = *node->src[0];
      ggml_tensor s1 = *node->src[1];
      ShiftBinaryLeft(dst, s0, s1);
      ggml_cuda_op_swiglu_clamp(context, &dst);
      return;
    }
    ggml_cuda_op_swiglu_clamp(context, node);
  });
}

std::expected<void, KernelFailure> AddId(LaunchContext& launch, ggml_tensor* node) {
  return RunChecked(launch, node, CheckAddId(node), &ggml_cuda_op_add_id);
}

std::expected<void, KernelFailure> SwiGluOai(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSwiGluOai(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    if (node->src[1] != nullptr) {
      ggml_tensor dst = *node;
      ggml_tensor s0 = *node->src[0];
      ggml_tensor s1 = *node->src[1];
      ShiftBinaryLeft(dst, s0, s1);
      ggml_cuda_op_swiglu_oai(context, &dst);
      return;
    }
    ggml_cuda_op_swiglu_oai(context, node);
  });
}

// ops.cu's (compiled without -use_fast_math): the unrounded-YaRN rotation
// every rope node and rope-store share.
void LaunchUnroundedYarnRope(cudaStream_t stream, const ggml_tensor* rope, ggml_tensor* set_rows);
void LaunchScaledRopeF16Exact(cudaStream_t stream, const ggml_tensor* rope);
void LaunchScaledNormRopeExact(cudaStream_t stream, const ggml_tensor* norm, const ggml_tensor* mul,
                               ggml_tensor* rope);
void LaunchScaledNormRopeExactF16(cudaStream_t stream, const ggml_tensor* norm,
                                  const ggml_tensor* mul, ggml_tensor* rope);

std::expected<void, KernelFailure> RopeExt(LaunchContext& launch, ggml_tensor* node) {
  auto checked = CheckRopeExt(node);
  if (!checked) return checked;
  const bool single = node->op_params[2] == 0 || node->op_params[2] == GGML_ROPE_TYPE_NEOX;
  if (single && IsScaledRope(node)) {
    return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
      if (IsUnroundedYarnRope(node) || IsLlama4QueryScaleRope(node)) {
        LaunchUnroundedYarnRope(context.stream(), node, nullptr);
      } else {
        LaunchScaledRope(context.stream(), node, nullptr);
      }
      CUDA_CHECK(cudaGetLastError());
    });
  }
  return RunChecked(
      launch, node, checked,
      checked && node->op == GGML_OP_ROPE_BACK ? &ggml_cuda_op_rope_back : &ggml_cuda_op_rope);
}

std::expected<void, KernelFailure> RopeScaledF16(LaunchContext& launch, ggml_tensor* rope) {
  if (auto checked = CheckRopeScaledF16(rope); !checked) return checked;
  return launch.Run(base::Bytes(0), [rope](ggml_backend_cuda_context& context) {
    LaunchScaledRopeF16Exact(context.stream(), rope);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RmsNormMulRopeScaled(LaunchContext& launch, ggml_tensor* norm,
                                                        ggml_tensor* mul, ggml_tensor* rope) {
  if (auto checked = CheckRmsNormMulRopeScaled(norm, mul, rope); !checked) return checked;
  return launch.Run(base::Bytes(0), [norm, mul, rope](ggml_backend_cuda_context& context) {
    LaunchScaledNormRopeExact(context.stream(), norm, mul, rope);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RmsNormMulRopeScaledF16(LaunchContext& launch, ggml_tensor* norm,
                                                           ggml_tensor* mul, ggml_tensor* rope) {
  if (auto checked = CheckRmsNormMulRopeScaledF16(norm, mul, rope); !checked) return checked;
  return launch.Run(base::Bytes(0), [norm, mul, rope](ggml_backend_cuda_context& context) {
    LaunchScaledNormRopeExactF16(context.stream(), norm, mul, rope);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> GetRowsExt(LaunchContext& launch, ggml_tensor* node) {
  return RunChecked(launch, node, CheckGetRowsExt(node), &ggml_cuda_op_get_rows);
}

std::expected<void, KernelFailure> SetRowsExt(LaunchContext& launch, ggml_tensor* node) {
  return RunChecked(launch, node, CheckSetRowsExt(node), &ggml_cuda_op_set_rows);
}

std::expected<void, KernelFailure> RmsNormMulRope3d(LaunchContext& launch, const ggml_tensor* x_in,
                                                    const ggml_tensor* weight, float eps,
                                                    std::span<const ggml_tensor* const> pos_views,
                                                    std::span<const int> axis_dims, float freq_base,
                                                    bool neox, ggml_tensor* dst, bool transpose_out,
                                                    bool x_is_bf16, bool dst_is_f16,
                                                    int padded_rows, bool dst_is_bf16) {
  const int dim = static_cast<int>(x_in->ne[0]);
  const int heads = static_cast<int>(x_in->ne[1]);
  const int rows = static_cast<int>(x_in->ne[2]);
  const int out_rows = padded_rows > rows ? padded_rows : rows;
  const bool weight_is_bf16 = (weight->type == GGML_TYPE_BF16);
  const auto* p0 = static_cast<const std::int32_t*>(pos_views[0]->data);
  const auto* p1 = pos_views.size() > 1 ? static_cast<const std::int32_t*>(pos_views[1]->data) : p0;
  const auto* p2 = pos_views.size() > 2 ? static_cast<const std::int32_t*>(pos_views[2]->data) : p0;
  const int d0 = axis_dims[0];
  const int d1 = axis_dims.size() > 1 ? axis_dims[1] : 0;
  const int d2 = axis_dims.size() > 2 ? axis_dims[2] : 0;
  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& ctx) {
    void* out_ptr = dst->data;
    const dim3 block(32, 8, 1);
    const dim3 grid(static_cast<unsigned>(out_rows), 1, 1);
    RmsNormMulRope3dKernel<<<grid, block, 0, ctx.stream()>>>(
        x_in->data, x_is_bf16, weight->data, weight_is_bf16, eps, p0, p1, p2, d0, d1, d2, freq_base,
        neox, out_ptr, dst_is_f16, dim, heads, rows, out_rows, transpose_out, dst_is_bf16);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> SpatialChannelNormF32(LaunchContext& launch,
                                                         const ggml_tensor* x_whc,
                                                         const ggml_tensor* gamma,
                                                         ggml_tensor* dst_whc, float eps,
                                                         float scale, bool silu) {
  const std::int64_t pixels = x_whc->ne[0] * x_whc->ne[1];
  const int channels = static_cast<int>(x_whc->ne[2]);
  const float eps_sq = eps * eps;
  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& ctx) {
    const auto* x = static_cast<const float*>(x_whc->data);
    const auto* g = static_cast<const float*>(gamma->data);
    auto* dst = static_cast<float*>(dst_whc->data);
    // Up to 1024 channels, the tiled kernel: one read of the input (8 warps
    // a tile to 512, 16 above).
    const unsigned tiles = static_cast<unsigned>((pixels + 31) / 32);
    const int per_lane = (channels + 7) / 8;
    const auto launch_tiled = per_lane <= 8     ? &LaunchChannelNormTiled<8, 8>
                              : per_lane <= 16  ? &LaunchChannelNormTiled<8, 16>
                              : per_lane <= 32  ? &LaunchChannelNormTiled<8, 32>
                              : per_lane <= 48  ? &LaunchChannelNormTiled<8, 48>
                              : per_lane <= 64  ? &LaunchChannelNormTiled<8, 64>
                              : per_lane <= 96  ? &LaunchChannelNormTiled<16, 48>
                              : per_lane <= 128 ? &LaunchChannelNormTiled<16, 64>
                                                : nullptr;
    if (launch_tiled != nullptr) {
      launch_tiled(silu, tiles, ctx.stream(), x, g, dst, channels, pixels, eps_sq, scale);
    } else {
      const unsigned blocks = static_cast<unsigned>((pixels + 255) / 256);
      if (silu) {
        SpatialChannelNormF32Kernel<true>
            <<<blocks, 256, 0, ctx.stream()>>>(x, g, dst, channels, pixels, eps_sq, scale);
      } else {
        SpatialChannelNormF32Kernel<false>
            <<<blocks, 256, 0, ctx.stream()>>>(x, g, dst, channels, pixels, eps_sq, scale);
      }
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunSpatialChannelNorm(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSpatialChannelNorm(node); !checked) return checked;
  return SpatialChannelNormF32(launch, node->src[0], node->src[1], node, LlmpOpFloat(node, 0),
                               LlmpOpFloat(node, 1), LlmpOpInt(node, 2) != 0);
}

std::expected<std::uint64_t, KernelFailure> PlanGroupNorm(const LaunchContext&,
                                                          const ggml_tensor* node) {
  if (auto checked = CheckGroupNorm(node); !checked) return std::unexpected(checked.error());
  const std::uint64_t groups = static_cast<std::uint64_t>(LlmpOpInt(node, 0));
  const std::uint64_t gn = groups * static_cast<std::uint64_t>(node->ne[3]);
  const std::uint64_t raw = gn * kGroupNormMaxPartials * 2ULL * sizeof(double);
  return (raw + 255ULL) & ~std::uint64_t{255};
}

std::expected<void, KernelFailure> RunGroupNorm(LaunchContext& launch, ggml_tensor* node) {
  auto scratch_exp = PlanGroupNorm(launch, node);
  if (!scratch_exp) return std::unexpected(scratch_exp.error());
  const std::uint64_t scratch = *scratch_exp;
  const auto workspace = launch.workspace();
  if (workspace.size.value() < scratch) {
    return Rejected("group norm partials exceed lent workspace");
  }
  for (const ggml_tensor* t : {node, node->src[0], node->src[1], node->src[2]}) {
    if (auto clear = CheckClearOf(t, workspace.base, workspace.size.value()); !clear) {
      return clear;
    }
  }
  const int groups = LlmpOpInt(node, 0);
  const float eps = LlmpOpFloat(node, 1);
  const bool silu = LlmpOpInt(node, 2) != 0;
  const std::int64_t plane = node->ne[0] * node->ne[1];
  const int cpg = static_cast<int>(node->ne[2] / groups);
  const std::int64_t group_elems = plane * cpg;
  const std::uint64_t gn =
      static_cast<std::uint64_t>(groups) * static_cast<std::uint64_t>(node->ne[3]);
  constexpr std::int64_t kStatsElemsPerBlock = 4096;
  constexpr std::int64_t kApplyElemsPerBlock = 1024;
  const int k_blocks = static_cast<int>(std::clamp<std::int64_t>(
      (group_elems + kStatsElemsPerBlock - 1) / kStatsElemsPerBlock, 1, kGroupNormMaxPartials));
  const int k_apply = static_cast<int>(std::clamp<std::int64_t>(
      (plane + kApplyElemsPerBlock - 1) / kApplyElemsPerBlock, 1, kGroupNormMaxPartials));
  const bool aligned = Aligned16({node->src[0]->data, node->data});
  const bool vec4_stats = aligned && (group_elems & 3) == 0;
  const bool vec4_apply = aligned && (plane & 3) == 0;
  return launch.Run(base::Bytes(scratch), [=](ggml_backend_cuda_context& ctx) {
    ggml_cuda_pool_alloc<std::byte> pool_scratch(ctx.pool(), static_cast<std::size_t>(scratch));
    base::Check(reinterpret_cast<std::uintptr_t>(pool_scratch.get()) == workspace.base,
                "group norm scratch must start at its checked pool base");
    auto* partials = reinterpret_cast<double*>(pool_scratch.get());
    const auto* x = static_cast<const float*>(node->src[0]->data);
    const auto* w = static_cast<const float*>(node->src[1]->data);
    const auto* b = static_cast<const float*>(node->src[2]->data);
    auto* y = static_cast<float*>(node->data);
    GroupNormStatsKernel<<<dim3(static_cast<unsigned>(k_blocks), static_cast<unsigned>(gn)), 256, 0,
                           ctx.stream()>>>(x, partials, group_elems, k_blocks, vec4_stats);
    CUDA_CHECK(cudaGetLastError());
    if (silu) {
      GroupNormApplyKernel<true><<<dim3(static_cast<unsigned>(k_apply), static_cast<unsigned>(gn)),
                                   256, 0, ctx.stream()>>>(x, w, b, partials, y, plane, cpg, groups,
                                                           k_blocks, k_apply, eps, vec4_apply);
    } else {
      GroupNormApplyKernel<false><<<dim3(static_cast<unsigned>(k_apply), static_cast<unsigned>(gn)),
                                    256, 0, ctx.stream()>>>(
          x, w, b, partials, y, plane, cpg, groups, k_blocks, k_apply, eps, vec4_apply);
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunLayerNormModulateSplit(LaunchContext& launch,
                                                             ggml_tensor* node) {
  if (auto checked = CheckLayerNormModulateSplit(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* x = node->src[0];
    const auto* a = static_cast<const float*>(node->src[1]->data);
    const auto* b = static_cast<const float*>(node->src[2]->data);
    // Rows [C, R] or each image's of [C, R, N] (CheckLayerNormModulateSplit).
    const int cols = static_cast<int>(x->ne[0]);
    const int period = static_cast<int>(x->ne[1]);
    const int rows = static_cast<int>(x->ne[1] * x->ne[2]);
    const int split = LlmpOpInt(node, 1);
    const float eps = LlmpOpFloat(node, 0);
    const bool bf16 = node->type == GGML_TYPE_BF16;
    float* dst_f32 = bf16 ? nullptr : static_cast<float*>(node->data);
    auto* dst_bf16 = bf16 ? static_cast<nv_bfloat16*>(node->data) : nullptr;
    // The 4096-wide kernel's vector loads and stores where aligned.
    if (cols == kModulateRowWidth && Aligned16({x->data, a, b}) &&
        reinterpret_cast<std::uintptr_t>(node->data) % (bf16 ? 8 : 16) == 0) {
      LayerNormModulateRows4096Kernel<false>
          <<<static_cast<unsigned>(rows), 256, 0, context.stream()>>>(
              x->data, nullptr, a, b, split, dst_f32, dst_bf16, rows, eps, period);
    } else {
      const std::size_t smem = cols <= 8192 ? static_cast<std::size_t>(cols) * sizeof(float) : 0U;
      LayerNormModulateRowsKernel<<<static_cast<unsigned>(rows), 256, smem, context.stream()>>>(
          static_cast<const float*>(x->data), nullptr, a, b, split, dst_f32, dst_bf16, cols, rows,
          eps, period);
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunLnModShift(LaunchContext& launch, ggml_tensor* ln,
                                                 ggml_tensor* shift_add, ggml_tensor* bf16) {
  if (auto checked = CheckLnModShift(ln, shift_add, bf16); !checked) return checked;
  return launch.Run(base::Bytes(0), [ln, shift_add, bf16](ggml_backend_cuda_context& context) {
    auto unwrap = [](const ggml_tensor* t) {
      while (t != nullptr && t->op == GGML_OP_RESHAPE && t->view_offs == 0 &&
             t->view_src != nullptr)
        t = t->view_src;
      return t;
    };
    const ggml_tensor* x = ln->src[0];
    const auto* a = static_cast<const float*>(ln->src[1]->data);
    const auto* b = static_cast<const float*>(ln->src[2]->data);
    const ggml_tensor* shift =
        (unwrap(shift_add->src[0]) == ln) ? shift_add->src[1] : shift_add->src[0];
    const std::size_t shift_row_stride = ggml_nelements(shift) == ggml_nelements(x)
                                             ? static_cast<std::size_t>(kModulateRowWidth)
                                             : 0U;
    const int period = static_cast<int>(x->ne[1]);
    const int rows = static_cast<int>(x->ne[1] * x->ne[2]);
    const int split = LlmpOpInt(ln, 1);
    const float eps = LlmpOpFloat(ln, 0);
    float* dst_f32 = bf16 == nullptr ? static_cast<float*>(shift_add->data) : nullptr;
    auto* dst_bf16 = bf16 != nullptr ? static_cast<nv_bfloat16*>(bf16->data) : nullptr;
    LayerNormModulateShiftRows4096Kernel<<<static_cast<unsigned>(rows), 256, 0, context.stream()>>>(
        static_cast<const float*>(x->data), a, b, split, static_cast<const float*>(shift->data),
        shift_row_stride, dst_f32, dst_bf16, rows, eps, period);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunMulAddLnModShift(LaunchContext& launch, ggml_tensor* mul,
                                                       ggml_tensor* res_add, ggml_tensor* ln,
                                                       ggml_tensor* shift_add, ggml_tensor* bf16) {
  if (auto checked = CheckMulAddLnModShift(mul, res_add, ln, shift_add, bf16); !checked)
    return checked;
  return launch.Run(base::Bytes(0), [mul, res_add, ln, shift_add,
                                     bf16](ggml_backend_cuda_context& context) {
    auto unwrap = [](const ggml_tensor* t) {
      while (t != nullptr && t->op == GGML_OP_RESHAPE && t->view_offs == 0 &&
             t->view_src != nullptr)
        t = t->view_src;
      return t;
    };
    const ggml_tensor* carry = res_add->src[0] == mul ? res_add->src[1] : res_add->src[0];
    const ggml_tensor* x = ln->src[0];
    const auto* ma = static_cast<const float*>(ln->src[1]->data);
    const auto* mb = static_cast<const float*>(ln->src[2]->data);
    const ggml_tensor* shift =
        (unwrap(shift_add->src[0]) == ln) ? shift_add->src[1] : shift_add->src[0];
    const std::size_t shift_row_stride = ggml_nelements(shift) == ggml_nelements(x)
                                             ? static_cast<std::size_t>(kModulateRowWidth)
                                             : 0U;
    const int period = static_cast<int>(x->ne[1]);
    const int rows = static_cast<int>(x->ne[1] * x->ne[2]);
    const int split = LlmpOpInt(ln, 1);
    const float eps = LlmpOpFloat(ln, 0);
    float* dst_f32 = bf16 == nullptr ? static_cast<float*>(shift_add->data) : nullptr;
    auto* dst_bf16 = bf16 != nullptr ? static_cast<nv_bfloat16*>(bf16->data) : nullptr;
    MulAddLayerNormModulateShiftRows4096Kernel<<<static_cast<unsigned>(rows), 256, 0,
                                                 context.stream()>>>(
        static_cast<const float*>(mul->src[0]->data), static_cast<const float*>(mul->src[1]->data),
        static_cast<const float*>(carry->data), static_cast<float*>(res_add->data), ma, mb, split,
        static_cast<const float*>(shift->data), shift_row_stride, dst_f32, dst_bf16, rows, eps,
        period);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunGatedResidualSplit(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGatedResidualSplit(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* carry = node->src[0];
    const ggml_tensor* branch = node->src[1];
    const auto* a = static_cast<const float*>(node->src[2]->data);
    const auto* b = static_cast<const float*>(node->src[3]->data);
    const std::int64_t n = ggml_nelements(node);
    const int cols = static_cast<int>(carry->ne[0]);
    const int period = static_cast<int>(carry->ne[1]);
    const int split = LlmpOpInt(node, 1);
    const auto blocks = static_cast<unsigned>((n + 255) / 256);
    const auto launch_with = [&]<bool kBranch, bool kCarry>() {
      GatedResidualSplitKernel<kBranch, kCarry><<<blocks, 256, 0, context.stream()>>>(
          carry->data, branch->data, a, b, split, static_cast<float*>(node->data), cols, n, period);
    };
    const bool branch_bf16 = branch->type == GGML_TYPE_BF16;
    const bool carry_bf16 = carry->type == GGML_TYPE_BF16;
    if (branch_bf16 && carry_bf16) {
      launch_with.template operator()<true, true>();
    } else if (branch_bf16) {
      launch_with.template operator()<true, false>();
    } else if (carry_bf16) {
      launch_with.template operator()<false, true>();
    } else {
      launch_with.template operator()<false, false>();
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunGatedResidualModulateSplit(LaunchContext& launch,
                                                                 ggml_tensor* residual,
                                                                 ggml_tensor* modulated) {
  if (auto checked = CheckGatedResidualModulateSplit(residual, modulated); !checked) return checked;
  return launch.Run(base::Bytes(0), [residual, modulated](ggml_backend_cuda_context& context) {
    const ggml_tensor* carry = residual->src[0];
    const ggml_tensor* branch = residual->src[1];
    const auto* ga = static_cast<const float*>(residual->src[2]->data);
    const auto* gb = static_cast<const float*>(residual->src[3]->data);
    const auto* ma = static_cast<const float*>(modulated->src[1]->data);
    const auto* mb = static_cast<const float*>(modulated->src[2]->data);
    const int cols = static_cast<int>(carry->ne[0]);
    const int period = static_cast<int>(carry->ne[1]);
    const int rows = static_cast<int>(carry->ne[1] * carry->ne[2]);
    const int split = LlmpOpInt(residual, 1);
    const float eps = LlmpOpFloat(modulated, 0);
    const bool bf16 = modulated->type == GGML_TYPE_BF16;
    float* dst_f32 = bf16 ? nullptr : static_cast<float*>(modulated->data);
    auto* dst_bf16 = bf16 ? static_cast<nv_bfloat16*>(modulated->data) : nullptr;
    const bool branch_bf16 = branch->type == GGML_TYPE_BF16;
    const bool carry_bf16 = carry->type == GGML_TYPE_BF16;
    const bool out_bf16 = residual->type == GGML_TYPE_BF16;
    const auto grid = static_cast<unsigned>(rows);
    // The 4096-wide kernel's vector loads and stores where aligned.
    const auto aligned = [](const void* p, bool half) {
      return reinterpret_cast<std::uintptr_t>(p) % (half ? 8 : 16) == 0;
    };
    const bool wide = cols == kModulateRowWidth && Aligned16({ga, gb, ma, mb}) &&
                      aligned(carry->data, carry_bf16) && aligned(branch->data, branch_bf16) &&
                      aligned(residual->data, out_bf16) && aligned(modulated->data, bf16);
    const std::size_t smem = cols <= 8192 ? static_cast<std::size_t>(cols) * sizeof(float) : 0U;
    const auto run = [&]<bool kBranch, bool kCarry, bool kOut>() {
      if (wide) {
        GatedResidualLayerNormModulateRows4096Kernel<kBranch, kCarry, kOut>
            <<<grid, 256, 0, context.stream()>>>(carry->data, branch->data, nullptr, ga, gb, split,
                                                 residual->data, nullptr, ma, mb, split, dst_f32,
                                                 dst_bf16, rows, eps, period);
      } else {
        GatedResidualLayerNormModulateRowsKernel<kBranch, kCarry, kOut>
            <<<grid, 256, smem, context.stream()>>>(carry->data, branch->data, nullptr, ga, gb,
                                                    split, residual->data, nullptr, ma, mb, split,
                                                    dst_f32, dst_bf16, cols, rows, eps, period);
      }
    };
    const auto with_out = [&]<bool kBranch, bool kCarry>() {
      if (out_bf16) {
        run.template operator()<kBranch, kCarry, true>();
      } else {
        run.template operator()<kBranch, kCarry, false>();
      }
    };
    const auto with_carry = [&]<bool kBranch>() {
      if (carry_bf16) {
        with_out.template operator()<kBranch, true>();
      } else {
        with_out.template operator()<kBranch, false>();
      }
    };
    if (branch_bf16) {
      with_carry.template operator()<true>();
    } else {
      with_carry.template operator()<false>();
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunDupUpAdd(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckDupUpAdd(node); !checked) return checked;
  const ggml_tensor* x = node->src[0];
  const ggml_tensor* sc = node->src[1];
  const int ft = LlmpOpInt(node, 0);
  const auto repeats = static_cast<int>(x->ne[2] * ft * 4 / sc->ne[2]);
  return DupUpAddF32(launch, x, sc, node, ft, repeats);
}

std::expected<std::uint64_t, KernelFailure> PlanConv1x1(const LaunchContext&,
                                                        const ggml_tensor* node) {
  if (auto checked = CheckConv1x1(node); !checked) return std::unexpected(checked.error());
  if (node->src[0]->type != GGML_TYPE_BF16) return std::uint64_t{0};
  const std::uint64_t raw = static_cast<std::uint64_t>(node->src[0]->ne[2]) *
                            static_cast<std::uint64_t>(node->src[0]->ne[3]) * sizeof(float);
  return (raw + 255ULL) & ~std::uint64_t{255};
}

std::expected<void, KernelFailure> RunConv1x1(LaunchContext& launch, ggml_tensor* node) {
  auto scratch_exp = PlanConv1x1(launch, node);
  if (!scratch_exp) return std::unexpected(scratch_exp.error());
  const std::uint64_t scratch = *scratch_exp;
  if (launch.cublas() == nullptr) return Rejected("the launch context lends no cuBLAS handle");
  // cuBLAS writes its workspace while it reads the operands.
  const auto lt = launch.cublas()->workspace();
  const auto workspace = launch.workspace();
  if (scratch > 0 && workspace.size.value() < scratch)
    return Rejected("conv1x1 BF16 weight widen exceeds lent workspace");
  for (const ggml_tensor* t : {node, node->src[0], node->src[1], node->src[2]}) {
    if (auto clear = CheckClearOf(t, lt.base, lt.size.value()); !clear) return clear;
    if (scratch > 0) {
      if (auto clear = CheckClearOf(t, workspace.base, workspace.size.value()); !clear)
        return clear;
    }
  }
  if (scratch > 0 && lt.size.value() != 0 && workspace.base < lt.base + lt.size.value() &&
      lt.base < workspace.base + workspace.size.value()) {
    return Rejected("conv1x1 scratch overlaps cuBLAS workspace");
  }
  return launch.Run(base::Bytes(scratch), [node, scratch,
                                           workspace](ggml_backend_cuda_context& context) {
    const ggml_tensor* w = node->src[0];
    const ggml_tensor* x = node->src[1];
    const int pixels = static_cast<int>(x->ne[0] * x->ne[1]);
    const int in_c = static_cast<int>(x->ne[2]);
    const int out_c = static_cast<int>(node->ne[2]);
    const void* w_f32 = w->data;
    ggml_cuda_pool_alloc<std::byte> pool_scratch;
    if (scratch > 0) {
      pool_scratch.alloc(context.pool(), static_cast<std::size_t>(scratch));
      base::Check(reinterpret_cast<std::uintptr_t>(pool_scratch.get()) == workspace.base,
                  "conv1x1 scratch must start at its checked pool base");
      const std::int64_t nw = static_cast<std::int64_t>(in_c) * out_c;
      const auto w_blocks = static_cast<unsigned>(std::min<std::int64_t>((nw + 255) / 256, 65535));
      WidenBf16ToF32Kernel<<<w_blocks, 256, 0, context.stream()>>>(
          static_cast<const nv_bfloat16*>(w->data), reinterpret_cast<float*>(pool_scratch.get()),
          nw);
      CUDA_CHECK(cudaGetLastError());
      w_f32 = pool_scratch.get();
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasComputeType_t compute =
        w->type == GGML_TYPE_BF16 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    // [P, Ci] (pixels contiguous) times [Ci, Co] into [P, Co], column-major.
    CUBLAS_CHECK(cublasGemmEx(context.cublas_handle(), CUBLAS_OP_N, CUBLAS_OP_N, pixels, out_c,
                              in_c, &alpha, x->data, CUDA_R_32F, pixels, w_f32, CUDA_R_32F, in_c,
                              &beta, node->data, CUDA_R_32F, pixels, compute, CUBLAS_GEMM_DEFAULT));
    const std::int64_t total = static_cast<std::int64_t>(pixels) * out_c;
    AddBiasWhcF32Kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, context.stream()>>>(
        static_cast<float*>(node->data), node->src[2]->data, node->src[2]->type == GGML_TYPE_BF16,
        pixels, out_c);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunRopeTable(LaunchContext& launch, ggml_tensor* node) {
  const auto args = CheckRopeTable(node);
  if (!args) return std::unexpected(args.error());
  return launch.Run(base::Bytes(0), [node, a = *args](ggml_backend_cuda_context& ctx) {
    const auto* p0 = static_cast<const std::int32_t*>(a.positions[0]->data);
    const auto* p1 = a.sections > 1 ? static_cast<const std::int32_t*>(a.positions[1]->data) : p0;
    const auto* p2 = a.sections > 2 ? static_cast<const std::int32_t*>(a.positions[2]->data) : p0;
    const int dim = static_cast<int>(node->ne[1] * 2);
    RopeTableKernel<<<static_cast<unsigned>(node->ne[2]), 128, 0, ctx.stream()>>>(
        p0, p1, p2, a.dims[0], a.sections > 1 ? a.dims[1] : 0, a.sections > 2 ? a.dims[2] : 0,
        a.base, dim, static_cast<float*>(node->data));
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> RunSwiGluBf16(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSwiGluBf16(node); !checked) return checked;
  return SwiGluToBf16(launch, node->src[0], node->src[1], node->src[0]->type == GGML_TYPE_BF16,
                      node->data);
}

std::expected<void, KernelFailure> RunGeGluBf16(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGeGluBf16(node); !checked) return checked;
  return GeGluToBf16(launch, node->src[0], node->src[1], node->src[0]->type == GGML_TYPE_BF16,
                     node->data);
}

std::expected<void, KernelFailure> RunSwiGluF16(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSwiGluF16(node); !checked) return checked;
  return SwiGluToF16(launch, node->src[0], node->src[1], node->src[0]->type == GGML_TYPE_F16,
                     node->data);
}

std::expected<void, KernelFailure> RunGeGluF16(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGeGluF16(node); !checked) return checked;
  return GeGluToF16(launch, node->src[0], node->src[1], node->src[0]->type == GGML_TYPE_F16,
                    node->data);
}

std::expected<void, KernelFailure> RunNormRopeSections(LaunchContext& launch, ggml_tensor* node) {
  const auto args = CheckNormRopeSections(node);
  if (!args) return std::unexpected(args.error());
  return RmsNormMulRope3d(launch, node->src[0], node->src[1], args->eps,
                          std::span(args->positions).first(args->sections),
                          std::span(args->dims).first(args->sections), args->base, args->neox, node,
                          /*transpose_out=*/false, node->src[0]->type == GGML_TYPE_BF16,
                          /*dst_is_f16=*/false, /*padded_rows=*/0, node->type == GGML_TYPE_BF16);
}

std::expected<void, KernelFailure> DupUpAddF32(LaunchContext& launch, const ggml_tensor* x,
                                               const ggml_tensor* sc, ggml_tensor* dst, int ft,
                                               int repeats) {
  const int out_w = static_cast<int>(dst->ne[0]);
  const int out_h = static_cast<int>(dst->ne[1]);
  const int out_c = static_cast<int>(dst->ne[2]);
  const std::int64_t total = static_cast<std::int64_t>(out_w) * out_h * out_c;
  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& ctx) {
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    DupUpAddF32Kernel<<<blocks, 256, 0, ctx.stream()>>>(
        static_cast<const float*>(x->data), static_cast<const float*>(sc->data),
        static_cast<float*>(dst->data), out_w, out_h, out_c, ft, repeats);
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> SwiGluToBf16(LaunchContext& launch, const ggml_tensor* gate,
                                                const ggml_tensor* up, bool bf16_inputs,
                                                void* dst) {
  const std::int64_t n = ggml_nelements(gate);
  const void* g_raw = gate->data;
  const void* u_raw = up->data;
  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& ctx) {
    auto* out_ptr = static_cast<nv_bfloat16*>(dst);
    if (bf16_inputs && (n % 8) == 0 && (reinterpret_cast<std::uintptr_t>(g_raw) % 16) == 0 &&
        (reinterpret_cast<std::uintptr_t>(u_raw) % 16) == 0 &&
        (reinterpret_cast<std::uintptr_t>(out_ptr) % 16) == 0) {
      const std::int64_t chunks = n / 8;
      const unsigned blocks = static_cast<unsigned>((chunks + 255) / 256);
      SwiGluToBf16Vec8Kernel<<<blocks, 256, 0, ctx.stream()>>>(
          static_cast<const uint4*>(g_raw), static_cast<const uint4*>(u_raw),
          reinterpret_cast<uint4*>(out_ptr), chunks);
    } else if (!bf16_inputs && (n % 4) == 0 &&
               (reinterpret_cast<std::uintptr_t>(g_raw) % 16) == 0 &&
               (reinterpret_cast<std::uintptr_t>(u_raw) % 16) == 0 &&
               (reinterpret_cast<std::uintptr_t>(out_ptr) % 8) == 0) {
      const std::int64_t n4 = n / 4;
      const unsigned blocks =
          static_cast<unsigned>(std::min<std::int64_t>((n4 + 255) / 256, 65535));
      SwiGluToBf16F32Vec4Kernel<<<blocks, 256, 0, ctx.stream()>>>(
          static_cast<const float4*>(g_raw), static_cast<const float4*>(u_raw),
          reinterpret_cast<uint2*>(out_ptr), n4);
    } else {
      const std::int64_t pairs = (n + 1) / 2;
      const unsigned blocks = static_cast<unsigned>((pairs + 255) / 256);
      if (bf16_inputs) {
        SwiGluToBf16Kernel<<<blocks, 256, 0, ctx.stream()>>>(static_cast<const nv_bfloat16*>(g_raw),
                                                             static_cast<const nv_bfloat16*>(u_raw),
                                                             out_ptr, n);
      } else {
        SwiGluToBf16Kernel<<<blocks, 256, 0, ctx.stream()>>>(
            static_cast<const float*>(g_raw), static_cast<const float*>(u_raw), out_ptr, n);
      }
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> GeGluToBf16(LaunchContext& launch, const ggml_tensor* gate,
                                               const ggml_tensor* up, bool bf16_inputs, void* dst) {
  const std::int64_t n = ggml_nelements(gate);
  const void* g_raw = gate->data;
  const void* u_raw = up->data;
  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& ctx) {
    auto* out_ptr = static_cast<nv_bfloat16*>(dst);
    if (bf16_inputs && (n % 8) == 0 && (reinterpret_cast<std::uintptr_t>(g_raw) % 16) == 0 &&
        (reinterpret_cast<std::uintptr_t>(u_raw) % 16) == 0 &&
        (reinterpret_cast<std::uintptr_t>(out_ptr) % 16) == 0) {
      const std::int64_t chunks = n / 8;
      const unsigned blocks = static_cast<unsigned>((chunks + 255) / 256);
      GeGluToBf16Vec8Kernel<<<blocks, 256, 0, ctx.stream()>>>(
          static_cast<const uint4*>(g_raw), static_cast<const uint4*>(u_raw),
          reinterpret_cast<uint4*>(out_ptr), chunks);
    } else {
      const std::uintptr_t in_align = bf16_inputs ? alignof(nv_bfloat162) : alignof(float2);
      const bool pair_aligned =
          (reinterpret_cast<std::uintptr_t>(g_raw) % in_align) == 0 &&
          (reinterpret_cast<std::uintptr_t>(u_raw) % in_align) == 0 &&
          (reinterpret_cast<std::uintptr_t>(out_ptr) % alignof(nv_bfloat162)) == 0;
      if (pair_aligned) {
        const std::int64_t pairs = (n + 1) / 2;
        const unsigned blocks = static_cast<unsigned>((pairs + 255) / 256);
        if (bf16_inputs) {
          GeGluToBf16Kernel<<<blocks, 256, 0, ctx.stream()>>>(
              static_cast<const nv_bfloat16*>(g_raw), static_cast<const nv_bfloat16*>(u_raw),
              out_ptr, n);
        } else {
          GeGluToBf16Kernel<<<blocks, 256, 0, ctx.stream()>>>(
              static_cast<const float*>(g_raw), static_cast<const float*>(u_raw), out_ptr, n);
        }
      } else {
        const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
        if (bf16_inputs) {
          GeGluToBf16ScalarKernel<<<blocks, 256, 0, ctx.stream()>>>(
              static_cast<const nv_bfloat16*>(g_raw), static_cast<const nv_bfloat16*>(u_raw),
              out_ptr, n);
        } else {
          GeGluToBf16ScalarKernel<<<blocks, 256, 0, ctx.stream()>>>(
              static_cast<const float*>(g_raw), static_cast<const float*>(u_raw), out_ptr, n);
        }
      }
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> SwiGluToF16(LaunchContext& launch, const ggml_tensor* gate,
                                               const ggml_tensor* up, bool f16_inputs, void* dst) {
  const std::int64_t n = ggml_nelements(gate);
  const void* g_raw = gate->data;
  const void* u_raw = up->data;
  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& ctx) {
    auto* out_ptr = static_cast<__half*>(dst);
    if (f16_inputs && (n % 8) == 0 && (reinterpret_cast<std::uintptr_t>(g_raw) % 16) == 0 &&
        (reinterpret_cast<std::uintptr_t>(u_raw) % 16) == 0 &&
        (reinterpret_cast<std::uintptr_t>(out_ptr) % 16) == 0) {
      const std::int64_t chunks = n / 8;
      const unsigned blocks = static_cast<unsigned>((chunks + 255) / 256);
      SwiGluToF16Vec8Kernel<<<blocks, 256, 0, ctx.stream()>>>(
          static_cast<const uint4*>(g_raw), static_cast<const uint4*>(u_raw),
          reinterpret_cast<uint4*>(out_ptr), chunks);
    } else {
      const std::uintptr_t in_align = f16_inputs ? alignof(__half2) : alignof(float2);
      const bool pair_aligned = (reinterpret_cast<std::uintptr_t>(g_raw) % in_align) == 0 &&
                                (reinterpret_cast<std::uintptr_t>(u_raw) % in_align) == 0 &&
                                (reinterpret_cast<std::uintptr_t>(out_ptr) % alignof(__half2)) == 0;
      if (pair_aligned) {
        const std::int64_t pairs = (n + 1) / 2;
        const unsigned blocks = static_cast<unsigned>((pairs + 255) / 256);
        if (f16_inputs) {
          SwiGluToF16Kernel<<<blocks, 256, 0, ctx.stream()>>>(
              static_cast<const __half*>(g_raw), static_cast<const __half*>(u_raw), out_ptr, n);
        } else {
          SwiGluToF16Kernel<<<blocks, 256, 0, ctx.stream()>>>(
              static_cast<const float*>(g_raw), static_cast<const float*>(u_raw), out_ptr, n);
        }
      } else {
        const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
        if (f16_inputs) {
          SwiGluToF16ScalarKernel<<<blocks, 256, 0, ctx.stream()>>>(
              static_cast<const __half*>(g_raw), static_cast<const __half*>(u_raw), out_ptr, n);
        } else {
          SwiGluToF16ScalarKernel<<<blocks, 256, 0, ctx.stream()>>>(
              static_cast<const float*>(g_raw), static_cast<const float*>(u_raw), out_ptr, n);
        }
      }
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> GeGluToF16(LaunchContext& launch, const ggml_tensor* gate,
                                              const ggml_tensor* up, bool f16_inputs, void* dst) {
  const std::int64_t n = ggml_nelements(gate);
  const void* g_raw = gate->data;
  const void* u_raw = up->data;
  return launch.Run(base::Bytes(0), [=](ggml_backend_cuda_context& ctx) {
    auto* out_ptr = static_cast<__half*>(dst);
    if (f16_inputs && (n % 8) == 0 && (reinterpret_cast<std::uintptr_t>(g_raw) % 16) == 0 &&
        (reinterpret_cast<std::uintptr_t>(u_raw) % 16) == 0 &&
        (reinterpret_cast<std::uintptr_t>(out_ptr) % 16) == 0) {
      const std::int64_t chunks = n / 8;
      const unsigned blocks = static_cast<unsigned>((chunks + 255) / 256);
      GeGluToF16Vec8Kernel<<<blocks, 256, 0, ctx.stream()>>>(
          static_cast<const uint4*>(g_raw), static_cast<const uint4*>(u_raw),
          reinterpret_cast<uint4*>(out_ptr), chunks);
    } else {
      const std::uintptr_t in_align = f16_inputs ? alignof(__half2) : alignof(float2);
      const bool pair_aligned = (reinterpret_cast<std::uintptr_t>(g_raw) % in_align) == 0 &&
                                (reinterpret_cast<std::uintptr_t>(u_raw) % in_align) == 0 &&
                                (reinterpret_cast<std::uintptr_t>(out_ptr) % alignof(__half2)) == 0;
      if (pair_aligned) {
        const std::int64_t pairs = (n + 1) / 2;
        const unsigned blocks = static_cast<unsigned>((pairs + 255) / 256);
        if (f16_inputs) {
          GeGluToF16Kernel<<<blocks, 256, 0, ctx.stream()>>>(
              static_cast<const __half*>(g_raw), static_cast<const __half*>(u_raw), out_ptr, n);
        } else {
          GeGluToF16Kernel<<<blocks, 256, 0, ctx.stream()>>>(
              static_cast<const float*>(g_raw), static_cast<const float*>(u_raw), out_ptr, n);
        }
      } else {
        const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
        if (f16_inputs) {
          GeGluToF16ScalarKernel<<<blocks, 256, 0, ctx.stream()>>>(
              static_cast<const __half*>(g_raw), static_cast<const __half*>(u_raw), out_ptr, n);
        } else {
          GeGluToF16ScalarKernel<<<blocks, 256, 0, ctx.stream()>>>(
              static_cast<const float*>(g_raw), static_cast<const float*>(u_raw), out_ptr, n);
        }
      }
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

std::expected<void, KernelFailure> Argsort(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckArgsort(node); !checked) {
    return checked;
  }
  // Upstream sorts in CUB beyond the shared memory the bitonic kernel may
  // use (argsort.cu:272-278); llmpalooza's build has no CUB, and the bitonic
  // launcher would assert.
  if (ArgsortSharedBytes(node) > Device(launch).smpb) {
    return Rejected("an argsort row beyond the device's shared memory");
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    ggml_cuda_op_argsort(context, node);
  });
}

std::expected<std::uint64_t, KernelFailure> PlanTopK(const LaunchContext& launch,
                                                     const ggml_tensor* node) {
  if (auto checked = CheckTopK(node); !checked) {
    return std::unexpected(checked.error());
  }
  const auto columns = static_cast<std::uint64_t>(node->src[0]->ne[0]);
  const auto rows = static_cast<std::uint64_t>(ggml_nrows(node->src[0]));
  // ggml_cuda_op_top_k without CUB (top-k.cu at llama.cpp b12318): the
  // bitonic argsort for rows of at most 512 values, or of at most 1,024 when
  // 2 to one SM's worth of rows; otherwise, or when the padded row does not
  // fit shared memory, the radix select. Both process rows in chunks
  // (ggml_cuda_chunk_nrows); a chunk never holds more than every row, which
  // the bound below takes.
  const auto& device = Device(launch);
  const bool bitonic_short = columns <= 512;
  const bool bitonic_few_rows =
      rows > 1 && columns <= 1024 && rows <= static_cast<std::uint64_t>(device.nsm);
  std::uint64_t padded = 1;
  while (padded < columns) {
    padded *= 2;
  }
  if ((bitonic_short || bitonic_few_rows) && padded * sizeof(int) <= device.smpb) {
    // The bitonic argsort of every row into scratch, then the first k of
    // each copied out. The bitonic kernel offsets each row in an int.
    if (columns * rows > static_cast<std::uint64_t>(INT32_MAX)) {
      return Rejected("top_k rows beyond the bitonic kernel's 32-bit indexing");
    }
    return columns * rows * sizeof(int);
  }
  // top_k_radix_cuda: a 128-byte-aligned state per row (top_k_radix_state),
  // then 256 bins per row block, both held at once; one block per row block,
  // at most 64 per row.
  constexpr std::uint64_t kState = 128;
  constexpr std::uint64_t kBins = 256;
  const std::uint64_t blocks_per_row = std::min<std::uint64_t>((columns + 1023) / 1024, 64);
  if (rows * blocks_per_row > static_cast<std::uint64_t>(INT32_MAX)) {
    return Rejected("top_k beyond the radix select's grid");
  }
  const std::uint64_t states = rows * kState;
  return ((states + 255) / 256 * 256) + (rows * blocks_per_row * kBins * sizeof(int));
}

std::expected<void, KernelFailure> TopK(LaunchContext& launch, ggml_tensor* node) {
  auto scratch = PlanTopK(launch, node);
  if (!scratch) {
    return std::unexpected(scratch.error());
  }
  return launch.Run(base::Bytes(*scratch), [node](ggml_backend_cuda_context& context) {
    ggml_cuda_op_top_k(context, node);
  });
}

std::expected<void, KernelFailure> SsmConv(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSsmConv(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    ggml_cuda_op_ssm_conv(context, node);
  });
}

std::expected<void, KernelFailure> GatedDeltaNet(LaunchContext& launch, ggml_tensor* node) {
  return RunChecked(launch, node, CheckGatedDeltaNet(node), &ggml_cuda_op_gated_delta_net);
}

std::expected<void, KernelFailure> LightningIndexer(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckLightningIndexer(node); !checked) {
    return checked;
  }
  // The launcher's tensor-core kernel (lightning-indexer.cu:553-588 at llama.cpp b12318), which
  // needs Turing's matrix instructions; elsewhere it would take the vector
  // kernel, which is the same computation but not this implementation.
  if (!GGML_CUDA_CC_IS_NVIDIA(Device(launch).cc) || !turing_mma_available(Device(launch).cc)) {
    return Rejected("the lightning indexer's tensor-core kernel needs Turing or later");
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    ggml_cuda_lightning_indexer(context, node);
  });
}

std::expected<void, KernelFailure> HcComb(LaunchContext& launch, ggml_tensor* node) {
  return RunChecked(launch, node, CheckHcComb(node), &ggml_cuda_op_dsv4_hc_comb);
}

std::expected<void, KernelFailure> HcPre(LaunchContext& launch, ggml_tensor* node) {
  return RunChecked(
      launch, node, CheckHcPre(node), +[](ggml_backend_cuda_context& context, ggml_tensor* dst) {
        ggml_cuda_op_dsv4_hc_pre(context, dst);
      });
}

std::expected<void, KernelFailure> HcPost(LaunchContext& launch, ggml_tensor* node) {
  // Since llama.cpp v0.9.0 the launcher takes an optional fused gate chain;
  // the node here is the plain hc_post.
  return RunChecked(
      launch, node, CheckHcPost(node), +[](ggml_backend_cuda_context& context, ggml_tensor* dst) {
        ggml_cuda_op_dsv4_hc_post(context, dst);
      });
}

}  // namespace llmp::kernels::ggml
