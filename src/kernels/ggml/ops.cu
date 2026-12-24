// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>
#include <cstring>
#include <expected>
#include <string>
#include <utility>

#include "base/bytes.h"
#include "binbcast.cuh"
#include "common.cuh"
#include "cpy.cuh"
#include "getrows.cuh"
#include "kernels/ggml/binary_shift.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/rope_scaled.cuh"
#include "kernels/ggml/validate.h"
#include "mmf.cuh"
#include "mmvf.cuh"
#include "norm.cuh"
#include "rope.cuh"
#include "set-rows.cuh"
#include "softmax.cuh"
#include "unary.cuh"

namespace llmp::kernels::ggml {
namespace {

std::unexpected<KernelFailure> Rejected(std::string detail) {
  return std::unexpected(
      KernelFailure{.error = KernelError::kRejected, .detail = std::move(detail)});
}

// The launch context's device, read without a CUDA call: its table was
// read when the context was created.
const ggml_cuda_device_info::cuda_device_info& Device(const LaunchContext& launch) {
  return ggml_cuda_info().devices[launch.device()];
}

struct CollapsedCont {
  std::size_t dims = 0;
  std::array<std::int64_t, 4> ne{1, 1, 1, 1};
  std::array<std::size_t, 4> nb{sizeof(float), sizeof(float), sizeof(float), sizeof(float)};
};

CollapsedCont CollapseF32Cont(const ggml_tensor* src) {
  CollapsedCont c{};
  for (int d = 0; d < 4; ++d) {
    if (src->ne[d] > 1) {
      if (c.dims > 0 &&
          src->nb[d] == static_cast<std::size_t>(c.ne[c.dims - 1]) * c.nb[c.dims - 1]) {
        c.ne[c.dims - 1] *= src->ne[d];
      } else {
        c.ne[c.dims] = src->ne[d];
        c.nb[c.dims] = src->nb[d];
        ++c.dims;
      }
    }
  }
  if (c.dims == 0) c.dims = 1;
  return c;
}

__global__ void Transpose2dKernel(const char* __restrict__ src, float* __restrict__ dst,
                                  std::int64_t ne0, std::int64_t ne1, std::int64_t ne2,
                                  std::size_t nb0, std::size_t nb2, std::size_t nb3) {
  __shared__ float tile[32][33];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const std::int64_t base1 = static_cast<std::int64_t>(blockIdx.x) * 32;
  const std::int64_t base0 = static_cast<std::int64_t>(blockIdx.y) * 32;
  const std::int64_t i23 = blockIdx.z;
  const std::int64_t i2 = i23 % ne2;
  const std::int64_t i3 = i23 / ne2;
  const char* batch_src =
      src + static_cast<std::size_t>(i2) * nb2 + static_cast<std::size_t>(i3) * nb3;
  float* batch_dst = dst + i23 * ne0 * ne1;
  for (int j = 0; j < 32; j += 8) {
    const std::int64_t i0 = base0 + ty + j;
    const std::int64_t i1 = base1 + tx;
    if (i0 < ne0 && i1 < ne1) {
      const auto* row =
          reinterpret_cast<const float*>(batch_src + static_cast<std::size_t>(i0) * nb0);
      tile[ty + j][tx] = row[i1];
    }
  }
  __syncthreads();
  for (int j = 0; j < 32; j += 8) {
    const std::int64_t i1 = base1 + ty + j;
    const std::int64_t i0 = base0 + tx;
    if (i1 < ne1 && i0 < ne0) {
      batch_dst[i0 + ne0 * i1] = tile[tx][ty + j];
    }
  }
}

__global__ void Transpose2dToF16Kernel(const char* __restrict__ src, half* __restrict__ dst,
                                       std::int64_t ne0, std::int64_t ne1, std::int64_t ne2,
                                       std::size_t nb0, std::size_t nb2, std::size_t nb3) {
  __shared__ float tile[32][33];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const std::int64_t base1 = static_cast<std::int64_t>(blockIdx.x) * 32;
  const std::int64_t base0 = static_cast<std::int64_t>(blockIdx.y) * 32;
  const std::int64_t i23 = blockIdx.z;
  const std::int64_t i2 = i23 % ne2;
  const std::int64_t i3 = i23 / ne2;
  const char* batch_src =
      src + static_cast<std::size_t>(i2) * nb2 + static_cast<std::size_t>(i3) * nb3;
  half* batch_dst = dst + i23 * ne0 * ne1;
  for (int j = 0; j < 32; j += 8) {
    const std::int64_t i0 = base0 + ty + j;
    const std::int64_t i1 = base1 + tx;
    if (i0 < ne0 && i1 < ne1) {
      const auto* row =
          reinterpret_cast<const float*>(batch_src + static_cast<std::size_t>(i0) * nb0);
      tile[ty + j][tx] = row[i1];
    }
  }
  __syncthreads();
  for (int j = 0; j < 32; j += 8) {
    const std::int64_t i1 = base1 + ty + j;
    const std::int64_t i0 = base0 + tx;
    if (i1 < ne1 && i0 < ne0) {
      batch_dst[i0 + ne0 * i1] = __float2half_rn(tile[tx][ty + j]);
    }
  }
}

__global__ void Copy4dContigDim0Kernel(const char* __restrict__ src, float* __restrict__ dst,
                                       std::int64_t ne0, std::int64_t ne1, std::int64_t ne2,
                                       std::int64_t total, std::size_t nb1, std::size_t nb2,
                                       std::size_t nb3) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const std::int64_t i0 = idx % ne0;
    const std::int64_t t1 = idx / ne0;
    const std::int64_t i1 = t1 % ne1;
    const std::int64_t i23 = t1 / ne1;
    const std::int64_t i2 = i23 % ne2;
    const std::int64_t i3 = i23 / ne2;
    const auto* row = reinterpret_cast<const float*>(src + static_cast<std::size_t>(i1) * nb1 +
                                                     static_cast<std::size_t>(i2) * nb2 +
                                                     static_cast<std::size_t>(i3) * nb3);
    dst[idx] = row[i0];
  }
}

__global__ void Copy4dContigDim0Vec4Kernel(const char* __restrict__ src, float4* __restrict__ dst,
                                           std::int64_t ne0_vec, std::int64_t ne1, std::int64_t ne2,
                                           std::size_t nb1, std::size_t nb2, std::size_t nb3) {
  const std::int64_t i1 = static_cast<std::int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (i1 >= ne1) return;
  const std::int64_t i23 = blockIdx.z;
  const std::int64_t i2 = i23 % ne2;
  const std::int64_t i3 = i23 / ne2;
  const auto* row = reinterpret_cast<const float4*>(src + static_cast<std::size_t>(i1) * nb1 +
                                                    static_cast<std::size_t>(i2) * nb2 +
                                                    static_cast<std::size_t>(i3) * nb3);
  float4* out = dst + ne0_vec * (i1 + ne1 * i23);
  for (std::int64_t i0 = threadIdx.x; i0 < ne0_vec; i0 += blockDim.x) {
    out[i0] = row[i0];
  }
}

__global__ void Copy4dContigDim0U16Vec8Kernel(const char* __restrict__ src, uint4* __restrict__ dst,
                                              std::int64_t ne0_vec, std::int64_t ne1,
                                              std::int64_t ne2, std::size_t nb1, std::size_t nb2,
                                              std::size_t nb3) {
  const std::int64_t i1 = static_cast<std::int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (i1 >= ne1) return;
  const std::int64_t i23 = blockIdx.z;
  const std::int64_t i2 = i23 % ne2;
  const std::int64_t i3 = i23 / ne2;
  const auto* row = reinterpret_cast<const uint4*>(src + static_cast<std::size_t>(i1) * nb1 +
                                                   static_cast<std::size_t>(i2) * nb2 +
                                                   static_cast<std::size_t>(i3) * nb3);
  uint4* out = dst + ne0_vec * (i1 + ne1 * i23);
  for (std::int64_t i0 = threadIdx.x; i0 < ne0_vec; i0 += blockDim.x) {
    out[i0] = row[i0];
  }
}

__global__ void Copy4dDim0ToF16Vec4Kernel(const char* __restrict__ src, half2* __restrict__ dst,
                                          std::int64_t ne0_vec, std::int64_t ne1, std::int64_t ne2,
                                          std::size_t nb1, std::size_t nb2, std::size_t nb3) {
  const std::int64_t i1 = static_cast<std::int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (i1 >= ne1) return;
  const std::int64_t i23 = blockIdx.z;
  const std::int64_t i2 = i23 % ne2;
  const std::int64_t i3 = i23 / ne2;
  const auto* row = reinterpret_cast<const float4*>(src + static_cast<std::size_t>(i1) * nb1 +
                                                    static_cast<std::size_t>(i2) * nb2 +
                                                    static_cast<std::size_t>(i3) * nb3);
  half2* out = dst + (ne0_vec * 2) * (i1 + ne1 * i23);
  for (std::int64_t i0 = threadIdx.x; i0 < ne0_vec; i0 += blockDim.x) {
    const float4 v = row[i0];
    out[i0 * 2 + 0] = __float22half2_rn(make_float2(v.x, v.y));
    out[i0 * 2 + 1] = __float22half2_rn(make_float2(v.z, v.w));
  }
}

__global__ void F32ToF16ContigVec4Kernel(const float4* __restrict__ src, half2* __restrict__ dst,
                                         std::int64_t n4) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += stride) {
    const float4 v = src[i];
    dst[i * 2 + 0] = __float22half2_rn(make_float2(v.x, v.y));
    dst[i * 2 + 1] = __float22half2_rn(make_float2(v.z, v.w));
  }
}

__global__ void F16ToF32Vec4Kernel(const half2* __restrict__ src, float4* __restrict__ dst,
                                   std::int64_t n4) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += stride) {
    const float2 a = __half22float2(src[i * 2 + 0]);
    const float2 b = __half22float2(src[i * 2 + 1]);
    dst[i] = float4{a.x, a.y, b.x, b.y};
  }
}

// I32 copy never passes through floating point, including NaN bit patterns.
// The validated source strides address logical elements; the result is packed.
__global__ void CopyI32ContKernel(const char* __restrict__ src, std::int32_t* __restrict__ dst,
                                  std::int64_t count, std::int64_t ne0, std::int64_t ne1,
                                  std::int64_t ne2, std::size_t nb0, std::size_t nb1,
                                  std::size_t nb2, std::size_t nb3) {
  const auto index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  auto rest = index;
  const auto i0 = rest % ne0;
  rest /= ne0;
  const auto i1 = rest % ne1;
  rest /= ne1;
  const auto i2 = rest % ne2;
  const auto i3 = rest / ne2;
  const auto offset = static_cast<std::size_t>(i0) * nb0 + static_cast<std::size_t>(i1) * nb1 +
                      static_cast<std::size_t>(i2) * nb2 + static_cast<std::size_t>(i3) * nb3;
  dst[index] = *reinterpret_cast<const std::int32_t*>(src + offset);
}

__global__ void CopyU16ContKernel(const char* __restrict__ src, std::uint16_t* __restrict__ dst,
                                  std::int64_t count, std::int64_t ne0, std::int64_t ne1,
                                  std::int64_t ne2, std::size_t nb0, std::size_t nb1,
                                  std::size_t nb2, std::size_t nb3) {
  const auto index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  auto rest = index;
  const auto i0 = rest % ne0;
  rest /= ne0;
  const auto i1 = rest % ne1;
  rest /= ne1;
  const auto i2 = rest % ne2;
  const auto i3 = rest / ne2;
  const auto offset = static_cast<std::size_t>(i0) * nb0 + static_cast<std::size_t>(i1) * nb1 +
                      static_cast<std::size_t>(i2) * nb2 + static_cast<std::size_t>(i3) * nb3;
  dst[index] = *reinterpret_cast<const std::uint16_t*>(src + offset);
}

}  // namespace

std::expected<void, KernelFailure> LayerNorm(LaunchContext& launch, ggml_tensor* norm) {
  if (auto checked = CheckLayerNorm(norm); !checked) return checked;
  return launch.Run(base::Bytes(0), [norm](ggml_backend_cuda_context& context) {
    ggml_cuda_op_norm(context, norm);
  });
}

std::expected<void, KernelFailure> L2Norm(LaunchContext& launch, ggml_tensor* norm) {
  if (auto checked = CheckL2Norm(norm); !checked) return checked;
  return launch.Run(base::Bytes(0), [norm](ggml_backend_cuda_context& context) {
    ggml_cuda_op_l2_norm(context, norm);
  });
}

std::expected<void, KernelFailure> RmsNorm(LaunchContext& launch, ggml_tensor* norm) {
  if (auto checked = CheckRmsNorm(norm); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [norm](ggml_backend_cuda_context& context) {
    ggml_cuda_op_rms_norm(context, norm);
  });
}

std::expected<void, KernelFailure> RmsNormMul(LaunchContext& launch, ggml_tensor* norm,
                                              ggml_tensor* mul) {
  if (auto checked = CheckRmsNormMul(norm, mul); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [norm, mul](ggml_backend_cuda_context& context) {
    ggml_cuda_op_rms_norm_fused(context, norm, mul);
  });
}

std::expected<void, KernelFailure> RmsNormThenMul(LaunchContext& launch, ggml_tensor* norm,
                                                  ggml_tensor* mul) {
  if (auto checked = CheckRmsNormThenMul(norm, mul); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [norm, mul](ggml_backend_cuda_context& context) {
    ggml_cuda_op_rms_norm(context, norm);
    // The wrapper pays exactly the standalone Mul descriptor normalization,
    // including width-one shapes; wrapping never changes its launch recipe.
    ggml_tensor dst = *mul, s0 = *mul->src[0], s1 = *mul->src[1];
    ShiftBinaryLeft(dst, s0, s1);
    ggml_cuda_op_mul(context, &dst);
  });
}

std::expected<void, KernelFailure> Add(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckBinary(node, GGML_OP_ADD); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    ggml_tensor dst = *node, s0 = *node->src[0], s1 = *node->src[1];
    ShiftBinaryLeft(dst, s0, s1);
    ggml_cuda_op_add(context, &dst);
  });
}

std::expected<void, KernelFailure> Mul(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckBinary(node, GGML_OP_MUL); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    ggml_tensor dst = *node, s0 = *node->src[0], s1 = *node->src[1];
    ShiftBinaryLeft(dst, s0, s1);
    ggml_cuda_op_mul(context, &dst);
  });
}

std::expected<void, KernelFailure> MulMatVecF(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMulMat(node); !checked) {
    return checked;
  }
  const ggml_tensor* weights = node->src[0];
  if (!ggml_cuda_should_use_mmvf(weights, node->src[1]->type, node->type, Device(launch).cc,
                                 Device(launch).warp_size, node->src[1]->ne[1],
                                 /*mul_mat_id=*/false)) {
    return Rejected("upstream does not select MMVF for these operands");
  }
  // The launcher's even column-stride assertion holds: CheckMulMat requires
  // every activation stride to be a multiple of 8 bytes.
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    ggml_cuda_mul_mat_vec_f(context, node->src[0], node->src[1], nullptr, node);
  });
}

std::expected<void, KernelFailure> MulMatF(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMulMatF(node); !checked) {
    return checked;
  }
  const ggml_tensor* weights = node->src[0];
  const auto& device = Device(launch);
  if (weights->type == GGML_TYPE_F32) {
    return Rejected("F32 weights take MMVF or cuBLAS: MMF's F32 tiles run TF32 MMA (G1)");
  }
  if (!ggml_cuda_should_use_mmf(weights->type, device.cc, device.warp_size, weights->ne,
                                weights->nb, static_cast<int>(node->src[1]->ne[1]),
                                /*mul_mat_id=*/false)) {
    return Rejected("upstream does not select MMF for these operands");
  }
  const auto* input = node->src[1];
  if (weights->type == GGML_TYPE_BF16 && input->type == GGML_TYPE_F32 &&
      node->type == GGML_TYPE_F32 && input->ne[1] >= 9 && input->ne[1] <= 16 && node->ne[2] == 1 &&
      node->ne[3] == 1 && ggml_is_contiguous(weights) && ggml_is_contiguous(input) &&
      ggml_is_contiguous(node)) {
    if (auto compact = TryRunBf16CompactMma(launch, node)) return *compact;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    ggml_cuda_mul_mat_f(context, node->src[0], node->src[1], nullptr, node);
  });
}

std::expected<MulMatPath, KernelFailure> SelectMulMat(const LaunchContext& launch,
                                                      const ggml_tensor* node) {
  if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->src[0] == nullptr ||
      node->src[1] == nullptr) {
    return Rejected("not a ggml_mul_mat node");
  }
  const ggml_tensor* src0 = node->src[0];
  const ggml_tensor* src1 = node->src[1];
  // Only a quantized tensor is padded in a CUDA buffer, so upstream's
  // bad_padding_clear never holds for the others; quantized weights take
  // MMVQ or MMQ, which ops_ext.h's SelectMulMatQ chooses between.
  if (ggml_is_quantized(src0->type)) {
    return Rejected("quantized weights take MMVQ or MMQ: ops_ext.h SelectMulMatQ");
  }
  if (src1->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32) {
    return MulMatPath::kCublas;
  }
  const auto& device = Device(launch);
  const std::int64_t ne11 = src1->ne[1];
  if (ggml_cuda_should_use_mmvf(src0, src1->type, node->type, device.cc, device.warp_size, ne11,
                                /*mul_mat_id=*/false)) {
    return MulMatPath::kVector;
  }
  // Upstream swaps operands for a transposed vector product when ne01 == 1 and
  // ne11 > MMVF_MAX_BATCH_SIZE; cuBLAS computes the F32 1 x K x N GEMM directly.
  if (src0->ne[1] == 1 && ne11 > MMVF_MAX_BATCH_SIZE && node->ne[2] == 1 && node->ne[3] == 1 &&
      src0->type == GGML_TYPE_F32 && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
      ggml_is_contiguous(node) &&
      ggml_cuda_should_use_mmvf(src1, src0->type, node->type, device.cc, device.warp_size,
                                /*ne11=*/1, /*mul_mat_id=*/false)) {
    return MulMatPath::kCublas;
  }
  // Not for F32 weights, unlike upstream: MMF's F32 tiles run TF32 MMA on
  // raw F32 bits (mma.cuh, m16n8k8 .tf32), a precision trade that is off by
  // default (AGENTS.md rule 11). cuBLAS computes them in F32 on the handle's
  // default math (cublas.cc; G1, docs/experiments/m35-gpt-oss-120b/README.md).
  if (src0->type != GGML_TYPE_F32 &&
      ggml_cuda_should_use_mmf(src0->type, device.cc, device.warp_size, src0->ne, src0->nb,
                               static_cast<int>(ne11), /*mul_mat_id=*/false)) {
    return MulMatPath::kTensorCore;
  }
  return MulMatPath::kCublas;
}

bool MulMatVecFusible(const LaunchContext& launch, const ggml_tensor* mul_mat) {
  if (mul_mat == nullptr || mul_mat->op != GGML_OP_MUL_MAT || mul_mat->src[0] == nullptr ||
      mul_mat->src[1] == nullptr) {
    return false;
  }
  const ggml_tensor* weights = mul_mat->src[0];
  const bool types = (weights->type == GGML_TYPE_F32 || weights->type == GGML_TYPE_F16 ||
                      weights->type == GGML_TYPE_BF16) &&
                     mul_mat->src[1]->type == GGML_TYPE_F32 && mul_mat->type == GGML_TYPE_F32;
  return types && mul_mat->ne[1] == 1 &&
         ggml_cuda_should_use_mmvf(weights, mul_mat->src[1]->type, mul_mat->type, Device(launch).cc,
                                   Device(launch).warp_size, mul_mat->src[1]->ne[1],
                                   /*mul_mat_id=*/false);
}

std::expected<void, KernelFailure> GetRows(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGetRows(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    ggml_cuda_op_get_rows(context, node);
  });
}

std::expected<void, KernelFailure> SetRows(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSetRows(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    ggml_cuda_op_set_rows(context, node);
  });
}

std::expected<void, KernelFailure> Rope(LaunchContext& launch, ggml_tensor* rope) {
  if (auto checked = CheckRope(rope); !checked) {
    return checked;
  }
  if (rope->op_params[11] != 0) return RopeExt(launch, rope);
  return launch.Run(base::Bytes(0), [rope](ggml_backend_cuda_context& context) {
    if (IsLlama3Rope(rope) || IsUnroundedYarnRope(rope) || IsLlama4QueryScaleRope(rope)) {
      LaunchScaledRope(context.stream(), rope, nullptr);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
    ggml_cuda_op_rope(context, rope);
  });
}

// The unrounded-YaRN rotation, compiled in this unit only (no
// -use_fast_math): ops_ext.cu's rope_ext calls it too, so queries and the
// rope-store's keys rotate a position alike (rope_scaled.cuh).
void LaunchUnroundedYarnRope(cudaStream_t stream, const ggml_tensor* rope, ggml_tensor* set_rows) {
  LaunchScaledRope(stream, rope, set_rows);
}

void LaunchScaledRopeF16Exact(cudaStream_t stream, const ggml_tensor* rope) {
  LaunchScaledRope<half>(stream, rope, nullptr);
}

void LaunchScaledNormRopeExact(cudaStream_t stream, const ggml_tensor* norm, const ggml_tensor* mul,
                               ggml_tensor* rope) {
  LaunchScaledNormRope<float>(stream, norm, mul, rope);
}

void LaunchScaledNormRopeExactF16(cudaStream_t stream, const ggml_tensor* norm,
                                  const ggml_tensor* mul, ggml_tensor* rope) {
  LaunchScaledNormRope<half>(stream, norm, mul, rope);
}

std::expected<void, KernelFailure> RopeSetRows(LaunchContext& launch, ggml_tensor* rope,
                                               ggml_tensor* set_rows) {
  if (auto checked = CheckRopeSetRows(rope, set_rows); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [rope, set_rows](ggml_backend_cuda_context& context) {
    if (IsScaledRope(rope)) {
      LaunchScaledRope(context.stream(), rope, set_rows);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
    ggml_cuda_op_rope_fused(context, rope, set_rows);
  });
}

__global__ void SoftMaxGlobalF32Kernel(const float* src, const float* __restrict__ sinks,
                                       float* dst, int cols, float scale) {
  constexpr int kThreads = 256;
  constexpr int kWarps = kThreads / 32;
  const std::int64_t row =
      ((static_cast<std::int64_t>(blockIdx.z) * static_cast<std::int64_t>(gridDim.y)) +
       static_cast<std::int64_t>(blockIdx.y)) *
          static_cast<std::int64_t>(gridDim.x) +
      static_cast<std::int64_t>(blockIdx.x);
  const float* const x = src + (row * cols);
  float* const y = dst + (row * cols);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ float smem[kWarps];

  float local_max = -INFINITY;
  for (int c = tid; c < cols; c += kThreads) {
    local_max = fmaxf(local_max, x[c] * scale);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffU, local_max, offset));
  }
  if (lane == 0) smem[warp] = local_max;
  __syncthreads();
  float row_max = -INFINITY;
  if (warp == 0) {
    row_max = (lane < kWarps) ? smem[lane] : -INFINITY;
#pragma unroll
    for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
      row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffU, row_max, offset));
    }
    if (lane == 0) {
      if (sinks != nullptr) row_max = fmaxf(row_max, sinks[blockIdx.y]);
      smem[0] = row_max;
    }
  }
  __syncthreads();
  row_max = smem[0];
  __syncthreads();

  float local_sum = 0.0f;
  for (int c = tid; c < cols; c += kThreads) {
    local_sum += expf((x[c] * scale) - row_max);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_sum += __shfl_xor_sync(0xffffffffU, local_sum, offset);
  }
  if (lane == 0) smem[warp] = local_sum;
  __syncthreads();
  if (warp == 0) {
    float sum = (lane < kWarps) ? smem[lane] : 0.0f;
#pragma unroll
    for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
      sum += __shfl_xor_sync(0xffffffffU, sum, offset);
    }
    if (lane == 0) {
      if (sinks != nullptr) sum += expf(sinks[blockIdx.y] - row_max);
      smem[0] = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    }
  }
  __syncthreads();
  const float inv_sum = smem[0];

  for (int c = tid; c < cols; c += kThreads) {
    y[c] = expf((x[c] * scale) - row_max) * inv_sum;
  }
}

std::expected<void, KernelFailure> SoftMax(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSoftMax(node); !checked) {
    return checked;
  }
  // Beyond the opt-in limit upstream's unmasked path may draw pool scratch via
  // a cooperative kernel. Run a zero-scratch, CUDA-graph-capturable global-
  // memory 3-pass kernel instead (e.g. LiLiCorr vocab-wide softmax at 131K+).
  if (SoftMaxSharedBytes(node) > Device(launch).smpbo && node->src[1] == nullptr) {
    float scale = 1.0f;
    std::memcpy(&scale, node->op_params, sizeof(float));
    return launch.Run(base::Bytes(0), [node, scale](ggml_backend_cuda_context& context) {
      const ggml_tensor* x = node->src[0];
      const ggml_tensor* sinks = node->src[2];
      const dim3 grid(static_cast<unsigned>(x->ne[1]), static_cast<unsigned>(x->ne[2]),
                      static_cast<unsigned>(x->ne[3]));
      SoftMaxGlobalF32Kernel<<<grid, 256, 0, context.stream()>>>(
          static_cast<const float*>(x->data),
          sinks != nullptr ? static_cast<const float*>(sinks->data) : nullptr,
          static_cast<float*>(node->data), static_cast<int>(x->ne[0]), scale);
      CUDA_CHECK(cudaGetLastError());
    });
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    ggml_cuda_op_soft_max(context, node);
  });
}

std::expected<void, KernelFailure> Cont(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckCont(node); !checked) {
    return std::unexpected(checked.error());
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* src = node->src[0];
    if ((src->type == GGML_TYPE_F16 || src->type == GGML_TYPE_BF16) && node->type == src->type &&
        ggml_is_contiguous(node)) {
      const CollapsedCont c = CollapseF32Cont(src);
      cudaStream_t stream = context.stream();
      if (c.dims == 1 && c.nb[0] == sizeof(std::uint16_t)) {
        CUDA_CHECK(cudaMemcpyAsync(node->data, src->data, ggml_nbytes(node),
                                   cudaMemcpyDeviceToDevice, stream));
        return;
      }
      if (c.dims == 2 && c.nb[0] == sizeof(std::uint16_t) &&
          c.nb[1] >= static_cast<std::size_t>(c.ne[0]) * sizeof(std::uint16_t)) {
        const std::size_t width = static_cast<std::size_t>(c.ne[0]) * sizeof(std::uint16_t);
        CUDA_CHECK(cudaMemcpy2DAsync(node->data, width, src->data, c.nb[1], width,
                                     static_cast<std::size_t>(c.ne[1]), cudaMemcpyDeviceToDevice,
                                     stream));
        return;
      }
      if ((c.dims == 3 || c.dims == 4) && c.nb[0] == sizeof(std::uint16_t)) {
        const std::int64_t ne2 = c.ne[2];
        const std::int64_t ne3 = c.dims == 4 ? c.ne[3] : 1;
        const std::size_t nb3 = c.dims == 4 ? c.nb[3] : 0;
        const std::int64_t n23 = ne2 * ne3;
        const bool vec8 = (c.ne[0] & 7) == 0 &&
                          (reinterpret_cast<std::uintptr_t>(src->data) & 15U) == 0 &&
                          (reinterpret_cast<std::uintptr_t>(node->data) & 15U) == 0 &&
                          (c.nb[1] & 15U) == 0 && (c.nb[2] & 15U) == 0 && (nb3 & 15U) == 0;
        if (vec8 && n23 <= 65535) {
          const std::int64_t ne0_vec = c.ne[0] >> 3;
          const unsigned bx = ne0_vec <= 8 ? 8U : (ne0_vec <= 16 ? 16U : 32U);
          const unsigned by = 256U / bx;
          if (((c.ne[1] + static_cast<std::int64_t>(by) - 1) / static_cast<std::int64_t>(by)) <=
              65535) {
            const dim3 grid(1U,
                            static_cast<unsigned>((c.ne[1] + static_cast<std::int64_t>(by) - 1) /
                                                  static_cast<std::int64_t>(by)),
                            static_cast<unsigned>(n23));
            Copy4dContigDim0U16Vec8Kernel<<<grid, dim3(bx, by), 0, stream>>>(
                static_cast<const char*>(src->data), static_cast<uint4*>(node->data), ne0_vec,
                c.ne[1], ne2, c.nb[1], c.nb[2], nb3);
            CUDA_CHECK(cudaGetLastError());
            return;
          }
        }
      }
      if (src->type == GGML_TYPE_BF16) {
        const auto count = ggml_nelements(src);
        const auto blocks = static_cast<unsigned>((count + 63) / 64);
        CopyU16ContKernel<<<blocks, 64, 0, stream>>>(
            static_cast<const char*>(src->data), static_cast<std::uint16_t*>(node->data), count,
            src->ne[0], src->ne[1], src->ne[2], src->nb[0], src->nb[1], src->nb[2], src->nb[3]);
        CUDA_CHECK(cudaGetLastError());
        return;
      }
    }
    if (src->type == GGML_TYPE_I32) {
      if (ggml_is_contiguous(src)) {
        CUDA_CHECK(cudaMemcpyAsync(node->data, src->data, ggml_nbytes(node),
                                   cudaMemcpyDeviceToDevice, context.stream()));
      } else {
        const auto count = ggml_nelements(src);
        const auto blocks = static_cast<unsigned>((count + 63) / 64);
        CopyI32ContKernel<<<blocks, 64, 0, context.stream()>>>(
            static_cast<const char*>(src->data), static_cast<std::int32_t*>(node->data), count,
            src->ne[0], src->ne[1], src->ne[2], src->nb[0], src->nb[1], src->nb[2], src->nb[3]);
        CUDA_CHECK(cudaGetLastError());
      }
      return;
    }
    if (src->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 && ggml_is_contiguous(node)) {
      const CollapsedCont c = CollapseF32Cont(src);
      cudaStream_t stream = context.stream();
      if (c.dims == 1 && c.nb[0] == sizeof(float)) {
        CUDA_CHECK(cudaMemcpyAsync(node->data, src->data, ggml_nbytes(node),
                                   cudaMemcpyDeviceToDevice, stream));
        return;
      }
      // cudaMemcpy2DAsync refuses a source pitch below the row's width, so a
      // view of overlapping rows takes a kernel below.
      if (c.dims == 2 && c.nb[0] == sizeof(float) &&
          c.nb[1] >= static_cast<std::size_t>(c.ne[0]) * sizeof(float)) {
        const std::size_t width = static_cast<std::size_t>(c.ne[0]) * sizeof(float);
        CUDA_CHECK(cudaMemcpy2DAsync(node->data, width, src->data, c.nb[1], width,
                                     static_cast<std::size_t>(c.ne[1]), cudaMemcpyDeviceToDevice,
                                     stream));
        return;
      }
      if ((c.dims == 2 || c.dims == 3 || c.dims == 4) && c.nb[1] == sizeof(float)) {
        const std::int64_t ne2 = c.dims >= 3 ? c.ne[2] : 1;
        const std::int64_t ne3 = c.dims == 4 ? c.ne[3] : 1;
        const std::int64_t n23 = ne2 * ne3;
        if (n23 <= 65535 && ((c.ne[0] + 31) / 32) <= 65535 && ((c.ne[1] + 31) / 32) <= 65535) {
          const dim3 grid(static_cast<unsigned>((c.ne[1] + 31) / 32),
                          static_cast<unsigned>((c.ne[0] + 31) / 32), static_cast<unsigned>(n23));
          Transpose2dKernel<<<grid, dim3(32, 8), 0, stream>>>(
              static_cast<const char*>(src->data), static_cast<float*>(node->data), c.ne[0],
              c.ne[1], ne2, c.nb[0], c.dims >= 3 ? c.nb[2] : 0, c.dims == 4 ? c.nb[3] : 0);
          CUDA_CHECK(cudaGetLastError());
          return;
        }
      }
      if ((c.dims == 3 || c.dims == 4) && c.nb[0] == sizeof(float)) {
        const std::int64_t ne2 = c.ne[2];
        const std::int64_t ne3 = c.dims == 4 ? c.ne[3] : 1;
        const std::size_t nb3 = c.dims == 4 ? c.nb[3] : 0;
        const std::int64_t n23 = ne2 * ne3;
        if (n23 <= 65535) {
          const bool vec4 = (c.ne[0] & 3) == 0 &&
                            (reinterpret_cast<std::uintptr_t>(src->data) & 15U) == 0 &&
                            (reinterpret_cast<std::uintptr_t>(node->data) & 15U) == 0 &&
                            (c.nb[1] & 15U) == 0 && (c.nb[2] & 15U) == 0 && (nb3 & 15U) == 0;
          if (vec4) {
            const unsigned bx = (c.ne[0] >> 2) <= 16 ? 16U : 32U;
            const unsigned by = 256U / bx;
            if (((c.ne[1] + static_cast<std::int64_t>(by) - 1) / static_cast<std::int64_t>(by)) <=
                65535) {
              const dim3 grid(1U,
                              static_cast<unsigned>((c.ne[1] + static_cast<std::int64_t>(by) - 1) /
                                                    static_cast<std::int64_t>(by)),
                              static_cast<unsigned>(n23));
              Copy4dContigDim0Vec4Kernel<<<grid, dim3(bx, by), 0, stream>>>(
                  static_cast<const char*>(src->data), static_cast<float4*>(node->data),
                  c.ne[0] >> 2, c.ne[1], ne2, c.nb[1], c.nb[2], nb3);
              CUDA_CHECK(cudaGetLastError());
              return;
            }
          }
          const std::int64_t total = c.ne[0] * c.ne[1] * n23;
          if (total > 0) {
            const unsigned blocks =
                static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 65535));
            Copy4dContigDim0Kernel<<<blocks, 256, 0, stream>>>(
                static_cast<const char*>(src->data), static_cast<float*>(node->data), c.ne[0],
                c.ne[1], ne2, total, c.nb[1], c.nb[2], nb3);
            CUDA_CHECK(cudaGetLastError());
            return;
          }
        }
      }
    }
    ggml_cuda_dup(context, node);
  });
}

std::expected<void, KernelFailure> Convert(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckConvert(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* src = node->src[0];
    ggml_tensor* dst = node->src[1];
    if (src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16 && ggml_is_contiguous(dst)) {
      if (ggml_is_contiguous(src)) {
        const std::int64_t n = ggml_nelements(src);
        if ((n & 3) == 0 && (reinterpret_cast<std::uintptr_t>(src->data) & 15U) == 0 &&
            (reinterpret_cast<std::uintptr_t>(dst->data) & 7U) == 0) {
          const std::int64_t n4 = n >> 2;
          const unsigned blocks =
              static_cast<unsigned>(std::min<std::int64_t>((n4 + 255) / 256, 65535));
          F32ToF16ContigVec4Kernel<<<blocks, 256U, 0, context.stream()>>>(
              static_cast<const float4*>(src->data), static_cast<half2*>(dst->data), n4);
          CUDA_CHECK(cudaGetLastError());
          return;
        }
      }
      const CollapsedCont c = CollapseF32Cont(src);
      if ((c.dims == 2 || c.dims == 3 || c.dims == 4) && c.nb[1] == sizeof(float)) {
        const std::int64_t ne2 = c.dims >= 3 ? c.ne[2] : 1;
        const std::int64_t ne3 = c.dims == 4 ? c.ne[3] : 1;
        const std::int64_t n23 = ne2 * ne3;
        if (n23 <= 65535 && ((c.ne[0] + 31) / 32) <= 65535 && ((c.ne[1] + 31) / 32) <= 65535) {
          const dim3 grid(static_cast<unsigned>((c.ne[1] + 31) / 32),
                          static_cast<unsigned>((c.ne[0] + 31) / 32), static_cast<unsigned>(n23));
          Transpose2dToF16Kernel<<<grid, dim3(32, 8), 0, context.stream()>>>(
              static_cast<const char*>(src->data), static_cast<half*>(dst->data), c.ne[0], c.ne[1],
              ne2, c.nb[0], c.dims >= 3 ? c.nb[2] : 0, c.dims == 4 ? c.nb[3] : 0);
          CUDA_CHECK(cudaGetLastError());
          return;
        }
      }
      if ((c.dims == 3 || c.dims == 4) && c.nb[0] == sizeof(float)) {
        const std::int64_t ne2 = c.ne[2];
        const std::int64_t ne3 = c.dims == 4 ? c.ne[3] : 1;
        const std::size_t nb3 = c.dims == 4 ? c.nb[3] : 0;
        const std::int64_t n23 = ne2 * ne3;
        const bool vec4 = (c.ne[0] & 3) == 0 &&
                          (reinterpret_cast<std::uintptr_t>(src->data) & 15U) == 0 &&
                          (reinterpret_cast<std::uintptr_t>(dst->data) & 7U) == 0 &&
                          (c.nb[1] & 15U) == 0 && (c.nb[2] & 15U) == 0 && (nb3 & 15U) == 0;
        if (vec4 && n23 <= 65535) {
          const unsigned bx = (c.ne[0] >> 2) <= 16 ? 16U : 32U;
          const unsigned by = 256U / bx;
          if (((c.ne[1] + static_cast<std::int64_t>(by) - 1) / static_cast<std::int64_t>(by)) <=
              65535) {
            const dim3 grid(1U,
                            static_cast<unsigned>((c.ne[1] + static_cast<std::int64_t>(by) - 1) /
                                                  static_cast<std::int64_t>(by)),
                            static_cast<unsigned>(n23));
            Copy4dDim0ToF16Vec4Kernel<<<grid, dim3(bx, by), 0, context.stream()>>>(
                static_cast<const char*>(src->data), static_cast<half2*>(dst->data), c.ne[0] >> 2,
                c.ne[1], ne2, c.nb[1], c.nb[2], nb3);
            CUDA_CHECK(cudaGetLastError());
            return;
          }
        }
      }
    }
    if (src->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(src) &&
        ggml_is_contiguous(dst)) {
      const std::int64_t n = ggml_nelements(src);
      if ((n & 3) == 0 && (reinterpret_cast<std::uintptr_t>(src->data) & 7U) == 0 &&
          (reinterpret_cast<std::uintptr_t>(dst->data) & 15U) == 0) {
        const std::int64_t n4 = n >> 2;
        const unsigned blocks =
            static_cast<unsigned>(std::min<std::int64_t>((n4 + 255) / 256, 65535));
        F16ToF32Vec4Kernel<<<blocks, 256U, 0, context.stream()>>>(
            static_cast<const half2*>(src->data), static_cast<float4*>(dst->data), n4);
        CUDA_CHECK(cudaGetLastError());
        return;
      }
    }
    ggml_cuda_cpy(context, src, dst);
  });
}

namespace {

template <bool kGeGlu>
__global__ void GluF32Vec4Kernel(const float* gate, const float* up, float* dst,
                                 std::int64_t width4, std::int64_t gate_stride4,
                                 std::int64_t up_stride4, std::int64_t rows) {
  const std::int64_t col4 = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const std::int64_t row = blockIdx.y;
  if (col4 >= width4 || row >= rows) return;
  const float4 x = reinterpret_cast<const float4*>(gate)[(row * gate_stride4) + col4];
  const float4 g = reinterpret_cast<const float4*>(up)[(row * up_stride4) + col4];
  auto act = [](float v) {
    if constexpr (kGeGlu) {
      return ggml_cuda_op_gelu_single(v);
    } else {
      return ggml_cuda_op_silu_single(v);
    }
  };
  const float4 out{act(x.x) * g.x, act(x.y) * g.y, act(x.z) * g.z, act(x.w) * g.w};
  reinterpret_cast<float4*>(dst)[(row * width4) + col4] = out;
}

template <bool kGeGlu>
bool TryLaunchGluF32Vec4(ggml_backend_cuda_context& context, const ggml_tensor* gate,
                         const ggml_tensor* up, ggml_tensor* dst) {
  const std::int64_t width = dst->ne[0];
  const std::int64_t rows = ggml_nrows(dst);
  if (width <= 0 || (width & 3) != 0 || rows < 16 || rows > 65535 || gate->ne[2] != 1 ||
      gate->ne[3] != 1 || up->ne[2] != 1 || up->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
      (gate->nb[1] & 15U) != 0 || (up->nb[1] & 15U) != 0) {
    return false;
  }
  const auto gate_addr = reinterpret_cast<std::uintptr_t>(gate->data);
  const auto up_addr = reinterpret_cast<std::uintptr_t>(up->data);
  const auto dst_addr = reinterpret_cast<std::uintptr_t>(dst->data);
  if ((gate_addr & 15U) != 0 || (up_addr & 15U) != 0 || (dst_addr & 15U) != 0) {
    return false;
  }
  const std::int64_t width4 = width >> 2;
  const std::int64_t gate_stride4 = static_cast<std::int64_t>(gate->nb[1] >> 4);
  const std::int64_t up_stride4 = static_cast<std::int64_t>(up->nb[1] >> 4);
  constexpr int kThreads = 256;
  const dim3 grid(static_cast<unsigned>((width4 + kThreads - 1) / kThreads),
                  static_cast<unsigned>(rows));
  GluF32Vec4Kernel<kGeGlu><<<grid, kThreads, 0, context.stream()>>>(
      static_cast<const float*>(gate->data), static_cast<const float*>(up->data),
      static_cast<float*>(dst->data), width4, gate_stride4, up_stride4, rows);
  return true;
}

}  // namespace

std::expected<void, KernelFailure> SwiGlu(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSwiGlu(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    if (TryLaunchGluF32Vec4<false>(context, node->src[0], node->src[1], node)) return;
    ggml_tensor dst = *node;
    ggml_tensor s0 = *node->src[0];
    ggml_tensor s1 = *node->src[1];
    ShiftBinaryLeft(dst, s0, s1);
    ggml_cuda_op_swiglu(context, &dst);
  });
}

std::expected<void, KernelFailure> GeGlu(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckGeGlu(node); !checked) {
    return checked;
  }
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    if (TryLaunchGluF32Vec4<true>(context, node->src[0], node->src[1], node)) return;
    ggml_tensor dst = *node;
    ggml_tensor s0 = *node->src[0];
    ggml_tensor s1 = *node->src[1];
    ShiftBinaryLeft(dst, s0, s1);
    ggml_cuda_op_geglu(context, &dst);
  });
}

std::expected<void, KernelFailure> MulMatVecBias(LaunchContext& launch, ggml_tensor* mul_mat,
                                                 ggml_tensor* add) {
  if (auto checked = CheckMulMatVecBias(mul_mat, add); !checked) {
    return checked;
  }
  if (!MulMatVecFusible(launch, mul_mat)) {
    return Rejected("upstream does not select MMVF for this product");
  }
  const ggml_tensor* bias = add->src[0] == mul_mat ? add->src[1] : add->src[0];
  // As ggml_cuda_try_fuse calls it (ggml-cuda.cu:4113-4118): the add is the
  // node written, and its parameters give the accumulation precision.
  return launch.Run(base::Bytes(0), [mul_mat, add, bias](ggml_backend_cuda_context& context) {
    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.x_bias = bias;
    ggml_cuda_mul_mat_vec_f(context, mul_mat->src[0], mul_mat->src[1], nullptr, add, &fusion);
  });
}

std::expected<void, KernelFailure> MulMatVecGlu(LaunchContext& launch, ggml_tensor* gate,
                                                ggml_tensor* up, ggml_tensor* glu) {
  if (auto checked = CheckMulMatVecGlu(gate, up, glu); !checked) {
    return checked;
  }
  if (!MulMatVecFusible(launch, up)) {
    return Rejected("upstream does not select MMVF for the up product");
  }
  // As ggml_cuda_try_fuse calls it (ggml-cuda.cu:3950-3957): the up
  // product's operands, the gate's weights, and the GLU as the node written,
  // whose first parameter (its GLU operation) the launcher reads as the
  // precision.
  return launch.Run(base::Bytes(0), [gate, up, glu](ggml_backend_cuda_context& context) {
    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.gate = gate->src[0];
    fusion.glu_op = ggml_get_glu_op(glu);
    float limit = 0.0f;
    std::memcpy(&limit, &glu->op_params[3], sizeof(limit));
    fusion.glu_limit = limit;
    ggml_cuda_mul_mat_vec_f(context, up->src[0], up->src[1], nullptr, glu, &fusion);
  });
}

std::expected<void, KernelFailure> MulMatVecGeGlu(LaunchContext& launch, ggml_tensor* gate,
                                                  ggml_tensor* up, ggml_tensor* glu) {
  if (auto checked = CheckMulMatVecGeGlu(gate, up, glu); !checked) {
    return checked;
  }
  if (!MulMatVecFusible(launch, up)) {
    return Rejected("upstream does not select MMVF for the up product");
  }
  // As ggml_cuda_try_fuse calls it (ggml-cuda.cu:3950-3957): the up
  // product's operands, the gate's weights, and the GLU as the node written,
  // whose first parameter (its GLU operation) the launcher reads as the
  // precision.
  return launch.Run(base::Bytes(0), [gate, up, glu](ggml_backend_cuda_context& context) {
    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.gate = gate->src[0];
    fusion.glu_op = ggml_get_glu_op(glu);
    float limit = 0.0f;
    std::memcpy(&limit, &glu->op_params[3], sizeof(limit));
    fusion.glu_limit = limit;
    ggml_cuda_mul_mat_vec_f(context, up->src[0], up->src[1], nullptr, glu, &fusion);
  });
}

}  // namespace llmp::kernels::ggml
