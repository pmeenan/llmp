// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// The quantizing cache stores (kv_quant.h): set_rows into Q8_0 or Q4_0, one
// store or a group in one launch. The index decomposition follows GGML's
// k_set_rows_quant (set-rows.cu at the pin), a thread per block; the
// quantization is kv_quant.cuh's. This unit builds without fast math
// (CMakeLists.txt), though kv_quant.cuh's arithmetic would not change with it.

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/device/float_formats.cuh"
#include "kernels/ggml/kv_quant.cuh"
#include "kernels/ggml/kv_quant.h"
#include "kernels/ggml/launch.h"

namespace llmp::kernels::ggml {
namespace {

struct Store {
  const float* values;
  const void* ids;
  char* destination;
  QuantStoreMemberRecipe recipe;
  uint3 blocks;  // blocks per row
  uint3 rows, planes, ids_planes, ids_batches;
  bool ids64;
};
struct Stores {
  Store entries[kSetRowsQuantGroupMax];
};
// CUDA launch arguments own the descriptors; no pointer refers to host
// stack memory after launch or capture. Below the portable 4 KiB limit.
static_assert(sizeof(Stores) <= 4096);
__global__ void QuantizedStores(const __grid_constant__ Stores stores) {
  ggml_cuda_pdl_sync();
  const Store& s = stores.entries[blockIdx.y];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const std::uint32_t warps_per_cta = blockDim.x >> 5;
  const std::uint64_t flat = std::uint64_t{blockIdx.x} * warps_per_cta + warp;
  if (flat < s.recipe.total_blocks) {
    auto split = fast_div_modulo(static_cast<std::uint32_t>(flat), s.blocks);
    const auto block = split.y;
    split = fast_div_modulo(split.x, s.rows);
    const auto row = split.y;
    split = fast_div_modulo(split.x, s.planes);
    const auto plane = split.y;
    const auto batch = split.x;
    const auto ids_plane = fastmodulo(plane, s.ids_planes);
    const auto ids_batch = fastmodulo(batch, s.ids_batches);
    const std::uint64_t at = row * s.recipe.ids_stride[0] + ids_plane * s.recipe.ids_stride[1] +
                             ids_batch * s.recipe.ids_stride[2];
    const std::int64_t destination_row = s.ids64 ? static_cast<const std::int64_t*>(s.ids)[at]
                                                 : static_cast<const std::int32_t*>(s.ids)[at];
    const std::uint64_t block_elems =
        s.recipe.type == GGML_TYPE_NVFP4 ? 64ULL : std::uint64_t{kv::kBlockValues};
    const std::uint64_t block_bytes =
        s.recipe.type == GGML_TYPE_Q8_0
            ? sizeof(block_q8_0)
            : (s.recipe.type == GGML_TYPE_Q4_1
                   ? sizeof(block_q4_1)
                   : (s.recipe.type == GGML_TYPE_NVFP4 ? sizeof(block_nvfp4) : sizeof(block_q4_0)));
    const float* values = s.values + row * s.recipe.values_stride[0] +
                          plane * s.recipe.values_stride[1] + batch * s.recipe.values_stride[2] +
                          std::uint64_t{block} * block_elems;
    char* destination = s.destination + destination_row * s.recipe.destination_stride[0] +
                        plane * s.recipe.destination_stride[1] +
                        batch * s.recipe.destination_stride[2] + block * block_bytes;
    if (s.recipe.type == GGML_TYPE_NVFP4) {
      kv::StoreNvfp4Warp(values, destination, lane);
    } else {
      kv::StoreBlockWarp(s.recipe.type, values[lane], destination, lane);
    }
  }
  ggml_cuda_pdl_lc();
}

std::expected<void, KernelFailure> Launch(LaunchContext& launch,
                                          std::span<const ggml_tensor* const> nodes) {
  auto described = DescribeSetRowsQuantLaunch(nodes);
  if (!described) return std::unexpected(described.error());
  Stores stores{};
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    const ggml_tensor* node = nodes[i];
    const ggml_tensor* values = node->src[0];
    const ggml_tensor* ids = node->src[1];
    auto& store = stores.entries[i];
    store.values = static_cast<const float*>(values->data);
    store.ids = ids->data;
    store.destination = static_cast<char*>(node->data);
    store.recipe = described->members[i];
    store.blocks = init_fastdiv_values(store.recipe.blocks_per_row);
    store.rows = init_fastdiv_values(store.recipe.rows);
    store.planes = init_fastdiv_values(store.recipe.planes);
    store.ids_planes = init_fastdiv_values(store.recipe.ids_planes);
    store.ids_batches = init_fastdiv_values(store.recipe.ids_batches);
    store.ids64 = store.recipe.index_bytes == sizeof(std::int64_t);
  }
  const auto groups = described->grid_y;
  const auto blocks = described->grid_x;
  const auto threads = described->block_x;
  const auto shared = described->dynamic_shared_bytes;
  return launch.Run(base::Bytes(described->pool_bytes), [stores, groups, blocks, threads, shared](
                                                            ggml_backend_cuda_context& context) {
    const ggml_cuda_kernel_launch_params lp(dim3(blocks, groups, 1), dim3(threads),
                                            std::size_t{shared}, context.stream());
    ggml_cuda_kernel_launch(QuantizedStores, lp, stores);
  });
}

}  // namespace

namespace {

// Vectorized 8-threads-per-block decode when `out` is 8-byte aligned:
// - Q8_0: each thread reads 4 int8 codes (two 2-byte-aligned uint16 loads)
//   and writes 4 contiguous __half values (uint2 = 8 bytes).
// - Q4_0 / MXFP4: each thread reads 2 code bytes (4 values: 2*k, 2*k+1 and
//   16+2*k, 16+2*k+1) and writes two __half2 vectors.
// Every product uses exact __fmul_rn + __float2half_rn, bit-identical to the
// scalar fallback.
template <ggml_type kType>
__global__ void KvDecodeF16VecKernel(const char* source, __half* out, std::uint32_t quads) {
  ggml_cuda_pdl_sync();
  const std::uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < quads) {
    const std::uint32_t block = t >> 3U;
    const std::uint32_t k = t & 7U;
    __half* y = out + (std::uint64_t{block} * 32);
    if constexpr (kType == GGML_TYPE_NVFP4) {
      const std::uint32_t nblk = t >> 4U;
      const std::uint32_t k_nv = t & 15U;
      const std::uint32_t sb = k_nv >> 2U;
      const std::uint32_t j_nv = k_nv & 3U;
      const auto* b = reinterpret_cast<const block_nvfp4*>(source) + nblk;
      const float scale = precision::Ue4m3(b->d[sb]);
      const std::uint32_t q0 = b->qs[(sb * 8U) + (2U * j_nv)];
      const std::uint32_t q1 = b->qs[(sb * 8U) + (2U * j_nv) + 1U];
      const __half2 lo =
          __halves2half2(__float2half_rn(__fmul_rn(precision::E2m1(q0 & 0x0FU), scale)),
                         __float2half_rn(__fmul_rn(precision::E2m1(q1 & 0x0FU), scale)));
      const __half2 hi =
          __halves2half2(__float2half_rn(__fmul_rn(precision::E2m1(q0 >> 4U), scale)),
                         __float2half_rn(__fmul_rn(precision::E2m1(q1 >> 4U), scale)));
      __half* yn = out + (std::uint64_t{nblk} * 64) + (sb * 16U);
      reinterpret_cast<__half2*>(yn)[j_nv] = lo;
      reinterpret_cast<__half2*>(yn)[4 + j_nv] = hi;
    } else if constexpr (kType == GGML_TYPE_Q4_1) {
      const auto* b = reinterpret_cast<const block_q4_1*>(source) + block;
      const float d = __low2float(b->dm);
      const float m = __high2float(b->dm);
      const std::uint16_t w = reinterpret_cast<const std::uint16_t*>(b->qs)[k];
      const int q0 = static_cast<int>(w & 0x0FU);
      const int q1 = static_cast<int>((w >> 8U) & 0x0FU);
      const int q2 = static_cast<int>((w >> 4U) & 0x0FU);
      const int q3 = static_cast<int>((w >> 12U) & 0x0FU);
      const __half2 lo =
          __halves2half2(__float2half_rn(__fadd_rn(__fmul_rn(d, static_cast<float>(q0)), m)),
                         __float2half_rn(__fadd_rn(__fmul_rn(d, static_cast<float>(q1)), m)));
      const __half2 hi =
          __halves2half2(__float2half_rn(__fadd_rn(__fmul_rn(d, static_cast<float>(q2)), m)),
                         __float2half_rn(__fadd_rn(__fmul_rn(d, static_cast<float>(q3)), m)));
      reinterpret_cast<__half2*>(y)[k] = lo;
      reinterpret_cast<__half2*>(y)[8 + k] = hi;
    } else if constexpr (kType == GGML_TYPE_MXFP4) {
      const auto* b = reinterpret_cast<const block_mxfp4*>(source) + block;
      const float scale = precision::E8m0(b->e);
      const std::uint32_t q0 = b->qs[2 * k];
      const std::uint32_t q1 = b->qs[2 * k + 1];
      const __half2 lo =
          __halves2half2(__float2half_rn(__fmul_rn(precision::E2m1(q0 & 0x0FU), scale)),
                         __float2half_rn(__fmul_rn(precision::E2m1(q1 & 0x0FU), scale)));
      const __half2 hi =
          __halves2half2(__float2half_rn(__fmul_rn(precision::E2m1(q0 >> 4U), scale)),
                         __float2half_rn(__fmul_rn(precision::E2m1(q1 >> 4U), scale)));
      reinterpret_cast<__half2*>(y)[k] = lo;
      reinterpret_cast<__half2*>(y)[8 + k] = hi;
    } else if constexpr (kType == GGML_TYPE_Q4_0) {
      const auto* b = reinterpret_cast<const block_q4_0*>(source) + block;
      const float d = __half2float(b->d);
      const std::uint16_t w = reinterpret_cast<const std::uint16_t*>(b->qs)[k];
      const int q0 = static_cast<int>(w & 0x0FU) - 8;
      const int q1 = static_cast<int>((w >> 8U) & 0x0FU) - 8;
      const int q2 = static_cast<int>((w >> 4U) & 0x0FU) - 8;
      const int q3 = static_cast<int>((w >> 12U) & 0x0FU) - 8;
      const __half2 lo = __halves2half2(__float2half_rn(__fmul_rn(d, static_cast<float>(q0))),
                                        __float2half_rn(__fmul_rn(d, static_cast<float>(q1))));
      const __half2 hi = __halves2half2(__float2half_rn(__fmul_rn(d, static_cast<float>(q2))),
                                        __float2half_rn(__fmul_rn(d, static_cast<float>(q3))));
      reinterpret_cast<__half2*>(y)[k] = lo;
      reinterpret_cast<__half2*>(y)[8 + k] = hi;
    } else {
      const auto* b = reinterpret_cast<const block_q8_0*>(source) + block;
      const float d = __half2float(b->d);
      const std::uint16_t w0 = reinterpret_cast<const std::uint16_t*>(b->qs)[2 * k];
      const std::uint16_t w1 = reinterpret_cast<const std::uint16_t*>(b->qs)[2 * k + 1];
      const int q0 = static_cast<int8_t>(w0 & 0xFFU);
      const int q1 = static_cast<int8_t>(w0 >> 8U);
      const int q2 = static_cast<int8_t>(w1 & 0xFFU);
      const int q3 = static_cast<int8_t>(w1 >> 8U);
      const __half2 h01 = __halves2half2(__float2half_rn(__fmul_rn(d, static_cast<float>(q0))),
                                         __float2half_rn(__fmul_rn(d, static_cast<float>(q1))));
      const __half2 h23 = __halves2half2(__float2half_rn(__fmul_rn(d, static_cast<float>(q2))),
                                         __float2half_rn(__fmul_rn(d, static_cast<float>(q3))));
      uint2 packed;
      packed.x = *reinterpret_cast<const std::uint32_t*>(&h01);
      packed.y = *reinterpret_cast<const std::uint32_t*>(&h23);
      reinterpret_cast<uint2*>(y)[k] = packed;
    }
  }
  ggml_cuda_pdl_lc();
}

// 2-byte-aligned fallback for destinations not aligned to 8 bytes.
template <ggml_type kType>
__global__ void KvDecodeF16Kernel(const char* source, __half* out, std::uint32_t pairs) {
  ggml_cuda_pdl_sync();
  const std::uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < pairs) {
    const std::uint32_t block = t / 16;
    const std::uint32_t j = t % 16;
    __half* y = out + (std::uint64_t{block} * 32);
    if constexpr (kType == GGML_TYPE_NVFP4) {
      const std::uint32_t nblk = t / 32U;
      const std::uint32_t j_nv = t % 32U;
      const std::uint32_t sb = j_nv / 8U;
      const std::uint32_t off = j_nv % 8U;
      const auto* b = reinterpret_cast<const block_nvfp4*>(source) + nblk;
      const float scale = precision::Ue4m3(b->d[sb]);
      const std::uint32_t q = b->qs[j_nv];
      __half* yn = out + (std::uint64_t{nblk} * 64) + (sb * 16U);
      yn[off] = __float2half_rn(__fmul_rn(precision::E2m1(q & 0x0FU), scale));
      yn[off + 8U] = __float2half_rn(__fmul_rn(precision::E2m1(q >> 4U), scale));
    } else if constexpr (kType == GGML_TYPE_Q4_1) {
      const auto* b = reinterpret_cast<const block_q4_1*>(source) + block;
      const float d = __low2float(b->dm);
      const float m = __high2float(b->dm);
      const int q = b->qs[j];
      y[j] = __float2half_rn(__fadd_rn(__fmul_rn(d, static_cast<float>(q & 0x0F)), m));
      y[j + 16] = __float2half_rn(__fadd_rn(__fmul_rn(d, static_cast<float>(q >> 4)), m));
    } else if constexpr (kType == GGML_TYPE_MXFP4) {
      const auto* b = reinterpret_cast<const block_mxfp4*>(source) + block;
      const float scale = precision::E8m0(b->e);
      const std::uint32_t q = b->qs[j];
      y[j] = __float2half_rn(__fmul_rn(precision::E2m1(q & 0x0FU), scale));
      y[j + 16] = __float2half_rn(__fmul_rn(precision::E2m1(q >> 4U), scale));
    } else if constexpr (kType == GGML_TYPE_Q4_0) {
      const auto* b = reinterpret_cast<const block_q4_0*>(source) + block;
      const float d = __half2float(b->d);
      const int q = b->qs[j];
      y[j] = __float2half_rn(__fmul_rn(d, static_cast<float>((q & 0x0F) - 8)));
      y[j + 16] = __float2half_rn(__fmul_rn(d, static_cast<float>((q >> 4) - 8)));
    } else {
      const auto* b = reinterpret_cast<const block_q8_0*>(source) + block;
      const float d = __half2float(b->d);
      y[j] = __float2half_rn(__fmul_rn(d, static_cast<float>(b->qs[j])));
      y[j + 16] = __float2half_rn(__fmul_rn(d, static_cast<float>(b->qs[j + 16])));
    }
  }
  ggml_cuda_pdl_lc();
}

}  // namespace

std::expected<void, KernelFailure> KvDecodeF16(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckKvDecodeF16(node); !checked) {
    return checked;
  }
  const ggml_tensor* source = node->src[0];
  const auto elements = static_cast<std::uint32_t>(ggml_nelements(source));
  return launch.Run(base::Bytes(0), [node, source, elements](ggml_backend_cuda_context& context) {
    constexpr std::uint32_t kThreads = 256;
    const auto* x = static_cast<const char*>(source->data);
    auto* y = static_cast<__half*>(node->src[1]->data);
    if ((reinterpret_cast<std::uintptr_t>(y) & 7U) == 0U) {
      const std::uint32_t quads = elements / 4;
      const std::uint32_t blocks = (quads + kThreads - 1) / kThreads;
      const ggml_cuda_kernel_launch_params lp(dim3(blocks), dim3(kThreads), 0, context.stream());
      if (source->type == GGML_TYPE_NVFP4) {
        ggml_cuda_kernel_launch(KvDecodeF16VecKernel<GGML_TYPE_NVFP4>, lp, x, y, quads);
      } else if (source->type == GGML_TYPE_Q4_1) {
        ggml_cuda_kernel_launch(KvDecodeF16VecKernel<GGML_TYPE_Q4_1>, lp, x, y, quads);
      } else if (source->type == GGML_TYPE_MXFP4) {
        ggml_cuda_kernel_launch(KvDecodeF16VecKernel<GGML_TYPE_MXFP4>, lp, x, y, quads);
      } else if (source->type == GGML_TYPE_Q4_0) {
        ggml_cuda_kernel_launch(KvDecodeF16VecKernel<GGML_TYPE_Q4_0>, lp, x, y, quads);
      } else {
        ggml_cuda_kernel_launch(KvDecodeF16VecKernel<GGML_TYPE_Q8_0>, lp, x, y, quads);
      }
    } else {
      const std::uint32_t pairs = elements / 2;
      const std::uint32_t blocks = (pairs + kThreads - 1) / kThreads;
      const ggml_cuda_kernel_launch_params lp(dim3(blocks), dim3(kThreads), 0, context.stream());
      if (source->type == GGML_TYPE_NVFP4) {
        ggml_cuda_kernel_launch(KvDecodeF16Kernel<GGML_TYPE_NVFP4>, lp, x, y, pairs);
      } else if (source->type == GGML_TYPE_Q4_1) {
        ggml_cuda_kernel_launch(KvDecodeF16Kernel<GGML_TYPE_Q4_1>, lp, x, y, pairs);
      } else if (source->type == GGML_TYPE_MXFP4) {
        ggml_cuda_kernel_launch(KvDecodeF16Kernel<GGML_TYPE_MXFP4>, lp, x, y, pairs);
      } else if (source->type == GGML_TYPE_Q4_0) {
        ggml_cuda_kernel_launch(KvDecodeF16Kernel<GGML_TYPE_Q4_0>, lp, x, y, pairs);
      } else {
        ggml_cuda_kernel_launch(KvDecodeF16Kernel<GGML_TYPE_Q8_0>, lp, x, y, pairs);
      }
    }
  });
}

std::expected<void, KernelFailure> SetRowsQuant(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckSetRowsQuant(node); !checked) {
    return checked;
  }
  const std::array<const ggml_tensor*, 1> nodes = {node};
  return Launch(launch, nodes);
}

std::expected<void, KernelFailure> SetRowsQuantGroup(LaunchContext& launch,
                                                     std::span<ggml_tensor* const> nodes) {
  std::array<const ggml_tensor*, kSetRowsQuantGroupMax> checked{};
  if (nodes.size() > checked.size()) {
    return CheckSetRowsQuantGroup({});
  }
  std::copy(nodes.begin(), nodes.end(), checked.begin());
  const std::span<const ggml_tensor* const> group(checked.data(), nodes.size());
  if (auto result = CheckSetRowsQuantGroup(group); !result) {
    return result;
  }
  return Launch(launch, group);
}

}  // namespace llmp::kernels::ggml
