// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// Row-invariant quantized vector products (ops_ext.h MulMatVecQRows,
// D-092): GGML's MMVQ kernel (mmvq.cu at llama.cpp b29c606e2, MIT), with
// every output column computed by the arithmetic of GGML's one-column
// launch. Upstream's kernel picks its warps, rows per block and K-loop
// stride from the column count (calc_nwarps, calc_rows_per_block): on the
// GB10 a one-column product of Q8_0, Q4_K, Q5_K or Q6_K weights runs twice
// the warps of a two-to-four-column one, so a column's sums are added in a
// different order and a speculative verify's rows would differ in their
// last bits from the decode steps they stand for. Here the warps, rows per
// block, small-K and halved-iteration choices are always the one-column
// launch's; a block still reads its weight rows once and applies them to
// every column (the dense products), so a k+1-row verify streams the
// weights once. For mul_mat_id every token is its own one-column launch
// over grid z, as upstream's one-token path runs it.
//
// The kernel body, the parameter tables and the host arithmetic are
// upstream's (mmvq.cu:1-146, 452-770, 983-1130, 1404-1535), cut to the
// unfused path; only the column count's part in the launch configuration
// changes. The unit builds with GGML's device flags (-use_fast_math,
// -extended-lambda), as mmvq.cu does, so the same inline vec_dot code
// compiles to the same arithmetic.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <string>
#include <type_traits>
#include <utility>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/validate.h"
#include "kernels/ggml/validate_ext.h"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"

namespace llmp::kernels::ggml {
namespace {

// ---- From GGML's mmvq.cu (MIT) ----

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK
constexpr __host__ __device__ bool RowsShouldPrefetch(ggml_type type) {
  switch (type) {
    case GGML_TYPE_Q4_0:
    case GGML_TYPE_Q5_0:
    case GGML_TYPE_Q8_0:
    case GGML_TYPE_MXFP4:
    case GGML_TYPE_Q3_K:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
    case GGML_TYPE_IQ1_M:
    case GGML_TYPE_IQ4_NL:
    case GGML_TYPE_IQ4_XS:
      return true;
    default:
      return false;
  }
}

__device__ __forceinline__ void RowsPrefetchL2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}
#endif

using VecDot = float (*)(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                         const int& kbx, const int& iqs);

// The weight types llmpalooza's models bring to vector products.
constexpr __device__ VecDot RowsVecDot(ggml_type type) {
  switch (type) {
    case GGML_TYPE_Q4_0:
      return vec_dot_q4_0_q8_1;
    case GGML_TYPE_Q4_1:
      return vec_dot_q4_1_q8_1;
    case GGML_TYPE_Q5_0:
      return vec_dot_q5_0_q8_1;
    case GGML_TYPE_Q5_1:
      return vec_dot_q5_1_q8_1;
    case GGML_TYPE_IQ4_NL:
      return vec_dot_iq4_nl_q8_1;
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
    case GGML_TYPE_IQ2_S:
      return vec_dot_iq2_s_q8_1;
    case GGML_TYPE_IQ3_XXS:
      return vec_dot_iq3_xxs_q8_1;
    case GGML_TYPE_Q2_0:
      return vec_dot_q2_0_q8_1;
    case GGML_TYPE_Q3_K:
      return vec_dot_q3_K_q8_1;
    case GGML_TYPE_IQ1_S:
      return vec_dot_iq1_s_q8_1;
    case GGML_TYPE_IQ3_S:
      return vec_dot_iq3_s_q8_1;
    case GGML_TYPE_IQ4_XS:
      return vec_dot_iq4_xs_q8_1;
    case GGML_TYPE_NVFP4:
      return vec_dot_nvfp4_q8_1;
    default:
      return nullptr;
  }
}

constexpr __host__ __device__ int RowsVdr(ggml_type type) {
  switch (type) {
    case GGML_TYPE_Q4_0:
      return VDR_Q4_0_Q8_1_MMVQ;
    case GGML_TYPE_Q4_1:
      return VDR_Q4_1_Q8_1_MMVQ;
    case GGML_TYPE_Q5_0:
      return VDR_Q5_0_Q8_1_MMVQ;
    case GGML_TYPE_Q5_1:
      return VDR_Q5_1_Q8_1_MMVQ;
    case GGML_TYPE_IQ4_NL:
      return VDR_IQ4_NL_Q8_1_MMVQ;
    case GGML_TYPE_Q2_0:
      return VDR_Q2_0_Q8_1_MMVQ;
    case GGML_TYPE_Q3_K:
      return VDR_Q3_K_Q8_1_MMVQ;
    case GGML_TYPE_IQ2_S:
      return VDR_IQ2_S_Q8_1_MMVQ;
    case GGML_TYPE_IQ3_S:
      return VDR_IQ3_S_Q8_1_MMVQ;
    case GGML_TYPE_IQ4_XS:
      return VDR_IQ4_XS_Q8_1_MMVQ;
    case GGML_TYPE_NVFP4:
      return VDR_NVFP4_Q8_1_MMVQ;
    case GGML_TYPE_IQ1_S:
      return 1;  // pinned get_vdr_mmvq default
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
    default:
      return 1;
  }
}

enum RowsTable : std::uint8_t {
  kRowsGeneric = 0,
  kRowsTuring,
  kRowsGcn,
  kRowsRdna2,
  kRowsRdna3,
  kRowsRdna4,
  kRowsGb10
};

constexpr __device__ RowsTable RowsDeviceTable() {
#if defined(RDNA4)
  return kRowsRdna4;
#elif defined(RDNA3_0)
  return kRowsRdna3;
#elif defined(RDNA2) || defined(RDNA3_5)
  return kRowsRdna2;
#elif defined(GCN) || defined(CDNA)
  return kRowsGcn;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING && \
    __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
  return kRowsTuring;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK
  return kRowsGb10;
#else
  return kRowsGeneric;
#endif
}

RowsTable RowsHostTable(int cc) {
  if (GGML_CUDA_CC_IS_RDNA4(cc)) {
    return kRowsRdna4;
  }
  if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
    return kRowsRdna3;
  }
  if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc)) {
    return kRowsRdna2;
  }
  if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
    return kRowsGcn;
  }
  if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_TURING &&
      ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
    return kRowsTuring;
  }
  if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_DGX_SPARK) {
    return kRowsGb10;
  }
  return kRowsGeneric;
}

// calc_nwarps for one column (mmvq.cu:452-560 with ncols_dst = 1).
constexpr __host__ __device__ int RowsWarps(ggml_type type, RowsTable table, bool small_k,
                                            bool halve_iters) {
  switch (table) {
    case kRowsGeneric:
      return 4;
    case kRowsGcn:
      return 2;
    case kRowsRdna4:
      switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
          return 8;
        default:
          return 1;
      }
    case kRowsRdna3:
      switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
          return 8;
        case GGML_TYPE_Q6_K:
          return 2;
        case GGML_TYPE_IQ4_NL:
          return 8;
        default:
          return 1;
      }
    case kRowsTuring:
      switch (type) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
          return 2;
        default:
          return 4;
      }
    case kRowsGb10:
      if (!small_k && halve_iters) {
        switch (type) {
          case GGML_TYPE_Q4_0:
          case GGML_TYPE_Q4_1:
          case GGML_TYPE_Q5_0:
          case GGML_TYPE_Q5_1:
          case GGML_TYPE_Q8_0:
          case GGML_TYPE_Q4_K:
          case GGML_TYPE_Q5_K:
          case GGML_TYPE_Q6_K:
          case GGML_TYPE_IQ4_NL:
            return 8;
          default:
            break;
        }
      }
      return 4;
    case kRowsRdna2:
      break;
  }
  return 1;
}

// calc_rows_per_block for one column (llama.cpp v0.9.0): a second row per
// block for the low-bit types on the generic table (mmvq_two_rows_ncols1)
// and for IQ2_S and IQ3_S on the GB10's. A row's arithmetic does not
// depend on how many rows its block holds.
constexpr __host__ __device__ int RowsPerBlock(ggml_type type, RowsTable table, bool small_k,
                                               int nwarps) {
  if (table == kRowsGeneric || table == kRowsGcn || table == kRowsTuring || table == kRowsGb10) {
    if (small_k) {
      return nwarps;
    }
    if (table == kRowsGb10) {
      return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
    }
    const bool two_rows = type == GGML_TYPE_Q1_0 || type == GGML_TYPE_Q2_K ||
                          type == GGML_TYPE_Q3_K || type == GGML_TYPE_IQ1_S ||
                          type == GGML_TYPE_IQ1_M;
    return table == kRowsGeneric && two_rows ? 2 : 1;
  }
  return 1;
}

// mul_mat_vec_q<type, 1, false, small_k, halve_iters> (mmvq.cu:583-770),
// generalized to `ncols` columns that share each weight read, or with
// `per_token` to one token of a mul_mat_id per grid z. Every column's
// partial sums, their shared-memory reduction and the warp reduction are
// the one-column kernel's.
template <ggml_type type, int ncols, bool small_k, bool halve_iters, bool per_token>
__launch_bounds__(RowsWarps(type, RowsDeviceTable(), small_k, halve_iters) *
                      ggml_cuda_get_physical_warp_size(),
                  1) __global__
    void MulMatVecQRowsKernel(const void* vx_ptr, const void* vy_ptr, const int32_t* ids_ptr,
                              float* dst_ptr, const uint32_t ncols_x, const uint32_t nrows_x,
                              const uint3 nchannels_y, const uint32_t stride_row_x,
                              const uint32_t stride_col_y, const uint32_t stride_col_dst,
                              const uint3 channel_ratio, const uint32_t stride_channel_x,
                              const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
                              const uint3 sample_ratio, const uint32_t stride_sample_x,
                              const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
                              const uint32_t ids_stride) {
  const void* GGML_CUDA_RESTRICT vx = vx_ptr;
  const void* GGML_CUDA_RESTRICT vy = vy_ptr;
  const int32_t* GGML_CUDA_RESTRICT ids = ids_ptr;
  float* GGML_CUDA_RESTRICT dst = dst_ptr;

  constexpr int qk = ggml_cuda_type_traits<type>::qk;
  constexpr int qi = ggml_cuda_type_traits<type>::qi;
  constexpr int vdr = RowsVdr(type);
  constexpr RowsTable table_id = RowsDeviceTable();
  constexpr int nwarps = RowsWarps(type, table_id, small_k, halve_iters);
  constexpr int rows_per_cuda_block = RowsPerBlock(type, table_id, small_k, nwarps);
  constexpr int warp_size = ggml_cuda_get_physical_warp_size();

  constexpr VecDot vec_dot_q_cuda = RowsVecDot(type);

  const int tid = warp_size * threadIdx.y + threadIdx.x;
  const int row0 = rows_per_cuda_block * blockIdx.x;
  const int blocks_per_row_x = ncols_x / qk;
  constexpr int blocks_per_iter = vdr * nwarps * warp_size / qi;

  const uint32_t channel_dst = blockIdx.y;

  uint32_t channel_x;
  uint32_t channel_y;
  uint32_t sample_dst;

  ggml_cuda_pdl_sync();
  if constexpr (per_token) {
    // One token's one-column launch: its ids, activations and output.
    const uint32_t token = blockIdx.z;
    ids += token * ids_stride;
    vy = static_cast<const block_q8_1*>(vy) + token * stride_col_y;
    dst += token * stride_col_dst;
    channel_x = ids[channel_dst];
    channel_y = fastmodulo(channel_dst, nchannels_y);
    sample_dst = 0;
  } else {
    channel_x = fastdiv(channel_dst, channel_ratio);
    channel_y = channel_dst;
    sample_dst = blockIdx.z;
  }

  const uint32_t sample_x = fastdiv(sample_dst, sample_ratio);
  const uint32_t sample_y = sample_dst;

  // partial sum for each thread
  float tmp[ncols][rows_per_cuda_block] = {{0.0f}};

  const block_q8_1* y =
      ((const block_q8_1*)vy) + sample_y * stride_sample_y + channel_y * stride_channel_y;
  const int kbx_offset =
      sample_x * stride_sample_x + channel_x * stride_channel_x + row0 * stride_row_x;

  for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
    const int kby = kbx * (qk / QK8_1);  // y block index that aligns with kbx

    // x block quant index when casting the quants to int
    const int kqs = vdr * (tid % (qi / vdr));

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK
    // start the next iterations' weight loads early
    if constexpr (RowsShouldPrefetch(type)) {
      // loop iterations, not blocks; Q3_K and Q6_K keep the distance in
      // blocks they had with vdr 1 (llama.cpp v0.9.0)
      constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
      const int kbx_pf = kbx + pf_dist * blocks_per_iter;
      if (kbx_pf < blocks_per_row_x) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
          if (uint32_t(row0 + i) < nrows_x) {
            const size_t off =
                (size_t)(kbx_offset + i * stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
            RowsPrefetchL2((const char*)vx + off);
          }
        }
      }
    }
#endif

#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
      for (int i = 0; i < rows_per_cuda_block; ++i) {
        if (uint32_t(row0 + i) < nrows_x) {
          tmp[j][i] += vec_dot_q_cuda(vx, &y[j * stride_col_y + kby],
                                      kbx_offset + i * stride_row_x + kbx, kqs);
        }
      }
    }
  }

  __shared__ float tmp_shared[nwarps - 1 > 0 ? nwarps - 1 : 1][ncols][rows_per_cuda_block]
                             [warp_size];

  if (threadIdx.y > 0) {
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
      for (int i = 0; i < rows_per_cuda_block; ++i) {
        tmp_shared[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
      }
    }
  }
  __syncthreads();
  if (threadIdx.y > 0) {
    return;
  }

  dst += sample_dst * stride_sample_dst + channel_dst * stride_channel_dst + row0;

  // sum up partial sums and write back result
#pragma unroll
  for (int j = 0; j < ncols; ++j) {
#pragma unroll
    for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
      for (int l = 0; l < nwarps - 1; ++l) {
        tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
      }
      tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);

      if (threadIdx.x == i && uint32_t(row0 + i) < nrows_x) {
        dst[j * stride_col_dst + i] = tmp[j][i];
      }
    }
  }
}

// ---- llmpalooza ----

constexpr std::uint64_t kBlock = 256;  // the pool's block boundary (launch.h)

std::unexpected<KernelFailure> Rejected(std::string detail) {
  return std::unexpected(
      KernelFailure{.error = KernelError::kRejected, .detail = std::move(detail)});
}

bool RowsType(ggml_type type) { return IsQuantizedWeightType(type); }

// What the launch passes the kernel, as ggml_cuda_mul_mat_vec_q computes it
// (mmvq.cu:1484-1535).
struct RowsArgs {
  const void* vx = nullptr;
  const void* vy = nullptr;
  const int32_t* ids = nullptr;
  float* dst = nullptr;
  int ncols_x = 0;
  int nrows_x = 0;
  int columns = 0;  // dense: activation columns; per token: tokens
  int stride_row_x = 0;
  int stride_col_y = 0;
  int stride_col_dst = 0;
  int nchannels_x = 0;
  int nchannels_y = 0;
  int nchannels_dst = 0;
  int stride_channel_x = 0;
  int stride_channel_y = 0;
  int stride_channel_dst = 0;
  int nsamples_x = 0;
  int nsamples_dst = 0;
  int stride_sample_x = 0;
  int stride_sample_y = 0;
  int stride_sample_dst = 0;
  int ids_stride = 0;
};

template <ggml_type type, int ncols, bool small_k, bool halve_iters, bool per_token>
void LaunchRows(const RowsArgs& a, RowsTable table, int warp_size, cudaStream_t stream) {
  const int nwarps = RowsWarps(type, table, small_k, halve_iters);
  const int rpb = RowsPerBlock(type, table, small_k, nwarps);
  const int64_t nblocks = (a.nrows_x + rpb - 1) / rpb;
  const dim3 block_nums(static_cast<unsigned>(nblocks), static_cast<unsigned>(a.nchannels_dst),
                        static_cast<unsigned>(per_token ? a.columns : a.nsamples_dst));
  const dim3 block_dims(static_cast<unsigned>(warp_size), static_cast<unsigned>(nwarps), 1);
  const uint3 nchannels_y_fd =
      per_token ? init_fastdiv_values(static_cast<uint64_t>(a.nchannels_y)) : make_uint3(0, 0, 0);
  const uint3 channel_ratio_fd =
      per_token ? make_uint3(0, 0, 0)
                : init_fastdiv_values(static_cast<uint64_t>(a.nchannels_dst / a.nchannels_x));
  const uint3 sample_ratio_fd =
      init_fastdiv_values(static_cast<uint64_t>(a.nsamples_dst / a.nsamples_x));
  const ggml_cuda_kernel_launch_params params(block_nums, block_dims, 0, stream);
  ggml_cuda_kernel_launch(
      MulMatVecQRowsKernel<type, ncols, small_k, halve_iters, per_token>, params, a.vx, a.vy, a.ids,
      a.dst, static_cast<uint32_t>(a.ncols_x), static_cast<uint32_t>(a.nrows_x), nchannels_y_fd,
      static_cast<uint32_t>(a.stride_row_x), static_cast<uint32_t>(a.stride_col_y),
      static_cast<uint32_t>(a.stride_col_dst), channel_ratio_fd,
      static_cast<uint32_t>(a.stride_channel_x), static_cast<uint32_t>(a.stride_channel_y),
      static_cast<uint32_t>(a.stride_channel_dst), sample_ratio_fd,
      static_cast<uint32_t>(a.stride_sample_x), static_cast<uint32_t>(a.stride_sample_y),
      static_cast<uint32_t>(a.stride_sample_dst), static_cast<uint32_t>(a.ids_stride));
}

template <ggml_type type, bool small_k, bool halve_iters>
void SwitchColumns(const RowsArgs& a, bool per_token, RowsTable table, int warp_size,
                   cudaStream_t stream) {
  if (per_token) {
    LaunchRows<type, 1, small_k, halve_iters, true>(a, table, warp_size, stream);
    return;
  }
  constexpr int kChunk = 8;
  for (int col = 0; col < a.columns; col += kChunk) {
    const int chunk = std::min(kChunk, a.columns - col);
    RowsArgs slice = a;
    slice.vy =
        static_cast<const block_q8_1*>(a.vy) + (static_cast<std::int64_t>(col) * a.stride_col_y);
    slice.dst = a.dst + (static_cast<std::int64_t>(col) * a.stride_col_dst);
    slice.columns = chunk;
    switch (chunk) {
      case 1:
        LaunchRows<type, 1, small_k, halve_iters, false>(slice, table, warp_size, stream);
        break;
      case 2:
        LaunchRows<type, 2, small_k, halve_iters, false>(slice, table, warp_size, stream);
        break;
      case 3:
        LaunchRows<type, 3, small_k, halve_iters, false>(slice, table, warp_size, stream);
        break;
      case 4:
        LaunchRows<type, 4, small_k, halve_iters, false>(slice, table, warp_size, stream);
        break;
      case 5:
        LaunchRows<type, 5, small_k, halve_iters, false>(slice, table, warp_size, stream);
        break;
      case 6:
        LaunchRows<type, 6, small_k, halve_iters, false>(slice, table, warp_size, stream);
        break;
      case 7:
        LaunchRows<type, 7, small_k, halve_iters, false>(slice, table, warp_size, stream);
        break;
      default:
        LaunchRows<type, 8, small_k, halve_iters, false>(slice, table, warp_size, stream);
        break;
    }
  }
}

// Pinned should_use_small_k(1); shared by the original MMVQ read-footprint
// plan and our guarded row-invariant launch, so eligibility cannot drift.
bool SmallK(ggml_type type, RowsTable table, int cc, int blocks_per_row_x,
            int blocks_per_iter_1warp) {
  bool small_k = false;
  {
    const int nwarps = RowsWarps(type, table, false, false);
    small_k = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;
    const bool is_nvidia_turing_plus = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
    const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;
    const bool iq_slow_turing = type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S;
    const bool iq_slow_other = type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M ||
                               type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
                               type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS ||
                               type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_XS;
    const bool slow_pascal =
        type == GGML_TYPE_IQ3_S || type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K;
    if (is_nvidia_turing_plus) {
      if (iq_slow_turing) {
        small_k = false;
      }
    } else if (iq_slow_other || (is_nvidia_pascal_older && slow_pascal) ||
               GGML_CUDA_CC_IS_RDNA(cc)) {
      small_k = false;
    }
  }
  return small_k;
}

// mul_mat_vec_q_switch_ncols_dst's one-column case (mmvq.cu:1068-1130):
// the small-K and halved-iteration choices as ncols_dst = 1 makes them.
template <ggml_type type>
void LaunchType(const RowsArgs& a, bool per_token, int cc, int warp_size, cudaStream_t stream) {
  const RowsTable table = RowsHostTable(cc);
  constexpr int qk = ggml_cuda_type_traits<type>::qk;
  constexpr int qi = ggml_cuda_type_traits<type>::qi;
  constexpr int vdr = RowsVdr(type);
  const int blocks_per_row_x = a.ncols_x / qk;
  const int blocks_per_iter_1warp = vdr * warp_size / qi;

  const bool small_k = SmallK(type, table, cc, blocks_per_row_x, blocks_per_iter_1warp);
  // should_halve_iters: the GB10's wider block, never with ids.
  bool halve_iters = false;
  if (table == kRowsGb10 && !per_token) {
    const int blocks_per_iter = RowsWarps(type, table, false, false) * blocks_per_iter_1warp;
    const int iters = (blocks_per_row_x + blocks_per_iter - 1) / blocks_per_iter;
    const int iters_wide = (blocks_per_row_x + (blocks_per_iter * 2) - 1) / (blocks_per_iter * 2);
    const int idle = (iters_wide * 2) - iters;
    halve_iters = idle * 8 <= iters_wide * 2;
  }
  // Types the table does not promote would compile a second, identical
  // kernel (c_promoted).
  constexpr bool promoted =
      RowsWarps(type, kRowsGb10, false, true) != RowsWarps(type, kRowsGb10, false, false);
  if (small_k) {
    SwitchColumns<type, true, false>(a, per_token, table, warp_size, stream);
  } else if (halve_iters && promoted) {
    SwitchColumns<type, false, promoted>(a, per_token, table, warp_size, stream);
  } else {
    SwitchColumns<type, false, false>(a, per_token, table, warp_size, stream);
  }
}

void LaunchSwitchType(ggml_type type, const RowsArgs& a, bool per_token, int cc, int warp_size,
                      cudaStream_t stream) {
  switch (type) {
    case GGML_TYPE_Q4_0:
      LaunchType<GGML_TYPE_Q4_0>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_Q4_1:
      LaunchType<GGML_TYPE_Q4_1>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_Q5_0:
      LaunchType<GGML_TYPE_Q5_0>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_Q5_1:
      LaunchType<GGML_TYPE_Q5_1>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_IQ4_NL:
      LaunchType<GGML_TYPE_IQ4_NL>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_Q8_0:
      LaunchType<GGML_TYPE_Q8_0>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_Q2_K:
      LaunchType<GGML_TYPE_Q2_K>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_IQ2_XXS:
      LaunchType<GGML_TYPE_IQ2_XXS>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_MXFP4:
      LaunchType<GGML_TYPE_MXFP4>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_Q4_K:
      LaunchType<GGML_TYPE_Q4_K>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_Q5_K:
      LaunchType<GGML_TYPE_Q5_K>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_Q6_K:
      LaunchType<GGML_TYPE_Q6_K>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_IQ2_XS:
      LaunchType<GGML_TYPE_IQ2_XS>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_IQ2_S:
      LaunchType<GGML_TYPE_IQ2_S>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_IQ3_XXS:
      LaunchType<GGML_TYPE_IQ3_XXS>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_Q2_0:
      LaunchType<GGML_TYPE_Q2_0>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_Q3_K:
      LaunchType<GGML_TYPE_Q3_K>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_IQ1_S:
      LaunchType<GGML_TYPE_IQ1_S>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_IQ3_S:
      LaunchType<GGML_TYPE_IQ3_S>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_IQ4_XS:
      LaunchType<GGML_TYPE_IQ4_XS>(a, per_token, cc, warp_size, stream);
      break;
    case GGML_TYPE_NVFP4:
      LaunchType<GGML_TYPE_NVFP4>(a, per_token, cc, warp_size, stream);
      break;
    default:
      break;  // refused by the plan
  }
}

template <ggml_type type>
int OriginalRowBlock(int k, int cc, int warp_size) {
  const RowsTable table = RowsHostTable(cc);
  const int blocks = k / ggml_cuda_type_traits<type>::qk;
  const int per_warp = RowsVdr(type) * warp_size / ggml_cuda_type_traits<type>::qi;
  const bool small = SmallK(type, table, cc, blocks, per_warp);
  // A halved-iteration GB10 launch is considered only when !small_k,
  // whose row block does not depend on the promoted warp count.
  return RowsPerBlock(type, table, small, RowsWarps(type, table, small, false));
}

}  // namespace

int MmvqRowsPerBlock(const LaunchContext& launch, const ggml_tensor* node) {
  const auto& device = ggml_cuda_info().devices[launch.device()];
  const auto* w = node->src[0];
  const bool routed = node->op == GGML_OP_MUL_MAT_ID;
  const auto columns = routed ? node->ne[2] : node->src[1]->ne[1];
  if (columns > 1) {
    // The pinned dedicated MoE multi-token kernel uses two rows; dense
    // ncols2..8 uses two for generic/Turing/GB10 tables, one for RDNA.
    const auto table = RowsHostTable(device.cc);
    return routed || table == kRowsGeneric || table == kRowsGcn || table == kRowsTuring ||
                   table == kRowsGb10
               ? 2
               : 1;
  }
  switch (w->type) {
    case GGML_TYPE_Q4_0:
      return OriginalRowBlock<GGML_TYPE_Q4_0>(static_cast<int>(w->ne[0]), device.cc,
                                              device.warp_size);
    case GGML_TYPE_Q4_1:
      return OriginalRowBlock<GGML_TYPE_Q4_1>(static_cast<int>(w->ne[0]), device.cc,
                                              device.warp_size);
    case GGML_TYPE_Q5_0:
      return OriginalRowBlock<GGML_TYPE_Q5_0>(static_cast<int>(w->ne[0]), device.cc,
                                              device.warp_size);
    case GGML_TYPE_Q5_1:
      return OriginalRowBlock<GGML_TYPE_Q5_1>(static_cast<int>(w->ne[0]), device.cc,
                                              device.warp_size);
    case GGML_TYPE_IQ4_NL:
      return OriginalRowBlock<GGML_TYPE_IQ4_NL>(static_cast<int>(w->ne[0]), device.cc,
                                                device.warp_size);
    case GGML_TYPE_Q8_0:
      return OriginalRowBlock<GGML_TYPE_Q8_0>(static_cast<int>(w->ne[0]), device.cc,
                                              device.warp_size);
    case GGML_TYPE_Q2_K:
      return OriginalRowBlock<GGML_TYPE_Q2_K>(static_cast<int>(w->ne[0]), device.cc,
                                              device.warp_size);
    case GGML_TYPE_IQ2_XXS:
      return OriginalRowBlock<GGML_TYPE_IQ2_XXS>(static_cast<int>(w->ne[0]), device.cc,
                                                 device.warp_size);
    case GGML_TYPE_MXFP4:
      return OriginalRowBlock<GGML_TYPE_MXFP4>(static_cast<int>(w->ne[0]), device.cc,
                                               device.warp_size);
    case GGML_TYPE_Q4_K:
      return OriginalRowBlock<GGML_TYPE_Q4_K>(static_cast<int>(w->ne[0]), device.cc,
                                              device.warp_size);
    case GGML_TYPE_Q5_K:
      return OriginalRowBlock<GGML_TYPE_Q5_K>(static_cast<int>(w->ne[0]), device.cc,
                                              device.warp_size);
    case GGML_TYPE_Q6_K:
      return OriginalRowBlock<GGML_TYPE_Q6_K>(static_cast<int>(w->ne[0]), device.cc,
                                              device.warp_size);
    case GGML_TYPE_IQ2_XS:
      return OriginalRowBlock<GGML_TYPE_IQ2_XS>(static_cast<int>(w->ne[0]), device.cc,
                                                device.warp_size);
    case GGML_TYPE_IQ3_XXS:
      return OriginalRowBlock<GGML_TYPE_IQ3_XXS>(static_cast<int>(w->ne[0]), device.cc,
                                                 device.warp_size);
    case GGML_TYPE_Q2_0:
      return OriginalRowBlock<GGML_TYPE_Q2_0>(static_cast<int>(w->ne[0]), device.cc,
                                              device.warp_size);
    case GGML_TYPE_Q3_K:
      return OriginalRowBlock<GGML_TYPE_Q3_K>(static_cast<int>(w->ne[0]), device.cc,
                                              device.warp_size);
    case GGML_TYPE_IQ1_S:
      return OriginalRowBlock<GGML_TYPE_IQ1_S>(static_cast<int>(w->ne[0]), device.cc,
                                               device.warp_size);
    case GGML_TYPE_IQ2_S:
      return OriginalRowBlock<GGML_TYPE_IQ2_S>(static_cast<int>(w->ne[0]), device.cc,
                                               device.warp_size);
    case GGML_TYPE_IQ3_S:
      return OriginalRowBlock<GGML_TYPE_IQ3_S>(static_cast<int>(w->ne[0]), device.cc,
                                               device.warp_size);
    case GGML_TYPE_IQ4_XS:
      return OriginalRowBlock<GGML_TYPE_IQ4_XS>(static_cast<int>(w->ne[0]), device.cc,
                                                device.warp_size);
    case GGML_TYPE_NVFP4:
      return OriginalRowBlock<GGML_TYPE_NVFP4>(static_cast<int>(w->ne[0]), device.cc,
                                               device.warp_size);
    default:
      return 0;  // the ordinary plan rejects unknown geometry
  }
}

std::expected<std::uint64_t, KernelFailure> PlanMulMatVecQRows(const LaunchContext& launch,
                                                               const ggml_tensor* node) {
  (void)launch;
  if (node == nullptr || (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID)) {
    return Rejected("not a quantized product");
  }
  if (auto checked = node->op == GGML_OP_MUL_MAT_ID ? CheckMulMatIdQ(node) : CheckMulMatQ(node);
      !checked) {
    return std::unexpected(checked.error());
  }
  const ggml_tensor* weights = node->src[0];
  const ggml_tensor* input = node->src[1];
  if (!RowsType(weights->type)) {
    return Rejected(std::format("no row-invariant vector product for {} weights",
                                ggml_type_name(weights->type)));
  }
  if (node->op == GGML_OP_MUL_MAT_ID) {
    // Tokens over grid z, one sample; the selected experts over grid y.
    if (node->ne[2] < 1 || node->ne[2] > kRowsMaxColumns || node->ne[3] != 1 || input->ne[3] != 1 ||
        node->ne[1] > 65535) {
      return Rejected("a row-invariant expert product of 1 to 32 tokens, one sample");
    }
  } else if (input->ne[1] < 1 || input->ne[1] > kRowsMaxColumns || node->ne[2] > 65535 ||
             node->ne[3] > 65535) {
    return Rejected("a row-invariant vector product of 1 to 32 columns");
  }
  if (input->ne[2] * input->ne[3] > 65535) {
    return Rejected("the activations' quantization beyond its grid");
  }
  // The Q8_1 activations, as ggml_cuda_mul_mat_vec_q draws them.
  const std::int64_t padded = GGML_PAD(input->ne[0], MATRIX_ROW_PADDING);
  const auto bytes =
      static_cast<std::uint64_t>(input->ne[3] * input->ne[2] * input->ne[1] * padded) *
      sizeof(block_q8_1) / QK8_1;
  return (bytes + kBlock - 1) / kBlock * kBlock;
}

std::expected<void, KernelFailure> MulMatVecQRows(LaunchContext& launch, ggml_tensor* node) {
  auto scratch = PlanMulMatVecQRows(launch, node);
  if (!scratch) {
    return std::unexpected(scratch.error());
  }
  const int device = launch.device();
  return launch.Run(base::Bytes(*scratch), [node, device](ggml_backend_cuda_context& context) {
    const ggml_tensor* src0 = node->src[0];
    const ggml_tensor* src1 = node->src[1];
    const ggml_tensor* ids = node->op == GGML_OP_MUL_MAT_ID ? node->src[2] : nullptr;
    const ggml_tensor* dst = node;
    cudaStream_t stream = context.stream();
    const auto elements = [](std::size_t stride, const ggml_tensor* t) {
      return static_cast<std::int64_t>(stride / ggml_type_size(t->type));
    };
    const std::int64_t ne10 = src1->ne[0];
    const std::int64_t ne11 = src1->ne[1];
    const std::int64_t ne12 = src1->ne[2];
    const std::int64_t ne13 = src1->ne[3];
    const std::int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(
        context.pool(),
        static_cast<std::size_t>(ne13 * ne12 * ne11 * ne10_padded) * sizeof(block_q8_1) / QK8_1);
    quantize_row_q8_1_cuda(static_cast<const float*>(src1->data), src1_q8_1.get(), ne10,
                           elements(src1->nb[1], src1), elements(src1->nb[2], src1),
                           elements(src1->nb[3], src1), ne10_padded, ne11, ne12, ne13, stream);
    const std::int64_t s01 = elements(src0->nb[1], src0);
    const std::int64_t s11 = ne10_padded / QK8_1;
    const std::int64_t s1 = elements(dst->nb[1], dst);
    const std::int64_t s02 = elements(src0->nb[2], src0);
    const std::int64_t s2 = elements(dst->nb[2], dst);
    const std::int64_t s03 = elements(src0->nb[3], src0);
    const std::int64_t s3 = elements(dst->nb[3], dst);
    const std::int64_t s12 = ne11 * s11;
    const std::int64_t s13 = ne12 * s12;
    const bool has_ids = ids != nullptr;

    RowsArgs a;
    a.vx = src0->data;
    a.vy = src1_q8_1.get();
    a.ids = has_ids ? static_cast<const int32_t*>(ids->data) : nullptr;
    a.dst = static_cast<float*>(node->data);
    a.ncols_x = static_cast<int>(src0->ne[0]);
    a.nrows_x = static_cast<int>(src0->ne[1]);
    a.columns = static_cast<int>(has_ids ? dst->ne[2] : dst->ne[1]);
    a.stride_row_x = static_cast<int>(s01);
    a.stride_col_y = static_cast<int>(has_ids ? s12 : s11);
    a.stride_col_dst = static_cast<int>(has_ids ? s2 : s1);
    a.nchannels_x = static_cast<int>(src0->ne[2]);
    a.nchannels_y = static_cast<int>(has_ids ? ne11 : ne12);
    a.nchannels_dst = static_cast<int>(has_ids ? dst->ne[1] : dst->ne[2]);
    a.stride_channel_x = static_cast<int>(s02);
    a.stride_channel_y = static_cast<int>(has_ids ? s11 : s12);
    a.stride_channel_dst = static_cast<int>(has_ids ? s1 : s2);
    a.nsamples_x = static_cast<int>(src0->ne[3]);
    a.nsamples_dst = static_cast<int>(dst->ne[3]);
    a.stride_sample_x = static_cast<int>(s03);
    a.stride_sample_y = static_cast<int>(s13);
    a.stride_sample_dst = static_cast<int>(s3);
    a.ids_stride = has_ids ? static_cast<int>(elements(ids->nb[1], ids)) : 0;
    const auto& info = ggml_cuda_info().devices[device];
    LaunchSwitchType(src0->type, a, has_ids, info.cc, info.warp_size, stream);
  });
}

namespace {

template <int kRows, int kBlockSize>
__global__ void F16Vec128OneRowKernel(const half* __restrict__ weights,
                                      const float* __restrict__ input,
                                      const float* __restrict__ bias, float* __restrict__ dst,
                                      int k, int n) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int ncols8 = k >> 3;
  const int stride_y4 = k >> 2;
  const auto* x8 = reinterpret_cast<const uint4*>(weights + static_cast<std::int64_t>(row) * k);
  const auto* y4 = reinterpret_cast<const float4*>(input);
  float sum[kRows];
#pragma unroll
  for (int j = 0; j < kRows; ++j) sum[j] = 0.0F;
  for (int col8 = tid; col8 < ncols8; col8 += kBlockSize) {
    const uint4 ux = x8[col8];
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&ux.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&ux.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&ux.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&ux.w));
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      const float4 ya = y4[static_cast<std::int64_t>(j) * stride_y4 + col8 * 2];
      const float4 yb = y4[static_cast<std::int64_t>(j) * stride_y4 + col8 * 2 + 1];
      sum[j] = fmaf(f0.x, ya.x, sum[j]);
      sum[j] = fmaf(f0.y, ya.y, sum[j]);
      sum[j] = fmaf(f1.x, ya.z, sum[j]);
      sum[j] = fmaf(f1.y, ya.w, sum[j]);
      sum[j] = fmaf(f2.x, yb.x, sum[j]);
      sum[j] = fmaf(f2.y, yb.y, sum[j]);
      sum[j] = fmaf(f3.x, yb.z, sum[j]);
      sum[j] = fmaf(f3.y, yb.w, sum[j]);
    }
  }
  __shared__ float smem[kRows][kBlockSize / 32];
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    float v = sum[j];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffU, v, off);
    if (lane == 0) smem[j][warp] = v;
  }
  __syncthreads();
  if (warp == 0) {
    const float b_val = bias != nullptr ? bias[row] : 0.0F;
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      float v = (lane < kBlockSize / 32) ? smem[j][lane] : 0.0F;
#pragma unroll
      for (int off = kBlockSize / 64; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffU, v, off);
      }
      if (lane == 0) dst[static_cast<std::int64_t>(j) * n + row] = v + b_val;
    }
  }
}

template <int kRows, int kBlockSize>
__global__ void F16Vec128TwoRowKernel(const half* __restrict__ weights,
                                      const float* __restrict__ input,
                                      const float* __restrict__ bias, float* __restrict__ dst,
                                      int k, int n) {
  const int row0 = static_cast<int>(blockIdx.x) * 2;
  const int tid = static_cast<int>(threadIdx.x);
  const int ncols8 = k >> 3;
  const int stride_y4 = k >> 2;
  const auto* x8_0 = reinterpret_cast<const uint4*>(weights + static_cast<std::int64_t>(row0) * k);
  const auto* x8_1 =
      reinterpret_cast<const uint4*>(weights + static_cast<std::int64_t>(row0 + 1) * k);
  const auto* y4 = reinterpret_cast<const float4*>(input);
  float sum0[kRows];
  float sum1[kRows];
#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    sum0[j] = 0.0F;
    sum1[j] = 0.0F;
  }
  for (int col8 = tid; col8 < ncols8; col8 += kBlockSize) {
    const uint4 u0 = x8_0[col8];
    const uint4 u1 = x8_1[col8];
    const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&u0.x));
    const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&u0.y));
    const float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&u0.z));
    const float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&u0.w));
    const float2 b0 = __half22float2(*reinterpret_cast<const half2*>(&u1.x));
    const float2 b1 = __half22float2(*reinterpret_cast<const half2*>(&u1.y));
    const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(&u1.z));
    const float2 b3 = __half22float2(*reinterpret_cast<const half2*>(&u1.w));
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      const float4 ya = y4[static_cast<std::int64_t>(j) * stride_y4 + col8 * 2];
      const float4 yb = y4[static_cast<std::int64_t>(j) * stride_y4 + col8 * 2 + 1];
      sum0[j] = fmaf(a0.x, ya.x, sum0[j]);
      sum1[j] = fmaf(b0.x, ya.x, sum1[j]);
      sum0[j] = fmaf(a0.y, ya.y, sum0[j]);
      sum1[j] = fmaf(b0.y, ya.y, sum1[j]);
      sum0[j] = fmaf(a1.x, ya.z, sum0[j]);
      sum1[j] = fmaf(b1.x, ya.z, sum1[j]);
      sum0[j] = fmaf(a1.y, ya.w, sum0[j]);
      sum1[j] = fmaf(b1.y, ya.w, sum1[j]);
      sum0[j] = fmaf(a2.x, yb.x, sum0[j]);
      sum1[j] = fmaf(b2.x, yb.x, sum1[j]);
      sum0[j] = fmaf(a2.y, yb.y, sum0[j]);
      sum1[j] = fmaf(b2.y, yb.y, sum1[j]);
      sum0[j] = fmaf(a3.x, yb.z, sum0[j]);
      sum1[j] = fmaf(b3.x, yb.z, sum1[j]);
      sum0[j] = fmaf(a3.y, yb.w, sum0[j]);
      sum1[j] = fmaf(b3.y, yb.w, sum1[j]);
    }
  }
  __shared__ float smem0[kRows][kBlockSize / 32];
  __shared__ float smem1[kRows][kBlockSize / 32];
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    float v0 = sum0[j];
    float v1 = sum1[j];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v0 += __shfl_xor_sync(0xffffffffU, v0, off);
      v1 += __shfl_xor_sync(0xffffffffU, v1, off);
    }
    if (lane == 0) {
      smem0[j][warp] = v0;
      smem1[j][warp] = v1;
    }
  }
  __syncthreads();
  if (warp == 0) {
    const float bv0 = bias != nullptr ? bias[row0] : 0.0F;
    const float bv1 = bias != nullptr ? bias[row0 + 1] : 0.0F;
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      float v0 = (lane < kBlockSize / 32) ? smem0[j][lane] : 0.0F;
      float v1 = (lane < kBlockSize / 32) ? smem1[j][lane] : 0.0F;
#pragma unroll
      for (int off = kBlockSize / 64; off > 0; off >>= 1) {
        v0 += __shfl_xor_sync(0xffffffffU, v0, off);
        v1 += __shfl_xor_sync(0xffffffffU, v1, off);
      }
      if (lane == 0) {
        dst[static_cast<std::int64_t>(j) * n + row0] = v0 + bv0;
        dst[static_cast<std::int64_t>(j) * n + row0 + 1] = v1 + bv1;
      }
    }
  }
}

template <int kRows>
void LaunchF16Vec128(const half* weights, const float* input, const float* bias, float* dst, int k,
                     int n, cudaStream_t stream) {
  if ((n & 1) == 0 && n <= 16384) {
    if (k <= 2048) {
      F16Vec128TwoRowKernel<kRows, 128>
          <<<static_cast<unsigned int>(n / 2), 128, 0, stream>>>(weights, input, bias, dst, k, n);
    } else {
      F16Vec128TwoRowKernel<kRows, 256>
          <<<static_cast<unsigned int>(n / 2), 256, 0, stream>>>(weights, input, bias, dst, k, n);
    }
  } else {
    if (k <= 2048) {
      F16Vec128OneRowKernel<kRows, 128>
          <<<static_cast<unsigned int>(n), 128, 0, stream>>>(weights, input, bias, dst, k, n);
    } else {
      F16Vec128OneRowKernel<kRows, 256>
          <<<static_cast<unsigned int>(n), 256, 0, stream>>>(weights, input, bias, dst, k, n);
    }
  }
}

void DispatchF16Vec128(const half* weights, const float* input, const float* bias, float* dst,
                       int k, int n, int rows, cudaStream_t stream) {
  constexpr int kChunk = 8;
  for (int col = 0; col < rows; col += kChunk) {
    const int chunk = std::min(kChunk, rows - col);
    const float* chunk_in = input + (static_cast<std::int64_t>(col) * k);
    float* chunk_dst = dst + (static_cast<std::int64_t>(col) * n);
    switch (chunk) {
      case 1:
        LaunchF16Vec128<1>(weights, chunk_in, bias, chunk_dst, k, n, stream);
        break;
      case 2:
        LaunchF16Vec128<2>(weights, chunk_in, bias, chunk_dst, k, n, stream);
        break;
      case 3:
        LaunchF16Vec128<3>(weights, chunk_in, bias, chunk_dst, k, n, stream);
        break;
      case 4:
        LaunchF16Vec128<4>(weights, chunk_in, bias, chunk_dst, k, n, stream);
        break;
      case 5:
        LaunchF16Vec128<5>(weights, chunk_in, bias, chunk_dst, k, n, stream);
        break;
      case 6:
        LaunchF16Vec128<6>(weights, chunk_in, bias, chunk_dst, k, n, stream);
        break;
      case 7:
        LaunchF16Vec128<7>(weights, chunk_in, bias, chunk_dst, k, n, stream);
        break;
      default:
        LaunchF16Vec128<8>(weights, chunk_in, bias, chunk_dst, k, n, stream);
        break;
    }
  }
}

}  // namespace

std::expected<void, KernelFailure> MulMatVecFRows(LaunchContext& launch, ggml_tensor* node) {
  static_assert(kRowsMaxColumns == kFloatVectorMaxColumns);
  if (auto checked = CheckMulMatVecFRows(node); !checked) return checked;
  (void)launch;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* w = node->src[0];
    const ggml_tensor* x = node->src[1];
    if (w->type == GGML_TYPE_F16 && x->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
        w->ne[2] == 1 && w->ne[3] == 1 && x->ne[2] == 1 && x->ne[3] == 1 && (w->ne[0] % 8) == 0 &&
        ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(node) &&
        (reinterpret_cast<std::uintptr_t>(w->data) % 16) == 0 &&
        (reinterpret_cast<std::uintptr_t>(x->data) % 16) == 0) {
      DispatchF16Vec128(static_cast<const half*>(w->data), static_cast<const float*>(x->data),
                        nullptr, static_cast<float*>(node->data), static_cast<int>(w->ne[0]),
                        static_cast<int>(w->ne[1]), static_cast<int>(x->ne[1]), context.stream());
      CUDA_CHECK(cudaGetLastError());
      return;
    }
    const std::int64_t total_cols = x->ne[1];
    constexpr std::int64_t kChunk = 8;
    if (total_cols <= kChunk) {
      ggml_cuda_mul_mat_vec_f(context, node->src[0], node->src[1], nullptr, node);
      return;
    }
    for (std::int64_t col = 0; col < total_cols; col += kChunk) {
      const std::int64_t chunk = std::min(kChunk, total_cols - col);
      ggml_tensor x_slice = *x;
      x_slice.ne[1] = chunk;
      x_slice.data = static_cast<char*>(x->data) + (static_cast<std::size_t>(col) * x->nb[1]);
      ggml_tensor dst_slice = *node;
      dst_slice.ne[1] = chunk;
      dst_slice.data =
          static_cast<char*>(node->data) + (static_cast<std::size_t>(col) * node->nb[1]);
      dst_slice.src[0] = node->src[0];
      dst_slice.src[1] = &x_slice;
      ggml_cuda_mul_mat_vec_f(context, node->src[0], &x_slice, nullptr, &dst_slice);
    }
  });
}

std::expected<void, KernelFailure> RunMulMatF16VecBias(LaunchContext& launch, ggml_tensor* mm,
                                                       ggml_tensor* add) {
  if (auto checked = CheckMulMatF16VecBias(mm, add); !checked) return checked;
  const auto unwrap = [](const ggml_tensor* p) {
    while (p != nullptr && p->op == GGML_OP_RESHAPE && p->view_src != nullptr) p = p->view_src;
    return p;
  };
  const ggml_tensor* bias = unwrap(add->src[0]) == mm ? add->src[1] : add->src[0];
  return launch.Run(base::Bytes(0), [mm, add, bias](ggml_backend_cuda_context& context) {
    const ggml_tensor* w = mm->src[0];
    const ggml_tensor* x = mm->src[1];
    DispatchF16Vec128(static_cast<const half*>(w->data), static_cast<const float*>(x->data),
                      static_cast<const float*>(bias->data), static_cast<float*>(add->data),
                      static_cast<int>(w->ne[0]), static_cast<int>(w->ne[1]),
                      static_cast<int>(x->ne[1]), context.stream());
    CUDA_CHECK(cudaGetLastError());
  });
}

namespace {

template <typename WeightT>
__device__ __forceinline__ float2 UnpackFloat16Pair(uint32_t bits);

template <>
__device__ __forceinline__ float2 UnpackFloat16Pair<nv_bfloat16>(uint32_t bits) {
  return __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&bits));
}

template <>
__device__ __forceinline__ float2 UnpackFloat16Pair<half>(uint32_t bits) {
  return __half22float2(*reinterpret_cast<const half2*>(&bits));
}

__device__ __forceinline__ void Bf16PdlSync() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  asm volatile("" : : : "memory");
}

__device__ __forceinline__ void Bf16PdlLc() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ std::uint64_t MakeBf16L2EvictFirstPolicy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  std::uint64_t policy = 0ULL;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
#else
  return 0ULL;
#endif
}

template <bool kEvictFirst>
__device__ __forceinline__ uint4 LoadFloat16Vec128(const uint4* ptr, std::uint64_t l2_policy) {
  if constexpr (kEvictFirst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 out;
    asm volatile(
        "ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 "
        "{%0, %1, %2, %3}, [%4], %5;"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr), "l"(l2_policy));
    return out;
#else
    (void)l2_policy;
    return __ldcs(ptr);
#endif
  } else {
    (void)l2_policy;
    return *ptr;
  }
}

template <typename WeightT, int kRows>
__device__ __forceinline__ void AccumulateVec128RowSmem(uint4 u, const float4* smem_f4,
                                                        int local_col8, int stride_smem_f4,
                                                        float (&sum_row)[kRows]) {
  {
    const float2 f0 = UnpackFloat16Pair<WeightT>(u.x);
    const float2 f1 = UnpackFloat16Pair<WeightT>(u.y);
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      const float4 ya = smem_f4[j * stride_smem_f4 + local_col8 * 2];
      sum_row[j] = fmaf(f0.x, ya.x, sum_row[j]);
      sum_row[j] = fmaf(f0.y, ya.y, sum_row[j]);
      sum_row[j] = fmaf(f1.x, ya.z, sum_row[j]);
      sum_row[j] = fmaf(f1.y, ya.w, sum_row[j]);
    }
  }
  {
    const float2 f2 = UnpackFloat16Pair<WeightT>(u.z);
    const float2 f3 = UnpackFloat16Pair<WeightT>(u.w);
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      const float4 yb = smem_f4[j * stride_smem_f4 + local_col8 * 2 + 1];
      sum_row[j] = fmaf(f2.x, yb.x, sum_row[j]);
      sum_row[j] = fmaf(f2.y, yb.y, sum_row[j]);
      sum_row[j] = fmaf(f3.x, yb.z, sum_row[j]);
      sum_row[j] = fmaf(f3.y, yb.w, sum_row[j]);
    }
  }
}

// Warp-cooperative SMEM-x + 2-stage rolling register-pipelined BF16/F16 GEMV
// with PDL and optional fused F32 residual add epilogue.
// 1 warp (32 lanes) owns kOutRows output rows (zero __syncthreads() in
// K-reduction, zero cross-warp reduction). Every lane steps 256 elements per
// warp-step (32 lanes * 8 BF16s) in identical order regardless of kRows or
// kOutRows, preserving bit-exact row invariance.
// Rolling pipeline: each u[r] is prefetched for step+1 immediately after its
// FMAs for step complete, overlapping loads across the other kOutRows-1 rows
// while keeping register count <= 64 (0 spills, 3+ CTAs/SM).
// RE-069: no __restrict__ on PDL kernel pointer parameters, and Bf16PdlSync()
// executes before any global memory load.
template <typename WeightT, int kRows, int kOutRows, int kWarps, bool kEvictFirst,
          bool kHasResidual>
__global__ void __launch_bounds__(kWarps * 32,
                                  (kRows * kOutRows >= 12 || (kRows >= 3 && kEvictFirst) ||
                                   (std::is_same_v<WeightT, half> && kRows == 3))
                                      ? ((kWarps == 8) ? 3 : 6)
                                      : ((kWarps == 8) ? 4 : 8))
    Float16WarpVecPdlKernel(const WeightT* weights, const float* input, const float* residual,
                            float* dst, int k, int n, int residual_rows) {
  constexpr int kBlockSize = kWarps * 32;
  constexpr int kTileK = (kRows <= 2) ? 4096 : (kRows <= 4) ? 2048 : 1024;
  constexpr int kStrideSmemF4 = kTileK >> 2;

  __shared__ alignas(16) float x_smem[kRows][kTileK];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row0 = (static_cast<int>(blockIdx.x) * kWarps + warp) * kOutRows;
  const int row_stride8 = k >> 3;
  const int stride_in_f4 = k >> 2;
  const auto* in_f4 = reinterpret_cast<const float4*>(input);
  auto* smem_f4 = reinterpret_cast<float4*>(x_smem);
  const auto* x8_base =
      (row0 < n) ? reinterpret_cast<const uint4*>(weights + static_cast<std::int64_t>(row0) * k)
                 : nullptr;

  float sum[kOutRows][kRows];
#pragma unroll
  for (int r = 0; r < kOutRows; ++r) {
#pragma unroll
    for (int j = 0; j < kRows; ++j) sum[r][j] = 0.0F;
  }

  const std::uint64_t l2_policy = kEvictFirst ? MakeBf16L2EvictFirstPolicy() : 0ULL;

  Bf16PdlSync();

#pragma unroll 1
  for (int tile_k0 = 0; tile_k0 < k; tile_k0 += kTileK) {
    if (tile_k0 > 0) __syncthreads();
    const int tile_elems = (k - tile_k0 < kTileK) ? (k - tile_k0) : kTileK;
    const int tile_f4 = tile_elems >> 2;
    const int tile_k0_f4 = tile_k0 >> 2;
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      const float4* src_row = in_f4 + static_cast<std::int64_t>(j) * stride_in_f4 + tile_k0_f4;
      float4* dst_row = smem_f4 + j * kStrideSmemF4;
      for (int idx = tid; idx < tile_f4; idx += kBlockSize) {
        dst_row[idx] = src_row[idx];
      }
    }
    __syncthreads();

    const int tile_cols8 = tile_elems >> 3;
    const int base_col8 = tile_k0 >> 3;
    if (row0 < n && lane < tile_cols8) {
      auto load_row = [&](int r, int col8) -> uint4 {
        const std::ptrdiff_t row_off =
            (row0 + r < n) ? static_cast<std::ptrdiff_t>(r) * row_stride8 : 0;
        return LoadFloat16Vec128<kEvictFirst>(x8_base + row_off + base_col8 + col8, l2_policy);
      };
      if constexpr (kRows * kOutRows >= 16) {
#pragma unroll 1
        for (int local_col8 = lane; local_col8 < tile_cols8; local_col8 += 32) {
#pragma unroll
          for (int r = 0; r < kOutRows; ++r) {
            const uint4 u_cur = load_row(r, local_col8);
            AccumulateVec128RowSmem<WeightT, kRows>(u_cur, smem_f4, local_col8, kStrideSmemF4,
                                                    sum[r]);
          }
        }
      } else {
        uint4 u_cur = load_row(0, lane);
#pragma unroll 1
        for (int local_col8 = lane; local_col8 < tile_cols8; local_col8 += 32) {
          const int next_col8 = local_col8 + 32;
#pragma unroll
          for (int r = 0; r < kOutRows; ++r) {
            uint4 u_next = {};
            if (r + 1 < kOutRows) {
              u_next = load_row(r + 1, local_col8);
            } else if (next_col8 < tile_cols8) {
              u_next = load_row(0, next_col8);
            }
            AccumulateVec128RowSmem<WeightT, kRows>(u_cur, smem_f4, local_col8, kStrideSmemF4,
                                                    sum[r]);
            u_cur = u_next;
          }
        }
      }
    }
  }

  Bf16PdlLc();

  if (row0 < n) {
#pragma unroll
    for (int r = 0; r < kOutRows; ++r) {
#pragma unroll
      for (int j = 0; j < kRows; ++j) {
        float v = sum[r][j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffU, v, off);
        if (lane == 0 && row0 + r < n) {
          if constexpr (kHasResidual) {
            const int res_row = (residual_rows == 1) ? 0 : j;
            v += residual[static_cast<std::int64_t>(res_row) * n + row0 + r];
          }
          dst[static_cast<std::int64_t>(j) * n + row0 + r] = v;
        }
      }
    }
  }
}

// Sub-warp small-K (8 <= k < 256, k % 8 == 0) BF16/F16 GEMV with SMEM x and
// PDL: 8 lanes per output row (64 BF16s = 128 B cache line per step), 32 output
// rows per 256-thread CTA, 3-step warp-shuffle reduction.
// RE-069: no __restrict__ on PDL kernel pointer parameters, and Bf16PdlSync()
// executes before any global memory load.
template <typename WeightT, int kRows, bool kEvictFirst, bool kHasResidual>
__global__ void __launch_bounds__(256, 3)
    Float16SubWarpSmallKPdlKernel(const WeightT* weights, const float* input, const float* residual,
                                  float* dst, int k, int n, int residual_rows) {
  constexpr int kStrideSmemF4 = 64;  // 256 floats / 4
  __shared__ alignas(16) float x_smem[kRows][256];

  const int tid = static_cast<int>(threadIdx.x);
  const int sub_warp = tid >> 3;
  const int sub_lane = tid & 7;
  const int out_row = static_cast<int>(blockIdx.x) * 32 + sub_warp;
  const int ncols4 = k >> 2;
  const int ncols8 = k >> 3;
  const auto* in_f4 = reinterpret_cast<const float4*>(input);
  auto* smem_f4 = reinterpret_cast<float4*>(x_smem);

  const std::uint64_t l2_policy = kEvictFirst ? MakeBf16L2EvictFirstPolicy() : 0ULL;

  Bf16PdlSync();

#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    if (tid < ncols4) {
      smem_f4[j * kStrideSmemF4 + tid] = in_f4[static_cast<std::int64_t>(j) * ncols4 + tid];
    }
  }
  __syncthreads();

  float sum[kRows];
#pragma unroll
  for (int j = 0; j < kRows; ++j) sum[j] = 0.0F;

  if (out_row < n) {
    const auto* w8 =
        reinterpret_cast<const uint4*>(weights + static_cast<std::int64_t>(out_row) * k);
    for (int col8 = sub_lane; col8 < ncols8; col8 += 8) {
      const uint4 u = LoadFloat16Vec128<kEvictFirst>(w8 + col8, l2_policy);
      AccumulateVec128RowSmem<WeightT, kRows>(u, smem_f4, col8, kStrideSmemF4, sum);
    }
  }

  Bf16PdlLc();

#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    float v = sum[j];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffU, v, off);
    if (sub_lane == 0 && out_row < n) {
      if constexpr (kHasResidual) {
        const int res_row = (residual_rows == 1) ? 0 : j;
        v += residual[static_cast<std::int64_t>(res_row) * n + out_row];
      }
      dst[static_cast<std::int64_t>(j) * n + out_row] = v;
    }
  }
}

template <typename KernelFn, typename WeightT>
void LaunchFloat16Pdl(KernelFn fn, unsigned int blocks, unsigned int threads, int device,
                      cudaStream_t stream, const WeightT* weights, const float* input,
                      const float* residual, float* dst, int k, int n, int residual_rows) {
  bool pdl = false;
  if (device >= 0) {
    static std::array<std::atomic<int>, 16> cache{};
    const auto dev_idx = static_cast<std::size_t>(device);
    const int cached = device < 16 ? cache[dev_idx].load(std::memory_order_relaxed) : 0;
    if (cached != 0) {
      pdl = cached == 2;
    } else {
      cudaFuncAttributes attr{};
      int major = 0;
      pdl = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) ==
                cudaSuccess &&
            major >= 9 && cudaFuncGetAttributes(&attr, fn) == cudaSuccess &&
            attr.binaryVersion >= 90 && attr.ptxVersion >= 90;
      if (device < 16) cache[dev_idx].store(pdl ? 2 : 1, std::memory_order_relaxed);
    }
  }
  if (pdl) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(blocks);
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    if (cudaLaunchKernelEx(&cfg, fn, weights, input, residual, dst, k, n, residual_rows) ==
        cudaSuccess) {
      return;
    }
    (void)cudaGetLastError();
  }
  fn<<<blocks, threads, 0, stream>>>(weights, input, residual, dst, k, n, residual_rows);
}

template <typename WeightT, int kRows, bool kEvictFirst, bool kHasResidual>
void LaunchFloat16Vec128Impl(const WeightT* weights, const float* input, const float* residual,
                             float* dst, int k, int n, int residual_rows, int device,
                             cudaStream_t stream) {
  if (k < 256) {
    LaunchFloat16Pdl(Float16SubWarpSmallKPdlKernel<WeightT, kRows, kEvictFirst, kHasResidual>,
                     static_cast<unsigned int>((n + 31) / 32), 256U, device, stream, weights, input,
                     residual, dst, k, n, residual_rows);
    return;
  }
  if constexpr (kRows <= 4) {
    if (n >= 4096) {
      LaunchFloat16Pdl(Float16WarpVecPdlKernel<WeightT, kRows, 4, 8, kEvictFirst, kHasResidual>,
                       static_cast<unsigned int>((n + 31) / 32), 256U, device, stream, weights,
                       input, residual, dst, k, n, residual_rows);
      return;
    }
    if (n >= 512) {
      LaunchFloat16Pdl(Float16WarpVecPdlKernel<WeightT, kRows, 4, 4, kEvictFirst, kHasResidual>,
                       static_cast<unsigned int>((n + 15) / 16), 128U, device, stream, weights,
                       input, residual, dst, k, n, residual_rows);
      return;
    }
  }
  LaunchFloat16Pdl(Float16WarpVecPdlKernel<WeightT, kRows, 2, 4, kEvictFirst, kHasResidual>,
                   static_cast<unsigned int>((n + 7) / 8), 128U, device, stream, weights, input,
                   residual, dst, k, n, residual_rows);
}

template <typename WeightT, int kRows, bool kHasResidual>
void LaunchFloat16Vec128(const WeightT* weights, const float* input, const float* residual,
                         float* dst, int k, int n, int residual_rows, int device,
                         cudaStream_t stream) {
  if constexpr (kRows <= 4) {
    const std::uint64_t weight_bytes =
        static_cast<std::uint64_t>(k) * static_cast<std::uint64_t>(n) * sizeof(WeightT);
    if (weight_bytes > (4ULL << 20)) {
      LaunchFloat16Vec128Impl<WeightT, kRows, true, kHasResidual>(weights, input, residual, dst, k,
                                                                  n, residual_rows, device, stream);
      return;
    }
  }
  LaunchFloat16Vec128Impl<WeightT, kRows, false, kHasResidual>(weights, input, residual, dst, k, n,
                                                               residual_rows, device, stream);
}

template <typename WeightT, bool kHasResidual>
void DispatchFloat16Vec128(const WeightT* weights, const float* input, const float* residual,
                           float* dst, int k, int n, int rows, int residual_rows, int device,
                           cudaStream_t stream) {
  constexpr int kChunk = kHasResidual ? 4 : 8;
  for (int col = 0; col < rows; col += kChunk) {
    const int chunk = std::min(kChunk, rows - col);
    const float* chunk_in = input + (static_cast<std::int64_t>(col) * k);
    const float* chunk_res =
        kHasResidual
            ? (residual_rows == 1 ? residual : residual + (static_cast<std::int64_t>(col) * n))
            : nullptr;
    const int chunk_res_rows = kHasResidual ? (residual_rows == 1 ? 1 : chunk) : 0;
    float* chunk_dst = dst + (static_cast<std::int64_t>(col) * n);
    switch (chunk) {
      case 1:
        LaunchFloat16Vec128<WeightT, 1, kHasResidual>(weights, chunk_in, chunk_res, chunk_dst, k, n,
                                                      chunk_res_rows, device, stream);
        break;
      case 2:
        LaunchFloat16Vec128<WeightT, 2, kHasResidual>(weights, chunk_in, chunk_res, chunk_dst, k, n,
                                                      chunk_res_rows, device, stream);
        break;
      case 3:
        LaunchFloat16Vec128<WeightT, 3, kHasResidual>(weights, chunk_in, chunk_res, chunk_dst, k, n,
                                                      chunk_res_rows, device, stream);
        break;
      case 4:
        LaunchFloat16Vec128<WeightT, 4, kHasResidual>(weights, chunk_in, chunk_res, chunk_dst, k, n,
                                                      chunk_res_rows, device, stream);
        break;
      default:
        if constexpr (!kHasResidual) {
          switch (chunk) {
            case 5:
              LaunchFloat16Vec128<WeightT, 5, false>(weights, chunk_in, nullptr, chunk_dst, k, n, 0,
                                                     device, stream);
              break;
            case 6:
              LaunchFloat16Vec128<WeightT, 6, false>(weights, chunk_in, nullptr, chunk_dst, k, n, 0,
                                                     device, stream);
              break;
            case 7:
              LaunchFloat16Vec128<WeightT, 7, false>(weights, chunk_in, nullptr, chunk_dst, k, n, 0,
                                                     device, stream);
              break;
            default:
              LaunchFloat16Vec128<WeightT, 8, false>(weights, chunk_in, nullptr, chunk_dst, k, n, 0,
                                                     device, stream);
              break;
          }
        }
        break;
    }
  }
}

}  // namespace

std::expected<void, KernelFailure> MulMatBf16Vec(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMulMatBf16Vec(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const auto* input = static_cast<const float*>(node->src[1]->data);
    auto* dst = static_cast<float*>(node->data);
    const int k = static_cast<int>(node->src[0]->ne[0]);
    const int n = static_cast<int>(node->src[0]->ne[1]);
    const int rows = static_cast<int>(node->src[1]->ne[1]);
    cudaStream_t stream = context.stream();
    if (node->src[0]->type == GGML_TYPE_F16) {
      DispatchFloat16Vec128<half, false>(static_cast<const half*>(node->src[0]->data), input,
                                         nullptr, dst, k, n, rows, 0, context.device, stream);
    } else {
      DispatchFloat16Vec128<nv_bfloat16, false>(static_cast<const nv_bfloat16*>(node->src[0]->data),
                                                input, nullptr, dst, k, n, rows, 0, context.device,
                                                stream);
    }
  });
}

std::expected<void, KernelFailure> MulMatAddBf16Vec(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMulMatAddBf16Vec(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const auto* input = static_cast<const float*>(node->src[1]->data);
    const auto* residual = static_cast<const float*>(node->src[2]->data);
    auto* dst = static_cast<float*>(node->data);
    const int k = static_cast<int>(node->src[0]->ne[0]);
    const int n = static_cast<int>(node->src[0]->ne[1]);
    const int rows = static_cast<int>(node->src[1]->ne[1]);
    const int residual_rows = static_cast<int>(node->src[2]->ne[1]);
    cudaStream_t stream = context.stream();
    if (node->src[0]->type == GGML_TYPE_F16) {
      DispatchFloat16Vec128<half, true>(static_cast<const half*>(node->src[0]->data), input,
                                        residual, dst, k, n, rows, residual_rows, context.device,
                                        stream);
    } else {
      DispatchFloat16Vec128<nv_bfloat16, true>(static_cast<const nv_bfloat16*>(node->src[0]->data),
                                               input, residual, dst, k, n, rows, residual_rows,
                                               context.device, stream);
    }
  });
}

}  // namespace llmp::kernels::ggml
