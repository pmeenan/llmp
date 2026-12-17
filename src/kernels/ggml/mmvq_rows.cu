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
#include "kernels/device/device_features.cuh"
#include "kernels/ggml/ggml_support.h"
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

// Upstream compiles these for the GB10 image only; here every image has
// them and the host's IntegratedBlockScaledDevice selects them (kProfile).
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

// The table a kernel compiled with kProfile uses: upstream's GB10 table for
// a device IntegratedBlockScaledDevice admits (chosen by the host, so every
// image carries it), else this image's own.
template <bool kProfile>
constexpr __device__ RowsTable RowsDeviceTable() {
  if constexpr (kProfile) return kRowsGb10;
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
#else
  return kRowsGeneric;
#endif
}

// `profile`: IntegratedBlockScaledDevice for the device, which takes
// upstream's GB10 table (tuned for its memory bandwidth) in every image.
RowsTable RowsHostTable(int cc, bool profile) {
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
  if (GGML_CUDA_CC_IS_NVIDIA(cc) && profile) {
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
      // Matches patched GGML mmvq.cu (0027-llmp-mmvq-gb10-invariance.patch):
      // uniform 4-warp reduction order across ncols_dst 1..8 on GB10.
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
template <ggml_type type, int ncols, bool small_k, bool halve_iters, bool per_token, bool kProfile>
__launch_bounds__(RowsWarps(type, RowsDeviceTable<kProfile>(), small_k, halve_iters) *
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
  constexpr RowsTable table_id = RowsDeviceTable<kProfile>();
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

    // start the next iterations' weight loads early
    if constexpr (kProfile && RowsShouldPrefetch(type)) {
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
  // The kernel's table is the host's: upstream's GB10 table as kProfile.
  const auto kernel =
      table == kRowsGb10
          ? MulMatVecQRowsKernel<type, ncols, small_k, halve_iters, per_token, true>
          : MulMatVecQRowsKernel<type, ncols, small_k, halve_iters, per_token, false>;
  ggml_cuda_kernel_launch(
      kernel, params, a.vx, a.vy, a.ids, a.dst, static_cast<uint32_t>(a.ncols_x),
      static_cast<uint32_t>(a.nrows_x), nchannels_y_fd, static_cast<uint32_t>(a.stride_row_x),
      static_cast<uint32_t>(a.stride_col_y), static_cast<uint32_t>(a.stride_col_dst),
      channel_ratio_fd, static_cast<uint32_t>(a.stride_channel_x),
      static_cast<uint32_t>(a.stride_channel_y), static_cast<uint32_t>(a.stride_channel_dst),
      sample_ratio_fd, static_cast<uint32_t>(a.stride_sample_x),
      static_cast<uint32_t>(a.stride_sample_y), static_cast<uint32_t>(a.stride_sample_dst),
      static_cast<uint32_t>(a.ids_stride));
}

// Row-invariant routed MUL_MAT_ID (D-092): matches patched GGML
// mul_mat_vec_q_moe (0027-llmp-mmvq-gb10-invariance.patch), which runs
// single-token and multi-token routed products with 1 warp (32 lanes) per row.
// One row per block ensures partial-row shapes never overread past nrows_x and
// never touch output stride gaps.
template <ggml_type type>
__global__ void MulMatIdVecQRowsKernel(const void* vx_ptr, const void* vy_ptr,
                                       const int32_t* ids_ptr, float* dst_ptr,
                                       const uint32_t ncols_x, const uint32_t nrows_x,
                                       const uint3 nchannels_y, const uint32_t stride_row_x,
                                       const uint32_t stride_col_y, const uint32_t stride_col_dst,
                                       const uint32_t stride_channel_x,
                                       const uint32_t stride_channel_y,
                                       const uint32_t stride_channel_dst,
                                       const uint32_t ids_stride) {
  const void* GGML_CUDA_RESTRICT vx = vx_ptr;
  const void* GGML_CUDA_RESTRICT vy = vy_ptr;
  const int32_t* GGML_CUDA_RESTRICT ids = ids_ptr;
  float* GGML_CUDA_RESTRICT dst = dst_ptr;

  constexpr int qk = ggml_cuda_type_traits<type>::qk;
  constexpr int qi = ggml_cuda_type_traits<type>::qi;
  constexpr int vdr = RowsVdr(type);
  constexpr int warp_size = ggml_cuda_get_physical_warp_size();
  constexpr VecDot vec_dot_q_cuda = RowsVecDot(type);
  constexpr int blocks_per_iter = vdr * warp_size / qi;

  const uint32_t row0 = blockIdx.x;
  if (row0 >= nrows_x) return;
  const uint32_t channel_dst = blockIdx.y;
  const uint32_t token = blockIdx.z;
  const int blocks_per_row_x = ncols_x / qk;

  ggml_cuda_pdl_sync();
  const uint32_t channel_x = ids[channel_dst + token * ids_stride];
  const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

  const block_q8_1* y =
      static_cast<const block_q8_1*>(vy) + channel_y * stride_channel_y + token * stride_col_y;
  const int kbx_offset = channel_x * stride_channel_x + row0 * stride_row_x;

  float tmp = 0.0f;
  for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
    const int kby = kbx * (qk / QK8_1);
    const int kqs = vdr * (threadIdx.x % (qi / vdr));
    tmp += vec_dot_q_cuda(vx, &y[kby], kbx_offset + kbx, kqs);
  }
  ggml_cuda_pdl_lc();

  tmp = warp_reduce_sum<warp_size>(tmp);
  if (threadIdx.x == 0) {
    dst[token * stride_col_dst + channel_dst * stride_channel_dst + row0] = tmp;
  }
}

template <ggml_type type>
void LaunchRoutedRows(const RowsArgs& a, int warp_size, cudaStream_t stream) {
  const dim3 block_nums(static_cast<unsigned>(a.nrows_x), static_cast<unsigned>(a.nchannels_dst),
                        static_cast<unsigned>(a.columns));
  const dim3 block_dims(static_cast<unsigned>(warp_size), 1, 1);
  const uint3 nchannels_y_fd = init_fastdiv_values(static_cast<uint64_t>(a.nchannels_y));
  const ggml_cuda_kernel_launch_params params(block_nums, block_dims, 0, stream);
  ggml_cuda_kernel_launch(
      MulMatIdVecQRowsKernel<type>, params, a.vx, a.vy, a.ids, a.dst,
      static_cast<uint32_t>(a.ncols_x), static_cast<uint32_t>(a.nrows_x), nchannels_y_fd,
      static_cast<uint32_t>(a.stride_row_x), static_cast<uint32_t>(a.stride_col_y),
      static_cast<uint32_t>(a.stride_col_dst), static_cast<uint32_t>(a.stride_channel_x),
      static_cast<uint32_t>(a.stride_channel_y), static_cast<uint32_t>(a.stride_channel_dst),
      static_cast<uint32_t>(a.ids_stride));
}

template <ggml_type type, bool small_k, bool halve_iters>
void SwitchColumns(const RowsArgs& a, bool per_token, RowsTable table, int warp_size,
                   cudaStream_t stream) {
  if (per_token) {
    LaunchRoutedRows<type>(a, warp_size, stream);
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
void LaunchType(const RowsArgs& a, bool per_token, int cc, bool profile, int warp_size,
                cudaStream_t stream) {
  const RowsTable table = RowsHostTable(cc, profile);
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

void LaunchSwitchType(ggml_type type, const RowsArgs& a, bool per_token, int cc, bool profile,
                      int warp_size, cudaStream_t stream) {
  switch (type) {
    case GGML_TYPE_Q4_0:
      LaunchType<GGML_TYPE_Q4_0>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_Q4_1:
      LaunchType<GGML_TYPE_Q4_1>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_Q5_0:
      LaunchType<GGML_TYPE_Q5_0>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_Q5_1:
      LaunchType<GGML_TYPE_Q5_1>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_IQ4_NL:
      LaunchType<GGML_TYPE_IQ4_NL>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_Q8_0:
      LaunchType<GGML_TYPE_Q8_0>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_Q2_K:
      LaunchType<GGML_TYPE_Q2_K>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_IQ2_XXS:
      LaunchType<GGML_TYPE_IQ2_XXS>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_MXFP4:
      LaunchType<GGML_TYPE_MXFP4>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_Q4_K:
      LaunchType<GGML_TYPE_Q4_K>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_Q5_K:
      LaunchType<GGML_TYPE_Q5_K>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_Q6_K:
      LaunchType<GGML_TYPE_Q6_K>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_IQ2_XS:
      LaunchType<GGML_TYPE_IQ2_XS>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_IQ2_S:
      LaunchType<GGML_TYPE_IQ2_S>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_IQ3_XXS:
      LaunchType<GGML_TYPE_IQ3_XXS>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_Q2_0:
      LaunchType<GGML_TYPE_Q2_0>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_Q3_K:
      LaunchType<GGML_TYPE_Q3_K>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_IQ1_S:
      LaunchType<GGML_TYPE_IQ1_S>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_IQ3_S:
      LaunchType<GGML_TYPE_IQ3_S>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_IQ4_XS:
      LaunchType<GGML_TYPE_IQ4_XS>(a, per_token, cc, profile, warp_size, stream);
      break;
    case GGML_TYPE_NVFP4:
      LaunchType<GGML_TYPE_NVFP4>(a, per_token, cc, profile, warp_size, stream);
      break;
    default:
      break;  // refused by the plan
  }
}

template <ggml_type type>
int OriginalRowBlock(int k, int cc, bool profile, int warp_size) {
  const RowsTable table = RowsHostTable(cc, profile);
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
  const bool profile = internal::IntegratedBlockScaledDevice(launch.device());
  const auto* w = node->src[0];
  const bool routed = node->op == GGML_OP_MUL_MAT_ID;
  const auto columns = routed ? node->ne[2] : node->src[1]->ne[1];
  if (columns > 1) {
    // The pinned dedicated MoE multi-token kernel uses two rows; dense
    // ncols2..8 uses two for generic/Turing/GB10 tables, one for RDNA.
    const auto table = RowsHostTable(device.cc, profile);
    return routed || table == kRowsGeneric || table == kRowsGcn || table == kRowsTuring ||
                   table == kRowsGb10
               ? 2
               : 1;
  }
  switch (w->type) {
    case GGML_TYPE_Q4_0:
      return OriginalRowBlock<GGML_TYPE_Q4_0>(static_cast<int>(w->ne[0]), device.cc, profile,
                                              device.warp_size);
    case GGML_TYPE_Q4_1:
      return OriginalRowBlock<GGML_TYPE_Q4_1>(static_cast<int>(w->ne[0]), device.cc, profile,
                                              device.warp_size);
    case GGML_TYPE_Q5_0:
      return OriginalRowBlock<GGML_TYPE_Q5_0>(static_cast<int>(w->ne[0]), device.cc, profile,
                                              device.warp_size);
    case GGML_TYPE_Q5_1:
      return OriginalRowBlock<GGML_TYPE_Q5_1>(static_cast<int>(w->ne[0]), device.cc, profile,
                                              device.warp_size);
    case GGML_TYPE_IQ4_NL:
      return OriginalRowBlock<GGML_TYPE_IQ4_NL>(static_cast<int>(w->ne[0]), device.cc, profile,
                                                device.warp_size);
    case GGML_TYPE_Q8_0:
      return OriginalRowBlock<GGML_TYPE_Q8_0>(static_cast<int>(w->ne[0]), device.cc, profile,
                                              device.warp_size);
    case GGML_TYPE_Q2_K:
      return OriginalRowBlock<GGML_TYPE_Q2_K>(static_cast<int>(w->ne[0]), device.cc, profile,
                                              device.warp_size);
    case GGML_TYPE_IQ2_XXS:
      return OriginalRowBlock<GGML_TYPE_IQ2_XXS>(static_cast<int>(w->ne[0]), device.cc, profile,
                                                 device.warp_size);
    case GGML_TYPE_MXFP4:
      return OriginalRowBlock<GGML_TYPE_MXFP4>(static_cast<int>(w->ne[0]), device.cc, profile,
                                               device.warp_size);
    case GGML_TYPE_Q4_K:
      return OriginalRowBlock<GGML_TYPE_Q4_K>(static_cast<int>(w->ne[0]), device.cc, profile,
                                              device.warp_size);
    case GGML_TYPE_Q5_K:
      return OriginalRowBlock<GGML_TYPE_Q5_K>(static_cast<int>(w->ne[0]), device.cc, profile,
                                              device.warp_size);
    case GGML_TYPE_Q6_K:
      return OriginalRowBlock<GGML_TYPE_Q6_K>(static_cast<int>(w->ne[0]), device.cc, profile,
                                              device.warp_size);
    case GGML_TYPE_IQ2_XS:
      return OriginalRowBlock<GGML_TYPE_IQ2_XS>(static_cast<int>(w->ne[0]), device.cc, profile,
                                                device.warp_size);
    case GGML_TYPE_IQ3_XXS:
      return OriginalRowBlock<GGML_TYPE_IQ3_XXS>(static_cast<int>(w->ne[0]), device.cc, profile,
                                                 device.warp_size);
    case GGML_TYPE_Q2_0:
      return OriginalRowBlock<GGML_TYPE_Q2_0>(static_cast<int>(w->ne[0]), device.cc, profile,
                                              device.warp_size);
    case GGML_TYPE_Q3_K:
      return OriginalRowBlock<GGML_TYPE_Q3_K>(static_cast<int>(w->ne[0]), device.cc, profile,
                                              device.warp_size);
    case GGML_TYPE_IQ1_S:
      return OriginalRowBlock<GGML_TYPE_IQ1_S>(static_cast<int>(w->ne[0]), device.cc, profile,
                                               device.warp_size);
    case GGML_TYPE_IQ2_S:
      return OriginalRowBlock<GGML_TYPE_IQ2_S>(static_cast<int>(w->ne[0]), device.cc, profile,
                                               device.warp_size);
    case GGML_TYPE_IQ3_S:
      return OriginalRowBlock<GGML_TYPE_IQ3_S>(static_cast<int>(w->ne[0]), device.cc, profile,
                                               device.warp_size);
    case GGML_TYPE_IQ4_XS:
      return OriginalRowBlock<GGML_TYPE_IQ4_XS>(static_cast<int>(w->ne[0]), device.cc, profile,
                                                device.warp_size);
    case GGML_TYPE_NVFP4:
      return OriginalRowBlock<GGML_TYPE_NVFP4>(static_cast<int>(w->ne[0]), device.cc, profile,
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
    quantize_row_q8_1_cuda(static_cast<const float*>(src1->data), GGML_TYPE_F32, src1_q8_1.get(), ne10,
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
    LaunchSwitchType(src0->type, a, has_ids, info.cc, internal::IntegratedBlockScaledDevice(device),
                     info.warp_size, stream);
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

// Exact K == 128 multi-row F16 * F32 -> F32 kernel: 1 warp per output row
// (4 elements/lane across K = 128), 8 warps (8 output rows) per CTA so
// grid = ceil(N / 8) instead of N / 2 with 7/8 idle threads. Every row j in
// 0..kRows-1 executes the identical per-lane FMA + warp shuffle reduction order
// as kRows == 1, guaranteeing bit-exact 0.0F parity across M = 1..8.
template <int kRows>
__global__ __launch_bounds__(256) void F16Vec128K128Kernel(const half* __restrict__ weights,
                                                           const float* __restrict__ input,
                                                           const float* __restrict__ bias,
                                                           float* __restrict__ dst, int n) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = (static_cast<int>(blockIdx.x) * 8) + warp;
  if (row >= n) {
    return;
  }

  const auto* w4 = reinterpret_cast<const uint2*>(weights + (static_cast<std::int64_t>(row) * 128));
  const uint2 uw = w4[lane];
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&uw.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&uw.y));
  const auto* y4 = reinterpret_cast<const float4*>(input);
  const float b_val = (lane == 0 && bias != nullptr) ? bias[row] : 0.0F;

#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    const float4 yv = __ldg(y4 + (static_cast<std::int64_t>(j) * 32) + lane);
    float s = 0.0F;
    s = fmaf(f0.x, yv.x, s);
    s = fmaf(f0.y, yv.y, s);
    s = fmaf(f1.x, yv.z, s);
    s = fmaf(f1.y, yv.w, s);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      s += __shfl_xor_sync(0xffffffffU, s, off);
    }
    if (lane == 0) {
      dst[(static_cast<std::int64_t>(j) * n) + row] = s + b_val;
    }
  }
}

template <int kRows>
void LaunchF16Vec128(const half* weights, const float* input, const float* bias, float* dst, int k,
                     int n, cudaStream_t stream) {
  if (k == 128) {
    const auto grid = static_cast<unsigned int>((n + 7) / 8);
    F16Vec128K128Kernel<kRows><<<grid, 256, 0, stream>>>(weights, input, bias, dst, n);
    return;
  }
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

template <typename InputT>
__device__ __forceinline__ float4 UnpackFloat16Quad(uint32_t lo, uint32_t hi) {
  const float2 p0 = UnpackFloat16Pair<InputT>(lo);
  const float2 p1 = UnpackFloat16Pair<InputT>(hi);
  return make_float4(p0.x, p0.y, p1.x, p1.y);
}

template <typename InputT>
__device__ __forceinline__ void LoadInput8(const char* in_batch, std::int64_t stride_in16, int j,
                                           int col8, float4& ya, float4& yb) {
  if constexpr (std::is_same_v<InputT, float>) {
    const auto* y4 = reinterpret_cast<const float4*>(in_batch);
    ya = __ldg(y4 + static_cast<std::int64_t>(j) * stride_in16 + col8 * 2);
    yb = __ldg(y4 + static_cast<std::int64_t>(j) * stride_in16 + col8 * 2 + 1);
  } else {
    const auto* y8 = reinterpret_cast<const uint4*>(in_batch);
    const uint4 v = __ldg(y8 + static_cast<std::int64_t>(j) * stride_in16 + col8);
    ya = UnpackFloat16Quad<InputT>(v.x, v.y);
    yb = UnpackFloat16Quad<InputT>(v.z, v.w);
  }
}

template <typename WeightT, typename InputT, int kRows, int kBlockSize, bool kHasAdd>
__global__ void Float16Vec128OneRowKernel(const WeightT* __restrict__ weights,
                                          const InputT* __restrict__ input, float* __restrict__ dst,
                                          const float* add_ptr, int k, int n, std::size_t w_nb1,
                                          std::size_t w_nb2, std::size_t in_nb1, std::size_t in_nb2,
                                          std::int64_t dst_stride_b, std::int64_t add_nb1) {
  const int row = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int ncols8 = k >> 3;
  const std::int64_t stride_in16 = static_cast<std::int64_t>(in_nb1 >> 4);
  const auto* x8 = reinterpret_cast<const uint4*>(
      reinterpret_cast<const char*>(weights) + static_cast<std::size_t>(b) * w_nb2 +
      static_cast<std::size_t>(row) * w_nb1);
  const char* in_batch =
      reinterpret_cast<const char*>(input) + static_cast<std::size_t>(b) * in_nb2;
  float* dst_b = dst + static_cast<std::int64_t>(b) * dst_stride_b;
  float sum[kRows];
#pragma unroll
  for (int j = 0; j < kRows; ++j) sum[j] = 0.0F;
  for (int col8 = tid; col8 < ncols8; col8 += kBlockSize) {
    const uint4 ux = __ldg(x8 + col8);
    const float2 f0 = UnpackFloat16Pair<WeightT>(ux.x);
    const float2 f1 = UnpackFloat16Pair<WeightT>(ux.y);
    const float2 f2 = UnpackFloat16Pair<WeightT>(ux.z);
    const float2 f3 = UnpackFloat16Pair<WeightT>(ux.w);
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      float4 ya;
      float4 yb;
      LoadInput8<InputT>(in_batch, stride_in16, j, col8, ya, yb);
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
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      float v = (lane < kBlockSize / 32) ? smem[j][lane] : 0.0F;
#pragma unroll
      for (int off = kBlockSize / 64; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffU, v, off);
      }
      if (lane == 0) {
        if constexpr (kHasAdd) {
          v += add_ptr[static_cast<std::int64_t>(j) * add_nb1 + row];
        }
        dst_b[static_cast<std::int64_t>(j) * n + row] = v;
      }
    }
  }
}

template <typename WeightT, typename InputT, int kRows, int kBlockSize, bool kHasAdd>
__global__ void Float16Vec128TwoRowKernel(const WeightT* __restrict__ weights,
                                          const InputT* __restrict__ input, float* __restrict__ dst,
                                          const float* add_ptr, int k, int n, std::size_t w_nb1,
                                          std::size_t w_nb2, std::size_t in_nb1, std::size_t in_nb2,
                                          std::int64_t dst_stride_b, std::int64_t add_nb1) {
  const int row0 = static_cast<int>(blockIdx.x) * 2;
  const int b = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int ncols8 = k >> 3;
  const std::int64_t stride_in16 = static_cast<std::int64_t>(in_nb1 >> 4);
  const char* w_batch =
      reinterpret_cast<const char*>(weights) + static_cast<std::size_t>(b) * w_nb2;
  const auto* x8_0 =
      reinterpret_cast<const uint4*>(w_batch + static_cast<std::size_t>(row0) * w_nb1);
  const auto* x8_1 =
      reinterpret_cast<const uint4*>(w_batch + static_cast<std::size_t>(row0 + 1) * w_nb1);
  const char* in_batch =
      reinterpret_cast<const char*>(input) + static_cast<std::size_t>(b) * in_nb2;
  float* dst_b = dst + static_cast<std::int64_t>(b) * dst_stride_b;
  float sum0[kRows];
  float sum1[kRows];
#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    sum0[j] = 0.0F;
    sum1[j] = 0.0F;
  }
  for (int col8 = tid; col8 < ncols8; col8 += kBlockSize) {
    const uint4 u0 = __ldg(x8_0 + col8);
    const uint4 u1 = __ldg(x8_1 + col8);
    const float2 a0 = UnpackFloat16Pair<WeightT>(u0.x);
    const float2 a1 = UnpackFloat16Pair<WeightT>(u0.y);
    const float2 a2 = UnpackFloat16Pair<WeightT>(u0.z);
    const float2 a3 = UnpackFloat16Pair<WeightT>(u0.w);
    const float2 b0 = UnpackFloat16Pair<WeightT>(u1.x);
    const float2 b1 = UnpackFloat16Pair<WeightT>(u1.y);
    const float2 b2 = UnpackFloat16Pair<WeightT>(u1.z);
    const float2 b3 = UnpackFloat16Pair<WeightT>(u1.w);
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      float4 ya;
      float4 yb;
      LoadInput8<InputT>(in_batch, stride_in16, j, col8, ya, yb);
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
        if constexpr (kHasAdd) {
          const std::int64_t col_off = static_cast<std::int64_t>(j) * add_nb1;
          v0 += add_ptr[col_off + row0];
          v1 += add_ptr[col_off + row0 + 1];
        }
        dst_b[static_cast<std::int64_t>(j) * n + row0] = v0;
        dst_b[static_cast<std::int64_t>(j) * n + row0 + 1] = v1;
      }
    }
  }
}

// Zero-shared-memory, zero-__syncthreads() warp-per-2-rows F16/BF16 GEMV for
// large-N wide-K projections (e.g. lm_head): 4 warps/block = 8 output rows/block,
// 128-bit coalesced weight loads, pure warp-shuffle reduction.
template <typename WeightT, typename InputT, int kRows, bool kHasAdd>
__global__ void __launch_bounds__(128)
    Float16Vec128WarpTwoRowKernel(const WeightT* __restrict__ weights,
                                  const InputT* __restrict__ input, float* __restrict__ dst,
                                  const float* add_ptr, int k, int n, std::size_t w_nb1,
                                  std::size_t w_nb2, std::size_t in_nb1, std::size_t in_nb2,
                                  std::int64_t dst_stride_b, std::int64_t add_nb1) {
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int row0 = (static_cast<int>(blockIdx.x) * 8) + (warp * 2);
  const int b = static_cast<int>(blockIdx.y);
  if (row0 + 1 >= n) return;
  const int ncols8 = k >> 3;
  const std::int64_t stride_in16 = static_cast<std::int64_t>(in_nb1 >> 4);
  const char* w_batch =
      reinterpret_cast<const char*>(weights) + static_cast<std::size_t>(b) * w_nb2;
  const auto* x8_0 =
      reinterpret_cast<const uint4*>(w_batch + static_cast<std::size_t>(row0) * w_nb1);
  const auto* x8_1 =
      reinterpret_cast<const uint4*>(w_batch + static_cast<std::size_t>(row0 + 1) * w_nb1);
  const char* in_batch =
      reinterpret_cast<const char*>(input) + static_cast<std::size_t>(b) * in_nb2;
  float* dst_b = dst + static_cast<std::int64_t>(b) * dst_stride_b;
  float sum0[kRows];
  float sum1[kRows];
#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    sum0[j] = 0.0F;
    sum1[j] = 0.0F;
  }
  for (int col8 = lane; col8 < ncols8; col8 += 32) {
    const uint4 u0 = __ldg(x8_0 + col8);
    const uint4 u1 = __ldg(x8_1 + col8);
#if __CUDA_ARCH__ >= 900
    if ((lane & 7) == 0 && col8 + 64 < ncols8) {
      asm volatile("prefetch.global.L2 [%0];" : : "l"(x8_0 + col8 + 64));
      asm volatile("prefetch.global.L2 [%0];" : : "l"(x8_1 + col8 + 64));
    }
#endif
    const float2 a0 = UnpackFloat16Pair<WeightT>(u0.x);
    const float2 a1 = UnpackFloat16Pair<WeightT>(u0.y);
    const float2 a2 = UnpackFloat16Pair<WeightT>(u0.z);
    const float2 a3 = UnpackFloat16Pair<WeightT>(u0.w);
    const float2 b0 = UnpackFloat16Pair<WeightT>(u1.x);
    const float2 b1 = UnpackFloat16Pair<WeightT>(u1.y);
    const float2 b2 = UnpackFloat16Pair<WeightT>(u1.z);
    const float2 b3 = UnpackFloat16Pair<WeightT>(u1.w);
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      float4 ya;
      float4 yb;
      LoadInput8<InputT>(in_batch, stride_in16, j, col8, ya, yb);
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
      if constexpr (kHasAdd) {
        const std::int64_t col_off = static_cast<std::int64_t>(j) * add_nb1;
        v0 += add_ptr[col_off + row0];
        v1 += add_ptr[col_off + row0 + 1];
      }
      dst_b[static_cast<std::int64_t>(j) * n + row0] = v0;
      dst_b[static_cast<std::int64_t>(j) * n + row0 + 1] = v1;
    }
  }
}

struct alignas(32) Float16Vec256 {
  std::uint32_t v0, v1, v2, v3, v4, v5, v6, v7;
};

__device__ __forceinline__ Float16Vec256 LoadFloat16Vec256(const Float16Vec256* ptr) {
  Float16Vec256 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL
  asm volatile(
      "ld.global.L1::no_allocate.L2::evict_first.L2::256B.v8.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(out.v0), "=r"(out.v1), "=r"(out.v2), "=r"(out.v3), "=r"(out.v4), "=r"(out.v5),
        "=r"(out.v6), "=r"(out.v7)
      : "l"(ptr));
#else
  const auto* p = reinterpret_cast<const uint4*>(ptr);
  const uint4 a = __ldcs(p);
  const uint4 b = __ldcs(p + 1);
  out.v0 = a.x;
  out.v1 = a.y;
  out.v2 = a.z;
  out.v3 = a.w;
  out.v4 = b.x;
  out.v5 = b.y;
  out.v6 = b.z;
  out.v7 = b.w;
#endif
  return out;
}

template <typename WeightT, typename InputT, int kRows, int kOutRows>
__device__ __forceinline__ void AccumulateVec256Chunk(const Float16Vec256 (&u)[kOutRows],
                                                      const char* in_batch, int col16,
                                                      std::int64_t stride_in16,
                                                      float (&sum)[kOutRows][kRows]) {
  auto accum4 = [&](int r, const float2& f0, const float2& f1, const float4& yv, int j) {
    sum[r][j] = fmaf(f0.x, yv.x, sum[r][j]);
    sum[r][j] = fmaf(f0.y, yv.y, sum[r][j]);
    sum[r][j] = fmaf(f1.x, yv.z, sum[r][j]);
    sum[r][j] = fmaf(f1.y, yv.w, sum[r][j]);
  };
  if constexpr (std::is_same_v<InputT, float>) {
    const auto* y4 = reinterpret_cast<const float4*>(in_batch);
    if constexpr (kRows <= 4) {
      auto step = [&](int sub, auto get_lo, auto get_hi) {
        float4 yv[kRows];
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
          yv[j] = y4[static_cast<std::int64_t>(j) * stride_in16 + col16 * 4 + sub];
        }
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) {
          const float2 f0 = UnpackFloat16Pair<WeightT>(get_lo(u[r]));
          const float2 f1 = UnpackFloat16Pair<WeightT>(get_hi(u[r]));
#pragma unroll
          for (int j = 0; j < kRows; ++j) {
            accum4(r, f0, f1, yv[j], j);
          }
        }
      };
      step(
          0, [](const Float16Vec256& v) { return v.v0; },
          [](const Float16Vec256& v) { return v.v1; });
      step(
          1, [](const Float16Vec256& v) { return v.v2; },
          [](const Float16Vec256& v) { return v.v3; });
      step(
          2, [](const Float16Vec256& v) { return v.v4; },
          [](const Float16Vec256& v) { return v.v5; });
      step(
          3, [](const Float16Vec256& v) { return v.v6; },
          [](const Float16Vec256& v) { return v.v7; });
    } else {
      auto step_large = [&](int sub, auto get_lo, auto get_hi) {
        float2 f0[kOutRows];
        float2 f1[kOutRows];
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) {
          f0[r] = UnpackFloat16Pair<WeightT>(get_lo(u[r]));
          f1[r] = UnpackFloat16Pair<WeightT>(get_hi(u[r]));
        }
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
          const float4 yv = y4[static_cast<std::int64_t>(j) * stride_in16 + col16 * 4 + sub];
#pragma unroll
          for (int r = 0; r < kOutRows; ++r) {
            accum4(r, f0[r], f1[r], yv, j);
          }
        }
      };
      step_large(
          0, [](const Float16Vec256& v) { return v.v0; },
          [](const Float16Vec256& v) { return v.v1; });
      step_large(
          1, [](const Float16Vec256& v) { return v.v2; },
          [](const Float16Vec256& v) { return v.v3; });
      step_large(
          2, [](const Float16Vec256& v) { return v.v4; },
          [](const Float16Vec256& v) { return v.v5; });
      step_large(
          3, [](const Float16Vec256& v) { return v.v6; },
          [](const Float16Vec256& v) { return v.v7; });
    }
  } else {
    const auto* y_u4 = reinterpret_cast<const uint4*>(in_batch);
    if constexpr (kRows <= 4) {
      auto step_pair = [&](int pair, auto w0_fn, auto w1_fn, auto w2_fn, auto w3_fn) {
        uint4 yp[kRows];
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
          yp[j] = y_u4[static_cast<std::int64_t>(j) * stride_in16 + col16 * 2 + pair];
        }
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) {
          const float2 f0 = UnpackFloat16Pair<WeightT>(w0_fn(u[r]));
          const float2 f1 = UnpackFloat16Pair<WeightT>(w1_fn(u[r]));
          const float2 f2 = UnpackFloat16Pair<WeightT>(w2_fn(u[r]));
          const float2 f3 = UnpackFloat16Pair<WeightT>(w3_fn(u[r]));
#pragma unroll
          for (int j = 0; j < kRows; ++j) {
            accum4(r, f0, f1, UnpackFloat16Quad<InputT>(yp[j].x, yp[j].y), j);
            accum4(r, f2, f3, UnpackFloat16Quad<InputT>(yp[j].z, yp[j].w), j);
          }
        }
      };
      step_pair(
          0, [](const Float16Vec256& v) { return v.v0; },
          [](const Float16Vec256& v) { return v.v1; }, [](const Float16Vec256& v) { return v.v2; },
          [](const Float16Vec256& v) { return v.v3; });
      step_pair(
          1, [](const Float16Vec256& v) { return v.v4; },
          [](const Float16Vec256& v) { return v.v5; }, [](const Float16Vec256& v) { return v.v6; },
          [](const Float16Vec256& v) { return v.v7; });
    } else {
      auto step_pair_large = [&](int pair, auto w0_fn, auto w1_fn, auto w2_fn, auto w3_fn) {
        float2 f0[kOutRows], f1[kOutRows], f2[kOutRows], f3[kOutRows];
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) {
          f0[r] = UnpackFloat16Pair<WeightT>(w0_fn(u[r]));
          f1[r] = UnpackFloat16Pair<WeightT>(w1_fn(u[r]));
          f2[r] = UnpackFloat16Pair<WeightT>(w2_fn(u[r]));
          f3[r] = UnpackFloat16Pair<WeightT>(w3_fn(u[r]));
        }
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
          const uint4 yp = y_u4[static_cast<std::int64_t>(j) * stride_in16 + col16 * 2 + pair];
          const float4 yv0 = UnpackFloat16Quad<InputT>(yp.x, yp.y);
          const float4 yv1 = UnpackFloat16Quad<InputT>(yp.z, yp.w);
#pragma unroll
          for (int r = 0; r < kOutRows; ++r) {
            accum4(r, f0[r], f1[r], yv0, j);
            accum4(r, f2[r], f3[r], yv1, j);
          }
        }
      };
      step_pair_large(
          0, [](const Float16Vec256& v) { return v.v0; },
          [](const Float16Vec256& v) { return v.v1; }, [](const Float16Vec256& v) { return v.v2; },
          [](const Float16Vec256& v) { return v.v3; });
      step_pair_large(
          1, [](const Float16Vec256& v) { return v.v4; },
          [](const Float16Vec256& v) { return v.v5; }, [](const Float16Vec256& v) { return v.v6; },
          [](const Float16Vec256& v) { return v.v7; });
    }
  }
}

template <typename WeightT, int kRows, int kOutRows>
__device__ __forceinline__ void AccumulateVec256Chunk(const Float16Vec256 (&u)[kOutRows],
                                                      const float4* y4, int col16,
                                                      std::int64_t stride_y4,
                                                      float (&sum)[kOutRows][kRows]) {
  AccumulateVec256Chunk<WeightT, float, kRows, kOutRows>(u, reinterpret_cast<const char*>(y4),
                                                         col16, stride_y4, sum);
}

// 256-bit Blackwell streaming (L1::no_allocate.L2::evict_first.L2::256B.v8.b32)
// BF16/F16 GEMV with PDL (pass-0 LoadFloat16Vec256 weight loads overlapped
// before cudaGridDependencySynchronize when weights are static leaves, 1-stage
// u_nxt software pipelining for kRows <= 3, and coherent non-__restrict__ input
// loads after RE-069 memory barrier).
// Every kOutRows (2 or 4) and kRows (1..8) uses the identical K-partition
// (col16 = tid + m * kBlockSize) and reduction tree, keeping C1..C4 bit-exact.
template <typename WeightT, typename InputT, int kRows, int kOutRows, int kBlockSize, bool kHasAdd>
__global__ void __launch_bounds__(kBlockSize)
    Float16Vec256PdlKernel(const WeightT* weights, const InputT* input, float* __restrict__ dst,
                           const float* add_ptr, int k, int n, std::size_t w_nb1, std::size_t w_nb2,
                           std::size_t in_nb1, std::size_t in_nb2, std::int64_t dst_stride_b,
                           std::int64_t add_nb1) {
  const int row0 = static_cast<int>(blockIdx.x) * kOutRows;
  const int b = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int ncols16 = k >> 4;
  const std::int64_t stride_in16 = static_cast<std::int64_t>(in_nb1 >> 4);
  const char* w_batch =
      reinterpret_cast<const char*>(weights) + static_cast<std::size_t>(b) * w_nb2;
  const Float16Vec256* x16[kOutRows];
#pragma unroll
  for (int r = 0; r < kOutRows; ++r) {
    const int rr = (row0 + r < n) ? (row0 + r) : (n - 1);
    x16[r] = reinterpret_cast<const Float16Vec256*>(w_batch + static_cast<std::size_t>(rr) * w_nb1);
  }
  const char* in_batch =
      reinterpret_cast<const char*>(input) + static_cast<std::size_t>(b) * in_nb2;
  float* dst_b = dst + static_cast<std::int64_t>(b) * dst_stride_b;
  float sum[kOutRows][kRows];
#pragma unroll
  for (int r = 0; r < kOutRows; ++r) {
#pragma unroll
    for (int j = 0; j < kRows; ++j) sum[r][j] = 0.0F;
  }

  // Overlap pass-0 weight cache-line prefetch to L2 with predecessor tail
  // without issuing LDG before PDL wait (RE-069 / pdl_audit.py).
  if (tid < ncols16) {
#pragma unroll
    for (int r = 0; r < kOutRows; ++r) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(x16[r] + tid));
    }
  }
#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
  asm volatile("" : : : "memory");
#endif
  Float16Vec256 u[kOutRows];
  if (tid < ncols16) {
#pragma unroll
    for (int r = 0; r < kOutRows; ++r) u[r] = LoadFloat16Vec256(x16[r] + tid);
  }

  // Keep kRows==4 (4x4=16 accumulators + params) <= 128 regs (2+ CTAs/SM):
  // still overlaps pass-0 weight loads before PDL sync without u_nxt doubling.
  if constexpr (kRows <= 3) {
    for (int col16 = tid; col16 < ncols16; col16 += kBlockSize) {
      Float16Vec256 u_nxt[kOutRows];
      const int next_col16 = col16 + kBlockSize;
      if (next_col16 < ncols16) {
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) u_nxt[r] = LoadFloat16Vec256(x16[r] + next_col16);
      }
      AccumulateVec256Chunk<WeightT, InputT, kRows, kOutRows>(u, in_batch, col16, stride_in16, sum);
      if (next_col16 < ncols16) {
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) u[r] = u_nxt[r];
      }
    }
  } else {
    for (int col16 = tid; col16 < ncols16; col16 += kBlockSize) {
      if (col16 != tid) {
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) u[r] = LoadFloat16Vec256(x16[r] + col16);
      }
      AccumulateVec256Chunk<WeightT, InputT, kRows, kOutRows>(u, in_batch, col16, stride_in16, sum);
    }
  }

#if __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif

  __shared__ float smem[kOutRows][kRows][kBlockSize / 32];
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int r = 0; r < kOutRows; ++r) {
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      float v = sum[r][j];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffU, v, off);
      if (lane == 0) smem[r][j][warp] = v;
    }
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int r = 0; r < kOutRows; ++r) {
      if (row0 + r < n) {
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
          float v = (lane < kBlockSize / 32) ? smem[r][j][lane] : 0.0F;
#pragma unroll
          for (int off = kBlockSize / 64; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffU, v, off);
          }
          if (lane == 0) {
            if constexpr (kHasAdd) {
              v += add_ptr[static_cast<std::int64_t>(j) * add_nb1 + row0 + r];
            }
            dst_b[static_cast<std::int64_t>(j) * n + row0 + r] = v;
          }
        }
      }
    }
  }
}

// Warp-per-rows 256-bit Blackwell streaming BF16/F16 GEMV with PDL for large-N
// projections (e.g. lm_head, N >= 16384) and 3D strided batches: each warp
// independently owns kOutRows output rows, eliminating shared memory,
// __syncthreads(), and warp-0 reduction serialization while giving 4+
// K-iterations per warp with 1-stage software pipelining (u_nxt) for kRows <= 4.
// Dispatch depends strictly on (k, n, ne2), never on kRows, so C1..C32 share
// the exact same 32-lane K-reduction tree.
template <typename WeightT, typename InputT, int kRows, int kOutRows, int kWarps, bool kHasAdd>
__global__ void __launch_bounds__(kWarps * 32, (kRows <= 4 ? (24 / kWarps) : (16 / kWarps)))
    Float16Vec256WarpPdlKernel(const WeightT* weights, const InputT* input, float* __restrict__ dst,
                               const float* add_ptr, int k, int n, std::size_t w_nb1,
                               std::size_t w_nb2, std::size_t in_nb1, std::size_t in_nb2,
                               std::int64_t dst_stride_b, std::int64_t add_nb1) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row0 = (static_cast<int>(blockIdx.x) * kWarps + warp) * kOutRows;
  const int b = static_cast<int>(blockIdx.y);
  if (row0 >= n) return;
  const int ncols16 = k >> 4;
  const std::int64_t stride_in16 = static_cast<std::int64_t>(in_nb1 >> 4);
  const char* w_batch =
      reinterpret_cast<const char*>(weights) + static_cast<std::size_t>(b) * w_nb2;
  const Float16Vec256* x16[kOutRows];
#pragma unroll
  for (int r = 0; r < kOutRows; ++r) {
    const int rr = (row0 + r < n) ? (row0 + r) : (n - 1);
    x16[r] = reinterpret_cast<const Float16Vec256*>(w_batch + static_cast<std::size_t>(rr) * w_nb1);
  }
  const char* in_batch =
      reinterpret_cast<const char*>(input) + static_cast<std::size_t>(b) * in_nb2;
  float* dst_b = dst + static_cast<std::int64_t>(b) * dst_stride_b;
  float sum[kOutRows][kRows];
#pragma unroll
  for (int r = 0; r < kOutRows; ++r) {
#pragma unroll
    for (int j = 0; j < kRows; ++j) sum[r][j] = 0.0F;
  }

  if (lane < ncols16) {
#pragma unroll
    for (int r = 0; r < kOutRows; ++r) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(x16[r] + lane));
    }
  }
#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
  asm volatile("" : : : "memory");
#endif
  Float16Vec256 u[kOutRows];
  if (lane < ncols16) {
#pragma unroll
    for (int r = 0; r < kOutRows; ++r) u[r] = LoadFloat16Vec256(x16[r] + lane);
  }

  if constexpr (kRows <= 4) {
    for (int col16 = lane; col16 < ncols16; col16 += 32) {
      Float16Vec256 u_nxt[kOutRows];
      const int next_col16 = col16 + 32;
      if (next_col16 < ncols16) {
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) u_nxt[r] = LoadFloat16Vec256(x16[r] + next_col16);
      }
      AccumulateVec256Chunk<WeightT, InputT, kRows, kOutRows>(u, in_batch, col16, stride_in16, sum);
      if (next_col16 < ncols16) {
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) u[r] = u_nxt[r];
      }
    }
  } else {
    for (int col16 = lane; col16 < ncols16; col16 += 32) {
      if (col16 != lane) {
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) u[r] = LoadFloat16Vec256(x16[r] + col16);
      }
      AccumulateVec256Chunk<WeightT, InputT, kRows, kOutRows>(u, in_batch, col16, stride_in16, sum);
    }
  }

#if __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif

#pragma unroll
  for (int r = 0; r < kOutRows; ++r) {
    if (row0 + r < n) {
#pragma unroll
      for (int j = 0; j < kRows; ++j) {
        float v = sum[r][j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffU, v, off);
        if (lane == 0) {
          if constexpr (kHasAdd) {
            v += add_ptr[static_cast<std::int64_t>(j) * add_nb1 + row0 + r];
          }
          dst_b[static_cast<std::int64_t>(j) * n + row0 + r] = v;
        }
      }
    }
  }
}

// Sub-warp 256-bit streaming BF16/F16 GEMV with PDL for exact K=64 (eighth-warp,
// 4 lanes/row, 8 rows/warp), K=128 (quarter-warp, 8 lanes/row, 4 rows/warp),
// and K=256 (half-warp, 16 lanes/row, 2 rows/warp), supporting 3D strided
// batches (e.g. MLA attn_k_b [64, 256, 32], w_kb [128, 256, 32], and strided
// w_vb [256, 128, 32] with permuted q_nope/out_4d). Every kRows uses the
// identical sub-warp K-partition and xor-shuffle reduction tree, keeping
// C1..C32 bit-exact.
template <typename WeightT, typename InputT, int kRows, int kSubWarpLanes, int kWarps, bool kHasAdd>
__global__ void __launch_bounds__(kWarps * 32, (kRows <= 4 ? (24 / kWarps) : (16 / kWarps)))
    Float16Vec256SubWarpPdlKernel(const WeightT* weights, const InputT* input,
                                  float* __restrict__ dst, const float* add_ptr, int k, int n,
                                  std::size_t w_nb1, std::size_t w_nb2, std::size_t in_nb1,
                                  std::size_t in_nb2, std::int64_t dst_stride_b,
                                  std::int64_t add_nb1) {
  static_assert(kSubWarpLanes == 4 || kSubWarpLanes == 8 || kSubWarpLanes == 16);
  constexpr int kRowsPerWarp = 32 / kSubWarpLanes;
  constexpr int kShift = (kSubWarpLanes == 4) ? 2 : ((kSubWarpLanes == 8) ? 3 : 4);
  constexpr int kMask = kSubWarpLanes - 1;
  (void)k;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int sub_row = lane >> kShift;
  const int col16 = lane & kMask;
  const int row = (static_cast<int>(blockIdx.x) * kWarps + warp) * kRowsPerWarp + sub_row;
  const int b = static_cast<int>(blockIdx.y);

  const int rr = (row < n) ? row : (n - 1);
  const auto* w_row = reinterpret_cast<const Float16Vec256*>(
      reinterpret_cast<const char*>(weights) + static_cast<std::size_t>(b) * w_nb2 +
      static_cast<std::size_t>(rr) * w_nb1);
  const char* in_batch =
      reinterpret_cast<const char*>(input) + static_cast<std::size_t>(b) * in_nb2;
  const std::int64_t stride_in16 = static_cast<std::int64_t>(in_nb1 >> 4);

  asm volatile("prefetch.global.L2 [%0];" ::"l"(w_row + col16));
#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
  asm volatile("" : : : "memory");
#endif

  Float16Vec256 u[1];
  u[0] = LoadFloat16Vec256(w_row + col16);

  float sum[1][kRows];
#pragma unroll
  for (int j = 0; j < kRows; ++j) sum[0][j] = 0.0F;

  AccumulateVec256Chunk<WeightT, InputT, kRows, 1>(u, in_batch, col16, stride_in16, sum);

#if __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif

  float* dst_b = dst + static_cast<std::int64_t>(b) * dst_stride_b;
#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    float v = sum[0][j];
#pragma unroll
    for (int off = kSubWarpLanes / 2; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xffffffffU, v, off);
    }
    if (col16 == 0 && row < n) {
      if constexpr (kHasAdd) {
        v += add_ptr[static_cast<std::int64_t>(j) * add_nb1 + row];
      }
      dst_b[static_cast<std::int64_t>(j) * n + row] = v;
    }
  }
}

bool IsStaticWeightLeaf(const ggml_tensor* t) {
  return t != nullptr && t->op == GGML_OP_NONE && t->view_src == nullptr &&
         (t->flags & GGML_TENSOR_FLAG_INPUT) == 0;
}

bool IsWeightDerived(const ggml_tensor* t, int depth = 0) {
  if (t == nullptr || depth >= 6) return false;
  if (IsStaticWeightLeaf(t)) return true;
  switch (t->op) {
    case GGML_OP_VIEW:
    case GGML_OP_RESHAPE:
    case GGML_OP_PERMUTE:
    case GGML_OP_TRANSPOSE:
    case GGML_OP_CONT:
      return IsWeightDerived(t->src[0], depth + 1);
    default:
      return false;
  }
}

struct DeviceGemvProps {
  int nsm = 1;
  bool has_pdl = false;
};

DeviceGemvProps GetDeviceGemvProps(int device) {
  static std::array<std::atomic<int>, 16> cached_nsm{};
  static std::array<std::atomic<int>, 16> cached_pdl{};
  if (device >= 0 && device < 16) {
    const auto idx = static_cast<std::size_t>(device);
    const int nsm = cached_nsm[idx].load(std::memory_order_relaxed);
    const int pdl = cached_pdl[idx].load(std::memory_order_relaxed);
    if (nsm > 0 && pdl != 0) {
      return DeviceGemvProps{.nsm = nsm, .has_pdl = pdl == 2};
    }
  }
  int nsm = 1;
  int major = 0;
  bool ok = false;
  if (device >= 0) {
    const cudaError_t err_nsm =
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, device);
    const cudaError_t err_major =
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (err_nsm == cudaSuccess && err_major == cudaSuccess && nsm > 0) {
      ok = true;
    } else {
      (void)cudaGetLastError();
      nsm = 1;
      major = 0;
    }
  }
  const bool has_pdl = ok && ::llmp::kernels::device::SupportsPdl(device);
  if (ok && device >= 0 && device < 16) {
    const auto idx = static_cast<std::size_t>(device);
    cached_nsm[idx].store(nsm, std::memory_order_relaxed);
    cached_pdl[idx].store(has_pdl ? 2 : 1, std::memory_order_relaxed);
  }
  return DeviceGemvProps{.nsm = nsm, .has_pdl = has_pdl};
}

template <typename KernelFn>
void LaunchFloat16Vec256Pdl(KernelFn fn, dim3 grid, unsigned int threads, int device,
                            cudaStream_t stream, bool allow_pdl, const auto* weights,
                            const auto* input, float* dst, const float* add_ptr, int k, int n,
                            std::size_t w_nb1, std::size_t w_nb2, std::size_t in_nb1,
                            std::size_t in_nb2, std::int64_t dst_stride_b, std::int64_t add_nb1) {
  bool pdl = false;
  if (allow_pdl && device >= 0) {
    static std::array<std::atomic<int>, 16> cache{};
    const auto dev_idx = static_cast<std::size_t>(device);
    const int cached = device < 16 ? cache[dev_idx].load(std::memory_order_relaxed) : 0;
    if (cached != 0) {
      pdl = cached == 2;
    } else {
      cudaFuncAttributes attr{};
      pdl = ::llmp::kernels::device::SupportsPdl(device) &&
            cudaFuncGetAttributes(&attr, fn) == cudaSuccess && attr.binaryVersion >= 90 &&
            attr.ptxVersion >= 90;
      if (device < 16) cache[dev_idx].store(pdl ? 2 : 1, std::memory_order_relaxed);
    }
  }
  if (pdl) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    if (cudaLaunchKernelEx(&cfg, fn, weights, input, dst, add_ptr, k, n, w_nb1, w_nb2, in_nb1,
                           in_nb2, dst_stride_b, add_nb1) == cudaSuccess) {
      return;
    }
    (void)cudaGetLastError();
  }
  fn<<<grid, threads, 0, stream>>>(weights, input, dst, add_ptr, k, n, w_nb1, w_nb2, in_nb1, in_nb2,
                                   dst_stride_b, add_nb1);
}

template <typename WeightT, typename InputT, int kRows, int kBlockSize, bool kHasAdd>
void LaunchFloat16Vec256ForBlock(const WeightT* weights, const InputT* input, float* dst,
                                 const float* add_ptr, int k, int n, int ne2, std::size_t w_nb1,
                                 std::size_t w_nb2, std::size_t in_nb1, std::size_t in_nb2,
                                 std::int64_t dst_stride_b, std::int64_t add_nb1, int device,
                                 int nsm, cudaStream_t stream, bool allow_pdl) {
  // kOutRows depends strictly on (n, nsm) — never on kRows — so C1..C8 use the
  // exact same K-reduction tree (D-092).
  if (n >= 32 * nsm) {
    const dim3 grid(static_cast<unsigned int>((n + 3) / 4), static_cast<unsigned int>(ne2));
    LaunchFloat16Vec256Pdl(Float16Vec256PdlKernel<WeightT, InputT, kRows, 4, kBlockSize, kHasAdd>,
                           grid, kBlockSize, device, stream, allow_pdl, weights, input, dst,
                           add_ptr, k, n, w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b, add_nb1);
    return;
  }
  if (n >= 16 * nsm) {
    const dim3 grid(static_cast<unsigned int>((n + 1) / 2), static_cast<unsigned int>(ne2));
    LaunchFloat16Vec256Pdl(Float16Vec256PdlKernel<WeightT, InputT, kRows, 2, kBlockSize, kHasAdd>,
                           grid, kBlockSize, device, stream, allow_pdl, weights, input, dst,
                           add_ptr, k, n, w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b, add_nb1);
    return;
  }
  const dim3 grid(static_cast<unsigned int>(n), static_cast<unsigned int>(ne2));
  LaunchFloat16Vec256Pdl(Float16Vec256PdlKernel<WeightT, InputT, kRows, 1, kBlockSize, kHasAdd>,
                         grid, kBlockSize, device, stream, allow_pdl, weights, input, dst, add_ptr,
                         k, n, w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b, add_nb1);
}

template <typename WeightT, typename InputT, int kRows, bool kHasAdd>
void LaunchFloat16Vec128(const WeightT* weights, const InputT* input, float* dst,
                         const float* add_ptr, int k, int n, int ne2, std::size_t w_nb1,
                         std::size_t w_nb2, std::size_t in_nb1, std::size_t in_nb2,
                         std::int64_t dst_stride_b, std::int64_t add_nb1, int device,
                         cudaStream_t stream, bool allow_pdl) {
  constexpr int kBlockSize = 256;
  const bool w_aligned32 = (reinterpret_cast<std::uintptr_t>(weights) % 32U) == 0U &&
                           (w_nb1 % 32U) == 0U && (ne2 == 1 || (w_nb2 % 32U) == 0U);
  if (w_aligned32 && (k & 15) == 0) {
    if (k == 64) {
      constexpr int kSubWarpLanes = 4;
      constexpr int kWarps = 2;
      constexpr int kRowsPerBlock = kWarps * (32 / kSubWarpLanes);
      const dim3 grid(static_cast<unsigned int>((n + kRowsPerBlock - 1) / kRowsPerBlock),
                      static_cast<unsigned int>(ne2));
      LaunchFloat16Vec256Pdl(
          Float16Vec256SubWarpPdlKernel<WeightT, InputT, kRows, kSubWarpLanes, kWarps, kHasAdd>,
          grid, kWarps * 32, device, stream, allow_pdl, weights, input, dst, add_ptr, k, n, w_nb1,
          w_nb2, in_nb1, in_nb2, dst_stride_b, add_nb1);
      return;
    }
    if (k == 128) {
      constexpr int kSubWarpLanes = 8;
      constexpr int kWarps = 2;
      constexpr int kRowsPerBlock = kWarps * (32 / kSubWarpLanes);
      const dim3 grid(static_cast<unsigned int>((n + kRowsPerBlock - 1) / kRowsPerBlock),
                      static_cast<unsigned int>(ne2));
      LaunchFloat16Vec256Pdl(
          Float16Vec256SubWarpPdlKernel<WeightT, InputT, kRows, kSubWarpLanes, kWarps, kHasAdd>,
          grid, kWarps * 32, device, stream, allow_pdl, weights, input, dst, add_ptr, k, n, w_nb1,
          w_nb2, in_nb1, in_nb2, dst_stride_b, add_nb1);
      return;
    }
    if (k == 256) {
      constexpr int kSubWarpLanes = 16;
      constexpr int kWarps = 2;
      constexpr int kRowsPerBlock = kWarps * (32 / kSubWarpLanes);
      const dim3 grid(static_cast<unsigned int>((n + kRowsPerBlock - 1) / kRowsPerBlock),
                      static_cast<unsigned int>(ne2));
      LaunchFloat16Vec256Pdl(
          Float16Vec256SubWarpPdlKernel<WeightT, InputT, kRows, kSubWarpLanes, kWarps, kHasAdd>,
          grid, kWarps * 32, device, stream, allow_pdl, weights, input, dst, add_ptr, k, n, w_nb1,
          w_nb2, in_nb1, in_nb2, dst_stride_b, add_nb1);
      return;
    }
    const DeviceGemvProps props = GetDeviceGemvProps(device);
    // On non-PDL GPUs (sm_86 etc.), small-N dense projections (n < 32 * nsm)
    // under-fill SMs with 4-rows/CTA warp kernels; route them to the
    // block-cooperative kernel for higher CTA wave occupancy while preserving
    // Hopper/Blackwell's PDL MoE-router path (has_pdl && n >= 256).
    // Dispatch depends strictly on (k, n, ne2, nsm, has_pdl), never on kRows.
    const bool use_coop_small_n = !props.has_pdl && ne2 == 1 && k >= 1024 && n < 32 * props.nsm;
    if (!use_coop_small_n &&
        (ne2 > 1 || (n >= 16384 && k >= 512) || (n >= 256 && k >= 1024) || k < 512)) {
      if (ne2 == 1 && n >= 16384 && k >= 512) {
        constexpr int kOutRows = 2;
        constexpr int kWarps = 4;
        constexpr int kRowsPerBlock = kOutRows * kWarps;
        const dim3 grid(static_cast<unsigned int>((n + kRowsPerBlock - 1) / kRowsPerBlock),
                        static_cast<unsigned int>(ne2));
        LaunchFloat16Vec256Pdl(
            Float16Vec256WarpPdlKernel<WeightT, InputT, kRows, kOutRows, kWarps, kHasAdd>, grid,
            kWarps * 32, device, stream, allow_pdl, weights, input, dst, add_ptr, k, n, w_nb1,
            w_nb2, in_nb1, in_nb2, dst_stride_b, add_nb1);
        return;
      }
      if (ne2 == 1 && n >= 16 * props.nsm && n < 128 * props.nsm) {
        constexpr int kOutRows = 1;
        constexpr int kWarps = 4;
        constexpr int kRowsPerBlock = kOutRows * kWarps;
        const dim3 grid(static_cast<unsigned int>((n + kRowsPerBlock - 1) / kRowsPerBlock),
                        static_cast<unsigned int>(ne2));
        LaunchFloat16Vec256Pdl(
            Float16Vec256WarpPdlKernel<WeightT, InputT, kRows, kOutRows, kWarps, kHasAdd>, grid,
            kWarps * 32, device, stream, allow_pdl, weights, input, dst, add_ptr, k, n, w_nb1,
            w_nb2, in_nb1, in_nb2, dst_stride_b, add_nb1);
        return;
      }
      if (ne2 == 1 && (n % 6) == 0 && (n / 4) > props.nsm && n <= 8 * props.nsm) {
        constexpr int kOutRows = 1;
        constexpr int kWarps = 6;
        constexpr int kRowsPerBlock = kOutRows * kWarps;
        const dim3 grid(static_cast<unsigned int>((n + kRowsPerBlock - 1) / kRowsPerBlock),
                        static_cast<unsigned int>(ne2));
        LaunchFloat16Vec256Pdl(
            Float16Vec256WarpPdlKernel<WeightT, InputT, kRows, kOutRows, kWarps, kHasAdd>, grid,
            kWarps * 32, device, stream, allow_pdl, weights, input, dst, add_ptr, k, n, w_nb1,
            w_nb2, in_nb1, in_nb2, dst_stride_b, add_nb1);
        return;
      }
      constexpr int kOutRows = 2;
      constexpr int kWarps = 2;
      constexpr int kRowsPerBlock = kOutRows * kWarps;
      const dim3 grid(static_cast<unsigned int>((n + kRowsPerBlock - 1) / kRowsPerBlock),
                      static_cast<unsigned int>(ne2));
      LaunchFloat16Vec256Pdl(
          Float16Vec256WarpPdlKernel<WeightT, InputT, kRows, kOutRows, kWarps, kHasAdd>, grid,
          kWarps * 32, device, stream, allow_pdl, weights, input, dst, add_ptr, k, n, w_nb1, w_nb2,
          in_nb1, in_nb2, dst_stride_b, add_nb1);
      return;
    }
    // kBlockSize depends strictly on k (not kRows/kOutRows) so C1..C8 share the
    // exact same K-reduction tree. A 256-thread block covers 256 * 16 = 4096
    // elements per pass; below 4096, 128 threads eliminate dead lanes.
    if (k < 4096) {
      LaunchFloat16Vec256ForBlock<WeightT, InputT, kRows, 128, kHasAdd>(
          weights, input, dst, add_ptr, k, n, ne2, w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b,
          add_nb1, device, props.nsm, stream, allow_pdl);
    } else {
      LaunchFloat16Vec256ForBlock<WeightT, InputT, kRows, 256, kHasAdd>(
          weights, input, dst, add_ptr, k, n, ne2, w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b,
          add_nb1, device, props.nsm, stream, allow_pdl);
    }
    return;
  }
  if ((n & 7) == 0 && n >= 32768 && k >= 4096) {
    const dim3 grid(static_cast<unsigned int>(n / 8), static_cast<unsigned int>(ne2));
    Float16Vec128WarpTwoRowKernel<WeightT, InputT, kRows, kHasAdd><<<grid, 128, 0, stream>>>(
        weights, input, dst, add_ptr, k, n, w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b, add_nb1);
  } else if ((n & 1) == 0 && k > 4096) {
    const dim3 grid(static_cast<unsigned int>(n / 2), static_cast<unsigned int>(ne2));
    Float16Vec128TwoRowKernel<WeightT, InputT, kRows, kBlockSize, kHasAdd>
        <<<grid, kBlockSize, 0, stream>>>(weights, input, dst, add_ptr, k, n, w_nb1, w_nb2, in_nb1,
                                          in_nb2, dst_stride_b, add_nb1);
  } else {
    const dim3 grid(static_cast<unsigned int>(n), static_cast<unsigned int>(ne2));
    Float16Vec128OneRowKernel<WeightT, InputT, kRows, kBlockSize, kHasAdd>
        <<<grid, kBlockSize, 0, stream>>>(weights, input, dst, add_ptr, k, n, w_nb1, w_nb2, in_nb1,
                                          in_nb2, dst_stride_b, add_nb1);
  }
}

template <typename WeightT, typename InputT, bool kHasAdd>
void DispatchFloat16Vec128(const WeightT* weights, const InputT* input, float* dst,
                           const float* add_ptr, int k, int n, int rows, int ne2, std::size_t w_nb1,
                           std::size_t w_nb2, std::size_t in_nb1, std::size_t in_nb2,
                           std::int64_t dst_stride_b, std::int64_t add_nb1, int device,
                           cudaStream_t stream, bool allow_pdl) {
  constexpr int kChunk = 8;
  for (int col = 0; col < rows; col += kChunk) {
    const int chunk = std::min(kChunk, rows - col);
    const auto* chunk_in = reinterpret_cast<const InputT*>(reinterpret_cast<const char*>(input) +
                                                           static_cast<std::size_t>(col) * in_nb1);
    float* chunk_dst = dst + (static_cast<std::int64_t>(col) * n);
    const float* chunk_add =
        kHasAdd ? (add_ptr + static_cast<std::int64_t>(col) * add_nb1) : nullptr;
    switch (chunk) {
      case 1:
        LaunchFloat16Vec128<WeightT, InputT, 1, kHasAdd>(
            weights, chunk_in, chunk_dst, chunk_add, k, n, ne2, w_nb1, w_nb2, in_nb1, in_nb2,
            dst_stride_b, add_nb1, device, stream, allow_pdl);
        break;
      case 2:
        LaunchFloat16Vec128<WeightT, InputT, 2, kHasAdd>(
            weights, chunk_in, chunk_dst, chunk_add, k, n, ne2, w_nb1, w_nb2, in_nb1, in_nb2,
            dst_stride_b, add_nb1, device, stream, allow_pdl);
        break;
      case 3:
        LaunchFloat16Vec128<WeightT, InputT, 3, kHasAdd>(
            weights, chunk_in, chunk_dst, chunk_add, k, n, ne2, w_nb1, w_nb2, in_nb1, in_nb2,
            dst_stride_b, add_nb1, device, stream, allow_pdl);
        break;
      case 4:
        LaunchFloat16Vec128<WeightT, InputT, 4, kHasAdd>(
            weights, chunk_in, chunk_dst, chunk_add, k, n, ne2, w_nb1, w_nb2, in_nb1, in_nb2,
            dst_stride_b, add_nb1, device, stream, allow_pdl);
        break;
      case 5:
        LaunchFloat16Vec128<WeightT, InputT, 5, kHasAdd>(
            weights, chunk_in, chunk_dst, chunk_add, k, n, ne2, w_nb1, w_nb2, in_nb1, in_nb2,
            dst_stride_b, add_nb1, device, stream, allow_pdl);
        break;
      case 6:
        LaunchFloat16Vec128<WeightT, InputT, 6, kHasAdd>(
            weights, chunk_in, chunk_dst, chunk_add, k, n, ne2, w_nb1, w_nb2, in_nb1, in_nb2,
            dst_stride_b, add_nb1, device, stream, allow_pdl);
        break;
      case 7:
        LaunchFloat16Vec128<WeightT, InputT, 7, kHasAdd>(
            weights, chunk_in, chunk_dst, chunk_add, k, n, ne2, w_nb1, w_nb2, in_nb1, in_nb2,
            dst_stride_b, add_nb1, device, stream, allow_pdl);
        break;
      default:
        LaunchFloat16Vec128<WeightT, InputT, 8, kHasAdd>(
            weights, chunk_in, chunk_dst, chunk_add, k, n, ne2, w_nb1, w_nb2, in_nb1, in_nb2,
            dst_stride_b, add_nb1, device, stream, allow_pdl);
        break;
    }
  }
}

template <bool kAligned32>
__device__ __forceinline__ Float16Vec256 LoadFloat32Vec256(const float* ptr) {
  if constexpr (kAligned32) {
    return LoadFloat16Vec256(reinterpret_cast<const Float16Vec256*>(ptr));
  } else {
    Float16Vec256 out;
    const auto* p = reinterpret_cast<const uint4*>(ptr);
    const uint4 a = __ldcs(p);
    const uint4 b = __ldcs(p + 1);
    out.v0 = a.x;
    out.v1 = a.y;
    out.v2 = a.z;
    out.v3 = a.w;
    out.v4 = b.x;
    out.v5 = b.y;
    out.v6 = b.z;
    out.v7 = b.w;
    return out;
  }
}

template <typename InputT, int kRows, int kOutRows>
__device__ __forceinline__ void AccumulateFloat32Vec256Chunk(const Float16Vec256 (&u)[kOutRows],
                                                             const char* in_batch, int col8,
                                                             std::int64_t stride_in16,
                                                             float (&sum)[kOutRows][kRows]) {
  auto accum4 = [&](int r, const float4& wv, const float4& yv, int j) {
    sum[r][j] = fmaf(wv.x, yv.x, sum[r][j]);
    sum[r][j] = fmaf(wv.y, yv.y, sum[r][j]);
    sum[r][j] = fmaf(wv.z, yv.z, sum[r][j]);
    sum[r][j] = fmaf(wv.w, yv.w, sum[r][j]);
  };
  if constexpr (std::is_same_v<InputT, float>) {
    const auto* y4 = reinterpret_cast<const float4*>(in_batch);
    if constexpr (kRows <= 4) {
      auto step = [&](int sub, auto g0, auto g1, auto g2, auto g3) {
        float4 yv[kRows];
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
          yv[j] = y4[static_cast<std::int64_t>(j) * stride_in16 + col8 * 2 + sub];
        }
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) {
          const float4 wv = make_float4(__uint_as_float(g0(u[r])), __uint_as_float(g1(u[r])),
                                        __uint_as_float(g2(u[r])), __uint_as_float(g3(u[r])));
#pragma unroll
          for (int j = 0; j < kRows; ++j) {
            accum4(r, wv, yv[j], j);
          }
        }
      };
      step(
          0, [](const Float16Vec256& v) { return v.v0; },
          [](const Float16Vec256& v) { return v.v1; }, [](const Float16Vec256& v) { return v.v2; },
          [](const Float16Vec256& v) { return v.v3; });
      step(
          1, [](const Float16Vec256& v) { return v.v4; },
          [](const Float16Vec256& v) { return v.v5; }, [](const Float16Vec256& v) { return v.v6; },
          [](const Float16Vec256& v) { return v.v7; });
    } else {
#pragma unroll
      for (int j = 0; j < kRows; ++j) {
        const float4 ya = y4[static_cast<std::int64_t>(j) * stride_in16 + col8 * 2];
        const float4 yb = y4[static_cast<std::int64_t>(j) * stride_in16 + col8 * 2 + 1];
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) {
          accum4(r,
                 make_float4(__uint_as_float(u[r].v0), __uint_as_float(u[r].v1),
                             __uint_as_float(u[r].v2), __uint_as_float(u[r].v3)),
                 ya, j);
          accum4(r,
                 make_float4(__uint_as_float(u[r].v4), __uint_as_float(u[r].v5),
                             __uint_as_float(u[r].v6), __uint_as_float(u[r].v7)),
                 yb, j);
        }
      }
    }
  } else {
    const auto* y_u4 = reinterpret_cast<const uint4*>(in_batch);
    if constexpr (kRows <= 4) {
      uint4 yp[kRows];
#pragma unroll
      for (int j = 0; j < kRows; ++j) {
        yp[j] = y_u4[static_cast<std::int64_t>(j) * stride_in16 + col8];
      }
#pragma unroll
      for (int r = 0; r < kOutRows; ++r) {
        const float4 w0 = make_float4(__uint_as_float(u[r].v0), __uint_as_float(u[r].v1),
                                      __uint_as_float(u[r].v2), __uint_as_float(u[r].v3));
        const float4 w1 = make_float4(__uint_as_float(u[r].v4), __uint_as_float(u[r].v5),
                                      __uint_as_float(u[r].v6), __uint_as_float(u[r].v7));
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
          accum4(r, w0, UnpackFloat16Quad<InputT>(yp[j].x, yp[j].y), j);
          accum4(r, w1, UnpackFloat16Quad<InputT>(yp[j].z, yp[j].w), j);
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < kRows; ++j) {
        const uint4 yp = y_u4[static_cast<std::int64_t>(j) * stride_in16 + col8];
        const float4 ya = UnpackFloat16Quad<InputT>(yp.x, yp.y);
        const float4 yb = UnpackFloat16Quad<InputT>(yp.z, yp.w);
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) {
          accum4(r,
                 make_float4(__uint_as_float(u[r].v0), __uint_as_float(u[r].v1),
                             __uint_as_float(u[r].v2), __uint_as_float(u[r].v3)),
                 ya, j);
          accum4(r,
                 make_float4(__uint_as_float(u[r].v4), __uint_as_float(u[r].v5),
                             __uint_as_float(u[r].v6), __uint_as_float(u[r].v7)),
                 yb, j);
        }
      }
    }
  }
}

// 256-bit Blackwell streaming (L1::no_allocate.L2::evict_first.L2::256B.v8.b32)
// FP32 GEMV with PDL (pass-0 weight loads overlapped before
// cudaGridDependencySynchronize when weights are static leaves, 1-stage u_nxt
// software pipelining where register pressure allows, and coherent
// non-__restrict__ input loads after RE-069 memory barrier).
// kBlockSize depends strictly on k (not kRows or kOutRows), so every kRows
// (1..8) and kOutRows (1, 2, 4) shares the exact same K-partition and
// reduction tree, keeping C1..C8 bit-exact.
template <typename InputT, int kRows, int kOutRows, int kBlockSize, bool kAligned32, bool kHasAdd>
__global__ void __launch_bounds__(kBlockSize, kBlockSize == 256 ? 2 : 4)
    Float32Vec256PdlKernel(const float* weights, const InputT* input, float* __restrict__ dst,
                           const float* add_ptr, int k, int n, std::size_t w_nb1, std::size_t w_nb2,
                           std::size_t in_nb1, std::size_t in_nb2, std::int64_t dst_stride_b,
                           std::int64_t add_nb1) {
  const int row0 = static_cast<int>(blockIdx.x) * kOutRows;
  const int b = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int ncols8 = k >> 3;
  const std::int64_t stride_in16 = static_cast<std::int64_t>(in_nb1 >> 4);
  const char* w_batch =
      reinterpret_cast<const char*>(weights) + static_cast<std::size_t>(b) * w_nb2;
  const float* x8[kOutRows];
#pragma unroll
  for (int r = 0; r < kOutRows; ++r) {
    const int rr = (row0 + r < n) ? (row0 + r) : (n - 1);
    x8[r] = reinterpret_cast<const float*>(w_batch + static_cast<std::size_t>(rr) * w_nb1);
  }
  const char* in_batch =
      reinterpret_cast<const char*>(input) + static_cast<std::size_t>(b) * in_nb2;
  float* dst_b = dst + static_cast<std::int64_t>(b) * dst_stride_b;
  float sum[kOutRows][kRows];
#pragma unroll
  for (int r = 0; r < kOutRows; ++r) {
#pragma unroll
    for (int j = 0; j < kRows; ++j) sum[r][j] = 0.0F;
  }

  if (tid < ncols8) {
#pragma unroll
    for (int r = 0; r < kOutRows; ++r) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(x8[r] + static_cast<std::int64_t>(tid) * 8));
    }
  }
#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
  asm volatile("" : : : "memory");
#endif
  Float16Vec256 u[kOutRows];
  if (tid < ncols8) {
#pragma unroll
    for (int r = 0; r < kOutRows; ++r) {
      u[r] = LoadFloat32Vec256<kAligned32>(x8[r] + static_cast<std::int64_t>(tid) * 8);
    }
  }

  if constexpr (kOutRows == 1 || (kOutRows == 2 && kRows <= 4 && kBlockSize <= 128)) {
    for (int col8 = tid; col8 < ncols8; col8 += kBlockSize) {
      Float16Vec256 u_nxt[kOutRows];
      const int next_col8 = col8 + kBlockSize;
      if (next_col8 < ncols8) {
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) {
          u_nxt[r] =
              LoadFloat32Vec256<kAligned32>(x8[r] + static_cast<std::int64_t>(next_col8) * 8);
        }
      }
      AccumulateFloat32Vec256Chunk<InputT, kRows, kOutRows>(u, in_batch, col8, stride_in16, sum);
      if (next_col8 < ncols8) {
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) u[r] = u_nxt[r];
      }
    }
  } else {
    for (int col8 = tid; col8 < ncols8; col8 += kBlockSize) {
      if (col8 != tid) {
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) {
          u[r] = LoadFloat32Vec256<kAligned32>(x8[r] + static_cast<std::int64_t>(col8) * 8);
        }
      }
      AccumulateFloat32Vec256Chunk<InputT, kRows, kOutRows>(u, in_batch, col8, stride_in16, sum);
    }
  }

#if __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif

  __shared__ float smem[kOutRows][kRows][kBlockSize / 32];
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int r = 0; r < kOutRows; ++r) {
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      float v = sum[r][j];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffU, v, off);
      if (lane == 0) smem[r][j][warp] = v;
    }
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int r = 0; r < kOutRows; ++r) {
      if (row0 + r < n) {
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
          float v = (lane < kBlockSize / 32) ? smem[r][j][lane] : 0.0F;
#pragma unroll
          for (int off = kBlockSize / 64; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffU, v, off);
          }
          if (lane == 0) {
            if constexpr (kHasAdd) {
              v += add_ptr[static_cast<std::int64_t>(j) * add_nb1 + row0 + r];
            }
            dst_b[static_cast<std::int64_t>(j) * n + row0 + r] = v;
          }
        }
      }
    }
  }
}

template <typename InputT, int kRows, int kBlockSize, bool kAligned32, bool kHasAdd>
void LaunchFloat32Vec256ForBlock(const float* weights, const InputT* input, float* dst,
                                 const float* add_ptr, int k, int n, int ne2, std::size_t w_nb1,
                                 std::size_t w_nb2, std::size_t in_nb1, std::size_t in_nb2,
                                 std::int64_t dst_stride_b, std::int64_t add_nb1, int device,
                                 cudaStream_t stream, bool allow_pdl) {
  if constexpr (kRows >= 1 && kRows <= 4) {
    if (n >= 2048) {
      const dim3 grid(static_cast<unsigned int>((n + 3) / 4), static_cast<unsigned int>(ne2));
      LaunchFloat16Vec256Pdl(
          Float32Vec256PdlKernel<InputT, kRows, 4, kBlockSize, kAligned32, kHasAdd>, grid,
          kBlockSize, device, stream, allow_pdl, weights, input, dst, add_ptr, k, n, w_nb1, w_nb2,
          in_nb1, in_nb2, dst_stride_b, add_nb1);
      return;
    }
    if (n >= 512) {
      const dim3 grid(static_cast<unsigned int>((n + 1) / 2), static_cast<unsigned int>(ne2));
      LaunchFloat16Vec256Pdl(
          Float32Vec256PdlKernel<InputT, kRows, 2, kBlockSize, kAligned32, kHasAdd>, grid,
          kBlockSize, device, stream, allow_pdl, weights, input, dst, add_ptr, k, n, w_nb1, w_nb2,
          in_nb1, in_nb2, dst_stride_b, add_nb1);
      return;
    }
  }
  const dim3 grid(static_cast<unsigned int>(n), static_cast<unsigned int>(ne2));
  LaunchFloat16Vec256Pdl(Float32Vec256PdlKernel<InputT, kRows, 1, kBlockSize, kAligned32, kHasAdd>,
                         grid, kBlockSize, device, stream, allow_pdl, weights, input, dst, add_ptr,
                         k, n, w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b, add_nb1);
}

template <typename InputT, int kRows, bool kAligned32, bool kHasAdd>
void LaunchFloat32Vec256Aligned(const float* weights, const InputT* input, float* dst,
                                const float* add_ptr, int k, int n, int ne2, std::size_t w_nb1,
                                std::size_t w_nb2, std::size_t in_nb1, std::size_t in_nb2,
                                std::int64_t dst_stride_b, std::int64_t add_nb1, int device,
                                cudaStream_t stream, bool allow_pdl) {
  if (k < 1024) {
    LaunchFloat32Vec256ForBlock<InputT, kRows, 64, kAligned32, kHasAdd>(
        weights, input, dst, add_ptr, k, n, ne2, w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b,
        add_nb1, device, stream, allow_pdl);
  } else if (k < 4096) {
    LaunchFloat32Vec256ForBlock<InputT, kRows, 128, kAligned32, kHasAdd>(
        weights, input, dst, add_ptr, k, n, ne2, w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b,
        add_nb1, device, stream, allow_pdl);
  } else {
    LaunchFloat32Vec256ForBlock<InputT, kRows, 256, kAligned32, kHasAdd>(
        weights, input, dst, add_ptr, k, n, ne2, w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b,
        add_nb1, device, stream, allow_pdl);
  }
}

template <typename InputT, int kRows, bool kHasAdd>
void LaunchFloat32Vec256(const float* weights, const InputT* input, float* dst,
                         const float* add_ptr, int k, int n, int ne2, std::size_t w_nb1,
                         std::size_t w_nb2, std::size_t in_nb1, std::size_t in_nb2,
                         std::int64_t dst_stride_b, std::int64_t add_nb1, int device,
                         cudaStream_t stream, bool allow_pdl) {
  const bool w_aligned32 = (reinterpret_cast<std::uintptr_t>(weights) % 32U) == 0U &&
                           (w_nb1 % 32U) == 0U && (ne2 == 1 || (w_nb2 % 32U) == 0U);
  if (w_aligned32) {
    LaunchFloat32Vec256Aligned<InputT, kRows, true, kHasAdd>(
        weights, input, dst, add_ptr, k, n, ne2, w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b,
        add_nb1, device, stream, allow_pdl);
  } else {
    LaunchFloat32Vec256Aligned<InputT, kRows, false, kHasAdd>(
        weights, input, dst, add_ptr, k, n, ne2, w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b,
        add_nb1, device, stream, allow_pdl);
  }
}

template <typename InputT, bool kHasAdd>
void DispatchFloat32Vec256(const float* weights, const InputT* input, float* dst,
                           const float* add_ptr, int k, int n, int rows, int ne2, std::size_t w_nb1,
                           std::size_t w_nb2, std::size_t in_nb1, std::size_t in_nb2,
                           std::int64_t dst_stride_b, std::int64_t add_nb1, int device,
                           cudaStream_t stream, bool allow_pdl) {
  constexpr int kChunk = 8;
  for (int col = 0; col < rows; col += kChunk) {
    const int chunk = std::min(kChunk, rows - col);
    const auto* chunk_in = reinterpret_cast<const InputT*>(reinterpret_cast<const char*>(input) +
                                                           static_cast<std::size_t>(col) * in_nb1);
    float* chunk_dst = dst + (static_cast<std::int64_t>(col) * n);
    const float* chunk_add =
        kHasAdd ? (add_ptr + static_cast<std::int64_t>(col) * add_nb1) : nullptr;
    switch (chunk) {
      case 1:
        LaunchFloat32Vec256<InputT, 1, kHasAdd>(weights, chunk_in, chunk_dst, chunk_add, k, n, ne2,
                                                w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b, add_nb1,
                                                device, stream, allow_pdl);
        break;
      case 2:
        LaunchFloat32Vec256<InputT, 2, kHasAdd>(weights, chunk_in, chunk_dst, chunk_add, k, n, ne2,
                                                w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b, add_nb1,
                                                device, stream, allow_pdl);
        break;
      case 3:
        LaunchFloat32Vec256<InputT, 3, kHasAdd>(weights, chunk_in, chunk_dst, chunk_add, k, n, ne2,
                                                w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b, add_nb1,
                                                device, stream, allow_pdl);
        break;
      case 4:
        LaunchFloat32Vec256<InputT, 4, kHasAdd>(weights, chunk_in, chunk_dst, chunk_add, k, n, ne2,
                                                w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b, add_nb1,
                                                device, stream, allow_pdl);
        break;
      case 5:
        LaunchFloat32Vec256<InputT, 5, kHasAdd>(weights, chunk_in, chunk_dst, chunk_add, k, n, ne2,
                                                w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b, add_nb1,
                                                device, stream, allow_pdl);
        break;
      case 6:
        LaunchFloat32Vec256<InputT, 6, kHasAdd>(weights, chunk_in, chunk_dst, chunk_add, k, n, ne2,
                                                w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b, add_nb1,
                                                device, stream, allow_pdl);
        break;
      case 7:
        LaunchFloat32Vec256<InputT, 7, kHasAdd>(weights, chunk_in, chunk_dst, chunk_add, k, n, ne2,
                                                w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b, add_nb1,
                                                device, stream, allow_pdl);
        break;
      default:
        LaunchFloat32Vec256<InputT, 8, kHasAdd>(weights, chunk_in, chunk_dst, chunk_add, k, n, ne2,
                                                w_nb1, w_nb2, in_nb1, in_nb2, dst_stride_b, add_nb1,
                                                device, stream, allow_pdl);
        break;
    }
  }
}

template <typename InputT, bool kHasAdd>
void DispatchBf16VecWithInput(const ggml_tensor* w, const ggml_tensor* x, float* dst,
                              const float* add_ptr, int k, int n, int rows, int ne2,
                              std::int64_t dst_stride_b, std::int64_t add_nb1, int device,
                              cudaStream_t stream, bool allow_pdl) {
  const auto* input = static_cast<const InputT*>(x->data);
  if (w->type == GGML_TYPE_F32) {
    DispatchFloat32Vec256<InputT, kHasAdd>(static_cast<const float*>(w->data), input, dst, add_ptr,
                                           k, n, rows, ne2, w->nb[1], w->nb[2], x->nb[1], x->nb[2],
                                           dst_stride_b, add_nb1, device, stream, allow_pdl);
  } else if (w->type == GGML_TYPE_F16) {
    DispatchFloat16Vec128<half, InputT, kHasAdd>(
        static_cast<const half*>(w->data), input, dst, add_ptr, k, n, rows, ne2, w->nb[1], w->nb[2],
        x->nb[1], x->nb[2], dst_stride_b, add_nb1, device, stream, allow_pdl);
  } else {
    DispatchFloat16Vec128<nv_bfloat16, InputT, kHasAdd>(
        static_cast<const nv_bfloat16*>(w->data), input, dst, add_ptr, k, n, rows, ne2, w->nb[1],
        w->nb[2], x->nb[1], x->nb[2], dst_stride_b, add_nb1, device, stream, allow_pdl);
  }
}

template <bool kHasAdd>
void LaunchBf16VecDispatch(ggml_backend_cuda_context& context, const ggml_tensor* mul_mat,
                           ggml_tensor* out, const ggml_tensor* bias) {
  const ggml_tensor* w = mul_mat->src[0];
  const ggml_tensor* x = mul_mat->src[1];
  auto* dst = static_cast<float*>(out->data);
  const float* add_ptr = kHasAdd ? static_cast<const float*>(bias->data) : nullptr;
  const std::int64_t add_nb1 =
      (kHasAdd && bias->ne[1] != 1) ? static_cast<std::int64_t>(bias->nb[1] / sizeof(float)) : 0;
  const int k = static_cast<int>(w->ne[0]);
  const int n = static_cast<int>(w->ne[1]);
  const int rows = static_cast<int>(x->ne[1]);
  const int ne2 = static_cast<int>(w->ne[2]);
  const std::int64_t dst_stride_b = static_cast<std::int64_t>(out->nb[2] / sizeof(float));
  const bool allow_pdl = IsWeightDerived(w);
  cudaStream_t stream = context.stream();
  if (x->type == GGML_TYPE_F32) {
    DispatchBf16VecWithInput<float, kHasAdd>(w, x, dst, add_ptr, k, n, rows, ne2, dst_stride_b,
                                             add_nb1, context.device, stream, allow_pdl);
  } else if (x->type == GGML_TYPE_F16) {
    DispatchBf16VecWithInput<half, kHasAdd>(w, x, dst, add_ptr, k, n, rows, ne2, dst_stride_b,
                                            add_nb1, context.device, stream, allow_pdl);
  } else {
    DispatchBf16VecWithInput<nv_bfloat16, kHasAdd>(w, x, dst, add_ptr, k, n, rows, ne2,
                                                   dst_stride_b, add_nb1, context.device, stream,
                                                   allow_pdl);
  }
}

}  // namespace

std::expected<void, KernelFailure> MulMatBf16Vec(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckMulMatBf16Vec(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    LaunchBf16VecDispatch<false>(context, node, node, nullptr);
  });
}

std::expected<void, KernelFailure> MulMatAddBf16Vec(LaunchContext& launch, ggml_tensor* mul_mat,
                                                    ggml_tensor* add) {
  if (auto checked = CheckMulMatAddBf16Vec(mul_mat, add); !checked) return checked;
  const ggml_tensor* bias = add->src[0] == mul_mat ? add->src[1] : add->src[0];
  return launch.Run(base::Bytes(0), [mul_mat, add, bias](ggml_backend_cuda_context& context) {
    LaunchBf16VecDispatch<true>(context, mul_mat, add, bias);
  });
}

namespace {

struct Bf16SiblingDesc {
  const void* weights;
  float* dst;
  int n;
  int block_end;
};

struct Bf16SiblingsKernelParams {
  Bf16SiblingDesc items[kBf16SiblingsMax];
  int count;
};

// Horizontal sibling BF16/F16 256-bit Blackwell streaming GEMV with PDL.
// Uses the exact same kBlockSize (128 for k < 4096 else 256), K-partition
// (col16 = tid + m * kBlockSize), LoadFloat16Vec256, AccumulateVec256Chunk,
// and warp/shared reduction as Float16Vec256PdlKernel so every output element
// is bit-identical (memcmp == 0) to standalone llmp.mul_mat.bf16_vec.
template <typename WeightT, int kRows, int kOutRows, int kBlockSize>
__global__ void __launch_bounds__(kBlockSize)
    Float16Vec256PdlSiblingsKernel(__grid_constant__ const Bf16SiblingsKernelParams params,
                                   const float* input, int k) {
  const int bid = static_cast<int>(blockIdx.x);
  const void* w_ptr = params.items[0].weights;
  float* dst = params.items[0].dst;
  int n = params.items[0].n;
  int block_start = 0;
#pragma unroll
  for (int i = 1; i < kBf16SiblingsMax; ++i) {
    if (i < params.count && bid >= params.items[i - 1].block_end) {
      w_ptr = params.items[i].weights;
      dst = params.items[i].dst;
      n = params.items[i].n;
      block_start = params.items[i - 1].block_end;
    }
  }
  const auto* weights = static_cast<const WeightT*>(w_ptr);
  const int row0 = (bid - block_start) * kOutRows;
  const int tid = static_cast<int>(threadIdx.x);
  const int ncols16 = k >> 4;
  const int stride_y4 = k >> 2;
  const Float16Vec256* x16[kOutRows];
#pragma unroll
  for (int r = 0; r < kOutRows; ++r) {
    const int rr = (row0 + r < n) ? (row0 + r) : (n - 1);
    x16[r] = reinterpret_cast<const Float16Vec256*>(weights + static_cast<std::int64_t>(rr) * k);
  }
  const auto* y4 = reinterpret_cast<const float4*>(input);
  float sum[kOutRows][kRows];
#pragma unroll
  for (int r = 0; r < kOutRows; ++r) {
#pragma unroll
    for (int j = 0; j < kRows; ++j) sum[r][j] = 0.0F;
  }

  // Overlap pass-0 weight cache-line prefetch to L2 with predecessor tail
  // without issuing LDG before PDL wait (RE-069 / pdl_audit.py).
  if (tid < ncols16) {
#pragma unroll
    for (int r = 0; r < kOutRows; ++r) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(x16[r] + tid));
    }
  }
#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
  asm volatile("" : : : "memory");
#endif
  Float16Vec256 u[kOutRows];
  if (tid < ncols16) {
#pragma unroll
    for (int r = 0; r < kOutRows; ++r) u[r] = LoadFloat16Vec256(x16[r] + tid);
  }

  // Keep kRows==4 (4x4=16 accumulators + params) <= 128 regs (2+ CTAs/SM):
  // still overlaps pass-0 weight loads before PDL sync without u_nxt doubling.
  if constexpr (kRows <= 3) {
    for (int col16 = tid; col16 < ncols16; col16 += kBlockSize) {
      Float16Vec256 u_nxt[kOutRows];
      const int next_col16 = col16 + kBlockSize;
      if (next_col16 < ncols16) {
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) u_nxt[r] = LoadFloat16Vec256(x16[r] + next_col16);
      }
      AccumulateVec256Chunk<WeightT, kRows, kOutRows>(u, y4, col16, stride_y4, sum);
      if (next_col16 < ncols16) {
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) u[r] = u_nxt[r];
      }
    }
  } else {
    for (int col16 = tid; col16 < ncols16; col16 += kBlockSize) {
      if (col16 != tid) {
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) u[r] = LoadFloat16Vec256(x16[r] + col16);
      }
      AccumulateVec256Chunk<WeightT, kRows, kOutRows>(u, y4, col16, stride_y4, sum);
    }
  }

#if __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif

  __shared__ float smem[kOutRows][kRows][kBlockSize / 32];
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int r = 0; r < kOutRows; ++r) {
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      float v = sum[r][j];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffU, v, off);
      if (lane == 0) smem[r][j][warp] = v;
    }
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int r = 0; r < kOutRows; ++r) {
      if (row0 + r < n) {
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
          float v = (lane < kBlockSize / 32) ? smem[r][j][lane] : 0.0F;
#pragma unroll
          for (int off = kBlockSize / 64; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffU, v, off);
          }
          if (lane == 0) dst[static_cast<std::int64_t>(j) * n + row0 + r] = v;
        }
      }
    }
  }
}

template <typename KernelFn>
void LaunchFloat16Vec256PdlSiblings(KernelFn fn, unsigned int blocks, unsigned int threads,
                                    int device, cudaStream_t stream, bool allow_pdl,
                                    const Bf16SiblingsKernelParams& params, const float* input,
                                    int k) {
  bool pdl = false;
  if (allow_pdl && device >= 0) {
    static std::array<std::atomic<int>, 16> cache{};
    const auto dev_idx = static_cast<std::size_t>(device);
    const int cached = device < 16 ? cache[dev_idx].load(std::memory_order_relaxed) : 0;
    if (cached != 0) {
      pdl = cached == 2;
    } else {
      cudaFuncAttributes attr{};
      pdl = ::llmp::kernels::device::SupportsPdl(device) &&
            cudaFuncGetAttributes(&attr, fn) == cudaSuccess && attr.binaryVersion >= 90 &&
            attr.ptxVersion >= 90;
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
    if (cudaLaunchKernelEx(&cfg, fn, params, input, k) == cudaSuccess) {
      return;
    }
    (void)cudaGetLastError();
  }
  fn<<<blocks, threads, 0, stream>>>(params, input, k);
}

// Warp-per-rows horizontal sibling BF16/F16 256-bit Blackwell streaming GEMV
// with PDL for siblings where every projection has n >= 256 and k >= 1024.
// Each warp independently owns kOutRows output rows (eliminating shared memory,
// __syncthreads(), and warp-0 reduction) and uses the exact same 32-lane
// K-reduction tree as Float16Vec256WarpPdlKernel (bit-exact C1..C8).
template <typename WeightT, int kRows, int kOutRows, int kWarps>
__global__ void __launch_bounds__(
    kWarps * 32,
    (kOutRows == 1 && kRows == 1)
        ? (48 / kWarps)
        : ((kOutRows == 1 && kRows == 2)
               ? (32 / kWarps)
               : (kRows <= 4 ? (24 / kWarps)
                             : (kRows <= 6 ? (16 / kWarps)
                                           : ((kRows == 8 && kOutRows == 2) ? (8 / kWarps)
                                                                            : (12 / kWarps))))))
    Float16Vec256WarpPdlSiblingsKernel(__grid_constant__ const Bf16SiblingsKernelParams params,
                                       const float* input, int k) {
  const int bid = static_cast<int>(blockIdx.x);
  const void* w_ptr = params.items[0].weights;
  float* dst = params.items[0].dst;
  int n = params.items[0].n;
  int block_start = 0;
#pragma unroll
  for (int i = 1; i < kBf16SiblingsMax; ++i) {
    if (i < params.count && bid >= params.items[i - 1].block_end) {
      w_ptr = params.items[i].weights;
      dst = params.items[i].dst;
      n = params.items[i].n;
      block_start = params.items[i - 1].block_end;
    }
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row0 = ((bid - block_start) * kWarps + warp) * kOutRows;
  if (row0 >= n) return;
  const auto* weights = static_cast<const WeightT*>(w_ptr);
  const int ncols16 = k >> 4;
  const int stride_y4 = k >> 2;
  const Float16Vec256* x16[kOutRows];
#pragma unroll
  for (int r = 0; r < kOutRows; ++r) {
    const int rr = (row0 + r < n) ? (row0 + r) : (n - 1);
    x16[r] = reinterpret_cast<const Float16Vec256*>(weights + static_cast<std::int64_t>(rr) * k);
  }
  const auto* y4 = reinterpret_cast<const float4*>(input);
  float sum[kOutRows][kRows];
#pragma unroll
  for (int r = 0; r < kOutRows; ++r) {
#pragma unroll
    for (int j = 0; j < kRows; ++j) sum[r][j] = 0.0F;
  }

  if (lane < ncols16) {
#pragma unroll
    for (int r = 0; r < kOutRows; ++r) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(x16[r] + lane));
    }
  }
#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
  asm volatile("" : : : "memory");
#endif
  Float16Vec256 u[kOutRows];
  if (lane < ncols16) {
#pragma unroll
    for (int r = 0; r < kOutRows; ++r) u[r] = LoadFloat16Vec256(x16[r] + lane);
  }

  if constexpr (kRows <= 4) {
    for (int col16 = lane; col16 < ncols16; col16 += 32) {
      Float16Vec256 u_nxt[kOutRows];
      const int next_col16 = col16 + 32;
      if (next_col16 < ncols16) {
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) u_nxt[r] = LoadFloat16Vec256(x16[r] + next_col16);
      }
      AccumulateVec256Chunk<WeightT, kRows, kOutRows>(u, y4, col16, stride_y4, sum);
      if (next_col16 < ncols16) {
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) u[r] = u_nxt[r];
      }
    }
  } else {
    for (int col16 = lane; col16 < ncols16; col16 += 32) {
      if (col16 != lane) {
#pragma unroll
        for (int r = 0; r < kOutRows; ++r) u[r] = LoadFloat16Vec256(x16[r] + col16);
      }
      AccumulateVec256Chunk<WeightT, kRows, kOutRows>(u, y4, col16, stride_y4, sum);
    }
  }

#if __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif

#pragma unroll
  for (int r = 0; r < kOutRows; ++r) {
    if (row0 + r < n) {
#pragma unroll
      for (int j = 0; j < kRows; ++j) {
        float v = sum[r][j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffU, v, off);
        if (lane == 0) dst[static_cast<std::int64_t>(j) * n + row0 + r] = v;
      }
    }
  }
}

template <typename WeightT, int kRows>
void LaunchFloat16Vec256SiblingsForRows(const Bf16SiblingsKernelParams& params,
                                        unsigned int total_blocks, const float* input, int k,
                                        int device, cudaStream_t stream, bool allow_pdl,
                                        bool use_warp, bool warp_two_out) {
  if (use_warp) {
    constexpr int kWarps = 4;
    if (warp_two_out) {
      constexpr int kOutRows = 2;
      LaunchFloat16Vec256PdlSiblings(
          Float16Vec256WarpPdlSiblingsKernel<WeightT, kRows, kOutRows, kWarps>, total_blocks,
          kWarps * 32, device, stream, allow_pdl, params, input, k);
    } else {
      constexpr int kOutRows = 1;
      LaunchFloat16Vec256PdlSiblings(
          Float16Vec256WarpPdlSiblingsKernel<WeightT, kRows, kOutRows, kWarps>, total_blocks,
          kWarps * 32, device, stream, allow_pdl, params, input, k);
    }
    return;
  }
  constexpr int kOutRows = (kRows <= 4) ? 4 : 2;
  if (k < 4096) {
    LaunchFloat16Vec256PdlSiblings(Float16Vec256PdlSiblingsKernel<WeightT, kRows, kOutRows, 128>,
                                   total_blocks, 128, device, stream, allow_pdl, params, input, k);
  } else {
    LaunchFloat16Vec256PdlSiblings(Float16Vec256PdlSiblingsKernel<WeightT, kRows, kOutRows, 256>,
                                   total_blocks, 256, device, stream, allow_pdl, params, input, k);
  }
}

template <typename WeightT>
void DispatchFloat16Vec256Siblings(const Bf16SiblingsKernelParams& params,
                                   unsigned int total_blocks, const float* input, int k, int rows,
                                   int device, cudaStream_t stream, bool allow_pdl, bool use_warp,
                                   bool warp_two_out) {
  switch (rows) {
    case 1:
      LaunchFloat16Vec256SiblingsForRows<WeightT, 1>(params, total_blocks, input, k, device, stream,
                                                     allow_pdl, use_warp, warp_two_out);
      break;
    case 2:
      LaunchFloat16Vec256SiblingsForRows<WeightT, 2>(params, total_blocks, input, k, device, stream,
                                                     allow_pdl, use_warp, warp_two_out);
      break;
    case 3:
      LaunchFloat16Vec256SiblingsForRows<WeightT, 3>(params, total_blocks, input, k, device, stream,
                                                     allow_pdl, use_warp, warp_two_out);
      break;
    case 4:
      LaunchFloat16Vec256SiblingsForRows<WeightT, 4>(params, total_blocks, input, k, device, stream,
                                                     allow_pdl, use_warp, warp_two_out);
      break;
    case 5:
      LaunchFloat16Vec256SiblingsForRows<WeightT, 5>(params, total_blocks, input, k, device, stream,
                                                     allow_pdl, use_warp, warp_two_out);
      break;
    case 6:
      LaunchFloat16Vec256SiblingsForRows<WeightT, 6>(params, total_blocks, input, k, device, stream,
                                                     allow_pdl, use_warp, warp_two_out);
      break;
    case 7:
      LaunchFloat16Vec256SiblingsForRows<WeightT, 7>(params, total_blocks, input, k, device, stream,
                                                     allow_pdl, use_warp, warp_two_out);
      break;
    default:
      LaunchFloat16Vec256SiblingsForRows<WeightT, 8>(params, total_blocks, input, k, device, stream,
                                                     allow_pdl, use_warp, warp_two_out);
      break;
  }
}

}  // namespace

std::expected<void, KernelFailure> MulMatBf16Siblings(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckBf16Siblings(node); !checked) return checked;
  return launch.Run(base::Bytes(0), [node](ggml_backend_cuda_context& context) {
    const int count = static_cast<int>(LlmpOpInt(node, 0));
    const ggml_tensor* input = node->src[count];
    const int k = static_cast<int>(input->ne[0]);
    const int rows = static_cast<int>(input->ne[1]);
    Bf16SiblingsLayout layout{};
    layout.rows = rows;
    layout.count = count;
    bool allow_pdl = true;
    bool all_large_n = k >= 1024;
    std::int64_t total_rows = 0;
    for (int i = 0; i < count; ++i) {
      const std::int64_t ni = node->src[i]->ne[1];
      layout.n[static_cast<std::size_t>(i)] = ni;
      total_rows += ni;
      if (ni < 256) all_large_n = false;
      if (!IsStaticWeightLeaf(node->src[i])) allow_pdl = false;
    }
    const DeviceGemvProps props = GetDeviceGemvProps(context.device);
    const bool warp_two_out = total_rows >= static_cast<std::int64_t>(128) * props.nsm;
    const int rows_per_block = all_large_n ? (warp_two_out ? 8 : 4) : (rows <= 4 ? 4 : 2);
    Bf16SiblingsKernelParams params{};
    params.count = count;
    auto* base = static_cast<std::byte*>(node->data);
    int block_cursor = 0;
    for (int i = 0; i < count; ++i) {
      const int n = static_cast<int>(node->src[i]->ne[1]);
      block_cursor += (n + rows_per_block - 1) / rows_per_block;
      params.items[i] = Bf16SiblingDesc{
          .weights = node->src[i]->data,
          .dst = reinterpret_cast<float*>(base + layout.offset(i)),
          .n = n,
          .block_end = block_cursor,
      };
    }
    const auto total_blocks = static_cast<unsigned int>(block_cursor);
    const auto* x = static_cast<const float*>(input->data);
    cudaStream_t stream = context.stream();
    if (node->src[0]->type == GGML_TYPE_F16) {
      DispatchFloat16Vec256Siblings<half>(params, total_blocks, x, k, rows, context.device, stream,
                                          allow_pdl, all_large_n, warp_two_out);
    } else {
      DispatchFloat16Vec256Siblings<nv_bfloat16>(params, total_blocks, x, k, rows, context.device,
                                                 stream, allow_pdl, all_large_n, warp_two_out);
    }
    CUDA_CHECK(cudaGetLastError());
  });
}

}  // namespace llmp::kernels::ggml
