// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// A copy of ggml mmq.cuh's expert branch of mul_mat_q (over upstream's
// expert tile list, 69ee2ecc0) and of mul_mat_q_process_tile, specialized to
// the occupancy-two J64 IQ2_XXS (patch 0021) and J128 IQ2_XS pair products,
// launched with row tiles innermost, with one change: the MMA write-back applies
// unary.cuh's ggml_cuda_op_swiglu_clamp_single to the separately written
// gate value and this product, and stores the activation instead of the up
// product. Products, accumulation order and the activation's arithmetic are
// the separate kernels'; built with the same -use_fast_math as GGML.

#include <cuda_runtime.h>

#include <cstdint>

#include "common.cuh"
#include "kernels/ggml/ggml_support.h"
#include "kernels/ggml/mul_mat_q_glu.cuh"
#include "kernels/ggml/mxfp8_quant.cuh"
#include "kernels/ggml/q4k_q80_int8_mma.cuh"
#include "kernels/ggml/validate_ext.h"
#include "mmq.cuh"
#include "unary.cuh"

namespace llmp::kernels::ggml {
namespace {

constexpr bool kFallback = false;
constexpr ggml_prec kPrec = GGML_PREC_Q8;  // the pair quantizes its activations to Q8_1

// All Q8_1-activation GLU pair products use occupancy-two J64 on GB10:
// <= 48 KiB SMEM (including staged Q8_1 prequant write-back) and <= 128 regs.
// Measured faster than J128 at occupancy 1 on GB10 across Q4_K, IQ3_XXS, and Q8_0.
template <ggml_type kType>
constexpr int kJOf = 64;
template <ggml_type kType>
constexpr int kOccupancyOf = 2;

template <ggml_type kType, bool kQ8, int kJ = kJOf<kType>>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(kType, kJ, kFallback, kPrec),
                  kOccupancyOf<kType>) __global__
    void Iq2PairGluUpKernel(const char* __restrict__ x, const int* __restrict__ y,
                            const int32_t* __restrict__ ids_dst,
                            const ggml_cuda_mm_id_tile_spec* __restrict__ tile_spec,
                            float* __restrict__ dst, const float* __restrict__ gate,
                            const ggml_glu_op glu_op, const float limit,
                            const uint3 blocks_per_ne00, const int nrows_x, const int stride_row_x,
                            const int ncols_y, const int stride_col_dst, const uint3 channel_ratio,
                            const int stride_channel_x, void* __restrict__ q8, const int q8_ncols,
                            const int q8_layout) {
#if defined(TURING_MMA_AVAILABLE)
  constexpr int warp_size = ggml_cuda_get_physical_warp_size();
  constexpr int nwarps = ggml_cuda_mmq_get_nthreads(kType, kJ, kFallback, kPrec) / warp_size;
  constexpr int qk = ggml_cuda_type_traits<kType>::qk;
  constexpr int I = ggml_cuda_mmq_get_I(kType, kJ, kFallback, kPrec);
  constexpr ggml_cuda_mmq_load_tiles_t load_tiles =
      ggml_cuda_mmq_get_load_tiles<kType, kJ, kFallback, kPrec, false>();
  constexpr ggml_cuda_mmq_vec_dot_t vec_dot =
      ggml_cuda_mmq_get_vec_dot<kType, kJ, kFallback, kPrec>();

  extern __shared__ int ids_dst_shared[];
#pragma unroll
  for (int j0 = 0; j0 < kJ; j0 += nwarps * warp_size) {
    const int j = j0 + threadIdx.y * warp_size + threadIdx.x;
    if (j0 + nwarps * warp_size > kJ && j >= kJ) {
      break;
    }
    ids_dst_shared[j] = j;
  }
  __syncthreads();

  const ggml_cuda_mm_id_tile_spec tile = tile_spec[blockIdx.y];
  const int zt = tile.expert;
  const int it = blockIdx.x;
  const int col_low = tile.col_low;
  const int col_diff = tile.col_high - tile.col_low;
  if (col_diff <= 0) {
    return;
  }
#pragma unroll
  for (int j0 = 0; j0 < kJ; j0 += nwarps * warp_size) {
    const int j = j0 + threadIdx.y * warp_size + threadIdx.x;
    if (j0 + nwarps * warp_size > kJ && j >= kJ) {
      break;
    }
    ids_dst_shared[j] = ids_dst[col_low + j];
  }
  __syncthreads();

  const int offset_y = col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
  const int offset_dst = it * I;
  const int tile_y_max_j = col_diff - 1;
  const int offset_x = fastdiv(zt, channel_ratio) * stride_channel_x + it * I * stride_row_x;
  const int tile_x_max_i = nrows_x - it * I - 1;
  y += offset_y;
  dst += offset_dst;
  gate += offset_dst;

  // mul_mat_q_process_tile<kType, kJ, false, false, GGML_PREC_Q8, false>, kb0 0..blocks_per_ne00.
  int* tile_y = ids_dst_shared + kJ;
  int* tile_x = tile_y + GGML_PAD(kJ * MMQ_TILE_Y_K, nwarps * warp_size);
  constexpr int ne_block = QK8_1_MMQ;
  constexpr int ITER_K = ggml_cuda_mmq_get_K_vram(kType, kJ, kFallback, kPrec);
  constexpr int blocks_per_iter = ITER_K / qk;
  float sum[kJ * I / (nwarps * warp_size)] = {0.0f};
  constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);
  const int kb0_stop = static_cast<int>(blocks_per_ne00.z);
  for (int kb0 = 0; kb0 < kb0_stop; kb0 += blocks_per_iter) {
    load_tiles(x, nullptr, tile_x, offset_x + kb0, tile_x_max_i, stride_row_x);
    {
      const int* by0 = y + (static_cast<int64_t>(ncols_y) * (kb0 * qk / ne_block) * sz);
#pragma unroll
      for (int l0 = 0; l0 < kJ * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
        const int l = l0 + threadIdx.y * warp_size + threadIdx.x;
        tile_y[l] = by0[l];
      }
    }
    __syncthreads();
    vec_dot(tile_x, tile_y, sum, 0);
    __syncthreads();
    {
      const int* by0 = y + (static_cast<int64_t>(ncols_y) * ((kb0 * qk / ne_block) * sz + sz));
#pragma unroll
      for (int l0 = 0; l0 < kJ * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
        const int l = l0 + threadIdx.y * warp_size + threadIdx.x;
        tile_y[l] = by0[l];
      }
    }
    __syncthreads();
    vec_dot(tile_x, tile_y, sum, MMQ_TILE_NE_K);
    __syncthreads();
  }

  // ggml_cuda_mmq_write_back_mma's layout, storing the activation: to the
  // destination, or (kQ8) to shared memory, column-major, for quantization.
  using tile_C = ggml_cuda_mma::tile<16, 8, int>;
  constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(kType, kJ, kFallback, kPrec);
  constexpr int ntx = rows_per_warp / tile_C::I;
  constexpr int ld = I + 4;  // the staged column stride, float4-aligned
  float* stage = reinterpret_cast<float*>(tile_y);
  static_assert(!kQ8 || (I % 64 == 0 && kJ % 2 == 0));
  const int i0 = (threadIdx.y / ntx) * (ntx * tile_C::I);
#pragma unroll
  for (int j0 = 0; j0 < kJ; j0 += ntx * tile_C::J) {
#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
      for (int l = 0; l < tile_C::ne; ++l) {
        const int j = j0 + (threadIdx.y % ntx) * tile_C::J + tile_C::get_j(l);
        if (j > tile_y_max_j) {
          continue;
        }
        const int i = i0 + n * tile_C::I + tile_C::get_i(l);
        const int k = ids_dst_shared[j] * stride_col_dst + i;
        const float a = ggml_cuda_op_glu_single(glu_op, gate[k],
                                                sum[(j0 / tile_C::J + n) * tile_C::ne + l], limit);
        if constexpr (kQ8) {
          stage[(j * ld) + i] = a;
        } else {
          dst[k] = a;
        }
      }
    }
  }
  if constexpr (kQ8) {
    // quantize.cu's quantize_mmq_q8_1 of each activation column, written at
    // its sorted (compact) column: D2S6 (q8_layout == 0, half-warp 64-val
    // scale / 16-val sum), D4 (q8_layout == 1, quarter-warp 32-val scale), or
    // DS4 (q8_layout == 2, quarter-warp 32-val scale + sum).
    __syncthreads();
    block_q8_1_mmq* q8_blocks = static_cast<block_q8_1_mmq*>(q8);
    const int lane = static_cast<int>(threadIdx.x);
    if (q8_layout == 0) {
      const int half = lane / 16;
      constexpr int chunks = I / 64;
      static_assert((kJ * chunks) % (nwarps * 2) == 0);
      for (int base = 0; base < kJ * chunks; base += nwarps * 2) {
        const int u = base + (static_cast<int>(threadIdx.y) * 2) + half;
        const int j = u / chunks;
        const int i = ((u % chunks) * 64) + ((lane % 16) * 4);
        const bool active = j <= tile_y_max_j;
        const float4 xi = active ? *reinterpret_cast<const float4*>(stage + (j * ld) + i)
                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float amax = fabsf(xi.x);
        amax = fmaxf(amax, fabsf(xi.y));
        amax = fmaxf(amax, fabsf(xi.z));
        amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
        for (int offset = 64 / 8; offset > 0; offset >>= 1) {
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
        }
        const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        char4 q;
        q.x = roundf(xi.x * d_inv);
        q.y = roundf(xi.y * d_inv);
        q.z = roundf(xi.z * d_inv);
        q.w = roundf(xi.w * d_inv);
        const float d = amax > 0.0f ? (1.0f / d_inv) : 0.0f;
        int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);
#pragma unroll
        for (int offset = 16 / 8; offset > 0; offset >>= 1) {
          sum_q += __shfl_xor_sync(0xFFFFFFFF, sum_q, offset, WARP_SIZE);
        }
        const float s = d * float(sum_q);
        if (active) {
          const int feature = (it * I) + i;
          const int k_block = feature / QK8_1_MMQ;
          const int iqs = feature % QK8_1_MMQ;
          const int64_t ib = (static_cast<int64_t>(k_block) * q8_ncols) + col_low + j;
          char4* yqs4 = reinterpret_cast<char4*>(q8_blocks[ib].qs);
          yqs4[iqs / 4] = q;
          if (iqs % 16 == 0 && iqs < 96) {
            q8_blocks[ib].d2s6[2 + (iqs / 16)] = s;
            if (iqs % 64 == 0) {
              q8_blocks[ib].d2s6[iqs / 64] = d;
            }
          }
        }
      }
    } else {
      const int quarter = lane / 8;
      const int lane_in_q = lane & 7;
      constexpr int chunks = I / 32;
      static_assert((kJ * chunks) % (nwarps * 4) == 0);
      const bool write_ds4 = q8_layout == 2;
      for (int base = 0; base < kJ * chunks; base += nwarps * 4) {
        const int u = base + (static_cast<int>(threadIdx.y) * 4) + quarter;
        const int j = u / chunks;
        const int i = ((u % chunks) * 32) + (lane_in_q * 4);
        const bool active = j <= tile_y_max_j;
        const float4 xi = active ? *reinterpret_cast<const float4*>(stage + (j * ld) + i)
                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float amax = fabsf(xi.x);
        amax = fmaxf(amax, fabsf(xi.y));
        amax = fmaxf(amax, fabsf(xi.z));
        amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
        for (int offset = 32 / 8; offset > 0; offset >>= 1) {
          amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
        }
        const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        char4 q;
        q.x = roundf(xi.x * d_inv);
        q.y = roundf(xi.y * d_inv);
        q.z = roundf(xi.z * d_inv);
        q.w = roundf(xi.w * d_inv);
        const float d = amax > 0.0f ? (1.0f / d_inv) : 0.0f;
        float s = 0.0f;
        if (write_ds4) {
          int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);
#pragma unroll
          for (int offset = 32 / 8; offset > 0; offset >>= 1) {
            sum_q += __shfl_xor_sync(0xFFFFFFFF, sum_q, offset, WARP_SIZE);
          }
          s = d * float(sum_q);
        }
        if (active) {
          const int feature = (it * I) + i;
          const int k_block = feature / QK8_1_MMQ;
          const int iqs = feature % QK8_1_MMQ;
          const int64_t ib = (static_cast<int64_t>(k_block) * q8_ncols) + col_low + j;
          char4* yqs4 = reinterpret_cast<char4*>(q8_blocks[ib].qs);
          yqs4[iqs / 4] = q;
          if (iqs % 32 == 0) {
            if (write_ds4) {
              q8_blocks[ib].ds4[iqs / 32] = make_half2(d, s);
            } else {
              q8_blocks[ib].d4[iqs / 32] = d;
            }
          }
        }
      }
    }
  }
  GGML_UNUSED(tile_x_max_i);

#else
  GGML_UNUSED_VARS(x, y, ids_dst, tile_spec, dst, gate, glu_op, limit, blocks_per_ne00, nrows_x,
                   stride_row_x, ncols_y, stride_col_dst, channel_ratio, stride_channel_x, q8,
                   q8_ncols, q8_layout);
  NO_DEVICE_CODE;
#endif  // defined(TURING_MMA_AVAILABLE)
}

template <ggml_type kType, bool kQ8, int kJ = kJOf<kType>>
cudaError_t Launch(ggml_backend_cuda_context& ctx, const mmq_args& args, const float* gate,
                   ggml_glu_op glu_op, float limit, void* q8, int q8_layout, cudaStream_t stream) {
  static_cast<void>(ctx);  // the caller's pool holds the tile list
  const int device = ggml_cuda_get_device();
  const int cc = ggml_cuda_info().devices[device].cc;
  // Compact Q8_1 gate/up experts over a prefill chunk of kDsv4StagePairMinRows to
  // kDsv4StageMaxRows tokens (the caller checks the tokens; here the routed
  // rows), over upstream's tile list built for kJ.
  // Measured on the GB10: its profile (IntegratedBlockScaledDevice), not its number.
  if (!internal::IntegratedBlockScaledDevice(device) || args.type_x != kType ||
      args.ncols_x < 256 || args.ncols_x % 256 != 0 || args.nrows_x <= 0 ||
      args.nrows_x % 128 != 0 || args.ncols_dst < kDsv4StagePairMinRows ||
      args.ncols_dst > static_cast<int64_t>(kDsv4StageMaxRows) * args.nchannels_x ||
      args.ncols_y != args.ncols_dst || args.nrows_dst != args.nrows_x || args.nchannels_x < 16 ||
      args.nchannels_x > 1024 || args.nchannels_y != 1 || args.nsamples_x != 1 ||
      args.nsamples_y != 1 || args.ids_dst == nullptr || args.tile_spec == nullptr ||
      args.J_best != kJ || args.ntj != ggml_cuda_mm_ids_n_tiles(args.nchannels_x, args.ncols_dst, kJ) ||
      args.ntj > 65535 || (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_SWIGLU_CLAMP) ||
      (kQ8 && (q8_layout < 0 || q8_layout > 2))) {
    return cudaErrorInvalidValue;
  }
  const int warp_size = ggml_cuda_info().devices[device].warp_size;
  const size_t smpbo = ggml_cuda_info().devices[device].smpbo;
  const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(kType, kJ, kFallback, cc, kPrec);
  const int nwarps = config.nthreads / warp_size;
  const size_t mmq_shared = mmq_get_nbytes_shared(config, cc);
  const dim3 block_dims(static_cast<unsigned>(warp_size), static_cast<unsigned>(nwarps), 1);
  // The quantizing write-back stages kJ columns of I + 4 floats over the
  // tiles, after the column ids: size dynamic SMEM to the max of the MMA tiles
  // and the staged write-back.
  const size_t staged =
      static_cast<size_t>(kJ) * (sizeof(int) + (static_cast<size_t>(config.I + 4) * sizeof(float)));
  if (kQ8 != (q8 != nullptr)) {
    return cudaErrorInvalidValue;
  }
  const size_t nbytes_shared = kQ8 && staged > mmq_shared ? staged : mmq_shared;
  if (nbytes_shared > smpbo) {
    return cudaErrorInvalidValue;
  }
  CUDA_SET_SHARED_MEMORY_LIMIT((Iq2PairGluUpKernel<kType, kQ8, kJ>),
                               static_cast<int>(nbytes_shared));
  const auto nty = static_cast<unsigned>((args.nrows_x + config.I - 1) / config.I);
  const uint3 blocks_per_ne00_fd =
      init_fastdiv_values(static_cast<uint64_t>(args.ncols_x / ggml_cuda_type_traits<kType>::qk));
  // Expert products index the weights by the list's expert alone.
  const uint3 channel_ratio_fd = init_fastdiv_values(1);
  // Row tiles innermost: a list entry's activation tile stays in L2 while
  // its expert's row tiles read it.
  const dim3 grid(nty, static_cast<unsigned>(args.ntj), 1);
  Iq2PairGluUpKernel<kType, kQ8, kJ><<<grid, block_dims, nbytes_shared, stream>>>(
      args.x, args.y, args.ids_dst, args.tile_spec, static_cast<float*>(args.dst), gate, glu_op, limit,
      blocks_per_ne00_fd, static_cast<int>(args.nrows_x), static_cast<int>(args.stride_row_x),
      static_cast<int>(args.ncols_y), static_cast<int>(args.nrows_dst), channel_ratio_fd,
      static_cast<int>(args.stride_channel_x), q8, static_cast<int>(args.ncols_y), q8_layout);
  return cudaGetLastError();
}

template <ggml_type kType, int kJ = kJOf<kType>>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(kType, kJ, kFallback, kPrec),
                  kOccupancyOf<kType>) __global__
    void Iq2CompactRelu2Q8Kernel(const char* __restrict__ x, const int* __restrict__ y,
                                 const ggml_cuda_mm_id_tile_spec* __restrict__ tile_spec,
                                 const uint3 blocks_per_ne00, const int nrows_x,
                                 const int stride_row_x, const int ncols_y,
                                 const uint3 channel_ratio, const int stride_channel_x,
                                 void* __restrict__ q8, const int q8_ncols) {
#if defined(TURING_MMA_AVAILABLE)
  constexpr int warp_size = ggml_cuda_get_physical_warp_size();
  constexpr int nwarps = ggml_cuda_mmq_get_nthreads(kType, kJ, kFallback, kPrec) / warp_size;
  constexpr int qk = ggml_cuda_type_traits<kType>::qk;
  constexpr int I = ggml_cuda_mmq_get_I(kType, kJ, kFallback, kPrec);
  constexpr ggml_cuda_mmq_load_tiles_t load_tiles =
      ggml_cuda_mmq_get_load_tiles<kType, kJ, kFallback, kPrec, false>();
  constexpr ggml_cuda_mmq_vec_dot_t vec_dot =
      ggml_cuda_mmq_get_vec_dot<kType, kJ, kFallback, kPrec>();

  extern __shared__ int smem[];

  const ggml_cuda_mm_id_tile_spec tile = tile_spec[blockIdx.y];
  const int zt = tile.expert;
  const int it = blockIdx.x;
  const int col_low = tile.col_low;
  const int col_diff = tile.col_high - tile.col_low;
  if (col_diff <= 0) {
    return;
  }

  const int offset_y = col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
  const int tile_y_max_j = col_diff - 1;
  const int offset_x = fastdiv(zt, channel_ratio) * stride_channel_x + it * I * stride_row_x;
  const int tile_x_max_i = nrows_x - it * I - 1;
  y += offset_y;

  int* tile_y = smem;
  int* tile_x = tile_y + GGML_PAD(kJ * MMQ_TILE_Y_K, nwarps * warp_size);
  constexpr int ne_block = QK8_1_MMQ;
  constexpr int ITER_K = ggml_cuda_mmq_get_K_vram(kType, kJ, kFallback, kPrec);
  constexpr int blocks_per_iter = ITER_K / qk;
  float sum[kJ * I / (nwarps * warp_size)] = {0.0f};
  constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);
  const int kb0_stop = static_cast<int>(blocks_per_ne00.z);
  for (int kb0 = 0; kb0 < kb0_stop; kb0 += blocks_per_iter) {
    load_tiles(x, nullptr, tile_x, offset_x + kb0, tile_x_max_i, stride_row_x);
    {
      const int* by0 = y + (static_cast<int64_t>(ncols_y) * (kb0 * qk / ne_block) * sz);
#pragma unroll
      for (int l0 = 0; l0 < kJ * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
        const int l = l0 + threadIdx.y * warp_size + threadIdx.x;
        tile_y[l] = by0[l];
      }
    }
    __syncthreads();
    vec_dot(tile_x, tile_y, sum, 0);
    __syncthreads();
    {
      const int* by0 = y + (static_cast<int64_t>(ncols_y) * ((kb0 * qk / ne_block) * sz + sz));
#pragma unroll
      for (int l0 = 0; l0 < kJ * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
        const int l = l0 + threadIdx.y * warp_size + threadIdx.x;
        tile_y[l] = by0[l];
      }
    }
    __syncthreads();
    vec_dot(tile_x, tile_y, sum, MMQ_TILE_NE_K);
    __syncthreads();
  }

  // Stage relu2(sum) column-major in shared memory, then quantize directly
  // into D4 Q8_1 MMQ blocks at each sorted (compact) column.
  using tile_C = ggml_cuda_mma::tile<16, 8, int>;
  constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(kType, kJ, kFallback, kPrec);
  constexpr int ntx = rows_per_warp / tile_C::I;
  constexpr int ld = I + 4;  // float4-aligned staged column stride
  float* stage = reinterpret_cast<float*>(smem);
  static_assert(I % 32 == 0 && kJ % 2 == 0);
  const int i0 = (threadIdx.y / ntx) * (ntx * tile_C::I);
#pragma unroll
  for (int j0 = 0; j0 < kJ; j0 += ntx * tile_C::J) {
#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
      for (int l = 0; l < tile_C::ne; ++l) {
        const int j = j0 + (threadIdx.y % ntx) * tile_C::J + tile_C::get_j(l);
        if (j > tile_y_max_j) {
          continue;
        }
        const int i = i0 + n * tile_C::I + tile_C::get_i(l);
        const float v = sum[(j0 / tile_C::J + n) * tile_C::ne + l];
        const float r = v > 0.0f ? v : 0.0f;
        stage[(j * ld) + i] = r * r;
      }
    }
  }
  __syncthreads();

  // quantize.cu's quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4, false> of each
  // activation column: each quarter-warp (8 lanes) takes 32 consecutive values
  // (4 per lane), matching vals_per_scale = 32 with no sum reduction.
  block_q8_1_mmq* q8_blocks = static_cast<block_q8_1_mmq*>(q8);
  const int lane = static_cast<int>(threadIdx.x);
  const int quarter = lane / 8;
  const int lane_in_q = lane & 7;
  constexpr int chunks = I / 32;
  static_assert((kJ * chunks) % (nwarps * 4) == 0);
  for (int base = 0; base < kJ * chunks; base += nwarps * 4) {
    const int u = base + (static_cast<int>(threadIdx.y) * 4) + quarter;
    const int j = u / chunks;
    const int i = ((u % chunks) * 32) + (lane_in_q * 4);
    const bool active = j <= tile_y_max_j;
    const float4 xi = active ? *reinterpret_cast<const float4*>(stage + (j * ld) + i)
                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
    for (int offset = 32 / 8; offset > 0; offset >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }
    const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    char4 q;
    q.x = roundf(xi.x * d_inv);
    q.y = roundf(xi.y * d_inv);
    q.z = roundf(xi.z * d_inv);
    q.w = roundf(xi.w * d_inv);
    const float d = amax > 0.0f ? (1.0f / d_inv) : 0.0f;
    if (active) {
      const int feature = (it * I) + i;
      const int k_block = feature / QK8_1_MMQ;
      const int iqs = feature % QK8_1_MMQ;
      const int64_t ib = (static_cast<int64_t>(k_block) * q8_ncols) + col_low + j;
      char4* yqs4 = reinterpret_cast<char4*>(q8_blocks[ib].qs);
      yqs4[iqs / 4] = q;
      if (iqs % 32 == 0) {
        q8_blocks[ib].d4[iqs / 32] = d;
      }
    }
  }
  GGML_UNUSED(tile_x_max_i);
#else
  GGML_UNUSED_VARS(x, y, tile_spec, blocks_per_ne00, nrows_x, stride_row_x, ncols_y, channel_ratio,
                   stride_channel_x, q8, q8_ncols);
  NO_DEVICE_CODE;
#endif  // defined(TURING_MMA_AVAILABLE)
}

template <ggml_type kType>
cudaError_t LaunchRelu2Q8(ggml_backend_cuda_context& ctx, const mmq_args& args, void* q8,
                          cudaStream_t stream) {
  constexpr int kJ = kJOf<kType>;
  static_cast<void>(ctx);
  const int device = ggml_cuda_get_device();
  const int cc = ggml_cuda_info().devices[device].cc;
  if (cc < GGML_CUDA_CC_AMPERE || args.type_x != kType || args.ncols_x < 256 ||
      args.ncols_x % 256 != 0 || args.nrows_x <= 0 || args.nrows_x % 128 != 0 ||
      args.ncols_dst < kDsv4StagePairMinRows ||
      args.ncols_dst > static_cast<int64_t>(kDsv4StageMaxRows) * args.nchannels_x ||
      args.ncols_y != args.ncols_dst || args.nrows_dst != args.nrows_x || args.nchannels_x < 1 ||
      args.nchannels_x > 1024 || args.nchannels_y != 1 || args.nsamples_x != 1 ||
      args.nsamples_y != 1 || args.tile_spec == nullptr || args.J_best != kJ ||
      args.ntj != ggml_cuda_mm_ids_n_tiles(args.nchannels_x, args.ncols_dst, kJ) || args.ntj > 65535 ||
      q8 == nullptr) {
    return cudaErrorInvalidValue;
  }
  const int warp_size = ggml_cuda_info().devices[device].warp_size;
  const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(kType, kJ, kFallback, cc, kPrec);
  const int nwarps = config.nthreads / warp_size;
  const size_t nbytes_shared = mmq_get_nbytes_shared(config, cc);
  const dim3 block_dims(static_cast<unsigned>(warp_size), static_cast<unsigned>(nwarps), 1);
  const size_t staged = static_cast<size_t>(kJ) * static_cast<size_t>(config.I + 4) * sizeof(float);
  if (staged > nbytes_shared) {
    return cudaErrorInvalidValue;
  }
  CUDA_SET_SHARED_MEMORY_LIMIT((Iq2CompactRelu2Q8Kernel<kType>), static_cast<int>(nbytes_shared));
  const auto nty = static_cast<unsigned>((args.nrows_x + config.I - 1) / config.I);
  const uint3 blocks_per_ne00_fd =
      init_fastdiv_values(static_cast<uint64_t>(args.ncols_x / ggml_cuda_type_traits<kType>::qk));
  const uint3 channel_ratio_fd = init_fastdiv_values(1);
  const dim3 grid(nty, static_cast<unsigned>(args.ntj), 1);
  Iq2CompactRelu2Q8Kernel<kType><<<grid, block_dims, nbytes_shared, stream>>>(
      args.x, args.y, args.tile_spec, blocks_per_ne00_fd, static_cast<int>(args.nrows_x),
      static_cast<int>(args.stride_row_x), static_cast<int>(args.ncols_y), channel_ratio_fd,
      static_cast<int>(args.stride_channel_x), q8, static_cast<int>(args.ncols_y));
  return cudaGetLastError();
}

template <bool kMxfp8>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(GGML_TYPE_MXFP4, 64, kFallback, GGML_PREC_F8),
                  2) __global__
    void Mxfp4PairGluUpKernel(const char* __restrict__ x, const int* __restrict__ y,
                              const int32_t* __restrict__ ids_dst,
                              const ggml_cuda_mm_id_tile_spec* __restrict__ tile_spec,
                              float* __restrict__ dst, const float* __restrict__ gate,
                              const ggml_glu_op glu_op, const float limit,
                              const uint3 blocks_per_ne00, const int nrows_x,
                              const int stride_row_x, const int ncols_y, const int stride_col_dst,
                              const uint3 channel_ratio, const int stride_channel_x,
                              void* __restrict__ mxfp8, const int mxfp8_ncols) {
#if defined(BLACKWELL_MMA_AVAILABLE)
  constexpr ggml_type kType = GGML_TYPE_MXFP4;
  constexpr int kJ = 64;
  constexpr ggml_prec kPrecF8 = GGML_PREC_F8;
  constexpr int warp_size = ggml_cuda_get_physical_warp_size();
  constexpr int nwarps = ggml_cuda_mmq_get_nthreads(kType, kJ, kFallback, kPrecF8) / warp_size;
  constexpr int qk = ggml_cuda_type_traits<kType>::qk;
  constexpr int I = ggml_cuda_mmq_get_I(kType, kJ, kFallback, kPrecF8);
  constexpr ggml_cuda_mmq_load_tiles_t load_tiles =
      ggml_cuda_mmq_get_load_tiles<kType, kJ, kFallback, kPrecF8, false>();
  constexpr ggml_cuda_mmq_vec_dot_t vec_dot =
      ggml_cuda_mmq_get_vec_dot<kType, kJ, kFallback, kPrecF8>();

  extern __shared__ int ids_dst_shared[];
#pragma unroll
  for (int j0 = 0; j0 < kJ; j0 += nwarps * warp_size) {
    const int j = j0 + threadIdx.y * warp_size + threadIdx.x;
    if (j0 + nwarps * warp_size > kJ && j >= kJ) {
      break;
    }
    ids_dst_shared[j] = j;
  }
  __syncthreads();

  const ggml_cuda_mm_id_tile_spec tile = tile_spec[blockIdx.y];
  const int zt = tile.expert;
  const int it = blockIdx.x;
  const int col_low = tile.col_low;
  const int col_diff = tile.col_high - tile.col_low;
  if (col_diff <= 0) {
    return;
  }
#pragma unroll
  for (int j0 = 0; j0 < kJ; j0 += nwarps * warp_size) {
    const int j = j0 + threadIdx.y * warp_size + threadIdx.x;
    if (j0 + nwarps * warp_size > kJ && j >= kJ) {
      break;
    }
    ids_dst_shared[j] = ids_dst[col_low + j];
  }
  __syncthreads();

  const int offset_y = col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
  const int offset_dst = it * I;
  const int tile_y_max_j = col_diff - 1;
  const int offset_x = fastdiv(zt, channel_ratio) * stride_channel_x + it * I * stride_row_x;
  const int tile_x_max_i = nrows_x - it * I - 1;
  y += offset_y;
  dst += offset_dst;
  gate += offset_dst;

  int* tile_y = ids_dst_shared + kJ;
  int* tile_x = tile_y + GGML_PAD(kJ * MMQ_TILE_Y_K, nwarps * warp_size);
  constexpr int ne_block = QK8_1_MMQ;
  constexpr int ITER_K = ggml_cuda_mmq_get_K_vram(kType, kJ, kFallback, kPrecF8);
  constexpr int blocks_per_iter = ITER_K / qk;
  float sum[kJ * I / (nwarps * warp_size)] = {0.0f};
  constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);
  const int kb0_stop = static_cast<int>(blocks_per_ne00.z);
  for (int kb0 = 0; kb0 < kb0_stop; kb0 += blocks_per_iter) {
    load_tiles(x, nullptr, tile_x, offset_x + kb0, tile_x_max_i, stride_row_x);
    {
      const int* by0 = y + (static_cast<int64_t>(ncols_y) * (kb0 * qk / ne_block) * sz);
#pragma unroll
      for (int l0 = 0; l0 < kJ * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
        const int l = l0 + threadIdx.y * warp_size + threadIdx.x;
        tile_y[l] = by0[l];
      }
    }
    __syncthreads();
    vec_dot(tile_x, tile_y, sum, 0);
    __syncthreads();
    {
      const int* by0 = y + (static_cast<int64_t>(ncols_y) * ((kb0 * qk / ne_block) * sz + sz));
#pragma unroll
      for (int l0 = 0; l0 < kJ * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
        const int l = l0 + threadIdx.y * warp_size + threadIdx.x;
        tile_y[l] = by0[l];
      }
    }
    __syncthreads();
    vec_dot(tile_x, tile_y, sum, MMQ_TILE_NE_K);
    __syncthreads();
  }

  using tile_C = ggml_cuda_mma::tile<16, 8, int>;
  constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(kType, kJ, kFallback, kPrecF8);
  constexpr int ntx = rows_per_warp / tile_C::I;
  constexpr int ld = I + 4;
  float* stage = reinterpret_cast<float*>(tile_y);
  static_assert(!kMxfp8 || (I % 32 == 0 && kJ % 2 == 0));
  const int i0 = (threadIdx.y / ntx) * (ntx * tile_C::I);
#pragma unroll
  for (int j0 = 0; j0 < kJ; j0 += ntx * tile_C::J) {
#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
      for (int l = 0; l < tile_C::ne; ++l) {
        const int j = j0 + (threadIdx.y % ntx) * tile_C::J + tile_C::get_j(l);
        if (j > tile_y_max_j) {
          continue;
        }
        const int i = i0 + n * tile_C::I + tile_C::get_i(l);
        const int k = ids_dst_shared[j] * stride_col_dst + i;
        const float a = ggml_cuda_op_glu_single(glu_op, gate[k],
                                                sum[(j0 / tile_C::J + n) * tile_C::ne + l], limit);
        if constexpr (kMxfp8) {
          stage[(j * ld) + i] = a;
        } else {
          dst[k] = a;
        }
      }
    }
  }
  if constexpr (kMxfp8) {
    // quantize.cu's quantize_mmq_mxfp8 of each activation column, written at
    // its sorted (compact) column: each quarter-warp (8 lanes) takes 32
    // consecutive values (4 per lane) and packs E4M3 + UE8M0 scale into
    // block_q8_1_mmq.
    __syncthreads();
    block_q8_1_mmq* out_blocks = static_cast<block_q8_1_mmq*>(mxfp8);
    const int lane = static_cast<int>(threadIdx.x);
    const int quarter = lane / 8;
    const int lane_in_q = lane & 7;
    constexpr int chunks = I / 32;
    static_assert((kJ * chunks) % (nwarps * 4) == 0);
    for (int base = 0; base < kJ * chunks; base += nwarps * 4) {
      const int u = base + (static_cast<int>(threadIdx.y) * 4) + quarter;
      const int j = u / chunks;
      const int i = ((u % chunks) * 32) + (lane_in_q * 4);
      const bool active = j <= tile_y_max_j;
      const float4 xi = active ? *reinterpret_cast<const float4*>(stage + (j * ld) + i)
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float amax = fabsf(xi.x);
      amax = fmaxf(amax, fabsf(xi.y));
      amax = fmaxf(amax, fabsf(xi.z));
      amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
      for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
      }
      const uint32_t e = mxfp8::ScaleCode(amax);
      const float inverse = mxfp8::InverseScale(e);
      const uint32_t q = mxfp8::Pack4(xi.x, xi.y, xi.z, xi.w, inverse);
      if (active) {
        const int feature = (it * I) + i;
        const int k_block = feature / QK8_1_MMQ;
        const int iqs = feature % QK8_1_MMQ;
        const int64_t ib = (static_cast<int64_t>(k_block) * mxfp8_ncols) + col_low + j;
        reinterpret_cast<uint32_t*>(out_blocks[ib].qs)[iqs / 4] = q;
        if (iqs % 32 == 0) {
          reinterpret_cast<uint32_t*>(out_blocks[ib].d4)[iqs / 32] = e;
        }
      }
    }
  }
  GGML_UNUSED(tile_x_max_i);
#else
  GGML_UNUSED_VARS(x, y, ids_dst, tile_spec, dst, gate, glu_op, limit, blocks_per_ne00, nrows_x,
                   stride_row_x, ncols_y, stride_col_dst, channel_ratio, stride_channel_x, mxfp8,
                   mxfp8_ncols);
  NO_DEVICE_CODE;
#endif  // defined(BLACKWELL_MMA_AVAILABLE)
}

template <bool kMxfp8>
cudaError_t LaunchMxfp4Glu(ggml_backend_cuda_context& ctx, const mmq_args& args, const float* gate,
                           ggml_glu_op glu_op, float limit, void* mxfp8, cudaStream_t stream) {
  constexpr ggml_type kType = GGML_TYPE_MXFP4;
  constexpr int kJ = 64;
  constexpr ggml_prec kPrecF8 = GGML_PREC_F8;
  static_cast<void>(ctx);
  const int device = ggml_cuda_get_device();
  const int cc = ggml_cuda_info().devices[device].cc;
  // Measured on the GB10: its profile (IntegratedBlockScaledDevice), not its number.
  if (!internal::IntegratedBlockScaledDevice(device) || args.type_x != kType ||
      args.ncols_x < 256 || args.ncols_x % 256 != 0 || args.nrows_x <= 0 ||
      args.nrows_x % 128 != 0 || args.ncols_dst < kDsv4StagePairMinRows ||
      args.ncols_dst > static_cast<int64_t>(kDsv4StageMaxRows) * args.nchannels_x ||
      args.ncols_y != args.ncols_dst || args.nrows_dst != args.nrows_x || args.nchannels_x < 16 ||
      args.nchannels_x > 1024 || args.nchannels_y != 1 || args.nsamples_x != 1 ||
      args.nsamples_y != 1 || args.ids_dst == nullptr || args.tile_spec == nullptr ||
      args.J_best != kJ || args.ntj != ggml_cuda_mm_ids_n_tiles(args.nchannels_x, args.ncols_dst, kJ) ||
      args.ntj > 65535 || (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_SWIGLU_CLAMP)) {
    return cudaErrorInvalidValue;
  }
  const int warp_size = ggml_cuda_info().devices[device].warp_size;
  const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(kType, kJ, kFallback, cc, kPrecF8);
  const int nwarps = config.nthreads / warp_size;
  const size_t nbytes_shared = mmq_get_nbytes_shared(config, cc);
  const dim3 block_dims(static_cast<unsigned>(warp_size), static_cast<unsigned>(nwarps), 1);
  const size_t staged =
      static_cast<size_t>(kJ) * (sizeof(int) + (static_cast<size_t>(config.I + 4) * sizeof(float)));
  if (kMxfp8 != (mxfp8 != nullptr) || (kMxfp8 && staged > nbytes_shared)) {
    return cudaErrorInvalidValue;
  }
  CUDA_SET_SHARED_MEMORY_LIMIT((Mxfp4PairGluUpKernel<kMxfp8>), static_cast<int>(nbytes_shared));
  const auto nty = static_cast<unsigned>((args.nrows_x + config.I - 1) / config.I);
  const uint3 blocks_per_ne00_fd =
      init_fastdiv_values(static_cast<uint64_t>(args.ncols_x / ggml_cuda_type_traits<kType>::qk));
  const uint3 channel_ratio_fd = init_fastdiv_values(1);
  const dim3 grid(nty, static_cast<unsigned>(args.ntj), 1);
  Mxfp4PairGluUpKernel<kMxfp8><<<grid, block_dims, nbytes_shared, stream>>>(
      args.x, args.y, args.ids_dst, args.tile_spec, static_cast<float*>(args.dst), gate, glu_op, limit,
      blocks_per_ne00_fd, static_cast<int>(args.nrows_x), static_cast<int>(args.stride_row_x),
      static_cast<int>(args.ncols_y), static_cast<int>(args.nrows_dst), channel_ratio_fd,
      static_cast<int>(args.stride_channel_x), mxfp8, static_cast<int>(args.ncols_y));
  return cudaGetLastError();
}

}  // namespace

cudaError_t LaunchIq2PairGluUp(ggml_backend_cuda_context& ctx, const mmq_args& args,
                               const float* gate, ggml_glu_op glu_op, float limit, void* q8,
                               int q8_layout, cudaStream_t stream, bool allow_q2k_int8_mma) {
  const int cc = ggml_cuda_info().devices[ctx.device].cc;
  if (gate != nullptr && (glu_op == GGML_GLU_OP_SWIGLU || glu_op == GGML_GLU_OP_SWIGLU_CLAMP) &&
      (q8 == nullptr || (q8_layout >= 0 && q8_layout <= 2 && (args.nrows_x % QK8_1_MMQ) == 0)) &&
      (args.type_x != GGML_TYPE_Q2_K ||
       (allow_q2k_int8_mma && ggml_cuda_mmq_llmp_column_group_override == 0)) &&
      CanUseQ4KQ80Int8Mma(cc, args)) {
    // Translate PairGluQ8Layout (0=D2S6, 1=D4, 2=DS4) to mmq_q8_1_ds_layout.
    const int mmq_layout = (q8_layout == 0)   ? MMQ_Q8_1_DS_LAYOUT_D2S6
                           : (q8_layout == 1) ? MMQ_Q8_1_DS_LAYOUT_D4
                                              : MMQ_Q8_1_DS_LAYOUT_DS4;
    return LaunchQ4KQ80Int8MmaPairGluUp(args, gate, glu_op, limit, q8, mmq_layout, stream);
  }
  auto launch = [&]<ggml_type kType>() {
    return q8 != nullptr
               ? Launch<kType, true, 64>(ctx, args, gate, glu_op, limit, q8, q8_layout, stream)
               : Launch<kType, false, 64>(ctx, args, gate, glu_op, limit, q8, q8_layout, stream);
  };
  switch (args.type_x) {
    case GGML_TYPE_IQ2_XXS:
      return launch.template operator()<GGML_TYPE_IQ2_XXS>();
    case GGML_TYPE_IQ2_XS:
      return launch.template operator()<GGML_TYPE_IQ2_XS>();
    case GGML_TYPE_IQ2_S:
      return launch.template operator()<GGML_TYPE_IQ2_S>();
    case GGML_TYPE_IQ3_XXS:
      return launch.template operator()<GGML_TYPE_IQ3_XXS>();
    case GGML_TYPE_IQ3_S:
      return launch.template operator()<GGML_TYPE_IQ3_S>();
    case GGML_TYPE_IQ4_XS:
      return launch.template operator()<GGML_TYPE_IQ4_XS>();
    case GGML_TYPE_IQ4_NL:
      return launch.template operator()<GGML_TYPE_IQ4_NL>();
    case GGML_TYPE_Q2_K:
      return launch.template operator()<GGML_TYPE_Q2_K>();
    case GGML_TYPE_Q3_K:
      return launch.template operator()<GGML_TYPE_Q3_K>();
    case GGML_TYPE_Q4_0:
      return launch.template operator()<GGML_TYPE_Q4_0>();
    case GGML_TYPE_Q4_1:
      return launch.template operator()<GGML_TYPE_Q4_1>();
    case GGML_TYPE_Q4_K:
      return launch.template operator()<GGML_TYPE_Q4_K>();
    case GGML_TYPE_Q5_0:
      return launch.template operator()<GGML_TYPE_Q5_0>();
    case GGML_TYPE_Q5_1:
      return launch.template operator()<GGML_TYPE_Q5_1>();
    case GGML_TYPE_Q5_K:
      return launch.template operator()<GGML_TYPE_Q5_K>();
    case GGML_TYPE_Q6_K:
      return launch.template operator()<GGML_TYPE_Q6_K>();
    case GGML_TYPE_Q8_0:
      return launch.template operator()<GGML_TYPE_Q8_0>();
    default:
      return cudaErrorInvalidValue;
  }
}

cudaError_t LaunchMxfp4PairGluUp(ggml_backend_cuda_context& ctx, const mmq_args& args,
                                 const float* gate, ggml_glu_op glu_op, float limit, void* mxfp8,
                                 cudaStream_t stream) {
  if (args.type_x != GGML_TYPE_MXFP4) {
    return cudaErrorInvalidValue;
  }
  return mxfp8 != nullptr ? LaunchMxfp4Glu<true>(ctx, args, gate, glu_op, limit, mxfp8, stream)
                          : LaunchMxfp4Glu<false>(ctx, args, gate, glu_op, limit, mxfp8, stream);
}

cudaError_t LaunchIq2CompactRelu2Q8(ggml_backend_cuda_context& ctx, const mmq_args& args, void* q8,
                                    cudaStream_t stream) {
  switch (args.type_x) {
    case GGML_TYPE_IQ2_XXS:
      return LaunchRelu2Q8<GGML_TYPE_IQ2_XXS>(ctx, args, q8, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

}  // namespace llmp::kernels::ggml
