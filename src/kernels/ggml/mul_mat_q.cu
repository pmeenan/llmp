// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// GGML's quantized matrix products (ops_ext.h): the vector (MMVQ) and tile
// (MMQ) kernel families under llmpalooza's dispatch. SelectMulMatQ repeats
// upstream's routing for quantized weights (ggml-cuda.cu:1864-1871 and
// 1924-1942 at llama.cpp b29c606e2) with upstream's own predicates; the
// scratch plans are recorded copies of the host arithmetic by which
// ggml_cuda_mul_mat_vec_q and ggml_cuda_mul_mat_q (mmq.cu: ggml_cuda_mmq_get_J_best
// and the src1 padding from its tile), mul_mat_q_switch_J and launch_mul_mat_q
// (mmq.cuh) size what they draw from the pool, at llama.cpp b12318
// (7021f7e09; upstream's expert tile list, 69ee2ecc0).

#include <algorithm>
#include <array>
#include <charconv>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "base/bytes.h"
#include "common.cuh"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/ggml_support.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/mul_mat_q_glu.cuh"
#include "kernels/ggml/mxfp4_mxfp8_mma.cuh"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/q4k_q80_int8_mma.cuh"
#include "kernels/ggml/validate_ext.h"
#include "kernels/ggml/validate_util.h"
#include "mmid.cuh"
#include "mmq.cuh"
#include "mmvq.cuh"
#include "providers/device_runtime.h"
#include "quantize.cuh"

// The weight types CheckMulMatQ admits must be those whose MMQ instance
// units the build compiles (third_party/patches/ggml/0002), or mmq.cu's
// switch would reach its abort.
#if !defined(GGML_LLMP_MMQ_Q2_K) || !defined(GGML_LLMP_MMQ_IQ2_XXS) ||   \
    !defined(GGML_LLMP_MMQ_Q8_0) || !defined(GGML_LLMP_MMQ_Q4_K) ||      \
    !defined(GGML_LLMP_MMQ_Q5_K) || !defined(GGML_LLMP_MMQ_Q6_K) ||      \
    !defined(GGML_LLMP_MMQ_IQ2_XS) || !defined(GGML_LLMP_MMQ_IQ3_XXS) || \
    !defined(GGML_LLMP_MMQ_MXFP4) || !defined(GGML_LLMP_MMQ_NVFP4) ||    \
    !defined(GGML_LLMP_MMQ_Q4_1) || !defined(GGML_LLMP_MMQ_Q5_0) ||      \
    !defined(GGML_LLMP_MMQ_Q5_1) || !defined(GGML_LLMP_MMQ_Q4_0) ||      \
    !defined(GGML_LLMP_MMQ_Q2_0) || !defined(GGML_LLMP_MMQ_Q3_K) ||      \
    !defined(GGML_LLMP_MMQ_IQ1_S) || !defined(GGML_LLMP_MMQ_IQ2_S) ||    \
    !defined(GGML_LLMP_MMQ_IQ3_S) || !defined(GGML_LLMP_MMQ_IQ4_NL) ||   \
    !defined(GGML_LLMP_MMQ_IQ4_XS)
#error "validate_ext.h's quantized weight types need their MMQ instance units"
#endif

namespace llmp::kernels::ggml {
namespace {

// Remaps flat token*used + slot indices produced by ggml_cuda_launch_mm_ids_helper
// into strided token*dst_slots + slot indices when dst->nb[2] > used * dst->nb[1].
__global__ void RemapIdsDstKernel(std::int32_t* ids_dst, int rows, int used, int dst_slots) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < rows) {
    const std::int32_t flat = ids_dst[i];
    if (flat >= 0) {
      ids_dst[i] = (flat / used) * dst_slots + (flat % used);
    }
  }
}

std::unexpected<KernelFailure> Rejected(std::string detail) {
  return std::unexpected(
      KernelFailure{.error = KernelError::kRejected, .detail = std::move(detail)});
}

const ggml_cuda_device_info::cuda_device_info& Device(const LaunchContext& launch) {
  return ggml_cuda_info().devices[launch.device()];
}

// mmq.cu's dispatch of one MMQ launch by weight type and activation packing,
// over the types CheckMulMatQ admits (the build's instance units).
void MmqCase(ggml_type type, ggml_prec precision, ggml_backend_cuda_context& context,
             const mmq_args& args, cudaStream_t stream, int dst_used = 0,
             bool allow_q2k_int8_mma = true) {
  switch (type) {
    case GGML_TYPE_Q8_0: {
      const int cc = ggml_cuda_info().devices[context.device].cc;
      if (ggml_cuda_mmq_llmp_column_group_override == 0 && CanUseQ4KQ80Int8Mma(cc, args)) {
        CUDA_CHECK(LaunchQ4KQ80Int8Mma(args, stream, false, dst_used));
      } else {
        mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(context, args, stream);
      }
      break;
    }
    case GGML_TYPE_Q2_K: {
      const int cc = ggml_cuda_info().devices[context.device].cc;
      if (allow_q2k_int8_mma && ggml_cuda_mmq_llmp_column_group_override == 0 &&
          CanUseQ4KQ80Int8Mma(cc, args)) {
        CUDA_CHECK(LaunchQ4KQ80Int8Mma(args, stream, false, dst_used));
      } else {
        mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(context, args, stream);
      }
      break;
    }
    case GGML_TYPE_Q3_K: {
      const int cc = ggml_cuda_info().devices[context.device].cc;
      if (ggml_cuda_mmq_llmp_column_group_override == 0 && CanUseQ4KQ80Int8Mma(cc, args)) {
        CUDA_CHECK(LaunchQ4KQ80Int8Mma(args, stream, false, dst_used));
      } else {
        mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(context, args, stream);
      }
      break;
    }
    case GGML_TYPE_Q4_K: {
      const int cc = ggml_cuda_info().devices[context.device].cc;
      if (ggml_cuda_mmq_llmp_column_group_override == 0 && CanUseQ4KQ80Int8Mma(cc, args)) {
        CUDA_CHECK(LaunchQ4KQ80Int8Mma(args, stream, false, dst_used));
      } else {
        mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(context, args, stream);
      }
      break;
    }
    case GGML_TYPE_Q5_K: {
      const int cc = ggml_cuda_info().devices[context.device].cc;
      if (ggml_cuda_mmq_llmp_column_group_override == 0 && CanUseQ4KQ80Int8Mma(cc, args)) {
        CUDA_CHECK(LaunchQ4KQ80Int8Mma(args, stream, false, dst_used));
      } else {
        mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(context, args, stream);
      }
      break;
    }
    case GGML_TYPE_Q6_K: {
      const int cc = ggml_cuda_info().devices[context.device].cc;
      if (ggml_cuda_mmq_llmp_column_group_override == 0 && CanUseQ4KQ80Int8Mma(cc, args)) {
        CUDA_CHECK(LaunchQ4KQ80Int8Mma(args, stream, false, dst_used));
      } else {
        mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(context, args, stream);
      }
      break;
    }
    case GGML_TYPE_Q4_1: {
      const int cc = ggml_cuda_info().devices[context.device].cc;
      if (ggml_cuda_mmq_llmp_column_group_override == 0 && CanUseQ4KQ80Int8Mma(cc, args)) {
        CUDA_CHECK(LaunchQ4KQ80Int8Mma(args, stream, false, dst_used));
      } else {
        mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(context, args, stream);
      }
      break;
    }
    case GGML_TYPE_Q5_0: {
      const int cc = ggml_cuda_info().devices[context.device].cc;
      if (ggml_cuda_mmq_llmp_column_group_override == 0 && CanUseQ4KQ80Int8Mma(cc, args)) {
        CUDA_CHECK(LaunchQ4KQ80Int8Mma(args, stream, false, dst_used));
      } else {
        mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(context, args, stream);
      }
      break;
    }
    case GGML_TYPE_Q5_1: {
      const int cc = ggml_cuda_info().devices[context.device].cc;
      if (ggml_cuda_mmq_llmp_column_group_override == 0 && CanUseQ4KQ80Int8Mma(cc, args)) {
        CUDA_CHECK(LaunchQ4KQ80Int8Mma(args, stream, false, dst_used));
      } else {
        mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(context, args, stream);
      }
      break;
    }
    case GGML_TYPE_Q4_0: {
      const int cc = ggml_cuda_info().devices[context.device].cc;
      if (ggml_cuda_mmq_llmp_column_group_override == 0 && CanUseQ4KQ80Int8Mma(cc, args)) {
        CUDA_CHECK(LaunchQ4KQ80Int8Mma(args, stream, false, dst_used));
      } else {
        mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(context, args, stream);
      }
      break;
    }
    case GGML_TYPE_Q2_0:
      mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(context, args, stream);
      break;
    case GGML_TYPE_IQ1_S:
      mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(context, args, stream);
      break;
    case GGML_TYPE_IQ2_XXS:
      mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(context, args, stream);
      break;
    case GGML_TYPE_IQ2_XS:
      mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(context, args, stream);
      break;
    case GGML_TYPE_IQ2_S:
      mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(context, args, stream);
      break;
    case GGML_TYPE_IQ3_XXS:
      mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(context, args, stream);
      break;
    case GGML_TYPE_IQ3_S:
      mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(context, args, stream);
      break;
    case GGML_TYPE_IQ4_NL: {
      const int cc = ggml_cuda_info().devices[context.device].cc;
      if (ggml_cuda_mmq_llmp_column_group_override == 0 && CanUseQ4KQ80Int8Mma(cc, args)) {
        CUDA_CHECK(LaunchQ4KQ80Int8Mma(args, stream, false, dst_used));
      } else {
        mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(context, args, stream);
      }
      break;
    }
    case GGML_TYPE_IQ4_XS: {
      const int cc = ggml_cuda_info().devices[context.device].cc;
      if (ggml_cuda_mmq_llmp_column_group_override == 0 && CanUseQ4KQ80Int8Mma(cc, args)) {
        CUDA_CHECK(LaunchQ4KQ80Int8Mma(args, stream, false, dst_used));
      } else {
        mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(context, args, stream);
      }
      break;
    }
    case GGML_TYPE_MXFP4:
      if (precision == GGML_PREC_Q4) {
        mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(context, args, stream);
      } else if (precision == GGML_PREC_F8) {
        const int cc = ggml_cuda_info().devices[context.device].cc;
        if (ggml_cuda_mmq_llmp_column_group_override == 0 && CanUseMxfp4Mxfp8Mma(cc, args)) {
          CUDA_CHECK(LaunchMxfp4Mxfp8Mma(args, stream));
        } else {
          mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_F8>(context, args, stream);
        }
      } else {
        mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(context, args, stream);
      }
      break;
    case GGML_TYPE_NVFP4:
      if (precision == GGML_PREC_Q4) {
        mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(context, args, stream);
      } else {
        mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(context, args, stream);
      }
      break;
    default:
      GGML_ABORT("an MMQ type passed validation without its case");
  }
}

bool Iq2Occ2Pair(const LaunchContext& launch, const ggml_tensor* first, const ggml_tensor* second,
                 bool compact_experts) {
  // Measured on the GB10 (patch 0021): its profile, not its number.
  return compact_experts && internal::IntegratedBlockScaledDevice(launch.device()) &&
         IsMulMatIdQPairIq2Occ2(first, second);
}

bool Mxfp4Mxfp8ImageAvailable(const ggml_tensor* node, int cc) {
  if (!blackwell_mma_available(cc)) {
    return false;
  }
  const bool is_moe = node != nullptr && node->op == GGML_OP_MUL_MAT_ID;
  alignas(16) static constexpr std::int32_t kDummyId = 0;
  static constexpr ggml_cuda_mm_id_tile_spec kDummyTile{};
  mmq_args probe{};
  probe.type_x = GGML_TYPE_MXFP4;
  probe.ncols_x = QK_MXFP4;
  probe.nrows_x = 1;
  probe.ncols_dst = 1;
  probe.nchannels_x = 1;
  probe.nchannels_y = 1;
  probe.nsamples_x = 1;
  probe.nsamples_y = 1;
  if (is_moe) {
    probe.ids_dst = &kDummyId;
    probe.tile_spec = &kDummyTile;
    probe.ntj = 1;
    probe.J_best = 64;
  }
  return CanUseMxfp4Mxfp8Mma(cc, probe);
}

// The pairs whose up product writes the activation (mul_mat_q_glu.cuh).
bool GluPair(const LaunchContext& launch, const ggml_tensor* first, const ggml_tensor* second,
             bool compact_experts) {
  const int cc = Device(launch).cc;
  // Measured on the GB10: its profile (IntegratedBlockScaledDevice), not its
  // number; the launch (mul_mat_q_glu.cu) checks the same.
  if (!compact_experts || !internal::IntegratedBlockScaledDevice(launch.device()) ||
      !IsMulMatIdQPairGluPair(first, second)) {
    return false;
  }
  if (first->src[0]->type == GGML_TYPE_MXFP4 && !Mxfp4Mxfp8ImageAvailable(first, cc)) {
    return false;
  }
  return true;
}

constexpr std::uint64_t kBlock = 256;  // the pool's block boundary (launch.h)

// The pool's high-water mark for draws in this order, none freed between.
class Draws {
 public:
  void Add(std::uint64_t bytes) {
    if (bytes == 0) {
      return;  // an unallocated ggml_cuda_pool_alloc draws nothing
    }
    total_ = ((total_ + kBlock - 1) / kBlock * kBlock) + bytes;
  }
  std::uint64_t total() const { return total_; }

 private:
  std::uint64_t total_ = 0;
};

std::expected<void, KernelFailure> CheckNode(const ggml_tensor* node) {
  if (node != nullptr && node->op == GGML_OP_MUL_MAT_ID) {
    return CheckMulMatIdQ(node);
  }
  return CheckMulMatQ(node);
}

// The activations' packing for this product, as the patched
// ggml_cuda_mmq_get_prec_src1 resolves it under GGML_LLMP (patches 0001 and
// 0015): FP4 (W4A4) only on an explicit Q4 request for FP4 weights when
// Blackwell block-scaled MMA is present in the loaded kernel image, a lossy
// per-alias mode (D-130); MXFP8 (E2M1 x E4M3 block-scaled MMA) only on an
// explicit F8 request for MXFP4 weights when the block-scaled MMA image is
// loaded; otherwise Q8_1 so fallback Q8_1 kernels never read MXFP8/FP4 bytes.
ggml_prec PackingPrecision(const ggml_tensor* node, int cc) {
  const ggml_type type = node->src[0]->type;
  if (node->op_params[3] == GGML_PREC_F8 && type == GGML_TYPE_MXFP4 &&
      Mxfp4Mxfp8ImageAvailable(node, cc)) {
    return GGML_PREC_F8;
  }
  return node->op_params[3] == GGML_PREC_Q4 &&
                 (type == GGML_TYPE_MXFP4 || type == GGML_TYPE_NVFP4) &&
                 Mxfp4Mxfp8ImageAvailable(node, cc)
             ? GGML_PREC_Q4
             : GGML_PREC_Q8;
}

// Same tile selection as mmq.cu's ggml_cuda_mmq_get_J_best, whose J the
// launch carries as mmq_args::J_best. Shared with the fixed-fixture
// description so diagnostics cannot invent a different selection heuristic.
std::expected<ggml_cuda_mmq_config, KernelFailure> ChosenTile(const LaunchContext& launch,
                                                              ggml_type type, ggml_prec precision,
                                                              std::int64_t rows,
                                                              std::int64_t columns) {
  const auto& device = Device(launch);
  const int cc = device.cc;
  const bool fallback = rows % 128 != 0;
  int best_j = 0;
  std::int64_t best_tiles = INT_MAX;
  for (int j = 8; j <= 128 && best_tiles > 1; j += 8) {
    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, j, fallback, cc, precision);
    if (config.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(config, cc) > device.smpbo) {
      continue;
    }
    const std::int64_t tiles = (columns + config.J - 1) / config.J;
    if (tiles < best_tiles) {
      best_j = j;
      best_tiles = tiles;
    }
  }
  if (best_j == 0) {
    return Rejected("no MMQ tile size fits the device's shared memory");
  }
  return ggml_cuda_mmq_get_config(type, best_j, fallback, cc, precision);
}

// mmq.cu's src1 padding for the chosen tile: a tile of J columns reads at
// most J - 1 columns past the last, rounded up to the bytes the tile's
// threads load at once.
std::uint64_t Src1Padding(const ggml_cuda_mmq_config& config) {
  const auto chunk = static_cast<std::uint64_t>(config.nthreads) * sizeof(int);
  return ((static_cast<std::uint64_t>(config.J) * sizeof(block_q8_1_mmq)) + chunk - 1) / chunk *
         chunk;
}

// mmq.cu's ncols_opt for an expert product, the columns its tile width is
// chosen for: size the tile width to absorb per-expert routing skew
// (mean + max(8, mean/2)) so ~95%+ of experts fit in a single column tile
// instead of re-reading expert weights from DRAM twice.
std::int64_t ExpertColumnsOpt(std::int64_t rows, std::int64_t experts,
                              ggml_type type = GGML_TYPE_COUNT,
                              ggml_prec precision = GGML_PREC_UNDEFINED) {
  static_cast<void>(type);
  static_cast<void>(precision);
  const std::int64_t mean = (rows + experts - 1) / experts;
  if (ggml_cuda_mmq_llmp_column_group_override == 0) {
    return mean + std::max<std::int64_t>(8, mean / 2);
  }
  return mean;
}

// The tile width a pair's tile list is built for and its products launch
// at, with or without the activation write-back (one plan serves both): a
// write-back pair's (mul_mat_q_glu.cu: occupancy-two J64 for Q8_1 pairs on
// GB10; MXFP4 F8 64 or 128 via mxfp4_mxfp8_mma.cu; Q4_K/Q5_K/Q6_K/Q8_0 64
// or 128 via q4k_q80_int8_mma.cu / q5k_q6k_int8_mma.cu), the occupancy-two
// IQ2_XXS product's 64, else upstream's choice (0).
int PairListJ(const LaunchContext& launch, const ggml_tensor* first, const ggml_tensor* second) {
  if (second == nullptr) {
    return 0;
  }
  if (GluPair(launch, first, second, true)) {
    const auto& device = Device(launch);
    const ggml_type type = first->src[0]->type;
    const ggml_prec precision = PackingPrecision(first, device.cc);
    const std::int64_t rows = first->src[1]->ne[2] * first->src[2]->ne[0];
    const std::int64_t experts = first->src[0]->ne[2];
    const std::int64_t ntj128 = ggml_cuda_mm_ids_n_tiles(experts, rows, 128);
    const bool aligned_w = (first->src[0]->data == nullptr ||
                            (reinterpret_cast<std::uintptr_t>(first->src[0]->data) & 15U) == 0) &&
                           (second->src[0]->data == nullptr ||
                            (reinterpret_cast<std::uintptr_t>(second->src[0]->data) & 15U) == 0);
    if (type == GGML_TYPE_MXFP4 && precision == GGML_PREC_F8) {
      const std::int64_t cols_opt = ExpertColumnsOpt(rows, experts, type, GGML_PREC_F8);
      if (cols_opt > 64 && ntj128 <= 65535 && first->src[0]->ne[1] % 128 == 0 && aligned_w) {
        return 128;
      }
    } else if ((type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 ||
                type == GGML_TYPE_Q5_1 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
                type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0) &&
               precision == GGML_PREC_Q8 && ggml_cuda_mmq_llmp_column_group_override == 0 &&
               first->src[0]->nb[1] == second->src[0]->nb[1] &&
               first->src[0]->nb[2] == second->src[0]->nb[2]) {
      const std::int64_t cols_opt = ExpertColumnsOpt(rows, experts, type, GGML_PREC_Q8);
      const ggml_cuda_mmq_config cfg128 = ggml_cuda_mmq_get_config(
          type, 128, first->src[0]->ne[1] % 128 != 0, device.cc, GGML_PREC_Q8);
      if (cols_opt > 64 && ntj128 <= 65535 && first->src[0]->ne[1] % 128 == 0 && aligned_w &&
          cfg128.type != GGML_TYPE_COUNT &&
          mmq_get_nbytes_shared(cfg128, device.cc) <= device.smpbo) {
        alignas(16) static constexpr std::int32_t kDummyId = 0;
        static constexpr ggml_cuda_mm_id_tile_spec kDummyTile{};
        mmq_args probe{};
        probe.x = static_cast<const char*>(first->src[0]->data);
        probe.type_x = type;
        probe.y = &kDummyId;
        probe.ids_dst = &kDummyId;
        probe.tile_spec = &kDummyTile;
        probe.ncols_x = first->src[0]->ne[0];
        probe.nrows_x = first->src[0]->ne[1];
        probe.ncols_dst = rows;
        probe.nchannels_x = experts;
        probe.nchannels_y = 1;
        probe.nsamples_x = 1;
        probe.nsamples_y = 1;
        probe.ntj = ntj128;
        probe.J_best = 128;
        probe.fusion.gate = second->src[0]->data;
        if (CanUseQ4KQ80Int8Mma(device.cc, probe)) {
          return 128;
        }
      }
    }
    return 64;
  }
  return Iq2Occ2Pair(launch, first, second, true) ? 64 : 0;
}

// The entries of upstream's expert tile list for `rows` routed rows in tiles
// of `j` columns (mmid.cuh: min(rows, seams + experts)).
std::int64_t ExpertTileEntries(std::int64_t rows, std::int64_t experts, int j) {
  return ggml_cuda_mm_ids_n_tiles(experts, rows, j);
}

// The tile configuration of an explicit tile width (a pair's list width).
std::expected<ggml_cuda_mmq_config, KernelFailure> FixedTile(const LaunchContext& launch,
                                                             ggml_type type, ggml_prec precision,
                                                             std::int64_t rows, int j) {
  const auto& device = Device(launch);
  const ggml_cuda_mmq_config config =
      ggml_cuda_mmq_get_config(type, j, rows % 128 != 0, device.cc, precision);
  if (config.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(config, device.cc) > device.smpbo) {
    return Rejected("the pair's MMQ tile does not fit the device's shared memory");
  }
  return config;
}
// What launch_mul_mat_q draws for the tile `config` over `ntj` column tiles
// (dense: the columns' tiles; experts: upstream's tile list), and the grid
// limits of its non-stream-k launch.
std::expected<std::uint64_t, KernelFailure> TileFixup(const LaunchContext& launch,
                                                      const ggml_cuda_mmq_config& config,
                                                      ggml_type type, std::int64_t rows,
                                                      std::int64_t k, std::int64_t ntj,
                                                      std::int64_t planes) {
  const auto& device = Device(launch);
  const int cc = device.cc;
  const std::int64_t nty = (rows + config.I - 1) / config.I;
  const std::int64_t ntiles = ntj * nty * planes;
  const std::int64_t blocks_per_row = k / ggml_blck_size(type);
  if (config.nthreads % device.warp_size != 0 || ntiles * blocks_per_row >= (1LL << 30)) {
    return Rejected("an MMQ launch beyond its tile counters");
  }
  if (!config.stream_k) {
    // The tiling grid: column tiles, then row tiles, then planes.
    if (ntj > INT_MAX || nty > 65535 || planes > 65535) {
      return Rejected("an MMQ launch beyond its grid");
    }
    return 0;
  }
  const int nsm = device.nsm;
  const std::int64_t waves = (ntiles + nsm - 1) / nsm;
  const std::int64_t efficiency = 100 * ntiles / (nsm * waves);
  // At most one block per useful (tile, K_vram step) unit.
  const std::int64_t nwork = ntiles * ((k + config.K_vram - 1) / config.K_vram);
  const std::int64_t blocks =
      GGML_CUDA_CC_IS_NVIDIA(cc) && efficiency >= 90 ? ntiles : std::min<std::int64_t>(nsm, nwork);
  if (blocks > INT_MAX) {
    return Rejected("an MMQ launch beyond its grid");
  }
  if (ntiles % blocks == 0) {
    return 0;  // no fixup
  }
  return static_cast<std::uint64_t>(blocks) * static_cast<std::uint64_t>(config.J) *
         static_cast<std::uint64_t>(config.I) * sizeof(float);
}

std::expected<QuantMulMatPath, KernelFailure> SelectMulMatQChecked(const LaunchContext& launch,
                                                                   const ggml_tensor* node) {
  const ggml_tensor* weights = node->src[0];
  const int cc = Device(launch).cc;
  if (node->op == GGML_OP_MUL_MAT_ID) {
    // ggml_cuda_mul_mat_id: the vector kernel up to the type's batch, then
    // the tile kernel; for quantized weights never the float families.
    // On kInt8Mma-capable devices with sparse MoEs (n_experts >= 32), keep
    // speculative verify batches (tokens <= 32) on chunked per-warp
    // mul_mat_vec_q_moe so C1/C2/C4 decode and verify share identical
    // 32-thread K-reduction order.
    const std::int64_t tokens = node->ne[2];
    const bool sparse_moe_verify = turing_mma_available(cc) && node->type != GGML_TYPE_BF16 &&
                                   weights->ne[2] >= 32 && tokens <= 32;
    if (sparse_moe_verify ||
        (tokens <= MMVQ_MAX_BATCH_SIZE && tokens <= get_mmvq_mmid_max_batch(weights->type, cc))) {
      if (node->type == GGML_TYPE_BF16) {
        return Rejected("BF16 routed expert output is supported on the MMQ tile path only");
      }
      return QuantMulMatPath::kVector;
    }
    if (ggml_cuda_should_use_mmq(weights->type, cc, node->src[1]->ne[2], weights->ne[2])) {
      if (node->type == GGML_TYPE_BF16 &&
          (!ampere_mma_available(cc) || Device(launch).smpbo < 96 * 1024 + 512)) {
        return Rejected("BF16 routed expert output requires Ampere+ INT8 MMA with >=96 KiB SMEM");
      }
      return QuantMulMatPath::kTile;
    }
    return Rejected("upstream takes the sorting fallback for these experts, not implemented");
  }
  // ggml_cuda_mul_mat: MMVF and MMF take no quantized weights, so MMVQ, then
  // MMQ, then cuBLAS over dequantized weights.
  const std::int64_t columns = node->src[1]->ne[1];
  if (ggml_cuda_should_use_mmvq(weights->type, cc, columns)) {
    return QuantMulMatPath::kVector;
  }
  if (ggml_cuda_should_use_mmq(weights->type, cc, columns, /*n_experts=*/0)) {
    return QuantMulMatPath::kTile;
  }
  return Rejected("upstream takes cuBLAS over dequantized weights here, which is not implemented");
}

}  // namespace

bool DenseMmvqShapeSelected(const LaunchContext& launch, ggml_type type, std::int64_t columns) {
  return columns > 0 && columns <= MMVQ_MAX_BATCH_SIZE &&
         ggml_cuda_should_use_mmvq(type, Device(launch).cc, columns);
}

std::expected<QuantMulMatPath, KernelFailure> SelectMulMatQ(const LaunchContext& launch,
                                                            const ggml_tensor* node) {
  if (auto checked = CheckNode(node); !checked) {
    return std::unexpected(checked.error());
  }
  return SelectMulMatQChecked(launch, node);
}

std::expected<std::uint64_t, KernelFailure> PlanMulMatVecQ(const LaunchContext& launch,
                                                           const ggml_tensor* node) {
  auto path = SelectMulMatQ(launch, node);
  if (!path) {
    return std::unexpected(path.error());
  }
  if (*path != QuantMulMatPath::kVector) {
    return Rejected("upstream does not select MMVQ for these operands");
  }
  if (auto rows = CheckMmvqRowFootprint(node, MmvqRowsPerBlock(launch, node)); !rows) {
    return std::unexpected(rows.error());
  }
  const ggml_tensor* input = node->src[1];
  // The launcher's grid: row blocks, then output channels and samples, or
  // for experts the selected experts and tokens (mmvq.cu:983-992).
  if (node->op == GGML_OP_MUL_MAT && (node->ne[2] > 65535 || node->ne[3] > 65535)) {
    return Rejected("MMVQ beyond its grid");
  }
  if (node->op == GGML_OP_MUL_MAT_ID && (node->ne[1] > 65535 || input->ne[1] > 65535)) {
    return Rejected("MMVQ beyond its grid: more selected experts than a grid column holds");
  }
  if (input->ne[2] * input->ne[3] > 65535) {
    return Rejected("MMVQ's activation quantization beyond its grid");
  }
  const std::int64_t padded = GGML_PAD(input->ne[0], MATRIX_ROW_PADDING);
  Draws draws;
  draws.Add(static_cast<std::uint64_t>(input->ne[3] * input->ne[2] * input->ne[1] * padded) *
            sizeof(block_q8_1) / QK8_1);
  return draws.total();
}

namespace {

// `list_j`, when not 0, is the tile width an expert product is launched at
// (a pair's list width), in place of the width upstream would choose.
std::expected<std::uint64_t, KernelFailure> PlanMulMatQPrepared(
    const LaunchContext& launch, const ggml_tensor* node, int list_j = 0,
    std::uint64_t* fixup_bytes = nullptr, bool already_checked = false) {
  auto path = already_checked ? SelectMulMatQChecked(launch, node) : SelectMulMatQ(launch, node);
  if (!path) {
    return std::unexpected(path.error());
  }
  if (*path != QuantMulMatPath::kTile) {
    return Rejected("upstream does not select MMQ for these operands");
  }
  const ggml_tensor* weights = node->src[0];
  const ggml_tensor* input = node->src[1];
  const int cc = Device(launch).cc;
  // Blackwell's FP4 tensor cores take FP4 activations for MXFP4 and NVFP4
  // weights when the product requests them (D-130); NVFP4's also carry one
  // F32 scale per activation row (mmq.cu:131-140, 207-213).
  const ggml_prec precision = PackingPrecision(node, cc);
  const bool native_fp4 = precision == GGML_PREC_Q4;
  const bool row_scales = native_fp4 && weights->type == GGML_TYPE_NVFP4;
  const std::uint64_t y_block = native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
  const auto y_values = static_cast<std::uint64_t>(native_fp4 ? QK_FP4_MMQ : QK8_1_MMQ);
  const auto padded = static_cast<std::uint64_t>(GGML_PAD(input->ne[0], MATRIX_ROW_PADDING));
  // The tile width ggml_cuda_mul_mat_q chooses (J_best) sizes its padding:
  // for experts against the tokens (ncols_opt), not the slot axis.
  const std::int64_t columns_opt = node->op == GGML_OP_MUL_MAT_ID
                                       ? ExpertColumnsOpt(input->ne[2] * node->src[2]->ne[0],
                                                          weights->ne[2], weights->type, precision)
                                       : node->ne[1];
  auto chosen = list_j != 0 && node->op == GGML_OP_MUL_MAT_ID
                    ? FixedTile(launch, weights->type, precision, weights->ne[1], list_j)
                    : ChosenTile(launch, weights->type, precision, weights->ne[1], columns_opt);
  if (!chosen) return std::unexpected(chosen.error());
  if (node->op == GGML_OP_MUL_MAT_ID && node->type == GGML_TYPE_BF16 && chosen->J < 32) {
    auto fixed = FixedTile(launch, weights->type, precision, weights->ne[1], 32);
    if (!fixed) return std::unexpected(fixed.error());
    chosen.emplace(*fixed);
  }
  const auto j_best = static_cast<std::uint64_t>(chosen->J);
  const std::uint64_t src1_padding = Src1Padding(*chosen);
  Draws draws;
  if (node->op == GGML_OP_MUL_MAT) {
    const auto columns = static_cast<std::uint64_t>(input->ne[3] * input->ne[2] * input->ne[1]);
    // The activations' quantization grid: columns, then channels and
    // samples (quantize.cu:575-605).
    if (input->ne[2] * input->ne[3] > 65535) {
      return Rejected("MMQ's activation quantization beyond its grid");
    }
    draws.Add((columns * padded * y_block / y_values) + src1_padding);
    if (row_scales) {
      draws.Add((columns + j_best) * sizeof(float));  // patch 0020's J guard
    }
    auto fixup = TileFixup(launch, *chosen, weights->type, weights->ne[1], weights->ne[0],
                           (node->ne[1] + chosen->J - 1) / chosen->J, input->ne[2] * input->ne[3]);
    if (!fixup) {
      return std::unexpected(fixup.error());
    }
    draws.Add(*fixup);
    if (fixup_bytes != nullptr) *fixup_bytes = *fixup;
    return draws.total();
  }
  // mul_mat_id: the expert maps, then the activations quantized per
  // selected expert and token (mmq.cu:207-262). The maps' helper packs a
  // token and a slot into 22 and 10 bits and holds 4 bytes per token in
  // shared memory (mmid.cu:5-20, 136-147).
  const ggml_tensor* ids = node->src[2];
  if (input->ne[2] >= (1 << 22) || ids->ne[0] >= (1 << 10) ||
      static_cast<std::uint64_t>(input->ne[2]) * sizeof(std::uint32_t) > Device(launch).smpbo) {
    return Rejected("more tokens or selected experts than MMQ's expert maps hold");
  }
  const auto rows = static_cast<std::uint64_t>(input->ne[2] * ids->ne[0]);
  draws.Add(rows * sizeof(std::int32_t));
  draws.Add((rows + j_best - 1) * sizeof(std::int32_t));
  const std::int64_t ntj =
      ExpertTileEntries(static_cast<std::int64_t>(rows), weights->ne[2], chosen->J);
  if (node->type == GGML_TYPE_BF16 && (ntj <= 0 || ntj > 65535 || chosen->J > 128)) {
    return Rejected("BF16 routed expert output beyond INT8 MMA grid or tile width");
  }
  draws.Add(static_cast<std::uint64_t>(ntj) * sizeof(ggml_cuda_mm_id_tile_spec));
  draws.Add((rows * padded * y_block / y_values) + src1_padding);
  if (row_scales) {
    draws.Add((rows + j_best) * sizeof(float));  // patch 0020's J guard
  }
  const bool custom_mxfp4_f8 =
      ggml_cuda_mmq_llmp_column_group_override == 0 && weights->type == GGML_TYPE_MXFP4 &&
      precision == GGML_PREC_F8 && blackwell_mma_available(cc) && ntj > 0 && ntj <= 65535 &&
      weights->ne[3] == 1 && input->ne[3] == 1 &&
      (weights->data == nullptr || (reinterpret_cast<std::uintptr_t>(weights->data) & 15U) == 0);
  // The tile grid spans upstream's tile list, one plane.
  std::uint64_t fixup_val = 0;
  if (!custom_mxfp4_f8) {
    auto fixup = TileFixup(launch, *chosen, weights->type, weights->ne[1], weights->ne[0], ntj, 1);
    if (!fixup) {
      return std::unexpected(fixup.error());
    }
    fixup_val = *fixup;
  }
  draws.Add(fixup_val);
  if (fixup_bytes != nullptr) *fixup_bytes = fixup_val;
  return draws.total();
}

}  // namespace

std::uint32_t MmqMapRows() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return 0;
  const auto& info = ggml_cuda_info();
  if (device >= info.device_count) return 0;
  return static_cast<std::uint32_t>(std::min<std::uint64_t>(
      info.devices[device].smpbo / sizeof(std::uint32_t), (std::uint64_t{1} << 22) - 1));
}

std::expected<std::uint64_t, KernelFailure> PlanMulMatQ(const LaunchContext& launch,
                                                        const ggml_tensor* node) {
  return PlanMulMatQPrepared(launch, node);
}

std::expected<std::uint64_t, KernelFailure> MulMatQStreamKFixupBytes(const LaunchContext& launch,
                                                                     const ggml_tensor* node) {
  std::uint64_t fixup = 0;
  if (auto plan = PlanMulMatQPrepared(launch, node, 0, &fixup); !plan) {
    return std::unexpected(plan.error());
  }
  return fixup;
}

std::expected<std::uint64_t, KernelFailure> PlanMulMatIdQCompact(const LaunchContext& launch,
                                                                 const ggml_tensor* node) {
  if (auto checked = CheckMulMatIdQCompact(node); !checked) {
    return std::unexpected(checked.error());
  }
  return PlanMulMatQPrepared(launch, node);
}

std::expected<std::uint64_t, KernelFailure> PlanMulMatIdQCompactRelu2Q8(const LaunchContext& launch,
                                                                        const ggml_tensor* up) {
  if (auto checked = CheckMulMatIdQCompact(up); !checked) {
    return std::unexpected(checked.error());
  }
  const bool mxfp4_f8 = up->src[0]->type == GGML_TYPE_MXFP4 &&
                        PackingPrecision(up, Device(launch).cc) == GGML_PREC_F8;
  return PlanMulMatQPrepared(launch, up, mxfp4_f8 ? 0 : 64);
}

std::expected<void, KernelFailure> MulMatVecQ(LaunchContext& launch, ggml_tensor* node) {
  auto scratch = PlanMulMatVecQ(launch, node);
  if (!scratch) {
    return std::unexpected(scratch.error());
  }
  return launch.Run(base::Bytes(*scratch), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* ids = node->op == GGML_OP_MUL_MAT_ID ? node->src[2] : nullptr;
    ggml_cuda_mul_mat_vec_q(context, node->src[0], node->src[1], ids, node);
  });
}

std::expected<std::uint64_t, KernelFailure> PlanMmvqPrepared(const LaunchContext& launch,
                                                             const ggml_tensor* node) {
  auto original = MmvqPreparedOriginal(node);
  if (!original) return std::unexpected(original.error());
  const auto* input = original->src[1];
  const auto validate_chunk = [&](std::int64_t cols) -> std::expected<void, KernelFailure> {
    ggml_tensor x_chunk = *input;
    x_chunk.ne[1] = cols;
    ggml_tensor orig_chunk = *original;
    orig_chunk.ne[1] = cols;
    orig_chunk.src[1] = &x_chunk;
    auto planned = PlanMulMatVecQ(launch, &orig_chunk);
    if (!planned) return std::unexpected(planned.error());
    const auto bytes = static_cast<std::uint64_t>(Q8Bytes(input->ne[0], cols));
    if (*planned != bytes)
      return Rejected("ordinary MMVQ preparation differs from its original padded draw");
    return {};
  };
  const std::int64_t chunk = std::min<std::int64_t>(8, input->ne[1]);
  if (auto ok = validate_chunk(chunk); !ok) return std::unexpected(ok.error());
  if (input->ne[1] > 8 && input->ne[1] % 8 != 0) {
    if (auto ok = validate_chunk(input->ne[1] % 8); !ok) return std::unexpected(ok.error());
  }
  return 0;
}

std::expected<void, KernelFailure> RunMmvqPrepared(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = PlanMmvqPrepared(launch, node); !checked)
    return std::unexpected(checked.error());
  auto original = MmvqPreparedOriginal(node);
  if (!original) return std::unexpected(original.error());
  const auto padded = GGML_PAD(original->src[1]->ne[0], MATRIX_ROW_PADDING);
  // The descriptor is copied into this synchronous host callback. No cached
  // plan or deferred submission retains a pointer to a stack descriptor.
  // MmvqPreparedOriginal proves immutable dense weights and disjoint writable
  // inputs/output. The caller's execution leases keep them live until GPU
  // completion, permitting weight-only prefetch ahead of the PDL wait.
  return launch.Run(base::Bytes(0), [original = *original, q8 = node->src[1],
                                     padded](ggml_backend_cuda_context& context) mutable {
    const std::int64_t total_cols = original.ne[1];
    const std::int64_t k = original.src[1]->ne[0];
    const std::int64_t n = original.ne[0];
    const std::int64_t q8_row_bytes = Q8Bytes(k, 1);
    ggml_tensor x_chunk = *original.src[1];
    ggml_tensor dst_chunk = original;
    for (std::int64_t col = 0; col < total_cols; col += 8) {
      const std::int64_t chunk = std::min<std::int64_t>(8, total_cols - col);
      x_chunk.ne[1] = chunk;
      dst_chunk.ne[1] = chunk;
      dst_chunk.src[1] = &x_chunk;
      ggml_cuda_op_mul_mat_vec_q(context, original.src[0], &x_chunk, &dst_chunk,
                                 static_cast<const char*>(original.src[0]->data),
                                 static_cast<const float*>(original.src[1]->data) + (col * k),
                                 static_cast<const char*>(q8->data) + (col * q8_row_bytes),
                                 static_cast<float*>(original.data) + (col * n), 0, n, chunk,
                                 padded, context.stream(), true);
    }
  });
}

std::expected<std::uint64_t, KernelFailure> PlanMmvqMoe(const LaunchContext& launch,
                                                        const ggml_tensor* node) {
  auto unpacked = MmvqMoeOriginal(node);
  if (!unpacked) return std::unexpected(unpacked.error());
  if (Device(launch).cc <= GGML_CUDA_CC_PASCAL) {
    return Rejected("fused MMVQ MoE requires compute capability past Pascal");
  }
  // Fix up src[1] pointer to point at our local x3d copy before passing to PlanMulMatVecQ.
  unpacked->original.src[1] = &unpacked->x3d;
  if (unpacked->original.ne[2] >
      get_mmvq_mmid_max_batch(unpacked->original.src[0]->type, Device(launch).cc)) {
    return Rejected("fused MMVQ MoE exceeds device MMVQ MoE max batch");
  }
  auto scratch = PlanMulMatVecQ(launch, &unpacked->original);
  if (!scratch) return std::unexpected(scratch.error());
  if (unpacked->gate != nullptr) {
    ggml_tensor gate_op = unpacked->original;
    gate_op.src[0] = const_cast<ggml_tensor*>(unpacked->gate);
    if (auto rows = CheckMmvqRowFootprint(&gate_op, MmvqRowsPerBlock(launch, &gate_op)); !rows) {
      return std::unexpected(rows.error());
    }
  }
  return scratch;
}

std::expected<void, KernelFailure> RunMmvqMoe(LaunchContext& launch, ggml_tensor* node) {
  auto scratch = PlanMmvqMoe(launch, node);
  if (!scratch) return std::unexpected(scratch.error());
  auto unpacked = MmvqMoeOriginal(node);
  if (!unpacked) return std::unexpected(unpacked.error());
  return launch.Run(base::Bytes(*scratch),
                    [node, x3d = unpacked->x3d, gate = unpacked->gate, w_bias = unpacked->w_bias,
                     g_bias = unpacked->g_bias, glu_op = unpacked->glu_op,
                     glu_limit = unpacked->glu_limit](ggml_backend_cuda_context& context) mutable {
                      ggml_cuda_mm_fusion_args_host fusion{};
                      fusion.gate = gate;
                      fusion.x_bias = w_bias;
                      fusion.gate_bias = g_bias;
                      if (gate != nullptr) {
                        fusion.glu_op = static_cast<ggml_glu_op>(glu_op);
                        fusion.glu_limit = glu_limit;
                      }
                      ggml_cuda_mul_mat_vec_q(context, node->src[0], &x3d, node->src[2], node,
                                              &fusion);
                    });
}

std::optional<int> ParseMmqColumnGroup(std::string_view text) {
  int group = 0;
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), group);
  if (text.empty() || parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
      group < 0 || group > kMaxMmqColumnGroup) {
    return std::nullopt;
  }
  return group == 0 ? -1 : group;
}

void SetMmqColumnGroupOverride(int group) { ggml_cuda_mmq_llmp_column_group_override = group; }

int MmqColumnGroupOverride() { return ggml_cuda_mmq_llmp_column_group_override; }

static_assert(kMmqQ81BytesPer128 == sizeof(block_q8_1_mmq));

int MmqDenseColumnGroup(int device, int column_tiles, int tile_columns, std::int64_t inner) {
  if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) return column_tiles;
  return mmq_llmp_column_group(device, column_tiles, tile_columns, inner, kMmqQ81BytesPer128, true);
}

int MmqColumnGroupRule(std::int64_t l2_bytes, int multiprocessors, int column_tiles,
                       int tile_columns, std::int64_t inner, std::int64_t src1_bytes_per_128,
                       bool dense, int override_group) {
  return mmq_llmp_column_group_rule(l2_bytes, multiprocessors, column_tiles, tile_columns, inner,
                                    src1_bytes_per_128, dense, override_group);
}

int MmqExpertColumnGroupRule(int expert_tiles, int column_tiles, int override_group) {
  return mmq_llmp_expert_column_group_rule(expert_tiles, column_tiles, override_group);
}

int MmqExpertTiles(std::int64_t ntj, std::int64_t experts) {
  return mmq_llmp_expert_tiles(ntj, experts);
}

void ConfigureMmqDevice(int device) {
  static std::array<std::once_flag, GGML_CUDA_MAX_DEVICES> once;
  if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) return;
  std::call_once(once[static_cast<std::size_t>(device)], [device] {
    const auto facts = providers::QueryDeviceFacts(device);
    // Unknown (a failed query): 0, upstream's order.
    ggml_cuda_mmq_llmp_l2_bytes[device] = facts ? static_cast<std::int64_t>(std::min<std::uint64_t>(
                                                      facts->l2_cache_bytes, INT64_MAX / 100))
                                                : 0;
  });
}

void ApplyMmqDiagnosticEnvironment() {
  static std::once_flag once;
  std::call_once(once, [] {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): once, before this process's first launch
    const char* text = std::getenv("LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP");
    if (text == nullptr) return;
    const auto group = ParseMmqColumnGroup(text);
    if (!group) {
      // A mistyped A/B arm must not silently run the default order.
      std::fprintf(stderr,
                   "LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP='%s' is not a column group: 0 (upstream's "
                   "order) or 1-%d tiles\n",
                   text, kMaxMmqColumnGroup);
      std::abort();
    }
    ggml_cuda_mmq_llmp_column_group_override = *group;
  });
}

std::expected<void, KernelFailure> MulMatQ(LaunchContext& launch, ggml_tensor* node) {
  if (node != nullptr && node->op == GGML_OP_MUL_MAT_ID &&
      (ggml_cuda_mmq_llmp_column_group_override == 0 || node->type == GGML_TYPE_BF16 ||
       node->nb[2] != static_cast<std::size_t>(node->ne[1]) * node->nb[1])) {
    return MulMatIdQCompact(launch, node);
  }
  auto scratch = PlanMulMatQ(launch, node);
  if (!scratch) {
    return std::unexpected(scratch.error());
  }
  const int cc = Device(launch).cc;
  const ggml_type w_type = node->src[0]->type;
  const ggml_prec w_prec = PackingPrecision(node, cc);
  const bool use_mxfp4_f8 = w_type == GGML_TYPE_MXFP4 && w_prec == GGML_PREC_F8;
  const bool use_q4k_q80_mma =
      ampere_mma_available(cc) &&
      (w_type == GGML_TYPE_Q4_0 || w_type == GGML_TYPE_Q4_1 || w_type == GGML_TYPE_Q5_0 ||
       w_type == GGML_TYPE_Q5_1 || w_type == GGML_TYPE_Q2_K || w_type == GGML_TYPE_Q3_K ||
       w_type == GGML_TYPE_Q4_K || w_type == GGML_TYPE_Q5_K || w_type == GGML_TYPE_Q6_K ||
       w_type == GGML_TYPE_Q8_0 || w_type == GGML_TYPE_IQ4_NL || w_type == GGML_TYPE_IQ4_XS);
  const bool prec_fallback_q8 =
      (node->op_params[3] == GGML_PREC_F8 || node->op_params[3] == GGML_PREC_Q4) &&
      w_prec == GGML_PREC_Q8 && (w_type == GGML_TYPE_MXFP4 || w_type == GGML_TYPE_NVFP4);
  if (prec_fallback_q8 ||
      (ggml_cuda_mmq_llmp_column_group_override == 0 && (use_mxfp4_f8 || use_q4k_q80_mma))) {
    const ggml_tensor* weights = node->src[0];
    const ggml_tensor* input = node->src[1];
    const std::int64_t columns_opt =
        node->op == GGML_OP_MUL_MAT_ID
            ? ExpertColumnsOpt(input->ne[2] * node->src[2]->ne[0], weights->ne[2], w_type, w_prec)
            : node->ne[1];
    const auto chosen = ChosenTile(launch, w_type, w_prec, weights->ne[1], columns_opt);
    if (!chosen) return std::unexpected(chosen.error());
    const int j_best = chosen->J;
    const auto src1_padding = static_cast<std::size_t>(Src1Padding(*chosen));
    return launch.Run(base::Bytes(*scratch), [node, w_type, w_prec, use_mxfp4_f8, j_best,
                                              src1_padding](ggml_backend_cuda_context& context) {
      const ggml_tensor* src0 = node->src[0];
      const ggml_tensor* src1 = node->src[1];
      const ggml_tensor* ids = node->op == GGML_OP_MUL_MAT_ID ? node->src[2] : nullptr;
      cudaStream_t stream = context.stream();
      const auto ts0 = static_cast<std::int64_t>(ggml_type_size(w_type));
      const std::int64_t padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
      const auto* x = static_cast<const float*>(src1->data);
      const auto s11 = static_cast<std::int64_t>(src1->nb[1] / sizeof(float));
      const auto s12 = static_cast<std::int64_t>(src1->nb[2] / sizeof(float));
      const auto s13 = static_cast<std::int64_t>(src1->nb[3] / sizeof(float));
      if (ids == nullptr) {
        const std::int64_t ne11 = src1->ne[1];
        const std::int64_t ne12 = src1->ne[2];
        const std::int64_t ne13 = src1->ne[3];
        const auto columns = static_cast<std::size_t>(ne11 * ne12 * ne13);
        const auto nbytes =
            (columns * static_cast<std::size_t>(padded) * sizeof(block_q8_1_mmq) / QK8_1_MMQ) +
            src1_padding;
        ggml_cuda_pool_alloc<char> quantized(context.pool(), nbytes);
        const std::int64_t sy2 = ne11 * padded * static_cast<std::int64_t>(sizeof(block_q8_1)) /
                                 (QK8_1 * static_cast<std::int64_t>(sizeof(int)));
        const std::int64_t sy3 = ne12 * sy2;
        const mmq_args args = {static_cast<const char*>(src0->data),
                               w_type,
                               reinterpret_cast<const int*>(quantized.get()),
                               nullptr,
                               nullptr,
                               static_cast<float*>(node->data),
                               node->type,
                               nullptr,
                               src0->ne[0],
                               src0->ne[1],
                               node->ne[1],
                               static_cast<std::int64_t>(src0->nb[1]) / ts0,
                               ne11,
                               static_cast<std::int64_t>(node->nb[1] / sizeof(float)),
                               src0->ne[2],
                               ne12,
                               static_cast<std::int64_t>(src0->nb[2]) / ts0,
                               sy2,
                               static_cast<std::int64_t>(node->nb[2] / sizeof(float)),
                               src0->ne[3],
                               ne13,
                               static_cast<std::int64_t>(src0->nb[3]) / ts0,
                               sy3,
                               static_cast<std::int64_t>(node->nb[3] / sizeof(float)),
                               (node->ne[1] + j_best - 1) / j_best,
                               j_best,
                               {}};
        if (use_mxfp4_f8) {
          quantize_mmq_mxfp8_cuda(x, nullptr, quantized.get(), src1->ne[0], s11, s12, s13, padded,
                                  ne11, ne12, ne13, stream);
        } else {
          const int cc = ggml_cuda_info().devices[context.device].cc;
          const bool d2s6 = w_type == GGML_TYPE_Q2_K &&
                            ggml_cuda_mmq_llmp_column_group_override == 0 &&
                            CanUseQ4KQ80Int8Mma(cc, args);
          quantize_mmq_q8_1_cuda(x, GGML_TYPE_F32, nullptr, quantized.get(), w_type, src1->ne[0],
                                 s11, s12, s13, padded, ne11, ne12, ne13, stream, d2s6);
        }
        CUDA_CHECK(cudaGetLastError());
        MmqCase(w_type, w_prec, context, args, stream);
      } else {
        const std::int64_t used = ids->ne[0];
        const std::int64_t tokens = src1->ne[2];
        const std::int64_t rows = tokens * used;
        ggml_cuda_pool_alloc<std::int32_t> ids_src(context.pool(), static_cast<std::size_t>(rows));
        ggml_cuda_pool_alloc<std::int32_t> ids_dst(context.pool(),
                                                   static_cast<std::size_t>(rows + j_best - 1));
        const std::int64_t ntj = ExpertTileEntries(rows, src0->ne[2], j_best);
        ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(context.pool(),
                                                                  static_cast<std::size_t>(ntj));
        const bool broadcast = src1->ne[1] == 1 && used > 1;
        ggml_cuda_launch_mm_ids_helper(static_cast<const std::int32_t*>(ids->data), ids_src.get(),
                                       ids_dst.get(), tile_spec.get(),
                                       static_cast<int>(src0->ne[2]), static_cast<int>(tokens),
                                       static_cast<int>(used), static_cast<int>(src1->ne[1]),
                                       j_best, static_cast<int>(ids->nb[1] / sizeof(std::int32_t)),
                                       static_cast<int>(src1->nb[2] / src1->nb[1]), broadcast,
                                       nullptr, 0, 0, 0, GGML_TYPE_F32, stream);
        CUDA_CHECK(cudaGetLastError());
        const auto nbytes =
            (static_cast<std::size_t>(rows * padded) * sizeof(block_q8_1_mmq) / QK8_1_MMQ) +
            src1_padding;
        ggml_cuda_pool_alloc<char> quantized(context.pool(), nbytes);
        const std::int64_t sy2 = src1->ne[1] * padded *
                                 static_cast<std::int64_t>(sizeof(block_q8_1)) /
                                 (QK8_1 * static_cast<std::int64_t>(sizeof(int)));
        const std::int64_t sy3 = tokens * sy2;
        const mmq_args args = {static_cast<const char*>(src0->data),
                               w_type,
                               reinterpret_cast<const int*>(quantized.get()),
                               ids_dst.get(),
                               tile_spec.get(),
                               static_cast<float*>(node->data),
                               node->type,
                               nullptr,
                               src0->ne[0],
                               src0->ne[1],
                               rows,
                               static_cast<std::int64_t>(src0->nb[1]) / ts0,
                               rows,
                               static_cast<std::int64_t>(node->nb[1] / sizeof(float)),
                               src0->ne[2],
                               1,
                               static_cast<std::int64_t>(src0->nb[2]) / ts0,
                               sy2,
                               static_cast<std::int64_t>(node->nb[2] / sizeof(float)),
                               src0->ne[3],
                               src1->ne[3],
                               static_cast<std::int64_t>(src0->nb[3]) / ts0,
                               sy3,
                               static_cast<std::int64_t>(node->nb[3] / sizeof(float)),
                               ntj,
                               j_best,
                               {}};
        if (use_mxfp4_f8) {
          if (broadcast) {
            quantize_scatter_mmq_mxfp8_cuda(x, ids_src.get(), quantized.get(), src1->ne[0], s12,
                                            padded, tokens, rows, static_cast<int>(used), stream);
          } else {
            quantize_mmq_mxfp8_cuda(x, ids_src.get(), quantized.get(), src1->ne[0], s11, s12, s13,
                                    padded, rows, 1, 1, stream);
          }
        } else {
          const int cc = ggml_cuda_info().devices[context.device].cc;
          const bool d2s6 = w_type == GGML_TYPE_Q2_K &&
                            ggml_cuda_mmq_llmp_column_group_override == 0 &&
                            CanUseQ4KQ80Int8Mma(cc, args);
          if (broadcast) {
            quantize_scatter_mmq_q8_1_cuda(x, GGML_TYPE_F32, ids_src.get(), quantized.get(), w_type,
                                           src1->ne[0], s12, padded, tokens, rows,
                                           static_cast<int>(used), stream, d2s6);
          } else {
            quantize_mmq_q8_1_cuda(x, GGML_TYPE_F32, ids_src.get(), quantized.get(), w_type,
                                   src1->ne[0], s11, s12, s13, padded, rows, 1, 1, stream, d2s6);
          }
        }
        CUDA_CHECK(cudaGetLastError());
        MmqCase(w_type, w_prec, context, args, stream, static_cast<int>(used));
      }
    });
  }
  return launch.Run(base::Bytes(*scratch), [node](ggml_backend_cuda_context& context) {
    const ggml_tensor* ids = node->op == GGML_OP_MUL_MAT_ID ? node->src[2] : nullptr;
    ggml_cuda_mul_mat_q(context, node->src[0], node->src[1], ids, node);
  });
}

bool MulMatVecQGluFusible(const LaunchContext& launch, const ggml_tensor* gate,
                          const ggml_tensor* up, const ggml_tensor* glu) {
  if (gate == nullptr || up == nullptr || glu == nullptr || up->op != GGML_OP_MUL_MAT ||
      gate->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU || glu->src[0] != gate ||
      glu->src[1] != up || glu->op_params[1] != 0 || !ggml_is_quantized(up->src[0]->type) ||
      up->src[0]->type != gate->src[0]->type || !ggml_are_same_shape(up->src[0], gate->src[0]) ||
      !ggml_are_same_stride(up->src[0], gate->src[0]) || up->src[1] != gate->src[1] ||
      up->src[1]->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
      glu->type != GGML_TYPE_F32 || up->ne[1] < 1 || up->ne[1] > 32 ||
      (up->ne[1] > 1 && (up->ne[2] != 1 || up->ne[3] != 1 || !ggml_is_contiguous(up->src[1]))) ||
      !ggml_are_same_shape(up, glu) || !ggml_is_contiguous(glu)) {
    return false;
  }
  switch (ggml_get_glu_op(glu)) {
    case GGML_GLU_OP_SWIGLU:
    case GGML_GLU_OP_GEGLU:
    case GGML_GLU_OP_SWIGLU_OAI:
    case GGML_GLU_OP_SWIGLU_CLAMP:
      break;
    default:
      return false;
  }
  if (Device(launch).cc <= GGML_CUDA_CC_PASCAL || !CheckMulMatQ(gate) || !CheckMulMatQ(up)) {
    return false;
  }
  if (up->ne[1] == 1) {
    auto path = SelectMulMatQ(launch, up);
    return path && *path == QuantMulMatPath::kVector && up->src[1]->ne[1] <= MMVQ_MAX_BATCH_SIZE;
  }
  ggml_tensor x_one = *up->src[1];
  x_one.ne[1] = 1;
  ggml_tensor up_one = *up;
  up_one.ne[1] = 1;
  up_one.src[1] = &x_one;
  auto path = SelectMulMatQ(launch, &up_one);
  return path && *path == QuantMulMatPath::kVector;
}

std::expected<std::uint64_t, KernelFailure> PlanMulMatVecQGlu(const LaunchContext& launch,
                                                              const ggml_tensor* gate,
                                                              const ggml_tensor* up,
                                                              const ggml_tensor* glu) {
  if (!MulMatVecQGluFusible(launch, gate, up, glu)) {
    return Rejected("upstream does not fuse these gate/up products and GLU in MMVQ");
  }
  if (up->ne[1] == 1) return PlanMulMatVecQ(launch, up);
  ggml_tensor x_one = *up->src[1];
  x_one.ne[1] = 1;
  ggml_tensor up_one = *up;
  up_one.ne[1] = 1;
  up_one.src[1] = &x_one;
  return PlanMulMatVecQ(launch, &up_one);
}

std::expected<void, KernelFailure> MulMatVecQGlu(LaunchContext& launch, ggml_tensor* gate,
                                                 ggml_tensor* up, ggml_tensor* glu) {
  auto scratch = PlanMulMatVecQGlu(launch, gate, up, glu);
  if (!scratch) {
    return std::unexpected(scratch.error());
  }
  return launch.Run(base::Bytes(*scratch), [gate, up, glu](ggml_backend_cuda_context& context) {
    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.gate = gate->src[0];
    fusion.glu_op = ggml_get_glu_op(glu);
    fusion.glu_limit = ggml_get_op_params_f32(glu, 3);
    if (up->ne[1] == 1) {
      ggml_cuda_mul_mat_vec_q(context, up->src[0], up->src[1], nullptr, glu, &fusion);
      return;
    }
    const ggml_tensor* x = up->src[1];
    for (std::int64_t col = 0; col < up->ne[1]; ++col) {
      ggml_tensor x_col = *x;
      x_col.ne[1] = 1;
      x_col.data = static_cast<char*>(x->data) + (static_cast<std::size_t>(col) * x->nb[1]);
      ggml_tensor dst_col = *glu;
      dst_col.ne[1] = 1;
      dst_col.data = static_cast<char*>(glu->data) + (static_cast<std::size_t>(col) * glu->nb[1]);
      ggml_cuda_mul_mat_vec_q(context, up->src[0], &x_col, nullptr, &dst_col, &fusion);
    }
  });
}

bool MulMatQGluFusible(const LaunchContext& launch, const ggml_tensor* gate, const ggml_tensor* up,
                       const ggml_tensor* glu) {
  if (gate == nullptr || up == nullptr || glu == nullptr || up->op != GGML_OP_MUL_MAT ||
      gate->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU || glu->src[0] != gate ||
      glu->src[1] != up || glu->op_params[1] != 0 ||
      ggml_cuda_mmq_needs_fallback(up->src[0]->ne[1]) || up->src[0]->type != gate->src[0]->type ||
      !ggml_are_same_shape(up->src[0], gate->src[0]) ||
      !ggml_are_same_stride(up->src[0], gate->src[0]) || up->src[1] != gate->src[1] ||
      up->src[1]->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
      glu->type != GGML_TYPE_F32 || !ggml_are_same_shape(up, glu) || !ggml_is_contiguous(glu) ||
      up->op_params[3] != gate->op_params[3]) {
    return false;
  }
  const ggml_type type = up->src[0]->type;
  const auto& dev = Device(launch);
  const bool upstream_fusion = ggml_cuda_mmq_fusion_supported(type);
  const bool int8_mma_fusion_type = type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 ||
                                    type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 ||
                                    type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K ||
                                    type == GGML_TYPE_IQ4_NL;
  if (!upstream_fusion) {
    if (!int8_mma_fusion_type || ggml_cuda_mmq_llmp_column_group_override != 0 ||
        !ampere_mma_available(dev.cc) || dev.smpbo < kInt8MmaMinSmemBytes ||
        (up->src[0]->data != nullptr &&
         (reinterpret_cast<std::uintptr_t>(up->src[0]->data) & 15U) != 0) ||
        (gate->src[0]->data != nullptr &&
         (reinterpret_cast<std::uintptr_t>(gate->src[0]->data) & 15U) != 0)) {
      return false;
    }
    if ((type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 ||
         type == GGML_TYPE_Q5_1) &&
        (up->src[0]->ne[0] % QK_K != 0 || (up->src[0]->nb[1] & 15U) != 0 ||
         (up->src[0]->ne[2] > 1 && (up->src[0]->nb[2] & 15U) != 0) ||
         (up->src[0]->ne[3] > 1 && (up->src[0]->nb[3] & 15U) != 0))) {
      return false;
    }
  }
  switch (ggml_get_glu_op(glu)) {
    case GGML_GLU_OP_SWIGLU:
    case GGML_GLU_OP_GEGLU:
    case GGML_GLU_OP_SWIGLU_CLAMP:
      break;
    case GGML_GLU_OP_SWIGLU_OAI:
      if (ggml_get_op_params_f32(glu, 2) != 1.702F || ggml_get_op_params_f32(glu, 3) != 7.0F) {
        return false;
      }
      break;
    default:
      return false;
  }
  if (!turing_mma_available(dev.cc) || !CheckMulMatQ(gate) || !CheckMulMatQ(up)) {
    return false;
  }
  auto path = SelectMulMatQ(launch, up);
  return path && *path == QuantMulMatPath::kTile;
}

std::expected<std::uint64_t, KernelFailure> PlanMulMatQGlu(const LaunchContext& launch,
                                                           const ggml_tensor* gate,
                                                           const ggml_tensor* up,
                                                           const ggml_tensor* glu) {
  if (!MulMatQGluFusible(launch, gate, up, glu)) {
    return Rejected("upstream does not fuse these gate/up products and GLU in MMQ");
  }
  const ggml_tensor* weights = up->src[0];
  const ggml_tensor* input = up->src[1];
  const auto& device = Device(launch);
  const int cc = device.cc;
  const ggml_prec precision = PackingPrecision(up, cc);
  const bool native_fp4 = precision == GGML_PREC_Q4;
  const bool row_scales = native_fp4 && weights->type == GGML_TYPE_NVFP4;
  const std::uint64_t y_block = native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
  const auto y_values = static_cast<std::uint64_t>(native_fp4 ? QK_FP4_MMQ : QK8_1_MMQ);
  const auto padded = static_cast<std::uint64_t>(GGML_PAD(input->ne[0], MATRIX_ROW_PADDING));
  const auto chosen = ChosenTile(launch, weights->type, precision, weights->ne[1], up->ne[1]);
  if (!chosen) return std::unexpected(chosen.error());
  const auto j_best = static_cast<std::uint64_t>(chosen->J);
  const std::uint64_t src1_padding = Src1Padding(*chosen);
  const std::int64_t planes = input->ne[2] * input->ne[3];
  const std::int64_t ntj = (up->ne[1] + chosen->J - 1) / chosen->J;
  const std::int64_t i_dst = chosen->I / 2;
  const std::int64_t nti = (weights->ne[1] + i_dst - 1) / i_dst;
  if (chosen->nthreads % device.warp_size != 0 || planes > 65535 || ntj > INT_MAX || nti > 65535) {
    return Rejected("a fused MMQ launch beyond its grid");
  }
  const auto columns = static_cast<std::uint64_t>(input->ne[3] * input->ne[2] * input->ne[1]);
  Draws draws;
  draws.Add((columns * padded * y_block / y_values) + src1_padding);
  if (row_scales) {
    draws.Add((columns + j_best) * sizeof(float));
  }
  // Fused MMQ always uses xy-tiling (no stream-k split or fixup buffer).
  return draws.total();
}

std::expected<void, KernelFailure> MulMatQGlu(LaunchContext& launch, ggml_tensor* gate,
                                              ggml_tensor* up, ggml_tensor* glu) {
  auto scratch = PlanMulMatQGlu(launch, gate, up, glu);
  if (!scratch) {
    return std::unexpected(scratch.error());
  }
  const int cc = Device(launch).cc;
  const ggml_prec prec_src1 = PackingPrecision(up, cc);
  const ggml_type type = up->src[0]->type;
  const bool int8_mma_only_glu = type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 ||
                                 type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1 ||
                                 type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K ||
                                 type == GGML_TYPE_IQ4_NL;
  if (ggml_cuda_mmq_llmp_column_group_override == 0 &&
      (internal::IntegratedBlockScaledDevice(launch.device()) || int8_mma_only_glu) &&
      ampere_mma_available(cc) &&
      (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 ||
       type == GGML_TYPE_Q5_1 || type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K ||
       type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K ||
       type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS)) {
    const auto chosen = ChosenTile(launch, type, prec_src1, up->src[0]->ne[1], up->ne[1]);
    if (!chosen) return std::unexpected(chosen.error());
    const int j_best = chosen->J;
    const auto src1_padding = static_cast<std::size_t>(Src1Padding(*chosen));
    return launch.Run(base::Bytes(*scratch), [gate, up, glu, type, prec_src1, j_best,
                                              src1_padding](ggml_backend_cuda_context& context) {
      const ggml_tensor* src0 = up->src[0];
      const ggml_tensor* src1 = up->src[1];
      cudaStream_t stream = context.stream();
      const std::int64_t ne10 = src1->ne[0];
      const std::int64_t ne11 = src1->ne[1];
      const std::int64_t ne12 = src1->ne[2];
      const std::int64_t ne13 = src1->ne[3];
      const std::int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
      const auto nbytes = (static_cast<std::size_t>(ne13 * ne12 * ne11 * ne10_padded) *
                           sizeof(block_q8_1_mmq) / QK8_1_MMQ) +
                          src1_padding;
      ggml_cuda_pool_alloc<char> quantized(context.pool(), nbytes);
      const std::int64_t y12 = ne11 * ne10_padded * static_cast<std::int64_t>(sizeof(block_q8_1)) /
                               (QK8_1 * static_cast<std::int64_t>(sizeof(int)));
      const auto ts0 = static_cast<std::int64_t>(ggml_type_size(type));
      ggml_cuda_mm_fusion_args_device fusion_device{};
      fusion_device.gate = gate->src[0]->data;
      fusion_device.glu_op = ggml_get_glu_op(glu);
      fusion_device.glu_limit = ggml_get_op_params_f32(glu, 3);
      mmq_args args = {static_cast<const char*>(src0->data),
                       type,
                       reinterpret_cast<const int*>(quantized.get()),
                       nullptr,
                       nullptr,
                       static_cast<float*>(glu->data),
                       glu->type,
                       nullptr,
                       src0->ne[0],
                       src0->ne[1],
                       glu->ne[1],
                       static_cast<std::int64_t>(src0->nb[1]) / ts0,
                       ne11,
                       static_cast<std::int64_t>(glu->nb[1] / sizeof(float)),
                       src0->ne[2],
                       ne12,
                       static_cast<std::int64_t>(src0->nb[2]) / ts0,
                       y12,
                       static_cast<std::int64_t>(glu->nb[2] / sizeof(float)),
                       src0->ne[3],
                       ne13,
                       static_cast<std::int64_t>(src0->nb[3]) / ts0,
                       ne12 * y12,
                       static_cast<std::int64_t>(glu->nb[3] / sizeof(float)),
                       (glu->ne[1] + j_best - 1) / j_best,
                       j_best,
                       fusion_device};
      const int cc = ggml_cuda_info().devices[context.device].cc;
      const bool d2s6 = type == GGML_TYPE_Q2_K && ggml_cuda_mmq_llmp_column_group_override == 0 &&
                        CanUseQ4KQ80Int8Mma(cc, args);
      quantize_mmq_q8_1_cuda(static_cast<const float*>(src1->data), GGML_TYPE_F32, nullptr,
                             quantized.get(), type, ne10,
                             static_cast<std::int64_t>(src1->nb[1] / sizeof(float)),
                             static_cast<std::int64_t>(src1->nb[2] / sizeof(float)),
                             static_cast<std::int64_t>(src1->nb[3] / sizeof(float)), ne10_padded,
                             ne11, ne12, ne13, stream, d2s6);
      CUDA_CHECK(cudaGetLastError());
      MmqCase(type, prec_src1, context, args, stream);
    });
  }
  return launch.Run(base::Bytes(*scratch),
                    [gate, up, glu, prec_src1](ggml_backend_cuda_context& context) {
                      ggml_cuda_mm_fusion_args_host fusion{};
                      fusion.gate = gate->src[0];
                      fusion.glu_op = ggml_get_glu_op(glu);
                      fusion.glu_limit = ggml_get_op_params_f32(glu, 3);
                      fusion.prec_src1 = prec_src1;
                      ggml_cuda_mul_mat_q(context, up->src[0], up->src[1], nullptr, glu, &fusion);
                    });
}

std::expected<std::uint64_t, KernelFailure> PlanMulMatQAdd(const LaunchContext& launch,
                                                           const ggml_tensor* product,
                                                           const ggml_tensor* add) {
  if (auto checked = CheckMulMatQAdd(product, add); !checked) {
    return std::unexpected(checked.error());
  }
  return PlanMulMatQ(launch, product);
}

std::expected<void, KernelFailure> MulMatQAdd(LaunchContext& launch, ggml_tensor* product,
                                              ggml_tensor* add) {
  auto scratch = PlanMulMatQAdd(launch, product, add);
  if (!scratch) {
    return std::unexpected(scratch.error());
  }
  const ggml_prec precision = PackingPrecision(product, Device(launch).cc);
  const auto chosen = ChosenTile(launch, product->src[0]->type, precision, product->src[0]->ne[1],
                                 product->src[1]->ne[1]);
  if (!chosen) return std::unexpected(chosen.error());
  const int j_best = chosen->J;
  const auto src1_padding = static_cast<std::size_t>(Src1Padding(*chosen));
  return launch.Run(base::Bytes(*scratch), [product, add, precision, j_best,
                                            src1_padding](ggml_backend_cuda_context& context) {
    const ggml_tensor* src0 = product->src[0];
    const ggml_tensor* src1 = product->src[1];
    const ggml_tensor* residual = add->src[0] == product ? add->src[1] : add->src[0];
    const ggml_type type = src0->type;
    const bool native_fp4 = precision == GGML_PREC_Q4;
    const bool row_scales = native_fp4 && type == GGML_TYPE_NVFP4;
    const std::size_t y_block = native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const auto y_values = static_cast<std::size_t>(native_fp4 ? QK_FP4_MMQ : QK8_1_MMQ);
    cudaStream_t stream = context.stream();
    const std::int64_t ne10 = src1->ne[0];
    const std::int64_t ne11 = src1->ne[1];
    const std::int64_t ne12 = src1->ne[2];
    const std::int64_t ne13 = src1->ne[3];
    const std::int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const auto nbytes =
        (static_cast<std::size_t>(ne13 * ne12 * ne11 * ne10_padded) * y_block / y_values) +
        src1_padding;
    ggml_cuda_pool_alloc<char> quantized(context.pool(), nbytes);
    ggml_cuda_pool_alloc<float> src1_scale(context.pool());
    if (row_scales) {
      src1_scale.alloc(static_cast<std::size_t>((ne13 * ne12 * ne11) + j_best));
    }
    const auto s11 = static_cast<std::int64_t>(src1->nb[1] / sizeof(float));
    const auto s12 = static_cast<std::int64_t>(src1->nb[2] / sizeof(float));
    const auto s13 = static_cast<std::int64_t>(src1->nb[3] / sizeof(float));
    const auto* x = static_cast<const float*>(src1->data);
    const std::int64_t y12 =
        native_fp4 ? ne11 * ne10_padded * static_cast<std::int64_t>(sizeof(block_fp4_mmq)) /
                         (QK_FP4_MMQ * static_cast<std::int64_t>(sizeof(int)))
                   : ne11 * ne10_padded * static_cast<std::int64_t>(sizeof(block_q8_1)) /
                         (QK8_1 * static_cast<std::int64_t>(sizeof(int)));
    const auto ts0 = static_cast<std::int64_t>(ggml_type_size(type));
    mmq_args args = {static_cast<const char*>(src0->data),
                     type,
                     reinterpret_cast<const int*>(quantized.get()),
                     nullptr,
                     nullptr,
                     static_cast<float*>(add->data),
                     add->type,
                     row_scales ? src1_scale.ptr : nullptr,
                     src0->ne[0],
                     src0->ne[1],
                     add->ne[1],
                     static_cast<std::int64_t>(src0->nb[1]) / ts0,
                     ne11,
                     static_cast<std::int64_t>(add->nb[1] / sizeof(float)),
                     src0->ne[2],
                     ne12,
                     static_cast<std::int64_t>(src0->nb[2]) / ts0,
                     y12,
                     static_cast<std::int64_t>(add->nb[2] / sizeof(float)),
                     src0->ne[3],
                     ne13,
                     static_cast<std::int64_t>(src0->nb[3]) / ts0,
                     ne12 * y12,
                     static_cast<std::int64_t>(add->nb[3] / sizeof(float)),
                     (add->ne[1] + j_best - 1) / j_best,
                     j_best};
    args.add = static_cast<const float*>(residual->data);
    args.stride_col_add = static_cast<std::int64_t>(residual->nb[1] / sizeof(float));
    args.stride_channel_add = static_cast<std::int64_t>(residual->nb[2] / sizeof(float));
    args.stride_sample_add = static_cast<std::int64_t>(residual->nb[3] / sizeof(float));
    if (native_fp4) {
      static constexpr std::size_t kAlignFloat8 = 32;
      const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, kAlignFloat8);
      quantize_mmq_fp4_cuda(x, GGML_TYPE_F32, nullptr, quantized.get(), src1_scale.ptr, type,
                            use_aligned_float8, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13,
                            stream);
    } else if (precision == GGML_PREC_F8) {
      quantize_mmq_mxfp8_cuda(x, nullptr, quantized.get(), ne10, s11, s12, s13, ne10_padded, ne11,
                              ne12, ne13, stream);
    } else {
      const int cc = ggml_cuda_info().devices[context.device].cc;
      const bool d2s6 = type == GGML_TYPE_Q2_K && ggml_cuda_mmq_llmp_column_group_override == 0 &&
                        CanUseQ4KQ80Int8Mma(cc, args);
      quantize_mmq_q8_1_cuda(x, GGML_TYPE_F32, nullptr, quantized.get(), type, ne10, s11, s12, s13,
                             ne10_padded, ne11, ne12, ne13, stream, d2s6);
    }
    CUDA_CHECK(cudaGetLastError());
    MmqCase(type, precision, context, args, stream);
  });
}

std::expected<std::uint64_t, KernelFailure> PlanGluMulMatQ(const LaunchContext& launch,
                                                           const ggml_tensor* glu,
                                                           const ggml_tensor* product,
                                                           const ggml_tensor* add) {
  if (auto checked = CheckGluMulMatQ(glu, product, add); !checked) {
    return std::unexpected(checked.error());
  }
  // `CheckGluMulMatQ` already validated `product` without requiring the elided
  // `glu` intermediate to be disjoint from the output.
  return PlanMulMatQPrepared(launch, product, /*list_j=*/0, /*fixup_bytes=*/nullptr,
                             /*already_checked=*/true);
}

std::expected<void, KernelFailure> GluMulMatQ(LaunchContext& launch, ggml_tensor* glu,
                                              ggml_tensor* product, ggml_tensor* add) {
  auto scratch = PlanGluMulMatQ(launch, glu, product, add);
  if (!scratch) {
    return std::unexpected(scratch.error());
  }
  const auto chosen = ChosenTile(launch, product->src[0]->type, GGML_PREC_Q8,
                                 product->src[0]->ne[1], product->src[1]->ne[1]);
  if (!chosen) return std::unexpected(chosen.error());
  const int j_best = chosen->J;
  const auto src1_padding = static_cast<std::size_t>(Src1Padding(*chosen));
  return launch.Run(base::Bytes(*scratch), [glu, product, add, j_best,
                                            src1_padding](ggml_backend_cuda_context& context) {
    const ggml_tensor* src0 = product->src[0];
    const ggml_tensor* gate = glu->src[0];
    const ggml_tensor* up = glu->src[1];
    ggml_tensor* dst = add != nullptr ? add : product;
    const ggml_tensor* residual =
        add != nullptr ? (add->src[0] == product ? add->src[1] : add->src[0]) : nullptr;
    const ggml_type type = src0->type;
    cudaStream_t stream = context.stream();
    const std::int64_t ne10 = gate->ne[0];
    const std::int64_t ne11 = gate->ne[1];
    const std::int64_t ne12 = gate->ne[2];
    const std::int64_t ne13 = gate->ne[3];
    const std::int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const auto nbytes = (static_cast<std::size_t>(ne13 * ne12 * ne11 * ne10_padded) *
                         sizeof(block_q8_1_mmq) / QK8_1_MMQ) +
                        src1_padding;
    ggml_cuda_pool_alloc<char> quantized(context.pool(), nbytes);
    const std::int64_t y12 = ne11 * ne10_padded * static_cast<std::int64_t>(sizeof(block_q8_1)) /
                             (QK8_1 * static_cast<std::int64_t>(sizeof(int)));
    const auto ts0 = static_cast<std::int64_t>(ggml_type_size(type));
    mmq_args args = {static_cast<const char*>(src0->data),
                     type,
                     reinterpret_cast<const int*>(quantized.get()),
                     nullptr,
                     nullptr,
                     static_cast<float*>(dst->data),
                     dst->type,
                     nullptr,
                     src0->ne[0],
                     src0->ne[1],
                     dst->ne[1],
                     static_cast<std::int64_t>(src0->nb[1]) / ts0,
                     ne11,
                     static_cast<std::int64_t>(dst->nb[1] / sizeof(float)),
                     src0->ne[2],
                     ne12,
                     static_cast<std::int64_t>(src0->nb[2]) / ts0,
                     y12,
                     static_cast<std::int64_t>(dst->nb[2] / sizeof(float)),
                     src0->ne[3],
                     ne13,
                     static_cast<std::int64_t>(src0->nb[3]) / ts0,
                     ne12 * y12,
                     static_cast<std::int64_t>(dst->nb[3] / sizeof(float)),
                     (dst->ne[1] + j_best - 1) / j_best,
                     j_best};
    if (residual != nullptr) {
      args.add = static_cast<const float*>(residual->data);
      args.stride_col_add = static_cast<std::int64_t>(residual->nb[1] / sizeof(float));
      args.stride_channel_add = static_cast<std::int64_t>(residual->nb[2] / sizeof(float));
      args.stride_sample_add = static_cast<std::int64_t>(residual->nb[3] / sizeof(float));
    }
    const int cc = ggml_cuda_info().devices[context.device].cc;
    const bool d2s6 = type == GGML_TYPE_Q2_K && ggml_cuda_mmq_llmp_column_group_override == 0 &&
                      CanUseQ4KQ80Int8Mma(cc, args);
    quantize_mmq_q8_1_glu_cuda(static_cast<const float*>(gate->data),
                               static_cast<const float*>(up->data), quantized.get(), type,
                               ggml_get_glu_op(glu), ggml_get_op_params_f32(glu, 3), ne10,
                               static_cast<std::int64_t>(gate->nb[1] / sizeof(float)),
                               static_cast<std::int64_t>(gate->nb[2] / sizeof(float)),
                               static_cast<std::int64_t>(gate->nb[3] / sizeof(float)),
                               static_cast<std::int64_t>(up->nb[1] / sizeof(float)),
                               static_cast<std::int64_t>(up->nb[2] / sizeof(float)),
                               static_cast<std::int64_t>(up->nb[3] / sizeof(float)), ne10_padded,
                               ne11, ne12, ne13, stream, d2s6);
    CUDA_CHECK(cudaGetLastError());
    MmqCase(type, GGML_PREC_Q8, context, args, stream);
  });
}

std::expected<void, KernelFailure> MulMatQGluQ8(LaunchContext& launch, ggml_tensor* gate,
                                                ggml_tensor* up, ggml_tensor* glu, int ds_layout) {
  if (ds_layout < 0 || ds_layout > 2) {
    return Rejected("invalid Q8_1 ds_layout for fused MMQ GLU epilogue");
  }
  auto scratch = PlanMulMatQGlu(launch, gate, up, glu);
  if (!scratch) {
    return std::unexpected(scratch.error());
  }
  if (!ggml_is_contiguous(glu) || glu->ne[0] % MATRIX_ROW_PADDING != 0 || glu->ne[2] != 1 ||
      glu->ne[3] != 1 || up->src[0]->ne[2] != 1 || up->src[0]->ne[3] != 1) {
    return Rejected("fused MMQ GLU Q8_1 epilogue requires contiguous 2D 512-aligned output");
  }
  const ggml_prec precision = PackingPrecision(up, Device(launch).cc);
  const auto chosen = ChosenTile(launch, up->src[0]->type, precision, up->src[0]->ne[1], up->ne[1]);
  if (!chosen) return std::unexpected(chosen.error());
  const int j_best = chosen->J;
  const auto src1_padding = static_cast<std::size_t>(Src1Padding(*chosen));
  return launch.Run(base::Bytes(*scratch), [gate, up, glu, ds_layout, precision, j_best,
                                            src1_padding](ggml_backend_cuda_context& context) {
    const ggml_tensor* src0 = up->src[0];
    const ggml_tensor* src1 = up->src[1];
    const ggml_type type = src0->type;
    const bool native_fp4 = precision == GGML_PREC_Q4;
    const bool row_scales = native_fp4 && type == GGML_TYPE_NVFP4;
    const std::size_t y_block = native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const auto y_values = static_cast<std::size_t>(native_fp4 ? QK_FP4_MMQ : QK8_1_MMQ);
    cudaStream_t stream = context.stream();
    const std::int64_t ne10 = src1->ne[0];
    const std::int64_t ne11 = src1->ne[1];
    const std::int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const auto nbytes =
        (static_cast<std::size_t>(ne11 * ne10_padded) * y_block / y_values) + src1_padding;
    ggml_cuda_pool_alloc<char> quantized(context.pool(), nbytes);
    ggml_cuda_pool_alloc<float> src1_scale(context.pool());
    if (row_scales) {
      src1_scale.alloc(static_cast<std::size_t>(ne11 + j_best));
    }
    const auto s11 = static_cast<std::int64_t>(src1->nb[1] / sizeof(float));
    const auto s12 = static_cast<std::int64_t>(src1->nb[2] / sizeof(float));
    const auto s13 = static_cast<std::int64_t>(src1->nb[3] / sizeof(float));
    const auto* x = static_cast<const float*>(src1->data);
    const std::int64_t y12 =
        native_fp4 ? ne11 * ne10_padded * static_cast<std::int64_t>(sizeof(block_fp4_mmq)) /
                         (QK_FP4_MMQ * static_cast<std::int64_t>(sizeof(int)))
                   : ne11 * ne10_padded * static_cast<std::int64_t>(sizeof(block_q8_1)) /
                         (QK8_1 * static_cast<std::int64_t>(sizeof(int)));
    const auto ts0 = static_cast<std::int64_t>(ggml_type_size(type));
    ggml_cuda_mm_fusion_args_device fusion_device{};
    fusion_device.gate = gate->src[0]->data;
    fusion_device.glu_op = ggml_get_glu_op(glu);
    fusion_device.glu_limit = ggml_get_op_params_f32(glu, 3);
    mmq_args args = {static_cast<const char*>(src0->data),
                     type,
                     reinterpret_cast<const int*>(quantized.get()),
                     nullptr,
                     nullptr,
                     static_cast<float*>(glu->data),
                     glu->type,
                     row_scales ? src1_scale.ptr : nullptr,
                     src0->ne[0],
                     src0->ne[1],
                     glu->ne[1],
                     static_cast<std::int64_t>(src0->nb[1]) / ts0,
                     ne11,
                     static_cast<std::int64_t>(glu->nb[1] / sizeof(float)),
                     src0->ne[2],
                     1,
                     static_cast<std::int64_t>(src0->nb[2]) / ts0,
                     y12,
                     static_cast<std::int64_t>(glu->nb[2] / sizeof(float)),
                     src0->ne[3],
                     1,
                     static_cast<std::int64_t>(src0->nb[3]) / ts0,
                     y12,
                     static_cast<std::int64_t>(glu->nb[3] / sizeof(float)),
                     (glu->ne[1] + j_best - 1) / j_best,
                     j_best,
                     fusion_device};
    args.q8_dst = glu->data;
    args.q8_dst_layout = ds_layout;
    if (native_fp4) {
      static constexpr std::size_t kAlignFloat8 = 32;
      const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, kAlignFloat8);
      quantize_mmq_fp4_cuda(x, GGML_TYPE_F32, nullptr, quantized.get(), src1_scale.ptr, type,
                            use_aligned_float8, ne10, s11, s12, s13, ne10_padded, ne11, 1, 1,
                            stream);
    } else if (precision == GGML_PREC_F8) {
      quantize_mmq_mxfp8_cuda(x, nullptr, quantized.get(), ne10, s11, s12, s13, ne10_padded, ne11,
                              1, 1, stream);
    } else {
      const int cc = ggml_cuda_info().devices[context.device].cc;
      const bool d2s6 = type == GGML_TYPE_Q2_K && ggml_cuda_mmq_llmp_column_group_override == 0 &&
                        CanUseQ4KQ80Int8Mma(cc, args);
      quantize_mmq_q8_1_cuda(x, GGML_TYPE_F32, nullptr, quantized.get(), type, ne10, s11, s12, s13,
                             ne10_padded, ne11, 1, 1, stream, d2s6);
    }
    CUDA_CHECK(cudaGetLastError());
    MmqCase(type, precision, context, args, stream);
  });
}

std::expected<std::uint64_t, KernelFailure> PlanMulMatQPrequant(const LaunchContext& launch,
                                                                const ggml_tensor* product,
                                                                const ggml_tensor* add) {
  if (auto checked = CheckMulMatQPrequant(product, add); !checked) {
    return std::unexpected(checked.error());
  }
  return MulMatQStreamKFixupBytes(launch, product);
}

std::expected<void, KernelFailure> MulMatQPrequant(LaunchContext& launch, ggml_tensor* product,
                                                   ggml_tensor* add) {
  auto scratch = PlanMulMatQPrequant(launch, product, add);
  if (!scratch) {
    return std::unexpected(scratch.error());
  }
  const bool allow_q2k_int8_mma = MulMatQ2kPrequantD2s6Fits(launch, product);
  const auto chosen = ChosenTile(launch, product->src[0]->type, GGML_PREC_Q8,
                                 product->src[0]->ne[1], product->src[1]->ne[1]);
  if (!chosen) return std::unexpected(chosen.error());
  const int j_best = chosen->J;
  return launch.Run(base::Bytes(*scratch), [product, add, j_best, allow_q2k_int8_mma](
                                               ggml_backend_cuda_context& context) {
    const ggml_tensor* src0 = product->src[0];
    const ggml_tensor* src1 = product->src[1];
    ggml_tensor* dst = add != nullptr ? add : product;
    const ggml_tensor* residual =
        add != nullptr ? (add->src[0] == product ? add->src[1] : add->src[0]) : nullptr;
    const ggml_type type = src0->type;
    cudaStream_t stream = context.stream();
    const std::int64_t ne10 = src1->ne[0];
    const std::int64_t ne11 = src1->ne[1];
    const std::int64_t y12 = ne11 * ne10 * static_cast<std::int64_t>(sizeof(block_q8_1)) /
                             (QK8_1 * static_cast<std::int64_t>(sizeof(int)));
    const auto ts0 = static_cast<std::int64_t>(ggml_type_size(type));
    mmq_args args = {static_cast<const char*>(src0->data),
                     type,
                     reinterpret_cast<const int*>(src1->data),
                     nullptr,
                     nullptr,
                     static_cast<float*>(dst->data),
                     dst->type,
                     nullptr,
                     src0->ne[0],
                     src0->ne[1],
                     dst->ne[1],
                     static_cast<std::int64_t>(src0->nb[1]) / ts0,
                     ne11,
                     static_cast<std::int64_t>(dst->nb[1] / sizeof(float)),
                     src0->ne[2],
                     1,
                     static_cast<std::int64_t>(src0->nb[2]) / ts0,
                     y12,
                     static_cast<std::int64_t>(dst->nb[2] / sizeof(float)),
                     src0->ne[3],
                     1,
                     static_cast<std::int64_t>(src0->nb[3]) / ts0,
                     y12,
                     static_cast<std::int64_t>(dst->nb[3] / sizeof(float)),
                     (dst->ne[1] + j_best - 1) / j_best,
                     j_best};
    if (residual != nullptr) {
      args.add = static_cast<const float*>(residual->data);
      args.stride_col_add = static_cast<std::int64_t>(residual->nb[1] / sizeof(float));
      args.stride_channel_add = static_cast<std::int64_t>(residual->nb[2] / sizeof(float));
      args.stride_sample_add = static_cast<std::int64_t>(residual->nb[3] / sizeof(float));
    }
    MmqCase(type, GGML_PREC_Q8, context, args, stream, 0, allow_q2k_int8_mma);
  });
}

std::expected<std::uint64_t, KernelFailure> PlanMulMatIdQPair(const LaunchContext& launch,
                                                              const ggml_tensor* first,
                                                              const ggml_tensor* second,
                                                              bool compact_experts) {
  if (auto checked = CheckMulMatIdQPair(first, second); !checked) {
    return std::unexpected(checked.error());
  }
  // Both products share the maps, the tile list and the quantized
  // activations; each returns its fixup before the next draws it. Their
  // high-water marks do not add.
  const int list_j = compact_experts ? PairListJ(launch, first, second) : 0;
  auto a = PlanMulMatQPrepared(launch, first, list_j);
  if (!a) {
    return std::unexpected(a.error());
  }
  auto b = PlanMulMatQPrepared(launch, second, list_j);
  if (!b) {
    return std::unexpected(b.error());
  }
  return std::max(*a, *b);
}

namespace {
std::expected<void, KernelFailure> RunExpertProducts(
    LaunchContext& launch, ggml_tensor* first, ggml_tensor* second, bool compact_experts,
    ggml_tensor* glu = nullptr, bool glu_q8 = false,
    PairGluQ8Layout glu_q8_layout = PairGluQ8Layout::kD2S6,
    const ggml_tensor* prequantized = nullptr, ggml_tensor* relu2_q8 = nullptr,
    bool allow_q2k_int8_mma = true) {
  auto scratch =
      relu2_q8 != nullptr
          ? PlanMulMatIdQCompactRelu2Q8(launch, first)
          : (second != nullptr ? PlanMulMatIdQPair(launch, first, second, compact_experts)
                               : PlanMulMatIdQCompact(launch, first));
  if (!scratch) {
    return std::unexpected(scratch.error());
  }
  const bool iq2_occ2 = Iq2Occ2Pair(launch, first, second, compact_experts);
  if (glu != nullptr && !GluPair(launch, first, second, compact_experts)) {
    return Rejected(
        "the pair activation write-back takes the measured-profile IQ2_XXS, IQ2_XS and MXFP4 F8 "
        "pairs only");
  }
  if (relu2_q8 != nullptr && !MulMatIdQCompactRelu2Q8Supported(launch, first)) {
    return Rejected(
        "the relu2 Q8/MXFP8 write-back takes Ampere+ IQ2_XXS or block-scaled MXFP4 F8 expert "
        "products only");
  }
  // ggml_cuda_mul_mat_q's tile width for these products (J_best), or the
  // pair's list width, and the padding it sizes.
  const ggml_prec precision = PackingPrecision(first, Device(launch).cc);
  const bool mxfp4_relu2_f8 =
      relu2_q8 != nullptr && first->src[0]->type == GGML_TYPE_MXFP4 && precision == GGML_PREC_F8;
  const int list_j = relu2_q8 != nullptr ? (mxfp4_relu2_f8 ? 0 : 64)
                                         : (compact_experts ? PairListJ(launch, first, second) : 0);
  auto chosen =
      list_j != 0
          ? FixedTile(launch, first->src[0]->type, precision, first->src[0]->ne[1], list_j)
          : ChosenTile(launch, first->src[0]->type, precision, first->src[0]->ne[1],
                       ExpertColumnsOpt(first->src[1]->ne[2] * first->src[2]->ne[0],
                                        first->src[0]->ne[2], first->src[0]->type, precision));
  if (!chosen) return std::unexpected(chosen.error());
  if (first->type == GGML_TYPE_BF16 && chosen->J < 32) {
    auto fixed = FixedTile(launch, first->src[0]->type, precision, first->src[0]->ne[1], 32);
    if (!fixed) return std::unexpected(fixed.error());
    chosen.emplace(*fixed);
  }
  const int j_best = chosen->J;
  const auto src1_padding = static_cast<std::size_t>(Src1Padding(*chosen));
  return launch.Run(base::Bytes(*scratch), [first, second, iq2_occ2, glu, glu_q8, glu_q8_layout,
                                            prequantized, relu2_q8, allow_q2k_int8_mma, precision,
                                            j_best,
                                            src1_padding](ggml_backend_cuda_context& context) {
    // Host preparation from GGML mmq.cu: the same inverse broadcast map
    // and scatter quantization feed two ordinary MMQ launches. This is
    // ds4's paired-preparation technique without its SoA repack or fused
    // early route weighting.
    const ggml_tensor* weights = first->src[0];
    const ggml_tensor* input = first->src[1];
    const ggml_tensor* ids = first->src[2];
    const auto type = weights->type;
    const auto used = ids->ne[0];
    const auto tokens = input->ne[2];
    const auto rows = tokens * used;
    const auto padded = GGML_PAD(input->ne[0], MATRIX_ROW_PADDING);
    const bool native_fp4 = precision == GGML_PREC_Q4;
    const bool row_scales = native_fp4 && type == GGML_TYPE_NVFP4;
    const std::size_t y_block = native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const auto y_values = static_cast<std::size_t>(native_fp4 ? QK_FP4_MMQ : QK8_1_MMQ);
    cudaStream_t stream = context.stream();
    ggml_cuda_pool_alloc<std::int32_t> ids_src(context.pool(), static_cast<std::size_t>(rows));
    ggml_cuda_pool_alloc<std::int32_t> ids_dst(context.pool(),
                                               static_cast<std::size_t>(rows + j_best - 1));
    const std::int64_t ntj = ExpertTileEntries(rows, weights->ne[2], j_best);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(context.pool(),
                                                              static_cast<std::size_t>(ntj));
    const bool broadcast = input->ne[1] == 1 && used > 1;
    ggml_cuda_launch_mm_ids_helper(
        static_cast<const std::int32_t*>(ids->data), ids_src.get(), ids_dst.get(), tile_spec.get(),
        static_cast<int>(weights->ne[2]), static_cast<int>(tokens), static_cast<int>(used),
        static_cast<int>(input->ne[1]), j_best, static_cast<int>(ids->nb[1] / sizeof(std::int32_t)),
        static_cast<int>(input->nb[2] / input->nb[1]), broadcast, nullptr, 0, 0, 0, GGML_TYPE_F32,
        stream);
    CUDA_CHECK(cudaGetLastError());
    const auto dst_slots = static_cast<std::int64_t>(first->nb[2] / first->nb[1]);
    const bool remapped_dst = glu == nullptr && dst_slots > used;
    if (remapped_dst) {
      constexpr unsigned kRemapThreads = 256U;
      const auto remap_blocks = static_cast<unsigned>(
          (static_cast<std::uint64_t>(rows) + kRemapThreads - 1U) / kRemapThreads);
      RemapIdsDstKernel<<<remap_blocks, kRemapThreads, 0, stream>>>(
          ids_dst.get(), static_cast<int>(rows), static_cast<int>(used),
          static_cast<int>(dst_slots));
      CUDA_CHECK(cudaGetLastError());
    }
    const auto bytes =
        prequantized != nullptr
            ? std::size_t{0}
            : ((static_cast<std::size_t>(rows * padded) * y_block / y_values) + src1_padding);
    ggml_cuda_pool_alloc<char> quantized(context.pool(), bytes);
    ggml_cuda_pool_alloc<float> src1_scale(context.pool());
    if (row_scales && prequantized == nullptr) {
      src1_scale.alloc(static_cast<std::size_t>(rows + j_best));
    }
    const auto* x = static_cast<const float*>(input->data);
    const auto s11 = static_cast<std::int64_t>(input->nb[1] / sizeof(float));
    const auto s12 = static_cast<std::int64_t>(input->nb[2] / sizeof(float));
    const auto s13 = static_cast<std::int64_t>(input->nb[3] / sizeof(float));
    const auto sy2 =
        native_fp4 ? input->ne[1] * padded * static_cast<std::int64_t>(sizeof(block_fp4_mmq)) /
                         (QK_FP4_MMQ * static_cast<std::int64_t>(sizeof(int)))
                   : input->ne[1] * padded * static_cast<std::int64_t>(sizeof(block_q8_1)) /
                         (QK8_1 * static_cast<std::int64_t>(sizeof(int)));
    const auto sy3 = tokens * sy2;
    const int cc = ggml_cuda_info().devices[context.device].cc;
    // Decide the exact dispatch path (fused gate+up INT8 MMA vs per-output
    // loop) before quantizing so Q2_K D2S6 vs D4 always matches the consumer.
    mmq_args fused_args{};
    bool run_fused_gu = false;
    if (glu != nullptr && second != nullptr && IsMulMatIdQPairGluQ8Type(type) &&
        ggml_cuda_mmq_llmp_column_group_override == 0 &&
        (type != GGML_TYPE_Q2_K || allow_q2k_int8_mma)) {
      const ggml_tensor* w_up = first->src[0];
      const ggml_tensor* w_gate = second->src[0];
      const ggml_glu_op glu_op = ggml_get_glu_op(glu);
      if (w_up->nb[1] == w_gate->nb[1] && w_up->nb[2] == w_gate->nb[2] &&
          (glu_op == GGML_GLU_OP_SWIGLU || glu_op == GGML_GLU_OP_SWIGLU_CLAMP)) {
        const auto ts = static_cast<std::int64_t>(ggml_type_size(type));
        fused_args = {static_cast<const char*>(w_up->data),
                      type,
                      reinterpret_cast<const int*>(prequantized != nullptr ? prequantized->data
                                                                           : quantized.get()),
                      ids_dst.get(),
                      tile_spec.get(),
                      static_cast<float*>(glu->data),
                      glu->type,
                      row_scales ? src1_scale.ptr : nullptr,
                      w_up->ne[0],
                      w_up->ne[1],
                      rows,
                      static_cast<std::int64_t>(w_up->nb[1]) / ts,
                      rows,
                      static_cast<std::int64_t>(glu->nb[1] / sizeof(float)),
                      w_up->ne[2],
                      1,
                      static_cast<std::int64_t>(w_up->nb[2]) / ts,
                      sy2,
                      static_cast<std::int64_t>(glu->nb[2] / sizeof(float)),
                      w_up->ne[3],
                      input->ne[3],
                      static_cast<std::int64_t>(w_up->nb[3]) / ts,
                      sy3,
                      static_cast<std::int64_t>(glu->nb[3] / sizeof(float)),
                      ntj,
                      j_best,
                      {}};
        fused_args.fusion.gate = w_gate->data;
        fused_args.fusion.glu_op = glu_op;
        fused_args.fusion.glu_limit = MulMatIdQPairGluLimit(glu);
        if (glu_q8) {
          fused_args.q8_dst = glu->data;
          fused_args.q8_dst_layout =
              (glu_q8_layout == PairGluQ8Layout::kD2S6) ? MMQ_Q8_1_DS_LAYOUT_D2S6
              : (glu_q8_layout == PairGluQ8Layout::kD4) ? MMQ_Q8_1_DS_LAYOUT_D4
                                                        : MMQ_Q8_1_DS_LAYOUT_DS4;
        }
        run_fused_gu = CanUseQ4KQ80Int8Mma(cc, fused_args);
      }
    }
    const std::array<ggml_tensor*, 2> order = glu != nullptr
                                                  ? std::array<ggml_tensor*, 2>{second, first}
                                                  : std::array<ggml_tensor*, 2>{first, second};
    std::array<mmq_args, 2> order_args{};
    bool order_use_q2k_mma = allow_q2k_int8_mma && type == GGML_TYPE_Q2_K &&
                             ggml_cuda_mmq_llmp_column_group_override == 0;
    bool any_dst_bf16 = false;
    if (!run_fused_gu) {
      for (std::size_t oi = 0; oi < order.size(); ++oi) {
        ggml_tensor* output = order[oi];
        if (output == nullptr) {
          continue;
        }
        const bool activation = glu != nullptr && output == first;
        const bool dst_bf16 = !activation && output->type == GGML_TYPE_BF16;
        if (dst_bf16) {
          any_dst_bf16 = true;
        }
        const std::size_t dst_elem = dst_bf16 ? sizeof(ggml_bf16_t) : sizeof(float);
        float* const destination = static_cast<float*>(activation ? glu->data : output->data);
        const ggml_tensor* w = output->src[0];
        const auto ts = static_cast<std::int64_t>(ggml_type_size(type));
        order_args[oi] = {static_cast<const char*>(w->data),
                          type,
                          reinterpret_cast<const int*>(prequantized != nullptr ? prequantized->data
                                                                               : quantized.get()),
                          ids_dst.get(),
                          tile_spec.get(),
                          destination,
                          dst_bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F32,
                          row_scales ? src1_scale.ptr : nullptr,
                          w->ne[0],
                          w->ne[1],
                          rows,
                          static_cast<std::int64_t>(w->nb[1]) / ts,
                          rows,
                          static_cast<std::int64_t>(output->nb[1] / dst_elem),
                          w->ne[2],
                          1,
                          static_cast<std::int64_t>(w->nb[2]) / ts,
                          sy2,
                          static_cast<std::int64_t>(output->nb[2] / dst_elem),
                          w->ne[3],
                          input->ne[3],
                          static_cast<std::int64_t>(w->nb[3]) / ts,
                          sy3,
                          static_cast<std::int64_t>(output->nb[3] / dst_elem),
                          ntj,
                          j_best,
                          {}};
        if (order_use_q2k_mma && !dst_bf16 && !CanUseQ4KQ80Int8Mma(cc, order_args[oi])) {
          order_use_q2k_mma = false;
        }
      }
    }
    if (prequantized != nullptr) {
      // The pair's activation write-back already holds this input at
      // the same sorted columns (the same maps of the same routes).
    } else if (native_fp4) {
      static constexpr std::size_t kAlignFloat8 = 32;
      const bool use_aligned_float8 = ggml_cuda_is_aligned(input, kAlignFloat8);
      if (broadcast) {
        quantize_scatter_mmq_fp4_cuda(x, GGML_TYPE_F32, ids_src.get(), quantized.get(),
                                      src1_scale.ptr, type, use_aligned_float8, input->ne[0], s12,
                                      padded, tokens, rows, static_cast<int>(used), stream);
      } else {
        quantize_mmq_fp4_cuda(x, GGML_TYPE_F32, ids_src.get(), quantized.get(), src1_scale.ptr,
                              type, use_aligned_float8, input->ne[0], s11, s12, s13, padded, rows,
                              1, 1, stream);
      }
    } else if (precision == GGML_PREC_F8) {
      if (broadcast) {
        quantize_scatter_mmq_mxfp8_cuda(x, ids_src.get(), quantized.get(), input->ne[0], s12,
                                        padded, tokens, rows, static_cast<int>(used), stream);
      } else {
        quantize_mmq_mxfp8_cuda(x, ids_src.get(), quantized.get(), input->ne[0], s11, s12, s13,
                                padded, rows, 1, 1, stream);
      }
    } else {
      const bool d2s6 = run_fused_gu
                            ? (type == GGML_TYPE_Q2_K)
                            : (order_use_q2k_mma || (type == GGML_TYPE_Q2_K && any_dst_bf16));
      if (broadcast) {
        quantize_scatter_mmq_q8_1_cuda(x, GGML_TYPE_F32, ids_src.get(), quantized.get(), type,
                                       input->ne[0], s12, padded, tokens, rows,
                                       static_cast<int>(used), stream, d2s6);
      } else {
        quantize_mmq_q8_1_cuda(x, GGML_TYPE_F32, ids_src.get(), quantized.get(), type, input->ne[0],
                               s11, s12, s13, padded, rows, 1, 1, stream, d2s6);
      }
    }
    CUDA_CHECK(cudaGetLastError());
    // Single-launch fused gate+up+SwiGLU(+Q8_1_MMQ) on the INT8 MMA path:
    // eliminates the intermediate F32 gate DRAM write+read and reads the
    // quantized Q8_1 input activations once instead of twice.
    if (run_fused_gu) {
      CUDA_CHECK(LaunchQ4KQ80Int8Mma(fused_args, stream));
      return;
    }
    // With the activation write-back, gate (second) is written first and
    // the up product (first) stores swiglu_clamp(gate, up) into `glu`.
    for (std::size_t oi = 0; oi < order.size(); ++oi) {
      ggml_tensor* output = order[oi];
      if (output == nullptr) {
        continue;
      }
      const bool activation = glu != nullptr && output == first;
      const bool dst_bf16 = !activation && output->type == GGML_TYPE_BF16;
      const mmq_args& args = order_args[oi];
      const int dst_used_arg = remapped_dst ? 0 : static_cast<int>(used);
      if (dst_bf16) {
        CUDA_CHECK(LaunchQ4KQ80Int8Mma(args, stream, /*dst_bf16=*/true, dst_used_arg));
      } else if (type == GGML_TYPE_IQ2_XXS && relu2_q8 != nullptr) {
        CUDA_CHECK(LaunchIq2CompactRelu2Q8(context, args, relu2_q8->data, stream));
      } else if (type == GGML_TYPE_MXFP4 && precision == GGML_PREC_F8 && relu2_q8 != nullptr) {
        if (!CanUseMxfp4Mxfp8Mma(cc, args) || args.nrows_x % 128 != 0) {
          CUDA_CHECK(cudaErrorInvalidValue);
        }
        const float clamp_scale =
            LlmpOpOf(relu2_q8) == LlmpOp::kClampedRelu2 ? LlmpOpFloat(relu2_q8, 0) : 0.0f;
        CUDA_CHECK(LaunchMxfp4Mxfp8MmaRelu2Q8(args, clamp_scale, relu2_q8->data, stream));
      } else if (IsMulMatIdQPairGluQ8Type(type) && activation) {
        CUDA_CHECK(LaunchIq2PairGluUp(context, args, static_cast<const float*>(second->data),
                                      ggml_get_glu_op(glu), MulMatIdQPairGluLimit(glu),
                                      glu_q8 ? glu->data : nullptr, static_cast<int>(glu_q8_layout),
                                      stream, order_use_q2k_mma));
      } else if (type == GGML_TYPE_MXFP4 && precision == GGML_PREC_F8 && activation) {
        if (CanUseMxfp4Mxfp8Mma(cc, args) && (!glu_q8 || args.nrows_x % 128 == 0)) {
          CUDA_CHECK(LaunchMxfp4Mxfp8MmaGlu(args, static_cast<const float*>(second->data),
                                            ggml_get_glu_op(glu), MulMatIdQPairGluLimit(glu),
                                            glu_q8 ? glu->data : nullptr, stream));
        } else {
          CUDA_CHECK(LaunchMxfp4PairGluUp(context, args, static_cast<const float*>(second->data),
                                          ggml_get_glu_op(glu), MulMatIdQPairGluLimit(glu),
                                          glu_q8 ? glu->data : nullptr, stream));
        }
      } else if (type == GGML_TYPE_IQ2_XXS && iq2_occ2 && j_best == 64) {
        CUDA_CHECK(ggml_cuda_mul_mat_iq2_occ2_pair_product(context, args, stream));
      } else {
        MmqCase(type, precision, context, args, stream, dst_used_arg, order_use_q2k_mma);
      }
    }
  });
}

}  // namespace

std::expected<void, KernelFailure> MulMatIdQPair(LaunchContext& launch, ggml_tensor* first,
                                                 ggml_tensor* second, bool compact_experts) {
  return RunExpertProducts(launch, first, second, compact_experts);
}

std::expected<void, KernelFailure> MulMatIdQPairGlu(LaunchContext& launch, ggml_tensor* up,
                                                    ggml_tensor* gate, ggml_tensor* glu) {
  if (auto checked = CheckMulMatIdQPairGlu(up, gate, glu); !checked) {
    return checked;
  }
  return RunExpertProducts(launch, up, gate, /*compact_experts=*/true, glu);
}

bool MulMatIdQPairGluSupported(const LaunchContext& launch, const ggml_tensor* up,
                               const ggml_tensor* gate) {
  return GluPair(launch, up, gate, /*compact_experts=*/true);
}

std::expected<void, KernelFailure> MulMatIdQCompact(LaunchContext& launch, ggml_tensor* node) {
  return RunExpertProducts(launch, node, nullptr, true);
}

std::expected<std::uint64_t, KernelFailure> PlanMulMatQPairDense(const LaunchContext& launch,
                                                                 const ggml_tensor* a,
                                                                 const ggml_tensor* b) {
  if (auto checked = CheckMulMatQPairDense(a, b); !checked) {
    return std::unexpected(checked.error());
  }
  auto pa = PlanMulMatQ(launch, a);
  if (!pa) {
    return std::unexpected(pa.error());
  }
  auto pb = PlanMulMatQ(launch, b);
  if (!pb) {
    return std::unexpected(pb.error());
  }
  // One activation buffer and each product's stream-k fixup, generously.
  return *pa + *pb;
}

std::expected<void, KernelFailure> MulMatQPairDense(LaunchContext& launch, ggml_tensor* a,
                                                    ggml_tensor* b) {
  auto scratch = PlanMulMatQPairDense(launch, a, b);
  if (!scratch) {
    return std::unexpected(scratch.error());
  }
  // ggml_cuda_mul_mat_q's tile width (J_best) for the shared activation's
  // columns and the padding it sizes; both products have one type and precision.
  const ggml_prec precision = PackingPrecision(a, Device(launch).cc);
  const auto chosen =
      ChosenTile(launch, a->src[0]->type, precision, a->src[0]->ne[1], a->src[1]->ne[1]);
  if (!chosen) return std::unexpected(chosen.error());
  const int j_best = chosen->J;
  const auto src1_padding = static_cast<std::size_t>(Src1Padding(*chosen));
  return launch.Run(base::Bytes(*scratch), [a, b, precision, j_best,
                                            src1_padding](ggml_backend_cuda_context& context) {
    // ggml_cuda_mul_mat_q's dense branch (mmq.cu), quantizing the shared
    // activation once for both products of the one type (whose rows are
    // whole 128-row tiles: no fallback configuration).
    const ggml_tensor* src1 = a->src[1];
    const ggml_type type = a->src[0]->type;
    const bool native_fp4 = precision == GGML_PREC_Q4;
    const bool row_scales = native_fp4 && type == GGML_TYPE_NVFP4;
    const std::size_t y_block = native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const auto y_values = static_cast<std::size_t>(native_fp4 ? QK_FP4_MMQ : QK8_1_MMQ);
    cudaStream_t stream = context.stream();
    const std::int64_t ne10 = src1->ne[0];
    const std::int64_t ne11 = src1->ne[1];
    const std::int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const auto nbytes =
        (static_cast<std::size_t>(ne11 * ne10_padded) * y_block / y_values) + src1_padding;
    ggml_cuda_pool_alloc<char> quantized(context.pool(), nbytes);
    ggml_cuda_pool_alloc<float> src1_scale(context.pool());
    if (row_scales) {
      src1_scale.alloc(static_cast<std::size_t>(ne11 + j_best));
    }
    const auto s11 = static_cast<std::int64_t>(src1->nb[1] / sizeof(float));
    const auto s12 = static_cast<std::int64_t>(src1->nb[2] / sizeof(float));
    const auto s13 = static_cast<std::int64_t>(src1->nb[3] / sizeof(float));
    const auto* x = static_cast<const float*>(src1->data);
    const std::int64_t y12 =
        native_fp4 ? ne11 * ne10_padded * static_cast<std::int64_t>(sizeof(block_fp4_mmq)) /
                         (QK_FP4_MMQ * static_cast<std::int64_t>(sizeof(int)))
                   : ne11 * ne10_padded * static_cast<std::int64_t>(sizeof(block_q8_1)) /
                         (QK8_1 * static_cast<std::int64_t>(sizeof(int)));
    const std::array<ggml_tensor*, 2> pair_nodes{a, b};
    std::array<mmq_args, 2> pair_args{};
    const int cc = ggml_cuda_info().devices[context.device].cc;
    bool pair_use_q2k_mma = type == GGML_TYPE_Q2_K && ggml_cuda_mmq_llmp_column_group_override == 0;
    for (std::size_t pi = 0; pi < pair_nodes.size(); ++pi) {
      ggml_tensor* node = pair_nodes[pi];
      const ggml_tensor* src0 = node->src[0];
      const auto ts0 = static_cast<std::int64_t>(ggml_type_size(src0->type));
      pair_args[pi] = {static_cast<const char*>(src0->data),
                       src0->type,
                       reinterpret_cast<const int*>(quantized.get()),
                       nullptr,
                       nullptr,
                       static_cast<float*>(node->data),
                       node->type,
                       row_scales ? src1_scale.ptr : nullptr,
                       src0->ne[0],
                       src0->ne[1],
                       node->ne[1],
                       static_cast<std::int64_t>(src0->nb[1]) / ts0,
                       ne11,
                       static_cast<std::int64_t>(node->nb[1] / sizeof(float)),
                       src0->ne[2],
                       1,
                       static_cast<std::int64_t>(src0->nb[2]) / ts0,
                       y12,
                       static_cast<std::int64_t>(node->nb[2] / sizeof(float)),
                       src0->ne[3],
                       1,
                       static_cast<std::int64_t>(src0->nb[3]) / ts0,
                       y12,
                       static_cast<std::int64_t>(node->nb[3] / sizeof(float)),
                       (node->ne[1] + j_best - 1) / j_best,
                       j_best};
      if (pair_use_q2k_mma && !CanUseQ4KQ80Int8Mma(cc, pair_args[pi])) {
        pair_use_q2k_mma = false;
      }
    }
    if (native_fp4) {
      static constexpr std::size_t kAlignFloat8 = 32;
      const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, kAlignFloat8);
      quantize_mmq_fp4_cuda(x, GGML_TYPE_F32, nullptr, quantized.get(), src1_scale.ptr, type,
                            use_aligned_float8, ne10, s11, s12, s13, ne10_padded, ne11, 1, 1,
                            stream);
    } else if (precision == GGML_PREC_F8) {
      quantize_mmq_mxfp8_cuda(x, nullptr, quantized.get(), ne10, s11, s12, s13, ne10_padded, ne11,
                              1, 1, stream);
    } else {
      quantize_mmq_q8_1_cuda(x, GGML_TYPE_F32, nullptr, quantized.get(), type, ne10, s11, s12, s13,
                             ne10_padded, ne11, 1, 1, stream, pair_use_q2k_mma);
    }
    CUDA_CHECK(cudaGetLastError());
    for (std::size_t pi = 0; pi < pair_nodes.size(); ++pi) {
      MmqCase(type, precision, context, pair_args[pi], stream, 0, pair_use_q2k_mma);
    }
  });
}

std::expected<void, KernelFailure> MulMatIdQPairGluQ8(LaunchContext& launch, ggml_tensor* up,
                                                      ggml_tensor* gate, ggml_tensor* glu,
                                                      PairGluQ8Layout layout) {
  if (auto checked = CheckMulMatIdQPairGlu(up, gate, glu); !checked) {
    return checked;
  }
  // Each sorted column's Q8_1 blocks (one per 128 values) and the down
  // product's J guard (at most 128 columns) within the F32 activation's
  // bytes: the chunk's own columns, not a full 4,096-token chunk's.
  const auto columns = static_cast<std::size_t>(glu->ne[1] * glu->ne[2]);
  const auto blocks = static_cast<std::size_t>(glu->ne[0] / QK8_1_MMQ);
  if (ggml_nbytes(glu) < ((columns * blocks) + 128) * sizeof(block_q8_1_mmq)) {
    return Rejected("the pair activation cannot hold its quantized form");
  }
  return RunExpertProducts(launch, up, gate, /*compact_experts=*/true, glu, true, layout);
}

bool MulMatIdQCompactRelu2Q8Supported(const LaunchContext& launch, const ggml_tensor* up) {
  if (!IsMulMatIdQCompactRelu2(up)) return false;
  const int cc = Device(launch).cc;
  if (up->src[0]->type == GGML_TYPE_MXFP4) {
    return ggml_cuda_mmq_llmp_column_group_override == 0 &&
           PackingPrecision(up, cc) == GGML_PREC_F8 && Mxfp4Mxfp8ImageAvailable(up, cc) &&
           (up->src[0]->data == nullptr ||
            (reinterpret_cast<std::uintptr_t>(up->src[0]->data) & 15U) == 0);
  }
  return cc >= GGML_CUDA_CC_AMPERE;
}

std::expected<void, KernelFailure> MulMatIdQCompactRelu2Q8(LaunchContext& launch, ggml_tensor* up,
                                                           ggml_tensor* act) {
  if (auto checked = CheckMulMatIdQCompactRelu2(up, act); !checked) {
    return checked;
  }
  const auto columns = static_cast<std::size_t>(act->ne[1] * act->ne[2]);
  const auto blocks = static_cast<std::size_t>(act->ne[0] / QK8_1_MMQ);
  if (ggml_nbytes(act) < ((columns * blocks) + 128) * sizeof(block_q8_1_mmq)) {
    return Rejected("the relu2 activation cannot hold its quantized form");
  }
  return RunExpertProducts(launch, up, nullptr, /*compact_experts=*/true, nullptr, false,
                           PairGluQ8Layout::kD4, nullptr, act);
}

bool MulMatQ2kPrequantD2s6Fits(const LaunchContext& launch, const ggml_tensor* down) {
  if (down == nullptr || down->src[0] == nullptr || down->src[0]->type != GGML_TYPE_Q2_K) {
    return true;
  }
  const int cc = Device(launch).cc;
  if (!turing_mma_available(cc)) {
    return true;  // pre-Turing upstream Q2_K MMQ reads D2S6
  }
  if (ggml_cuda_mmq_llmp_column_group_override != 0) {
    return false;
  }
  const ggml_tensor* w = down->src[0];
  const ggml_tensor* x = down->src[1];
  if (x == nullptr) {
    return false;
  }
  const bool has_ids = down->op == GGML_OP_MUL_MAT_ID;
  mmq_args probe{};
  probe.x =
      w->data != nullptr ? static_cast<const char*>(w->data) : reinterpret_cast<const char*>(16);
  probe.type_x = GGML_TYPE_Q2_K;
  probe.y =
      x->data != nullptr ? reinterpret_cast<const int*>(x->data) : reinterpret_cast<const int*>(16);
  probe.ncols_x = w->ne[0];
  probe.nrows_x = w->ne[1];
  probe.nchannels_x = w->ne[2];
  probe.nchannels_y = 1;
  probe.nsamples_x = w->ne[3];
  probe.nsamples_y = 1;
  if (has_ids) {
    const ggml_tensor* ids = down->src[2];
    if (ids == nullptr) {
      return false;
    }
    const std::int64_t rows = x->ne[2] * ids->ne[0];
    const auto chosen = ChosenTile(launch, GGML_TYPE_Q2_K, GGML_PREC_Q8, w->ne[1],
                                   ExpertColumnsOpt(rows, w->ne[2], GGML_TYPE_Q2_K, GGML_PREC_Q8));
    if (!chosen) {
      return false;
    }
    int j_best = chosen->J;
    if (down->type == GGML_TYPE_BF16 && j_best < 32) {
      auto fixed = FixedTile(launch, GGML_TYPE_Q2_K, GGML_PREC_Q8, w->ne[1], 32);
      if (!fixed) {
        return false;
      }
      j_best = fixed->J;
    }
    probe.ids_dst = reinterpret_cast<const std::int32_t*>(16);
    probe.tile_spec = reinterpret_cast<const ggml_cuda_mm_id_tile_spec*>(16);
    probe.ncols_dst = rows;
    probe.ncols_y = rows;
    probe.ntj = ExpertTileEntries(rows, w->ne[2], j_best);
    probe.J_best = j_best;
  } else {
    const auto chosen = ChosenTile(launch, GGML_TYPE_Q2_K, GGML_PREC_Q8, w->ne[1], x->ne[1]);
    if (!chosen) {
      return false;
    }
    probe.ncols_dst = down->ne[1];
    probe.ncols_y = x->ne[1];
    probe.ntj = (down->ne[1] + chosen->J - 1) / chosen->J;
    probe.J_best = chosen->J;
  }
  return CanUseQ4KQ80Int8Mma(cc, probe, down->type == GGML_TYPE_BF16);
}

std::expected<void, KernelFailure> MulMatIdQCompactPrequant(LaunchContext& launch,
                                                            ggml_tensor* down) {
  if (auto checked = CheckMulMatIdQCompactPrequant(down); !checked) {
    return checked;
  }
  const bool mxfp4_f8 = down->src[0]->type == GGML_TYPE_MXFP4 &&
                        PackingPrecision(down, Device(launch).cc) == GGML_PREC_F8;
  bool allow_q2k_int8_mma = true;
  if (!mxfp4_f8) {
    const bool is_relu2 =
        down->src[1]->op == GGML_OP_CUSTOM && (LlmpOpOf(down->src[1]) == LlmpOp::kRelu2 ||
                                               LlmpOpOf(down->src[1]) == LlmpOp::kClampedRelu2);
    if (down->src[0]->type == GGML_TYPE_Q2_K) {
      if (is_relu2) {
        if (!turing_mma_available(Device(launch).cc)) {
          return Rejected("the prequantized D4 relu2 input does not match pre-Turing Q2_K MMQ");
        }
        allow_q2k_int8_mma = false;
      } else {
        allow_q2k_int8_mma = MulMatQ2kPrequantD2s6Fits(launch, down);
      }
    }
    const auto q8_layout = [&](ggml_type t, int cc) -> mmq_q8_1_ds_layout {
      switch (t) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ1_S:
          return MMQ_Q8_1_DS_LAYOUT_DS4;
        case GGML_TYPE_Q2_K:
          return turing_mma_available(cc) ? MMQ_Q8_1_DS_LAYOUT_D4 : MMQ_Q8_1_DS_LAYOUT_D2S6;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
          return MMQ_Q8_1_DS_LAYOUT_D4;
        default:
          return MMQ_Q8_1_DS_LAYOUT_D4;
      }
    };
    const mmq_q8_1_ds_layout down_layout = q8_layout(down->src[0]->type, Device(launch).cc);
    if (is_relu2) {
      if (down_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        return Rejected("the prequantized down input layout does not match the down weight type");
      }
    } else if (down_layout != MMQ_Q8_1_DS_LAYOUT_D2S6 && down_layout != MMQ_Q8_1_DS_LAYOUT_D4 &&
               down_layout != MMQ_Q8_1_DS_LAYOUT_DS4) {
      return Rejected("the prequantized down input layout does not match the down weight type");
    }
  }
  return RunExpertProducts(launch, down, nullptr, true, nullptr, false, PairGluQ8Layout::kD2S6,
                           down->src[1], nullptr, allow_q2k_int8_mma);
}

}  // namespace llmp::kernels::ggml
