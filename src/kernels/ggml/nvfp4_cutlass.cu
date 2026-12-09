// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-FileCopyrightText: Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0

// The dense NVFP4 W4A4 GEMM (nvfp4_cutlass.h): CUTLASS 4.8.1's SM120
// block-scaled tensor-op GEMM (the kernel CUTLASS's example 79a builds,
// both operands NVFP4), for sm_121a, with a per-row alpha (the activations'
// row scales times the weight's tensor scale) applied in the epilogue
// (PerRowLinCombPerRowBiasEltAct, no bias, identity) and an F32 output. The
// CUTLASS kernel collective configuration adapts NVIDIA CUTLASS 4.7.1
// example 79a under BSD-3-Clause (LICENSES/BSD-3-Clause.txt, NOTICE). The
// tile (128 x 128 x 256, ping-pong) is the routed experts' grouped GEMM's
// (moe_cutlass.cu).

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "kernels/device/cuda_smem_cache.cuh"
#include "kernels/ggml/nvfp4_cutlass.h"

namespace llmp::kernels::ggml::nvfp4 {

#if defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED) || defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED)

namespace {

using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementD = float;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutD = cutlass::layout::RowMajor;
using Tile = cute::Shape<cute::_128, cute::_128, cute::_256>;
using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
constexpr int kAlignAB = 32;  // FP4 elements: 16 bytes
constexpr int kAlignD = 4;    // F32 elements: 16 bytes

using Fusion =
    cutlass::epilogue::fusion::PerRowLinCombPerRowBiasEltAct<cutlass::epilogue::thread::Identity,
                                                             ElementD, float, float, float, float>;
using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, Tile, Cluster,
    cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, LayoutD, kAlignD, ElementD,
    LayoutD, kAlignD, cutlass::epilogue::collective::EpilogueScheduleAuto, Fusion>::CollectiveOp;
using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, ElementA, LayoutA, kAlignAB,
    ElementB, LayoutB, kAlignAB, float, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
        sizeof(typename Epilogue::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong>::CollectiveOp;
using Kernel =
    cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Mainloop, Epilogue, void>;
using Op = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
using ScaleConfig = typename Kernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
using ElementSF = typename Kernel::CollectiveMainloop::ElementSF;

// The rows past which the tiles are swizzled in groups along N, so that a
// wave's tiles share A and B rows in L2 (as the MXFP8 GEMM's).
constexpr int kSwizzleRows = 4096;
constexpr int kSwizzle = 8;

typename Op::Arguments ArgumentsOf(const Gemm& gemm, int sms, int device) {
  const int m = gemm.m;
  const int n = gemm.n;
  const int k = gemm.k;
  typename Op::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k, 1},
      {static_cast<const typename Op::ElementA*>(gemm.a),
       cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, {m, k, 1}),
       static_cast<const typename Op::ElementB*>(gemm.b),
       cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, {n, k, 1}),
       static_cast<const ElementSF*>(gemm.a_scales),
       ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(m, n, k, 1)),
       static_cast<const ElementSF*>(gemm.b_scales),
       ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(m, n, k, 1))},
      {{},
       nullptr,
       cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, {m, n, 1}),
       gemm.d,
       cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, {m, n, 1})}};
  auto& fusion = arguments.epilogue.thread;
  fusion.alpha_ptr = gemm.alpha;
  fusion.dAlpha = {bool(1), cute::_0{}, 0};  // a vector over m
  fusion.beta = 0.0f;
  arguments.hw_info.device_id = device;
  arguments.hw_info.sm_count = sms;
  if (m >= kSwizzleRows) {
    arguments.scheduler.max_swizzle_size = kSwizzle;
    arguments.scheduler.raster_order = cutlass::gemm::kernel::detail::RasterOrderOptions::AlongN;
  }
  return arguments;
}

}  // namespace

bool Available() { return true; }

std::size_t Scratch(const Gemm& gemm, int sms, int device) {
  const std::size_t bytes = Op::get_workspace_size(ArgumentsOf(gemm, sms, device));
  return (bytes + 255) / 256 * 256;
}

int Run(const Gemm& gemm, int sms, void* stream, int device) {
  auto* cuda_stream = static_cast<cudaStream_t>(stream);
  const auto arguments = ArgumentsOf(gemm, sms, device);
  cutlass::Status status = Op::can_implement(arguments);
  if (status != cutlass::Status::kSuccess) {
    return static_cast<int>(status) + 1;
  }
  // initialize_workspace() may queue workspace setup and run() queues the
  // kernel; either failing leaves queued work undetermined, so it is reported
  // negative.
  using GemmKernel = typename Op::GemmKernel;
  status = GemmKernel::initialize_workspace(arguments, gemm.scratch, cuda_stream, nullptr);
  if (status == cutlass::Status::kSuccess) {
    auto params = GemmKernel::to_underlying_arguments(arguments, gemm.scratch);
    constexpr int kSmemSize = GemmKernel::SharedStorageSize;
    if constexpr (kSmemSize >= (48 << 10)) {
      static device::PerDeviceMaxSmem smem_cache;
      if (smem_cache.Ensure(device, cutlass::device_kernel<GemmKernel>, kSmemSize) != cudaSuccess) {
        (void)cudaGetLastError();
        return -(static_cast<int>(cutlass::Status::kErrorInternal) + 1);
      }
    }
    status = Op::run(params, cuda_stream);
  }
  return status == cutlass::Status::kSuccess ? 0 : -(static_cast<int>(status) + 1);
}

#else

bool Available() { return false; }
std::size_t Scratch(const Gemm& /*gemm*/, int /*sms*/, int /*device*/) { return 0; }
int Run(const Gemm& /*gemm*/, int /*sms*/, void* /*stream*/, int /*device*/) { return 1; }

#endif  // defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)

}  // namespace llmp::kernels::ggml::nvfp4
