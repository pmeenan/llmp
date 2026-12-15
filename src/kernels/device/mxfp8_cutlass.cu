// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-FileCopyrightText: Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0

// The dense and grouped MXFP8 products (mxfp8_cutlass.h): CUTLASS 4.8.1's
// SM120 block-scaled tensor-op GEMM (the kernel CUTLASS's example 79c builds,
// both operands MXFP8 E4M3, optional F32 residual), with F32, BF16, and F16
// outputs. The CUTLASS kernel collective configuration adapts NVIDIA CUTLASS
// 4.7.1 example 79c under BSD-3-Clause (LICENSES/BSD-3-Clause.txt, NOTICE).
// The tile (128 x 128 x 128, ping-pong schedule) and the tile swizzle were
// chosen by a quick A/B at Qwen3.8's shapes
// (docs/experiments/qwen38-native/README.md).

#include <cuda_runtime.h>

#include <atomic>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <system_error>
#include <type_traits>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "kernels/device/cuda_smem_cache.cuh"
#include "kernels/device/mxfp8_cutlass.h"

namespace llmp::kernels::device::mxfp8 {

#if defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED) || defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED)

namespace {

using ElementA = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
using ElementB = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutD = cutlass::layout::RowMajor;
using Tile = cute::Shape<cute::_128, cute::_128, cute::_128>;
using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
constexpr int kAlignAB = 16;  // E4M3 elements: 16 bytes

template <typename ElementD, typename ElementC = void>
struct Config {
  static constexpr int kAlignD = 128 / cutlass::sizeof_bits<ElementD>::value;
  static constexpr int kAlignC =
      std::is_same_v<ElementC, void> ? kAlignD : (128 / cutlass::sizeof_bits<ElementC>::value);
  using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, Tile, Cluster,
      cutlass::epilogue::collective::EpilogueTileAuto, float, float, ElementC, LayoutD, kAlignC,
      ElementD, LayoutD, kAlignD, cutlass::epilogue::collective::EpilogueScheduleAuto,
      cutlass::epilogue::fusion::LinearCombination<ElementD, float, ElementC, float>>::CollectiveOp;
  using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, ElementA, LayoutA, kAlignAB,
      ElementB, LayoutB, kAlignAB, float, Tile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename Epilogue::SharedStorage))>,
      cutlass::gemm::KernelTmaWarpSpecializedPingpong>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Mainloop,
                                                      Epilogue, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

// The rows past which the tiles are swizzled in groups along N, so that a
// wave's tiles share A and B rows in L2 (the A/B's wide products at 8,192
// rows).
constexpr int kSwizzleRows = 4096;
constexpr int kSwizzle = 8;

template <typename ElementD, typename ElementC = void>
typename Config<ElementD, ElementC>::Gemm::Arguments ArgumentsOf(const Gemm& gemm, int sms,
                                                                 int device) {
  using G = typename Config<ElementD, ElementC>::Gemm;
  using Kernel = typename G::GemmKernel;
  using ScaleConfig = typename Kernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  using ElementSF = typename Kernel::CollectiveMainloop::ElementSF;
  const int m = gemm.m;
  const int n = gemm.n;
  const int k = gemm.k;
  const int ldd = gemm.ldd > 0 ? gemm.ldd : n;
  const float beta = std::is_same_v<ElementC, void> ? 0.0f : 1.0f;
  typename G::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k, 1},
      {static_cast<const typename G::ElementA*>(gemm.a),
       cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, {m, k, 1}),
       static_cast<const typename G::ElementB*>(gemm.b),
       cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, {n, k, 1}),
       static_cast<const ElementSF*>(gemm.a_scales),
       ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(m, n, k, 1)),
       static_cast<const ElementSF*>(gemm.b_scales),
       ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(m, n, k, 1))},
      {{1.0f, beta},
       static_cast<const ElementC*>(gemm.c),
       cutlass::make_cute_packed_stride(typename Kernel::StrideC{}, {m, ldd, 1}),
       static_cast<ElementD*>(gemm.d),
       cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, {m, ldd, 1})}};
  arguments.hw_info.device_id = device;
  arguments.hw_info.sm_count = sms;
  if (m > kSwizzleRows) {
    arguments.scheduler.max_swizzle_size = kSwizzle;
    arguments.scheduler.raster_order = cutlass::gemm::kernel::detail::RasterOrderOptions::AlongN;
  }
  return arguments;
}

template <typename ElementD, typename ElementC = void>
std::size_t ScratchOf(const Gemm& gemm, int sms, int device) {
  using G = typename Config<ElementD, ElementC>::Gemm;
  return G::get_workspace_size(ArgumentsOf<ElementD, ElementC>(gemm, sms, device));
}

template <typename ElementD, typename ElementC = void>
int RunOf(const Gemm& gemm, int sms, cudaStream_t stream, int device) {
  using G = typename Config<ElementD, ElementC>::Gemm;
  using GemmKernel = typename G::GemmKernel;
  const auto arguments = ArgumentsOf<ElementD, ElementC>(gemm, sms, device);
  cutlass::Status status = G::can_implement(arguments);
  if (status != cutlass::Status::kSuccess) {
    return static_cast<int>(status) + 1;
  }
  // initialize_workspace() may queue workspace setup and run() queues the
  // kernel; either failing leaves queued work undetermined (and CUTLASS has
  // read and cleared the runtime's launch error), so it is reported negative.
  status = GemmKernel::initialize_workspace(arguments, gemm.scratch, stream, nullptr);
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
    status = G::run(params, stream);
  }
  return status == cutlass::Status::kSuccess ? 0 : -(static_cast<int>(status) + 1);
}

using GroupProblemShape = cutlass::gemm::GroupProblemShape<cute::Shape<int, int, int>>;
using GroupElementD = float;
constexpr int kGroupAlignD = 4;  // F32 elements: 16 bytes
using GroupEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, Tile, Cluster,
    cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, LayoutD*, kGroupAlignD,
    GroupElementD, LayoutD*, kGroupAlignD, cutlass::epilogue::collective::EpilogueScheduleAuto,
    cutlass::epilogue::fusion::LinearCombination<GroupElementD, float, void, float>>::CollectiveOp;
using GroupMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, ElementA, LayoutA*, kAlignAB,
    ElementB, LayoutB*, kAlignAB, float, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
        sizeof(typename GroupEpilogue::SharedStorage))>,
    cutlass::gemm::KernelPtrArrayTmaWarpSpecializedPingpong>::CollectiveOp;
using GroupKernel =
    cutlass::gemm::kernel::GemmUniversal<GroupProblemShape, GroupMainloop, GroupEpilogue>;
using GroupGemmOp = cutlass::gemm::device::GemmUniversalAdapter<GroupKernel>;

using GroupStrideA = typename GroupKernel::InternalStrideA;
using GroupStrideB = typename GroupKernel::InternalStrideB;
using GroupStrideD = typename GroupKernel::InternalStrideD;
using GroupLayoutSFA = typename GroupKernel::CollectiveMainloop::InternalLayoutSFA;
using GroupLayoutSFB = typename GroupKernel::CollectiveMainloop::InternalLayoutSFB;
using GroupScaleConfig = typename GroupKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
using GroupElementSF = typename GroupKernel::CollectiveMainloop::ElementSF;
using GroupShape3 = typename GroupProblemShape::UnderlyingProblemShape;

struct GroupArrays {
  GroupShape3* shapes;
  const typename GroupGemmOp::ElementA** a;
  const typename GroupGemmOp::ElementB** b;
  const GroupElementSF** sfa;
  const GroupElementSF** sfb;
  GroupElementD** d;
  GroupStrideA* stride_a;
  GroupStrideB* stride_b;
  GroupStrideD* stride_d;
  GroupLayoutSFA* layout_sfa;
  GroupLayoutSFB* layout_sfb;
  std::size_t bytes;
};

constexpr std::size_t Round256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

GroupArrays CarveGroupArrays(std::uintptr_t base, int groups) {
  GroupArrays arrays{};
  std::size_t used = 0;
  const auto take = [&](auto*& into, std::size_t each) {
    // NOLINTNEXTLINE(performance-no-int-to-ptr): device scratch addresses
    into = reinterpret_cast<std::remove_reference_t<decltype(into)>>(base + used);
    used += Round256(each * static_cast<std::size_t>(groups));
  };
  take(arrays.shapes, sizeof(GroupShape3));
  take(arrays.a, sizeof(void*));
  take(arrays.b, sizeof(void*));
  take(arrays.sfa, sizeof(void*));
  take(arrays.sfb, sizeof(void*));
  take(arrays.d, sizeof(void*));
  take(arrays.stride_a, sizeof(GroupStrideA));
  take(arrays.stride_b, sizeof(GroupStrideB));
  take(arrays.stride_d, sizeof(GroupStrideD));
  take(arrays.layout_sfa, sizeof(GroupLayoutSFA));
  take(arrays.layout_sfb, sizeof(GroupLayoutSFB));
  arrays.bytes = used;
  return arrays;
}

__global__ void SetupMxfp8Groups(GroupArrays arrays, GroupedGemm gemm) {
  const int e = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  if (e >= gemm.groups) return;
  const int m = gemm.offsets[e + 1] - gemm.offsets[e];
  const int n = gemm.n;
  const int k = gemm.k;
  arrays.shapes[e] = GroupShape3{m, n, k};
  const auto* a = static_cast<const std::uint8_t*>(gemm.a);
  const auto* sfa = static_cast<const std::uint8_t*>(gemm.a_scales);
  const auto* b = static_cast<const std::uint8_t*>(gemm.b);
  const auto* sfb = static_cast<const std::uint8_t*>(gemm.b_scales);
  arrays.a[e] = reinterpret_cast<const typename GroupGemmOp::ElementA*>(
      a + (static_cast<std::uint64_t>(gemm.offsets[e]) * static_cast<std::uint64_t>(k)));
  arrays.sfa[e] = reinterpret_cast<const GroupElementSF*>(
      sfa + (static_cast<std::uint64_t>(gemm.sf_rows[e]) * static_cast<std::uint64_t>(k / 32)));
  arrays.b[e] = reinterpret_cast<const typename GroupGemmOp::ElementB*>(
      b + (static_cast<std::uint64_t>(e) * gemm.b_stride));
  arrays.sfb[e] = reinterpret_cast<const GroupElementSF*>(
      sfb + (static_cast<std::uint64_t>(e) * gemm.b_scales_stride));
  arrays.d[e] = static_cast<GroupElementD*>(gemm.d) +
                (static_cast<std::uint64_t>(gemm.offsets[e]) * static_cast<std::uint64_t>(n));
  arrays.stride_a[e] = cutlass::make_cute_packed_stride(GroupStrideA{}, {m, k, 1});
  arrays.stride_b[e] = cutlass::make_cute_packed_stride(GroupStrideB{}, {n, k, 1});
  arrays.stride_d[e] = cutlass::make_cute_packed_stride(GroupStrideD{}, {m, n, 1});
  arrays.layout_sfa[e] = GroupScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(m, n, k, 1));
  arrays.layout_sfb[e] = GroupScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(m, n, k, 1));
}

typename GroupGemmOp::Arguments GroupArgumentsOf(const GroupArrays& arrays, int groups, int sms,
                                                 int device) {
  cutlass::KernelHardwareInfo hw;
  hw.device_id = device;
  hw.sm_count = sms;
  typename GroupGemmOp::Arguments arguments;
  decltype(arguments.epilogue.thread) fusion;
  fusion.alpha = 1.0f;
  fusion.beta = 0.0f;
  arguments = typename GroupGemmOp::Arguments{
      cutlass::gemm::GemmUniversalMode::kGrouped,
      {groups, arrays.shapes, nullptr},
      {arrays.a, arrays.stride_a, arrays.b, arrays.stride_b, arrays.sfa, arrays.layout_sfa,
       arrays.sfb, arrays.layout_sfb},
      {fusion, nullptr, arrays.stride_d, arrays.d, arrays.stride_d},
      hw};
  return arguments;
}

#ifndef LLMP_DEVICE_MXFP8_CUDA_ARCHITECTURES
#define LLMP_DEVICE_MXFP8_CUDA_ARCHITECTURES ""
#endif

bool ArchListSatisfies(std::string_view list, std::uint32_t arch) {
  std::size_t at = 0;
  while (at < list.size()) {
    const std::size_t comma = list.find(',', at);
    const std::size_t end_pos = comma == std::string_view::npos ? list.size() : comma;
    const std::string_view entry = list.substr(at, end_pos - at);
    std::uint32_t compiled_arch = 0;
    const auto [end, error] =
        std::from_chars(entry.data(), entry.data() + entry.size(), compiled_arch);
    if (error == std::errc{} && compiled_arch != 0U) {
      const bool specific = end != entry.data() + entry.size() && *end == 'a';
      const bool is_virtual = entry.ends_with("-virtual");
      const bool matches =
          is_virtual ? (!specific && arch >= compiled_arch)
                     : (specific ? arch == compiled_arch
                                 : (arch / 10U == compiled_arch / 10U && arch >= compiled_arch));
      if (matches) return true;
    }
    if (comma == std::string_view::npos) break;
    at = comma + 1;
  }
  return false;
}

template <typename KernelT>
bool KernelImageAvailable() {
  if (std::string_view(LLMP_DEVICE_MXFP8_CUDA_ARCHITECTURES).empty()) return false;
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) {
    (void)cudaGetLastError();
    return false;
  }
  const auto probe = [&]() {
    int major = 0;
    int minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    const auto arch = static_cast<std::uint32_t>((major * 10) + minor);
    if (!ArchListSatisfies(LLMP_DEVICE_MXFP8_CUDA_ARCHITECTURES, arch)) {
      return false;
    }
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, cutlass::device_kernel<KernelT>) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  };
  if (device < 64) {
    static std::atomic<int> cache[64]{};
    const int cached = cache[device].load(std::memory_order_relaxed);
    if (cached != 0) return cached > 0;
    const bool ok = probe();
    cache[device].store(ok ? 1 : -1, std::memory_order_relaxed);
    return ok;
  }
  return probe();
}

}  // namespace

bool CompiledForDevice(std::uint32_t arch) {
  return ArchListSatisfies(LLMP_DEVICE_MXFP8_CUDA_ARCHITECTURES, arch);
}

bool Available() { return KernelImageAvailable<typename Config<float>::Kernel>(); }

std::size_t Scratch(const Gemm& gemm, int sms, int device) {
  if (gemm.bf16 && gemm.f16) return 0;
  if (gemm.c != nullptr) {
    if (gemm.bf16 || gemm.f16) return 0;
    const std::size_t bytes = ScratchOf<float, float>(gemm, sms, device);
    return (bytes + 255) / 256 * 256;
  }
  std::size_t bytes = 0;
  if (gemm.bf16) {
    bytes = ScratchOf<cutlass::bfloat16_t>(gemm, sms, device);
  } else if (gemm.f16) {
    bytes = ScratchOf<cutlass::half_t>(gemm, sms, device);
  } else {
    bytes = ScratchOf<float>(gemm, sms, device);
  }
  return (bytes + 255) / 256 * 256;
}

int Run(const Gemm& gemm, int sms, void* stream, int device) {
  if (!Available()) {
    return static_cast<int>(cutlass::Status::kErrorArchMismatch) + 1;
  }
  if (gemm.bf16 && gemm.f16) {
    return static_cast<int>(cutlass::Status::kErrorInvalidProblem) + 1;
  }
  auto* cuda_stream = static_cast<cudaStream_t>(stream);
  if (gemm.c != nullptr) {
    if (gemm.bf16 || gemm.f16) {
      return static_cast<int>(cutlass::Status::kErrorInvalidProblem) + 1;
    }
    return RunOf<float, float>(gemm, sms, cuda_stream, device);
  }
  if (gemm.bf16) {
    return RunOf<cutlass::bfloat16_t>(gemm, sms, cuda_stream, device);
  }
  if (gemm.f16) {
    return RunOf<cutlass::half_t>(gemm, sms, cuda_stream, device);
  }
  return RunOf<float>(gemm, sms, cuda_stream, device);
}

bool GroupedGemmAvailable() { return KernelImageAvailable<GroupKernel>(); }

std::size_t GroupedGemmScratch(int groups, int sms, int device) {
  const GroupArrays arrays = CarveGroupArrays(0, groups);
  const typename GroupGemmOp::Arguments arguments = GroupArgumentsOf(arrays, groups, sms, device);
  return arrays.bytes + Round256(GroupGemmOp::get_workspace_size(arguments));
}

int RunGroupedGemm(const GroupedGemm& gemm, int sms, void* stream, int device) {
  if (!GroupedGemmAvailable()) {
    return static_cast<int>(cutlass::Status::kErrorArchMismatch) + 1;
  }
  auto* cuda_stream = static_cast<cudaStream_t>(stream);
  const GroupArrays arrays =
      CarveGroupArrays(reinterpret_cast<std::uintptr_t>(gemm.scratch), gemm.groups);
  const typename GroupGemmOp::Arguments arguments =
      GroupArgumentsOf(arrays, gemm.groups, sms, device);
  cutlass::Status status = GroupGemmOp::can_implement(arguments);
  if (status != cutlass::Status::kSuccess) {
    return static_cast<int>(status) + 1;
  }
  constexpr int kThreads = 128;
  SetupMxfp8Groups<<<static_cast<unsigned>((gemm.groups + kThreads - 1) / kThreads), kThreads, 0,
                     cuda_stream>>>(arrays, gemm);
  if (cudaGetLastError() != cudaSuccess) {
    return -(static_cast<int>(cutlass::Status::kErrorInternal) + 1);
  }
  void* workspace = static_cast<char*>(gemm.scratch) + arrays.bytes;
  using GemmKernel = typename GroupGemmOp::GemmKernel;
  status = GemmKernel::initialize_workspace(arguments, workspace, cuda_stream, nullptr);
  if (status == cutlass::Status::kSuccess) {
    auto params = GemmKernel::to_underlying_arguments(arguments, workspace);
    constexpr int kSmemSize = GemmKernel::SharedStorageSize;
    if constexpr (kSmemSize >= (48 << 10)) {
      static device::PerDeviceMaxSmem smem_cache;
      if (smem_cache.Ensure(device, cutlass::device_kernel<GemmKernel>, kSmemSize) != cudaSuccess) {
        (void)cudaGetLastError();
        return -(static_cast<int>(cutlass::Status::kErrorInternal) + 1);
      }
    }
    status = GroupGemmOp::run(params, cuda_stream);
  }
  return status == cutlass::Status::kSuccess ? 0 : -(static_cast<int>(status) + 1);
}

#else

bool CompiledForDevice(std::uint32_t /*arch*/) { return false; }
bool Available() { return false; }
std::size_t Scratch(const Gemm& /*gemm*/, int /*sms*/, int /*device*/) { return 0; }
int Run(const Gemm& /*gemm*/, int /*sms*/, void* /*stream*/, int /*device*/) { return 1; }
bool GroupedGemmAvailable() { return false; }
std::size_t GroupedGemmScratch(int /*groups*/, int /*sms*/, int /*device*/) { return 0; }
int RunGroupedGemm(const GroupedGemm& /*gemm*/, int /*sms*/, void* /*stream*/, int /*device*/) {
  return 1;
}

#endif  // defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED) || defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED)

}  // namespace llmp::kernels::device::mxfp8
