// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-FileCopyrightText: Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0

// fp4_gemm.h Run (slice NV4P): CUTLASS 4.8.1's SM120 block-scaled
// tensor-op GEMM, both operands NVFP4 (the kernel CUTLASS's example 79a
// builds), for sm_121a, with a per-row alpha in the epilogue
// (PerRowLinCombPerRowBiasEltAct, no bias, identity) and an F32 output:
// kernels/ggml/nvfp4_cutlass.cu's configuration (tile 128 x 128 x 256,
// ping-pong, tiles swizzled 8 along N from 1,024 rows), so the same sums.
// With a residual the epilogue's source is C at beta 1: D = 1 · C +
// (alpha · acc + 0), each step one F32 rounding, the product's value then
// the add's; without one beta is 0 and the source is not read. The CUTLASS kernel collective
// configuration adapts NVIDIA CUTLASS 4.7.1 example 79a under BSD-3-Clause
// (LICENSES/BSD-3-Clause.txt, NOTICE).

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "cute/tensor.hpp"
#include "cutlass/bfloat16.h"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "execution/registry.h"
#include "kernels/decode/fp4_gemm.h"
#include "kernels/device/cuda_smem_cache.cuh"
#include "kernels/device/device_features.cuh"

namespace llmp::kernels::decode::fp4 {

#if defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED) || defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED)

namespace {

using ElementAB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutD = cutlass::layout::RowMajor;
using Tile = cute::Shape<cute::_128, cute::_128, cute::_256>;
using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
constexpr int kAlignAB = 32;  // FP4 elements: 16 bytes

// D = alpha · acc (Plain: ElementC void, the source neither held in shared
// memory nor read: nvfp4_cutlass.cu's kernel) or D = 1 · C + alpha · acc
// (Residual: ElementC float, beta 1). Plain names the persistent tile
// scheduler that void selects (the same scheduler, so the same kernel and
// sums): instantiating with void would emit the very device symbol
// kernels/ggml/nvfp4_cutlass.cu does, whose duplicate in another unit leaves
// one copy without its shared-memory attribute (cudaLaunchKernel's invalid
// argument). A float source at beta 0 is not read either, but its epilogue
// keeps three C stages in shared memory; the plain products take the
// incumbent's configuration exactly.
template <class T>
struct Relu2Activation {
  CUTLASS_HOST_DEVICE T operator()(T const& value) const {
    T const r = value > T(0) ? value : T(0);
    return r * r;
  }
};

template <class T, int N, bool RegisterSized>
struct Relu2Activation<cutlass::Array<T, N, RegisterSized>> {
  CUTLASS_HOST_DEVICE cutlass::Array<T, N, RegisterSized> operator()(
      cutlass::Array<T, N, RegisterSized> const& rhs) const {
    cutlass::Array<T, N, RegisterSized> result;
    Relu2Activation<T> scalar_op;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < N; ++i) {
      result[i] = scalar_op(rhs[i]);
    }
    return result;
  }
};

template <class ElementC, class Scheduler, class ElementD = float,
          template <class> class ActivationFn = cutlass::epilogue::thread::Identity>
struct Config {
  static constexpr int kAlignD = std::is_same_v<ElementD, cutlass::bfloat16_t> ? 8 : 4;
  static constexpr int kAlignC =
      std::is_same_v<ElementC, cutlass::bfloat16_t> ? 8 : (std::is_void_v<ElementC> ? kAlignD : 4);
  using ElementSource = std::conditional_t<std::is_void_v<ElementC>, float, ElementC>;
  using Fusion =
      cutlass::epilogue::fusion::PerRowLinCombPerRowBiasEltAct<ActivationFn, ElementD, float, float,
                                                               ElementSource, float>;
  using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, Tile, Cluster,
      cutlass::epilogue::collective::EpilogueTileAuto, float, float, ElementC, LayoutD, kAlignC,
      ElementD, LayoutD, kAlignD, cutlass::epilogue::collective::EpilogueScheduleAuto,
      Fusion>::CollectiveOp;
  using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, ElementAB, LayoutA, kAlignAB,
      ElementAB, LayoutB, kAlignAB, float, Tile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename Epilogue::SharedStorage))>,
      cutlass::gemm::KernelTmaWarpSpecializedPingpong>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Mainloop,
                                                      Epilogue, Scheduler>;
  using Op = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  using ScaleConfig = typename Kernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  using ElementSF = typename Kernel::CollectiveMainloop::ElementSF;
};
using Plain = Config<void, cutlass::gemm::PersistentScheduler, float>;
using PlainBf16 = Config<void, cutlass::gemm::PersistentScheduler, cutlass::bfloat16_t>;
using PlainRelu2 = Config<void, cutlass::gemm::PersistentScheduler, float, Relu2Activation>;
using PlainBf16Relu2 =
    Config<void, cutlass::gemm::PersistentScheduler, cutlass::bfloat16_t, Relu2Activation>;
using Residual = Config<float, cutlass::gemm::PersistentScheduler, float>;
using ResidualBf16C = Config<cutlass::bfloat16_t, cutlass::gemm::PersistentScheduler, float>;
using ResidualBf16 =
    Config<cutlass::bfloat16_t, cutlass::gemm::PersistentScheduler, cutlass::bfloat16_t>;

// The rows from which the tiles are swizzled in groups along N, so that a
// wave's tiles share A and B rows in L2 (M >= 1,024 gives >= 8 M-tiles).
constexpr int kSwizzleRows = 1024;
constexpr int kSwizzle = 8;

struct Device {
  int id = 0;
  int sms = 0;
};
Device DeviceOf() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return {};
  if (device >= 64) {
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        sms <= 0)
      return {.id = device, .sms = 0};
    return {.id = device, .sms = sms};
  }
  static std::atomic<int> sms_cache[64]{};
  int sms = sms_cache[device].load(std::memory_order_relaxed);
  if (sms == 0) {
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        sms <= 0)
      return {.id = device, .sms = 0};
    sms_cache[device].store(sms, std::memory_order_relaxed);
  }
  return {.id = device, .sms = sms};
}

template <class C>
typename C::Op::Arguments ArgumentsOf(const Gemm& g, const Device& dev) {
  using Kernel = typename C::Kernel;
  using ElementSF = typename C::ElementSF;
  const int m = g.m, n = g.n, k = g.k;
  auto stride_d = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, {m, n, 1});
  cute::get<0>(stride_d) = g.ldd;
  auto stride_c = cutlass::make_cute_packed_stride(typename Kernel::StrideC{}, {m, n, 1});
  cute::get<0>(stride_c) = g.ldc;
  typename C::Op::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k, 1},
      {static_cast<const typename C::Op::ElementA*>(g.a),
       cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, {m, k, 1}),
       static_cast<const typename C::Op::ElementB*>(g.b),
       cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, {n, k, 1}),
       static_cast<const ElementSF*>(g.a_scales),
       C::ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(m, n, k, 1)),
       static_cast<const ElementSF*>(g.b_scales),
       C::ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(m, n, k, 1))},
      {{},
       static_cast<const typename C::Op::ElementC*>(g.c),
       stride_c,
       static_cast<typename C::Op::ElementD*>(g.d),
       stride_d}};
  auto& fusion = arguments.epilogue.thread;
  fusion.alpha_ptr = g.alpha;
  fusion.dAlpha = {bool(1), cute::_0{}, 0};  // a vector over m
  fusion.beta = g.c != nullptr ? 1.0f : 0.0f;
  arguments.hw_info.device_id = dev.id;
  arguments.hw_info.sm_count = dev.sms;
  // Swizzle 8 along N from 1,024 rows (>= 8 M-tiles of 128) so 1K/2K/4K+
  // prefills share A and B tiles in L2.
  if (m >= kSwizzleRows) {
    arguments.scheduler.max_swizzle_size = kSwizzle;
    arguments.scheduler.raster_order = cutlass::gemm::kernel::detail::RasterOrderOptions::AlongN;
  }
  return arguments;
}

template <class C>
int RunOf(const Gemm& g, const Device& dev, cudaStream_t stream) {
  using Op = typename C::Op;
  using GemmKernel = typename Op::GemmKernel;
  const auto arguments = ArgumentsOf<C>(g, dev);
  cutlass::Status status = Op::can_implement(arguments);
  if (status != cutlass::Status::kSuccess) return static_cast<int>(status) + 1;
  // initialize_workspace() may queue workspace setup and run() queues the
  // kernel; either failing leaves queued work undetermined, so it is negative.
  status = GemmKernel::initialize_workspace(arguments, g.workspace, stream, nullptr);
  if (status == cutlass::Status::kSuccess) {
    auto params = GemmKernel::to_underlying_arguments(arguments, g.workspace);
    constexpr int kSmemSize = GemmKernel::SharedStorageSize;
    if constexpr (kSmemSize >= (48 << 10)) {
      static device::PerDeviceMaxSmem smem_cache;
      if (smem_cache.Ensure(dev.id, cutlass::device_kernel<GemmKernel>, kSmemSize) != cudaSuccess) {
        (void)cudaGetLastError();
        return -(static_cast<int>(cutlass::Status::kErrorInternal) + 1);
      }
    }
    status = Op::run(params, stream);
  }
  return status == cutlass::Status::kSuccess ? 0 : -(static_cast<int>(status) + 1);
}

bool DeviceSupportsSm120Mma() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  const auto probe = [&]() {
    // The queried capability (block-scaled FP4 MMA, execution::FeaturesForArch),
    // then this build's image of the kernel for the device.
    constexpr std::uint32_t kNeeds = execution::kBlockScaledMma | execution::kHwFp4;
    if (!device::HasFeatures(device, kNeeds)) return false;
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, cutlass::device_kernel<Plain::Kernel>) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  };
  if (device < 64) {
    static std::atomic<int> cc_cache[64]{};
    const int cached = cc_cache[device].load(std::memory_order_relaxed);
    if (cached != 0) return cached > 0;
    const bool ok = probe();
    cc_cache[device].store(ok ? 1 : -1, std::memory_order_relaxed);
    return ok;
  }
  return probe();
}

}  // namespace

bool Available() { return DeviceSupportsSm120Mma(); }

std::size_t Workspace(int m, int n, int k, bool residual, bool bf16_out, bool bf16_c, bool relu2) {
  if (residual && bf16_out && !bf16_c) return 0;
  if (!residual && bf16_c) return 0;
  if (residual && relu2) return 0;
  const Device dev = DeviceOf();
  static const float kAny = 0.0F;
  const Gemm g{.m = m,
               .n = n,
               .k = k,
               .ldd = n,
               .c = residual ? &kAny : nullptr,
               .ldc = n,
               .bf16_out = bf16_out,
               .bf16_c = bf16_c,
               .relu2 = relu2};
  const std::size_t bytes =
      residual
          ? (bf16_c
                 ? (bf16_out
                        ? ResidualBf16::Op::get_workspace_size(ArgumentsOf<ResidualBf16>(g, dev))
                        : ResidualBf16C::Op::get_workspace_size(ArgumentsOf<ResidualBf16C>(g, dev)))
                 : Residual::Op::get_workspace_size(ArgumentsOf<Residual>(g, dev)))
      : relu2
          ? (bf16_out ? PlainBf16Relu2::Op::get_workspace_size(ArgumentsOf<PlainBf16Relu2>(g, dev))
                      : PlainRelu2::Op::get_workspace_size(ArgumentsOf<PlainRelu2>(g, dev)))
      : bf16_out ? PlainBf16::Op::get_workspace_size(ArgumentsOf<PlainBf16>(g, dev))
                 : Plain::Op::get_workspace_size(ArgumentsOf<Plain>(g, dev));
  return (bytes + 255) / 256 * 256;
}

int Run(const Gemm& gemm, void* stream) {
  if (!Available()) return 1;
  const Device dev = DeviceOf();
  if (dev.sms <= 0) return 1;
  if (gemm.bf16_c && gemm.c == nullptr) return 1;
  if (gemm.c != nullptr && gemm.relu2) return 1;
  if (gemm.c != nullptr && gemm.bf16_out && !gemm.bf16_c) return 1;
  if (gemm.bf16_out && (gemm.n % 8 != 0 || gemm.ldd % 8 != 0)) return 1;
  if (gemm.bf16_c && (gemm.n % 8 != 0 || gemm.ldc % 8 != 0)) return 1;
  auto* s = static_cast<cudaStream_t>(stream);
  if (gemm.c != nullptr) {
    if (gemm.bf16_c) {
      return gemm.bf16_out ? RunOf<ResidualBf16>(gemm, dev, s) : RunOf<ResidualBf16C>(gemm, dev, s);
    }
    return RunOf<Residual>(gemm, dev, s);
  }
  if (gemm.relu2) {
    return gemm.bf16_out ? RunOf<PlainBf16Relu2>(gemm, dev, s) : RunOf<PlainRelu2>(gemm, dev, s);
  }
  return gemm.bf16_out ? RunOf<PlainBf16>(gemm, dev, s) : RunOf<Plain>(gemm, dev, s);
}

#else

bool Available() { return false; }
std::size_t Workspace(int /*m*/, int /*n*/, int /*k*/, bool /*residual*/, bool /*bf16_out*/,
                      bool /*bf16_c*/, bool /*relu2*/) {
  return 0;
}
int Run(const Gemm& /*gemm*/, void* /*stream*/) { return 1; }

#endif  // defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)

}  // namespace llmp::kernels::decode::fp4
