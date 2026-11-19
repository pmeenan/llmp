// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0

// fp8_gemm.h: CUTLASS 4.8.1's SM120 blockwise-scaled FP8 GEMM (the
// collective CUTLASS's sm120_mma_tma_blockwise_scaling.hpp implements, TN,
// no source operand, F32 output) and the per-row, per-128-group input
// quantization it consumes, for sm_121a. The kernel configuration (scale
// granularity 1 x 128 x 128, a 128 x 128 x 128 cooperative tile above 256
// rows and a 64 x 128 x 128 ping-pong tile up to 256, and the CTA swizzle
// of 8 when the weight exceeds the L2) follows vLLM's
// scaled_mm_blockwise_sm120_fp8 (Apache-2.0, vllm-project/vllm
// csrc/libtorch_stable/quantization/w8a8/cutlass/c3x), itself CUTLASS's
// builder interface (BSD-3-Clause, LICENSES/BSD-3-Clause.txt, NOTICE). The
// quantization matches vLLM's per_token_group_quant_fp8 (group 128, eps
// 1e-10, scale max |x| / 448) and is llmpalooza's own kernel.

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "kernels/decode/fp8_gemm.h"

namespace llmp::kernels::decode::fp8 {

namespace {

constexpr float kE4m3Max = 448.0F;
constexpr float kEps = 1e-10F;

// One warp a (row, group): each lane four values, the group's max |x| by
// shuffles, then four E4M3 codes stored as one word.
__global__ void QuantizeKernel(const float* __restrict__ x, std::uint32_t rows,
                               std::uint64_t x_stride, std::uint32_t groups,
                               std::uint8_t* __restrict__ codes, float* __restrict__ scales) {
  const std::uint64_t warp =
      (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32U;
  const std::uint32_t lane = threadIdx.x % 32U;
  if (warp >= static_cast<std::uint64_t>(rows) * groups) return;
  const auto row = static_cast<std::uint32_t>(warp / groups);
  const auto group = static_cast<std::uint32_t>(warp % groups);
  const std::uint64_t col = static_cast<std::uint64_t>(group) * kGroup + lane * 4U;
  const float4 v =
      *reinterpret_cast<const float4*>(x + static_cast<std::uint64_t>(row) * x_stride + col);
  float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFU, m, o));
  const float s = fmaxf(m, kEps) / kE4m3Max;
  const __nv_fp8x2_storage_t lo =
      __nv_cvt_float2_to_fp8x2(make_float2(v.x / s, v.y / s), __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8x2_storage_t hi =
      __nv_cvt_float2_to_fp8x2(make_float2(v.z / s, v.w / s), __NV_SATFINITE, __NV_E4M3);
  const std::uint32_t word =
      static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16U);
  const std::uint64_t k = static_cast<std::uint64_t>(groups) * kGroup;
  *reinterpret_cast<std::uint32_t*>(codes + static_cast<std::uint64_t>(row) * k + col) = word;
  if (lane == 0) scales[static_cast<std::uint64_t>(group) * rows + row] = s;
}

}  // namespace

int Quantize(const float* x, std::uint32_t rows, std::uint64_t x_stride, std::uint32_t k,
             void* codes, float* scales, void* stream) {
  if (rows == 0 || k == 0 || k % kGroup != 0) return static_cast<int>(cudaErrorInvalidValue);
  const std::uint32_t groups = k / kGroup;
  const std::uint64_t threads = static_cast<std::uint64_t>(rows) * groups * 32U;
  constexpr std::uint32_t kBlock = 256;
  const std::uint64_t blocks = (threads + kBlock - 1) / kBlock;
  if (blocks > 0x7FFFFFFFULL) return static_cast<int>(cudaErrorInvalidValue);
  QuantizeKernel<<<static_cast<unsigned>(blocks), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
      x, rows, x_stride, groups, static_cast<std::uint8_t*>(codes), scales);
  return static_cast<int>(cudaPeekAtLastError());
}

#if defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)

namespace {

using namespace cute;  // NOLINT(google-build-using-namespace): CUTLASS's builder idiom

using ElementAB = cutlass::float_e4m3_t;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutD = cutlass::layout::RowMajor;
constexpr int kAlignAB = 16;
constexpr int kAlignD = 4;
using ScaleConfig = cutlass::detail::Sm120BlockwiseScaleConfig<1, 128, 128, cute::UMMA::Major::MN,
                                                               cute::UMMA::Major::K>;
using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA());
using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());

// ElementC void: D = acc. ElementC float (XM4's residual): D = acc + C,
// LinearCombination's alpha · acc + beta · C at alpha = beta = 1, one F32
// rounding (1 · acc and 1 · C are exact), as the product then the add.
template <class Tile, class Schedule, class ElementC = void>
struct Config {
  using Cluster = Shape<_1, _1, _1>;
  using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp, Tile, Cluster,
      cutlass::epilogue::collective::EpilogueTileAuto, float, float, ElementC, LayoutD, kAlignD,
      float, LayoutD, kAlignD, cutlass::epilogue::collective::EpilogueScheduleAuto,
      cutlass::epilogue::fusion::LinearCombination<float, float, ElementC, float>>::CollectiveOp;
  using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp, ElementAB,
      cute::tuple<LayoutA, LayoutSFA>, kAlignAB, ElementAB, cute::tuple<LayoutB, LayoutSFB>,
      kAlignAB, float, Tile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename Epilogue::SharedStorage))>,
      Schedule>::CollectiveOp;
  using Kernel =
      cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};
using Wide = Config<Shape<_128, _128, _128>, cutlass::gemm::collective::KernelScheduleAuto>;
using Narrow =
    Config<Shape<_64, _128, _128>, cutlass::gemm::KernelTmaWarpSpecializedBlockwisePingpongSm120>;
using WideC = Config<Shape<_128, _128, _128>, cutlass::gemm::collective::KernelScheduleAuto, float>;
using NarrowC = Config<Shape<_64, _128, _128>,
                       cutlass::gemm::KernelTmaWarpSpecializedBlockwisePingpongSm120, float>;

// The rows above which the cooperative 128-row tile runs (vLLM's).
constexpr int kNarrowRows = 256;
constexpr int kSwizzle = 8;

struct Device {
  int id = 0;
  int sms = 0;
  std::int64_t l2 = 0;
};
Device DeviceOf() {
  Device d;
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) return d;
  d.id = device;
  int sms = 0, l2 = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess)
    d.sms = sms;
  if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) == cudaSuccess) d.l2 = l2;
  return d;
}

template <class C>
typename C::Gemm::Arguments ArgumentsOf(const Gemm& g, const Device& dev) {
  using G = typename C::Gemm;
  using Kernel = typename G::GemmKernel;
  auto stride_a = cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, {g.m, g.k, 1});
  auto stride_b = cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, {g.n, g.k, 1});
  auto stride_d = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, {g.m, g.n, 1});
  cute::get<0>(stride_d) = g.ldd;
  typename Kernel::MainloopArguments mainloop{};
  mainloop.ptr_A = static_cast<const ElementAB*>(g.a);
  mainloop.dA = stride_a;
  mainloop.ptr_B = static_cast<const ElementAB*>(g.b);
  mainloop.dB = stride_b;
  mainloop.ptr_SFA = g.a_scales;
  mainloop.layout_SFA = ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(g.m, g.n, g.k, 1));
  mainloop.ptr_SFB = g.b_scales;
  mainloop.layout_SFB = ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(g.m, g.n, g.k, 1));
  auto stride_c = cutlass::make_cute_packed_stride(typename Kernel::StrideC{}, {g.m, g.n, 1});
  cute::get<0>(stride_c) = g.ldc;
  typename Kernel::EpilogueArguments epilogue{
      {1.0F, g.c != nullptr ? 1.0F : 0.0F}, g.c, stride_c, g.d, stride_d};
  typename G::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm, {g.m, g.n, g.k, 1}, mainloop, epilogue};
  arguments.hw_info.device_id = dev.id;
  arguments.hw_info.sm_count = dev.sms;
  // The weight re-streamed from DRAM per row of tiles loses most of the
  // throughput once it exceeds the L2 (vLLM's measurement on the GB10);
  // swizzled tiles share it. Bit-identical either way.
  if (dev.l2 > 0 && static_cast<std::int64_t>(g.n) * g.k > dev.l2)
    arguments.scheduler.max_swizzle_size = kSwizzle;
  return arguments;
}

template <class C>
std::size_t WorkspaceOf(const Gemm& g, const Device& dev) {
  return C::Gemm::get_workspace_size(ArgumentsOf<C>(g, dev));
}

template <class C>
int RunOf(const Gemm& g, const Device& dev, cudaStream_t stream) {
  using G = typename C::Gemm;
  const auto arguments = ArgumentsOf<C>(g, dev);
  G op;
  cutlass::Status status = op.can_implement(arguments);
  if (status != cutlass::Status::kSuccess) return static_cast<int>(status) + 1;
  // initialize() may queue workspace setup and run() queues the kernel;
  // either failing leaves queued work undetermined, so it is negative.
  status = op.initialize(arguments, g.workspace, stream);
  if (status == cutlass::Status::kSuccess) status = op.run(stream);
  return status == cutlass::Status::kSuccess ? 0 : -(static_cast<int>(status) + 1);
}

}  // namespace

bool Available() { return true; }

std::size_t Workspace(int m, int n, int k, bool residual) {
  const Device dev = DeviceOf();
  static const float kAny = 0.0F;
  const Gemm g{.m = m, .n = n, .k = k, .ldd = n, .c = residual ? &kAny : nullptr, .ldc = n};
  const std::size_t bytes =
      residual ? (m > kNarrowRows ? WorkspaceOf<WideC>(g, dev) : WorkspaceOf<NarrowC>(g, dev))
               : (m > kNarrowRows ? WorkspaceOf<Wide>(g, dev) : WorkspaceOf<Narrow>(g, dev));
  return (bytes + 255) / 256 * 256;
}

int Run(const Gemm& gemm, void* stream) {
  const Device dev = DeviceOf();
  if (dev.sms <= 0) return 1;
  auto* s = static_cast<cudaStream_t>(stream);
  if (gemm.c != nullptr)
    return gemm.m > kNarrowRows ? RunOf<WideC>(gemm, dev, s) : RunOf<NarrowC>(gemm, dev, s);
  return gemm.m > kNarrowRows ? RunOf<Wide>(gemm, dev, s) : RunOf<Narrow>(gemm, dev, s);
}

#else

bool Available() { return false; }
std::size_t Workspace(int /*m*/, int /*n*/, int /*k*/, bool /*residual*/) { return 0; }
int Run(const Gemm& /*gemm*/, void* /*stream*/) { return 1; }

#endif  // defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)

}  // namespace llmp::kernels::decode::fp8
