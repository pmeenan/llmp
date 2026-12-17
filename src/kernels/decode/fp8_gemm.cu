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

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "cute/tensor.hpp"
#include "cutlass/bfloat16.h"
#include "cutlass/cutlass.h"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "execution/registry.h"
#include "kernels/decode/fp8_gemm.h"
#include "kernels/device/cuda_smem_cache.cuh"
#include "kernels/device/device_features.cuh"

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

__global__ void QuantizeBf16Kernel(const __nv_bfloat16* __restrict__ x, std::uint32_t rows,
                                   std::uint64_t x_stride, std::uint32_t groups,
                                   std::uint8_t* __restrict__ codes, float* __restrict__ scales) {
  const std::uint64_t warp =
      (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32U;
  const std::uint32_t lane = threadIdx.x % 32U;
  if (warp >= static_cast<std::uint64_t>(rows) * groups) return;
  const auto row = static_cast<std::uint32_t>(warp / groups);
  const auto group = static_cast<std::uint32_t>(warp % groups);
  const std::uint64_t col = static_cast<std::uint64_t>(group) * kGroup + lane * 4U;
  const uint2 raw =
      *reinterpret_cast<const uint2*>(x + static_cast<std::uint64_t>(row) * x_stride + col);
  const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  float m = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y)));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFU, m, o));
  const float s = fmaxf(m, kEps) / kE4m3Max;
  const __nv_fp8x2_storage_t lo =
      __nv_cvt_float2_to_fp8x2(make_float2(v0.x / s, v0.y / s), __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8x2_storage_t hi =
      __nv_cvt_float2_to_fp8x2(make_float2(v1.x / s, v1.y / s), __NV_SATFINITE, __NV_E4M3);
  const std::uint32_t word =
      static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16U);
  const std::uint64_t k = static_cast<std::uint64_t>(groups) * kGroup;
  *reinterpret_cast<std::uint32_t*>(codes + static_cast<std::uint64_t>(row) * k + col) = word;
  if (lane == 0) scales[static_cast<std::uint64_t>(group) * rows + row] = s;
}

__global__ void FillScaleGridKernel(const float* __restrict__ scales, std::uint64_t per,
                                    std::uint64_t first, std::uint32_t grid_rows,
                                    std::uint32_t grid_cols, std::uint32_t scale_gran_n,
                                    float* __restrict__ grid) {
  const std::uint64_t i = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i >= static_cast<std::uint64_t>(grid_rows) * grid_cols) return;
  const std::uint64_t g = i / grid_cols;
  grid[i] = scales[(first + (g * scale_gran_n)) / per];
}

}  // namespace

int FillScaleGrid(const float* scales, std::uint64_t per, std::uint64_t first,
                  std::uint32_t grid_rows, std::uint32_t grid_cols, float* grid, void* stream,
                  std::uint32_t scale_gran_n) {
  const std::uint64_t n = static_cast<std::uint64_t>(grid_rows) * grid_cols;
  if (n == 0 || per == 0 || scale_gran_n == 0 || n > 0x7FFFFFFFULL)
    return static_cast<int>(cudaErrorInvalidValue);
  FillScaleGridKernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0,
                        static_cast<cudaStream_t>(stream)>>>(scales, per, first, grid_rows,
                                                             grid_cols, scale_gran_n, grid);
  return static_cast<int>(cudaPeekAtLastError());
}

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

int QuantizeBf16(const void* x, std::uint32_t rows, std::uint64_t x_stride, std::uint32_t k,
                 void* codes, float* scales, void* stream) {
  if (rows == 0 || k == 0 || k % kGroup != 0) return static_cast<int>(cudaErrorInvalidValue);
  const std::uint32_t groups = k / kGroup;
  const std::uint64_t threads = static_cast<std::uint64_t>(rows) * groups * 32U;
  constexpr std::uint32_t kBlock = 256;
  const std::uint64_t blocks = (threads + kBlock - 1) / kBlock;
  if (blocks > 0x7FFFFFFFULL) return static_cast<int>(cudaErrorInvalidValue);
  QuantizeBf16Kernel<<<static_cast<unsigned>(blocks), kBlock, 0,
                       static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16*>(x), rows, x_stride, groups,
      static_cast<std::uint8_t*>(codes), scales);
  return static_cast<int>(cudaPeekAtLastError());
}

#if defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED) || defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED)

namespace {

using namespace cute;  // NOLINT(google-build-using-namespace): CUTLASS's builder idiom

using ElementAB = cutlass::float_e4m3_t;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutD = cutlass::layout::RowMajor;
constexpr int kAlignAB = 16;
using ScaleConfig = cutlass::detail::Sm120BlockwiseScaleConfig<1, 128, 128, cute::UMMA::Major::MN,
                                                               cute::UMMA::Major::K>;
using ScaleConfig16 = cutlass::detail::Sm120BlockwiseScaleConfig<1, 16, 128, cute::UMMA::Major::MN,
                                                                 cute::UMMA::Major::K>;

// ElementC void: D = acc. ElementC float (XM4's residual): D = acc + C,
// LinearCombination's alpha · acc + beta · C at alpha = beta = 1, one F32
// rounding (1 · acc and 1 · C are exact), as the product then the add.
template <class Tile, class Schedule, class ElementC = void, class ElementD = float,
          class ScaleCfg = ScaleConfig>
struct Config {
  using Scale = ScaleCfg;
  using LayoutSFA = decltype(ScaleCfg::deduce_layoutSFA());
  using LayoutSFB = decltype(ScaleCfg::deduce_layoutSFB());
  static constexpr int kAlignD = std::is_same_v<ElementD, cutlass::bfloat16_t> ? 8 : 4;
  using Cluster = Shape<_1, _1, _1>;
  using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp, Tile, Cluster,
      cutlass::epilogue::collective::EpilogueTileAuto, float, float, ElementC, LayoutD, kAlignD,
      ElementD, LayoutD, kAlignD, cutlass::epilogue::collective::EpilogueScheduleAuto,
      cutlass::epilogue::fusion::LinearCombination<ElementD, float, ElementC, float>>::CollectiveOp;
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
using WideBf16 = Config<Shape<_128, _128, _128>, cutlass::gemm::collective::KernelScheduleAuto,
                        void, cutlass::bfloat16_t>;
using NarrowBf16 =
    Config<Shape<_64, _128, _128>, cutlass::gemm::KernelTmaWarpSpecializedBlockwisePingpongSm120,
           void, cutlass::bfloat16_t>;
using WideC = Config<Shape<_128, _128, _128>, cutlass::gemm::collective::KernelScheduleAuto, float>;
using NarrowC = Config<Shape<_64, _128, _128>,
                       cutlass::gemm::KernelTmaWarpSpecializedBlockwisePingpongSm120, float>;

// ScaleGranularityN = 16 instantiations for N % 128 != 0, N % 16 == 0
// (uniform W8A8 FP8 without mixed tail; N % 128 == 0 stays on ScaleConfig).
using Wide16 = Config<Shape<_128, _128, _128>, cutlass::gemm::collective::KernelScheduleAuto, void,
                      float, ScaleConfig16>;
using Narrow16 =
    Config<Shape<_64, _128, _128>, cutlass::gemm::KernelTmaWarpSpecializedBlockwisePingpongSm120,
           void, float, ScaleConfig16>;
using WideBf16N16 = Config<Shape<_128, _128, _128>, cutlass::gemm::collective::KernelScheduleAuto,
                           void, cutlass::bfloat16_t, ScaleConfig16>;
using NarrowBf16N16 =
    Config<Shape<_64, _128, _128>, cutlass::gemm::KernelTmaWarpSpecializedBlockwisePingpongSm120,
           void, cutlass::bfloat16_t, ScaleConfig16>;
using WideC16 = Config<Shape<_128, _128, _128>, cutlass::gemm::collective::KernelScheduleAuto,
                       float, float, ScaleConfig16>;
using NarrowC16 =
    Config<Shape<_64, _128, _128>, cutlass::gemm::KernelTmaWarpSpecializedBlockwisePingpongSm120,
           float, float, ScaleConfig16>;

// Tile and swizzle by measurement (slice XM5, docs/experiments/m35-xm5/:
// benchmarks/decode_templates --case fp8_tiles on the GB10, 48 SMs, 14
// block-FP8 shapes of Qwen3.8-27B, MiMo-V2.6 and DeepSeek V3, rows 16 to
// 8,192, plain and with the epilogue residual, weights streamed from DRAM).
// Every alternative is bit-identical (relative RMS 0 in every cell).
//
// Tile rows. The ping-pong 64-row tile up to kNarrowRows (vLLM's bound,
// confirmed: up to 256 rows 64 is never slower than 1/1.05 and up to 1.36x
// faster); past kNarrowFillRows the cooperative 128-row tile (from 512 rows
// 1.05-1.48x faster on 12 of the 14 shapes; MiMo's shared_up, N 2,048, keeps
// a 1.14x 64-row win at 512 rows that no generic rule here separates). In
// between, the 64-row tile only while the 128-row grid would occupy at most
// half the SMs: there its doubled grid is 1.23-1.29x faster (Qwen3.8-27B's
// kv_proj, N 1,024, at 288 to 384 rows: the only measured shape inside the
// band, so the win rests on one shape); elsewhere the two are within noise
// or 64 is up to 0.94x.
constexpr int kNarrowRows = 256;
constexpr int kNarrowFillRows = 384;
// Swizzle. vLLM's 8 once the weight exceeds the L2 (at 4,096 and 8,192 rows
// 8 beats 4 by 1.06-1.17x and no swizzle by up to 3x on every shape but
// DeepSeek V3's q_b_proj, K 1,536, where 2 is 1.15x at 4,096 rows: open),
// except at eight 128-row tiles
// (kSwizzle2Rows, kSwizzle2MaxRows] with K of at least kSwizzle2MinK: there a
// swizzle of 2 is 1.03-1.16x faster on 36 of 44 measured cells (960 and 1,024
// rows, plain and with the residual), 0.994-1.03x on the rest, none slower
// with disjoint ranges (confirm-swz.jsonl). At seven tiles (832, 896 rows) it
// is 0.97-0.99x, at nine (1,088) neutral, at 2,048 rows it loses on the
// long-K shapes, and at K 1,536 it is 0.95x at 1,024 rows.
constexpr int kSwizzle = 8;
constexpr int kSwizzle2Rows = 896;
constexpr int kSwizzle2MaxRows = 1024;
constexpr int kSwizzle2MinK = 4096;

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
  mainloop.layout_SFA = C::Scale::tile_atom_to_shape_SFA(cute::make_shape(g.m, g.n, g.k, 1));
  mainloop.ptr_SFB = g.b_scales;
  mainloop.layout_SFB = C::Scale::tile_atom_to_shape_SFB(cute::make_shape(g.m, g.n, g.k, 1));
  auto stride_c = cutlass::make_cute_packed_stride(typename Kernel::StrideC{}, {g.m, g.n, 1});
  cute::get<0>(stride_c) = g.ldc;
  typename Kernel::EpilogueArguments epilogue{{1.0F, g.c != nullptr ? 1.0F : 0.0F},
                                              g.c,
                                              stride_c,
                                              static_cast<typename G::ElementD*>(g.d),
                                              stride_d};
  typename G::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm, {g.m, g.n, g.k, 1}, mainloop, epilogue};
  arguments.hw_info.device_id = dev.id;
  arguments.hw_info.sm_count = dev.sms;
  // The weight re-streamed from DRAM per row of tiles loses most of the
  // throughput once it exceeds the L2 (vLLM's measurement on the GB10);
  // swizzled tiles share it. Bit-identical either way.
  if (g.swizzle > 0)
    arguments.scheduler.max_swizzle_size = g.swizzle;
  else if (dev.l2 > 0 && static_cast<std::int64_t>(g.n) * g.k > dev.l2)
    arguments.scheduler.max_swizzle_size =
        g.m > kSwizzle2Rows && g.m <= kSwizzle2MaxRows && g.k >= kSwizzle2MinK ? 2 : kSwizzle;
  return arguments;
}

template <class C>
std::size_t WorkspaceOf(const Gemm& g, const Device& dev) {
  return C::Gemm::get_workspace_size(ArgumentsOf<C>(g, dev));
}

template <class C>
int RunOf(const Gemm& g, const Device& dev, cudaStream_t stream) {
  using G = typename C::Gemm;
  using GemmKernel = typename G::GemmKernel;
  const auto arguments = ArgumentsOf<C>(g, dev);
  cutlass::Status status = G::can_implement(arguments);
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
    status = G::run(params, stream);
  }
  return status == cutlass::Status::kSuccess ? 0 : -(static_cast<int>(status) + 1);
}

bool DeviceSupportsSm120Mma() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
  const auto probe = [&]() {
    // The queried capability (block-scaled FP8 MMA, execution::FeaturesForArch),
    // then this build's image of the kernel for the device.
    constexpr std::uint32_t kNeeds = execution::kBlockScaledMma | execution::kHwFp8;
    if (!device::HasFeatures(device, kNeeds)) return false;
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, cutlass::device_kernel<Wide::Gemm::GemmKernel>) !=
        cudaSuccess) {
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

namespace {
int TileRowsOf(int m, int n, const Device& dev) {
  if (m <= kNarrowRows) return 64;
  if (m > kNarrowFillRows) return 128;
  const std::int64_t grid = static_cast<std::int64_t>((n + 127) / 128) * ((m + 127) / 128);
  return dev.sms > 0 && grid * 2 <= dev.sms ? 64 : 128;
}
bool WideOf(const Gemm& g, const Device& dev) {
  return (g.tile_m != 0 ? g.tile_m : TileRowsOf(g.m, g.n, dev)) == 128;
}
}  // namespace

int TileRows(int m, int n, int /*k*/) { return TileRowsOf(m, n, DeviceOf()); }

std::size_t Workspace(int m, int n, int k, bool residual, int tile_m, bool bf16_out) {
  if (residual && bf16_out) return 0;
  const Device dev = DeviceOf();
  static const float kAny = 0.0F;
  const Gemm g{.m = m,
               .n = n,
               .k = k,
               .ldd = n,
               .c = residual ? &kAny : nullptr,
               .ldc = n,
               .tile_m = tile_m,
               .bf16_out = bf16_out};
  const bool wide = WideOf(g, dev);
  const bool n16 = (n % static_cast<int>(kGroup)) != 0;
  const std::size_t bytes =
      n16        ? (residual   ? (wide ? WorkspaceOf<WideC16>(g, dev) : WorkspaceOf<NarrowC16>(g, dev))
                    : bf16_out ? (wide ? WorkspaceOf<WideBf16N16>(g, dev)
                                       : WorkspaceOf<NarrowBf16N16>(g, dev))
                               : (wide ? WorkspaceOf<Wide16>(g, dev) : WorkspaceOf<Narrow16>(g, dev)))
      : residual ? (wide ? WorkspaceOf<WideC>(g, dev) : WorkspaceOf<NarrowC>(g, dev))
      : bf16_out ? (wide ? WorkspaceOf<WideBf16>(g, dev) : WorkspaceOf<NarrowBf16>(g, dev))
                 : (wide ? WorkspaceOf<Wide>(g, dev) : WorkspaceOf<Narrow>(g, dev));
  return (bytes + 255) / 256 * 256;
}

int Run(const Gemm& gemm, void* stream) {
  if (!Available()) return 1;
  const Device dev = DeviceOf();
  if (dev.sms <= 0) return 1;
  if (gemm.c != nullptr && gemm.bf16_out) return 1;
  if (gemm.bf16_out && (gemm.n % 8 != 0 || gemm.ldd % 8 != 0)) return 1;
  if ((gemm.tile_m != 0 && gemm.tile_m != 64 && gemm.tile_m != 128) ||
      (gemm.swizzle != 0 && gemm.swizzle != 1 && gemm.swizzle != 2 && gemm.swizzle != 4 &&
       gemm.swizzle != 8))
    return 1;
  auto* s = static_cast<cudaStream_t>(stream);
  const bool wide = WideOf(gemm, dev);
  if ((gemm.n % static_cast<int>(kGroup)) != 0) {
    if (gemm.c != nullptr)
      return wide ? RunOf<WideC16>(gemm, dev, s) : RunOf<NarrowC16>(gemm, dev, s);
    if (gemm.bf16_out)
      return wide ? RunOf<WideBf16N16>(gemm, dev, s) : RunOf<NarrowBf16N16>(gemm, dev, s);
    return wide ? RunOf<Wide16>(gemm, dev, s) : RunOf<Narrow16>(gemm, dev, s);
  }
  if (gemm.c != nullptr) return wide ? RunOf<WideC>(gemm, dev, s) : RunOf<NarrowC>(gemm, dev, s);
  if (gemm.bf16_out) return wide ? RunOf<WideBf16>(gemm, dev, s) : RunOf<NarrowBf16>(gemm, dev, s);
  return wide ? RunOf<Wide>(gemm, dev, s) : RunOf<Narrow>(gemm, dev, s);
}

#else

bool Available() { return false; }
int TileRows(int /*m*/, int /*n*/, int /*k*/) { return 0; }
std::size_t Workspace(int /*m*/, int /*n*/, int /*k*/, bool /*residual*/, int /*tile_m*/,
                      bool /*bf16_out*/) {
  return 0;
}
int Run(const Gemm& /*gemm*/, void* /*stream*/) { return 1; }

#endif  // defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)

}  // namespace llmp::kernels::decode::fp8
