// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The grouped routed EXL3 product (grouped_moe.h): llmpalooza's routing,
// gather, argument and scatter kernels around upstream's batched
// reconstruction (passed in as a kernel pointer) and CUTLASS's grouped GEMM
// (CUTLASS 2.x GemmGrouped, device-only scheduling: no host problem sizes).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <format>
#include <string>
#include <utility>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/device/gemm_grouped.h"
#include "cutlass/gemm/kernel/default_gemm_grouped.h"
#include "execution/registry.h"
#include "kernels/exl3/grouped_moe.h"

namespace llmp::kernels::exl3::grouped {
namespace {

// Three stages (MmaMultistage cp.async) keep shared memory <= 50 KiB (2 CTAs/SM
// on GB10's 101 KiB SMEM). 64x128x32 (WarpShape 32x64x32) avoids wasting 50-75%
// of M rows when avg_m_e <= 64; 128x128x32 (WarpShape 64x64x32) gives 2x M
// reuse for larger per-expert row counts. Prepare() opts into >48 KiB before
// capture.
template <class Out, int kOutAlign, int kTileM, int kWarpM>
using GroupedGemm =
    cutlass::gemm::device::GemmGrouped<typename cutlass::gemm::kernel::DefaultGemmGrouped<
        cutlass::half_t, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 8,
        cutlass::half_t, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 8, Out,
        cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<kTileM, 128, 32>, cutlass::gemm::GemmShape<kWarpM, 64, 32>,
        cutlass::gemm::GemmShape<16, 8, 16>,
        cutlass::epilogue::thread::LinearCombination<Out, kOutAlign, float, float>,
        cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle, 3,
        cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::GemmKernel>;
using Gemm128 = GroupedGemm<float, 4, 128, 64>;
using Gemm64 = GroupedGemm<float, 4, 64, 32>;
using GemmBF16_128 = GroupedGemm<cutlass::bfloat16_t, 8, 128, 64>;
using GemmBF16_64 = GroupedGemm<cutlass::bfloat16_t, 8, 64, 32>;

constexpr unsigned kRouteThreads = 1024;

// Whether device `dev` supports programmatic dependent launch, by the central
// capability probe (execution::FeaturesForArch), never its architecture.
bool DeviceSupportsPdl(int dev) {
  int major = 0;
  int minor = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return (execution::FeaturesForArch(static_cast<std::uint32_t>((major * 10) + minor)) &
          execution::kPdl) != 0U;
}

// Helper to launch a kernel with Programmatic Dependent Launch (PDL) where the
// device supports it and its image carries the grid-dependency code.
template <typename Kernel, typename... Args>
cudaError_t LaunchWithPdl(Kernel kernel, dim3 grid, dim3 block, std::size_t smem,
                          cudaStream_t stream, Args&&... args) {
  static std::atomic<int> pdl_by_device[16]{};
  bool use_pdl = false;
  int dev = -1;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16) {
    int state = pdl_by_device[dev].load(std::memory_order_relaxed);
    if (state == 0) {
      cudaFuncAttributes attrs{};
      const bool ok = DeviceSupportsPdl(dev) && cudaFuncGetAttributes(&attrs, kernel) == cudaSuccess &&
                      attrs.binaryVersion >= 90 && attrs.ptxVersion >= 90;
      state = ok ? 2 : 1;
      pdl_by_device[dev].store(state, std::memory_order_relaxed);
    }
    use_pdl = state == 2;
  } else {
    cudaFuncAttributes attrs{};
    use_pdl = dev >= 0 && DeviceSupportsPdl(dev) &&
              cudaFuncGetAttributes(&attrs, kernel) == cudaSuccess && attrs.binaryVersion >= 90 &&
              attrs.ptxVersion >= 90;
  }
  if (use_pdl) {
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = smem;
    config.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &attr;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, kernel, std::forward<Args>(args)...);
  }
  kernel<<<grid, block, smem, stream>>>(std::forward<Args>(args)...);
  return cudaGetLastError();
}

template <class T>
T* At(std::uint64_t base, std::uint64_t offset) {
  return reinterpret_cast<T*>(static_cast<std::uintptr_t>(base + offset));
}

// Counts, offsets, the sorted rows' inputs and each pair's sorted row.
__global__ void __launch_bounds__(kRouteThreads)
    RouteKernel(const std::int32_t* ids, std::uint64_t ids_stride, int used, int tokens,
                int experts, bool per_pair_input, std::int32_t* offsets, std::int32_t* slot_of,
                std::int32_t* pair_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  __shared__ std::int32_t count[kMaxExperts];
  __shared__ std::int32_t runs[kRouteThreads];
  const std::uint32_t pairs = static_cast<std::uint32_t>(used) * static_cast<std::uint32_t>(tokens);
  for (int e = static_cast<int>(threadIdx.x); e < experts; e += blockDim.x) count[e] = 0;
  __syncthreads();
  for (std::uint32_t p = threadIdx.x; p < pairs; p += blockDim.x) {
    const std::uint32_t t = p / static_cast<std::uint32_t>(used),
                        j = p % static_cast<std::uint32_t>(used);
    const std::int32_t e = ids[(static_cast<std::uint64_t>(t) * ids_stride) + j];
    if (e >= 0 && e < experts) atomicAdd(&count[e], 1);
  }
  __syncthreads();
  // Each thread a run of experts; an exclusive scan of the runs' pairs.
  const int per = (experts + static_cast<int>(kRouteThreads) - 1) / static_cast<int>(kRouteThreads);
  const int first = min(experts, static_cast<int>(threadIdx.x) * per);
  const int last = min(experts, first + per);
  std::int32_t mine = 0;
  for (int e = first; e < last; ++e) mine += count[e];
  runs[threadIdx.x] = mine;
  __syncthreads();
  for (unsigned offset = 1; offset < kRouteThreads; offset <<= 1U) {
    const std::int32_t v = threadIdx.x >= offset ? runs[threadIdx.x - offset] : 0;
    __syncthreads();
    runs[threadIdx.x] += v;
    __syncthreads();
  }
  std::int32_t at = runs[threadIdx.x] - mine;
  for (int e = first; e < last; ++e) {
    offsets[e] = at;
    const std::int32_t c = count[e];
    count[e] = at;  // now the expert's cursor
    at += c;
  }
  if (threadIdx.x == kRouteThreads - 1) offsets[experts] = runs[kRouteThreads - 1];
  __syncthreads();
  for (std::uint32_t p = threadIdx.x; p < pairs; p += blockDim.x) {
    const std::uint32_t t = p / static_cast<std::uint32_t>(used),
                        j = p % static_cast<std::uint32_t>(used);
    const std::int32_t e = ids[(static_cast<std::uint64_t>(t) * ids_stride) + j];
    if (e < 0 || e >= experts) {
      slot_of[p] = -1;
      continue;
    }
    const std::int32_t s = atomicAdd(&count[e], 1);
    slot_of[p] = s;
    pair_rows[s] = static_cast<std::int32_t>(per_pair_input ? p : t);
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// a[s, :] = RN F16 of input row pair_rows[s], 8 values a thread; and the
// experts' pointer tables (block 0's threads, strided).
template <bool kF32>
__global__ void GatherKernel(const void* x, const std::int32_t* offsets,
                             const std::int32_t* pair_rows, int experts, int k, __half* a,
                             std::uint64_t trellis, std::uint64_t suh, std::uint64_t svh,
                             std::uint64_t trellis_pitch, std::uint64_t suh_pitch,
                             std::uint64_t svh_pitch, std::uint64_t* tables) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  if (blockIdx.y == 0) {
    for (int e = static_cast<int>(threadIdx.x + (blockIdx.x * blockDim.x)); e < experts;
         e += static_cast<int>(blockDim.x * gridDim.x)) {
      tables[e] = trellis + (static_cast<std::uint64_t>(e) * trellis_pitch);
      tables[experts + e] = suh + (static_cast<std::uint64_t>(e) * suh_pitch);
      tables[(2 * experts) + e] = svh + (static_cast<std::uint64_t>(e) * svh_pitch);
    }
  }
  const auto rows = static_cast<std::uint32_t>(offsets[experts]);
  const std::uint32_t vectors = static_cast<std::uint32_t>(k) / 8U;
  const std::uint64_t total = static_cast<std::uint64_t>(rows) * vectors;
  for (std::uint64_t i = threadIdx.x + (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) +
                         (static_cast<std::uint64_t>(blockIdx.y) * blockDim.x * gridDim.x);
       i < total; i += static_cast<std::uint64_t>(blockDim.x) * gridDim.x * gridDim.y) {
    const auto s = static_cast<std::uint32_t>(i / vectors);
    const auto v = static_cast<std::uint32_t>(i % vectors);
    const auto row = static_cast<std::uint64_t>(pair_rows[s]);
    __align__(16) __half out[8];
    if constexpr (kF32) {
      const float4* src = reinterpret_cast<const float4*>(static_cast<const float*>(x) +
                                                          (row * static_cast<std::uint64_t>(k))) +
                          (2U * v);
      const float4 lo = src[0], hi = src[1];
      out[0] = __float2half_rn(lo.x);
      out[1] = __float2half_rn(lo.y);
      out[2] = __float2half_rn(lo.z);
      out[3] = __float2half_rn(lo.w);
      out[4] = __float2half_rn(hi.x);
      out[5] = __float2half_rn(hi.y);
      out[6] = __float2half_rn(hi.z);
      out[7] = __float2half_rn(hi.w);
    } else {
      *reinterpret_cast<uint4*>(out) = reinterpret_cast<const uint4*>(
          static_cast<const __half*>(x) + (row * static_cast<std::uint64_t>(k)))[v];
    }
    reinterpret_cast<uint4*>(a +
                             (static_cast<std::uint64_t>(s) * static_cast<std::uint64_t>(k)))[v] =
        *reinterpret_cast<const uint4*>(out);
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Group g of the batch [first, first + count): expert first + g's rows.
__global__ void ArgsKernel(const std::int32_t* offsets, int first, int count, int k, int n,
                           const __half* a, const __half* w, void* ys, std::uint64_t ys_elem_bytes,
                           cutlass::gemm::GemmCoord* problems, std::uint64_t* ptrs,
                           std::int64_t* lds) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  for (int g = static_cast<int>(threadIdx.x); g < count; g += static_cast<int>(blockDim.x)) {
    const std::int32_t lo = offsets[first + g], hi = offsets[first + g + 1];
    problems[g] = cutlass::gemm::GemmCoord(hi - lo, n, k);
    ptrs[g] = reinterpret_cast<std::uint64_t>(a + (static_cast<std::uint64_t>(lo) * k));
    ptrs[count + g] = reinterpret_cast<std::uint64_t>(
        w + (static_cast<std::uint64_t>(g) * static_cast<std::uint64_t>(k) * n));
    ptrs[(2 * count) + g] = reinterpret_cast<std::uint64_t>(
        static_cast<std::uint8_t*>(ys) + (static_cast<std::uint64_t>(lo) * n * ys_elem_bytes));
    lds[g] = k;
    lds[count + g] = n;
    lds[(2 * count) + g] = n;
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// y[p, :] = ys[slot_of[p], :] in the output's type, zeros for a dropped pair; 4 values a thread.
template <OutputType kOut>
__global__ void ScatterKernel(const void* ys, const std::int32_t* slot_of, std::uint32_t pairs,
                              int n, void* y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  const std::uint32_t vectors = static_cast<std::uint32_t>(n) / 4U;
  const std::uint64_t total = static_cast<std::uint64_t>(pairs) * vectors;
  for (std::uint64_t i = threadIdx.x + (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x);
       i < total; i += static_cast<std::uint64_t>(blockDim.x) * gridDim.x) {
    const auto p = static_cast<std::uint32_t>(i / vectors);
    const auto v = static_cast<std::uint32_t>(i % vectors);
    const std::int32_t s = slot_of[p];
    if constexpr (kOut == OutputType::kBF16) {
      uint2 value = make_uint2(0U, 0U);
      if (s >= 0) {
        value = reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(ys) +
                                               (static_cast<std::uint64_t>(s) * n))[v];
      }
      uint2* const dst =
          reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(y) +
                                   (static_cast<std::uint64_t>(p) * n)) +
          v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if (pairs >= 512U) {
        __stcs(dst, value);
      } else {
        *dst = value;
      }
#else
      *dst = value;
#endif
    } else {
      float4 value = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
      if (s >= 0) {
        value = reinterpret_cast<const float4*>(static_cast<const float*>(ys) +
                                                (static_cast<std::uint64_t>(s) * n))[v];
      }
      if constexpr (kOut == OutputType::kF32) {
        float4* const dst =
            reinterpret_cast<float4*>(static_cast<float*>(y) +
                                      (static_cast<std::uint64_t>(p) * n)) +
            v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (pairs >= 512U) {
          __stcs(dst, value);
        } else {
          *dst = value;
        }
#else
        *dst = value;
#endif
      } else {
        __align__(8) __half h[4] = {__float2half_rn(value.x), __float2half_rn(value.y),
                                    __float2half_rn(value.z), __float2half_rn(value.w)};
        uint2* const dst =
            reinterpret_cast<uint2*>(static_cast<__half*>(y) +
                                     (static_cast<std::uint64_t>(p) * n)) +
            v;
        const uint2 packed = *reinterpret_cast<const uint2*>(h);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (pairs >= 512U) {
          __stcs(dst, packed);
        } else {
          *dst = packed;
        }
#else
        *dst = packed;
#endif
      }
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <class Gemm>
int Blocks() {
  const int smem = static_cast<int>(sizeof(typename Gemm::GemmKernel::SharedStorage));
  if (smem >= (48 << 10) &&
      cudaFuncSetAttribute(cutlass::Kernel<typename Gemm::GemmKernel>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess)
    return 0;
  return Gemm::maximum_active_blocks();
}

template <class Gemm, class Out>
std::string RunGemm(cutlass::gemm::GemmCoord* problems, int count, std::uint64_t* ptrs,
                    std::int64_t* lds, int sms, int blocks_per_sm, cudaStream_t stream) {
  typename Gemm::EpilogueOutputOp::Params epilogue(1.0F, 0.0F);
  auto* pa = reinterpret_cast<cutlass::half_t**>(ptrs);
  auto* pb = reinterpret_cast<cutlass::half_t**>(ptrs + count);
  auto* pd = reinterpret_cast<Out**>(ptrs + (2 * count));
  typename Gemm::Arguments arguments(problems, count, sms * blocks_per_sm, epilogue, pa, pb, pd, pd,
                                     lds, lds + count, lds + (2 * count), lds + (2 * count));
  Gemm gemm;
  if (gemm.initialize(arguments, nullptr, stream) != cutlass::Status::kSuccess)
    return "grouped EXL3 MoE: CUTLASS refused the grouped GEMM";
  // run() reads and clears the launch error itself: report its status.
  if (const auto status = gemm.run(stream); status != cutlass::Status::kSuccess)
    return std::format("grouped EXL3 MoE: grouped GEMM: {}", cutlassGetStatusString(status));
  return {};
}

std::string Error(const char* what, cudaError_t error) {
  return std::format("grouped EXL3 MoE: {}: {}", what, cudaGetErrorString(error));
}

}  // namespace

std::string Check(const Operands& o) {
  const std::uint64_t pairs =
      static_cast<std::uint64_t>(o.used) * static_cast<std::uint64_t>(o.tokens);
  if (o.k < 128 || o.n < 128 || o.k % 128 != 0 || o.n % 128 != 0 || o.experts < 1 ||
      o.experts > kMaxExperts || o.used < 1 || o.tokens < 1 || pairs > INT32_MAX ||
      (o.x_lanes != 1 && o.x_lanes != o.used) ||
      o.ids_stride < static_cast<std::uint64_t>(o.used) || o.batch < 1 || o.batch > o.experts ||
      o.batch != BatchExperts(o.experts, o.k, o.n, o.l2_bytes) || o.reconstruct == nullptr)
    return std::format("grouped EXL3 MoE: k {} n {} experts {} used {} tokens {} lanes {} batch {}",
                       o.k, o.n, o.experts, o.used, o.tokens, o.x_lanes, o.batch);
  // CUTLASS's GemmCoord and the kernels index rows by int: a sorted row's elements must fit.
  if (pairs * static_cast<std::uint64_t>(o.k) > INT32_MAX * 8ULL ||
      static_cast<std::uint64_t>(o.k) * static_cast<std::uint64_t>(o.n) > INT32_MAX)
    return "grouped EXL3 MoE: dimensions exceed the kernels' indexing";
  const auto l = ScratchLayout(o.experts, o.used, o.tokens, o.k, o.n, o.batch, o.y_type);
  if (o.scratch % kAlign != 0 || o.scratch_bytes < l.total)
    return std::format("grouped EXL3 MoE: scratch {} bytes, {} needed", o.scratch_bytes, l.total);
  if (o.x % 16 != 0 || o.y % 16 != 0 || o.ids % 4 != 0 || o.trellis % 16 != 0 || o.suh % 16 != 0 ||
      o.svh % 16 != 0 || o.trellis_pitch % 16 != 0 || o.suh_pitch % 16 != 0 ||
      o.svh_pitch % 16 != 0)
    return "grouped EXL3 MoE: operand alignment";
  return {};
}

bool Prepare(GemmBlocks* blocks) {
  blocks->m128 = Blocks<Gemm128>();
  blocks->m64 = Blocks<Gemm64>();
  blocks->bf16_128 = Blocks<GemmBF16_128>();
  blocks->bf16_64 = Blocks<GemmBF16_64>();
  return blocks->m128 > 0 && blocks->m64 > 0 && blocks->bf16_128 > 0 && blocks->bf16_64 > 0;
}

static_assert(sizeof(typename Gemm128::GemmKernel::SharedStorage) <= (50U << 10U));
static_assert(sizeof(typename Gemm64::GemmKernel::SharedStorage) <= (50U << 10U));
static_assert(sizeof(typename GemmBF16_128::GemmKernel::SharedStorage) <= (50U << 10U));
static_assert(sizeof(typename GemmBF16_64::GemmKernel::SharedStorage) <= (50U << 10U));

std::string Run(const Operands& o, int sms, GemmBlocks blocks, void* stream_handle, bool* queued) {
  *queued = false;
  if (auto checked = Check(o); !checked.empty()) return checked;
  if (sms < 1 || blocks.m128 < 1 || blocks.m64 < 1 || blocks.bf16_128 < 1 || blocks.bf16_64 < 1)
    return "grouped EXL3 MoE: no co-resident GEMM blocks";
  auto stream = static_cast<cudaStream_t>(stream_handle);
  const auto l = ScratchLayout(o.experts, o.used, o.tokens, o.k, o.n, o.batch, o.y_type);
  const std::uint64_t s = o.scratch;
  const std::uint32_t pairs =
      static_cast<std::uint32_t>(o.used) * static_cast<std::uint32_t>(o.tokens);
  const bool use_m64 =
      static_cast<std::uint64_t>(pairs) <= 64ULL * static_cast<std::uint64_t>(o.experts);
  const bool out_bf16 = o.y_type == OutputType::kBF16;
  const std::uint64_t ys_elem_bytes = out_bf16 ? 2U : 4U;
  auto* offsets = At<std::int32_t>(s, l.offsets);
  auto* slot_of = At<std::int32_t>(s, l.slot_of);
  auto* pair_rows = At<std::int32_t>(s, l.pair_rows);
  auto* tables = At<std::uint64_t>(s, l.tables);
  auto* a = At<__half>(s, l.a);
  void* ys = At<void>(s, l.ys);
  auto* w = At<__half>(s, l.w);
  auto* problems = At<cutlass::gemm::GemmCoord>(s, l.problems);
  auto* ptrs = At<std::uint64_t>(s, l.ptrs);
  auto* lds = At<std::int64_t>(s, l.lds);

  if (cudaError_t e = LaunchWithPdl(RouteKernel, dim3(1), dim3(kRouteThreads), 0, stream,
                                    reinterpret_cast<const std::int32_t*>(o.ids), o.ids_stride,
                                    o.used, o.tokens, o.experts, o.x_lanes != 1, offsets, slot_of,
                                    pair_rows);
      e != cudaSuccess)
    return Error("route", e);
  *queued = true;
  {
    const std::uint64_t work =
        static_cast<std::uint64_t>(pairs) * (static_cast<unsigned>(o.k) / 8U);
    const unsigned grid_blocks =
        static_cast<unsigned>(std::min<std::uint64_t>((work + 255) / 256, 65535));
    const dim3 grid(std::max(grid_blocks, 1U), 1);
    const void* x = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(o.x));
    const cudaError_t e =
        o.x_f32
            ? LaunchWithPdl(GatherKernel<true>, grid, dim3(256), 0, stream, x, offsets, pair_rows,
                            o.experts, o.k, a, o.trellis, o.suh, o.svh, o.trellis_pitch,
                            o.suh_pitch, o.svh_pitch, tables)
            : LaunchWithPdl(GatherKernel<false>, grid, dim3(256), 0, stream, x, offsets, pair_rows,
                            o.experts, o.k, a, o.trellis, o.suh, o.svh, o.trellis_pitch,
                            o.suh_pitch, o.svh_pitch, tables);
    if (e != cudaSuccess) return Error("gather", e);
  }
  for (int first = 0; first < o.experts; first += o.batch) {
    const int count = std::min(o.batch, o.experts - first);
    {
      half* unpacked = reinterpret_cast<half*>(w);
      const std::uint64_t* packed = tables + first;
      const std::uint64_t* suh = tables + o.experts + first;
      const std::uint64_t* svh = tables + (2 * o.experts) + first;
      int blocks_n = o.n / 16;
      size_t stride = static_cast<size_t>(o.k) * static_cast<size_t>(o.n);
      void* args[] = {&unpacked, &packed, &suh, &svh, &blocks_n, &stride};
      const cudaError_t e =
          cudaLaunchKernel(o.reconstruct,
                           dim3(static_cast<unsigned>(o.n / 128), static_cast<unsigned>(o.k / 128),
                                static_cast<unsigned>(count)),
                           dim3(256), args, 0, stream);
      if (e != cudaSuccess) return Error("reconstruct", e);
    }
    if (cudaError_t e = LaunchWithPdl(ArgsKernel, dim3(1), dim3(256), 0, stream, offsets, first,
                                      count, o.k, o.n, a, w, ys, ys_elem_bytes, problems, ptrs,
                                      lds);
        e != cudaSuccess)
      return Error("arguments", e);
    std::string failed;
    if (out_bf16) {
      failed = use_m64 ? RunGemm<GemmBF16_64, cutlass::bfloat16_t>(problems, count, ptrs, lds, sms,
                                                                   blocks.bf16_64, stream)
                       : RunGemm<GemmBF16_128, cutlass::bfloat16_t>(problems, count, ptrs, lds, sms,
                                                                    blocks.bf16_128, stream);
    } else {
      failed = use_m64 ? RunGemm<Gemm64, float>(problems, count, ptrs, lds, sms, blocks.m64, stream)
                       : RunGemm<Gemm128, float>(problems, count, ptrs, lds, sms, blocks.m128,
                                                 stream);
    }
    if (!failed.empty()) return failed;
  }
  {
    const std::uint64_t work =
        static_cast<std::uint64_t>(pairs) * (static_cast<unsigned>(o.n) / 4U);
    const unsigned grid_blocks =
        static_cast<unsigned>(std::min<std::uint64_t>((work + 255) / 256, 65535));
    void* y = reinterpret_cast<void*>(static_cast<std::uintptr_t>(o.y));
    cudaError_t e = cudaSuccess;
    if (o.y_type == OutputType::kF32) {
      e = LaunchWithPdl(ScatterKernel<OutputType::kF32>, dim3(std::max(grid_blocks, 1U)), dim3(256),
                        0, stream, ys, slot_of, pairs, o.n, y);
    } else if (o.y_type == OutputType::kBF16) {
      e = LaunchWithPdl(ScatterKernel<OutputType::kBF16>, dim3(std::max(grid_blocks, 1U)),
                        dim3(256), 0, stream, ys, slot_of, pairs, o.n, y);
    } else {
      e = LaunchWithPdl(ScatterKernel<OutputType::kF16>, dim3(std::max(grid_blocks, 1U)), dim3(256),
                        0, stream, ys, slot_of, pairs, o.n, y);
    }
    if (e != cudaSuccess) return Error("scatter", e);
  }
  return {};
}

}  // namespace llmp::kernels::exl3::grouped
