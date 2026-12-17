// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The heavy-expert tier of the fused EXL3 MoE prefill (heavy_moe.h).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <format>
#include <string>
#include <utility>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/device/gemm_grouped.h"
#include "cutlass/gemm/kernel/default_gemm_grouped.h"
#include "execution/registry.h"
#include "kernels/exl3/heavy_moe.h"

namespace llmp::kernels::exl3::heavy {
namespace {

// D2f-2b's grouped GEMM (grouped_moe.cu), tuned for GB10 (3 stages
// MmaMultistage cp.async <= 50 KiB SMEM -> 2 CTAs/SM on GB10's 101 KiB SMEM):
// F16 row-major A and B, F32 accumulation; F16 out for gate/up, F32 out for
// down. 64x128x32 (WarpShape 32x64x32) serves avg_m_e <= 64 when heavy_rows < 64;
// 128x128x32 (WarpShape 64x64x32) serves larger per-expert row counts.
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
using GemmF16_128 = GroupedGemm<cutlass::half_t, 8, 128, 64>;
using GemmF16_64 = GroupedGemm<cutlass::half_t, 8, 64, 32>;
static_assert(sizeof(typename GemmF16_128::GemmKernel::SharedStorage) <= (50U << 10U));
static_assert(sizeof(typename GemmF16_64::GemmKernel::SharedStorage) <= (50U << 10U));

constexpr unsigned kPlanThreads = 1024;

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

// Lists the experts above `rows` rows in expert order, their number, their
// pointer tables (the fused preparation's, by list entry), and an interleaved
// [gate, up] trellis pointer table (`gu_packed`, length `2 * live`) so a single
// reconstruction kernel launch decodes both gate and up slabs.
__global__ void __launch_bounds__(kPlanThreads)
    PlanKernel(const std::int64_t* count, int experts, int rows, const std::uint64_t* tables,
               std::int32_t* list, std::int32_t* live, std::int32_t* live2,
               std::uint64_t* heavy_tables, std::uint64_t* gu_packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  __shared__ std::int32_t warp_sums[kPlanThreads / 32];
  __shared__ std::int32_t base;
  if (threadIdx.x == 0) base = 0;
  __syncthreads();
  const unsigned lane = threadIdx.x % 32U, warp = threadIdx.x / 32U;
  for (int first = 0; first < experts; first += static_cast<int>(kPlanThreads)) {
    const int e = first + static_cast<int>(threadIdx.x);
    const bool heavy = e < experts && count[e] > rows;
    const unsigned ballot = __ballot_sync(0xffffffffU, heavy);
    if (lane == 0) warp_sums[warp] = __popc(ballot);
    __syncthreads();
    std::int32_t before = base;
    for (unsigned w = 0; w < warp; ++w) before += warp_sums[w];
    if (heavy) list[before + __popc(ballot & ((1U << lane) - 1U))] = e;
    __syncthreads();
    if (threadIdx.x == 0)
      for (unsigned w = 0; w < kPlanThreads / 32U; ++w) base += warp_sums[w];
    __syncthreads();
  }
  const std::int32_t n = base;
  if (threadIdx.x == 0) {
    *live = n;
    *live2 = 2 * n;
  }
  const auto e_count = static_cast<std::uint32_t>(experts);
  for (std::uint32_t i = threadIdx.x; i < 9U * static_cast<std::uint32_t>(n); i += blockDim.x) {
    const std::uint32_t table = i / static_cast<std::uint32_t>(n),
                        h = i % static_cast<std::uint32_t>(n);
    const std::uint64_t ptr = tables[(table * e_count) + static_cast<std::uint32_t>(list[h])];
    heavy_tables[(table * e_count) + h] = ptr;
    if (table == 0U) gu_packed[2U * h] = ptr;
    if (table == 3U) gu_packed[(2U * h) + 1U] = ptr;
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

constexpr float kHadScale = 0.088388347648318447F;  // 1 / sqrt(128)

// The 128-point Sylvester Hadamard transform of a warp's 128 values, lane l
// holding elements 4l to 4l + 3 (unnormalized).
__device__ __forceinline__ void Hadamard128(float (&v)[4], unsigned lane) {
  float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
  v[0] = a + c;
  v[1] = b + d;
  v[2] = a - c;
  v[3] = b - d;
#pragma unroll
  for (unsigned m = 1; m < 32; m <<= 1U) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float other = __shfl_xor_sync(0xffffffffU, v[j], static_cast<int>(m));
      v[j] = (lane & m) != 0U ? other - v[j] : v[j] + other;
    }
  }
}

__device__ __forceinline__ void Load4(const __half* p, float (&v)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  v[0] = lo.x;
  v[1] = lo.y;
  v[2] = hi.x;
  v[3] = hi.y;
}

__device__ __forceinline__ void Store4(__half* p, const float (&v)[4]) {
  uint2 raw;
  *reinterpret_cast<__half2*>(&raw.x) = __floats2half2_rn(v[0], v[1]);
  *reinterpret_cast<__half2*>(&raw.y) = __floats2half2_rn(v[2], v[3]);
  *reinterpret_cast<uint2*>(p) = raw;
}

constexpr unsigned kWarps = 8;  // warps a block of the row kernels
// Experts a launch spreads over its grid at once (grid y or z); each block
// loops over the rest, so entries the call did not fill cost little.
constexpr int kSpread = 8;

// Each heavy expert's input rows in [first, first + batch) into packed F16
// [batch_rows, width] slabs `a_g` and `a_u` (indexed by `batch_slot`), rotated
// into each projection's basis: H128(x . suh) / sqrt(128) per 128 columns.
// Packing per batch keeps a_g/a_u hot in L2 for the immediately following gate/up GEMMs.
__global__ void __launch_bounds__(kWarps * 32)
    GatherKernel(const __half* x, const std::int64_t* count, const std::int64_t* slot_base,
                 const std::int64_t* batch_slot, const std::int64_t* token_sorted,
                 const std::int32_t* list, const std::int32_t* live, const std::uint64_t* tables,
                 int experts, int first, int batch, int width, __half* a_g_buf, __half* a_u_buf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  const int n = min(first + batch, *live);
  if (first < n) {
    for (int h = first + static_cast<int>(blockIdx.y); h < n; h += static_cast<int>(gridDim.y)) {
      const std::int32_t e = list[h];
      const std::int64_t rows = count[e], base = slot_base[e], bs = batch_slot[h - first];
      const auto e_count = static_cast<std::uint64_t>(experts);
      const auto* suh_g = reinterpret_cast<const __half*>(tables[(1U * e_count) + h]);
      const auto* suh_u = reinterpret_cast<const __half*>(tables[(4U * e_count) + h]);
      __half* a_g = a_g_buf + (static_cast<std::uint64_t>(bs) * static_cast<std::uint64_t>(width));
      __half* a_u = a_u_buf + (static_cast<std::uint64_t>(bs) * static_cast<std::uint64_t>(width));
      const unsigned lane = threadIdx.x % 32U;
      const std::uint64_t chunks = static_cast<std::uint64_t>(width) / 128U;
      const std::uint64_t total = static_cast<std::uint64_t>(rows) * chunks;
      for (std::uint64_t i = (static_cast<std::uint64_t>(blockIdx.x) * kWarps) + (threadIdx.x / 32U);
           i < total; i += static_cast<std::uint64_t>(gridDim.x) * kWarps) {
        const std::uint64_t r = i / chunks, c = i % chunks;
        const auto t = static_cast<std::uint64_t>(token_sorted[base + static_cast<std::int64_t>(r)]);
        const std::uint64_t col = (c * 128U) + (4U * lane);
        float xv[4], sg[4], su[4], g[4], u[4];
        Load4(x + (t * static_cast<std::uint64_t>(width)) + col, xv);
        Load4(suh_g + col, sg);
        Load4(suh_u + col, su);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          g[j] = xv[j] * sg[j];
          u[j] = xv[j] * su[j];
        }
        Hadamard128(g, lane);
        Hadamard128(u, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          g[j] *= kHadScale;
          u[j] *= kHadScale;
        }
        const std::uint64_t at = (r * static_cast<std::uint64_t>(width)) + col;
        Store4(a_g + at, g);
        Store4(a_u + at, u);
      }
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Gate/up's GEMM problems of list entries [first, first + batch): gate's
// entry g, up's batch + g; past `live` an empty problem. `w` holds interleaved
// [gate_0, up_0, gate_1, up_1, ...] slabs written by one fused reconstruct launch.
// `batch_slot[g]` packs each batch's a_g/a_u/g/u rows from offset 0 so every batch
// reuses the same L2-hot prefix.
__global__ void ArgsGateUpKernel(const std::int64_t* count, const std::int32_t* list,
                                 const std::int32_t* live, int first, int batch, int width,
                                 int hidden, const __half* a_g_buf, const __half* a_u_buf,
                                 const __half* w, __half* g_out, __half* u_out,
                                 std::int64_t* batch_slot, cutlass::gemm::GemmCoord* problems,
                                 std::uint64_t* ptrs, std::int64_t* lds) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  const int n = *live;
  if (threadIdx.x == 0) {
    std::int64_t acc = 0;
    for (int g = 0; g < batch; ++g) {
      batch_slot[g] = acc;
      const int h = first + g;
      if (h < n) acc += count[list[h]];
    }
  }
  __syncthreads();
  const auto wf = static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(hidden);
  for (int g = static_cast<int>(threadIdx.x); g < batch; g += static_cast<int>(blockDim.x)) {
    const int h = first + g;
    const std::int64_t m = h < n ? count[list[h]] : 0;
    const std::int64_t bs = batch_slot[g];
    for (int p = 0; p < 2; ++p) {
      const int j = (p * batch) + g;
      problems[j] = cutlass::gemm::GemmCoord(static_cast<int>(m), hidden, width);
      ptrs[j] = reinterpret_cast<std::uint64_t>((p == 0 ? a_g_buf : a_u_buf) +
                                                (static_cast<std::uint64_t>(bs) * width));
      ptrs[(2 * batch) + j] = reinterpret_cast<std::uint64_t>(
          w + (((2ULL * static_cast<std::uint64_t>(g)) + static_cast<std::uint64_t>(p)) * wf));
      ptrs[(4 * batch) + j] = reinterpret_cast<std::uint64_t>(
          (p == 0 ? g_out : u_out) + (static_cast<std::uint64_t>(bs) * hidden));
      lds[j] = width;
      lds[(2 * batch) + j] = hidden;
      lds[(4 * batch) + j] = hidden;
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Down's GEMM problems: the GLU rows times expert g's [hidden, width] slab,
// F16 into the expert's slots.
__global__ void ArgsDownKernel(const std::int64_t* count, const std::int64_t* slot_base,
                               const std::int32_t* list, const std::int32_t* live,
                               const std::int64_t* batch_slot, int first, int batch, int width,
                               int hidden, const __half* w, const __half* act, __half* slots,
                               cutlass::gemm::GemmCoord* problems, std::uint64_t* ptrs,
                               std::int64_t* lds) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  const int n = *live;
  const auto wf = static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(hidden);
  for (int g = static_cast<int>(threadIdx.x); g < batch; g += static_cast<int>(blockDim.x)) {
    const int h = first + g;
    std::int64_t m = 0, s = 0;
    if (h < n) {
      m = count[list[h]];
      s = slot_base[list[h]];
    }
    const std::int64_t bs = batch_slot[g];
    problems[g] = cutlass::gemm::GemmCoord(static_cast<int>(m), width, hidden);
    ptrs[g] = reinterpret_cast<std::uint64_t>(act + (static_cast<std::uint64_t>(bs) * hidden));
    ptrs[batch + g] = reinterpret_cast<std::uint64_t>(w + (static_cast<std::uint64_t>(g) * wf));
    ptrs[(2 * batch) + g] = reinterpret_cast<std::uint64_t>(slots + (s * width));
    lds[g] = hidden;
    lds[batch + g] = width;
    lds[(2 * batch) + g] = width;
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ float ActGlu(float g, float u, int act, float limit) {
  if (act == 3) {
    if (limit != 0.0F) {
      g = fminf(g, limit);
      u = fminf(fmaxf(u, -limit), limit);
    }
    return (u + 1.0F) * (g * (1.0F / (1.0F + __expf(-1.702F * g))));
  }
  if (act == 6) {
    if (limit != 0.0F) {
      g = fminf(g, limit);
      u = fminf(fmaxf(u, -limit), limit);
    }
    return (g / (1.0F + __expf(-g))) * u;
  }
  if (act == 0) return (g / (1.0F + __expf(-g))) * u;
  const float t = 0.7978845608028654F * (g + (0.044715F * g * g * g));
  return (0.5F * g * (1.0F + tanhf(t))) * u;
}

__device__ __forceinline__ float LoadBiasElem(const void* base, bool f32, std::uint64_t idx) {
  return f32 ? static_cast<const float*>(base)[idx]
             : __half2float(static_cast<const __half*>(base)[idx]);
}

// The fused kernel's step between its products, per 128 columns of a row:
// gate's and up's output rotations (H128, svh, 1 / sqrt(128)), optional biases,
// the GLU (zeroed past logical_hidden), and down's input rotation (suh, H128,
// 1 / sqrt(128)), F16 into gate's rows.
__global__ void __launch_bounds__(kWarps * 32)
    GluKernel(const std::int64_t* count, const std::int64_t* batch_slot, const std::int32_t* list,
              const std::int32_t* live, const std::uint64_t* tables, int experts, int first,
              int batch, int hidden, int logical_hidden, int act, float act_limit,
              const void* g_bias, const void* u_bias, bool bias_f32, __half* g, const __half* u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  const int n = min(first + batch, *live);
  if (first < n) {
    const auto lf = static_cast<std::uint64_t>(logical_hidden > 0 ? logical_hidden : hidden);
    for (int h = first + static_cast<int>(blockIdx.y); h < n; h += static_cast<int>(gridDim.y)) {
      const std::int32_t e = list[h];
      const std::int64_t rows = count[e], s = batch_slot[h - first];
      const auto e_count = static_cast<std::uint64_t>(experts);
      const auto* svh_g = reinterpret_cast<const __half*>(tables[(2U * e_count) + h]);
      const auto* svh_u = reinterpret_cast<const __half*>(tables[(5U * e_count) + h]);
      const auto* suh_d = reinterpret_cast<const __half*>(tables[(7U * e_count) + h]);
      const std::uint64_t bias_row = static_cast<std::uint64_t>(e) * lf;
      const unsigned lane = threadIdx.x % 32U;
      const std::uint64_t chunks = static_cast<std::uint64_t>(hidden) / 128U;
      const std::uint64_t total = static_cast<std::uint64_t>(rows) * chunks;
      for (std::uint64_t i = (static_cast<std::uint64_t>(blockIdx.x) * kWarps) + (threadIdx.x / 32U);
           i < total; i += static_cast<std::uint64_t>(gridDim.x) * kWarps) {
        const std::uint64_t r = i / chunks, c = i % chunks;
        const std::uint64_t col = (c * 128U) + (4U * lane);
        const std::uint64_t at = ((static_cast<std::uint64_t>(s) + r) * hidden) + col;
        float gv[4], uv[4], sg[4], su[4], sd[4];
        Load4(g + at, gv);
        Load4(u + at, uv);
        Load4(svh_g + col, sg);
        Load4(svh_u + col, su);
        Load4(suh_d + col, sd);
        Hadamard128(gv, lane);
        Hadamard128(uv, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const std::uint64_t cj = col + static_cast<std::uint64_t>(j);
          if (cj < lf) {
            float gval = gv[j] * kHadScale * sg[j];
            float uval = uv[j] * kHadScale * su[j];
            if (g_bias != nullptr) gval += LoadBiasElem(g_bias, bias_f32, bias_row + cj);
            if (u_bias != nullptr) uval += LoadBiasElem(u_bias, bias_f32, bias_row + cj);
            gv[j] = ActGlu(gval, uval, act, act_limit) * sd[j];
          } else {
            gv[j] = 0.0F;
          }
        }
        Hadamard128(gv, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) gv[j] *= kHadScale;
        Store4(g + at, gv);
      }
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Down's output rotation per 128 columns of each slot row (H128, svh,
// 1 / sqrt(128)), optional down bias, times the row's routing weight, F16 in place.
__global__ void __launch_bounds__(kWarps * 32)
    OutKernel(const std::int64_t* count, const std::int64_t* slot_base, const std::int32_t* list,
              const std::int32_t* live, const std::uint64_t* tables, int experts, int first,
              int batch, int width, int logical_width, const void* d_bias, bool bias_f32,
              const __half* weight_sorted, __half* slots) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  const int n = min(first + batch, *live);
  if (first < n) {
    const auto lw = static_cast<std::uint64_t>(logical_width > 0 ? logical_width : width);
    for (int h = first + static_cast<int>(blockIdx.y); h < n; h += static_cast<int>(gridDim.y)) {
      const std::int32_t e = list[h];
      const std::int64_t rows = count[e], s = slot_base[e];
      const auto* svh_d =
          reinterpret_cast<const __half*>(tables[(8U * static_cast<std::uint64_t>(experts)) + h]);
      const std::uint64_t bias_row = static_cast<std::uint64_t>(e) * lw;
      const unsigned lane = threadIdx.x % 32U;
      const std::uint64_t chunks = static_cast<std::uint64_t>(width) / 128U;
      const std::uint64_t total = static_cast<std::uint64_t>(rows) * chunks;
      for (std::uint64_t i = (static_cast<std::uint64_t>(blockIdx.x) * kWarps) + (threadIdx.x / 32U);
           i < total; i += static_cast<std::uint64_t>(gridDim.x) * kWarps) {
        const std::uint64_t r = i / chunks, c = i % chunks;
        const std::uint64_t col = (c * 128U) + (4U * lane);
        __half* row = slots + ((static_cast<std::uint64_t>(s) + r) * width) + col;
        float v[4], sv[4];
        Load4(row, v);
        Load4(svh_d + col, sv);
        Hadamard128(v, lane);
        const float wt = __half2float(weight_sorted[s + static_cast<std::int64_t>(r)]);
        float out[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const std::uint64_t cj = col + static_cast<std::uint64_t>(j);
          float val = v[j] * sv[j] * kHadScale;
          if (d_bias != nullptr && cj < lw) val += LoadBiasElem(d_bias, bias_f32, bias_row + cj);
          out[j] = val * wt;
        }
        // Streaming store to F16 slots so final writes do not evict the next batch's L2 working set.
        uint2 raw;
        *reinterpret_cast<__half2*>(&raw.x) = __floats2half2_rn(out[0], out[1]);
        *reinterpret_cast<__half2*>(&raw.y) = __floats2half2_rn(out[2], out[3]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n"
                     :: "l"(reinterpret_cast<uint2*>(row)), "r"(raw.x), "r"(raw.y)
                     : "memory");
#else
        *reinterpret_cast<uint2*>(row) = raw;
#endif
      }
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

std::string Error(const char* what, cudaError_t error) {
  return std::format("heavy EXL3 MoE tier: {}: {}", what, cudaGetErrorString(error));
}

// Reconstructs `matrices` entries starting at `first` from `packed_base + first`
// in the rotated basis into consecutive [k, n] slabs at w.
cudaError_t ReconstructPtrs(const void* kernel, __half* w, const std::uint64_t* packed_base,
                            int first, int matrices, int k, int n, const std::int32_t* live,
                            int spread, cudaStream_t stream) {
  half* unpacked = reinterpret_cast<half*>(w);
  const std::uint64_t* packed = packed_base + first;
  int blocks_n = n / 16;
  std::size_t stride = static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
  const std::int32_t* live_count = live;
  int first_entry = first;
  int count = matrices;
  void* args[] = {&unpacked, &packed, &blocks_n, &stride, &live_count, &first_entry, &count};
  return cudaLaunchKernel(kernel,
                          dim3(static_cast<unsigned>(n / 128), static_cast<unsigned>(k / 16),
                               static_cast<unsigned>(std::min(matrices, spread))),
                          dim3(256), args, 0, stream);
}

template <class Gemm, class Out>
std::string RunGemm(cutlass::gemm::GemmCoord* problems, int count, std::uint64_t* ptrs,
                    std::int64_t* lds, int sms, int blocks, cudaStream_t stream) {
  typename Gemm::EpilogueOutputOp::Params epilogue(1.0F, 0.0F);
  auto* pa = reinterpret_cast<cutlass::half_t**>(ptrs);
  auto* pb = reinterpret_cast<cutlass::half_t**>(ptrs + count);
  auto* pd = reinterpret_cast<Out**>(ptrs + (2 * count));
  typename Gemm::Arguments arguments(problems, count, sms * blocks, epilogue, pa, pb, pd, pd, lds,
                                     lds + count, lds + (2 * count), lds + (2 * count));
  Gemm gemm;
  if (gemm.initialize(arguments, nullptr, stream) != cutlass::Status::kSuccess)
    return "heavy EXL3 MoE tier: CUTLASS refused the grouped GEMM";
  if (const auto status = gemm.run(stream); status != cutlass::Status::kSuccess)
    return std::format("heavy EXL3 MoE tier: grouped GEMM: {}", cutlassGetStatusString(status));
  return {};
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

}  // namespace

std::string Check(const Operands& o) {
  const std::uint64_t assignments =
      static_cast<std::uint64_t>(o.used) * static_cast<std::uint64_t>(o.tokens);
  if (o.width < 128 || o.hidden < 128 || o.width % 128 != 0 || o.hidden % 128 != 0 ||
      o.experts < 1 || o.experts > 4096 || o.used < 1 || o.tokens < 1 || assignments > INT32_MAX ||
      o.rows < 1 || (o.act != 0 && o.act != 1 && o.act != 3 && o.act != 6) ||
      o.batch != BatchExperts(o.experts, o.width, o.hidden, o.l2_bytes) ||
      Batches(o.experts, assignments, o.rows, o.batch) < 1 || o.reconstruct_gu == nullptr ||
      o.reconstruct_d == nullptr)
    return std::format(
        "heavy EXL3 MoE tier: width {} hidden {} experts {} used {} tokens {} rows {} batch {}",
        o.width, o.hidden, o.experts, o.used, o.tokens, o.rows, o.batch);
  const bool needs_limit = o.act == 3 || o.act == 6;
  if (!std::isfinite(o.act_limit) || (needs_limit && o.act_limit <= 0.0F) ||
      (!needs_limit && o.act_limit != 0.0F))
    return "heavy EXL3 MoE tier: activation limit is invalid";
  // CUTLASS's GemmCoord and the kernels' row indexing are int.
  if (static_cast<std::uint64_t>(o.width) * static_cast<std::uint64_t>(o.hidden) > INT32_MAX ||
      assignments * static_cast<std::uint64_t>(o.width) > INT32_MAX * 8ULL)
    return "heavy EXL3 MoE tier: dimensions exceed the kernels' indexing";
  const auto l = ScratchLayout(o.experts, assignments, o.width, o.hidden, o.batch);
  if (o.scratch % kAlign != 0 || o.scratch_bytes < l.total)
    return std::format("heavy EXL3 MoE tier: scratch {} bytes, {} needed", o.scratch_bytes,
                       l.total);
  if (o.count == 0 || o.slot_base == 0 || o.token_sorted == 0 || o.weight_sorted == 0 ||
      o.tables == 0 || o.x_half % 16 != 0 || o.x_half == 0 || o.slots % 16 != 0 || o.slots == 0)
    return "heavy EXL3 MoE tier: operand alignment";
  return {};
}

bool Prepare(GemmBlocks* blocks) {
  blocks->gu_128 = Blocks<GemmF16_128>();
  blocks->d_128 = blocks->gu_128;
  blocks->gu_64 = Blocks<GemmF16_64>();
  blocks->d_64 = blocks->gu_64;
  return blocks->gu_128 > 0 && blocks->d_128 > 0 && blocks->gu_64 > 0 && blocks->d_64 > 0;
}

std::string Plan(const Operands& o, void* stream_handle, bool* queued, std::int32_t* host_live,
                 void* ready_event) {
  *queued = false;
  if (auto checked = Check(o); !checked.empty()) return checked;
  auto stream = static_cast<cudaStream_t>(stream_handle);
  const std::uint64_t assignments =
      static_cast<std::uint64_t>(o.used) * static_cast<std::uint64_t>(o.tokens);
  const auto l = ScratchLayout(o.experts, assignments, o.width, o.hidden, o.batch);
  const std::uint64_t s = o.scratch;
  auto* list = At<std::int32_t>(s, l.list);
  auto* live = At<std::int32_t>(s, l.live);
  auto* live2 = At<std::int32_t>(s, l.live2);
  auto* tables = At<std::uint64_t>(s, l.tables);
  auto* gu_packed = At<std::uint64_t>(s, l.gu_packed);
  const auto* count = At<const std::int64_t>(o.count, 0);

  if (cudaError_t e = LaunchWithPdl(PlanKernel, dim3(1), dim3(kPlanThreads), 0, stream, count,
                                    o.experts, o.rows, At<const std::uint64_t>(o.tables, 0), list,
                                    live, live2, tables, gu_packed);
      e != cudaSuccess)
    return Error("plan", e);
  *queued = true;
  if (host_live != nullptr && ready_event != nullptr) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
      if (cudaError_t e = cudaMemcpyAsync(host_live, live, sizeof(std::int32_t),
                                          cudaMemcpyDeviceToHost, stream);
          e != cudaSuccess)
        return Error("copy live count", e);
      if (cudaError_t e = cudaEventRecord(static_cast<cudaEvent_t>(ready_event), stream);
          e != cudaSuccess)
        return Error("record live event", e);
    }
  }
  return {};
}

std::string RunPlanned(const Operands& o, int sms, GemmBlocks blocks, void* stream_handle,
                       bool* queued, const std::int32_t* host_live, void* ready_event) {
  *queued = false;
  if (auto checked = Check(o); !checked.empty()) return checked;
  if (sms < 1 || blocks.gu_128 < 1 || blocks.d_128 < 1 || blocks.gu_64 < 1 || blocks.d_64 < 1)
    return "heavy EXL3 MoE tier: no co-resident GEMM blocks";
  auto stream = static_cast<cudaStream_t>(stream_handle);
  const std::uint64_t assignments =
      static_cast<std::uint64_t>(o.used) * static_cast<std::uint64_t>(o.tokens);
  const bool use_m64 =
      o.rows < 64 && assignments <= 64ULL * static_cast<std::uint64_t>(o.experts);
  const auto l = ScratchLayout(o.experts, assignments, o.width, o.hidden, o.batch);
  const std::uint64_t s = o.scratch;
  auto* list = At<std::int32_t>(s, l.list);
  auto* live = At<std::int32_t>(s, l.live);
  auto* live2 = At<std::int32_t>(s, l.live2);
  auto* tables = At<std::uint64_t>(s, l.tables);
  auto* gu_packed = At<std::uint64_t>(s, l.gu_packed);
  auto* batch_slot = At<std::int64_t>(s, l.batch_slot);
  auto* a_g = At<__half>(s, l.a_g);
  auto* a_u = At<__half>(s, l.a_u);
  auto* g = At<__half>(s, l.g);
  auto* u = At<__half>(s, l.u);
  auto* w = At<__half>(s, l.w);
  auto* problems_gu = At<cutlass::gemm::GemmCoord>(s, l.problems_gu);
  auto* ptrs_gu = At<std::uint64_t>(s, l.ptrs_gu);
  auto* lds_gu = At<std::int64_t>(s, l.lds_gu);
  auto* problems_d = At<cutlass::gemm::GemmCoord>(s, l.problems_d);
  auto* ptrs_d = At<std::uint64_t>(s, l.ptrs_d);
  auto* lds_d = At<std::int64_t>(s, l.lds_d);
  const auto* count = At<const std::int64_t>(o.count, 0);
  const auto* slot_base = At<const std::int64_t>(o.slot_base, 0);
  const auto* token_sorted = At<const std::int64_t>(o.token_sorted, 0);
  const auto* weight_sorted = At<const __half>(o.weight_sorted, 0);
  auto* slots = At<__half>(o.slots, 0);
  const int most = MaxHeavy(o.experts, assignments, o.rows);
  int limit = most;
  if (host_live != nullptr && ready_event != nullptr) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
      if (cudaError_t e = cudaEventSynchronize(static_cast<cudaEvent_t>(ready_event));
          e != cudaSuccess)
        return Error("sync live event", e);
      limit = std::clamp<int>(*host_live, 0, most);
    }
  }
  if (limit <= 0) return {};
  // Blocks an expert of the row kernels (a warp a row's 128 columns): sized
  // for the fewest rows a heavy expert has (rows + 1); each loops over the rest.
  const auto row_blocks = [&](int columns) {
    const std::uint64_t warps =
        (static_cast<std::uint64_t>(o.rows) + 1U) * (static_cast<unsigned>(columns) / 128U);
    return static_cast<unsigned>(std::clamp<std::uint64_t>((warps + kWarps - 1) / kWarps, 1, 1024));
  };
  const unsigned batch_y = static_cast<unsigned>(std::min(o.batch, kSpread));
  const std::uint64_t* down_packed = tables + (6U * static_cast<std::uint64_t>(o.experts));
  for (int first = 0; first < limit; first += o.batch) {
    if (cudaError_t e = LaunchWithPdl(ArgsGateUpKernel, dim3(1), dim3(64), 0, stream, count, list,
                                      live, first, o.batch, o.width, o.hidden, a_g, a_u, w, g, u,
                                      batch_slot, problems_gu, ptrs_gu, lds_gu);
        e != cudaSuccess)
      return Error("gate/up arguments", e);
    *queued = true;
    if (cudaError_t e = LaunchWithPdl(GatherKernel, dim3(row_blocks(o.width), batch_y),
                                      dim3(kWarps * 32), 0, stream, At<const __half>(o.x_half, 0),
                                      count, slot_base, batch_slot, token_sorted, list, live,
                                      tables, o.experts, first, o.batch, o.width, a_g, a_u);
        e != cudaSuccess)
      return Error("gather", e);
    if (cudaError_t e = ReconstructPtrs(o.reconstruct_gu, w, gu_packed, 2 * first, 2 * o.batch,
                                        o.width, o.hidden, live2, 2 * kSpread, stream);
        e != cudaSuccess)
      return Error("reconstruct gate/up", e);
    if (auto failed =
            use_m64 ? RunGemm<GemmF16_64, cutlass::half_t>(problems_gu, 2 * o.batch, ptrs_gu,
                                                           lds_gu, sms, blocks.gu_64, stream)
                    : RunGemm<GemmF16_128, cutlass::half_t>(problems_gu, 2 * o.batch, ptrs_gu,
                                                            lds_gu, sms, blocks.gu_128, stream);
        !failed.empty())
      return failed;
    if (cudaError_t e = LaunchWithPdl(
            GluKernel, dim3(row_blocks(o.hidden), batch_y), dim3(kWarps * 32), 0, stream, count,
            batch_slot, list, live, tables, o.experts, first, o.batch, o.hidden,
            o.logical_hidden > 0 ? o.logical_hidden : o.hidden, o.act, o.act_limit,
            o.g_bias != 0 ? At<const void>(o.g_bias, 0) : nullptr,
            o.u_bias != 0 ? At<const void>(o.u_bias, 0) : nullptr, o.bias_f32, g, u);
        e != cudaSuccess)
      return Error("GLU", e);
    if (cudaError_t e = ReconstructPtrs(o.reconstruct_d, w, down_packed, first, o.batch, o.hidden,
                                        o.width, live, kSpread, stream);
        e != cudaSuccess)
      return Error("reconstruct down", e);
    if (cudaError_t e = LaunchWithPdl(ArgsDownKernel, dim3(1), dim3(64), 0, stream, count,
                                      slot_base, list, live, batch_slot, first, o.batch, o.width,
                                      o.hidden, w, g, slots, problems_d, ptrs_d, lds_d);
        e != cudaSuccess)
      return Error("down arguments", e);
    if (auto failed =
            use_m64 ? RunGemm<GemmF16_64, cutlass::half_t>(problems_d, o.batch, ptrs_d, lds_d, sms,
                                                           blocks.d_64, stream)
                    : RunGemm<GemmF16_128, cutlass::half_t>(problems_d, o.batch, ptrs_d, lds_d, sms,
                                                            blocks.d_128, stream);
        !failed.empty())
      return failed;
    if (cudaError_t e = LaunchWithPdl(
            OutKernel, dim3(row_blocks(o.width), batch_y), dim3(kWarps * 32), 0, stream, count,
            slot_base, list, live, tables, o.experts, first, o.batch, o.width,
            o.logical_width > 0 ? o.logical_width : o.width,
            o.d_bias != 0 ? At<const void>(o.d_bias, 0) : nullptr, o.bias_f32, weight_sorted,
            slots);
        e != cudaSuccess)
      return Error("output rotation", e);
  }
  return {};
}

std::string Run(const Operands& o, int sms, GemmBlocks blocks, void* stream_handle, bool* queued) {
  if (auto failed = Plan(o, stream_handle, queued); !failed.empty()) return failed;
  bool batches_queued = false;
  auto failed = RunPlanned(o, sms, blocks, stream_handle, &batches_queued);
  *queued = *queued || batches_queued;
  return failed;
}

}  // namespace llmp::kernels::exl3::heavy
