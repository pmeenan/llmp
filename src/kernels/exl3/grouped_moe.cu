// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The grouped routed EXL3 product (grouped_moe.h): llmpalooza's routing,
// gather, argument and scatter kernels around upstream's batched
// reconstruction (passed in as a kernel pointer) and CUTLASS's grouped GEMM
// (CUTLASS 2.x GemmGrouped, device-only scheduling: no host problem sizes).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <format>
#include <string>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/device/gemm_grouped.h"
#include "cutlass/gemm/kernel/default_gemm_grouped.h"
#include "kernels/exl3/grouped_moe.h"

namespace llmp::kernels::exl3::grouped {
namespace {

// Three stages (MmaMultistage cp.async) at 128x128x32 keep shared memory
// <= 50 KiB (2 CTAs/SM on GB10's 101 KiB SMEM, 2x M reuse); Prepare() opts into
// >48 KiB before capture.
using Gemm = cutlass::gemm::device::GemmGrouped<typename cutlass::gemm::kernel::DefaultGemmGrouped<
    cutlass::half_t, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 8,
    cutlass::half_t, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 8, float,
    cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>, cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle, 3,
    cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::GemmKernel>;

constexpr unsigned kRouteThreads = 1024;

template <class T>
T* At(std::uint64_t base, std::uint64_t offset) {
  return reinterpret_cast<T*>(static_cast<std::uintptr_t>(base + offset));
}

// Counts, offsets, the sorted rows' inputs and each pair's sorted row.
__global__ void __launch_bounds__(kRouteThreads)
    RouteKernel(const std::int32_t* ids, std::uint64_t ids_stride, int used, int tokens,
                int experts, bool per_pair_input, std::int32_t* offsets, std::int32_t* slot_of,
                std::int32_t* pair_rows) {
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
}

// a[s, :] = RN F16 of input row pair_rows[s], 8 values a thread; and the
// experts' pointer tables (block 0's threads, strided).
template <bool kF32>
__global__ void GatherKernel(const void* x, const std::int32_t* offsets,
                             const std::int32_t* pair_rows, int experts, int k, __half* a,
                             std::uint64_t trellis, std::uint64_t suh, std::uint64_t svh,
                             std::uint64_t trellis_pitch, std::uint64_t suh_pitch,
                             std::uint64_t svh_pitch, std::uint64_t* tables) {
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
}

// Group g of the batch [first, first + count): expert first + g's rows.
__global__ void ArgsKernel(const std::int32_t* offsets, int first, int count, int k, int n,
                           const __half* a, const __half* w, float* ys,
                           cutlass::gemm::GemmCoord* problems, std::uint64_t* ptrs,
                           std::int64_t* lds) {
  for (int g = static_cast<int>(threadIdx.x); g < count; g += static_cast<int>(blockDim.x)) {
    const std::int32_t lo = offsets[first + g], hi = offsets[first + g + 1];
    problems[g] = cutlass::gemm::GemmCoord(hi - lo, n, k);
    ptrs[g] = reinterpret_cast<std::uint64_t>(a + (static_cast<std::uint64_t>(lo) * k));
    ptrs[count + g] = reinterpret_cast<std::uint64_t>(
        w + (static_cast<std::uint64_t>(g) * static_cast<std::uint64_t>(k) * n));
    ptrs[(2 * count) + g] =
        reinterpret_cast<std::uint64_t>(ys + (static_cast<std::uint64_t>(lo) * n));
    lds[g] = k;
    lds[count + g] = n;
    lds[(2 * count) + g] = n;
  }
}

// y[p, :] = ys[slot_of[p], :] in the output's type, zeros for a dropped pair; 4 values a thread.
template <bool kF32>
__global__ void ScatterKernel(const float* ys, const std::int32_t* slot_of, std::uint32_t pairs,
                              int n, void* y) {
  const std::uint32_t vectors = static_cast<std::uint32_t>(n) / 4U;
  const std::uint64_t total = static_cast<std::uint64_t>(pairs) * vectors;
  for (std::uint64_t i = threadIdx.x + (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x);
       i < total; i += static_cast<std::uint64_t>(blockDim.x) * gridDim.x) {
    const auto p = static_cast<std::uint32_t>(i / vectors);
    const auto v = static_cast<std::uint32_t>(i % vectors);
    const std::int32_t s = slot_of[p];
    float4 value = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    if (s >= 0)
      value = reinterpret_cast<const float4*>(ys + (static_cast<std::uint64_t>(s) * n))[v];
    if constexpr (kF32) {
      reinterpret_cast<float4*>(static_cast<float*>(y) + (static_cast<std::uint64_t>(p) * n))[v] =
          value;
    } else {
      __align__(8) __half h[4] = {__float2half_rn(value.x), __float2half_rn(value.y),
                                  __float2half_rn(value.z), __float2half_rn(value.w)};
      reinterpret_cast<uint2*>(static_cast<__half*>(y) + (static_cast<std::uint64_t>(p) * n))[v] =
          *reinterpret_cast<const uint2*>(h);
    }
  }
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
      o.batch != BatchExperts(o.experts, o.k, o.n) || o.reconstruct == nullptr)
    return std::format("grouped EXL3 MoE: k {} n {} experts {} used {} tokens {} lanes {} batch {}",
                       o.k, o.n, o.experts, o.used, o.tokens, o.x_lanes, o.batch);
  // CUTLASS's GemmCoord and the kernels index rows by int: a sorted row's elements must fit.
  if (pairs * static_cast<std::uint64_t>(o.k) > INT32_MAX * 8ULL ||
      static_cast<std::uint64_t>(o.k) * static_cast<std::uint64_t>(o.n) > INT32_MAX)
    return "grouped EXL3 MoE: dimensions exceed the kernels' indexing";
  const auto l = ScratchLayout(o.experts, o.used, o.tokens, o.k, o.n, o.batch);
  if (o.scratch % kAlign != 0 || o.scratch_bytes < l.total)
    return std::format("grouped EXL3 MoE: scratch {} bytes, {} needed", o.scratch_bytes, l.total);
  if (o.x % 16 != 0 || o.y % 16 != 0 || o.ids % 4 != 0 || o.trellis % 16 != 0 || o.suh % 16 != 0 ||
      o.svh % 16 != 0 || o.trellis_pitch % 16 != 0 || o.suh_pitch % 16 != 0 ||
      o.svh_pitch % 16 != 0)
    return "grouped EXL3 MoE: operand alignment";
  return {};
}

int Prepare() {
  const int smem = static_cast<int>(sizeof(typename Gemm::GemmKernel::SharedStorage));
  if (smem >= (48 << 10) &&
      cudaFuncSetAttribute(cutlass::Kernel<typename Gemm::GemmKernel>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess)
    return 0;
  return Gemm::maximum_active_blocks();
}

static_assert(sizeof(typename Gemm::GemmKernel::SharedStorage) <= (50U << 10U));

std::string Run(const Operands& o, int sms, int blocks_per_sm, void* stream_handle, bool* queued) {
  *queued = false;
  if (auto checked = Check(o); !checked.empty()) return checked;
  if (sms < 1 || blocks_per_sm < 1) return "grouped EXL3 MoE: no co-resident GEMM blocks";
  auto stream = static_cast<cudaStream_t>(stream_handle);
  const auto l = ScratchLayout(o.experts, o.used, o.tokens, o.k, o.n, o.batch);
  const std::uint64_t s = o.scratch;
  const std::uint32_t pairs =
      static_cast<std::uint32_t>(o.used) * static_cast<std::uint32_t>(o.tokens);
  auto* offsets = At<std::int32_t>(s, l.offsets);
  auto* slot_of = At<std::int32_t>(s, l.slot_of);
  auto* pair_rows = At<std::int32_t>(s, l.pair_rows);
  auto* tables = At<std::uint64_t>(s, l.tables);
  auto* a = At<__half>(s, l.a);
  auto* ys = At<float>(s, l.ys);
  auto* w = At<__half>(s, l.w);
  auto* problems = At<cutlass::gemm::GemmCoord>(s, l.problems);
  auto* ptrs = At<std::uint64_t>(s, l.ptrs);
  auto* lds = At<std::int64_t>(s, l.lds);

  RouteKernel<<<1, kRouteThreads, 0, stream>>>(reinterpret_cast<const std::int32_t*>(o.ids),
                                               o.ids_stride, o.used, o.tokens, o.experts,
                                               o.x_lanes != 1, offsets, slot_of, pair_rows);
  if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return Error("route", e);
  *queued = true;
  {
    const std::uint64_t work =
        static_cast<std::uint64_t>(pairs) * (static_cast<unsigned>(o.k) / 8U);
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::uint64_t>((work + 255) / 256, 65535));
    const dim3 grid(std::max(blocks, 1U), 1);
    const void* x = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(o.x));
    if (o.x_f32)
      GatherKernel<true><<<grid, 256, 0, stream>>>(x, offsets, pair_rows, o.experts, o.k, a,
                                                   o.trellis, o.suh, o.svh, o.trellis_pitch,
                                                   o.suh_pitch, o.svh_pitch, tables);
    else
      GatherKernel<false><<<grid, 256, 0, stream>>>(x, offsets, pair_rows, o.experts, o.k, a,
                                                    o.trellis, o.suh, o.svh, o.trellis_pitch,
                                                    o.suh_pitch, o.svh_pitch, tables);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return Error("gather", e);
  }
  typename Gemm::EpilogueOutputOp::Params epilogue(1.0F, 0.0F);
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
    ArgsKernel<<<1, 256, 0, stream>>>(offsets, first, count, o.k, o.n, a, w, ys, problems, ptrs,
                                      lds);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return Error("arguments", e);
    auto* pa = reinterpret_cast<cutlass::half_t**>(ptrs);
    auto* pb = reinterpret_cast<cutlass::half_t**>(ptrs + count);
    auto* pd = reinterpret_cast<float**>(ptrs + (2 * count));
    typename Gemm::Arguments arguments(problems, count, sms * blocks_per_sm, epilogue, pa, pb, pd,
                                       pd, lds, lds + count, lds + (2 * count), lds + (2 * count));
    Gemm gemm;
    if (gemm.initialize(arguments, nullptr, stream) != cutlass::Status::kSuccess)
      return "grouped EXL3 MoE: CUTLASS refused the grouped GEMM";
    // run() reads and clears the launch error itself: report its status.
    if (const auto status = gemm.run(stream); status != cutlass::Status::kSuccess)
      return std::format("grouped EXL3 MoE: grouped GEMM: {}", cutlassGetStatusString(status));
  }
  {
    const std::uint64_t work =
        static_cast<std::uint64_t>(pairs) * (static_cast<unsigned>(o.n) / 4U);
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::uint64_t>((work + 255) / 256, 65535));
    void* y = reinterpret_cast<void*>(static_cast<std::uintptr_t>(o.y));
    if (o.y_f32)
      ScatterKernel<true><<<std::max(blocks, 1U), 256, 0, stream>>>(ys, slot_of, pairs, o.n, y);
    else
      ScatterKernel<false><<<std::max(blocks, 1U), 256, 0, stream>>>(ys, slot_of, pairs, o.n, y);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) return Error("scatter", e);
  }
  return {};
}

}  // namespace llmp::kernels::exl3::grouped
