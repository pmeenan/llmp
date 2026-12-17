// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <span>
#include <utility>

#include "kernels/exl3/pointer_table.h"

#include "execution/registry.h"

namespace llmp::kernels::exl3 {
namespace {

struct PointerTablePayload {
  std::uint64_t words[8];
  std::uint32_t count;
};

__global__ void WritePointerTableKernel(std::uint64_t* dst, PointerTablePayload payload) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  const std::uint32_t i = threadIdx.x;
  if (i < payload.count) {
    dst[i] = payload.words[i];
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

struct SiblingTablesPayload {
  std::uint64_t trellis[kMaxSiblings];
  std::uint64_t suh[kMaxSiblings];
  std::uint64_t svh[kMaxSiblings];
  std::uint64_t y[kMaxSiblings];
  int full_n[kMaxSiblings];
  int slice_n[kMaxSiblings];
  int slice_count[kMaxSiblings];
  int count;
  int tile_u16_bytes;
  int out_elem_bytes;
};

__global__ void PrepareSiblingTablesKernel(std::uint64_t tables_base, SiblingTablesPayload p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  constexpr std::uint64_t kSlot = 256ULL;
  auto* b_list = reinterpret_cast<std::uint64_t*>(tables_base);
  auto* suh_list = reinterpret_cast<std::uint64_t*>(tables_base + kSlot);
  auto* svh_list = reinterpret_cast<std::uint64_t*>(tables_base + (2ULL * kSlot));
  auto* c_list = reinterpret_cast<std::uint64_t*>(tables_base + (3ULL * kSlot));
  auto* size_n_list = reinterpret_cast<int*>(tables_base + (4ULL * kSlot));
  auto* n_stride_list = reinterpret_cast<int*>(tables_base + (5ULL * kSlot));
  auto* had_src_list = reinterpret_cast<int*>(tables_base + (6ULL * kSlot));
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < p.count) {
    suh_list[tid] = p.suh[tid];
  }
  int offset = 0;
  for (int src = 0; src < p.count; ++src) {
    const int sc = p.slice_count[src];
    if (tid >= offset && tid < offset + sc) {
      const int local = tid - offset;
      const std::uint64_t col_off =
          static_cast<std::uint64_t>(local) * static_cast<std::uint64_t>(p.slice_n[src]);
      b_list[tid] =
          p.trellis[src] + (col_off / 16ULL) * static_cast<std::uint64_t>(p.tile_u16_bytes);
      svh_list[tid] = p.svh[src] + col_off * 2ULL;
      c_list[tid] = p.y[src] + col_off * static_cast<std::uint64_t>(p.out_elem_bytes);
      size_n_list[tid] = p.slice_n[src];
      n_stride_list[tid] = p.full_n[src];
      had_src_list[tid] = src;
    }
    offset += sc;
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ void PrepareRoutedLinearKernel(RoutedLinearOperands o) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  const std::uint32_t pair = blockIdx.x;
  const std::uint32_t pairs =
      static_cast<std::uint32_t>(o.used) * static_cast<std::uint32_t>(o.tokens);
  if (pair < pairs) {
    const int t = static_cast<int>(pair) / o.used;
    const int u = static_cast<int>(pair) % o.used;
    const auto* row_ids = reinterpret_cast<const std::int32_t*>(
        reinterpret_cast<const char*>(o.ids) + static_cast<std::uint64_t>(t) * o.ids_stride);
    const std::int32_t e = row_ids[u];
    const bool valid = e >= 0 && e < o.experts;

    if (threadIdx.x == 0) {
      auto* trellis_table = reinterpret_cast<std::uint64_t*>(o.trellis_table);
      auto* suh_table = reinterpret_cast<std::uint64_t*>(o.suh_table);
      auto* svh_table = reinterpret_cast<std::uint64_t*>(o.svh_table);
      if (valid) {
        const auto idx = static_cast<std::uint64_t>(e);
        trellis_table[pair] = o.weights.trellis + idx * o.trellis_pitch;
        suh_table[pair] = o.weights.suh + idx * o.suh_pitch;
        svh_table[pair] = o.weights.svh + idx * o.svh_pitch;
      } else {
        trellis_table[pair] = 0;
        suh_table[pair] = 0;
        svh_table[pair] = 0;
      }
    }

    if (!valid) {
      const std::uint64_t y_base =
          static_cast<std::uint64_t>(pair) * static_cast<std::uint64_t>(o.weights.n);
      if (o.output == Output::kF32) {
        auto* y_f32 = reinterpret_cast<float*>(o.y);
        for (int col = static_cast<int>(threadIdx.x); col < o.weights.n;
             col += static_cast<int>(blockDim.x)) {
          y_f32[y_base + col] = 0.0F;
        }
      } else {
        auto* y_u16 = reinterpret_cast<std::uint16_t*>(o.y);
        for (int col = static_cast<int>(threadIdx.x); col < o.weights.n;
             col += static_cast<int>(blockDim.x)) {
          y_u16[y_base + col] = 0U;
        }
      }
    } else if (o.x_prepared != 0) {
      const std::uint64_t src_row =
          static_cast<std::uint64_t>(t) * static_cast<std::uint64_t>(o.x_lanes) +
          static_cast<std::uint64_t>(o.x_lanes == 1 ? 0 : u);
      const std::uint64_t src_base = src_row * static_cast<std::uint64_t>(o.weights.k);
      const std::uint64_t dst_base =
          static_cast<std::uint64_t>(pair) * static_cast<std::uint64_t>(o.weights.k);
      auto* dst = reinterpret_cast<__half*>(o.x_prepared);
      if (o.x_is_f32) {
        const auto* src = reinterpret_cast<const float*>(o.x);
        for (int col = static_cast<int>(threadIdx.x); col < o.weights.k;
             col += static_cast<int>(blockDim.x)) {
          dst[dst_base + col] = __float2half_rn(src[src_base + col]);
        }
      } else {
        const auto* src = reinterpret_cast<const __half*>(o.x);
        for (int col = static_cast<int>(threadIdx.x); col < o.weights.k;
             col += static_cast<int>(blockDim.x)) {
          dst[dst_base + col] = src[src_base + col];
        }
      }
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Helper to launch a kernel with Programmatic Dependent Launch (PDL) on SM 9.0+.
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

// The fused MoE's per-call preparation (MoeCoopOperands): grid-stride over
// the pointer tables, the slots, the input and the counters.
__global__ void PrepareMoeCoopKernel(MoeCoopOperands o, std::uint32_t counters) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  // Wait for preceding kernels before touching tables, counters, output, or inputs.
  cudaGridDependencySynchronize();
#endif
  const std::uint32_t stride = gridDim.x * blockDim.x;
  const std::uint32_t first = blockIdx.x * blockDim.x + threadIdx.x;
  auto* tables = reinterpret_cast<std::uint64_t*>(o.tables);
  const auto experts = static_cast<std::uint32_t>(o.experts);
  const std::uint32_t lw =
      static_cast<std::uint32_t>(o.logical_width > 0 ? o.logical_width : o.width);
  const std::uint32_t lf =
      static_cast<std::uint32_t>(o.logical_hidden > 0 ? o.logical_hidden : o.hidden);
  const auto used = static_cast<std::uint32_t>(o.used);
  const std::uint32_t slots = used * static_cast<std::uint32_t>(o.tokens);
  const bool has_bias = o.g_bias != 0 || o.u_bias != 0 || o.d_bias != 0;
  const std::uint64_t b_elem = o.bias_f32 ? 4ULL : 2ULL;
  const std::uint64_t gu_pitch = static_cast<std::uint64_t>(lf) * b_elem;
  const std::uint64_t d_pitch = static_cast<std::uint64_t>(lw) * b_elem;
  const bool sparse_tables = slots < experts;
  if (!sparse_tables) {
    for (std::uint32_t i = first; i < 9U * experts; i += stride) {
      const std::uint32_t table = i / experts, e = i % experts, j = table / 3U, part = table % 3U;
      const std::uint64_t base = part == 0 ? o.trellis[j] : part == 1 ? o.suh[j] : o.svh[j];
      const std::uint64_t pitch = part == 0   ? o.trellis_pitch[j]
                                  : part == 1 ? o.suh_pitch[j]
                                              : o.svh_pitch[j];
      tables[i] = base + static_cast<std::uint64_t>(e) * pitch;
    }
    if (has_bias) {
      for (std::uint32_t e = first; e < experts; e += stride) {
        tables[9U * experts + e] =
            o.g_bias != 0 ? o.g_bias + static_cast<std::uint64_t>(e) * gu_pitch : 0ULL;
        tables[10U * experts + e] =
            o.u_bias != 0 ? o.u_bias + static_cast<std::uint64_t>(e) * gu_pitch : 0ULL;
        tables[11U * experts + e] =
            o.d_bias != 0 ? o.d_bias + static_cast<std::uint64_t>(e) * d_pitch : 0ULL;
      }
    }
  }
  auto* ctr = reinterpret_cast<std::int32_t*>(o.ctr);
  if ((counters % 4U) == 0U && (o.ctr % 16U) == 0U) {
    const std::uint32_t vecs = counters / 4U;
    auto* ctr4 = reinterpret_cast<uint4*>(ctr);
    const uint4 z = make_uint4(0U, 0U, 0U, 0U);
    for (std::uint32_t i = first; i < vecs; i += stride) ctr4[i] = z;
  } else {
    for (std::uint32_t i = first; i < counters; i += stride) ctr[i] = 0;
  }
  // A token whose every slot is inactive (no valid id or zero weights) is
  // never written by the down kernel: its sum is zero, as the
  // decomposition's. The kernel stores its rows plainly, so this precedes it.
  auto* y = reinterpret_cast<float*>(o.y);
  const std::uint32_t outputs = lw * static_cast<std::uint32_t>(o.tokens);
  if ((outputs % 4U) == 0U && (o.y % 16U) == 0U) {
    const std::uint32_t vecs = outputs / 4U;
    auto* y4 = reinterpret_cast<float4*>(y);
    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (std::uint32_t i = first; i < vecs; i += stride) y4[i] = z;
  } else {
    for (std::uint32_t i = first; i < outputs; i += stride) y[i] = 0.0f;
  }
  for (std::uint32_t s = first; s < slots; s += stride) {
    const std::uint32_t t = s / used, u = s % used;
    const auto id = *reinterpret_cast<const std::int32_t*>(o.ids + t * o.ids_stride + u * 4U);
    const float w = *reinterpret_cast<const float*>(o.weights + t * o.weights_stride + u * 4U);
    const bool valid = id >= 0 && id < o.experts;
    const std::uint32_t e = valid ? static_cast<std::uint32_t>(id) : 0U;
    const float scale = valid && o.scale != 0 ? reinterpret_cast<const float*>(o.scale)[id] : 1.0f;
    reinterpret_cast<std::int32_t*>(o.sel)[s] = static_cast<std::int32_t>(e);
    reinterpret_cast<float*>(o.rw)[s] = valid ? w * scale : 0.0f;
    if (sparse_tables) {
      const auto eu = static_cast<std::uint64_t>(e);
      for (std::uint32_t j = 0; j < 3U; ++j) {
        tables[(3U * j + 0U) * experts + e] = o.trellis[j] + eu * o.trellis_pitch[j];
        tables[(3U * j + 1U) * experts + e] = o.suh[j] + eu * o.suh_pitch[j];
        tables[(3U * j + 2U) * experts + e] = o.svh[j] + eu * o.svh_pitch[j];
      }
      if (has_bias) {
        tables[9U * experts + e] = o.g_bias != 0 ? o.g_bias + eu * gu_pitch : 0ULL;
        tables[10U * experts + e] = o.u_bias != 0 ? o.u_bias + eu * gu_pitch : 0ULL;
        tables[11U * experts + e] = o.d_bias != 0 ? o.d_bias + eu * d_pitch : 0ULL;
      }
    }
  }
  if (o.x_is_f32) {
    const std::uint32_t elements = lw * static_cast<std::uint32_t>(o.tokens);
    const auto* x = reinterpret_cast<const float*>(o.x);
    auto* h = reinterpret_cast<__half*>(o.x_half);
    if ((lw % 4U) == 0U && (o.x % 16U) == 0U && (o.x_half % 8U) == 0U) {
      const std::uint32_t vecs = elements / 4U;
      const auto* x4 = reinterpret_cast<const float4*>(x);
      auto* h4 = reinterpret_cast<uint2*>(h);
      for (std::uint32_t i = first; i < vecs; i += stride) {
        const float4 v = x4[i];
        uint2 out;
        *reinterpret_cast<__half2*>(&out.x) = __floats2half2_rn(v.x, v.y);
        *reinterpret_cast<__half2*>(&out.y) = __floats2half2_rn(v.z, v.w);
        h4[i] = out;
      }
    } else {
      for (std::uint32_t i = first; i < elements; i += stride) h[i] = __float2half_rn(x[i]);
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

constexpr unsigned kFusedRouteThreads = 1024;

// The fused prefill MoE's preparation (MoeFusedOperands). Block 0 routes:
// counts each expert's rows, computes exclusive prefix sums into count/slot_base,
// and scatters all assignments in parallel across all 1024 threads using shared
// atomic cursors (every row's GEMM output is independent of intra-expert row
// order). The other blocks write the pointer tables and the F16 input, grid-stride.
__global__ void __launch_bounds__(kFusedRouteThreads) PrepareMoeFusedKernel(MoeFusedOperands o) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  __shared__ union {
    struct {
      std::int32_t cursor[kMaxRoutedExperts];
      std::int32_t runs[kFusedRouteThreads];
    } route;
    struct {
      std::int32_t cnt[kMaxRoutedExperts];
      std::int32_t idx[kMaxRoutedExperts];
    } sort;
  } smem;
  const auto used = static_cast<std::uint32_t>(o.used);
  const std::uint32_t assignments = used * static_cast<std::uint32_t>(o.tokens);
  const int experts = o.experts;
  const auto id_of = [&](std::uint32_t a) {
    const std::uint32_t t = a / used, u = a % used;
    return *reinterpret_cast<const std::int32_t*>(o.ids + t * o.ids_stride + u * 4U);
  };
  if (blockIdx.x != 0) {
    const std::uint32_t stride = (gridDim.x - 1U) * blockDim.x;
    const std::uint32_t first = (blockIdx.x - 1U) * blockDim.x + threadIdx.x;
    auto* tables = reinterpret_cast<std::uint64_t*>(o.tables);
    const auto e_count = static_cast<std::uint32_t>(experts);
    for (std::uint32_t i = first; i < 9U * e_count; i += stride) {
      const std::uint32_t table = i / e_count, e = i % e_count, j = table / 3U, part = table % 3U;
      const std::uint64_t base = part == 0 ? o.trellis[j] : part == 1 ? o.suh[j] : o.svh[j];
      const std::uint64_t pitch = part == 0   ? o.trellis_pitch[j]
                                  : part == 1 ? o.suh_pitch[j]
                                              : o.svh_pitch[j];
      tables[i] = base + static_cast<std::uint64_t>(e) * pitch;
    }
    const std::uint64_t lw =
        static_cast<std::uint64_t>(o.logical_width > 0 ? o.logical_width : o.width);
    const std::uint64_t w = static_cast<std::uint64_t>(o.width);
    if (o.x_is_f32 || lw < w) {
      const std::uint64_t elements = w * static_cast<std::uint64_t>(o.tokens);
      auto* h = reinterpret_cast<__half*>(o.x_half);
      if (o.x_is_f32) {
        if (lw == w && (w % 4U) == 0U && (o.x % 16U) == 0U && (o.x_half % 8U) == 0U) {
          const std::uint64_t vecs = elements / 4U;
          const auto* x4 = reinterpret_cast<const float4*>(o.x);
          auto* h4 = reinterpret_cast<uint2*>(h);
          for (std::uint64_t i = first; i < vecs; i += stride) {
            const float4 v = x4[i];
            uint2 out;
            *reinterpret_cast<__half2*>(&out.x) = __floats2half2_rn(v.x, v.y);
            *reinterpret_cast<__half2*>(&out.y) = __floats2half2_rn(v.z, v.w);
            h4[i] = out;
          }
        } else {
          const auto* x = reinterpret_cast<const float*>(o.x);
          for (std::uint64_t i = first; i < elements; i += stride) {
            const std::uint64_t t = i / w, c = i % w;
            h[i] = c < lw ? __float2half_rn(x[t * lw + c]) : __float2half_rn(0.0f);
          }
        }
      } else {
        const auto* x = reinterpret_cast<const __half*>(o.x);
        for (std::uint64_t i = first; i < elements; i += stride) {
          const std::uint64_t t = i / w, c = i % w;
          h[i] = c < lw ? x[t * lw + c] : __float2half_rn(0.0f);
        }
      }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    return;
  }
  for (int e = static_cast<int>(threadIdx.x); e < experts; e += static_cast<int>(blockDim.x))
    smem.route.cursor[e] = 0;
  __syncthreads();
  for (std::uint32_t a = threadIdx.x; a < assignments; a += blockDim.x) {
    const std::int32_t e = id_of(a);
    if (e >= 0 && e < experts) atomicAdd(&smem.route.cursor[e], 1);
  }
  __syncthreads();
  // Each thread a run of experts; an exclusive scan of the runs' rows.
  const int per =
      (experts + static_cast<int>(kFusedRouteThreads) - 1) / static_cast<int>(kFusedRouteThreads);
  const int first_e = min(experts, static_cast<int>(threadIdx.x) * per);
  const int last_e = min(experts, first_e + per);
  std::int32_t mine = 0;
  for (int e = first_e; e < last_e; ++e) mine += smem.route.cursor[e];
  smem.route.runs[threadIdx.x] = mine;
  __syncthreads();
  for (unsigned offset = 1; offset < kFusedRouteThreads; offset <<= 1U) {
    const std::int32_t v = threadIdx.x >= offset ? smem.route.runs[threadIdx.x - offset] : 0;
    __syncthreads();
    smem.route.runs[threadIdx.x] += v;
    __syncthreads();
  }
  auto* count = reinterpret_cast<std::int64_t*>(o.count);
  auto* slot_base = reinterpret_cast<std::int64_t*>(o.slot_base);
  std::int32_t at = smem.route.runs[threadIdx.x] - mine;
  for (int e = first_e; e < last_e; ++e) {
    const std::int32_t c = smem.route.cursor[e];
    count[e] = c;
    slot_base[e] = at;
    smem.route.cursor[e] = at;
    at += c;
  }
  if (threadIdx.x == 0) count[experts] = 0;
  __syncthreads();
  auto* token_sorted = reinterpret_cast<std::int64_t*>(o.token_sorted);
  auto* weight_sorted = reinterpret_cast<__half*>(o.weight_sorted);
  auto* slot_of = reinterpret_cast<std::int32_t*>(o.slot_of);
  for (std::uint32_t a = threadIdx.x; a < assignments; a += blockDim.x) {
    const std::int32_t id = id_of(a);
    if (id < 0 || id >= experts) {
      slot_of[a] = -1;
      continue;
    }
    const std::int32_t pos = atomicAdd(&smem.route.cursor[id], 1);
    slot_of[a] = pos;
    const std::uint32_t t = a / used, u = a % used;
    const float w = *reinterpret_cast<const float*>(o.weights + t * o.weights_stride + u * 4U);
    const float scale = o.scale != 0 ? reinterpret_cast<const float*>(o.scale)[id] : 1.0f;
    token_sorted[pos] = static_cast<std::int64_t>(t);
    weight_sorted[pos] = __float2half_rn(w * scale);
  }
  if (o.order != 0) {
    __syncthreads();
    // Bitonic sort experts descending by count[e] (tie-break ascending by expert index)
    // so exl3_moe_kernel's dynamic ticket scheduler draws the largest experts first and
    // avoids tail stragglers across expert groups.
    int n_pow2 = 1;
    while (n_pow2 < experts) n_pow2 <<= 1;
    for (int i = static_cast<int>(threadIdx.x); i < n_pow2; i += static_cast<int>(blockDim.x)) {
      smem.sort.cnt[i] = i < experts ? static_cast<std::int32_t>(count[i]) : -1;
      smem.sort.idx[i] = i;
    }
    __syncthreads();
    for (int k = 2; k <= n_pow2; k <<= 1) {
      for (int j = k >> 1; j > 0; j >>= 1) {
        for (int i = static_cast<int>(threadIdx.x); i < n_pow2; i += static_cast<int>(blockDim.x)) {
          const int ixj = i ^ j;
          if (ixj > i) {
            const bool ascending = (i & k) != 0;
            const std::int32_t ci = smem.sort.cnt[i];
            const std::int32_t cj = smem.sort.cnt[ixj];
            const std::int32_t ei = smem.sort.idx[i];
            const std::int32_t ej = smem.sort.idx[ixj];
            const bool i_before_j = (ci > cj) || (ci == cj && ei < ej);
            if (ascending ? i_before_j : !i_before_j) {
              smem.sort.cnt[i] = cj;
              smem.sort.cnt[ixj] = ci;
              smem.sort.idx[i] = ej;
              smem.sort.idx[ixj] = ei;
            }
          }
        }
        __syncthreads();
      }
    }
    auto* order = reinterpret_cast<std::int32_t*>(o.order);
    for (int i = static_cast<int>(threadIdx.x); i < experts; i += static_cast<int>(blockDim.x)) {
      order[i] = smem.sort.idx[i];
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

}  // namespace

std::expected<void, KernelFailure> LaunchWritePointerTable(
    void* stream, std::uint64_t dst_device_ptr, std::span<const std::uint64_t> words) noexcept {
  if (words.empty() || words.size() > 8 || dst_device_ptr == 0 ||
      (dst_device_ptr % alignof(std::uint64_t)) != 0) {
    return std::unexpected(KernelFailure{.error = KernelError::kRejected,
                                         .detail = "invalid pointer table arguments"});
  }
  PointerTablePayload payload{};
  payload.count = static_cast<std::uint32_t>(words.size());
  for (std::size_t i = 0; i < words.size(); ++i) {
    payload.words[i] = words[i];
  }
  auto* dst = reinterpret_cast<std::uint64_t*>(dst_device_ptr);
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  const cudaError_t err = LaunchWithPdl(WritePointerTableKernel, dim3(1U),
                                        dim3(static_cast<unsigned>(words.size())), 0, cuda_stream,
                                        dst, payload);
  if (err != cudaSuccess) {
    return std::unexpected(
        KernelFailure{.error = KernelError::kUnknown, .detail = cudaGetErrorString(err)});
  }
  return {};
}

std::expected<void, KernelFailure> LaunchPrepareSiblingTables(void* stream,
                                                              const SiblingLinearOperands& o,
                                                              const SiblingPlan& plan) noexcept {
  if (o.count < 2 || o.count > kMaxSiblings || plan.slices < 2 || plan.slices > kMaxSiblingSlices ||
      o.tables == 0 || (o.tables % 16U) != 0U) {
    return std::unexpected(KernelFailure{.error = KernelError::kRejected,
                                         .detail = "invalid sibling EXL3 table arguments"});
  }
  SiblingTablesPayload p{};
  p.count = o.count;
  p.tile_u16_bytes = (16 * o.weights[0].bits + (o.weights[0].half_bit ? 8 : 0)) * 2;
  p.out_elem_bytes = OutputBytes(o.output);
  for (int i = 0; i < o.count; ++i) {
    const auto idx = static_cast<std::size_t>(i);
    p.trellis[i] = o.weights[idx].trellis;
    p.suh[i] = o.weights[idx].suh;
    p.svh[i] = o.weights[idx].svh;
    p.y[i] = o.y[idx];
    p.full_n[i] = o.weights[idx].n;
    p.slice_n[i] = plan.slice_n[idx];
    p.slice_count[i] = plan.slice_count[idx];
  }
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  const cudaError_t err =
      LaunchWithPdl(PrepareSiblingTablesKernel, dim3(1U), dim3(32U), 0, cuda_stream, o.tables, p);
  if (err != cudaSuccess) {
    return std::unexpected(
        KernelFailure{.error = KernelError::kUnknown, .detail = cudaGetErrorString(err)});
  }
  return {};
}

std::expected<void, KernelFailure> LaunchPrepareRoutedLinear(
    void* stream, const RoutedLinearOperands& operands) noexcept {
  const int pairs = operands.used * operands.tokens;
  if (pairs < 1 || pairs > kMaxRoutedPairs) {
    return std::unexpected(
        KernelFailure{.error = KernelError::kRejected, .detail = "invalid routed pair count"});
  }
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  const cudaError_t err = LaunchWithPdl(PrepareRoutedLinearKernel,
                                        dim3(static_cast<unsigned>(pairs)), dim3(256U), 0,
                                        cuda_stream, operands);
  if (err != cudaSuccess) {
    return std::unexpected(
        KernelFailure{.error = KernelError::kUnknown, .detail = cudaGetErrorString(err)});
  }
  return {};
}

std::expected<void, KernelFailure> LaunchPrepareMoeCoop(void* stream,
                                                        const MoeCoopOperands& operands,
                                                        std::uint32_t counters) noexcept {
  if (operands.experts < 1 || operands.used < 1 || operands.tokens < 1) {
    return std::unexpected(
        KernelFailure{.error = KernelError::kRejected, .detail = "invalid fused MoE operands"});
  }
  const std::uint32_t slots =
      static_cast<std::uint32_t>(operands.used) * static_cast<std::uint32_t>(operands.tokens);
  const std::uint32_t lw = static_cast<std::uint32_t>(
      operands.logical_width > 0 ? operands.logical_width : operands.width);
  const std::uint32_t max_work = std::max(
      {slots < static_cast<std::uint32_t>(operands.experts)
           ? slots
           : 9U * static_cast<std::uint32_t>(operands.experts),
       (counters + 3U) / 4U,
       (lw * static_cast<std::uint32_t>(operands.tokens) + 3U) / 4U});
  const unsigned blocks = std::clamp<unsigned>((max_work + 255U) / 256U, 1U, 32U);
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  const cudaError_t err = LaunchWithPdl(PrepareMoeCoopKernel, dim3(blocks), dim3(256U), 0,
                                        cuda_stream, operands, counters);
  if (err != cudaSuccess) {
    return std::unexpected(
        KernelFailure{.error = KernelError::kUnknown, .detail = cudaGetErrorString(err)});
  }
  return {};
}

}  // namespace llmp::kernels::exl3

namespace llmp::kernels::exl3 {

std::expected<void, KernelFailure> LaunchPrepareMoeFused(
    void* stream, const MoeFusedOperands& operands) noexcept {
  if (operands.experts < 1 || operands.experts > kMaxRoutedExperts || operands.used < 1 ||
      operands.tokens < 1) {
    return std::unexpected(KernelFailure{.error = KernelError::kRejected,
                                         .detail = "invalid fused prefill MoE operands"});
  }
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  const cudaError_t err = LaunchWithPdl(PrepareMoeFusedKernel, dim3(33U), dim3(kFusedRouteThreads),
                                        0, cuda_stream, operands);
  if (err != cudaSuccess) {
    return std::unexpected(
        KernelFailure{.error = KernelError::kUnknown, .detail = cudaGetErrorString(err)});
  }
  return {};
}

}  // namespace llmp::kernels::exl3
