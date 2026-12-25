// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <format>

#include "kernels/decode/grouped_route.h"
#include "kernels/device/device_features.cuh"

namespace llmp::kernels::decode {
namespace {

constexpr unsigned kThreads = 512;
constexpr unsigned kMultiThreads = 256;
constexpr unsigned kMaxMultiBlocks = 64;

__device__ __forceinline__ void RoutePdlSync() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  asm volatile("" : : : "memory");
}

__device__ __forceinline__ void RoutePdlLc() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename KernelFn, typename... KernelArgs>
cudaError_t LaunchRouteWithPdl(KernelFn fn, dim3 grid, dim3 block, cudaStream_t stream,
                               const KernelArgs&... args) {
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(__MUSACC__)
  int device = -1;
  bool pdl = false;
  if (cudaGetDevice(&device) == cudaSuccess && device >= 0 && device < 64) {
    static std::array<std::atomic<int>, 64> cache{};
    const auto idx = static_cast<std::size_t>(device);
    const int cached = cache[idx].load(std::memory_order_relaxed);
    if (cached != 0) {
      pdl = cached == 2;
    } else {
      cudaFuncAttributes attr{};
      pdl = ::llmp::kernels::device::SupportsPdl(device) &&
            cudaFuncGetAttributes(&attr, fn) == cudaSuccess && attr.binaryVersion >= 90 &&
            attr.ptxVersion >= 90;
      cache[idx].store(pdl ? 2 : 1, std::memory_order_relaxed);
    }
  }
  if (pdl) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, fn, args...);
  }
#endif
  fn<<<grid, block, 0, stream>>>(args...);
  return cudaGetLastError();
}

__device__ const std::uint8_t* Moved(const std::uint8_t* p, std::uint64_t pitch, std::uint32_t e) {
  return p == nullptr ? nullptr : p + (static_cast<std::uint64_t>(e) * pitch);
}
// Expert e's operand: `first` with each part pointer moved e times its pitch.
__device__ Operand MovedOperand(Operand d, std::uint64_t data, std::uint64_t scales,
                                std::uint64_t tensor_scale, std::uint64_t biases,
                                std::uint64_t input_order, std::uint32_t e) {
  d.data = Moved(d.data, data, e);
  d.scales = Moved(d.scales, scales, e);
  d.tensor_scale = reinterpret_cast<const float*>(
      Moved(reinterpret_cast<const std::uint8_t*>(d.tensor_scale), tensor_scale, e));
  d.biases = Moved(d.biases, biases, e);
  d.input_order = reinterpret_cast<const std::uint32_t*>(
      Moved(reinterpret_cast<const std::uint8_t*>(d.input_order), input_order, e));
  return d;
}

__device__ void ZeroDroppedRow(const ResidentRoute& r, std::uint32_t p) {
  if (r.y != nullptr) {
    for (std::uint32_t i = 0; i < r.y_outputs; ++i)
      r.y[(static_cast<std::uint64_t>(p) * r.y_stride) + i] = 0.0F;
  } else if (r.y_bf16 != nullptr) {
    auto* const yb = static_cast<std::uint16_t*>(r.y_bf16);
    for (std::uint32_t i = 0; i < r.y_outputs; ++i)
      yb[(static_cast<std::uint64_t>(p) * r.y_stride) + i] = 0U;
  }
}

__device__ void ZeroThirdDroppedRow(const ResidentRoute& r, std::uint32_t p) {
  if (r.third_y != nullptr) {
    for (std::uint32_t i = 0; i < r.third_y_outputs; ++i)
      r.third_y[(static_cast<std::uint64_t>(p) * r.third_y_stride) + i] = 0.0F;
  } else if (r.third_y_bf16 != nullptr) {
    auto* const yb = static_cast<std::uint16_t*>(r.third_y_bf16);
    for (std::uint32_t i = 0; i < r.third_y_outputs; ++i)
      yb[(static_cast<std::uint64_t>(p) * r.third_y_stride) + i] = 0U;
  }
}

__global__ void __launch_bounds__(kThreads) RouteKernel(const ResidentRoute r) {
  __shared__ std::int32_t count[kMaxResidentExperts];
  __shared__ std::int32_t cursor[kMaxResidentExperts];
  // A group's index fits 16 bits (kMaxResidentExperts), which keeps the
  // block within 48 KiB of static shared memory (46 KiB total with tiles[]).
  __shared__ std::int16_t slot[kMaxResidentExperts];
  static_assert(kMaxResidentExperts <= 32768);
  __shared__ std::int32_t active[kThreads];
  __shared__ std::int32_t runs[kThreads];
  __shared__ std::uint32_t tiles[kThreads];
  const std::uint32_t pairs = r.used * r.tokens;
  for (std::uint32_t e = threadIdx.x; e < r.experts; e += blockDim.x) count[e] = 0;
  RoutePdlSync();
  __syncthreads();
  for (std::uint32_t p = threadIdx.x; p < pairs; p += blockDim.x) {
    const std::uint32_t t = p / r.used, j = p % r.used;
    const std::int32_t e = r.ids[(static_cast<std::uint64_t>(t) * r.ids_stride) + j];
    if (e >= 0 && static_cast<std::uint32_t>(e) < r.experts) atomicAdd(&count[e], 1);
  }
  __syncthreads();
  // Each thread's run of experts: its active experts, their pairs, and their
  // tiles, then an inclusive scan over the block in expert order.
  const bool emit_tiles = (r.tile_descs != nullptr);
  const std::uint32_t per = (r.experts + kThreads - 1) / kThreads;
  const std::uint32_t first = min(r.experts, threadIdx.x * per);
  const std::uint32_t last = min(r.experts, first + per);
  std::int32_t mine = 0, mine_pairs = 0;
  std::uint32_t mine_tiles = 0;
  for (std::uint32_t e = first; e < last; ++e)
    if (count[e] > 0) {
      ++mine;
      mine_pairs += count[e];
      if (emit_tiles) {
        mine_tiles += (static_cast<std::uint32_t>(count[e]) + r.tile_m - 1U) / r.tile_m;
      }
    }
  active[threadIdx.x] = mine;
  runs[threadIdx.x] = mine_pairs;
  tiles[threadIdx.x] = mine_tiles;
  __syncthreads();
  for (unsigned offset = 1; offset < kThreads; offset <<= 1U) {
    const std::int32_t a = threadIdx.x >= offset ? active[threadIdx.x - offset] : 0;
    const std::int32_t n = threadIdx.x >= offset ? runs[threadIdx.x - offset] : 0;
    const std::uint32_t ti = threadIdx.x >= offset ? tiles[threadIdx.x - offset] : 0U;
    __syncthreads();
    active[threadIdx.x] += a;
    runs[threadIdx.x] += n;
    tiles[threadIdx.x] += ti;
    __syncthreads();
  }
  const auto used_groups = min(static_cast<std::uint32_t>(active[kThreads - 1]), r.groups);
  const std::int32_t total = runs[kThreads - 1];
  std::uint32_t c = static_cast<std::uint32_t>(active[threadIdx.x] - mine);
  std::int32_t at = runs[threadIdx.x] - mine_pairs;
  std::uint32_t tile_idx = tiles[threadIdx.x] - mine_tiles;
  for (std::uint32_t e = first; e < last; ++e) {
    slot[e] = -1;
    if (count[e] == 0 || c >= r.groups) continue;
    slot[e] = static_cast<std::int16_t>(c);
    cursor[e] = at;
    r.offsets[c] = at;
    if (r.active_experts != nullptr) r.active_experts[c] = e;
    r.descriptors[c] = MovedOperand(r.first, r.data_pitch, r.scales_pitch, r.tensor_scale_pitch,
                                    r.biases_pitch, r.input_order_pitch, e);
    if (r.second_descriptors != nullptr)
      r.second_descriptors[c] = MovedOperand(r.second_first, r.second_data_pitch,
                                             r.second_scales_pitch, r.second_tensor_scale_pitch,
                                             r.second_biases_pitch, r.second_input_order_pitch, e);
    if (r.third_descriptors != nullptr)
      r.third_descriptors[c] = MovedOperand(r.third_first, r.third_data_pitch, r.third_scales_pitch,
                                            r.third_tensor_scale_pitch, r.third_biases_pitch,
                                            r.third_input_order_pitch, e);
    if (r.second_scales_out != nullptr) r.second_scales_out[c] = r.second_scale_src[e];
    if (r.gate_scales_out != nullptr) r.gate_scales_out[c] = r.gate_scale_src[e];
    if (emit_tiles) {
      const auto cnt = static_cast<std::uint32_t>(count[e]);
      for (std::uint32_t off = 0; off < cnt; off += r.tile_m) {
        const std::uint32_t m_cnt = min(r.tile_m, cnt - off);
        r.tile_descs[tile_idx++] = GroupedTileDesc{.group = c,
                                                   .m_start = static_cast<std::uint32_t>(at) + off,
                                                   .m_count = m_cnt,
                                                   .pad = 0U};
      }
      if (c + 1U == used_groups) *r.tile_count = tile_idx;
    }
    at += count[e];
    if (c + 1U == used_groups) r.offsets[r.groups] = at;
    ++c;
  }
  for (std::uint32_t g = used_groups + threadIdx.x; g < r.groups; g += blockDim.x) {
    r.offsets[g] = total;
    if (r.active_experts != nullptr) r.active_experts[g] = UINT32_MAX;
    r.descriptors[g] = Operand{};
    if (r.second_descriptors != nullptr) r.second_descriptors[g] = Operand{};
    if (r.third_descriptors != nullptr) r.third_descriptors[g] = Operand{};
    if (r.second_scales_out != nullptr) r.second_scales_out[g] = 0.0F;
    if (r.gate_scales_out != nullptr) r.gate_scales_out[g] = 0.0F;
  }
  if (threadIdx.x == 0 && used_groups == 0U) {
    r.offsets[r.groups] = 0;
    if (emit_tiles) *r.tile_count = 0U;
  }
  __syncthreads();
  for (std::uint32_t p = threadIdx.x; p < pairs; p += blockDim.x) {
    const std::uint32_t t = p / r.used, j = p % r.used;
    const std::int32_t e = r.ids[(static_cast<std::uint64_t>(t) * r.ids_stride) + j];
    if (e < 0 || static_cast<std::uint32_t>(e) >= r.experts || slot[e] < 0) {
      // A dropped pair's output row reads as zeros, not stale values.
      ZeroDroppedRow(r, p);
      ZeroThirdDroppedRow(r, p);
      continue;
    }
    const std::int32_t at_pair = atomicAdd(&cursor[e], 1);
    r.pair_rows[at_pair] = static_cast<std::int32_t>(r.per_slot_input ? p : t);
    r.pair_out[at_pair] = static_cast<std::int32_t>(p);
  }
  RoutePdlLc();
}

__global__ void __launch_bounds__(kMultiThreads) RouteHistogramKernel(const ResidentRoute r) {
  __shared__ std::int32_t local_count[kMaxResidentExperts];
  for (std::uint32_t e = threadIdx.x; e < r.experts; e += blockDim.x) local_count[e] = 0;
  RoutePdlSync();
  __syncthreads();
  const std::uint32_t pairs = r.used * r.tokens;
  const std::uint32_t stride = gridDim.x * blockDim.x;
  for (std::uint32_t p = (blockIdx.x * blockDim.x) + threadIdx.x; p < pairs; p += stride) {
    const std::uint32_t t = p / r.used, j = p % r.used;
    const std::int32_t e = r.ids[(static_cast<std::uint64_t>(t) * r.ids_stride) + j];
    if (e >= 0 && static_cast<std::uint32_t>(e) < r.experts) atomicAdd(&local_count[e], 1);
  }
  __syncthreads();
  for (std::uint32_t e = threadIdx.x; e < r.experts; e += blockDim.x) {
    const std::int32_t c = local_count[e];
    if (c > 0) atomicAdd(&r.work_counts[e], c);
  }
  RoutePdlLc();
}

__global__ void __launch_bounds__(kThreads) RouteCompactAndTilesKernel(const ResidentRoute r) {
  __shared__ std::int32_t active[kThreads];
  __shared__ std::int32_t runs[kThreads];
  __shared__ std::uint32_t tiles[kThreads];
  RoutePdlSync();
  const std::int32_t* const count = r.work_counts;
  std::int32_t* const cursor = r.work_counts + r.experts;
  const bool emit_tiles = (r.tile_descs != nullptr);
  const std::uint32_t per = (r.experts + kThreads - 1) / kThreads;
  const std::uint32_t first = min(r.experts, threadIdx.x * per);
  const std::uint32_t last = min(r.experts, first + per);
  std::int32_t mine = 0, mine_pairs = 0;
  std::uint32_t mine_tiles = 0;
  for (std::uint32_t e = first; e < last; ++e) {
    const std::int32_t cnt = count[e];
    if (cnt > 0) {
      ++mine;
      mine_pairs += cnt;
      if (emit_tiles) {
        mine_tiles += (static_cast<std::uint32_t>(cnt) + r.tile_m - 1U) / r.tile_m;
      }
    }
  }
  active[threadIdx.x] = mine;
  runs[threadIdx.x] = mine_pairs;
  tiles[threadIdx.x] = mine_tiles;
  __syncthreads();
  for (unsigned offset = 1; offset < kThreads; offset <<= 1U) {
    const std::int32_t a = threadIdx.x >= offset ? active[threadIdx.x - offset] : 0;
    const std::int32_t n = threadIdx.x >= offset ? runs[threadIdx.x - offset] : 0;
    const std::uint32_t ti = threadIdx.x >= offset ? tiles[threadIdx.x - offset] : 0U;
    __syncthreads();
    active[threadIdx.x] += a;
    runs[threadIdx.x] += n;
    tiles[threadIdx.x] += ti;
    __syncthreads();
  }
  const auto used_groups = min(static_cast<std::uint32_t>(active[kThreads - 1]), r.groups);
  const std::int32_t total = runs[kThreads - 1];
  std::uint32_t c = static_cast<std::uint32_t>(active[threadIdx.x] - mine);
  std::int32_t at = runs[threadIdx.x] - mine_pairs;
  std::uint32_t tile_idx = tiles[threadIdx.x] - mine_tiles;
  for (std::uint32_t e = first; e < last; ++e) {
    const std::int32_t cnt = count[e];
    cursor[e] = -1;
    if (cnt == 0 || c >= r.groups) continue;
    cursor[e] = at;
    r.offsets[c] = at;
    if (r.active_experts != nullptr) r.active_experts[c] = e;
    r.descriptors[c] = MovedOperand(r.first, r.data_pitch, r.scales_pitch, r.tensor_scale_pitch,
                                    r.biases_pitch, r.input_order_pitch, e);
    if (r.second_descriptors != nullptr) {
      r.second_descriptors[c] = MovedOperand(r.second_first, r.second_data_pitch,
                                             r.second_scales_pitch, r.second_tensor_scale_pitch,
                                             r.second_biases_pitch, r.second_input_order_pitch, e);
    }
    if (r.third_descriptors != nullptr) {
      r.third_descriptors[c] = MovedOperand(r.third_first, r.third_data_pitch, r.third_scales_pitch,
                                            r.third_tensor_scale_pitch, r.third_biases_pitch,
                                            r.third_input_order_pitch, e);
    }
    if (r.second_scales_out != nullptr) r.second_scales_out[c] = r.second_scale_src[e];
    if (r.gate_scales_out != nullptr) r.gate_scales_out[c] = r.gate_scale_src[e];
    if (emit_tiles) {
      const auto ucnt = static_cast<std::uint32_t>(cnt);
      for (std::uint32_t off = 0; off < ucnt; off += r.tile_m) {
        const std::uint32_t m_cnt = min(r.tile_m, ucnt - off);
        r.tile_descs[tile_idx++] = GroupedTileDesc{.group = c,
                                                   .m_start = static_cast<std::uint32_t>(at) + off,
                                                   .m_count = m_cnt,
                                                   .pad = 0U};
      }
      if (c + 1U == used_groups) *r.tile_count = tile_idx;
    }
    at += cnt;
    if (c + 1U == used_groups) r.offsets[r.groups] = at;
    ++c;
  }
  for (std::uint32_t g = used_groups + threadIdx.x; g < r.groups; g += blockDim.x) {
    r.offsets[g] = total;
    if (r.active_experts != nullptr) r.active_experts[g] = UINT32_MAX;
    r.descriptors[g] = Operand{};
    if (r.second_descriptors != nullptr) r.second_descriptors[g] = Operand{};
    if (r.third_descriptors != nullptr) r.third_descriptors[g] = Operand{};
    if (r.second_scales_out != nullptr) r.second_scales_out[g] = 0.0F;
    if (r.gate_scales_out != nullptr) r.gate_scales_out[g] = 0.0F;
  }
  if (threadIdx.x == 0 && used_groups == 0U) {
    r.offsets[r.groups] = 0;
    if (emit_tiles) *r.tile_count = 0U;
  }
  RoutePdlLc();
}

__global__ void __launch_bounds__(kMultiThreads) RouteScatterKernel(const ResidentRoute r) {
  RoutePdlSync();
  const std::uint32_t pairs = r.used * r.tokens;
  std::int32_t* const cursor = r.work_counts + r.experts;
  const std::uint32_t stride = gridDim.x * blockDim.x;
  for (std::uint32_t p = (blockIdx.x * blockDim.x) + threadIdx.x; p < pairs; p += stride) {
    const std::uint32_t t = p / r.used, j = p % r.used;
    const std::int32_t e = r.ids[(static_cast<std::uint64_t>(t) * r.ids_stride) + j];
    if (e < 0 || static_cast<std::uint32_t>(e) >= r.experts || cursor[e] < 0) {
      ZeroDroppedRow(r, p);
      ZeroThirdDroppedRow(r, p);
      continue;
    }
    const std::int32_t at_pair = atomicAdd(&cursor[e], 1);
    r.pair_rows[at_pair] = static_cast<std::int32_t>(r.per_slot_input ? p : t);
    r.pair_out[at_pair] = static_cast<std::int32_t>(p);
  }
  RoutePdlLc();
}

__global__ void __launch_bounds__(kThreads) RouteDescriptorsOnlyKernel(const ResidentRoute r) {
  RoutePdlSync();
  for (std::uint32_t c = threadIdx.x; c < r.groups; c += blockDim.x) {
    const std::uint32_t e = r.active_experts[c];
    if (e < r.experts) {
      r.descriptors[c] = MovedOperand(r.first, r.data_pitch, r.scales_pitch, r.tensor_scale_pitch,
                                      r.biases_pitch, r.input_order_pitch, e);
    } else {
      r.descriptors[c] = Operand{};
    }
  }
  const std::uint32_t pairs = r.used * r.tokens;
  if (static_cast<std::uint32_t>(r.offsets[r.groups]) < pairs &&
      (r.y != nullptr || r.y_bf16 != nullptr)) {
    for (std::uint32_t p = threadIdx.x; p < pairs; p += blockDim.x) {
      const std::uint32_t t = p / r.used, j = p % r.used;
      const std::int32_t e = r.ids[(static_cast<std::uint64_t>(t) * r.ids_stride) + j];
      if (e < 0 || static_cast<std::uint32_t>(e) >= r.experts) {
        ZeroDroppedRow(r, p);
      }
    }
  }
  RoutePdlLc();
}

}  // namespace

Status PrepareResidentRoute(const ResidentRoute& r, Stream stream) {
  const std::uint64_t pairs = static_cast<std::uint64_t>(r.used) * r.tokens;
  if (r.experts == 0 || r.experts > kMaxResidentExperts || r.used == 0 || r.tokens == 0 ||
      pairs > static_cast<std::uint64_t>(INT32_MAX) || r.groups == 0 ||
      r.groups > (pairs < r.experts ? pairs : r.experts) || r.ids == nullptr ||
      r.ids_stride < r.used || r.descriptors == nullptr || r.offsets == nullptr ||
      r.pair_rows == nullptr || r.pair_out == nullptr ||
      ((r.y != nullptr || r.y_bf16 != nullptr) && r.y_stride < r.y_outputs) ||
      ((r.third_y != nullptr || r.third_y_bf16 != nullptr) &&
       r.third_y_stride < r.third_y_outputs) ||
      ((r.tile_descs != nullptr) != (r.tile_count != nullptr)) ||
      (r.tile_descs != nullptr && r.tile_m == 0) ||
      ((r.second_scale_src != nullptr) != (r.second_scales_out != nullptr)) ||
      ((r.gate_scale_src != nullptr) != (r.gate_scales_out != nullptr)))
    return std::unexpected(std::format("grouped route: {} experts, {} used of {} tokens, {} groups",
                                       r.experts, r.used, r.tokens, r.groups));
  auto* const s = static_cast<cudaStream_t>(stream);
  cudaError_t error = cudaSuccess;
  if (pairs > kMultiCtaRouteMinPairs && r.work_counts != nullptr) {
    const cudaError_t memset_err = cudaMemsetAsync(
        r.work_counts, 0, static_cast<std::size_t>(r.experts) * sizeof(std::int32_t), s);
    if (memset_err != cudaSuccess)
      return std::unexpected(std::string("grouped route: ") + cudaGetErrorString(memset_err));
    const std::uint64_t raw_blocks =
        (pairs + (kMultiThreads * 4ULL) - 1ULL) / (kMultiThreads * 4ULL);
    const unsigned blocks = static_cast<unsigned>(
        raw_blocks < 1ULL ? 1ULL : (raw_blocks > kMaxMultiBlocks ? kMaxMultiBlocks : raw_blocks));
    error = LaunchRouteWithPdl(RouteHistogramKernel, dim3(blocks), dim3(kMultiThreads), s, r);
    if (error == cudaSuccess)
      error = LaunchRouteWithPdl(RouteCompactAndTilesKernel, dim3(1), dim3(kThreads), s, r);
    if (error == cudaSuccess)
      error = LaunchRouteWithPdl(RouteScatterKernel, dim3(blocks), dim3(kMultiThreads), s, r);
  } else {
    error = LaunchRouteWithPdl(RouteKernel, dim3(1), dim3(kThreads), s, r);
  }
  if (error != cudaSuccess)
    return std::unexpected(std::string("grouped route: ") + cudaGetErrorString(error));
  return {};
}

Status PrepareResidentDescriptorsOnly(const ResidentRoute& r, Stream stream) {
  const std::uint64_t pairs = static_cast<std::uint64_t>(r.used) * r.tokens;
  if (r.experts == 0 || r.experts > kMaxResidentExperts || r.used == 0 || r.tokens == 0 ||
      pairs > static_cast<std::uint64_t>(INT32_MAX) || r.groups == 0 ||
      r.groups > (pairs < r.experts ? pairs : r.experts) || r.ids == nullptr ||
      r.ids_stride < r.used || r.descriptors == nullptr || r.offsets == nullptr ||
      r.active_experts == nullptr ||
      ((r.y != nullptr || r.y_bf16 != nullptr) && r.y_stride < r.y_outputs))
    return std::unexpected(
        std::format("grouped route descriptors: {} experts, {} used of {} tokens, {} groups",
                    r.experts, r.used, r.tokens, r.groups));
  auto* const s = static_cast<cudaStream_t>(stream);
  const cudaError_t error =
      LaunchRouteWithPdl(RouteDescriptorsOnlyKernel, dim3(1), dim3(kThreads), s, r);
  if (error != cudaSuccess)
    return std::unexpected(std::string("grouped route descriptors: ") + cudaGetErrorString(error));
  return {};
}

}  // namespace llmp::kernels::decode
