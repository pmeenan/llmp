// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>

#include "providers/device_runtime.h"

namespace llmp::providers {

namespace {

DeviceStatus Status(cudaError_t error) { return DeviceStatus(static_cast<int>(error)); }
std::unexpected<DeviceStatus> Failed(cudaError_t error) { return std::unexpected(Status(error)); }
cudaStream_t Native(NativeStream stream) { return static_cast<cudaStream_t>(stream.handle); }

template <typename T>
__device__ __forceinline__ T* DevPtr(std::uint64_t addr) {
  return reinterpret_cast<T*>(addr);  // NOLINT(performance-no-int-to-ptr)
}

__device__ __forceinline__ std::uint32_t LoadSystemAcquireU32(std::uint64_t addr) {
  std::uint32_t val = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
#else
  val = *DevPtr<const volatile std::uint32_t>(addr);
#endif
  return val;
}

constexpr std::uint32_t kMissBlockSlot = 0xFFFFFFFFU;
constexpr std::uint64_t kPleBlockBytes = 4096ULL;
constexpr std::uint64_t kPleBlockShift = 12U;
constexpr std::uint32_t kRelayThreads = 128U;

__global__ void GuardAndRelayKernel(const ConditionalRelayParams* __restrict__ params,
                                    cudaGraphConditionalHandle handle) {
  __shared__ std::uint32_t s_run;
  // NOLINTBEGIN(modernize-avoid-c-arrays): CUDA shared memory in device code.
  __shared__ std::int32_t s_relayed[ConditionalRelayParams::kMaxSegments];
  __shared__ std::uint32_t s_slots[static_cast<std::size_t>(ConditionalRelayParams::kMaxRowTables) *
                                   ConditionalRelayParams::kMaxRowTableBlocks];
  // NOLINTEND(modernize-avoid-c-arrays)

  if (threadIdx.x == 0 && blockIdx.x == 0) {
    std::uint32_t should_run = 1;
    std::uint32_t segs = 0;
    if (params != nullptr && params->mode != 0) {
      if (params->cancel_flag_host != 0) {
        if (LoadSystemAcquireU32(params->cancel_flag_host) != 0) {
          should_run = 0;
        }
      }
      if (should_run != 0) {
        segs = params->segment_count <= ConditionalRelayParams::kMaxSegments
                   ? params->segment_count
                   : ConditionalRelayParams::kMaxSegments;
        const std::uint32_t stops = params->stop_count <= ConditionalRelayParams::kMaxStopTokens
                                        ? params->stop_count
                                        : ConditionalRelayParams::kMaxStopTokens;
        const std::uint32_t vocab = params->vocab_size;
        const auto* head_out_dev = reinterpret_cast<const std::uint64_t*>(&params->head_out_dev);
        const auto* token_in_dev = reinterpret_cast<const std::uint64_t*>(&params->token_in_dev);
        const auto* sampled = reinterpret_cast<const std::uint8_t*>(&params->sampled);
        const auto* stop_tokens = reinterpret_cast<const std::int32_t*>(&params->stop_tokens);
        for (std::uint32_t s = 0; s < segs; ++s) {
          if (head_out_dev[s] == 0 ||
              (token_in_dev[s] == 0 && (segs != 1 || params->row_table_count == 0))) {
            should_run = 0;
            break;
          }
          const auto* head = DevPtr<const std::int32_t>(head_out_dev[s]);
          const std::int32_t token = head[0];
          const auto u_token = static_cast<std::uint32_t>(token);
          if (sampled[s] != 0) {
            const std::int32_t status = head[1];
            if (status != 0) {
              should_run = 0;
              break;
            }
          }
          if (token < 0 || (vocab != 0 && u_token >= vocab)) {
            should_run = 0;
            break;
          }
          for (std::uint32_t k = 0; k < stops; ++k) {
            if (token == stop_tokens[k]) {
              should_run = 0;
              break;
            }
          }
          if (should_run == 0) break;
          s_relayed[s] = token;
        }
      }
      if (should_run != 0 && params->row_table_count != 0) {
        const std::uint32_t tables = params->row_table_count;
        if (segs != 1 || tables > ConditionalRelayParams::kMaxRowTables) {
          should_run = 0;
        } else {
          const std::int32_t token = s_relayed[0];
          const auto u_token = static_cast<std::uint32_t>(token);
          const auto* row_tables = reinterpret_cast<const RowTableRelay*>(&params->row_tables);
          for (std::uint32_t t = 0; t < tables; ++t) {
            const RowTableRelay& rt = row_tables[t];
            if (rt.slots_dev == 0 || rt.buffer_dev == 0 || rt.block_slots_dev == 0 ||
                rt.row_bytes == 0 || token < 0 || u_token >= rt.num_rows) {
              should_run = 0;
              break;
            }
            const std::uint64_t start =
                rt.file_offset + (static_cast<std::uint64_t>(token) * rt.row_bytes);
            const std::uint64_t a = start >> kPleBlockShift;
            const std::uint64_t b =
                (start + rt.row_bytes + (kPleBlockBytes - 1ULL)) >> kPleBlockShift;
            const std::uint64_t nblk = b - a;
            if (nblk == 0 || nblk > ConditionalRelayParams::kMaxRowTableBlocks ||
                b > rt.num_blocks || (b << kPleBlockShift) > rt.file_bytes) {
              should_run = 0;
              break;
            }
            const auto* block_slots = DevPtr<const volatile std::uint32_t>(rt.block_slots_dev);
            for (std::uint64_t k = 0; k < nblk; ++k) {
              const std::uint32_t slot = block_slots[a + k];
              if (slot == kMissBlockSlot) {
                should_run = 0;
                break;
              }
              s_slots[(static_cast<std::size_t>(t) * ConditionalRelayParams::kMaxRowTableBlocks) +
                      k] = slot;
            }
            if (should_run == 0) break;
          }
        }
      }
    }
    s_run = should_run;
  }
  __syncthreads();

  const std::uint32_t run = s_run;
  if (run != 0 && params != nullptr && params->mode != 0 && params->row_table_count != 0) {
    const std::int32_t token = s_relayed[0];
    const std::uint32_t tables = params->row_table_count;
    const auto* row_tables = reinterpret_cast<const RowTableRelay*>(&params->row_tables);
    for (std::uint32_t t = 0; t < tables; ++t) {
      const RowTableRelay& rt = row_tables[t];
      const std::uint64_t start =
          rt.file_offset + (static_cast<std::uint64_t>(token) * rt.row_bytes);
      const std::uint64_t a = start >> kPleBlockShift;
      const std::uint32_t* slots_ptr =
          &s_slots[static_cast<std::size_t>(t) * ConditionalRelayParams::kMaxRowTableBlocks];
      if (((start & 3ULL) == 0ULL) && ((rt.row_bytes & 3ULL) == 0ULL) &&
          ((rt.slots_dev & 3ULL) == 0ULL)) {
        auto* dst32 = DevPtr<std::uint32_t>(rt.slots_dev);
        const std::uint64_t nwords = rt.row_bytes >> 2U;
        for (std::uint64_t w = threadIdx.x; w < nwords; w += blockDim.x) {
          const std::uint64_t file_pos = start + (w << 2U);
          const std::uint64_t blk_rel = (file_pos >> kPleBlockShift) - a;
          const std::uint64_t off_in_blk = file_pos & (kPleBlockBytes - 1ULL);
          const std::uint32_t slot = slots_ptr[blk_rel];
          const auto* src32 = DevPtr<const std::uint32_t>(
              rt.buffer_dev + (static_cast<std::uint64_t>(slot) << kPleBlockShift) + off_in_blk);
          dst32[w] = *src32;
        }
      } else {
        auto* dst = DevPtr<std::uint8_t>(rt.slots_dev);
        for (std::uint64_t idx = threadIdx.x; idx < rt.row_bytes; idx += blockDim.x) {
          const std::uint64_t file_pos = start + idx;
          const std::uint64_t blk_rel = (file_pos >> kPleBlockShift) - a;
          const std::uint64_t off_in_blk = file_pos & (kPleBlockBytes - 1ULL);
          const std::uint32_t slot = slots_ptr[blk_rel];
          const auto* src = DevPtr<const std::uint8_t>(
              rt.buffer_dev + (static_cast<std::uint64_t>(slot) << kPleBlockShift) + off_in_blk);
          dst[idx] = *src;
        }
      }
    }
    __syncthreads();
  }

  if (threadIdx.x == 0 && blockIdx.x == 0) {
    if (run != 0 && params != nullptr && params->mode != 0) {
      const std::uint32_t segs = params->segment_count <= ConditionalRelayParams::kMaxSegments
                                     ? params->segment_count
                                     : ConditionalRelayParams::kMaxSegments;
      const auto* token_in_dev = reinterpret_cast<const std::uint64_t*>(&params->token_in_dev);
      for (std::uint32_t s = 0; s < segs; ++s) {
        if (token_in_dev[s] != 0) {
          auto* dst = DevPtr<std::int32_t>(token_in_dev[s]);
          *dst = s_relayed[s];
        }
      }
    }
    if (params != nullptr && params->ran_flag_dev != 0) {
      *DevPtr<std::uint32_t>(params->ran_flag_dev) = run;
    }
    cudaGraphSetConditional(handle, run);
  }
}

}  // namespace

bool SupportsConditionalReplay() { return true; }

const void* BuiltinProbeKernelSymbol() {
  return reinterpret_cast<const void*>(&GuardAndRelayKernel);
}

std::expected<RecordedWork, DeviceStatus> EndRecordingConditional(
    NativeStream stream, const ConditionalRelayParams* params_dev, std::size_t* nodes_out) {
  cudaGraph_t body_graph = nullptr;
  if (const cudaError_t r = cudaStreamEndCapture(Native(stream), &body_graph); r != cudaSuccess) {
    if (body_graph != nullptr) {
      (void)cudaGraphDestroy(body_graph);
    }
    return Failed(r);
  }
  if (params_dev == nullptr) {
    (void)cudaGraphDestroy(body_graph);
    return Failed(cudaErrorInvalidValue);
  }
  if (nodes_out != nullptr) {
    std::size_t body_nodes = 0;
    (void)cudaGraphGetNodes(body_graph, nullptr, &body_nodes);
    *nodes_out = body_nodes + 2;
  }
  cudaGraph_t parent_graph = nullptr;
  if (const cudaError_t r = cudaGraphCreate(&parent_graph, 0); r != cudaSuccess) {
    (void)cudaGraphDestroy(body_graph);
    return Failed(r);
  }
  cudaGraphConditionalHandle handle = 0;
  if (const cudaError_t r =
          cudaGraphConditionalHandleCreate(&handle, parent_graph, 0, cudaGraphCondAssignDefault);
      r != cudaSuccess) {
    (void)cudaGraphDestroy(parent_graph);
    (void)cudaGraphDestroy(body_graph);
    return Failed(r);
  }
  cudaGraphNode_t guard_node = nullptr;
  {
    const ConditionalRelayParams* params_arg = params_dev;
    cudaGraphConditionalHandle handle_arg = handle;
    std::array<void*, 2> args{static_cast<void*>(&params_arg), &handle_arg};
    cudaKernelNodeParams kparams{};
    kparams.func = reinterpret_cast<void*>(GuardAndRelayKernel);
    kparams.gridDim = dim3(1, 1, 1);
    kparams.blockDim = dim3(kRelayThreads, 1, 1);
    kparams.sharedMemBytes = 0;
    kparams.kernelParams = args.data();
    kparams.extra = nullptr;
    if (const cudaError_t r =
            cudaGraphAddKernelNode(&guard_node, parent_graph, nullptr, 0, &kparams);
        r != cudaSuccess) {
      (void)cudaGraphDestroy(parent_graph);
      (void)cudaGraphDestroy(body_graph);
      return Failed(r);
    }
  }
  cudaGraphNodeParams cparams{};
  cparams.type = cudaGraphNodeTypeConditional;
  cparams.conditional.handle = handle;
  cparams.conditional.type = cudaGraphCondTypeIf;
  cparams.conditional.size = 1;
  cudaGraphNode_t cond_node = nullptr;
  if (const cudaError_t r =
          cudaGraphAddNode(&cond_node, parent_graph, &guard_node, nullptr, 1, &cparams);
      r != cudaSuccess) {
    (void)cudaGraphDestroy(parent_graph);
    (void)cudaGraphDestroy(body_graph);
    return Failed(r);
  }
  cudaGraph_t if_body = cparams.conditional.phGraph_out[0];
  cudaGraphNode_t child_node = nullptr;
  if (const cudaError_t r =
          cudaGraphAddChildGraphNode(&child_node, if_body, nullptr, 0, body_graph);
      r != cudaSuccess) {
    (void)cudaGraphDestroy(parent_graph);
    (void)cudaGraphDestroy(body_graph);
    return Failed(r);
  }
  (void)cudaGraphDestroy(body_graph);
  cudaGraphExec_t executable = nullptr;
  if (const cudaError_t r = cudaGraphInstantiate(&executable, parent_graph, 0); r != cudaSuccess) {
    (void)cudaGraphDestroy(parent_graph);
    return Failed(r);
  }
  (void)cudaGraphDestroy(parent_graph);
  return RecordedWork(nullptr, executable);
}

}  // namespace llmp::providers
