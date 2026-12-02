// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>

#include <cstdint>
#include <expected>

#include "providers/device_runtime.h"

namespace llmp::providers {

namespace {

DeviceStatus Status(cudaError_t error) { return DeviceStatus(static_cast<int>(error)); }
std::unexpected<DeviceStatus> Failed(cudaError_t error) { return std::unexpected(Status(error)); }
cudaStream_t Native(NativeStream stream) { return static_cast<cudaStream_t>(stream.handle); }

__device__ __forceinline__ std::uint32_t LoadSystemAcquireU32(std::uint64_t addr) {
  std::uint32_t val = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
#else
  val = *reinterpret_cast<const volatile std::uint32_t*>(addr);
#endif
  return val;
}

__global__ void GuardAndRelayKernel(const ConditionalRelayParams* __restrict__ params,
                                    cudaGraphConditionalHandle handle) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  std::uint32_t should_run = 1;
  if (params != nullptr && params->mode != 0) {
    if (params->cancel_flag_host != 0) {
      if (LoadSystemAcquireU32(params->cancel_flag_host) != 0) {
        should_run = 0;
      }
    }
    if (should_run != 0) {
      const std::uint32_t segs =
          params->segment_count <= ConditionalRelayParams::kMaxSegments
              ? params->segment_count
              : ConditionalRelayParams::kMaxSegments;
      const std::uint32_t stops =
          params->stop_count <= ConditionalRelayParams::kMaxStopTokens
              ? params->stop_count
              : ConditionalRelayParams::kMaxStopTokens;
      const std::uint32_t vocab = params->vocab_size;
      const auto* head_out_dev = reinterpret_cast<const std::uint64_t*>(&params->head_out_dev);
      const auto* token_in_dev = reinterpret_cast<const std::uint64_t*>(&params->token_in_dev);
      const auto* sampled = reinterpret_cast<const std::uint8_t*>(&params->sampled);
      const auto* stop_tokens = reinterpret_cast<const std::int32_t*>(&params->stop_tokens);
      std::int32_t relayed[ConditionalRelayParams::kMaxSegments];
      for (std::uint32_t s = 0; s < segs; ++s) {
        if (head_out_dev[s] == 0 || token_in_dev[s] == 0) {
          should_run = 0;
          break;
        }
        const auto* head = reinterpret_cast<const std::int32_t*>(head_out_dev[s]);
        const std::int32_t token = head[0];
        if (sampled[s] != 0) {
          const std::int32_t status = head[1];
          if (status != 0) {
            should_run = 0;
            break;
          }
        }
        if (token < 0 || (vocab != 0 && static_cast<std::uint32_t>(token) >= vocab)) {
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
        relayed[s] = token;
      }
      if (should_run != 0) {
        for (std::uint32_t s = 0; s < segs; ++s) {
          auto* dst = reinterpret_cast<std::int32_t*>(token_in_dev[s]);
          *dst = relayed[s];
        }
      }
    }
  }
  if (params != nullptr && params->ran_flag_dev != 0) {
    *reinterpret_cast<std::uint32_t*>(params->ran_flag_dev) = should_run;
  }
  cudaGraphSetConditional(handle, should_run);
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
    void* args[2] = {&params_arg, &handle_arg};
    cudaKernelNodeParams kparams{};
    kparams.func = reinterpret_cast<void*>(GuardAndRelayKernel);
    kparams.gridDim = dim3(1, 1, 1);
    kparams.blockDim = dim3(1, 1, 1);
    kparams.sharedMemBytes = 0;
    kparams.kernelParams = args;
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
