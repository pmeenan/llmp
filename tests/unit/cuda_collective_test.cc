// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <atomic>
#include <cstring>
#include <thread>

#include "providers/collective_ring.h"

namespace llmp::providers {
void Replay(unsigned bytes, bool sum) {
  constexpr unsigned stride = 16384;
  CollectiveRing* ring = nullptr;
  ASSERT_EQ(cudaHostAlloc(&ring, sizeof(*ring) + 8 * stride, cudaHostAllocMapped), cudaSuccess);
  new (ring) CollectiveRing{};
  ring->session = 1;
  void* device = nullptr;
  ASSERT_EQ(cudaHostGetDevicePointer(&device, ring, 0), cudaSuccess);
  PhaseControl* control = nullptr;
  ASSERT_EQ(cudaMallocManaged(&control, sizeof(*control)), cudaSuccess);
  new (control) PhaseControl{.seq_base = MakeSeqBase(1, 1)};
  unsigned char* input = nullptr;
  unsigned char* output = nullptr;
  ASSERT_EQ(cudaMalloc(&input, bytes), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&output, bytes), cudaSuccess);
  cudaStream_t stream{};
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  CollectiveCall call{.op = sum ? CollectiveOp::kAllReduceSum : CollectiveOp::kSendRecv,
                      .element = sum ? CollectiveElement::kI32 : CollectiveElement::kByte,
                      .count = sum ? bytes / 4 : bytes,
                      .input = reinterpret_cast<uint64_t>(input),
                      .output = reinterpret_cast<uint64_t>(output),
                      .phase = reinterpret_cast<uint64_t>(control)};
  auto plan = PlanChunks(call, {.max_chunk_bytes = stride});
  ASSERT_TRUE(plan);
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
  const bool launched =
      LaunchCollective({stream}, call, *plan, reinterpret_cast<uint64_t>(device), 0, stride);
  cudaGraph_t graph{};
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_TRUE(launched);
  std::size_t nodes = 0;
  ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &nodes), cudaSuccess);
  EXPECT_EQ(nodes, bytes <= 131072 ? 1U : 2 * plan->chunks);
  cudaGraphExec_t exec{};
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  std::vector<unsigned char> data(bytes);
  for (unsigned replay = 0; replay < 2; ++replay) {
    for (unsigned i = 0; i < bytes; ++i) data[i] = static_cast<unsigned char>(i / stride + replay);
    ASSERT_EQ(cudaMemcpy(input, data.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
    const auto base = control->seq_base;
    std::jthread proxy([&](std::stop_token stop) {
      for (uint64_t i = 0; i < plan->chunks; ++i) {
        auto seq = base + i;
        auto& slot = ring->slots[seq % 4];
        while (std::atomic_ref(slot.doorbell).load(std::memory_order_acquire) != seq)
          if (stop.stop_requested()) return;
        auto* tx = reinterpret_cast<std::byte*>(ring + 1) + (seq % 4) * stride;
        std::memcpy(tx + 4 * stride, tx, slot.bytes);
        for (auto& rail : slot.rx) std::atomic_ref(rail).store(seq, std::memory_order_release);
        std::atomic_ref(slot.tx_free_seq).store(seq, std::memory_order_release);
      }
    });
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(ring->gpu_error, 0U);
    proxy.join();
    std::vector<unsigned char> got(bytes);
    ASSERT_EQ(cudaMemcpy(got.data(), output, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    if (sum)
      for (auto& byte : data) byte *= 2;
    EXPECT_EQ(got, data);
    control->seq_base += plan->chunks;
  }
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);
  cudaFree(input);
  cudaFree(output);
  cudaFree(control);
  cudaFreeHost(ring);
}
TEST(CudaCollective, CapturedRingWrapAndShortTail) {
  Replay(128 * 1024 - 3, false);
  Replay(128 * 1024, true);
  Replay(512 * 1024 + 13, false);
  Replay(512 * 1024, true);
}
}  // namespace llmp::providers
