// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "providers/cuda/cuda_collective.h"
namespace llmp::providers {
namespace {
using Error = CollectiveError;
using Op = CollectiveOp;
using Element = CollectiveElement;
__device__ uint64_t Now() {
  uint64_t n;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(n));
  return n;
}
__device__ bool Fail(CollectiveRing* h, Error e) {
  atomicCAS_system(&h->gpu_error, 0u, static_cast<unsigned>(e));
  return false;
}
__device__ unsigned LoadError(uint32_t* ptr) {
  unsigned e;
  asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(e) : "l"(ptr) : "memory");
  return e;
}
__device__ uint64_t Load(uint64_t* ptr) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0,[%1];" : "=l"(v) : "l"(ptr) : "memory");
  return v;
}
struct Work : CollectiveTile {
  __device__ bool Ready(bool stage, uint64_t seq, uint64_t timeout) {
    if (LoadError(&h->gpu_error) || LoadError(&h->host_error)) return false;
    if (!timeout || seq >> 48 != h->session || (seq - ordinal) >> 48 != h->session)
      return Fail(h, Error::kDesync);
    auto& s = h->slots[seq % 4];
    auto start = Now();
    if (stage && h->last && seq != h->last + 1) return Fail(h, Error::kDesync);
    auto expected = stage ? Load(&s.doorbell) : seq;
    for (unsigned i = 0; i < (!stage && !(call.op == Op::kBroadcast && rank == call.root) &&
                                      bytes > kStripeThreshold
                                  ? 2u
                                  : 1u);
         ++i) {
      for (;;) {
        auto v = Load(stage ? &s.tx_free_seq : &s.rx[i]);
        if (v == expected) break;
        if (v > expected || (v && v >> 48 != h->session)) return Fail(h, Error::kDesync);
        if (LoadError(&h->gpu_error) || LoadError(&h->host_error)) return false;
        if (Now() - start >= timeout) return Fail(h, Error::kTimeout);
      }
    }
    return true;
  }
};
__device__ void Copy(uint64_t dst, uint64_t src, uint64_t n, unsigned i) {
  if (!((dst | src) % 16) && i < n / 16) {
    reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    return;
  }
  for (uint64_t j = uint64_t{i} * 16; j < n && j < uint64_t{i} * 16 + 16; ++j)
    reinterpret_cast<unsigned char*>(dst)[j] = reinterpret_cast<const unsigned char*>(src)[j];
}
__device__ unsigned Add(unsigned a, unsigned b, Element el) {
  if (el == Element::kI32) return a + b;
  if (el == Element::kF32) return __float_as_uint(__uint_as_float(a) + __uint_as_float(b));
  unsigned result;
  if (el == Element::kF16) {
    __half2 x, y;
    memcpy(&x, &a, 4);
    memcpy(&y, &b, 4);
    auto z = __hadd2(x, y);
    memcpy(&result, &z, 4);
  } else {
    __nv_bfloat162 x, y;
    memcpy(&x, &a, 4);
    memcpy(&y, &b, 4);
    auto z = __hadd2(x, y);
    memcpy(&result, &z, 4);
  }
  return result;
}
__device__ void Reduce(uint64_t dst, uint64_t a, uint64_t b, Element el, uint64_t n, unsigned i) {
  if (!((dst | a | b) % 16) && i < n / 16) {
    auto x = reinterpret_cast<const uint4*>(a)[i], y = reinterpret_cast<const uint4*>(b)[i];
    reinterpret_cast<uint4*>(dst)[i] =
        make_uint4(Add(x.x, y.x, el), Add(x.y, y.y, el), Add(x.z, y.z, el), Add(x.w, y.w, el));
    return;
  }
  unsigned width = el == Element::kF16 || el == Element::kBf16 ? 2 : 4;
  for (uint64_t j = uint64_t{i} * 16; j < n && j < uint64_t{i} * 16 + 16; j += width) {
    unsigned x = 0, y = 0;
    memcpy(&x, reinterpret_cast<void*>(a + j), width);
    memcpy(&y, reinterpret_cast<void*>(b + j), width);
    unsigned sum = Add(x, y, el);
    memcpy(reinterpret_cast<void*>(dst + j), &sum, width);
  }
}
__device__ void ProcessTile(Work w, bool stage) {
  auto* phase = reinterpret_cast<const PhaseControl*>(w.call.phase);
  uint64_t seq = phase->seq_base + w.ordinal;
  __shared__ bool ready;
  if (!threadIdx.x) ready = w.Ready(stage, seq, phase->timeout_ns);
  __syncthreads();
  if (!ready) return;
  auto& slot = w.h->slots[seq % 4];
  auto tx = reinterpret_cast<uint64_t>(w.h + 1) + (seq % 4) * w.stride;
  auto rx = tx + 4 * w.stride;
  auto in = w.call.input + w.offset, out = w.call.output + w.offset;
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (stage) {
#pragma unroll 4
    for (; uint64_t{i} * 16 < w.bytes; i += blockDim.x * gridDim.x) Copy(tx, in, w.bytes, i);
    __syncthreads();
    // No grid barrier. The last block acquires every preceding release.
    if (!threadIdx.x) {
      unsigned old = 0;
      if (gridDim.x > 1)
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0,[%1],1;"
                     : "=r"(old)
                     : "l"(&slot.blocks)
                     : "memory");
      if (old + 1 == gridDim.x) {
        slot.blocks = 0;
        slot.bytes = w.bytes;
        w.h->last = seq;
        asm volatile("st.release.sys.global.u64 [%0],%1;" ::"l"(&slot.doorbell), "l"(seq)
                     : "memory");
      }
    }
  } else {
    auto a = w.rank ? rx : in, b = w.rank ? in : rx;
    for (; uint64_t{i} * 16 < w.bytes; i += blockDim.x * gridDim.x) switch (w.call.op) {
        case Op::kAllReduceSum:
          Reduce(out, a, b, w.call.element, w.bytes, i);
          break;
        case Op::kAllGather:
          Copy(out + w.rank * w.total, in, w.bytes, i);
          Copy(out + (1 - w.rank) * w.total, rx, w.bytes, i);
          break;
        case Op::kSendRecv:
          Copy(out, rx, w.bytes, i);
          break;
        case Op::kBroadcast:
          if (w.rank != w.call.root || w.call.input != w.call.output)
            Copy(out, w.call.root ? b : a, w.bytes, i);
          break;
        case Op::kBarrier:
          break;
        case Op::kVocabArgmax:
          for (uint64_t j = uint64_t{i} * 2; j < w.bytes / 8 && j < uint64_t{i} * 2 + 2; ++j) {
            auto x = reinterpret_cast<VocabCandidate*>(a)[j],
                 y = reinterpret_cast<VocabCandidate*>(b)[j];
            auto best =
                y.value > x.value || (y.value == x.value && y.global_id < x.global_id) ? y : x;
            if (isnan(x.value) || isnan(y.value) || !isfinite(best.value))
              best = {__uint_as_float(0x7fc00000), kInvalidArgmaxId};
            reinterpret_cast<VocabCandidate*>(out)[j] = best;
          }
      }
  }
}
__global__ void Process(Work w, bool stage) { ProcessTile(w, stage); }
// One block owns the ring cursor. A block barrier retires every reader
// before reusing an RX slot, including on devices without cooperative launch.
__global__ void Process(Work w, ChunkPlan plan) {
  const auto fill = plan.chunks < plan.depth ? plan.chunks : plan.depth;
  uint64_t staged = 0, consumed = 0;
  while (consumed < plan.chunks) {
    const bool stage = staged < plan.chunks && staged - consumed < fill;
    const auto chunk = stage ? staged++ : consumed++;
    w.ordinal = w.call.ordinal + chunk;
    w.offset = chunk * plan.chunk_bytes;
    auto left = plan.bytes - w.offset;
    w.bytes = left < plan.chunk_bytes ? left : plan.chunk_bytes;
    if (stage && w.call.op == Op::kBroadcast && w.rank != w.call.root) w.bytes = 0;
    ProcessTile(w, stage);
    __syncthreads();
  }
}
}  // namespace
bool LaunchCollective(NativeStream stream, CollectiveCall c, ChunkPlan plan, uint64_t pool,
                      unsigned rank, uint64_t stride) {
  if (cudaGetLastError() != cudaSuccess) return false;
  auto s = static_cast<cudaStream_t>(stream.handle);
  if (plan.bytes <= 128 * 1024) {
    Work w{{reinterpret_cast<CollectiveRing*>(pool), c, 0, 0, plan.bytes, stride, c.ordinal, rank}};
    Process<<<1, 256, 0, s>>>(w, plan);
    return cudaGetLastError() == cudaSuccess;
  }
  for (uint64_t i = 0; i < 2 * plan.chunks; ++i) {
    auto step = plan.Step(i);
    auto chunk = plan.At(step.chunk);
    if (step.start && c.op == Op::kBroadcast && rank != c.root) chunk.bytes = 0;
    Work w{{reinterpret_cast<CollectiveRing*>(pool), c, chunk.offset, chunk.bytes, plan.bytes,
            stride, c.ordinal + step.chunk, rank}};
    unsigned grid = static_cast<unsigned>(std::max<uint64_t>(1, (chunk.bytes + 4095) / 4096));
    // Limit contention on the mapped control page. The grid-stride loops
    // cover the entire chunk even when many more tiles fit.
    grid = std::min(grid, step.start ? 8u : 16u);
    Process<<<grid, 256, 0, s>>>(w, step.start);
    if (cudaGetLastError() != cudaSuccess) return false;
  }
  return true;
}
}  // namespace llmp::providers
