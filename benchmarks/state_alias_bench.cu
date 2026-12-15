// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// R0 (docs/state-block-sharing.md): what sharing immutable state by aliasing
// its physical extents costs on this device, against today's copy. A state
// tensor that grows with positions starts on a 2 MiB extent boundary and is
// laid out a cell per position (model/state_contract.h, ExtentLayout), so an
// extent wholly below a fork point holds only shared positions: mapping that
// extent's backing into a second region gives the branch the same bytes at
// the same offsets, with no kernel or layout change. Driver API directly (the
// provider refuses a second mapping of one backing; this is the prototype).
//
// Modes, each printing CSV (# lines are comments):
//   ops [ROUNDS]          granularity, then per-2 MiB-extent costs of create,
//                         map, access, unmap and release over 256 extents
//   fork [ROUNDS]         per geometry and prefix: fork by alias (map every
//                         whole shared extent, a reserve handle for each
//                         tensor's partial tail extent, one access call per
//                         tensor, the tails' bytes copied), its release
//                         (unmap), and today's copy of the prefix into an
//                         already backed region; every round's alias fork
//                         is checked byte for byte and for a private tail
//                         (exit 1 on a mismatch)
//   interfere [ROUNDS]    a memory-bound read kernel's time alone and while
//                         another thread aliases, accesses and unmaps 64
//                         extents in a loop; the loop's time alone and
//                         beside the kernel; read bandwidth before any
//                         alias, then through aliased against private
//                         mappings
//
// Geometries are the state of each model's growing per-position tensors (K
// and V per layer, or one MLA latent per layer) at a 32K context:
//   qwen2.5-0.5b  48 tensors of 256-byte cells (2 KV heads x 64, F16)
//   llama-8b      64 tensors of 2,048-byte cells (8 KV heads x 128, F16)
//   dsv2-lite     27 tensors of 1,152-byte cells (MLA latent 512 + rope 64)
//
//   llmp_state_alias_bench ops|fork|interfere [N]

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <thread>
#include <vector>

namespace {

constexpr std::uint64_t kExtent = std::uint64_t{2} << 20U;

void Die(const char* what, const char* detail) {
  std::fprintf(stderr, "state_alias_bench: %s: %s\n", what, detail);
  std::exit(1);
}
void Check(CUresult result, const char* what) {
  if (result != CUDA_SUCCESS) {
    const char* name = nullptr;
    cuGetErrorName(result, &name);
    Die(what, name != nullptr ? name : "?");
  }
}
void Check(cudaError_t result, const char* what) {
  if (result != cudaSuccess) Die(what, cudaGetErrorString(result));
}

double Now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double Median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

CUmemAllocationProp DeviceProp() {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = 0;
  return prop;
}

CUmemAccessDesc DeviceAccess() {
  CUmemAccessDesc access{};
  access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  access.location.id = 0;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  return access;
}

CUmemGenericAllocationHandle Create() {
  CUmemAllocationProp prop = DeviceProp();
  CUmemGenericAllocationHandle handle = 0;
  Check(cuMemCreate(&handle, kExtent, &prop, 0), "cuMemCreate");
  return handle;
}

void Access(CUdeviceptr at, std::uint64_t bytes) {
  CUmemAccessDesc access = DeviceAccess();
  Check(cuMemSetAccess(at, bytes, &access, 1), "cuMemSetAccess");
}

CUdeviceptr Reserve(std::uint64_t bytes) {
  CUdeviceptr base = 0;
  Check(cuMemAddressReserve(&base, bytes, kExtent, 0, 0), "cuMemAddressReserve");
  return base;
}

// ------------------------------------------------------------------ ops

void Ops(int rounds) {
  CUmemAllocationProp prop = DeviceProp();
  std::size_t minimum = 0;
  std::size_t recommended = 0;
  Check(cuMemGetAllocationGranularity(&minimum, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
        "granularity");
  Check(cuMemGetAllocationGranularity(&recommended, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED),
        "granularity");
  int driver = 0;
  Check(cuDriverGetVersion(&driver), "cuDriverGetVersion");
  std::printf("# driver_api,%d\n# granularity_min_bytes,%zu\n# granularity_recommended_bytes,%zu\n",
              driver, minimum, recommended);
  constexpr int kCount = 256;
  std::printf("op,extents,us_per_extent_median\n");
  std::vector<double> create, map, access_each, access_one, alias_map, alias_access, unmap_each,
      unmap_one, release;
  const CUdeviceptr base = Reserve(kCount * kExtent);
  const CUdeviceptr alias = Reserve(kCount * kExtent);
  std::vector<CUmemGenericAllocationHandle> handles(kCount);
  for (int r = 0; r < rounds; ++r) {
    double t = Now();
    for (auto& h : handles) h = Create();
    create.push_back((Now() - t) / kCount * 1e6);
    t = Now();
    for (int i = 0; i < kCount; ++i) {
      Check(cuMemMap(base + i * kExtent, kExtent, 0, handles[i], 0), "cuMemMap");
    }
    map.push_back((Now() - t) / kCount * 1e6);
    t = Now();
    if (r % 2 == 0) {
      for (int i = 0; i < kCount; ++i) Access(base + i * kExtent, kExtent);
      access_each.push_back((Now() - t) / kCount * 1e6);
    } else {
      Access(base, kCount * kExtent);
      access_one.push_back((Now() - t) / kCount * 1e6);
    }
    // A second mapping of the same backing (the alias), at another address.
    t = Now();
    for (int i = 0; i < kCount; ++i) {
      Check(cuMemMap(alias + i * kExtent, kExtent, 0, handles[i], 0), "cuMemMap alias");
    }
    alias_map.push_back((Now() - t) / kCount * 1e6);
    t = Now();
    Access(alias, kCount * kExtent);
    alias_access.push_back((Now() - t) / kCount * 1e6);
    t = Now();
    if (r % 2 == 0) {
      for (int i = 0; i < kCount; ++i) {
        Check(cuMemUnmap(alias + i * kExtent, kExtent), "cuMemUnmap");
      }
      unmap_each.push_back((Now() - t) / kCount * 1e6);
    } else {
      Check(cuMemUnmap(alias, kCount * kExtent), "cuMemUnmap");
      unmap_one.push_back((Now() - t) / kCount * 1e6);
    }
    Check(cuMemUnmap(base, kCount * kExtent), "cuMemUnmap");
    t = Now();
    for (auto h : handles) Check(cuMemRelease(h), "cuMemRelease");
    release.push_back((Now() - t) / kCount * 1e6);
  }
  auto row = [](const char* op, const std::vector<double>& v) {
    std::printf("%s,%d,%.2f\n", op, kCount, Median(v));
  };
  row("create", create);
  row("map", map);
  row("access_one_call_each", access_each);
  row("access_one_call", access_one);
  row("alias_map", alias_map);
  row("alias_access_one_call", alias_access);
  row("unmap_one_call_each", unmap_each);
  row("unmap_one_call", unmap_one);
  row("release", release);
  Check(cuMemAddressFree(base, kCount * kExtent), "cuMemAddressFree");
  Check(cuMemAddressFree(alias, kCount * kExtent), "cuMemAddressFree");
}

// ------------------------------------------------------------------ fork

struct Geometry {
  const char* name;
  int tensors;
  std::uint64_t cell;
};
constexpr Geometry kGeometries[] = {
    {"qwen2.5-0.5b", 48, 256},
    {"llama-8b", 64, 2048},
    {"dsv2-lite", 27, 1152},
};
constexpr std::uint64_t kContext = 32768;

std::uint64_t Extents(std::uint64_t bytes) { return (bytes + kExtent - 1) / kExtent; }

__global__ void Fill(std::uint32_t* p, std::uint64_t words, std::uint32_t seed) {
  for (std::uint64_t i = blockIdx.x * std::uint64_t{blockDim.x} + threadIdx.x; i < words;
       i += std::uint64_t{gridDim.x} * blockDim.x) {
    p[i] = static_cast<std::uint32_t>(i * 2654435761U) ^ seed;
  }
}

__global__ void Differ(const std::uint32_t* a, const std::uint32_t* b, std::uint64_t words,
                       unsigned long long* count) {
  for (std::uint64_t i = blockIdx.x * std::uint64_t{blockDim.x} + threadIdx.x; i < words;
       i += std::uint64_t{gridDim.x} * blockDim.x) {
    if (a[i] != b[i]) atomicAdd(count, 1ULL);
  }
}

// A region of `tensors` tensors, each `span` bytes (whole extents), every
// extent created and mapped; `handles[t * per + k]`.
struct Region {
  CUdeviceptr base = 0;
  std::uint64_t span = 0;
  int tensors = 0;
  std::vector<CUmemGenericAllocationHandle> handles;
};

Region Backed(int tensors, std::uint64_t span) {
  Region r{Reserve(tensors * span), span, tensors, {}};
  const std::uint64_t per = span / kExtent;
  r.handles.resize(tensors * per);
  for (std::uint64_t i = 0; i < r.handles.size(); ++i) {
    r.handles[i] = Create();
    Check(cuMemMap(r.base + i * kExtent, kExtent, 0, r.handles[i], 0), "cuMemMap");
  }
  Access(r.base, tensors * span);
  return r;
}

void Drop(Region& r) {
  Check(cuMemUnmap(r.base, r.tensors * r.span), "cuMemUnmap");
  for (auto h : r.handles) Check(cuMemRelease(h), "cuMemRelease");
  Check(cuMemAddressFree(r.base, r.tensors * r.span), "cuMemAddressFree");
  r.handles.clear();
}

unsigned long long Differences(CUdeviceptr a, CUdeviceptr b, std::uint64_t bytes,
                               unsigned long long* count) {
  Check(cudaMemset(count, 0, sizeof(*count)), "cudaMemset");
  Differ<<<240, 256>>>(reinterpret_cast<const std::uint32_t*>(a),
                       reinterpret_cast<const std::uint32_t*>(b), bytes / 4, count);
  Check(cudaDeviceSynchronize(), "Differ");
  unsigned long long host = 0;
  Check(cudaMemcpy(&host, count, sizeof(host), cudaMemcpyDeviceToHost), "cudaMemcpy");
  return host;
}

// False if any round's branch did not read the source's bytes or its
// tail was not private.
bool Fork(int rounds) {
  bool all_verified = true;
  unsigned long long* count = nullptr;
  Check(cudaMalloc(&count, sizeof(*count)), "cudaMalloc");
  cudaStream_t stream = nullptr;
  Check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  std::printf(
      "geometry,prefix,shared_extents,tail_extents,shared_mib,alias_fork_ms,alias_release_ms,"
      "copy_ms,copy_gbps,verified\n");
  for (const Geometry& g : kGeometries) {
    const std::uint64_t span = Extents(kContext * g.cell) * kExtent;
    Region source = Backed(g.tensors, span);
    Fill<<<240, 256>>>(reinterpret_cast<std::uint32_t*>(source.base), g.tensors * span / 4, 7);
    Region copy = Backed(g.tensors, span);
    const CUdeviceptr alias = Reserve(g.tensors * span);
    for (std::uint64_t prefix : {std::uint64_t{2048}, std::uint64_t{8192}, std::uint64_t{32768}}) {
      const std::uint64_t bytes = prefix * g.cell;
      const std::uint64_t shared = bytes / kExtent;
      const std::uint64_t tail = bytes % kExtent;
      const std::uint64_t per = span / kExtent;
      // The tails' backing comes from a reserve made beforehand, as
      // serving's handle reserve supplies growth (vmm-batching).
      std::vector<CUmemGenericAllocationHandle> reserve(tail != 0 ? g.tensors : 0);
      std::vector<double> fork_ms, release_ms, copy_ms;
      bool verified = true;
      for (int r = 0; r < rounds; ++r) {
        for (auto& h : reserve) h = Create();
        Check(cudaDeviceSynchronize(), "sync");
        double t = Now();
        for (int k = 0; k < g.tensors; ++k) {
          const CUdeviceptr at = alias + k * span;
          for (std::uint64_t e = 0; e < shared; ++e) {
            Check(cuMemMap(at + e * kExtent, kExtent, 0, source.handles[k * per + e], 0),
                  "cuMemMap alias");
          }
          std::uint64_t mapped = shared * kExtent;
          if (tail != 0) {
            Check(cuMemMap(at + mapped, kExtent, 0, reserve[k], 0), "cuMemMap tail");
            mapped += kExtent;
          }
          Access(at, mapped);
          if (tail != 0) {
            Check(cudaMemcpyAsync(
                      reinterpret_cast<void*>(at + shared * kExtent),
                      reinterpret_cast<const void*>(source.base + k * span + shared * kExtent),
                      tail, cudaMemcpyDeviceToDevice, stream),
                  "tail copy");
          }
        }
        Check(cudaStreamSynchronize(stream), "sync");
        fork_ms.push_back((Now() - t) * 1e3);
        // Every round (untimed): the branch reads the source's bytes, and its
        // tail extent is private.
        for (int k = 0; k < g.tensors && verified; ++k) {
          verified = Differences(alias + k * span, source.base + k * span, bytes, count) == 0;
          if (verified && tail != 0) {
            Fill<<<240, 256>>>(reinterpret_cast<std::uint32_t*>(alias + k * span + bytes),
                               (kExtent - tail) / 4, 99);
            Check(cudaDeviceSynchronize(), "Fill");
            verified = Differences(alias + k * span + bytes, source.base + k * span + bytes,
                                   kExtent - tail, count) != 0 &&
                       Differences(alias + k * span, source.base + k * span, bytes, count) == 0;
          }
        }
        t = Now();
        for (int k = 0; k < g.tensors; ++k) {
          const std::uint64_t mapped = (shared + (tail != 0 ? 1 : 0)) * kExtent;
          if (mapped != 0) Check(cuMemUnmap(alias + k * span, mapped), "cuMemUnmap alias");
        }
        release_ms.push_back((Now() - t) * 1e3);
        for (auto h : reserve) Check(cuMemRelease(h), "cuMemRelease");
        // Today's reuse: the prefix's bytes copied into a backed region.
        t = Now();
        for (int k = 0; k < g.tensors; ++k) {
          Check(cudaMemcpyAsync(reinterpret_cast<void*>(copy.base + k * span),
                                reinterpret_cast<const void*>(source.base + k * span), bytes,
                                cudaMemcpyDeviceToDevice, stream),
                "copy");
        }
        Check(cudaStreamSynchronize(stream), "sync");
        copy_ms.push_back((Now() - t) * 1e3);
      }
      const double copy = Median(copy_ms);
      std::printf("%s,%llu,%llu,%llu,%.1f,%.3f,%.3f,%.3f,%.1f,%s\n", g.name,
                  static_cast<unsigned long long>(prefix),
                  static_cast<unsigned long long>(shared * g.tensors),
                  static_cast<unsigned long long>(tail != 0 ? g.tensors : 0),
                  static_cast<double>(shared * g.tensors * kExtent) / (1 << 20), Median(fork_ms),
                  Median(release_ms), copy,
                  static_cast<double>(bytes) * g.tensors / (copy * 1e-3) / 1e9,
                  verified ? "yes" : "NO");
      std::fflush(stdout);
      all_verified = all_verified && verified;
    }
    Check(cuMemAddressFree(alias, g.tensors * span), "cuMemAddressFree");
    Drop(copy);
    Drop(source);
  }
  Check(cudaStreamDestroy(stream), "stream");
  Check(cudaFree(count), "cudaFree");
  return all_verified;
}

// ------------------------------------------------------------- interfere

__global__ void Stream(const uint4* p, std::uint64_t n, uint4* sink) {
  uint4 acc{0, 0, 0, 0};
  for (std::uint64_t i = blockIdx.x * std::uint64_t{blockDim.x} + threadIdx.x; i < n;
       i += std::uint64_t{gridDim.x} * blockDim.x) {
    const uint4 v = p[i];
    acc.x ^= v.x;
    acc.y ^= v.y;
    acc.z ^= v.z;
    acc.w ^= v.w;
  }
  if (acc.x == 0x12345678U) *sink = acc;  // keeps the loads
}

// Milliseconds per read of `bytes` at `at`, over `reads` reads.
double ReadMs(CUdeviceptr at, std::uint64_t bytes, int reads, uint4* sink, cudaStream_t stream) {
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  Check(cudaEventCreate(&start), "event");
  Check(cudaEventCreate(&stop), "event");
  Stream<<<480, 512, 0, stream>>>(reinterpret_cast<const uint4*>(at), bytes / 16, sink);
  Check(cudaEventRecord(start, stream), "record");
  for (int i = 0; i < reads; ++i) {
    Stream<<<480, 512, 0, stream>>>(reinterpret_cast<const uint4*>(at), bytes / 16, sink);
  }
  Check(cudaEventRecord(stop, stream), "record");
  Check(cudaEventSynchronize(stop), "sync");
  float ms = 0;
  Check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
  Check(cudaEventDestroy(start), "event");
  Check(cudaEventDestroy(stop), "event");
  return ms / reads;
}

void Interfere(int rounds) {
  constexpr int kRead = 512;  // extents: 1 GiB read by the kernel
  constexpr int kLoop = 64;   // extents aliased per cycle by the other thread
  uint4* sink = nullptr;
  Check(cudaMalloc(&sink, sizeof(*sink)), "cudaMalloc");
  cudaStream_t stream = nullptr;
  Check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  Region data = Backed(1, kRead * kExtent);
  Fill<<<240, 256>>>(reinterpret_cast<std::uint32_t*>(data.base), kRead * kExtent / 4, 3);
  Region spare = Backed(1, kLoop * kExtent);
  const CUdeviceptr loop_at = Reserve(kLoop * kExtent);
  Check(cudaDeviceSynchronize(), "sync");
  // The baseline: the read region before any second mapping of its backing.
  std::vector<double> unaliased;
  for (int r = 0; r < 9; ++r)
    unaliased.push_back(ReadMs(data.base, kRead * kExtent, 10, sink, stream));
  // An aliased view of the whole read region, to compare bandwidth.
  const CUdeviceptr view = Reserve(kRead * kExtent);
  for (int i = 0; i < kRead; ++i) {
    Check(cuMemMap(view + i * kExtent, kExtent, 0, data.handles[i], 0), "cuMemMap view");
  }
  Access(view, kRead * kExtent);
  Check(cudaDeviceSynchronize(), "sync");

  std::atomic<bool> stop{false};
  std::atomic<long> cycles{0};
  auto cycle = [&] {
    for (int i = 0; i < kLoop; ++i) {
      Check(cuMemMap(loop_at + i * kExtent, kExtent, 0, spare.handles[i], 0), "cuMemMap loop");
    }
    Access(loop_at, kLoop * kExtent);
    Check(cuMemUnmap(loop_at, kLoop * kExtent), "cuMemUnmap loop");
  };
  CUcontext context = nullptr;
  Check(cuCtxGetCurrent(&context), "cuCtxGetCurrent");

  // The VMM cycle alone.
  std::vector<double> alone;
  for (int i = 0; i < 20; ++i) {
    const double t = Now();
    cycle();
    alone.push_back((Now() - t) * 1e3);
  }
  const int reads = 40;
  std::vector<double> kernel_alone, kernel_beside, cycle_beside;
  for (int s = 0; s < rounds; ++s) {
    kernel_alone.push_back(ReadMs(data.base, kRead * kExtent, reads, sink, stream));
    stop = false;
    cycles = 0;
    std::vector<double> times;
    std::thread other([&] {
      Check(cuCtxSetCurrent(context), "cuCtxSetCurrent");
      while (!stop.load()) {
        const double t = Now();
        cycle();
        times.push_back((Now() - t) * 1e3);
        ++cycles;
      }
    });
    kernel_beside.push_back(ReadMs(data.base, kRead * kExtent, reads, sink, stream));
    stop = true;
    other.join();
    cycle_beside.push_back(Median(times));
  }
  const double gib = static_cast<double>(kRead * kExtent) / (1 << 30);
  std::printf("measure,value\n");
  std::printf("vmm_cycle_alone_ms(%d extents map+access+unmap),%.3f\n", kLoop, Median(alone));
  std::printf("vmm_cycle_beside_kernel_ms,%.3f\n", Median(cycle_beside));
  std::printf("kernel_read_alone_ms(1 GiB),%.3f\n", Median(kernel_alone));
  std::printf("kernel_read_beside_vmm_ms,%.3f\n", Median(kernel_beside));
  std::vector<double> priv, aliased;
  for (int r = 0; r < 9; ++r) {
    priv.push_back(ReadMs(data.base, kRead * kExtent, 10, sink, stream));
    aliased.push_back(ReadMs(view, kRead * kExtent, 10, sink, stream));
  }
  std::printf("read_gbps_before_any_alias,%.1f\n", gib * 1.073741824 / (Median(unaliased) * 1e-3));
  std::printf("read_gbps_private_mapping,%.1f\n", gib * 1.073741824 / (Median(priv) * 1e-3));
  std::printf("read_gbps_aliased_mapping,%.1f\n", gib * 1.073741824 / (Median(aliased) * 1e-3));
  Check(cuMemUnmap(view, kRead * kExtent), "cuMemUnmap");
  Check(cuMemAddressFree(view, kRead * kExtent), "cuMemAddressFree");
  Check(cuMemAddressFree(loop_at, kLoop * kExtent), "cuMemAddressFree");
  Drop(spare);
  Drop(data);
  Check(cudaStreamDestroy(stream), "stream");
  Check(cudaFree(sink), "cudaFree");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: llmp_state_alias_bench ops|fork|interfere [N]\n");
    return 2;
  }
  const std::string_view mode = argv[1];
  const int n = argc > 2 ? std::atoi(argv[2]) : 0;
  Check(cudaSetDevice(0), "cudaSetDevice");
  Check(cudaFree(nullptr), "context");
  cudaDeviceProp props{};
  Check(cudaGetDeviceProperties(&props, 0), "properties");
  std::printf("# device,%s,sm_%d%d\n", props.name, props.major, props.minor);
  if (mode == "ops") {
    Ops(n > 0 ? n : 7);
  } else if (mode == "fork") {
    if (!Fork(n > 0 ? n : 7)) {
      std::fprintf(stderr, "state_alias_bench: an aliased fork did not verify\n");
      return 1;
    }
  } else if (mode == "interfere") {
    Interfere(n > 0 ? n : 5);
  } else {
    std::fprintf(stderr, "unknown mode %s\n", argv[1]);
    return 2;
  }
  return 0;
}
