// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The device runtime (D-026, D-053; docs/portability.md): what the engine
// asks of the build's device backend beyond the pager's two interfaces
// (device_memory.h, device_execution.h). Opening the device, work a device
// job queues on the stream its lane hands it (DeviceExecution::Submission):
// copies, fills, timing marks and recorded work (a captured and
// instantiated sequence of the stream's work, replayed as one), the
// calling thread's device error state, pinned host memory, and the device's
// facts and free memory.
//
// Plain functions, not virtual: a build has one device backend (D-028,
// D-053: no runtime plugin ABI), whose provider module defines them. The
// CUDA module (providers/cuda/cuda_device_runtime.cc) wraps the CUDA
// runtime API one call for one call; another backend's module (HIP, Metal)
// would define the same functions over its own runtime. Each is one direct
// call around the backend's own, bound at link time, so a job's hot path
// pays one call and a return-code conversion more than calling the
// backend directly. The engine uses nothing else of the device, so it
// includes no vendor header; kernels (src/kernels/) receive the stream as
// NativeStream's opaque handle and unwrap it themselves.
//
// Threads: stream work, the error state and a job's reads of free memory
// run where the job runs (the device lane's submission thread); the rest
// runs on the node's driver thread, before the lanes run or between the
// jobs it waits for. A recording is
// thread-local: the recording thread queues nothing else on the device
// until it ends. This header holds no vendor types.

#ifndef LLMP_PROVIDERS_DEVICE_RUNTIME_H_
#define LLMP_PROVIDERS_DEVICE_RUNTIME_H_

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <utility>

#include "providers/device_execution.h"
#include "providers/device_memory.h"

namespace llmp::providers {

// A backend call's outcome: 0 is success; any other value is the backend's
// own error code (a cudaError_t in a CUDA build), which text() names.
class [[nodiscard]] DeviceStatus {
 public:
  constexpr DeviceStatus() = default;
  constexpr explicit DeviceStatus(int code) : code_(code) {}
  constexpr bool ok() const { return code_ == 0; }
  constexpr int code() const { return code_; }
  // The backend's description of it, in static storage.
  const char* text() const;

 private:
  int code_ = 0;
};

// ---- the device

struct DeviceSettings {
  // Fences made when the execution provider opens, and at most kept for
  // reuse (a CUDA build's events: RE-029, cuda_device_execution.h).
  std::size_t fences_ahead = 256;
  std::size_t fences_kept = 4096;
};

struct Device {
  std::unique_ptr<VmmProvider> memory;
  std::unique_ptr<DeviceExecution> execution;
};

// Binds the calling thread to device `ordinal` and makes its context (in a
// CUDA build, the primary context, which runtime-API launches use), then
// opens the device-memory and device-execution providers on it.
std::expected<Device, Failure> OpenDevice(int ordinal, DeviceSettings settings = {});

struct PeakTops {
  double bf16 = 0.0;
  double fp8 = 0.0;
  double int8 = 0.0;
  double fp4 = 0.0;
  bool operator==(const PeakTops&) const = default;
};

// Analytical peak bandwidth (GB/s) from memory clock (kHz) and bus width (bits),
// with fallback for unified architectures where the driver reports 0 clock.
inline double EstimatePeakBandwidthGbps(int major, int minor, int mem_clock_khz, int bus_width_bits,
                                        bool unified) {
  if (mem_clock_khz > 0 && bus_width_bits > 0) {
    // DDR/GDDR/LPDDR transfers 2x per clock cycle.
    return (2.0 * static_cast<double>(mem_clock_khz) * 1.0e3 *
            (static_cast<double>(bus_width_bits) / 8.0)) /
           1.0e9;
  }
  // Unified integrated Blackwell (12.1, 256-bit LPDDR5X-8533): ~273 GB/s.
  if (unified && major == 12 && minor == 1) {
    return 273.0;
  }
  return 0.0;
}

// Analytical dense tensor-core peak throughput (TOPS) from compute capability,
// multiprocessor count, and core clock (kHz).
inline PeakTops EstimatePeakTops(int major, int minor, int multiprocessors, int clock_khz) {
  PeakTops tops;
  if (multiprocessors <= 0 || major <= 0) {
    return tops;
  }
  double clock_ghz = clock_khz > 0 ? static_cast<double>(clock_khz) * 1.0e-6 : 0.0;
  if (clock_ghz <= 0.0) {
    // Conservative default boost clocks when clock attribute is unavailable.
    if (major >= 12) {
      clock_ghz = 2.4;
    } else if (major >= 9) {
      clock_ghz = 1.8;
    } else {
      clock_ghz = 1.7;
    }
  }
  const int arch = (major * 10) + minor;
  double bf16_ops = 0.0;
  double fp8_ops = 0.0;
  double int8_ops = 0.0;
  double fp4_ops = 0.0;
  if (major == 10) {
    bf16_ops = 4096.0;
    fp8_ops = 8192.0;
    int8_ops = 8192.0;
    fp4_ops = 16384.0;
  } else if (major >= 12) {
    bf16_ops = 1024.0;
    fp8_ops = 2048.0;
    int8_ops = 2048.0;
    fp4_ops = 4096.0;
  } else if (arch == 90) {
    bf16_ops = 2048.0;
    fp8_ops = 4096.0;
    int8_ops = 4096.0;
  } else if (arch == 89) {
    // GeForce sm_89 throttles FP16/BF16 -> FP32 (512 FLOPs/clk/SM), not INT8 -> INT32 (2048).
    bf16_ops = 512.0;
    fp8_ops = 1024.0;
    int8_ops = 2048.0;
  } else if (arch == 80) {
    bf16_ops = 1024.0;
    int8_ops = 2048.0;
  } else if (arch >= 86) {
    // GeForce sm_86/sm_87 throttle FP16/BF16 -> FP32 (512 FLOPs/clk/SM), not INT8 -> INT32 (2048).
    bf16_ops = 512.0;
    int8_ops = 2048.0;
  } else if (arch >= 75) {
    int8_ops = 1024.0;
  }
  const double scale = (static_cast<double>(multiprocessors) * clock_ghz) / 1000.0;
  tops.bf16 = bf16_ops * scale;
  tops.fp8 = fp8_ops * scale;
  tops.int8 = int8_ops * scale;
  tops.fp4 = fp4_ops * scale;
  return tops;
}

struct DeviceFacts {
  // The architecture number kernels are chosen by: in a CUDA build
  // 100 × major + 10 × minor of the compute capability (GGML's convention;
  // 1210 on the GB10).
  std::uint32_t architecture = 0;
  int multiprocessors = 0;
  // Per-SM hardware resource limits queried once from the device.
  int regs_per_sm = 0;
  int shared_mem_per_sm = 0;
  int shared_mem_per_block_optin = 0;
  int max_threads_per_sm = 0;
  int max_blocks_per_sm = 0;
  // The L2 cache's size in bytes (0: unknown), which tiling choices are
  // derived from (GGML's MMQ column groups, third_party/patches/ggml/0014).
  std::uint64_t l2_cache_bytes = 0;
  // Derived analytical roofline ceilings (0 when unknown).
  double peak_bw_gbps = 0.0;
  PeakTops peak_tops{};
  std::array<char, 256> name{};
  // Lowercase hex device UUID (null-terminated; empty when unavailable).
  std::array<char, 40> uuid{};
  bool f16_mma = false;
  bool bf16_mma = false;
  bool int8_mma = false;
  bool fp8_mma = false;
  bool fp4_mma = false;
  bool block_scaled_mma = false;
  bool clusters = false;
  bool pdl = false;
  bool tma = false;
  bool dp4a = false;
  // Its memory is the host's (an integrated GPU, the GB10's: one physical
  // budget, D-004), not a separate device memory (a discrete GPU, D-082).
  bool unified = false;
};
std::expected<DeviceFacts, DeviceStatus> QueryDeviceFacts(int ordinal);

// Cached occupancy and register/shared-memory facts for a device kernel.
struct KernelResourceFacts {
  int num_regs = 0;
  std::size_t static_smem = 0;
  std::size_t local_spill_bytes = 0;
  int active_blocks_per_sm = 0;
  int wave_blocks = 0;  // active_blocks_per_sm * sm_count
  bool operator==(const KernelResourceFacts&) const = default;
};

// Queries and caches kernel resource and occupancy facts for `func` at the
// given block size and dynamic shared memory size on `device_ordinal`.
std::expected<KernelResourceFacts, DeviceStatus> QueryKernelResourceFacts(
    const void* func, int block_size, std::size_t dynamic_smem_bytes = 0, int device_ordinal = 0);

// Returns an opaque symbol for a built-in device kernel (for occupancy probes
// and tests; never nullptr on a supported backend).
const void* BuiltinProbeKernelSymbol();

// The calling thread's device's free and total memory, as the backend
// counts them.
struct DeviceMemoryInfo {
  std::size_t free = 0;
  std::size_t total = 0;
};
std::expected<DeviceMemoryInfo, DeviceStatus> QueryDeviceMemory();

// ---- work on a job's stream, after what is queued there

enum class CopyKind : std::uint8_t { kHostToDevice, kDeviceToHost, kDeviceToDevice };

// `bytes` from `from` to `to`. Host memory is pinned (AllocatePinned) for
// the copy to be asynchronous.
DeviceStatus CopyAsync(NativeStream stream, void* to, const void* from, std::size_t bytes,
                       CopyKind kind);
// `bytes` of device memory at `to` set to `value`.
DeviceStatus FillAsync(NativeStream stream, void* to, std::uint8_t value, std::size_t bytes);

// The calling thread's last device error (a failed launch reports there):
// TakeLastError reads and clears it, PeekLastError only reads it.
DeviceStatus TakeLastError();
DeviceStatus PeekLastError();

// ---- timing marks: points on a stream whose device times can be compared

struct TimingMark {
  void* handle = nullptr;
};
std::expected<TimingMark, DeviceStatus> CreateTimingMark();
DeviceStatus RecordTimingMark(TimingMark mark, NativeStream stream);
// The device time from `begin` to `end`, both recorded and complete.
std::expected<float, DeviceStatus> ElapsedMilliseconds(TimingMark begin, TimingMark end);
// Once nothing queued records it.
void DestroyTimingMark(TimingMark mark);

// ---- recorded work: a stream's work captured once, replayed as one (a CUDA
// graph in a CUDA build; D-090)

// Move-only. Destroying it (or assigning over it) releases the recording,
// which is safe only once no replay of it is still queued.
class RecordedWork {
 public:
  RecordedWork() = default;
  // For the backend's implementation: takes ownership of its handles.
  RecordedWork(void* recording, void* executable)
      : recording_(recording), executable_(executable) {}
  RecordedWork(RecordedWork&& other) noexcept
      : recording_(std::exchange(other.recording_, nullptr)),
        executable_(std::exchange(other.executable_, nullptr)) {}
  RecordedWork& operator=(RecordedWork&& other) noexcept {
    if (this != &other) {
      Reset();
      recording_ = std::exchange(other.recording_, nullptr);
      executable_ = std::exchange(other.executable_, nullptr);
    }
    return *this;
  }
  RecordedWork(const RecordedWork&) = delete;
  RecordedWork& operator=(const RecordedWork&) = delete;
  ~RecordedWork() { Reset(); }

  bool valid() const { return executable_ != nullptr; }
  void* executable() const { return executable_; }
  void* ReleaseExecutable() { return std::exchange(executable_, nullptr); }
  void Reset();

 private:
  void* recording_ = nullptr;
  void* executable_ = nullptr;
};

// From here until EndRecording, what this thread queues on `stream` is
// recorded instead of run.
DeviceStatus BeginRecording(NativeStream stream);
// Ends the recording (always, even when it fails) and makes it replayable.
std::expected<RecordedWork, DeviceStatus> EndRecording(NativeStream stream);
DeviceStatus Replay(const RecordedWork& work, NativeStream stream);

// Device-side conditional guard + token relay for 1-step-ahead pipelined
// decode. Executed on the device at the start of a conditional recording:
// - mode == 0 (always run): writes *ran_flag_dev = 1 and runs the body.
// - mode == 1 (check & relay): checks cancel_flag_host == 0 and, for every
//   segment, verifies sample status == 0 (when sampled), 0 <= token < vocab,
//   and token not in stop_tokens. If all pass, copies each segment's token
//   from head_out_dev[s] to token_in_dev[s], writes *ran_flag_dev = 1, and
//   runs the body; otherwise writes *ran_flag_dev = 0 and skips the body
//   completely (leaving KV cache and recurrent state untouched).
struct RowTableRelay {
  std::uint64_t slots_dev = 0;        // destination row buffer (table->slots.base)
  std::uint64_t buffer_dev = 0;       // block cache base (table->buffer_base + cache_offset)
  std::uint64_t block_slots_dev = 0;  // per-4KiB-block cache slot index array (UINT32_MAX = miss)
  std::uint64_t file_offset = 0;
  std::uint64_t file_bytes = 0;
  std::uint64_t row_bytes = 0;
  std::uint32_t num_rows = 0;
  std::uint32_t num_blocks = 0;
};

struct ConditionalRelayParams {
  static constexpr std::uint32_t kMaxSegments = 16;
  static constexpr std::uint32_t kMaxStopTokens = 32;
  static constexpr std::uint32_t kMaxRowTables = 4;
  static constexpr std::uint32_t kMaxRowTableBlocks = 16;

  std::uint32_t mode = 0;  // 0 = always run, 1 = check & relay
  std::uint32_t segment_count = 0;
  std::uint32_t stop_count = 0;
  std::uint32_t vocab_size = 0;
  std::uint64_t ran_flag_dev = 0;
  std::uint64_t cancel_flag_host = 0;
  std::array<std::uint64_t, kMaxSegments> head_out_dev{};
  std::array<std::uint64_t, kMaxSegments> token_in_dev{};
  std::array<std::uint8_t, kMaxSegments> sampled{};
  std::array<std::int32_t, kMaxStopTokens> stop_tokens{};
  std::uint32_t row_table_count = 0;
  std::uint32_t reserved = 0;
  std::array<RowTableRelay, kMaxRowTables> row_tables{};
};
static_assert(sizeof(ConditionalRelayParams) <= 1024);

bool SupportsConditionalReplay();
// Ends the recording and wraps it in a device-conditional node guarded by
// `*params_dev` (device memory populated before each Replay).
std::expected<RecordedWork, DeviceStatus> EndRecordingConditional(
    NativeStream stream, const ConditionalRelayParams* params_dev,
    std::size_t* nodes_out = nullptr);

// ---- pinned host memory, which the device reads and writes in place

std::expected<void*, DeviceStatus> AllocatePinned(std::size_t bytes);
// Device-accessible address for a pointer returned by AllocatePinned.
std::expected<std::uint64_t, DeviceStatus> PinnedDeviceAddress(void* pointer);
// Once nothing queued reads or writes it.
void FreePinned(void* pointer);

// ---- submit-region sync guard (M3.5 tripwires)
// Guards step-submission regions against blocking driver synchronization or
// synchronous copies on the hot path.
namespace detail {
inline thread_local int g_submit_depth = 0;
inline std::atomic<std::uint64_t> g_submit_violations{0};
}  // namespace detail

inline void EnterSubmitRegion() { ++detail::g_submit_depth; }

inline void LeaveSubmitRegion() {
  if (detail::g_submit_depth > 0) {
    --detail::g_submit_depth;
  }
}

inline bool InSubmitRegion() { return detail::g_submit_depth > 0; }

inline std::uint64_t SubmitRegionViolations() {
  return detail::g_submit_violations.load(std::memory_order_relaxed);
}

inline void ResetSubmitRegionViolations() {
  detail::g_submit_violations.store(0, std::memory_order_relaxed);
}

inline void RecordSubmitRegionViolation() {
  detail::g_submit_violations.fetch_add(1, std::memory_order_relaxed);
}

inline DeviceStatus GuardBlockingDriverCall() {
  if (InSubmitRegion()) {
    RecordSubmitRegionViolation();
    return DeviceStatus(800);
  }
  return {};
}

class ScopedSubmitRegion {
 public:
  ScopedSubmitRegion() { EnterSubmitRegion(); }
  ~ScopedSubmitRegion() { LeaveSubmitRegion(); }
  ScopedSubmitRegion(const ScopedSubmitRegion&) = delete;
  ScopedSubmitRegion& operator=(const ScopedSubmitRegion&) = delete;
  ScopedSubmitRegion(ScopedSubmitRegion&&) = delete;
  ScopedSubmitRegion& operator=(ScopedSubmitRegion&&) = delete;
};

}  // namespace llmp::providers

#endif  // LLMP_PROVIDERS_DEVICE_RUNTIME_H_
