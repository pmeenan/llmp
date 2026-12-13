// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The device runtime (providers/device_runtime.h) over the fakes
// (fake_device_runtime.h): every call that queues work queues host work on
// the fake stream behind the job's native handle.

#include "providers/fake/fake_device_runtime.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>

#include "base/bytes.h"
#include "providers/device_execution.h"
#include "providers/device_memory.h"
#include "providers/device_runtime.h"
#include "providers/fake/fake_device_execution.h"
#include "providers/fake/fake_device_memory.h"

namespace llmp::providers {
namespace {

using fake::FakeDeviceExecution;
using fake::RuntimeError;

constexpr std::uint64_t kGranularity = std::uint64_t{2} << 20U;  // the GB10's VMM granularity
constexpr std::size_t kPinnedAlignment = 256;

fake::FakeDeviceSettings& Settings() {
  static fake::FakeDeviceSettings settings;
  return settings;
}

// The calling thread's last failed call, as the CUDA runtime keeps it.
thread_local int last_error = 0;
struct CopyFailure {
  CopyKind kind;
  std::size_t bytes;
  bool queue_first;
  std::size_t matches_before;
};
std::mutex copy_failure_mutex;
std::optional<CopyFailure> copy_failure;
struct FillFailure {
  bool queue_first;
  std::size_t matches_before;
};
std::mutex fill_failure_mutex;
std::optional<FillFailure> fill_failure;
std::mutex timing_mark_failure_mutex;
std::size_t timing_mark_failures = 0;
std::atomic<std::size_t> live_timing_marks{0};
struct PinnedFreeHook {
  void* pointer;
  std::function<void()> callback;
};
std::mutex pinned_free_mutex;
std::optional<PinnedFreeHook> pinned_free_hook;
std::mutex pinned_alignment_mutex;
std::optional<std::size_t> pinned_misalignment;
std::mutex pinned_allocation_mutex;
std::function<void(std::size_t)> pinned_allocation_hook;
std::map<void*, void*> misaligned_pinned;

std::function<void()> TakePinnedFreeHook(void* pointer) {
  const std::scoped_lock lock(pinned_free_mutex);
  if (!pinned_free_hook || pinned_free_hook->pointer != pointer) return {};
  auto callback = std::move(pinned_free_hook->callback);
  pinned_free_hook.reset();
  return callback;
}

std::optional<CopyFailure> TakeCopyFailure(CopyKind kind, std::size_t bytes) {
  const std::scoped_lock lock(copy_failure_mutex);
  if (!copy_failure || copy_failure->kind != kind || copy_failure->bytes != bytes) return {};
  if (copy_failure->matches_before != 0) {
    --copy_failure->matches_before;
    return {};
  }
  return std::exchange(copy_failure, std::nullopt);
}

std::optional<FillFailure> TakeFillFailure() {
  const std::scoped_lock lock(fill_failure_mutex);
  if (!fill_failure) return {};
  if (fill_failure->matches_before != 0) {
    --fill_failure->matches_before;
    return {};
  }
  return std::exchange(fill_failure, std::nullopt);
}

bool TakeTimingMarkFailure() {
  const std::scoped_lock lock(timing_mark_failure_mutex);
  if (timing_mark_failures == 0) return false;
  --timing_mark_failures;
  return true;
}

DeviceStatus Fail(RuntimeError error) {
  last_error = static_cast<int>(error);
  return DeviceStatus(last_error);
}

std::unexpected<DeviceStatus> Failed(RuntimeError error) { return std::unexpected(Fail(error)); }

DeviceStatus Queue(NativeStream stream, FakeDeviceExecution::HostWork work) {
  if (!FakeDeviceExecution::Launch(stream, std::move(work))) {
    return Fail(RuntimeError::kInvalidStream);
  }
  return {};
}

// A timing mark: the steady clock's ticks when its stream reached it, or -1.
struct Mark {
  std::atomic<std::int64_t> ticks{-1};
};

}  // namespace

const char* DeviceStatus::text() const {
  switch (code_) {
    case 0:
      return "no error";
    case static_cast<int>(RuntimeError::kInvalidStream):
      return "no fake stream has this native handle";
    case static_cast<int>(RuntimeError::kInvalidValue):
      return "an invalid argument";
    case static_cast<int>(RuntimeError::kRecording):
      return "the stream's recording was misused";
    case static_cast<int>(RuntimeError::kNotReady):
      return "the timing mark has not run";
    case static_cast<int>(RuntimeError::kNoMemory):
      return "pinned memory could not be allocated";
    case static_cast<int>(RuntimeError::kNoDevice):
      return "the fake device has only ordinal 0";
    default:
      return "an unknown fake runtime error";
  }
}

std::expected<Device, Failure> OpenDevice(int ordinal, DeviceSettings /*settings*/) {
  if (ordinal != 0) {
    return std::unexpected(
        Failure{.error = ProviderError::kInvalid, .detail = "the fake device has only ordinal 0"});
  }
  return Device{
      .memory = std::make_unique<fake::FakeDeviceMemory>(
          base::Bytes(kGranularity), Settings().capacity, fake::Contents::kPoisoned),
      .execution = std::make_unique<FakeDeviceExecution>(FakeDeviceExecution::Progress::kOnQuery)};
}

std::expected<DeviceFacts, DeviceStatus> QueryDeviceFacts(int ordinal) {
  if (ordinal != 0) {
    return Failed(RuntimeError::kNoDevice);
  }
  DeviceFacts facts{.architecture = 0, .unified = Settings().unified};
  constexpr std::string_view kFakeUuid = "00000000000000000000000000000000";
  std::copy_n(kFakeUuid.data(), kFakeUuid.size(), facts.uuid.begin());
  facts.uuid[kFakeUuid.size()] = '\0';
  return facts;
}

std::expected<KernelResourceFacts, DeviceStatus> QueryKernelResourceFacts(
    const void* func, int block_size, std::size_t /*dynamic_smem_bytes*/, int device_ordinal) {
  if (func == nullptr || block_size <= 0 || device_ordinal != 0) {
    return Failed(RuntimeError::kInvalidValue);
  }
  return KernelResourceFacts{
      .num_regs = 32,
      .static_smem = 0,
      .local_spill_bytes = 0,
      .active_blocks_per_sm = 2,
      .wave_blocks = 2,
  };
}

const void* BuiltinProbeKernelSymbol() {
  static constexpr int kDummy = 0;
  return &kDummy;
}

std::expected<DeviceMemoryInfo, DeviceStatus> QueryDeviceMemory() {
  if (const DeviceStatus guard = GuardBlockingDriverCall(); !guard.ok()) {
    return std::unexpected(guard);
  }
  const auto capacity = static_cast<std::size_t>(Settings().capacity.value());
  const auto free = static_cast<std::size_t>(Settings().free.value_or(Settings().capacity).value());
  return DeviceMemoryInfo{.free = std::min(free, capacity), .total = capacity};
}

DeviceStatus CopyAsync(NativeStream stream, void* to, const void* from, std::size_t bytes,
                       CopyKind kind) {
  if (kind != CopyKind::kHostToDevice && kind != CopyKind::kDeviceToHost &&
      kind != CopyKind::kDeviceToDevice) {
    return Fail(RuntimeError::kInvalidValue);
  }
  if (bytes != 0 && (to == nullptr || from == nullptr)) {
    return Fail(RuntimeError::kInvalidValue);
  }
  const auto failure = TakeCopyFailure(kind, bytes);
  if (failure && !failure->queue_first) return Fail(RuntimeError::kInvalidValue);
  const auto queued = Queue(stream, [to, from, bytes] {
    if (bytes != 0) std::memmove(to, from, bytes);
  });
  return queued.ok() && failure ? Fail(RuntimeError::kInvalidValue) : queued;
}

DeviceStatus FillAsync(NativeStream stream, void* to, std::uint8_t value, std::size_t bytes) {
  if (bytes != 0 && to == nullptr) {
    return Fail(RuntimeError::kInvalidValue);
  }
  const auto failure = TakeFillFailure();
  if (failure && !failure->queue_first) return Fail(RuntimeError::kInvalidValue);
  const auto queued = Queue(stream, [to, value, bytes] {
    if (bytes != 0) {
      std::memset(to, value, bytes);
    }
  });
  return queued.ok() && failure ? Fail(RuntimeError::kInvalidValue) : queued;
}

DeviceStatus TakeLastError() { return DeviceStatus(std::exchange(last_error, 0)); }

DeviceStatus PeekLastError() { return DeviceStatus(last_error); }

std::expected<TimingMark, DeviceStatus> CreateTimingMark() {
  if (const DeviceStatus guard = GuardBlockingDriverCall(); !guard.ok()) {
    return std::unexpected(guard);
  }
  if (TakeTimingMarkFailure()) {
    return Failed(RuntimeError::kNoMemory);
  }
  live_timing_marks.fetch_add(1, std::memory_order_relaxed);
  return TimingMark{.handle = new Mark()};  // NOLINT(cppcoreguidelines-owning-memory)
}

DeviceStatus RecordTimingMark(TimingMark mark, NativeStream stream) {
  if (mark.handle == nullptr) {
    return Fail(RuntimeError::kInvalidValue);
  }
  auto* const m = static_cast<Mark*>(mark.handle);
  m->ticks.store(-1, std::memory_order_relaxed);
  return Queue(stream, [m] {
    m->ticks.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                   std::memory_order_release);
  });
}

std::expected<float, DeviceStatus> ElapsedMilliseconds(TimingMark begin, TimingMark end) {
  if (begin.handle == nullptr || end.handle == nullptr) {
    return Failed(RuntimeError::kInvalidValue);
  }
  const std::int64_t from = static_cast<Mark*>(begin.handle)->ticks.load(std::memory_order_acquire);
  const std::int64_t to = static_cast<Mark*>(end.handle)->ticks.load(std::memory_order_acquire);
  if (from < 0 || to < 0) {
    return Failed(RuntimeError::kNotReady);
  }
  const std::chrono::steady_clock::duration span(to - from);
  return std::chrono::duration<float, std::milli>(span).count();
}

void DestroyTimingMark(TimingMark mark) {
  if (mark.handle != nullptr) {
    (void)GuardBlockingDriverCall();
    live_timing_marks.fetch_sub(1, std::memory_order_relaxed);
    delete static_cast<Mark*>(mark.handle);  // NOLINT(cppcoreguidelines-owning-memory)
  }
}

void RecordedWork::Reset() {
  if (executable_ != nullptr) {
    (void)GuardBlockingDriverCall();
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
    delete static_cast<FakeDeviceExecution::Recording*>(executable_);
    executable_ = nullptr;
  }
  if (recording_ != nullptr) {
    (void)GuardBlockingDriverCall();
    recording_ = nullptr;
  }
}

DeviceStatus BeginRecording(NativeStream stream) {
  if (auto begun = FakeDeviceExecution::BeginRecording(stream); !begun) {
    return Fail(RuntimeError::kRecording);
  }
  return {};
}

std::expected<RecordedWork, DeviceStatus> EndRecording(NativeStream stream) {
  auto recording = FakeDeviceExecution::EndRecording(stream);
  if (!recording) {
    return Failed(RuntimeError::kRecording);
  }
  return RecordedWork(nullptr, recording->release());
}

bool SupportsConditionalReplay() { return true; }

std::expected<RecordedWork, DeviceStatus> EndRecordingConditional(
    NativeStream stream, const ConditionalRelayParams* params_dev, std::size_t* nodes_out) {
  auto inner = FakeDeviceExecution::EndRecording(stream);
  if (!inner) {
    return Failed(RuntimeError::kRecording);
  }
  if (params_dev == nullptr) {
    return Failed(RuntimeError::kInvalidValue);
  }
  if (nodes_out != nullptr) {
    *nodes_out = (*inner)->size() + 2;
  }
  auto shared_inner = std::shared_ptr<FakeDeviceExecution::Recording>(std::move(*inner));
  auto wrapper = std::make_unique<FakeDeviceExecution::Recording>();
  wrapper->push_back([params_dev, shared_inner = std::move(shared_inner)]() {
    const auto addr_ptr = []<typename T>(std::uint64_t addr) {
      return reinterpret_cast<T*>(addr);  // NOLINT(performance-no-int-to-ptr)
    };
    std::uint32_t should_run = 1;
    if (params_dev->mode != 0) {
      if (params_dev->cancel_flag_host != 0) {
        const auto* cancel = addr_ptr.template operator()<const std::atomic<std::uint32_t>>(
            params_dev->cancel_flag_host);
        if (cancel->load(std::memory_order_acquire) != 0) {
          should_run = 0;
        }
      }
      if (should_run != 0) {
        const std::uint32_t segs =
            std::min(params_dev->segment_count, ConditionalRelayParams::kMaxSegments);
        const std::uint32_t stops =
            std::min(params_dev->stop_count, ConditionalRelayParams::kMaxStopTokens);
        const std::uint32_t vocab = params_dev->vocab_size;
        std::array<std::int32_t, ConditionalRelayParams::kMaxSegments> relayed{};
        for (std::uint32_t s = 0; s < segs; ++s) {
          if (params_dev->head_out_dev[s] == 0 ||
              (params_dev->token_in_dev[s] == 0 &&
               (segs != 1 || params_dev->row_table_count == 0))) {
            should_run = 0;
            break;
          }
          const auto* head =
              addr_ptr.template operator()<const std::int32_t>(params_dev->head_out_dev[s]);
          const std::int32_t token = head[0];
          if (params_dev->sampled[s] != 0 && head[1] != 0) {
            should_run = 0;
            break;
          }
          if (token < 0 || (vocab != 0 && std::cmp_greater_equal(token, vocab))) {
            should_run = 0;
            break;
          }
          for (std::uint32_t k = 0; k < stops; ++k) {
            if (token == params_dev->stop_tokens[k]) {
              should_run = 0;
              break;
            }
          }
          if (should_run == 0) break;
          relayed[s] = token;
        }
        if (should_run != 0 && params_dev->row_table_count != 0) {
          const std::uint32_t tables = params_dev->row_table_count;
          if (segs != 1 || tables > ConditionalRelayParams::kMaxRowTables) {
            should_run = 0;
          } else {
            const std::int32_t token = relayed[0];
            for (std::uint32_t t = 0; t < tables; ++t) {
              const RowTableRelay& rt = params_dev->row_tables[t];
              if (rt.slots_dev == 0 || rt.buffer_dev == 0 || rt.block_slots_dev == 0 ||
                  rt.row_bytes == 0 || token < 0 || std::cmp_greater_equal(token, rt.num_rows)) {
                should_run = 0;
                break;
              }
              const std::uint64_t start =
                  rt.file_offset + (static_cast<std::uint64_t>(token) * rt.row_bytes);
              const std::uint64_t a = start >> 12U;
              const std::uint64_t b = (start + rt.row_bytes + 4095ULL) >> 12U;
              const std::uint64_t nblk = b - a;
              if (nblk == 0 || nblk > ConditionalRelayParams::kMaxRowTableBlocks ||
                  b > rt.num_blocks || (b << 12U) > rt.file_bytes) {
                should_run = 0;
                break;
              }
              const auto* block_slots =
                  addr_ptr.template operator()<const std::uint32_t>(rt.block_slots_dev);
              for (std::uint64_t k = 0; k < nblk; ++k) {
                if (block_slots[a + k] == 0xFFFFFFFFU) {
                  should_run = 0;
                  break;
                }
              }
              if (should_run == 0) break;
            }
            if (should_run != 0) {
              for (std::uint32_t t = 0; t < tables; ++t) {
                const RowTableRelay& rt = params_dev->row_tables[t];
                const std::uint64_t start =
                    rt.file_offset + (static_cast<std::uint64_t>(token) * rt.row_bytes);
                const auto* block_slots =
                    addr_ptr.template operator()<const std::uint32_t>(rt.block_slots_dev);
                auto* dst = addr_ptr.template operator()<std::byte>(rt.slots_dev);
                std::uint64_t rem = rt.row_bytes;
                std::uint64_t pos = start;
                std::uint64_t dst_off = 0;
                while (rem > 0) {
                  const std::uint64_t blk = pos >> 12U;
                  const std::uint64_t off_in_blk = pos & 4095ULL;
                  const std::uint64_t chunk =
                      std::min<std::uint64_t>(rem, std::uint64_t{4096} - off_in_blk);
                  const std::uint32_t slot = block_slots[blk];
                  const auto* src = addr_ptr.template operator()<const std::byte>(
                      rt.buffer_dev + (static_cast<std::uint64_t>(slot) << 12U) + off_in_blk);
                  std::memcpy(dst + dst_off, src, chunk);
                  dst_off += chunk;
                  pos += chunk;
                  rem -= chunk;
                }
              }
            }
          }
        }
        if (should_run != 0) {
          for (std::uint32_t s = 0; s < segs; ++s) {
            if (params_dev->token_in_dev[s] != 0) {
              auto* dst = addr_ptr.template operator()<std::int32_t>(params_dev->token_in_dev[s]);
              *dst = relayed[s];
            }
          }
        }
      }
    }
    if (params_dev->ran_flag_dev != 0) {
      *addr_ptr.template operator()<std::uint32_t>(params_dev->ran_flag_dev) = should_run;
    }
    if (should_run != 0) {
      for (FakeDeviceExecution::HostWork& step : *shared_inner) {
        step();
      }
    }
  });
  return RecordedWork(nullptr, wrapper.release());
}

DeviceStatus Replay(const RecordedWork& work, NativeStream stream) {
  if (!work.valid()) {
    return Fail(RuntimeError::kInvalidValue);
  }
  // The recording must outlive the replay's run, as a CUDA graph must
  // (device_runtime.h).
  auto* const recording = static_cast<FakeDeviceExecution::Recording*>(work.executable());
  return Queue(stream, [recording] {
    for (FakeDeviceExecution::HostWork& step : *recording) {
      step();
    }
  });
}

std::expected<void*, DeviceStatus> AllocatePinned(std::size_t bytes) {
  if (const DeviceStatus guard = GuardBlockingDriverCall(); !guard.ok()) {
    return std::unexpected(guard);
  }
  {
    std::function<void(std::size_t)> hook;
    {
      const std::scoped_lock lock(pinned_allocation_mutex);
      hook = pinned_allocation_hook;
    }
    if (hook) hook(bytes);
  }
  {
    const std::scoped_lock lock(pinned_alignment_mutex);
    if (pinned_misalignment && *pinned_misalignment == bytes) {
      pinned_misalignment.reset();
      constexpr std::size_t page = 4096;
      if (bytes > std::numeric_limits<std::size_t>::max() - kPinnedAlignment - (page - 1))
        return Failed(RuntimeError::kNoMemory);
      const auto rounded = (bytes + kPinnedAlignment + page - 1) & ~(page - 1);
      void* backing = std::aligned_alloc(page, rounded);  // NOLINT(cppcoreguidelines-no-malloc)
      if (backing == nullptr) return Failed(RuntimeError::kNoMemory);
      auto* pointer = static_cast<std::byte*>(backing) + kPinnedAlignment;
      misaligned_pinned.emplace(pointer, backing);
      return pointer;
    }
  }
  const std::size_t rounded = std::max<std::size_t>(
      kPinnedAlignment, (bytes + kPinnedAlignment - 1) & ~(kPinnedAlignment - 1));
  void* pointer =
      std::aligned_alloc(kPinnedAlignment, rounded);  // NOLINT(cppcoreguidelines-no-malloc)
  if (pointer == nullptr) {
    return Failed(RuntimeError::kNoMemory);
  }
  return pointer;
}

std::expected<std::uint64_t, DeviceStatus> PinnedDeviceAddress(void* pointer) {
  if (pointer == nullptr) {
    return Failed(RuntimeError::kInvalidValue);
  }
  return reinterpret_cast<std::uint64_t>(pointer);
}

void FreePinned(void* pointer) {
  if (pointer != nullptr) {
    (void)GuardBlockingDriverCall();
  }
  auto after_free = TakePinnedFreeHook(pointer);
  void* backing = pointer;
  {
    const std::scoped_lock lock(pinned_alignment_mutex);
    if (const auto found = misaligned_pinned.find(pointer); found != misaligned_pinned.end()) {
      backing = found->second;
      misaligned_pinned.erase(found);
    }
  }
  std::free(backing);  // NOLINT(cppcoreguidelines-no-malloc)
  if (after_free) after_free();
}

}  // namespace llmp::providers

namespace llmp::providers::fake {

void FailNextCopy(CopyKind kind, std::size_t bytes, bool queue_first, std::size_t matches_before) {
  const std::scoped_lock lock(copy_failure_mutex);
  copy_failure = CopyFailure{kind, bytes, queue_first, matches_before};
}
void ClearCopyFailure() {
  const std::scoped_lock lock(copy_failure_mutex);
  copy_failure.reset();
}
void FailNextFill(bool queue_first, std::size_t matches_before) {
  const std::scoped_lock lock(fill_failure_mutex);
  fill_failure = FillFailure{queue_first, matches_before};
}
void ClearFillFailure() {
  const std::scoped_lock lock(fill_failure_mutex);
  fill_failure.reset();
}
void FailNextTimingMarkCreation(std::size_t count) {
  const std::scoped_lock lock(timing_mark_failure_mutex);
  timing_mark_failures = count;
}
void ClearTimingMarkFailure() {
  const std::scoped_lock lock(timing_mark_failure_mutex);
  timing_mark_failures = 0;
}
std::size_t LiveTimingMarks() { return live_timing_marks.load(std::memory_order_relaxed); }

void MisalignNextPinned(std::size_t bytes) {
  const std::scoped_lock lock(pinned_alignment_mutex);
  pinned_misalignment = bytes;
}
void ClearPinnedMisalignment() {
  const std::scoped_lock lock(pinned_alignment_mutex);
  pinned_misalignment.reset();
}
void AfterNextPinnedFree(void* pointer, std::function<void()> callback) {
  const std::scoped_lock lock(pinned_free_mutex);
  pinned_free_hook = PinnedFreeHook{pointer, std::move(callback)};
}
void ClearPinnedFreeHook() {
  const std::scoped_lock lock(pinned_free_mutex);
  pinned_free_hook.reset();
}

void BeforePinnedAllocation(std::function<void(std::size_t)> callback) {
  const std::scoped_lock lock(pinned_allocation_mutex);
  pinned_allocation_hook = std::move(callback);
}

void ConfigureFakeDevice(FakeDeviceSettings settings) { Settings() = settings; }

}  // namespace llmp::providers::fake
