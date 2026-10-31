<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Registered `io_uring` Buffers on the Host-VMM Landing Zone & Bounded Batched Copies on a Low-Priority Stream for Spills

This spike implements the third bullet of small serving improvements from Flare
(`docs/plan.md` lines 1097–1098; `docs/flare-assessment.md` §11):
1. **Registered `io_uring` Buffers on the Landing Zone**: `platform::IoUring` registers
   and unregisters fixed buffers via `__NR_io_uring_register` (`IORING_REGISTER_BUFFERS`,
   `IORING_UNREGISTER_BUFFERS`) and prepares fixed direct I/O reads and writes
   (`IORING_OP_READ_FIXED`, `IORING_OP_WRITE_FIXED`). `providers::UringStorage`
   implements `RegisterBuffers(std::span<const IoSegment>)` and uses fixed-buffer
   operations when I/O addresses lie within registered landing-zone buffers, while
   falling back cleanly for buffers outside the registered set. `engine::PagedNode::Open()`
   registers the persistent host-VMM landing zone (`zone_`) with storage best-effort and
   unregisters it during `TearDown()`.
2. **Low-Priority Spill Stream & Bounded Batched Copies**: `providers::DeviceExecution`
   supports `StreamPriority::kLow` (implemented in CUDA via `cuStreamCreateWithPriority`
   and queried stream priority range `cuCtxGetStreamPriorityRange`). `scheduler::LandingZone`
   holds an optional `spill_stream`, populated in `PagedNode` to point to a dedicated
   low-priority copy stream. Evictions in `Scheduler::OpenEvictStage` (`kCopyOut`) target
   `spill_stream` with `coalesce = true`. `scheduler::DeviceService` coalesces up to
   `kMaxDeviceCopies` (4) consecutive queued `DeviceWork` commands on the same stream,
   issuing their copies back-to-back and recording a single device fence for the batch,
   completing all coalesced operations when the fence retires.

## Prospective protocol

Prospective protocol `/tmp/protocol-m35-uring-fixed-spill-stream.md`
(SHA-256 `296532da8f535e49c5d7102045206ebb611c24ab73d3c7cf23ec4553debc486f`)
governed the implementation and test matrix.

## Implementation details

1. **`src/platform/io_uring.{h,cc}`**:
   - `RegisterBuffers(const struct iovec* buffers, unsigned count)`: calls `__NR_io_uring_register` with `IORING_REGISTER_BUFFERS` (`0`).
   - `UnregisterBuffers()`: calls `__NR_io_uring_register` with `IORING_UNREGISTER_BUFFERS` (`1`).
   - `PrepareReadFixed(...)` / `PrepareWriteFixed(...)`: writes `IORING_OP_READ_FIXED` (`4`) / `IORING_OP_WRITE_FIXED` (`5`) SQEs with `buf_index`.
2. **`src/providers/storage.h`, `src/providers/uring_storage.{h,cc}`, and `src/engine/paged_node.h` (`CountingStorage`)**:
   - `Storage::RegisterBuffers(std::span<const IoSegment> buffers)` virtual method, defaulted to no-op `{}` and forwarded in `CountingStorage`.
   - `UringStorage::RegisterBuffers`: validates alignment (`kRequiredAlignment = 4096`), checks `in_flight() == 0`, unregisters existing buffers if present, registers with the ring, and records `registered_buffers_`.
   - `UringStorage::Submit`: for unsegmented requests whose memory range falls within any `registered_buffers_[i]`, submits via `PrepareReadFixed` / `PrepareWriteFixed` with `buf_index = i` and increments atomic counter `fixed_submissions_`.
3. **`src/providers/device_execution.h`, `src/providers/cuda/cuda_device_execution.{h,cc}`, and `src/providers/fake/fake_device_execution.{h,cc}`**:
   - Added `enum class StreamPriority : std::uint8_t { kDefault, kLow };`.
   - `DeviceExecution::CreateStream(StreamPriority priority = StreamPriority::kDefault)`.
   - `CudaDeviceExecution::CreateStream`: queries `cuCtxGetStreamPriorityRange(&least, &greatest)` and uses `cuStreamCreateWithPriority(&stream, CU_STREAM_NON_BLOCKING, least)` when `priority == StreamPriority::kLow`.
   - `FakeDeviceExecution`: tracks priority per stream and exposes `PriorityOf(StreamId)`.
4. **`src/scheduler/commands.h`, `src/scheduler/scheduler.h`, `src/scheduler/pagein.cc`, and `src/scheduler/services.{h,cc}`**:
   - `DeviceWork::coalesce = true` added.
   - `LandingZone::spill_stream` added, checked in `Scheduler::CanCopy()`.
   - `Scheduler::OpenEvictStage` sets `work.stream = settings_.landing.spill_stream.value_or(settings_.landing.stream)` and `work.coalesce = true`.
   - `DeviceService`: `Watch` holds up to `kMaxDeviceCopies` operations behind a single fence. `DeviceService::Copy` pops up to 3 additional consecutive `DeviceWork` commands from `pending_` / `queue_` that share the same stream and have `coalesce == true` (total copies $\le 4$), queues their copies, records one fence, and tracks `coalesced_batches()` and `coalesced_operations()`.
5. **`src/engine/paged_node.{h,cc}`**:
   - `PagedNode::Open()` creates `compute_streams` compute streams (`kDefault`), the page-in copy stream (`kDefault`), and the low-priority spill stream (`kLow`).
   - Maps `zone_`, registers slot buffers with storage best-effort, and sets `zone_buffers_registered_`.
   - `PagedNode::Start()` configures `copy_lane_` with both copy streams and populates `landing.stream = 0`, `landing.spill_stream = 1`.
   - `PagedNode::TearDown()` calls `storage_->RegisterBuffers({})` before releasing mapped zone memory.

## Verification

### Workstation unit tests

- `DeviceExecutionTest.LowPriorityStreamCreatedCleanly`: PASS.
- `UringTest.FixedBufferRegistrationAndSubmissions`: PASS (`fixed_submissions()` incremented for registered reads and writes, non-fixed fallback verified, clean unregistration verified).
- `PageInTest.BatchedSpillCopiesOnLowPrioritySpillStream`: PASS on both parameter modes (`OnTheDeviceLane` and `OnAVmmLane`), verifying `coalesced_operations() > coalesced_batches() >= 1` and all state bytes preserved across eviction and restore.
- Full unit test suites: `DeviceExecutionTest` (7/7 PASS), `storage_test` (29/29 PASS), `pagein_test` (141/141 PASS).
