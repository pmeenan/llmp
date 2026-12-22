// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_KERNELS_COMMON_SELECTED_OPERATION_H_
#define LLMP_KERNELS_COMMON_SELECTED_OPERATION_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/sha256.h"
#include "execution/registry.h"
#include "format/tensor_format.h"
#include "ir/graph.h"
#include "kernels/common/tensor_ref.h"
#include "providers/device_execution.h"

namespace llmp::kernels {

// Why a kernel-module call failed. kRejected: a precondition did not hold
// and nothing was queued. kUnknown: a launch reported a device error, so
// what was queued is undetermined (a fault, D-048): its operands stay
// protected until recovery proves the stream quiescent.
enum class KernelError : std::uint8_t { kRejected, kUnknown };

struct KernelFailure {
  KernelError error = KernelError::kRejected;
  std::string detail;
};

// NOLINTBEGIN(readability-redundant-member-init)
struct SelectedExpertSlice {
  std::uint64_t offset = 0;
  std::uint64_t bytes = 0;
  std::uint64_t readable = 0;
  format::TensorFormat format{};
};
struct SelectedPart {
  format::PartRole role = format::PartRole::kData;
  TensorRef tensor{};
  // Empty when uniform; size == expert count for heterogeneous variable-stride slabs.
  std::vector<SelectedExpertSlice> expert_slices{};
  // Populated for heterogeneous variable-stride EXL3/TFQ6 expert arrays (empty
  // for uniform-pitch arrays).
  std::vector<std::uint64_t> slice_addresses{};
  std::vector<std::uint8_t> slice_k2{};
};
struct SelectedRowRange {
  std::uint64_t matrix = 0;
  std::uint64_t first = 0;
  std::uint64_t rows = 0;
  bool operator==(const SelectedRowRange&) const = default;
};
struct SelectedWeightRegroup {
  format::TensorFormat stored_format{};
  TensorRef stored_tensor{};
  std::vector<SelectedRowRange> logical_matrices;
};
struct SelectedOperand {
  ir::TensorId id{};
  ir::TensorDesc desc{};
  TensorRef tensor{};
  std::vector<SelectedPart> parts;
  std::optional<SelectedWeightRegroup> regrouped_weight{};
  // Typed evidence from direct, unmodified shared-step leaves. Row adapters
  // use both facts to tie device IDs to the runner's checked host slot map.
  std::optional<std::uint16_t> side_rows_component{};
  std::optional<ir::WeightRef> paged_weight{};
  std::optional<ir::WeightRef> expert_weight{};
  // True when lowering proved this output tensor has a single direct reader in
  // the IR graph (not kept, not a graph output, no view or extra readers).
  bool sole_consumer = false;
};
// NOLINTEND(readability-redundant-member-init)
struct SelectedWorkspace {
  std::uint64_t base = 0;
  std::uint64_t bytes = 0;
};
class SelectedSource;
class SelectedCall;

// Launch resources outlive every bound call and recording, and are released
// only after the runner proves retirement. Construction must queue no work;
// initialization, if needed, is part of the first Run on the owned stream or
// of BeforeReplay, whichever an owned job queues first; never recorded.
class SelectedLaunch {
 public:
  explicit SelectedLaunch(const SelectedSource* owner, providers::NativeStream stream)
      : owner_(owner), stream_(stream) {}
  SelectedLaunch(const SelectedLaunch&) = delete;
  SelectedLaunch& operator=(const SelectedLaunch&) = delete;
  SelectedLaunch(SelectedLaunch&&) = delete;
  SelectedLaunch& operator=(SelectedLaunch&&) = delete;
  virtual ~SelectedLaunch() = default;
  const SelectedSource* owner() const { return owner_; }
  providers::NativeStream stream() const { return stream_; }
  // Registers concurrent lane streams owned by the same LaunchContext so
  // lane-safe bound calls accept them while still rejecting foreign streams.
  virtual void SetLaneStreams(std::span<const providers::NativeStream> lanes) {
    lane_streams_.assign(lanes.begin(), lanes.end());
  }
  bool OwnsStream(providers::NativeStream stream) const {
    return stream.handle == stream_.handle ||
           std::ranges::any_of(lane_streams_, [stream](providers::NativeStream lane) {
             return lane.handle == stream.handle;
           });
  }
  virtual bool faulted() const = 0;
  // Explicit opt-in only when every call queues capture-safe work on the owned
  // stream, with stable borrowed buffers through completed replay. No allocation,
  // host-dependent kernel preparation or synchronization may occur in capture.
  // Captures retain the launch generation; a fault forbids capture and replay.
  virtual bool capturable() const { return false; }
  // A launch may prove a narrower call safe (e.g. a routed call inside an
  // already admitted segment) while refusing capture of a whole program.
  virtual bool capturable(const SelectedCall& /*call*/) const { return capturable(); }
  // Before a recording of this launch's calls replays on the owned stream,
  // in the owned job queueing the replay: queues the one-time
  // initialization its calls rely on if no eager Run queued it yet (a
  // capture records none, so capturability never waits for an eager run).
  // A failure that may have queued work faults the launch (kUnknown).
  virtual std::expected<void, KernelFailure> BeforeReplay() { return {}; }
  // Invalidates transient scratch-resident state cached across adjacent calls
  // (called on intervening non-preserving steps and at graph boundaries).
  virtual void InvalidateScratchCache() {}

 private:
  const SelectedSource* owner_;
  providers::NativeStream stream_;
  std::vector<providers::NativeStream> lane_streams_;
};

// Contiguous device-memory weight span eligible for side-stream L2 prefetch.
struct SelectedPrefetchSpan {
  const void* data = nullptr;
  std::size_t bytes = 0;
};

// Kernel binding checks identity and every physical operand without queueing
// work. Run is ordered with the other selected steps on exactly this stream.
class BoundSelectedCall {
 public:
  BoundSelectedCall(const BoundSelectedCall&) = delete;
  BoundSelectedCall& operator=(const BoundSelectedCall&) = delete;
  BoundSelectedCall(BoundSelectedCall&&) = delete;
  BoundSelectedCall& operator=(BoundSelectedCall&&) = delete;
  virtual ~BoundSelectedCall() = default;
  virtual std::expected<void, KernelFailure> Run(providers::NativeStream stream) const = 0;
  // Returns true only for calls that participate in the launch's scratch-cache
  // protocol and manage invalidation themselves; all other steps trigger
  // InvalidateScratchCache() before running.
  virtual bool PreservesScratchCache() const { return false; }
  // Emits contiguous read-only weight memory spans eligible for side-stream L2
  // prefetch when the bound call runs with batch rows in [1, max_batch_rows].
  // Returns the number of spans written into `out` (0 when ineligible).
  virtual std::size_t PrefetchSpans(std::int64_t /*max_batch_rows*/,
                                    std::uint64_t /*max_weight_bytes*/,
                                    std::span<SelectedPrefetchSpan> /*out*/) const {
    return 0;
  }

 protected:
  BoundSelectedCall() = default;
};
// NOLINTBEGIN(readability-redundant-member-init)
struct SelectedRoute {
  TensorRef ids{};
  ir::WeightRef weight;
  format::TensorFormat format;
};
// NOLINTEND(readability-redundant-member-init)
struct SelectedRouteBuffers {
  std::uint64_t offsets = 0, tokens = 0, slots = 0, descriptors = 0;
};
class SelectedCall {
 public:
  explicit SelectedCall(const SelectedSource* owner) : owner_(owner) {}
  SelectedCall(const SelectedCall&) = delete;
  SelectedCall& operator=(const SelectedCall&) = delete;
  SelectedCall(SelectedCall&&) = delete;
  SelectedCall& operator=(SelectedCall&&) = delete;
  virtual ~SelectedCall() = default;
  const SelectedSource* owner() const { return owner_; }
  virtual std::uint64_t scratch_bytes() const = 0;
  // Includes this descriptor and its eventual bound call, excluding the step
  // backend's tensor descriptors, which its own arena already counts.
  virtual std::uint64_t host_bytes() const = 0;
  virtual std::uint64_t launches() const = 0;
  // Runtime opt-in for this exact call's launch, in addition to its static
  // capability. Composites delegate to the owning child, never other programs.
  virtual bool capturable(const SelectedLaunch& launch) const {
    return launch.owner() == owner() && launch.capturable(*this);
  }
  // Whether this call can safely execute on a concurrent lane stream (no
  // stream-bound library handle such as cuBLAS, and no routed dependency).
  virtual bool lane_safe() const { return false; }
  virtual std::optional<SelectedRoute> route() const { return {}; }
  virtual std::uint64_t route_descriptor_bytes() const { return 0; }
  virtual std::expected<void, KernelFailure> RouteBuffers(SelectedRouteBuffers /*buffers*/) {
    return std::unexpected(KernelFailure{.detail = "this call has no routed dependency"});
  }
  virtual std::expected<void, KernelFailure> StageDescriptors(
      std::span<std::byte> /*descriptors*/) const {
    return std::unexpected(KernelFailure{.detail = "this call has no expert descriptors"});
  }
  virtual std::expected<std::unique_ptr<BoundSelectedCall>, KernelFailure> Bind(
      const execution::Implementation&, SelectedLaunch&, SelectedWorkspace) const = 0;

 private:
  const SelectedSource* owner_;
};

// Optional kernel source lent to a step backend, which lowers the graph and
// owns the tensor descriptors (TensorRef). There is no dynamic plugin ABI;
// implementations and the source are linked into this build.
// Lower must reject an unsupported selected operation, never substitute one.
class SelectedSource {
 public:
  SelectedSource(const SelectedSource&) = delete;
  SelectedSource& operator=(const SelectedSource&) = delete;
  SelectedSource(SelectedSource&&) = delete;
  SelectedSource& operator=(SelectedSource&&) = delete;
  virtual ~SelectedSource() = default;

 protected:
  SelectedSource() = default;

 public:
  virtual std::vector<execution::Implementation> Implementations() const = 0;
  virtual std::vector<execution::TunedShape> Tuning(std::uint32_t arch) const = 0;
  virtual bool Owns(std::string_view implementation) const = 0;
  // Whether `implementation` (owned by this source) can safely run on a
  // concurrent lane stream (no stream-bound handle or routed dependency).
  virtual bool LaneSafe(std::string_view /*implementation*/) const { return false; }
  // Required only by an owned declared backend. This binds immutable adapter
  // format/layout, execution preparation and source-read authority in addition
  // to the registry's implementation/build identities. Default is unqualified.
  virtual std::optional<base::Sha256Digest> ExecutionIdentity() const { return {}; }
  // Persistent bytes (e.g. cooperative lock slots), separate from the pool
  // scratch shared serially with the step backend. Both bounds are 256-byte
  // aligned.
  virtual std::uint64_t persistent_bytes() const = 0;
  virtual std::expected<std::unique_ptr<SelectedCall>, KernelFailure> Lower(
      const execution::Implementation&, const ir::Node&, std::span<const SelectedOperand>,
      std::span<const SelectedOperand> outputs) const = 0;
  std::expected<std::unique_ptr<SelectedCall>, KernelFailure> Lower(
      const execution::Implementation& implementation, const ir::Node& node,
      std::span<const SelectedOperand> inputs, const SelectedOperand& output) const {
    return Lower(implementation, node, inputs, std::span(&output, 1));
  }
  virtual std::expected<std::unique_ptr<SelectedLaunch>, KernelFailure> Launch(
      int device, providers::DeviceExecution&, providers::StreamId,
      SelectedWorkspace persistent) const = 0;
  // The same, lent the step program's vendor BLAS handle (a cublasHandle_t
  // bound to `stream`, kernels/ggml/cublas.h), or null: borrowed for the
  // launch's life, never reconfigured. Sources that need none keep Launch.
  virtual std::expected<std::unique_ptr<SelectedLaunch>, KernelFailure> LaunchWithBlas(
      int device, providers::DeviceExecution& execution, providers::StreamId stream,
      SelectedWorkspace persistent, void* /*blas*/) const {
    return Launch(device, execution, stream, persistent);
  }
};

}  // namespace llmp::kernels

#endif  // LLMP_KERNELS_COMMON_SELECTED_OPERATION_H_
