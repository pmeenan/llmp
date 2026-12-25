// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The K-C launch context (D-053; docs/backend-proof.md#dispatch-and-implementations-d-053):
// GGML's CUDA operation launchers run with a ggml_backend_cuda_context that
// llmpalooza fills with the stream to launch on and a scratch pool over
// workspace the caller declared and charged. GGML creates nothing of its
// own: no stream, pool, cuBLAS handle, workspace or process-wide setting
// (ggml_support.cu), except that soft_max, the quantized tile products
// (MMQ) and the tensor-core flash attention raise the dynamic shared memory
// limit of their own kernels, once per kernel and device
// (cudaFuncSetAttribute; softmax.cu, mmq.cuh, fattn-mma-f16.cuh; ops_ext.h's
// flash-attention plan raises it too, as the launcher will, before it
// queries the kernel's occupancy). It keeps only unlocked host-side caches:
// which kernels may use programmatic dependent launch, and which of those
// limits it has raised. A context may also lend GGML a cuBLAS
// handle llmpalooza created for the same stream (cublas.h); without one, an
// operation that needs cuBLAS is refused. Run checks an operation's scratch bound against the
// workspace, calls its launchers, and reports the first CUDA error they
// recorded instead of aborting.
//
// A launch only queues work; completion is the caller's, through a fence
// after the last launch. The pool reuses workspace offsets in stream order
// as GGML frees them when a host launcher returns, so the workspace must
// stay mapped and charged until that fence has completed
// (docs/async-model.md). After an error, what was queued is undetermined:
// the context refuses further runs, and its stream and workspace wait for
// recovery. One context per stream, used on the device submission lane
// only. Each run takes the stream again through DeviceExecution::Submission,
// which counts it as queued work, so the provider refuses to destroy the
// stream until a fence after the run has completed and been released; the
// context must not outlive the provider or the stream.
//
// Captured graphs (D-090). Capture records, instead of queuing, what runs
// and plain stream copies queue on the context's stream, as one CUDA graph
// (cudaStreamBeginCapture in thread-local mode, so this thread's calls a
// capture cannot hold fail instead of running); Launch queues one replay,
// one operation on the stream (RE-029). A replay launches the captured
// kernels with the captured parameters: every address they hold (operands,
// the pool's blocks, which the pool hands out in the same order from the
// same empty stack each run, and the workspace) must still be mapped at the
// same place and hold what it held, which is the caller's to guarantee
// (D-090: pinned places), and whatever varies between replays must be data
// the graph reads, never a launch parameter. A capture queues nothing, so a
// refused one leaves the context as it was (kRejected), unless the stream
// reports a device fault (kUnknown, which faults the context). A graph
// replays only on the context that captured it, and must be destroyed before
// the workspace or any memory it names is unmapped.

#ifndef LLMP_KERNELS_GGML_LAUNCH_H_
#define LLMP_KERNELS_GGML_LAUNCH_H_

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "kernels/ggml/tensors.h"
#include "providers/device_execution.h"

namespace llmp::providers {
struct ConditionalRelayParams;
}

struct ggml_backend_cuda_context;
struct CUgraphExec_st;  // cudaGraphExec_t's

namespace llmp::kernels::ggml {

class CublasHandle;
class WorkspacePool;
class LaunchContext;

// An instantiated graph a context captured (LaunchContext::Capture). Move
// only; destroying it frees the executable graph (after a replay in flight
// completes, as CUDA does).
class CapturedGraph {
 public:
  CapturedGraph(CapturedGraph&& other) noexcept;
  CapturedGraph& operator=(CapturedGraph&& other) noexcept;
  CapturedGraph(const CapturedGraph&) = delete;
  CapturedGraph& operator=(const CapturedGraph&) = delete;
  ~CapturedGraph();

  // The captured graph's nodes: kernels, copies and memsets.
  std::size_t nodes() const { return nodes_; }
  // Host time capturing it, and instantiating and uploading it.
  double capture_seconds() const { return capture_seconds_; }
  double instantiate_seconds() const { return instantiate_seconds_; }

 private:
  friend class LaunchContext;
  CapturedGraph(std::uint64_t owner, CUgraphExec_st* exec, std::size_t nodes,
                double capture_seconds, double instantiate_seconds)
      : owner_(owner),
        exec_(exec),
        nodes_(nodes),
        capture_seconds_(capture_seconds),
        instantiate_seconds_(instantiate_seconds) {}

  // The capturing context's identity, never reused in the process (not
  // its address, which a later context may take).
  std::uint64_t owner_ = 0;
  CUgraphExec_st* exec_ = nullptr;
  std::size_t nodes_ = 0;
  double capture_seconds_ = 0;
  double instantiate_seconds_ = 0;
};

// A setting made once per device, such as raising a kernel's dynamic shared
// memory limit: cudaFuncSetAttribute applies to the current device only, so
// a process-wide flag set on one device would leave another's kernels
// unraised. Ensure runs `set` (on the launching thread, where the context's
// device is current) until it succeeds once for `device`; concurrent first
// calls may both run it, which an idempotent setting tolerates.
class PerDeviceOnce {
 public:
  static constexpr int kDevices = 16;  // GGML_CUDA_MAX_DEVICES (launch.cu)

  template <typename Set>
  bool Ensure(int device, Set&& set) {
    if (device < 0 || device >= kDevices) return false;
    std::atomic<bool>& done = done_[static_cast<std::size_t>(device)];
    if (done.load(std::memory_order_acquire)) return true;
    if (!std::forward<Set>(set)()) return false;
    done.store(true, std::memory_order_release);
    return true;
  }

 private:
  std::array<std::atomic<bool>, kDevices> done_{};
};

class LaunchContext {
 public:
  // A device range the pool hands out: mapped with access and charged by
  // the caller for as long as the context's launches can use it.
  struct Workspace {
    std::uint64_t base = 0;
    base::Bytes size;
  };

  // Launches on `stream`, a CUDA provider's stream on `device`, lending
  // GGML `cublas` if given: a handle for the same device and stream, which
  // must outlive the context.
  static std::expected<std::unique_ptr<LaunchContext>, KernelFailure> Create(
      int device, providers::DeviceExecution& execution, providers::StreamId stream,
      Workspace workspace, CublasHandle* cublas = nullptr);

  // Private main-stream pool; unchanged paid lanes are borrowed from the
  // authenticated retained parent. No stream/event/cuBLAS resource is created.
  static std::expected<std::unique_ptr<LaunchContext>, KernelFailure> CreatePrivate(
      LaunchContext& parent, Workspace workspace);
  static std::expected<std::uint64_t, KernelFailure> PrivateHostBytes(Workspace workspace);

  LaunchContext(const LaunchContext&) = delete;
  LaunchContext& operator=(const LaunchContext&) = delete;
  LaunchContext(LaunchContext&&) = delete;
  LaunchContext& operator=(LaunchContext&&) = delete;
  ~LaunchContext();

  // Calls launch(context) for GGML launchers that together draw at most
  // `scratch` from the pool at once, counting each block the pool hands out
  // from a 256-byte boundary (so the bound includes the rounding). Refused, with nothing queued, if
  // the workspace is smaller, the provider refuses the stream or the context is faulted; kUnknown
  // if a launcher recorded a CUDA error, which faults the context.
  template <typename Launch>
  std::expected<void, KernelFailure> Run(base::Bytes scratch, Launch&& launch) {
    if (auto begun = Begin(scratch); !begun) {
      return begun;
    }
    std::forward<Launch>(launch)(*ActiveContext());
    return End();
  }

  // Concurrent lanes (graph_plan.h AssignLanes; executor.h BoundGraph::Run):
  // `count` streams of the context's own, each with a GGML context and a
  // scratch pool of `lane_scratch` bytes carved from the workspace's end,
  // which the stream's pool then no longer uses. A lane borrows no cuBLAS
  // handle. Made once, outside any capture; refused if the workspace has
  // no room for them. A lane's work belongs to the stream's run or capture
  // only through LaneWait: the caller makes each lane wait for the stream
  // before its first launch and the stream wait for each lane before the
  // run ends (BoundGraph::Run does), so the stream's fence covers it.
  std::expected<void, KernelFailure> ConfigureLanes(std::uint32_t count, base::Bytes lane_scratch);
  std::uint32_t lanes() const {
    return lane_source_ ? lane_source_->lanes() : static_cast<std::uint32_t>(lanes_.size());
  }
  // Where the next Run launches: 0, the context's stream, or a lane.
  void SelectLane(std::uint32_t lane);
  // Reset at each bound submission. Set before any post-exchange copies.
  bool any_collective_queued = false;
  std::uint32_t active_lane() const { return active_; }
  void* StreamOf(std::uint32_t lane) const;
  providers::NativeStream active_stream() const {
    return providers::NativeStream{StreamOf(active_)};
  }
  // Makes `waiter`'s stream wait for what `on`'s stream has queued so far
  // (0 is the context's stream).
  std::expected<void, KernelFailure> LaneWait(std::uint32_t waiter, std::uint32_t on);
  // The scratch a run on `lane` may draw.
  base::Bytes scratch_size(std::uint32_t lane) const;
  // The workspace slice reserved for `lane` (0: the main stream's pool).
  Workspace lane_workspace(std::uint32_t lane) const;
  // Where the next Run's scratch starts: the selected lane's pool, which
  // for a lane is carved from the workspace's end, not its base.
  std::uint64_t scratch_base() const;

  // Captures what `record(*this)` queues on the context's stream (its runs,
  // and copies the caller queues on the same stream) into a graph, which it
  // instantiates and uploads; `record` returns std::expected<void,
  // KernelFailure>. Nothing it records runs. Refused (kRejected), with the
  // context as it was, if the context is faulted or already capturing, the
  // stream is being captured, or the capture fails: `record` fails, or a call
  // it makes cannot be captured. kUnknown, faulting the context, if the
  // stream reports a device fault or the upload fails.
  template <typename Record>
  std::expected<CapturedGraph, KernelFailure> Capture(Record&& record) {
    if (auto begun = BeginCapture(); !begun) {
      return std::unexpected(begun.error());
    }
    std::expected<void, KernelFailure> recorded = std::forward<Record>(record)(*this);
    return EndCapture(std::move(recorded));
  }

  template <typename Record>
  std::expected<CapturedGraph, KernelFailure> CaptureConditional(
      const providers::ConditionalRelayParams* params_dev, Record&& record) {
    if (auto begun = BeginCapture(); !begun) {
      return std::unexpected(begun.error());
    }
    std::expected<void, KernelFailure> recorded = std::forward<Record>(record)(*this);
    return EndCaptureConditional(std::move(recorded), params_dev);
  }

  // Queues one replay of `graph`, which this context captured: one
  // operation on the stream. Refused, with nothing queued, if another
  // context captured it or the context is faulted; kUnknown if the launch
  // reports an error, which faults the context.
  std::expected<void, KernelFailure> Launch(const CapturedGraph& graph);
  bool capturing() const { return capturing_; }

  // The most scratch any run has held at once, since the context was made
  // or the peak was last reset.
  base::Bytes scratch_peak() const;
  // Between runs: the next peak counts only the runs after this.
  void ResetScratchPeak();
  bool faulted() const { return faulted_ || (lane_source_ && lane_source_->faulted()); }
  // Borrowed-operation adapters must fence the provider stream used here,
  // not another stream that happens to have the same numerical ID.
  bool UsesStream(const providers::DeviceExecution& execution, providers::StreamId stream) const {
    return &execution_ == &execution && stream_ == stream;
  }
  // The stream's native handle (a step launch checks its runner's is it).
  providers::NativeStream native_stream() const { return native_; }
  int device() const { return device_; }
  Workspace workspace() const { return workspace_; }
  // The lent cuBLAS handle, if any, while the stream is selected: a lane
  // has none (its stream is not the handle's), so an operation needing one
  // is refused there (implementations.h UsesCublas).
  const CublasHandle* cublas() const { return active_ == 0 ? cublas_ : nullptr; }

  // A step-scoped buffer (XM2c; executor.h StepScoped): workspace bytes,
  // above every step's pool scratch, that the plan gives several steps
  // deriving the same data from the same input (one mask's FA2 tile classes)
  // for one run. The first such step of a run writes it (`ready` false), the
  // later ones read it. BoundGraph sets it around a step's run only; zero
  // bytes outside one (each step then derives its own, from the pool).
  struct Scoped {
    std::uint64_t address = 0;
    std::uint64_t bytes = 0;
    bool ready = false;
  };
  void SetScoped(Scoped scoped) { scoped_ = scoped; }
  Scoped scoped() const { return scoped_; }
  // While a graph with step-scoped buffers runs (BoundGraph sets it around
  // each of its steps): a run on the stream may declare at most `floor`
  // bytes of scratch, the buffers' offset in the pool, so no draw reaches
  // them; kNoScopedFloor otherwise.
  static constexpr std::uint64_t kNoScopedFloor = ~std::uint64_t{0};
  void SetScopedFloor(std::uint64_t floor) { scoped_floor_ = floor; }

  void SetLaneDelayCycles(std::uint64_t cycles) { lane_delay_cycles_ = cycles; }
  std::uint64_t lane_delay_cycles() const { return lane_delay_cycles_; }
  std::uint64_t lane_delays_injected() const { return lane_delays_injected_; }
  std::expected<void, KernelFailure> InjectLaneDelay(std::uint32_t lane, std::uint32_t step);

  // Per-context zero-initialized device arrival counters for fused SSM owner
  // kernels (self-reset to 0 by the last CTA of each launch; CUDA-graph safe).
  // Allocated lazily on first SSM owners conv/scan use so non-SSM models never
  // call raw cudaMalloc/cudaFree. Each logical counter slot is padded to a
  // 128-byte (32 uint) cache line so concurrent (owner, group) CTAs never
  // false-share atomic arrival counters.
  static constexpr std::size_t kSsmArrivalCounters = 5U * 64U;
  static constexpr std::size_t kSsmArrivalStride = 32U;
  std::expected<unsigned int*, KernelFailure> EnsureSsmArrivalCounters();

 private:
  friend class GgmlBackend;
  // Only the backend's non-executing descriptor context changes its loan.
  std::expected<void, KernelFailure> LendCublas(CublasHandle* cublas);

  LaunchContext(int device, providers::DeviceExecution& execution, providers::StreamId stream,
                providers::NativeStream native, std::unique_ptr<ggml_backend_cuda_context> context,
                std::unique_ptr<WorkspacePool> pool, Workspace workspace, CublasHandle* cublas);

  std::expected<void, KernelFailure> Begin(base::Bytes scratch);
  std::expected<void, KernelFailure> End();
  // Destroys the lanes' streams and events and their GGML contexts, each
  // once, what was lent to those taken back first (the destructor, and
  // ConfigureLanes after a partial failure).
  void ReleaseLanes();
  ggml_backend_cuda_context* ActiveContext();
  WorkspacePool& ActivePool();

  struct Lane;
  std::expected<void, KernelFailure> BeginCapture();
  std::expected<CapturedGraph, KernelFailure> EndCapture(
      std::expected<void, KernelFailure> recorded);
  std::expected<CapturedGraph, KernelFailure> EndCaptureConditional(
      std::expected<void, KernelFailure> recorded,
      const providers::ConditionalRelayParams* params_dev);

  std::uint64_t id_;  // what its graphs record as their owner
  int device_;
  providers::DeviceExecution& execution_;
  providers::StreamId stream_;
  providers::NativeStream native_;
  std::unique_ptr<WorkspacePool> pool_;
  // Declared after the pool: destroyed first, once it has handed the pool
  // and stream back.
  std::unique_ptr<ggml_backend_cuda_context> context_;
  Workspace workspace_;
  CublasHandle* cublas_;
  LaunchContext* lane_source_ = nullptr;  // retained by the private resource origin
  std::vector<std::unique_ptr<Lane>> lanes_;
  std::uint32_t active_ = 0;
  std::uint64_t lane_scratch_ = 0;
  void* stream_event_ = nullptr;  // cudaEvent_t: the stream's, for LaneWait
  // Declaration::Ready can check this during lookahead lowering while
  // the driver submits the current program.
  std::atomic<bool> faulted_{false};
  bool capturing_ = false;
  std::int64_t capture_started_ = 0;  // steady_clock ticks, while capturing
  std::uint64_t lane_delay_cycles_ = 0;
  std::uint64_t lane_delays_injected_ = 0;
  Scoped scoped_;
  std::uint64_t scoped_floor_ = kNoScopedFloor;
  unsigned int* ssm_arrival_counters_ = nullptr;
};

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_LAUNCH_H_
