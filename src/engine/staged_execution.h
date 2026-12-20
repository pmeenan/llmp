// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_ENGINE_STAGED_EXECUTION_H_
#define LLMP_ENGINE_STAGED_EXECUTION_H_

#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "components/spatial.h"
#include "engine/model_runner.h"
#include "engine/paged_node.h"
#include "kernels/common/lower.h"

namespace llmp::engine {
// Stateless typed stages use the same plan cache, ProgramLifecycle, StepRuns
// and RunnerMemory as token execution, without autoregressive state slots.
struct StagedPort {
  format::TensorFormat format;
  std::uint8_t owner = 0;
  std::vector<std::byte> initial;  // exact encoded bytes, or produced by an earlier stage
  // Written before the sequence by another model of this stream (a token
  // stage's hidden export into an engine::HiddenPort): never staged from the host,
  // its contents what that writer's completed job left. A port is external,
  // initial or an earlier stage's output, exactly one of them.
  bool external = false;
  // A device-resident state port that persists across ReplaceRequest/Run calls
  // of the same geometry (e.g. encoder-decoder KV caches): initial bytes, when
  // provided, upload from host; empty initial preserves existing device bytes.
  bool persistent = false;
  // A view of another port's bytes from `view_offset` on (its own format's
  // extent, within that port): no memory of its own, never external or
  // initial. A batch's members read and write their own part of one port
  // through views (an image batch's per-member text rows and latents, slice
  // IMGB). Reading a view needs its port or the view written before.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::optional<std::uint32_t> view_of{};
  std::uint64_t view_offset = 0;
};
struct StagedProgram {
  std::shared_ptr<const components::SpatialGraph> graph;
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::shared_ptr<const planner::NumericalQualifications> numerical{};
  std::uint16_t weights = 0;
  std::uint32_t observation = 0;
  // Source-paid byte budget within its retained compiler inventory. Builds
  // sharing this inventory run serially on the staged executor driver.
  std::uint64_t compiler_memo_bytes = 0;
  // Source role indices are local to this graph, even when component numbers
  // coincide with another stage. The retained owner authenticates this map.
  kernels::Addresses addresses;
  // One entry per graph port. Absent input: host-staged by fill. An output
  // may be observed on the host and/or carried to this device port.
  std::vector<std::optional<std::uint32_t>> inputs, outputs;
  // The graph inputs (by index) the source keeps the same between the
  // stage's invocations of a generation (planner/plan.h
  // PlanOptions::invariant): a run after a run of the stage skips them.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<std::uint32_t> invariant{};
  // Observe every graph output, not only `observation`: each copied to the
  // host in output order at 256-byte offsets (a batched stage's one output
  // an owner, each request's own result). `finish` then reads them all.
  bool observe_all = false;
  // The pipeline stage this program is a run of, where it differs from its
  // place in the geometry (an image batch's several text stages, slice
  // IMGB): its plans' active stage, which its weights' and numerical
  // grants' stage must name. None: its place.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::optional<std::uint16_t> pipeline_stage{};
};
struct StagedInvocation {
  std::uint32_t stage = 0;
  std::uint32_t iteration = 0;
};
// Separately paid request content. Replacements carry the same source-defined
// layout contract and exact typed ports; they do not replace graphs or kernels.
struct StagedRequest {
  StagedRequest() = default;
  StagedRequest(const StagedRequest&) = delete;
  StagedRequest& operator=(const StagedRequest&) = delete;
  StagedRequest(StagedRequest&&) = default;
  StagedRequest& operator=(StagedRequest&&) = default;
  ~StagedRequest() = default;
  std::shared_ptr<void> keep;
  base::Sha256Digest identity{}, layout{};
  std::vector<StagedPort> ports;
  std::vector<StagedInvocation> sequence;
  std::uint32_t first_output = 0;  // inclusive invocation index
  // Runs whole (StagedExecution::Run): its first output is its last, with
  // no separate first-output endpoint (FirstOutput refuses it).
  bool whole = false;
  std::function<Status(const StagedInvocation&, std::size_t, std::span<std::byte>)> fill;
  // Final conversion is host-side pipeline output formatting, after the last
  // typed F32 output has completed. It cannot submit work or change the plan.
  std::function<std::expected<std::string, std::string>(std::span<const std::byte>)> finish;
};

// A separately paid geometry candidate over the retained model source/backend.
// It owns only graphs, typed ports and request content, never a second model.
struct StagedGeometry {
  std::shared_ptr<void> keep;
  base::Sha256Digest identity{};
  std::vector<StagedProgram> stages;
  StagedRequest request;
};

struct StagedExecutionParts {
  // These source/kernel borrowers share one complete owner. It outlives every
  // graph, lowered program, recording and mapped workspace on all paths.
  std::shared_ptr<void> keep;
  std::string architecture;
  std::function<void(std::string_view)> log;
  std::shared_ptr<const ExecutionMetadataAllowance> construction;
  std::shared_ptr<void> geometry_keep;
  base::Sha256Digest identity{};
  std::vector<StageWeights> weights;
  // Another model's resident weights a stage's programs read (a decision
  // head's borrowed output-head rows, held by the composition's token
  // stage): never registered, paged or released here, but each stage's
  // closure leases the extents its programs touch, so they stay resident
  // while it runs. Borrowed for the setup's measurements only (the extents'
  // IDs are what stays).
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::vector<const PagedWeights*> borrowed{};
  std::vector<RunnerConfig::KernelMemory> kernel_memory;
  std::function<Status(std::span<const std::uint64_t>)> prepare;
  std::function<void()> retire;
  // The launch over `pool`: the whole virtual capacity of the pool of the
  // workspace this model draws on (PagedNode::pool(owner)); a step draws
  // within the prefix its geometry's closures name.
  std::function<std::expected<std::unique_ptr<kernels::StepLaunch>, std::string>(
      providers::AddressRange pool)>
      launch;
  std::shared_ptr<const kernels::StepBackend> backend;
  planner::Policy policy;
  std::vector<StagedProgram> stages;
  StagedRequest request;
  bool graphs = true;
  // Inactive geometries retained beside the active one (0: retire on
  // ReplaceGeometry; kRetainAllGeometries: unbounded retention subject to
  // memory-pressure eviction and ReclaimCandidates, Rule 11).
  static constexpr std::size_t kRetainAllGeometries = std::numeric_limits<std::size_t>::max();
  std::size_t retained_geometries = 0;
};

class StagedExecution;
// A frontend's view of a complete paid node-owned executor. The node retains
// its own reference through positive fences and physical release, including
// when an adapter or request callback drops its last reference after failure.
class StagedExecutionOwner {
 public:
  StagedExecutionOwner() = default;
  explicit operator bool() const { return static_cast<bool>(keep_); }
  StagedExecution* operator->() const { return execution_; }
  StagedExecution& operator*() const { return *execution_; }

 private:
  friend class StagedExecution;
  StagedExecutionOwner(kernels::ResourceKeep keep, StagedExecution* execution)
      : keep_(std::move(keep)), execution_(execution) {}
  kernels::ResourceKeep keep_;
  StagedExecution* execution_ = nullptr;
};

class StagedExecution final : public PagedModel {
 public:
  static std::expected<StagedExecutionOwner, std::string> Create(PagedNode& node, int owner);
  StagedExecution(const StagedExecution&) = delete;
  StagedExecution& operator=(const StagedExecution&) = delete;
  StagedExecution(StagedExecution&&) = delete;
  StagedExecution& operator=(StagedExecution&&) = delete;
  ~StagedExecution() override;
  bool has_state() const { return state_ != nullptr; }
  Status Setup(StagedExecutionParts parts);
  void SetLog(std::function<void(std::string_view)> log);
  // Request callbacks must only run at an idle initial/completed boundary.
  Status CheckRequestBoundary() const;
  Status Register();
  Status Bind();
  std::uint64_t activations_needed() const;
  std::uint64_t pool_needed() const;
  std::uint64_t host_input_bytes() const;
  std::uint64_t startup_host_bytes() const;
  std::uint64_t plan_floor_bytes() const;
  std::uint64_t host_plan_floor_bytes() const;
  std::uint64_t device_plan_floor_bytes() const;
  void ReclaimCandidates(std::uint32_t owner, bool running,
                         std::vector<memory::ReclaimCandidate>& out);
  std::uint64_t Reclaim(memory::ReclaimKind kind, std::uint64_t id);
  std::vector<catalog::ExtentId> weights() const;
  static std::vector<catalog::ExtentId> state();
  const catalog::Closure& everything() const;
  std::uint64_t weight_read_bytes() const;
  Status AfterLoad();
  Status CheckPlaces();
  void DropPlans();
  std::string extra() const;
  std::string plan_report() const;
  GraphStats graph_stats() const;
  void SetPlanReportSink(kernels::PlanRecordSink sink);
  void ReportPlans(const kernels::PlanRecordSink& sink) const;
  static std::uint64_t ControlMetadataBytes();

  std::uint32_t stream() const override { return static_cast<std::uint32_t>(index_); }
  const catalog::Closure& fence_closure() const override;
  std::vector<catalog::ExtentId> managed_extents() const override;
  Status Release() override;
  bool unproven() const noexcept;

  // Before the first launch or after completed Finish, without a request lease.
  // Content replacement preserves maps; geometry uses measured admission.
  // With `under_caller_lease`, while another root of this stream (a vision
  // LLM's cohort) holds the stream's request: the replacement changes no
  // extent, allocation or device work, only the request's content.
  Status ReplaceRequest(StagedRequest request, bool under_caller_lease = false);
  // Fast path for same-layout request updates: overwrites existing non-external
  // port initial buffers in place, reusing their heap allocations (no mmap/munmap
  // page-fault churn on large image/audio inputs). Returns false if the active
  // request cannot be updated in place (caller falls back to ReplaceRequest).
  bool TryUpdatePortInitials(std::span<const std::span<const std::byte>> initials,
                             bool under_caller_lease = false);
  Status ReplaceGeometry(StagedGeometry geometry);
  // The installed geometry's request layout (none before Setup). A
  // recovery may install a replacement whose ReplaceGeometry was refused
  // part way (AcknowledgeFence), so a frontend reads it here.
  std::optional<base::Sha256Digest> request_layout() const;
  // True when `layout` is the active geometry or one of the retained inactive
  // geometries (so ReplaceRequest can switch to it without ReplaceGeometry).
  bool HasLayout(const base::Sha256Digest& layout) const;
  // Retire all retained inactive geometries (at an idle request boundary) to
  // release their compiler/device metadata before building a new geometry.
  // Returns true if at least one cached geometry was evicted.
  std::expected<bool, std::string> EvictCachedGeometries();
  Status FirstOutput(std::string& sha);
  Status Finish(std::string& sha, const std::function<bool()>& should_continue = {});
  // The whole sequence at once (a composite pipeline's typed stages, whose
  // first output is no separate endpoint), from an idle initial or
  // completed request.
  // Under a request its caller holds on the stream, `keep` (that caller's
  // extents) stays leased beside each stage's closure and after the call.
  Status Run(std::string& sha, const std::function<bool()>& should_continue = {},
             std::span<const catalog::ExtentId> keep = {});
  // Runs the installed request's sequence once (step 0), then repeatedly runs
  // `loop_stage` under the same held request lease while `on_step` returns true.
  // `on_step` receives the last observed output bytes and fills `next_ports`
  // with `(port_index, bytes)` for non-persistent input ports; persistent
  // device ports stay live in the workspace across warm iterations (zero D2D
  // copies and zero per-step lease/request churn).
  struct LoopPortUpdate {
    std::uint32_t port = 0;
    std::span<const std::byte> bytes;
  };
  Status RunLoop(std::size_t loop_stage,
                 const std::function<bool(std::span<const std::byte> observed,
                                          std::vector<LoopPortUpdate>& next_ports)>& on_step,
                 const std::function<bool()>& should_continue = {});
  // Multi-stage loop variant: runs the installed request's sequence once
  // (ending in `initial_loop_stage`), then repeatedly runs whichever stage
  // `on_step` selects via `next_stage` under one held request lease. Staying
  // on the same stage keeps invariant/in-place persistent ports resident and
  // replays its dedicated CUDA graph; switching stages flushes any dirty
  // in-place persistent ports back to their device ports and refreshes the
  // next stage's persistent inputs before resuming warm graph replay.
  Status RunLoopMulti(
      std::size_t initial_loop_stage,
      const std::function<bool(std::size_t current_stage, std::span<const std::byte> observed,
                               std::vector<LoopPortUpdate>& next_ports, std::size_t& next_stage)>&
          on_step,
      const std::function<bool()>& should_continue = {});
  // Returns the exact byte size and encoding of each host-observed output of
  // `stage` (in output-slot order, skipping device-port-bound outputs).
  std::expected<std::vector<std::pair<std::uint64_t, format::Encoding>>, std::string>
  StageObservedOutputs(std::size_t stage) const;
  // An external port of the installed geometry as a writer borrows it
  // (engine::HiddenPort, model_runner.h): its device range and this model's
  // owner, whose pinned runtime memory holds it (resident, valid until the
  // next geometry replacement). Refused for any other port.
  std::expected<HiddenPort, std::string> ExternalPort(std::uint32_t port) const;
  Status Abandon();
  // Whether the last Run under a caller's lease with `keep` was refused for
  // room, cleanly (the caller's lease unchanged; the run may be tried again).
  // Also set when ReplaceGeometry's candidate could not have its room
  // (workspace growth or its acquisition refused, the candidate retired
  // cleanly; the previous geometry still stands); refused_geometry_bytes()
  // is then what it fell short (PagedNode::refused_shortfall, one extent
  // at least), what relief must free for its retry.
  bool capacity_refused() const { return capacity_refused_; }
  std::uint64_t refused_geometry_bytes() const { return refused_geometry_bytes_; }
  // Forgets the last refusal, so a caller can tell whether its next install
  // or run is the one refused for room.
  void ClearCapacityRefusal() {
    capacity_refused_ = false;
    refused_geometry_bytes_ = 0;
  }

 private:
  StagedExecution(PagedNode& node, int owner);
  struct Lifetime;
  Lifetime* lifetime_ = nullptr;
  bool drained_ = false, release_failed_ = false;
  kernels::PlanRecordSink plan_report_sink_;
  Status RetireAfterFence(const FenceProof& proof) override;
  // After a recovery's fence of its stream: every hold that fence proves
  // cleared (the stopped job's flight and mark), a refused geometry
  // replacement's retirement resumed, the generation back at its start and
  // the plans dropped, so the next request is served.
  Status AcknowledgeFence(const FenceProof& proof) override;
  void RetireRoot();
  PagedNode& node_;
  int index_;
  struct State;
  std::shared_ptr<State> state_;
  std::vector<std::shared_ptr<State>> cached_states_;
  std::vector<std::shared_ptr<State>> transitions_;
  bool capacity_refused_ = false;
  std::uint64_t refused_geometry_bytes_ = 0;
  // `over_budget`, when given, says a refusal was for room (a port's map or
  // the staging, PagedNode::refused_shortfall).
  static Status PrepareState(State& state, bool* over_budget = nullptr);
  Status BindState(State& state);
  Status RunThrough(std::size_t end, std::string& sha,
                    const std::function<bool()>& should_continue = {},
                    std::span<const catalog::ExtentId> keep = {});
  // ReplaceGeometry's last part: `previous` retired and `candidate` (fully
  // prepared and bound) installed; resumed by AcknowledgeFence when the
  // retirement stopped part way.
  Status InstallGeometry(const std::shared_ptr<State>& previous,
                         const std::shared_ptr<State>& candidate);
};
}  // namespace llmp::engine
#endif  // LLMP_ENGINE_STAGED_EXECUTION_H_
