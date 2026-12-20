// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// How a runner's step programs run (docs/engine.md; D-090) over the
// vendor-free StepProgram
// (kernels/common/step_program.h), in the engine core. Each run's inputs
// are written by the host into the model's pinned staging, slot by slot,
// then queued in a device job as the input copies, anything the model
// queues between them and the program, the program's run and the outputs'
// copies; a shape that has run once launch by launch (or earlier when its
// runner asks: beside its first run, or ahead of it with CaptureAhead) is
// recorded whole through the program's Record and replayed as one launch
// from then on.
//
// A recording keeps every address it was made with, so whatever varies
// between runs of a shape is data it copies in from the staging at the
// offsets staged at its capture, checked at each replay (a changed staging
// refuses the replay rather than run the wrong inputs), never a launch
// parameter. The places it names are pinned for the model's life (D-090):
// the weights' and the state's in the scheduler, the workspace and the
// staging. A refused recording leaves that plan launch by launch.
// Recordings are destroyed with their plans, before the launch and before
// the memory they name (ModelRunner::Release), and only between jobs.

#ifndef LLMP_ENGINE_STEP_RUNS_H_
#define LLMP_ENGINE_STEP_RUNS_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>

#include "engine/run_stats.h"
#include "kernels/common/routed_program.h"
#include "kernels/common/step_program.h"
#include "providers/device_execution.h"
#include "providers/device_runtime.h"

namespace llmp::engine {

class SlotProgram;

// One step program's runs: how often it ran launch by launch, and its
// recording once captured with the input copies the recording holds
// (PlanRuns' counterpart).
struct StepPlanRuns {
  std::uint32_t eager_runs = 0;
  bool uncapturable = false;  // a capture was refused
  // A capture ahead of the plan's first run was refused: not asked again
  // ahead, while a capture beside a run (which may succeed) still may be.
  bool ahead_refused = false;
  // Prediction may request the next routed program's first real use to
  // record its segments. This is no routing or residency authority.
  bool capture_on_use = false;
  bool conditional = false;  // `graph` is a conditional graph wrapping only program.Run
  std::unique_ptr<kernels::Recorded> graph;
  std::vector<std::unique_ptr<kernels::RoutedRecording>> routed_graphs;
  std::vector<std::uint8_t> routed_uncapturable;
  Copies copies;
  Copies routed_outputs;
  double seconds = 0;                // its capture and instantiation: what capturing it again costs
  std::uint64_t measured_bytes = 0;  // the device's free memory it took

  bool has_routed_graph() const {
    return std::ranges::any_of(routed_graphs,
                               [](const auto& recording) { return static_cast<bool>(recording); });
  }
  bool has_graph() const { return graph != nullptr || has_routed_graph(); }
  // With graphs on: no graph yet, none refused, and one run launch by
  // launch first (D-090: a shape is captured on its second run).
  bool CaptureDue(bool graphs) const {
    return graphs && !has_graph() && !uncapturable && eager_runs > 0;
  }
  // Destroys the recording, only between jobs (nothing in flight replays it).
  void DropGraph() {
    graph.reset();
    conditional = false;
    for (auto& segment : routed_graphs) segment.reset();
    routed_uncapturable.clear();
    uncapturable = false;
    copies.clear();
    routed_outputs.clear();
  }
  // Moves the recordings out for deferred destruction (same preconditions as
  // DropGraph), clearing the rest of the run state.
  void TakeGraphs(std::vector<std::unique_ptr<kernels::Recorded>>& out_graphs,
                  std::vector<std::unique_ptr<kernels::RoutedRecording>>& out_routed) {
    if (graph) out_graphs.push_back(std::move(graph));
    for (auto& segment : routed_graphs) {
      if (segment) out_routed.push_back(std::move(segment));
    }
    DropGraph();
  }
};

// A planned step: its program, what the plan cache counts for it, and its
// measured planning time.
struct StepPlanned {
  std::unique_ptr<kernels::StepProgram> program;
  const void* shared_owner = nullptr;     // SharedProgram* when wrapped in a SlotProgram
  SlotProgram* shared_wrapper = nullptr;  // SlotProgram* inside `program` when shared
  std::uint64_t shared_bytes = 0;         // shared StepProgram + SharedProgram bytes charged once
  bool owns_shared_bytes = false;         // true on the single Entry carrying shared_bytes
  bool bound = false;                     // Bind ran
  bool positioned = false;                // never captured: Position before each run

  void SetOwnsSharedBytes(bool owns);
};
// What a planned step holds on the host, as the plan budget counts it (the
// lookahead's allowance check finds it by argument-dependent lookup).
std::uint64_t PlannedHostBytes(const StepPlanned& planned);

// What queueing a run did.
struct StepQueued {
  RunPath path = RunPath::kEager;
  bool before = false;  // work queued before any failure
  // Only an eager program Run/RunWarm returned kUnknown. Copies, whole-graph
  // recording/replay and routed continuation errors cannot assert this scope.
  bool program_unknown = false;
  std::expected<void, kernels::StepFailure> result;
};

// One graph recorded, for the runtime's log (RE-057): the host's memory
// before it (`host_known` false where unread), what it took of the device's
// free memory and how long its instantiation and upload ran.
struct RecordingNote {
  bool host_known = false;
  std::uint64_t host_free = 0;
  std::uint64_t host_cached = 0;
  std::uint64_t host_available = 0;
  std::uint64_t device_bytes = 0;
  double instantiate_seconds = 0;
  // The host's allocation stalls (direct reclaim and compaction) and pages
  // swapped in across the recording, every process's (RE-057);
  // `counters_known` false where /proc/vmstat was unread.
  bool counters_known = false;
  std::uint64_t reclaim_stalls = 0;
  std::uint64_t compaction_stalls = 0;
  std::uint64_t swapped_in = 0;
};
using RecordingObserver = std::function<void(const RecordingNote&)>;

class StepRuns {
 public:
  explicit StepRuns(bool graphs) : graphs_(graphs) {}

  // Told of every graph recorded, on the recording's thread; none by default.
  // Shared, so the copies routed and batch steps make of a StepRuns copy a
  // pointer, not the closure.
  void SetRecordingObserver(RecordingObserver observer) {
    observer_ = observer ? std::make_shared<const RecordingObserver>(std::move(observer)) : nullptr;
  }
  const std::shared_ptr<const RecordingObserver>& recording_observer() const { return observer_; }
  void SetRecordingObserver(std::shared_ptr<const RecordingObserver> observer) {
    observer_ = std::move(observer);
  }

  // The pinned staging (at setup) and the launch (at bind).
  void SetStaging(void* staging, std::uint64_t bytes) {
    staging_ = static_cast<std::byte*>(staging);
    staging_bytes_ = bytes;
  }
  void SetLaunch(kernels::StepLaunch* launch) { launch_ = launch; }
  std::byte* staging() const { return staging_; }
  std::uint64_t staging_bytes() const { return staging_bytes_; }
  kernels::StepLaunch* launch() const { return launch_; }

  // Graphs on or off for the next runs; captured graphs are kept.
  bool graphs() const { return graphs_; }
  void set_graphs(bool on) { graphs_ = on; }

  // Writes each input slot's bytes into the staging from `base`, each at a
  // 256-byte boundary (`fill` writes slot i's into its span, which is
  // exactly the slot's bytes): the input copies a run queues. On the host,
  // before the job queues anything that reads the staging. A kFeatures slot
  // is not staged (the runner copies it in on the device before the run).
  using Fill =
      std::function<std::expected<void, std::string>(std::size_t slot, std::span<std::byte> out)>;
  std::expected<Copies, std::string> Stage(std::span<const kernels::InputSlot> inputs,
                                           const Fill& fill, std::uint64_t base) const;
  // Stages directly against a previously computed copy layout `expected`
  // (e.g. a captured graph's `runs.copies`) without allocating a new Copies
  // vector. Returns false if `expected` does not match the layout `Stage`
  // would produce, or an error if staging exceeds capacity or `fill` fails.
  std::expected<bool, std::string> StageInto(std::span<const kernels::InputSlot> inputs,
                                             const Copies& expected, const Fill& fill,
                                             std::uint64_t base) const;
  // The input copies Stage would return for `inputs`, staging nothing:
  // what a graph captured ahead of its run copies in.
  std::expected<Copies, std::string> Layout(std::span<const kernels::InputSlot> inputs,
                                            std::uint64_t base) const;

  // Queues a run of `program` on `native`: the input copies, `between` (if
  // set; false is a failure of unknown effect), the program's run and the
  // outputs' copies. `runs`' recording replayed if it has one and graphs
  // are on; else, if `capture`, run launch by launch with the recording
  // made beside the run, or (with `between`) recorded first and replayed
  // once (a refusal leaves the plan launch by launch, counted in `stats`);
  // else launch by launch. The caller counts the path once its job ran.
  // `warm`: the program's warm run (StepProgram::RunWarm), whose recording
  // is `runs`' own (a caller keeps a warm run's runs apart from a cold
  // one's, and leaves the invariant inputs out of `inputs`).
  StepQueued Queue(StepPlanRuns& runs, const Copies& inputs,
                   const std::function<bool(providers::NativeStream)>& between,
                   const kernels::StepProgram& program, std::span<const RunCopy> outputs,
                   bool capture, GraphStats& stats, providers::NativeStream native,
                   bool warm = false,
                   const providers::ConditionalRelayParams* conditional_params_dev = nullptr) const;
  // Replays a conditional graph (`runs.conditional == true`) with explicit
  // H2D input copies from `staging`, H2D copy of `*params_host` to
  // `params_dev_addr`, graph launch, D2H output copies, and optional D2H
  // readback of the 4-byte `ran_flag`.
  StepQueued QueueConditional(const StepPlanRuns& runs, const Copies& inputs,
                              const std::byte* staging,
                              const providers::ConditionalRelayParams* params_host,
                              std::uint64_t params_dev_addr, std::span<const RunCopy> outputs,
                              std::uint64_t ran_flag_dev_addr, std::uint32_t* ran_flag_host,
                              providers::NativeStream native) const;
  // One part of an owned dependency-discovery step. Prefix copies host inputs
  // and the complete route readback; continuation copies final outputs. Only
  // ModelRunner can supply its fresh access token. Both recordings stay in the
  // same plan account; an ordinary whole-step recording is never used here.
  StepQueued QueueRouted(StepPlanRuns& runs, const kernels::RoutedAccess& access,
                         kernels::RoutedProgram& program, const Copies& inputs,
                         std::span<const RunCopy> outputs, std::span<std::byte> route_staging,
                         bool capture, GraphStats& stats, providers::NativeStream native) const;
  // Records `runs`' graph of `program` without running it, beside work
  // already queued on `native`: the plan's next run replays it. A refusal
  // (false) sets ahead_refused only; only a fault (kUnknown) is an error.
  // Not counted as a run. `between` and `warm` as Queue's: what the run
  // queues between its inputs and the program, and its warm recording.
  std::expected<bool, kernels::StepFailure> CaptureAhead(
      StepPlanRuns& runs, const Copies& inputs, const kernels::StepProgram& program,
      std::span<const RunCopy> outputs, GraphStats& stats, providers::NativeStream native,
      const std::function<bool(providers::NativeStream)>& between = {}, bool warm = false,
      const providers::ConditionalRelayParams* conditional_params_dev = nullptr) const;

 private:
  std::expected<void, kernels::StepFailure> Record(
      const Copies& inputs, const std::function<bool(providers::NativeStream)>& between,
      const kernels::StepProgram& program, std::span<const RunCopy> outputs,
      providers::NativeStream native, bool warm = false, bool* program_unknown = nullptr) const;
  std::expected<bool, kernels::StepFailure> CaptureInto(
      StepPlanRuns& runs, const Copies& inputs,
      const std::function<bool(providers::NativeStream)>& between,
      const kernels::StepProgram& program, std::span<const RunCopy> outputs, GraphStats& stats,
      providers::NativeStream native, bool warm = false,
      const providers::ConditionalRelayParams* conditional_params_dev = nullptr) const;
  // Reads the host's memory before a recording, and after it counts the
  // recording in `stats` and tells the observer.
  static RecordingNote Before();
  void After(RecordingNote note, std::uint64_t device_bytes, double instantiate_seconds,
             GraphStats& stats) const;

  bool graphs_ = true;
  std::shared_ptr<const RecordingObserver> observer_;
  std::byte* staging_ = nullptr;
  std::uint64_t staging_bytes_ = 0;
  kernels::StepLaunch* launch_ = nullptr;
};

}  // namespace llmp::engine

#endif  // LLMP_ENGINE_STEP_RUNS_H_
