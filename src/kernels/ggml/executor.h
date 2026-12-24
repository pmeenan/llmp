// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Running a planned GGML graph (graph_plan.h) under the K-C launch context
// (D-053): the plan is resolved against the implementation registry once
// (execution/registry.h), every step bound to the module's implementation
// it names, identity and all, and then each run walks the steps in order on
// the context's stream. Nothing is substituted: a plan naming an
// implementation this build lacks, or one whose identity changed, binds
// nothing. CUDA builds only.

#ifndef LLMP_KERNELS_GGML_EXECUTOR_H_
#define LLMP_KERNELS_GGML_EXECUTOR_H_

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "execution/registry.h"
#include "ggml.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/tensors.h"

namespace llmp::kernels::ggml {

// The device's part of upstream's choices on the context's device
// (ops.h SelectMulMat and MulMatVecFusible), for planning. The context
// must outlive the result.
DeviceChoices DeviceChoicesOf(const LaunchContext& launch);

// The most GGML pool scratch any step of `plan` draws at once on the
// context's device: its cuBLAS products' plans (ops.h PlanMulMatCublas),
// and the quantized products', top-k's and tensor-core attention's
// (ops_ext.h). The other implementations draw none.
std::expected<std::uint64_t, KernelFailure> PlanScratch(const LaunchContext& launch,
                                                        const GraphPlan& plan);
// The same over the steps of the concurrent lanes (graph_plan.h AssignLanes),
// each of which draws from a lane's pool; PlanScratch counts the others.
std::expected<std::uint64_t, KernelFailure> PlanLaneScratch(
    const LaunchContext& launch, const GraphPlan& plan,
    std::span<const SelectedNode> selected = {});
std::expected<std::uint64_t, KernelFailure> PlanScratchOn(const LaunchContext& launch,
                                                          const GraphPlan& plan, bool lanes);
// The implementations PlanScratchOn plans a pool draw for (one planner each).
std::vector<std::string_view> ScratchPlannedImplementations();

// XM2c: step-scoped buffers. Steps whose implementations derive the same
// bytes from the same input (ops_ext.h ScopedKey: an FA2 node's mask tile
// classes) share one buffer for a run: the first of them writes it and the
// later ones read it, so each distinct mask is classified once a run instead
// of once a layer. A buffer is shared only in a plan without lane steps (one
// stream, so in order), outside `skipped` (a prologue, which warm runs leave
// out), within one of the parts that `cuts` (ascending step indices: routed
// segments) divide the plan into, and only while no step between writes the
// input's storage; a step that cannot share derives its own from the pool. The
// region holds every buffer at its own offset, above all pool scratch
// (StepScopedBase), so neither another step's draw nor a replay of a captured
// graph (the region is the workspace's, at a pinned place) disturbs it.
struct StepScoped {
  struct Entry {
    std::uint32_t step = 0;
    std::uint64_t offset = 0;  // in the region
    std::uint64_t bytes = 0;
    bool ready = false;  // an earlier step of the run wrote it
  };
  std::vector<Entry> entries;  // ascending steps
  std::uint64_t bytes = 0;     // the region's
  std::uint32_t buffers = 0;   // shared buffers (each two or more steps)
};
// LLMP_DIAGNOSTIC_STEP_SCOPED=off (runtime/commands.cc checks it) plans none:
// the matched A/B arm.
std::expected<StepScoped, KernelFailure> PlanStepScoped(const LaunchContext& launch,
                                                        const GraphPlan& plan,
                                                        std::span<const std::size_t> skipped = {},
                                                        std::span<const std::size_t> cuts = {});
// Where a region goes in the pool: above `scratch` (the plan's most pool
// scratch, or more) at the pool's block boundary.
std::uint64_t StepScopedBase(std::uint64_t scratch);

// SCRATCH DIAGNOSTIC ONLY: an installed observer sees the existing bound
// launches without adding uses or changing placement. Its owning arm and
// paid readback storage survive until submission completion, or forever on
// an unknown result. Install/remove only between completed jobs.
class FirstAttentionObserver {
 public:
  FirstAttentionObserver() = default;
  FirstAttentionObserver(const FirstAttentionObserver&) = delete;
  FirstAttentionObserver& operator=(const FirstAttentionObserver&) = delete;
  FirstAttentionObserver(FirstAttentionObserver&&) = delete;
  FirstAttentionObserver& operator=(FirstAttentionObserver&&) = delete;
  virtual ~FirstAttentionObserver() = default;
  virtual bool active() const = 0;
  virtual std::expected<void, KernelFailure> Observe(LaunchContext& launch,
                                                     std::span<ggml_tensor* const> nodes,
                                                     std::string_view implementation,
                                                     bool after) = 0;
};
bool SetFirstAttentionObserver(FirstAttentionObserver* expected,
                               FirstAttentionObserver* replacement);

// A plan whose every step is bound to an implementation of this build.
class BoundGraph {
 public:
  // Resolves `plan` against `registry` and binds each step; refused with
  // the registry's rejection, or if a step's nodes fail its host checks.
  static std::expected<BoundGraph, KernelFailure> Bind(
      const execution::Registry& registry, const GraphPlan& plan,
      std::span<const SelectedNode> selected = {}, SelectedLaunch* native = nullptr,
      SelectedWorkspace scratch = {}, std::span<const SelectedWorkspace> lane_workspaces = {});

  // Runs every step in order on the context's stream, a region's lane steps
  // on the context's lanes (graph_plan.h AssignLanes; on the stream if the
  // context has none); stops at the first step refused or faulted
  // (launch.h), which is returned, every lane joined back first.
  std::expected<void, KernelFailure> Run(LaunchContext& launch) const;
  // The same with the steps `skip` marks (ascending step indices: a plan's
  // prologue) left out; without lanes only.
  std::expected<void, KernelFailure> RunSkipping(LaunchContext& launch,
                                                 std::span<const std::size_t> skip) const;

  const execution::BoundPlan& bound() const { return bound_; }
  bool has_lanes() const { return !regions_.empty(); }
  // Gives the steps `scoped` names their buffers in the region at `base` (a
  // device address in the context's workspace that stays mapped while the
  // graph or its captures run), `floor` bytes into the stream's pool, above
  // every step's pool scratch: while the graph runs, a step declaring more
  // stream scratch than `floor` is refused (LaunchContext::SetScopedFloor)
  // rather than overwrite them. Refused, changing nothing, if an entry names
  // a step that is not a lane-0 step of this graph.
  std::expected<void, KernelFailure> Scope(const StepScoped& scoped, std::uint64_t base,
                                           std::uint64_t floor);
  // The steps that run with a step-scoped buffer.
  std::size_t scoped_steps() const;

 private:
  friend class GgmlStepProgram;
  static std::expected<BoundGraph, KernelFailure> BindImpl(
      const execution::Registry& registry, const GraphPlan& plan,
      std::span<const SelectedNode> selected, SelectedLaunch* native, SelectedWorkspace scratch,
      std::span<const SelectedWorkspace> lane_workspaces, bool routed);
  // Re-validates / re-binds only steps whose tensors appear in `changed`
  // (sorted pointers from ggml::Rebind), preserving unchanged weight/expert
  // bindings in place.
  std::expected<void, KernelFailure> RebindSteps(const GraphPlan& plan,
                                                 std::span<const SelectedNode> selected,
                                                 SelectedLaunch* native, SelectedWorkspace scratch,
                                                 std::span<const SelectedWorkspace> lane_workspaces,
                                                 std::span<const ggml_tensor* const> changed);
  std::expected<void, KernelFailure> RunRange(LaunchContext& launch, std::size_t first,
                                              std::size_t end) const;
  // Runs contiguous steps [first, end) of a non-routed graph (M6 P5c2; shared
  // with M7 layer-major prefill). Caller keeps the launch exclusive across
  // slices and ensures slice boundaries do not split a concurrent-lane region.
  std::expected<void, KernelFailure> RunSlice(LaunchContext& launch, std::size_t first,
                                              std::size_t end) const;
  std::expected<void, KernelFailure> RunRangeImpl(LaunchContext& launch, std::size_t first,
                                                  std::size_t end) const;
  bool routed_ = false;
  bool single_row_ = false;
  struct Step {
    std::variant<Kernel, RmsNormMulKernel, std::unique_ptr<BoundSelectedCall>> kernel;
    std::vector<ggml_tensor*> nodes;
    std::vector<const ggml_tensor*> extra_writes;
    std::uint8_t lane = 0;
    LaunchContext::Scoped scoped;  // zero bytes: none (Scope)
  };
  BoundGraph(execution::BoundPlan bound, std::vector<Step> steps,
             std::vector<GraphPlan::Region> regions)
      : bound_(std::move(bound)), steps_(std::move(steps)), regions_(std::move(regions)) {
    for (const Step& step : steps_) {
      if (step.lane > max_lane_) max_lane_ = step.lane;
    }
  }
  std::expected<void, KernelFailure> RunStep(LaunchContext& launch, std::size_t i) const;
  std::expected<void, KernelFailure> RunLanes(LaunchContext& launch) const;
  std::expected<void, KernelFailure> RunLanesRange(LaunchContext& launch, std::size_t first,
                                                   std::size_t end) const;

  execution::BoundPlan bound_;
  std::vector<Step> steps_;
  std::vector<GraphPlan::Region> regions_;
  SelectedLaunch* native_launch_ = nullptr;
  std::uint8_t max_lane_ = 0;
  std::uint64_t scoped_floor_ = LaunchContext::kNoScopedFloor;
};

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_EXECUTOR_H_
