// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/ggml/step_program.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "base/check.h"
#include "base/json_stream.h"
#include "execution/registry.h"
#include "kernels/ggml/attention_f32.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/collective.h"
#include "kernels/ggml/conv2d_tiled.h"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/executor.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/measured_ranks.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/plan_step.h"
#include "providers/device_runtime.h"

namespace llmp::kernels::ggml {

kernels::BackendCapabilities GgmlBackend::Capabilities() {
  return {.owner_lanes = planner::kMaxLanes,
          .device_tokens = true,
          .indexed_masks = true,
          .device_sampling = true,
          .max_joined_rows = MmqMapRows()};
}

namespace {

StepFailure Failure(const KernelFailure& f) {
  return {.error = f.error == KernelError::kUnknown ? StepError::kUnknown : StepError::kRejected,
          .detail = f.detail};
}

// A recording's replay: first the selected launch's one-time
// initialization, if no eager run queued it yet (a capture records none;
// XM3c), then the graph, both in the owned job queueing the replay.
std::expected<void, KernelFailure> ReplayGraph(const GgmlStepLaunch& step,
                                               const CapturedGraph& graph) {
  if (SelectedLaunch* selected = step.selected(); selected != nullptr) {
    if (auto ready = selected->BeforeReplay(); !ready) return ready;
  }
  return step.context().Launch(graph);
}

// The launch context queues on its own stream, never the one a caller
// names: a runner's job on another stream would not fence its work.
std::expected<void, StepFailure> SameStream(const LaunchContext& context,
                                            providers::NativeStream stream) {
  if (stream.handle != context.native_stream().handle) {
    return std::unexpected(
        StepFailure{.detail = "the step's stream is not its backend's (the runner's job stream)"});
  }
  return {};
}

// What a planned step holds on the host besides its arena (the plan's
// steps, the activations' places and the bound launches, an upper bound a
// node measured on GB10).
constexpr std::uint64_t kPlanNodeHostBytes = 512;

class GgmlRecorded final : public Recorded {
 public:
  GgmlRecorded(const StepLaunch* owner, std::uint64_t generation, CapturedGraph graph)
      : Recorded(owner), graph_(std::move(graph)), generation_(generation) {}
  std::size_t nodes() const override { return graph_.nodes(); }
  double capture_seconds() const override { return graph_.capture_seconds(); }
  double instantiate_seconds() const override { return graph_.instantiate_seconds(); }
  const CapturedGraph& graph() const { return graph_; }
  std::uint64_t generation() const { return generation_; }

 private:
  CapturedGraph graph_;
  std::uint64_t generation_;
};

// XM2c: the plan's step-scoped buffers (executor.h PlanStepScoped), outside
// its prologue (warm runs skip it) and within each routed segment.
std::expected<StepScoped, KernelFailure> ScopedOf(const LaunchContext& launch,
                                                  const LoweredStep& lowered) {
  std::vector<std::size_t> cuts;
  cuts.reserve(lowered.routing.size());
  for (const auto& group : lowered.routing) cuts.push_back(group.cut);
  return PlanStepScoped(launch, lowered.plan, lowered.prologue, cuts);
}

// Where the buffers start in the stream's pool: above the steps' pool
// scratch (including any lane scratch for single-stream fallback) and every
// selected-source call's (which is then bound to the pool below them, not
// its whole range).
std::uint64_t ScopedBaseOf(const LoweredStep& lowered, std::uint64_t scratch,
                           std::uint64_t lane_scratch) {
  std::uint64_t base = scratch + lane_scratch;
  for (const auto& selected : lowered.selected)
    base = std::max(base, selected.call->scratch_bytes());
  return StepScopedBase(base);
}

}  // namespace

class GgmlStepProgram final : public StepProgram, public RoutedProgram {
 public:
  GgmlStepProgram(providers::NativeStream main, const GgmlStepLaunch* const* launch,
                  const std::uint64_t* generation, const execution::Registry& registry,
                  LoweredStep lowered, std::uint64_t pool, std::uint64_t private_pool,
                  kernels::LaneConfiguration lanes, std::uint64_t lane_scratch,
                  std::shared_ptr<const kernels::BackendOwner> owner)
      : main_(main),
        launch_(launch),
        generation_(generation),
        registry_(registry),
        lowered_(std::move(lowered)),
        pool_(pool),
        private_pool_(private_pool),
        lanes_(lanes),
        lane_scratch_(lane_scratch),
        owner_(std::move(owner)) {
    if (collective()) {
      capturable_ = collective()->Facts().supports_graph_capture;
      // Stage and finish each chunk. The loop below adds the gather copies.
      launches_ = 2 * wire_ops();
    }
    for (const PlanStep& step : lowered_.plan.steps) {
      nodes_ += step.nodes.size();
      const auto selected =
          step.nodes.size() == 1
              ? std::ranges::find(lowered_.selected, step.nodes[0], &SelectedNode::tensor)
              : lowered_.selected.end();
      // Selected calls decide capture safety at bind/launch time via SelectedCall::capturable.
      if (selected == lowered_.selected.end()) {
        if (const auto at = registry_.Find(step.implementation)) {
          if (const auto& capability = registry_.at(*at).capability) {
            capturable_ = capturable_ && capability->capturable;
          }
        }
      }
      if (collective() &&
          (step.operation.op == ir::Op::kAllReduce || step.operation.op == ir::Op::kAllGather ||
           step.operation.op == ir::Op::kSend || step.operation.op == ir::Op::kRecv)) {
        const auto descriptor = GetCollective(step.nodes.front());
        if (descriptor.scratch) launches_ += descriptor.ranks;
      } else if (step.implementation == kAttentionF32) {
        launches_ += AttentionF32Plan::kLaunchBound;
      } else if (step.implementation == kConv2dTiledF32) {
        // Lowering and physical admission have checked this descriptor already.
        // Each stripe is four actual calls, not one compound launch.
        const auto tile = CheckConv2dTiledF32(step.nodes.front());
        base::Check(tile.has_value(),
                    "an admitted tiled convolution retains its checked descriptor");
        launches_ += tile->launches;
      } else {
        launches_ +=
            selected == lowered_.selected.end() ? step.nodes.size() : selected->call->launches();
      }
    }
    selected_host_ += lowered_.rebinding.host_bytes();
    selected_host_ += lowered_.physical_roots.capacity() * sizeof(PhysicalRoot);
    selected_host_ += lowered_.physical_tensors.capacity() * sizeof(PhysicalTensor);
    selected_host_ += lowered_.saves.capacity() * sizeof(SavedLeaf);
    for (const auto& save : lowered_.saves) selected_host_ += save.what.capacity() + 1;
    for (const auto& selected : lowered_.selected) selected_host_ += selected.call->host_bytes();
    if (lowered_.weight_reads) {
      selected_host_ += lowered_.weight_reads->capacity() * sizeof(RoutedWeight);
      for (const auto& w : *lowered_.weight_reads) {
        selected_host_ += w.parts.capacity() * sizeof(decltype(w.parts)::value_type);
        for (const auto& part : w.parts) selected_host_ += part.first.capacity() + 1;
      }
    }
    if (!lowered_.routing.empty()) {
      selected_host_ +=
          (lowered_.routing.capacity() * sizeof(LoweredRouting)) +
          (2 * (lowered_.routing.size() + 1) * sizeof(std::unique_ptr<RoutedRecording>));
      for (const auto& r : lowered_.routing) {
        selected_host_ += (r.members.capacity() * sizeof(std::size_t)) +
                          (r.layout.readback.capacity() * sizeof(RoutedCopy)) +
                          (r.uploads.capacity() * sizeof(RoutedCopy)) +
                          (r.descriptors.capacity() * sizeof(decltype(r.descriptors)::value_type));
        // Preparation, complete route readback, all worklist/descriptor uploads,
        // and two opaque segment owners are accounted in the graph plan charge.
        launches_ += 3 + r.uploads.size();
        for (const auto& copy : r.layout.readback) launches_ += copy.rows;
      }
    }
  }

  base::Sha256Digest schedule_digest() const override { return lowered_.schedule_digest; }
  providers::CollectiveProvider* collective() const override { return lowered_.collective; }
  std::uint64_t wire_ops() const override { return lowered_.wires; }
  bool AllowsStream(providers::NativeStream stream) const override {
    return !collective() || stream.handle == main_.handle;
  }
  bool capturable() const override {
    if (!capturable_) return false;
    if (lowered_.selected.empty()) return true;
    if (!bound_ || *launch_ == nullptr || bound_generation_ != *generation_ ||
        !(*launch_)->selected())
      return false;
    return std::ranges::all_of(lowered_.selected, [&](const auto& selected) {
      return selected.call->capturable(*(*launch_)->selected());
    });
  }
  std::uint64_t scratch_bytes() const override { return lowered_.extent; }
  std::uint64_t pool_bytes() const override { return pool_; }
  std::uint64_t private_pool_bytes() const override { return private_pool_; }
  std::uint64_t lane_scratch_bytes() const override { return lane_scratch_; }
  std::uint64_t host_bytes() const override {
    const std::uint64_t arena_bytes = lowered_.arena ? lowered_.arena->bytes() : 0;
    std::uint64_t constants = 0;
    for (const auto& c : partition_constants()) constants += sizeof(c) + c.bytes.capacity();
    return arena_bytes + (nodes_ * kPlanNodeHostBytes) + selected_host_ + constants;
  }
  std::uint64_t launches() const override { return launches_; }
  kernels::PlanCoverage plan_coverage() const override {
    return {.logical_activation_bytes = lowered_.logical_extent,
            .physical_activation_bytes = lowered_.extent,
            .unmaterialized_logical_bytes = lowered_.unmaterialized_logical_bytes,
            .unmaterialized_roots = lowered_.unmaterialized_roots};
  }
  void StreamPlanReport(const kernels::PlanReportSink& sink) const override {
    StreamPhysicalPlanReport(lowered_, registry_, sink,
                             {.pool_bytes = pool_,
                              .lanes = lanes_.count,
                              .lane_scratch_bytes = lane_scratch_,
                              .launches = launches_});
  }
  std::span<const InputSlot> inputs() const override { return lowered_.inputs; }
  std::span<const OutputSlot> outputs() const override { return lowered_.outputs; }
  std::span<const OutputSlot> retained() const override { return lowered_.retained; }
  std::span<const TensorUse> tensors() const override { return lowered_.tensors; }
  const execution::BoundPlan* bound() const override { return bound_ ? &bound_->bound() : nullptr; }

  // The pool scratch against the launch's pools, then every implementation
  // bound.
  std::expected<void, StepFailure> Bind(StepLaunch& launch) override {
    if (rebound_in_place_ && bound_.has_value() && *launch_ != nullptr && &launch == *launch_ &&
        bound_generation_ == *generation_) {
      if (owner_) {
        if (auto ready = owner_->Ready(); !ready) {
          rebound_in_place_ = false;
          bound_.reset();
          bound_generation_ = 0;
          return std::unexpected(StepFailure{.detail = ready.error()});
        }
      }
      rebound_in_place_ = false;
      return {};
    }
    rebound_in_place_ = false;
    bound_.reset();
    bound_generation_ = 0;
    if (owner_) {
      if (auto ready = owner_->Ready(); !ready)
        return std::unexpected(StepFailure{.detail = ready.error()});
    }
    if (lowered_.measuring) {
      return std::unexpected(StepFailure{.detail = "a measurement does not bind"});
    }
    if (*launch_ == nullptr || &launch != *launch_) {
      return std::unexpected(StepFailure{.detail = "a GGML step binds to its backend's launch"});
    }
    LaunchContext& context = (*launch_)->context();
    GraphPlan& plan = lowered_.plan;
    if (context.lanes() != lanes_.count)
      return std::unexpected(
          StepFailure{.detail = "the launch's lane resources differ from its plan"});
    auto scratch = PlanScratch(context, plan);
    if (!scratch) return std::unexpected(Failure(scratch.error()));
    if (*scratch > context.scratch_size(0).value()) {
      return std::unexpected(StepFailure{
          .detail = std::format("the step's scratch ({} bytes) exceeds the pool ({} bytes)",
                                *scratch, context.scratch_size(0).value())});
    }
    auto lane = PlanLaneScratch(context, plan, lowered_.selected);
    if (!lane) return std::unexpected(Failure(lane.error()));
    if (*lane > context.scratch_size(1).value()) {
      return std::unexpected(
          StepFailure{.detail = std::format(
                          "the step's lane scratch ({} bytes) exceeds a lane's pool", *lane)});
    }
    // XM2c: the step-scoped buffers above the steps' and selected calls'
    // pool scratch, where the launch's pool holds them (the selected calls
    // then bound below them); otherwise each step derives its own.
    auto scoped = ScopedOf(context, lowered_);
    if (!scoped) return std::unexpected(Failure(scoped.error()));
    const std::uint64_t scoped_base = ScopedBaseOf(lowered_, *scratch, *lane);
    const bool scope =
        scoped->buffers != 0 && scoped_base + scoped->bytes <= context.scratch_size(0).value();
    std::array<SelectedWorkspace, kMaxLanes> lane_ws{};
    const std::uint32_t n_lanes = std::min<std::uint32_t>(context.lanes(), kMaxLanes);
    for (std::uint32_t l = 1; l <= n_lanes; ++l) {
      const auto w = context.lane_workspace(l);
      lane_ws[l - 1] = {.base = w.base, .bytes = w.size.value()};
    }
    auto bound = BoundGraph::BindImpl(
        registry_, plan, lowered_.selected, (*launch_)->selected(),
        {context.workspace().base, scope ? scoped_base : context.scratch_size(0).value()},
        std::span(lane_ws).first(n_lanes), !lowered_.routing.empty());
    if (!bound) return std::unexpected(Failure(bound.error()));
    if (scope)
      if (auto given = bound->Scope(*scoped, context.workspace().base + scoped_base, scoped_base);
          !given)
        return std::unexpected(Failure(given.error()));
    if (std::ranges::any_of(plan.steps, [](const PlanStep& step) {
          return step.implementation == kSsmOwnersConvScanName;
        })) {
      if (auto counters = context.EnsureSsmArrivalCounters(); !counters) {
        return std::unexpected(Failure(counters.error()));
      }
    }
    bound_.emplace(std::move(*bound));
    bound_generation_ = *generation_;
    bound_scratch_ = {context.workspace().base,
                      scope ? scoped_base : context.scratch_size(0).value()};
    bound_lane_ws_ = lane_ws;
    bound_n_lanes_ = n_lanes;
    return {};
  }

  bool rebindable() const override {
    return lowered_.rebinding.complete && lowered_.routing.empty() && !lowered_.measuring;
  }
  std::expected<std::vector<std::uint64_t>, StepFailure> RebindTable(
      const Addresses& addresses) const override {
    auto table = ggml::RebindTable(lowered_, addresses);
    if (!table) return std::unexpected(Failure(table.error()));
    return std::move(*table);
  }
  // The descriptors move; update only touched steps in place when already
  // bound to the current launch, avoiding a full BoundGraph::BindImpl rebuild.
  std::expected<void, StepFailure> Rebind(std::span<const std::uint64_t> table) override {
    if (!rebindable())
      return std::unexpected(StepFailure{.detail = "the program is not rebindable"});
    std::vector<const ggml_tensor*> changed;
    const bool try_in_place =
        bound_.has_value() && *launch_ != nullptr && bound_generation_ == *generation_;
    if (auto moved = ggml::Rebind(lowered_, table, try_in_place ? &changed : nullptr); !moved)
      return std::unexpected(Failure(moved.error()));
    if (try_in_place) {
      if (auto ok = bound_->RebindSteps(lowered_.plan, lowered_.selected, (*launch_)->selected(),
                                        bound_scratch_,
                                        std::span(bound_lane_ws_).first(bound_n_lanes_), changed);
          ok) {
        rebound_in_place_ = true;
        return {};
      }
    }
    rebound_in_place_ = false;
    bound_.reset();
    bound_generation_ = 0;
    return {};
  }

  template <typename Submit>
  std::expected<void, StepFailure> SubmitBound(Submit submit) const {
    auto& context = (*launch_)->context();
    auto* link = collective();
    if (link) {
      const auto health = link->Health();
      if (!health.connected || health.error != providers::CollectiveError::kNone)
        return std::unexpected(StepFailure{.detail = "collective link unavailable"});
      context.any_collective_queued = false;
    }
    if (auto ran = submit(context); !ran) {
      auto failure = Failure(ran.error());
      if (link && context.any_collective_queued) {
        link->Abort(providers::CollectiveError::kLocalAbort);
        failure.error = StepError::kUnknown;
      }
      return std::unexpected(std::move(failure));
    }
    return {};
  }

  std::expected<void, StepFailure> Run(StepLaunch& launch,
                                       providers::NativeStream stream) const override {
    if (!lowered_.routing.empty())
      return std::unexpected(StepFailure{.detail = "routed program refuses whole-step Run"});
    if (owner_) {
      if (auto ready = owner_->Ready(); !ready)
        return std::unexpected(StepFailure{.detail = ready.error()});
    }
    if (!bound_ || &launch != *launch_ || bound_generation_ != *generation_) {
      return std::unexpected(StepFailure{.detail = "the step is not bound to this launch"});
    }
    if (auto same = SameStream((*launch_)->context(), stream); !same) return same;
    return SubmitBound([&](LaunchContext& context) { return bound_->Run(context); });
  }

  std::size_t step_count() const override { return lowered_.plan.steps.size(); }

  std::vector<StepSlice> Slices(const GroupLookup& lookup) const override {
    if (collective() || !lowered_.routing.empty() || !lookup || lowered_.plan.steps.empty()) {
      return {};
    }
    // Index every kWeight TensorUse so we can verify complete attribution:
    // if any weight range in lowered_.tensors is not visited by a plan step,
    // refuse slicing so whole-step execution runs safely (pager invariant 1).
    struct WeightKey {
      std::uint64_t address = 0;
      std::uint64_t bytes = 0;
      auto operator<=>(const WeightKey& o) const = default;
    };
    std::vector<WeightKey> all_weights;
    for (const TensorUse& use : lowered_.tensors) {
      if (use.role == ir::Role::kWeight && use.address != 0 && use.bytes != 0) {
        all_weights.push_back({.address = use.address, .bytes = use.bytes});
      }
    }
    std::ranges::sort(all_weights);
    all_weights.erase(std::ranges::unique(all_weights,
                                          [](const WeightKey& a, const WeightKey& b) {
                                            return a.address == b.address && a.bytes == b.bytes;
                                          })
                          .begin(),
                      all_weights.end());
    std::vector<bool> weight_seen(all_weights.size(), false);

    const auto inside_region = [&](std::size_t step) {
      return std::ranges::any_of(lowered_.plan.regions, [&](const GraphPlan::Region& r) {
        return step > r.first && step <= r.last;
      });
    };

    const std::size_t n_steps = lowered_.plan.steps.size();
    std::vector<StepSlice> slices;
    std::size_t slice_start = 0;
    bool have_high = false;
    std::size_t current_high = 0;
    std::vector<std::size_t> slice_groups;
    std::vector<WeightKey> slice_weights;

    const auto close_slice = [&](std::size_t end) {
      if (end <= slice_start) return;
      std::ranges::sort(slice_groups);
      slice_groups.erase(std::ranges::unique(slice_groups).begin(), slice_groups.end());
      std::ranges::sort(slice_weights);
      slice_weights.erase(std::ranges::unique(slice_weights,
                                              [](const WeightKey& a, const WeightKey& b) {
                                                return a.address == b.address && a.bytes == b.bytes;
                                              })
                              .begin(),
                          slice_weights.end());
      std::vector<TensorUse> weights;
      weights.reserve(slice_weights.size());
      for (const WeightKey& wk : slice_weights) {
        weights.push_back(
            TensorUse{.address = wk.address, .bytes = wk.bytes, .role = ir::Role::kWeight});
      }
      slices.push_back(StepSlice{
          .first_step = static_cast<std::uint32_t>(slice_start),
          .end_step = static_cast<std::uint32_t>(end),
          .groups = std::move(slice_groups),
          .weights = std::move(weights),
      });
      slice_groups.clear();
      slice_weights.clear();
      slice_start = end;
      have_high = false;
      current_high = 0;
    };

    std::vector<std::size_t> step_groups;
    std::vector<WeightKey> step_weights;
    const auto visit_tensor = [&](const ggml_tensor* t) -> bool {
      if (t == nullptr || t->data == nullptr) return true;
      const auto bytes = static_cast<std::uint64_t>(ggml_nbytes(t));
      if (bytes == 0) return true;
      const auto addr = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(t->data));
      const WeightKey key{.address = addr, .bytes = bytes};
      const auto it = std::ranges::lower_bound(all_weights, key);
      const bool is_weight =
          it != all_weights.end() && it->address == key.address && it->bytes == key.bytes;
      if (is_weight) {
        weight_seen[static_cast<std::size_t>(it - all_weights.begin())] = true;
        step_weights.push_back(key);
      }
      const std::size_t before = step_groups.size();
      if (!lookup(addr, bytes, step_groups)) return false;
      if (is_weight && step_groups.size() == before) return false;
      return true;
    };

    for (std::size_t i = 0; i < n_steps; ++i) {
      step_groups.clear();
      step_weights.clear();
      for (const ggml_tensor* n : lowered_.plan.steps[i].nodes) {
        if (!visit_tensor(n)) return {};
        if (n == nullptr) continue;
        for (const ggml_tensor* src : n->src) {
          if (src == nullptr) continue;
          if (src->op == GGML_OP_NONE && src->data == nullptr && src->src[0] != nullptr) {
            for (const ggml_tensor* inner : src->src) {
              if (inner != nullptr && !visit_tensor(inner)) return {};
            }
            continue;
          }
          if (!visit_tensor(src)) return {};
        }
      }
      std::size_t step_max = 0;
      bool has_group = false;
      for (const std::size_t g : step_groups) {
        if (!has_group || g > step_max) {
          step_max = g;
          has_group = true;
        }
      }
      if (has_group && have_high && step_max > current_high && i > slice_start &&
          !inside_region(i)) {
        close_slice(i);
      }
      if (has_group) {
        if (!have_high || step_max > current_high) {
          current_high = step_max;
          have_high = true;
        }
        slice_groups.insert(slice_groups.end(), step_groups.begin(), step_groups.end());
      }
      slice_weights.insert(slice_weights.end(), step_weights.begin(), step_weights.end());
    }
    close_slice(n_steps);
    if (std::ranges::any_of(weight_seen, [](bool seen) { return !seen; })) {
      return {};
    }
    return slices;
  }

  std::expected<void, StepFailure> RunSlice(StepLaunch& launch, providers::NativeStream stream,
                                            std::size_t first_step,
                                            std::size_t end_step) const override {
    if (!lowered_.routing.empty())
      return std::unexpected(StepFailure{.detail = "routed program refuses sliced Run"});
    if (owner_) {
      if (auto ready = owner_->Ready(); !ready)
        return std::unexpected(StepFailure{.detail = ready.error()});
    }
    if (!bound_ || &launch != *launch_ || bound_generation_ != *generation_) {
      return std::unexpected(StepFailure{.detail = "the step is not bound to this launch"});
    }
    if (auto same = SameStream((*launch_)->context(), stream); !same) return same;
    return SubmitBound(
        [&](LaunchContext& context) { return bound_->RunSlice(context, first_step, end_step); });
  }

  bool warm() const override {
    return !lowered_.prologue.empty() ||
           std::ranges::any_of(lowered_.inputs, [](const InputSlot& s) { return s.invariant; });
  }
  std::expected<void, StepFailure> RunWarm(StepLaunch& launch,
                                           providers::NativeStream stream) const override {
    if (lowered_.prologue.empty()) return Run(launch, stream);
    if (!lowered_.routing.empty())
      return std::unexpected(StepFailure{.detail = "routed program refuses whole-step Run"});
    if (owner_) {
      if (auto ready = owner_->Ready(); !ready)
        return std::unexpected(StepFailure{.detail = ready.error()});
    }
    if (!bound_ || &launch != *launch_ || bound_generation_ != *generation_) {
      return std::unexpected(StepFailure{.detail = "the step is not bound to this launch"});
    }
    if (auto same = SameStream((*launch_)->context(), stream); !same) return same;
    return SubmitBound(
        [&](LaunchContext& context) { return bound_->RunSkipping(context, lowered_.prologue); });
  }

  std::optional<std::span<const RoutedWeight>> weight_reads() const override {
    if (!lowered_.weight_reads) return {};
    return std::span<const RoutedWeight>(*lowered_.weight_reads);
  }
  RoutedProgram* routed() override { return !lowered_.routing.empty() ? this : nullptr; }
  const RoutedProgram* routed() const override {
    return !lowered_.routing.empty() ? this : nullptr;
  }
  std::span<const RoutedWeight> weights() const override {
    if (!lowered_.weight_reads) return {};
    return *lowered_.weight_reads;
  }
  std::size_t groups() const override { return lowered_.routing.size(); }
  const RoutedLayout& layout(std::size_t group = 0) const override {
    return lowered_.routing.at(group).layout;
  }
  std::span<const std::size_t> members(std::size_t group) const override {
    return lowered_.routing.at(group).members;
  }
  std::uint64_t pinned_bytes() const override { return lowered_.routed_pinned_bytes; }
  const base::Sha256Digest& routing_identity() const override { return lowered_.routing_identity; }
  const base::Sha256Digest& graph_identity() const override {
    return lowered_.routing.front().graph_identity;
  }
  std::expected<std::unique_ptr<Recorded>, StepFailure> Record(
      StepLaunch& launch, providers::NativeStream stream,
      const StepLaunch::Body& body) const override {
    if (!capturable())
      return std::unexpected(StepFailure{.detail = "selected program is not capturable"});
    if (!lowered_.routing.empty())
      return std::unexpected(StepFailure{.detail = "routed program refuses whole-step Record"});
    return launch.Capture(stream, body);
  }
  std::expected<std::unique_ptr<Recorded>, StepFailure> RecordConditional(
      StepLaunch& launch, providers::NativeStream stream,
      const providers::ConditionalRelayParams* params_dev,
      const StepLaunch::Body& body) const override {
    if (!capturable())
      return std::unexpected(StepFailure{.detail = "selected program is not capturable"});
    if (!lowered_.routing.empty())
      return std::unexpected(StepFailure{.detail = "routed program refuses whole-step Record"});
    return launch.CaptureConditional(stream, params_dev, body);
  }
  std::expected<void, StepFailure> Current(StepLaunch& launch,
                                           providers::NativeStream stream) const {
    if (lowered_.routing.empty() || !bound_ || *launch_ == nullptr || &launch != *launch_ ||
        bound_generation_ != *generation_ || launch.faulted())
      return std::unexpected(
          StepFailure{.detail = "routed program has no current healthy binding"});
    if (owner_)
      if (auto ready = owner_->Ready(); !ready)
        return std::unexpected(StepFailure{.detail = ready.error()});
    return SameStream((*launch_)->context(), stream);
  }
  std::expected<void, StepFailure> Access(const RoutedAccess& access) {
    if (!access.Names(this, access.epoch()) || access.segment() > groups())
      return std::unexpected(StepFailure{.detail = "foreign routed segment access"});
    if (access.segment() == 0 && access.epoch() > progress_.epoch()) {
      if (!progress_.Start(access.epoch(), groups()))
        return std::unexpected(StepFailure{.detail = "previous routed segment remains unretired"});
      pinned_ = {};
    }
    if (!progress_.Ready(access.epoch(), access.segment()))
      return std::unexpected(StepFailure{.detail = "routed segment is out of order or unprepared"});
    return {};
  }
  std::expected<void, StepFailure> RunSegment(const RoutedAccess& access, StepLaunch& launch,
                                              providers::NativeStream stream) override {
    if (auto current = Current(launch, stream); !current) return current;
    if (auto valid = Access(access); !valid) return valid;
    const auto segment = access.segment();
    if (!recording_ && !progress_.Submit(access.epoch(), segment))
      return std::unexpected(StepFailure{.detail = "routed segment was already submitted"});
    if (segment != 0) {
      const auto& previous = lowered_.routing[segment - 1];
      if (pinned_.size() != previous.layout.host_bytes)
        return std::unexpected(StepFailure{.detail = "continuation lost its prepared staging"});
      for (const auto& copy : previous.uploads) {
        // NOLINTNEXTLINE(performance-no-int-to-ptr): device address from RoutedCopy
        auto copied = providers::CopyAsync(stream, reinterpret_cast<void*>(copy.device),
                                           pinned_.data() + copy.host_offset, copy.bytes,
                                           providers::CopyKind::kHostToDevice);
        if (!copied.ok())
          return std::unexpected(
              StepFailure{.error = StepError::kUnknown, .detail = copied.text()});
      }
    }
    if (!bound_) {
      return std::unexpected(
          StepFailure{.detail = "routed program has no current healthy binding"});
    }
    const auto begin = segment == 0 ? 0 : lowered_.routing[segment - 1].cut;
    const auto end =
        segment == groups() ? lowered_.plan.steps.size() : lowered_.routing[segment].cut;
    return SubmitBound([&](LaunchContext& context) -> std::expected<void, KernelFailure> {
      if (auto ran = bound_->RunRange(context, begin, end); !ran) return ran;
      if (segment < groups()) return RunMoeRoute(context, lowered_.routing[segment].preparation);
      return {};
    });
  }
  std::expected<void, StepFailure> CompleteSegment(const RoutedAccess& access) override {
    if (!access.Names(this, progress_.epoch()) || recording_ ||
        !progress_.Complete(access.epoch(), access.segment()))
      return std::unexpected(StepFailure{.detail = "routed completion is stale or out of order"});
    pinned_ = {};
    return {};
  }
  std::expected<void, StepFailure> Prepare(const RoutedAccess& access,
                                           std::span<std::byte> pinned) override {
    pinned_ = {};
    const auto group = access.segment();
    if (group >= groups() || !access.Names(this, progress_.epoch()) ||
        !progress_.CanPrepare(access.epoch(), group) || pinned.size() != layout(group).host_bytes ||
        reinterpret_cast<std::uintptr_t>(pinned.data()) % 256)
      return std::unexpected(
          StepFailure{.detail = "routed preparation lost its completed epoch or staging"});
    const auto& r = layout(group);
    const auto E = r.shape.experts;
    const auto P = r.shape.used * r.shape.tokens;
    const auto ints = [&](std::uint64_t offset, std::uint64_t count) {
      return std::span(reinterpret_cast<std::int32_t*>(pinned.data() + offset), count);
    };
    const auto valid =
        ValidateGroupedRouteInto(r.shape,
                                 {ints(r.ids, P), ints(r.offsets, E + 1), ints(r.position, P),
                                  ints(r.token, P), ints(r.expert, P)},
                                 {ints(r.work_offsets, E + 1),
                                  ints(r.work_tokens, P),
                                  ints(r.work_slots, P),
                                  {reinterpret_cast<std::uint8_t*>(pinned.data() + r.seen), P}});
    if (!valid)
      return std::unexpected(
          StepFailure{.detail = "actual router IDs or route bijection are invalid"});
    for (const auto& [index, offset] : lowered_.routing[group].descriptors) {
      const auto& call = *lowered_.selected[index].call;
      if (auto staged =
              call.StageDescriptors(pinned.subspan(offset, call.route_descriptor_bytes()));
          !staged)
        return std::unexpected(Failure(staged.error()));
    }
    pinned_ = pinned;
    if (!progress_.Prepared(access.epoch(), group))
      return std::unexpected(StepFailure{.detail = "routed preparation order changed"});
    return {};
  }
  class SegmentRecording final : public RoutedRecording {
   public:
    SegmentRecording(GgmlStepProgram& owner, std::uint64_t generation, std::size_t segment,
                     CapturedGraph graph)
        : owner_(owner), generation_(generation), segment_(segment), graph_(std::move(graph)) {}
    const RoutedProgram* owner() const override { return &owner_; }
    std::size_t segment() const override { return segment_; }
    std::size_t nodes() const override { return graph_.nodes(); }
    double capture_seconds() const override { return graph_.capture_seconds(); }
    double instantiate_seconds() const override { return graph_.instantiate_seconds(); }
    std::expected<void, StepFailure> Replay(const RoutedAccess& access, StepLaunch& launch,
                                            providers::NativeStream stream) const override {
      if (auto current = owner_.Current(launch, stream); !current) return current;
      if (owner_.bound_generation_ != generation_ || access.segment() != segment_)
        return std::unexpected(
            StepFailure{.detail = "routed recording binding or ordinal changed"});
      if (auto valid = owner_.Access(access); !valid) return valid;
      if (!owner_.progress_.Submit(access.epoch(), segment_))
        return std::unexpected(StepFailure{.detail = "routed recording already submitted"});
      if (auto ran = ReplayGraph(**owner_.launch_, graph_); !ran)
        return std::unexpected(Failure(ran.error()));
      return {};
    }

   private:
    GgmlStepProgram& owner_;
    std::uint64_t generation_;
    std::size_t segment_;
    CapturedGraph graph_;
  };
  std::expected<std::unique_ptr<RoutedRecording>, StepFailure> RecordSegment(
      const RoutedAccess& access, StepLaunch& launch, providers::NativeStream stream,
      const StepLaunch::Body& body) override {
    if (auto current = Current(launch, stream); !current) return std::unexpected(current.error());
    if (!capturable())
      return std::unexpected(StepFailure{.detail = "routed program is not capturable"});
    if (auto valid = Access(access); !valid) return std::unexpected(valid.error());
    if (recording_) return std::unexpected(StepFailure{.detail = "nested routed recording"});
    recording_ = true;
    auto captured =
        (*launch_)->context().Capture([&](LaunchContext&) -> std::expected<void, KernelFailure> {
          const auto result = body();
          if (!result)
            return std::unexpected(KernelFailure{
                .error = result.error().error == StepError::kUnknown ? KernelError::kUnknown
                                                                     : KernelError::kRejected,
                .detail = result.error().detail});
          return {};
        });
    recording_ = false;
    if (!captured) return std::unexpected(Failure(captured.error()));
    return std::make_unique<SegmentRecording>(*this, bound_generation_, access.segment(),
                                              std::move(*captured));
  }
  std::expected<void, StepFailure> ReplaySegment(const RoutedAccess& access, StepLaunch& launch,
                                                 providers::NativeStream stream,
                                                 const RoutedRecording& recorded) override {
    if (recorded.owner() != this || recorded.segment() != access.segment())
      return std::unexpected(StepFailure{.detail = "foreign routed recording or segment"});
    return recorded.Replay(access, launch, stream);
  }

 private:
  RoutedProgress progress_;
  bool recording_ = false;
  std::span<std::byte> pinned_;
  const providers::NativeStream main_;
  const GgmlStepLaunch* const* launch_;
  const std::uint64_t* generation_;
  std::uint64_t bound_generation_ = 0;
  const execution::Registry& registry_;
  LoweredStep lowered_;
  std::uint64_t pool_ = 0, private_pool_ = 0;
  kernels::LaneConfiguration lanes_{};
  std::uint64_t lane_scratch_ = 0;  // a lane's need (PlanLaneScratch)
  std::shared_ptr<const kernels::BackendOwner> owner_;
  std::uint64_t nodes_ = 0;
  std::uint64_t launches_ = 0;
  std::uint64_t selected_host_ = 0;
  bool capturable_ = true;
  bool rebound_in_place_ = false;
  SelectedWorkspace bound_scratch_{};
  std::array<SelectedWorkspace, kMaxLanes> bound_lane_ws_{};
  std::uint32_t bound_n_lanes_ = 0;
  std::optional<BoundGraph> bound_;
};

std::expected<std::unique_ptr<Recorded>, StepFailure> GgmlStepLaunch::Capture(
    providers::NativeStream stream, const Body& body) {
  if (private_eager_ || retired())
    return std::unexpected(StepFailure{.detail = "private or retired launch refuses capture"});
  if ((active_ && *active_ != this) || (current_generation_ && *current_generation_ != generation_))
    return std::unexpected(StepFailure{.detail = "the declared launch was retired"});
  if (owner_) {
    if (auto ready = owner_->Ready(); !ready)
      return std::unexpected(StepFailure{.detail = ready.error()});
  }
  if (auto same = SameStream(*launch_, stream); !same) return std::unexpected(same.error());
  if (selected_ && selected_->faulted())
    return std::unexpected(StepFailure{.detail = "selected native source has faulted"});
  auto captured = launch_->Capture([&](LaunchContext&) -> std::expected<void, KernelFailure> {
    auto recorded = body();
    if (!recorded) {
      return std::unexpected(KernelFailure{.error = recorded.error().error == StepError::kUnknown
                                                        ? KernelError::kUnknown
                                                        : KernelError::kRejected,
                                           .detail = recorded.error().detail});
    }
    return {};
  });
  if (!captured) return std::unexpected(Failure(captured.error()));
  return std::make_unique<GgmlRecorded>(this, generation_, std::move(*captured));
}

std::expected<std::unique_ptr<Recorded>, StepFailure> GgmlStepLaunch::CaptureConditional(
    providers::NativeStream stream, const providers::ConditionalRelayParams* params_dev,
    const Body& body) {
  if (private_eager_ || retired())
    return std::unexpected(StepFailure{.detail = "private or retired launch refuses capture"});
  if ((active_ && *active_ != this) || (current_generation_ && *current_generation_ != generation_))
    return std::unexpected(StepFailure{.detail = "the declared launch was retired"});
  if (owner_) {
    if (auto ready = owner_->Ready(); !ready)
      return std::unexpected(StepFailure{.detail = ready.error()});
  }
  if (auto same = SameStream(*launch_, stream); !same) return std::unexpected(same.error());
  if (selected_ && selected_->faulted())
    return std::unexpected(StepFailure{.detail = "selected native source has faulted"});
  auto captured = launch_->CaptureConditional(
      params_dev, [&](LaunchContext&) -> std::expected<void, KernelFailure> {
        auto recorded = body();
        if (!recorded) {
          return std::unexpected(KernelFailure{
              .error = recorded.error().error == StepError::kUnknown ? KernelError::kUnknown
                                                                     : KernelError::kRejected,
              .detail = recorded.error().detail});
        }
        return {};
      });
  if (!captured) return std::unexpected(Failure(captured.error()));
  return std::make_unique<GgmlRecorded>(this, generation_, std::move(*captured));
}

std::expected<void, StepFailure> GgmlStepLaunch::Launch(providers::NativeStream stream,
                                                        const Recorded& recorded) {
  if (private_eager_ || retired())
    return std::unexpected(StepFailure{.detail = "private or retired launch refuses replay"});
  if ((active_ && *active_ != this) || (current_generation_ && *current_generation_ != generation_))
    return std::unexpected(StepFailure{.detail = "the declared launch was retired"});
  if (owner_) {
    if (auto ready = owner_->Ready(); !ready)
      return std::unexpected(StepFailure{.detail = ready.error()});
  }
  if (auto same = SameStream(*launch_, stream); !same) return same;
  if (selected_ && selected_->faulted())
    return std::unexpected(StepFailure{.detail = "selected native source has faulted"});
  if (recorded.owner() != this ||
      static_cast<const GgmlRecorded&>(recorded).generation() != generation_) {
    return std::unexpected(StepFailure{.detail = "another launch's recording"});
  }
  if (auto launched = ReplayGraph(*this, static_cast<const GgmlRecorded&>(recorded).graph());
      !launched) {
    return std::unexpected(Failure(launched.error()));
  }
  return {};
}

// Configuration has stable storage and no callback-address identity. The
// backend/resources still obey the existing rule that they outlive borrowers.
// Binding slots are owned by this private instance, never the global backend.
// The origin authenticates/retains the actual runner before borrowing anything.
class GgmlResources final : public kernels::ResourceInstance {
 public:
  GgmlResources(kernels::ResourceOrigin origin, const GgmlBackend& source,
                std::unique_ptr<LaunchContext> context, SelectedLaunch* selected)
      : ResourceInstance(std::move(origin)), source_(source) {
    launch_ = std::make_unique<GgmlStepLaunch>(std::move(context), nullptr, parent_owner(),
                                               &active_, &generation_, generation_, selected, true);
    active_ = launch_.get();
  }
  kernels::StepLaunch& launch() const override { return *launch_; }
  std::expected<std::unique_ptr<kernels::StepProgram>, std::string> Lower(
      const kernels::LowerInput& input) const override {
    return source_.LowerFor(input, &active_, &generation_, true);
  }

 private:
  const GgmlBackend& source_;
  const std::uint64_t generation_ = 1;
  const GgmlStepLaunch* active_ = nullptr;
  std::unique_ptr<GgmlStepLaunch> launch_;
};

struct GgmlBackend::Declaration final : kernels::BackendOwner {
  Declaration(GgmlBackend& backend_source, planner::OwnedDeviceFacts owned_facts,
              std::uint64_t workspace_bytes, std::function<bool(std::uint64_t)> reserve,
              std::function<void(std::uint64_t)> refund)
      : source(backend_source),
        facts(std::move(owned_facts)),
        workspace(workspace_bytes),
        charge(std::move(reserve)),
        release(std::move(refund)) {}
  Declaration(const Declaration&) = delete;
  Declaration& operator=(const Declaration&) = delete;
  Declaration(Declaration&&) = delete;
  Declaration& operator=(Declaration&&) = delete;
  ~Declaration() override = default;
  const kernels::StepBackend& backend() const override { return table; }
  bool Charge(std::uint64_t n) const override { return charge(n); }
  void Release(std::uint64_t n) const override { release(n); }
  std::expected<execution::BackendDeclaration, std::string> Ready() const override {
    if (!sealed || source.cublas_ == nullptr || source.measuring_->faulted() ||
        (source.launch_ && source.launch_->faulted()) ||
        (source.options_.selected &&
         (source.options_.selected->ExecutionIdentity() != selected ||
          source.options_.selected->persistent_bytes() != selected_persistent)))
      return std::unexpected("the declared backend is not prepared or has faulted");
    return *sealed;
  }
  GgmlBackend& source;
  planner::OwnedDeviceFacts facts;
  kernels::StepBackend table{};
  std::uint64_t workspace;
  std::function<bool(std::uint64_t)> charge;
  std::function<void(std::uint64_t)> release;
  std::optional<execution::BackendDeclaration> sealed;
  std::optional<base::Sha256Digest> selected;
  std::uint64_t selected_persistent = 0;

 protected:
  std::expected<std::uint64_t, kernels::ResourceFailure> ResourceBytes(
      kernels::ResourceWorkspace region) const override {
    auto host = LaunchContext::PrivateHostBytes({region.base, base::Bytes(region.bytes)});
    if (!host)
      return std::unexpected(
          kernels::ResourceFailure{kernels::ResourceError::kBounds, host.error().detail});
    constexpr std::uint64_t kAllocationMetadataBytes = 64;
    std::uint64_t bytes = 0;
    if (__builtin_add_overflow(*host,
                               std::uint64_t{sizeof(GgmlResources) + sizeof(GgmlStepLaunch) +
                                             (2 * kAllocationMetadataBytes)},
                               &bytes))
      return std::unexpected(kernels::ResourceFailure{kernels::ResourceError::kBounds,
                                                      "private backend metadata size overflows"});
    return bytes;
  }
  std::expected<kernels::ResourceInstance*, kernels::ResourceFailure> MakeResources(
      kernels::ResourceOrigin origin, kernels::ResourceWorkspace region) const override {
    if (!source.launch_ || origin.parent_launch() != source.launch_)
      return std::unexpected(kernels::ResourceFailure{
          kernels::ResourceError::kOwnership,
          "private resources do not retain this producer's actual parent launch"});
    auto context = LaunchContext::CreatePrivate(source.launch_->context(),
                                                {region.base, base::Bytes(region.bytes)});
    if (!context)
      return std::unexpected(kernels::ResourceFailure{context.error().error == KernelError::kUnknown
                                                          ? kernels::ResourceError::kFault
                                                          : kernels::ResourceError::kProvider,
                                                      context.error().detail});
    return new GgmlResources(std::move(origin), source, std::move(*context),
                             source.launch_->selected());
  }
};

std::expected<void, std::string> GgmlBackend::FundConstruction(
    std::function<bool(std::uint64_t)> charge, std::function<void(std::uint64_t)> release) {
  if (construction_funder_ || construction_started_ || launch_ || !charge || !release)
    return std::unexpected("the backend needs one complete construction funder before use");
  constexpr std::uint64_t bytes = sizeof(ConstructionFunder) + (std::uint64_t{2} * 64);
  if (!charge(bytes)) return std::unexpected("backend construction funder metadata was not funded");
  construction_funder_ = std::shared_ptr<const ConstructionFunder>(
      new ConstructionFunder{std::move(charge), std::move(release)}, [](ConstructionFunder* owner) {
        auto refund = std::move(owner->release);
        delete owner;
        refund(bytes);
      });
  // Declarations may precede construction funding (the image path). Export
  // the same paid token without changing any numerical/device declaration.
  if (declaration_) declaration_->table.construction_funder = construction_funder_;
  return {};
}

std::expected<void, std::string> GgmlBackend::Declare(
    std::span<const execution::TunedShape> tuning, std::uint64_t workspace,
    const std::function<bool(std::uint64_t)>& charge,
    const std::function<void(std::uint64_t)>& release) {
  if (declaration_ || launch_ || cublas_ ||
      (options_.selected && !options_.selected->ExecutionIdentity()) || !charge || !release ||
      workspace == 0 || workspace % 256 != 0)
    return std::unexpected("the backend cannot declare this configuration");
  // Count/copy admission includes both the owned view and the adapter vector.
  // The input vector itself belongs to the caller and is already funded.
  // Refuse excessive input metadata before the temporary vector allocation.
  std::uint64_t temporary = 0;
  if (__builtin_mul_overflow(static_cast<std::uint64_t>(tuning.size() + facts_.tuned.size()),
                             sizeof(execution::TunedShape), &temporary) ||
      __builtin_add_overflow(temporary, std::uint64_t{512}, &temporary))
    return std::unexpected("the tuning input metadata was not funded");
  for (const auto& name : facts_.preferred) {
    std::uint64_t bytes = sizeof(std::string) + 64;
    if (__builtin_add_overflow(bytes, static_cast<std::uint64_t>(name.size() + 1), &bytes) ||
        __builtin_add_overflow(temporary, bytes, &temporary))
      return std::unexpected("preferred source metadata overflows");
  }
  if (!charge(temporary)) return std::unexpected("the preferred/tuning metadata was not funded");
  // Guards precede the allocations they fund, so every refusal destroys the
  // copied facts before releasing capacity. The retained charge transfers to
  // the shared owner's deleter, which refunds only after complete destruction.
  struct Charge {
    const std::function<void(std::uint64_t)>& refund;
    std::uint64_t bytes;
    Charge(const std::function<void(std::uint64_t)>& r, std::uint64_t b) : refund(r), bytes(b) {}
    Charge(const Charge&) = delete;
    Charge& operator=(const Charge&) = delete;
    Charge(Charge&&) = delete;
    Charge& operator=(Charge&&) = delete;
    ~Charge() {
      if (bytes != 0) refund(bytes);
    }
  } temporary_charge{release, temporary};
  planner::DeviceFacts requested{.device_class = facts_.device_class,
                                 .arch = facts_.arch,
                                 .features = facts_.features,
                                 .device_model = facts_.device_model,
                                 .multiprocessors = facts_.multiprocessors,
                                 .regs_per_sm = facts_.regs_per_sm,
                                 .shared_mem_per_sm = facts_.shared_mem_per_sm,
                                 .shared_mem_per_block_optin = facts_.shared_mem_per_block_optin,
                                 .max_threads_per_sm = facts_.max_threads_per_sm,
                                 .max_blocks_per_sm = facts_.max_blocks_per_sm,
                                 .l2_cache_bytes = facts_.l2_cache_bytes,
                                 .peak_bw_gbps = facts_.peak_bw_gbps,
                                 .peak_bf16_tops = facts_.peak_bf16_tops,
                                 .peak_fp8_tops = facts_.peak_fp8_tops,
                                 .peak_int8_tops = facts_.peak_int8_tops,
                                 .peak_fp4_tops = facts_.peak_fp4_tops,
                                 .preferred = facts_.preferred};
  requested.tuned = facts_.tuned;
  for (const auto& fact : tuning)
    if (!std::ranges::contains(requested.tuned, fact)) requested.tuned.push_back(fact);
  auto bound = planner::OwnedDeviceFacts::Bound(requested);
  if (!bound) return std::unexpected(bound.error());
  std::uint64_t bytes = 0;
  if (__builtin_add_overflow(*bound, sizeof(Declaration) + 512, &bytes) ||
      __builtin_add_overflow(bytes, temporary, &bytes) || !charge(bytes))
    return std::unexpected("the owned backend metadata was not funded");
  Charge retained_charge{release, bytes};
  auto owned = planner::OwnedDeviceFacts::Create(requested, *bound);
  if (!owned) return std::unexpected(owned.error());
  for (const auto& tune : owned->facts().tuned) {
    if (!registry_->Find(tune.implementation))
      return std::unexpected("the tuning names an implementation outside this backend");
  }
  auto declared = std::shared_ptr<Declaration>(
      new Declaration(*this, std::move(*owned), workspace, charge, release),
      [release, bytes](Declaration* value) {
        delete value;
        release(bytes);
      });
  retained_charge.bytes = 0;
  declared->selected = options_.selected ? options_.selected->ExecutionIdentity() : std::nullopt;
  declared->selected_persistent = options_.selected ? options_.selected->persistent_bytes() : 0;
  declared->table = PlainBackend();
  declared->table.device = declared->facts.facts();
  declaration_ = std::move(declared);
  return {};
}

std::expected<void, std::string> GgmlBackend::PrepareDeclaration() {
  if (!declaration_) return {};
  if (!cublas_ || cublas_->device() != device_ || cublas_->stream() != stream_ ||
      cublas_->workspace().size.value() != declaration_->workspace)
    return std::unexpected("the declared cuBLAS workspace/device/stream differs");
  auto actual = cublas_->ConfigurationIdentity();
  if (!actual) return std::unexpected(actual.error().detail);
  base::Sha256 recipe;
  base::Sha256 build;
  base::Sha256 selection;
  recipe.Update("llmp-ggml-declared-recipe-v1");
  build.Update("llmp-ggml-qualified-build-v1");
  selection.Update("llmp-ggml-declared-selection-v2");
  selection.Update(std::format("lanes:{};", options_.lanes.count));
  selection.Update(std::as_bytes(std::span(registry_->RankDigest())));
  for (std::size_t i = 0; i < registry_->size(); ++i) {
    recipe.Update(std::as_bytes(std::span(registry_->identity(i))));
  }
  // The qualified registry declarations carry effective SDK/target/images,
  // source/module revisions and arithmetic build recipes. Server kept records
  // also retain the executable's existing build/stamp identity.
  for (std::size_t i = 0; i < registry_->size(); ++i) {
    const auto& implementation = registry_->at(i);
    for (const auto text :
         std::array<std::string_view, 2>{implementation.build, implementation.revision}) {
      build.Update(std::format("{}:", text.size()));
      build.Update(text);
    }
  }
  if (options_.selected) {
    const auto identity = options_.selected->ExecutionIdentity();
    if (!identity || identity != declaration_->selected ||
        options_.selected->persistent_bytes() != declaration_->selected_persistent)
      return std::unexpected("selected adapter identity changed after declaration");
    recipe.Update(std::as_bytes(std::span(*identity)));
    selection.Update(std::as_bytes(std::span(*identity)));
    selection.Update(std::format("selected-persistent:{}", options_.selected->persistent_bytes()));
  }
  for (const auto& name : facts_.preferred) {
    selection.Update(std::format("preferred:{}:", name.size()));
    selection.Update(name);
  }
  const auto& effective = declaration_->facts.facts();
  for (const auto text :
       {std::string_view(effective.device_class), std::string_view(effective.device_model)}) {
    selection.Update(std::format("fact:{}:", text.size()));
    selection.Update(text);
  }
  selection.Update(std::format("SMs:{};", effective.multiprocessors));
  for (const auto& tune : effective.tuned) {
    selection.Update(std::format("tune:{}:", tune.implementation.size()));
    selection.Update(tune.implementation);
    selection.Update(std::format(
        ":{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{};", tune.rows, tune.k, tune.n,
        tune.output_encoding ? static_cast<int>(*tune.output_encoding) : -1, tune.weight_bits,
        tune.all_rows, tune.weight_codebook ? static_cast<int>(*tune.weight_codebook) : -1,
        tune.weight_encoding ? static_cast<int>(*tune.weight_encoding) : -1,
        tune.measured_winner ? 1 : 0, tune.op ? static_cast<int>(tune.op->op) : -1,
        tune.op ? static_cast<int>(tune.op->fused) : -1, tune.heads, tune.kv_heads, tune.kv_len,
        tune.experts, tune.active_experts, tune.glu_kind ? static_cast<int>(*tune.glu_kind) : -1));
  }
  selection.Update(std::as_bytes(std::span(*actual)));
  selection.Update(std::format("{}:{}:{}:{}:{}:{}", facts_.arch, facts_.features,
                               options_.lower.device_masks, options_.lower.frozen_host_masks,
                               options_.lower.index_scratch_limit, declaration_->workspace));
  execution::BackendDeclaration value{
      .recipe = recipe.Finish(), .build = build.Finish(), .selection = selection.Finish()};
  if (declaration_->sealed && *declaration_->sealed != value)
    return std::unexpected("the backend configuration changed after it was sealed");
  declaration_->sealed = value;
  return {};
}

GgmlBackend::GgmlBackend(int device, providers::DeviceExecution& execution,
                         providers::StreamId stream, CublasHandle* cublas,
                         GgmlBackendOptions options)
    : device_(device),
      execution_(execution),
      stream_(stream),
      cublas_(cublas),
      options_(std::move(options)) {}

GgmlBackend::~GgmlBackend() = default;

std::expected<std::unique_ptr<GgmlBackend>, std::string> GgmlBackend::Create(
    int device, providers::DeviceExecution& execution, providers::StreamId stream,
    CublasHandle* cublas, GgmlBackendOptions options) {
  const auto lanes = options.lanes;
  if (lanes.count > kMaxLanes) return std::unexpected("the backend supports at most four lanes");
  std::unique_ptr<GgmlBackend> backend(new GgmlBackend(device, execution, stream, cublas, options));
  if (options.lower.selected_source && options.lower.selected_source != options.selected.get())
    return std::unexpected("the selected lowering and owned source differ");
  // The caller's source (preferred), then the registered kernel set's.
  auto composed = kernels::ComposeSelectedSources(device, std::move(options.selected));
  if (!composed) return std::unexpected(composed.error());
  std::vector<std::string> preferred = std::move(composed->preferred);
  options.selected = std::move(composed->source);
  options.lower.selected_source = options.selected.get();
  backend->options_ = options;
  auto implementations = Implementations();
  if (options.selected) {
    if (options.lower.selected_source && options.lower.selected_source != options.selected.get())
      return std::unexpected("the selected lowering and owned source differ");
    backend->options_.lower.selected_source = options.selected.get();
    auto extra = options.selected->Implementations();
    for (auto& implementation : extra) implementations.push_back(std::move(implementation));
  } else if (options.lower.selected_source) {
    return std::unexpected("a backend must own its selected source");
  }
  auto registry = execution::Registry::Create(std::move(implementations), MeasuredRanks());
  if (!registry) return std::unexpected(registry.error().detail);
  backend->registry_ = std::make_unique<execution::Registry>(std::move(*registry));
  auto measuring =
      LaunchContext::Create(device, execution, stream, {.base = 0, .size = base::Bytes(0)}, cublas);
  if (!measuring) return std::unexpected(measuring.error().detail);
  backend->measuring_ = std::move(*measuring);
  const auto facts = providers::QueryDeviceFacts(device);
  if (!facts) return std::unexpected(std::format("the device's facts: {}", facts.error().text()));
  // The provider's architecture is GGML's compute capability (1210 on the
  // GB10); the planner's is CUDA's major · 10 + minor.
  const std::uint32_t arch = facts->architecture / 10;
  std::uint32_t features = 0;
  if (facts->f16_mma) features |= execution::kF16Mma;
  if (facts->bf16_mma) features |= execution::kBf16Mma;
  if (facts->int8_mma) features |= execution::kInt8Mma;
  if (facts->fp8_mma) features |= execution::kHwFp8;
  if (facts->fp4_mma) features |= execution::kHwFp4;
  if (facts->block_scaled_mma) features |= execution::kBlockScaledMma;
  if (facts->clusters) features |= execution::kClusters;
  if (facts->pdl) features |= execution::kPdl;
  if (facts->tma) features |= execution::kTma;
  if (facts->dp4a) features |= execution::kDp4a;
  backend->facts_ = {
      .device_class = std::format("sm_{}", arch),
      .arch = arch,
      .features = features,
      .device_model = facts->name.data(),
      .multiprocessors = static_cast<std::uint32_t>(facts->multiprocessors),
      .regs_per_sm = facts->regs_per_sm > 0 ? static_cast<std::uint32_t>(facts->regs_per_sm) : 0U,
      .shared_mem_per_sm =
          facts->shared_mem_per_sm > 0 ? static_cast<std::uint32_t>(facts->shared_mem_per_sm) : 0U,
      .shared_mem_per_block_optin =
          facts->shared_mem_per_block_optin > 0
              ? static_cast<std::uint32_t>(facts->shared_mem_per_block_optin)
              : 0U,
      .max_threads_per_sm = facts->max_threads_per_sm > 0
                                ? static_cast<std::uint32_t>(facts->max_threads_per_sm)
                                : 0U,
      .max_blocks_per_sm =
          facts->max_blocks_per_sm > 0 ? static_cast<std::uint32_t>(facts->max_blocks_per_sm) : 0U,
      .l2_cache_bytes = facts->l2_cache_bytes,
      .peak_bw_gbps = facts->peak_bw_gbps,
      .peak_bf16_tops = facts->peak_tops.bf16,
      .peak_fp8_tops = facts->peak_tops.fp8,
      .peak_int8_tops = facts->peak_tops.int8,
      .peak_fp4_tops = facts->peak_tops.fp4,
  };
  if (options.selected) backend->facts_.tuned = options.selected->Tuning(arch);
  backend->facts_.preferred = std::move(preferred);
  return backend;
}

kernels::StepBackend GgmlBackend::Backend() {
  construction_started_ = true;
  if (!declaration_) return PlainBackend();
  // The owner supplies the table by const reference. In particular, returning
  // its token does not allocate another uncharged tuning/name vector.
  return {.owner = declaration_};
}

kernels::StepBackend GgmlBackend::PlainBackend() {
  // A plan names a group's member but the lowering may resolve it to
  // another, so a member of a group with a cuBLAS member stays on the
  // stream too.
  return {.registry = registry_.get(),
          .device = facts_,
          .lanes = options_.lanes,
          .on_stream =
              [this](std::string_view implementation) {
                // Non-lane-safe selected native calls (cuBLAS / GEMM / routed)
                // stay on the main stream; lane-safe decode calls may run on
                // concurrent lanes with per-lane workspace slices.
                if (IsCollective(implementation)) return true;
                if (options_.selected && options_.selected->Owns(implementation)) {
                  return !options_.selected->LaneSafe(implementation);
                }
                const execution::Capability* c = CapabilityOf(implementation);
                return UsesCublas(implementation) ||
                       (c != nullptr && c->group == CapabilityOf("ggml.mul_mat.cublas")->group);
              },
          .written = &WrittenBytes,
          .within = &WithinRoot,
          .lower = [this](const kernels::LowerInput& input) { return Lower(input); },
          .construction_funder = construction_funder_};
}

std::expected<void, std::string> GgmlBackend::LendCublas(CublasHandle* cublas) {
  construction_started_ = true;
  if (launch_ != nullptr) return std::unexpected("the backend's launch was made already");
  CublasHandle* previous = cublas_;
  if (auto lent = measuring_->LendCublas(cublas); !lent)
    return std::unexpected(lent.error().detail);
  cublas_ = cublas;
  if (auto ready = PrepareDeclaration(); !ready) {
    cublas_ = previous;
    const auto restored = measuring_->LendCublas(previous);
    base::Check(restored.has_value(), "an idle descriptor context restores its library loan");
    return ready;
  }
  return {};
}

void GgmlBackend::LaunchReleased() {
  launch_ = nullptr;
  // The caller has fenced and drops its handle next. Do not leave a required
  // declaration apparently ready through a borrowed pointer after teardown.
  const auto released = measuring_->LendCublas(nullptr);
  base::Check(released.has_value(), "an idle descriptor context releases its library loan");
  cublas_ = nullptr;
}

std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> GgmlBackend::Launch(
    LaunchContext::Workspace pool, SelectedWorkspace persistent) {
  construction_started_ = true;
  if (launch_ != nullptr) return std::unexpected("the backend's launch was made already");
  if (launch_generation_ == std::numeric_limits<std::uint64_t>::max())
    return std::unexpected("the backend launch generation is exhausted");
  std::unique_ptr<SelectedLaunch> selected;
  if (options_.selected) {
    const auto bytes = persistent_bytes();
    if (bytes % 256 != 0 || (bytes && (!persistent.base || persistent.base % 256 != 0)) ||
        bytes > persistent.bytes || persistent.base + persistent.bytes < persistent.base ||
        pool.base + pool.size.value() < pool.base ||
        (bytes && persistent.base < pool.base + pool.size.value() &&
         pool.base < persistent.base + bytes))
      return std::unexpected("selected-source state needs distinct owned persistent backing");
    auto made =
        options_.selected->LaunchWithBlas(device_, execution_, stream_, {persistent.base, bytes},
                                          cublas_ != nullptr ? cublas_->native() : nullptr);
    if (!made) return std::unexpected(made.error().detail);
    selected = std::move(*made);
    if (!selected || selected->owner() != options_.selected.get())
      return std::unexpected("selected launch belongs to another source");
  }
  auto context = LaunchContext::Create(device_, execution_, stream_, pool, cublas_);
  if (!context) return std::unexpected(context.error().detail);
  if (options_.lanes.count != 0) {
    if (lane_scratch_ == 0) return std::unexpected("the backend's lanes were not sized");
    auto configured = (*context)->ConfigureLanes(options_.lanes.count, base::Bytes(lane_scratch_));
    if (!configured) return std::unexpected(configured.error().detail);
    if (selected) {
      std::vector<providers::NativeStream> lane_streams;
      lane_streams.reserve(options_.lanes.count);
      for (std::uint32_t l = 1; l <= options_.lanes.count; ++l) {
        lane_streams.push_back(providers::NativeStream{(*context)->StreamOf(l)});
      }
      selected->SetLaneStreams(lane_streams);
    }
  }
  if (declaration_) {
    if (auto ready = declaration_->Ready(); !ready) return std::unexpected(ready.error());
  }
  auto launch =
      std::make_unique<GgmlStepLaunch>(std::move(*context), std::move(selected), declaration_,
                                       &launch_, &launch_generation_, launch_generation_ + 1);
  ++launch_generation_;
  launch_ = launch.get();
  return launch;
}

std::expected<std::uint64_t, std::string> GgmlBackend::SizeLanes(std::uint64_t per_lane) {
  if (launch_ != nullptr) return std::unexpected("the backend's launch was made already");
  if (options_.lanes.count == 0) return 0;
  // At least one 256-byte slice a lane: a lane's pool is never empty.
  const std::uint64_t each = std::max<std::uint64_t>((per_lane / 256) + (per_lane % 256 != 0), 1);
  if (each > UINT64_MAX / 256 / options_.lanes.count)
    return std::unexpected("the lanes' scratch overflows");
  lane_scratch_ = each * 256;
  return lane_pool_reserve();
}

std::expected<std::unique_ptr<kernels::StepProgram>, std::string> GgmlBackend::Lower(
    const kernels::LowerInput& input) const {
  return LowerFor(input, &launch_, &launch_generation_);
}

std::expected<std::unique_ptr<kernels::StepProgram>, std::string> GgmlBackend::LowerFor(
    const kernels::LowerInput& input, const GgmlStepLaunch* const* launch,
    const std::uint64_t* generation, bool /*private_resources*/) const {
  if (!construction_funder_)
    return std::unexpected("native GGML construction requires a paid backend funder");
  auto inventory = LowerConstructionOf(input);
  if (!inventory) return std::unexpected(inventory.error().detail);
  if (declaration_) {
    if (auto ready = declaration_->Ready(); !ready) return std::unexpected(ready.error());
  }
  // This guard precedes every native allocation (including its own shared
  // control). Declared before lowered/program so all refusal and abandoned
  // result paths destroy native storage before refunding the loan.
  if (!construction_funder_->charge(inventory->bytes))
    return std::unexpected("native GGML construction inventory was not funded");
  auto payment = std::make_shared<ConstructionPayment>();
  payment->funder = construction_funder_;
  payment->bytes = inventory->bytes;
  auto options = options_.lower;
  options.routed_funder = declaration_;
  auto lowered = LowerStep(input, *registry_, DeviceChoicesOf(*measuring_), options);
  if (!lowered) return std::unexpected(lowered.error().detail);
  if (std::ranges::any_of(lowered->plan.steps,
                          [&](const PlanStep& step) { return step.lane > options_.lanes.count; }))
    return std::unexpected("the step requires lanes outside its backend's execution domain");
  if (options_.lanes.count == 0) lowered->plan.regions.clear();
  auto scratch = PlanScratch(*measuring_, lowered->plan);
  if (!scratch) return std::unexpected(scratch.error().detail);
  std::uint64_t pool = *scratch;
  std::uint64_t private_pool = *scratch;
  std::uint64_t lane_scratch = 0;
  if (!lowered->plan.regions.empty()) {
    auto lane = PlanLaneScratch(*measuring_, lowered->plan, lowered->selected);
    if (!lane) return std::unexpected(lane.error().detail);
    // This work uses the lane slices carved from the launch pool's tail,
    // which the runner sizes from the widest need it measured (SizeLanes)
    // beside the ordinary scratch; charging it here too would fund the same
    // physical slices twice. Bind holds it against the launch's slices.
    lane_scratch = *lane;
  }
  for (const auto& selected : lowered->selected) {
    pool = std::max(pool, selected.call->scratch_bytes());
    private_pool = std::max(private_pool, selected.call->scratch_bytes());
  }
  // XM2c: room for the step-scoped buffers above the steps' pool scratch.
  auto scoped = ScopedOf(*measuring_, *lowered);
  if (!scoped) return std::unexpected(scoped.error().detail);
  if (scoped->buffers != 0) {
    const std::uint64_t scoped_end = ScopedBaseOf(*lowered, *scratch, lane_scratch) + scoped->bytes;
    pool = std::max(pool, scoped_end);
    private_pool = std::max(private_pool, scoped_end);
  }
  auto program = std::make_unique<GgmlStepProgram>(
      measuring_->native_stream(), launch, generation, *registry_, std::move(*lowered), pool,
      private_pool, options_.lanes, lane_scratch, declaration_);
  if (!program->HoldConstruction(payment))
    return std::unexpected("native construction payment could not follow its program");
  return program;
}

namespace {

class GgmlDeviceBackend final : public DeviceBackend {
 public:
  GgmlDeviceBackend(int device, providers::DeviceExecution& execution, providers::StreamId stream,
                    std::uint64_t library_workspace_bytes, std::unique_ptr<GgmlBackend> backend)
      : device_(device),
        execution_(execution),
        stream_(stream),
        library_workspace_bytes_(library_workspace_bytes),
        backend_(std::move(backend)) {}

  std::uint64_t library_workspace_bytes() const override { return library_workspace_bytes_; }
  std::uint64_t persistent_bytes() const override { return backend_->persistent_bytes(); }
  std::expected<std::uint64_t, std::string> SizeLanes(std::uint64_t per_lane) override {
    return backend_->SizeLanes(per_lane);
  }
  const execution::Registry& registry() const override { return backend_->registry(); }
  const planner::DeviceFacts& device() const override { return backend_->device(); }
  StepBackend Backend() override { return backend_->Backend(); }

  std::expected<void, std::string> FundConstruction(
      std::function<bool(std::uint64_t)> charge,
      std::function<void(std::uint64_t)> release) override {
    return backend_->FundConstruction(std::move(charge), std::move(release));
  }

  std::expected<void, std::string> Declare(std::span<const execution::TunedShape> tuning,
                                           std::function<bool(std::uint64_t)> charge,
                                           std::function<void(std::uint64_t)> release,
                                           DeclaredDefaults defaults) override {
    if (defaults.image_attention_head_dim == 0)
      return backend_->Declare(tuning, library_workspace_bytes_, charge, release);
    // The image attention's F32 tensor-core kernel, at every row count.
    std::vector<execution::TunedShape> declared(tuning.begin(), tuning.end());
    declared.push_back({.implementation = kAttentionF32,
                        .rows = 1,
                        .k = static_cast<std::uint32_t>(defaults.image_attention_head_dim),
                        .n = static_cast<std::uint32_t>(defaults.image_attention_head_dim),
                        .output_encoding = format::Encoding::kF32,
                        .all_rows = true});
    return backend_->Declare(declared, library_workspace_bytes_, charge, release);
  }

  std::expected<void, std::string> BindWorkspaces(std::span<const std::uint64_t> bases) override {
    if (bases.size() != 1U + static_cast<std::size_t>(persistent_bytes() != 0)) {
      return std::unexpected("the kernel workspaces are not mapped");
    }
    auto cublas =
        CublasHandle::Create(device_, execution_, stream_,
                             {.base = bases[0], .size = base::Bytes(library_workspace_bytes_)});
    if (!cublas) return std::unexpected(std::format("cuBLAS: {}", cublas.error().detail));
    // Lend the new handle before dropping the old one: a second bind without
    // a release keeps the backend's loan on a live handle, and a refused
    // loan leaves the old one lent and owned, and the old persistent
    // workspace selected.
    std::unique_ptr<CublasHandle> handle = std::move(*cublas);
    if (auto lent = backend_->LendCublas(handle.get()); !lent) return lent;
    cublas_ = std::move(handle);
    selected_state_ = {persistent_bytes() ? bases[1] : 0, persistent_bytes()};
    return {};
  }

  void ReleaseWorkspaces() override {
    backend_->LaunchReleased();
    selected_state_ = {};
    cublas_.reset();
  }

  std::expected<std::unique_ptr<StepLaunch>, std::string> Launch(providers::AddressRange pool,
                                                                 bool allow_lanes = true) override {
    auto made = backend_->Launch({.base = pool.base, .size = pool.size}, selected_state_);
    if (!made) return std::unexpected(made.error());
    if (!allow_lanes && static_cast<GgmlStepLaunch*>(made->get())->context().lanes() != 0) {
      return std::unexpected("an image launch has concurrent lanes");
    }
    return made;
  }

 private:
  std::optional<providers::NativeStream> MainStream() const override {
    auto s = execution_.Submission(stream_);
    if (!s) return {};
    return *s;
  }
  int device_;
  providers::DeviceExecution& execution_;
  providers::StreamId stream_;
  std::uint64_t library_workspace_bytes_;
  // Declared before the backend, so it is destroyed after it: the backend's
  // descriptor context borrows the handle until it is gone.
  std::unique_ptr<CublasHandle> cublas_;
  std::unique_ptr<GgmlBackend> backend_;
  SelectedWorkspace selected_state_{};
};

}  // namespace

std::expected<std::unique_ptr<DeviceBackend>, std::string> CreateDeviceBackend(
    int device, providers::DeviceExecution& execution, providers::StreamId stream,
    DeviceBackendOptions options) {
  const auto facts = providers::QueryDeviceFacts(device);
  if (!facts) return std::unexpected(std::format("the device's facts: {}", facts.error().text()));
  const std::uint64_t library_workspace_bytes =
      CublasHandle::UpstreamWorkspace(static_cast<int>(facts->architecture)).value();
  GgmlBackendOptions ggml_options{
      .lower = std::move(options.lower),
      .selected = std::move(options.selected),
      .lanes = options.lanes,
  };
  auto backend = GgmlBackend::Create(device, execution, stream, static_cast<CublasHandle*>(nullptr),
                                     std::move(ggml_options));
  if (!backend) return std::unexpected(backend.error());
  return std::make_unique<GgmlDeviceBackend>(device, execution, stream, library_workspace_bytes,
                                             std::move(*backend));
}

}  // namespace llmp::kernels::ggml
