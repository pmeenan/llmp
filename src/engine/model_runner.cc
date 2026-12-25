// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "engine/model_runner.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "artifact/external_table.h"
#include "base/check.h"
#include "base/trace.h"
#include "components/step.h"
#include "engine/copy_sink.h"
#include "engine/prefill_lookahead.h"
#include "engine/step_inputs.h"
#include "engine/step_transaction.h"
#include "engine/support.h"
#include "kernels/paging/paging.h"
#include "model/state_contract.h"
#include "providers/device_runtime.h"
#include "providers/storage.h"
#include "scheduler/scheduler.h"

namespace llmp::engine {

namespace {

namespace kn = llmp::kernels;
namespace pl = llmp::planner;
namespace sc = llmp::scheduler;
using support::Address;
using support::Error;
using support::Round;

std::unexpected<StepRefusal> Refused(std::string what, bool clean = true,
                                     std::optional<std::uint32_t> slot = std::nullopt,
                                     bool state_refused = false) {
  return std::unexpected(StepRefusal{
      .what = std::move(what), .clean = clean, .slot = slot, .state_refused = state_refused});
}

}  // namespace

Status CheckRowTableSource(const RunnerConfig::RowTable& table, std::uint32_t version,
                           std::span<const artifact::Resource> resources) {
  if (table.resource >= resources.size()) return Error("a row table's resource");
  const auto& resource = resources[table.resource];
  if (version != 1 || !table.source_parts.empty() || !resource.format ||
      *resource.format != table.format || resource.part != table.part)
    return Error("a row table's format or part differs from its source resource");
  return {};
}

SlotLifecycleOptions ModelRunner::LifecycleOptions(ModelRunner* self,
                                                   SlotLifecycleOptions options) {
  // A moved place or a recovery drops every plan and recording (they name
  // the old places), then whatever the caller does beside.
  options.drop_plans = [self, also = std::move(options.drop_plans)] {
    self->DropPlans();
    if (also) also();
  };
  // Logical replacement invalidates carried features; an ordinary spill
  // preserves them in runtime memory for the drafter's next step.
  // A slot's state moved to another region (R3e2): its plans bind the old
  // addresses.
  options.region_moving = [self, also = std::move(options.region_moving)](std::uint32_t slot) {
    if (auto ready = self->PrepareMoveOf(slot); !ready) return ready;
    return also ? also(slot) : Status{};
  };
  options.region_moved = [self, also = std::move(options.region_moved)](std::uint32_t slot) {
    self->RebindPlansOf(slot);
    if (also) also(slot);
  };
  options.content_changed = [self, also = std::move(options.content_changed)](std::uint32_t slot) {
    if (self->pipelined_) {
      (void)self->DrainPipelined(/*discard_if_ran=*/false);
    }
    self->ForgetCarry(slot);
    for (std::size_t stage = 0; stage < self->slots_.stages(); ++stage) {
      const std::size_t at = (std::size_t{slot} * self->slots_.stages()) + stage;
      self->tap_rows_[at] = self->previous_tap_rows_[at] = {};
    }
    if (also) also(slot);
  };
  options.before_content_change = [self, also = std::move(options.before_content_change)](
                                      std::uint32_t slot, bool preserve_state) -> Status {
    if (self->pipelined_) {
      if (auto drained = self->DrainPipelined(/*discard_if_ran=*/false); !drained) {
        return drained;
      }
    }
    if (preserve_state && self->completed_pipelined_) {
      const bool touches_slot =
          slot == std::numeric_limits<std::uint32_t>::max() ||
          std::ranges::any_of(self->completed_pipelined_->shape.segments,
                              [slot](const pl::Segment& s) { return s.slot == slot; });
      if (touches_slot) {
        if (!self->closing_ && !self->released_) {
          self->DiscardPipelinedShape(self->completed_pipelined_->shape);
        }
        self->completed_pipelined_.reset();
      }
    }
    if (also) {
      if (auto ok = also(slot, preserve_state); !ok) return ok;
    }
    return {};
  };
  return options;
}

ModelRunner::ModelRunner(PagedNode& node, RunnerConfig config, std::unique_ptr<StepSource> source,
                         int owner, std::uint32_t stream)
    : node_(node),
      config_(std::move(config)),
      source_(std::move(source)),
      owner_(owner),
      stream_(stream),
      slots_(node, LifecycleOptions(this, std::move(config_.slots)), owner, stream),
      memory_(node, owner, stream),
      programs_(node, owner, config_.graphs),
      share_plans_(config_.share_plans) {
  programs_.runs().SetRecordingObserver(config_.recording_observer);
  plans_.set_before_charge_refuse([this] {
    if (retired_graphs_.empty()) return false;
    DrainRetiredGraphs(/*only_while_pending=*/false);
    return true;
  });
  for (std::size_t stage = 0; stage < slots_.stages(); ++stage) {
    frozen_.push_back(stage != 0 && model::ReadsFrozen(slots_.layout(stage)));
  }
  carry_rows_.assign(std::size_t{slots_.slots()} * slots_.stages(), 0);
  tap_rows_.resize(carry_rows_.size());
  previous_tap_rows_.resize(carry_rows_.size());
}

ModelRunner::~ModelRunner() { DrainRetiredGraphs(/*only_while_pending=*/false); }

std::expected<std::unique_ptr<ModelRunner>, std::string> ModelRunner::Create(
    PagedNode& node, RunnerConfig config, std::unique_ptr<StepSource> source, int owner,
    std::uint32_t stream) {
  if (source == nullptr) return Error("a model runner needs a step source");
  if (!config.launch) return Error("a model runner needs a launch");
  if (config.setup_shapes.empty()) return Error("a model runner measures at least one shape");
  if (config.weights.size() > config.slots.stages.size()) {
    return Error("weights name more stages than the slots hold");
  }
  for (const StageWeights& w : config.weights) {
    if (w.weights == nullptr || !w.weights->opened())
      return Error("a stage's weights are not open");
  }
  // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): the constructor is private
  return std::unique_ptr<ModelRunner>(
      new ModelRunner(node, std::move(config), std::move(source), owner, stream));
}

std::vector<catalog::ExtentId> ModelRunner::weight_extents() const {
  std::vector<catalog::ExtentId> out;
  for (const StageWeights& w : config_.weights) {
    out.insert(out.end(), w.weights->extents().begin(), w.weights->extents().end());
  }
  return out;
}

std::uint64_t ModelRunner::weight_read_bytes() const {
  std::uint64_t bytes = 0;
  for (const StageWeights& w : config_.weights) bytes += w.weights->read_bytes();
  return bytes;
}

std::vector<catalog::ExtentId> ModelRunner::managed_extents() const {
  auto result = weight_extents();
  for (const auto& extents : {slots_.state(), slots_.kept_state(), slots_.detached_state()}) {
    result.insert(result.end(), extents.begin(), extents.end());
  }
  return result;
}

// ------------------------------------------------------------------ its life

std::expected<void, std::string> ModelRunner::CheckShape(const pl::StepShape& shape) const {
  if (auto identity = source_->ExecutionIdentity(); !identity) return Error(identity.error());
  if (auto qualified = source_->CheckExecutionShape(shape); !qualified) return qualified;
  if (shape.segments.empty()) return Error("a step has no segments");
  if (shape.stage >= slots_.stages()) return Error("a step names no stage");
  if (shape.read_align == 0 || shape.read_align % 256 != 0) {
    return Error("a step's read alignment is not a multiple of 256");
  }
  const std::uint32_t context = slots_.layout(shape.stage).context;
  // A chunk's per-row cells (a stream, a tap) hold one chunk bound of rows:
  // a segment wider than the bound of a stage the step writes them in
  // would write past them (its own stage, and on the target each drafter's
  // taps).
  std::uint32_t row_bound = ~std::uint32_t{0};
  for (std::size_t stage = 0; stage < slots_.stages(); ++stage) {
    const model::StateLayoutDerived& layout = slots_.layout(stage);
    const bool per_row = std::ranges::any_of(layout.items, [&](const auto& item) {
      return item.contract.cells == model::CellRule::kPerRow &&
             (stage == shape.stage || (shape.stage == 0 && item.contract.target_writes));
    });
    if (per_row) row_bound = std::min(row_bound, layout.max_rows);
  }
  bool any_origin = false;
  bool any_primary = false;
  for (std::size_t i = 0; i < shape.segments.size(); ++i) {
    const pl::Segment& s = shape.segments[i];
    if (s.origin_phase &&
        (shape.stage != 0 || shape.phase != planner::Phase::kPrefill || shape.row_invariant ||
         ((*s.origin_phase != planner::Phase::kDecode || s.rows != 1) &&
          (*s.origin_phase != planner::Phase::kVerify || s.outputs != s.rows || !s.want_head))))
      return Error("mixed causal origin requires an ordinary target decode or verify segment");
    any_origin = any_origin || s.origin_phase.has_value();
    any_primary = any_primary || !s.origin_phase.has_value();
    if (s.slot >= slots_.slots()) return Error(std::format("a step names slot {}", s.slot));
    if (i > 0 && s.slot <= shape.segments[i - 1].slot) {
      return Error("a step's segments are not in ascending, distinct slots");
    }
    if (s.rows == 0 || s.past > context || s.rows > context - s.past) {
      return Error(std::format("slot {}'s rows are outside its context", s.slot));
    }
    if (s.rows > row_bound) {
      return Error(std::format("slot {}'s {} rows pass the {} its per-row state holds", s.slot,
                               s.rows, row_bound));
    }
    if (s.packed &&
        (shape.stage != 0 || shape.phase != pl::Phase::kPrefill || s.past != 0 || s.greedy ||
         s.embeds || s.spans || s.origin_phase || !slots_.layout(shape.stage).items.empty())) {
      return Error(std::format(
          "slot {}'s packed sequences require a stateless target prefill segment", s.slot));
    }
    if (s.decision &&
        (shape.stage != 0 || shape.phase != pl::Phase::kPrefill || s.greedy || s.sampled ||
         s.hidden || s.hidden_logits || s.embeds || s.spans || s.packed || s.origin_phase)) {
      return Error(std::format("slot {}'s decision segment requires a plain target prefill segment",
                               s.slot));
    }
    // A stage that reads frozen reads the cells before its rows only.
    const std::uint64_t covers = Frozen(shape.stage) ? s.past : std::uint64_t{s.past} + s.rows;
    if (s.read_cells < covers || s.read_cells > context) {
      return Error(std::format("slot {}'s reads do not cover its rows", s.slot));
    }
    // A target's output rows each write a drafter's tap cell: no more of
    // them than the tap's ring holds (two rows would share a cell).
    if (shape.stage == 0 && s.outputs != 0) {
      for (std::size_t stage = 1; stage < slots_.stages(); ++stage) {
        const auto* tap = model::FeatureTap(slots_.layout(stage));
        if (tap != nullptr && s.outputs > tap->cells) {
          return Error(std::format("slot {}'s {} outputs pass stage {}'s feature tap of {} cells",
                                   s.slot, s.outputs, stage, tap->cells));
        }
      }
    }
    if (s.outputs > s.rows || (!s.want_head && s.outputs != 0)) {
      return Error(std::format("slot {}'s outputs exceed its rows", s.slot));
    }
    if ((s.hidden && (s.greedy || !s.want_head || s.origin_phase || shape.stage != 0)) ||
        (s.hidden_logits && !s.hidden)) {
      return Error(std::format("slot {}'s hidden rows are a target prompt's final norm", s.slot));
    }
    if (s.sampled &&
        (!s.greedy || s.origin_phase ||
         (shape.stage == 0
              ? ((shape.phase != pl::Phase::kDecode || s.outputs != 1 || s.rows != 1) &&
                 ((shape.phase != pl::Phase::kScore && shape.phase != pl::Phase::kVerify) ||
                  s.outputs != s.rows))
              : (shape.phase != pl::Phase::kDraft || s.outputs == 0 || s.outputs > s.rows)))) {
      return Error(std::format(
          "slot {}'s sampled rows are a target's plain decode row, scored prompt rows, verify "
          "rows, or a drafter's draft rows",
          s.slot));
    }
    // D-092: a row-invariant step (an exact verify) reads what each owner
    // reads alone, never its peers' alignment or cells.
    if (shape.row_invariant && (shape.read_align != slots_.read_align(shape.stage) ||
                                s.read_cells != LoneRead(shape.stage, s.past, s.rows))) {
      return Error(std::format("slot {}'s row-invariant reads follow its peers", s.slot));
    }
    // And each verify row reads the cells its one-row decode step reads
    // (attention runs per row over the segment's cells): the rows share one
    // read class (the verify is shortened before it crosses one).
    if (shape.row_invariant && shape.phase == planner::Phase::kVerify && s.rows > 1 &&
        (LoneRead(shape.stage, s.past, 1) != s.read_cells ||
         model::ChunkReadClass(slots_.layout(shape.stage), s.past, 1, shape.read_align) !=
             model::ChunkReadClass(slots_.layout(shape.stage), s.past, s.rows, shape.read_align))) {
      return Error(std::format("slot {}'s row-invariant verify crosses a read class", s.slot));
    }
  }
  if (any_origin && !any_primary) {
    const bool any_verify = std::ranges::any_of(shape.segments, [](const planner::Segment& s) {
      return s.origin_phase == planner::Phase::kVerify;
    });
    return Error(any_verify ? "a step with only origin-phase segments must use its own phase"
                            : "a step with only decode segments must use the decode phase");
  }
  return {};
}

std::uint32_t ModelRunner::LoneRead(std::size_t stage, std::uint32_t past,
                                    std::uint32_t rows) const {
  const std::uint64_t end = Frozen(stage) ? past : std::uint64_t{past} + rows;
  return execution::ReadCellsFor(end, slots_.read_align(stage), slots_.read_buckets(),
                                 slots_.context(stage));
}

bool ModelRunner::Verifies(std::uint32_t slot, std::size_t stage) const {
  if (stage == 0 || commits_.at((std::size_t{slot} * slots_.stages()) + stage)) return true;
  return std::ranges::any_of(slots_.layout(stage).items,
                             [](const auto& item) { return item.contract.target_writes; });
}

std::expected<pl::PlanKey, std::string> ModelRunner::KeyOf(const pl::StepShape& shape) const {
  pl::PlanKey key;
  if (auto filled = FillKey(shape, key); !filled) return Error(filled.error());
  return key;
}

void ModelRunner::NormalizeKeyShape(const pl::StepShape& shape, pl::StepShape& into) const {
  into.stage = shape.stage;
  into.phase = shape.phase;
  into.row_invariant = shape.row_invariant;
  into.read_align = shape.read_align;
  into.segments.assign(shape.segments.begin(), shape.segments.end());
  if (shape.stage < slots_.stages()) {
    if (const auto bound = model::ReadCellsBound(slots_.layout(shape.stage))) {
      into.read_align = 0;
      for (auto& seg : into.segments) {
        seg.read_cells =
            static_cast<decltype(seg.read_cells)>(std::min<std::uint64_t>(seg.read_cells, *bound));
      }
    }
  }
}

Status ModelRunner::FillKey(const pl::StepShape& shape, pl::PlanKey& key,
                            bool fixed_capacity) const {
  if (fixed_capacity && shape.segments.size() > key.shape.segments.capacity())
    return Error("shape exceeds paid key segment storage");
  key.spec = key_base_.spec;
  key.patterns = key_base_.patterns;
  key.policy = key_base_.policy;
  key.registry = key_base_.registry;
  key.backend = key_base_.backend;
  key.capturable = key_base_.capturable;
  key.partition = key_base_.partition;
  NormalizeKeyShape(shape, key.shape);
  auto count = source_->CountShapeParameters(key.shape);
  if (!count) return Error("shape parameter count overflow");
  if (fixed_capacity && *count > key.parameters.capacity())
    return Error("shape exceeds paid key parameter storage");
  key.parameters.resize(*count);
  if (!source_->FillShapeParameters(key.shape, key.parameters))
    return Error("shape parameter emitter changed between count and fill");
  return {};
}

Status ModelRunner::CheckRoutedWeightBindings(std::span<const kn::RoutedWeight> reads) const {
  const auto addresses = AddressesFor(config_.setup_shapes.front(), true);
  for (const auto& w : reads) {
    if (w.ref.stage >= config_.weights.size()) return Error("foreign routed weight stage");
    const auto& weights = *config_.weights[w.ref.stage].weights;
    const auto& artifact = weights.artifact();
    for (const auto& [name, role] : w.parts) {
      if (w.ref.expert_array) {
        auto matrix = w.format;
        if (matrix.shape.rank != 3) return Error("expert source rank changed");
        matrix.shape.rank = 2;
        matrix.shape.ne[2] = 1;
        const auto array = artifact.FindExpertArray(name);
        const auto part =
            addresses.expert_part ? addresses.expert_part(w.ref.stage, name) : std::nullopt;
        if (!array || !part || part->format != matrix || part->role != role ||
            artifact.expert_arrays()[*array].count != w.format.shape.ne[2])
          return Error("actual expert binding differs from its source inventory");
        const auto callback = addresses.weight(w.ref, role);
        if (callback != 0 && callback != part->address)
          return Error("expert callback aliases a different source part");
      } else {
        const auto resource = artifact.FindResource(name);
        if (!resource) return Error("ordinary reader names no source resource");
        const auto& r = artifact.resources()[*resource];
        if (!r.format || *r.format != w.format || r.part != role)
          return Error("ordinary reader format differs from its source resource");
        auto expected = weights.resource_address(*resource);
        if (r.rows && (r.is_external() || weights.group_address(r.group) == 0)) {
          expected = 0;
          for (const auto& table : row_tables_)
            if (table->config.weight == w.ref && table->config.resource == *resource &&
                table->config.part == role)
              expected = table->slots.base;
        }
        if (expected == 0 || addresses.weight(w.ref, role) != expected)
          return Error("ordinary callback aliases a different source resource");
      }
    }
  }
  return {};
}

kn::Addresses ModelRunner::AddressesFor(const pl::StepShape& shape, bool measuring,
                                        std::uint64_t measuring_activation_floor) const {
  std::vector<std::uint8_t> owners;
  owners.reserve(shape.segments.size());
  for (const pl::Segment& s : shape.segments) owners.push_back(s.slot);
  kn::Addresses a;
  a.weight = config_.weight_address
                 ? config_.weight_address
                 : std::function<std::uint64_t(const ir::WeightRef&, format::PartRole)>(
                       [](const ir::WeightRef&, format::PartRole) { return std::uint64_t{0}; });
  if (!row_tables_.empty()) {
    a.weight = [this, ordinary = std::move(a.weight)](const ir::WeightRef& ref,
                                                      format::PartRole role) -> std::uint64_t {
      for (const auto& table : row_tables_) {
        if (table->config.weight == ref && table->config.part == role) return table->slots.base;
      }
      return ordinary(ref, role);
    };
    a.weight_rows = [this](const ir::WeightRef& ref) -> std::uint64_t {
      for (const auto& table : row_tables_) {
        if (table->config.weight == ref) return table->capacity;
      }
      return 0;
    };
  }
  if (config_.routed_metadata || config_.split_expert_parts)
    a.expert_part = [this](std::uint16_t stage,
                           std::string_view name) -> std::optional<kn::ExpertPartBinding> {
      if (stage >= config_.weights.size()) return std::nullopt;
      const PagedWeights& weights = *config_.weights[stage].weights;
      const auto index = weights.artifact().FindExpertArray(name);
      if (!index) return std::nullopt;
      const auto& array = weights.artifact().expert_arrays()[*index];
      if (!array.format || array.count == 0) return std::nullopt;
      if (array.is_heterogeneous()) {
        if (array.slices.size() != array.count) return std::nullopt;
        std::vector<kn::ExpertSliceBinding> slices;
        slices.reserve(array.count);
        std::uint64_t min_addr = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t max_end = 0;
        for (std::uint32_t e = 0; e < array.count; ++e) {
          const auto g_addr = weights.group_address(array.first_group + e);
          const auto readable = array.slice_readable_at(e).value();
          if (g_addr == 0 || readable == 0) return std::nullopt;
          std::uint64_t addr = 0;
          std::uint64_t end = 0;
          if (__builtin_add_overflow(g_addr, array.slice_offset(e).value(), &addr) ||
              __builtin_add_overflow(addr, readable, &end))
            return std::nullopt;
          min_addr = std::min(min_addr, addr);
          max_end = std::max(max_end, end);
          slices.push_back(kn::ExpertSliceBinding{.address = addr,
                                                  .bytes = array.slice_bytes_at(e).value(),
                                                  .readable = readable,
                                                  .format = array.slice_format_at(e)});
        }
        if (min_addr == 0 || max_end <= min_addr) return std::nullopt;
        return kn::ExpertPartBinding{.address = min_addr,
                                     .bytes = max_end - min_addr,
                                     .pitch = std::numeric_limits<std::uint64_t>::max(),
                                     .format = *array.format,
                                     .role = array.part,
                                     .slices = std::move(slices)};
      }
      if (array.readable.value() == 0) return std::nullopt;
      const std::uint64_t base = weights.array_address(*index);
      if (base == 0) return std::nullopt;
      std::uint64_t pitch = array.readable.value();
      if (array.count > 1) {
        const auto next = weights.group_address(array.first_group + 1);
        const auto first = weights.group_address(array.first_group);
        if (next <= first) return std::nullopt;
        pitch = next - first;
      }
      if (pitch < array.readable.value()) return std::nullopt;
      bool uniform_pitch = true;
      for (std::uint32_t e = 0; e < array.count; ++e) {
        std::uint64_t offset = 0;
        std::uint64_t expected = 0;
        std::uint64_t actual = 0;
        if (__builtin_mul_overflow(std::uint64_t{e}, pitch, &offset) ||
            __builtin_add_overflow(base, offset, &expected) ||
            __builtin_add_overflow(weights.group_address(array.first_group + e),
                                   array.group_offset.value(), &actual) ||
            actual != expected) {
          uniform_pitch = false;
          break;
        }
      }
      if (!uniform_pitch) {
        // Uniform expert array co-located in a variable-stride layer slab (e.g.
        // uniform ffn_down sharing groups with heterogeneous ffn_gate_up).
        std::vector<kn::ExpertSliceBinding> slices;
        slices.reserve(array.count);
        std::uint64_t min_addr = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t max_end = 0;
        for (std::uint32_t e = 0; e < array.count; ++e) {
          const auto g_addr = weights.group_address(array.first_group + e);
          if (g_addr == 0) return std::nullopt;
          std::uint64_t addr = 0;
          std::uint64_t end = 0;
          if (__builtin_add_overflow(g_addr, array.group_offset.value(), &addr) ||
              __builtin_add_overflow(addr, array.readable.value(), &end))
            return std::nullopt;
          min_addr = std::min(min_addr, addr);
          max_end = std::max(max_end, end);
          slices.push_back(kn::ExpertSliceBinding{.address = addr,
                                                  .bytes = array.slice_bytes.value(),
                                                  .readable = array.readable.value(),
                                                  .format = *array.format});
        }
        if (min_addr == 0 || max_end <= min_addr) return std::nullopt;
        return kn::ExpertPartBinding{.address = min_addr,
                                     .bytes = max_end - min_addr,
                                     .pitch = 0,
                                     .format = *array.format,
                                     .role = array.part,
                                     .slices = std::move(slices)};
      }
      std::uint64_t bytes = 0;
      std::uint64_t end = 0;
      if (__builtin_mul_overflow(std::uint64_t{array.count - 1}, pitch, &bytes) ||
          __builtin_add_overflow(bytes, array.readable.value(), &bytes) ||
          __builtin_add_overflow(base, bytes, &end))
        return std::nullopt;
      return kn::ExpertPartBinding{.address = base,
                                   .bytes = bytes,
                                   .pitch = pitch,
                                   .format = *array.format,
                                   .role = array.part,
                                   .slices = {}};
    };
  // Only the state the step's stage may write (Admit's rule, which a
  // verify's saves and a failed step's quarantine follow): a target's step
  // binds the target's state and the drafters' tensors it writes
  // (target_writes); a drafter's binds its own stage's (its view of the
  // target's through it). Any other binds nothing: the build is refused.
  struct StatePlace {
    std::uint64_t base = 0;
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
  };
  const auto state_place = [this, stage = shape.stage,
                            owners](const ir::StateRef& ref) -> StatePlace {
    if (ref.segment >= owners.size() || owners[ref.segment] >= slots_.slots() ||
        ref.stage >= slots_.stages())
      return {};
    if (ref.stage != stage && stage != 0) return {};
    const model::StateLayoutDerived& layout = slots_.layout(ref.stage);
    for (const auto& item : layout.items) {
      if (item.layer == ref.layer && item.tensor == ref.tensor) {
        if (ref.stage != stage && !item.contract.target_writes) return {};
        std::uint64_t item_end = 0;
        if (item.bytes == 0 || __builtin_add_overflow(item.offset, item.bytes, &item_end) ||
            item_end > layout.bytes)
          return {};
        return {slots_.live(owners[ref.segment], ref.stage).base(0), item.offset, item.bytes};
      }
    }
    if (ref.stage != stage) return {};
    // A drafter's view of the target's tensor: the owner's target state.
    for (const auto& borrowed : layout.borrowed) {
      if (borrowed.layer != ref.layer || borrowed.tensor != ref.tensor) continue;
      const auto* item = model::BorrowedItem(slots_.layout(0), borrowed);
      std::uint64_t item_end = 0;
      if (item == nullptr || item->bytes == 0 ||
          __builtin_add_overflow(item->offset, item->bytes, &item_end) ||
          item_end > slots_.layout(0).bytes)
        return {};
      return StatePlace{slots_.live(owners[ref.segment], 0).base(0), item->offset, item->bytes};
    }
    return {};
  };
  a.state = [state_place](const ir::StateRef& ref) -> std::uint64_t {
    const StatePlace place = state_place(ref);
    std::uint64_t address = 0;
    return place.base != 0 && !__builtin_add_overflow(place.base, place.offset, &address) ? address
                                                                                          : 0;
  };
  const auto alignment = node_.memory().ReservationAlignment().value();
  a.activation_alignment = alignment;
  // Setup reserves ordinary weights and row-table slots before measurement.
  // These are real stable reservation addresses, never lowering placeholders.
  a.weight_alignment = [weight = a.weight, alignment](const ir::WeightRef& ref,
                                                      format::PartRole part) -> std::uint64_t {
    const auto address = weight(ref, part);
    return address != 0 && alignment != 0 ? std::gcd(alignment, address) : 0;
  };
  a.state_alignment = [state_place, alignment](const ir::StateRef& ref) -> std::uint64_t {
    const StatePlace place = state_place(ref);
    std::uint64_t address = 0;
    return place.base != 0 && alignment != 0 &&
                   !__builtin_add_overflow(place.base, place.offset, &address)
               ? std::gcd(alignment, address)
               : 0;
  };
  a.save_rows = std::uint64_t{config_.max_verify_rows} * slots_.slots();
  // A save's address: the owner's (or, joined, the first owner's) rows of the
  // stage's commit buffer, zero unless all of them lie in the mapped buffer.
  a.save = [this, stage = shape.stage, owners](std::uint32_t layer, std::uint16_t component,
                                               std::string_view what,
                                               std::uint8_t segment) -> std::uint64_t {
    if (stage >= commit_places_.size() || commit_saves_.base == 0 || config_.max_verify_rows == 0 ||
        (segment != ir::kJoinedSegment && segment >= owners.size()))
      return 0;
    const std::uint32_t owner = segment == ir::kJoinedSegment ? 0 : owners[segment];
    if (owner >= slots_.slots()) return 0;
    for (const CommitPlace& place : commit_places_[stage]) {
      const CommitBuffer& buffer = place.buffer;
      if (buffer.layer != layer || buffer.component != component || buffer.what != what) continue;
      std::uint64_t owner_stride = 0;
      std::uint64_t offset = 0;
      std::uint64_t address = 0;
      std::uint64_t rows = config_.max_verify_rows;
      std::uint64_t bytes = 0;
      std::uint64_t end = 0;
      std::uint64_t mapped_end = 0;
      if (buffer.row_bytes == 0 ||
          __builtin_mul_overflow(std::uint64_t{config_.max_verify_rows}, buffer.row_bytes,
                                 &owner_stride) ||
          __builtin_mul_overflow(std::uint64_t{owner}, owner_stride, &offset) ||
          __builtin_add_overflow(place.offset, offset, &offset))
        return 0;
      if (segment == ir::kJoinedSegment &&
          __builtin_mul_overflow(rows, std::uint64_t{slots_.slots()}, &rows))
        return 0;
      if (__builtin_mul_overflow(rows, buffer.row_bytes, &bytes) ||
          __builtin_add_overflow(commit_saves_.base, offset, &address) ||
          __builtin_add_overflow(address, bytes, &end) ||
          __builtin_add_overflow(commit_saves_.base, commit_saves_.bytes, &mapped_end) ||
          end > mapped_end)
        return 0;
      std::uint64_t total_rows = 0;
      std::uint64_t buffer_bytes = 0;
      std::uint64_t buffer_end = 0;
      if (__builtin_mul_overflow(std::uint64_t{config_.max_verify_rows},
                                 std::uint64_t{slots_.slots()}, &total_rows) ||
          __builtin_mul_overflow(total_rows, buffer.row_bytes, &buffer_bytes) ||
          __builtin_add_overflow(buffer_bytes, std::uint64_t{255}, &buffer_bytes))
        return 0;
      buffer_bytes = (buffer_bytes / 256) * 256;
      if (__builtin_add_overflow(place.offset, buffer_bytes, &buffer_end) || offset > buffer_end ||
          bytes > buffer_end - offset)
        return 0;
      if (node_.memory().ReservationAlignment().value() == 0) return 0;
      return address;
    }
    return 0;
  };
  if (!measuring) {
    a.activations = node_.activations(owner_).base;
    a.activation_bytes = activation_bytes();
  } else {
    a.measuring_activation_floor = measuring_activation_floor;
  }
  return a;
}

namespace {
// `need` (Setup rounds it to whole extents) and at least one extent, within
// the `mapped` region's cataloged prefix.
std::uint64_t OwnPrefix(std::uint64_t need, const Mapped& mapped) {
  return std::min(std::max<std::uint64_t>(need, kPagedExtent), mapped.bytes);
}
}  // namespace

std::uint64_t ModelRunner::activation_bytes() const {
  return OwnPrefix(activations_needed_, node_.activations(owner_));
}
std::uint64_t ModelRunner::pool_bytes() const {
  return OwnPrefix(pool_needed_, node_.pool(owner_));
}

Status ModelRunner::Setup() {
  if (setup_ || released_) return Error("model runner setup is not repeatable");
  if (auto set = slots_.Setup(); !set) return set;
  if (auto tables = SetupRowTables(); !tables) return tables;
  for (StageWeights& w : config_.weights) {
    if (auto reserved = w.weights->Reserve(node_, w.places, w.slabs); !reserved) return reserved;
  }
  // Each verify row's feature has a tap cell of its own.
  for (std::size_t stage = 1; stage < slots_.stages(); ++stage) {
    const auto* tap = model::FeatureTap(slots_.layout(stage));
    if (tap != nullptr && config_.max_verify_rows != 0 &&
        tap->contract.cells == model::CellRule::kPerRow &&
        tap->contract.rollback != model::Rollback::kSnapshot) {
      return Error("a chunk feature tap needs snapshot rollback for verification");
    }
    if (tap != nullptr && config_.max_verify_rows > tap->cells) {
      return Error(std::format("a verify of {} rows passes stage {}'s feature tap of {} cells",
                               config_.max_verify_rows, stage, tap->cells));
    }
  }
  if (auto commits = SetupCommits(); !commits) return commits;
  if (auto snapshots = SetupSnapshots(); !snapshots) return snapshots;
  // The kernels' own memory, then what uses it, before any measurement.
  std::vector<std::uint64_t> bases;
  for (const RunnerConfig::KernelMemory& k : config_.kernel_memory) {
    auto& mapped = kernel_mapped_.emplace_back(std::make_unique<Mapped>());
    if (auto r = memory_.Map(*mapped, k.name, k.bytes, catalog::MemoryClass::kRuntime); !r) {
      return r;
    }
    bases.push_back(mapped->base);
  }
  if (config_.prepare) {
    // Retired at Release even when it fails part way (what it made goes).
    prepared_ = true;
    if (auto prepared = config_.prepare(bases); !prepared) return Error(prepared.error());
  }
  if (auto prepared = source_->PrepareExecution(); !prepared) return prepared;
  auto execution_identity = source_->ExecutionIdentity();
  if (!execution_identity) return Error(execution_identity.error());
  if (auto sealed = slots_.SealExecutionIdentity(*execution_identity); !sealed) return sealed;
  stage_facts_.clear();
  stage_facts_.reserve(slots_.stages());
  for (std::size_t stage = 0; stage < slots_.stages(); ++stage) {
    stage_facts_.push_back(source_->StageFacts(static_cast<std::uint16_t>(stage)));
  }
  std::uint64_t activations = 0;
  std::uint64_t pool = 0;
  std::uint64_t lanes = 0;
  std::uint64_t inputs = 0;
  std::uint64_t outputs = 0;
  std::uint64_t head_row = 0;
  bool greedy_heads = false;
  bool heads_retained = true;
  const auto add_sat = [](std::uint64_t a, std::uint64_t b) {
    std::uint64_t out = 0;
    return __builtin_add_overflow(a, b, &out) ? std::numeric_limits<std::uint64_t>::max() : out;
  };
  const auto expected_graph_bytes = [&](const pl::StepShape& shape, const kn::StepProgram& p,
                                        std::uint64_t launches) -> std::uint64_t {
    if (!config_.graphs || !p.capturable() || launches == 0) return 0;
    const std::uint32_t bit = 1U << static_cast<unsigned>(shape.phase);
    if ((config_.capture_phases & bit) == 0) return 0;
    if (shape.phase == pl::Phase::kPrefill && config_.max_prefill_capture_rows != 0 &&
        shape.rows() > config_.max_prefill_capture_rows) {
      return 0;
    }
    std::uint64_t bytes = 0;
    return __builtin_mul_overflow(launches, kGraphNodeHostBytes, &bytes)
               ? std::numeric_limits<std::uint64_t>::max()
               : bytes;
  };
  std::vector<std::uint64_t> carry(slots_.stages(), 0);
  single_stage_plan_floor_bytes_.assign(slots_.stages(), 0);
  std::uint64_t c1_verify_host_bytes = 0;
  std::uint64_t c1_verify_graph_bytes = 0;
  std::uint64_t c4_verify_host_bytes = 0;
  std::uint64_t c4_verify_graph_bytes = 0;
  std::uint64_t c4_draft_host_bytes = 0;
  std::uint64_t c4_draft_graph_bytes = 0;
  std::uint64_t block_draft_host_bytes = 0;
  std::uint64_t block_draft_graph_bytes = 0;
  host_plan_floor_bytes_ = 0;
  device_plan_floor_bytes_ = 0;
  std::optional<pl::StepShape> lane_probe_base;
  std::uint32_t max_target_rows = 0;
  std::uint32_t measured_lane_rows_mask = 0;
  std::uint32_t measured_lane_rows_mask_ri = 0;
  bool any_row_invariant = false;
  for (const pl::StepShape& shape : config_.setup_shapes) {
    if (auto checked = CheckShape(shape); !checked) {
      return Error(std::format("a setup shape: {}", checked.error()));
    }
    auto program = source_->Build(shape, AddressesFor(shape, true, activations));
    if (!program) return Error(std::format("measuring a step: {}", program.error()));
    const kn::StepProgram& p = **program;
    ObservePlanCoverage(p);
    if (auto routed = MeasureRouting(p); !routed) return routed;
    auto measured = ProgramEnvelope::Measure(p);
    if (!measured) return Error(measured.error());
    activations = std::max(activations, measured->scratch);
    pool = std::max(pool, measured->pool);
    lanes = std::max(lanes, measured->lanes);
    if (shape.stage == 0) {
      const std::uint64_t total_rows = shape.rows();
      const bool lane_phase = shape.phase == pl::Phase::kDecode ||
                              shape.phase == pl::Phase::kVerify || shape.phase == pl::Phase::kDraft;
      if (shape.row_invariant) any_row_invariant = true;
      if (lane_phase && total_rows <= 31U) {
        if (shape.row_invariant) {
          measured_lane_rows_mask_ri |= (std::uint32_t{1} << total_rows);
        } else {
          measured_lane_rows_mask |= (std::uint32_t{1} << total_rows);
        }
      }
      if (total_rows <= std::numeric_limits<std::uint32_t>::max()) {
        max_target_rows = std::max(max_target_rows, static_cast<std::uint32_t>(total_rows));
      }
      if (shape.segments.size() == 1 && !shape.segments[0].hidden && !shape.segments[0].embeds &&
          !shape.segments[0].packed &&
          (shape.phase == pl::Phase::kVerify || shape.phase == pl::Phase::kDecode ||
           shape.phase == pl::Phase::kPrefill)) {
        const auto priority = [](pl::Phase ph) {
          if (ph == pl::Phase::kVerify) return 3;
          if (ph == pl::Phase::kDecode) return 2;
          return 1;
        };
        if (!lane_probe_base || priority(shape.phase) > priority(lane_probe_base->phase)) {
          lane_probe_base = shape;
        }
      }
    }
    for (const kn::OutputSlot& slot : p.outputs()) {
      // A drafter's next features: what one segment's carry holds at most.
      if (slot.features() && shape.stage != 0) {
        carry[shape.stage] = std::max(carry[shape.stage], slot.bytes);
      }
      // A hidden step measured at setup: its final-norm row's bytes
      // (hidden_row_bytes), which a hidden prompt's port is sized by.
      if (slot.kind == kn::OutputKind::kHidden && slot.segment < shape.segments.size() &&
          shape.segments[slot.segment].outputs != 0) {
        const std::uint64_t row = slot.bytes / shape.segments[slot.segment].outputs;
        if (hidden_row_bytes_ != 0 && hidden_row_bytes_ != row)
          return Error("hidden steps measured different final-norm row widths");
        hidden_row_bytes_ = row;
      }
    }
    // A step with injected rows measured at setup: one injected row's
    // bytes (embeds_row_bytes), which a media prompt's rows are checked by.
    for (const kn::InputSlot& slot : p.inputs()) {
      if (slot.kind == kn::InputKind::kPositions && shape.stage == 0)
        rotary_sections_ = std::max<std::uint32_t>(rotary_sections_, slot.sections);
      if (slot.kind == kn::InputKind::kBlockPositions && shape.stage == 0)
        reads_block_positions_ = true;
      if (slot.kind == kn::InputKind::kLayerEmbeds && shape.stage == 0) {
        layer_embeds_count_ = std::max<std::uint32_t>(
            layer_embeds_count_, static_cast<std::uint32_t>(slot.component) + 1);
      }
      if (slot.kind != kn::InputKind::kEmbeds || slot.segment >= shape.segments.size()) continue;
      const std::uint64_t row = slot.bytes / shape.segments[slot.segment].rows;
      if (embeds_row_bytes_ != 0 && embeds_row_bytes_ != row)
        return Error("injected rows measured at different widths");
      embeds_row_bytes_ = row;
    }
    // Whether each greedy target owner keeps the head logits its device
    // choices came from (StepProgram::retained), for a head row's readback.
    for (std::size_t s = 0; shape.stage == 0 && s < shape.segments.size(); ++s) {
      const pl::Segment& seg = shape.segments[s];
      if (!seg.greedy || seg.outputs == 0) continue;
      greedy_heads = true;
      const auto kept = std::ranges::find_if(
          p.retained(), [&](const kn::OutputSlot& slot) { return slot.segment == s; });
      if (kept == p.retained().end() || kept->bytes == 0 || kept->bytes % seg.outputs != 0)
        heads_retained = false;
      else
        head_row = std::max(head_row, kept->bytes / seg.outputs);
    }
    inputs = std::max(inputs, measured->inputs);
    outputs = std::max(outputs, measured->outputs);
    single_plan_floor_bytes_ = std::max(single_plan_floor_bytes_, measured->host);
    if (shape.stage < single_stage_plan_floor_bytes_.size()) {
      single_stage_plan_floor_bytes_[shape.stage] =
          std::max(single_stage_plan_floor_bytes_[shape.stage], measured->host);
    }
    const std::uint64_t shape_graph_bytes = expected_graph_bytes(shape, p, measured->launches);
    host_plan_floor_bytes_ = add_sat(host_plan_floor_bytes_, measured->host);
    device_plan_floor_bytes_ = add_sat(device_plan_floor_bytes_, shape_graph_bytes);
    const std::uint64_t shape_plan_bytes = add_sat(measured->host, shape_graph_bytes);
    working_set_plan_bytes_ = add_sat(working_set_plan_bytes_, shape_plan_bytes);
    if (shape.segments.size() == 1 && shape.stage == 0 && shape.phase == pl::Phase::kVerify) {
      c1_verify_host_bytes = std::max(c1_verify_host_bytes, measured->host);
      c1_verify_graph_bytes = std::max(c1_verify_graph_bytes, shape_graph_bytes);
    } else if (shape.segments.size() >= 4) {
      if (shape.stage == 0 && shape.phase == pl::Phase::kVerify) {
        c4_verify_host_bytes = std::max(c4_verify_host_bytes, measured->host);
        c4_verify_graph_bytes = std::max(c4_verify_graph_bytes, shape_graph_bytes);
      } else if (shape.stage > 0 && shape.phase == pl::Phase::kDraft &&
                 shape.segments[0].rows > 1 && shape.segments[0].rows <= config_.max_verify_rows) {
        if (shape.segments[0].outputs <= 1) {
          c4_draft_host_bytes = std::max(c4_draft_host_bytes, measured->host);
          c4_draft_graph_bytes = std::max(c4_draft_graph_bytes, shape_graph_bytes);
        } else {
          block_draft_host_bytes = std::max(block_draft_host_bytes, measured->host);
          block_draft_graph_bytes = std::max(block_draft_graph_bytes, shape_graph_bytes);
        }
      }
    }
  }
  // A readback lands in the output staging: one row of it at least.
  retains_head_rows_ = greedy_heads && heads_retained;
  if (retains_head_rows_) outputs = std::max(outputs, head_row);
  std::uint64_t commit_inputs = 0;
  for (std::size_t stage = 0; stage < commit_places_.size(); ++stage) {
    if (commit_places_[stage].empty()) continue;
    const bool runtime_keep = CanBatchCommit(static_cast<std::uint16_t>(stage));
    const std::uint32_t first_keep = runtime_keep ? config_.max_verify_rows : 1;
    for (std::uint32_t keep = first_keep; keep <= config_.max_verify_rows; ++keep) {
      pl::StepShape shape{.stage = static_cast<std::uint16_t>(stage),
                          .phase = pl::Phase::kCommit,
                          .segments = {{.rows = keep,
                                        .past = runtime_keep ? 1U : 0U,
                                        .read_cells = slots_.context(stage),
                                        .want_head = false}},
                          .row_invariant = runtime_keep};
      auto p = source_->Build(shape, AddressesFor(shape, true, activations));
      if (!p) return Error(std::format("measuring a commit: {}", p.error()));
      ObservePlanCoverage(**p);
      if (auto routed = MeasureRouting(**p); !routed) return routed;
      auto measured = ProgramEnvelope::Measure(**p, true);
      if (!measured) return Error(measured.error());
      activations = std::max(activations, measured->scratch);
      pool = std::max(pool, measured->pool);
      lanes = std::max(lanes, measured->lanes);
      commit_inputs = std::max(commit_inputs, measured->inputs);
      single_plan_floor_bytes_ = std::max(single_plan_floor_bytes_, measured->host);
      if (shape.stage < single_stage_plan_floor_bytes_.size()) {
        single_stage_plan_floor_bytes_[shape.stage] =
            std::max(single_stage_plan_floor_bytes_[shape.stage], measured->host);
      }
      const std::uint64_t commit_graph_bytes = expected_graph_bytes(shape, **p, measured->launches);
      host_plan_floor_bytes_ = add_sat(host_plan_floor_bytes_, measured->host);
      device_plan_floor_bytes_ = add_sat(device_plan_floor_bytes_, commit_graph_bytes);
      working_set_plan_bytes_ =
          add_sat(working_set_plan_bytes_, add_sat(measured->host, commit_graph_bytes));
    }
  }
  // Account for C=4 speculative mixed verify (1-off depth transitions) and
  // mixed per-slot catch-up draft plans in the working-set floor so prewarm
  // and reclaim protection cover the actual C=4 hot set without re-measuring
  // every tuple during Setup.
  const auto mul_sat = [](std::uint64_t a, std::uint64_t b) {
    std::uint64_t out = 0;
    return __builtin_mul_overflow(a, b, &out) ? std::numeric_limits<std::uint64_t>::max() : out;
  };
  if (slots_.slots() >= 4 && config_.max_verify_rows >= 3) {
    // Block-diffusion drafters (e.g. DFlash2) run uniform wave-wide verify
    // widths via VerifyWidthSelector rather than 26 mixed per-slot AR tuples.
    const std::uint64_t ar_verify_mixed_floor = config_.max_verify_rows > 8U ? 26U : 12U;
    const std::uint64_t c4_verify_mixed_floor =
        (block_draft_host_bytes != 0 || block_draft_graph_bytes != 0) ? 6U : ar_verify_mixed_floor;
    const std::uint64_t ar_draft_mixed_floor = config_.max_verify_rows >= 4 ? 200U : 80U;
    const std::uint64_t c4_draft_mixed_floor =
        (block_draft_host_bytes != 0 || block_draft_graph_bytes != 0) ? 16U : ar_draft_mixed_floor;
    if (c4_verify_host_bytes != 0 || c4_verify_graph_bytes != 0) {
      host_plan_floor_bytes_ =
          add_sat(host_plan_floor_bytes_, mul_sat(c4_verify_mixed_floor, c4_verify_host_bytes));
      device_plan_floor_bytes_ =
          add_sat(device_plan_floor_bytes_, mul_sat(c4_verify_mixed_floor, c4_verify_graph_bytes));
      working_set_plan_bytes_ = add_sat(
          working_set_plan_bytes_,
          mul_sat(c4_verify_mixed_floor, add_sat(c4_verify_host_bytes, c4_verify_graph_bytes)));
    }
    if (c4_draft_host_bytes != 0 || c4_draft_graph_bytes != 0) {
      host_plan_floor_bytes_ =
          add_sat(host_plan_floor_bytes_, mul_sat(c4_draft_mixed_floor, c4_draft_host_bytes));
      device_plan_floor_bytes_ =
          add_sat(device_plan_floor_bytes_, mul_sat(c4_draft_mixed_floor, c4_draft_graph_bytes));
      working_set_plan_bytes_ = add_sat(
          working_set_plan_bytes_,
          mul_sat(c4_draft_mixed_floor, add_sat(c4_draft_host_bytes, c4_draft_graph_bytes)));
    }
  } else if (slots_.slots() < 4 && config_.max_verify_rows >= 4 &&
             (c1_verify_host_bytes != 0 || c1_verify_graph_bytes != 0)) {
    constexpr std::uint64_t kC1VerifyBucketFloor = 4;
    host_plan_floor_bytes_ =
        add_sat(host_plan_floor_bytes_, mul_sat(kC1VerifyBucketFloor, c1_verify_host_bytes));
    device_plan_floor_bytes_ =
        add_sat(device_plan_floor_bytes_, mul_sat(kC1VerifyBucketFloor, c1_verify_graph_bytes));
    working_set_plan_bytes_ = add_sat(
        working_set_plan_bytes_,
        mul_sat(kC1VerifyBucketFloor, add_sat(c1_verify_host_bytes, c1_verify_graph_bytes)));
  }
  if (block_draft_host_bytes != 0 || block_draft_graph_bytes != 0) {
    constexpr std::uint64_t kBlockDraftFloor = 6U;
    host_plan_floor_bytes_ =
        add_sat(host_plan_floor_bytes_, mul_sat(kBlockDraftFloor, block_draft_host_bytes));
    device_plan_floor_bytes_ =
        add_sat(device_plan_floor_bytes_, mul_sat(kBlockDraftFloor, block_draft_graph_bytes));
    working_set_plan_bytes_ = add_sat(
        working_set_plan_bytes_,
        mul_sat(kBlockDraftFloor, add_sat(block_draft_host_bytes, block_draft_graph_bytes)));
  }
  plan_floor_bytes_ = working_set_plan_bytes_;
  if (auto routed = FinishRoutingSetup(); !routed) return routed;
  if (commit_inputs != 0) {
    const std::uint64_t batched_pos_bytes =
        std::uint64_t{slots_.slots()} * config_.max_verify_rows * sizeof(std::int32_t);
    commit_staging_stride_ = Round(std::max(commit_inputs, batched_pos_bytes + 256), 256);
    auto staging = memory_.Pinned(commit_staging_stride_ * (std::size_t{slots_.slots()} + 1) *
                                  slots_.stages());
    if (!staging) return Error(staging.error());
    commit_staging_ = *staging;
  }
  // Lane scratch is non-monotonic in row count: small-batch lane-safe kernels
  // (e.g. MMVQ up to 8 rows on parallel MoE+dense branches) scale linearly with
  // rows, whereas larger decode/verify shapes (e.g. C=4 or rows=16) drop back
  // to lane-0 GEMM/MMQ kernels or fail branch-overlap SM headroom with zero
  // lane scratch. ComponentStepSource only tags concurrent lanes on kDecode /
  // kVerify / kDraft (never kPrefill), so probe intermediate row counts on
  // kVerify (falling back to multi-segment kDecode if kVerify is outside an
  // explicit execution domain) before sizing activations_needed_ and lanes.
  if (config_.size_lanes && lanes != 0 && lane_probe_base.has_value() && max_target_rows > 1U) {
    const std::uint32_t target_ctx = slots_.context(0);
    const std::uint32_t target_max = std::min(max_target_rows, slots_.layout(0).max_rows);
    std::uint64_t max_tap_outputs = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t stage = 1; stage < slots_.stages(); ++stage) {
      if (const auto* tap = model::FeatureTap(slots_.layout(stage)); tap != nullptr) {
        max_tap_outputs = std::min(max_tap_outputs, tap->cells);
      }
    }
    const auto try_probe = [&](const pl::StepShape& probe) -> bool {
      if (!CheckShape(probe)) return false;
      auto p = source_->Build(probe, AddressesFor(probe, true, activations));
      if (!p) return false;
      auto measured = ProgramEnvelope::Measure(**p);
      if (!measured) return false;
      activations = std::max(activations, measured->scratch);
      pool = std::max(pool, measured->pool);
      lanes = std::max(lanes, measured->lanes);
      return true;
    };
    const auto build_verify_probe = [&](std::uint32_t r, bool row_invariant) {
      pl::StepShape probe = *lane_probe_base;
      probe.phase = pl::Phase::kVerify;
      probe.row_invariant = row_invariant;
      pl::Segment& seg = probe.segments[0];
      seg.rows = r;
      seg.outputs = seg.want_head
                        ? static_cast<std::uint32_t>(std::min<std::uint64_t>(r, max_tap_outputs))
                        : 0U;
      if (seg.outputs != r) seg.sampled = false;
      seg.past = row_invariant ? 0U : (target_ctx >= r ? std::min(seg.past, target_ctx - r) : 0U);
      seg.read_cells = LoneRead(0, seg.past, r);
      probe.read_align = slots_.read_align(0);
      return probe;
    };
    const auto build_decode_probe = [&](std::uint32_t r) {
      pl::StepShape probe = *lane_probe_base;
      probe.phase = pl::Phase::kDecode;
      probe.row_invariant = false;
      const pl::Segment base_seg = probe.segments[0];
      probe.segments.clear();
      probe.segments.reserve(r);
      const std::uint32_t past = target_ctx >= 1U ? std::min(base_seg.past, target_ctx - 1U) : 0U;
      const std::uint32_t read_cells = LoneRead(0, past, 1U);
      for (std::uint32_t s = 0; s < r; ++s) {
        pl::Segment seg = base_seg;
        seg.slot = static_cast<std::uint8_t>(s);
        seg.rows = 1U;
        seg.outputs = seg.want_head ? 1U : 0U;
        seg.past = past;
        seg.read_cells = read_cells;
        probe.segments.push_back(seg);
      }
      probe.read_align = slots_.read_align(0);
      return probe;
    };
    for (const std::uint32_t r : {2U, 3U, 4U, 5U, 6U, 7U, 8U, 12U, 16U}) {
      if (r > target_max) continue;
      const std::uint32_t bit = std::uint32_t{1} << r;
      if ((measured_lane_rows_mask & bit) == 0) {
        if (!try_probe(build_verify_probe(r, /*row_invariant=*/false)) && r <= slots_.slots()) {
          (void)try_probe(build_decode_probe(r));
        }
      }
      if (any_row_invariant && (measured_lane_rows_mask_ri & bit) == 0) {
        (void)try_probe(build_verify_probe(r, /*row_invariant=*/true));
      }
    }
  }
  // Cap speculative activation padding at 128 MiB once Setup has already
  // measured the widest prefill, verify, draft, and lane shapes; Install()
  // grows activations_needed_ dynamically if an unprobed shape needs more.
  const std::uint64_t activation_margin =
      std::min<std::uint64_t>(activations / 4, std::uint64_t{128} << 20U);
  activations_needed_ =
      Round(std::max<std::uint64_t>(activations + activation_margin, 1), kPagedExtent);
  // The launch's lanes, each sized from the widest lane scratch measured
  // with the same quarter's margin (D-102: the real need, not a constant).
  lane_scratch_ = 0;
  launch_pool_reserve_ = 0;
  if (config_.size_lanes) {
    lane_scratch_ = Round(lanes + (lanes / 4), 256);
    auto reserve = config_.size_lanes(lane_scratch_);
    if (!reserve) return Error(std::format("sizing the launch's lanes: {}", reserve.error()));
    launch_pool_reserve_ = *reserve;
  }
  // The launch's own part comes out of the pool before any step draws on
  // it (a small step's pool otherwise loses its margin and more to it).
  // Its reserve is set apart even when the measured steps draw nothing from
  // the pool: the launch takes it from the pool's end whatever they measure.
  pool_needed_ = pool == 0 && launch_pool_reserve_ == 0
                     ? 0
                     : Round(pool + (pool / 4) + launch_pool_reserve_, kPagedExtent);
  inputs_staging_bytes_ = Round(std::max<std::uint64_t>(inputs + (inputs / 4), 256), 256);
  outputs_staging_bytes_ = Round(std::max<std::uint64_t>(outputs + (outputs / 4), 256), 256);
  host_input_bytes_ =
      Round(inputs_staging_bytes_ + outputs_staging_bytes_ + RoutedPinnedBytes(), kPagedExtent);
  auto in = memory_.Pinned(inputs_staging_bytes_);
  if (!in) return Error(in.error());
  auto out = memory_.Pinned(outputs_staging_bytes_);
  if (!out) return Error(out.error());
  inputs_staging_ = *in;
  outputs_staging_ = static_cast<std::byte*>(*out);
  programs_.runs().SetStaging(inputs_staging_, inputs_staging_bytes_);
  if (config_.graphs && providers::SupportsConditionalReplay()) {
    const std::uint64_t pipe_in_bytes =
        Round(std::min<std::uint64_t>(inputs_staging_bytes_, std::uint64_t{2} * 1024 * 1024), 256);
    const std::uint64_t pipe_out_bytes =
        Round(std::min<std::uint64_t>(outputs_staging_bytes_, 4096), 256);
    const std::uint64_t ctrl_bytes = Round(sizeof(PipeHostControl), 256);
    auto pipe_in = memory_.Pinned(pipe_in_bytes);
    auto pipe_out = memory_.Pinned(pipe_out_bytes);
    auto pipe_ctrl = memory_.Pinned(ctrl_bytes);
    if (pipe_in && pipe_out && pipe_ctrl) {
      auto dev_mapped = memory_.Map(pipe_dev_ctrl_, "the model's pipeline guard", kPipeControlBytes,
                                    catalog::MemoryClass::kRuntime);
      if (dev_mapped) {
        auto* ctrl = new (*pipe_ctrl) PipeHostControl{};
        auto cancel_dev0 = providers::PinnedDeviceAddress(&ctrl->cancel_flag[0]);
        auto cancel_dev1 = providers::PinnedDeviceAddress(&ctrl->cancel_flag[1]);
        if (cancel_dev0 && cancel_dev1) {
          pipe_host_ctrl_ = ctrl;
          pipe_cancel_dev_addr_ = {*cancel_dev0, *cancel_dev1};
          pipe_inputs_ = static_cast<std::byte*>(*pipe_in);
          pipe_inputs_bytes_ = pipe_in_bytes;
          pipe_outputs_ = static_cast<std::byte*>(*pipe_out);
          pipe_outputs_bytes_ = pipe_out_bytes;
        }
      }
    }
  }
  if (auto carried = SetupCarry(carry); !carried) return carried;
  if (auto sampled_drafts = SetupSampledDrafts(); !sampled_drafts) return sampled_drafts;
  setup_ = true;
  return {};
}

Status ModelRunner::SetupSampledDrafts() {
  draft_logits_row_bytes_ = 0;
  draft_logits_stashed_bytes_.clear();
  sampled_verify_out_offset_ = 0;
  sampled_verify_capacity_ = 0;
  sampled_verify_desc_host_ = nullptr;
  sampled_verify_out_host_ = nullptr;
  if (config_.max_sampled_draft_rows > 0 && config_.draft_logit_width > 0) {
    draft_logits_row_bytes_ = Round(std::uint64_t{config_.draft_logit_width} * sizeof(float), 256);
    std::uint64_t total = 0;
    if (__builtin_mul_overflow(std::uint64_t{slots_.slots()},
                               std::uint64_t{config_.max_sampled_draft_rows}, &total) ||
        __builtin_mul_overflow(total, draft_logits_row_bytes_, &total)) {
      return Error("the model's sampled draft logits buffer overflows");
    }
    if (auto mapped = memory_.Map(draft_logits_, "the model's sampled draft logits", total,
                                  catalog::MemoryClass::kRuntime);
        !mapped) {
      return mapped;
    }
    draft_logits_stashed_bytes_.assign(
        std::size_t{slots_.slots()} * std::size_t{config_.max_sampled_draft_rows}, 0);
  }
  if (config_.max_verify_rows > 0 && config_.draft_logit_width > 0) {
    std::uint64_t cap = 0;
    if (__builtin_mul_overflow(std::uint64_t{slots_.slots()},
                               std::uint64_t{config_.max_verify_rows}, &cap) ||
        cap > std::numeric_limits<std::uint32_t>::max()) {
      return Error("the model's sampled verify buffer overflows");
    }
    const std::uint64_t desc_bytes =
        Round(cap * sizeof(kernels::paging::SampledVerifyRowDesc), 256);
    const std::uint64_t out_bytes = Round(cap * ir::kSampleRecordWords * sizeof(std::int32_t), 256);
    std::uint64_t dev_total = 0;
    if (__builtin_add_overflow(desc_bytes, out_bytes, &dev_total)) {
      return Error("the model's sampled verify buffer size overflows");
    }
    if (auto mapped = memory_.Map(sampled_verify_dev_, "the model's sampled verify buffers",
                                  dev_total, catalog::MemoryClass::kRuntime);
        !mapped) {
      return mapped;
    }
    auto desc_host = memory_.Pinned(desc_bytes);
    if (!desc_host) return Error(desc_host.error());
    auto out_host = memory_.Pinned(out_bytes);
    if (!out_host) return Error(out_host.error());
    sampled_verify_desc_host_ = static_cast<std::byte*>(*desc_host);
    sampled_verify_out_host_ = static_cast<std::byte*>(*out_host);
    sampled_verify_out_offset_ = desc_bytes;
    sampled_verify_capacity_ = static_cast<std::uint32_t>(cap);
    host_input_bytes_ = Round(host_input_bytes_ + desc_bytes + out_bytes, kPagedExtent);
  }
  return {};
}

std::uint64_t ModelRunner::DraftLogitsAddress(std::uint32_t slot, std::uint32_t row) const {
  const std::uint64_t index =
      (std::uint64_t{slot} * config_.max_sampled_draft_rows) + std::uint64_t{row};
  return draft_logits_.base + (index * draft_logits_row_bytes_);
}

Status ModelRunner::SetupCarry(std::span<const std::uint64_t> carry_bytes) {
  const std::size_t stages = slots_.stages();
  carry_offset_.assign(stages, 0);
  carry_bytes_.assign(stages, 0);
  std::uint64_t stride = 0;
  for (std::size_t stage = 0; stage < stages && stage < carry_bytes.size(); ++stage) {
    if (carry_bytes[stage] == 0) continue;
    carry_offset_[stage] = stride;
    carry_bytes_[stage] = Round(carry_bytes[stage], 256);
    stride += carry_bytes_[stage];
  }
  carry_stride_ = stride;
  carry_used_ = Round(stride * slots_.slots(), 256);
  if (stride == 0) return {};
  return memory_.Map(carry_, "the model's carried features", stride * slots_.slots(),
                     catalog::MemoryClass::kRuntime);
}

std::uint64_t ModelRunner::CarryAddress(std::uint32_t slot, std::size_t stage) const {
  return carry_.base + (std::uint64_t{slot} * carry_stride_) + carry_offset_.at(stage);
}

void ModelRunner::ForgetCarry(std::uint32_t slot) {
  if (completed_pipelined_) {
    for (const auto& seg : completed_pipelined_->shape.segments) {
      if (seg.slot == slot) {
        completed_pipelined_.reset();
        break;
      }
    }
  }
  for (std::size_t stage = 0; stage < slots_.stages(); ++stage) {
    const std::size_t at = (std::size_t{slot} * slots_.stages()) + stage;
    if (at < carry_rows_.size()) carry_rows_[at] = 0;
  }
  for (std::uint32_t row = 0; row < config_.max_sampled_draft_rows; ++row) {
    const std::size_t at = (std::size_t{slot} * config_.max_sampled_draft_rows) + row;
    if (at < draft_logits_stashed_bytes_.size()) draft_logits_stashed_bytes_[at] = 0;
  }
}

std::expected<std::vector<RunCopy>, std::string> ModelRunner::FeatureCopies(
    const kn::StepProgram& program, const StepRequest& request) const {
  Copies copies;
  CopySink into(copies);
  if (auto emitted = EmitFeatureCopies(program, request, into); !emitted)
    return Error(emitted.error());
  return copies;
}

Status ModelRunner::EmitFeatureCopies(const kn::StepProgram& program, const StepRequest& request,
                                      CopySink& copies) const {
  const pl::StepShape& shape = request.shape;
  for (const kn::InputSlot& in : program.inputs()) {
    // Injected rows held in a consumer's device range (an encoder stage's
    // port): copied into the segment's staged values (zeros there) on the
    // device, before the run, inside the step's job.
    if (in.kind == kn::InputKind::kEmbeds) {
      if (in.segment >= shape.segments.size() || shape.segments[in.segment].rows == 0 ||
          in.bytes % shape.segments[in.segment].rows != 0)
        return Error("a step's injected rows input is not its segment's rows");
      const std::uint64_t row_bytes = in.bytes / shape.segments[in.segment].rows;
      for (const InjectedRows& r : request.work[in.segment].injected) {
        if (r.device == 0) continue;
        const std::uint64_t bytes = std::uint64_t{r.rows} * row_bytes;
        if (r.device_bytes != bytes || r.device > UINT64_MAX - bytes)
          return Error("injected rows' device range does not hold their rows");
        // The consumer's own reserved memory, never the shared workspace a
        // later job reuses (the port contract, docs/engine.md).
        const auto covered = node_.Covered(r.device, bytes, r.owner);
        if (!covered || (*covered != catalog::MemoryClass::kLiveState &&
                         *covered != catalog::MemoryClass::kRuntime &&
                         *covered != catalog::MemoryClass::kCommunication))
          return Error("injected rows' device range is not its owner's reserved device memory");
        if (!copies.Push(
                {in.device_address + (std::uint64_t{r.first} * row_bytes), r.device, bytes}))
          return Error("injected row copies exceed their paid capacity");
      }
      continue;
    }
    if (in.kind != kn::InputKind::kFeatures) continue;
    std::uint64_t rows = 0;
    for (const pl::Segment& seg : shape.segments) rows += seg.rows;
    if (in.segment != ir::kJoinedSegment || rows == 0 || in.bytes % rows != 0) {
      return Error("a step's features input is not its rows' joined features");
    }
    const std::uint64_t row_bytes = in.bytes / rows;
    std::uint64_t first = 0;
    for (std::size_t i = 0; i < shape.segments.size(); ++i) {
      const pl::Segment& seg = shape.segments[i];
      const FeatureFrom& from = request.work[i].feature;
      const std::uint64_t to = in.device_address + (first * row_bytes);
      first += seg.rows;
      switch (from.kind) {
        case FeatureFrom::Kind::kNone:
          return Error(
              std::format("slot {}'s rows read a feature its work does not name", seg.slot));
        case FeatureFrom::Kind::kTap: {
          const auto* tap = model::FeatureTap(slots_.layout(shape.stage));
          if (tap == nullptr || tap->contract.cell_bytes != row_bytes) {
            return Error(
                std::format("stage {} has no feature tap of its rows' features", shape.stage));
          }
          // Positions the target has committed and its ring still holds.
          const std::uint64_t committed = slots_.positions(seg.slot);
          const std::uint64_t last = std::uint64_t{from.position} + seg.rows;
          if (last > committed || (tap->contract.cells == model::CellRule::kPositionRing &&
                                   committed - from.position > tap->cells)) {
            return Error(std::format("slot {}'s tap holds no feature of positions {} to {}",
                                     seg.slot, from.position, last - 1));
          }
          const std::uint64_t base = slots_.live(seg.slot, shape.stage).base(0) + tap->offset;
          const TapRows held = HeldTapRows(seg.slot, shape.stage);
          if (tap->contract.cells == model::CellRule::kPerRow &&
              (held.count == 0 || std::uint64_t{from.position} + held.preceding < held.first ||
               last > std::uint64_t{held.first} + held.count)) {
            return Error("a chunk tap does not hold the requested features");
          }
          // The rows' cells are contiguous but for one wrap of a position
          // ring: a row whose cell follows the last row's extends its copy,
          // so a segment takes at most two (bits unchanged: the same bytes).
          for (std::uint32_t r = 0; r < seg.rows; ++r) {
            const std::uint64_t cell =
                tap->contract.cells == model::CellRule::kPerRow
                    ? std::uint64_t{tap->contract.row_carry} + from.position + r - held.first
                    : (std::uint64_t{from.position} + r) % tap->cells;
            const std::uint64_t dst = to + (r * row_bytes);
            const std::uint64_t src = base + (cell * tap->contract.cell_bytes);
            if (!copies.Push({dst, src, row_bytes}, r != 0))
              return Error("feature copies exceed their paid capacity");
          }
          break;
        }
        case FeatureFrom::Kind::kCarry: {
          const std::size_t at = (std::size_t{seg.slot} * slots_.stages()) + shape.stage;
          if (carry_rows_.at(at) != seg.rows ||
              seg.rows * row_bytes > carry_bytes_.at(shape.stage)) {
            return Error(std::format("slot {} carries no features of its {} rows on stage {}",
                                     seg.slot, seg.rows, shape.stage));
          }
          if (!copies.Push({to, CarryAddress(seg.slot, shape.stage), seg.rows * row_bytes}))
            return Error("carried feature copies exceed their paid capacity");
          break;
        }
      }
    }
  }
  return {};
}

std::optional<std::uint32_t> ModelRunner::OldestTapFeature(std::uint32_t slot,
                                                           std::uint16_t stage) const {
  if (slot >= slots_.slots() || stage >= slots_.stages()) return std::nullopt;
  const auto* tap = model::FeatureTap(slots_.layout(stage));
  if (tap == nullptr) return std::nullopt;
  const std::uint32_t committed = slots_.positions(slot);
  if (tap->contract.cells == model::CellRule::kPositionRing) {
    return committed > tap->cells ? static_cast<std::uint32_t>(committed - tap->cells) : 0U;
  }
  const TapRows held = HeldTapRows(slot, stage);
  if (held.count == 0) return std::nullopt;
  return held.first > held.preceding ? held.first - held.preceding : 0U;
}

SlotTapRows ModelRunner::SaveTapRows(std::uint32_t slot) const {
  SlotTapRows saved;
  if (slot >= slots_.slots() || slots_.stages() > SlotTapRows::kStages) return saved;
  saved.stages = static_cast<std::uint32_t>(slots_.stages());
  saved.positions = slots_.positions(slot);
  for (std::size_t stage = 0; stage < slots_.stages(); ++stage) {
    const std::size_t at = (std::size_t{slot} * slots_.stages()) + stage;
    saved.held[stage] = tap_rows_.at(at);
    saved.previous[stage] = previous_tap_rows_.at(at);
  }
  return saved;
}

Status ModelRunner::RestoreTapRows(std::uint32_t slot, const SlotTapRows& saved) {
  if (slot >= slots_.slots() || saved.stages != slots_.stages() ||
      saved.positions != slots_.positions(slot))
    return Error("tap rows were recorded for another slot state");
  for (std::size_t stage = 0; stage < saved.stages; ++stage) {
    const std::size_t at = (std::size_t{slot} * slots_.stages()) + stage;
    tap_rows_.at(at) = saved.held[stage];
    previous_tap_rows_.at(at) = saved.previous[stage];
  }
  return {};
}

bool ModelRunner::ReadsHistory(std::uint16_t stage) const {
  if (stage < stage_facts_.size() ? stage_facts_[stage].uses_side_rows
                                  : source_->UsesSideRows(stage))
    return true;
  return std::ranges::any_of(row_tables_, [stage](const auto& table) {
    return table && table->config.weight.stage == stage;
  });
}

bool ModelRunner::HistoryTakesMedia(std::uint16_t stage) const {
  return source_->SideRowsTakeMedia(stage);
}

TapRows ModelRunner::HeldTapRows(std::uint32_t slot, std::size_t stage) const {
  const std::size_t at = (std::size_t{slot} * slots_.stages()) + stage;
  const std::uint32_t committed = slots_.positions(slot);
  TapRows held = tap_rows_.at(at);
  // A discarded verify restores the previous chunk's cells. Its positions
  // never advanced; an accepted prefix keeps the new chunk's first rows.
  if (held.count != 0 && committed <= held.first) held = previous_tap_rows_.at(at);
  if (committed < held.first) return {};
  held.count = std::min(held.count, committed - held.first);
  return held;
}

std::expected<std::vector<RunCopy>, std::string> ModelRunner::TapCarries(
    const pl::StepShape& shape) const {
  Copies copies;
  CopySink into(copies);
  if (auto emitted = EmitTapCarries(shape, into); !emitted) return Error(emitted.error());
  return copies;
}

Status ModelRunner::EmitTapCarries(const pl::StepShape& shape, CopySink& copies) const {
  // A plain decode only needs the new anchor for a future probe. Do not
  // save the previous chunk's tail or advertise it at publication.
  if (shape.stage != 0 || shape.phase == pl::Phase::kDecode) return {};
  for (const pl::Segment& seg : shape.segments) {
    for (std::size_t stage = 1; stage < slots_.stages(); ++stage) {
      const auto* tap = model::FeatureTap(slots_.layout(stage));
      if (tap == nullptr || tap->contract.cells != model::CellRule::kPerRow) continue;
      const TapRows held = HeldTapRows(seg.slot, stage);
      const std::uint32_t count = std::min(held.count, tap->contract.row_carry);
      if (count == 0 || std::uint64_t{held.first} + held.count != seg.past) continue;
      const std::uint64_t bytes = tap->contract.cell_bytes;
      const std::uint64_t base = slots_.live(seg.slot, stage).base(0) + tap->offset;
      if (!copies.Push({base + ((tap->contract.row_carry - count) * bytes),
                        base + ((tap->contract.row_carry + held.count - count) * bytes),
                        count * bytes}))
        return Error("tap carries exceed their paid capacity");
    }
  }
  return {};
}

std::expected<std::vector<RunCopy>, std::string> ModelRunner::CarryCopies(
    const kn::StepProgram& program, const StepRequest& request) const {
  Copies copies;
  CopySink into(copies);
  if (auto emitted = EmitCarryCopies(program, request, into); !emitted)
    return Error(emitted.error());
  return copies;
}

Status ModelRunner::EmitCarryCopies(const kn::StepProgram& program, const StepRequest& request,
                                    CopySink& copies) const {
  const pl::StepShape& shape = request.shape;
  for (const kn::OutputSlot& out : program.outputs()) {
    if (out.kind == kn::OutputKind::kHidden) {
      if (out.segment >= shape.segments.size() || out.segment >= request.work.size())
        return Error("a step's hidden rows name no segment");
      const SegmentWork& work = request.work[out.segment];
      if (work.writes.empty()) continue;
      const pl::Segment& seg = shape.segments[out.segment];
      if (!seg.hidden || seg.outputs == 0 || out.bytes % seg.outputs != 0)
        return Error("a step's hidden rows are not its segment's outputs");
      const std::uint64_t row = out.bytes / seg.outputs;
      const HiddenPort& port = work.port;
      if (port.bytes == 0 || port.address > UINT64_MAX - port.bytes)
        return Error("hidden rows written without their port");
      // The consumer's own reserved memory, never the shared workspace a
      // later job reuses (the port contract).
      const auto covered = node_.Covered(port.address, port.bytes, port.owner);
      if (!covered || (*covered != catalog::MemoryClass::kLiveState &&
                       *covered != catalog::MemoryClass::kRuntime &&
                       *covered != catalog::MemoryClass::kCommunication))
        return Error("a hidden port is not its owner's reserved device memory");
      for (const HiddenWrite& w : work.writes) {
        if (w.rows == 0 || w.output > seg.outputs || w.rows > seg.outputs - w.output)
          return Error("a hidden write passes its segment's outputs");
        const std::uint64_t bytes = std::uint64_t{w.rows} * row;
        std::uint64_t offset = 0;
        if (__builtin_mul_overflow(w.port_row, row, &offset) || offset > port.bytes ||
            bytes > port.bytes - offset)
          return Error("a hidden write passes its port");
        if (!copies.Push({port.address + offset, out.device_address + (w.output * row), bytes}))
          return Error("hidden writes exceed their paid capacity");
      }
      continue;
    }
    if (!out.features()) continue;
    if (shape.stage == 0 || out.segment >= shape.segments.size() ||
        out.bytes > carry_bytes_.at(shape.stage)) {
      return Error("a step's next features pass their carry");
    }
    if (!copies.Push({CarryAddress(shape.segments[out.segment].slot, shape.stage),
                      out.device_address, out.bytes}))
      return Error("output carries exceed their paid capacity");
  }
  return {};
}

Status ModelRunner::SetupSnapshots() {
  const std::size_t stages = slots_.stages();
  commits_.assign(std::size_t{slots_.slots()} * stages, false);
  if (config_.max_verify_rows == 0) return {};
  // Each slot's stages a verify saves in or commits: its saves at most
  // (model::VerifySaveBound), at 256-byte places of one mapping.
  struct Place {
    std::uint32_t slot = 0;
    std::size_t stage = 0;
    std::uint64_t offset = 0, bytes = 0;
    std::uint32_t ranges = 0;
    LiveState::Commit commit;
  };
  std::vector<Place> places;
  std::uint64_t total = 0;
  for (std::uint32_t slot = 0; slot < slots_.slots(); ++slot) {
    for (std::size_t stage = 0; stage < stages; ++stage) {
      LiveState::Commit commit = config_.commit ? config_.commit(slot, stage) : LiveState::Commit{};
      if (!commit_places_[stage].empty()) {
        if (commit) return Error("a stage has both a component commit and a caller's commit");
        commit = [this, slot, stage](providers::NativeStream stream, std::uint32_t) {
          return QueueCommit(slot, static_cast<std::uint16_t>(stage), stream);
        };
      }
      commits_[(std::size_t{slot} * stages) + stage] = static_cast<bool>(commit);
      if (!Verifies(slot, stage)) continue;
      auto bound =
          model::VerifySaveBound(slots_.layout(stage), config_.max_verify_rows,
                                 {.commits = static_cast<bool>(commit), .drafter = stage != 0});
      if (!bound) {
        return Error(std::format("a verify of {} rows: stage {}: {}", config_.max_verify_rows,
                                 stage, bound.error()));
      }
      places.push_back({.slot = slot,
                        .stage = stage,
                        .offset = total,
                        .bytes = bound->bytes,
                        .ranges = bound->ranges,
                        .commit = std::move(commit)});
      total += Round(std::max<std::uint64_t>(bound->bytes, 256), 256);
    }
  }
  if (total == 0) return {};
  if (auto mapped = memory_.Map(snapshots_, "the model's verify snapshots", total,
                                catalog::MemoryClass::kRuntime);
      !mapped) {
    return mapped;
  }
  for (Place& place : places) {
    LiveState& live = slots_.live(place.slot, place.stage);
    live.SnapshotAt(snapshots_.base + place.offset, place.bytes);
    if (auto allocated = live.AllocateSnapshot(memory_, std::max<std::uint32_t>(place.ranges, 1));
        !allocated) {
      return allocated;
    }
    if (place.commit) {
      std::function<Status(std::uint32_t)> prepare;
      if (!commit_places_[place.stage].empty()) {
        prepare = [this, slot = place.slot, stage = place.stage](std::uint32_t keep) {
          return PrepareCommit(slot, static_cast<std::uint16_t>(stage), keep);
        };
      }
      live.SetCommit(std::move(place.commit), std::move(prepare));
    }
  }
  return {};
}

Status ModelRunner::SetupCommits() {
  commit_places_.resize(slots_.stages());
  prepared_commits_.resize(std::size_t{slots_.slots()} * slots_.stages());
  prepared_batched_commits_.resize(slots_.stages());
  if (config_.max_verify_rows == 0) return {};
  std::uint64_t bytes = 0;
  for (std::size_t stage = 0; stage < slots_.stages(); ++stage) {
    const auto facts = source_->StageFacts(static_cast<std::uint16_t>(stage));
    auto buffers =
        facts.commit_buffers
            ? facts.commit_buffers(config_.max_verify_rows)
            : std::expected<std::vector<CommitBuffer>, std::string>(std::vector<CommitBuffer>{});
    if (!buffers)
      return Error(std::format("stage {}'s commit buffers: {}", stage, buffers.error()));
    for (CommitBuffer& buffer : *buffers) {
      if (buffer.row_bytes == 0 || buffer.what.empty()) {
        return Error("a commit buffer has no rows or name");
      }
      const auto duplicate = std::ranges::any_of(commit_places_[stage], [&](const auto& place) {
        return place.buffer.layer == buffer.layer && place.buffer.component == buffer.component &&
               place.buffer.what == buffer.what;
      });
      if (duplicate) return Error("a commit buffer is repeated");
      const std::uint64_t rows = std::uint64_t{config_.max_verify_rows} * slots_.slots();
      if (buffer.row_bytes > (std::numeric_limits<std::uint64_t>::max() - bytes - 255) / rows) {
        return Error("the commit buffers exceed their address space");
      }
      commit_places_[stage].push_back({.buffer = buffer, .offset = bytes});
      bytes += Round(buffer.row_bytes * rows, 256);
    }
  }
  if (bytes == 0) return {};
  return memory_.Map(commit_saves_, "the model's commit intermediates", bytes,
                     catalog::MemoryClass::kLiveState);
}

Status ModelRunner::SetupRowTables() {
  // Validate the complete multipart declaration before making any table's
  // storage, landing or device slots. Matrix-wide scales remain ordinary weights.
  for (const auto& config : config_.row_tables) {
    if (config.weight.stage >= config_.weights.size() || config.weight.expert_array ||
        config.rows_per_token == 0 || config.format.shape.rank != 2)
      return Error("a row table's weights, shape or lookups");
    const auto parts = format::PartsOf(config.format);
    if (!parts || !format::RowBytes(config.format, config.part))
      return Error("a row table requires a row-addressable format part");
    for (const auto& other : config_.row_tables) {
      if (other.weight != config.weight) continue;
      if (other.format != config.format || other.rows_per_token != config.rows_per_token ||
          other.source_parts != config.source_parts)
        return Error("a row table's parts disagree on logical geometry");
    }
    for (const auto& part : parts->parts()) {
      if (!format::RowBytes(config.format, part.role)) continue;
      if (std::ranges::count_if(config_.row_tables, [&](const auto& other) {
            return other.weight == config.weight && other.part == part.role;
          }) != 1)
        return Error("a row table has missing or duplicate row parts");
    }
    const auto& weights = config_.weights[config.weight.stage];
    const auto& artifact = weights.weights->artifact();
    if (config.resource >= artifact.resources().size()) return Error("a row table's resource");
    const auto& resource = artifact.resources()[config.resource];
    if (auto valid = CheckRowTableSource(config, artifact.format_version(), artifact.resources());
        !valid)
      return valid;
    const auto part = parts->Find(config.part);
    if (!part || part->bytes != resource.bytes.value())
      return Error("a row table's part extent differs from its resource");
    const auto row_bytes = format::RowBytes(config.format, config.part);
    if (!row_bytes || *row_bytes > std::numeric_limits<std::uint32_t>::max())
      return Error("a row table's row size");
    std::uint64_t capacity = 0;
    for (const auto& shape : config_.setup_shapes) {
      if (shape.stage != config.weight.stage) continue;
      std::uint64_t count = 0;
      if (__builtin_mul_overflow(std::uint64_t{shape.rows()}, config.rows_per_token, &count))
        return Error("a row table's capacity overflows");
      capacity = std::max(capacity, count);
    }
    if (capacity == 0 ||
        capacity > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))
      return Error("a row table's lookup count exceeds its slot IDs");
    std::uint64_t offset = 0;
    std::uint64_t end = 0;
    std::uint64_t chunk_offset = 0;
    if (resource.is_external()) {
      if (!resource.rows || *resource.external_table >= artifact.external_tables().size())
        return Error("an external row table names no valid external_tables entry");
      const auto& ext = artifact.external_tables()[*resource.external_table];
      const bool is_scale = resource.external_part == artifact::ExternalTablePart::kScales;
      const std::uint64_t want_row = is_scale ? ext.scale_row_bytes : ext.data_row_bytes;
      const std::uint64_t want_bytes = is_scale ? ext.scale_bytes : ext.row_data_bytes;
      offset = is_scale ? ext.scale_offset : ext.row_data_offset;
      std::uint64_t exact_end = 0;
      if (*row_bytes != want_row || resource.bytes.value() != want_bytes ||
          config.format.shape.ne[1] != ext.rows ||
          __builtin_add_overflow(offset, want_bytes, &exact_end) ||
          exact_end > ext.file_bytes.value())
        return Error("an external row table's geometry differs from external_tables");
      // Permit aligned final-block reads that straddle EOF for unpadded external shards
      // after exact logical range validation above.
      const std::uint64_t rem = ext.file_bytes.value() % kPleBlock;
      end = rem == 0 ? ext.file_bytes.value() : ext.file_bytes.value() + (kPleBlock - rem);
      chunk_offset = 0;
    } else {
      if (resource.group >= weights.places.size() ||
          weights.places[resource.group] != GroupPlace::kNone)
        return Error("a row table's part extent or nonresident group");
      for (std::uint32_t i = 0; i < artifact.resources().size(); ++i)
        if (i != config.resource && !artifact.resources()[i].is_external() &&
            artifact.resources()[i].group == resource.group)
          return Error("a row-paged table shares its group with another resource");
      const auto first =
          artifact::ChunkRangeOf(artifact.layout(), {.group = resource.group, .chunk = 0});
      if (!first) return Error("a row table's file range");
      if (__builtin_add_overflow(first->file_offset.value(), resource.offset.value(), &offset) ||
          __builtin_add_overflow(first->file_offset.value(),
                                 artifact.groups()[resource.group].stored.value(), &end))
        return Error("a row table's file range overflows");
      chunk_offset = first->file_offset.value();
    }
    const auto valid = PlanPleRows({.file_offset = offset,
                                    .rows = config.format.shape.ne[1],
                                    .row_bytes = *row_bytes,
                                    .chunk_file_offset = chunk_offset,
                                    .file_bytes = end},
                                   {}, PleLandingBound(capacity, *row_bytes), capacity);
    if (!valid) return Error(valid.error());
  }
  const auto add_sat = [](std::uint64_t a, std::uint64_t b) {
    std::uint64_t out = 0;
    return __builtin_add_overflow(a, b, &out) ? std::numeric_limits<std::uint64_t>::max() : out;
  };
  const auto mul_sat = [](std::uint64_t a, std::uint64_t b) {
    std::uint64_t out = 0;
    return __builtin_mul_overflow(a, b, &out) ? std::numeric_limits<std::uint64_t>::max() : out;
  };
  struct RowTableSizing {
    std::uint64_t max_prefill_lookups = 0;
    std::uint64_t max_decode_verify_lookups = 0;
    std::uint64_t table_bytes = 0;
    std::uint64_t slot_bytes = 0;
    std::uint64_t landing_bytes = 0;
    std::uint64_t prefetch_landing_bytes = 0;
  };
  std::vector<RowTableSizing> sizings;
  sizings.reserve(config_.row_tables.size());
  std::uint64_t row_tables_fixed_bytes = 0;
  std::uint64_t row_tables_host_bytes = 0;
  for (const auto& config : config_.row_tables) {
    const auto row_bytes = *format::RowBytes(config.format, config.part);
    std::uint64_t max_prefill = 0;
    std::uint64_t max_decode_verify = 0;
    for (const auto& shape : config_.setup_shapes) {
      if (shape.stage != config.weight.stage) continue;
      const std::uint64_t lookups = std::uint64_t{shape.rows()} * config.rows_per_token;
      max_prefill = std::max(max_prefill, lookups);
      if (shape.phase != pl::Phase::kPrefill) {
        max_decode_verify = std::max(max_decode_verify, lookups);
      }
    }
    if (max_decode_verify == 0) {
      max_decode_verify = std::min<std::uint64_t>(max_prefill, 256U);
    }
    const std::uint64_t table_bytes = mul_sat(config.format.shape.ne[1], row_bytes);
    const std::uint64_t slot_bytes = mul_sat(max_prefill, row_bytes);
    const std::uint64_t landing_bytes = PlePrefillLandingBytes(max_prefill, row_bytes, table_bytes);
    const std::uint64_t prefetch_landing_bytes =
        std::min(PleLandingBound(max_decode_verify, row_bytes), landing_bytes);
    const std::uint64_t table_host_bytes =
        add_sat(landing_bytes, mul_sat(prefetch_landing_bytes, 2U));
    row_tables_host_bytes = add_sat(row_tables_host_bytes, table_host_bytes);
    row_tables_fixed_bytes = add_sat(row_tables_fixed_bytes, add_sat(slot_bytes, table_host_bytes));
    sizings.push_back({.max_prefill_lookups = max_prefill,
                       .max_decode_verify_lookups = max_decode_verify,
                       .table_bytes = table_bytes,
                       .slot_bytes = slot_bytes,
                       .landing_bytes = landing_bytes,
                       .prefetch_landing_bytes = prefetch_landing_bytes});
  }
  const std::uint64_t effective_budget =
      config_.row_table_budget != 0 ? config_.row_table_budget : node_.budget().value();
  std::uint64_t cache_pool = 0;
  if (!node_.unified_memory() && config_.row_table_host_budget.has_value()) {
    // On discrete GPUs, host-pinned PLE landings and block caches live in host
    // RAM (`node_.host_domain()`), not discrete VRAM. A `0` value means zero
    // host headroom (`cache_pool = 0`), never falling back to `row_table_budget`.
    cache_pool = PleBlockCachePoolBytes(*config_.row_table_host_budget, row_tables_host_bytes);
  } else if (effective_budget > 0) {
    std::uint64_t non_paged_footprint = row_tables_fixed_bytes;
    for (const auto& stage_weights : config_.weights) {
      if (!stage_weights.weights) continue;
      const auto& groups = stage_weights.weights->artifact().groups();
      for (std::size_t g = 0; g < groups.size(); ++g) {
        if (g < stage_weights.places.size() && stage_weights.places[g] == GroupPlace::kNone) {
          continue;
        }
        non_paged_footprint = add_sat(non_paged_footprint, groups[g].stored.value());
      }
    }
    for (const auto& stage : config_.slots.stages) {
      non_paged_footprint =
          add_sat(non_paged_footprint, mul_sat(config_.slots.slots, stage.layout.bytes));
    }
    cache_pool = PleBlockCachePoolBytes(effective_budget, non_paged_footprint);
  } else {
    cache_pool = mul_sat(kPleDefaultCacheBytes, config_.row_tables.size());
  }
  std::vector<std::uint64_t> table_sizes;
  table_sizes.reserve(sizings.size());
  for (const auto& s : sizings) table_sizes.push_back(s.table_bytes);
  const std::vector<std::uint64_t> cache_alloc =
      AllocatePleBlockCacheBytes(table_sizes, cache_pool);
  for (std::size_t idx = 0; idx < config_.row_tables.size(); ++idx) {
    const auto& config = config_.row_tables[idx];
    const auto& sizing = sizings[idx];
    auto& weights = config_.weights[config.weight.stage];
    const auto& artifact = weights.weights->artifact();
    const auto& resource = artifact.resources()[config.resource];
    const auto row_bytes = *format::RowBytes(config.format, config.part);
    auto table = std::make_unique<RowTableState>();
    table->config = config;
    if (resource.is_external()) {
      const auto& ext = artifact.external_tables()[*resource.external_table];
      const bool is_scale = resource.external_part == artifact::ExternalTablePart::kScales;
      auto opened = artifact::OpenExternalTableForDirectRead(ext, config_.external_table_roots,
                                                             /*buffered_fallback=*/true);
      if (!opened) return Error(std::format("external row table: {}", opened.error().reason));
      table->external_fd = std::move(opened->fd);
      const std::uint64_t rem = ext.file_bytes.value() % kPleBlock;
      const std::uint64_t aligned_end =
          rem == 0 ? ext.file_bytes.value() : ext.file_bytes.value() + (kPleBlock - rem);
      table->table = {.fd = table->external_fd.get(),
                      .file_offset = is_scale ? ext.scale_offset : ext.row_data_offset,
                      .rows = ext.rows,
                      .row_bytes = row_bytes,
                      .chunk_file_offset = 0,
                      .file_bytes = aligned_end,
                      .exact_file_bytes = ext.file_bytes.value()};
    } else {
      const auto& group = artifact.groups()[resource.group];
      const auto first =
          *artifact::ChunkRangeOf(artifact.layout(), {.group = resource.group, .chunk = 0});
      table->shard = first.shard;
      table->table = {.file_offset = first.file_offset.value() + resource.offset.value(),
                      .rows = config.format.shape.ne[1],
                      .row_bytes = row_bytes,
                      .chunk_file_offset = first.file_offset.value(),
                      .file_bytes = first.file_offset.value() + group.stored.value()};
    }
    table->capacity = sizing.max_prefill_lookups;
    // A plan reads each distinct row at most once and has at most `capacity`
    // of them: its reads always fit the read-aheads' own copies.
    table->read_ahead.Reserve(table->capacity);
    table->prefetch_ahead.Reserve(sizing.max_decode_verify_lookups);
    const std::size_t ring_depth =
        PleRingDepth(std::max(sizing.max_decode_verify_lookups, sizing.max_prefill_lookups));
    if (config_.row_storage) {
      auto ring = config_.row_storage(ring_depth);
      if (!ring || *ring == nullptr)
        return Error(std::format("row-table storage: {}", ring ? "none given" : ring.error()));
      table->storage = std::move(*ring);
    } else {
      auto ring = providers::OpenStorage(ring_depth);
      if (!ring) return Error(std::format("row-table storage: {}", ring.error().message()));
      table->storage = std::move(*ring);
    }
    row_tables_.push_back(std::move(table));
    auto& held = *row_tables_.back();  // stable through partial setup and release
    std::uint64_t slot_bytes = 0;
    std::uint64_t source_bytes = 0;
    if (__builtin_mul_overflow(held.capacity, row_bytes, &slot_bytes) ||
        __builtin_mul_overflow(held.capacity, std::uint64_t{sizeof(std::uint64_t)},
                               &source_bytes) ||
        __builtin_add_overflow(source_bytes, std::uint64_t{sizeof(std::uint32_t)}, &source_bytes))
      return Error("a row table's allocation size overflows");
    if (auto mapped =
            memory_.Map(held.slots, "row-table slots", slot_bytes, catalog::MemoryClass::kWeights);
        !mapped)
      return mapped;
    const std::uint64_t landing_bytes = sizing.landing_bytes;
    const std::uint64_t prefetch_landing_bytes = sizing.prefetch_landing_bytes;
    std::uint64_t cache_bytes = cache_alloc[idx];
    std::uint64_t two_prefetch = 0;
    std::uint64_t total_landings = 0;
    if (__builtin_mul_overflow(prefetch_landing_bytes, std::uint64_t{2}, &two_prefetch) ||
        __builtin_add_overflow(landing_bytes, two_prefetch, &total_landings))
      return Error("a row table's landing size overflows");
    std::uint64_t total_buffer_bytes = total_landings;
    if (cache_bytes > 0 &&
        __builtin_add_overflow(total_landings, cache_bytes, &total_buffer_bytes)) {
      cache_bytes = 0;
      total_buffer_bytes = total_landings;
    }
    auto buffer = memory_.PinnedAligned(total_buffer_bytes, kPleBlock, /*host_domain=*/true);
    if (!buffer && cache_bytes > 0) {
      // Fall back without the block cache when a tight node budget cannot fit it.
      cache_bytes = 0;
      total_buffer_bytes = total_landings;
      buffer = memory_.PinnedAligned(total_buffer_bytes, kPleBlock, /*host_domain=*/true);
    }
    if (!buffer) return Error(buffer.error());
    held.buffer_allocation = buffer->allocation;
    held.buffer_base = buffer->data;
    if (Address(held.buffer_base) % kPleBlock != 0)
      return Error("a row table's landing is not aligned");
    held.landing_bytes = landing_bytes;
    held.prefetch_landing_bytes = prefetch_landing_bytes;
    held.landing_offset = 0;
    held.prefetch_landing_offset = landing_bytes;
    held.alt_prefetch_landing_offset = landing_bytes + prefetch_landing_bytes;
    held.active_landing_offset = 0;
    held.cache_offset = total_landings;
    if (cache_bytes > 0) {
      held.block_cache.Init(held.buffer_base + held.cache_offset, held.cache_offset, cache_bytes);
      constexpr std::uint64_t kMaxPipelinedTableBlocks = std::uint64_t{4} << 20U;
      const bool non_token_side_rows =
          held.config.weight.stage < stage_facts_.size()
              ? stage_facts_[held.config.weight.stage].uses_non_token_side_rows
              : (source_ != nullptr &&
                 source_->StageFacts(held.config.weight.stage).uses_non_token_side_rows);
      const std::uint64_t row_blocks = PleRowBlocks(held.table.row_bytes);
      const std::uint64_t num_file_blocks = (held.table.file_bytes + kPleBlock - 1U) / kPleBlock;
      if (!non_token_side_rows && held.config.weight.stage == 0 &&
          held.config.rows_per_token == 1U && row_blocks > 0 &&
          row_blocks <= providers::ConditionalRelayParams::kMaxRowTableBlocks &&
          num_file_blocks > 0 && num_file_blocks <= kMaxPipelinedTableBlocks && config_.graphs &&
          providers::SupportsConditionalReplay()) {
        if (auto idx_buf = memory_.Pinned(num_file_blocks * sizeof(std::uint32_t), nullptr,
                                          /*host_domain=*/true)) {
          auto buf_dev = providers::PinnedDeviceAddress(held.buffer_base + held.cache_offset);
          auto slots_dev = providers::PinnedDeviceAddress(*idx_buf);
          if (buf_dev && slots_dev) {
            held.block_slots = static_cast<std::uint32_t*>(*idx_buf);
            held.block_slots_count = num_file_blocks;
            held.buffer_dev_addr = *buf_dev;
            held.block_slots_dev_addr = *slots_dev;
            held.block_cache.AttachBlockSlots(
                std::span(held.block_slots, static_cast<std::size_t>(num_file_blocks)));
          }
        }
      }
    }
    if (held.storage) {
      constexpr std::uint64_t kMaxRegSegment = std::uint64_t{1} << 30U;
      std::vector<providers::IoSegment> segments;
      segments.reserve(3);
      if (landing_bytes > 0 && landing_bytes <= kMaxRegSegment) {
        segments.push_back({.memory = held.buffer_base + held.landing_offset,
                            .length = static_cast<std::uint32_t>(landing_bytes)});
      }
      if (prefetch_landing_bytes > 0 && prefetch_landing_bytes <= kMaxRegSegment) {
        segments.push_back({.memory = held.buffer_base + held.prefetch_landing_offset,
                            .length = static_cast<std::uint32_t>(prefetch_landing_bytes)});
        segments.push_back({.memory = held.buffer_base + held.alt_prefetch_landing_offset,
                            .length = static_cast<std::uint32_t>(prefetch_landing_bytes)});
      }
      if (!segments.empty()) {
        [[maybe_unused]] const auto registered = held.storage->RegisterBuffers(segments);
      }
    }
    auto sources = memory_.Pinned(source_bytes, nullptr, /*host_domain=*/true);
    if (!sources) return Error(sources.error());
    held.sources = static_cast<std::uint64_t*>(*sources);
    held.count = reinterpret_cast<std::uint32_t*>(held.sources + held.capacity);
    *held.count = 0;
  }
  return {};
}

Status ModelRunner::PrepareCommit(std::uint32_t slot, std::uint16_t stage, std::uint32_t keep) {
  if (keep == 0 || keep > config_.max_verify_rows) return Error("a commit's kept rows");
  const bool runtime_keep = CanBatchCommit(stage);
  pl::StepShape shape{.stage = stage,
                      .phase = pl::Phase::kCommit,
                      .segments = {{.slot = static_cast<std::uint8_t>(slot),
                                    .rows = runtime_keep ? config_.max_verify_rows : keep,
                                    .past = runtime_keep ? keep : 0U,
                                    .read_cells = slots_.context(stage),
                                    .want_head = false}},
                      .row_invariant = runtime_keep};
  auto entry = Planned(shape);
  if (!entry) return Error(entry.error());
  const std::size_t at = (std::size_t{slot} * slots_.stages()) + stage;
  StepRuns staging(false);
  staging.SetStaging(static_cast<std::byte*>(commit_staging_) + (at * commit_staging_stride_),
                     commit_staging_stride_);
  const auto& program = *(*entry)->planned->program;
  auto copies = staging.Stage(
      program.inputs(),
      [&](std::size_t i, std::span<std::byte> out) -> Status {
        if (program.inputs()[i].kind == kn::InputKind::kPositions) {
          const std::size_t need = shape.rows() * sizeof(std::int32_t);
          if (out.size() != need) return Error("commit positions buffer size mismatch");
          std::size_t off = 0;
          for (const pl::Segment& seg : shape.segments) {
            for (std::uint32_t r = 0; r < seg.rows; ++r) {
              const auto v = static_cast<std::int32_t>(seg.past + r);
              std::memcpy(out.data() + off, &v, sizeof(v));
              off += sizeof(v);
            }
          }
          return {};
        }
        return step_inputs::WriteComputed(program.inputs()[i], shape, out);
      },
      0);
  if (!copies) return Error(copies.error());
  const std::uint32_t commit_bit = 1U << static_cast<unsigned>(pl::Phase::kCommit);
  const bool graphs_on = programs_.runs().graphs();
  const auto& commit_run = (*entry)->runs[0];
  const bool first_capture =
      (config_.capture_first_phases & config_.capture_phases & commit_bit) != 0 && graphs_on &&
      commit_run.eager_runs == 0 && !commit_run.has_graph() && !commit_run.uncapturable;
  const bool capture =
      (first_capture ||
       ((config_.capture_phases & config_.automatic_capture_phases & commit_bit) != 0 &&
        commit_run.CaptureDue(graphs_on))) &&
      plans_.ChargeGraph(**entry);
  prepared_commits_[at] = {.plan = *entry, .copies = std::move(*copies), .capture = capture};
  return {};
}

LiveState::Queued ModelRunner::QueueCommit(std::uint32_t slot, std::uint16_t stage,
                                           providers::NativeStream stream) {
  PreparedCommit& prepared = prepared_commits_.at((std::size_t{slot} * slots_.stages()) + stage);
  if (prepared.plan == nullptr) {
    return std::unexpected(LiveState::QueueFailure{.detail = "a commit was not prepared"});
  }
  Plans::Entry& entry = *prepared.plan;
  auto& run = entry.runs[0];
  StepRuns commits(programs_.runs().graphs());
  commits.SetRecordingObserver(programs_.runs().recording_observer());
  const std::size_t at = (std::size_t{slot} * slots_.stages()) + stage;
  commits.SetStaging(static_cast<std::byte*>(commit_staging_) + (at * commit_staging_stride_),
                     commit_staging_stride_);
  commits.SetLaunch(programs_.launch());
  const GraphStats commit_before = graph_stats_;
  const StepQueued queued = commits.Queue(run, prepared.copies, {}, *entry.planned->program, {},
                                          prepared.capture, graph_stats_, stream);
  AttributeGraphs(commit_before, PhaseKey(entry.key.shape));
  prepared.plan = nullptr;
  if (!queued.result) {
    return std::unexpected(LiveState::QueueFailure{
        .unknown = queued.before || queued.result.error().error == kn::StepError::kUnknown,
        .detail = queued.result.error().detail});
  }
  return {};
}

Status ModelRunner::PrepareBatchedCommit(std::uint16_t stage, std::span<const CommitItem> items) {
  if (!CanBatchCommit(stage) || items.empty()) return Error("invalid batched commit");
  pl::StepShape shape{
      .stage = stage, .phase = pl::Phase::kCommit, .segments = {}, .row_invariant = true};
  shape.segments.reserve(items.size());
  for (const CommitItem& item : items) {
    if (item.keep == 0 || item.keep > config_.max_verify_rows) return Error("a commit's kept rows");
    shape.segments.push_back({.slot = static_cast<std::uint8_t>(item.slot),
                              .rows = config_.max_verify_rows,
                              .past = item.keep,
                              .read_cells = slots_.context(stage),
                              .want_head = false});
  }
  if (!std::ranges::is_sorted(shape.segments, {}, &pl::Segment::slot)) {
    std::ranges::sort(shape.segments, {}, &pl::Segment::slot);
  }
  auto entry = Planned(shape);
  if (!entry) return Error(entry.error());
  const std::size_t at = (std::size_t{slots_.slots()} * slots_.stages()) + stage;
  StepRuns staging(false);
  staging.SetStaging(static_cast<std::byte*>(commit_staging_) + (at * commit_staging_stride_),
                     commit_staging_stride_);
  const auto& program = *(*entry)->planned->program;
  auto copies = staging.Stage(
      program.inputs(),
      [&](std::size_t i, std::span<std::byte> out) -> Status {
        if (program.inputs()[i].kind == kn::InputKind::kPositions) {
          const std::size_t need = shape.rows() * sizeof(std::int32_t);
          if (out.size() != need) return Error("batched commit positions buffer size mismatch");
          std::size_t off = 0;
          for (const pl::Segment& seg : shape.segments) {
            for (std::uint32_t r = 0; r < seg.rows; ++r) {
              const auto v = static_cast<std::int32_t>(seg.past + r);
              std::memcpy(out.data() + off, &v, sizeof(v));
              off += sizeof(v);
            }
          }
          return {};
        }
        return step_inputs::WriteComputed(program.inputs()[i], shape, out);
      },
      0);
  if (!copies) return Error(copies.error());
  const std::uint32_t commit_bit = 1U << static_cast<unsigned>(pl::Phase::kCommit);
  const bool graphs_on = programs_.runs().graphs();
  const auto& commit_run = (*entry)->runs[0];
  const bool first_capture =
      (config_.capture_first_phases & config_.capture_phases & commit_bit) != 0 && graphs_on &&
      commit_run.eager_runs == 0 && !commit_run.has_graph() && !commit_run.uncapturable;
  const bool capture =
      (first_capture ||
       ((config_.capture_phases & config_.automatic_capture_phases & commit_bit) != 0 &&
        commit_run.CaptureDue(graphs_on))) &&
      plans_.ChargeGraph(**entry);
  prepared_batched_commits_.at(stage) = {
      .plan = *entry, .copies = std::move(*copies), .capture = capture};
  return {};
}

LiveState::Queued ModelRunner::QueueBatchedCommit(std::uint16_t stage,
                                                  providers::NativeStream stream) {
  PreparedCommit& prepared = prepared_batched_commits_.at(stage);
  if (prepared.plan == nullptr) {
    return std::unexpected(LiveState::QueueFailure{.detail = "a batched commit was not prepared"});
  }
  Plans::Entry& entry = *prepared.plan;
  auto& run = entry.runs[0];
  StepRuns commits(programs_.runs().graphs());
  commits.SetRecordingObserver(programs_.runs().recording_observer());
  const std::size_t at = (std::size_t{slots_.slots()} * slots_.stages()) + stage;
  commits.SetStaging(static_cast<std::byte*>(commit_staging_) + (at * commit_staging_stride_),
                     commit_staging_stride_);
  commits.SetLaunch(programs_.launch());
  const GraphStats commit_before = graph_stats_;
  const StepQueued queued = commits.Queue(run, prepared.copies, {}, *entry.planned->program, {},
                                          prepared.capture, graph_stats_, stream);
  AttributeGraphs(commit_before, PhaseKey(entry.key.shape));
  prepared.plan = nullptr;
  if (!queued.result) {
    return std::unexpected(LiveState::QueueFailure{
        .unknown = queued.before || queued.result.error().error == kn::StepError::kUnknown,
        .detail = queued.result.error().detail});
  }
  return {};
}

Status ModelRunner::Register() {
  if (!setup_ || registered_ || released_) return Error("model runner registration order");
  for (StageWeights& w : config_.weights) {
    if (auto r = w.weights->Register(node_, owner_); !r) return r;
  }
  if (auto r = slots_.Register(); !r) return r;
  std::vector<catalog::ExtentId> pinned = weight_extents();
  const auto reserved = slots_.reserved_extents();
  pinned.insert(pinned.end(), reserved.begin(), reserved.end());
  if (auto r = node_.WithScheduler(
          [&]() -> Status {
            if (auto p = node_.scheduler().PinPlaces(pinned); !p) {
              return Error(std::format("pinning the runner's places: {}", sc::ToString(p.error())));
            }
            return {};
          },
          "pinning the runner's places");
      !r) {
    return r;
  }
  registered_ = true;
  return {};
}

Status ModelRunner::Bind() {
  if (!registered_ || bound_ || released_) return Error("model runner bind order");
  auto launch =
      config_.launch({.base = node_.pool(owner_).base, .size = base::Bytes(pool_bytes())});
  if (!launch) return Error(launch.error());
  if (*launch == nullptr) return Error("the launch is missing");
  if (auto bound = programs_.BindLaunch(std::move(*launch)); !bound) return bound;
  bound_activations_ = node_.activations(owner_).base;
  bound_pool_ = node_.pool(owner_).base;
  plans_.set_account(&programs_.account());
  key_base_ = source_->KeyBase();
  key_base_.shape = {};
  if (auto current = CheckRoutingSource(); !current) return current;
  std::vector<catalog::ExtentId> shared = base_weight_extents();
  // Its own prefix of its workspace (its own, or the shared one), not the
  // whole: what another model needs past it is not this model's to hold (a
  // pageable shared workspace evicts it while this model runs).
  for (const auto& [mapped, bytes] : {std::pair{&node_.activations(owner_), activation_bytes()},
                                      std::pair{&node_.pool(owner_), pool_bytes()}}) {
    const auto count = std::min<std::size_t>(mapped->extents.size(),
                                             static_cast<std::size_t>(bytes / kPagedExtent));
    shared.insert(shared.end(), mapped->extents.begin(),
                  mapped->extents.begin() + static_cast<std::ptrdiff_t>(count));
  }
  const auto own = memory_.extents();
  shared.insert(shared.end(), own.begin(), own.end());
  std::vector<const PagedWeights*> weights;
  weights.reserve(config_.weights.size());
  for (const StageWeights& w : config_.weights) weights.push_back(w.weights.get());
  std::vector<catalog::ExtentId> target_read_drafter;
  if (weights.size() > 1) {
    std::optional<std::vector<catalog::ExtentId>> resolved =
        source_->TargetReadDrafterExtents(weights);
    if (!resolved) {
      if (auto refs = source_->TargetReadDrafterResources(weights.size())) {
        std::vector<catalog::ExtentId> out;
        std::vector<catalog::ExtentId> touched(64);
        bool ok = true;
        for (const StepSource::DrafterResourceRef& ref : *refs) {
          if (ref.stage == 0 || ref.stage >= weights.size() || weights[ref.stage] == nullptr) {
            ok = false;
            break;
          }
          const PagedWeights& dw = *weights[ref.stage];
          const auto& art = dw.artifact();
          const auto resource = art.FindResource(ref.name);
          if (!resource) {
            ok = false;
            break;
          }
          const auto& r = art.resources()[*resource];
          if (r.rows && (r.is_external() || dw.group_address(r.group) == 0)) {
            ok = false;
            break;
          }
          const std::uint64_t addr = dw.resource_address(*resource);
          const std::uint64_t bytes = std::max(r.bytes.value(), r.readable.value());
          if (bytes == 0) continue;
          if (addr == 0) {
            ok = false;
            break;
          }
          auto count = dw.ExtentsTouching(addr, bytes, touched);
          while (!count && touched.size() < 65536) {
            touched.resize(touched.size() * 2);
            count = dw.ExtentsTouching(addr, bytes, touched);
          }
          if (!count) {
            ok = false;
            break;
          }
          out.insert(out.end(), touched.begin(),
                     touched.begin() + static_cast<std::ptrdiff_t>(*count));
        }
        if (ok) {
          std::ranges::sort(out);
          out.erase(std::ranges::unique(out).begin(), out.end());
          resolved = std::move(out);
        }
      }
    }
    if (resolved) {
      target_read_drafter = std::move(*resolved);
    } else {
      // Fail safe: if stage 0's cross-stage weight reads cannot be proven,
      // treat every drafter weight extent as required by the target.
      for (std::size_t i = 1; i < weights.size(); ++i) {
        if (weights[i] == nullptr) continue;
        target_read_drafter.insert(target_read_drafter.end(), weights[i]->extents().begin(),
                                   weights[i]->extents().end());
      }
    }
  }
  if (auto r = slots_.Bind(std::move(shared), std::move(weights), std::move(target_read_drafter));
      !r)
    return r;
  bound_ = true;
  return {};
}

bool ModelRunner::flights_unproven() const noexcept {
  return routed_flight_.held() || (step_flight_.held() && step_flight_->unproven());
}

bool ModelRunner::unproven() const noexcept {
  return flights_unproven() || std::ranges::any_of(row_tables_, [](const auto& table) {
           return table && table->reads_unproven;
         });
}

bool ModelRunner::SettleRowReads(RowTableState& table) {
  if (table.read_ahead.active()) {
    (void)table.read_ahead.Pump();
  }
  if (table.prefetch_ahead.active()) {
    if (table.prefetch_ahead.Pump()) {
      table.prefetch_ready = table.prefetch_ahead.succeeded();
      if (!table.prefetch_ready) {
        table.prefetch_age = 0;
      }
    }
  }
  if (!table.reads_unproven) return true;
  if (!table.storage) {
    table.reads_unproven = false;
    return true;
  }
  // Polled, never waited on: each completion is a stalled read's own end,
  // and its token an earlier plan's (ReadPleRows restarts them at 0), so it
  // is discarded before the ring is used again.
  std::array<providers::IoCompletion, 64> done{};
  while (table.storage->Harvest(done, false) != 0) {
  }
  if (table.storage->in_flight() != 0) return false;
  table.reads_unproven = false;
  return true;
}

bool ModelRunner::StageHasInPlaceState(std::size_t stage) const noexcept {
  if (stage >= slots_.stages()) return true;
  const model::StateLayoutDerived& layout = slots_.layout(stage);
  for (const auto& item : layout.items) {
    const auto& c = item.contract;
    if (c.kind == model::StateKind::kRecurrent || c.kind == model::StateKind::kConvolution ||
        c.cells == model::CellRule::kFixed || c.partial_blocks || c.ring_reads_whole ||
        c.rollback != model::Rollback::kTruncate) {
      return true;
    }
  }
  return false;
}

bool ModelRunner::RowTablesSupportPipeline() const noexcept {
  if (row_tables_.empty()) return true;
  if (row_tables_.size() > providers::ConditionalRelayParams::kMaxRowTables) return false;
  const bool non_token_side_rows =
      !stage_facts_.empty()
          ? stage_facts_[0].uses_non_token_side_rows
          : (source_ != nullptr && source_->StageFacts(0).uses_non_token_side_rows);
  if (non_token_side_rows) return false;
  for (const auto& table : row_tables_) {
    if (!table || table->config.weight.stage != 0 || table->config.rows_per_token != 1U ||
        table->slots.base == 0 || table->buffer_dev_addr == 0 || table->block_slots_dev_addr == 0 ||
        table->block_slots_count == 0 ||
        PleRowBlocks(table->table.row_bytes) >
            providers::ConditionalRelayParams::kMaxRowTableBlocks) {
      return false;
    }
  }
  return true;
}

bool ModelRunner::CanPipelineConditional(const pl::StepShape& shape) const noexcept {
  if (shape.stage != 0 || shape.phase != pl::Phase::kDecode) return false;
  if (pipe_dev_ctrl_.base == 0 || pipe_host_ctrl_ == nullptr) return false;
  if (!providers::SupportsConditionalReplay()) return false;
  const bool non_token_side_rows =
      shape.stage < stage_facts_.size()
          ? stage_facts_[shape.stage].uses_non_token_side_rows
          : (source_ != nullptr && source_->StageFacts(shape.stage).uses_non_token_side_rows);
  if (slots_.stages() != 1 || non_token_side_rows || !RowTablesSupportPipeline()) return false;
  const std::size_t seg_count = shape.segments.size();
  if (seg_count == 0 || seg_count > providers::ConditionalRelayParams::kMaxSegments) return false;
  if (!row_tables_.empty() && seg_count != 1) return false;
  if (seg_count > 1 && StageHasInPlaceState(shape.stage)) return false;
  for (const pl::Segment& seg : shape.segments) {
    if (seg.rows != 1 || seg.outputs != 1 || !seg.want_head || !seg.greedy || seg.hidden ||
        seg.hidden_logits || seg.embeds || seg.spans || seg.packed || seg.decision ||
        seg.origin_phase.has_value()) {
      return false;
    }
  }
  return true;
}

void ModelRunner::QuarantinePipelineShape(const pl::StepShape& shape) {
  if (shape.segments.empty()) return;
  std::array<std::uint32_t, 16> owners{};
  const std::size_t n = std::min(shape.segments.size(), owners.size());
  for (std::size_t i = 0; i < n; ++i) owners[i] = shape.segments[i].slot;
  slots_.QuarantineOwners(std::span(owners).first(n));
}

void ModelRunner::DiscardPipelinedShape(const pl::StepShape& shape) {
  // Attention-only layouts only wrote KV past the committed token position;
  // dropping the unclaimed step leaves committed prefixes intact without
  // quarantining slots. Layouts with in-place mutable state (SSM/GDN/conv1d)
  // must quarantine so owners are never double-stepped or reused stale.
  if (StageHasInPlaceState(shape.stage)) {
    QuarantinePipelineShape(shape);
  }
}

void ModelRunner::CancelPipelined() {
  if (pipe_host_ctrl_ != nullptr) {
    pipe_host_ctrl_->cancel_flag[0].store(1, std::memory_order_release);
    pipe_host_ctrl_->cancel_flag[1].store(1, std::memory_order_release);
  }
}

Status ModelRunner::DrainPipelined(bool discard_if_ran) {
  if (discard_if_ran && completed_pipelined_) {
    if (!closing_ && !released_) {
      DiscardPipelinedShape(completed_pipelined_->shape);
    }
    completed_pipelined_.reset();
  }
  if (!pipelined_) return {};
  CancelPipelined();
  PipelinedStep cur = std::move(*pipelined_);
  pipelined_.reset();
  JobReport report;
  Status awaited =
      node_.AwaitDirectJob(cur.pending, "draining a pipelined model step", {}, &report);
  if (pipe_host_ctrl_ != nullptr) {
    pipe_host_ctrl_->cancel_flag[cur.staging_slot].store(0, std::memory_order_release);
  }
  if (!awaited) {
    if (!closing_ && !released_) {
      QuarantinePipelineShape(cur.shape);
    }
    return awaited;
  }
  const bool ran = pipe_host_ctrl_ != nullptr && pipe_host_ctrl_->ran_flag[cur.staging_slot] != 0;
  if (!ran) {
    ++pipelined_skips_;
    return {};
  }
  if (discard_if_ran) {
    if (!closing_ && !released_) {
      DiscardPipelinedShape(cur.shape);
    }
    return {};
  }
  CompletedPipelinedStep completed;
  completed.shape = std::move(cur.shape);
  completed.advance = cur.advance;
  completed.segment_output_bytes = cur.segment_output_bytes;
  completed.joined_output_bytes = cur.joined_output_bytes;
  completed.has_expected_tokens = cur.has_expected_tokens;
  completed.expected_tokens = cur.expected_tokens;
  completed.staged_sample = std::move(cur.staged_sample);
  std::uint64_t total = 0;
  const auto& program = *cur.entry->planned->program;
  completed.output_layout.reserve(program.outputs().size());
  for (std::size_t i = 0; i < program.outputs().size(); ++i) {
    const auto& out_slot = program.outputs()[i];
    completed.output_layout.emplace_back(out_slot.segment, out_slot.bytes);
    total += out_slot.bytes;
  }
  completed.output_bytes.resize(static_cast<std::size_t>(total));
  std::size_t offset = 0;
  for (std::size_t i = 0; i < program.outputs().size(); ++i) {
    const auto& out_slot = program.outputs()[i];
    if (out_slot.bytes == 0) continue;
    const auto* from = support::Pointer(cur.outputs[i][0]);
    std::memcpy(completed.output_bytes.data() + offset, from,
                static_cast<std::size_t>(out_slot.bytes));
    offset += static_cast<std::size_t>(out_slot.bytes);
  }
  completed_pipelined_ = std::move(completed);
  return {};
}

void ModelRunner::ClearAfterFence(const FenceProof& proof) {
  // Stream is already fenced, so any pending pipelined job's fence is complete:
  // drain it to release the fence and decrement open.channel.external cleanly.
  if (pipelined_) {
    (void)DrainPipelined(/*discard_if_ran=*/true);
  }
  completed_pipelined_.reset();
  step_flight_.Clear(proof);
  routed_flight_.Clear(proof);
  for (auto& table : row_tables_) {
    if (table) (void)SettleRowReads(*table);
  }
}

Status ModelRunner::RetireAfterFence(const FenceProof& proof) {
  // PagedNode alone authenticates completed stream fences. Internal flights
  // may now release their unknown-work cycles; external views keep the actual
  // environment alive and refuse physical teardown until their last drop.
  closing_ = true;
  if (programs_.launch()) programs_.launch()->Retire();
  ClearAfterFence(proof);
  // Forks' mapped blocks (D-146) go before the node's teardown looks for
  // alias places: the fence proved nothing still reads them.
  if (auto dropped = slots_.DropMappedAfterFence(); !dropped) return dropped;
  if (resource_leases_.load(std::memory_order_acquire) != 0)
    return Error("private resource views still retain this runner's launch and backing");
  return {};
}

Status ModelRunner::AcknowledgeFence(const FenceProof& proof) {
  // As RetireAfterFence, without closing: a recovery's fence proved that the
  // work an unproven step or route left queued has ended, so their owners
  // go, and the plans that work may have used are dropped with them.
  if (released_ || closing_) return {};
  if (batch_active_) return Error("a private batch still holds the runner after its fence");
  ClearAfterFence(proof);
  DropPlans();
  return {};
}

Status ModelRunner::Release() {
  if (released_) return {};
  if (resource_leases_.load(std::memory_order_acquire) != 0)
    return Error("private resource views still retain this runner's launch and backing");
  if (lifetime_ && !closing_)
    return Error("a retained runner requires node-authenticated drain before release");
  // Release's contract is node teardown after its stream fences, which
  // cleared the flights with their proof (RetireAfterFence); a flight still
  // unproven here was never fenced, and keeps everything it uses.
  if (flights_unproven())
    return Error("an unproven step or route retains the runner until its stream is fenced");
  if (auto drained = DrainPipelined(/*discard_if_ran=*/true); !drained) {
    return Error("an unproven pipelined step retains the runner until its stream is fenced: " +
                 drained.error());
  }
  released_ = true;
  // A ring's stalled reads that landed since are harvested: then it goes.
  for (auto& table : row_tables_) {
    if (!table) continue;
    if (table->prefetch_ahead.active()) {
      table->prefetch_ahead.Cancel();
      table->prefetch_ready = false;
      if (table->storage && table->storage->in_flight() != 0) {
        [[maybe_unused]] const auto waited = table->prefetch_ahead.Wait(config_.row_read_stall);
      }
    }
    (void)SettleRowReads(*table);
  }
  // The recordings name the launch and the memory: they go first (D-090).
  DrainRetiredGraphs(/*only_while_pending=*/false);
  DropPlans();
  programs_.ReleaseAfterDrain();
  // What used the kernels' memory goes before it.
  if (prepared_ && config_.retire) config_.retire();
  std::vector<std::string> problems;
  deferred_ple_prefetch_ = {};
  for (auto& table : row_tables_) {
    table->read_ahead.Cancel();
    table->prefetch_ahead.Cancel();
    table->prefetch_ready = false;
    table->pending_prefetch_plan.reset();
    table->pending_cache_insert = false;
    table->pending_prefetch_warm = false;
    table->pending_warm_landing_offset = 0;
    table->block_cache.Reset();
    const std::array<void*, 1> landings{table->buffer_allocation};
    if (node_.RetireRing(std::move(table->storage), landings)) {
      problems.emplace_back("row-table reads remain in flight; their landing and ring are kept");
    }
    table->buffer_allocation = nullptr;
    table->buffer_base = nullptr;
    table->landing_bytes = 0;
    table->prefetch_landing_bytes = 0;
    table->landing_offset = 0;
    table->prefetch_landing_offset = 0;
    table->alt_prefetch_landing_offset = 0;
    table->active_landing_offset = 0;
    table->cache_offset = 0;
  }
  memory_.ReleaseMappings(problems);
  draft_logits_row_bytes_ = 0;
  draft_logits_stashed_bytes_.clear();
  sampled_verify_out_offset_ = 0;
  sampled_verify_capacity_ = 0;
  sampled_verify_desc_host_ = nullptr;
  sampled_verify_out_host_ = nullptr;
  slots_.Release(node_.memory(), problems);
  for (StageWeights& w : config_.weights) {
    if (auto r = w.weights->Release(node_.memory()); !r) problems.push_back(r.error());
  }
  auto result = support::Joined(problems);
  if (result) RetireRoot();  // Last: may destroy the adapter-less node-owned root.
  return result;
}

// --------------------------------------------------------------------- plans

void ModelRunner::DropPlans() {
  if (batch_active_ || flights_unproven()) return;
  if (pipelined_ && !DrainPipelined(/*discard_if_ran=*/false)) return;
  if (flights_unproven()) return;
  ForgetCompletedRouting();
  plans_.Clear();
  DrainRetiredGraphs(/*only_while_pending=*/false);
  shared_.clear();
}

Status ModelRunner::PrepareMoveOf(std::uint32_t /*slot*/) {
  if (batch_active_ || flights_unproven()) {
    return Error("a slot's state cannot move while a batch or flight is open");
  }
  if (pipelined_ && !DrainPipelined(/*discard_if_ran=*/false)) {
    return Error("a slot's state cannot move while a pipelined step runs");
  }
  if (flights_unproven()) return Error("a slot's state cannot move: a flight is unproven");
  return {};
}

namespace {
bool Binds(const pl::PlanKey& key, std::uint32_t slot) {
  return std::ranges::any_of(key.shape.segments,
                             [slot](const pl::Segment& s) { return s.slot == slot; });
}
}  // namespace

void ModelRunner::RebindPlansOf(std::uint32_t slot) {
  const auto binds = [slot](const pl::PlanKey& key) { return Binds(key, slot); };
  // As DropPlans: a completed route names a routed program that may be
  // planned again, and a prepared commit binding the slot (none is owed
  // across a move) its plan, which may be dropped.
  ForgetCompletedRouting();
  for (PreparedCommit& prepared : prepared_commits_) {
    if (prepared.plan != nullptr && binds(prepared.plan->key)) prepared = {};
  }
  for (PreparedCommit& prepared : prepared_batched_commits_) {
    if (prepared.plan != nullptr && binds(prepared.plan->key)) prepared = {};
  }
  // A kept program bound for an assignment with the slot holds its old
  // addresses: its next bind, for any assignment, rebinds it.
  for (auto it = shared_.begin(); it != shared_.end();) {
    auto shared = it->second.lock();
    if (!shared) {
      it = shared_.erase(it);
      continue;
    }
    if (std::ranges::find(shared->slots, slot) != shared->slots.end()) {
      shared->slots.clear();
      shared->bound = nullptr;
    }
    ++it;
  }
  // A shared plan (J1c) takes the new addresses as another assignment's
  // would: its table again, its tensor uses and coverage checked; the rest
  // (routed, not rebindable, another residue) are planned again.
  kn::StepLaunch* launch = programs_.launch();
  (void)plans_.RebindIf(
      binds,
      [&](Plans::Entry& entry) {
        SlotProgram* wrapper = entry.planned->shared_wrapper;
        if (wrapper == nullptr || launch == nullptr) return false;
        const pl::StepShape& shape = entry.key.shape;
        const SharedProgram& shared = wrapper->shared();
        if (Residues(shape) != shared.residues) return false;
        auto table = shared.program->RebindTable(AddressesFor(shape, false));
        if (!table) return false;
        const std::uint64_t bytes = wrapper->wrapper_host_bytes();
        if (!wrapper->Retable(*table) || wrapper->wrapper_host_bytes() != bytes) {
          return false;
        }
        wrapper->MarkNeedsRebind();
        return true;
      },
      [this](StepPlanRuns& runs, std::uint64_t bytes) {
        std::vector<std::unique_ptr<kn::Recorded>> graphs;
        std::vector<std::unique_ptr<kn::RoutedRecording>> routed;
        runs.TakeGraphs(graphs, routed);
        const std::size_t total = graphs.size() + routed.size();
        if (total == 0) {
          programs_.account().UnchargeDevice(bytes);
          return;
        }
        const std::uint64_t id = kRetiredGraphIdBit | next_retired_id_++;
        std::size_t pushed = 0;
        // LIFO drain: attach the variant's charge to the first element pushed
        // (the last popped by DrainRetiredGraphs), so multi-segment graphs stay
        // charged until the final segment is destroyed.
        for (auto& g : graphs) {
          ++pushed;
          retired_graphs_.push_back(
              {.graph = std::move(g), .routed = {}, .id = id, .bytes = pushed == 1 ? bytes : 0});
        }
        for (auto& r : routed) {
          ++pushed;
          retired_graphs_.push_back(
              {.graph = {}, .routed = std::move(r), .id = id, .bytes = pushed == 1 ? bytes : 0});
        }
      });
}

bool ModelRunner::FinishRebind(Plans::Entry& entry) {
  SlotProgram* wrapper = entry.planned ? entry.planned->shared_wrapper : nullptr;
  if (wrapper == nullptr || !wrapper->needs_rebind()) return true;
  kn::StepLaunch* launch = programs_.launch();
  if (launch == nullptr) return false;
  const std::uint64_t bytes = wrapper->wrapper_host_bytes();
  if (!wrapper->Ensure(*launch) || !wrapper->TakeTensors() ||
      wrapper->wrapper_host_bytes() != bytes) {
    return false;
  }
  auto checked = programs_.BindPrepared(
      *entry.planned,
      [&](const kn::StepProgram& bound) -> Status { return CheckPorts(entry.key.shape, bound); });
  if (!checked) return false;
  wrapper->ClearNeedsRebind();
  coverage_.tensors += checked->tensors;
  return true;
}

void ModelRunner::DrainRetiredGraphs(bool only_while_pending) {
  while (!retired_graphs_.empty()) {
    if (only_while_pending && !node_.DirectStepPending()) break;
    RetiredGraph dead = std::move(retired_graphs_.back());
    retired_graphs_.pop_back();
    dead.graph.reset();
    dead.routed.reset();
    if (dead.bytes != 0) programs_.account().UnchargeDevice(dead.bytes);
  }
}

void ModelRunner::set_share_plans(bool on) {
  share_plans_ = on;
  if (!on) shared_.clear();
}

pl::PlanKey ModelRunner::SlotFree(pl::PlanKey key) {
  for (std::size_t i = 0; i < key.shape.segments.size(); ++i)
    key.shape.segments[i].slot = static_cast<std::uint8_t>(i);
  return key;
}

std::vector<std::uint64_t> ModelRunner::Residues(const pl::StepShape& shape) const {
  const std::uint64_t alignment = node_.memory().ReservationAlignment().value();
  const auto residue = [alignment](std::uint64_t address) {
    return alignment != 0 ? address % alignment : address;
  };
  const bool has_commits =
      shape.stage < commit_places_.size() && !commit_places_[shape.stage].empty();
  const std::uint64_t commit_align = alignment != 0 ? std::min<std::uint64_t>(alignment, 256) : 0;
  std::vector<std::uint64_t> out;
  for (const pl::Segment& s : shape.segments) {
    if (s.slot >= slots_.slots()) return {};
    for (std::size_t stage = 0; stage < slots_.stages(); ++stage)
      out.push_back(residue(slots_.live(s.slot, stage).base(0)));
    // An owner's rows of each commit buffer (AddressesFor's save): only
    // verify/commit phases and verify-origin segments in mixed waves touch
    // commit_saves_, and commit rows require 256-byte alignment rather than
    // full VMM extent alignment.
    if (has_commits && (shape.phase == pl::Phase::kVerify || shape.phase == pl::Phase::kCommit ||
                        s.origin_phase == pl::Phase::kVerify)) {
      for (const CommitPlace& place : commit_places_[shape.stage]) {
        const std::uint64_t addr =
            commit_saves_.base + place.offset +
            (std::uint64_t{s.slot} * config_.max_verify_rows * place.buffer.row_bytes);
        out.push_back(commit_align != 0 ? addr % commit_align : addr);
      }
    }
  }
  return out;
}

void ModelRunner::Keep(const pl::StepShape& shape, StepPlanned& planned, double seconds) {
  std::unique_ptr<kn::StepProgram>& program = planned.program;
  if (!share_plans_ || program == nullptr || !program->rebindable() || program->routed()) return;
  auto key = KeyOf(shape);
  if (!key) return;
  auto table = program->RebindTable(AddressesFor(shape, false));
  if (!table) return;
  std::vector<std::uint8_t> slots;
  slots.reserve(shape.segments.size());
  for (const pl::Segment& s : shape.segments) slots.push_back(s.slot);
  auto shared = std::make_shared<SharedProgram>();
  const std::uint64_t shared_bytes = program->host_bytes() + sizeof(SharedProgram);
  shared->program = std::move(program);
  shared->slots = slots;
  shared->residues = Residues(shape);
  auto kept = std::make_unique<SlotProgram>(shared, std::move(slots), std::move(*table),
                                            &share_stats_, /*owns_shared_bytes=*/true);
  if (!kept->TakeTensors()) {
    program = std::move(shared->program);
    return;
  }
  SlotProgram* wrapper = kept.get();
  program = std::move(kept);
  planned.shared_owner = shared.get();
  planned.shared_wrapper = wrapper;
  planned.shared_bytes = shared_bytes;
  planned.owns_shared_bytes = true;
  ++share_stats_.lowered;
  share_stats_.lowered_seconds += seconds;
  // A program lowered while another of its key is kept (built ahead before
  // that one was) is used but not kept: the first stays the shared one.
  auto& slot = shared_[SlotFree(std::move(*key))];
  if (slot.expired()) slot = shared;
}

ModelRunner::Plans::Entry* ModelRunner::Share(const pl::StepShape& shape) {
  if (!share_plans_ || shared_.empty()) return nullptr;
  auto key = KeyOf(shape);
  if (!key) return nullptr;
  const auto found = shared_.find(SlotFree(*key));
  if (found == shared_.end()) return nullptr;
  auto shared = found->second.lock();
  if (!shared) {
    shared_.erase(found);
    return nullptr;
  }
  const auto started = std::chrono::steady_clock::now();
  kn::StepLaunch* launch = programs_.launch();
  const auto refuse = [&]() -> Plans::Entry* {
    ++share_stats_.refused;
    return nullptr;
  };
  if (launch == nullptr || Residues(shape) != shared->residues) return refuse();
  auto table = shared->program->RebindTable(AddressesFor(shape, false));
  if (!table) return refuse();
  std::vector<std::uint8_t> slots;
  slots.reserve(shape.segments.size());
  for (const pl::Segment& s : shape.segments) slots.push_back(s.slot);
  auto program = std::make_unique<SlotProgram>(shared, std::move(slots), std::move(*table),
                                               &share_stats_, /*owns_shared_bytes=*/false);
  // Bound for this assignment now (between jobs), for its own tensor uses.
  if (!program->Ensure(*launch) || !program->TakeTensors()) return refuse();
  SlotProgram* wrapper = program.get();
  auto planned = std::make_unique<StepPlanned>();
  planned->program = std::move(program);
  planned->shared_owner = shared.get();
  planned->shared_wrapper = wrapper;
  planned->shared_bytes = shared->program->host_bytes() + sizeof(SharedProgram);
  planned->owns_shared_bytes = false;
  const double seconds = support::Seconds(std::chrono::steady_clock::now() - started);
  auto entry = Install(shape, std::move(planned), seconds, {}, false);
  if (!entry) return refuse();
  ++share_stats_.shared;
  share_stats_.shared_seconds += seconds;
  return *entry;
}

// A batch that owns the runner holds every plan it looks up or installs
// (PromptBatch::Data::hold, PlanStepStart), so the others stay candidates
// for what it pays (F63); what it launches is offered only `held`, for the
// floor (F67), and never taken.
void ModelRunner::ReclaimCandidates(std::uint32_t owner, bool running,
                                    std::vector<memory::ReclaimCandidate>& out) {
  if (released_ || slots_.faulted() || pipelined_.has_value()) return;
  for (const RetiredGraph& rg : retired_graphs_) {
    if (rg.bytes == 0) continue;
    out.push_back({.kind = memory::ReclaimKind::kGraph,
                   .owner = owner,
                   .id = rg.id,
                   .bytes = rg.bytes,
                   .last_use = 0,
                   .restore_seconds = 0.0,
                   .running = running,
                   .stale = true});
  }
  std::array<PlanCacheBase*, 1> caches{&plans_};
  CollectPlans(caches, owner, running, out);
}

std::uint64_t ModelRunner::Reclaim(memory::ReclaimKind kind, std::uint64_t id) {
  if (released_ || slots_.faulted() || flights_unproven() || pipelined_.has_value()) {
    return 0;
  }
  if (kind == memory::ReclaimKind::kGraph && (id & kRetiredGraphIdBit) != 0) {
    std::uint64_t freed = 0;
    for (auto it = retired_graphs_.begin(); it != retired_graphs_.end();) {
      if (it->id == id) {
        RetiredGraph dead = std::move(*it);
        it = retired_graphs_.erase(it);
        dead.graph.reset();
        dead.routed.reset();
        freed += dead.bytes;
      } else {
        ++it;
      }
    }
    if (freed != 0) programs_.account().UnchargeDevice(freed);
    return freed;
  }
  std::array<PlanCacheBase*, 1> caches{&plans_};
  ForgetCompletedRouting();
  return ReclaimPlan(caches, kind, id);
}

Status ModelRunner::CheckPorts(const pl::StepShape& shape, const kn::StepProgram& bound) {
  // Every lowered port belongs to this token shape; typed image ports use
  // their own graph authority at the same common installation seam.
  const auto segment_ok = [&](std::uint8_t segment) {
    return segment == ir::kJoinedSegment || segment < shape.segments.size();
  };
  for (const auto& in : bound.inputs()) {
    if (!segment_ok(in.segment)) return Error("a step's input names no segment of its shape");
  }
  for (const auto& out : bound.outputs()) {
    if (!segment_ok(out.segment)) return Error("a step's output names no segment of its shape");
  }
  return {};
}

std::expected<ModelRunner::Plans::Entry*, std::string> ModelRunner::Install(
    const pl::StepShape& shape, std::unique_ptr<StepPlanned> planned, double seconds,
    const std::function<void()>& transfer, bool keep) {
  if (planned == nullptr || planned->program == nullptr) return Error("no program to install");
  if (keep) Keep(shape, *planned, seconds);
  kn::StepProgram& program = *planned->program;
  if (auto routed = CheckRouting(program); !routed) return Error(routed.error());
  auto checked = programs_.BindPrepared(
      *planned, [&](const kn::StepProgram& bound) -> Status { return CheckPorts(shape, bound); });
  if (!checked) return Error(checked.error());
  const std::uint64_t host = program.host_bytes();
  const std::uint64_t launches = program.launches();
  auto key = KeyOf(shape);
  if (!key) return Error(key.error());
  if (transfer) transfer();
  ForgetCompletedRouting();
  Plans::Entry& entry = plans_.Add(std::move(*key), std::move(planned), host, launches, seconds);
  if (lookup_key_.shape.segments.capacity() < entry.key.shape.segments.size())
    lookup_key_.shape.segments.reserve(entry.key.shape.segments.size());
  if (lookup_key_.parameters.capacity() < entry.key.parameters.size())
    lookup_key_.parameters.reserve(entry.key.parameters.size());
  // Add's required PlanAccount charge owns all returned program storage before
  // the source's transient compiler use can be returned to another builder.
  entry.planned->program->ConstructionPaid();
  coverage_.tensors += checked->tensors;
  EmitPlanReport(entry, config_.plan_report_sink);
  // Never recorded: no capture beside a run, on its first run or ahead.
  if (entry.planned->positioned) {
    entry.runs[0].uncapturable = true;
    entry.runs[1].uncapturable = true;
  }
  return &entry;
}

Status ModelRunner::EnsureActivationBytes(std::uint64_t bytes, bool* capacity) {
  if (capacity) *capacity = false;
  if (bytes > activation_bytes()) {
    if (bytes > node_.activations(owner_).capacity_bytes) {
      if (capacity) *capacity = true;
      return Error("the selected step exceeds its activation virtual reservation");
    }
    const auto needed = Round(bytes, kPagedExtent);
    if (auto grown = node_.GrowWorkspace(owner_, needed, node_.pool(owner_).bytes, capacity);
        !grown)
      return Error(grown.error());
    const auto count = static_cast<std::size_t>(needed / kPagedExtent);
    if (auto held = slots_.TryExtendShared(
            std::span(node_.activations(owner_).extents).first(count), capacity);
        !held)
      return Error(held.error());
    // Only a positively admitted prefix becomes this model's high water.
    // Existing plans keep their places and the launch/pool never changes.
    activations_needed_ = needed;
  }
  return {};
}

std::expected<ModelRunner::Plans::Entry*, std::string> ModelRunner::Planned(
    const pl::StepShape& shape) {
  if (auto identity = source_->ExecutionIdentity(); !identity) return Error(identity.error());
  if (auto current = CheckRoutingSource(); !current) return Error(current.error());
  if (auto filled = FillKey(shape, lookup_key_); !filled) return Error(filled.error());
  if (Plans::Entry* found = plans_.Find(lookup_key_); found != nullptr) {
    if (FinishRebind(*found)) return found;
    plans_.EraseEntry(*found);
  }
  if (Plans::Entry* shared = Share(shape); shared != nullptr) return shared;
  // Its launch, closures and plans name the workspace Bind bound; one that
  // changed since (a model workspace mapped or released under this bound
  // runner) is never planned over.
  if (node_.activations(owner_).base != bound_activations_ ||
      node_.pool(owner_).base != bound_pool_)
    return Error("the model's workspace changed since it was bound");
  const auto started = std::chrono::steady_clock::now();
  // Construct over owned stable virtual places. This is not residency or
  // permission to run: the exact program's requirements are admitted below,
  // before binding, state preparation, capture, or submission.
  auto addresses = AddressesFor(shape, false);
  addresses.activation_bytes = node_.activations(owner_).capacity_bytes;
  auto program = source_->Build(shape, addresses);
  if (!program) return Error(std::format("planning a step: {}", program.error()));
  if (*program == nullptr) return Error("planning a step gave no program");
  auto envelope = ProgramEnvelope::Measure(**program);
  if (!envelope) return Error(envelope.error());
  const auto pool = pool_bytes();
  if (launch_pool_reserve_ > pool || envelope->pool > pool - launch_pool_reserve_)
    return Error("the selected step exceeds its fixed launch pool capacity");
  if (envelope->lanes > lane_scratch_ && envelope->lanes != 0)
    return Error(
        std::format("the selected step's lane scratch ({} bytes) exceeds the launch's "
                    "lanes ({} bytes each)",
                    envelope->lanes, lane_scratch_));
  if (envelope->inputs > inputs_staging_bytes_ || envelope->outputs > outputs_staging_bytes_)
    return Error("the selected step exceeds its fixed host staging capacity");
  if (auto grown = EnsureActivationBytes(envelope->scratch); !grown) return Error(grown.error());
  auto planned = std::make_unique<StepPlanned>();
  planned->program = std::move(*program);
  const auto lowered = std::chrono::steady_clock::now();
  if (base::trace::Enabled()) {
    // A lowering on a request's path (prewarm's included): what a swap's
    // setup or a first unit spends planning (M6 P5's measurements).
    base::trace::RecordSpan(base::trace::Track::kPlan, "lower", {}, base::trace::Ns(started),
                            base::trace::Ns(lowered),
                            {{"phase", static_cast<std::uint64_t>(shape.phase)},
                             {"stage", shape.stage},
                             {"segments", shape.segments.size()},
                             {"rows", shape.rows()}});
  }
  return Install(shape, std::move(planned), support::Seconds(lowered - started), {});
}

std::expected<Copies, std::string> ModelRunner::OutputCopies(const kn::StepProgram& program) const {
  return OutputCopies(program, outputs_staging_, outputs_staging_bytes_);
}
std::expected<Copies, std::string> ModelRunner::OutputCopies(const kn::StepProgram& program,
                                                             std::byte* staging,
                                                             std::uint64_t bytes) {
  Copies copies;
  copies.reserve(program.outputs().size());
  std::uint64_t at = 0;
  for (const kn::OutputSlot& slot : program.outputs()) {
    if (at > bytes || slot.bytes > bytes - at) {
      return Error("a step's outputs exceed their staging");
    }
    copies.push_back({Address(staging + at), slot.device_address, slot.bytes});
    at += Round(slot.bytes, 256);
  }
  return copies;
}

// --------------------------------------------------------------------- steps

Status ModelRunner::PrepareStep(const pl::StepShape& shape) {
  if (!bound_ || released_ || slots_.faulted()) return Error("the model runner is not usable");
  if (auto checked = CheckShape(shape); !checked) return checked;
  if (pipelined_) {
    if (auto drained = DrainPipelined(/*discard_if_ran=*/false); !drained) return drained;
  }
  auto prepared = Planned(shape);
  if (!prepared) return Error(prepared.error());
  return {};
}

std::expected<ModelRunner::PrewarmReport, std::string> ModelRunner::PrewarmHotPlans(
    std::span<const PrewarmItem> items, const std::function<bool()>& stop) {
  PrewarmReport report;
  if (!bound_ || released_ || closing_ || slots_.faulted() || batch_active_ || flights_unproven() ||
      pipelined_ || items.empty()) {
    return report;
  }
  const auto started = std::chrono::steady_clock::now();
  // Allow prewarm to spill beyond `plan_floor_bytes_` / `host_floor_` into
  // genuinely free node budget while preserving per-slot conversation-state
  // room (and accounting for both host graph nodes and measured device graph
  // allocations so large-M captures never starve state allocation).
  constexpr std::uint64_t kPrewarmBudgetReserve = std::uint64_t{512} << 20U;
  constexpr std::uint64_t kSlotStateReserve = std::uint64_t{384} << 20U;
  std::uint64_t extra_budget = 0;
  if (const auto free = node_.FreeBytes(); free && *free > kPrewarmBudgetReserve) {
    const std::uint64_t slot_reserve =
        static_cast<std::uint64_t>(std::max<std::uint32_t>(slots_.slots(), 1U)) * kSlotStateReserve;
    const std::uint64_t reserve =
        std::max(kPrewarmBudgetReserve, std::min<std::uint64_t>(*free / 2U, slot_reserve));
    extra_budget = *free > reserve ? (*free - reserve) : 0U;
  }
  const auto add_sat = [](std::uint64_t a, std::uint64_t b) {
    return a > UINT64_MAX - b ? UINT64_MAX : a + b;
  };
  const std::uint64_t host_floor = node_.host_floor();
  const std::uint64_t host_start = node_.host_counted();
  const std::uint64_t host_over_start = host_start > host_floor ? host_start - host_floor : 0;
  const std::uint64_t dev_floor = node_.device_graph_floor();
  const std::uint64_t dev_start = node_.unified_memory() ? 0 : node_.device_graph_counted();
  const std::uint64_t dev_over_start =
      (!node_.unified_memory() && dev_start > dev_floor) ? dev_start - dev_floor : 0;
  const std::uint64_t graph_measured_start = plans_.graph_measured_bytes();
  const auto headroom = [&]() -> std::uint64_t {
    const std::uint64_t used = plans_.host_bytes() + plans_.graph_bytes();
    const std::uint64_t own = plan_floor_bytes_ > used ? plan_floor_bytes_ - used : 0;
    const std::uint64_t dev_floor_room =
        (!node_.unified_memory() && dev_floor > node_.device_graph_counted())
            ? dev_floor - node_.device_graph_counted()
            : 0;
    const std::uint64_t combined_floor = node_.unified_memory()
                                             ? node_.host_floor_headroom()
                                             : add_sat(node_.host_floor_headroom(), dev_floor_room);
    const std::uint64_t floor_room = std::min(own, combined_floor);
    const std::uint64_t host_now = node_.host_counted();
    const std::uint64_t host_over_now = host_now > host_floor ? host_now - host_floor : 0;
    const std::uint64_t host_extra_spent =
        host_over_now > host_over_start ? host_over_now - host_over_start : 0;
    const std::uint64_t dev_now = node_.unified_memory() ? 0 : node_.device_graph_counted();
    const std::uint64_t dev_over_now =
        (!node_.unified_memory() && dev_now > dev_floor) ? dev_now - dev_floor : 0;
    const std::uint64_t dev_charge_extra_spent =
        dev_over_now > dev_over_start ? dev_over_now - dev_over_start : 0;
    const std::uint64_t graph_measured_now = plans_.graph_measured_bytes();
    const std::uint64_t graph_measured_extra =
        graph_measured_now > graph_measured_start ? graph_measured_now - graph_measured_start : 0;
    const std::uint64_t device_extra_spent = std::max(dev_charge_extra_spent, graph_measured_extra);
    const std::uint64_t extra_spent = std::max(host_extra_spent, device_extra_spent);
    const std::uint64_t extra_room = extra_budget > extra_spent ? extra_budget - extra_spent : 0;
    // ChargeHost rounds bytes past host_floor_ up to whole kPagedExtent extents.
    const std::uint64_t aligned_extra = extra_room > kPagedExtent ? extra_room - kPagedExtent : 0;
    return add_sat(floor_room, aligned_extra);
  };
  const bool graphs_on = programs_.runs().graphs() && programs_.launch() != nullptr;
  std::optional<providers::NativeStream> native;
  bool native_queried = false;
  const Copies empty_inputs;

  const auto note_skip = [&](std::string reason) {
    ++report.skipped;
    if (report.first_skip.empty()) report.first_skip = std::move(reason);
  };

  for (const PrewarmItem& item : items) {
    if (stop && stop()) {
      report.stopped = true;
      break;
    }
    const pl::StepShape& shape = item.shape;
    if (shape.phase == pl::Phase::kCommit) {
      if (shape.stage >= commit_places_.size() || commit_places_[shape.stage].empty() ||
          shape.segments.empty() || (shape.segments.size() > 1 && !CanBatchCommit(shape.stage)) ||
          commit_staging_ == nullptr || commit_staging_stride_ == 0) {
        note_skip("invalid commit shape");
        continue;
      }
      bool slots_ok = true;
      for (std::size_t i = 0; i < shape.segments.size(); ++i) {
        if (shape.segments[i].slot >= slots_.slots() ||
            (i > 0 && shape.segments[i].slot <= shape.segments[i - 1].slot)) {
          slots_ok = false;
          break;
        }
      }
      if (!slots_ok) {
        note_skip("invalid commit slots");
        continue;
      }
    } else if (auto checked = CheckShape(shape); !checked) {
      note_skip("CheckShape: " + checked.error());
      continue;
    }

    if (auto filled = FillKey(shape, lookup_key_); !filled) {
      note_skip("FillKey: " + filled.error());
      continue;
    }
    Plans::Entry* entry = plans_.Find(lookup_key_);
    if (entry != nullptr && !FinishRebind(*entry)) {
      plans_.EraseEntry(*entry);
      entry = nullptr;
    }
    const bool lowered_now = entry == nullptr;
    if (entry == nullptr) {
      const std::uint64_t plan_need = shape.stage < single_stage_plan_floor_bytes_.size() &&
                                              single_stage_plan_floor_bytes_[shape.stage] != 0
                                          ? single_stage_plan_floor_bytes_[shape.stage]
                                          : single_plan_floor_bytes_;
      if (plan_need > headroom()) {
        note_skip(std::format("plan headroom ({} > {})", plan_need, headroom()));
        continue;
      }
      auto planned = Planned(shape);
      if (!planned) {
        note_skip("Planned: " + planned.error());
        continue;
      }
      entry = *planned;
      ++report.planned;
    }

    if (item.capture == PrewarmItem::Capture::kNone || !graphs_on) continue;
    const kn::StepProgram& program = *entry->planned->program;
    const std::uint32_t phase_bit = 1U << static_cast<unsigned>(shape.phase);
    if (!program.capturable() || program.routed() || (config_.capture_phases & phase_bit) == 0) {
      continue;
    }
    const std::size_t variant = item.capture == PrewarmItem::Capture::kBody ? 1U : 0U;
    StepPlanRuns& runs = entry->runs[variant];
    if (runs.has_graph() || runs.uncapturable || runs.ahead_refused) continue;
    const std::uint64_t graph_need = entry->nodes * kGraphNodeHostBytes;
    if (graph_need > headroom()) {
      note_skip(std::format("graph headroom ({} > {})", graph_need, headroom()));
      continue;
    }
    // The finer stop (M6 P5b): an item's lowering and its capture are two
    // steps, so work that arrived during the lowering does not also wait
    // for the capture; the plan stays, and the next call captures it.
    if (lowered_now && stop && stop()) {
      report.stopped = true;
      break;
    }
    if (!native_queried) {
      native_queried = true;
      auto sub = node_.StreamSubmission(stream_);
      if (!sub) {
        slots_.Fault();
        return Error(std::format("prewarm stream submission failed: {}", sub.error()));
      }
      native = *sub;
    }

    if (!plans_.ChargeGraph(*entry, variant)) {
      note_skip("ChargeGraph refused");
      continue;
    }

    const GraphStats before = graph_stats_;
    std::expected<bool, kn::StepFailure> captured = false;
    if (variant == 1U) {
      captured =
          programs_.runs().CaptureAhead(runs, empty_inputs, program, {}, graph_stats_, *native);
    } else if (shape.phase == pl::Phase::kCommit) {
      const std::size_t slot_idx =
          shape.segments.size() >= 2 ? std::size_t{slots_.slots()} : shape.segments[0].slot;
      const std::size_t at = (slot_idx * slots_.stages()) + shape.stage;
      StepRuns commits(true);
      commits.SetRecordingObserver(programs_.runs().recording_observer());
      commits.SetStaging(static_cast<std::byte*>(commit_staging_) + (at * commit_staging_stride_),
                         commit_staging_stride_);
      commits.SetLaunch(programs_.launch());
      auto layout = commits.Layout(program.inputs(), 0);
      if (layout) {
        captured = commits.CaptureAhead(runs, *layout, program, {}, graph_stats_, *native);
      }
    } else {
      auto layout = programs_.runs().Layout(program.inputs(), 0);
      auto outputs = OutputCopies(program);
      if (layout && outputs) {
        const providers::ConditionalRelayParams* cond_params_dev =
            !program.collective() && CanPipelineConditional(shape)
                ? reinterpret_cast<const providers::ConditionalRelayParams*>(
                      support::Pointer(pipe_dev_ctrl_.base))
                : nullptr;
        captured = programs_.runs().CaptureAhead(runs, *layout, program, *outputs, graph_stats_,
                                                 *native, {}, /*warm=*/false, cond_params_dev);
      }
    }
    AttributeGraphs(before, PhaseKey(entry->key.shape));
    if (!captured) {
      if (captured.error().error == kn::StepError::kUnknown ||
          (programs_.launch() != nullptr && programs_.launch()->faulted())) {
        slots_.Fault();
      }
      return Error(std::format("prewarm capture failed: {}", captured.error().detail));
    }
    if (*captured) {
      ++report.captured;
    }
  }
  report.seconds = support::Seconds(std::chrono::steady_clock::now() - started);
  return report;
}

std::expected<void, StepRefusal> ModelRunner::CheckAdmission(
    const pl::Segment& segment, std::uint16_t stage, bool advance,
    const StepAuthorization* authorization) {
  if (!bound_ || released_ || closing_) return Refused("the model runner is not bound");
  const std::uint32_t slot = segment.slot;
  if (slot >= slots_.slots()) return Refused(std::format("no slot {}", slot));
  if (stage >= slots_.stages()) return Refused(std::format("no stage {}", stage));
  const bool exact =
      authorization && authorization->runner_ == this && authorization->slot_ == slot &&
      authorization->stage_ == stage && authorization->past_ == segment.past &&
      authorization->rows_ == segment.rows && authorization->outputs_ == segment.outputs &&
      authorization->want_head_ == segment.want_head && authorization->greedy_ == segment.greedy &&
      authorization->sampled_ == segment.sampled && authorization->hidden_ == segment.hidden &&
      authorization->hidden_logits_ == segment.hidden_logits &&
      authorization->embeds_ == segment.embeds && authorization->spans_ == segment.spans;
  if (segment.origin_phase) {
    const bool valid_decode = *segment.origin_phase == pl::Phase::kDecode && segment.rows == 1 &&
                              segment.want_head && segment.outputs == 1;
    const bool valid_verify = *segment.origin_phase == pl::Phase::kVerify &&
                              segment.rows <= config_.max_verify_rows && segment.want_head &&
                              segment.outputs == segment.rows;
    if (stage != 0 || !advance || (!valid_decode && !valid_verify) || !exact ||
        authorization->part_ == StepAuthorization::Part::kNone ||
        authorization->phase_ != *segment.origin_phase) {
      return Refused(*segment.origin_phase == pl::Phase::kVerify
                         ? "mixed causal origin requires its exact verify execution permit"
                         : "mixed causal origin requires its exact decode execution permit",
                     true, slot);
    }
  }
  if (auto active = slots_.CheckActive(slot); !active) {
    // Compilation/admission may have exposed loss of the shared request.
    // Recheck canonical cohort authority before inviting any clean retry.
    slots_.CheckFailedJob();
    if (slots_.faulted()) return Refused(active.error(), false);
    return Refused(active.error(), true, slot);
  }
  const std::uint32_t positions = slots_.positions(slot);
  if (stage == 0) {
    // The target's rows start at the committed positions, a verify's (at
    // its anchor, advancing nothing) as a decode's.
    if (segment.past != positions) {
      return Refused(
          std::format("slot {} holds {} positions, not {}", slot, positions, segment.past), true,
          slot);
    }
  } else {
    // A drafter's: never committed, and within one chunk bound of its
    // stage past the committed positions (a draft's proposals); from
    // wherever its catch-up starts, but reaching them: a catch-up runs
    // through the committed positions, a pass sits at or past them (an
    // anchored one at them), so a step wholly behind them (the last
    // committed position not among its rows or before them) re-runs
    // positions its state already holds and drafts from none.
    if (advance) return Refused("a drafter's step never commits positions", true, slot);
    if (slots_.drafter_deferred()) {
      return Refused("drafter weights are deferred and not yet resident", false, slot);
    }
    // Headless catch-up chunks (want_head == false, outputs == 0) may drain a
    // large catch-up backlog in canonical power-of-two chunks before pass 0
    // reaches `positions`; headed draft steps must still reach `positions`.
    if (segment.want_head && std::uint64_t{segment.past} + segment.rows < positions) {
      return Refused(std::format("slot {}'s draft rows end at {}, behind its {} committed "
                                 "positions",
                                 slot, std::uint64_t{segment.past} + segment.rows, positions),
                     true, slot);
    }
    if (std::uint64_t{segment.past} + segment.rows >
        std::uint64_t{positions} + slots_.layout(stage).max_rows) {
      return Refused(std::format("slot {}'s draft rows end past {} positions and its stage's {} "
                                 "rows",
                                 slot, positions, slots_.layout(stage).max_rows),
                     true, slot);
    }
    // Its view of the target's state is read only while that is frozen.
    const bool ordered_borrow = exact && authorization->borrowed_ &&
                                slots_.CheckBorrowPermit(*authorization->borrowed_, slot, stage,
                                                         segment.past, segment.rows);
    if (!slots_.layout(stage).borrowed.empty() && !slots_.borrowed(slot, 0) && !ordered_borrow) {
      return Refused(std::format("slot {}'s drafter reads the target's state, which is not "
                                 "borrowed",
                                 slot),
                     true, slot);
    }
  }
  return {};
}

std::expected<void, StepRefusal> ModelRunner::Admit(const pl::Segment& segment, std::uint16_t stage,
                                                    std::uint32_t read_align, bool advance,
                                                    const StepAuthorization* authorization) {
  if (auto ready = CheckAdmission(segment, stage, advance, authorization); !ready) return ready;
  const auto slot = segment.slot;
  // Backed through every cell the step reads, not only its own rows' (a
  // common read reaches the widest owner's cells): reading absent backing
  // is a fault. Only this growth's refusal says capacity: an earlier one's
  // flag would mislabel a refusal for a borrow, a verify or a restore.
  slots_.ForgetRefusal(slot);
  if (auto reserved = slots_.ReserveStateThrough(
          slot, std::max(segment.past + segment.rows, segment.read_cells), read_align, stage);
      !reserved) {
    // A clean capacity refusal leaves the slot usable and retryable, as
    // does a refusal before any growth (borrowed, a verify pending); a
    // growth failure that quarantined it is not clean. Never its peers.
    const bool refused = slots_.state_refused(slot);
    return Refused(reserved.error(), refused || slots_.usable(slot), slot, refused);
  }
  return {};
}

std::expected<const kernels::StepProgram*, std::string> ModelRunner::CollectivePlan(
    const pl::StepShape& shape) {
  if (auto checked = CheckShape(shape); !checked) return Error(checked.error());
  auto entry = Planned(shape);
  if (!entry) return Error(entry.error());
  auto* program = (*entry)->planned->program.get();
  if ((!program->collective() || !program->wire_ops()) && shape.phase != pl::Phase::kDraft)
    return Error("missing collective program");
  return program;
}
std::expected<StepReport, StepRefusal> ModelRunner::RunStep(const StepRequest& request) {
  if (coordinator_) return coordinator_(request);
  return RunCoordinatedStep(request);
}
Status ModelRunner::ApplyState(StateAction action, std::span<const std::uint32_t> ids,
                               std::uint32_t keep) {
  if (state_coordinator_) return state_coordinator_(action, ids, keep);
  if (action == StateAction::kSelect) return slots_.SelectSlots(ids);
  if (ids.size() != 1) return Error("expected one state owner");
  if (action == StateAction::kAccept) return slots_.Accept(ids.front(), keep);
  if (action == StateAction::kDiscard) return slots_.DiscardVerify(ids.front());
  return slots_.Settle(ids.front());
}
ModelRunner::StepResult ModelRunner::RunCoordinatedStep(const StepRequest& request) {
  if (batch_active_ && request.batch.data_ != batch_active_)
    return Refused("the runner is inside another owned complete batch");
  if (step_flight_.held()) return Refused("a step retains unproven effects", false);
  auto transaction = StepTransaction::Begin(*this, request);
  if (!transaction) return std::unexpected(std::move(transaction.error()));
  step_flight_.Retain(std::move(*transaction));
  auto result = step_flight_->Run(request);
  if (step_flight_->releasable())
    step_flight_.ReleaseRetired();
  else if (!result)
    result.error().clean = false;
  return result;
}

std::expected<ChainedDraftReport, ChainedDraftError> ModelRunner::RunChainedDraft(
    std::span<const ChainedDraftPass> passes) {
  if (coordinated()) return std::unexpected(ChainedDraftError{.fallback = true});
  return StepTransaction::RunChainedDraft(*this, passes);
}

// -------------------------------------------------------------------- report

void ModelRunner::ObservePlanCoverage(const kernels::StepProgram& program) {
  ++measured_plan_shapes_;
  kernels::ObservePlanCoverage(setup_plan_coverage_, program);
}

std::string ModelRunner::plan_report() const {
  return kernels::FormatPlanCoverageReport(measured_plan_shapes_, setup_plan_coverage_);
}

void ModelRunner::EmitPlanReport(const Plans::Entry& entry, const kernels::PlanRecordSink& sink) {
  if (!sink) return;
  // Serialize only on request, streaming the paid typed inventory without
  // allocating a second copy of the complete report.
  std::array<char, 512> header{};
  const auto& shape = entry.key.shape;
  const auto written = std::format_to_n(
      header.data(), header.size(),
      R"({{"kind":"installed_plan","id":{},"stage":{},"phase":{},"rows":{},"segments":{},"host_bytes":{}}})",
      entry.serial, shape.stage, static_cast<unsigned>(shape.phase), shape.rows(),
      shape.segments.size(), entry.host_bytes);
  base::Check(static_cast<std::size_t>(written.size) <= header.size(),
              "bounded installed-plan report header");
  sink(kernels::PlanReportEvent::kBegin, {});
  sink(kernels::PlanReportEvent::kFragment,
       std::string_view(header.data(), static_cast<std::size_t>(written.size)));
  sink(kernels::PlanReportEvent::kEnd, {});
  entry.planned->program->ReportPlanRecords(sink);
}

void ModelRunner::ReportPlans(const kernels::PlanRecordSink& sink) const {
  if (!sink) return;
  plans_.ForEach([&](const Plans::Entry& entry) { EmitPlanReport(entry, sink); });
}

std::uint32_t ModelRunner::PhaseKey(const pl::StepShape& shape) {
  // A verify joined into a prefill-phase step (WaveComposer's mixed waves)
  // keeps its own bucket, kJoinedVerify, apart from prompt prefills.
  const bool joined_verify =
      shape.phase == pl::Phase::kPrefill && std::ranges::any_of(shape.segments, [](const auto& s) {
        return s.origin_phase == pl::Phase::kVerify;
      });
  return (std::uint32_t{shape.stage} << 8U) |
         (joined_verify ? kJoinedVerify : static_cast<std::uint32_t>(shape.phase));
}

void ModelRunner::AttributeGraphs(const GraphStats& before, std::uint32_t phase) {
  // Keyed on the recordings a capture site made (CaptureInto and a routed
  // segment's count each), never on the run counter: Count moves
  // graph_stats_.captured only after the site, at the step's report.
  if (graph_stats_.recordings == before.recordings) return;
  PhaseGraphs& p = phase_graphs_[phase];
  p.captured += graph_stats_.recordings - before.recordings;
  p.seconds += (graph_stats_.capture_seconds - before.capture_seconds) +
               (graph_stats_.instantiate_seconds - before.instantiate_seconds);
  p.memory_bytes += graph_stats_.memory_bytes - before.memory_bytes;
}

namespace {

// Diagnostic (S1b-2m): each stage and phase's plans and graphs held, the
// distinct row compositions among them, and how many distinct keys would
// remain if segment rows and outputs were keyed by their totals only.
struct PhaseHeld {
  std::uint64_t plans = 0, graphs = 0, measured_bytes = 0;
  double seconds = 0;
  std::vector<std::vector<std::uint32_t>> compositions;
  std::vector<pl::PlanKey> totals;
};

}  // namespace

std::string ModelRunner::phase_report_json() const {
  std::map<std::uint32_t, PhaseHeld> held;
  plans_.ForEach([&](const Plans::Entry& e) {
    const auto& shape = e.key.shape;
    PhaseHeld& h = held[PhaseKey(shape)];
    ++h.plans;
    h.graphs += e.graph_count();
    h.seconds += e.graph_seconds();
    for (const auto& r : e.runs) h.measured_bytes += r.has_graph() ? r.measured_bytes : 0;
    std::vector<std::uint32_t> rows;
    rows.reserve(shape.segments.size());
    for (const auto& seg : shape.segments) rows.push_back(seg.rows);
    if (std::ranges::find(h.compositions, rows) == h.compositions.end())
      h.compositions.push_back(rows);
    pl::PlanKey total = e.key;
    std::uint64_t total_rows = 0;
    std::uint64_t total_outputs = 0;
    for (auto& seg : total.shape.segments) {
      total_rows += seg.rows;
      total_outputs += seg.outputs;
      seg.rows = 0;
      seg.outputs = 0;
    }
    total.parameters.clear();  // position-dependent shape parameters follow rows
    total.parameters.push_back(total_rows);
    total.parameters.push_back(total_outputs);
    if (std::ranges::find(h.totals, total) == h.totals.end()) h.totals.push_back(total);
  });
  std::string out = "[";
  std::map<std::uint32_t, bool> keys;
  for (const auto& [k, v] : held) keys[k] = true;
  for (const auto& [k, v] : phase_graphs_) keys[k] = true;
  for (const auto& [k, unused] : keys) {
    const auto h = held.contains(k) ? held.at(k) : PhaseHeld{};
    const auto c = phase_graphs_.contains(k) ? phase_graphs_.at(k) : PhaseGraphs{};
    out += std::format(
        R"({}{{"stage":{},"phase":{},"plans":{},"graphs":{},"compositions":{},"total_row_keys":{},)"
        R"("held_measured_bytes":{},"held_capture_seconds":{:.6f},"captured":{},)"
        R"("capture_seconds":{:.6f},"device_bytes":{}}})",
        out.size() > 1 ? "," : "", k >> 8U, k & 0xffU, h.plans, h.graphs, h.compositions.size(),
        h.totals.size(), h.measured_bytes, h.seconds, c.captured, c.seconds, c.memory_bytes);
  }
  return out + "]";
}

std::string ModelRunner::report_json() const {
  return std::format(
      R"({{"plans":{},"graphs":{},"plan_host_bytes":{},"graph_bytes":{},)"
      R"("reclaimed_plans":{},"reclaimed_graphs":{},)"
      R"("runs":{{"eager":{},"captured":{},"replayed":{},"refused":{},)"
      R"("pipelined_hits":{},"pipelined_skips":{}}},)"
      R"("coverage":{{"tensors":{},"violations":{}}},)"
      R"("lookahead":{{"attempted":{},"built":{},"cached":{},"refused":{},)"
      R"("captured_ahead":{},"captured_first":{},"dropped_ahead":{},"prepared":{}}},)"
      R"("shared_plans":{{"on":{},"lowered":{},"shared":{},"refused":{},"rebinds":{},)"
      R"("lowered_seconds":{:.6f},"shared_seconds":{:.6f},"rebind_seconds":{:.6f}}},)"
      R"("activations":{},"pool":{},"lane_scratch":{},"lane_reserve":{},)"
      R"("host_inputs":{},"plan_floor":{},)"
      R"("capture":{{"seconds":{:.6f},"instantiate_seconds":{:.6f},"device_bytes":{},)"
      R"("recordings":{},"dropped":{},"refused":{},"held_measured_bytes":{},)"
      R"("host_free_min_bytes":{},"host_cached_at_min_bytes":{},"host_stalled":{},)"
      R"("host_stalled_instantiate_seconds":{:.6f}}},"phases":{}}})",
      plans_.size(), plans_.graphs(), plans_.host_bytes(), plans_.graph_bytes(),
      plans_.reclaimed_plans(), plans_.reclaimed_graphs(), graph_stats_.eager,
      graph_stats_.captured, graph_stats_.replayed, graph_stats_.refused, pipelined_hits_,
      pipelined_skips_, coverage_.tensors, coverage_.violations, lookahead_.attempted,
      lookahead_.built, lookahead_.cached, lookahead_.refused, lookahead_.captured_ahead,
      lookahead_.captured_first, lookahead_.dropped_ahead, lookahead_.prepared,
      share_plans_ ? "true" : "false", share_stats_.lowered, share_stats_.shared,
      share_stats_.refused, share_stats_.rebinds, share_stats_.lowered_seconds,
      share_stats_.shared_seconds, share_stats_.rebind_seconds, activations_needed_, pool_needed_,
      lane_scratch_, launch_pool_reserve_, host_input_bytes_, plan_floor_bytes_,
      graph_stats_.capture_seconds, graph_stats_.instantiate_seconds, graph_stats_.memory_bytes,
      graph_stats_.recordings, graph_stats_.dropped, graph_stats_.refused,
      plans_.graph_measured_bytes(), graph_stats_.host_free_min, graph_stats_.host_cached_at_min,
      graph_stats_.host_stalled, graph_stats_.host_stalled_instantiate_seconds,
      phase_report_json());
}

}  // namespace llmp::engine
