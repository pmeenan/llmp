// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/component_build.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "artifact/artifact.h"
#include "artifact/engram_map.h"
#include "base/bytes.h"
#include "components/state_encoding.h"
#include "components/step.h"
#include "engine/component_source.h"
#include "engine/decoding.h"
#include "engine/device_backend.h"
#include "engine/expert_slab.h"
#include "engine/paged_weights.h"
#include "engine/ple_rows.h"
#include "execution/registry.h"
#include "format/tensor_format.h"
#include "ir/infer.h"
#include "planner/cell_placement.h"
#include "planner/construction.h"
#include "planner/plan.h"
#include "planner/policy.h"
#include "planner/step_shape.h"
#include "platform/host_probe.h"
#include "providers/device_runtime.h"
#include "runtime/calibration.h"
#include "runtime/cell_activation.h"
#include "runtime/component_admission.h"
#include "runtime/component_bindings.h"
#include "runtime/kernel_autotune.h"
#include "runtime/llm_policy.h"
#include "runtime/memory_guard.h"
#include "runtime/memory_policy.h"
#include "runtime/model_settings.h"
#include "runtime/prefill.h"
#include "runtime/runtime_tuning_store.h"
#include "runtime/serving.h"
#include "runtime/serving_support.h"
#include "spec/mapping.h"
#include "spec/spec.h"
#include "spec/stored.h"

namespace llmp::runtime {
namespace {

using serving_support::Error;
using serving_support::kExtent;

namespace fs = std::filesystem;
namespace ja = llmp::artifact;

using ConstructionCharge = serving_support::Paid;

// Lowering owns one temporary reader index per synchronous lowering; current
// and future retained programs do not retain that index. This named category
// is both paid by automatic construction and enforced, for every source,
// before index allocation (its inventory bound: 1,024 bytes an occurrence).
// The largest measured (below) is 26.9 MB, DeepSeek V4's.
constexpr std::uint64_t kServingReaderScratchBytes = 128ULL << 20;

// Called under the Server's parser loan after source/schema validation, and
// before any BuildStep/lowering. Graph maxima are the existing IR contract;
// native lowering admits its own actual operation and saved-root inventory.
struct ServingConstruction {
  std::uint64_t compiler = 0, retained = 0, memo = 0;
};
std::expected<ServingConstruction, std::string> ServingConstructionBytes(
    const spec::ModelSpec& model, const ja::Artifact& target, const ja::Artifact* draft) {
  constexpr std::uint64_t nodes = ir::Graph::kMaxNodes;
  constexpr std::uint64_t tensors = ir::Graph::kMaxTensors;
  // One serialized IR compiler loan, shared across aliases: graph/rewrite
  // inventories and the independently bounded reader index. Native descriptor
  // construction is admitted from the actual immutable LowerInput by the
  // backend funder; retained programs transfer to PlanAccount before release.
  // These coefficients are conservative bounds, not measured memory peaks.
  std::uint64_t bytes = 0;
  const auto add = [&](std::uint64_t count, std::uint64_t unit) {
    std::uint64_t part = 0;
    return !__builtin_mul_overflow(count, unit, &part) &&
           !__builtin_add_overflow(bytes, part, &bytes);
  };
  const auto numerical = planner::NumericalConstructionBytes(nodes);
  if (!numerical || !add(nodes, planner::kConstructionGraphNodeBytes) ||
      !add(tensors, planner::kConstructionGraphTensorBytes) ||
      !add(1, kServingReaderScratchBytes) || !add(1, *numerical))
    return Error("component IR compiler payment overflows");
  std::uint64_t memo = 0;
  for (const auto& stage : model.stages) {
    std::uint64_t components = 0;
    spec::EachComponent(stage, [&](const auto&, const auto&) { ++components; });
    const auto bound = ir::InferenceScope::WorkingSetBytes(components);
    if (!bound) return Error("component inference working set overflows");
    memo = std::max(memo, *bound);
  }
  if (!add(1, memo)) return Error("component inference payment overflows");
  ServingConstruction result{.compiler = bytes, .memo = memo};
  bytes = 0;
  // The complete spec and canonical/digest copies, parameter/role maps and
  // retained source bindings. Serialization is still inside the parser loan.
  // Measured the same way, a model's setup grows the resident set by at
  // most 64 MB (Gemma 4 31B; DeepSeek 38, Qwen3.8 none) past its cataloged
  // pinned and runtime extents, against this charge's 187 MB (Gemma 2) to
  // 384 MB (Gemma 4 31B).
  const auto canonical = spec::ToJson(model);
  if (!add(canonical.size(), 2) || !add(1, std::uint64_t{64} << 20U))
    return Error("component spec construction payment overflows");
  const auto source = [&](const ja::Artifact& artifact) {
    std::uint64_t non_expert = 0;
    for (const auto& r : artifact.resources()) {
      if (!r.is_external() && r.group < artifact.groups().size() &&
          artifact.groups()[r.group].kind != ja::GroupKind::kExpert) {
        ++non_expert;
      }
    }
    if (!add(non_expert + artifact.expert_arrays().size(), 16384) ||
        !add(artifact.resources().size(), 256) || !add(artifact.layout().groups.size(), 256) ||
        !add(artifact.files().size() + artifact.sources().size(), 4096))
      return false;
    return std::ranges::all_of(artifact.layout().groups,
                               [&](const auto& group) { return add(group.chunks, 128); });
  };
  if (!source(target) || (draft && !source(*draft)) ||
      !add(model.stages.size(), sizeof(model::Batching)) || !add(1, 64))
    return Error("component retained source inventory overflows");
  if (!add(1, kernels::kRegistrationPlanReportMetadataBytes))
    return Error("registration plan-report metadata inventory overflows");
  result.retained = bytes;
  return result;
}

struct ComponentPreparation {
  // Factory copies share one successful preparation. Serialize construction
  // locally (including its mutable payments); never hold a global runtime lock.
  std::mutex mutex;
  std::shared_ptr<const OpenedModelArtifacts> model;
  bool caller_prepared = false;
  std::optional<std::uint32_t> prepared_draft_vocab;
  // These catalog extents are node-lifetime high-water reservations. Reuse
  // them across retries/copies; each live build owns a separate local charge.
  std::shared_ptr<engine::ExecutionMetadataAllowance> metadata;
  std::shared_ptr<engine::ExecutionMetadataAllowance> stored_metadata;
  std::shared_ptr<engine::ExecutionMetadataAllowance> automatic_construction;
};

struct ComponentHold {
  // Shared immutable preparation and per-build working storage outlive every
  // source/spec copy below, including failures and independently held runners.
  std::shared_ptr<const OpenedModelArtifacts> prepared;
  std::shared_ptr<const ja::Artifact> active_target, active_drafter;
  std::unique_ptr<StartupArtifactPayment> structure_payment;
  // Refund this build's charge only after its graph/binding/backend owners die.
  std::shared_ptr<ConstructionCharge> automatic_construction;
  std::shared_ptr<engine::SharedCompilerAllowance> compiler;
  std::uint64_t compiler_bytes = 0, compiler_memo_bytes = 0;
  std::shared_ptr<ConstructionCharge> kv_encoding_charge;
  std::shared_ptr<ConstructionCharge> state_encoding_charge;
  std::shared_ptr<ConstructionCharge> setup_charge;
  std::unique_ptr<StoredBindingPayment> stored_payment;
  spec::ModelSpec spec;
  // Actual admitted semantic identities, captured before composition, draft
  // vocabulary narrowing and per-alias state representation transforms.
  std::array<base::Sha256Digest, spec::kMaxStages> numerical_semantics{};
  std::vector<spec::Source> sources;  // by artifact: the target's, the drafter's
  std::vector<std::span<const components::BoundTensor>> tables;
  std::vector<model::StateLayoutDerived> layouts;  // whole graph, by stage
  std::map<std::size_t, model::StateLayoutDerived> local_layouts;
  std::map<std::size_t, planner::Pipeline> pipelines;
  const model::StateLayoutDerived& ResidentLayout(std::size_t stage) const {
    auto it = local_layouts.find(stage);
    return it == local_layouts.end() ? layouts.at(stage) : it->second;
  }
  std::vector<model::Batching> batching;  // canonical component limits, by stage
  std::vector<const model::StateLayoutDerived*> stages;
  std::vector<spec::SourceValue> drafter_values;
  std::shared_ptr<const std::vector<std::int32_t>> draft_head_ids;
  std::uint32_t draft_head_rows = 0;
  // The tokenizer's vocabulary where the target's head is wider (RE-050):
  // no stage's greedy choice reads a row past it. 0: the heads' own rows.
  std::uint32_t choice_vocabulary = 0;
  // Each weight's place: its holding stage's artifact, whether it is
  // an expert array, and its resource's or array's index.
  using Place = ComponentWeightPlace;
  ComponentWeightPlaces place;
  std::map<ir::WeightRef, std::uint64_t> pitch;
  std::set<ir::WeightRef> variable_stride;
  std::unique_ptr<kernels::DeviceBackend> backend;
};
static_assert(sizeof(ComponentHold) <= 4096);  // StoredBindingBytes fixed owner inventory.

// Owned preparation phase. The actual stored/composed contracts supply every
// row, state and batching limit; no serving family supplies capabilities.
// `span_rows`: the widest bidirectional span the target's chunks carry (a
// vision LLM's media rows, D-129), which its sub-segmented window rings'
// slack holds (model::RingSlackRows); drafter stages take no spans.
Status PrepareComponentState(ComponentHold& hold, std::uint32_t context, std::uint32_t max_rows,
                             std::uint32_t span_rows) {
  hold.layouts.reserve(hold.spec.stages.size());
  hold.batching.reserve(hold.spec.stages.size());
  hold.stages.reserve(hold.spec.stages.size());
  for (std::size_t stage = 0; stage < hold.spec.stages.size(); ++stage) {
    auto layout = components::StageLayout(hold.spec, stage, context, max_rows,
                                          stage == 0 ? std::min(span_rows, max_rows) : 0U);
    if (!layout) return Error(layout.error());
    auto batching = components::StageBatching(hold.spec, stage);
    if (!batching) return Error(batching.error());
    const auto& source =
        hold.spec.stages[stage].artifact == 0 ? hold.active_target : hold.active_drafter;
    if (source && source->partition()) {
      const auto& partition = source->partition();
      auto instances = components::InstancesOf(hold.spec, stage);
      if (!instances) return Error(instances.error());
      planner::Pipeline pipeline{.stages = {{0, 1}}, .first_layer = {0}};
      // A stored PP cut is encoded by the component device lists. Infer
      // the boundary, then validate every choice against the rebuilt plan.
      for (std::uint32_t layer = 1; layer < instances->layers.size(); ++layer) {
        const auto& row = instances->layers[layer];
        if (row.empty()) continue;
        auto found = std::ranges::find(partition->choices, row.front().index,
                                       &ja::PartitionChoiceRecord::component);
        if (found != partition->choices.end() && found->devices.size() == 1 &&
            found->devices.front() == 1) {
          pipeline = {.stages = {{0}, {1}}, .first_layer = {0, layer}};
          break;
        }
      }
      if (pipeline.stages.size() == 2) {
        const auto& whole = *layout;
        const auto cut = pipeline.first_layer.back();
        auto local = components::StageLayout(hold.spec, stage, whole.context, whole.max_rows,
                                             whole.span_rows, partition->rank ? cut : 0U,
                                             partition->rank ? UINT32_MAX : cut);
        if (!local) return Error(local.error());
        hold.local_layouts.insert_or_assign(stage, std::move(*local));
      }
      hold.pipelines.emplace(stage, std::move(pipeline));
    }
    hold.layouts.push_back(std::move(*layout));
    hold.batching.push_back(*batching);
  }
  for (const auto& layout : hold.layouts) hold.stages.push_back(&layout);
  return {};
}

struct PreparedPlacement {
  std::vector<engine::LayerSlabs> slabs;
  std::uint32_t logit_width = 0;
};

std::uint64_t AddSat(std::uint64_t a, std::uint64_t b) {
  std::uint64_t out = 0;
  return __builtin_add_overflow(a, b, &out) ? std::numeric_limits<std::uint64_t>::max() : out;
}

std::uint64_t MulSat(std::uint64_t a, std::uint64_t b) {
  std::uint64_t out = 0;
  return __builtin_mul_overflow(a, b, &out) ? std::numeric_limits<std::uint64_t>::max() : out;
}

std::uint64_t ParamIntOr(const spec::ComponentRef& comp, std::string_view name,
                         std::uint64_t fallback = 0) {
  if (const spec::Param* p = comp.Find(name); p != nullptr) {
    if (const auto* v = std::get_if<std::int64_t>(&p->value); v != nullptr && *v > 0) {
      return static_cast<std::uint64_t>(*v);
    }
  }
  return fallback;
}

// Analytical upper bound on the peak activation/scratch workspace required by
// `setup` shapes on `spec`, including the 25% margin applied by ModelRunner::Setup
// and cuBLAS/kernel scratch. Overflow-safe (saturates to UINT64_MAX).
std::uint64_t AnalyticalSetupWorkspaceBound(const spec::ModelSpec& spec,
                                            std::span<const planner::StepShape> setup) {
  constexpr std::uint64_t kKernelWorkspace = std::uint64_t{64} << 20U;  // 64 MiB
  std::uint64_t peak = 0;
  for (std::size_t s = 0; s < spec.stages.size(); ++s) {
    const spec::Stage& stage = spec.stages[s];
    std::uint64_t max_rows = 0;
    std::uint64_t max_read_cells = 0;
    for (const planner::StepShape& shape : setup) {
      if (shape.stage != s) continue;
      max_rows = std::max<std::uint64_t>(max_rows, shape.rows());
      for (const planner::Segment& seg : shape.segments) {
        max_read_cells = std::max<std::uint64_t>(max_read_cells, seg.read_cells);
      }
    }
    if (max_rows == 0) continue;
    const std::uint64_t hidden = stage.stream.width;
    const std::uint64_t streams = std::max<std::uint64_t>(1, stage.stream.streams);
    std::uint64_t dense_inter = 0;
    std::uint64_t moe_inter_x_used = 0;
    std::uint64_t attn_width = 0;
    for (const spec::Layer& layer : stage.layers) {
      for (const spec::ComponentRef& comp : layer.components) {
        const std::uint64_t experts = ParamIntOr(comp, "experts");
        const std::uint64_t used = ParamIntOr(comp, "used", ParamIntOr(comp, "experts_used"));
        const std::uint64_t expert_inter =
            ParamIntOr(comp, "expert_hidden", ParamIntOr(comp, "expert_intermediate"));
        const std::uint64_t dense_w = ParamIntOr(
            comp, "hidden", ParamIntOr(comp, "intermediate", ParamIntOr(comp, "ffn_width")));
        if (experts > 1 && used > 0 && expert_inter > 0) {
          moe_inter_x_used = std::max(moe_inter_x_used, MulSat(used, expert_inter));
        }
        if (dense_w > 0) {
          dense_inter = std::max(dense_inter, dense_w);
        }
        const std::uint64_t heads = ParamIntOr(comp, "heads");
        const std::uint64_t key_dim = ParamIntOr(
            comp, "key_dim", ParamIntOr(comp, "head_dim", ParamIntOr(comp, "qk_nope_head_dim")));
        const std::uint64_t val_dim = ParamIntOr(comp, "value_dim", key_dim);
        const std::uint64_t kv_heads = ParamIntOr(comp, "kv_heads", heads);
        if (heads > 0 && key_dim > 0) {
          const std::uint64_t qkv =
              AddSat(MulSat(heads, key_dim), MulSat(kv_heads, AddSat(key_dim, val_dim)));
          attn_width = std::max(attn_width, qkv);
        }
      }
    }
    // Multi-stream residual (2x streams in F32) + single-stream working buffers
    // (4x BF16) + widest op scratch (BF16) + mask plane.
    const std::uint64_t stream_bytes =
        MulSat(max_rows, MulSat(hidden, AddSat(MulSat(MulSat(2U, streams), 4U), 8U)));
    const std::uint64_t dense_bytes = MulSat(MulSat(3U, max_rows), MulSat(dense_inter, 2U));
    const std::uint64_t moe_bytes = MulSat(MulSat(4U, max_rows), MulSat(moe_inter_x_used, 2U));
    const std::uint64_t attn_bytes = MulSat(max_rows, MulSat(attn_width, 2U));
    const std::uint64_t mask_bytes = std::min<std::uint64_t>(
        MulSat(max_rows, MulSat(max_read_cells, 2U)),
        static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()));
    const std::uint64_t op_peak = std::max({dense_bytes, moe_bytes, attn_bytes});
    const std::uint64_t stage_raw = AddSat(AddSat(stream_bytes, op_peak), mask_bytes);
    const std::uint64_t with_margin = AddSat(stage_raw, stage_raw / 4U);
    peak = std::max(peak, AddSat(with_margin, kKernelWorkspace));
  }
  return peak;
}

// Analytical estimate of working-set plan + expected graph bytes before
// ModelRunner::Setup lowers the setup shapes.
std::uint64_t AnalyticalWorkingSetPlanBytes(const spec::ModelSpec& spec,
                                            std::span<const planner::StepShape> setup) {
  constexpr std::uint64_t kPlanBytesPerShape = std::uint64_t{2} << 20U;  // 2 MiB
  constexpr std::uint64_t kLaunchesPerLayer = 24U;
  std::uint64_t total = 0;
  for (const planner::StepShape& shape : setup) {
    total = AddSat(total, kPlanBytesPerShape);
    if (shape.phase != planner::Phase::kPrefill && shape.stage < spec.stages.size()) {
      const std::uint64_t layers =
          std::max<std::uint64_t>(1U, spec.stages[shape.stage].layers.size());
      const std::uint64_t graph_est =
          MulSat(MulSat(layers, kLaunchesPerLayer), engine::kGraphNodeHostBytes);
      total = AddSat(total, graph_est);
    }
  }
  return total;
}

std::expected<PreparedPlacement, std::string> PrepareComponentPlacement(
    ComponentHold& hold, const ja::Artifact& artifact, const ja::Artifact* draft_artifact,
    StoredComponentBindings& bindings, std::span<const planner::StepShape> setup,
    [[maybe_unused]] bool indexed_masks, std::uint64_t total_state_bytes,
    std::uint64_t fixed_catalog_bytes, std::uint64_t node_budget) {
  // Each weight's place, by what the steps bind (the head's included;
  // a state-only prompt chunk binds a subset), and a head row's width:
  // its logits' (the head's vocabulary).
  // Native expert parts retain their 16-byte bases in each actual encoded
  // slab; this is byte alignment, independent of owner/expert counts.
  constexpr std::uint64_t kExpertAlignment = 16;
  std::vector<engine::LayerSlabs> placements;
  for (std::size_t a = 0; a < hold.sources.size(); ++a) {
    auto slabs = engine::ExpertSlabsOf(a == 0 ? artifact : *draft_artifact, kExpertAlignment);
    if (!slabs) return Error(slabs.error());
    placements.push_back(std::move(*slabs));
  }
  // A multi-stage composition's drafter may borrow a stage-0 resource (e.g.
  // token_embd.weight in embedding.projected / embedding.mtp) without
  // rows_on_demand; keep any such shared resource resident on GPU.
  if (draft_artifact != nullptr && !bindings.rows.empty()) {
    std::vector<ir::WeightRef> shared_with_drafter;
    auto checked = components::VisitWeightBindings(
        hold.spec, hold.tables,
        [&](const components::WeightBindingView& weight) -> std::expected<void, std::string> {
          if (weight.use_stage == 0 || weight.artifact != 0 || weight.ref.expert_array) {
            return {};
          }
          for (const auto& [name, role] : weight.parts) {
            const auto found = artifact.FindResource(name);
            if (!found) continue;
            for (const auto& row : bindings.rows) {
              if (hold.spec.stages.at(row.weight.stage).artifact == 0 && row.resource == *found) {
                shared_with_drafter.push_back(row.weight);
              }
            }
          }
          return {};
        });
    if (!checked) return Error(checked.error());
    if (!shared_with_drafter.empty()) {
      std::erase_if(bindings.rows, [&](const auto& row) {
        return std::ranges::contains(shared_with_drafter, row.weight);
      });
    }
  }
  // Greedy per-logical-table VMM residency: keep tables resident whenever
  // `base_weights + kept_tables + total_state_bytes + required_headroom <= node_budget`.
  {
    const std::uint64_t setup_workspace_bound = AnalyticalSetupWorkspaceBound(hold.spec, setup);
    const std::uint64_t working_set_plan_bytes = AnalyticalWorkingSetPlanBytes(hold.spec, setup);
    // `resident_budget` already excludes `kUncountedMargin` (when estimated
    // from AvailableMemoryBytes) or is the net catalog budget (when supplied
    // by the node/startup cap); never double-count `kDeviceUncountedMargin` on
    // top of `kUncountedMargin`.
    const std::uint64_t required_headroom = engine::RowTableRequiredHeadroom(
        fixed_catalog_bytes, setup_workspace_bound, working_set_plan_bytes, 0);
    bindings.rows = SelectPagedRowTables(hold.spec, artifact, draft_artifact, bindings.rows, setup,
                                         total_state_bytes, required_headroom, node_budget);
  }
  std::uint32_t logit_width = 0;
  {
    logit_width = bindings.logit_width;
    for (const auto& [key, place] : hold.place)
      if (place.array) {
        const auto& sl = placements.at(place.artifact);
        if (sl.variable_stride.at(place.index)) {
          hold.variable_stride.insert(key.first);
        } else {
          hold.pitch[key.first] = sl.pitch.at(place.index);
        }
      }
    for (const auto& row : bindings.rows) {
      const auto art_idx = hold.spec.stages.at(row.weight.stage).artifact;
      const ja::Artifact& owner = art_idx == 0 ? artifact : *draft_artifact;
      if (row.resource >= owner.resources().size()) {
        return Error("a paged row table names a resource outside its artifact");
      }
      if (owner.resources()[row.resource].is_external()) continue;
      placements.at(art_idx).places.at(owner.resources()[row.resource].group) =
          engine::GroupPlace::kNone;
    }
  }
  // The stored target's maps came from its validated component roles
  // above; only a speculating model traverses weight bindings to place its
  // drafter's weights.
  if (draft_artifact != nullptr) {
    auto visited = components::VisitWeightBindings(
        hold.spec, hold.tables,
        [&](const components::WeightBindingView& weight) -> std::expected<void, std::string> {
          if (logit_width == 0 && weight.head_rows > 0) {
            if (weight.head_rows >
                static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
              return Error(std::format("the head's {} logits a row", weight.head_rows));
            }
            logit_width = static_cast<std::uint32_t>(weight.head_rows);
          }
          if (weight.ref.stage == 0) return {};
          const auto art_idx = hold.spec.stages.at(weight.ref.stage).artifact;
          const ja::Artifact& a = *draft_artifact;
          for (const auto& [name, role] : weight.parts) {
            const auto found =
                weight.ref.expert_array ? a.FindExpertArray(name) : a.FindResource(name);
            if (!found) return Error(std::format("no weight part holds {}", name));
            hold.place[{weight.ref, role}] = {.artifact = static_cast<std::uint16_t>(art_idx),
                                              .array = weight.ref.expert_array,
                                              .index = *found};
            if (weight.ref.expert_array) {
              const auto& sl = placements.at(art_idx);
              if (sl.variable_stride.at(*found)) {
                hold.variable_stride.insert(weight.ref);
              } else {
                hold.pitch[weight.ref] = sl.pitch.at(*found);
              }
            }
          }
          return {};
        });
    if (!visited) return Error(visited.error());
  }
  if (logit_width == 0) return Error("the spec's target stage has no head");
  return PreparedPlacement{.slabs = std::move(placements), .logit_width = logit_width};
}

std::expected<std::unique_ptr<engine::StepSource>, std::string> SealComponentSources(
    ComponentHold& hold, const ComponentBuildOptions& options, const spec::PolicyRule& composition,
    bool forced, bool speculate, const spec::Mapping* drafter_mapping,
    const base::Sha256Digest& bound, std::uint32_t slots, std::uint32_t context,
    std::uint32_t verify_rows,
    const std::shared_ptr<const engine::NumericalDomain>& execution_domain,
    const ja::Artifact& artifact, const ja::Artifact* drafter, bool fp4_indexer,
    const Setting<std::string>& fp4_activation_encoding,
    const Setting<std::string>& fp8_activation_encoding, std::uint32_t yoco_keep_rows,
    std::span<const engine::RunnerConfig::RowTable> paged_rows) {
  // The target's policy: a harness's matched recipe or the rule admission
  // chose (AdmittedPolicy); where it chose none
  // (an approval's kNone, or no rule holds), the engine's default. Its
  // step source never chooses a rule again from its mapping.
  std::vector<std::shared_ptr<const planner::Assignment>> assignments(hold.spec.stages.size());
  for (std::size_t stage = 0; stage < assignments.size(); ++stage) {
    const auto index = hold.spec.stages[stage].artifact;
    const auto* source = index == 0 ? &artifact : drafter;
    if (!source) return Error("missing stage artifact");
    if (const auto& partition = source->partition(); partition && options.collective) {
      auto facts = options.collective->Facts();
      if (partition->world_size != 2 || facts.world_size != 2 || facts.rank != partition->rank)
        return Error("incompatible paired stage or provider");
      // Import pads each rank to the longest contiguous head range. Rebuild
      // those planning coordinates without changing the stored hash function.
      auto planning = hold.spec;
      if (!source->external_tables().empty()) {
        auto bytes = source->ReadMetadata(ja::kEngramMapFilename);
        if (!bytes) return Error(bytes.error().ToString());
        auto map = ja::ParseEngramMap(std::as_bytes(std::span(*bytes)));
        if (!map) return Error(map.error().ToString());
        for (auto& side : planning.stages[stage].side) {
          auto& src = side.source;
          if (src.kind != "side.ngram" || src.Find("offsets")) continue;
          const auto* layer =
              side.layers.size() == 1 ? map->FindLayer(side.layers.front()) : nullptr;
          if (!layer || layer->hash_cols() == 0 || layer->hash_cols() % 2)
            return Error("invalid paired Engram layer");
          const auto count = layer->hash_cols() / 2;
          const auto cut = layer->offsets[count];
          std::vector<std::uint64_t> boundaries(layer->offsets.begin(), layer->offsets.end());
          boundaries.push_back(layer->rows);
          auto rebased = ja::RebaseEngramHeads(boundaries, 2);
          if (!rebased) return Error(rebased.error());
          const auto stride = rebased->stride;
          const auto first = facts.rank * count;
          const auto base = layer->offsets[first];
          const auto end = facts.rank ? layer->rows : cut;
          for (const auto& weight : src.weights) {
            if (weight.role != "table") continue;
            auto res_index = source->FindResource(weight.tensor);
            if (!res_index || !source->resources()[*res_index].is_external())
              return Error("missing paired Engram resource");
            const auto& ref =
                source->external_tables()[*source->resources()[*res_index].external_table];
            if (ref.segments.size() != 1 || ref.segments.front().first_head != first ||
                ref.segments.front().head_count != count ||
                ref.segments.front().first_row != base ||
                ref.segments.front().valid_rows != end - base ||
                ref.rows != (source->cells().empty() ? stride : end - base) ||
                ref.segments.front().offsets.size() != count + 1)
              return Error("Engram shard differs from hash head range");
            for (std::size_t h = 0; h < count; ++h)
              if (ref.segments.front().offsets[h] != layer->offsets[first + h] - base)
                return Error("Engram shard differs from hash head offsets");
          }
          if (!source->cells().empty()) continue;
          src.params.push_back({"offsets", std::move(rebased->offsets)});
          src.params.push_back(
              {"vocab", std::vector<std::int64_t>(layer->primes.begin(), layer->primes.end())});
          src.params.push_back(
              {"multipliers",
               std::vector<std::int64_t>(layer->multipliers.begin(), layer->multipliers.end())});
          std::ranges::sort(src.params, {}, &spec::Param::name);
        }
      }
      auto model = planner::CellModelOf(*source, planning, static_cast<std::uint16_t>(stage),
                                        hold.tables.at(index));
      if (!model) return Error(model.error());
      // Reconstruct the entire assignment under one tie policy. Explicit
      // topologies and earlier imports can retain expert-first ties.
      const auto& pipeline = hold.pipelines.at(stage);
      const auto reconstruct = [&](bool prefer_columns) {
        return planner::ResolvePlacement(*model,
                                         {.devices = {{0, UINT64_MAX}, {1, UINT64_MAX}},
                                          .links = {{1, 0, 25e9, 2e-6}},
                                          .prefer_columns = prefer_columns},
                                         {.mode = options.placement, .pipeline = pipeline},
                                         source->index_digest());
      };
      const auto matches = [&](const planner::Assignment& plan) {
        std::size_t count = plan.embedding.has_value() + plan.side.size() +
                            plan.mixing.has_value() + plan.final_norm.has_value() +
                            plan.output.has_value();
        for (const auto& layer : plan.per_layer) count += layer.size();
        if (!source->cells().empty() &&
            (!plan.placement_sha256 ||
             base::ToHex(*plan.placement_sha256) != partition->assignment_sha256))
          return false;
        if (count != partition->choices.size()) return false;
        for (const auto& choice : partition->choices) {
          const auto* placed = plan.Find(choice.component);
          if (!placed || placed->option != choice.option || placed->devices != choice.devices)
            return false;
        }
        return true;
      };
      auto plan = reconstruct(true);
      if (!plan || !matches(*plan)) plan = reconstruct(false);
      if (!plan) return Error(plan.error());
      if (!matches(*plan)) return Error("stored partition differs from reconstructed assignment");
      assignments[stage] = std::make_shared<planner::Assignment>(std::move(*plan));
    }
  }
  planner::Policy target_policy;
  if (!composition.text.empty() || options.target_policy || forced) {
    auto parsed =
        planner::ParsePolicy(options.target_policy ? *options.target_policy : composition.text);
    if (!parsed) return Error(std::format("the target's policy: {}", parsed.error()));
    target_policy = std::move(*parsed);
  }
  // attention.mla's prompt form forced for a matched A/B of one binary
  // (ServingOptions::diagnostic_mla_prefill, validated by commands.cc), as
  // the target policy's options (planner/pattern.h mla_expanded_prefill), so
  // the plans' policy digest carries it. "measured" is the default.
  if (options.mla_prefill) {
    const auto add = [](std::vector<std::string>& names, std::string_view name) {
      if (!std::ranges::contains(names, name)) names.emplace_back(name);
    };
    if (*options.mla_prefill == "absorbed") {
      add(target_policy.disabled, "mla_expanded_prefill");
    } else if (*options.mla_prefill == "expanded") {
      // Forced over a policy that disabled the parent option too.
      std::erase(target_policy.disabled, "mla_expanded_prefill");
      add(target_policy.enabled, "mla_expanded_always");
    } else if (*options.mla_prefill != "measured") {
      return Error(std::format("unknown attention.mla prompt form {}", *options.mla_prefill));
    }
    planner::Canonicalize(target_policy);
  }
  std::optional<planner::Policy> drafter_policy;
  if (options.drafter_policy) {
    auto parsed = planner::ParsePolicy(*options.drafter_policy);
    if (!parsed) return Error(std::format("the drafter's policy: {}", parsed.error()));
    drafter_policy = std::move(*parsed);
  }
  const spec::PolicyContext drafter_policy_context =
      hold.sources.size() > 1
          ? spec::PolicyContext{hold.sources[1].architecture, hold.sources[1].container}
          : spec::PolicyContext{};
  if (!drafter_policy && forced && speculate) {
    // The forced route retains its shared fusion rules for the drafter,
    // but each stage's independent product policies come from its mapping.
    auto text = drafter_mapping ? spec::DefaultPolicy(*drafter_mapping, hold.drafter_values,
                                                      {.context = context, .slots = slots},
                                                      drafter_policy_context)
                                : std::expected<std::string_view, std::string>(std::string_view{});
    if (!text) return Error(text.error());
    auto own = text->empty() ? std::expected<planner::Policy, std::string>(planner::Policy{})
                             : planner::ParsePolicy(*text);
    if (!own) return Error(own.error());
    drafter_policy = target_policy;
    drafter_policy->products = own->products;
  }
  const auto backend = hold.backend->Backend();
  const bool fp4_device = (backend.Device().features & execution::kFp4Mma) != 0;
  const bool fp8_device = (backend.Device().features & execution::kHwFp8) != 0;
  // Each stage's numerical facts, from its own artifact. A block drafter's
  // injection runs in its target's steps; those products read the drafter's
  // weights, so the target's programs also carry the drafter's own facts for
  // them (planner::Policy::injected_numerical), never the target's.
  std::vector<std::shared_ptr<const planner::NumericalQualifications>> stage_numerics;
  for (std::size_t stage = 0; stage < hold.spec.stages.size(); ++stage) {
    const auto artifact_index = hold.spec.stages[stage].artifact;
    const auto& admitted_artifact = artifact_index == 0 ? artifact : *drafter;
    auto numerical =
        AdmittedNumerics(hold.spec, hold.sources.at(artifact_index), admitted_artifact.sources(),
                         hold.numerical_semantics[stage], {.context = context, .slots = slots},
                         static_cast<std::uint16_t>(stage), backend);
    if (!numerical) return Error(numerical.error());
    stage_numerics.push_back(std::move(*numerical));
  }
  // One injecting stage is carried (a composition holds one drafter). With
  // more than one, none is: every injected product stays on its exact
  // recipe, as an unqualified foreign-stage weight always does.
  std::uint16_t injecting = UINT16_MAX;
  unsigned injectors = 0;
  for (std::size_t stage = 1; stage < hold.spec.stages.size(); ++stage) {
    auto instances = components::InstancesOf(hold.spec, static_cast<std::uint16_t>(stage));
    if (instances && instances->embedding && instances->embedding->def->inject != nullptr) {
      injecting = static_cast<std::uint16_t>(stage);
      ++injectors;
    }
  }
  if (injectors != 1) injecting = UINT16_MAX;
  std::vector<std::unique_ptr<engine::ComponentStepSource>> sources;
  for (std::size_t stage = 0; stage < hold.spec.stages.size(); ++stage) {
    std::optional<planner::Policy> stage_policy;
    if (stage == 0 || forced) {
      stage_policy = target_policy;
    } else if (drafter_policy) {
      stage_policy = drafter_policy;
    }
    if (!stage_policy) {
      auto text =
          drafter_mapping
              ? spec::DefaultPolicy(*drafter_mapping, hold.drafter_values,
                                    {.context = context, .slots = slots}, drafter_policy_context)
              : std::expected<std::string_view, std::string>(std::string_view{});
      if (!text) return Error(text.error());
      auto parsed = text->empty() ? std::expected<planner::Policy, std::string>(planner::Policy{})
                                  : planner::ParsePolicy(*text);
      if (!parsed) return Error(parsed.error());
      stage_policy = std::move(*parsed);
    }
    const auto artifact_index = hold.spec.stages[stage].artifact;
    const auto& admitted_artifact = artifact_index == 0 ? artifact : *drafter;
    stage_policy->products.fp4_indexer = fp4_indexer;
    // FP4 weights' activations (D-130 as amended by G6a, Fp4Activations and
    // Mxfp8Activations): MXFP4 weights' at MXFP8 and NVFP4 weights' at Q8_1
    // unless the alias chooses "q8_1" or the lossy FP4 packing; no mapping
    // sets either. Unset, a drafter stage keeps FP4 packing: verification
    // decides every token, so its numerics change only acceptance and speed.
    if (Fp4Activations(fp4_activation_encoding,
                       hold.spec.stages[stage].role == spec::StageRole::kDrafter,
                       HoldsFp4Weights(admitted_artifact), fp4_device))
      stage_policy->products.fp4_activations = true;
    // Or MXFP8 activations for MXFP4 weights' block-scaled MMA (G6a).
    else if (Mxfp8Activations(fp4_activation_encoding,
                              hold.spec.stages[stage].role == spec::StageRole::kDrafter,
                              HoldsMxfp4Weights(admitted_artifact), fp4_device))
      stage_policy->products.mxfp8_activations = true;
    // The checkpoint's declared W4A4 (D-130's carve-out, its own arithmetic,
    // not a lossy mode): its dense NVFP4 products may take the W4A4 GEMM and
    // its MoE the declared W4A4 grouped forms, on a device with FP4 MMA.
    if (fp4_device && HoldsDeclaredFp4Matrices(admitted_artifact))
      stage_policy->products.declared_fp4_inputs = true;
    // The checkpoint's declared W8A8 for block-FP8 weights (FP8P), unless
    // the alias's fp8_activation_encoding is "bf16".
    if (DeclaredFp8Inputs(fp8_activation_encoding, HoldsDeclaredFp8Matrices(admitted_artifact),
                          fp8_device))
      stage_policy->products.declared_fp8_inputs = true;
    stage_policy->numerical = stage_numerics[stage];
    if (stage == 0 && injecting != UINT16_MAX) {
      stage_policy->injected_numerical = stage_numerics[injecting];
      stage_policy->injected_stage = injecting;
    } else if (stage > 0 && !stage_numerics.empty() &&
               hold.spec.stages[stage].role == spec::StageRole::kDrafter) {
      stage_policy->injected_numerical = stage_numerics[0];
      stage_policy->injected_stage = 0;
    }
    const bool paged_embedding =
        stage == 0 && hold.spec.stages[0].embedding.has_value() &&
        std::ranges::any_of(paged_rows, [](const engine::RunnerConfig::RowTable& row) {
          return row.weight.stage == 0 && row.weight.component == 0;
        });
    std::function<std::expected<void, std::string>(std::uint32_t, std::span<const std::int32_t>,
                                                   std::uint32_t, std::span<std::int32_t>)>
        external_side_rows;
    const bool needs_engram_map =
        std::ranges::any_of(hold.spec.stages.at(stage).side, [](const spec::SideInput& s) {
          const auto* dead = s.source.Find("dead_cuts_media");
          return s.source.kind == "side.ngram" && dead != nullptr &&
                 std::holds_alternative<bool>(dead->value) && std::get<bool>(dead->value) &&
                 s.source.Find("multipliers") == nullptr;
        });
    if (needs_engram_map) {
      const auto& stage_art =
          hold.spec.stages.at(stage).artifact == 0 ? hold.active_target : hold.active_drafter;
      if (!stage_art) return Error("artifact missing for external Engram token map");
      auto map_bytes = stage_art->ReadMetadata(artifact::kEngramMapFilename);
      if (!map_bytes) {
        return Error(std::format("missing or invalid {}: {}", artifact::kEngramMapFilename,
                                 map_bytes.error().ToString()));
      }
      auto parsed = artifact::ParseEngramMap(std::as_bytes(std::span(*map_bytes)));
      if (!parsed) {
        return Error(
            std::format("invalid {}: {}", artifact::kEngramMapFilename, parsed.error().ToString()));
      }
      auto shared_map = std::make_shared<const artifact::EngramMap>(std::move(*parsed));
      const auto rank =
          assignments.at(stage) ? std::optional(options.collective->Facts().rank) : std::nullopt;
      external_side_rows = [shared_map, rank](
                               std::uint32_t layer_id, std::span<const std::int32_t> history,
                               std::uint32_t position,
                               std::span<std::int32_t> out) -> std::expected<void, std::string> {
        if (rank)
          return artifact::ComputePairedEngramRows(*shared_map, layer_id, history, position, *rank,
                                                   out);
        return artifact::ComputeEngramRowsForLayer(*shared_map, layer_id, history, position, out);
      };
    }
    auto made = engine::ComponentStepSource::Create(
        {.spec = &hold.spec,
         .stage = static_cast<std::uint16_t>(stage),
         .bindings = {.tensors = hold.tables.at(hold.spec.stages.at(stage).artifact),
                      .state = &hold.layouts.at(stage),
                      .stages = hold.stages,
                      .artifacts = hold.tables},
         .assignment = assignments.at(stage),
         .fits_weight =
             [&hold](const ir::WeightRef& ref, const format::PartExtent& part) {
               auto it = hold.place.find({ref, part.role});
               if (it == hold.place.end()) return false;
               const auto& p = it->second;
               const auto& owner = p.artifact == 0 ? hold.active_target : hold.active_drafter;
               if (!owner) return false;
               if (!p.array) return part.bytes <= owner->resources()[p.index].bytes.value();
               const auto& array = owner->expert_arrays()[p.index];
               if (!array.count || part.bytes % array.count) return false;
               return part.bytes / array.count <= array.slice_bytes.value();
             },
         .max_verify_rows = verify_rows,
         .collective = assignments.at(stage) ? options.collective : nullptr,
         .bound_digest = bound,
         .vocabulary = hold.choice_vocabulary,
         .windowed_spans = stage == 0 && options.injected_prompts && options.windowed_spans,
         .yoco_keep_rows =
             stage == 0 && yoco_keep_rows != 0 ? std::optional{yoco_keep_rows} : std::nullopt,
         .paged_embedding = paged_embedding,
         .mapping = stage == 0 ? nullptr : drafter_mapping,
         .policy_context = {hold.sources.at(artifact_index).architecture,
                            hold.sources.at(artifact_index).container},
         .values = stage == 0 ? std::span<const spec::SourceValue>{}
                              : std::span<const spec::SourceValue>(hold.drafter_values),
         .slots = slots,
         // A drafter stage: the diagnostic's policy, else a forced
         // admitted recipe's (the target's), else its mapping's.
         .policy = std::move(stage_policy),
         .backend = backend,
         .execution_domain = execution_domain,
         // Actual programs report capture safety; eager-only implementations
         // remain eligible without disabling capture of ordinary programs.
         .require_capture = false,
         .validate_program = options.validate_program,
         .compiler = hold.compiler,
         .compiler_bytes = hold.compiler_bytes,
         .compiler_memo_bytes = hold.compiler_memo_bytes,
         .external_side_rows = std::move(external_side_rows)});
    if (!made) return Error(made.error());
    sources.push_back(std::move(*made));
  }
  std::unique_ptr<engine::StepSource> step_source;
  if (sources.size() == 1) {
    step_source = std::move(sources.front());
  } else {
    auto staged = engine::StagedStepSource::Create(std::move(sources));
    if (!staged) return Error(staged.error());
    step_source = std::move(*staged);
  }
  return step_source;
}

struct PreparedServing {
  std::shared_ptr<ComponentHold> hold;
  std::unique_ptr<engine::StepSource> source;
  std::vector<engine::LayerSlabs> placements;
  std::vector<engine::RunnerConfig::RowTable> rows;
  std::vector<planner::StepShape> setup;
  engine::DecodingMode mode;
  LlmServingPolicy policy;
  base::Sha256Digest bound;
  std::uint32_t logit_width = 0, verify_rows = 0, branch_depth = 0;
  std::uint64_t row_table_budget = 0;
  std::optional<std::uint64_t> row_table_host_budget;
  std::shared_ptr<const ja::Artifact> target_artifact;
};

std::expected<LlmBuildParts, std::string> AssembleComponentParts(
    const fs::path& store, std::string_view id, std::string_view drafter_id,
    [[maybe_unused]] int index, const ModelSettings& settings, const spec::ServingRecipe& recipe,
    const ComponentBuildOptions& options,
    const std::shared_ptr<engine::ExecutionMetadataAllowance>& metadata, PreparedServing built) {
  auto* held = built.hold.get();
  const auto& target = held->ResidentLayout(0);
  const auto slots = built.policy.owners();
  const auto read_align = built.policy.read_align();
  const auto chunk = target.max_rows;
  const bool speculate =
      built.mode.kind == engine::DecodingMode::Kind::kSpeculative && !built.mode.drafters.empty();
  const bool history = built.mode.kind == engine::DecodingMode::Kind::kSpeculative &&
                       built.mode.drafters.empty() && built.mode.history_depth != 0;
  auto weights = std::make_unique<engine::PagedWeights>();
  if (auto opened = weights->Open(built.target_artifact, store / id); !opened)
    return Error(opened.error());
  engine::PagedWeights* paged = weights.get();
  engine::PagedWeights* drafter_paged = nullptr;
  LlmBuildParts parts;
  parts.execution_metadata = metadata;
  if (built.hold->automatic_construction) {
    // Report this build's funded footprint, never the shared pool's aggregate.
    parts.startup_host_bytes = built.hold->automatic_construction->bytes;
    parts.startup_cap = options.automatic_startup_cap;
  }
  parts.config.slots = {.model = settings.name,
                        .slots = slots,
                        .stages = {{.name = "target", .layout = target, .read_align = 0}},
                        .spec = built.bound,
                        .read_align = read_align,
                        .read_buckets = built.policy.read_buckets(),
                        .spill_place = {},
                        .spill_directory = {},
                        .invalidate = {},
                        .drop_plans = {}};
  parts.config.weights.push_back({.weights = std::move(weights),
                                  .places = std::move(built.placements[0].places),
                                  .slabs = std::move(built.placements[0].slabs)});
  // Always expose the checked physical-part callback. Kernel candidates,
  // rather than a model-table scan, decide which representation they read.
  parts.config.split_expert_parts = true;
  parts.config.row_tables = std::move(built.rows);
  parts.config.external_table_roots.push_back(store);
  parts.config.row_table_budget = built.row_table_budget;
  parts.config.row_table_host_budget = built.row_table_host_budget;
  parts.config.capture_first_phases = (1U << static_cast<unsigned>(planner::Phase::kVerify)) |
                                      (1U << static_cast<unsigned>(planner::Phase::kDraft)) |
                                      (1U << static_cast<unsigned>(planner::Phase::kDecode));
  parts.config.automatic_capture_phases &= ~(1U << static_cast<unsigned>(planner::Phase::kPrefill));
  if (speculate) {
    parts.config.slots.stages.push_back(
        {.name = built.hold->spec.stages.at(1).name, .layout = built.hold->ResidentLayout(1)});
    if (!held->active_drafter) return Error("missing prepared drafter artifact");
    auto dweights = std::make_unique<engine::PagedWeights>();
    if (auto opened = dweights->Open(held->active_drafter, store / drafter_id); !opened)
      return Error(opened.error());
    drafter_paged = dweights.get();
    parts.config.weights.push_back({.weights = std::move(dweights),
                                    .places = std::move(built.placements[1].places),
                                    .slabs = std::move(built.placements[1].slabs)});
    parts.config.max_verify_rows = built.verify_rows;
    parts.mode = std::move(built.mode);
    if (!parts.mode.drafters.empty() && parts.mode.drafters.front().device_sampling) {
      parts.config.max_sampled_draft_rows = parts.mode.drafters.front().max_depth;
      parts.config.draft_logit_width = built.logit_width;
    }
  }
  if (history) {
    parts.config.max_verify_rows = built.verify_rows;
    parts.mode = std::move(built.mode);
  }
  if (speculate || history) {
    execution::AdaptiveWaveMode::Costs costs{};
    for (std::size_t i = 0; i < settings.wave_costs.value.size() && i + 1 < costs.size(); ++i)
      costs[i + 1] = settings.wave_costs.value[i];
    auto force = execution::AdaptiveWaveMode::Force::kNone;
    if (settings.wave_form.value == config::WaveForm::kPlain) {
      force = execution::AdaptiveWaveMode::Force::kPlain;
    } else if (settings.wave_form.value == config::WaveForm::kSpeculative) {
      force = execution::AdaptiveWaveMode::Force::kSpeculative;
    }
    // The shared composer admits full per-owner verifies or separates them;
    // it has no legacy fixed sixteen-row lane that truncates each owner.
    parts.wave_mode.emplace(costs, force);
    // A recorded (or configured) probe charge: in force until the service's
    // own first charged pair (AdaptiveWaveMode::RecordedCharge).
    for (std::size_t i = 0; i < settings.probe_charges.value.size() && i + 1 < costs.size(); ++i)
      if (settings.probe_charges.value[i] > 0)
        parts.wave_mode->RecordedCharge(static_cast<std::uint32_t>(i + 1),
                                        settings.probe_charges.value[i]);
    // A recorded (or configured) greedy average: the service starts in the
    // form it prefers at each costed width (after the charges, which set
    // the probe interval on leaving speculation).
    for (std::size_t i = 0; i < settings.wave_kept.value.size() && i + 1 < costs.size(); ++i)
      if (settings.wave_kept.value[i] > 0)
        parts.wave_mode->RecordedKept(static_cast<std::uint32_t>(i + 1),
                                      settings.wave_kept.value[i]);
  }
  parts.config.setup_shapes = std::move(built.setup);
  parts.config.kernel_memory = engine::BackendKernelMemory(*held->backend, settings.name);
  parts.config.prepare =
      [held](std::span<const std::uint64_t> bases) -> std::expected<void, std::string> {
    return held->backend->BindWorkspaces(bases);
  };
  parts.config.retire = [held] { held->backend->ReleaseWorkspaces(); };
  // The backend's lanes are sized from the widest lane scratch the setup
  // measured (D-102), and funded beside the measured stream scratch.
  parts.config.size_lanes = [held](std::uint64_t per_lane) {
    return held->backend->SizeLanes(per_lane);
  };
  parts.config.launch = [held](providers::AddressRange pool)
      -> std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> {
    if (pool.size.value() == 0) return Error("a launch needs a pool");
    return held->backend->Launch(pool);
  };
  parts.config.weight_address = [held, paged, drafter_paged](
                                    const ir::WeightRef& ref,
                                    format::PartRole role) -> std::uint64_t {
    const auto at = held->place.find({ref, role});
    if (at == held->place.end()) return 0;
    const ComponentHold::Place& p = at->second;
    const auto* owner = p.artifact == 0 ? paged : drafter_paged;
    if (owner == nullptr) return 0;
    return p.array ? owner->array_address(p.index) : owner->resource_address(p.index);
  };
  parts.source = std::move(built.source);
  parts.caps = built.policy.batching();
  parts.logit_width = built.logit_width;
  parts.device_greedy = built.policy.device_tokens();
  parts.device_sampling = built.policy.device_sampling();
  parts.device_verify = built.policy.device_tokens();
  parts.branch_depth = built.branch_depth;
  parts.prefill = {.chunk_rows = chunk,
                   .lookahead = built.policy.lookahead(),
                   .capture_ahead = built.policy.capture_ahead(),
                   .prepare_ahead = built.policy.prepare_ahead(),
                   .state_only = built.policy.state_only()};
  parts.architecture = settings.architecture;
  parts.chat = {
      .thinking = recipe.chat_thinking,
      .tools = recipe.chat_tools,
      .stops = std::vector<std::string>(recipe.chat_stops.begin(), recipe.chat_stops.end()),
      .default_thinking = recipe.default_thinking};
  if (!built.target_artifact->cells().empty() && built.target_artifact->partition()) {
    const auto& part = *built.target_artifact->partition();
    parts.config.slots.spec =
        base::Sha256().Update(base::ToHex(built.bound)).Update(part.assignment_sha256).Finish();
  }
  parts.target_artifact = std::move(built.target_artifact);
  parts.keep = std::move(built.hold);
  return parts;
}

}  // namespace

LlmBuild ComponentLlmBuild(engine::PagedNode& node, fs::path store, const config::ModelEntry& entry,
                           int index, ComponentBuildOptions options) {
  options.placement = entry.Text("placement").value_or("auto");
  auto preparation = std::make_shared<ComponentPreparation>();
  preparation->caller_prepared = options.prepared != nullptr;
  preparation->model = std::move(options.prepared);
  return [&node, store = std::move(store), entry, preparation = std::move(preparation),
          id = entry.artifact.value_or(""), drafter_id = entry.drafter.value_or(""), index,
          options = std::move(options)](
             const ModelSettings& settings) mutable -> std::expected<LlmBuildParts, std::string> {
    std::scoped_lock construction_lock(preparation->mutex);
    auto& metadata = preparation->metadata;
    auto& stored_metadata = preparation->stored_metadata;
    // The architecture's serving recipe (its mapping's data or the default
    // target LLM recipe, spec/mapping.h).
    const auto* recipe_ptr = RecipeOf(settings.architecture, settings.container);
    const auto& recipe = recipe_ptr ? *recipe_ptr : spec::kDefaultServingRecipe;
    const auto metadata_cap =
        [&node, startup_cap =
                    options.automatic_startup_cap]() -> std::expected<std::uint64_t, std::string> {
      if (startup_cap != 0) {
        return EffectiveStartupMetadataCap(startup_cap, node.open_for_setup(), node.host_counted(),
                                           node.token_charged(), node.request_charged());
      }
      if (!node.open_for_setup()) return node.budget().value();
      // A stopped diagnostic has no execution budget yet. Physical headroom
      // bounds admission; Start still enforces its eventual configured cap.
      const auto available = platform::AvailableMemoryBytes().value_or(0);
      const auto occupied = node.catalog().OccupancyOf(node.domain()).Total().value();
      std::uint64_t cap = 0;
      if (available <= kUncountedMargin ||
          __builtin_add_overflow(occupied, available - kUncountedMargin, &cap))
        return Error("execution metadata lacks bounded physical headroom");
      return EffectiveStartupMetadataCap(cap, /*open_for_setup=*/true, node.host_counted(),
                                         node.token_charged(), node.request_charged());
    };
    const auto charge_metadata =
        [&node, metadata_cap, limit = options.execution_metadata_cap_bytes](
            const std::shared_ptr<engine::ExecutionMetadataAllowance>& paid, std::uint64_t bytes) {
          if (!paid) return false;
          const auto overhead = engine::ExecutionMetadataAllowance::OverheadBytes();
          if (limit != 0 && (limit < overhead || paid->used() > limit - overhead ||
                             bytes > limit - overhead - paid->used()))
            return false;
          auto cap = metadata_cap();
          return cap && serving_support::ChargeExecutionMetadata(paid, bytes, &node, *cap);
        };
    const auto admit_metadata = [&node, metadata_cap,
                                 limit = options.execution_metadata_cap_bytes]()
        -> std::expected<std::shared_ptr<engine::ExecutionMetadataAllowance>, std::string> {
      const auto bytes = engine::ExecutionMetadataAllowance::OverheadBytes() + 1;
      if (limit != 0 && bytes > limit) return Error("execution metadata cap cannot fund its owner");
      auto cap = metadata_cap();
      if (!cap) return Error(cap.error());
      return serving_support::AdmitExecutionMetadata(node, bytes, *cap);
    };
    // All LLMs use the same declared backend and admitted source route.
    // Configuration is validated against actual artifacts/layouts below;
    // it cannot grant numerical transformations or execution capability.
    if (settings.context.value == 0 || settings.prefill_chunk.value == 0 ||
        settings.max_slots.value == 0 || settings.max_slots.value > Llm::kMaxBranches)
      return Error("component serving needs positive context/chunk and a bounded owner count");
    if (settings.speculation.value && drafter_id.empty())
      return Error("component speculation needs an owned drafter artifact");
    auto prepared = preparation->model;
    if (prepared && !preparation->caller_prepared && !drafter_id.empty() &&
        preparation->prepared_draft_vocab != settings.draft_vocab.value) {
      prepared.reset();
    }
    if (!prepared) {
      // Diagnostics take the same path as Server::Start. A failed admission or
      // funding attempt is not cached, so a later resource/I/O retry is valid.
      // Diagnostic callers have no Server bootstrap. Pay the bounded artifact
      // readers before Open; retained preparation receives its own payment
      // before this transient parser loan is released.
      auto parser_bytes = StartupBootstrapBytes(1);
      auto parser_cap = metadata_cap();
      if (!parser_bytes) return Error(parser_bytes.error());
      if (!parser_cap) return Error(parser_cap.error());
      auto parser =
          StartupArtifactPayment::Admit(node.catalog(), node.domain(), *parser_bytes, *parser_cap,
                                        platform::AvailableMemoryBytes().value_or(0));
      if (!parser) return Error(parser.error());
      auto owner = std::make_shared<OpenedModelArtifacts>();
      auto configured = entry;
      configured.overrides["kv_cache_encoding"] = settings.kv_cache_encoding.value;
      configured.overrides["draft_vocab"] = std::int64_t{settings.draft_vocab.value};
      const StartupArtifactFunder funder = [&](const ja::Artifact& target,
                                               const ja::Artifact* drafter) {
        auto bytes = StartupModelBytes(target, drafter);
        auto cap = metadata_cap();
        if (!bytes)
          return std::expected<std::unique_ptr<StartupArtifactPayment>, std::string>(
              Error(bytes.error()));
        if (!cap)
          return std::expected<std::unique_ptr<StartupArtifactPayment>, std::string>(
              Error(cap.error()));
        return StartupArtifactPayment::Admit(node.catalog(), node.domain(), *bytes, *cap,
                                             platform::AvailableMemoryBytes().value_or(0));
      };
      auto facts = ReadArtifactFacts(configured, store, owner.get(), funder, options.dev_pair);
      if (!facts) return Error(facts.error());
      if (settings.speculation.value && !owner->composition)
        return Error(facts->composed_spec_error);
      // Plain serving may tolerate a drafter composition refusal. Use that
      // target for this build, but do not memoize a failed optional preparation.
      // A later speculative attempt can retry transient selected-head I/O.
      prepared = owner;
      if (!owner->drafter || owner->composition) {
        preparation->model = std::move(owner);
        preparation->prepared_draft_vocab = settings.draft_vocab.value;
      }
    }
    if (prepared->target && prepared->target->cells().empty() && options.placement != "auto" &&
        (prepared->target->partition().has_value() == (options.placement == "single")))
      return Error("requested placement differs from installed artifact");
    if (!prepared->payment || !prepared->target ||
        (prepared->target->id() != id &&
         (!(prepared->target->partition() || !prepared->target->cells().empty()) ||
          prepared->target->content_digest() != id)) ||
        !prepared->target_admission ||
        (!drafter_id.empty() &&
         (!prepared->drafter ||
          (prepared->drafter->id() != drafter_id &&
           (!(prepared->drafter->partition() || !prepared->drafter->cells().empty()) ||
            prepared->drafter->content_digest() != drafter_id)) ||
          !prepared->drafter_admission)))
      return Error("prepared model differs from its configured artifacts/admissions");
    const auto* pre_admitted = &*prepared->target_admission;
    CellStage target_stage{.view = {prepared, &*prepared->target},
                           .path = store / id,
                           .model = settings.speculation.value && prepared->composition
                                        ? &prepared->composition->model()
                                        : &pre_admitted->model,
                           .source = &pre_admitted->source};
    CellStage draft_stage{};
    if (prepared->drafter && (settings.speculation.value || prepared->drafter->partition())) {
      draft_stage.view = {prepared, &*prepared->drafter};
    }
    if (auto ok = ActivateStages(
            target_stage, draft_stage, options.placement, options.dev_pair,
            options.collective ? std::optional(options.collective->Facts().rank) : std::nullopt);
        !ok)
      return Error(ok.error());
    auto artifact = std::move(target_stage.view);
    auto active_drafter = std::move(draft_stage.view);
    auto structure_bytes = StartupStructureBytes(
        *artifact, settings.speculation.value ? active_drafter.get() : nullptr);
    if (!structure_bytes) return Error(structure_bytes.error());
    auto structure_cap = metadata_cap();
    if (!structure_cap) return Error(structure_cap.error());
    auto structure_payment =
        StartupArtifactPayment::Admit(node.catalog(), node.domain(), *structure_bytes,
                                      *structure_cap, platform::AvailableMemoryBytes().value_or(0));
    if (!structure_payment) return Error(structure_payment.error());

    if (settings.architecture != artifact->model().architecture ||
        settings.container != artifact->model().container)
      return Error("resolved architecture/container differs from the opened artifact");
    // The artifact's prerequisites are admitted before its spec, component
    // parameters or role maps are parsed or copied (a v1 artifact's alone:
    // D-118); those are admitted once in preparation. Each independent
    // build funds the mutable bindings it retains.
    std::unique_ptr<StoredBindingPayment> stored_payment;
    {
      auto bytes = StoredBindingBytes(*artifact);
      if (!bytes) return Error(bytes.error());
      if (!stored_metadata) {
        auto paid = admit_metadata();
        if (!paid) return Error(paid.error());
        stored_metadata = std::move(*paid);
      }
      // Reserve capacity for this build beside every still-live binding owner.
      // Create takes the charge itself; the local mutex excludes another
      // constructor between this capacity admission and that transfer.
      if (!charge_metadata(stored_metadata, *bytes))
        return Error("stored binding metadata allowance is insufficient");
      stored_metadata->Release(*bytes);
      auto paid = StoredBindingPayment::Create(*artifact, stored_metadata);
      if (!paid) return Error(paid.error());
      stored_payment = std::move(*paid);
    }
    auto hold = std::make_shared<ComponentHold>();
    hold->prepared = prepared;
    hold->active_target = artifact;
    hold->active_drafter = active_drafter;
    hold->structure_payment = std::move(*structure_payment);
    hold->stored_payment = std::move(stored_payment);
    std::optional<StoredComponentBindings> stored_bindings;
    std::optional<spec::PolicyRule> stored_policy;
    std::expected<spec::ModelSpec, std::string> synthesized;
    {
      std::optional<std::pair<spec::ModelSpec, spec::Source>> pre_read;
      pre_read.emplace(pre_admitted->model, pre_admitted->source);
      auto bindings =
          ReadStoredComponents(*artifact, std::move(hold->stored_payment), std::move(pre_read));
      if (!bindings) return Error(bindings.error());
      stored_bindings.emplace(std::move(*bindings));
      if (settings.context.value == 0 ||
          settings.context.value > stored_bindings->model.stages.front().context)
        return Error("resolved context exceeds the admitted stored spec");
      // Admission belongs to the immutable preparation; execution policy and
      // physical placements still validate this build's actual envelope.
      hold->numerical_semantics[0] = stored_bindings->model.Digest();
      auto policy =
          AdmittedPolicy(stored_bindings->model, stored_bindings->source, pre_admitted->approval,
                         {.context = settings.context.value, .slots = settings.max_slots.value});
      if (!policy) return Error(policy.error());
      stored_policy = *policy;
      if (auto checked = CheckStoredTables(*artifact, stored_bindings->model); !checked)
        return Error(checked.error());
      hold->stored_payment = std::move(stored_bindings->payment);
      synthesized = std::move(stored_bindings->model);
      hold->sources.push_back(std::move(stored_bindings->source));
      hold->place = std::move(stored_bindings->places);
    }
    const auto target_vocabulary = stored_bindings->logit_width;
    if (!target_vocabulary) return Error("target stored head has no vocabulary rows");
    // The tokenizer and chat template, for Llm::Setup to adopt (funded as
    // Llm::UseChatAssets funds its own read), read before any step is built
    // so that a head wider than the tokenizer chooses within its vocabulary
    // (RE-050): no padding row is then a device's choice. A failed read is
    // Setup's to report, as when it reads them itself.
    std::unique_ptr<StartupArtifactPayment> chat_reader;
    std::optional<std::expected<ChatAssets, std::string>> chat_assets;
    if (options.chat_assets) {
      if (options.automatic_startup_cap != 0) {
        auto bytes = ChatReaderBytes();
        if (!bytes) return Error(bytes.error());
        if (!options.chat_reader.Covers(node.catalog(), node.domain(), *bytes)) {
          auto paid = StartupArtifactPayment::AdmitReader(
              node.catalog(), node.domain(), *bytes, options.automatic_startup_cap,
              platform::AvailableMemoryBytes().value_or(0));
          if (!paid) return Error(paid.error());
          chat_reader = std::move(*paid);
        }
      }
      chat_assets = ReadChatAssets(*artifact, entry);
      if (*chat_assets) {
        const auto tokens = (*chat_assets)->spec.tokens.size();
        if (tokens != 0 && tokens < target_vocabulary)
          hold->choice_vocabulary = static_cast<std::uint32_t>(tokens);
      }
    }
    // The drafter, a stage of its own, when the model speculates.
    const bool speculate = !drafter_id.empty() && settings.speculation.value;
    const ja::Artifact* drafter = nullptr;
    const spec::Mapping* drafter_mapping = nullptr;
    if (speculate) {
      drafter = active_drafter.get();
      drafter_mapping = ComposedDrafterMapping(*drafter);
      if (!prepared->composition)
        return Error("prepared model has no admitted drafter composition");
      if (auto envelope = ComponentDrafterEnvelope(
              {.context = settings.context.value, .slots = settings.max_slots.value});
          !envelope)
        return Error(envelope.error());
      const auto& composition = *prepared->composition;
      if (auto checked = composition.CheckBinding(*artifact, *drafter, *synthesized,
                                                  target_vocabulary, settings.draft_vocab.value);
          !checked)
        return Error(checked.error());
      hold->spec = composition.model();
      hold->numerical_semantics[1] = composition.numerical_semantic();
      hold->draft_head_rows = composition.vocabulary().value_or(0);
      hold->draft_head_ids = composition.head_ids();
      hold->sources.push_back(prepared->drafter_admission->source);
    } else {
      hold->spec = std::move(*synthesized);
    }
    // The alias's recurrent state encoding (Q35-C8), before the KV
    // encoding's transform, as ArtifactFactsOf applies them.
    if (settings.recurrent_state_encoding.source == SettingSource::kOverride) {
      const auto recurrent =
          components::RecurrentStateEncodingOf(settings.recurrent_state_encoding.value);
      if (!recurrent) return Error("unsupported recurrent state encoding");
      auto bytes = components::RecurrentStateEncodingBytes(hold->spec);
      if (!bytes) return Error(bytes.error());
      if (*bytes != 0) {
        if (!metadata) {
          auto admitted = admit_metadata();
          if (!admitted) return Error(admitted.error());
          metadata = std::move(*admitted);
        }
        if (!charge_metadata(metadata, *bytes))
          return Error("recurrent state source metadata allowance is insufficient");
        hold->state_encoding_charge = std::make_shared<ConstructionCharge>();
        hold->state_encoding_charge->allowance = metadata;
        hold->state_encoding_charge->bytes = *bytes;
      }
      if (auto configured = components::ApplyRecurrentStateEncoding(hold->spec, *recurrent);
          !configured)
        return Error(configured.error());
    }
    if (settings.kv_cache_encoding.value != "f16") {
      const auto kv_encoding = components::KvCacheEncodingOf(settings.kv_cache_encoding.value);
      if (!kv_encoding) return Error("unsupported KV encoding");
      auto bytes = components::KvCacheEncodingBytes(hold->spec, *kv_encoding);
      if (!bytes) return Error(bytes.error());
      if (!metadata) {
        auto admitted = admit_metadata();
        if (!admitted) return Error(admitted.error());
        metadata = std::move(*admitted);
      }
      if (!charge_metadata(metadata, *bytes))
        return Error("quantized KV source metadata allowance is insufficient");
      hold->kv_encoding_charge = std::make_shared<ConstructionCharge>();
      hold->kv_encoding_charge->allowance = metadata;
      hold->kv_encoding_charge->bytes = *bytes;
      if (auto configured = components::ApplyKvCacheEncoding(hold->spec, *kv_encoding, *bytes);
          !configured)
        return Error(configured.error());
    } else if (auto configured =
                   components::ApplyKvCacheEncoding(hold->spec, format::Encoding::kF16, 0);
               !configured) {
      return Error(configured.error());
    }
    for (const spec::Source& s : hold->sources) hold->tables.emplace_back(s.tensors);
    if (auto valid = components::ValidateSpec(hold->spec, hold->tables); !valid) {
      return Error(valid.error());
    }
    if (options.automatic_startup_cap != 0) {
      // Component families use the same paid construction inventory without
      // inventing a NumericalDomain (their serving recipe is checked above).
      auto bytes = ServingConstructionBytes(hold->spec, *artifact, drafter ? &*drafter : nullptr);
      if (!bytes) return Error(bytes.error());
      if (!node.open_for_setup() || !options.shared_compiler)
        return Error("automatic compiler admission requires its stopped Server owner");
      std::uint64_t total = 0;
      if (__builtin_add_overflow(bytes->compiler,
                                 engine::ExecutionMetadataAllowance::OverheadBytes(), &total) ||
          __builtin_add_overflow(total, kExtent - 1, &total))
        return Error("shared compiler payment overflows");
      total = total / kExtent * kExtent;
      if (auto paid = options.shared_compiler->Reserve(
              node.catalog(), node.domain(), total, options.automatic_startup_cap,
              platform::AvailableMemoryBytes().value_or(0), kUncountedMargin);
          !paid)
        return Error(paid.error());
      hold->compiler = options.shared_compiler;
      hold->compiler_bytes = bytes->compiler;
      hold->compiler_memo_bytes = bytes->memo;
      // Preserve the conservative whole-extent footprint for each live build,
      // including its local charge owner. Pool capacity is a node-lifetime
      // reservation; failures release local use so retries can reuse it.
      if (__builtin_add_overflow(bytes->retained,
                                 engine::ExecutionMetadataAllowance::OverheadBytes(), &total) ||
          __builtin_add_overflow(total, kExtent - 1, &total))
        return Error("automatic construction payment overflows");
      total = total / kExtent * kExtent;
      auto& pool = preparation->automatic_construction;
      if (!pool) {
        auto owner = admit_metadata();
        if (!owner) return Error(owner.error());
        pool = std::move(*owner);
      }
      if (!charge_metadata(pool, total))
        return Error("automatic construction metadata allowance is insufficient");
      hold->automatic_construction = std::make_shared<ConstructionCharge>();
      hold->automatic_construction->allowance = pool;
      hold->automatic_construction->bytes = total;
    }
    // The spec bound to the artifacts its stages run from (each stage's
    // index into them; D-105's layout identity and the plans' key): the
    // target's ID, then the drafter's.
    std::vector<std::string_view> artifacts{artifact->id()};
    if (speculate) artifacts.emplace_back(drafter_id);
    auto bound = spec::BoundDigest(hold->spec, artifacts);
    if (!bound) return Error(bound.error());
    if (settings.bound_spec && *settings.bound_spec != *bound)
      return Error("resolved calibration spec differs from the actual component spec");
    // Resolve the admitted composition before choosing any mechanism. Its
    // numerical/source policy is separate from mechanical backend support.
    spec::PolicyRule composition = *stored_policy;
    const bool forced = recipe.serving_rule != nullptr;
    if (forced) composition = *recipe.serving_rule;
    // Independent classifier inputs share the dense causal prefill pass.
    // Keep the explicit diagnostic solo arm available for comparisons.
    if (chat_assets && *chat_assets &&
        (*chat_assets)->role(settings.architecture) != ChatAssets::Role::kChat)
      composition.prompts_alone = false;
    if (options.prompts_alone) composition.prompts_alone = *options.prompts_alone;
    if (options.joined_prompt_rows) composition.joined_prompt_rows = *options.joined_prompt_rows;
    auto indexed = components::StageIndexedMasks(hold->spec, 0);
    if (!indexed) return Error(indexed.error());
    const auto backend_capabilities = engine::DeviceBackendCapabilities();
    const bool indexed_masks = *indexed && backend_capabilities.indexed_masks;
    // The actual stored/composed contracts and selected emission mode bound
    // every mask and index-score plane's signed int32 stride (RE-037).
    // A vision LLM's media chunk (D-129): the layout holds its widest span.
    std::uint32_t wanted_chunk =
        options.injected_prompts ? std::max(settings.prefill_chunk.value,
                                            std::min(options.media_rows, settings.context.value))
                                 : settings.prefill_chunk.value;
    // Leave slot-layout headroom for adaptive prefill_chunk step-up probes
    // when prefill_chunk is not pinned by a user override AND the larger
    // scratch bound fits within the node's remaining budget.
    if (settings.prefill_chunk.source != SettingSource::kOverride &&
        settings.context.value > wanted_chunk) {
      constexpr std::uint32_t kAdaptiveChunkLayoutCap = 8192U;
      constexpr std::uint64_t kAdaptiveSafeHeadroomBytes = std::uint64_t{2} << 30U;
      const std::uint32_t doubled = wanted_chunk <= (kAdaptiveChunkLayoutCap / 2U)
                                        ? (wanted_chunk * 2U)
                                        : kAdaptiveChunkLayoutCap;
      const std::uint32_t candidate_chunk =
          std::max(wanted_chunk, std::min(settings.context.value, doubled));
      if (candidate_chunk > wanted_chunk) {
        const std::uint64_t fixed_bytes = node.catalog().OccupancyOf(node.domain()).Total().value();
        const auto facts = providers::QueryDeviceFacts(node.device_ordinal());
        const bool unified = !facts || facts->unified;
        std::optional<std::uint64_t> device_free;
        std::optional<std::uint64_t> device_total;
        if (!unified && node.budget().value() == 0 && options.automatic_device_budget_cap == 0) {
          if (const auto info = providers::QueryDeviceMemory(); info) {
            device_free = info->free;
            device_total = info->total;
          }
        }
        const auto resolved_budget = ResolveStartupResidencyBudget(
            {.node_budget = node.budget().value(),
             .host_startup_cap = options.automatic_startup_cap != 0 ? options.automatic_startup_cap
                                                                    : options.residency_cap,
             .device_startup_cap = options.automatic_device_budget_cap,
             .fixed_catalog_bytes = fixed_bytes,
             .host_available = platform::AvailableMemoryBytes(),
             .host_reserve = kUncountedMargin,
             .unified = unified,
             .device_free = device_free,
             .device_reserve = DeviceUncountedMargin(device_total),
             .extent = kExtent});
        const std::uint64_t avail_budget = resolved_budget.budget;
        const auto sum_art_bytes = [](const ja::Artifact& art) -> std::uint64_t {
          std::uint64_t bytes = 0;
          for (const auto& res : art.resources()) {
            if (res.is_external()) continue;
            bytes = AddSat(bytes, res.bytes.value());
          }
          for (const auto& arr : art.expert_arrays()) {
            if (arr.is_heterogeneous()) {
              for (std::uint32_t e = 0; e < arr.count; ++e) {
                bytes = AddSat(bytes, arr.slice_bytes_at(e).value());
              }
            } else {
              bytes = AddSat(
                  bytes, MulSat(static_cast<std::uint64_t>(arr.count), arr.slice_bytes.value()));
            }
          }
          return bytes;
        };
        std::uint64_t committed = AddSat(resolved_budget.fixed_bytes, sum_art_bytes(*artifact));
        if (drafter) committed = AddSat(committed, sum_art_bytes(*drafter));
        const std::uint32_t est_slots = std::clamp<std::uint32_t>(
            settings.max_slots.value, 1, static_cast<std::uint32_t>(Llm::kMaxBranches));
        for (std::size_t st = 0; st < hold->spec.stages.size(); ++st) {
          if (auto lay = components::StageLayout(hold->spec, st, settings.context.value,
                                                 candidate_chunk, 0U)) {
            committed =
                AddSat(committed, MulSat(static_cast<std::uint64_t>(est_slots), lay->bytes));
          }
        }
        committed = AddSat(committed, kAdaptiveSafeHeadroomBytes);
        const std::uint64_t scratch_need =
            PrefillScratchBound(hold->spec, settings.context.value, candidate_chunk, indexed_masks);
        if (avail_budget > committed && scratch_need <= avail_budget - committed) {
          wanted_chunk = candidate_chunk;
        }
      }
    }
    auto prompt_bound = components::StagePrefillRows(hold->spec, 0, settings.context.value,
                                                     wanted_chunk, indexed_masks);
    if (!prompt_bound) return Error(prompt_bound.error());
    const auto configured_chunk = *prompt_bound;
    // Execution semantics belong to the stored stage. Registry entries only
    // offer optional performance choices for an already admitted graph.
    const spec::DraftRecipe* draft =
        speculate && drafter_mapping ? drafter_mapping->draft : nullptr;
    const spec::StageDrafting* contract = speculate && hold->spec.stages.back().drafting
                                              ? &*hold->spec.stages.back().drafting
                                              : nullptr;
    if (speculate && !contract) return Error("stored drafter execution contract is absent");
    const auto* block_contract = contract ? std::get_if<spec::BlockDraft>(contract) : nullptr;
    const bool block = block_contract != nullptr;
    const bool mtp = contract && std::holds_alternative<spec::MtpDraft>(*contract);
    const auto small_rows = draft != nullptr ? draft->small_chunk_rows : 4U;
    const auto small_depth = draft != nullptr ? draft->small_chunk_max_depth : 2U;
    std::uint32_t depth = 0U;
    if (mtp) {
      depth = configured_chunk >= small_rows ? settings.draft_rows.value
                                             : std::min(settings.draft_rows.value, small_depth);
    } else if (contract) {
      depth = settings.draft_rows.value;
    }
    const std::int32_t block_fill = block_contract ? block_contract->fill_token : 0;
    // A candidate selector's head (DFlash2's) proposes its walk's tokens,
    // which only its device tokens carry.
    bool selector_head = false;
    bool has_markov = false;
    bool has_selected = false;
    if (speculate) {
      auto output = spec::DrafterOutput(hold->spec.stages.back());
      if (!output) return Error(output.error());
      if (const auto* p = (*output)->Find("selector_top_k"))
        if (const auto* k = std::get_if<std::int64_t>(&p->value)) selector_head = *k != 0;
      if (const auto* p = (*output)->Find("lilicorr_topk"))
        if (const auto* k = std::get_if<std::int64_t>(&p->value)) selector_head |= *k != 0;
      if (const auto* p = (*output)->Find("markov"))
        if (const auto* v = std::get_if<bool>(&p->value)) has_markov |= *v;
      if (const auto* p = (*output)->Find("markov_rnn"))
        if (const auto* v = std::get_if<bool>(&p->value)) has_markov |= *v;
      if (const auto* p = (*output)->Find("selected"))
        if (const auto* v = std::get_if<bool>(&p->value)) has_selected = *v;
      if (selector_head && !block)
        return Error("a candidate selector proposes a block drafter's rows only");
    }
    if (speculate && (depth == 0 || depth == UINT32_MAX))
      return Error("draft depth must leave room for its anchor in uint32 rows");
    if (block_contract && depth > block_contract->max_proposals)
      return Error("the resolved draft depth exceeds the stored block bound");
    // Each stage's state by model::ExtentLayout's per-tensor rule: a tensor
    // of an extent or more on its own extents (its growth crosses extents
    // with every other's), smaller ones packed, a bank kept contiguous.
    static_assert(model::kStateExtent == kExtent, "state is laid out over the paged extent");
    const std::uint32_t span_rows = options.injected_prompts ? options.media_rows : 0U;
    if (auto state =
            PrepareComponentState(*hold, settings.context.value, configured_chunk, span_rows);
        !state)
      return Error(state.error());
    if (speculate && hold->pipelines.contains(0) && hold->pipelines.at(0).stages.size() == 2 &&
        std::ranges::any_of(hold->spec.stages, [&](const auto& stage) {
          return std::ranges::any_of(stage.reads, [&](const auto& read) {
            return read.kind == spec::ReadKind::kTap &&
                   read.stage == hold->spec.stages.front().name;
          });
        }))
      return Error("PP2 cannot supply target feature taps to a drafter");
    const model::StateLayoutDerived& target = hold->layouts.front();
    const auto caps = hold->batching.front();
    const std::uint32_t slots = std::clamp<std::uint32_t>(
        settings.max_slots.value, 1, static_cast<std::uint32_t>(Llm::kMaxBranches));
    const std::uint32_t context = target.context;
    const std::uint32_t chunk = std::max<std::uint32_t>(target.max_rows, 1);
    const bool has_parallel_branches =
        std::ranges::any_of(hold->spec.stages, [](const spec::Stage& stage) {
          return std::ranges::any_of(stage.layers, [](const spec::Layer& layer) {
            return std::ranges::any_of(layer.components, [](const spec::ComponentRef& c) {
              if (c.kind == "attention.mamba2" || c.kind == "attention.gdn" ||
                  c.kind == "residual.ple") {
                return true;
              }
              if (c.kind != "ffn.moe") return false;
              const spec::Param* hidden = c.Find("hidden");
              return hidden != nullptr && std::holds_alternative<std::int64_t>(hidden->value) &&
                     std::get<std::int64_t>(hidden->value) > 0;
            });
          });
        });
    // One immutable value controls composition, actual lanes and prefill.
    // A setting requests a mechanism; only the admitted components/backend
    // supply support. Neither this value nor a domain creates numerical grants.
    auto serving_policy = LlmServingPolicy::Resolve(
        {.batching = caps,
         .context = context,
         .max_rows = chunk,
         .indexed_masks = *indexed,
         .parallel_branches = has_parallel_branches},
        backend_capabilities,
        {.owners = slots,
         .read_align = settings.wave_read_align.value,
         .read_buckets = settings.wave_read_buckets.value,
         .wave_lanes = settings.wave_lanes.value,
         .owners_alone = composition.owners_alone,
         .prompts_alone = composition.prompts_alone,
         .common_read = composition.common_read,
         .joined_prompt_rows = composition.joined_prompt_rows,
         .lookahead = options.prefill_lookahead ? composition.prefill_lookahead : 0U,
         .capture_ahead = composition.capture_ahead,
         .prepare_ahead = options.prepare_state,
         .state_only = options.state_only_prefill.value_or(!speculate),
         .trial_mixed_outputs = options.trial_mixed_outputs,
         .trial_mixed_causal = options.trial_mixed_causal});
    if (!serving_policy) return Error(serving_policy.error());
    if (selector_head && !serving_policy->device_tokens())
      return Error("a candidate selector's walk needs its device tokens");
    // A verify's rows: the anchor and the wider of drafter or history proposals
    // (hybrid mode runs one or the other per step, never summed in one verify).
    // Paired execution has no history-copy proposer. Match Llm::Policy so
    // a block drafter never requests a second, unavailable proposal source.
    std::uint32_t history_rows = !artifact->partition() && (speculate || drafter_id.empty())
                                     ? settings.history_rows.value
                                     : 0U;
    // A derived default never builds a verify the stages' contracts refuse;
    // an override wider than they admit is refused as asked.
    const std::uint32_t max_verify = model::VerifyRowsBound(hold->layouts);
    if (history_rows != 0 && settings.history_rows.source != SettingSource::kOverride) {
      if (max_verify <= 1U) {
        history_rows = 0U;
      } else if (history_rows > max_verify - 1U) {
        history_rows = max_verify - 1U;
      }
    }
    if (speculate && depth != 0 && settings.draft_rows.source != SettingSource::kOverride) {
      if (max_verify <= 1U) {
        return Error(
            std::format("a verify of {} rows exceeds the stage state contracts' {}-row bound",
                        depth + 1U, max_verify));
      }
      if (depth > max_verify - 1U) {
        depth = max_verify - 1U;
      }
    }
    std::uint32_t verify_rows = 0;
    const double non_mtp_cost = draft != nullptr ? draft->default_depth_cost : 1.16;
    if (speculate || history_rows != 0) {
      verify_rows = std::max(speculate ? depth : 0U, history_rows) + 1;
    }
    if ((speculate || history_rows != 0) &&
        std::ranges::any_of(hold->layouts, [verify_rows](const auto& layout) {
          return verify_rows > layout.max_rows;
        }))
      return Error("the complete verify exceeds its actual stage row bounds");
    // A verify's rejected rows are truncated (model::Rollback::kTruncate):
    // a sub-segmented window ring keeps its accepted rows' windows only if
    // the verify's rows overwrite no cell of them, i.e. fit beside its
    // window in one sub-segment (RingW: model::RingSubRows).
    for (const auto& layout : hold->layouts) {
      const auto subs = model::SubSegmentRows(layout);
      if (verify_rows != 0 && !subs.empty() && verify_rows > subs.front())
        return Error(std::format(
            "a verify of {} rows exceeds a window ring's {}-row sub-segments (its rollback "
            "would overwrite its accepted rows' window)",
            verify_rows, subs.front()));
    }
    if (verify_rows != 0 && verify_rows > max_verify) {
      return Error(
          std::format("a verify of {} rows exceeds the stage state contracts' {}-row bound",
                      verify_rows, max_verify));
    }
    const bool is_moe =
        std::ranges::any_of(hold->spec.stages.front().layers, [](const spec::Layer& layer) {
          return std::ranges::any_of(layer.components, [](const spec::ComponentRef& c) {
            return c.kind == "ffn.moe" || ParamIntOr(c, "experts") > 1U;
          });
        });
    const std::uint32_t read_align = serving_policy->read_align();
    engine::DecodingMode mode;
    const std::uint32_t choice_vocab =
        hold->choice_vocabulary != 0 ? hold->choice_vocabulary : target_vocabulary;
    if (speculate)
      mode = {.kind = engine::DecodingMode::Kind::kSpeculative,
              .drafters = {engine::DrafterSpec{
                  .stage = 1,
                  .shape = block ? engine::DrafterSpec::Shape::kBlock
                                 : engine::DrafterSpec::Shape::kAutoregressive,
                  .max_depth = depth,
                  .shared_wave_depth = mtp ? std::min(settings.shared_wave_depth.value, depth) : 0,
                  .draft_wave_max = mtp ? settings.draft_wave_max.value : 0,
                  .catch_up = mtp,
                  .fill = block_fill,
                  .anchor_row = block_contract != nullptr && block_contract->anchor_row,
                  .point_mass = selector_head,
                  .borrows_target = !mtp && !block,
                  .anchored = !mtp && !block,
                  .features = !block,
                  .adaptive = false,
                  .adaptive_ema = !block && depth > 7,
                  .adaptive_verify =
                      (block && depth >= 2 && depth <= 16) || (!block && depth >= 2 && depth <= 7),
                  .adaptive_verify_allow_plain =
                      settings.wave_form.value != config::WaveForm::kSpeculative,
                  .depth_cost = mtp ? settings.depth_cost_ratio.value : non_mtp_cost,
                  .device_tokens = serving_policy->device_tokens(),
                  .device_sampling =
                      !block && serving_policy->device_tokens() &&
                      serving_policy->device_sampling() && !selector_head && !has_markov &&
                      !has_selected && (!hold->draft_head_ids || hold->draft_head_ids->empty()) &&
                      (hold->draft_head_rows == 0 || hold->draft_head_rows >= choice_vocab),
                  .draft_before_limit = true,
                  .head_ids = hold->draft_head_ids,
                  .head_rows = hold->draft_head_rows}},
              .combine = engine::DecodingMode::Drafters::kCascade,
              .row_invariant = settings.exact_verify.value,
              .history_depth = history_rows,
              .adaptive_history = true,
              .is_moe = is_moe,
              .half_precision_target =
                  std::ranges::all_of(hold->sources.at(hold->spec.stages.front().artifact).tensors,
                                      [](const spec::SourceTensor& t) {
                                        return t.format.shape.rank < 2 ||
                                               t.format.encoding == format::Encoding::kBF16 ||
                                               t.format.encoding == format::Encoding::kF16;
                                      })};
    else if (history_rows != 0)
      mode = {.kind = engine::DecodingMode::Kind::kSpeculative,
              .drafters = {},
              .combine = engine::DecodingMode::Drafters::kCascade,
              .row_invariant = settings.exact_verify.value,
              .history_depth = history_rows,
              .adaptive_history = true,
              .is_moe = is_moe};
    auto execution_domain = options.execution_domain;
    if (!execution_domain && !metadata) {
      auto admitted = admit_metadata();
      if (!admitted) return Error(admitted.error());
      metadata = std::move(*admitted);
    }
    if (!execution_domain) {
      auto domain =
          ComponentServingDomain(hold->spec, hold->layouts, hold->batching, slots, mode, metadata,
                                 [metadata, charge_metadata](std::uint64_t bytes) {
                                   return charge_metadata(metadata, bytes);
                                 });
      if (!domain) return Error(domain.error());
      execution_domain = std::move(*domain);
    }
    if (auto checked =
            ValidateServingEnvelope(*execution_domain, hold->layouts, hold->batching, slots);
        !checked)
      return Error(checked.error());
    if (!options.diagnostic_setup_shapes.empty()) {
      if (!options.execution_domain)
        return Error("diagnostic setup shapes require an explicit source domain");
      if (!metadata) {
        auto admitted = admit_metadata();
        if (!admitted) return Error(admitted.error());
        metadata = std::move(*admitted);
      }
      // Source/build owner, immutable retained shape copies and their vectors.
      // Standard allocator/control overhead is named separately from payload.
      std::uint64_t bytes = sizeof(ConstructionCharge) + (std::size_t{2} * 64);
      for (const auto& shape : options.diagnostic_setup_shapes) {
        std::uint64_t segments = 0;
        std::uint64_t item = 0;
        if (__builtin_mul_overflow(static_cast<std::uint64_t>(shape.segments.size()),
                                   sizeof(planner::Segment), &segments) ||
            __builtin_add_overflow(segments, sizeof(planner::StepShape) + (std::size_t{2} * 64),
                                   &item) ||
            __builtin_add_overflow(bytes, item, &bytes))
          return Error("diagnostic setup inventory overflows");
      }
      if (!charge_metadata(metadata, bytes))
        return Error("diagnostic setup metadata allowance is insufficient");
      hold->setup_charge = std::make_shared<ConstructionCharge>();
      hold->setup_charge->allowance = metadata;
      hold->setup_charge->bytes = bytes;
    }
    auto setup_caps = hold->batching;
    setup_caps.front() = serving_policy->batching();
    if (backend_capabilities.max_joined_rows != 0) {
      for (std::size_t i = 1; i < setup_caps.size(); ++i) {
        setup_caps[i].max_step_rows =
            setup_caps[i].max_step_rows == 0
                ? backend_capabilities.max_joined_rows
                : std::min(setup_caps[i].max_step_rows, backend_capabilities.max_joined_rows);
        setup_caps[i].max_prompt_step_rows = setup_caps[i].max_prompt_step_rows == 0
                                                 ? backend_capabilities.max_joined_rows
                                                 : std::min(setup_caps[i].max_prompt_step_rows,
                                                            backend_capabilities.max_joined_rows);
        setup_caps[i].max_segment_rows =
            setup_caps[i].max_segment_rows == 0
                ? backend_capabilities.max_joined_rows
                : std::min(setup_caps[i].max_segment_rows, backend_capabilities.max_joined_rows);
      }
    }
    const bool shifted_hc =
        std::ranges::any_of(hold->spec.stages.front().layers, [](const spec::Layer& layer) {
          return std::ranges::any_of(layer.components, [](const spec::ComponentRef& c) {
            const auto* shifted = c.Find("shifted");
            const auto* enabled = shifted ? std::get_if<bool>(&shifted->value) : nullptr;
            return c.kind == "hc.mix" && enabled && *enabled;
          });
        });
    auto measured = ComponentSetupShapes(
        hold->layouts, setup_caps, slots, read_align, mode, options.execution_domain.get(),
        options.diagnostic_setup_shapes, serving_policy->device_tokens(), options.hidden_prompts,
        options.injected_prompts, serving_policy->device_sampling(), options.side_steps,
        pre_admitted->model.pipeline == spec::PipelineKind::kEmbedding, options.bidirectional_spans,
        pre_admitted->model.pipeline == spec::PipelineKind::kDecision, shifted_hc);
    if (!measured) return Error(measured.error());
    auto setup = std::move(*measured);
    const std::uint64_t fixed_catalog_bytes =
        node.catalog().OccupancyOf(node.domain()).Total().value();
    const auto avail = platform::AvailableMemoryBytes();
    // On discrete GPUs, `fixed_catalog_bytes` lives in VRAM rather than host
    // RAM, so size the host-RAM row-table budget purely from `avail` (0 if
    // unknown, never falling back to VRAM `row_table_budget`).
    const std::optional<std::uint64_t> row_table_host_budget =
        (avail && *avail > kUncountedMargin) ? (*avail - kUncountedMargin) : std::uint64_t{0};
    const auto placement_facts = providers::QueryDeviceFacts(node.device_ordinal());
    const bool placement_unified = !placement_facts || placement_facts->unified;
    std::optional<std::uint64_t> placement_device_free;
    std::optional<std::uint64_t> placement_device_total;
    if (!placement_unified && node.budget().value() == 0 &&
        options.automatic_device_budget_cap == 0) {
      if (const auto info = providers::QueryDeviceMemory(); info) {
        placement_device_free = info->free;
        placement_device_total = info->total;
      }
    }
    const auto residency = ResolveStartupResidencyBudget(
        {.node_budget = node.budget().value(),
         .host_startup_cap = options.automatic_startup_cap != 0 ? options.automatic_startup_cap
                                                                : options.residency_cap,
         .device_startup_cap = options.automatic_device_budget_cap,
         .fixed_catalog_bytes = fixed_catalog_bytes,
         .host_available = avail,
         .host_reserve = kUncountedMargin,
         .unified = placement_unified,
         .device_free = placement_device_free,
         .device_reserve = DeviceUncountedMargin(placement_device_total),
         .extent = kExtent});
    // Tight-headroom single-domain cap (Pre-M4 E4): when resident non-table
    // weights exceed 85% of the node budget (while still fitting <= budget),
    // bound step rows at 1024 so workspace + CUDA graphs stay within headroom
    // without lowering kUncountedMargin (6.0 GiB). External/paged row tables
    // (kTable groups) are excluded so paged models are never throttled.
    std::uint64_t artifact_weight_bytes = 0;
    for (const auto& group : artifact->groups()) {
      if (group.kind == ja::GroupKind::kTable) continue;
      if (__builtin_add_overflow(artifact_weight_bytes, group.stored.value(),
                                 &artifact_weight_bytes)) {
        artifact_weight_bytes = std::numeric_limits<std::uint64_t>::max();
        break;
      }
    }
    const std::uint32_t media_floor = options.bidirectional_spans ? options.media_rows : 0U;
    bool step_rows_capped = false;
    for (auto& cap : setup_caps) {
      const std::uint32_t next_step = SelectStepRowsCap(cap.max_step_rows, artifact_weight_bytes,
                                                        residency.budget, media_floor);
      const std::uint32_t next_prompt = SelectStepRowsCap(
          cap.max_prompt_step_rows, artifact_weight_bytes, residency.budget, media_floor);
      if (next_step != cap.max_step_rows || next_prompt != cap.max_prompt_step_rows) {
        cap.max_step_rows = next_step;
        cap.max_prompt_step_rows = next_prompt;
        if (cap.max_segment_rows != 0 && next_step != 0) {
          cap.max_segment_rows = std::min(cap.max_segment_rows, next_step);
        }
        step_rows_capped = true;
      }
    }
    if (step_rows_capped) {
      // Propagate the cap into serving_policy so runtime scheduling cannot
      // submit steps larger than the capped workspace.
      serving_policy->CapStepRows(setup_caps.front().max_step_rows,
                                  setup_caps.front().max_prompt_step_rows);
      auto capped_measured = ComponentSetupShapes(
          hold->layouts, setup_caps, slots, read_align, mode, options.execution_domain.get(),
          options.diagnostic_setup_shapes, serving_policy->device_tokens(), options.hidden_prompts,
          options.injected_prompts, serving_policy->device_sampling(), options.side_steps,
          pre_admitted->model.pipeline == spec::PipelineKind::kEmbedding,
          options.bidirectional_spans,
          pre_admitted->model.pipeline == spec::PipelineKind::kDecision, shifted_hc);
      if (!capped_measured) return Error(capped_measured.error());
      setup = std::move(*capped_measured);
    }
    std::uint64_t total_state_bytes = 0;
    for (std::size_t stage = 0; stage < hold->layouts.size(); ++stage) {
      const auto& layout = hold->ResidentLayout(stage);
      std::uint64_t stage_bytes = 0;
      if (__builtin_mul_overflow(static_cast<std::uint64_t>(slots), layout.bytes, &stage_bytes) ||
          __builtin_add_overflow(total_state_bytes, stage_bytes, &total_state_bytes)) {
        total_state_bytes = std::numeric_limits<std::uint64_t>::max();
        break;
      }
    }
    auto placed =
        PrepareComponentPlacement(*hold, *artifact, drafter ? &*drafter : nullptr, *stored_bindings,
                                  setup, serving_policy->indexed_masks(), total_state_bytes,
                                  residency.fixed_bytes, residency.budget);
    if (!placed) return Error(placed.error());
    auto placements = std::move(placed->slabs);
    const auto logit_width = placed->logit_width;
    if (block && std::cmp_greater_equal(block_fill, logit_width))
      return Error("a block drafter's fill token is outside the vocabulary");
    // A layer's routed experts in one slab (the M3 runners' pitch).
    ComponentHold* held = hold.get();
    kernels::DeviceBackendOptions backend_options{
        .lower = {.device_masks = true,
                  // The runner stages a frozen read's host mask (its cells'
                  // positions before the rows); the device's are made
                  // anyway.
                  .frozen_host_masks = recipe.frozen_host_masks,
                  // Every source's reader index is bounded by what its
                  // construction pays (ServingConstructionBytes).
                  .index_scratch_limit = kServingReaderScratchBytes,
                  .expert_stride = [held](const ir::WeightRef& ref) -> std::uint64_t {
                    if (held->variable_stride.contains(ref)) {
                      return std::numeric_limits<std::uint64_t>::max();
                    }
                    const auto at = held->pitch.find(ref);
                    return at == held->pitch.end() ? 0 : at->second;
                  }},
        .lanes = serving_policy->lanes()};
    auto backend = engine::CreateDeviceBackend(node, static_cast<std::uint32_t>(index),
                                               std::move(backend_options));
    if (!backend) return Error(backend.error());
    hold->backend = std::move(*backend);
    // Native construction is funded for every family, whether or not its
    // execution source requests a numerical domain. The shared allowance and
    // catalog-aware admission outlive all payments returned with programs.
    if (!metadata) {
      auto admitted = admit_metadata();
      if (!admitted) return Error(admitted.error());
      metadata = std::move(*admitted);
    }
    if (auto funded = hold->backend->FundConstruction(
            [metadata, charge_metadata](std::uint64_t bytes) {
              return charge_metadata(metadata, bytes);
            },
            [metadata](std::uint64_t bytes) { metadata->Release(bytes); });
        !funded)
      return Error(funded.error());
    {
      if (!metadata) {
        auto admitted = admit_metadata();
        if (!admitted) return Error(admitted.error());
        metadata = std::move(*admitted);
      }
      OwnedTunedShapes autotuned;
      if (options.autotune && !options.tuning && hold->backend->registry().size() != 0 &&
          !hold->spec.stages.empty() && !hold->layouts.empty()) {
        // Resolve stage-0 policy with full NumericalEvidence so autotuning races
        // ONLY numerically qualified candidates (D-126/D-130).
        planner::Policy stage0_policy;
        bool policy_ok = true;
        if (!composition.text.empty() || options.target_policy || forced) {
          auto parsed = planner::ParsePolicy(options.target_policy ? *options.target_policy
                                                                   : composition.text);
          if (parsed) {
            stage0_policy = std::move(*parsed);
          } else {
            policy_ok = false;
          }
        }
        if (policy_ok && options.mla_prefill) {
          const auto add = [](std::vector<std::string>& names, std::string_view name) {
            if (!std::ranges::contains(names, name)) names.emplace_back(name);
          };
          if (*options.mla_prefill == "absorbed") {
            add(stage0_policy.disabled, "mla_expanded_prefill");
          } else if (*options.mla_prefill == "expanded") {
            std::erase(stage0_policy.disabled, "mla_expanded_prefill");
            add(stage0_policy.enabled, "mla_expanded_always");
          }
          planner::Canonicalize(stage0_policy);
        }
        const auto& dev_facts = hold->backend->device();
        const bool fp4_device = (dev_facts.features & execution::kFp4Mma) != 0;
        const bool fp8_device = (dev_facts.features & execution::kHwFp8) != 0;
        if (policy_ok) {
          auto numerical = AdmittedNumerics(
              hold->spec, hold->sources.at(0), artifact->sources(), hold->numerical_semantics[0],
              {.context = context, .slots = slots}, /*active_stage=*/0, dev_facts,
              hold->backend->Backend().ConstructionFunding());
          if (numerical) {
            stage0_policy.products.fp4_indexer = settings.indexer_precision.value == "fp4";
            if (Fp4Activations(settings.fp4_activation_encoding,
                               hold->spec.stages[0].role == spec::StageRole::kDrafter,
                               HoldsFp4Weights(*artifact), fp4_device)) {
              stage0_policy.products.fp4_activations = true;
            } else if (Mxfp8Activations(settings.fp4_activation_encoding,
                                        hold->spec.stages[0].role == spec::StageRole::kDrafter,
                                        HoldsMxfp4Weights(*artifact), fp4_device)) {
              stage0_policy.products.mxfp8_activations = true;
            }
            if (fp4_device && HoldsDeclaredFp4Matrices(*artifact)) {
              stage0_policy.products.declared_fp4_inputs = true;
            }
            if (DeclaredFp8Inputs(settings.fp8_activation_encoding,
                                  HoldsDeclaredFp8Matrices(*artifact), fp8_device)) {
              stage0_policy.products.declared_fp8_inputs = true;
            }
            stage0_policy.numerical = std::move(*numerical);

            const planner::StepShape probe_shape{
                .stage = 0,
                .phase = planner::Phase::kDecode,
                .segments = {{.rows = 1, .read_cells = 1, .outputs = 1}},
            };
            const components::Bindings probe_bindings{
                .tensors = hold->tables.at(hold->spec.stages.at(0).artifact),
                .state = &hold->layouts.at(0),
                .stages = hold->stages,
                .artifacts = hold->tables,
            };
            auto step_graph = components::BuildStep(
                hold->spec, /*stage=*/0, probe_shape, probe_bindings,
                {.vocabulary = hold->choice_vocabulary,
                 .windowed_spans = options.injected_prompts && options.windowed_spans});
            if (step_graph) {
              const auto shapes = ExtractLayer0AutotuneShapes(step_graph->graph);
              const StartupAutotuneConfig autotune_cfg{.enabled = options.autotune};
              const KernelAutotuneCacheKey cache_key{
                  .device_class = dev_facts.device_class,
                  .driver = CurrentDeviceFingerprint(),
                  .build_digest = BuildIdentity(),
                  .workload = AutotuneWorkloadDigest(planner::Digest(stage0_policy), shapes,
                                                     autotune_cfg.options),
              };
              // A workload raced before on this build, driver and device keeps
              // its recorded result (winners or none): racing again by wall
              // time could flip a near tie, and with it the kernels' bits and
              // the execution identity a kept conversation is adopted by.
              std::optional<OwnedTunedShapes> cached;
              if (!shapes.empty() && !options.state_dir.empty()) {
                cached = LoadKernelAutotuneCache(options.state_dir, cache_key);
              }
              if (cached) {
                autotuned = std::move(*cached);
              } else if (!shapes.empty()) {
                const auto probe_expert_stride = MakeProbeExpertStride(shapes);
                auto tuned = RunBackendStartupAutotune(
                    autotune_cfg, dev_facts, hold->backend->registry(), stage0_policy, shapes,
                    node.memory(), node.device_class(), node.execution(),
                    node.stream(static_cast<std::uint32_t>(index)),
                    [&node, index, frozen = recipe.frozen_host_masks, probe_expert_stride]() {
                      // Single-op autotune probes run sequentially on one stream with
                      // allow_lanes=false, so the probe backend must have 0 concurrent lanes,
                      // and use the compact probe expert stride matching the probe VMM buffer.
                      kernels::DeviceBackendOptions probe_opts{
                          .lower = {.device_masks = true,
                                    .frozen_host_masks = frozen,
                                    .index_scratch_limit = kServingReaderScratchBytes,
                                    .expert_stride = probe_expert_stride},
                          .lanes = {}};
                      return engine::CreateDeviceBackend(node, static_cast<std::uint32_t>(index),
                                                         std::move(probe_opts));
                    },
                    [metadata, charge_metadata](std::uint64_t bytes) {
                      return charge_metadata(metadata, bytes);
                    },
                    [metadata](std::uint64_t bytes) { metadata->Release(bytes); },
                    [&node, startup_cap = options.automatic_startup_cap](std::uint64_t bytes) {
                      return TryReserveStartupAutotuneBudget(
                          node.budget().value(), startup_cap,
                          node.catalog().OccupancyOf(node.domain()).Total().value(),
                          node.host_counted(), node.token_charged(), node.request_charged(), bytes,
                          [&node](std::uint64_t n) { return node.TryChargeHost(n); });
                    },
                    [&node](std::uint64_t bytes) { node.UnchargeHost(bytes); },
                    probe_expert_stride);
                if (!tuned) return Error(tuned.error());
                autotuned = std::move(tuned->tuned);
                // Only a race that ran is recorded: a skipped one (no probe
                // backend or budget this start) leaves the next start to race.
                if (tuned->shapes_tested != 0 && !options.state_dir.empty()) {
                  (void)SaveKernelAutotuneCache(options.state_dir, cache_key, autotuned);
                }
              }
            }
          }
        }
      }
      const auto tuning =
          options.tuning ? std::span<const execution::TunedShape>(options.tuning->facts().tuned)
                         : autotuned.shapes();
      if (auto declared = hold->backend->Declare(
              tuning,
              [metadata, charge_metadata](std::uint64_t bytes) {
                return charge_metadata(metadata, bytes);
              },
              [metadata](std::uint64_t bytes) { metadata->Release(bytes); });
          !declared)
        return Error(declared.error());
    }

    auto sealed = SealComponentSources(
        *hold, options, composition, forced, speculate, drafter_mapping, *bound, slots, context,
        verify_rows, execution_domain, *artifact, drafter ? &*drafter : nullptr,
        settings.indexer_precision.value == "fp4", settings.fp4_activation_encoding,
        settings.fp8_activation_encoding, settings.yoco_keep_rows.value, stored_bindings->rows);
    if (!sealed) return Error(sealed.error());
    auto step_source = std::move(*sealed);
    const auto choice_vocabulary = hold->choice_vocabulary;
    auto parts =
        AssembleComponentParts(store, id, drafter_id, index, settings, recipe, options, metadata,
                               {.hold = std::move(hold),
                                .source = std::move(step_source),
                                .placements = std::move(placements),
                                .rows = std::move(stored_bindings->rows),
                                .setup = std::move(setup),
                                .mode = std::move(mode),
                                .policy = *serving_policy,
                                .bound = *bound,
                                .logit_width = logit_width,
                                .verify_rows = verify_rows,
                                .branch_depth = 0,
                                .row_table_budget = residency.budget,
                                .row_table_host_budget = row_table_host_budget,
                                .target_artifact = artifact});
    if (!parts) return parts;
    parts->chat_reader = std::move(chat_reader);
    parts->chat_assets = std::move(chat_assets);
    parts->choice_vocabulary = choice_vocabulary;
    parts->side_steps = options.side_steps;
    return parts;
  };
}

}  // namespace llmp::runtime
