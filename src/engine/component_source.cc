// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "engine/component_source.h"

#include <algorithm>
#include <array>
#include <format>
#include <utility>
#include <vector>

#include "base/check.h"
#include "engine/graph_plan.h"
#include "engine/paged_node.h"
#include "format/tensor_format.h"
#include "ir/graph.h"
#include "ir/infer.h"
#include "planner/local_step.h"
#include "planner/plan.h"
#include "providers/collective.h"

namespace llmp::engine {

namespace {
// attention.mla's prompt form from the policy's options (planner/pattern.h
// mla_expanded_prefill and its opt-in mla_expanded_always).
components::MlaPrefill MlaPrefillOf(const planner::Policy& policy) {
  if (planner::Disabled(policy, "mla_expanded_prefill")) return components::MlaPrefill::kAbsorbed;
  if (!planner::Disabled(policy, "mla_expanded_always")) return components::MlaPrefill::kExpanded;
  return components::MlaPrefill::kMeasured;
}
// Manual startup has no shared compiler ceiling. Its canonical backend can
// optionally fund this acceleration; refusal changes only reuse, never whether
// a graph is accepted. The automatic path already paid this category.
class OptionalInferencePayment {
 public:
  explicit OptionalInferencePayment(const ComponentSourceOptions& options) {
    if (options.compiler || !options.backend.owner) return;
    std::uint64_t count = 0;
    spec::EachComponent(options.spec->stages.at(options.stage),
                        [&](const auto&, const auto&) { ++count; });
    const auto bytes = ir::InferenceScope::WorkingSetBytes(count);
    if (bytes && *bytes != 0 && options.backend.owner->Charge(*bytes)) {
      owner_ = options.backend.owner;
      bytes_ = *bytes;
    }
  }
  ~OptionalInferencePayment() { Release(); }
  void Release() {
    if (owner_) owner_->Release(bytes_);
    owner_.reset();
    bytes_ = 0;
  }
  OptionalInferencePayment(const OptionalInferencePayment&) = delete;
  OptionalInferencePayment& operator=(const OptionalInferencePayment&) = delete;
  OptionalInferencePayment(OptionalInferencePayment&&) = delete;
  OptionalInferencePayment& operator=(OptionalInferencePayment&&) = delete;
  std::uint64_t bytes() const { return bytes_; }

 private:
  std::shared_ptr<const kernels::BackendOwner> owner_;
  std::uint64_t bytes_ = 0;
};
}  // namespace

SharedCompilerAllowance::SharedCompilerAllowance() = default;
SharedCompilerAllowance::~SharedCompilerAllowance() = default;

SharedCompilerAllowance::Use::Use(Use&& other) noexcept
    : owner_(std::move(other.owner_)), bytes_(other.bytes_), thread_(other.thread_) {}
SharedCompilerAllowance::Use::~Use() {
  if (owner_) {
    base::Check(thread_ == std::this_thread::get_id(), "compiler charge leaves its driver thread");
    owner_->Release(bytes_);
  }
}
Status SharedCompilerAllowance::Reserve(catalog::Catalog& catalog, catalog::DomainId domain,
                                        std::uint64_t total, std::uint64_t cap,
                                        std::uint64_t available, std::uint64_t margin) {
  // Check the immutable thread identity before touching unsynchronized local
  // usage or catalog state. No worker may race the driver's accounting.
  if (thread_ != std::this_thread::get_id())
    return std::unexpected("compiler admission belongs to its serving driver");
  if (owner_ && (owner_->used() != 0 || !owner_->HeldBy(catalog, domain)))
    return std::unexpected("compiler admission has live use or another catalog owner");
  if (total <= ExecutionMetadataAllowance::OverheadBytes())
    return std::unexpected("compiler admission omits its owner overhead");
  const auto occupied = catalog.OccupancyOf(domain).Total().value();
  if (occupied > cap) return std::unexpected("compiler admission exceeds the node cap");
  if (owner_) {
    auto status = owner_->Grow(catalog, domain, total - ExecutionMetadataAllowance::OverheadBytes(),
                               cap, available, margin);
    if (!status) return status;
  } else {
    if (total > cap - occupied) return std::unexpected("compiler admission exceeds the node cap");
    auto owner = ExecutionMetadataAllowance::Admit(catalog, domain, total, available, margin);
    if (!owner) return std::unexpected(owner.error());
    owner_ = std::move(*owner);
  }
  if (total >= ir::InferenceScope::MinimumBytes()) {
    if (!inference_cache_) {
      inference_cache_ = std::make_unique<ir::InferenceCache>(total);
    } else {
      inference_cache_->SetBudget(total);
    }
  } else {
    inference_cache_.reset();
  }
  return {};
}
std::expected<SharedCompilerAllowance::Use, std::string> SharedCompilerAllowance::Acquire(
    std::uint64_t bytes) {
  // DirectStep never compiles while its joined worker owns the inference
  // cache. Admission remains driver-only and Use still dies on its creator.
  if (thread_ != std::this_thread::get_id() && thread_ != PagedNode::compiler_driver_)
    return std::unexpected("compiler use belongs to its serving driver");
  if (bytes == 0 || !owner_ || !owner_->Charge(bytes))
    return std::unexpected("compiler construction exceeds its shared payment");
  return Use(owner_, bytes);
}

std::expected<std::unique_ptr<ComponentStepSource>, std::string> ComponentStepSource::Create(
    ComponentSourceOptions options) {
  if (static_cast<bool>(options.compiler) != (options.compiler_bytes != 0))
    return std::unexpected("a compiler source needs both its owner and byte bound");
  if (options.compiler_memo_bytes > options.compiler_bytes ||
      (options.compiler_memo_bytes != 0 && !options.compiler))
    return std::unexpected("inference memoization needs its compiler payment");
  if (options.backend.owner) {
    auto owner = options.backend.owner;
    // Retain just the owned table, avoiding another allocation/copy of its
    // device/tuning vectors. Caller-supplied copied fields have no authority.
    options.backend = {.owner = std::move(owner)};
  }
  if (static_cast<bool>(options.backend.owner) != static_cast<bool>(options.execution_domain))
    return std::unexpected("a required source needs both its backend owner and complete domain");
  if (options.spec == nullptr || options.bindings.state == nullptr) {
    return std::unexpected("a component step source needs its spec and state layout");
  }
  const auto& backend = options.backend.owner ? options.backend.owner->backend() : options.backend;
  if (backend.registry == nullptr || !backend.lower) {
    return std::unexpected("a component step source needs a kernel source");
  }
  if (backend.lanes.count > planner::kMaxLanes)
    return std::unexpected("the backend's lane configuration is invalid");
  planner::Policy policy;
  if (options.policy) {
    policy = *options.policy;
  } else if (options.mapping != nullptr) {
    // The mapping's rule for this source's values; none: the planner's
    // default.
    auto text =
        spec::DefaultPolicy(*options.mapping, options.values,
                            {.context = options.bindings.state->context, .slots = options.slots},
                            options.policy_context);
    if (!text) {
      return std::unexpected(std::format("mapping {}'s planning policy: {}",
                                         options.mapping->architecture, text.error()));
    }
    if (!text->empty()) {
      auto parsed = planner::ParsePolicy(*text);
      if (!parsed) {
        return std::unexpected(std::format("mapping {}'s planning policy: {}",
                                           options.mapping->architecture, parsed.error()));
      }
      policy = std::move(*parsed);
    }
  } else {
    return std::unexpected("a component step source needs a planning policy or a mapping");
  }
  // Facts were authenticated once at admission; source construction scopes
  // them to this actual stage, never a caller's stale stage ordinal.
  policy.active_stage = options.stage;
  if (auto valid = planner::Validate(policy); !valid) {
    return std::unexpected(std::format("the planning policy: {}", valid.error()));
  }
  if (!planner::Disabled(policy, "rounded_indexer")) {
    if (!options.backend.owner || !options.execution_domain || options.stage != 0 ||
        options.slots != 1 || options.spec->stages.size() != 1 ||
        options.execution_domain->stages().size() != 1 || options.bindings.state->context < 4 ||
        options.bindings.state->context > 4096 || !options.bindings.state->borrowed.empty())
      return std::unexpected("rounded indexer requires an owned single-target execution domain");
    const auto& stage = options.execution_domain->stages().front();
    if (stage.stage != 0 || stage.name != options.spec->stages.front().name)
      return std::unexpected("rounded indexer domain names another target");
    for (const auto use : stage.uses)
      if (use != NumericalUse::kPrompt && use != NumericalUse::kDecode &&
          use != NumericalUse::kScore)
        return std::unexpected("rounded indexer does not admit companion or speculative modes");
    for (const auto& phase : stage.phases)
      if ((phase.phase != planner::Phase::kPrefill && phase.phase != planner::Phase::kDecode &&
           phase.phase != planner::Phase::kScore) ||
          phase.max_owners != 1 || phase.max_owner_rows > 8 || phase.max_total_rows > 8 ||
          phase.row_invariant)
        return std::unexpected("rounded indexer domain exceeds its bounded ordinary phases");
  }
  auto instances = components::InstancesOf(*options.spec, options.stage);
  if (!instances) return std::unexpected(instances.error());
  auto source = std::unique_ptr<ComponentStepSource>(
      new ComponentStepSource(std::move(options), std::move(policy)));
  auto key = planner::KeyOf(source->o_.bound_digest, {}, source->policy_);
  if (source->o_.vocabulary != 0) {
    // Choices bounded at the tokenizer's vocabulary plan other graphs.
    base::Sha256 patterns;
    patterns.Update(std::as_bytes(std::span(key.patterns)));
    patterns.Update(std::format("vocabulary:{};", source->o_.vocabulary));
    key.patterns = patterns.Finish();
  }
  if (source->o_.yoco_keep_rows) {
    if (*source->o_.yoco_keep_rows == 0) return std::unexpected("YOCO keep count must be positive");
    base::Sha256 patterns;
    patterns.Update(std::as_bytes(std::span(key.patterns)));
    patterns.Update(std::format("yoco-keep-rows:{};", *source->o_.yoco_keep_rows));
    key.patterns = patterns.Finish();
  }
  if (source->o_.windowed_spans) {
    // Spans on windowed masks only plan other graphs.
    base::Sha256 patterns;
    patterns.Update(std::as_bytes(std::span(key.patterns)));
    patterns.Update("windowed-spans;");
    key.patterns = patterns.Finish();
  }
  if (source->o_.paged_embedding) {
    base::Sha256 patterns;
    patterns.Update(std::as_bytes(std::span(key.patterns)));
    patterns.Update("paged-embedding;");
    key.patterns = patterns.Finish();
  }
  const auto& source_backend =
      source->o_.backend.owner ? source->o_.backend.owner->backend() : source->o_.backend;
  key.registry = source_backend.registry->Digest();
  key.capturable = source->o_.require_capture;
  base::Sha256 facts;
  facts.Update("llmp-plan-backend-v2");
  facts.Update(std::format("lanes:{};", source_backend.lanes.count));
  facts.Update(std::format("{}:", source_backend.device.device_class.size()));
  facts.Update(source_backend.device.device_class);
  facts.Update(std::format(":{}:{}:{}:{}:", source_backend.device.arch,
                           source_backend.device.features, source_backend.device.multiprocessors,
                           source_backend.device.device_model.size()));
  facts.Update(source_backend.device.device_model);
  for (const auto& name : source_backend.device.preferred) {
    facts.Update(std::format("preferred:{}:", name.size()));
    facts.Update(name);
  }
  for (const auto& tune : source_backend.device.tuned) {
    facts.Update(std::format("{}:", tune.implementation.size()));
    facts.Update(tune.implementation);
    facts.Update(std::format(
        ":{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{};", tune.rows, tune.k, tune.n,
        tune.output_encoding ? static_cast<int>(*tune.output_encoding) : -1, tune.weight_bits,
        tune.all_rows, tune.weight_codebook ? static_cast<int>(*tune.weight_codebook) : -1,
        tune.weight_encoding ? static_cast<int>(*tune.weight_encoding) : -1,
        tune.measured_winner ? 1 : 0, tune.op ? static_cast<int>(tune.op->op) : -1,
        tune.op ? static_cast<int>(tune.op->fused) : -1, tune.heads, tune.kv_heads, tune.kv_len,
        tune.experts, tune.active_experts, tune.glu_kind ? static_cast<int>(*tune.glu_kind) : -1));
  }
  // A primitive commit consumes whole rows. Use the local layout only
  // when every keep count takes the fused, runtime-keep commit path.
  if (source->o_.assignment && source->o_.max_verify_rows && source->o_.max_verify_rows <= 16 &&
      source->StageFacts(source->o_.stage).runtime_keep_commit) {
    source->local_kda_saves_ = true;
    facts.Update("local-kda-saves");
  }
  key.backend = facts.Finish();
  if (source->o_.assignment) {
    if (!source->o_.collective) return std::unexpected("missing partition provider");
    key.partition =
        planner::PartitionDigest(*source->o_.assignment, source->o_.collective->Facts().rank);
  }
  source->key_base_ = std::move(key);
  source->semantic_identity_ = source->o_.spec->Digest();
  const auto add = [&](const components::Instance& in) {
    if (in.def->shape_parameters != nullptr) {
      base::Check(in.def->shape_geometry != nullptr,
                  "a component with shape parameters declares their geometry");
      source->shaped_.push_back({.def = in.def, .geometry = in.def->shape_geometry(in)});
    }
    if (in.def->side_rows != nullptr &&
        (in.def->side_count == nullptr || in.def->side_count(in) > 0) &&
        (in.site != components::Site::kEmbedding || in.def->side_caller ||
         source->o_.paged_embedding)) {
      source->side_.push_back(in);
    }
  };
  if (instances->embedding) add(*instances->embedding);
  for (const auto& in : instances->side) add(in);
  if (instances->mixing) add(*instances->mixing);
  for (const auto& layer : instances->layers)
    for (const auto& in : layer) add(in);
  if (instances->final_norm) add(*instances->final_norm);
  if (instances->output) add(*instances->output);
  base::Sha256 layout_hash;
  layout_hash.Update(model::KeptLayoutId({}, std::span(source->o_.bindings.state, 1)));
  source->layout_identity_ = layout_hash.Finish();
  return source;
}

struct ComponentStepSource::ExecutionState {
  std::vector<std::shared_ptr<const kernels::BackendOwner>> owners;
  std::vector<execution::BackendDeclaration> declarations;
  base::Sha256Digest identity{};
};

std::expected<std::shared_ptr<ComponentStepSource::ExecutionState>, std::string>
ComponentStepSource::SealExecution(std::span<ComponentStepSource* const> stages) {
  if (stages.empty()) return std::unexpected("an execution composition has no stages");
  const auto& domain = stages.front()->o_.execution_domain;
  if (!domain) {
    for (const auto* stage : stages)
      if (stage->o_.execution_domain || stage->o_.backend.owner)
        return std::unexpected("a required execution composition omits a stage");
    return std::shared_ptr<ExecutionState>{};
  }
  if (domain->stages().size() != stages.size() ||
      stages.front()->o_.spec->stages.size() != stages.size())
    return std::unexpected("a required execution composition must include every source stage");
  std::uint64_t bytes = sizeof(ExecutionState) + 512;
  const auto add = [&](std::uint64_t n) { return !__builtin_add_overflow(bytes, n, &bytes); };
  const auto text = [&](std::string_view value) {
    std::uint64_t n = 0;
    return !__builtin_add_overflow(static_cast<std::uint64_t>(value.size()),
                                   sizeof(std::string) + std::uint64_t{128}, &n) &&
           !__builtin_mul_overflow(n, std::uint64_t{4}, &n) && add(n);
  };
  // Count all new copies and canonical text/hash construction before making
  // StageExecutionInput/ExecutionContract. The domain and policies supplied
  // by the caller already belong to their existing source allowance.
  for (std::size_t i = 0; i < stages.size(); ++i) {
    const auto* stage = stages[i];
    if (!stage || stage->o_.stage != i || !stage->o_.backend.owner || !stage->o_.execution_domain ||
        stage->o_.execution_domain->identity() != domain->identity() ||
        stage->o_.spec->stages.size() != stages.size() ||
        stage->o_.spec->stages[i].name != domain->stages()[i].name)
      return std::unexpected("required source stages disagree or lack their backend owner");
    if (stage->execution_) return std::unexpected("an execution source cannot be prepared twice");
    auto bound = planner::OwnedDeviceFacts::Bound(stage->Backend().device);
    if (!bound || !add(*bound) || !add(sizeof(StageExecutionInput) + 1024) ||
        !text(domain->stages()[i].name))
      return std::unexpected("execution metadata bound overflows");
    for (const auto change : stage->policy_.numerical_candidates)
      if (!add(sizeof(change) + 128) || !text(planner::NumericalChangeName(change)))
        return std::unexpected("candidate numerical policy bound overflows");
    for (const auto& name : stage->policy_.enabled)
      if (!text(name)) return std::unexpected("execution policy bound overflows");
    for (const auto& name : stage->policy_.disabled)
      if (!text(name)) return std::unexpected("execution policy bound overflows");
    for (const auto& rule : stage->policy_.rules)
      if (!text(rule.pattern) || !add(sizeof(rule) + 128))
        return std::unexpected("execution step rule bound overflows");
    for (const auto& rank : stage->policy_.ranks)
      if (!text(rank.device_class) || !text(rank.implementation) || !add(sizeof(rank) + 128))
        return std::unexpected("execution rank bound overflows");
    const auto& declared = domain->stages()[i];
    // Known unique enums bound the vectors to the finite enum inventory.
    if (!add(declared.phases.size() * (sizeof(NumericalPhase) + 64)) ||
        !add(declared.uses.size() * (sizeof(NumericalUse) + 64)))
      return std::unexpected("execution domain bound overflows");
  }
  const auto funder = stages.front()->o_.backend.owner;
  if (!funder->Charge(bytes)) return std::unexpected("execution metadata was not funded");
  auto state =
      std::shared_ptr<ExecutionState>(new ExecutionState, [funder, bytes](ExecutionState* value) {
        delete value;
        funder->Release(bytes);
      });
  state->owners.reserve(stages.size());
  state->owners.push_back(funder);
  state->declarations.reserve(stages.size());
  std::vector<StageExecutionInput> inputs;
  inputs.reserve(stages.size());
  for (std::size_t i = 0; i < stages.size(); ++i) {
    const auto* stage = stages[i];
    const auto& backend = stage->Backend();
    auto actual = stage->o_.backend.owner->Ready();
    if (!actual) return std::unexpected(actual.error());
    if (i != 0) state->owners.push_back(stage->o_.backend.owner);
    state->declarations.push_back(*actual);
    const auto key = planner::KeyOf(stage->o_.bound_digest, {}, stage->policy_);
    inputs.push_back({.stage = stage->o_.stage,
                      .name = domain->stages()[i].name,
                      .policy = stage->policy_,
                      .patterns = key.patterns,
                      .registry = backend.registry,
                      .device = backend.device,
                      .backend = *actual});
  }
  auto contract = ExecutionContract::Create(*domain, inputs);
  if (!contract) return std::unexpected(contract.error());
  base::Sha256 hash;
  hash.Update("llmp-component-execution-v2");
  hash.Update(std::as_bytes(std::span(contract->identity())));
  for (const auto* stage : stages) {
    hash.Update(std::as_bytes(std::span(stage->o_.bound_digest)));
    hash.Update(std::as_bytes(std::span(stage->layout_identity_)));
    hash.Update(
        std::format("{}:{}:{};", stage->o_.stage, stage->o_.slots, stage->o_.require_capture));
    if (stage->o_.vocabulary != 0) hash.Update(std::format("vocabulary:{};", stage->o_.vocabulary));
    if (stage->o_.yoco_keep_rows)
      hash.Update(std::format("yoco-keep-rows:{};", *stage->o_.yoco_keep_rows));
    if (stage->o_.windowed_spans) hash.Update("windowed-spans;");
    if (stage->o_.paged_embedding) hash.Update("paged-embedding;");
  }
  state->identity = hash.Finish();
  return state;
}

Status ComponentStepSource::PrepareExecution() {
  const std::array<ComponentStepSource*, 1> sources{this};
  auto sealed = SealExecution(sources);
  if (!sealed) return std::unexpected(sealed.error());
  execution_ = std::move(*sealed);
  return {};
}

std::expected<std::optional<base::Sha256Digest>, std::string>
ComponentStepSource::ExecutionIdentity() const {
  if (!o_.execution_domain) return std::optional<base::Sha256Digest>{};
  if (!execution_) return std::unexpected("the required execution source is not prepared");
  for (std::size_t i = 0; i < execution_->owners.size(); ++i) {
    auto actual = execution_->owners[i]->Ready();
    if (!actual) return std::unexpected(actual.error());
    if (*actual != execution_->declarations[i])
      return std::unexpected("the execution backend changed after preparation");
  }
  return std::optional{execution_->identity};
}

StageExecutionFacts ComponentStepSource::StageFacts(std::uint16_t stage) const {
  bool runtime_keep_commit = false;
  const auto& backend = Backend();
  if (stage == o_.stage && o_.spec != nullptr && backend.registry != nullptr &&
      backend.device.arch != 0) {
    const bool has_hist = backend.registry->Find("llmp.gdn.owners_commit_hist").has_value();
    const bool has_step = backend.registry->Find("llmp.gdn.owners_commit_step").has_value();
    const bool has_kda_step = backend.registry->Find("llmp.kda.owners_commit_step").has_value();
    if (has_hist) {
      if (auto instances = components::InstancesOf(*o_.spec, stage); instances) {
        bool any_commit = false;
        bool all_runtime_keep_ok = true;
        for (const auto& layer : instances->layers) {
          for (const components::Instance& in : layer) {
            if (in.def->state == nullptr || in.def->commit == nullptr) continue;
            const model::StateContract contract = in.def->state(in);
            const bool commits =
                std::ranges::any_of(contract.tensors, [](const model::StateTensorContract& t) {
                  return t.rollback == model::Rollback::kCommit;
                });
            if (!commits) continue;
            any_commit = true;
            const bool gdn_ok = has_step && in.def->kind == "attention.gdn" &&
                                in.params.Int("head_dim") == 128 && in.params.Int("conv") == 4 &&
                                (in.params.Int("v_head_dim") == 0 ||
                                 in.params.Int("v_head_dim") == in.params.Int("head_dim")) &&
                                in.params.Int("num_householder") == 1;
            const bool kda_ok = has_kda_step && in.def->kind == "attention.kda" &&
                                in.params.Int("head_dim") == 128 && in.params.Int("conv") == 4;
            const std::int64_t ple_hist =
                in.def->kind == "residual.ple"
                    ? (in.params.Int("conv") - 1) * in.params.Int("dilation")
                    : 0;
            const bool ple_ok = in.def->kind == "residual.ple" && ple_hist >= 1 && ple_hist <= 16 &&
                                ((in.stage.width * in.stage.streams) % 128 == 0);
            const bool short_conv_kind =
                in.def->kind == "conv.short" || in.def->kind == "conv.gated_short";
            const std::int64_t sc_hist = short_conv_kind ? (in.params.Int("kernel") - 1) : 0;
            const bool short_conv_ok =
                short_conv_kind && sc_hist >= 1 && sc_hist <= 16 && (in.stage.width % 128 == 0);
            if (!gdn_ok && !kda_ok && !ple_ok && !short_conv_ok) {
              all_runtime_keep_ok = false;
              break;
            }
          }
          if (!all_runtime_keep_ok) break;
        }
        runtime_keep_commit = any_commit && all_runtime_keep_ok;
      }
    }
  }
  std::uint32_t head_rows = 0;
  bool head_supports_label_gather = false;
  if (stage == o_.stage && o_.spec != nullptr) {
    if (auto instances = components::InstancesOf(*o_.spec, stage);
        instances && instances->output && instances->output->def->kind == "head.linear") {
      const auto prefix = static_cast<std::uint64_t>(instances->output->params.Int("rows"));
      if (const auto& out_ref = o_.spec->stages[stage].heads.output) {
        for (const auto& b : out_ref->weights) {
          if (b.role != "weight") continue;
          const auto* holder = spec::HoldingStage(*o_.spec, o_.spec->stages[stage], b);
          std::span<const components::BoundTensor> table = o_.bindings.tensors;
          if (holder != nullptr && holder->artifact < o_.bindings.artifacts.size()) {
            table = o_.bindings.artifacts[holder->artifact];
          }
          for (const auto& t : table) {
            if (t.name == b.tensor && t.part == format::PartRole::kData) {
              const std::uint64_t rows = prefix != 0 ? prefix : t.format.shape.ne[1];
              if (rows <= UINT32_MAX) head_rows = static_cast<std::uint32_t>(rows);
              head_supports_label_gather = prefix == 0 &&
                                           instances->output->params.Int("bias_width") == 0 &&
                                           !instances->output->params.Flag("markov_rnn") &&
                                           ir::UnitBytes(t.format) != 0 && head_rows != 0;
              break;
            }
          }
          break;
        }
      }
    }
  }
  return {.uses_side_rows = UsesSideRows(stage),
          .uses_non_token_side_rows = UsesNonTokenSideRows(stage),
          .runtime_keep_commit = runtime_keep_commit,
          .head_rows = head_rows,
          .head_supports_label_gather = head_supports_label_gather,
          .commit_buffers = [this, stage](std::uint32_t max_rows) {
            return CommitBuffers(stage, max_rows);
          }};
}

Status ComponentStepSource::CheckExecutionUse(NumericalUse use) const {
  if (!o_.execution_domain) return {};
  if (auto identity = ExecutionIdentity(); !identity) return std::unexpected(identity.error());
  return o_.execution_domain->CheckMode(use);
}

Status ComponentStepSource::CheckExecutionShape(const planner::StepShape& shape) const {
  if (!o_.execution_domain) return {};
  if (auto identity = ExecutionIdentity(); !identity) return std::unexpected(identity.error());
  if (auto checked = o_.execution_domain->CheckShape(shape); !checked) return checked;
  if (!planner::Disabled(policy_, "rounded_indexer")) {
    const auto& own = shape.segments.front();  // CheckShape proved the bounded owner set.
    if (own.slot != 0 || own.past > o_.bindings.state->context ||
        own.rows > o_.bindings.state->context - own.past || own.read_cells == 0 ||
        own.read_cells > o_.bindings.state->context)
      return std::unexpected("rounded indexer owner exceeds its admitted context or rows");
  }
  return {};
}

planner::PlanKey ComponentStepSource::KeyBase() const {
  auto key = key_base_;
  if (execution_) {
    base::Sha256 hash;
    hash.Update(std::as_bytes(std::span(key.patterns)));
    hash.Update(std::as_bytes(std::span(execution_->identity)));
    key.patterns = hash.Finish();
  }
  return key;
}

void ComponentStepSource::EmitShapeParameters(const planner::StepShape& shape,
                                              model::ShapeParameterSink& out) const {
  if (!o_.require_capture) out.push_back(0x6e6f636170747572ULL);  // uncaptured selection identity
  if (!planner::Disabled(policy_, "state_bank_attention")) {
    out.push_back(0x737461746562616eULL);  // state-bank layout identity, fixed four words
    for (std::size_t word = 0; word < 4; ++word) {
      std::uint64_t value = 0;
      for (std::size_t byte = 0; byte < 8; ++byte)
        value |= std::uint64_t{layout_identity_[(word * 8) + byte]} << (byte * 8);
      out.push_back(value);
    }
  }
  for (const auto& in : shaped_)
    for (const auto& segment : shape.segments)
      in.def->shape_parameters(in.geometry, segment.rows, segment.past, shape.read_align, out);
}

std::expected<SpecializationChange, SpecializationError>
ComponentStepSource::NextSpecializationChange(const SpecializationRequest& request) const {
  if (!ValidSpecializationRequest(request) || request.shape.stage != o_.stage ||
      request.context != o_.bindings.state->context || request.shape.read_align == 0 ||
      request.shape.read_align % 256 != 0 ||
      (o_.slots != 0 && request.shape.segments.size() > o_.slots))
    return std::unexpected(SpecializationError::kRequest);
  const auto& own = request.shape.segments[request.owner];
  const bool frozen = model::ReadsFrozen(*o_.bindings.state);
  const auto read_end = std::uint64_t{own.past} + (frozen ? 0U : own.rows);
  if (own.rows > o_.bindings.state->max_rows || own.read_cells > request.context ||
      own.read_cells < read_end)
    return std::unexpected(SpecializationError::kRequest);
  // Fixed source/capture/layout words cannot change within this immutable
  // source. Every position-dependent component word is observed through the
  // SAME callback used by EmitShapeParameters; unknown annotations fail closed.
  auto sink = model::ShapeParameterSink::Observe(request.after, request.through);
  for (const auto& in : shaped_) {
    if (!in.def->shape_parameter_intervals) return SpecializationChange{};
    in.def->shape_parameters(in.geometry, own.rows, own.past, request.shape.read_align, sink);
  }
  const auto observed = sink.Next();
  if (!observed)
    return std::unexpected(observed.error() == model::ShapeParameterSink::Error::kOverflow
                               ? SpecializationError::kOverflow
                               : SpecializationError::kProvider);
  if (!observed->complete) return SpecializationChange{};
  SpecializationChange result{.coverage = SpecializationChange::Coverage::kComplete};
  if (observed->next)
    result.next = SpecializationBoundary{.position = *observed->next, .fact = observed->word + 1};
  // read_cells is already part of the actual plan key. The first owner whose
  // true frontier exceeds its currently padded/common plane changes that key.
  // For a shared common plane, other owners may remain inside it longer; the
  // predictor takes the earliest independently authenticated owner cutoff.
  if (own.read_cells < request.context) {
    const auto offset = frozen ? 0U : own.rows;
    const auto next = std::uint64_t{own.read_cells} - offset + 1;
    if (next > request.after && next <= request.through &&
        (!result.next || next < result.next->position))
      result.next =
          SpecializationBoundary{.position = static_cast<std::uint32_t>(next), .fact = UINT64_MAX};
  }
  return result;
}

planner::StateSpans ComponentStepSource::StateSpans(const planner::StepShape& shape,
                                                    const kernels::Addresses& addresses) const {
  return [this, &shape, &addresses](std::span<const planner::StateCellSlice> slices)
             -> std::optional<planner::StateSpanFact> {
    if (slices.empty()) return std::nullopt;
    const auto owner = slices.front().ref.segment;
    if (owner >= shape.segments.size()) return std::nullopt;
    std::vector<model::StateSlice> requested;
    for (const auto& slice : slices) {
      if (slice.ref.stage != o_.stage || slice.ref.segment != owner) return std::nullopt;
      requested.push_back({.layer = slice.ref.layer,
                           .tensor = slice.ref.tensor,
                           .first = slice.first,
                           .cells = slice.cells});
    }
    const auto& layout = *o_.bindings.state;
    auto bank = model::ContiguousStateSpan(layout, requested);
    if (!bank) return std::nullopt;
    // Addresses are of whole items. Prove one stage/slot base, not merely
    // adjacency of two unrelated allocations. Missing measurement addresses
    // are replaced together from this same immutable region by the lowering.
    std::optional<std::uint64_t> base;
    bool missing = false;
    for (const auto& slice : slices) {
      const auto item = std::ranges::find_if(layout.items, [&](const auto& item) {
        return item.layer == slice.ref.layer && item.tensor == slice.ref.tensor;
      });
      if (item == layout.items.end()) return std::nullopt;
      const auto address = addresses.state ? addresses.state(slice.ref) : 0;
      if (address == 0) {
        missing = true;
        continue;
      }
      if (address < item->offset) return std::nullopt;
      const auto candidate = address - item->offset;
      std::uint64_t end = 0;
      if (__builtin_add_overflow(candidate, layout.bytes, &end) || (base && *base != candidate))
        return std::nullopt;
      base = candidate;
    }
    if (missing && (!addresses.measuring() || base)) return std::nullopt;
    return planner::StateSpanFact{.bank = *bank, .region_bytes = layout.bytes};
  };
}

bool ComponentStepSource::UsesSideRows(std::uint16_t stage) const {
  return stage == o_.stage && !side_.empty();
}

bool ComponentStepSource::UsesNonTokenSideRows(std::uint16_t stage) const {
  if (stage != o_.stage) return false;
  return std::ranges::any_of(side_, [](const components::Instance& s) {
    return s.site != components::Site::kEmbedding || s.def->side_caller ||
           (s.def->side_count != nullptr && s.def->side_count(s) != 1);
  });
}

Status ComponentStepSource::SideRows(std::uint16_t stage, std::uint16_t component,
                                     std::span<const std::int32_t> history, std::uint32_t position,
                                     std::span<std::int32_t> out) const {
  if (stage != o_.stage) return std::unexpected("side rows name another stage");
  const auto found = std::ranges::find(side_, component, &components::Instance::index);
  if (found == side_.end()) return std::unexpected("side rows name no table component");
  if (o_.external_side_rows && found->def->kind == "side.ngram" &&
      found->params.Flag("dead_cuts_media") && !found->params.Given("multipliers")) {
    const auto& spec_stage = o_.spec->stages.at(o_.stage);
    for (const auto& s : spec_stage.side) {
      if (&s.source == found->ref && s.layers.size() == 1) {
        return o_.external_side_rows(s.layers.front(), history, position, out);
      }
    }
    return std::unexpected("external side rows lack a unique layer ID in spec");
  }
  return found->def->side_rows(*found, history, position, out);
}

Status ComponentStepSource::CheckSideRows(std::uint16_t stage, std::uint16_t component,
                                          std::span<const std::int32_t> ids) const {
  if (stage != o_.stage) return std::unexpected("side rows name another stage");
  const auto found = std::ranges::find(side_, component, &components::Instance::index);
  if (found != side_.end() && found->def->side_check != nullptr) {
    return found->def->side_check(*found, ids);
  }
  return StepSource::CheckSideRows(stage, component, ids);
}

std::expected<std::vector<CommitBuffer>, std::string> ComponentStepSource::CommitBuffers(
    std::uint16_t stage, std::uint32_t rows) const {
  if (!planner::Disabled(policy_, "rounded_indexer"))
    return std::unexpected("rounded indexer has no speculative commit buffers");
  if (stage != o_.stage || rows == 0 || rows > o_.bindings.state->context) {
    return std::unexpected("a commit buffer's stage or rows");
  }
  const bool commits = std::ranges::any_of(o_.bindings.state->items, [](const auto& item) {
    return item.contract.rollback == model::Rollback::kCommit;
  });
  if (!commits) return std::vector<CommitBuffer>{};
  std::optional<SharedCompilerAllowance::Use> compiler;
  if (o_.compiler) {
    auto paid = o_.compiler->Acquire(o_.compiler_bytes);
    if (!paid) return std::unexpected(paid.error());
    compiler.emplace(std::move(*paid));
  }
  OptionalInferencePayment memo_payment(o_);
  const std::uint64_t memo_bytes = o_.compiler ? o_.compiler_memo_bytes : memo_payment.bytes();
  ir::InferenceScope inference(o_.compiler ? o_.compiler->inference_cache() : nullptr, memo_bytes);
  planner::StepShape shape{
      .stage = stage,
      .phase = planner::Phase::kVerify,
      .segments = {{.rows = rows, .read_cells = o_.bindings.state->context, .outputs = rows}}};
  auto step = components::BuildStep(*o_.spec, stage, shape, o_.bindings,
                                    {.vocabulary = o_.vocabulary,
                                     .windowed_spans = o_.windowed_spans,
                                     .paged_embedding = o_.paged_embedding});
  if (!step) return std::unexpected(step.error());
  std::vector<CommitBuffer> buffers;
  for (const components::CommitSave& save : step->saves) {
    if (o_.assignment) {
      const auto* placement = o_.assignment->Find(save.component);
      if (!placement) return std::unexpected("unplaced commit buffer");
      if (!std::ranges::contains(placement->devices, o_.collective->Facts().rank)) continue;
    }
    const auto& tensor = step->graph.tensor(save.tensor);
    std::uint64_t bytes = sizeof(float);
    for (const std::uint64_t extent : tensor.shape().ne) bytes *= extent;
    if (local_kda_saves_) {
      const auto* placement = o_.assignment->Find(save.component);
      if (planner::LocalKdaSaves(*placement)) {
        if (tensor.ne(0) % placement->devices.size()) return std::unexpected("unaligned head save");
        bytes /= placement->devices.size();
      }
    }
    if (bytes % rows != 0) return std::unexpected("a commit save is not row-shaped");
    buffers.push_back({.layer = save.layer,
                       .component = save.component,
                       .what = save.what,
                       .row_bytes = bytes / rows});
  }
  return buffers;
}

std::optional<std::vector<StepSource::DrafterResourceRef>>
ComponentStepSource::TargetReadDrafterResources(std::size_t stage_count) const {
  if (stage_count <= 1) {
    return std::vector<DrafterResourceRef>{};
  }
  if (o_.stage != 0 || o_.spec == nullptr || o_.bindings.state == nullptr) {
    return std::nullopt;
  }
  std::optional<SharedCompilerAllowance::Use> compiler;
  if (o_.compiler) {
    auto paid = o_.compiler->Acquire(o_.compiler_bytes);
    if (!paid) return std::nullopt;
    compiler.emplace(std::move(*paid));
  }
  OptionalInferencePayment memo_payment(o_);
  const std::uint64_t memo_bytes = o_.compiler ? o_.compiler_memo_bytes : memo_payment.bytes();
  ir::InferenceScope inference(o_.compiler ? o_.compiler->inference_cache() : nullptr, memo_bytes);
  std::vector<DrafterResourceRef> out;
  for (const planner::Phase phase : {planner::Phase::kPrefill, planner::Phase::kDecode}) {
    planner::StepShape shape{
        .stage = 0, .phase = phase, .segments = {{.rows = 1, .read_cells = 1, .outputs = 1}}};
    auto step = components::BuildStep(*o_.spec, 0, shape, o_.bindings,
                                      {.vocabulary = o_.vocabulary,
                                       .windowed_spans = o_.windowed_spans,
                                       .paged_embedding = o_.paged_embedding});
    if (!step) return std::nullopt;
    for (const components::StepWeight& w : step->weights) {
      if (w.ref.stage == 0) continue;
      if (w.ref.stage >= stage_count) return std::nullopt;
      if (w.ref.expert_array) {
        // Stage 0 should not touch a drafter's expert array; fail safe.
        return std::nullopt;
      }
      for (const auto& [name, role] : w.parts) {
        (void)role;
        out.push_back({.stage = w.ref.stage, .name = name});
      }
    }
  }
  return out;
}

std::expected<std::unique_ptr<kernels::StepProgram>, std::string> ComponentStepSource::Build(
    const planner::StepShape& shape, const kernels::Addresses& addresses) {
  return BuildWith(shape, addresses, nullptr);
}
std::expected<std::unique_ptr<kernels::StepProgram>, std::string> ComponentStepSource::BuildPrivate(
    const planner::StepShape& shape, const kernels::Addresses& addresses,
    const kernels::ExecutionResources& resources) {
  if (!o_.backend.owner || resources.parent() != o_.backend.owner.get())
    return std::unexpected("private step resources belong to another canonical source backend");
  return BuildWith(shape, addresses, &resources);
}
std::expected<std::unique_ptr<kernels::StepProgram>, std::string> ComponentStepSource::BuildWith(
    const planner::StepShape& shape, const kernels::Addresses& addresses,
    const kernels::ExecutionResources* resources) {
  if (auto checked = CheckExecutionShape(shape); !checked) return std::unexpected(checked.error());
  if (shape.stage != o_.stage) {
    return std::unexpected(
        std::format("a step of stage {} from stage {}'s source", shape.stage, o_.stage));
  }
  std::optional<SharedCompilerAllowance::Use> compiler;
  if (o_.compiler) {
    auto paid = o_.compiler->Acquire(o_.compiler_bytes);
    if (!paid) return std::unexpected(paid.error());
    compiler.emplace(std::move(*paid));
  }
  OptionalInferencePayment memo_payment(o_);
  const std::uint64_t memo_bytes = o_.compiler ? o_.compiler_memo_bytes : memo_payment.bytes();
  ir::InferenceScope inference(o_.compiler ? o_.compiler->inference_cache() : nullptr, memo_bytes);
  // The narrowed final layer is the policy's (planner/pattern.h
  // narrow_final).
  auto step =
      shape.phase == planner::Phase::kCommit
          ? components::BuildCommit(*o_.spec, o_.stage, shape, o_.bindings)
          : components::BuildStep(
                *o_.spec, o_.stage, shape, o_.bindings,
                {.narrow = !planner::Disabled(policy_, "narrow_final"),
                 .yoco_keep_rows = o_.yoco_keep_rows,
                 .vocabulary = o_.vocabulary,
                 .windowed_spans = o_.windowed_spans,
                 .paged_embedding = o_.paged_embedding,
                 .indexer_precision = policy_.products.fp4_indexer ? ir::QueryRounding::kFp4
                                                                   : ir::QueryRounding::kF16,
                 .rounded_indexer = !planner::Disabled(policy_, "rounded_indexer"),
                 .rounded_index_mask = !planner::Disabled(policy_, "rounded_index_mask"),
                 .mla_prefill = MlaPrefillOf(policy_),
                 .device_arch = Backend().device.arch});
  if (!step) return std::unexpected(std::move(step.error()));
  std::vector<planner::CollectiveGroup> groups;
  std::vector<planner::ConstantValues> constants;
  if (o_.assignment) {
    const auto driver = o_.assignment->stages.size() > 1 ? std::optional{0U} : std::nullopt;
    auto parts =
        planner::Partition(step->graph, *o_.assignment, step->saves, driver, local_kda_saves_);
    if (!parts) return std::unexpected(parts.error());
    auto device = std::ranges::find(parts->devices, o_.collective->Facts().rank,
                                    &planner::DeviceGraph::device);
    if (device == parts->devices.end()) return std::unexpected("missing device graph");
    step = planner::LocalStep(*step, *device, parts->outputs,
                              static_cast<bool>(o_.external_side_rows));
    if (!step) return std::unexpected(step.error());
    if (o_.fits_weight) {
      for (const auto& weight : step->weights) {
        auto parts_of = format::PartsOf(step->graph.tensor(weight.tensor).format);
        if (!parts_of) return std::unexpected("invalid partition weight format");
        for (const auto& part : parts_of->parts())
          if (!o_.fits_weight(weight.ref, part))
            return std::unexpected(std::format("partition weight exceeds bound resource: {}",
                                               step->graph.name(weight.tensor)));
      }
    }
    groups = std::move(parts->groups);
    constants = std::move(device->constants);
  }
  // Keep the existing placement set. Cell positions are synthesized by
  // masks; commit rows retain their legacy reserved place but are bound to
  // external saved rows, so receive no arena alignment guarantee.
  std::vector<ir::TensorId> staged;
  std::vector<ir::TensorId> aligned_staged;
  for (const components::StepInput& input : step->inputs) {
    // Cell positions a node other than a mask reads are staged values.
    const bool held = input.kind == components::InputKind::kCellPositions && !input.values;
    if (!held) staged.push_back(input.tensor);
    if (!held && input.kind != components::InputKind::kCommitRows)
      aligned_staged.push_back(input.tensor);
  }
  for (const auto& constant : constants) staged.push_back(constant.local);
  planner::LaneTags lane_tags;
  if (Backend().lanes.count != 0 &&
      (shape.phase == planner::Phase::kDecode || shape.phase == planner::Phase::kVerify ||
       shape.phase == planner::Phase::kDraft)) {
    std::uint32_t region = 0;
    std::vector<std::uint32_t> pending_owner_nodes;
    std::uint16_t last_owner_component = components::kFrameworkComponent;
    std::uint32_t current_owner_subspan = 0;
    std::vector<std::uint32_t> pending_owner_subspans;
    bool in_branch_region = false;
    std::uint16_t last_branch_component = components::kFrameworkComponent;
    std::vector<std::uint32_t> pending_branch_nodes;
    const auto flush_branch_region = [&] {
      if (pending_branch_nodes.empty()) return;
      const BranchOverlapMetrics metrics =
          EstimateBranchRegionMetrics(step->graph, pending_branch_nodes, shape.rows());
      if (ShouldOverlapBranchRegion(Backend().device, metrics)) {
        ++region;
        for (const std::uint32_t idx : pending_branch_nodes) {
          const auto& bnode = step->graph.nodes()[idx];
          const std::uint8_t lane =
              bnode.branch == 1
                  ? std::uint8_t{0}
                  : static_cast<std::uint8_t>(((bnode.branch - 2) % Backend().lanes.count) + 1);
          lane_tags.emplace_back(ir::NodeId{idx}, planner::LaneTag{.lane = lane, .region = region});
        }
      }
      pending_branch_nodes.clear();
      in_branch_region = false;
    };
    const auto flush_owner_region = [&] {
      if (pending_owner_nodes.empty()) return;
      std::uint8_t first_segment = ir::kJoinedSegment;
      bool multiple_segments = false;
      for (const std::uint32_t idx : pending_owner_nodes) {
        const auto& onode = step->graph.nodes()[idx];
        if (onode.nout == 0) continue;
        const auto seg = step->graph.tensor(onode.out[0]).segment;
        if (seg == ir::kJoinedSegment) continue;
        if (first_segment == ir::kJoinedSegment) {
          first_segment = seg;
        } else if (seg != first_segment) {
          multiple_segments = true;
          break;
        }
      }
      if (multiple_segments) {
        const OwnerOverlapMetrics metrics =
            EstimateOwnerRegionMetrics(step->graph, pending_owner_nodes, shape);
        if (ShouldOverlapOwnerRegion(Backend().device, metrics)) {
          std::uint32_t last_subspan = std::numeric_limits<std::uint32_t>::max();
          for (std::size_t k = 0; k < pending_owner_nodes.size(); ++k) {
            const std::uint32_t idx = pending_owner_nodes[k];
            const std::uint32_t subspan = pending_owner_subspans[k];
            if (subspan != last_subspan) {
              ++region;
              last_subspan = subspan;
            }
            const auto& onode = step->graph.nodes()[idx];
            const auto segment = step->graph.tensor(onode.out[0]).segment;
            lane_tags.emplace_back(
                ir::NodeId{idx},
                planner::LaneTag{
                    .lane = static_cast<std::uint8_t>((segment % Backend().lanes.count) + 1),
                    .region = region,
                });
          }
        }
      }
      pending_owner_nodes.clear();
      pending_owner_subspans.clear();
      last_owner_component = components::kFrameworkComponent;
      current_owner_subspan = 0;
    };
    for (std::uint32_t i = 0; i < step->graph.nodes().size(); ++i) {
      const auto& node = step->graph.nodes()[i];
      if (node.component == components::kFrameworkComponent) {
        // Keep per-owner framework ops (e.g. MaskBuild) from splitting an
        // owner region; non-leaf kJoined framework ops act as barriers.
        if (!ir::IsLeaf(node.key.op) && node.batch == ir::Batch::kJoined) {
          flush_branch_region();
          flush_owner_region();
        }
        continue;
      }
      if (shape.segments.size() > 1 && node.batch == ir::Batch::kPerOwner && node.nout > 0) {
        const auto segment = step->graph.tensor(node.out[0]).segment;
        if (segment != ir::kJoinedSegment) {
          flush_branch_region();
          if (node.component != last_owner_component) {
            flush_owner_region();
            last_owner_component = node.component;
            current_owner_subspan = 0;
          }
          pending_owner_nodes.push_back(i);
          pending_owner_subspans.push_back(current_owner_subspan);
          continue;
        }
      }
      if (!ir::IsLeaf(node.key.op)) {
        flush_owner_region();
      }
      const bool branch_eligible = node.batch == ir::Batch::kJoined || shape.segments.size() == 1;
      if (branch_eligible && node.branch != 0) {
        if (!in_branch_region || node.component != last_branch_component) {
          flush_branch_region();
          in_branch_region = true;
          last_branch_component = node.component;
        }
        pending_branch_nodes.push_back(i);
      } else if (!ir::IsLeaf(node.key.op) && branch_eligible && node.branch == 0) {
        flush_branch_region();
      }
    }
    flush_branch_region();
    flush_owner_region();
  }
  const auto state_spans = StateSpans(shape, addresses);
  // The policy's own step rules (its mapping's data: a fast form taken
  // only by small solo steps, a tighter row bound past some rows).
  auto ruled = planner::ForStep(policy_, shape.rows(), shape.segments.size());
  if (!ruled) return std::unexpected(std::move(ruled.error()));
  const planner::Policy step_policy = std::move(*ruled);
  const GraphBuildIO io{step->graph, step->graph.inputs(), step->graph.outputs(), step->weights};
  planner::PlanOptions plan_options{.row_invariant = shape.row_invariant,
                                    .capturable = o_.require_capture,
                                    .staged = std::move(staged),
                                    .lanes = std::move(lane_tags),
                                    .on_stream = Backend().on_stream,
                                    .written = Backend().written,
                                    .within = Backend().within,
                                    .shape = &shape,
                                    .state_spans = state_spans,
                                    .alignment_staged = std::move(aligned_staged),
                                    .observed_bound_model = o_.bound_digest,
                                    .observed_model_spec = semantic_identity_};
  const kernels::TokenLowerInput token{*step, shape, o_.bindings.state->context, state_spans};
  auto plan =
      PlanComponentProgram(io, Backend(), step_policy, addresses, std::move(plan_options), token);
  if (!plan) return std::unexpected(std::move(plan.error()));
  if (!o_.compiler) {
    // A manual backend's optional memo loan must never compete with its
    // mandatory lowering/report loans. Planning is complete; destroy the
    // cache before returning its payment and asking for backend storage.
    inference.Release();
    memo_payment.Release();
  }
  kernels::LowerInput input{*plan, io, addresses, token};
  input.collective = o_.collective;
  input.groups = groups;
  auto program = LowerComponentPlan(input, Backend(), step_policy, o_.validate_program,
                                    o_.backend.owner, resources);
  if (program) {
    for (const auto& constant : constants) {
      auto bytes = constant.ints.empty() ? std::as_bytes(std::span(constant.values))
                                         : std::as_bytes(std::span(constant.ints));
      (**program).AddPartitionConstant(constant.local, bytes);
    }
  }
  if (program && compiler) {
    auto held = std::make_shared<SharedCompilerAllowance::Use>(std::move(*compiler));
    if (!(**program).HoldConstruction(std::move(held)))
      return std::unexpected("lowered program already has a construction owner");
  }
  return program;
}

std::expected<std::unique_ptr<StagedStepSource>, std::string> StagedStepSource::Create(
    std::vector<std::unique_ptr<ComponentStepSource>> stages) {
  if (stages.empty()) return std::unexpected("a staged step source needs a stage");
  base::Sha256 patterns;
  base::Sha256 policies;
  base::Sha256 registries;
  base::Sha256 backends;
  for (std::size_t i = 0; i < stages.size(); ++i) {
    if (stages[i] == nullptr || stages[i]->stage() != i) {
      return std::unexpected(std::format("stage {}'s step source is not its own", i));
    }
    if (stages[i]->bound_digest() != stages.front()->bound_digest()) {
      return std::unexpected(std::format("stage {}'s step source plans another bound spec", i));
    }
    const planner::PlanKey key = stages[i]->KeyBase();
    patterns.Update(std::as_bytes(std::span(key.patterns)));
    policies.Update(std::as_bytes(std::span(key.policy)));
    registries.Update(std::as_bytes(std::span(key.registry)));
    backends.Update(std::as_bytes(std::span(key.backend)));
    backends.Update(key.capturable ? "capturable" : "ordinary");
  }
  planner::PlanKey key = stages.front()->KeyBase();
  key.patterns = patterns.Finish();
  key.policy = policies.Finish();
  key.registry = registries.Finish();
  key.backend = backends.Finish();
  return std::unique_ptr<StagedStepSource>(new StagedStepSource(std::move(stages), key));
}

Status StagedStepSource::PrepareExecution() {
  if (!stages_.front()->o_.execution_domain) {
    for (const auto& stage : stages_)
      if (stage->o_.execution_domain || stage->o_.backend.owner)
        return std::unexpected("a required execution composition omits a stage");
    return {};
  }
  const auto funder = stages_.front()->o_.backend.owner;
  std::uint64_t temporary = 0;
  if (__builtin_mul_overflow(static_cast<std::uint64_t>(stages_.size()),
                             sizeof(ComponentStepSource*), &temporary) ||
      __builtin_add_overflow(temporary, std::uint64_t{128}, &temporary) || !funder ||
      !funder->Charge(temporary))
    return std::unexpected("execution composition pointers were not funded");
  std::vector<ComponentStepSource*> views;
  views.reserve(stages_.size());
  for (const auto& stage : stages_) views.push_back(stage.get());
  auto sealed = ComponentStepSource::SealExecution(views);
  decltype(views){}.swap(views);
  funder->Release(temporary);
  if (!sealed) return std::unexpected(sealed.error());
  for (auto& stage : stages_) stage->execution_ = *sealed;
  if (*sealed) {
    base::Sha256 hash;
    hash.Update(std::as_bytes(std::span(key_.patterns)));
    hash.Update(std::as_bytes(std::span((*sealed)->identity)));
    key_.patterns = hash.Finish();
  }
  return {};
}

std::expected<std::optional<base::Sha256Digest>, std::string> StagedStepSource::ExecutionIdentity()
    const {
  return stages_.front()->ExecutionIdentity();
}

Status StagedStepSource::CheckExecutionUse(NumericalUse use) const {
  return stages_.front()->CheckExecutionUse(use);
}

Status StagedStepSource::CheckExecutionShape(const planner::StepShape& shape) const {
  if (shape.stage >= stages_.size()) return std::unexpected("execution shape names no stage");
  return stages_[shape.stage]->CheckExecutionShape(shape);
}

void StagedStepSource::EmitShapeParameters(const planner::StepShape& shape,
                                           model::ShapeParameterSink& out) const {
  if (shape.stage < stages_.size()) stages_[shape.stage]->EmitShapeParameters(shape, out);
}

std::expected<std::unique_ptr<kernels::StepProgram>, std::string> StagedStepSource::Build(
    const planner::StepShape& shape, const kernels::Addresses& addresses) {
  if (shape.stage >= stages_.size()) {
    return std::unexpected(std::format("a step of stage {}, which the model lacks", shape.stage));
  }
  return stages_[shape.stage]->Build(shape, addresses);
}

StageExecutionFacts StagedStepSource::StageFacts(std::uint16_t stage) const {
  if (stage < stages_.size()) return stages_[stage]->StageFacts(stage);
  return {
      .commit_buffers = [](std::uint32_t) -> std::expected<std::vector<CommitBuffer>, std::string> {
        return std::unexpected("a commit names no stage");
      }};
}

bool ComponentStepSource::SideRowsTakeMedia(std::uint16_t stage) const {
  // Not vacuously: a target without side rows reads no history by token
  // here at all (its row tables are another matter, review N1).
  return stage == o_.stage && !side_.empty() &&
         std::ranges::all_of(side_,
                             [](const components::Instance& s) { return s.def->side_media_rows; });
}

bool ComponentStepSource::SideRowsAreCallers(std::uint16_t stage) const {
  return stage == o_.stage && std::ranges::any_of(side_, [](const components::Instance& s) {
           return s.def->side_caller;
         });
}

bool StagedStepSource::SideRowsAreCallers(std::uint16_t stage) const {
  return stage < stages_.size() && stages_[stage]->SideRowsAreCallers(stage);
}

bool StagedStepSource::SideRowsTakeMedia(std::uint16_t stage) const {
  return stage < stages_.size() && stages_[stage]->SideRowsTakeMedia(stage);
}

bool StagedStepSource::UsesSideRows(std::uint16_t stage) const {
  return stage < stages_.size() && stages_[stage]->UsesSideRows(stage);
}

bool StagedStepSource::UsesNonTokenSideRows(std::uint16_t stage) const {
  return stage < stages_.size() && stages_[stage]->UsesNonTokenSideRows(stage);
}

Status StagedStepSource::SideRows(std::uint16_t stage, std::uint16_t component,
                                  std::span<const std::int32_t> history, std::uint32_t position,
                                  std::span<std::int32_t> out) const {
  if (stage >= stages_.size()) return std::unexpected("side rows name no stage");
  return stages_[stage]->SideRows(stage, component, history, position, out);
}

Status StagedStepSource::CheckSideRows(std::uint16_t stage, std::uint16_t component,
                                       std::span<const std::int32_t> ids) const {
  if (stage >= stages_.size()) return std::unexpected("side rows name no stage");
  return stages_[stage]->CheckSideRows(stage, component, ids);
}

std::expected<std::vector<CommitBuffer>, std::string> StagedStepSource::CommitBuffers(
    std::uint16_t stage, std::uint32_t rows) const {
  if (stage >= stages_.size()) return std::unexpected("a commit names no stage");
  return stages_[stage]->CommitBuffers(stage, rows);
}

std::optional<std::vector<StepSource::DrafterResourceRef>>
StagedStepSource::TargetReadDrafterResources(std::size_t stage_count) const {
  if (stages_.empty() || stages_[0] == nullptr) return std::nullopt;
  return stages_[0]->TargetReadDrafterResources(stage_count);
}

namespace {

std::uint64_t CeilDiv(std::uint64_t a, std::uint64_t b) { return b == 0 ? 0 : (a + b - 1) / b; }

std::uint64_t ScaledFractionCeil(std::uint64_t total, std::uint64_t num, std::uint64_t den) {
  if (total == 0 || num == 0) return 0;
  if (den <= 1 || num >= den) return total;
  return (total / den) * num + CeilDiv((total % den) * num, den);
}

ir::TensorId RootTensorId(const ir::Graph& graph, ir::TensorId id) {
  for (int hop = 0; hop < 16 && id.valid() && id.v < graph.tensor_count(); ++hop) {
    const auto next = graph.tensor(id).view_of;
    if (!next.valid()) break;
    id = next;
  }
  return id;
}

std::uint64_t EstimateTensorBytes(const ir::TensorDesc& t) {
  if (const auto parts = format::PartsOf(t.format)) {
    std::uint64_t total = 0;
    for (const auto& part : parts->parts()) {
      total += part.bytes;
    }
    return total;
  }
  const std::uint64_t elems = ir::Elements(t.shape());
  if (elems == 0) return 0;
  const auto& info = format::Info(t.format.encoding);
  if (t.format.params.k_bits > 0 && info.block_bytes == 0) {
    return CeilDiv(elems * t.format.params.k_bits, 8U);
  }
  if (info.block_bytes > 0 && info.block_elements > 0) {
    return CeilDiv(elems, info.block_elements) * info.block_bytes;
  }
  if (info.element_bits > 0) {
    return CeilDiv(elems * info.element_bits, 8U);
  }
  return elems * 2U;
}

bool IsMultiWeightProductKey(ir::OpKey key) {
  return key == ir::Fused(ir::FusedKind::kPreparedProducts) ||
         key == ir::Fused(ir::FusedKind::kBf16SiblingProducts) ||
         key == ir::Fused(ir::FusedKind::kMxfp8SiblingProducts) ||
         key == ir::Fused(ir::FusedKind::kMatMulGlu) ||
         key == ir::Fused(ir::FusedKind::kPreparedI16ProductGlu);
}

bool IsRoutedMoeKey(ir::OpKey key) {
  return key == ir::Primitive(ir::Op::kMatMulId) || key == ir::Fused(ir::FusedKind::kMatMulIdGlu) ||
         key == ir::Fused(ir::FusedKind::kMatMulIdAdd) ||
         key == ir::Fused(ir::FusedKind::kMatMulIdCombine) ||
         key == ir::Fused(ir::FusedKind::kMoeExperts) ||
         key == ir::Fused(ir::FusedKind::kRoutedExperts);
}

std::uint8_t RoutedIdsSourceIndex(ir::OpKey key) {
  if (key == ir::Fused(ir::FusedKind::kRoutedExperts)) return 4;
  if (key == ir::Fused(ir::FusedKind::kMatMulIdGlu) ||
      key == ir::Fused(ir::FusedKind::kMoeExperts)) {
    return 3;
  }
  return 2;
}

std::uint64_t RoutedSlotsUsed(const ir::Graph& graph, const ir::Node& node) {
  std::uint64_t slots = 8;
  const std::uint8_t ids_src = RoutedIdsSourceIndex(node.key);
  if (node.nsrc > ids_src && node.src[ids_src].valid()) {
    const auto& ids = graph.tensor(node.src[ids_src]);
    if (ids.ne(0) > 0) slots = ids.ne(0);
  } else if (node.key == ir::Primitive(ir::Op::kMatMulId) && node.nsrc >= 2 &&
             node.src[1].valid()) {
    const auto& b = graph.tensor(node.src[1]);
    if (b.ne(1) > 1) slots = b.ne(1);
  }
  return slots;
}

bool IsAttentionKey(ir::OpKey key) {
  return key == ir::Primitive(ir::Op::kAttention) ||
         key == ir::Fused(ir::FusedKind::kBiasedAttention) ||
         key == ir::Fused(ir::FusedKind::kRelativeWindowAttention) ||
         key == ir::Fused(ir::FusedKind::kStatelessAttention) ||
         key == ir::Fused(ir::FusedKind::kStateBankAttention);
}

bool IsRecurrentScanKey(ir::OpKey key) {
  return key == ir::Primitive(ir::Op::kGatedDeltaNet) ||
         key == ir::Fused(ir::FusedKind::kGdnStep) || key == ir::Fused(ir::FusedKind::kSsmScan) ||
         key == ir::Fused(ir::FusedKind::kGdpRecurrenceF32);
}

std::uint64_t EstimateNodeCtas(const ir::Graph& graph, const ir::Node& node, std::uint32_t rows) {
  if (planner::LaunchesNothing(node.key)) return 0;
  const std::uint64_t r = std::max<std::uint64_t>(rows, 1U);
  if (node.key == ir::Primitive(ir::Op::kGetRows) && node.nsrc >= 2 && node.src[0].valid() &&
      node.src[1].valid()) {
    const auto& table = graph.tensor(node.src[0]);
    const auto& ids = graph.tensor(node.src[1]);
    const std::uint64_t lookup_rows = std::max<std::uint64_t>(ir::Elements(ids.shape()), r);
    const std::uint64_t col_tiles = std::max<std::uint64_t>(CeilDiv(table.ne(0), 64U), 1U);
    return lookup_rows * col_tiles;
  }
  if (node.key == ir::Fused(ir::FusedKind::kGdpRecurrenceF32)) {
    const auto p = node.Params<ir::GdpRecurrenceParams>();
    const std::uint64_t hv = std::max<std::uint64_t>(p.v_heads, 1U);
    const std::uint64_t dv = std::max<std::uint64_t>(p.v_head_dim, 1U);
    return hv * std::max<std::uint64_t>(CeilDiv(dv, 8U), 1U);
  }
  if (IsRecurrentScanKey(node.key) && node.nsrc >= 3 && node.src[2].valid()) {
    const auto& v = graph.tensor(node.src[2]);
    const std::uint64_t sv = std::max<std::uint64_t>(v.ne(0), 1U);
    const std::uint64_t heads = std::max<std::uint64_t>(v.ne(1), 1U);
    const std::uint64_t batch = std::max<std::uint64_t>(v.ne(3), 1U);
    return heads * std::max<std::uint64_t>(CeilDiv(sv, 16U), 1U) * batch;
  }
  if (IsAttentionKey(node.key) && node.nsrc >= 1 && node.src[0].valid()) {
    const auto& q = graph.tensor(node.src[0]);
    if (node.key == ir::Fused(ir::FusedKind::kStatelessAttention)) {
      const std::uint64_t dk = q.ne(0);
      const std::uint64_t hq = std::max<std::uint64_t>(q.ne(1), 1U);
      const std::uint64_t nq = std::max<std::uint64_t>(q.ne(2), r);
      const std::uint64_t hk =
          (node.nsrc >= 2 && node.src[1].valid() && graph.tensor(node.src[1]).ne(1) > 0)
              ? graph.tensor(node.src[1]).ne(1)
              : hq;
      const std::uint64_t nk =
          (node.nsrc >= 2 && node.src[1].valid()) ? graph.tensor(node.src[1]).ne(2) : 0U;
      const std::uint64_t dv =
          (node.nsrc >= 3 && node.src[2].valid() && graph.tensor(node.src[2]).ne(0) > 0)
              ? graph.tensor(node.src[2]).ne(0)
              : dk;
      const std::uint64_t q_tiles = std::max<std::uint64_t>(CeilDiv(nq, 16U), 1U);
      const std::uint64_t split_k =
          nk > 512U ? std::min<std::uint64_t>(CeilDiv(nk, 512U), 16U) : 1U;
      if (dk >= 256U || dv >= 256U) {
        const std::uint64_t dv_tiles = std::max<std::uint64_t>(CeilDiv(dv, 256U), 1U);
        return hq * dv_tiles * q_tiles * split_k;
      }
      const std::uint64_t head_groups = hk < hq ? std::max<std::uint64_t>(hk, CeilDiv(hq, 4U)) : hq;
      return head_groups * q_tiles * split_k;
    }
    const bool state_bank = (node.key == ir::Fused(ir::FusedKind::kStateBankAttention));
    const std::uint64_t dk = q.ne(0);
    const std::uint64_t nq = std::max<std::uint64_t>(q.ne(1), r);
    const std::uint64_t hq = std::max<std::uint64_t>(q.ne(2), 1U);
    const std::uint64_t batch = std::max<std::uint64_t>(q.ne(3), 1U);
    std::uint64_t hk = state_bank ? 1U : hq;
    std::uint64_t nk = 0;
    std::uint64_t dv = dk;
    if (state_bank) {
      if (node.nsrc >= 2 && node.src[1].valid()) nk += graph.tensor(node.src[1]).ne(2);
      if (node.nsrc >= 3 && node.src[2].valid()) nk += graph.tensor(node.src[2]).ne(2);
    } else {
      if (node.nsrc >= 2 && node.src[1].valid()) {
        const auto& k = graph.tensor(node.src[1]);
        nk = k.ne(1);
        if (k.ne(2) > 0) hk = k.ne(2);
      }
      if (node.nsrc >= 3 && node.src[2].valid() && graph.tensor(node.src[2]).ne(0) > 0) {
        dv = graph.tensor(node.src[2]).ne(0);
      }
    }
    const std::uint64_t q_tiles = std::max<std::uint64_t>(CeilDiv(nq, 16U), 1U);
    const std::uint64_t split_k = nk > 512U ? std::min<std::uint64_t>(CeilDiv(nk, 512U), 16U) : 1U;
    if (dk >= 256U || dv >= 256U) {
      const std::uint64_t dv_tiles = std::max<std::uint64_t>(CeilDiv(dv, 256U), 1U);
      return hq * dv_tiles * q_tiles * split_k * batch;
    }
    const std::uint64_t head_groups = hk < hq ? std::max<std::uint64_t>(hk, CeilDiv(hq, 4U)) : hq;
    return head_groups * q_tiles * split_k * batch;
  }
  const auto shape = planner::SelectionView::Shape(graph, node, node.key);
  if (shape.n > 0 && shape.k > 0) {
    // Product/projection op: ~64 output columns per CTA, 16-row tiles.
    std::uint64_t out_cols = shape.n;
    if (IsMultiWeightProductKey(node.key) && node.nsrc >= 2) {
      std::uint64_t sum_cols = 0;
      for (std::uint8_t s = 0; s + 1 < node.nsrc; ++s) {
        if (!node.src[s].valid()) continue;
        const auto& w = graph.tensor(node.src[s]);
        if (w.ne(0) == shape.k && w.ne(1) > 0) sum_cols += w.ne(1);
      }
      if (sum_cols > 0) out_cols = sum_cols;
    }
    std::uint64_t eff_rows = r;
    if (IsRoutedMoeKey(node.key)) {
      eff_rows = r * RoutedSlotsUsed(graph, node);
    }
    const std::uint64_t col_tiles = std::max<std::uint64_t>(CeilDiv(out_cols, 64U), 1U);
    const std::uint64_t row_tiles = std::max<std::uint64_t>(CeilDiv(eff_rows, 16U), 1U);
    return col_tiles * row_tiles;
  }
  return r;
}

struct SeenWeightRoot {
  ir::TensorId root;
  std::uint64_t root_bytes = 0;
  std::uint64_t accounted = 0;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> slices;
};

std::uint64_t EstimateNodeWeightBytes(const ir::Graph& graph, const ir::Node& node,
                                      std::uint32_t rows,
                                      std::vector<SeenWeightRoot>* seen_roots = nullptr) {
  const std::uint64_t r = std::max<std::uint64_t>(rows, 1U);
  const bool routed = IsRoutedMoeKey(node.key);
  const std::uint64_t used = routed ? RoutedSlotsUsed(graph, node) : 0U;
  std::uint64_t max_experts = 1U;
  if (routed) {
    for (std::uint8_t s = 0; s < node.nsrc; ++s) {
      if (!node.src[s].valid()) continue;
      const auto& t = graph.tensor(node.src[s]);
      if (t.role != ir::Role::kWeight) continue;
      max_experts = std::max<std::uint64_t>(max_experts, t.ne(2));
    }
  }
  std::uint64_t bytes = 0;
  for (std::uint8_t s = 0; s < node.nsrc; ++s) {
    if (!node.src[s].valid()) continue;
    const ir::TensorId src_id = node.src[s];
    const auto& t = graph.tensor(src_id);
    if (t.role != ir::Role::kWeight) continue;
    const std::uint64_t total = EstimateTensorBytes(t);
    std::uint64_t contrib = 0;
    if (routed) {
      const std::uint64_t experts =
          t.ne(2) > 1 ? t.ne(2) : (max_experts > 1 && t.ne(1) == max_experts ? max_experts : 1U);
      const std::uint64_t active = std::min<std::uint64_t>(used * r, experts);
      contrib = ScaledFractionCeil(total, active, experts);
    } else if (node.key == ir::Primitive(ir::Op::kGetRows) && s == 0 && node.nsrc >= 2 &&
               node.src[1].valid()) {
      const std::uint64_t vocab = std::max<std::uint64_t>(t.ne(1) * t.ne(2) * t.ne(3), 1U);
      const std::uint64_t lookup_rows =
          std::min<std::uint64_t>(ir::Elements(graph.tensor(node.src[1]).shape()), vocab);
      contrib = ScaledFractionCeil(total, lookup_rows, vocab);
    } else {
      contrib = total;
    }
    if (seen_roots != nullptr) {
      const ir::TensorId root =
          src_id.v < graph.tensor_count() ? graph.root(src_id) : RootTensorId(graph, src_id);
      auto it = std::ranges::find_if(*seen_roots,
                                     [root](const SeenWeightRoot& e) { return e.root == root; });
      if (it == seen_roots->end()) {
        const std::uint64_t rb =
            root.v < graph.tensor_count() ? EstimateTensorBytes(graph.tensor(root)) : total;
        seen_roots->push_back(SeenWeightRoot{
            .root = root, .root_bytes = std::max(rb, total), .accounted = 0U, .slices = {}});
        it = std::prev(seen_roots->end());
      }
      const std::pair<std::uint64_t, std::uint64_t> slice{t.is_view() ? t.view_offset : 0U, total};
      if (std::ranges::find(it->slices, slice) != it->slices.end()) continue;
      it->slices.push_back(slice);
      const std::uint64_t remaining =
          it->root_bytes > it->accounted ? (it->root_bytes - it->accounted) : 0U;
      contrib = std::min(contrib, remaining);
      it->accounted += contrib;
    }
    bytes += contrib;
  }
  return bytes;
}

std::uint64_t EstimateNodeActivationBytes(const ir::Graph& graph, const ir::Node& node) {
  std::uint64_t bytes = 0;
  for (std::uint8_t s = 0; s < node.nsrc; ++s) {
    if (!node.src[s].valid()) continue;
    const auto& t = graph.tensor(node.src[s]);
    if (t.role == ir::Role::kWeight) continue;
    bytes += EstimateTensorBytes(t);
  }
  for (std::uint8_t o = 0; o < node.nout; ++o) {
    if (!node.out[o].valid()) continue;
    bytes += EstimateTensorBytes(graph.tensor(node.out[o]));
  }
  return bytes;
}

}  // namespace

bool ShouldOverlapBranchRegion(const planner::DeviceFacts& device,
                               const BranchOverlapMetrics& metrics) {
  const std::uint64_t sm_count = device.multiprocessors > 0 ? device.multiprocessors : 48U;
  // Realistic co-resident compute CTAs per SM is capped at 2 for heavy branch kernels.
  const std::uint64_t blocks_per_sm =
      device.max_blocks_per_sm > 0 ? std::min<std::uint64_t>(device.max_blocks_per_sm, 2U) : 2U;
  const std::uint64_t wave_blocks = sm_count * blocks_per_sm;
  const std::uint64_t min_cta = std::min(metrics.cta_a, metrics.cta_b);
  const std::uint64_t max_cta = std::max(metrics.cta_a, metrics.cta_b);
  const std::uint64_t sum_cta = metrics.cta_a + metrics.cta_b;
  // Overlap only when both branches fit in one wave, or the smaller branch
  // under-fills the device while the larger branch does not already spill
  // past one full wave (preventing L2 thrashing when MoE at C2/C4 already
  // saturates all SMs across multiple waves).
  const bool sm_has_headroom =
      (sum_cta <= wave_blocks) || (min_cta < sm_count && max_cta <= wave_blocks);
  if (!sm_has_headroom) {
    return false;
  }
  if (device.l2_cache_bytes > 0 && metrics.working_set_bytes > device.l2_cache_bytes) {
    return false;
  }
  return true;
}

BranchOverlapMetrics EstimateBranchRegionMetrics(const ir::Graph& graph,
                                                 std::span<const std::uint32_t> node_indices,
                                                 std::uint32_t rows) {
  BranchOverlapMetrics m{};
  std::uint64_t act_a = 0;
  std::uint64_t act_b = 0;
  std::uint64_t wt_a = 0;
  std::uint64_t wt_b = 0;
  std::vector<SeenWeightRoot> seen_weights_a;
  std::vector<SeenWeightRoot> seen_weights_b;
  for (const std::uint32_t idx : node_indices) {
    if (idx >= graph.nodes().size()) continue;
    const auto& node = graph.nodes()[idx];
    if (ir::IsLeaf(node.key.op) || node.branch == 0) continue;
    const std::uint64_t ctas = EstimateNodeCtas(graph, node, rows);
    const std::uint64_t act = EstimateNodeActivationBytes(graph, node);
    if (node.branch == 1) {
      m.cta_a = std::max(m.cta_a, ctas);
      act_a = std::max(act_a, act);
      wt_a += EstimateNodeWeightBytes(graph, node, rows, &seen_weights_a);
    } else {
      m.cta_b = std::max(m.cta_b, ctas);
      act_b = std::max(act_b, act);
      wt_b += EstimateNodeWeightBytes(graph, node, rows, &seen_weights_b);
    }
  }
  if (m.cta_a == 0) m.cta_a = std::max<std::uint64_t>(rows, 1U);
  if (m.cta_b == 0) m.cta_b = std::max<std::uint64_t>(rows, 1U);
  m.working_set_bytes = act_a + wt_a + act_b + wt_b;
  return m;
}

bool ShouldOverlapOwnerRegion(const planner::DeviceFacts& device,
                              const OwnerOverlapMetrics& metrics) {
  if (metrics.segments <= 1) return false;
  const std::uint64_t sm_count = device.multiprocessors;
  if (sm_count == 0) return false;
  const std::uint64_t blocks_per_sm = device.max_blocks_per_sm > 0 ? device.max_blocks_per_sm : 8U;
  const std::uint64_t wave_blocks = sm_count * blocks_per_sm;
  if (metrics.per_owner_cta >= sm_count) return false;
  if (metrics.total_cta > wave_blocks) return false;
  if (device.l2_cache_bytes > 0 && metrics.working_set_bytes > device.l2_cache_bytes) {
    return false;
  }
  return true;
}

OwnerOverlapMetrics EstimateOwnerRegionMetrics(const ir::Graph& graph,
                                               std::span<const std::uint32_t> node_indices,
                                               const planner::StepShape& shape) {
  OwnerOverlapMetrics m{};
  m.segments = static_cast<std::uint32_t>(shape.segments.size());
  if (m.segments == 0) return m;

  struct SegmentStats {
    bool active = false;
    std::uint64_t max_cta = 0;
    std::uint64_t max_act = 0;
    std::uint64_t state_bytes = 0;
    std::vector<ir::TensorId> seen_state_roots;
  };
  std::vector<SegmentStats> seg_stats(m.segments);
  std::vector<SeenWeightRoot> seen_weight_roots;
  std::uint64_t shared_weight_bytes = 0;

  for (const std::uint32_t idx : node_indices) {
    if (idx >= graph.nodes().size()) continue;
    const auto& node = graph.nodes()[idx];
    if (ir::IsLeaf(node.key.op) || node.nout == 0) continue;
    const auto seg = graph.tensor(node.out[0]).segment;
    if (seg == ir::kJoinedSegment || seg >= m.segments) continue;

    const std::uint32_t seg_rows = shape.segments[seg].rows;
    auto& st = seg_stats[seg];
    st.active = true;
    st.max_cta = std::max(st.max_cta, EstimateNodeCtas(graph, node, seg_rows));
    shared_weight_bytes += EstimateNodeWeightBytes(graph, node, seg_rows, &seen_weight_roots);

    std::uint64_t node_act = 0;
    const auto accumulate_non_weight = [&](ir::TensorId tid) {
      if (!tid.valid()) return;
      const auto& t = graph.tensor(tid);
      if (t.role == ir::Role::kWeight) return;
      const std::uint64_t t_bytes = EstimateTensorBytes(t);
      if (t.role == ir::Role::kState) {
        const ir::TensorId root = RootTensorId(graph, tid);
        if (std::ranges::find(st.seen_state_roots, root) == st.seen_state_roots.end()) {
          st.seen_state_roots.push_back(root);
          st.state_bytes += t_bytes;
        }
      } else {
        node_act += t_bytes;
      }
    };
    const bool cache_store = (node.key == ir::Primitive(ir::Op::kCacheStore));
    const bool rope_store = (node.key == ir::Fused(ir::FusedKind::kRopeStore));
    for (std::uint8_t s = 0; s < node.nsrc; ++s) {
      // Cache/rope stores write selected rows without scanning the full cache allocation.
      if ((cache_store && s == 0) || (rope_store && s == 2)) continue;
      accumulate_non_weight(node.src[s]);
    }
    for (std::uint8_t o = 0; o < node.nout; ++o) {
      if ((cache_store || rope_store) && o == 0) continue;
      accumulate_non_weight(node.out[o]);
    }
    st.max_act = std::max(st.max_act, node_act);
  }

  std::uint32_t active_segments = 0;
  std::uint64_t sum_cta = 0;
  std::uint64_t sum_seg_ws = 0;
  for (const auto& st : seg_stats) {
    if (!st.active) continue;
    ++active_segments;
    m.per_owner_cta = std::max(m.per_owner_cta, st.max_cta);
    sum_cta += st.max_cta;
    sum_seg_ws += st.max_act + st.state_bytes;
  }
  if (active_segments == 0) return m;
  m.total_cta = active_segments >= m.segments ? sum_cta : m.per_owner_cta * m.segments;
  const std::uint64_t extrapolated_seg_ws =
      active_segments >= m.segments ? sum_seg_ws
                                    : ScaledFractionCeil(sum_seg_ws, m.segments, active_segments);
  m.working_set_bytes = shared_weight_bytes + extrapolated_seg_ws;
  return m;
}

}  // namespace llmp::engine
