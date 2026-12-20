// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "engine/staged_execution.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <format>
#include <functional>
#include <limits>
#include <new>
#include <utility>

#include "base/check.h"
#include "engine/graph_plan.h"
#include "engine/program_lifecycle.h"
#include "engine/support.h"
#include "ir/infer.h"
#include "providers/device_runtime.h"
#include "scheduler/programs.h"

namespace llmp::engine {
namespace {
namespace en = engine;
namespace kn = kernels;
using en::support::Error;
using en::support::Pointer;
using en::support::Round;

std::expected<std::uint64_t, std::string> Bytes(const format::TensorFormat& format) {
  const auto parts = format::PartsOf(format);
  if (!parts || parts->size() != 1 || (*parts)[0].role != format::PartRole::kData ||
      format.layout != format::Layout::kDense)
    return Error("an image port requires a complete dense format");
  return (*parts)[0].bytes;
}
std::expected<std::uint64_t, std::string> Margin(std::uint64_t bytes, std::uint64_t align) {
  std::uint64_t result = 0;
  if (__builtin_add_overflow(bytes, bytes / 4, &result) ||
      result > std::numeric_limits<std::uint64_t>::max() - align)
    return Error("image workspace margin overflows");
  return Round(std::max(result, align), align);
}
void Unique(std::vector<catalog::ExtentId>& values) {
  std::ranges::sort(values);
  const auto [first, last] = std::ranges::unique(values);
  values.erase(first, last);
}
// A need's prefix of a region of the node's shared workspace: the need (in
// whole extents, at least one) within what the node cataloged. The image's
// steps are bound to it and its closures name only it, so a pageable
// workspace brings in only what the running model uses (paged_node.h).
std::uint64_t WorkspacePrefix(std::uint64_t need, const en::Mapped& mapped) {
  return std::min(std::max<std::uint64_t>(need, en::kPagedExtent), mapped.bytes);
}
void AddWorkspacePrefix(std::vector<catalog::ExtentId>& ids, std::uint64_t need,
                        const en::Mapped& mapped) {
  const auto count = std::min<std::size_t>(
      mapped.extents.size(),
      static_cast<std::size_t>(WorkspacePrefix(need, mapped) / en::kPagedExtent));
  ids.insert(ids.end(), mapped.extents.begin(),
             mapped.extents.begin() + static_cast<std::ptrdiff_t>(count));
}
}  // namespace

struct StagedExecution::State {
  struct Key {
    base::Sha256Digest composition, graph;
    execution::BackendDeclaration backend;
    std::uint32_t stage = 0;
    bool operator==(const Key&) const = default;
  };
  // The plan cache's index: the digests' first words and the stage (the
  // backend compared with the whole key).
  struct KeyHash {
    std::size_t operator()(const Key& key) const noexcept {
      std::uint64_t h = key.stage;
      for (const base::Sha256Digest* d : {&key.composition, &key.graph}) {
        std::uint64_t word = 0;
        for (std::size_t i = 0; i < 8; ++i) word |= std::uint64_t{(*d)[i]} << (8U * i);
        h = (h * 0x9e3779b97f4a7c15ULL) ^ word;
      }
      return static_cast<std::size_t>(h);
    }
  };
  // Three runs a plan: cold (0), warm-RunThrough (1), and RunLoop step (2).
  using Plans = en::BasicPlanCache<Key, en::StepPlanned, 3, en::StepPlanRuns, KeyHash>;
  struct Model {
    StagedExecutionParts parts;
    en::RunnerMemory memory;
    en::ProgramLifecycle programs;
    std::vector<std::unique_ptr<en::Mapped>> kernel;
    bool prepared = false, registered = false, released = false;
    // The workspace the launch was bound over (BindState): its activations'
    // and pool's bases. No geometry plans or runs over another one (a model
    // workspace mapped or released under this bound model).
    std::uint64_t bound_activations = 0, bound_pool = 0;
    Model(en::PagedNode& node, int owner, StagedExecutionParts source)
        : parts(std::move(source)),
          memory(node, owner, static_cast<std::uint32_t>(owner)),
          programs(node, owner, parts.graphs) {}
  };
  // One complete model/handle/launch owner precedes geometry-only borrowers.
  std::shared_ptr<Model> model;
  StagedGeometry parts;
  en::RunnerMemory memory;
  en::ProgramLifecycle& programs;
  Plans plans;
  std::vector<std::unique_ptr<en::Mapped>> ports;
  std::vector<std::vector<catalog::ExtentId>> stage_weights;
  std::vector<catalog::Closure> closures;
  catalog::Closure all, fence;
  execution::BackendDeclaration declaration;
  en::ProgramEnvelope measured;
  kn::PlanCoverage plan_coverage;
  std::vector<en::ProgramEnvelope> stage_envelopes;
  std::vector<std::uint64_t> stage_capture_nodes;
  // Each stage's graph digest, its plans' key: the geometry's typed graphs
  // are immutable for this state's life, hashed once when it is prepared.
  std::vector<base::Sha256Digest> stage_digests;
  en::GraphStats stats;
  std::byte* input = nullptr;
  std::byte* output = nullptr;
  std::uint64_t input_bytes = 0, output_bytes = 0, activation_bytes = 0, pool_bytes = 0;
  std::uint64_t plan_floor = 0;
  std::uint64_t host_plan_floor = 0;
  std::uint64_t device_plan_floor = 0;
  std::size_t next = 0;
  bool setup = false, registered = false, bound = false, released = false;
  // Work this state queued whose end is unproven (unproven_work.h).
  UnprovenMark unproven;
  bool generation_complete = false;
  bool initials_staged = false;
  // A pending job's source, captures, plan and storage survive a failed wait:
  // the job's own retirement releases it, or a fence of the stream does
  // (AcknowledgeFence, RetireAfterFence).
  RetainedFlight<State> flight;
  // A refused geometry replacement's candidates, kept with this state until
  // a fence lets their retirement be retried; `retiring`: this state's own
  // retirement for an installed candidate failed part way.
  std::vector<std::shared_ptr<State>> transition_holds;
  bool retiring = false;

  State(en::PagedNode& node, int owner, StagedExecutionParts source)
      : model(std::make_shared<Model>(node, owner, std::move(source))),
        parts{.keep = model->parts.geometry_keep ? std::move(model->parts.geometry_keep)
                                                 : model->parts.keep,
              .identity = model->parts.identity,
              .stages = std::move(model->parts.stages),
              .request = std::move(model->parts.request)},
        memory(node, owner, static_cast<std::uint32_t>(owner)),
        programs(model->programs) {}
  State(std::shared_ptr<Model> retained, StagedGeometry geometry)
      : model(std::move(retained)),
        parts(std::move(geometry)),
        memory(model->memory.node(), model->memory.owner(), model->memory.stream()),
        programs(model->programs) {}

  bool WorkspaceMoved() const {
    const auto& node = memory.node();
    return node.activations(memory.owner()).base != model->bound_activations ||
           node.pool(memory.owner()).base != model->bound_pool;
  }
  kn::Addresses Addresses(std::size_t stage, bool measuring) const {
    auto result = parts.stages.at(stage).addresses;
    result.activations = measuring ? 0 : memory.node().activations(memory.owner()).base;
    result.activation_bytes =
        measuring ? 0
                  : WorkspacePrefix(activation_bytes, memory.node().activations(memory.owner()));
    result.activation_alignment = en::kPagedExtent;
    return result;
  }
  std::expected<std::unique_ptr<kn::StepProgram>, std::string> Build(std::size_t stage,
                                                                     bool measuring) const {
    ir::InferenceScope inference(parts.stages.at(stage).compiler_memo_bytes);
    const auto& graph = *parts.stages.at(stage).graph;
    const en::GraphBuildIO io{graph.graph(), graph.graph().inputs(), graph.graph().outputs(),
                              graph.weights()};
    const auto& backend = model->parts.backend->owner->backend();
    auto policy = model->parts.policy;
    policy.numerical = parts.stages.at(stage).numerical;
    policy.active_stage =
        parts.stages.at(stage).pipeline_stage.value_or(static_cast<std::uint16_t>(stage));
    return en::BuildComponentProgram(
        io, backend, policy, Addresses(stage, measuring),
        {.staged = std::vector(io.inputs.begin(), io.inputs.end()),
         .written = backend.written,
         .within = backend.within,
         .alignment_staged = std::vector(io.inputs.begin(), io.inputs.end()),
         .invariant = Invariant(stage)},
        std::nullopt, {}, model->parts.backend->owner);
  }
  // The stage's inputs its source keeps the same within a generation.
  std::vector<ir::TensorId> Invariant(std::size_t stage) const {
    const auto& descriptor = parts.stages.at(stage);
    const auto inputs = descriptor.graph->graph().inputs();
    std::vector<ir::TensorId> out;
    for (const std::uint32_t i : descriptor.invariant)
      if (i < inputs.size()) out.push_back(inputs[i]);
    return out;
  }
  Key KeyOf(std::size_t stage) const {
    return {parts.identity, stage_digests[stage], declaration, static_cast<std::uint32_t>(stage)};
  }
  // A stage's plan: the cached one, or built, bound and added.
  std::expected<Plans::Entry*, std::string> Plan(std::size_t stage,
                                                 const kn::PlanRecordSink& report_sink) {
    const Key key = KeyOf(stage);
    if (auto* entry = plans.Find(key)) return entry;
    auto program = Build(stage, false);
    if (!program) return Error(program.error());
    auto planned = std::make_unique<en::StepPlanned>();
    planned->program = std::move(*program);
    auto bind = programs.BindPrepared(*planned, [&](const kn::StepProgram& actual) -> Status {
      auto envelope = en::ProgramEnvelope::Measure(actual, true);
      const auto& paid = stage_envelopes[stage];
      if (!envelope || envelope->scratch > paid.scratch || envelope->pool > paid.pool ||
          envelope->host > paid.host || envelope->launches > paid.launches ||
          envelope->inputs > paid.inputs || envelope->outputs > paid.outputs)
        return Error("bound image program exceeds its measured envelope");
      return Ports(stage, actual);
    });
    if (!bind) return Error(bind.error());
    const auto bytes = planned->program->host_bytes();
    auto* entry = &plans.Add(key, std::move(planned), bytes, stage_capture_nodes[stage], 0);
    entry->planned->program->ConstructionPaid();
    for (auto& runs : entry->runs) runs.uncapturable = entry->planned->positioned;
    EmitPlanReport(*entry, report_sink);
    return entry;
  }
  void ObservePlanCoverage(const kn::StepProgram& program) {
    kn::ObservePlanCoverage(plan_coverage, program);
  }
  static void EmitPlanReport(const Plans::Entry& entry, const kn::PlanRecordSink& sink) {
    if (!sink) return;
    std::array<char, 512> header{};
    const auto written = std::format_to_n(
        header.data(), header.size(),
        R"({{"kind":"installed_plan","pipeline":"image","id":{},"stage":{},"host_bytes":{}}})",
        entry.serial, entry.key.stage, entry.host_bytes);
    base::Check(static_cast<std::size_t>(written.size) <= header.size(),
                "bounded installed image-plan report header");
    sink(kn::PlanReportEvent::kBegin, {});
    sink(kn::PlanReportEvent::kFragment,
         std::string_view(header.data(), static_cast<std::size_t>(written.size)));
    sink(kn::PlanReportEvent::kEnd, {});
    // Explicit record boundaries let the logger frame streamed JSON fragments.
    entry.planned->program->ReportPlanRecords(sink);
  }
  // The staging of a stage's host inputs, in slot order at 256-byte
  // boundaries: a warm run's invariant inputs keep their place but are not
  // copied. `fill` (if set) writes each copied input's bytes.
  std::expected<en::Copies, std::string> Inputs(
      std::size_t stage, const kn::StepProgram& program, bool warm,
      const std::function<Status(std::size_t, std::span<std::byte>)>& fill) const {
    const auto& descriptor = parts.stages[stage];
    en::Copies copies;
    std::uint64_t cursor = 0;
    for (std::size_t i = 0; i < program.inputs().size(); ++i) {
      const auto& slot = program.inputs()[i];
      if (descriptor.inputs[i]) continue;
      if (!(warm && slot.invariant)) {
        if (cursor > input_bytes || slot.bytes > input_bytes - cursor)
          return Error("image host input has no paid source");
        if (fill) {
          if (auto filled = fill(i, {input + cursor, static_cast<std::size_t>(slot.bytes)});
              !filled)
            return Error(filled.error());
        }
        copies.push_back({slot.device_address, slot.bytes, cursor});
      }
      cursor += Round(slot.bytes, 256);
    }
    return copies;
  }
  // A port's device address: its own mapping, or its viewed port's at the
  // view's offset.
  std::uint64_t PortBase(std::uint32_t port) const {
    const auto& p = parts.request.ports[port];
    return p.view_of ? ports[*p.view_of]->base + p.view_offset : ports[port]->base;
  }
  // The device ports a stage reads, copied in after its host inputs; a
  // warm run's invariant ones are in place already.
  bool PortsIn(std::size_t stage, const kn::StepProgram& program, providers::NativeStream stream,
               bool warm) const {
    const auto& descriptor = parts.stages[stage];
    for (std::size_t i = 0; i < descriptor.inputs.size(); ++i) {
      const auto input_port = descriptor.inputs[i];
      if (!input_port || (warm && program.inputs()[i].invariant)) continue;
      if (!providers::CopyAsync(stream, Pointer(program.inputs()[i].device_address),
                                Pointer(PortBase(*input_port)), program.inputs()[i].bytes,
                                providers::CopyKind::kDeviceToDevice)
               .ok())
        return false;
    }
    return true;
  }
  // The observation every run of a stage copies out (part of its recording).
  en::Copies Observed(std::size_t stage, const kn::StepProgram& program) const {
    if (parts.stages[stage].observe_all) {
      en::Copies copies;
      std::uint64_t at = 0;
      for (std::size_t i = 0; i < program.outputs().size(); ++i) {
        if (parts.stages[stage].outputs[i].has_value()) continue;
        const auto& out = program.outputs()[i];
        copies.push_back({en::support::Address(output) + at, out.device_address, out.bytes});
        at += Round(out.bytes, 256);
      }
      return copies;
    }
    const auto& observed = program.outputs()[parts.stages[stage].observation];
    return {{en::support::Address(output), observed.device_address, observed.bytes}};
  }
  // What Observed copies, in bytes: the span `finish` (or the hash) reads.
  static std::uint64_t ObservedBytes(const StagedProgram& stage, const kn::StepProgram& program) {
    if (!stage.observe_all) return program.outputs()[stage.observation].bytes;
    std::uint64_t at = 0;
    for (std::size_t i = 0; i < program.outputs().size(); ++i) {
      if (stage.outputs[i].has_value()) continue;
      at += Round(program.outputs()[i].bytes, 256);
    }
    return at;
  }
  std::expected<std::uint64_t, std::string> Request(const StagedRequest& request,
                                                    bool sizing = false) const {
    // The first output precedes the last, unless the request runs whole
    // (Run: a composite pipeline's typed stages).
    if (!request.keep || request.layout == base::Sha256Digest{} ||
        request.identity == base::Sha256Digest{} || request.sequence.empty() ||
        request.first_output >= request.sequence.size() - (request.whole ? 0 : 1))
      return Error("image request needs a paid owner, identities and complete sequence");
    std::vector<bool> initialized;
    std::uint64_t initial_bytes = 0;
    for (const auto& port : request.ports) {
      const auto bytes = Bytes(port.format);
      if (!bytes || (!port.initial.empty() && port.initial.size() != *bytes))
        return Error("image initial port encoding or length differs");
      if (port.external && !port.initial.empty())
        return Error("an external port has host initial bytes");
      if (port.persistent && (port.external || port.view_of.has_value()))
        return Error("a persistent port cannot be external or a view");
      if (port.view_of) {
        const auto viewed = *port.view_of;
        const auto whole = viewed < request.ports.size()
                               ? Bytes(request.ports[viewed].format)
                               : std::expected<std::uint64_t, std::string>(std::unexpected("none"));
        if (viewed >= request.ports.size() || request.ports[viewed].view_of ||
            request.ports[viewed].external || port.external || !port.initial.empty() || !whole ||
            port.view_offset > *whole || *bytes > *whole - port.view_offset)
          return Error("an image port view lies outside the port it views");
        // Views of one port never overlap (their writes cover it once).
        for (const auto& other : request.ports) {
          if (&other == &port || other.view_of != port.view_of) continue;
          const auto other_bytes = Bytes(other.format);
          if (!other_bytes || (other.view_offset < port.view_offset + *bytes &&
                               port.view_offset < other.view_offset + *other_bytes))
            return Error("image port views of one port overlap");
        }
      }
      initialized.push_back(!port.initial.empty() || port.external || port.persistent);
      if ((!port.initial.empty() || (sizing && port.persistent)) &&
          (*bytes > UINT64_MAX - 255 ||
           __builtin_add_overflow(initial_bytes, Round(*bytes, 256), &initial_bytes)))
        return Error("image initial port staging overflows");
    }
    for (const auto& step : request.sequence) {
      if (step.stage >= parts.stages.size()) return Error("image invocation names no stage");
      const auto& stage = parts.stages[step.stage];
      for (const auto& input_port : stage.inputs) {
        if (!input_port && !request.fill)
          return Error("image request lacks a required input callback");
        if (input_port) {
          const auto view_of = *input_port < request.ports.size()
                                   ? request.ports[*input_port].view_of
                                   : std::nullopt;
          if (*input_port >= initialized.size() ||
              !(initialized[*input_port] || (view_of && initialized[*view_of])))
            return Error("image sequence reads an unwritten port");
        }
      }
      for (const auto& output_port : stage.outputs)
        if (output_port) {
          if (*output_port >= initialized.size())
            return Error("image sequence names no output port");
          if (request.ports[*output_port].external)
            return Error("a stage writes an external port its writer owns");
          initialized[*output_port] = true;
          // A port its views cover whole, once each is written, is written.
          if (const auto viewed = request.ports[*output_port].view_of) {
            std::uint64_t covered = 0;
            for (std::size_t v = 0; v < request.ports.size(); ++v)
              if (request.ports[v].view_of == viewed && initialized[v])
                covered += *Bytes(request.ports[v].format);
            if (covered == *Bytes(request.ports[*viewed].format)) initialized[*viewed] = true;
          }
        }
    }
    return initial_bytes;
  }
  Status Ports(std::size_t stage, const kn::StepProgram& program) const {
    const auto& descriptor = parts.stages.at(stage);
    const auto& graph = descriptor.graph->graph();
    if (program.routed() || program.inputs().size() != graph.inputs().size() ||
        program.outputs().size() != graph.outputs().size())
      return Error("image program typed port count or routed contract differs");
    const auto check = [&](const auto& slots, auto ids, const auto& bindings) -> Status {
      for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto& tensor = graph.tensor(ids[i]);
        const auto bytes = Bytes(tensor.format);
        if (!bytes || slots[i].tensor != ids[i] || slots[i].bytes != *bytes ||
            slots[i].segment != tensor.segment || !ir::IsContiguous(tensor))
          return Error("image program changed an original typed graph port");
        if (bindings[i]) {
          const auto& port = parts.request.ports.at(*bindings[i]);
          if (port.format != tensor.format || port.owner != tensor.segment)
            return Error("image device handoff format, geometry or owner differs");
        }
      }
      return {};
    };
    if (auto inputs = check(program.inputs(), graph.inputs(), descriptor.inputs); !inputs)
      return inputs;
    return check(program.outputs(), graph.outputs(), descriptor.outputs);
  }
};

struct StagedExecution::Lifetime final : kernels::ResourceDependency {
  Lifetime(HostPayment paid, PagedNode& node, int owner)
      : payment(std::move(paid)), execution(node, owner) {
    execution.lifetime_ = this;
    registered.model = &execution;
  }
  kernels::ResourceKeep Publish() { return Adopt(); }
  HostPayment payment;
  StagedExecution execution;
  RetainedModelRoot registered;

 protected:
  void Destroy() override {
    auto paid = std::move(payment);
    delete this;
    paid.Reset();
  }
};
std::expected<StagedExecutionOwner, std::string> StagedExecution::Create(PagedNode& node,
                                                                         int owner) {
  if (owner < 0) return Error("staged execution requires a model owner");
  auto paid = node.PrepayHost(sizeof(Lifetime) + 64);
  if (!paid) return Error(paid.error());
  auto* root = new (std::nothrow) Lifetime(std::move(*paid), node, owner);
  if (!root) return Error("allocating paid staged execution owner failed");
  root->registered.keep = root->Keep();
  node.KeepModelRoot(root->registered);
  return StagedExecutionOwner(root->Publish(), &root->execution);
}
void StagedExecution::RetireRoot() {
  if (!lifetime_) return;
  auto* root = std::exchange(lifetime_, nullptr);
  node_.RetireModelRoot(root->registered);
}
Status StagedExecution::RetireAfterFence(const FenceProof& proof) {
  drained_ = true;
  if (state_) {
    state_->unproven.Clear(proof);
    state_->flight.Clear(proof);
    if (state_->programs.launch()) state_->programs.launch()->Retire();
  }
  for (auto& cached : cached_states_) {
    cached->unproven.Clear(proof);
    cached->flight.Clear(proof);
  }
  for (auto& pending : transitions_) {
    pending->unproven.Clear(proof);
    pending->flight.Clear(proof);
  }
  return {};
}

Status StagedExecution::AcknowledgeFence(const FenceProof& proof) {
  if (!state_ || state_->released) return {};
  auto& s = *state_;
  // The fence proved the stopped stage's job (and every earlier one) ended:
  // what kept the state for it goes, and the generation starts over.
  s.unproven.Clear(proof);
  s.flight.Clear(proof);
  for (auto& cached : cached_states_) {
    if (cached->released) continue;
    cached->unproven.Clear(proof);
    cached->flight.Clear(proof);
    cached->plans.Clear();
    if (auto retired = cached->memory.Retire(); !retired) {
      s.unproven.Mark();
      s.flight.Retain(state_);
      return Error(std::format("a cached image geometry still cannot retire: {}", retired.error()));
    }
    cached->released = true;
  }
  cached_states_.clear();
  if (s.retiring && !transitions_.empty()) {
    // A replacement whose old geometry stopped retiring part way: resumed,
    // so the candidate it had validated, paid and bound takes its place.
    auto previous = state_;
    auto candidate = transitions_.back();
    if (auto installed = InstallGeometry(previous, candidate); !installed) return installed;
    return {};
  }
  // A refused replacement's candidates: their retirement retried.
  for (auto& pending : transitions_) {
    if (pending->released) continue;
    pending->plans.Clear();
    if (auto retired = pending->memory.Retire(); !retired) {
      s.unproven.Mark();
      s.flight.Retain(state_);
      return Error(
          std::format("an image geometry candidate still cannot retire: {}", retired.error()));
    }
    pending->released = true;
  }
  transitions_.clear();
  s.transition_holds.clear();
  s.next = 0;
  s.generation_complete = false;
  DropPlans();
  return {};
}

bool StagedExecution::unproven() const noexcept { return state_ && state_->unproven.active(); }

StagedExecution::StagedExecution(en::PagedNode& node, int owner) : node_(node), index_(owner) {}
std::uint64_t StagedExecution::ControlMetadataBytes() {
  return sizeof(State) + sizeof(State::Model) + sizeof(StagedExecution);
}
StagedExecution::~StagedExecution() = default;

Status StagedExecution::Setup(StagedExecutionParts parts) {
  if (state_ || drained_ || index_ < 0) return Error("staged setup order or source differs");
  // Reject incomplete source owners before publishing any cleanup borrower.
  for (const auto& source : parts.weights)
    if (!source.weights) return Error("image source weights are missing");
  // All source construction was paid by the factory before these values exist.
  state_ = std::make_shared<State>(node_, index_, std::move(parts));
  auto& s = *state_;
  if (!s.parts.keep || !s.model->parts.backend || !s.model->parts.backend->owner ||
      !s.model->parts.launch || s.parts.stages.empty() || s.parts.request.sequence.empty() ||
      s.parts.request.first_output >= s.parts.request.sequence.size())
    return Error("image needs an owned typed composition and complete sequence");
  for (auto& weights : s.model->parts.weights) {
    if (auto reserved = weights.weights->Reserve(node_, weights.places, weights.slabs); !reserved)
      return reserved;
  }
  std::vector<std::uint64_t> bases;
  for (const auto& allocation : s.model->parts.kernel_memory) {
    auto& mapped = s.model->kernel.emplace_back(std::make_unique<en::Mapped>());
    if (auto r = s.model->memory.Map(*mapped, allocation.name, allocation.bytes,
                                     catalog::MemoryClass::kRuntime);
        !r)
      return r;
    bases.push_back(mapped->base);
  }
  if (s.model->parts.prepare) {
    s.model->prepared = true;
    if (auto prepared = s.model->parts.prepare(bases); !prepared) return prepared;
  }
  auto declaration = s.model->parts.backend->owner->Ready();
  if (!declaration) return Error(declaration.error());
  s.declaration = *declaration;
  return PrepareState(s);
}

Status StagedExecution::PrepareState(State& s, bool* over_budget) {
  if (over_budget) *over_budget = false;
  if (!s.parts.keep || s.parts.identity == base::Sha256Digest{} || s.parts.stages.empty())
    return Error("image geometry needs a paid graph owner and identity");
  auto declaration = s.model->parts.backend->owner->Ready();
  if (!declaration) return Error(declaration.error());
  s.declaration = *declaration;
  for (const auto& stage : s.parts.stages) {
    if (!stage.graph || stage.weights >= s.model->parts.weights.size() ||
        stage.inputs.size() != stage.graph->graph().inputs().size() ||
        stage.outputs.size() != stage.graph->graph().outputs().size() ||
        stage.observation >= stage.outputs.size())
      return Error("image stage source or typed port inventory differs");
    for (const auto* bindings : {&stage.inputs, &stage.outputs})
      for (const auto& port : *bindings)
        if (port && *port >= s.parts.request.ports.size())
          return Error("image stage names no device port");
  }
  s.stage_digests.clear();
  s.stage_digests.reserve(s.parts.stages.size());
  for (const auto& stage : s.parts.stages) s.stage_digests.push_back(stage.graph->graph().Digest());
  auto initial_bytes = s.Request(s.parts.request, true);
  if (!initial_bytes) return Error(initial_bytes.error());
  for (const auto& port : s.parts.request.ports) {
    const auto bytes = Bytes(port.format);
    if (!bytes) return Error(bytes.error());
    if (port.view_of) {
      s.ports.emplace_back();  // its viewed port's memory
      continue;
    }
    auto& mapped = s.ports.emplace_back(std::make_unique<en::Mapped>());
    if (auto r = s.memory.Map(*mapped, "image typed carry", *bytes, catalog::MemoryClass::kRuntime,
                              over_budget);
        !r)
      return r;
  }
  // Measure each actual stage once. Exact consumed source intervals, not all
  // resources merely sharing its artifact, determine its residency closure.
  std::uint64_t observed_bytes = 0;
  for (std::size_t stage = 0; stage < s.parts.stages.size(); ++stage) {
    auto program = s.Build(stage, true);
    if (!program) return Error(std::format("measuring image stage {}: {}", stage, program.error()));
    if (auto ports = s.Ports(stage, **program); !ports) return ports;
    observed_bytes =
        std::max(observed_bytes, State::ObservedBytes(s.parts.stages[stage], **program));
    auto envelope = en::ProgramEnvelope::Measure(**program, true);
    if (!envelope) return Error(envelope.error());
    s.ObservePlanCoverage(**program);
    s.measured.Include(*envelope);
    s.stage_envelopes.push_back(*envelope);
    // One H2D or D2D per input and a fixed observation D2H are captured.
    // Device output handoffs occur after the recording, but their launch
    // descriptors are conservatively included in the same prepaid inventory.
    std::uint64_t nodes = envelope->launches;
    std::uint64_t capture_bytes = 0;
    std::uint64_t retained = envelope->host;
    std::uint64_t device_retained = 0;
    if (__builtin_add_overflow(nodes, (*program)->inputs().size(), &nodes) ||
        __builtin_add_overflow(nodes, (*program)->outputs().size() + 1ULL, &nodes) ||
        __builtin_mul_overflow(nodes, en::kGraphNodeHostBytes, &capture_bytes) ||
        (s.model->parts.graphs && __builtin_add_overflow(retained, capture_bytes, &retained)))
      return Error("image capture inventory overflows");
    if (s.model->parts.graphs) device_retained = capture_bytes;
    s.stage_capture_nodes.push_back(nodes);
    if (__builtin_add_overflow(s.plan_floor, retained, &s.plan_floor) ||
        __builtin_add_overflow(s.host_plan_floor, envelope->host, &s.host_plan_floor) ||
        __builtin_add_overflow(s.device_plan_floor, device_retained, &s.device_plan_floor))
      return Error("retained image program inventory overflows");
    auto& selected = s.stage_weights.emplace_back();
    const auto& weights = *s.model->parts.weights[s.parts.stages[stage].weights].weights;
    std::vector<catalog::ExtentId> scratch(weights.extents().size());
    for (const auto& use : (*program)->tensors()) {
      if (use.role != ir::Role::kWeight) continue;
      if (weights.Contains(use.address, use.bytes)) {
        auto count = weights.ExtentsTouching(use.address, use.bytes, scratch);
        if (!count) return Error(count.error());
        selected.insert(selected.end(), scratch.begin(),
                        scratch.begin() + static_cast<std::ptrdiff_t>(*count));
        continue;
      }
      // A borrowed weight: the lender's extents it touches.
      const auto lender = std::ranges::find_if(s.model->parts.borrowed, [&](const auto* w) {
        return w != nullptr && w->Contains(use.address, use.bytes);
      });
      if (lender == s.model->parts.borrowed.end())
        return Error("a typed stage's weight lies in no weights it may read");
      std::vector<catalog::ExtentId> lent((*lender)->extents().size());
      auto count = (*lender)->ExtentsTouching(use.address, use.bytes, lent);
      if (!count) return Error(count.error());
      selected.insert(selected.end(), lent.begin(),
                      lent.begin() + static_cast<std::ptrdiff_t>(*count));
    }
    Unique(selected);
  }
  auto activations = Margin(s.measured.scratch, en::kPagedExtent);
  auto pool = s.measured.pool == 0 ? std::expected<std::uint64_t, std::string>(0)
                                   : Margin(s.measured.pool, en::kPagedExtent);
  auto inputs = Margin(std::max(s.measured.inputs, *initial_bytes), 256);
  auto outputs = Margin(std::max(s.measured.outputs, observed_bytes), 256);
  if (!activations || !pool || !inputs || !outputs)
    return Error("image measured envelope overflows");
  s.activation_bytes = *activations;
  s.pool_bytes = *pool;
  s.input_bytes = *inputs;
  s.output_bytes = *outputs;
  auto input = s.memory.Pinned(s.input_bytes, over_budget);
  if (!input) return Error(input.error());
  auto output = s.memory.Pinned(s.output_bytes, over_budget);
  if (!output) return Error(output.error());
  s.input = static_cast<std::byte*>(*input);
  s.output = static_cast<std::byte*>(*output);
  s.setup = true;
  return {};
}

void StagedExecution::SetLog(std::function<void(std::string_view)> log) {
  if (state_) state_->model->parts.log = std::move(log);
}

Status StagedExecution::Register() {
  if (!state_ || !state_->setup || state_->registered) return Error("image register order");
  for (auto& weights : state_->model->parts.weights)
    if (auto r = weights.weights->Register(node_, index_); !r) return r;
  // D-090: every registered source place remains stable for this model's
  // lifetime, including source extents unused by the current geometry.
  if (auto r = node_.WithScheduler(
          [&]() -> Status {
            if (auto pinned = node_.scheduler().PinPlaces(managed_extents()); !pinned) {
              return Error(std::format("pinning the image's places: {}",
                                       scheduler::ToString(pinned.error())));
            }
            return {};
          },
          "pinning the image's places");
      !r) {
    return r;
  }
  state_->registered = true;
  state_->model->registered = true;
  return {};
}
Status StagedExecution::Bind() {
  if (!state_ || !state_->registered || state_->bound) return Error("image bind order");
  auto& s = *state_;
  if (auto bound = BindState(s); !bound) return bound;
  s.programs.runs().SetStaging(s.input, s.input_bytes);
  return {};
}
Status StagedExecution::BindState(State& s) {
  if (s.activation_bytes > node_.activations(index_).bytes ||
      s.pool_bytes > node_.pool(index_).bytes)
    return Error("image geometry exceeds backed workspace");
  if (!s.programs.launch()) {
    const Mapped& pool = node_.pool(index_);
    auto launch =
        s.model->parts.launch({.base = pool.base, .size = base::Bytes(pool.capacity_bytes)});
    if (!launch) return Error(launch.error());
    if (auto r = s.programs.BindLaunch(std::move(*launch)); !r) return r;
    s.model->bound_activations = node_.activations(index_).base;
    s.model->bound_pool = pool.base;
  } else if (s.WorkspaceMoved()) {
    return Error("the model's workspace changed since it was bound");
  }
  s.plans.set_account(&s.programs.account());
  const auto closures = [&]() -> Status {
    auto common = s.memory.extents();
    const auto model_extents = s.model->memory.extents();
    common.insert(common.end(), model_extents.begin(), model_extents.end());
    AddWorkspacePrefix(common, s.activation_bytes, node_.activations(index_));
    AddWorkspacePrefix(common, s.pool_bytes, node_.pool(index_));
    Unique(common);
    auto fence = node_.catalog().ClosureOfExtents(common);
    if (!fence) return Error("image common closure is incomplete");
    s.fence = *fence;
    auto all = common;
    for (const auto& weights : s.stage_weights) {
      auto ids = common;
      ids.insert(ids.end(), weights.begin(), weights.end());
      Unique(ids);
      auto closure = node_.catalog().ClosureOfExtents(ids);
      if (!closure) return Error("image stage closure is incomplete");
      s.closures.push_back(std::move(*closure));
      all.insert(all.end(), weights.begin(), weights.end());
    }
    Unique(all);
    auto complete = node_.catalog().ClosureOfExtents(all);
    if (!complete) return Error("image complete closure is incomplete");
    s.all = std::move(*complete);
    return {};
  };
  // Before Start catalog access is local; afterwards only its owner reads it.
  if (node_.budget().value() != 0) {
    if (auto read = node_.Call(closures, "binding image geometry closures"); !read) return read;
  } else if (auto read = closures(); !read) {
    return read;
  }
  s.bound = true;
  return {};
}

Status StagedExecution::RunThrough(std::size_t end, std::string& sha,
                                   const std::function<bool()>& should_continue,
                                   std::span<const catalog::ExtentId> keep) {
  if (!state_ || !state_->bound || state_->released || state_->unproven.active() ||
      end > state_->parts.request.sequence.size() || end <= state_->next)
    return Error("image execution order or completion is invalid");
  auto hold = state_;
  auto& s = *hold;
  if (s.activation_bytes > node_.activations(index_).bytes ||
      s.pool_bytes > node_.pool(index_).bytes)
    return Error("image execution exceeds the backed workspace prefix");
  if (s.WorkspaceMoved()) return Error("the model's workspace changed since it was bound");
  // A request this call opened ends with it; one its caller holds returns
  // to the common fence. Between stages of this call the lease moves
  // straight to the next stage's closure (unchanged between flow steps)
  // rather than ending or dropping to the fence and growing back each step.
  bool began = false;
  bool settled = false;
  // A caller's lease returns to the common fence, with what the caller
  // keeps protected through the call (`keep`: another root of this stream's
  // closure, a vision LLM's request).
  const auto settle = [&]() -> Status {
    settled = true;
    if (began) return node_.EndRequest(stream());
    if (keep.empty()) return node_.RefreshRequest(stream(), s.fence);
    std::vector<catalog::ExtentId> kept(keep.begin(), keep.end());
    for (const auto& [extent, generation] : s.fence.extents) kept.push_back(extent);
    Unique(kept);
    auto closure = node_.catalog().ClosureOfExtents(kept);
    if (!closure) return Error("the kept closure is absent");
    return node_.RefreshRequest(stream(), *closure);
  };
  // Any other return (a refusal before a stage's work is queued) settles the
  // lease too, and returns an unfinished generation to its start, so it can
  // run again or a later preparation or geometry change is not refused.
  // Unknown work keeps its lease and position (s.unproven, s.flight).
  struct Settle {
    explicit Settle(std::function<void()> run_in) : run(std::move(run_in)) {}
    Settle(const Settle&) = delete;
    Settle& operator=(const Settle&) = delete;
    Settle(Settle&&) = delete;
    Settle& operator=(Settle&&) = delete;
    const std::function<void()> run;
    ~Settle() { run(); }
  } settle_on_exit{[&] {
    if (s.unproven.active()) return;
    if (!settled && node_.InRequest(stream()) && !settle()) {
      s.unproven.Mark();
      return;
    }
    if (s.next < end && !s.generation_complete) s.next = 0;
  }};
  // The plan this call ran last: the next run of it is warm (its prologue
  // and invariant inputs left in place). The workspace keeps no contents
  // from one job to the next (paged_node.h MapWorkspace) but here: between
  // this call's consecutive jobs, under the lease the call holds throughout
  // (the request moves from one stage's closure to the next, never ended),
  // nothing evicts the workspace and no other model runs on it. A new call
  // starts cold.
  std::uint64_t last_run = 0;  // the plan's serial (Entry::serial), 0 for none
  for (; s.next < end; ++s.next) {
    if (should_continue && !should_continue()) {
      return Error("cancelled");
    }
    const en::PlanStep protect;
    const auto invocation = s.parts.request.sequence[s.next];
    const auto& stage = s.parts.stages[invocation.stage];
    auto ready = s.model->parts.backend->owner->Ready();
    if (!ready || *ready != s.declaration) return Error("image backend identity changed");
    // Catalog content identities are refreshed between completed stages.
    auto ids = s.memory.extents();
    const auto model_extents = s.model->memory.extents();
    ids.insert(ids.end(), model_extents.begin(), model_extents.end());
    AddWorkspacePrefix(ids, s.activation_bytes, node_.activations(index_));
    AddWorkspacePrefix(ids, s.pool_bytes, node_.pool(index_));
    const auto& selected = s.stage_weights[invocation.stage];
    ids.insert(ids.end(), selected.begin(), selected.end());
    // Under a caller's lease, what it keeps stays leased beside the stage.
    if (!keep.empty() && node_.InRequest(stream()) && !began)
      ids.insert(ids.end(), keep.begin(), keep.end());
    Unique(ids);
    auto closure = node_.catalog().ClosureOfExtents(ids);
    if (!closure) return Error("image current stage closure is absent");
    const bool opened = !node_.InRequest(stream());
    // A lease opened here starts the workspace afresh: nothing runs warm.
    if (opened) last_run = 0;
    // A refusal for room is clean: of a request this call opens, nothing
    // leased; under a caller's lease that keeps its own extents, that lease
    // is left as it was before this stage (the caller's own at the first
    // stage; the previous stage's closure with `keep`, a superset, at a
    // later one, whose earlier stages have run). Nothing of this stage is
    // queued, the generation goes back to its start, and the caller hears
    // it was capacity (capacity_refused).
    bool over_budget = false;
    capacity_refused_ = false;
    auto admitted = [&]() -> Status {
      if (opened) return node_.BeginRequest(stream(), *closure, "image stage", &over_budget);
      return keep.empty() ? node_.RefreshRequest(stream(), *closure)
                          : node_.TryRefreshRequest(stream(), *closure, &over_budget);
    }();
    began = began || (opened && admitted);
    // A request this call opened, refused for room: nothing leased.
    if (!admitted && opened && over_budget && !node_.InRequest(stream())) capacity_refused_ = true;
    if (!admitted && !opened && !keep.empty() && over_budget && node_.InRequest(stream())) {
      settled = true;
      capacity_refused_ = true;
      return admitted;
    }
    if (!admitted) {
      // No lease and nothing of this stage queued (a refused page-in, room
      // the closure could not have): the request's task has ended and
      // every earlier stage's job completed, so the generation is known and
      // goes back to its start (settle_on_exit). Only a request this call
      // opened says so; a refreshed one (the caller's) or a lease still
      // held past a failure leaves it unknown.
      if (opened && !node_.InRequest(stream())) return admitted;
      s.unproven.Mark();
      s.flight.Retain(hold);
      return admitted;
    }
    en::Copies pending_initial;
    if (s.next == 0) {
      std::uint64_t at = 0;
      for (std::size_t i = 0; i < s.parts.request.ports.size(); ++i) {
        const auto& bytes = s.parts.request.ports[i].initial;
        if (bytes.empty()) continue;
        if (!s.initials_staged) std::memcpy(s.input + at, bytes.data(), bytes.size());
        pending_initial.push_back({s.ports[i]->base, bytes.size(), at});
        at += Round(bytes.size(), 256);
      }
    }
    auto planned = s.Plan(invocation.stage, plan_report_sink_);
    Status checked = planned ? Status{} : Error(planned.error());
    if (!checked) {
      auto ended = settle();
      if (!ended) {
        s.unproven.Mark();
        s.flight.Retain(hold);
      }
      return checked;
    }
    auto* entry = *planned;
    auto& program = *entry->planned->program;
    // Eager programs still receive the common between-jobs positioning hook.
    // A stateless typed stage has no token positions; refusal precedes Run.
    if (entry->planned->positioned) {
      if (auto positioned = program.Position({}); !positioned)
        checked = Error(positioned.error().detail);
    }
    const bool warm = program.warm() && last_run != 0 && last_run == entry->serial;
    const std::size_t variant = warm ? 1 : 0;
    // When this stage also stages host-filled inputs into s.input, upload
    // port.initial in its own job first so s.input is not aliased; otherwise
    // fold the H2D copies into the stage job below (saving a stream sync).
    const bool has_host_fill =
        std::ranges::any_of(stage.inputs, [](const auto& p) { return !p.has_value(); });
    if (checked && !pending_initial.empty() && has_host_fill) {
      s.flight.Retain(hold);
      const auto uploaded = node_.Job(
          *closure,
          [hold, initial = std::move(pending_initial)](
              providers::NativeStream native) -> scheduler::JobResult {
            for (const auto& copy : initial)
              if (!providers::CopyAsync(native, Pointer(copy[0]), hold->input + copy[2], copy[1],
                                        providers::CopyKind::kHostToDevice)
                       .ok())
                return scheduler::JobResult::kUnknown;
            return scheduler::JobResult::kQueued;
          },
          "image initial ports", stream());
      pending_initial.clear();
      if (!uploaded) {
        s.unproven.Mark();
        return uploaded;
      }
      s.flight.ReleaseRetired();
    }
    en::Copies inputs;
    if (checked) {
      auto staged = s.Inputs(invocation.stage, program, warm,
                             [&](std::size_t slot, std::span<std::byte> out) -> Status {
                               if (!s.parts.request.fill)
                                 return Error("image host input has no paid source");
                               return s.parts.request.fill(invocation, slot, out);
                             });
      if (staged)
        inputs = std::move(*staged);
      else
        checked = Error(staged.error());
    }
    if (!checked) {
      auto ended = settle();
      if (!ended) {
        s.unproven.Mark();
        s.flight.Retain(hold);
      }
      return checked;
    }
    const bool observe = s.next + 1 == end;
    const auto observed_bytes = State::ObservedBytes(stage, program);
    // Fixed observation addresses are part of the captured plan contract.
    // Always copy this stage output; only requested boundaries publish it.
    en::Copies outputs = s.Observed(invocation.stage, program);
    const bool capture = entry->runs[variant].CaptureDue(s.model->parts.graphs) &&
                         s.plans.ChargeGraph(*entry, variant);
    s.flight.Retain(hold);
    auto queued = std::make_shared<en::StepQueued>();
    auto job = [hold, entry, invocation, folded_initial = std::move(pending_initial),
                inputs = std::move(inputs), outputs = std::move(outputs), capture, queued, warm,
                variant](providers::NativeStream native) -> scheduler::JobResult {
      auto& live = *hold;
      for (const auto& copy : folded_initial) {
        if (!providers::CopyAsync(native, Pointer(copy[0]), live.input + copy[2], copy[1],
                                  providers::CopyKind::kHostToDevice)
                 .ok()) {
          queued->result =
              std::unexpected(kn::StepFailure{kn::StepError::kUnknown, "image initial ports"});
          return scheduler::JobResult::kUnknown;
        }
      }
      const auto& descriptor = live.parts.stages[invocation.stage];
      const auto& actual = *entry->planned->program;
      const auto between = [&](providers::NativeStream stream) {
        return live.PortsIn(invocation.stage, actual, stream, warm);
      };
      *queued = live.programs.runs().Queue(entry->runs[variant], inputs, between, actual, outputs,
                                           capture, live.stats, native, warm);
      if (!queued->result) return scheduler::JobResult::kUnknown;
      // Device handoff follows the actual graph launch, in this same leased
      // job. It is not a DeviceToHost RunCopy and is never replayed separately.
      for (std::size_t i = 0; i < descriptor.outputs.size(); ++i) {
        if (!descriptor.outputs[i]) continue;
        if (!providers::CopyAsync(native, Pointer(live.PortBase(*descriptor.outputs[i])),
                                  Pointer(actual.outputs()[i].device_address),
                                  actual.outputs()[i].bytes, providers::CopyKind::kDeviceToDevice)
                 .ok()) {
          queued->result =
              std::unexpected(kn::StepFailure{kn::StepError::kUnknown, "image port handoff"});
          return scheduler::JobResult::kUnknown;
        }
      }
      return scheduler::JobResult::kQueued;
    };
    const auto ran = node_.Job(*closure, std::move(job), "image typed program", stream());
    if (!ran || !queued->result || s.programs.launch()->faulted()) {
      s.unproven.Mark();
      return Error([&]() -> std::string {
        if (!queued->result) return queued->result.error().detail;
        if (!ran) return ran.error();
        return "image launch faulted";
      }());
    }
    // The last stage of this call settles the request; an earlier one
    // leaves it for the next stage's refresh.
    auto ended = s.next + 1 < end ? Status{} : settle();
    if (!ended) {
      s.unproven.Mark();
      return ended;
    }
    s.flight.ReleaseRetired();
    en::Count(s.stats, queued->path);
    last_run = entry->serial;
    if (observe) {
      const std::span<const std::byte> bytes(s.output, static_cast<std::size_t>(observed_bytes));
      if (end == s.parts.request.sequence.size() && s.parts.request.finish) {
        auto converted = s.parts.request.finish(bytes);
        if (!converted) {
          // Device work and handoff have completed. A rejected host conversion
          // or optional file observer must not strand an otherwise retired
          // request or report its output as successful.
          ++s.next;
          s.generation_complete = true;
          return Error(converted.error());
        }
        sha = std::move(*converted);
      } else {
        base::Sha256 hash;
        hash.Update(bytes);
        sha = base::ToHex(hash.Finish());
      }
    }
  }
  return {};
}
// After a load: each stage's plan built and bound and, with graphs on, each
// run of the sequence (a stage's cold run, and its warm one when the sequence
// runs it twice in a row) recorded ahead. The first generation then replays
// what it would otherwise plan, load (the libraries a recording's first
// launches load) and run launch by launch. Plans and recordings outlive a
// swap out, so only a model's first load in a process pays for them.
Status StagedExecution::AfterLoad() {
  // A pageable workspace is the active model's: recording while another
  // model is active would lease (and page in) this one's prefix of it.
  if (!state_ || !state_->bound || state_->released || state_->unproven.active() ||
      state_->flight.held() || node_.InRequest(stream()) ||
      (node_.workspace_pageable() && !node_.active(index_)))
    return {};
  // Every plan made or found here is this step's until its recordings are
  // queued: nothing the charges below reclaim may be one of them, nor have
  // its graph's charge settled while its capture is pending.
  const en::PlanStep protect;
  auto hold = state_;
  auto& s = *hold;
  struct Ahead {
    std::size_t stage = 0;
    State::Plans::Entry* entry = nullptr;
    bool warm = false;
    en::Copies inputs, outputs;
  };
  std::vector<Ahead> ahead;
  const auto& sequence = s.parts.request.sequence;
  for (std::size_t i = 0; i < sequence.size(); ++i) {
    const std::size_t stage = sequence[i].stage;
    // A plan this cannot make now is the first request's to make (or
    // refuse): only a recording's fault fails the load.
    auto planned = s.Plan(stage, plan_report_sink_);
    if (!planned) continue;
    auto* entry = *planned;
    const auto& program = *entry->planned->program;
    const bool warm = program.warm() && i > 0 && sequence[i - 1].stage == stage;
    const std::size_t variant = warm ? 1 : 0;
    if (!s.model->parts.graphs || entry->planned->positioned || entry->runs[variant].has_graph() ||
        entry->runs[variant].uncapturable || entry->runs[variant].ahead_refused ||
        std::ranges::any_of(ahead,
                            [&](const Ahead& a) { return a.entry == entry && a.warm == warm; }))
      continue;
    auto inputs = s.Inputs(stage, program, warm, {});
    if (!inputs || !s.plans.ChargeGraph(*entry, variant)) continue;
    ahead.push_back({stage, entry, warm, std::move(*inputs), s.Observed(stage, program)});
  }
  if (ahead.empty()) return {};
  s.flight.Retain(hold);
  // Shared with the job: a failed wait may leave it to run later.
  auto shared = std::make_shared<std::vector<Ahead>>(std::move(ahead));
  auto failure = std::make_shared<std::string>();
  const auto ran = node_.Job(
      s.fence,
      [hold, shared, failure](providers::NativeStream native) -> scheduler::JobResult {
        auto& live = *hold;
        for (auto& a : *shared) {
          const auto& program = *a.entry->planned->program;
          auto& runs = a.entry->runs[a.warm ? 1 : 0];
          const auto between = [&](providers::NativeStream stream) {
            return live.PortsIn(a.stage, program, stream, a.warm);
          };
          auto captured = live.programs.runs().CaptureAhead(runs, a.inputs, program, a.outputs,
                                                            live.stats, native, between, a.warm);
          if (!captured) {
            *failure = captured.error().detail;
            return scheduler::JobResult::kUnknown;
          }
        }
        return scheduler::JobResult::kQueued;
      },
      "image recordings ahead", stream());
  if (!ran || !failure->empty() || s.programs.launch()->faulted()) {
    s.unproven.Mark();
    return Error(std::format("recording the image's stages ahead: {}", [&]() -> std::string {
      if (!ran) return ran.error();
      return !failure->empty() ? *failure : "launch faulted";
    }()));
  }
  s.flight.ReleaseRetired();
  return {};
}

Status StagedExecution::CheckRequestBoundary() const {
  if (!state_ || !state_->bound || state_->released || state_->unproven.active() ||
      state_->flight.held() || !transitions_.empty() || node_.InRequest(stream()) ||
      (state_->next != 0 &&
       (!state_->generation_complete || state_->next != state_->parts.request.sequence.size())))
    return Error("staged preparation requires an idle initial or completed request");
  return {};
}

std::expected<bool, std::string> StagedExecution::EvictCachedGeometries() {
  if (cached_states_.empty()) return false;
  if (auto ok = CheckRequestBoundary(); !ok) return std::unexpected(ok.error());
  while (!cached_states_.empty()) {
    auto& c = cached_states_.front();
    if (!c->released) {
      c->plans.Clear();
      if (auto retired = c->memory.Retire(); !retired) {
        c->unproven.Mark();
        c->flight.Retain(c);
        state_->unproven.Mark();
        state_->flight.Retain(state_);
        return std::unexpected(std::format("cached geometry retirement: {}", retired.error()));
      }
      c->released = true;
    }
    cached_states_.erase(cached_states_.begin());
  }
  return true;
}

Status StagedExecution::ReplaceRequest(StagedRequest request, bool under_caller_lease) {
  if (!state_ || !state_->bound || state_->released || state_->unproven.active() ||
      state_->flight.held() ||
      (state_->next != 0 &&
       (!state_->generation_complete || state_->next != state_->parts.request.sequence.size())) ||
      (node_.InRequest(stream()) && !under_caller_lease))
    return Error("image request replacement requires a completed, unleased generation");
  if (request.layout != state_->parts.request.layout && !under_caller_lease &&
      !node_.InRequest(stream())) {
    const auto it = std::ranges::find_if(cached_states_, [&](const std::shared_ptr<State>& c) {
      return c && !c->released && c->bound && c->parts.request.layout == request.layout;
    });
    if (it != cached_states_.end()) {
      auto target = *it;
      cached_states_.erase(it);
      // Validate the request against the cached geometry before switching.
      const auto& current = target->parts.request;
      if (request.ports.size() != current.ports.size()) {
        cached_states_.push_back(std::move(target));
        return Error("image request geometry requires separate resource preparation");
      }
      for (std::size_t i = 0; i < request.ports.size(); ++i)
        if (request.ports[i].format != current.ports[i].format ||
            request.ports[i].owner != current.ports[i].owner ||
            request.ports[i].external != current.ports[i].external ||
            request.ports[i].persistent != current.ports[i].persistent ||
            request.ports[i].view_of != current.ports[i].view_of ||
            request.ports[i].view_offset != current.ports[i].view_offset) {
          cached_states_.push_back(std::move(target));
          return Error("image request changed a retained typed port");
        }
      auto initial = target->Request(request);
      if (!initial || *initial > target->input_bytes) {
        cached_states_.push_back(std::move(target));
        return Error(initial ? "image request exceeds retained initial staging" : initial.error());
      }
      cached_states_.push_back(std::move(state_));
      state_ = std::move(target);
      state_->programs.runs().SetStaging(state_->input, state_->input_bytes);
      state_->parts.request = std::move(request);
      state_->generation_complete = true;
      state_->initials_staged = false;
      state_->next = state_->parts.request.sequence.size();
      return {};
    }
  }
  auto& s = *state_;
  const auto& current = s.parts.request;
  if (request.layout != current.layout || request.ports.size() != current.ports.size())
    return Error("image request geometry requires separate resource preparation");
  for (std::size_t i = 0; i < request.ports.size(); ++i)
    if (request.ports[i].format != current.ports[i].format ||
        request.ports[i].owner != current.ports[i].owner ||
        request.ports[i].external != current.ports[i].external ||
        request.ports[i].persistent != current.ports[i].persistent ||
        request.ports[i].view_of != current.ports[i].view_of ||
        request.ports[i].view_offset != current.ports[i].view_offset)
      return Error("image request changed a retained typed port");
  auto initial = s.Request(request);
  if (!initial || *initial > s.input_bytes)
    return Error(initial ? "image request exceeds retained initial staging" : initial.error());
  // No callbacks, allocation, device work or catalog mutation follows validation.
  // Old request-only owners retire here; graphs, addresses and recordings remain.
  s.parts.request = std::move(request);
  s.generation_complete = true;
  s.initials_staged = false;
  s.next = s.parts.request.sequence.size();
  return {};
}

bool StagedExecution::TryUpdatePortInitials(std::span<const std::span<const std::byte>> initials,
                                            bool under_caller_lease) {
  if (!state_ || !state_->bound || state_->released || state_->unproven.active() ||
      state_->flight.held() ||
      (state_->next != 0 &&
       (!state_->generation_complete || state_->next != state_->parts.request.sequence.size())) ||
      (node_.InRequest(stream()) && !under_caller_lease))
    return false;
  auto& ports = state_->parts.request.ports;
  if (initials.size() > ports.size()) return false;
  std::uint64_t total_staged = 0;
  for (std::size_t i = 0; i < initials.size(); ++i) {
    if (ports[i].external || ports[i].persistent ||
        (i == 0 && ports[i].format.encoding == format::Encoding::kI32) ||
        ports[i].initial.size() != initials[i].size())
      return false;
    if (!initials[i].empty()) total_staged += Round(initials[i].size(), 256);
  }
  for (std::size_t i = initials.size(); i < ports.size(); ++i) {
    if (!ports[i].initial.empty()) return false;
  }
  const bool any_host_fill = std::ranges::any_of(state_->parts.stages, [](const auto& st) {
    return std::ranges::any_of(st.inputs, [](const auto& p) { return !p.has_value(); });
  });
  if (!any_host_fill && state_->input != nullptr && total_staged <= state_->input_bytes) {
    std::uint64_t at = 0;
    for (std::size_t i = 0; i < initials.size(); ++i) {
      if (initials[i].empty()) continue;
      std::memcpy(state_->input + at, initials[i].data(), initials[i].size());
      at += Round(initials[i].size(), 256);
    }
    state_->initials_staged = true;
  } else {
    for (std::size_t i = 0; i < initials.size(); ++i) {
      if (!initials[i].empty())
        std::memcpy(ports[i].initial.data(), initials[i].data(), initials[i].size());
    }
    state_->initials_staged = false;
  }
  state_->generation_complete = true;
  state_->next = state_->parts.request.sequence.size();
  return true;
}

Status StagedExecution::ReplaceGeometry(StagedGeometry geometry) {
  if (!state_ || !state_->bound || state_->released || state_->unproven.active() ||
      state_->flight.held() || !transitions_.empty() ||
      (state_->next != 0 &&
       (!state_->generation_complete || state_->next != state_->parts.request.sequence.size())) ||
      node_.InRequest(stream()))
    return Error("image geometry replacement requires a completed, unleased generation");
  capacity_refused_ = false;
  refused_geometry_bytes_ = 0;
  auto previous = state_;
  auto candidate = std::make_shared<State>(previous->model, std::move(geometry));
  // Retain candidate ownership even when setup or cleanup refuses midway.
  transitions_.push_back(candidate);
  const auto refuse = [&](Status failure) -> Status {
    candidate->plans.Clear();
    if (auto retired = candidate->memory.Retire(); !retired) {
      previous->unproven.Mark();
      previous->flight.Retain(previous);
      previous->transition_holds = transitions_;
      return Error(std::format("{}; candidate retirement: {}", failure.error(), retired.error()));
    }
    candidate->released = true;
    transitions_.clear();
    return failure;
  };
  // A candidate refused its room: the caller may reclaim what it fell short
  // (the node's measure at the refusal: its ports' or staging's bytes, the
  // growth above the node-wide high-water workspace, or the acquisition's
  // missing bytes, beyond the free budget; one extent when the refusal did
  // not measure it) and try again (capacity_refused). Only when the candidate retired cleanly:
  // otherwise the previous geometry is transition-held and a retry would
  // be refused for that, not for room.
  const auto refuse_room = [&](Status failure, bool over_budget) -> Status {
    const std::uint64_t short_by = node_.refused_shortfall();
    auto refused = refuse(std::move(failure));
    if (over_budget && candidate->released) {
      capacity_refused_ = true;
      refused_geometry_bytes_ = std::max<std::uint64_t>(short_by, en::kPagedExtent);
    }
    return refused;
  };
  bool over_budget = false;
  const auto evict_cached = [&]() -> std::expected<bool, std::string> {
    if (cached_states_.empty()) return false;
    while (!cached_states_.empty()) {
      auto& c = cached_states_.front();
      if (!c->released) {
        c->plans.Clear();
        if (auto retired = c->memory.Retire(); !retired) {
          c->unproven.Mark();
          c->flight.Retain(c);
          previous->unproven.Mark();
          previous->flight.Retain(previous);
          previous->transition_holds = transitions_;
          return Error(std::format("cached geometry retirement: {}", retired.error()));
        }
        c->released = true;
      }
      cached_states_.erase(cached_states_.begin());
    }
    return true;
  };
  auto prepared = PrepareState(*candidate, &over_budget);
  if (!prepared && over_budget) {
    auto evicted = evict_cached();
    if (!evicted) return refuse(Error(evicted.error()));
    if (*evicted) {
      candidate->plans.Clear();
      if (auto retired = candidate->memory.Retire(); !retired) {
        return refuse(Error(
            std::format("{}; retry candidate retirement: {}", prepared.error(), retired.error())));
      }
      candidate->released = true;
      candidate = std::make_shared<State>(previous->model, std::move(candidate->parts));
      transitions_.back() = candidate;
      over_budget = false;
      prepared = PrepareState(*candidate, &over_budget);
    }
  }
  if (!prepared) return refuse_room(prepared, over_budget);
  auto grown =
      node_.GrowWorkspace(index_, candidate->activation_bytes, candidate->pool_bytes, &over_budget);
  if (!grown && over_budget) {
    auto evicted = evict_cached();
    if (!evicted) return refuse(Error(evicted.error()));
    if (*evicted) {
      over_budget = false;
      grown = node_.GrowWorkspace(index_, candidate->activation_bytes, candidate->pool_bytes,
                                  &over_budget);
    }
  }
  if (!grown) return refuse_room(grown, over_budget);
  candidate->registered = previous->model->registered;
  if (auto bound = BindState(*candidate); !bound) return refuse(bound);
  // A pageable workspace's growth is only cataloged. While the image is the
  // active model its new extents come in here, through the reclaim order
  // like any acquisition, so a growth that cannot have its room is refused
  // while the previous geometry still stands, not at the next generation's
  // first stage. While another model is resident (a request prepared
  // before its activation), its activation brings them in with the rest of
  // the image's closure, the outgoing model's weights making the room, and
  // refuses before anything moves if they do not fit.
  if (node_.workspace_pageable() && node_.active(index_)) {
    scheduler::AcquireReport report;
    auto paged =
        node_.Acquire(candidate->fence, report, "the image's grown workspace", &over_budget);
    if (!paged && over_budget) {
      auto evicted = evict_cached();
      if (!evicted) return refuse(Error(evicted.error()));
      if (*evicted) {
        over_budget = false;
        paged =
            node_.Acquire(candidate->fence, report, "the image's grown workspace", &over_budget);
      }
    }
    if (!paged) return refuse_room(paged, over_budget);
  }
  return InstallGeometry(previous, candidate);
}

Status StagedExecution::InstallGeometry(const std::shared_ptr<State>& previous,
                                        const std::shared_ptr<State>& candidate) {
  // All candidate validation/payment precedes retiring the old geometry. The
  // shared model/launch and node-wide workspace remain alive throughout.
  const std::size_t retain_limit = previous->model->parts.retained_geometries;
  const bool keep_previous = retain_limit > 0 && !previous->unproven.active() &&
                             !previous->flight.held() && !previous->retiring && !previous->released;
  if (keep_previous) {
    while (cached_states_.size() >= retain_limit) {
      auto& oldest = cached_states_.front();
      oldest->plans.Clear();
      if (auto retired = oldest->memory.Retire(); !retired) {
        oldest->unproven.Mark();
        oldest->flight.Retain(oldest);
        previous->unproven.Mark();
        previous->flight.Retain(previous);
        previous->transition_holds = transitions_;
        previous->retiring = true;
        return retired;
      }
      oldest->released = true;
      cached_states_.erase(cached_states_.begin());
    }
    cached_states_.push_back(previous);
  } else {
    previous->plans.Clear();
    if (auto retired = previous->memory.Retire(); !retired) {
      // Resumed after a fence (AcknowledgeFence): Retire continues where it
      // stopped.
      previous->unproven.Mark();
      previous->flight.Retain(previous);
      previous->transition_holds = transitions_;
      previous->retiring = true;
      return retired;  // partial retirement is never represented as old usability
    }
    previous->released = true;
    previous->retiring = false;
    previous->transition_holds.clear();
  }
  candidate->programs.runs().SetStaging(candidate->input, candidate->input_bytes);
  candidate->generation_complete = true;
  candidate->next = candidate->parts.request.sequence.size();
  // A smaller geometry of the active image: what of the workspace only the
  // previous one used goes out (scratch: nothing to keep), as a swap to a
  // model that uses less would take it. Its places stay registered.
  std::vector<catalog::ExtentId> spare;
  if (node_.workspace_pageable() && node_.active(index_) && cached_states_.empty()) {
    std::vector<catalog::ExtentId> before;
    std::vector<catalog::ExtentId> after;
    AddWorkspacePrefix(before, previous->activation_bytes, node_.activations(index_));
    AddWorkspacePrefix(before, previous->pool_bytes, node_.pool(index_));
    AddWorkspacePrefix(after, candidate->activation_bytes, node_.activations(index_));
    AddWorkspacePrefix(after, candidate->pool_bytes, node_.pool(index_));
    Unique(after);
    for (const auto extent : before)
      if (!std::ranges::binary_search(after, extent)) spare.push_back(extent);
  }
  state_ = candidate;
  transitions_.clear();
  if (!spare.empty()) {
    // The new geometry and its request are in place already: a failed
    // eviction leaves the spare extents resident (charged, unused; the next
    // swap's room takes them), logged, never the geometry unusable.
    if (auto evicted = node_.Evict(std::move(spare)); !evicted)
      if (state_->model->parts.log)
        state_->model->parts.log(
            std::format("model {}: the workspace its smaller geometry no longer uses stays "
                        "resident: {}",
                        index_, evicted.error()));
  }
  return {};
}

std::optional<base::Sha256Digest> StagedExecution::request_layout() const {
  if (!state_) return std::nullopt;
  return state_->parts.request.layout;
}

bool StagedExecution::HasLayout(const base::Sha256Digest& layout) const {
  if (state_ && !state_->released && state_->parts.request.layout == layout) return true;
  return std::ranges::any_of(cached_states_, [&](const std::shared_ptr<State>& c) {
    return c && !c->released && c->bound && c->parts.request.layout == layout;
  });
}

Status StagedExecution::FirstOutput(std::string& sha) {
  if (state_ && state_->generation_complete && !state_->unproven.active() &&
      !state_->flight.held() && !state_->released) {
    state_->next = 0;
    state_->generation_complete = false;
  }
  if (!state_ || state_->next != 0 || state_->parts.request.whole)
    return Error("image first output order");
  return RunThrough(state_->parts.request.first_output + 1, sha);
}
Status StagedExecution::Finish(std::string& sha, const std::function<bool()>& should_continue) {
  if (!state_ || state_->next != state_->parts.request.first_output + 1)
    return Error("image finish order");
  auto result = RunThrough(state_->parts.request.sequence.size(), sha, should_continue);
  if (result) state_->generation_complete = true;
  return result;
}

Status StagedExecution::Run(std::string& sha, const std::function<bool()>& should_continue,
                            std::span<const catalog::ExtentId> keep) {
  if (state_ && state_->generation_complete && !state_->unproven.active() &&
      !state_->flight.held() && !state_->released) {
    state_->next = 0;
    state_->generation_complete = false;
  }
  if (!state_ || state_->next != 0) return Error("staged run order");
  auto result = RunThrough(state_->parts.request.sequence.size(), sha, should_continue, keep);
  if (result) state_->generation_complete = true;
  return result;
}

Status StagedExecution::RunLoop(
    std::size_t loop_stage,
    const std::function<bool(std::span<const std::byte> observed,
                             std::vector<LoopPortUpdate>& next_ports)>& on_step,
    const std::function<bool()>& should_continue) {
  if (!on_step) return Error("staged loop order or stage is invalid");
  return RunLoopMulti(
      loop_stage,
      [&](std::size_t /*current_stage*/, std::span<const std::byte> observed,
          std::vector<LoopPortUpdate>& next_ports, std::size_t& next_stage) -> bool {
        next_stage = loop_stage;
        return on_step(observed, next_ports);
      },
      should_continue);
}

Status StagedExecution::RunLoopMulti(
    std::size_t initial_loop_stage,
    const std::function<bool(std::size_t current_stage, std::span<const std::byte> observed,
                             std::vector<LoopPortUpdate>& next_ports, std::size_t& next_stage)>&
        on_step,
    const std::function<bool()>& should_continue) {
  if (state_ && state_->generation_complete && !state_->unproven.active() &&
      !state_->flight.held() && !state_->released) {
    state_->next = 0;
    state_->generation_complete = false;
  }
  if (!state_ || !state_->bound || state_->released || state_->unproven.active() ||
      state_->next != 0 || initial_loop_stage >= state_->parts.stages.size() || !on_step ||
      state_->parts.request.sequence.empty() ||
      state_->parts.request.sequence.back().stage != initial_loop_stage ||
      node_.InRequest(stream()))
    return Error("staged loop order or stage is invalid");
  // Phase 2 stages only port-bound inputs; refuse host-filled loop stages upfront.
  if (std::ranges::any_of(state_->parts.stages[initial_loop_stage].inputs,
                          [](const auto& p) { return !p.has_value(); }))
    return Error("staged loop stage cannot have host-filled inputs");

  auto hold = state_;
  auto& s = *hold;
  if (s.activation_bytes > node_.activations(index_).bytes ||
      s.pool_bytes > node_.pool(index_).bytes)
    return Error("image execution exceeds the backed workspace prefix");
  if (s.WorkspaceMoved()) return Error("the model's workspace changed since it was bound");

  bool began = false;
  bool settled = false;
  const auto settle = [&]() -> Status {
    settled = true;
    if (began) return node_.EndRequest(stream());
    return {};
  };
  struct Settle {
    explicit Settle(std::function<void()> run_in) : run(std::move(run_in)) {}
    Settle(const Settle&) = delete;
    Settle& operator=(const Settle&) = delete;
    Settle(Settle&&) = delete;
    Settle& operator=(Settle&&) = delete;
    const std::function<void()> run;
    ~Settle() { run(); }
  } settle_on_exit{[&] {
    if (s.unproven.active()) return;
    if (!settled && node_.InRequest(stream()) && !settle()) {
      s.unproven.Mark();
      return;
    }
    if (!s.generation_complete) s.next = 0;
  }};

  const auto closure_for_stage =
      [&](std::size_t st) -> std::expected<catalog::Closure, std::string> {
    auto ids = s.memory.extents();
    const auto model_extents = s.model->memory.extents();
    ids.insert(ids.end(), model_extents.begin(), model_extents.end());
    AddWorkspacePrefix(ids, s.activation_bytes, node_.activations(index_));
    AddWorkspacePrefix(ids, s.pool_bytes, node_.pool(index_));
    const auto& selected = s.stage_weights[st];
    ids.insert(ids.end(), selected.begin(), selected.end());
    Unique(ids);
    auto closure = node_.catalog().ClosureOfExtents(ids);
    if (!closure) return Error("image current stage closure is absent");
    return std::move(*closure);
  };

  const std::size_t end = s.parts.request.sequence.size();
  catalog::Closure loop_closure;
  const State::Plans::Entry* last_initial_entry = nullptr;

  // Phase 1: run the initial sequence (e.g. {encoder, cross_kv, decoder step 0})
  // while keeping the lease held on exit from the last stage (`initial_loop_stage`).
  for (; s.next < end; ++s.next) {
    if (should_continue && !should_continue()) return Error("cancelled");
    const en::PlanStep protect;
    const auto invocation = s.parts.request.sequence[s.next];
    const auto& stage = s.parts.stages[invocation.stage];
    auto ready = s.model->parts.backend->owner->Ready();
    if (!ready || *ready != s.declaration) return Error("image backend identity changed");
    auto closure = closure_for_stage(invocation.stage);
    if (!closure) return Error(closure.error());
    const bool opened = !node_.InRequest(stream());
    bool over_budget = false;
    capacity_refused_ = false;
    auto admitted = opened ? node_.BeginRequest(stream(), *closure, "image stage", &over_budget)
                           : node_.RefreshRequest(stream(), *closure);
    began = began || (opened && admitted);
    if (!admitted && opened && over_budget && !node_.InRequest(stream())) capacity_refused_ = true;
    if (!admitted) {
      if (opened && !node_.InRequest(stream())) return admitted;
      s.unproven.Mark();
      s.flight.Retain(hold);
      return admitted;
    }
    en::Copies pending_initial;
    if (s.next == 0) {
      std::uint64_t at = 0;
      for (std::size_t i = 0; i < s.parts.request.ports.size(); ++i) {
        const auto& bytes = s.parts.request.ports[i].initial;
        if (bytes.empty()) continue;
        if (!s.initials_staged) std::memcpy(s.input + at, bytes.data(), bytes.size());
        pending_initial.push_back({s.ports[i]->base, bytes.size(), at});
        at += Round(bytes.size(), 256);
      }
    }
    auto planned = s.Plan(invocation.stage, plan_report_sink_);
    if (!planned) {
      if (!settle()) {
        s.unproven.Mark();
        s.flight.Retain(hold);
      }
      return Error(planned.error());
    }
    auto* entry = *planned;
    auto& program = *entry->planned->program;
    if (entry->planned->positioned) {
      if (auto positioned = program.Position({}); !positioned) {
        if (!settle()) {
          s.unproven.Mark();
          s.flight.Retain(hold);
        }
        return Error(positioned.error().detail);
      }
    }
    const bool has_host_fill =
        std::ranges::any_of(stage.inputs, [](const auto& p) { return !p.has_value(); });
    if (!pending_initial.empty() && has_host_fill) {
      s.flight.Retain(hold);
      const auto uploaded = node_.Job(
          *closure,
          [hold, initial = std::move(pending_initial)](
              providers::NativeStream native) -> scheduler::JobResult {
            for (const auto& copy : initial)
              if (!providers::CopyAsync(native, Pointer(copy[0]), hold->input + copy[2], copy[1],
                                        providers::CopyKind::kHostToDevice)
                       .ok())
                return scheduler::JobResult::kUnknown;
            return scheduler::JobResult::kQueued;
          },
          "image initial ports", stream());
      pending_initial.clear();
      if (!uploaded) {
        s.unproven.Mark();
        return uploaded;
      }
      s.flight.ReleaseRetired();
    }
    auto staged = s.Inputs(invocation.stage, program, false,
                           [&](std::size_t slot, std::span<std::byte> out) -> Status {
                             if (!s.parts.request.fill)
                               return Error("image host input has no paid source");
                             return s.parts.request.fill(invocation, slot, out);
                           });
    if (!staged) {
      if (!settle()) {
        s.unproven.Mark();
        s.flight.Retain(hold);
      }
      return Error(staged.error());
    }
    const bool is_last_initial = (s.next + 1 == end);
    en::Copies outputs = s.Observed(invocation.stage, program);
    const bool capture =
        entry->runs[0].CaptureDue(s.model->parts.graphs) && s.plans.ChargeGraph(*entry, 0);
    s.flight.Retain(hold);
    auto queued = std::make_shared<en::StepQueued>();
    auto job = [hold, entry, invocation, initial = std::move(pending_initial),
                inputs = std::move(*staged), outputs = std::move(outputs), capture,
                queued](providers::NativeStream native) -> scheduler::JobResult {
      auto& live = *hold;
      for (const auto& copy : initial) {
        if (!providers::CopyAsync(native, Pointer(copy[0]), live.input + copy[2], copy[1],
                                  providers::CopyKind::kHostToDevice)
                 .ok())
          return scheduler::JobResult::kUnknown;
      }
      const auto& descriptor = live.parts.stages[invocation.stage];
      const auto& actual = *entry->planned->program;
      const auto between = [&](providers::NativeStream stream) {
        return live.PortsIn(invocation.stage, actual, stream, false);
      };
      *queued = live.programs.runs().Queue(entry->runs[0], inputs, between, actual, outputs,
                                           capture, live.stats, native, false);
      if (!queued->result) return scheduler::JobResult::kUnknown;
      // Hand off all bound outputs to device ports (persistent ports are
      // copied back in by PortsIn on the next step because the planner's
      // liveness allocator may reuse an input slot's workspace after its last
      // reader).
      for (std::size_t i = 0; i < descriptor.outputs.size(); ++i) {
        if (!descriptor.outputs[i]) continue;
        if (!providers::CopyAsync(native, Pointer(live.PortBase(*descriptor.outputs[i])),
                                  Pointer(actual.outputs()[i].device_address),
                                  actual.outputs()[i].bytes, providers::CopyKind::kDeviceToDevice)
                 .ok()) {
          queued->result =
              std::unexpected(kn::StepFailure{kn::StepError::kUnknown, "image port handoff"});
          return scheduler::JobResult::kUnknown;
        }
      }
      return scheduler::JobResult::kQueued;
    };
    const auto ran = node_.Job(*closure, std::move(job), "image typed program", stream());
    if (!ran || !queued->result || s.programs.launch()->faulted()) {
      s.unproven.Mark();
      return Error([&]() -> std::string {
        if (!queued->result) return queued->result.error().detail;
        if (!ran) return ran.error();
        return "image launch faulted";
      }());
    }
    s.flight.ReleaseRetired();
    en::Count(s.stats, queued->path);
    if (is_last_initial) {
      loop_closure = std::move(*closure);
      last_initial_entry = entry;
    }
  }

  // Phase 2: repeat whichever stage `on_step` selects under the same held lease.
  // Hold a PlanStep covering Phase 2 so every touched loop stage stays pinned
  // and can never be evicted by ChargeGraph or concurrent cache pressure.
  const en::PlanStep loop_protect;
  using CopyOp = std::pair<std::uint64_t, std::pair<std::uint64_t, std::uint64_t>>;
  struct LoopStageData {
    State::Plans::Entry* entry = nullptr;
    std::uint64_t observed_bytes = 0;
    en::Copies outputs;
    std::vector<CopyOp> all_persistent_in;
    std::vector<CopyOp> warm_persistent_in;
    std::vector<CopyOp> writebacks;
    std::vector<CopyOp> final_writebacks;
  };
  std::vector<std::optional<LoopStageData>> stage_cache(s.parts.stages.size());

  const auto ensure_stage = [&](std::size_t st) -> std::expected<LoopStageData*, std::string> {
    if (st >= s.parts.stages.size()) return Error("staged loop stage out of range");
    if (stage_cache[st]) return &*stage_cache[st];
    const auto& desc = s.parts.stages[st];
    if (std::ranges::any_of(desc.inputs, [](const auto& p) { return !p.has_value(); }))
      return Error("staged loop stage cannot have host-filled inputs");
    auto planned = s.Plan(st, plan_report_sink_);
    if (!planned) return Error(planned.error());
    State::Plans::Entry* entry = *planned;
    if (entry->planned->positioned)
      return Error("staged loop stage does not support positioned programs");
    auto& prog = *entry->planned->program;

    const auto overlaps_other_input = [&](std::size_t idx) {
      const auto base = prog.inputs()[idx].device_address;
      const auto end_addr = base + prog.inputs()[idx].bytes;
      for (std::size_t k = 0; k < prog.inputs().size(); ++k) {
        if (k == idx) continue;
        const auto obase = prog.inputs()[k].device_address;
        const auto oend = obase + prog.inputs()[k].bytes;
        if (base < oend && obase < end_addr) return true;
      }
      return false;
    };
    const auto in_place_resident = [&](std::size_t i) {
      const auto input_port = desc.inputs[i];
      if (!input_port || !s.parts.request.ports[*input_port].persistent) return false;
      if (overlaps_other_input(i)) return false;
      for (std::size_t j = 0; j < desc.outputs.size(); ++j) {
        if (desc.outputs[j] == input_port &&
            prog.outputs()[j].device_address == prog.inputs()[i].device_address &&
            prog.outputs()[j].bytes == prog.inputs()[i].bytes) {
          return true;
        }
      }
      return false;
    };

    LoopStageData data;
    data.entry = entry;
    data.observed_bytes = State::ObservedBytes(desc, prog);
    data.outputs = s.Observed(st, prog);
    for (std::size_t i = 0; i < desc.inputs.size(); ++i) {
      const auto input_port = desc.inputs[i];
      if (!input_port || !s.parts.request.ports[*input_port].persistent) continue;
      const CopyOp copy{prog.inputs()[i].device_address,
                        {s.PortBase(*input_port), prog.inputs()[i].bytes}};
      data.all_persistent_in.push_back(copy);
      if (!prog.inputs()[i].invariant && !in_place_resident(i)) {
        data.warm_persistent_in.push_back(copy);
      }
    }
    for (std::size_t j = 0; j < desc.outputs.size(); ++j) {
      if (!desc.outputs[j]) continue;
      const auto port_id = *desc.outputs[j];
      bool aliases_in_place = false;
      for (std::size_t i = 0; i < desc.inputs.size(); ++i) {
        if (desc.inputs[i] == port_id &&
            prog.outputs()[j].device_address == prog.inputs()[i].device_address &&
            prog.outputs()[j].bytes == prog.inputs()[i].bytes &&
            (prog.inputs()[i].invariant || in_place_resident(i))) {
          aliases_in_place = true;
          break;
        }
      }
      const CopyOp copy{s.PortBase(port_id),
                        {prog.outputs()[j].device_address, prog.outputs()[j].bytes}};
      if (aliases_in_place) {
        data.final_writebacks.push_back(copy);
      } else {
        data.writebacks.push_back(copy);
      }
    }
    stage_cache[st] = std::move(data);
    return &*stage_cache[st];
  };

  const auto flush_copies = [&](const std::vector<CopyOp>& copies, const char* label) -> Status {
    if (copies.empty()) return {};
    s.flight.Retain(hold);
    const auto flushed = node_.Job(
        loop_closure,
        [hold, copies](providers::NativeStream native) -> scheduler::JobResult {
          for (const auto& [dst, src_bytes] : copies) {
            if (!providers::CopyAsync(native, Pointer(dst), Pointer(src_bytes.first),
                                      src_bytes.second, providers::CopyKind::kDeviceToDevice)
                     .ok()) {
              return scheduler::JobResult::kUnknown;
            }
          }
          return scheduler::JobResult::kQueued;
        },
        label, stream());
    if (!flushed) {
      s.unproven.Mark();
      return Error(flushed.error());
    }
    s.flight.ReleaseRetired();
    return {};
  };

  auto init_stage_data = ensure_stage(initial_loop_stage);
  if (!init_stage_data) return Error(init_stage_data.error());
  std::size_t current_stage = initial_loop_stage;
  LoopStageData* cur = *init_stage_data;
  bool stage_populated = (last_initial_entry == cur->entry);
  bool dirty_in_place = false;

  std::vector<LoopPortUpdate> next_ports;
  for (;;) {
    next_ports.clear();
    std::size_t next_stage = current_stage;
    const std::span<const std::byte> observed(s.output,
                                              static_cast<std::size_t>(cur->observed_bytes));
    if (!on_step(current_stage, observed, next_ports, next_stage)) break;
    if (should_continue && !should_continue()) return Error("cancelled");

    auto next_stage_data = ensure_stage(next_stage);
    if (!next_stage_data) return Error(next_stage_data.error());
    LoopStageData* next = *next_stage_data;
    const bool switched = (next_stage != current_stage);

    if (switched) {
      if (dirty_in_place) {
        if (auto ok = flush_copies(cur->final_writebacks, "image loop stage-switch writeback"); !ok)
          return ok;
        dirty_in_place = false;
      }
      if (s.stage_weights[next_stage] != s.stage_weights[current_stage]) {
        auto next_closure = closure_for_stage(next_stage);
        if (!next_closure) return Error(next_closure.error());
        auto refreshed = node_.RefreshRequest(stream(), *next_closure);
        if (!refreshed) {
          s.unproven.Mark();
          s.flight.Retain(hold);
          return refreshed;
        }
        loop_closure = std::move(*next_closure);
      }
    }

    // Stage updated non-persistent ports directly into `s.input` in slot order.
    // Preserve any directly-staged initial bytes before overwriting `s.input`.
    if (s.initials_staged) {
      std::uint64_t at = 0;
      for (auto& port : s.parts.request.ports) {
        if (port.initial.empty()) continue;
        std::memcpy(port.initial.data(), s.input + at, port.initial.size());
        at += Round(port.initial.size(), 256);
      }
      s.initials_staged = false;
    }
    const auto& next_desc = s.parts.stages[next_stage];
    const auto& next_program = *next->entry->planned->program;
    en::Copies step_inputs;
    std::uint64_t cursor = 0;
    for (std::size_t i = 0; i < next_program.inputs().size(); ++i) {
      const auto input_port = next_desc.inputs[i];
      if (!input_port) continue;
      if (s.parts.request.ports[*input_port].persistent) continue;
      const auto& slot = next_program.inputs()[i];
      const auto it = std::ranges::find(next_ports, *input_port, &LoopPortUpdate::port);
      if (it == next_ports.end() || it->bytes.size() != slot.bytes)
        return Error("loop step missing or mismatched non-persistent port update");
      if (cursor > s.input_bytes || slot.bytes > s.input_bytes - cursor)
        return Error("loop step input exceeds staging bytes");
      std::memcpy(s.input + cursor, it->bytes.data(), it->bytes.size());
      step_inputs.push_back({slot.device_address, slot.bytes, cursor});
      cursor += Round(slot.bytes, 256);
    }

    const bool use_loop_graph = !switched && stage_populated;
    const bool warm = next_program.warm() && use_loop_graph;
    const bool capture = use_loop_graph && next->entry->runs[2].CaptureDue(s.model->parts.graphs) &&
                         s.plans.ChargeGraph(*next->entry, 2);
    const auto& p_in = use_loop_graph ? next->warm_persistent_in : next->all_persistent_in;
    s.flight.Retain(hold);
    auto queued = std::make_shared<en::StepQueued>();
    auto job = [hold, loop_entry = next->entry, inputs = std::move(step_inputs),
                outputs = next->outputs, persistent_in = p_in, writebacks = next->writebacks,
                use_loop_graph, capture, warm,
                queued](providers::NativeStream native) -> scheduler::JobResult {
      auto& live = *hold;
      const auto& actual = *loop_entry->planned->program;
      const auto copy_persistent = [&](providers::NativeStream stream) {
        return std::ranges::all_of(persistent_in, [&](const auto& copy) {
          return providers::CopyAsync(stream, Pointer(copy.first), Pointer(copy.second.first),
                                      copy.second.second, providers::CopyKind::kDeviceToDevice)
              .ok();
        });
      };
      if (use_loop_graph) {
        *queued = live.programs.runs().Queue(loop_entry->runs[2], inputs, copy_persistent, actual,
                                             outputs, capture, live.stats, native, warm);
      } else {
        std::remove_cvref_t<decltype(loop_entry->runs[2])> eager{};
        *queued = live.programs.runs().Queue(eager, inputs, copy_persistent, actual, outputs, false,
                                             live.stats, native, false);
      }
      if (!queued->result) return scheduler::JobResult::kUnknown;
      for (const auto& [dst, src_bytes] : writebacks) {
        if (!providers::CopyAsync(native, Pointer(dst), Pointer(src_bytes.first), src_bytes.second,
                                  providers::CopyKind::kDeviceToDevice)
                 .ok()) {
          queued->result =
              std::unexpected(kn::StepFailure{kn::StepError::kUnknown, "loop port writeback"});
          return scheduler::JobResult::kUnknown;
        }
      }
      return scheduler::JobResult::kQueued;
    };
    const auto ran = node_.Job(loop_closure, std::move(job), "image typed loop step", stream());
    if (!ran || !queued->result || s.programs.launch()->faulted()) {
      s.unproven.Mark();
      return Error([&]() -> std::string {
        if (!ran) return ran.error();
        return !queued->result ? queued->result.error().detail : "image loop launch faulted";
      }());
    }
    s.flight.ReleaseRetired();
    en::Count(s.stats, queued->path);
    current_stage = next_stage;
    cur = next;
    stage_populated = true;
    dirty_in_place = !cur->final_writebacks.empty();
  }

  if (dirty_in_place) {
    if (auto ok = flush_copies(cur->final_writebacks, "image loop final writeback"); !ok) return ok;
  }

  auto ended = settle();
  if (!ended) {
    s.unproven.Mark();
    return ended;
  }
  s.generation_complete = true;
  return {};
}

std::expected<std::vector<std::pair<std::uint64_t, format::Encoding>>, std::string>
StagedExecution::StageObservedOutputs(std::size_t stage) const {
  if (!state_ || !state_->setup || stage >= state_->parts.stages.size())
    return Error("staged observed output query out of range");
  const auto& desc = state_->parts.stages[stage];
  const auto& graph = desc.graph->graph();
  const auto outputs = graph.outputs();
  std::vector<std::pair<std::uint64_t, format::Encoding>> out;
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    if (desc.observe_all) {
      if (i < desc.outputs.size() && desc.outputs[i].has_value()) continue;
    } else if (i != desc.observation) {
      continue;
    }
    const auto& tensor = graph.tensor(outputs[i]);
    const auto bytes = Bytes(tensor.format);
    if (!bytes) return Error(bytes.error());
    out.emplace_back(*bytes, tensor.format.encoding);
  }
  return out;
}

std::expected<HiddenPort, std::string> StagedExecution::ExternalPort(std::uint32_t port) const {
  if (!state_ || !state_->setup || state_->released || port >= state_->ports.size() ||
      port >= state_->parts.request.ports.size() || !state_->parts.request.ports[port].external)
    return Error("no external port of the installed geometry");
  const auto bytes = Bytes(state_->parts.request.ports[port].format);
  if (!bytes) return Error(bytes.error());
  return HiddenPort{.address = state_->ports[port]->base, .bytes = *bytes, .owner = index_};
}

Status StagedExecution::Abandon() {
  if (!state_ || state_->unproven.active() || state_->flight.held() || state_->released)
    return Error("image abandon requires an idle, known generation");
  // Only the position: what the stopped generation wrote is overwritten by
  // the next one's stages, from its initial ports on.
  if (!state_->generation_complete) state_->next = 0;
  return {};
}

std::uint64_t StagedExecution::activations_needed() const {
  std::uint64_t out = state_ ? state_->activation_bytes : 0;
  for (const auto& c : cached_states_) out = std::max(out, c->activation_bytes);
  return out;
}
std::uint64_t StagedExecution::pool_needed() const {
  std::uint64_t out = state_ ? state_->pool_bytes : 0;
  for (const auto& c : cached_states_) out = std::max(out, c->pool_bytes);
  return out;
}
std::uint64_t StagedExecution::host_input_bytes() const {
  std::uint64_t out = state_ ? state_->input_bytes + state_->output_bytes : 0;
  for (const auto& c : cached_states_) out += c->input_bytes + c->output_bytes;
  return out;
}
std::uint64_t StagedExecution::startup_host_bytes() const {
  const auto payment = state_ ? state_->model->parts.construction : nullptr;
  return payment ? payment->capacity() + en::ExecutionMetadataAllowance::OverheadBytes() : 0;
}
std::uint64_t StagedExecution::plan_floor_bytes() const {
  std::uint64_t out = state_ ? state_->plan_floor : 0;
  for (const auto& c : cached_states_) out += c->plan_floor;
  return out;
}
std::uint64_t StagedExecution::host_plan_floor_bytes() const {
  std::uint64_t out = state_ ? state_->host_plan_floor : 0;
  for (const auto& c : cached_states_) out += c->host_plan_floor;
  return out;
}
std::uint64_t StagedExecution::device_plan_floor_bytes() const {
  std::uint64_t out = state_ ? state_->device_plan_floor : 0;
  for (const auto& c : cached_states_) out += c->device_plan_floor;
  return out;
}
namespace {
// Bit 56 stays below VisionLlm's kHalfMask (bits 59..61) and kTypedCandidate (bit 63).
constexpr std::uint64_t kCachedGeometryReclaimBit = std::uint64_t{1} << 56U;
constexpr std::uint64_t kCachedGeometryAddrMask = kCachedGeometryReclaimBit - 1;
}  // namespace

void StagedExecution::ReclaimCandidates(std::uint32_t owner, bool running,
                                        std::vector<memory::ReclaimCandidate>& out) {
  if (state_ && !state_->unproven.active() && !state_->flight.held() && !state_->released)
    state_->plans.Collect(owner, running, out);
  for (const auto& c : cached_states_) {
    if (!c || c->unproven.active() || c->flight.held() || c->released) continue;
    c->plans.Collect(owner, false, out);
    const std::uint64_t bytes = c->memory.mapped_bytes() + c->memory.pinned_bytes();
    if (bytes > 0) {
      memory::ReclaimCandidate candidate;
      candidate.kind = memory::ReclaimKind::kPlan;
      candidate.owner = owner;
      candidate.id = kCachedGeometryReclaimBit |
                     (static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(c.get())) &
                      kCachedGeometryAddrMask);
      candidate.bytes = bytes;
      candidate.running = false;
      candidate.in_device_domain = true;
      out.push_back(candidate);
    }
  }
}
std::uint64_t StagedExecution::Reclaim(memory::ReclaimKind kind, std::uint64_t id) {
  if (state_ && !state_->unproven.active() && !state_->flight.held() && !state_->released) {
    if (const auto freed = state_->plans.Reclaim(kind, id); freed != 0) return freed;
  }
  if (kind == memory::ReclaimKind::kPlan && (id & kCachedGeometryReclaimBit) != 0) {
    const std::uint64_t target = id & kCachedGeometryAddrMask;
    for (auto it = cached_states_.begin(); it != cached_states_.end(); ++it) {
      auto& c = *it;
      if (!c || (static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(c.get())) &
                 kCachedGeometryAddrMask) != target)
        continue;
      if (c->unproven.active() || c->flight.held() || c->released) return 0;
      const std::uint64_t bytes = c->memory.mapped_bytes() + c->memory.pinned_bytes();
      c->plans.Clear();
      if (auto retired = c->memory.Retire(); !retired) {
        c->unproven.Mark();
        c->flight.Retain(c);
        return 0;
      }
      c->released = true;
      cached_states_.erase(it);
      return bytes;
    }
    return 0;
  }
  for (const auto& c : cached_states_) {
    if (c && !c->unproven.active() && !c->flight.held() && !c->released) {
      if (const auto freed = c->plans.Reclaim(kind, id); freed != 0) return freed;
    }
  }
  return 0;
}
std::vector<catalog::ExtentId> StagedExecution::weights() const {
  std::vector<catalog::ExtentId> result;
  if (state_)
    for (const auto& ids : state_->stage_weights)
      result.insert(result.end(), ids.begin(), ids.end());
  Unique(result);
  return result;
}
std::vector<catalog::ExtentId> StagedExecution::state() {
  // Typed carries are pinned runtime buffers, not spillable conversation state.
  return {};
}
const catalog::Closure& StagedExecution::everything() const {
  base::Check(state_ != nullptr, "image before setup");
  return state_->all;
}
const catalog::Closure& StagedExecution::fence_closure() const {
  base::Check(state_ != nullptr, "image before setup");
  return state_->fence;
}
std::vector<catalog::ExtentId> StagedExecution::managed_extents() const {
  // Pinned ports/staging are released by RunnerMemory after the node fence;
  // only pageable source extents participate in scheduler eviction.
  std::vector<catalog::ExtentId> result;
  if (state_)
    for (const auto& source : state_->model->parts.weights) {
      if (!source.weights) continue;
      const auto& ids = source.weights->extents();
      result.insert(result.end(), ids.begin(), ids.end());
    }
  Unique(result);
  return result;
}
std::uint64_t StagedExecution::weight_read_bytes() const {
  return weights().size() * en::kPagedExtent;
}
Status StagedExecution::CheckPlaces() {
  if (!state_ || !state_->bound) return Error("image places before bind");
  en::PlaceCheck check;
  if (auto r = node_.WithScheduler(
          [&]() -> Status {
            for (const auto& source : state_->model->parts.weights)
              source.weights->CheckPlaces(node_.scheduler(), check);
            return {};
          },
          "checking the image's places");
      !r) {
    return r;
  }
  if (check.moved) return Error("image retained weight place differs");
  return {};
}
void StagedExecution::DropPlans() {
  if (state_ && !state_->unproven.active() && !state_->flight.held()) state_->plans.Clear();
  for (const auto& c : cached_states_)
    if (c && !c->unproven.active() && !c->flight.held()) c->plans.Clear();
}
std::string StagedExecution::plan_report() const {
  if (!state_ || !state_->setup) return {};
  return kernels::FormatPlanCoverageReport(state_->stage_envelopes.size(), state_->plan_coverage);
}
GraphStats StagedExecution::graph_stats() const {
  if (!state_) return {};
  return state_->stats;
}
void StagedExecution::SetPlanReportSink(kernels::PlanRecordSink sink) {
  plan_report_sink_ = std::move(sink);
}
void StagedExecution::ReportPlans(const kernels::PlanRecordSink& sink) const {
  if (!sink) return;
  const auto emit = [&](const State& state) {
    state.plans.ForEach(
        [&](const State::Plans::Entry& entry) { State::EmitPlanReport(entry, sink); });
  };
  if (state_) emit(*state_);
  for (const auto& c : cached_states_) emit(*c);
  for (const auto& pending : transitions_) emit(*pending);
}
std::string StagedExecution::extra() const {
  return state_
             ? std::format(R"({{"engine":"component","architecture":"{}","completed_stages":{}}})",
                           state_->model->parts.architecture, state_->next)
             : "{}";
}
Status StagedExecution::Release() {
  if (!drained_) return Error("staged release requires node-authenticated stream drain");
  if (release_failed_)
    return Error("staged physical retirement failed; its owner remains retained");
  if (!state_ || state_->released) {
    RetireRoot();
    return {};
  }
  std::vector<std::string> problems;
  auto model = state_->model;
  const auto release = [&](State& s) {
    if (s.released) return;
    s.released = true;
    s.transition_holds.clear();
    s.plans.Clear();
    s.memory.ReleaseMappings(problems);
  };
  release(*state_);
  for (auto& cached : cached_states_) release(*cached);
  cached_states_.clear();
  for (auto& pending : transitions_) release(*pending);
  transitions_.clear();
  model->programs.ReleaseAfterDrain();
  if (!model->released) {
    model->released = true;
    if (model->prepared && model->parts.retire) model->parts.retire();
    model->memory.ReleaseMappings(problems);
    for (auto& weights : model->parts.weights) {
      if (!weights.weights) continue;
      if (auto r = weights.weights->Release(node_.memory()); !r) problems.push_back(r.error());
    }
  }
  auto result = en::support::Joined(problems);
  if (result)
    RetireRoot();
  else
    release_failed_ = true;
  return result;
}

}  // namespace llmp::engine
