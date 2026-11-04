// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "runtime/engine_pipeline.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <format>
#include <map>
#include <utility>

#include "base/check.h"
#include "base/sha256.h"
#include "format/tensor_format.h"
#include "ir/graph.h"

namespace llmp::runtime {
namespace {

std::unexpected<std::string> Error(std::string what) { return std::unexpected(std::move(what)); }

// A typed candidate's ID: the staged executor's handle with this bit set
// (the token stage's handles never carry it; one that would is not offered).
constexpr std::uint64_t kTypedCandidate = std::uint64_t{1} << 63U;

void Unique(std::vector<catalog::ExtentId>& ids) {
  std::ranges::sort(ids);
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
}
void Append(std::vector<catalog::ExtentId>& ids, const catalog::Closure& closure) {
  for (const auto& [extent, generation] : closure.extents) ids.push_back(extent);
}

std::uint32_t ExportedRows(const PipelineInput& input) {
  if (input.rows.empty()) return static_cast<std::uint32_t>(input.tokens.size());
  std::uint64_t rows = 0;
  for (const auto& span : input.rows) rows += span.rows;
  return rows > UINT32_MAX ? 0 : static_cast<std::uint32_t>(rows);
}

// Sorted, disjoint, nonempty and within the prompt.
bool RowsWithin(const PipelineInput& input) {
  std::uint64_t next = 0;
  for (const auto& span : input.rows) {
    if (span.rows == 0 || span.first < next ||
        std::uint64_t{span.first} + span.rows > input.tokens.size())
      return false;
    next = std::uint64_t{span.first} + span.rows;
  }
  return true;
}

}  // namespace

namespace {

std::uint64_t Rounded(std::uint64_t bytes) { return (bytes + 255) / 256 * 256; }

std::expected<std::uint64_t, std::string> DenseBytes(const format::TensorFormat& f) {
  const auto parts = format::PartsOf(f);
  if (!parts || parts->size() != 1 || f.layout != format::Layout::kDense)
    return Error("a typed port needs a complete dense format");
  return (*parts)[0].bytes;
}

// A batch geometry's retained graphs, their weights' names, its layout and
// identity: what a later batch of the same layout runs again (only its
// request is new).
struct TypedGeometryOwner {
  std::shared_ptr<const PipelineTypedSource> source;
  std::vector<std::shared_ptr<const components::SpatialGraph>> graphs;
  std::vector<std::map<ir::WeightRef, std::string>> names;
  base::Sha256Digest layout{}, identity{};
};

base::Sha256Digest TypedLayout(std::span<const PipelineOwner> owners,
                               const PipelineTypedSource& source) {
  base::Sha256 layout;
  layout.Update("llmp-pipeline-typed-layout-v1");
  layout.Update(std::as_bytes(std::span(source.identity)));
  for (const auto& owner : owners) layout.Update(std::as_bytes(std::span(&owner.rows, 1)));
  return layout.Finish();
}

// The first stage's primary input of an owner of `rows` rows.
components::SpatialShape FirstShape(const PipelineTypedSource& source, std::uint32_t rows) {
  switch (source.first.kind) {
    case spec::PipelineEdgeKind::kTap:
      return {1, rows, source.first.width, 1};
    case spec::PipelineEdgeKind::kTokens:
      return {1, rows, 1, 1};
    default:
      return {1, rows, source.stages.front().stages.front().stream.width, 1};
  }
}

// Every typed stage compiled over the batch's owners.
std::expected<std::shared_ptr<TypedGeometryOwner>, std::string> TypedGraphs(
    const std::shared_ptr<const PipelineTypedSource>& source,
    std::span<const PipelineOwner> owners) {
  if (owners.empty() || owners.size() > components::kMaxSpatialOwners || source->stages.empty() ||
      source->tables.size() != source->stages.size() ||
      (!source->weights.empty() && source->weights.size() != source->stages.size()))
    return Error("a typed batch takes 1 to a typed graph's owners");
  auto held = std::make_shared<TypedGeometryOwner>();
  held->source = source;
  held->layout = TypedLayout(owners, *source);
  const auto n = owners.size();
  for (std::size_t t = 0; t < source->stages.size(); ++t) {
    const auto& stage = source->stages[t];
    std::vector<components::SpatialOwner> shapes;
    for (std::size_t i = 0; i < n; ++i) {
      if (owners[i].rows == 0) return Error("a typed owner takes no rows");
      shapes.push_back(
          {static_cast<std::uint8_t>(i),
           t == 0 ? FirstShape(*source, owners[i].rows) : held->graphs[t - 1]->outputs()[i].shape});
    }
    const bool tap = t == 0 && source->first.kind == spec::PipelineEdgeKind::kTap;
    const auto encoding = t == 0 && source->first.kind == spec::PipelineEdgeKind::kTokens
                              ? format::Encoding::kI32
                              : format::Encoding::kF32;
    const std::array<std::span<const components::BoundTensor>, 1> tables{source->tables[t]};
    auto graph =
        components::BuildSpatialStep(stage, tables, shapes, {source->charge, source->release},
                                     {.links = stage.stages.front().links,
                                      .reference_buffers = false,
                                      .input_encoding = encoding,
                                      .exports = stage.stages.front().exports,
                                      .sink_layouts = source->sink_layouts,
                                      .stage = static_cast<std::uint16_t>(t),
                                      .token_rows = tap});
    if (!graph) return Error(std::format("typed stage {}: {}", t, graph.error()));
    if (graph->outputs().size() != n || graph->graph().inputs().size() != n)
      return Error(std::format("typed stage {} takes one input and makes one output an owner", t));
    for (std::size_t i = 0; i < n; ++i)
      if (graph->outputs()[i].owner != static_cast<std::uint8_t>(i) ||
          graph->inputs()[i].owner != static_cast<std::uint8_t>(i))
        return Error(std::format("typed stage {}'s ports are not in owner order", t));
    auto& names = held->names.emplace_back();
    for (const auto& weight : graph->weights()) {
      if (weight.parts.size() != 1 || weight.parts[0].second != format::PartRole::kData)
        return Error("a typed stage's weight is not one complete data part");
      names.emplace(weight.ref, weight.parts[0].first);
    }
    held->graphs.push_back(std::make_shared<const components::SpatialGraph>(std::move(*graph)));
  }
  base::Sha256 identity;
  identity.Update(std::as_bytes(std::span(source->identity)));
  for (const auto& graph : held->graphs) identity.Update(base::ToHex(graph->graph().Digest()));
  held->identity = identity.Finish();
  return held;
}

// The request a batch of these owners runs over `held`'s graphs: its ports
// (the first stage's inputs 0..n-1, then each later stage's inputs, which
// its predecessor's outputs carry), the whole sequence and its finish.
std::expected<engine::StagedRequest, std::string> TypedRequest(
    const std::shared_ptr<TypedGeometryOwner>& held, std::span<const PipelineOwner> owners,
    EnginePipelineTyped::Results results) {
  const auto& source = *held->source;
  const auto n = owners.size();
  if (n == 0 || held->graphs.empty() || held->graphs.front()->graph().inputs().size() != n ||
      TypedLayout(owners, source) != held->layout)
    return Error("a typed request's owners differ from its graphs");
  engine::StagedRequest request;
  for (std::size_t t = 0; t < held->graphs.size(); ++t) {
    const auto& graph = held->graphs[t]->graph();
    for (std::size_t i = 0; i < n; ++i) {
      engine::StagedPort port{.format = graph.tensor(graph.inputs()[i]).format,
                              .owner = static_cast<std::uint8_t>(i),
                              .initial = {},
                              .external = false};
      if (t == 0) {
        port.external = source.first.kind == spec::PipelineEdgeKind::kTap;
        if (!port.external) {
          auto bytes = DenseBytes(port.format);
          if (!bytes) return Error(bytes.error());
          if (owners[i].staged.size() != *bytes)
            return Error("a request's staged typed input differs from its port");
          port.initial.assign(owners[i].staged.begin(), owners[i].staged.end());
        }
      }
      request.ports.push_back(std::move(port));
    }
    request.sequence.push_back({static_cast<std::uint32_t>(t), 0});
  }
  request.keep = held;
  request.identity = held->identity;
  request.layout = held->layout;
  request.first_output = static_cast<std::uint32_t>(held->graphs.size() - 1);
  request.whole = true;
  // Owner i's output of the last stage, at its 256-byte offset in output
  // order (StagedProgram::observe_all copies program.outputs() in order;
  // every bound program's outputs are the graph's, in its order:
  // StagedExecution's port check refuses any other), F32 values and shape.
  request.finish =
      [held, results](std::span<const std::byte> bytes) -> std::expected<std::string, std::string> {
    const auto& graph = *held->graphs.back();
    const auto outputs = graph.graph().outputs();
    if (!results || results->size() != outputs.size())
      return Error("the typed results differ from the batch");
    std::uint64_t at = 0;
    base::Sha256 digest;
    for (std::size_t i = 0; i < outputs.size(); ++i) {
      const auto& tensor = graph.graph().tensor(outputs[i]);
      auto size = DenseBytes(tensor.format);
      if (!size || tensor.format.encoding != format::Encoding::kF32 || at + *size > bytes.size())
        return Error("a typed output is not complete F32");
      auto& result = (*results)[i];
      result.values.resize(*size / sizeof(float));
      std::memcpy(result.values.data(), bytes.data() + at, *size);
      result.shape = graph.outputs()[i].shape;
      digest.Update(bytes.subspan(at, *size));
      at += Rounded(*size);
    }
    return base::ToHex(digest.Finish());
  };
  return request;
}

std::expected<engine::StagedGeometry, std::string> TypedGeometry(
    const std::shared_ptr<TypedGeometryOwner>& held, std::span<const PipelineOwner> owners,
    EnginePipelineTyped::Results results) {
  const auto& source = *held->source;
  const auto n = owners.size();
  const auto last = held->graphs.size() - 1;
  engine::StagedGeometry out;
  out.keep = held;
  out.identity = held->identity;
  for (std::size_t t = 0; t < held->graphs.size(); ++t) {
    engine::StagedProgram program;
    program.graph = held->graphs[t];
    program.weights = source.weights.empty() ? static_cast<std::uint16_t>(t) : source.weights[t];
    for (std::size_t i = 0; i < n; ++i) {
      program.inputs.push_back(static_cast<std::uint32_t>(t * n + i));
      program.outputs.push_back(t == last ? std::nullopt
                                          : std::optional<std::uint32_t>((t + 1) * n + i));
    }
    program.observe_all = t == last;
    program.addresses.weight = [held, t](const ir::WeightRef& ref, format::PartRole part) {
      const auto& names = held->names[t];
      const auto at = names.find(ref);
      return part == format::PartRole::kData && at != names.end()
                 ? held->source->address(t, at->second)
                 : std::uint64_t{0};
    };
    program.addresses.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256; };
    out.stages.push_back(std::move(program));
  }
  auto request = TypedRequest(held, owners, std::move(results));
  if (!request) return Error(request.error());
  out.request = std::move(*request);
  return out;
}

}  // namespace

void BindPipelineTyped(std::shared_ptr<const PipelineTypedSource> source,
                       EnginePipelineTyped& out) {
  // The last geometry's graphs, so a batch of its layout compiles nothing:
  // only its request (ports, staged bytes, finish) is made again.
  struct Last {
    std::shared_ptr<TypedGeometryOwner> held;
  };
  auto last = std::make_shared<Last>();
  out.batch_layout = [source](std::span<const PipelineOwner> owners) {
    return TypedLayout(owners, *source);
  };
  out.batch_geometry = [source, last](std::span<const PipelineOwner> owners,
                                      EnginePipelineTyped::Results results)
      -> std::expected<engine::StagedGeometry, std::string> {
    auto held = TypedGraphs(source, owners);
    if (!held) return Error(held.error());
    auto geometry = TypedGeometry(*held, owners, std::move(results));
    if (geometry) last->held = *held;
    return geometry;
  };
  out.batch_request = [source, last](std::span<const PipelineOwner> owners,
                                     EnginePipelineTyped::Results results)
      -> std::expected<engine::StagedRequest, std::string> {
    if (last->held && last->held->layout == TypedLayout(owners, *source))
      return TypedRequest(last->held, owners, std::move(results));
    auto held = TypedGraphs(source, owners);
    if (!held) return Error(held.error());
    return TypedRequest(*held, owners, std::move(results));
  };
}

namespace {

// Prompt sessions run to completion: each one's other units (its reuse)
// alone, its chunks joined with the compatible chunks of its peers in
// prompt waves (PromptSession::CanJoin: plain chunks with plain, hidden with
// hidden). Every session is left done or failed; none is finished.
Status RunPrompts(Llm& token, std::span<const std::unique_ptr<Llm::PromptSession>> prompts,
                  const std::function<bool()>& go_on) {
  std::vector<PrefillGoOn> callbacks(prompts.size());
  if (go_on)
    for (auto& callback : callbacks) callback = [&go_on](std::uint32_t) { return go_on(); };
  // A wave holds at most what the model joins in one prefill step; the rest
  // run in the waves after it (still joined, never one at a time).
  const std::size_t capacity = std::max<std::size_t>(token.prefill_wave_capacity(), 1);
  std::vector<Llm::PromptSession*> pending(prompts.size());
  while (true) {
    std::optional<std::size_t> first;
    for (std::size_t i = 0; i < prompts.size(); ++i) {
      pending[i] = prompts[i]->done() ? nullptr : prompts[i].get();
      if (pending[i] != nullptr && !first) first = i;
    }
    if (!first) return {};
    // The model's own wave choice: the first pending prompt, or a peer's
    // reuse unit to settle first so that its chunk can join.
    const auto ready = Llm::PromptSession::SelectForWave(false, first, pending);
    if (!ready || *ready >= prompts.size() || pending[*ready] == nullptr)
      return Error("no prompt unit is ready");
    auto& anchor = *pending[*ready];
    auto unit = anchor.NextUnit();
    if (!unit) return Error(unit.error());
    if (unit->phase != Llm::PromptSession::Phase::kChunk) {
      if (auto advanced = anchor.Advance(callbacks[*ready]); !advanced) return advanced;
      continue;
    }
    // Its wave: chunk units that join every member already in it.
    std::vector<Llm::PromptSession*> active{&anchor};
    std::vector<PrefillGoOn> active_go_on{callbacks[*ready]};
    for (std::size_t i = 0; i < prompts.size() && active.size() < capacity; ++i) {
      auto* peer = pending[i];
      if (peer == nullptr || peer == &anchor) continue;
      auto next = peer->NextUnit();
      if (!next || next->phase != Llm::PromptSession::Phase::kChunk) continue;
      if (std::ranges::all_of(active, [&](const auto* member) { return member->CanJoin(*peer); })) {
        active.push_back(peer);
        active_go_on.push_back(callbacks[i]);
      }
    }
    if (go_on && !go_on()) return Error("cancelled");
    if (auto ran = token.RunPromptWave(active, active_go_on); !ran) return ran;
    for (const auto* prompt : active)
      if (const auto& unit_result = prompt->last_unit_result(); !unit_result) return unit_result;
  }
}

// Every session finished (a pending one cancelled first); the first failure.
Status FinishPrompts(std::span<std::unique_ptr<Llm::PromptSession>> prompts, Status result) {
  for (auto& prompt : prompts) {
    if (!prompt) continue;
    if (!prompt->done()) prompt->Cancel();
    if (auto finished = prompt->Finish(); !finished && result) result = finished;
    prompt.reset();
  }
  return result;
}

}  // namespace

HiddenExportRun EngineHiddenExport() {
  return [](Llm& token, const spec::PipelineEdge& edge, std::span<const HiddenExport> requests,
            const std::function<bool()>& go_on) -> Status {
    // The engine exports the final norm's rows (I2) and no other tap.
    if (edge.kind != spec::PipelineEdgeKind::kTap || edge.point != spec::TapPoint::kPostFinalNorm)
      return Error(
          std::format("tap {}: the hidden export publishes post-final-norm rows only", edge.tap));
    const std::uint64_t row = token.runner().hidden_row_bytes();
    if (row == 0 || row != edge.width * sizeof(float))
      return Error(std::format("tap {}: the token stage's hidden rows are {} bytes, the edge's {}",
                               edge.tap, row, edge.width * sizeof(float)));
    std::vector<std::unique_ptr<Llm::PromptSession>> prompts;
    for (const auto& request : requests) {
      if (request.branch == nullptr)
        return FinishPrompts(prompts, Error("a request has no branch"));
      auto begun = request.branch->BeginHiddenPrompt(request.tokens, request.rows, request.port);
      if (!begun) return FinishPrompts(prompts, Error(begun.error()));
      prompts.push_back(std::move(*begun));
    }
    if (auto ran = RunPrompts(token, prompts, go_on); !ran) return FinishPrompts(prompts, ran);
    // The ports hold every row once each session completed; each published
    // exactly its port's rows.
    for (std::size_t i = 0; i < prompts.size(); ++i)
      if (!prompts[i]->hidden() || prompts[i]->published_rows() * row != requests[i].port.bytes)
        return FinishPrompts(prompts,
                             Error("a hidden prompt published other rows than its port's"));
    return FinishPrompts(prompts, {});
  };
}

EnginePipeline::EnginePipeline(engine::PagedNode& node, const config::ModelEntry& entry,
                               const ModelSettings& settings, int index, EnginePipelineBuild build)
    : node_(node), index_(index), build_(std::move(build)) {
  name_ = entry.name;
  settings_ = settings;
}

EnginePipeline::~EnginePipeline() = default;

engine::PagedModel& EnginePipeline::paged() {
  if (token_) return token_->paged();
  base::Check(static_cast<bool>(typed_), "pipeline before setup");
  return *typed_;
}

bool EnginePipeline::has_paged() const {
  return token_ ? token_->has_paged() : (typed_ && typed_->has_state());
}

Status EnginePipeline::Setup() {
  if (bound_ || !build_) return Error("pipeline setup order or source differs");
  // A retry after a failed attempt builds both halves again; the failed
  // attempt's node-owned halves stay with the node until its teardown.
  if (typed_ || token_) {
    typed_ = {};
    token_.reset();
    stages_ = {};
  }
  auto set = SetupOnce();
  if (!set) {
    // Nothing of a failed attempt serves; the next Setup starts over.
    hidden_ = {};
    layout_ = {};
    request_ = {};
    geometry_ = {};
  }
  return set;
}

Status EnginePipeline::SetupOnce() {
  auto parts = build_();
  if (!parts) return Error(parts.error());
  stages_ = std::move(parts->stages);
  if (stages_.typed.empty() || stages_.edges.size() != stages_.typed.size() ||
      stages_.token.has_value() != static_cast<bool>(parts->token))
    return Error("the pipeline's stage graph and its token stage differ");
  const auto first = stages_.edges.front().kind;
  if (first == spec::PipelineEdgeKind::kCarry ||
      ((first == spec::PipelineEdgeKind::kTap || first == spec::PipelineEdgeKind::kTokens) &&
       !parts->token) ||
      (first == spec::PipelineEdgeKind::kRequest && parts->token))
    return Error("the pipeline's first edge has no producer");
  if (first == spec::PipelineEdgeKind::kTap && !parts->hidden)
    return Error("the pipeline's tap edge has no hidden export");
  token_ = std::move(parts->token);
  hidden_ = std::move(parts->hidden);
  if (token_) {
    // Every request's branch is cleared after its token work: nothing is
    // a conversation to checkpoint.
    token_->set_turn_checkpoints(false);
    if (auto set = token_->Setup(); !set)
      return Error(std::format("the token stage: {}", set.error()));
    // A tap edge's rows are the token stage's hidden rows (its hidden
    // prompt shapes measured at setup), of the edge's width.
    if (const auto& edge = stages_.edges.front(); edge.kind == spec::PipelineEdgeKind::kTap) {
      const auto row = token_->runner().hidden_row_bytes();
      if (row == 0 || row != edge.width * sizeof(float))
        return Error(std::format(
            "the token stage's hidden rows are {} bytes (0: no hidden shape measured), the {} "
            "tap's {}",
            row, edge.tap, edge.width * sizeof(float)));
    }
  }
  if (!parts->typed) return Error("the pipeline has no typed build");
  auto typed = parts->typed(settings_);
  if (!typed) return Error(std::format("the typed stages: {}", typed.error()));
  if (!typed->batch_layout || !typed->batch_request || !typed->batch_geometry)
    return Error("the typed build has no batch geometry");
  for (const auto& source : typed->weights)
    if (!source.weights) return Error("typed source weights are missing");
  layout_ = std::move(typed->batch_layout);
  request_ = std::move(typed->batch_request);
  geometry_ = std::move(typed->batch_geometry);
  auto owner = engine::StagedExecution::Create(node_, index_);
  if (!owner) return Error(owner.error());
  typed_ = std::move(*owner);
  typed_->SetPlanReportSink(plan_report_sink_);
  typed->log = log_;
  return typed_->Setup(static_cast<engine::StagedExecutionParts&&>(*typed));
}

Status EnginePipeline::Register() {
  if (!typed_) return Error("pipeline before setup");
  if (token_)
    if (auto r = token_->Register(); !r) return r;
  return typed_->Register();
}

Status EnginePipeline::Bind() {
  if (!typed_) return Error("pipeline before setup");
  if (token_)
    if (auto r = token_->Bind(); !r) return r;
  if (auto r = typed_->Bind(); !r) return r;
  if (auto r = RefreshClosures(); !r) return r;
  bound_ = true;
  return {};
}

void EnginePipeline::set_log(std::function<void(std::string_view)> log) {
  log_ = std::move(log);
  if (token_) token_->set_log(log_);
  if (typed_) typed_->SetLog(log_);
}

std::uint64_t EnginePipeline::graph_measured_bytes() const {
  return token_ ? token_->graph_measured_bytes() : 0;
}
double EnginePipeline::plan_seconds() const { return token_ ? token_->plan_seconds() : 0; }
double EnginePipeline::demand_seconds() const { return token_ ? token_->demand_seconds() : 0; }
std::uint64_t EnginePipeline::demand_bytes() const { return token_ ? token_->demand_bytes() : 0; }
GraphCounts EnginePipeline::graphs() const { return token_ ? token_->graphs() : GraphCounts{}; }
std::string EnginePipeline::violations() const {
  return token_ ? token_->violations() : std::string{};
}
std::string EnginePipeline::allocation_report() const {
  return token_ ? token_->allocation_report() : std::string{};
}

// The union of both halves' closures: what a load of the pipeline holds,
// and what a request on its stream protects.
Status EnginePipeline::RefreshClosures() {
  std::vector<catalog::ExtentId> all, request;
  Append(all, typed_->everything());
  Append(request, typed_->everything());
  if (token_) {
    Append(all, token_->everything());
    Append(request, token_->request_closure());
  }
  Unique(all);
  Unique(request);
  const auto closures = [&]() -> Status {
    auto whole = node_.catalog().ClosureOfExtents(all);
    auto leased = node_.catalog().ClosureOfExtents(request);
    if (!whole || !leased) return Error("the pipeline's closures are incomplete");
    everything_ = std::move(*whole);
    request_closure_ = std::move(*leased);
    return {};
  };
  if (node_.budget().value() != 0) return node_.Call(closures, "binding the pipeline's closures");
  return closures();
}

std::uint64_t EnginePipeline::activations_needed() const {
  return std::max(token_ ? token_->activations_needed() : 0,
                  typed_ ? typed_->activations_needed() : 0);
}
std::uint64_t EnginePipeline::pool_needed() const {
  return std::max(token_ ? token_->pool_needed() : 0, typed_ ? typed_->pool_needed() : 0);
}
// Each half stages through its own pinned buffers and holds its own plans:
// both at once.
std::uint64_t EnginePipeline::host_input_bytes() const {
  return (token_ ? token_->host_input_bytes() : 0) + (typed_ ? typed_->host_input_bytes() : 0);
}
std::uint64_t EnginePipeline::plan_floor_bytes() const {
  return (token_ ? token_->plan_floor_bytes() : 0) + (typed_ ? typed_->plan_floor_bytes() : 0);
}
std::uint64_t EnginePipeline::startup_host_bytes() const {
  return (token_ ? token_->startup_host_bytes() : 0) + (typed_ ? typed_->startup_host_bytes() : 0);
}
std::string EnginePipeline::plan_report() const {
  std::string out;
  if (token_) out = token_->plan_report();
  if (typed_) {
    const auto typed = typed_->plan_report();
    if (!out.empty() && !typed.empty()) out += "; ";
    out += typed;
  }
  return out;
}
void EnginePipeline::set_plan_report_sink(kernels::PlanRecordSink sink) {
  plan_report_sink_ = std::move(sink);
  if (token_) token_->set_plan_report_sink(plan_report_sink_);
  if (typed_) typed_->SetPlanReportSink(plan_report_sink_);
}
void EnginePipeline::ReportPlans(const kernels::PlanRecordSink& sink) const {
  if (token_) token_->ReportPlans(sink);
  if (typed_) typed_->ReportPlans(sink);
}
std::string EnginePipeline::serial_reason() const {
  return token_ ? token_->serial_reason() : std::string{};
}
std::string EnginePipeline::slots_report() const {
  return token_ ? token_->slots_report() : std::string{};
}

void EnginePipeline::ReclaimCandidates(std::uint32_t owner, bool running,
                                       std::vector<memory::ReclaimCandidate>& out) {
  if (token_) {
    const auto first = out.size();
    token_->ReclaimCandidates(owner, running, out);
    // A token handle that would collide with the typed bit is not offered.
    std::size_t kept = first;
    for (std::size_t i = first; i < out.size(); ++i)
      if ((out[i].id & kTypedCandidate) == 0) out[kept++] = out[i];
    out.resize(kept);
  }
  if (typed_) {
    std::vector<memory::ReclaimCandidate> typed;
    typed_->ReclaimCandidates(owner, running, typed);
    for (auto& candidate : typed) {
      if ((candidate.id & kTypedCandidate) != 0) continue;
      candidate.id |= kTypedCandidate;
      out.push_back(candidate);
    }
  }
}

std::uint64_t EnginePipeline::Reclaim(memory::ReclaimKind kind, std::uint64_t id) {
  if ((id & kTypedCandidate) != 0) return typed_ ? typed_->Reclaim(kind, id & ~kTypedCandidate) : 0;
  return token_ ? token_->Reclaim(kind, id) : 0;
}

std::vector<catalog::ExtentId> EnginePipeline::weights() const {
  std::vector<catalog::ExtentId> out =
      typed_ ? typed_->weights() : std::vector<catalog::ExtentId>{};
  if (token_) {
    const auto token = token_->weights();
    out.insert(out.end(), token.begin(), token.end());
  }
  Unique(out);
  return out;
}
std::vector<catalog::ExtentId> EnginePipeline::state() const {
  return token_ ? token_->state() : std::vector<catalog::ExtentId>{};
}
const catalog::Closure& EnginePipeline::everything() const { return everything_; }
const catalog::Closure& EnginePipeline::request_closure() const { return request_closure_; }
std::uint64_t EnginePipeline::weight_read_bytes() const {
  return (token_ ? token_->weight_read_bytes() : 0) + (typed_ ? typed_->weight_read_bytes() : 0);
}
Status EnginePipeline::AfterLoad() {
  if (token_)
    if (auto r = token_->AfterLoad(); !r) return r;
  return typed_ ? typed_->AfterLoad() : Status{};
}
Status EnginePipeline::CheckPlaces() {
  if (token_)
    if (auto r = token_->CheckPlaces(); !r) return r;
  return typed_ ? typed_->CheckPlaces() : Error("pipeline before setup");
}
void EnginePipeline::DropPlans() {
  if (token_) token_->DropPlans();
  if (typed_) typed_->DropPlans();
}
// After the stream's fence (which both halves acknowledged as roots of it):
// the token stage recovered as an LLM is, the typed plans dropped.
Status EnginePipeline::RecoverInPlace() {
  if (token_)
    if (auto r = token_->RecoverInPlace(); !r) return r;
  if (typed_) typed_->DropPlans();
  return {};
}
std::string EnginePipeline::extra() const {
  return std::format(
      R"({{"pipeline":"{}","batches":{},"requests":{},"joined_typed_owners":{},"token":{},"typed":{}}})",
      spec::PipelineName(stages_.kind), batches_, requests_, joined_typed_,
      token_ ? token_->extra() : std::string("null"), typed_ ? typed_->extra() : std::string("{}"));
}

std::expected<engine::HiddenPort, std::string> EnginePipeline::external_port(
    std::uint32_t owner) const {
  if (!typed_) return Error("pipeline before setup");
  return typed_->ExternalPort(owner);
}

std::size_t EnginePipeline::batch_capacity() const {
  std::size_t capacity = components::kMaxSpatialOwners;
  if (token_) capacity = std::min(capacity, token_->branches());
  return capacity;
}

// The batch's typed geometry: the installed graphs when its layout is
// theirs (only the request replaced), new graphs otherwise. Between
// leases, at a completed boundary of the typed executor.
Status EnginePipeline::InstallBatch(std::span<const PipelineOwner> owners) {
  const auto layout = layout_(owners);
  if (const auto installed = typed_->request_layout(); installed && *installed == layout) {
    auto request = request_(owners, results_);
    if (!request) return Error(request.error());
    return typed_->ReplaceRequest(std::move(*request));
  }
  auto geometry = geometry_(owners, results_);
  if (!geometry) return Error(geometry.error());
  if (auto replaced = typed_->ReplaceGeometry(std::move(*geometry)); !replaced) return replaced;
  return RefreshClosures();
}

Status EnginePipeline::RunTokenStage(std::span<const PipelineInput> inputs,
                                     std::span<std::vector<std::int32_t>> generated,
                                     const std::function<bool()>& go_on) {
  const auto& edge = stages_.edges.front();
  std::vector<Llm::Branch*> branches;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    auto branch = token_->branch(i);
    if (!branch) return Error(branch.error());
    branches.push_back(*branch);
  }
  if (auto selected = token_->SelectBranches(branches); !selected) return selected;
  const auto stream = token_->paged().stream();
  // The whole pipeline's request closure: the token stage's, and the typed
  // executor's ports its jobs write (a tap edge's hidden export).
  if (auto begun = node_.BeginRequest(stream, request_closure_, "a pipeline's token stage"); !begun)
    return begun;
  // Every request's branch keeps nothing past its token work (no retained
  // state): cleared while the request still holds the stream (a cohort of
  // several active slots needs it), then the lease ends.
  const auto settle = [&](Status result) -> Status {
    for (auto* branch : branches)
      if (auto cleared = branch->Clear(); !cleared && result) result = cleared;
    if (node_.InRequest(stream))
      if (auto ended = node_.EndRequest(stream); !ended && result) result = ended;
    return result;
  };
  if (edge.kind == spec::PipelineEdgeKind::kTap) {
    std::vector<HiddenExport> exports;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      auto port = typed_->ExternalPort(static_cast<std::uint32_t>(i));
      if (!port) return settle(Error(port.error()));
      const std::uint64_t needed = std::uint64_t{ExportedRows(inputs[i])} * edge.width * 4;
      if (port->bytes != needed)
        return settle(Error("a request's tap rows differ from its typed port"));
      exports.push_back({.branch = branches[i],
                         .tokens = inputs[i].tokens,
                         .rows = inputs[i].rows,
                         .port = std::move(*port)});
    }
    return settle(hidden_(*token_, edge, exports, go_on));
  }
  // A tokens edge: the prompts' prefill joined in waves, then their
  // generations joined.
  std::vector<std::unique_ptr<Llm::PromptSession>> prompts;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    auto begun = branches[i]->BeginPrompt(inputs[i].tokens, 0, /*fresh=*/true);
    if (!begun) return settle(FinishPrompts(prompts, Error(begun.error())));
    prompts.push_back(std::move(*begun));
  }
  if (auto ran = RunPrompts(*token_, prompts, go_on); !ran)
    return settle(FinishPrompts(prompts, ran));
  std::vector<std::vector<float>> last(prompts.size());
  for (std::size_t i = 0; i < prompts.size(); ++i) last[i] = prompts[i]->last();
  if (auto finished = FinishPrompts(prompts, {}); !finished) return settle(finished);
  std::vector<Generation> outputs(inputs.size());
  std::vector<GenerateOptions> options(inputs.size());
  const auto finish = [](Llm::GenerationSession* session) {
    if (!session) return;
    if (!session->done()) session->Cancel();
    (void)session->Finish();
    delete session;
  };
  std::vector<std::unique_ptr<Llm::GenerationSession, decltype(finish)>> sessions;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    options[i].max_tokens = inputs[i].max_tokens;
    options[i].sampling = inputs[i].sampling;
    options[i].seed = inputs[i].seed;
    auto begun = branches[i]->BeginGeneration(last[i], options[i], outputs[i]);
    if (!begun) {
      sessions.clear();  // finished before their branches are cleared
      return settle(Error(begun.error()));
    }
    sessions.emplace_back(begun->release(), finish);
  }
  while (true) {
    std::vector<Llm::GenerationSession*> active;
    for (auto& session : sessions)
      if (!session->done()) active.push_back(session.get());
    if (active.empty()) break;
    if (go_on && !go_on()) {
      sessions.clear();
      return settle(Error("cancelled"));
    }
    if (auto ran = token_->RunGenerationWave(active); !ran) {
      sessions.clear();
      return settle(ran);
    }
  }
  Status finished;
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    auto* session = sessions[i].release();
    auto result = session->Finish();
    delete session;
    if (!result && finished) finished = result;
    generated[i] = std::move(outputs[i].tokens);
  }
  sessions.clear();
  return settle(finished);
}

std::expected<std::vector<PipelineOutput>, std::string> EnginePipeline::Run(
    std::span<const PipelineInput> inputs, const std::function<bool()>& go_on) {
  if (!typed_ || stages_.edges.empty()) return Error("pipeline before setup");
  if (inputs.empty()) return Error("a pipeline batch needs a request");
  if (inputs.size() > batch_capacity())
    return Error(std::format(
        "a batch of {} requests: the typed graph and token slots hold {} (run it as several)",
        inputs.size(), batch_capacity()));
  if (node_.InRequest(paged().stream()))
    return Error("a pipeline batch opens its own request leases");
  const auto& edge = stages_.edges.front();
  std::vector<PipelineOwner> owners(inputs.size());
  std::vector<std::vector<std::int32_t>> generated(inputs.size());
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto& input = inputs[i];
    switch (edge.kind) {
      case spec::PipelineEdgeKind::kTap:
        if (input.tokens.empty() || !RowsWithin(input) || ExportedRows(input) == 0)
          return Error("a request's prompt or exported rows are empty or out of order");
        owners[i].rows = ExportedRows(input);
        break;
      case spec::PipelineEdgeKind::kTokens:
        if (input.tokens.empty() || input.max_tokens == 0)
          return Error("a speech request needs a prompt and a generation bound");
        break;
      case spec::PipelineEdgeKind::kRequest:
        if (input.input.empty() || input.input_rows == 0)
          return Error("a request edge needs the request's typed input");
        owners[i] = {.rows = input.input_rows, .staged = input.input};
        break;
      case spec::PipelineEdgeKind::kCarry:
        return Error("a pipeline's first edge carries nothing");
    }
  }
  if (edge.kind == spec::PipelineEdgeKind::kTap || edge.kind == spec::PipelineEdgeKind::kRequest)
    if (auto installed = InstallBatch(owners); !installed) return Error(installed.error());
  if (edge.kind != spec::PipelineEdgeKind::kRequest)
    if (auto ran = RunTokenStage(inputs, generated, go_on); !ran) return Error(ran.error());
  if (edge.kind == spec::PipelineEdgeKind::kTokens) {
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      if (generated[i].empty()) return Error("a speech request generated no token");
      owners[i] = {.rows = static_cast<std::uint32_t>(generated[i].size()),
                   .staged = std::as_bytes(std::span(generated[i]))};
    }
    if (auto installed = InstallBatch(owners); !installed) return Error(installed.error());
  }
  results_->assign(inputs.size(), {});
  std::string digest;
  if (auto ran = typed_->Run(digest, go_on); !ran) return Error(ran.error());
  std::vector<PipelineOutput> out = std::move(*results_);
  results_->clear();
  if (out.size() != inputs.size()) return Error("the typed stages returned another batch");
  for (std::size_t i = 0; i < out.size(); ++i) out[i].tokens = std::move(generated[i]);
  ++batches_;
  requests_ += inputs.size();
  if (inputs.size() > 1) joined_typed_ += inputs.size();
  return out;
}

std::expected<std::unique_ptr<EnginePipeline>, std::string> MakeEnginePipeline(
    spec::PipelineKind kind, engine::PagedNode& node, const config::ModelEntry& entry,
    const ModelSettings& settings, int index, EnginePipelineBuild build) {
  switch (kind) {
    case spec::PipelineKind::kDecision:
      return std::unique_ptr<EnginePipeline>(
          std::make_unique<EngineDecision>(node, entry, settings, index, std::move(build)));
    case spec::PipelineKind::kEmbedding:
      return std::unique_ptr<EnginePipeline>(
          std::make_unique<EngineEmbedding>(node, entry, settings, index, std::move(build)));
    case spec::PipelineKind::kSpeech:
      return std::unique_ptr<EnginePipeline>(
          std::make_unique<EngineSpeech>(node, entry, settings, index, std::move(build)));
    case spec::PipelineKind::kVideo:
      return std::unique_ptr<EnginePipeline>(
          std::make_unique<EngineVideo>(node, entry, settings, index, std::move(build)));
    case spec::PipelineKind::kLlm:
    case spec::PipelineKind::kImage:
      break;
  }
  return Error(std::format("the {} kind has its own adapter, not a composite pipeline's",
                           spec::PipelineName(kind)));
}

}  // namespace llmp::runtime
