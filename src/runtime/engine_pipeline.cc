// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "runtime/engine_pipeline.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <map>
#include <tuple>
#include <utility>

#include "base/check.h"
#include "base/sha256.h"
#include "chat/image_decode.h"
#include "chat/image_preprocess.h"
#include "format/tensor_format.h"
#include "ir/graph.h"
#include "runtime/decision_record.h"
#include "runtime/engine_vision.h"
#include "spec/decision.h"

namespace llmp::runtime {
namespace {

std::unexpected<std::string> Error(std::string what) { return std::unexpected(std::move(what)); }

// A typed candidate's ID: the staged executor's handle with this bit set
// (the token stage's handles never carry it; one that would is not offered).
// Bit 62, not 63: a token stage with an encoder (a VisionLlm) names its own
// encoder's candidates by bit 63 (engine_vision.cc), which pass through.
// Bit 57 (under bit 62) tags BindPipelineTyped's compiled SpatialGraph cache
// entries (StagedExecution uses up to bit 56).
constexpr std::uint64_t kTypedGraphCacheBit = std::uint64_t{1} << 57U;
constexpr std::uint64_t kTypedCandidate = std::uint64_t{1} << 62U;
constexpr std::uint64_t kTokenEncoderCandidate = std::uint64_t{1} << 63U;

void Unique(std::vector<catalog::ExtentId>& ids) {
  std::ranges::sort(ids);
  const auto [first, last] = std::ranges::unique(ids);
  ids.erase(first, last);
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

// A tap edge's typed rows: its geometry's, at least the exported rows.
std::uint32_t TypedRows(const PipelineInput& input) {
  return input.typed_rows != 0 ? input.typed_rows : ExportedRows(input);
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
  std::size_t first_stage = 0;  // the segment's first typed stage (graphs[0]'s)
  std::vector<std::shared_ptr<const components::SpatialGraph>> graphs;
  std::vector<std::map<std::pair<ir::WeightRef, format::PartRole>, std::string>> names;
  // Each graph's numerical qualifications (null: its exact arithmetic).
  std::vector<std::shared_ptr<const planner::NumericalQualifications>> numerical;
  base::Sha256Digest layout{}, identity{};
};

// The typed stages a segment holds, [begin, end), and its edge in
// (PipelineTypedSource::edges).
struct TypedSegment {
  std::size_t begin = 0, end = 0;
  spec::PipelineEdge edge{};
};
spec::PipelineEdge EdgeOf(const PipelineTypedSource& source, std::size_t t) {
  if (source.edges.size() == source.stages.size()) return source.edges[t];
  if (t == 0) return source.first;
  spec::PipelineEdge carry;
  carry.kind = spec::PipelineEdgeKind::kCarry;
  return carry;
}
std::expected<TypedSegment, std::string> SegmentOf(const PipelineTypedSource& source,
                                                   std::uint8_t segment) {
  std::size_t seen = 0;
  for (std::size_t t = 0; t < source.stages.size(); ++t) {
    if (t != 0 && EdgeOf(source, t).kind == spec::PipelineEdgeKind::kCarry) continue;
    if (seen++ != segment) continue;
    TypedSegment out{.begin = t, .end = t + 1, .edge = EdgeOf(source, t)};
    while (out.end < source.stages.size() &&
           EdgeOf(source, out.end).kind == spec::PipelineEdgeKind::kCarry)
      ++out.end;
    return out;
  }
  return Error(std::format("the pipeline has no typed segment {}", segment));
}
std::uint8_t SegmentOfOwners(std::span<const PipelineOwner> owners) {
  return owners.empty() ? 0 : owners.front().segment;
}
// An edge whose owners stage a codec's I32 codes [codebooks, frames] of
// their own shape: a request edge's (P6a-1) or the frames' tokens edge.
bool CodesEdge(spec::PipelineEdgeKind kind) {
  return kind == spec::PipelineEdgeKind::kRequest || kind == spec::PipelineEdgeKind::kTokens;
}

base::Sha256Digest TypedLayout(std::span<const PipelineOwner> owners,
                               const PipelineTypedSource& source) {
  base::Sha256 layout;
  layout.Update("llmp-pipeline-typed-layout-v1");
  layout.Update(std::as_bytes(std::span(source.identity)));
  const std::uint8_t segment = SegmentOfOwners(owners);
  if (segment != 0) {
    layout.Update("segment");
    layout.Update(std::as_bytes(std::span(&segment, 1)));
  }
  for (const auto& owner : owners) {
    layout.Update(std::as_bytes(std::span(&owner.rows, 1)));
    if (owner.shape) {
      const std::array<std::uint64_t, 4> shape{owner.shape->width, owner.shape->height,
                                               owner.shape->channels, owner.shape->images};
      layout.Update("shape");
      layout.Update(std::as_bytes(std::span(shape)));
    }
    const std::uint64_t ports = owner.ports.size();
    layout.Update(std::as_bytes(std::span(&ports, 1)));
    for (std::size_t k = 0; k < owner.ports.size(); ++k) {
      const auto& port = owner.ports[k];
      const std::uint64_t persist =
          (k < owner.persistent_ports.size() && owner.persistent_ports[k]) ? 1ULL : 0ULL;
      const std::array<std::uint64_t, 7> fields{port.slot,
                                                static_cast<std::uint64_t>(port.encoding),
                                                port.shape.width,
                                                port.shape.height,
                                                port.shape.channels,
                                                port.shape.images,
                                                persist};
      layout.Update(std::as_bytes(std::span(fields)));
    }
    const std::uint64_t ex_map = owner.export_to_port.size();
    layout.Update(std::as_bytes(std::span(&ex_map, 1)));
    if (ex_map > 0) layout.Update(std::as_bytes(owner.export_to_port));
  }
  return layout.Finish();
}

// The first stage's primary input of an owner: its own shape (a request
// edge's of its own geometry), else of its rows.
components::SpatialShape FirstShape(const spec::PipelineEdge& edge, const spec::ModelSpec& stage,
                                    const PipelineOwner& owner) {
  const std::uint32_t rows = owner.rows;
  if (owner.shape && CodesEdge(edge.kind)) return *owner.shape;
  switch (edge.kind) {
    case spec::PipelineEdgeKind::kTap:
      return {1, rows, edge.width, 1};
    case spec::PipelineEdgeKind::kTokens:
      return {1, rows, 1, 1};
    default:
      return {1, rows, stage.stages.front().stream.width, 1};
  }
}

// Every code a batch's owners hand a codebook lookup, refused outside its
// codebook before any graph reads it (GetRows reads no bounds): a codec's
// request input [codebooks, frames] (slice P6a-1) and a tap stage's I32
// code ports [codebooks, rows] (the Qwen3-TTS code predictor's, P6a-2e),
// each codebook index against its own lookups' entries. Run for every
// batch, the installed layout's too.
Status CheckCodeBounds(std::span<const std::byte> bytes, const components::SpatialCodesInput& codes,
                       std::uint64_t width, std::string_view what) {
  if (codes.entries == 0)
    return Error(std::format("{}: the stage's codebook lookups disagree", what));
  if (width != codes.codebooks || codes.index_entries.size() != codes.codebooks ||
      bytes.size() % (codes.codebooks * sizeof(std::int32_t)) != 0)
    return Error(std::format("{} is I32 codes [codebooks, frames]", what));
  for (std::size_t at = 0, i = 0; at < bytes.size(); at += sizeof(std::int32_t), ++i) {
    std::int32_t code = 0;
    std::memcpy(&code, bytes.data() + at, sizeof(code));
    const auto bound = codes.index_entries[i % codes.codebooks];
    if (bound != 0 && (code < 0 || std::cmp_greater_equal(code, bound)))
      return Error(std::format("{}: code {} of codebook {} is outside its codebook ({} entries)",
                               what, code, i % codes.codebooks, bound));
  }
  return {};
}
// Each typed stage's codes contracts (components::SpatialStageCodesInput
// and SpatialStagePortCodes), found once a stage and port: finding one
// instantiates every component of the stage, about 2 ms for the unrolled
// code predictor's (P6a-2h, measured), and a frame loop checks its ports
// every frame.
struct StageCodes {
  std::map<std::size_t, std::optional<components::SpatialCodesInput>> input;
  std::map<std::pair<std::size_t, std::uint16_t>, std::optional<components::SpatialCodesInput>>
      ports;
};

Status CheckOwnerCodes(const PipelineTypedSource& source, std::span<const PipelineOwner> owners,
                       StageCodes& cache) {
  if (source.stages.empty()) return {};
  auto segment = SegmentOf(source, SegmentOfOwners(owners));
  if (!segment) return Error(segment.error());
  const auto& stage = source.stages[segment->begin];
  const auto& edge = segment->edge;
  if (CodesEdge(edge.kind)) {
    auto [found, fresh] = cache.input.try_emplace(segment->begin);
    if (fresh) found->second = components::SpatialStageCodesInput(stage);
    if (const auto& codes = found->second)
      for (const auto& owner : owners) {
        if (!owner.shape) return Error("a codec's input is I32 codes [codebooks, frames]");
        const auto shape = FirstShape(edge, stage, owner);
        if (shape.channels != 1 || shape.images != 1 || shape.width == 0 ||
            owner.staged.size() % (shape.width * sizeof(std::int32_t)) != 0 ||
            owner.staged.size() / (shape.width * sizeof(std::int32_t)) != shape.height)
          return Error("a codec's input is I32 codes [codebooks, frames]");
        if (auto ok = CheckCodeBounds(owner.staged, *codes, shape.width, "a codec's input"); !ok)
          return ok;
      }
  }
  if (edge.kind == spec::PipelineEdgeKind::kTap)
    for (const auto& owner : owners)
      for (std::size_t k = 0; k < owner.ports.size() && k < owner.port_bytes.size(); ++k) {
        const auto& port = owner.ports[k];
        auto [found, fresh] = cache.ports.try_emplace(std::pair(segment->begin, port.slot));
        if (fresh) found->second = components::SpatialStagePortCodes(stage, port.slot);
        const auto& codes = found->second;
        if (!codes) continue;
        if (port.encoding != format::Encoding::kI32 || port.shape.channels != 1 ||
            port.shape.images != 1 || port.shape.width == 0 ||
            owner.port_bytes[k].size() % (port.shape.width * 4) != 0 ||
            owner.port_bytes[k].size() / (port.shape.width * 4) != port.shape.height)
          return Error("a code port is I32 codes [codebooks, rows]");
        if (auto ok = CheckCodeBounds(owner.port_bytes[k], *codes, port.shape.width, "a code port");
            !ok)
          return ok;
      }
  return {};
}

// Every typed stage compiled over the batch's owners.
std::expected<std::shared_ptr<TypedGeometryOwner>, std::string> TypedGraphs(
    const std::shared_ptr<const PipelineTypedSource>& source,
    std::span<const PipelineOwner> owners) {
  if (owners.empty() || owners.size() > components::kMaxSpatialOwners || source->stages.empty() ||
      source->tables.size() != source->stages.size() ||
      (!source->weights.empty() && source->weights.size() != source->stages.size()))
    return Error("a typed batch takes 1 to a typed graph's owners");
  auto segment = SegmentOf(*source, SegmentOfOwners(owners));
  if (!segment) return Error(segment.error());
  for (const auto& owner : owners)
    if (owner.segment != owners.front().segment)
      return Error("a typed batch's owners run different segments");
  const auto& edge = segment->edge;
  // Once the geometry's graphs are built (or refused), their compilers'
  // transient payment is returned (BuildSpatialStep keeps what each graph
  // retains): stop pinning its high-water mark. A refused trim only keeps
  // the payment charged.
  struct TrimAtEnd {
    const PipelineTypedSource& source;
    explicit TrimAtEnd(const PipelineTypedSource& s) : source(s) {}
    TrimAtEnd(const TrimAtEnd&) = delete;
    TrimAtEnd& operator=(const TrimAtEnd&) = delete;
    TrimAtEnd(TrimAtEnd&&) = delete;
    TrimAtEnd& operator=(TrimAtEnd&&) = delete;
    ~TrimAtEnd() {
      if (source.trim) std::ignore = source.trim();
    }
  } trim_at_end{*source};
  auto held = std::make_shared<TypedGeometryOwner>();
  held->source = source;
  held->first_stage = segment->begin;
  held->layout = TypedLayout(owners, *source);
  const auto n = owners.size();
  // The first stage's ports beside each owner's rows (owner-major, slot
  // order), and how many an owner has: every owner the same.
  std::vector<components::SpatialInput> ports;
  const auto extras = owners.front().ports.size();
  for (std::size_t i = 0; i < n; ++i) {
    if (owners[i].ports.size() != extras || owners[i].port_bytes.size() != extras)
      return Error("a typed batch's owners take different ports");
    for (auto port : owners[i].ports) {
      port.owner = static_cast<std::uint8_t>(i);
      ports.push_back(port);
    }
  }
  const std::array lent{components::SpatialBuildOptions::Borrowed{
      .stage = source->lender, .index = kLentStage, .tensors = source->lent}};
  const auto borrowed = source->lender.empty()
                            ? std::span(lent).first(0)
                            : std::span<const components::SpatialBuildOptions::Borrowed>(lent);
  const auto& first = source->stages[segment->begin];
  for (std::size_t t = segment->begin; t < segment->end; ++t) {
    const auto& stage = source->stages[t];
    const bool head = t == segment->begin;
    std::vector<components::SpatialOwner> shapes;
    for (std::size_t i = 0; i < n; ++i) {
      if (owners[i].rows == 0) return Error("a typed owner takes no rows");
      if (const auto& shape = owners[i].shape;
          shape && (!CodesEdge(edge.kind) ||
                    components::SpatialElements(*shape) !=
                        std::optional<std::uint64_t>(std::uint64_t{owners[i].rows} *
                                                     first.stages.front().stream.width)))
        return Error("a typed owner's shape is not its rows' (a request or codes edge's)");
      shapes.push_back(
          {static_cast<std::uint8_t>(i),
           head ? FirstShape(edge, first, owners[i]) : held->graphs.back()->outputs()[i].shape});
    }
    const bool tap = head && edge.kind == spec::PipelineEdgeKind::kTap;
    // A request edge's input takes its first component's encoding (a
    // codec's I32 codes); a tokens edge's is its tokens.
    const auto encoding = [&] {
      if (!head) return format::Encoding::kF32;
      if (edge.kind == spec::PipelineEdgeKind::kTokens) return format::Encoding::kI32;
      if (edge.kind == spec::PipelineEdgeKind::kRequest)
        return components::SpatialStageInputEncoding(stage);
      return format::Encoding::kF32;
    }();
    const std::array<std::span<const components::BoundTensor>, 1> tables{source->tables[t]};
    auto graph = components::BuildSpatialStep(
        stage, tables, shapes, {source->charge, source->release},
        {.links = stage.stages.front().links,
         .reference_buffers = false,
         .input_encoding = encoding,
         .exports = stage.stages.front().exports,
         .inputs = head ? std::span<const components::SpatialInput>(ports)
                        : std::span<const components::SpatialInput>{},
         .sink_layouts = source->sink_layouts,
         .stage = static_cast<std::uint16_t>(t),
         .token_rows = tap,
         .borrowed = borrowed});
    if (!graph) return Error(std::format("typed stage {}: {}", t, graph.error()));
    const auto per_owner = 1 + (head ? extras : 0);
    const std::size_t exports_per_owner =
        (t + 1 == segment->end) ? (1 + owners.front().export_to_port.size()) : 1;
    if (graph->outputs().size() != n * exports_per_owner ||
        graph->graph().inputs().size() != n * per_owner || graph->inputs().size() != n * per_owner)
      return Error(std::format("typed stage {} takes its inputs and makes expected outputs", t));
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t e = 0; e < exports_per_owner; ++e) {
        if (graph->outputs()[(i * exports_per_owner) + e].owner != static_cast<std::uint8_t>(i))
          return Error(std::format("typed stage {}'s ports are not in owner order", t));
      }
      for (std::size_t k = 0; k < per_owner; ++k)
        if (graph->inputs()[(i * per_owner) + k].owner != static_cast<std::uint8_t>(i))
          return Error(std::format("typed stage {}'s ports are not in owner order", t));
    }
    auto& names = held->names.emplace_back();
    for (const auto& weight : graph->weights()) {
      if (weight.parts.empty()) return Error("a typed stage's weight has no parts");
      if (weight.ref.stage != t && weight.ref.stage != kLentStage)
        return Error("a typed stage's weight belongs to no stage it reads");
      for (const auto& [name, part] : weight.parts) {
        if (!names.emplace(std::pair{weight.ref, part}, name).second)
          return Error("a typed stage's weight duplicates a part");
      }
    }
    held->graphs.push_back(std::make_shared<const components::SpatialGraph>(std::move(*graph)));
    auto& numerical = held->numerical.emplace_back();
    if (source->numerics) {
      auto facts = source->numerics(t, stage, held->graphs.back()->graph());
      if (!facts) return Error(std::format("typed stage {}'s numerics: {}", t, facts.error()));
      numerical = std::move(*facts);
    }
  }
  base::Sha256 identity;
  identity.Update(std::as_bytes(std::span(source->identity)));
  for (const auto& graph : held->graphs) identity.Update(base::ToHex(graph->graph().Digest()));
  // A stage's qualifications change its plans: they key them too.
  for (const auto& numerical : held->numerical)
    if (numerical) identity.Update(std::as_bytes(std::span(numerical->digest())));
  held->identity = identity.Finish();
  return held;
}

// The request a batch of these owners runs over `held`'s graphs: its ports
// (the first stage's inputs 0..n-1, then each later stage's inputs, which
// its predecessor's outputs carry), the whole sequence and its finish.
std::expected<engine::StagedRequest, std::string> TypedRequest(
    const std::shared_ptr<TypedGeometryOwner>& held, std::span<const PipelineOwner> owners,
    const EnginePipelineTyped::Results& results) {
  const auto& source = *held->source;
  const auto n = owners.size();
  if (n == 0 || held->graphs.empty() ||
      held->graphs.front()->graph().inputs().size() != n * (1 + owners.front().ports.size()) ||
      TypedLayout(owners, source) != held->layout)
    return Error("a typed request's owners differ from its graphs");
  engine::StagedRequest request;
  const auto edge = EdgeOf(source, held->first_stage);
  for (std::size_t t = 0; t < held->graphs.size(); ++t) {
    const auto& graph = held->graphs[t]->graph();
    const auto per_owner = graph.inputs().size() / n;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t k = 0; k < per_owner; ++k) {
        engine::StagedPort port{.format = graph.tensor(graph.inputs()[(i * per_owner) + k]).format,
                                .owner = static_cast<std::uint8_t>(i),
                                .initial = {},
                                .external = false};
        if (t == 0) {
          // The primary input (a tap's external rows, or staged), then
          // the owner's ports, each staged from its exact bytes (or left empty
          // for persistent device ports whose existing contents are retained).
          port.external = k == 0 && edge.kind == spec::PipelineEdgeKind::kTap;
          port.persistent = k > 0 && (k - 1) < owners[i].persistent_ports.size() &&
                            owners[i].persistent_ports[k - 1];
          if (!port.external) {
            auto bytes = DenseBytes(port.format);
            if (!bytes) return Error(bytes.error());
            const auto staged =
                k == 0 ? owners[i].staged : std::span<const std::byte>(owners[i].port_bytes[k - 1]);
            if (port.persistent && staged.empty()) {
              // Keep existing device contents.
            } else {
              if (staged.size() != *bytes)
                return Error("a request's staged typed input differs from its port");
              port.initial.assign(staged.begin(), staged.end());
            }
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
  // No digest of the values: no pipeline caller reads one, and hashing a
  // frame loop's logits every run cost about 0.35 ms a request a run on the
  // workstation (P6a-2h, measured), a fifth of the code predictor's run.
  const std::size_t exports_per_owner = 1 + owners.front().export_to_port.size();
  request.finish =
      [held, results, exports_per_owner](
          std::span<const std::byte> bytes) -> std::expected<std::string, std::string> {
    const auto& graph = *held->graphs.back();
    const auto outputs = graph.graph().outputs();
    const std::size_t n_owners = outputs.size() / exports_per_owner;
    if (!results || results->size() != n_owners || outputs.size() != n_owners * exports_per_owner)
      return Error("the typed results differ from the batch");
    std::uint64_t at = 0;
    for (std::size_t i = 0; i < n_owners; ++i) {
      const std::size_t out_idx = i * exports_per_owner;
      const auto& tensor = graph.graph().tensor(outputs[out_idx]);
      auto size = DenseBytes(tensor.format);
      if (!size || tensor.format.encoding != format::Encoding::kF32 || at + *size > bytes.size())
        return Error("a typed output is not complete F32");
      auto& result = (*results)[i];
      result.values.resize(*size / sizeof(float));
      std::memcpy(result.values.data(), bytes.data() + at, *size);
      result.shape = graph.outputs()[out_idx].shape;
      at += Rounded(*size);
    }
    return std::string{};
  };
  return request;
}

std::expected<engine::StagedGeometry, std::string> TypedGeometry(
    const std::shared_ptr<TypedGeometryOwner>& held, std::span<const PipelineOwner> owners,
    const EnginePipelineTyped::Results& results) {
  const auto& source = *held->source;
  const auto n = owners.size();
  const auto last = held->graphs.size() - 1;
  engine::StagedGeometry out;
  out.keep = held;
  out.identity = held->identity;
  // Each stage's first request port: the stages' inputs in order.
  std::vector<std::uint32_t> base(held->graphs.size() + 1, 0);
  for (std::size_t t = 0; t < held->graphs.size(); ++t)
    base[t + 1] = base[t] + static_cast<std::uint32_t>(held->graphs[t]->graph().inputs().size());
  for (std::size_t t = 0; t < held->graphs.size(); ++t) {
    engine::StagedProgram program;
    program.graph = held->graphs[t];
    program.numerical = held->numerical[t];
    const auto global = held->first_stage + t;  // the stage's index in the source
    program.weights =
        source.weights.empty() ? static_cast<std::uint16_t>(global) : source.weights[global];
    for (std::uint32_t k = base[t]; k < base[t + 1]; ++k) program.inputs.emplace_back(k);
    const auto per_owner_first = 1 + owners.front().ports.size();
    for (std::size_t i = 0; i < n; ++i) {
      if (t == last) {
        program.outputs.emplace_back(std::nullopt);
        for (const std::uint16_t slot : owners[i].export_to_port) {
          if (slot >= owners[i].ports.size())
            return Error("typed export writeback targets an absent port");
          program.outputs.emplace_back(
              base[0] + static_cast<std::uint32_t>((i * per_owner_first) + 1 + slot));
        }
      } else {
        program.outputs.emplace_back(base[t + 1] + static_cast<std::uint32_t>(i));
      }
    }
    program.observe_all = t == last;
    program.addresses.weight = [held, t, global](const ir::WeightRef& ref, format::PartRole part) {
      const auto& names = held->names[t];
      const auto at = names.find(std::pair{ref, part});
      if (at == names.end()) return std::uint64_t{0};
      if (ref.stage == kLentStage)
        return held->source->lent_address ? held->source->lent_address(at->second)
                                          : std::uint64_t{0};
      return held->source->address(global, at->second);
    };
    program.addresses.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256; };
    out.stages.push_back(std::move(program));
  }
  auto request = TypedRequest(held, owners, results);
  if (!request) return Error(request.error());
  out.request = std::move(*request);
  return out;
}

// -------------------------------------------------------- Combined Multi-Stage

base::Sha256Digest CombinedLayout(const CombinedBatch& batch, const PipelineTypedSource& source) {
  base::Sha256 layout;
  layout.Update("llmp-pipeline-combined-layout-v1");
  layout.Update(std::as_bytes(std::span(source.identity)));
  layout.Update(std::as_bytes(std::span(&batch.owners, 1)));
  const std::uint64_t n_ports = batch.ports.size();
  layout.Update(std::as_bytes(std::span(&n_ports, 1)));
  for (const auto& port : batch.ports) {
    const std::array<std::uint64_t, 6> fields{static_cast<std::uint64_t>(port.encoding),
                                              port.shape.width,
                                              port.shape.height,
                                              port.shape.channels,
                                              port.shape.images,
                                              port.persistent ? 1ULL : 0ULL};
    layout.Update(std::as_bytes(std::span(fields)));
  }
  const std::uint64_t n_stages = batch.stages.size();
  layout.Update(std::as_bytes(std::span(&n_stages, 1)));
  for (const auto& s : batch.stages) {
    const std::array<std::uint64_t, 6> fields{s.segment,
                                              s.rows,
                                              s.input_shape.width,
                                              s.input_shape.height,
                                              s.input_shape.channels,
                                              s.input_shape.images};
    layout.Update(std::as_bytes(std::span(fields)));
    const std::uint64_t ins = s.input_ports.size();
    layout.Update(std::as_bytes(std::span(&ins, 1)));
    if (ins > 0) layout.Update(std::as_bytes(std::span<const std::uint16_t>(s.input_ports)));
    const std::uint64_t outs = s.output_ports.size();
    layout.Update(std::as_bytes(std::span(&outs, 1)));
    for (const auto& op : s.output_ports) {
      const std::uint32_t v = op ? static_cast<std::uint32_t>(*op) : UINT32_MAX;
      layout.Update(std::as_bytes(std::span(&v, 1)));
    }
  }
  return layout.Finish();
}

struct CombinedGeometryOwner {
  std::shared_ptr<const PipelineTypedSource> source;
  std::vector<std::size_t> global_stages;
  std::vector<std::shared_ptr<const components::SpatialGraph>> graphs;
  std::vector<std::map<std::pair<ir::WeightRef, format::PartRole>, std::string>> names;
  std::vector<std::shared_ptr<const planner::NumericalQualifications>> numerical;
  std::vector<std::vector<std::optional<std::uint16_t>>> output_ports;
  base::Sha256Digest layout{}, identity{};
};

std::expected<std::shared_ptr<CombinedGeometryOwner>, std::string> CombinedGraphs(
    const std::shared_ptr<const PipelineTypedSource>& source, const CombinedBatch& batch) {
  if (batch.owners == 0 || batch.owners > components::kMaxSpatialOwners || batch.stages.empty() ||
      batch.ports.empty() || source->stages.empty() ||
      source->tables.size() != source->stages.size() ||
      (!source->weights.empty() && source->weights.size() != source->stages.size()))
    return Error("a combined batch takes 1..kMaxSpatialOwners owners, ports and stages");
  struct TrimAtEnd {
    const PipelineTypedSource& source;
    explicit TrimAtEnd(const PipelineTypedSource& s) : source(s) {}
    TrimAtEnd(const TrimAtEnd&) = delete;
    TrimAtEnd& operator=(const TrimAtEnd&) = delete;
    TrimAtEnd(TrimAtEnd&&) = delete;
    TrimAtEnd& operator=(TrimAtEnd&&) = delete;
    ~TrimAtEnd() {
      if (source.trim) std::ignore = source.trim();
    }
  } trim_at_end{*source};
  auto held = std::make_shared<CombinedGeometryOwner>();
  held->source = source;
  held->layout = CombinedLayout(batch, *source);
  const std::size_t n = batch.owners;
  const std::array lent{components::SpatialBuildOptions::Borrowed{
      .stage = source->lender, .index = kLentStage, .tensors = source->lent}};
  const auto borrowed = source->lender.empty()
                            ? std::span(lent).first(0)
                            : std::span<const components::SpatialBuildOptions::Borrowed>(lent);

  for (std::size_t si = 0; si < batch.stages.size(); ++si) {
    const auto& cs = batch.stages[si];
    auto seg = SegmentOf(*source, cs.segment);
    if (!seg) return Error(seg.error());
    if (seg->end - seg->begin != 1)
      return Error("combined geometry currently requires single-stage segments");
    const std::size_t global = seg->begin;
    const auto& stage = source->stages[global];
    if (cs.input_ports.empty()) return Error("combined stage has no primary input port");
    for (const auto p : cs.input_ports)
      if (p >= batch.ports.size()) return Error("combined stage input port out of range");
    for (const auto& op : cs.output_ports)
      if (op && *op >= batch.ports.size()) return Error("combined stage output port out of range");

    std::vector<components::SpatialOwner> shapes;
    shapes.reserve(n);
    std::vector<components::SpatialInput> extra_ports;
    for (std::size_t i = 0; i < n; ++i) {
      shapes.push_back({static_cast<std::uint8_t>(i), cs.input_shape});
      for (std::size_t k = 1; k < cs.input_ports.size(); ++k) {
        const auto& pspec = batch.ports[cs.input_ports[k]];
        extra_ports.push_back({.owner = static_cast<std::uint8_t>(i),
                               .slot = static_cast<std::uint16_t>(k - 1),
                               .shape = pspec.shape,
                               .encoding = pspec.encoding});
      }
    }
    const auto primary_enc = batch.ports[cs.input_ports[0]].encoding;
    const std::array<std::span<const components::BoundTensor>, 1> tables{source->tables[global]};
    auto graph =
        components::BuildSpatialStep(stage, tables, shapes, {source->charge, source->release},
                                     {.links = stage.stages.front().links,
                                      .reference_buffers = false,
                                      .input_encoding = primary_enc,
                                      .exports = stage.stages.front().exports,
                                      .inputs = extra_ports,
                                      .sink_layouts = source->sink_layouts,
                                      .stage = static_cast<std::uint16_t>(global),
                                      .token_rows = false,
                                      .borrowed = borrowed});
    if (!graph) return Error(std::format("combined stage {}: {}", si, graph.error()));
    if (graph->inputs().size() != n * cs.input_ports.size() ||
        graph->outputs().size() != n * cs.output_ports.size())
      return Error(std::format("combined stage {} port counts differ from graph", si));
    auto& names = held->names.emplace_back();
    for (const auto& weight : graph->weights()) {
      if (weight.parts.empty()) return Error("a combined stage's weight has no parts");
      for (const auto& [name, part] : weight.parts) {
        if (!names.emplace(std::pair{weight.ref, part}, name).second)
          return Error("a combined stage's weight duplicates a part");
      }
    }
    held->global_stages.push_back(global);
    held->graphs.push_back(std::make_shared<const components::SpatialGraph>(std::move(*graph)));
    held->output_ports.push_back(cs.output_ports);
    auto& numerical = held->numerical.emplace_back();
    if (source->numerics) {
      auto facts = source->numerics(global, stage, held->graphs.back()->graph());
      if (!facts) return Error(std::format("combined stage {}'s numerics: {}", si, facts.error()));
      numerical = std::move(*facts);
    }
  }
  base::Sha256 identity;
  identity.Update(std::as_bytes(std::span(source->identity)));
  for (const auto& graph : held->graphs) identity.Update(base::ToHex(graph->graph().Digest()));
  for (const auto& numerical : held->numerical)
    if (numerical) identity.Update(std::as_bytes(std::span(numerical->digest())));
  held->identity = identity.Finish();
  return held;
}

std::expected<engine::StagedRequest, std::string> CombinedRequest(
    const std::shared_ptr<CombinedGeometryOwner>& held, const CombinedBatch& batch,
    const EnginePipelineTyped::Results& results) {
  const std::size_t n = batch.owners;
  const std::size_t n_ports = batch.ports.size();
  if (n == 0 || batch.sequence.empty() || batch.port_bytes.size() != n ||
      CombinedLayout(batch, *held->source) != held->layout)
    return Error("a combined request differs from its geometry");
  engine::StagedRequest request;
  request.ports.reserve(n * n_ports);
  for (std::size_t i = 0; i < n; ++i) {
    if (batch.port_bytes[i].size() != n_ports)
      return Error("a combined request's owner port_bytes count differs");
    for (std::size_t p = 0; p < n_ports; ++p) {
      const auto& ps = batch.ports[p];
      engine::StagedPort port{
          .format = ir::Dense(ps.encoding, ir::ShapeOf({ps.shape.width, ps.shape.height,
                                                        ps.shape.channels, ps.shape.images})),
          .owner = static_cast<std::uint8_t>(i),
          .initial = {},
          .external = false,
          .persistent = ps.persistent};
      auto bytes = DenseBytes(port.format);
      if (!bytes) return Error(bytes.error());
      const auto& staged = batch.port_bytes[i][p];
      if (!staged.empty()) {
        if (staged.size() != *bytes)
          return Error("a combined request's staged port bytes differ from format");
        port.initial.assign(staged.begin(), staged.end());
      }
      request.ports.push_back(std::move(port));
    }
  }
  for (const std::uint32_t stage_idx : batch.sequence) {
    if (stage_idx >= held->graphs.size()) return Error("combined sequence stage out of range");
    request.sequence.push_back({stage_idx, 0});
  }
  request.keep = held;
  request.identity = held->identity;
  request.layout = held->layout;
  request.first_output = static_cast<std::uint32_t>(request.sequence.size() - 1);
  request.whole = true;
  const std::uint32_t last_stage = batch.sequence.back();
  request.finish =
      [held, results, last_stage,
       n](std::span<const std::byte> bytes) -> std::expected<std::string, std::string> {
    const auto& graph = *held->graphs[last_stage];
    const auto outputs = graph.graph().outputs();
    const auto& out_ports = held->output_ports[last_stage];
    const std::size_t exports_per_owner = out_ports.size();
    if (!results || results->size() != n || outputs.size() != n * exports_per_owner)
      return Error("combined results differ from batch");
    std::uint64_t at = 0;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t e = 0; e < exports_per_owner; ++e) {
        if (out_ports[e].has_value()) continue;
        const std::size_t out_idx = (i * exports_per_owner) + e;
        const auto& tensor = graph.graph().tensor(outputs[out_idx]);
        auto size = DenseBytes(tensor.format);
        if (!size || tensor.format.encoding != format::Encoding::kF32 || at + *size > bytes.size())
          return Error("a combined output is not complete F32");
        auto& result = (*results)[i];
        result.values.resize(*size / sizeof(float));
        std::memcpy(result.values.data(), bytes.data() + at, *size);
        result.shape = graph.outputs()[out_idx].shape;
        at += Rounded(*size);
      }
    }
    return std::string{};
  };
  return request;
}

std::expected<engine::StagedGeometry, std::string> CombinedGeometry(
    const std::shared_ptr<CombinedGeometryOwner>& held, const CombinedBatch& batch,
    const EnginePipelineTyped::Results& results) {
  const auto& source = *held->source;
  const std::size_t n = batch.owners;
  const std::size_t n_ports = batch.ports.size();
  engine::StagedGeometry out;
  out.keep = held;
  out.identity = held->identity;
  for (std::size_t si = 0; si < held->graphs.size(); ++si) {
    const auto& cs = batch.stages[si];
    const std::size_t global = held->global_stages[si];
    engine::StagedProgram program;
    program.graph = held->graphs[si];
    program.numerical = held->numerical[si];
    program.weights =
        source.weights.empty() ? static_cast<std::uint16_t>(global) : source.weights[global];
    program.pipeline_stage = static_cast<std::uint16_t>(global);
    const bool has_dynamic_input = std::ranges::any_of(
        cs.input_ports, [&](std::uint16_t slot) { return !batch.ports[slot].persistent; });
    for (std::size_t i = 0; i < n; ++i) {
      for (const std::uint16_t slot : cs.input_ports) {
        const auto input_idx = static_cast<std::uint32_t>(program.inputs.size());
        program.inputs.emplace_back(static_cast<std::uint32_t>((i * n_ports) + slot));
        if (has_dynamic_input && batch.ports[slot].persistent)
          program.invariant.push_back(input_idx);
      }
      for (const auto& out_slot : cs.output_ports) {
        if (out_slot)
          program.outputs.emplace_back(static_cast<std::uint32_t>((i * n_ports) + *out_slot));
        else
          program.outputs.emplace_back(std::nullopt);
      }
    }
    program.observe_all = true;
    program.addresses.weight = [held, si, global](const ir::WeightRef& ref, format::PartRole part) {
      const auto& names = held->names[si];
      const auto at = names.find(std::pair{ref, part});
      if (at == names.end()) return std::uint64_t{0};
      if (ref.stage == kLentStage)
        return held->source->lent_address ? held->source->lent_address(at->second)
                                          : std::uint64_t{0};
      return held->source->address(global, at->second);
    };
    program.addresses.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256; };
    out.stages.push_back(std::move(program));
  }
  auto request = CombinedRequest(held, batch, results);
  if (!request) return Error(request.error());
  out.request = std::move(*request);
  return out;
}

std::uint64_t GraphsRetainedBytes(
    std::span<const std::shared_ptr<const components::SpatialGraph>> graphs) {
  std::uint64_t total = 0;
  for (const auto& g : graphs) {
    if (g) total += g->retained_bytes();
  }
  return total;
}

}  // namespace

void BindPipelineTyped(const std::shared_ptr<const PipelineTypedSource>& source,
                       EnginePipelineTyped& out) {
  // Recent geometries' graphs (LRU), so switching between a multi-segment
  // pipeline's segments compiles nothing: only the request is made again.
  // No count cap (Rule 11 / D-102): graphs are retained until the pipeline is
  // released or reclaimed under memory pressure.
  struct HeldEntry {
    std::shared_ptr<TypedGeometryOwner> owner;
    std::uint64_t id = 0;
    std::uint64_t bytes = 0;
    double compile_seconds = 0.0;
    std::uint64_t last_use = 0;
    memory::ReclaimStamp stamp{};
  };
  struct CombinedEntry {
    std::shared_ptr<CombinedGeometryOwner> owner;
    std::uint64_t id = 0;
    std::uint64_t bytes = 0;
    double compile_seconds = 0.0;
    std::uint64_t last_use = 0;
    memory::ReclaimStamp stamp{};
  };
  struct Cache {
    std::vector<HeldEntry> held;
    std::optional<CombinedEntry> combined;
    StageCodes codes;
    std::uint64_t next_id = 1;
    std::uint64_t use_tick = 0;
    std::shared_ptr<TypedGeometryOwner> Find(const base::Sha256Digest& layout) {
      for (auto it = held.begin(); it != held.end(); ++it) {
        if (it->owner && it->owner->layout == layout) {
          auto entry = std::move(*it);
          held.erase(it);
          entry.last_use = ++use_tick;
          entry.stamp = memory::StampUse();
          auto hit = entry.owner;
          held.push_back(std::move(entry));
          return hit;
        }
      }
      return nullptr;
    }
    void Remember(const std::shared_ptr<TypedGeometryOwner>& owner, double compile_seconds) {
      if (!owner) return;
      if (Find(owner->layout)) return;
      held.push_back(HeldEntry{.owner = owner,
                               .id = next_id++,
                               .bytes = GraphsRetainedBytes(owner->graphs),
                               .compile_seconds = compile_seconds,
                               .last_use = ++use_tick,
                               .stamp = memory::StampUse()});
    }
    void RememberCombined(const std::shared_ptr<CombinedGeometryOwner>& owner,
                          double compile_seconds) {
      if (!owner) return;
      combined = CombinedEntry{.owner = owner,
                               .id = next_id++,
                               .bytes = GraphsRetainedBytes(owner->graphs),
                               .compile_seconds = compile_seconds,
                               .last_use = ++use_tick,
                               .stamp = memory::StampUse()};
    }
  };
  auto cache = std::make_shared<Cache>();
  out.batch_layout = [source](std::span<const PipelineOwner> owners) {
    return TypedLayout(owners, *source);
  };
  out.batch_geometry = [source, cache](std::span<const PipelineOwner> owners,
                                       const EnginePipelineTyped::Results& results)
      -> std::expected<engine::StagedGeometry, std::string> {
    if (auto ok = CheckOwnerCodes(*source, owners, cache->codes); !ok) return Error(ok.error());
    const auto layout = TypedLayout(owners, *source);
    auto held = cache->Find(layout);
    double compile_seconds = 0.0;
    if (!held) {
      const auto t0 = std::chrono::steady_clock::now();
      auto built = TypedGraphs(source, owners);
      if (!built) return Error(built.error());
      compile_seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      held = std::move(*built);
    }
    auto geometry = TypedGeometry(held, owners, results);
    if (geometry) cache->Remember(held, compile_seconds);
    return geometry;
  };
  out.batch_request = [source, cache](std::span<const PipelineOwner> owners,
                                      const EnginePipelineTyped::Results& results)
      -> std::expected<engine::StagedRequest, std::string> {
    if (auto ok = CheckOwnerCodes(*source, owners, cache->codes); !ok) return Error(ok.error());
    if (auto hit = cache->Find(TypedLayout(owners, *source)))
      return TypedRequest(hit, owners, results);
    const auto t0 = std::chrono::steady_clock::now();
    auto held = TypedGraphs(source, owners);
    if (!held) return Error(held.error());
    const double compile_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    cache->Remember(*held, compile_seconds);
    return TypedRequest(*held, owners, results);
  };
  out.combined_layout = [source](const CombinedBatch& batch) {
    return CombinedLayout(batch, *source);
  };
  out.combined_geometry = [source, cache](const CombinedBatch& batch,
                                          const EnginePipelineTyped::Results& results)
      -> std::expected<engine::StagedGeometry, std::string> {
    const auto t0 = std::chrono::steady_clock::now();
    auto held = CombinedGraphs(source, batch);
    if (!held) return Error(held.error());
    const double compile_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto geometry = CombinedGeometry(*held, batch, results);
    if (geometry) cache->RememberCombined(*held, compile_seconds);
    return geometry;
  };
  out.combined_request = [source, cache](const CombinedBatch& batch,
                                         const EnginePipelineTyped::Results& results)
      -> std::expected<engine::StagedRequest, std::string> {
    if (cache->combined && cache->combined->owner &&
        cache->combined->owner->layout == CombinedLayout(batch, *source)) {
      cache->combined->last_use = ++cache->use_tick;
      cache->combined->stamp = memory::StampUse();
      return CombinedRequest(cache->combined->owner, batch, results);
    }
    auto held = CombinedGraphs(source, batch);
    if (!held) return Error(held.error());
    return CombinedRequest(*held, batch, results);
  };
  out.reclaim_candidates = [cache](std::uint32_t owner, bool running,
                                   std::vector<memory::ReclaimCandidate>& candidates) {
    for (const auto& entry : cache->held) {
      // Only offer entries not actively pinned by StagedExecution's installed/
      // retained geometry state so reclaiming actually frees the SpatialGraphs.
      if (!entry.owner || entry.owner.use_count() != 1 || entry.bytes == 0) continue;
      memory::ReclaimCandidate cand{.kind = memory::ReclaimKind::kPlan,
                                    .owner = owner,
                                    .id = entry.id,
                                    .bytes = entry.bytes,
                                    .last_use = entry.last_use,
                                    .restore_seconds = entry.compile_seconds,
                                    .running = running};
      memory::SetUse(cand, entry.stamp);
      candidates.push_back(cand);
    }
    if (cache->combined && cache->combined->owner && cache->combined->owner.use_count() == 1 &&
        cache->combined->bytes > 0) {
      const auto& entry = *cache->combined;
      memory::ReclaimCandidate cand{.kind = memory::ReclaimKind::kPlan,
                                    .owner = owner,
                                    .id = entry.id,
                                    .bytes = entry.bytes,
                                    .last_use = entry.last_use,
                                    .restore_seconds = entry.compile_seconds,
                                    .running = running};
      memory::SetUse(cand, entry.stamp);
      candidates.push_back(cand);
    }
  };
  out.reclaim = [source, cache](memory::ReclaimKind kind, std::uint64_t id) -> std::uint64_t {
    if (kind != memory::ReclaimKind::kPlan) return 0;
    for (auto it = cache->held.begin(); it != cache->held.end(); ++it) {
      if (it->id == id) {
        if (!it->owner || it->owner.use_count() != 1) return 0;
        const std::uint64_t freed = it->bytes;
        cache->held.erase(it);
        if (source->trim) std::ignore = source->trim();
        return freed;
      }
    }
    if (cache->combined && cache->combined->id == id) {
      if (!cache->combined->owner || cache->combined->owner.use_count() != 1) return 0;
      const std::uint64_t freed = cache->combined->bytes;
      cache->combined.reset();
      if (source->trim) std::ignore = source->trim();
      return freed;
    }
    return 0;
  };
  out.drop_plans = [source, cache]() {
    cache->held.clear();
    cache->combined.reset();
    if (source->trim) std::ignore = source->trim();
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
      auto begun = request.branch->BeginHiddenPrompt(request.tokens, request.rows, request.port,
                                                     request.media, request.side);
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
  architecture_ = std::move(parts->architecture);
  token_config_ = std::move(parts->token_config);
  token_generation_ = std::move(parts->token_generation);
  codec_config_ = std::move(parts->codec_config);
  if (parts->embedding_context) {
    auto tokenizer = tokenizer::Unigram::Read(parts->decoder_tokenizer, parts->embedding_vocab);
    if (!tokenizer) return Error(tokenizer.error());
    unigram_ = std::make_unique<tokenizer::Unigram>(std::move(*tokenizer));
    embedding_context_ = parts->embedding_context;
    embedding_dim_ = parts->embedding_dim;
    embedding_image_ = parts->embedding_image;
    parts->decoder_tokenizer.clear();
  }
  decoder_tokenizer_ = std::move(parts->decoder_tokenizer);
  decoder_tokenizer_config_ = std::move(parts->decoder_tokenizer_config);
  audio_input_ = std::move(parts->audio_input);
  speaker_audio_input_ = std::move(parts->speaker_audio_input);
  speaker_identity_ = std::move(parts->speaker_identity);
  kokoro_voices_ = std::move(parts->kokoro_voices);
  kokoro_voice_loader_ = std::move(parts->kokoro_voice_loader);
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
  auto typed = parts->typed(settings_, token_.get());
  if (!typed) return Error(std::format("the typed stages: {}", typed.error()));
  if (!typed->batch_layout || !typed->batch_request || !typed->batch_geometry)
    return Error("the typed build has no batch geometry");
  for (const auto& source : typed->weights)
    if (!source.weights) return Error("typed source weights are missing");
  layout_ = std::move(typed->batch_layout);
  request_ = std::move(typed->batch_request);
  geometry_ = std::move(typed->batch_geometry);
  combined_layout_ = std::move(typed->combined_layout);
  combined_request_ = std::move(typed->combined_request);
  combined_geometry_ = std::move(typed->combined_geometry);
  typed_reclaim_candidates_ = std::move(typed->reclaim_candidates);
  typed_reclaim_ = std::move(typed->reclaim);
  typed_drop_plans_ = std::move(typed->drop_plans);
  auto owner = engine::StagedExecution::Create(node_, index_);
  if (!owner) return Error(owner.error());
  typed_ = std::move(*owner);
  typed_->SetPlanReportSink(plan_report_sink_);
  typed->log = log_;
  if (stages_.typed.size() > 1 || batch_capacity() > 1)
    typed->retained_geometries = engine::StagedExecutionParts::kRetainAllGeometries;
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
GraphCounts EnginePipeline::graphs() const {
  if (token_) return token_->graphs();
  if (!typed_) return {};
  const auto s = typed_->graph_stats();
  return {.eager = s.eager,
          .captured = s.captured,
          .replayed = s.replayed,
          .refused = s.refused,
          .kept = s.recordings >= s.dropped ? s.recordings - s.dropped : 0};
}
std::string EnginePipeline::violations() const {
  return token_ ? token_->violations() : std::string{};
}
std::string EnginePipeline::allocation_report() const {
  return token_ ? token_->allocation_report() : std::string{};
}

// The union of both halves' closures: what a load of the pipeline holds,
// and what a request on its stream protects.
Status EnginePipeline::RefreshClosures() {
  std::vector<catalog::ExtentId> all;
  std::vector<catalog::ExtentId> request;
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
std::uint64_t EnginePipeline::host_plan_floor_bytes() const {
  return (token_ ? token_->host_plan_floor_bytes() : 0) +
         (typed_ ? typed_->host_plan_floor_bytes() : 0);
}
std::uint64_t EnginePipeline::device_plan_floor_bytes() const {
  return (token_ ? token_->device_plan_floor_bytes() : 0) +
         (typed_ ? typed_->device_plan_floor_bytes() : 0);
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
      if ((candidate.id & (kTypedCandidate | kTokenEncoderCandidate | kTypedGraphCacheBit)) != 0)
        continue;
      candidate.id |= kTypedCandidate;
      out.push_back(candidate);
    }
  }
  if (typed_reclaim_candidates_) {
    std::vector<memory::ReclaimCandidate> cached;
    typed_reclaim_candidates_(owner, running, cached);
    for (auto& candidate : cached) {
      if ((candidate.id & (kTypedCandidate | kTokenEncoderCandidate | kTypedGraphCacheBit)) != 0)
        continue;
      candidate.id |= (kTypedCandidate | kTypedGraphCacheBit);
      out.push_back(candidate);
    }
  }
}

std::uint64_t EnginePipeline::Reclaim(memory::ReclaimKind kind, std::uint64_t id) {
  if ((id & kTypedCandidate) != 0) {
    if ((id & kTypedGraphCacheBit) != 0) {
      return typed_reclaim_ ? typed_reclaim_(kind, id & ~(kTypedCandidate | kTypedGraphCacheBit))
                            : 0;
    }
    return typed_ ? typed_->Reclaim(kind, id & ~kTypedCandidate) : 0;
  }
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
std::vector<catalog::ExtentId> EnginePipeline::kept_state() const {
  return token_ ? token_->kept_state() : std::vector<catalog::ExtentId>{};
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
  if (typed_drop_plans_) typed_drop_plans_();
}
// After the stream's fence (which both halves acknowledged as roots of it):
// the token stage recovered as an LLM is, the typed plans dropped.
Status EnginePipeline::RecoverInPlace() {
  if (token_)
    if (auto r = token_->RecoverInPlace(); !r) return r;
  if (typed_) typed_->DropPlans();
  if (typed_drop_plans_) typed_drop_plans_();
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
  return typed_->ExternalPort(owner * per_owner_);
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
  // The first typed stage's ports an owner: its primary input, then its
  // typed ports (request.ports is owner-major).
  per_owner_ = 1 + static_cast<std::uint32_t>(owners.empty() ? 0 : owners.front().ports.size());
  const auto layout = layout_(owners);
  const auto installed = typed_->request_layout();
  if (typed_->HasLayout(layout)) {
    const bool switched = !installed || *installed != layout;
    if (!switched && !owners.empty() && codec_config_.empty() && !stages_.edges.empty() &&
        stages_.edges.front().kind == spec::PipelineEdgeKind::kRequest) {
      std::vector<std::span<const std::byte>> initials;
      initials.reserve(owners.size() * per_owner_);
      bool simple = true;
      for (const auto& owner : owners) {
        if (owner.segment != 0 || owner.port_bytes.size() != owner.ports.size() ||
            !owner.persistent_ports.empty() || !owner.export_to_port.empty()) {
          simple = false;
          break;
        }
        initials.push_back(owner.staged);
        for (const auto& pb : owner.port_bytes) initials.emplace_back(pb);
      }
      if (simple && typed_->TryUpdatePortInitials(initials)) return {};
    }
    auto request = request_(owners, results_);
    if (!request) return Error(request.error());
    if (auto replaced = typed_->ReplaceRequest(std::move(*request)); !replaced) return replaced;
    return switched ? RefreshClosures() : Status{};
  }
  auto geometry = geometry_(owners, results_);
  if (!geometry) {
    auto evicted = typed_->EvictCachedGeometries();
    if (!evicted) return Error(evicted.error());
    if (*evicted) geometry = geometry_(owners, results_);
  }
  if (!geometry) return Error(geometry.error());
  if (auto replaced = typed_->ReplaceGeometry(std::move(*geometry)); !replaced) return replaced;
  return RefreshClosures();
}

// Each image once, one invocation an image (VisionLlm::Encode), before any
// lease of the batch's: the encoder installs a new geometry for an image
// of another size, which allocates (refused beneath a lease). Its rows
// are host values the prompt chunks stage (PromptMedia::values), held
// until the batch's token work ended.
Status EnginePipeline::EncodeMedia(std::span<const PipelineInput> inputs,
                                   std::vector<std::vector<std::vector<float>>>& rows,
                                   std::vector<std::vector<Llm::PromptMedia>>& media,
                                   const std::function<bool()>& go_on) {
  encode_refused_for_room_ = false;
  rows.assign(inputs.size(), {});
  media.assign(inputs.size(), {});
  if (std::ranges::all_of(inputs, [](const auto& input) { return input.images.empty(); }))
    return {};
  auto* vision = dynamic_cast<VisionLlm*>(token_.get());
  if (vision == nullptr) return Error("this pipeline's token stage takes no images (no encoder)");
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto& input = inputs[i];
    if (input.images.size() != input.media_first.size())
      return Error("a request's images and their rows' positions differ");
    if (input.images.empty()) continue;
    auto encoded = vision->Encode(input.images, go_on);
    if (!encoded) {
      encode_refused_for_room_ = vision->capacity_refused();
      return Error(encoded.error());
    }
    rows[i] = std::move(*encoded);
    for (std::size_t k = 0; k < input.images.size(); ++k)
      media[i].push_back(
          {.first = input.media_first[k],
           .rows = input.images[k]->rows,
           .values = rows[i][k],
           .digest = input.images[k]->digest,
           .bidirectional = vision->contract(input.images[k]->encoder).spans != VisionSpans::kNone,
           .grid_w = input.images[k]->grid_w,
           .grid_h = input.images[k]->grid_h,
           .sequential = vision->contract(input.images[k]->encoder).audio});
  }
  // The encoder's geometry may have changed: the pipeline's closures are
  // the union again.
  return RefreshClosures();
}

Status EnginePipeline::RunTokenStage(std::span<const PipelineInput> inputs,
                                     std::span<const std::vector<Llm::PromptMedia>> media,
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
  // Every request's branch keeps no live state past its token work: cleared
  // while the request still holds the stream (a cohort of several active slots
  // needs it), which zeroes and invalidates its extents into reclaimable kept
  // backing (kept_state(), priority-0 free victims) so the next request reuses
  // the backing without VMM churn, then the lease ends.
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
      auto port = typed_->ExternalPort(static_cast<std::uint32_t>(i) * per_owner_);
      if (!port) return settle(Error(port.error()));
      const std::uint64_t row = std::uint64_t{edge.width} * 4;
      const std::uint64_t needed = std::uint64_t{ExportedRows(inputs[i])} * row;
      const std::uint64_t typed = std::uint64_t{TypedRows(inputs[i])} * row;
      if (port->bytes != typed || typed < needed)
        return settle(Error("a request's tap rows differ from its typed port"));
      // A geometry larger than the request: its rows past the exported ones
      // are zero (finite, which the typed stage's masks and zero pooling
      // weights rely on), written on the stream before the export's jobs.
      if (typed > needed) {
        const auto tail = port->address + needed;
        const auto bytes = typed - needed;
        auto zeroed = node_.Job(
            request_closure_,
            [tail, bytes](providers::NativeStream native) {
              // NOLINTNEXTLINE(performance-no-int-to-ptr)
              return providers::FillAsync(native, reinterpret_cast<void*>(tail), 0,
                                          static_cast<std::size_t>(bytes))
                             .ok()
                         ? scheduler::JobResult::kQueued
                         : scheduler::JobResult::kUnknown;
            },
            "zeroing a typed port's padding rows", stream);
        if (!zeroed) return settle(Error(zeroed.error()));
      }
      port->bytes = needed;
      exports.push_back({.branch = branches[i],
                         .tokens = inputs[i].tokens,
                         .rows = inputs[i].rows,
                         .port = *port,
                         .media = i < media.size() ? std::span<const Llm::PromptMedia>(media[i])
                                                   : std::span<const Llm::PromptMedia>(),
                         .side = inputs[i].side});
    }
    return settle(hidden_(*token_, edge, exports, go_on));
  }
  // A tokens edge: the prompts' prefill joined in waves, then their
  // generations joined.
  if (std::ranges::any_of(media, [](const auto& one) { return !one.empty(); }))
    return settle(Error("a tokens edge's prompts take no media rows"));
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
    if (auto finished = session->Finish(); !finished) {
    }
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
  encode_refused_for_room_ = false;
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
    // Images enter a token stage's prompt only (a request edge has none).
    if (!input.images.empty() && edge.kind == spec::PipelineEdgeKind::kRequest)
      return Error("a request edge's pipeline takes no images");
    switch (edge.kind) {
      case spec::PipelineEdgeKind::kTap:
        if (input.tokens.empty() || !RowsWithin(input) || ExportedRows(input) == 0 ||
            TypedRows(input) < ExportedRows(input) ||
            input.typed_ports.size() != input.typed_port_bytes.size())
          return Error("a request's prompt, exported rows or typed ports are invalid");
        owners[i] = {.rows = TypedRows(input),
                     .staged = {},
                     .ports = input.typed_ports,
                     .port_bytes = input.typed_port_bytes};
        break;
      case spec::PipelineEdgeKind::kTokens:
        if (input.tokens.empty() || input.max_tokens == 0)
          return Error("a speech request needs a prompt and a generation bound");
        break;
      case spec::PipelineEdgeKind::kRequest:
        if (input.input.empty() || input.input_rows == 0)
          return Error("a request edge needs the request's typed input");
        owners[i] = {.rows = input.input_rows, .staged = input.input, .shape = input.input_shape};
        break;
      case spec::PipelineEdgeKind::kCarry:
        return Error("a pipeline's first edge carries nothing");
    }
  }
  // The requests' images first (their encoder takes its own leases and
  // may install a geometry), their rows held until the token work ended.
  std::vector<std::vector<std::vector<float>>> media_rows;
  std::vector<std::vector<Llm::PromptMedia>> media;
  const auto seconds_since = [](std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  };
  last_encode_seconds_ = last_token_seconds_ = 0;
  if (edge.kind != spec::PipelineEdgeKind::kRequest) {
    const auto start = std::chrono::steady_clock::now();
    if (auto encoded = EncodeMedia(inputs, media_rows, media, go_on); !encoded)
      return Error(encoded.error());
    last_encode_seconds_ = seconds_since(start);
  }
  if (edge.kind == spec::PipelineEdgeKind::kTap || edge.kind == spec::PipelineEdgeKind::kRequest)
    if (auto installed = InstallBatch(owners); !installed) return Error(installed.error());
  if (edge.kind != spec::PipelineEdgeKind::kRequest) {
    const auto start = std::chrono::steady_clock::now();
    if (auto ran = RunTokenStage(inputs, media, generated, go_on); !ran) return Error(ran.error());
    last_token_seconds_ = seconds_since(start);
  }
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

namespace {

std::expected<std::int32_t, std::string> Chosen(
    std::span<const float> logits, const std::optional<execution::SamplingParams>& p,
    const execution::SamplingKey& key, std::vector<execution::SamplingCandidate>& scratch) {
  auto chosen = p ? execution::Sample(logits, *p, key, scratch) : execution::Greedy(logits);
  if (!chosen)
    return Error(
        std::format("a frame's code logits: {}", execution::SamplingErrorName(chosen.error())));
  return *chosen;
}

}  // namespace

std::expected<std::int32_t, std::string> ChooseFrameCode0(
    std::span<const float> logits, const FrameRules& rules, const FrameChoice& choice,
    const std::vector<bool>& seen, std::uint32_t frame, std::vector<float>& scratch,
    std::vector<execution::SamplingCandidate>& candidates) {
  if (seen.size() != logits.size()) return Error("a frame step's logits differ from its codes");
  if (!(choice.repetition_penalty > 0.0F)) return Error("a repetition penalty is positive");
  scratch.assign(logits.begin(), logits.end());
  const bool penalize = choice.repetition_penalty != 1.0F;
  for (std::size_t c = 0; c < scratch.size(); ++c) {
    const auto code = static_cast<std::int32_t>(c);
    if (code == rules.eos ? frame < rules.min_frames
                          : code >= rules.suppress_first && code < rules.suppress_end) {
      scratch[c] = -std::numeric_limits<float>::infinity();
      continue;
    }
    if (penalize && seen[c]) {
      float& v = scratch[c];
      v = v > 0 ? v / choice.repetition_penalty : v * choice.repetition_penalty;
    }
  }
  return Chosen(scratch, choice.code0, {.seed = choice.seed, .stream = 0, .position = frame},
                candidates);
}

std::array<std::int32_t, execution::kSampleRowWords> FrameCodeRow(const FrameChoice& choice,
                                                                  std::uint32_t frame,
                                                                  std::uint32_t codebook,
                                                                  std::int32_t forced) {
  return execution::PackSampleRow(
      choice.codes.value_or(execution::SamplingParams{.temperature = 0}),
      {.seed = choice.seed, .stream = codebook, .position = frame}, forced);
}

std::vector<CodecChunk> CodecChunks(std::uint32_t frames, std::uint32_t chunk,
                                    std::uint32_t context) {
  std::vector<CodecChunk> out;
  if (chunk == 0) return out;
  for (std::uint32_t start = 0; start < frames;) {
    const std::uint32_t end = std::min(frames, start + std::min(chunk, frames - start));
    // upstream's: the whole context only once the chunk starts past it.
    const std::uint32_t ctx = start > context ? context : start;
    out.push_back({.first = start - ctx, .frames = end - start + ctx, .context = ctx});
    start = end;
  }
  return out;
}

// A typed install (a new geometry's room) or run (under the batch's lease)
// refused for room, its refusal cleared before the call: what a geometry
// fell short, or for a run (which measures no shortfall) the stage's
// closure (its weights and activations), relieved like a token step's
// refusal, at each member's progress `reached`.
std::uint64_t EnginePipeline::TypedRefusedBytes() const {
  if (!typed_ || !typed_->capacity_refused()) return 0;
  std::uint64_t short_by = typed_->refused_geometry_bytes();
  if (short_by == 0) short_by = typed_->weight_read_bytes() + typed_->activations_needed();
  return std::max<std::uint64_t>(short_by, 1);
}

void EnginePipeline::NoteTypedRefusal(std::vector<std::uint64_t> reached) {
  const auto short_by = TypedRefusedBytes();
  if (!short_by) return;
  frames_refused_bytes_ = std::max(frames_refused_bytes_, short_by);
  frames_room_bytes_ = std::max(frames_room_bytes_, short_by);
  frames_reached_ = std::move(reached);
}

std::expected<std::vector<FrameOutput>, std::string> EnginePipeline::RunFrames(
    std::span<const FrameInput> inputs, const FrameRules& rules,
    const std::function<bool()>& go_on) {
  frames_refused_bytes_ = 0;
  frames_room_bytes_ = 0;
  frames_reached_.clear();
  if (!typed_ || stages_.edges.empty() || !token_) return Error("pipeline before setup");
  const auto& edge = stages_.edges.front();
  if (edge.kind != spec::PipelineEdgeKind::kTap)
    return Error("a frame generation needs a token stage's tap edge");
  if (inputs.empty()) return Error("a frame batch needs a request");
  if (inputs.size() > batch_capacity())
    return Error(std::format("a batch of {} requests: the typed graph and token slots hold {}",
                             inputs.size(), batch_capacity()));
  const auto stream = token_->paged().stream();
  if (node_.InRequest(stream)) return Error("a frame batch opens its own request leases");
  const std::uint32_t groups = rules.groups;
  if (groups < 2 || !rules.row || rules.suppress_first > rules.suppress_end)
    return Error("frame rules need two codebooks or more and a row builder");
  for (const auto& input : inputs)
    if (input.tokens.empty() || input.side.size() % input.tokens.size() != 0 ||
        input.max_frames == 0 ||
        std::uint64_t{input.tokens.size()} + input.max_frames > token_->context())
      return Error("a frame request's prompt, side IDs or frame bound do not fit its context");
  const std::size_t n = inputs.size();
  // One owner of the batch's rows: row i request i's tap row, frame i of
  // its code-0 port (I32 [1, n]) and of each block of its sampling rows
  // (I32 [12, (groups - 1) n], block g every request's code g + 1), both
  // restaged before every frame. The stage attends inside each frame alone
  // (its blocks), so the batch's requests share its every launch, and it
  // chooses a frame's codes 1..groups-1 itself: one run a frame (P6a-2h).
  std::vector<std::vector<std::int32_t>> codes(n, std::vector<std::int32_t>(groups, 0));
  const std::size_t chosen_rows = std::size_t{groups - 1} * n;
  std::array<std::vector<std::byte>, 2> bytes{
      std::vector<std::byte>(n * sizeof(std::int32_t)),
      std::vector<std::byte>(chosen_rows * execution::kSampleRowWords * sizeof(std::int32_t))};
  const std::array<components::SpatialInput, 2> ports{
      components::SpatialInput{.owner = 0,
                               .slot = 0,
                               .shape = {1, static_cast<std::uint32_t>(n), 1, 1},
                               .encoding = format::Encoding::kI32},
      components::SpatialInput{.owner = 0,
                               .slot = 1,
                               .shape = {static_cast<std::uint32_t>(execution::kSampleRowWords),
                                         static_cast<std::uint32_t>(chosen_rows), 1, 1},
                               .encoding = format::Encoding::kI32}};

  const std::array owners{PipelineOwner{
      .rows = static_cast<std::uint32_t>(n), .staged = {}, .ports = ports, .port_bytes = bytes}};
  typed_->ClearCapacityRefusal();
  if (auto installed = InstallBatch(owners); !installed) {
    NoteTypedRefusal(std::vector<std::uint64_t>(n, 0));
    return Error(installed.error());
  }
  std::vector<Llm::Branch*> branches;
  std::vector<engine::HiddenPort> taps;
  const std::uint64_t row = std::uint64_t{edge.width} * sizeof(float);
  auto port = typed_->ExternalPort(0);
  if (!port) return Error(port.error());
  if (port->bytes != row * n) return Error("the frame batch's tap rows differ from its typed port");
  for (std::size_t i = 0; i < n; ++i) {
    auto branch = token_->branch(i);
    if (!branch) return Error(branch.error());
    branches.push_back(*branch);
    taps.push_back({.address = port->address + (row * i), .bytes = row, .owner = port->owner});
  }
  if (auto selected = token_->SelectBranches(branches); !selected) return Error(selected.error());
  // Every branch keeps nothing past the batch: cleared under a lease of
  // the stream, then its state backing released outside it.
  const auto settle = [&](Status result) -> Status {
    if (!node_.InRequest(stream)) {
      Status begun = RefreshClosures();
      if (begun) begun = node_.BeginRequest(stream, request_closure_, "a frame batch's end");
      if (!begun && result) result = begun;
    }
    for (auto* branch : branches)
      if (auto cleared = branch->Clear(); !cleared && result) result = cleared;
    if (node_.InRequest(stream))
      if (auto ended = node_.EndRequest(stream); !ended && result) result = ended;
    if (!node_.InRequest(stream))
      for (auto* branch : branches)
        if (auto released = branch->ReleaseIdleState(); !released && result) result = released;
    return result;
  };
  const auto fail = [&](std::string what) { return Error(settle(Error(std::move(what))).error()); };
  using FrameClock = std::chrono::steady_clock;
  const auto seconds_since = [](FrameClock::time_point start) {
    return std::chrono::duration<double>(FrameClock::now() - start).count();
  };
  std::vector<FrameOutput> out(n);
  const auto stage_frame = [&] {
    for (std::size_t i = 0; i < n; ++i) {
      std::memcpy(bytes[0].data() + (i * sizeof(std::int32_t)), codes[i].data(),
                  sizeof(std::int32_t));
      for (std::uint32_t g = 0; g + 1 < groups; ++g) {
        const auto row = FrameCodeRow(inputs[i].choice, out[i].frames, g + 1);
        std::memcpy(bytes[1].data() + (((g * n) + i) * sizeof(row)), row.data(), sizeof(row));
      }
    }
  };
  const auto reached = [&] {
    std::vector<std::uint64_t> frames;
    frames.reserve(out.size());
    for (const auto& o : out) frames.push_back(o.frames);
    return frames;
  };
  std::vector<std::vector<float>> logits(n);
  std::vector<float> scratch;
  std::vector<execution::SamplingCandidate> candidates;
  std::vector<std::vector<bool>> seen(n, std::vector<bool>(token_->logit_width(), false));
  std::vector<bool> active(n, true);
  // One token-stage unit: each active request's side step (the prompt
  // first), joined, under one lease; each one's last row's logits kept.
  const auto step = [&](bool first) -> Status {
    const auto start = FrameClock::now();
    // The request's closure as the branches' state now stands (their live
    // state grew inside the previous lease, which refreshed only that one).
    if (auto refreshed = RefreshClosures(); !refreshed) return refreshed;
    if (auto begun = node_.BeginRequest(stream, request_closure_, "a frame batch's token step");
        !begun)
      return begun;
    std::vector<std::unique_ptr<Llm::PromptSession>> sessions;
    std::vector<std::size_t> of;
    std::vector<std::array<Llm::PromptMedia, 1>> media_storage(n);
    for (std::size_t i = 0; i < n; ++i) {
      if (!active[i]) continue;
      std::vector<std::int32_t> side;
      std::vector<std::int32_t> token;
      std::span<const Llm::PromptMedia> media;
      if (first && !inputs[i].prompt_embeddings.empty()) {
        media_storage[i][0] = Llm::PromptMedia{
            .first = 0,
            .rows = static_cast<std::uint32_t>(inputs[i].tokens.size()),
            .values = inputs[i].prompt_embeddings,
            .bidirectional = false,
            .sequential = true,
        };
        media = media_storage[i];
      } else if (first && inputs[i].speaker_row && !inputs[i].speaker_embedding.empty()) {
        media_storage[i][0] = Llm::PromptMedia{
            .first = *inputs[i].speaker_row,
            .rows = 1,
            .values = inputs[i].speaker_embedding,
            .bidirectional = false,
            .sequential = true,
        };
        media = media_storage[i];
      }
      if (!first) {
        side = rules.row(codes[i], inputs[i].trailing, out[i].frames - 1);
        token = {codes[i][0]};
      }
      auto begun =
          first ? branches[i]->BeginSideStep(inputs[i].tokens, inputs[i].side, taps[i], true, media)
                : branches[i]->BeginSideStep(token, side, taps[i], false);
      if (!begun) {
        auto finished = FinishPrompts(sessions, Error(begun.error()));
        if (auto ended = node_.EndRequest(stream); !ended) {
        }
        return finished;
      }
      sessions.push_back(std::move(*begun));
      of.push_back(i);
    }
    Status ran = RunPrompts(*token_, sessions, go_on);
    // Refused for room (its state's growth, before dispatch: a unit of this
    // step that failed with its branch's state refused, the step's own
    // refusal or its wave's reservation): what the refused step asked for,
    // and room for the rerun to grow past where it stopped: as much again
    // as each active member's state holds now (to its frame bound at most),
    // so that reruns grow the room geometrically instead of a step at a
    // time, never asking ahead for frames no member has reached. Noted
    // before settle clears them.
    if (!ran) {
      bool refused = false;
      for (std::size_t k = 0; k < sessions.size(); ++k) {
        const auto* branch = branches[of[k]];
        if (!sessions[k]->last_unit_result() &&
            (branch->capacity_refused() || token_->StateCapacityRefused(*branch))) {
          refused = true;
          frames_refused_bytes_ = std::max<std::uint64_t>(
              {frames_refused_bytes_, token_->RefusedBytes(*branch), std::uint64_t{1}});
        }
      }
      if (refused) {
        std::uint64_t more = 0;
        for (std::size_t i = 0; i < n; ++i) {
          if (!active[i]) continue;
          const std::uint64_t rows = inputs[i].tokens.size() + out[i].frames;
          const std::uint64_t held = token_->StateBytes(*branches[i]);
          const std::uint64_t left =
              inputs[i].max_frames - std::min(out[i].frames, inputs[i].max_frames);
          const std::uint64_t per_row = held / std::max<std::uint64_t>(rows, 1);
          more +=
              std::min(held, left != 0 && per_row > std::numeric_limits<std::uint64_t>::max() / left
                                 ? held
                                 : per_row * left);
        }
        frames_room_bytes_ = std::max(frames_refused_bytes_, more);
        frames_reached_ = reached();
      }
    }
    // A cancel stops its sessions without an error (done, no logits).
    if (go_on && !go_on()) ran = Error("cancelled");
    if (ran)
      for (std::size_t k = 0; k < sessions.size(); ++k) {
        logits[of[k]] = sessions[k]->last();
        if (logits[of[k]].size() != token_->logit_width())
          ran = Error("a frame step returned no logits row");
      }
    ran = FinishPrompts(sessions, ran);
    if (auto ended = node_.EndRequest(stream); !ended && ran) ran = ended;
    ++frame_counters_.token_steps;
    frame_counters_.token_seconds += seconds_since(start);
    return ran;
  };
  // Each active request's code 0, or its end (EOS).
  const auto choose = [&]() -> Status {
    for (std::size_t i = 0; i < n; ++i) {
      if (!active[i]) continue;
      auto code = ChooseFrameCode0(logits[i], rules, inputs[i].choice, seen[i], out[i].frames,
                                   scratch, candidates);
      if (!code) return Error(code.error());
      if (*code == rules.eos) {
        out[i].ended = true;
        active[i] = false;
        continue;
      }
      seen[i][static_cast<std::size_t>(*code)] = true;
      std::ranges::fill(codes[i], 0);
      codes[i][0] = *code;
    }
    return {};
  };
  if (auto ran = step(true); !ran) return fail(ran.error());
  if (auto chose = choose(); !chose) return fail(chose.error());
  while (std::ranges::any_of(active, [](bool a) { return a; })) {
    if (go_on && !go_on()) return fail("cancelled");
    // A request its client left generates nothing more.
    for (std::size_t i = 0; i < n; ++i)
      if (active[i] && inputs[i].go_on && !inputs[i].go_on()) active[i] = false;
    if (!std::ranges::any_of(active, [](bool a) { return a; })) break;
    // The frame's codes 1..groups-1: one run of the typed stage, which
    // chooses them on the device (an ended request's rows are its last
    // frame's, their codes unread).
    const auto start = FrameClock::now();
    stage_frame();
    const auto install = FrameClock::now();
    typed_->ClearCapacityRefusal();
    if (auto installed = InstallBatch(owners); !installed) {
      NoteTypedRefusal(reached());
      return fail(installed.error());
    }
    frame_counters_.typed_install_seconds += seconds_since(install);
    results_->assign(1, {});
    std::string digest;
    const auto run = FrameClock::now();
    typed_->ClearCapacityRefusal();
    if (auto ran = typed_->Run(digest, go_on); !ran) {
      NoteTypedRefusal(reached());
      return fail(ran.error());
    }
    frame_counters_.typed_run_seconds += seconds_since(run);
    ++frame_counters_.typed_runs;
    if (results_->size() != 1) return fail("the typed stage returned another batch");
    {
      // [1, (groups - 1) n, vocab + 2] WHCN: block g every request's code
      // g + 1, row (g n + i)'s channel c at (g n + i) + (groups - 1) n c;
      // the code at channel vocab, its status (0, or 1 + the
      // SamplingError) after it.
      const auto& values = results_->front().values;
      if (chosen_rows == 0 || values.size() % chosen_rows != 0 || values.size() / chosen_rows < 3)
        return fail("the typed stage returned no codes of a frame");
      const std::size_t vocab = (values.size() / chosen_rows) - 2;
      for (std::size_t i = 0; i < n; ++i) {
        if (!active[i]) continue;
        for (std::uint32_t g = 0; g + 1 < groups; ++g) {
          const std::size_t at = (std::size_t{g} * n) + i;
          const float code = values[at + (chosen_rows * vocab)];
          const float status = values[at + (chosen_rows * (vocab + 1))];
          if (status != 0.0F) {
            const auto error = static_cast<std::uint8_t>(status - 1.0F);
            return fail(std::format(
                "a frame's code logits: {}",
                status >= 1.0F && status <= 3.0F
                    ? execution::SamplingErrorName(static_cast<execution::SamplingError>(error))
                    : std::string_view("an unknown sampling status")));
          }
          if (!(code >= 0.0F) || code >= static_cast<float>(vocab) || code != std::floor(code))
            return fail("the typed stage chose a code outside its codebook");
          codes[i][g + 1] = static_cast<std::int32_t>(code);
        }
      }
    }
    results_->clear();
    frame_counters_.typed_seconds += seconds_since(start);
    for (std::size_t i = 0; i < n; ++i) {
      if (!active[i]) continue;
      out[i].codes.insert(out[i].codes.end(), codes[i].begin(), codes[i].end());
      ++out[i].frames;
      ++frame_counters_.frames;
      if (out[i].frames == inputs[i].max_frames) active[i] = false;
    }
    if (!std::ranges::any_of(active, [](bool a) { return a; })) break;
    if (frame_hook_)
      if (auto hooked =
              frame_hook_(branches, std::ranges::max(out, {}, &FrameOutput::frames).frames);
          !hooked)
        return fail(hooked.error());
    if (auto ran = step(false); !ran) return fail(ran.error());
    if (auto chose = choose(); !chose) return fail(chose.error());
  }
  if (auto settled = settle({}); !settled) return Error(settled.error());
  ++batches_;
  requests_ += n;
  return out;
}

bool EnginePipeline::decodes_frames() const {
  return stages_.edges.size() >= 2 && stages_.edges.front().kind == spec::PipelineEdgeKind::kTap &&
         stages_.edges[1].kind == spec::PipelineEdgeKind::kTokens;
}

std::expected<std::vector<std::vector<float>>, std::string> EnginePipeline::DecodeFrames(
    std::span<const FrameOutput> frames, std::uint32_t groups, const std::function<bool()>& go_on) {
  if (!typed_) return Error("pipeline before setup");
  if (!decodes_frames()) return Error("the pipeline has no codec after its frame loop");
  if (groups == 0) return Error("a frame has codes");
  if (node_.InRequest(paged().stream())) return Error("a decode opens its own request leases");
  // upstream's Qwen3TTSTokenizerV2Decoder.chunked_decode defaults.
  constexpr std::uint32_t kChunk = 300;
  constexpr std::uint32_t kContext = 25;
  struct Piece {
    std::size_t request = 0;
    CodecChunk chunk;
  };
  std::vector<Piece> pieces;
  for (std::size_t r = 0; r < frames.size(); ++r) {
    if (frames[r].codes.size() != std::size_t{frames[r].frames} * groups)
      return Error("a request's frames are not its codes");
    for (const auto& chunk : CodecChunks(frames[r].frames, kChunk, kContext))
      pieces.push_back({.request = r, .chunk = chunk});
  }
  std::vector<std::vector<float>> out(frames.size());
  const auto start = std::chrono::steady_clock::now();
  const std::size_t room = components::kMaxSpatialOwners;
  for (std::size_t first = 0; first < pieces.size(); first += room) {
    if (go_on && !go_on()) return Error("cancelled");
    const std::size_t count = std::min(room, pieces.size() - first);
    std::vector<PipelineOwner> owners(count);
    for (std::size_t k = 0; k < count; ++k) {
      const auto& [r, chunk] = pieces[first + k];
      const auto bytes = std::as_bytes(std::span(frames[r].codes))
                             .subspan(std::size_t{chunk.first} * groups * sizeof(std::int32_t),
                                      std::size_t{chunk.frames} * groups * sizeof(std::int32_t));
      owners[k] = {.rows = chunk.frames * groups,
                   .staged = bytes,
                   .shape = components::SpatialShape{groups, chunk.frames, 1, 1},
                   .segment = 1};
    }
    // A codec geometry or run refused for room is past each member's every
    // frame: its progress is its frames plus the pieces decoded.
    std::vector<std::uint64_t> all;
    for (const auto& f : frames) all.push_back(std::uint64_t{f.frames} + 1 + first);
    typed_->ClearCapacityRefusal();
    if (auto installed = InstallBatch(owners); !installed) {
      NoteTypedRefusal(all);
      return Error(installed.error());
    }
    results_->assign(count, {});
    std::string digest;
    typed_->ClearCapacityRefusal();
    if (auto ran = typed_->Run(digest, go_on); !ran) {
      NoteTypedRefusal(all);
      return Error(ran.error());
    }
    if (results_->size() != count) return Error("the codec returned another batch");
    for (std::size_t k = 0; k < count; ++k) {
      const auto& [r, chunk] = pieces[first + k];
      auto& values = (*results_)[k].values;
      if (values.empty() || values.size() % chunk.frames != 0)
        return Error("the codec's waveform is not whole frames");
      const std::size_t per_frame = values.size() / chunk.frames;
      out[r].insert(out[r].end(),
                    values.begin() + static_cast<std::ptrdiff_t>(per_frame * chunk.context),
                    values.end());
    }
    results_->clear();
  }
  ++frame_counters_.decodes;
  frame_counters_.decode_seconds +=
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  return out;
}

std::expected<std::vector<PipelineOutput>, std::string> EnginePipeline::RunSegment(
    std::span<const PipelineOwner> owners, const std::function<bool()>& go_on) {
  frames_refused_bytes_ = frames_room_bytes_ = 0;
  frames_reached_.clear();
  if (!bound_ || !typed_) return Error("pipeline is not bound");
  if (owners.empty() || owners.size() > components::kMaxSpatialOwners)
    return Error("a typed segment batch takes 1 to kMaxSpatialOwners owners");
  if (node_.InRequest(paged().stream())) return Error("a segment run opens its own request leases");
  typed_->ClearCapacityRefusal();
  if (auto installed = InstallBatch(owners); !installed) {
    NoteTypedRefusal({});
    return Error(installed.error());
  }
  results_->assign(owners.size(), {});
  std::string digest;
  typed_->ClearCapacityRefusal();
  if (auto ran = typed_->Run(digest, go_on); !ran) {
    NoteTypedRefusal({});
    return Error(ran.error());
  }
  if (results_->size() != owners.size()) return Error("the segment returned another batch size");
  std::vector<PipelineOutput> out = std::move(*results_);
  results_->clear();
  return out;
}

std::expected<std::vector<PipelineOutput>, std::string> EnginePipeline::RunCombined(
    const CombinedBatch& batch, const std::function<bool()>& go_on) {
  if (!bound_ || !typed_ || !combined_layout_ || !combined_request_ || !combined_geometry_)
    return Error("pipeline is not bound for combined execution");
  if (batch.owners == 0 || batch.owners > components::kMaxSpatialOwners || batch.sequence.empty())
    return Error("a combined batch takes 1 to kMaxSpatialOwners owners and a nonempty sequence");
  if (node_.InRequest(paged().stream()))
    return Error("a combined run opens its own request leases");
  typed_->ClearCapacityRefusal();
  const auto layout = combined_layout_(batch);
  if (const auto installed = typed_->request_layout(); installed && *installed == layout) {
    auto request = combined_request_(batch, results_);
    if (!request) return Error(request.error());
    if (auto replaced = typed_->ReplaceRequest(std::move(*request)); !replaced)
      return Error(replaced.error());
  } else {
    auto geometry = combined_geometry_(batch, results_);
    if (!geometry) {
      auto evicted = typed_->EvictCachedGeometries();
      if (!evicted) return Error(evicted.error());
      if (*evicted) geometry = combined_geometry_(batch, results_);
    }
    if (!geometry) return Error(geometry.error());
    if (auto replaced = typed_->ReplaceGeometry(std::move(*geometry)); !replaced)
      return Error(replaced.error());
    if (auto refreshed = RefreshClosures(); !refreshed) return Error(refreshed.error());
  }
  results_->assign(batch.owners, {});
  std::string digest;
  typed_->ClearCapacityRefusal();
  if (auto ran = typed_->Run(digest, go_on); !ran) return Error(ran.error());
  if (results_->size() != batch.owners)
    return Error("the combined run returned another batch size");
  std::vector<PipelineOutput> out = std::move(*results_);
  results_->clear();
  return out;
}

Status EnginePipeline::RunCombinedLoop(
    const CombinedBatch& batch, std::size_t loop_stage,
    const std::function<bool(std::span<const std::span<const float>> owner_logits,
                             std::vector<engine::StagedExecution::LoopPortUpdate>& next_ports)>&
        on_step,
    const std::function<bool()>& go_on) {
  if (batch.sequence.empty() || batch.sequence.back() != loop_stage || !on_step)
    return Error("a combined loop batch has invalid owners, sequence, or callback");
  return RunCombinedLoopMulti(
      batch,
      [&](std::size_t /*current_stage*/, std::span<const std::span<const float>> owner_logits,
          std::vector<engine::StagedExecution::LoopPortUpdate>& next_ports,
          std::size_t& next_stage) -> bool {
        next_stage = loop_stage;
        return on_step(owner_logits, next_ports);
      },
      go_on);
}

Status EnginePipeline::RunCombinedLoopMulti(
    const CombinedBatch& batch,
    const std::function<bool(std::size_t current_stage,
                             std::span<const std::span<const float>> owner_logits,
                             std::vector<engine::StagedExecution::LoopPortUpdate>& next_ports,
                             std::size_t& next_stage)>& on_step,
    const std::function<bool()>& go_on) {
  if (!bound_ || !typed_ || !combined_layout_ || !combined_request_ || !combined_geometry_)
    return Error("pipeline is not bound for combined execution");
  if (batch.owners == 0 || batch.owners > components::kMaxSpatialOwners || batch.sequence.empty() ||
      !on_step)
    return Error("a combined loop batch has invalid owners, sequence, or callback");
  if (node_.InRequest(paged().stream()))
    return Error("a combined loop opens its own request lease");
  typed_->ClearCapacityRefusal();
  const auto layout = combined_layout_(batch);
  if (const auto installed = typed_->request_layout(); installed && *installed == layout) {
    auto request = combined_request_(batch, results_);
    if (!request) return Error(request.error());
    if (auto replaced = typed_->ReplaceRequest(std::move(*request)); !replaced)
      return Error(replaced.error());
  } else {
    auto geometry = combined_geometry_(batch, results_);
    if (!geometry) {
      auto evicted = typed_->EvictCachedGeometries();
      if (!evicted) return Error(evicted.error());
      if (*evicted) geometry = combined_geometry_(batch, results_);
    }
    if (!geometry) return Error(geometry.error());
    if (auto replaced = typed_->ReplaceGeometry(std::move(*geometry)); !replaced)
      return Error(replaced.error());
    if (auto refreshed = RefreshClosures(); !refreshed) return Error(refreshed.error());
  }
  results_->assign(batch.owners, {});
  typed_->ClearCapacityRefusal();
  const std::uint32_t n = batch.owners;
  using ObservedSpecs = std::vector<std::pair<std::uint64_t, format::Encoding>>;
  std::vector<std::optional<ObservedSpecs>> stage_specs(batch.stages.size());
  const auto ensure_specs =
      [&](std::size_t st) -> std::expected<const ObservedSpecs*, std::string> {
    if (st >= stage_specs.size()) return Error("combined loop stage out of range");
    if (stage_specs[st]) return &*stage_specs[st];
    auto specs = typed_->StageObservedOutputs(st);
    if (!specs) return Error(specs.error());
    if (specs->size() != n)
      return Error(
          "a combined loop stage must have exactly one host-observed F32 output per owner");
    for (const auto& [bytes, enc] : *specs) {
      if (enc != format::Encoding::kF32 || bytes == 0 || bytes % sizeof(float) != 0)
        return Error("a combined loop host-observed output must be non-empty F32");
    }
    stage_specs[st] = std::move(*specs);
    return &*stage_specs[st];
  };
  const std::size_t initial_stage = batch.sequence.back();
  if (auto ok = ensure_specs(initial_stage); !ok) return Error(ok.error());
  std::vector<std::span<const float>> views(n);
  std::string callback_error;
  auto status = typed_->RunLoopMulti(
      initial_stage,
      [&](std::size_t current_stage, std::span<const std::byte> observed,
          std::vector<engine::StagedExecution::LoopPortUpdate>& next_ports,
          std::size_t& next_stage) -> bool {
        auto specs = ensure_specs(current_stage);
        if (!specs) {
          callback_error = specs.error();
          return false;
        }
        std::size_t at = 0;
        for (std::size_t i = 0; i < n; ++i) {
          const auto exact_bytes = static_cast<std::size_t>((*specs)->at(i).first);
          if (at + exact_bytes > observed.size()) {
            callback_error = "combined loop observed output shorter than expected";
            return false;
          }
          const auto* ptr = reinterpret_cast<const float*>(observed.data() + at);
          views[i] = std::span<const float>(ptr, exact_bytes / sizeof(float));
          at += static_cast<std::size_t>(Rounded(exact_bytes));
        }
        const bool cont = on_step(current_stage, views, next_ports, next_stage);
        if (cont) {
          if (auto next_ok = ensure_specs(next_stage); !next_ok) {
            callback_error = next_ok.error();
            return false;
          }
        }
        return cont;
      },
      go_on);
  if (!status) return status;
  if (!callback_error.empty()) return Error(std::move(callback_error));
  return {};
}

namespace {

std::uint32_t RoundUp(std::uint32_t n, std::uint32_t unit) {
  return static_cast<std::uint32_t>((std::uint64_t{n} + unit - 1) / unit * unit);
}
api::Error DecisionFailure(int status, std::string message, std::string type = "server_error") {
  api::Error e;
  e.status = status;
  e.type = std::move(type);
  e.message = std::move(message);
  return e;
}
}  // namespace

std::expected<EngineDecision::Prepared, api::Error> EngineDecision::Prepare(
    const api::SystemOneRequest& request, RequestMemory* memory) {
  const auto* form = spec::DecisionTemplateOf(architecture());
  if (form == nullptr || token() == nullptr || stages().edges.empty() ||
      stages().edges.front().kind != spec::PipelineEdgeKind::kTap)
    return std::unexpected(
        DecisionFailure(400, std::format("model '{}' has no decision record template", name()),
                        "invalid_model_type"));
  // upstream's max_length, within what the token stage holds.
  const auto context = static_cast<std::uint32_t>(std::min<std::uint64_t>(
      form->max_length, std::max<std::uint64_t>(token()->usable_context(), 1)));
  const auto refused = [](std::string message, std::string param = "images") {
    auto e = DecisionFailure(400, std::move(message), "invalid_request_error");
    e.param = std::move(param);
    return std::unexpected(std::move(e));
  };
  // Each image's rows from its header (upstream's processor fits it to its
  // grid; the native fit is the encoder's image.input contract), and each
  // audio clip's window spans from its header (PlanAudio), so the record's
  // length is known before any pixel or sample is decoded.
  const VisionLlm* vision = nullptr;
  if (!request.images.empty() || !request.audio.empty())
    vision = dynamic_cast<const VisionLlm*>(token());
  std::vector<std::uint32_t> image_rows;
  std::vector<chat::ImageShape> shapes;
  if (!request.images.empty()) {
    if (vision == nullptr || vision->image() == nullptr)
      return refused(std::format(
          "model '{}' takes no images (its entry configures no vision encoder)", name()));
    if (form->media_begin.empty() || vision->image()->begin != form->media_begin ||
        vision->image()->end != form->media_end)
      return refused(std::format(
          "model '{}': its encoder wraps an image in other texts than its record's", name()));
    for (std::size_t i = 0; i < request.images.size(); ++i) {
      const auto& bytes = request.images[i].bytes;
      auto shape =
          chat::InspectImage(bytes, bytes.size(), std::numeric_limits<std::uint64_t>::max());
      if (!shape) return refused(std::format("images[{}]: {}", i, shape.error()));
      auto rows = vision->RowsOf(shape->width, shape->height);
      if (!rows) return refused(std::format("images[{}]: {}", i, rows.error()));
      shapes.push_back(*shape);
      image_rows.push_back(*rows);
    }
  }
  std::vector<AudioPlan> audio_plans;
  std::vector<std::vector<std::uint32_t>> audio_rows;
  if (!request.audio.empty()) {
    if (vision == nullptr || vision->audio() == nullptr)
      return refused(
          std::format("model '{}' takes no audio (its entry configures no audio encoder)", name()),
          "audio");
    if (form->audio_begin.empty() || vision->audio()->begin != form->audio_begin ||
        vision->audio()->end != form->audio_end)
      return refused(
          std::format("model '{}': its encoder wraps audio in other texts than its record's",
                      name()),
          "audio");
    audio_plans.reserve(request.audio.size());
    audio_rows.reserve(request.audio.size());
    for (std::size_t i = 0; i < request.audio.size(); ++i) {
      auto plan = PlanAudio(*vision->audio(), request.audio[i].bytes);
      if (!plan) return refused(std::format("audio[{}]: {}", i, plan.error()), "audio");
      std::vector<std::uint32_t> clip_rows;
      clip_rows.reserve(plan->spans.size());
      for (const auto& span : plan->spans) clip_rows.push_back(span.rows);
      audio_plans.push_back(std::move(*plan));
      audio_rows.push_back(std::move(clip_rows));
    }
  }
  auto record =
      EncodeDecisionRecord(token()->tokenizer(), *form, request, context, image_rows, audio_rows);
  if (!record) return std::unexpected(record.error());
  auto need =
      components::DecisionNeeds(static_cast<std::uint32_t>(record->tokens.size()), record->spans);
  if (!need) return std::unexpected(DecisionFailure(400, need.error(), "invalid_request_error"));
  Prepared out{.record = std::move(*record), .need = *need};
  if (vision == nullptr) return out;
  // What the images and audio clips hold while the batch runs: each item's
  // fitted features and encoded rows; and while each decodes, its decode peak.
  std::uint64_t held = 0;
  if (!shapes.empty()) {
    const auto& contract = *vision->image();
    for (std::size_t i = 0; i < shapes.size(); ++i) {
      auto fitted = chat::FitSizeOf(shapes[i].width, shapes[i].height, contract.input);
      if (!fitted) return refused(std::format("images[{}]: {}", i, fitted.error()));
      const std::uint64_t each = (((((std::uint64_t{fitted->width} * fitted->height) * 3) +
                                    (std::uint64_t{image_rows[i]} * contract.row_values())) *
                                   sizeof(float)) +
                                  sizeof(VisionImage));
      if (__builtin_add_overflow(held, each, &held))
        return std::unexpected(
            DecisionFailure(413, "the request's images exceed memory", "invalid_request_error"));
    }
  }
  if (!audio_plans.empty()) {
    const auto& contract = *vision->audio();
    const auto bins = contract.audio_input.mel.bins;
    for (const auto& plan : audio_plans) {
      for (const auto& span : plan.spans) {
        const std::uint64_t each =
            ((((std::uint64_t{span.frames} * bins) + (std::uint64_t{span.rows} * contract.width)) *
              sizeof(float)) +
             sizeof(VisionImage));
        if (__builtin_add_overflow(held, each, &held))
          return std::unexpected(
              DecisionFailure(413, "the request's audio exceeds memory", "invalid_request_error"));
      }
    }
  }
  if (memory != nullptr && held > 0) {
    auto charge = std::make_shared<MemoryCharge>();
    if (!charge->Add(*memory, held))
      return std::unexpected(api::MemoryRefusal(
          *memory, held, request.images.empty() ? "the request's audio" : "the request's images"));
    out.charge = std::move(charge);
  }
  std::size_t media_idx = 0;
  if (!request.images.empty()) {
    const auto& contract = *vision->image();
    for (std::size_t i = 0; i < request.images.size(); ++i) {
      const auto& bytes = request.images[i].bytes;
      auto plan =
          chat::PlanImageDecode(bytes,
                                {.max_bytes = bytes.size(),
                                 .max_pixels = std::numeric_limits<std::uint64_t>::max(),
                                 .max_decode_bytes = std::numeric_limits<std::uint64_t>::max()},
                                DecodeOptionsOf(contract, shapes[i].width, shapes[i].height));
      if (!plan) return refused(std::format("images[{}]: {}", i, plan.error()));
      MemoryCharge decode;
      if (memory != nullptr && !decode.Add(*memory, plan->peak_bytes))
        return std::unexpected(api::MemoryRefusal(*memory, plan->peak_bytes, "decoding an image"));
      auto fitted = vision->Fit(bytes, {.max_bytes = bytes.size(),
                                        .max_pixels = std::uint64_t{plan->width} * plan->height,
                                        .max_decode_bytes = plan->peak_bytes});
      if (!fitted) return refused(std::format("images[{}]: {}", i, fitted.error()));
      if (fitted->rows != out.record.media_rows[media_idx++])
        return std::unexpected(
            DecisionFailure(500, "an image's fit differs from its header's rows"));
      out.images.push_back(std::make_shared<const VisionImage>(std::move(*fitted)));
    }
  }
  for (std::size_t i = 0; i < request.audio.size(); ++i) {
    const auto& plan = audio_plans[i];
    const std::uint64_t pcm_peak =
        (std::max<std::uint64_t>(plan.header.frames, plan.samples) * sizeof(float)) +
        (plan.samples * sizeof(float));
    MemoryCharge decode;
    if (memory != nullptr && !decode.Add(*memory, pcm_peak))
      return std::unexpected(api::MemoryRefusal(*memory, pcm_peak, "decoding an audio clip"));
    auto fitted = vision->FitAudio(request.audio[i].bytes, plan);
    if (!fitted) return refused(std::format("audio[{}]: {}", i, fitted.error()), "audio");
    for (auto& span : *fitted) {
      if (media_idx >= out.record.media_rows.size() ||
          span.rows != out.record.media_rows[media_idx])
        return std::unexpected(
            DecisionFailure(500, "an audio span's fit differs from its plan's rows"));
      ++media_idx;
      out.images.push_back(std::make_shared<const VisionImage>(std::move(span)));
    }
  }
  return out;
}

std::expected<std::vector<api::SystemOneResult>, api::Error> EngineDecision::Decide(
    std::span<const api::SystemOneRequest* const> requests, const std::function<bool()>& go_on,
    RequestMemory* memory) {
  std::vector<Prepared> prepared;
  for (const auto* request : requests) {
    auto one = Prepare(*request, memory);
    if (!one) return std::unexpected(one.error());
    prepared.push_back(std::move(*one));
  }
  std::vector<const Prepared*> views;
  views.reserve(prepared.size());
  for (const auto& one : prepared) views.push_back(&one);
  return Decide(requests, views, go_on, memory);
}

std::expected<std::vector<api::SystemOneResult>, api::Error> EngineDecision::Decide(
    std::span<const api::SystemOneRequest* const> requests,
    std::span<const Prepared* const> prepared, const std::function<bool()>& go_on,
    RequestMemory* memory) {
  if (requests.empty() || requests.size() > batch_capacity() || prepared.size() != requests.size())
    return std::unexpected(DecisionFailure(500, "a decision batch exceeds the head's owners"));
  std::vector<components::DecisionGeometry> needs;
  for (const auto* one : prepared) needs.push_back(one->need);
  // The installed geometry when it holds every request (padding masked);
  // else one of round counts at least each request's and the installed.
  // A geometry far larger than the batch (four times its rows) is not
  // kept: its padding would cost the head more than a new plan does.
  bool holds = geometry_.size() == needs.size();
  for (std::size_t i = 0; holds && i < needs.size(); ++i)
    holds = geometry_[i].Holds(needs[i]) &&
            std::uint64_t{geometry_[i].rows} <= 4 * std::uint64_t{RoundUp(needs[i].rows, 256)};
  std::vector<components::DecisionGeometry> target_geometry = geometry_;
  if (!holds) {
    // Grown from the batch alone when the installed one is too large.
    bool shrink = geometry_.size() == needs.size();
    for (std::size_t i = 0; shrink && i < needs.size(); ++i)
      shrink = std::uint64_t{geometry_[i].rows} > 4 * std::uint64_t{RoundUp(needs[i].rows, 256)};
    if (shrink) target_geometry.clear();
    std::vector<components::DecisionGeometry> grown(needs.size());
    for (std::size_t i = 0; i < needs.size(); ++i) {
      const auto& before = i < target_geometry.size() && target_geometry.size() == needs.size()
                               ? target_geometry[i]
                               : components::DecisionGeometry{};
      grown[i] = {.rows = RoundUp(std::max(needs[i].rows, before.rows), 256),
                  .questions = RoundUp(std::max(needs[i].questions, before.questions), 4),
                  .options = RoundUp(std::max(needs[i].options, before.options), 16),
                  .tokens = RoundUp(std::max(needs[i].tokens, before.tokens), 64)};
    }
    target_geometry = std::move(grown);
  }
  // Check and charge the t*(q+o+1) and l*o decision input pools before
  // allocating them in MakeDecisionInputs.
  std::uint64_t held_pool_bytes = 0;
  std::uint64_t max_member_pool_bytes = 0;
  for (const auto& g : target_geometry) {
    auto bytes = components::DecisionInputBytes(g);
    if (!bytes) return std::unexpected(DecisionFailure(400, bytes.error(), "invalid_request"));
    if (__builtin_add_overflow(held_pool_bytes, *bytes, &held_pool_bytes))
      return std::unexpected(
          DecisionFailure(400, "decision head input pools overflow", "invalid_request"));
    max_member_pool_bytes = std::max(max_member_pool_bytes, *bytes);
  }
  std::uint64_t peak_pool_bytes = 0;
  if (__builtin_add_overflow(held_pool_bytes, max_member_pool_bytes, &peak_pool_bytes))
    return std::unexpected(
        DecisionFailure(400, "decision head input pools overflow", "invalid_request"));
  MemoryCharge pool_charge;
  if (memory != nullptr && peak_pool_bytes > 0) {
    if (!pool_charge.Add(*memory, peak_pool_bytes))
      return std::unexpected(
          api::MemoryRefusal(*memory, peak_pool_bytes, "decision head input pools"));
  }
  geometry_ = std::move(target_geometry);
  std::vector<PipelineInput> inputs(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto ports = components::MakeDecisionInputs(prepared[i]->record.tokens,
                                                prepared[i]->record.spans, geometry_[i]);
    if (!ports) return std::unexpected(DecisionFailure(500, ports.error()));
    inputs[i].tokens = prepared[i]->record.tokens;
    inputs[i].typed_rows = geometry_[i].rows;
    inputs[i].typed_ports = std::move(ports->ports);
    inputs[i].typed_port_bytes = std::move(ports->bytes);
    if (prepared[i]->images.size() != prepared[i]->record.media_first.size())
      return std::unexpected(DecisionFailure(500, "a record's images and their rows differ"));
    for (const auto& image : prepared[i]->images) inputs[i].images.push_back(image.get());
    inputs[i].media_first = prepared[i]->record.media_first;
  }
  auto ran = Run(inputs, go_on);
  if (!ran) {
    // A failed batch leaves no geometry this adapter relies on.
    geometry_.clear();
    if (go_on && !go_on()) return std::unexpected(DecisionFailure(499, "cancelled", "cancelled"));
    // The token stage's encoder refused for room (its page-in, or a new
    // image size's geometry install, over the budget: a clean refusal, no
    // lease taken): 503, which the route relieves and retries (P1c).
    // This run's encode refused for room (EncodeMedia), never a flag an
    // earlier batch's encoder left.
    if (encode_refused_for_room())
      return std::unexpected(
          DecisionFailure(503, "the request's images could not be encoded for room: " + ran.error(),
                          "capacity_refused"));
    return std::unexpected(DecisionFailure(500, "the decision pipeline failed: " + ran.error()));
  }
  std::vector<api::SystemOneResult> out;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& values = (*ran)[i].values;
    if (values.size() < needs[i].options)
      return std::unexpected(DecisionFailure(500, "the decision head returned too few logits"));
    std::vector<double> logits(values.begin(), values.begin() + needs[i].options);
    for (std::size_t option_idx = 0; option_idx < logits.size(); ++option_idx)
      if (!std::isfinite(logits[option_idx]))
        return std::unexpected(DecisionFailure(
            500, std::format("the decision head returned a non-finite logit (option_idx={}, "
                             "need_rows={}, geom_rows={}, questions={}, options={})",
                             option_idx, needs[i].rows, geometry_[i].rows, needs[i].questions,
                             needs[i].options)));
    auto result = DecisionAnswers(*requests[i], prepared[i]->record, logits);
    result.model = requests[i]->model;
    out.push_back(std::move(result));
  }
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
