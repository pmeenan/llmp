// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "components/step.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "base/check.h"
#include "components/component.h"
#include "execution/step_shape.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "ir/builder.h"
#include "ir/decompose.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "ir/verify.h"
#include "model/batching.h"
#include "model/state_contract.h"
#include "spec/spec.h"

namespace llmp::components {
namespace {

CellKey KeyOf(const model::StateTensorContract& contract, std::uint64_t cells);

std::unexpected<std::string> Refused(std::string detail) {
  return std::unexpected(std::move(detail));
}

std::uint64_t Pad(std::uint64_t value, std::uint64_t align) {
  return (value + align - 1) / align * align;
}

std::string Where(const spec::Stage& stage, Site site, std::uint32_t layer) {
  switch (site) {
    case Site::kEmbedding:
      return std::format("stage {} embedding", stage.name);
    case Site::kLayer:
      return std::format("stage {} layer {}", stage.name, layer);
    case Site::kFinalNorm:
      return std::format("stage {} final norm", stage.name);
    case Site::kOutput:
      return std::format("stage {} output", stage.name);
    case Site::kSide:
      return std::format("stage {} side input", stage.name);
    case Site::kMixing:
      return std::format("stage {} stream mixing", stage.name);
  }
  return std::format("stage {}", stage.name);
}

// A state tensor of `cells` cells as its contract stores them: dense
// values, or a block encoding's whole block structs (the cell's bytes
// model::CellBytes gave the contract).
format::TensorFormat CellFormat(const model::StateTensorContract& c, std::uint64_t cells) {
  const format::EncodingInfo& info = format::Info(c.encoding);
  if (const auto block = format::BlockStructOf(c.encoding); block && info.quantized) {
    const std::uint64_t values = c.cell_bytes / block->bytes * block->elements;
    return {.encoding = c.encoding,
            .layout = c.encoding == format::Encoding::kNvfp4 ? format::Layout::kGgmlNvfp4Blocks
                                                             : format::Layout::kGgmlBlocks,
            .shape = ir::ShapeOf({values, cells})};
  }
  format::TensorFormat fmt =
      ir::Dense(c.encoding, ir::ShapeOf({c.cell_bytes / (info.element_bits / 8), cells}));
  fmt.params.mla_fp8_split = c.mla_fp8_split;
  return fmt;
}

// The stage of a spec by name.
std::optional<std::uint16_t> StageIndex(const spec::ModelSpec& spec, std::string_view name) {
  const auto at = std::ranges::find(spec.stages, name, &spec::Stage::name);
  if (at == spec.stages.end()) return std::nullopt;
  return static_cast<std::uint16_t>(at - spec.stages.begin());
}

// Sources overwritten without reading their previous contents. Other in-place
// operations may both read and write; their writes come from the IR write set.
std::optional<std::size_t> PureOverwriteTarget(const ir::Node& n) {
  if (n.key == ir::Primitive(ir::Op::kCacheStore)) return 0;
  if (n.key == ir::Fused(ir::FusedKind::kRopeStore)) return 2;
  return std::nullopt;
}

// Which state leaves the step's nodes read and which its stores write.
void MarkAccess(StepGraph& step) {
  const ir::Graph& g = step.graph;
  for (const ir::Node& n : g.nodes()) {
    const auto target = PureOverwriteTarget(n);
    for (std::size_t j = 0; j < n.nsrc; ++j) {
      if (!n.src[j].valid()) continue;
      const ir::TensorId root = g.root(n.src[j]);
      const auto st = std::ranges::find(step.state, root, &StepState::tensor);
      if (st == step.state.end()) continue;
      if (target != j) st->read = true;
    }
    ir::ForEachWrittenSource(n, [&](std::size_t source) {
      const auto root = g.root(n.src[source]);
      const auto st = std::ranges::find(step.state, root, &StepState::tensor);
      if (st != step.state.end()) st->written = true;
    });
  }
}

// ------------------------------------------------------------ the builder

// Joins a stage's fragments into one graph: the shared step context, the
// weight leaves (once per semantic binding and format) and the state leaves.
class StepBuilder {
 public:
  StepBuilder(std::uint16_t stage, const planner::StepShape& shape)
      : stage_(stage), ctx_(b_, Segments(shape), Greedy(shape)) {
    ctx_.SetPhase(shape.phase);
    ctx_.SetRowInvariant(shape.row_invariant && (shape.phase == planner::Phase::kVerify ||
                                                 shape.phase == planner::Phase::kCommit));
    ctx_.SetReadAlign(shape.read_align);
  }

  static std::vector<SegmentRows> Segments(const planner::StepShape& shape) {
    std::vector<SegmentRows> out;
    std::uint32_t first = 0;
    for (const planner::Segment& s : shape.segments) {
      out.push_back({.slot = s.slot,
                     .first_row = first,
                     .rows = s.rows,
                     .past = s.past,
                     .read_cells = s.read_cells,
                     .outputs = s.outputs,
                     .origin_phase = s.origin_phase,
                     .embeds = s.embeds,
                     .spans = s.spans,
                     .sampled = s.sampled,
                     .packed = s.packed,
                     .decision = s.decision,
                     .label_count = s.label_count});
      first += s.rows;
    }
    return out;
  }
  static bool Greedy(const planner::StepShape& shape) {
    return !shape.segments.empty() &&
           std::ranges::any_of(shape.segments, [](const auto& s) { return s.greedy; });
  }

  ir::Builder& b() { return b_; }
  StepContext& ctx() { return ctx_; }
  std::uint16_t stage() const { return stage_; }
  void Begin(const Instance& in) {
    b_.SetComponent(in.index);
    ctx_.SetComponent(in.index);
  }

  // Semantic aliases of one physical tensor retain their own WeightRef. Reuse
  // a leaf only for the same resolved owner, complete parts and format; foreign
  // stage bindings still carry that stage's resolved owner reference.
  ir::TensorId Weight(const Instance& in, std::uint16_t role, const format::TensorFormat& format,
                      std::vector<std::pair<std::string, format::PartRole>> parts,
                      std::optional<ir::WeightRef> owner = std::nullopt, bool experts = false) {
    const ir::WeightRef ref = owner.value_or(ir::WeightRef{.stage = stage_,
                                                           .component = in.index,
                                                           .role = role,
                                                           .layer = in.layer,
                                                           .expert_array = experts});
    const auto [first, last] = by_ref_.equal_range(ref);
    for (auto at = first; at != last; ++at) {
      const auto& weight = weights_[at->second];
      if (weight.parts == parts && b_.tensor(weight.tensor).format == format) return weight.tensor;
    }
    const std::string label = parts.empty()
                                  ? std::format("{}.{}", in.def->kind, in.def->roles[role].name)
                                  : parts.front().first;
    const ir::TensorId id = b_.Weight(format, ref, label);
    by_ref_.emplace(ref, weights_.size());
    weights_.push_back({.tensor = id, .ref = ref, .parts = std::move(parts)});
    return id;
  }

  // A state leaf of `contract` tensor `t` (its index `index` in its layer's
  // contract) of `stage`'s layer `layer`, for segment `s`.
  ir::TensorId StateLeaf(std::uint16_t stage, std::uint32_t layer, std::uint16_t index,
                         const model::StateTensorContract& c, std::size_t s, std::uint64_t cells,
                         std::size_t item, bool tap, std::uint16_t source = 0) {
    const ir::StateRef ref{
        .stage = stage, .tensor = index, .layer = layer, .segment = static_cast<std::uint8_t>(s)};
    const ir::TensorId id =
        b_.State(CellFormat(c, cells), ref,
                 stage == stage_ ? std::format("blk.{}.{}.{}", layer, c.name, s)
                                 : std::format("stage{}.blk.{}.{}.{}", stage, layer, c.name, s));
    state_.push_back({.tensor = id,
                      .ref = ref,
                      .item = item,
                      .borrowed = c.borrowed_from_target,
                      .tap = tap,
                      .source = c.borrowed_from_target ? source : stage});
    return id;
  }

  // State leaves for an instance's contract tensors from `first` in its
  // layer's contract: by segment, then tensor.
  std::vector<ir::TensorId> State(const Instance& in, const model::StateContract& contract,
                                  std::uint16_t first, std::span<const std::uint64_t> cells,
                                  std::span<const std::size_t> items,
                                  std::span<const std::uint16_t> sources = {}) {
    std::vector<ir::TensorId> out;
    for (std::size_t s = 0; s < ctx_.segments().size(); ++s) {
      for (std::size_t t = 0; t < contract.tensors.size(); ++t) {
        if (contract.tensors[t].shared_in_stage) {
          // An earlier layer's tensor: that layer's own leaf (made when it
          // was emitted, its stores before this layer's reads in node
          // order), so the step binds one root for the owner's item.
          const auto owner = std::ranges::find_if(state_, [&](const StepState& st) {
            return !items.empty() && st.item == items[t] && st.ref.stage == stage_ &&
                   st.ref.segment == s && !st.borrowed && !st.tap &&
                   st.ref.layer == contract.tensors[t].shared_layer;
          });
          if (owner != state_.end()) {
            out.push_back(owner->tensor);
            continue;
          }
          // A component built alone (BuildComponent, no layout items): its
          // leaf stands for the owner's tensor, read as given. In a step the
          // owner's leaf is made first (its layer writes it); none (an
          // invalid leaf) is refused by the caller.
          if (!items.empty()) {
            out.push_back(ir::TensorId{});
            continue;
          }
        }
        out.push_back(StateLeaf(stage_, in.layer, static_cast<std::uint16_t>(first + t),
                                contract.tensors[t], s, cells[t], items.empty() ? 0 : items[t],
                                false, sources.empty() ? 0 : sources[t]));
      }
    }
    return out;
  }

  struct Heads {
    ir::TensorId logits{}, greedy{}, sampled{}, features{}, confidence{}, hidden{};
  };
  std::expected<StepGraph, std::string> Finish(const Heads& heads) && {
    auto inputs = ctx_.TakeInputs();
    auto saves = ctx_.TakeSaves();
    auto owners = ctx_.TakeOwnerProducts();
    for (const CommitSave& save : saves) b_.Output(save.tensor);
    auto graph = std::move(b_).Finish();
    if (!graph) {
      return Refused(std::format("the step's graph does not verify at node {}: {} ({})",
                                 graph.error().node, graph.error().detail,
                                 ir::GraphErrorName(graph.error().error)));
    }
    StepGraph step{.graph = std::move(*graph),
                   .inputs = std::move(inputs),
                   .weights = std::move(weights_),
                   .state = std::move(state_),
                   .logits = heads.logits,
                   .greedy = heads.greedy,
                   .sampled = heads.sampled,
                   .features = heads.features,
                   .confidence = heads.confidence,
                   .hidden = heads.hidden,
                   .saves = std::move(saves),
                   .owner_products = std::move(owners)};
    MarkAccess(step);
    if (auto ok = CheckStateWrites(step, stage_); !ok) return std::unexpected(ok.error());
    return step;
  }

 private:
  std::uint16_t stage_;
  ir::Builder b_;
  StepContext ctx_;
  std::multimap<ir::WeightRef, std::size_t> by_ref_;
  std::vector<StepWeight> weights_;
  std::vector<StepState> state_;
};

std::expected<void, std::string> CheckShape(const planner::StepShape& shape) {
  if (shape.segments.empty() || shape.segments.size() > kMaxSegments) {
    return Refused(std::format("a step of {} segments", shape.segments.size()));
  }
  if (shape.read_align == 0 || shape.read_align % 256 != 0) {
    return Refused(std::format("a read alignment of {}", shape.read_align));
  }
  std::set<std::uint8_t> slots;
  bool any_origin = false;
  bool any_primary = false;
  for (const planner::Segment& s : shape.segments) {
    if (s.origin_phase &&
        (shape.stage != 0 || shape.phase != planner::Phase::kPrefill || shape.row_invariant ||
         ((*s.origin_phase != planner::Phase::kDecode || s.rows != 1) &&
          (*s.origin_phase != planner::Phase::kVerify || s.outputs != s.rows || !s.want_head))))
      return Refused("mixed causal origin requires an ordinary target decode or verify segment");
    any_origin = any_origin || s.origin_phase.has_value();
    any_primary = any_primary || !s.origin_phase.has_value();
    if (s.rows == 0 || s.outputs > s.rows || !slots.insert(s.slot).second) {
      return Refused("an empty or repeated segment, or more outputs than rows");
    }
    if (s.greedy && s.outputs == 0) {
      return Refused("a greedy segment needs an output");
    }
    // The device sampler draws a plain decode row's token (T6a-2), scores
    // a teacher-forced prompt's rows, a record each (T6a-3), draws each
    // row of a target's verify (SampSpec), or draws a drafter's draft rows
    // (BP-20).
    if (s.sampled &&
        (!s.greedy || !s.want_head || s.hidden || s.embeds || s.spans || s.origin_phase ||
         (shape.stage == 0
              ? (shape.phase != planner::Phase::kDecode &&
                 ((shape.phase != planner::Phase::kScore &&
                   shape.phase != planner::Phase::kVerify) ||
                  s.outputs != s.rows))
              : (shape.phase != planner::Phase::kDraft || s.outputs == 0 || s.outputs > s.rows))))
      return Refused(
          "a sampled segment is a target's greedy decode row, scored prompt rows or verify rows, "
          "or a drafter's greedy draft rows");
    if (s.hidden && (s.greedy || !s.want_head || s.origin_phase)) {
      return Refused("a hidden segment publishes its final norm's rows, never tokens");
    }
    if (s.hidden_logits && !s.hidden)
      return Refused("a segment's head logits beside its rows need a hidden segment");
    // Injected rows and bidirectional spans are a prompt's (an encoder's
    // rows in a prefill or a teacher-forced score): never a stage's draft,
    // verify or commit, whose rows are its own tokens.
    if ((s.embeds || s.spans) &&
        (shape.stage != 0 || s.origin_phase ||
         (shape.phase != planner::Phase::kPrefill && shape.phase != planner::Phase::kScore))) {
      return Refused("injected rows and bidirectional spans enter a target's prompt rows only");
    }
    if (s.packed && (shape.stage != 0 || shape.phase != planner::Phase::kPrefill ||
                     s.origin_phase || s.past != 0 || s.greedy || s.embeds || s.spans)) {
      return Refused("packed stateless sequences require a target prefill segment from position 0");
    }
    if (s.past > std::numeric_limits<std::uint32_t>::max() - s.rows) {
      return Refused("a segment's positions overflow");
    }
  }
  if (any_origin && !any_primary) {
    const bool any_verify = std::ranges::any_of(shape.segments, [](const planner::Segment& s) {
      return s.origin_phase == planner::Phase::kVerify;
    });
    return Refused(any_verify ? "a step with only origin-phase segments must use its own phase"
                              : "a step with only decode segments must use the decode phase");
  }
  // One head a step: every owner's outputs are its final norm's rows, or
  // none of them are.
  // (A hidden_logits step's owners all take both: P6a-2f.)
  const auto hidden = [](const planner::Segment& s) { return s.hidden && s.outputs != 0; };
  const auto heads = [](const planner::Segment& s) { return !s.hidden && s.outputs != 0; };
  if (std::ranges::any_of(shape.segments, hidden) && std::ranges::any_of(shape.segments, heads))
    return Refused("a step whose owners mix hidden rows and the vocabulary head");
  const auto both = [](const planner::Segment& s) { return s.hidden_logits && s.outputs != 0; };
  const auto one = [](const planner::Segment& s) { return !s.hidden_logits && s.outputs != 0; };
  if (std::ranges::any_of(shape.segments, both) && std::ranges::any_of(shape.segments, one))
    return Refused("a step whose owners mix hidden rows with and without the head's logits");
  return {};
}

// Whether a segment's state reads cover its rows: a per-position tensor's
// cells hold every position; a ring that wraps keeps every row's window
// once all the step's rows are stored (rows + window - 1 cells: a step's
// stores precede its attention, so a smaller ring would overwrite cells
// its first rows still see); and each tensor reads through the rows' end
// (or all of a ring). A frozen read (another stage's tensor) holds the
// positions before the segment's: it reads through them, and a ring of
// it holds every row's window but the row's own position.
std::expected<void, std::string> CheckCells(const SegmentRows& s, const CellKey& cells,
                                            std::uint32_t window) {
  // Fixed state and block keys hold no positions to cover; a per-row
  // tensor holds the segment's rows after its first; a recent ring only
  // the rows it keeps (its components store those, and check what a
  // window over it needs).
  if (cells.fixed || cells.block != 0 || cells.recent) return {};
  if (cells.per_row) {
    if (std::uint64_t{cells.first_row} + s.rows > cells.capacity) {
      return Refused(
          std::format("{} rows past a per-row tensor of {} cells", s.rows, cells.capacity));
    }
    return {};
  }
  const std::uint64_t end = std::uint64_t{s.past} + (cells.frozen ? 0 : s.rows);
  if (cells.frozen) {
    if (!cells.ring && end > cells.capacity) {
      return Refused(
          std::format("positions through {} past a cache of {} cells", end, cells.capacity));
    }
    // A ring that has wrapped holds its last `capacity` positions: every
    // row's window but its own position must be among them.
    if (cells.ring && end > cells.capacity && std::uint64_t{window} > cells.capacity + 1) {
      return Refused(std::format("a window of {} in a ring of {} cells", window, cells.capacity));
    }
  } else {
    if (!cells.ring && end > cells.capacity) {
      return Refused(
          std::format("positions through {} past a cache of {} cells", end, cells.capacity));
    }
    // RingW: a ring attended in sub-segments holds each sub-segment's rows
    // beside its window (model::RingSubRows).
    const bool split =
        cells.ring && cells.sub_segments && model::RingSubRows(cells.capacity, window) != 0;
    if (cells.ring && !split && s.rows > cells.capacity) {
      return Refused(std::format("{} rows in a ring of {} cells", s.rows, cells.capacity));
    }
    if (cells.ring && !split && end > cells.capacity &&
        std::uint64_t{s.rows} + window > cells.capacity + 1) {
      return Refused(std::format("{} rows and a window of {} in a ring of {} cells", s.rows, window,
                                 cells.capacity));
    }
  }
  if (std::min<std::uint64_t>(cells.capacity, s.read_cells) < std::min(end, cells.capacity)) {
    return Refused(
        std::format("{} read cells do not cover positions through {}", s.read_cells, end));
  }
  return {};
}

// Where a stage's bindings find a tensor: its own artifact's tensors, or
// for a binding that names another stage, that stage's artifact's.
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct TensorTables {
  std::span<const BoundTensor> own{};
  std::map<std::string, std::span<const BoundTensor>, std::less<>> stages{};
};
// NOLINTEND(readability-redundant-member-init)

// The instance's role leaves from its bindings and the bound tensors.
struct RoleFormat {
  format::TensorFormat format;
  std::vector<std::pair<std::string, format::PartRole>> parts;
  std::string stage;     // the binding's (empty: its own stage's)
  bool experts = false;  // an expert array's (its WeightRef's expert_array)
};
std::expected<std::vector<std::optional<RoleFormat>>, std::string> RoleFormats(
    const Instance& in, const TensorTables& tables) {
  std::vector<std::optional<RoleFormat>> out(in.def->roles.size());
  for (const spec::WeightBinding& w : in.ref->weights) {
    const auto role = RoleIndex(*in.def, w.role);
    if (!role) return Refused(std::format("{} has no weight role {}", in.def->kind, w.role));
    std::span<const BoundTensor> tensors = tables.own;
    if (!w.stage.empty()) {
      const auto at = tables.stages.find(w.stage);
      if (at == tables.stages.end()) {
        return Refused(std::format("{} role {} binds {} of stage {}, whose tensors are not bound",
                                   in.def->kind, w.role, w.tensor, w.stage));
      }
      tensors = at->second;
    }
    const auto t = std::ranges::find_if(tensors, [&](const BoundTensor& b) {
      return b.name == w.tensor && b.part == w.part && b.experts == w.experts;
    });
    if (t == tensors.end()) {
      return Refused(std::format("{} role {} binds {}, which the artifact does not have",
                                 in.def->kind, w.role, w.tensor));
    }
    auto& slot = out[*role];
    if (!slot) {
      slot = RoleFormat{.format = t->format, .parts = {}, .stage = w.stage, .experts = w.experts};
    } else if (slot->format != t->format || slot->stage != w.stage) {
      return Refused(
          std::format("{} role {}'s parts disagree on its format", in.def->kind, w.role));
    }
    slot->parts.emplace_back(w.tensor, w.part);
  }
  for (std::size_t r = 0; r < out.size(); ++r) {
    auto& slot = out[r];
    if (!slot) continue;
    const auto& transform = in.def->roles[r].import_transform;
    auto& fmt = slot->format;
    if (transform.squeeze_rank != 0 && fmt.shape.rank == transform.squeeze_rank &&
        fmt.layout == format::Layout::kDense) {
      for (std::size_t d = 0; d < fmt.shape.rank; ++d) {
        if (((transform.squeeze_axes >> d) & 1U) != 0 && fmt.shape.ne[d] == 1) {
          for (std::size_t j = d; j + 1 < format::kMaxDims; ++j) {
            fmt.shape.ne[j] = fmt.shape.ne[j + 1];
          }
          fmt.shape.ne[format::kMaxDims - 1] = 1;
          --fmt.shape.rank;
          break;
        }
      }
    }
  }
  return out;
}

std::expected<void, std::string> CheckRole(
    const Instance& in, const RoleShape& r, const RoleFormat& f,
    ValidationPurpose purpose = ValidationPurpose::kExecution) {
  const WeightRole& role = in.def->roles[r.role];
  const auto what = [&] { return std::format("{} role {}", in.def->kind, role.name); };
  if (!format::Validate(f.format)) return Refused(what() + " has an invalid format");
  (void)purpose;  // executable support belongs to the planned operation's registry
  // Its parts: every part its format stores, each bound once.
  const auto parts = format::PartsOf(f.format);
  if (!parts) return Refused(what() + " has a format without a size");
  if (parts->size() != f.parts.size()) {
    return Refused(std::format("{} binds {} parts of {}", what(), f.parts.size(), parts->size()));
  }
  for (std::size_t i = 0; i < f.parts.size(); ++i) {
    const format::PartRole part = f.parts[i].second;
    if (!parts->Find(part)) return Refused(std::format("{} binds a part it has not", what()));
    for (std::size_t j = 0; j < i; ++j) {
      if (f.parts[j].second == part) return Refused(what() + " binds a part twice");
    }
  }
  const format::Shape& s = f.format.shape;
  if (in.def->kind == "head.linear" && role.name == "weight" &&
      std::cmp_greater(in.params.Int("rows"), s.ne[1])) {
    return Refused("head.linear rows exceed the weight's vocabulary");
  }
  const bool trellis_padded = format::IsTrellisTiles(f.format.layout);
  bool same = s.rank == r.rank || (r.rank == 2 && r.ne.at(1) <= 1 && s.rank == 1) ||
              (r.rank == 1 && s.rank == 2 && s.ne.at(1) == 1);
  const std::size_t check_dims = std::min<std::size_t>(r.rank, s.rank);
  for (std::size_t d = 0; same && d < check_dims; ++d) {
    same = r.ne.at(d) == 0 || r.ne.at(d) == s.ne.at(d) ||
           (trellis_padded && d < 2 && Pad(r.ne.at(d), 128) == s.ne.at(d));
  }
  if (!same && in.def->kind == "attention.mqa" && role.name == "out_a" && r.rank == 2 &&
      s.rank == 3) {
    // Sliced EXL3 checkpoints (e.g. DeepSeek-V4.1 wo_a.slice.{0..o_groups-1})
    // store out_a as o_groups separate [per, o_rank] matrices stacked on dim 2
    // (for kExl3Tiles, each slice is tiled independently rather than packed as
    // a single [per, o_rank * o_groups] matrix).
    const auto o_rank = static_cast<std::uint64_t>(in.params.Int("o_rank"));
    const auto o_groups = static_cast<std::uint64_t>(in.params.Int("o_groups"));
    const bool dim0_ok =
        r.ne.at(0) == s.ne.at(0) || (trellis_padded && Pad(r.ne.at(0), 128) == s.ne.at(0));
    const bool dim1_ok = s.ne.at(1) == o_rank || (trellis_padded && Pad(o_rank, 128) == s.ne.at(1));
    same = dim0_ok && dim1_ok && s.ne.at(2) == o_groups && o_rank * o_groups == r.ne.at(1);
  }
  if (!same) {
    return Refused(std::format("{} is [{}, {}, {}, {}], not the shape its parameters imply", what(),
                               s.ne[0], s.ne[1], s.ne[2], s.ne[3]));
  }
  return {};
}

std::expected<std::vector<std::optional<RoleFormat>>, std::string> CheckedRoleFormats(
    const Instance& in, const TensorTables& tables,
    ValidationPurpose purpose = ValidationPurpose::kExecution) {
  auto formats = RoleFormats(in, tables);
  if (!formats) return std::unexpected(formats.error());
  const auto shapes = in.def->shapes(in);
  if (!shapes) return std::unexpected(shapes.error());
  std::vector<bool> used(in.def->roles.size(), false);
  for (const RoleShape& r : *shapes) {
    used[r.role] = true;
    const auto& f = (*formats)[r.role];
    if (!f)
      return Refused(
          std::format("{} role {} is unbound", in.def->kind, in.def->roles[r.role].name));
    if (auto checked = CheckRole(in, r, *f, purpose); !checked)
      return std::unexpected(checked.error());
  }
  for (std::size_t r = 0; r < used.size(); ++r)
    if (!used[r] && (*formats)[r])
      return Refused(std::format("{} binds role {}, which its parameters do not use", in.def->kind,
                                 in.def->roles[r].name));
  return formats;
}

model::Batching Tighter(model::Batching a, const model::Batching& b) {
  const auto least = [](std::uint32_t x, std::uint32_t y) {
    if (x == 0) return y;
    if (y == 0) return x;
    return std::min(x, y);
  };
  a.max_segments = std::min(a.max_segments, b.max_segments);
  a.max_segment_rows = least(a.max_segment_rows, b.max_segment_rows);
  a.max_step_rows = least(a.max_step_rows, b.max_step_rows);
  a.max_prompt_step_rows = least(a.max_prompt_step_rows, b.max_prompt_step_rows);
  a.group_rows = least(a.group_rows, b.group_rows);
  a.group_segments = least(a.group_segments, b.group_segments);
  a.invariant_group_segments = least(a.invariant_group_segments, b.invariant_group_segments);
  a.joined_read_align = std::max(a.joined_read_align, b.joined_read_align);
  a.common_read = a.common_read || b.common_read;
  a.join_prefill = a.join_prefill && b.join_prefill;
  a.equal_prefill = a.equal_prefill || b.equal_prefill;
  a.mixed_heads = a.mixed_heads && b.mixed_heads;
  return a;
}

// Every instance of a stage, in ordinal order.
std::vector<const Instance*> All(const StageInstances& s) {
  std::vector<const Instance*> out;
  if (s.embedding) out.push_back(&*s.embedding);
  for (const Instance& in : s.side) out.push_back(&in);
  if (s.mixing) out.push_back(&*s.mixing);
  for (const auto& layer : s.layers) {
    for (const Instance& in : layer) out.push_back(&in);
  }
  if (s.final_norm) out.push_back(&*s.final_norm);
  if (s.output) out.push_back(&*s.output);
  return out;
}

bool IndexedMasks(const StageInstances& instances) {
  const auto indexed = [](const Instance& in) {
    return in.def->masks != nullptr &&
           std::ranges::any_of(in.def->masks(in), &MaskUse::indexer_selected);
  };
  if (instances.embedding && indexed(*instances.embedding)) return true;
  if (std::ranges::any_of(instances.side, indexed)) return true;
  if (instances.mixing && indexed(*instances.mixing)) return true;
  for (const auto& layer : instances.layers)
    if (std::ranges::any_of(layer, indexed)) return true;
  return (instances.final_norm && indexed(*instances.final_norm)) ||
         (instances.output && indexed(*instances.output));
}

// A stage's contract tensors with where they sit: (layer, index in the
// layer's contract, the tensor).
struct ContractTensor {
  std::uint32_t layer = 0;
  std::uint16_t index = 0;
  model::StateTensorContract contract;
  const Instance* instance = nullptr;  // its component's
};
std::vector<ContractTensor> ContractTensors(const StageInstances& s) {
  std::vector<ContractTensor> out;
  for (std::uint32_t l = 0; l < s.layers.size(); ++l) {
    std::uint16_t index = 0;
    const auto add = [&](const Instance& in) {
      if (in.def->state == nullptr) return;
      for (auto& t : in.def->state(in).tensors) {
        out.push_back({.layer = l, .index = index++, .contract = std::move(t), .instance = &in});
      }
    };
    if (l == 0 && s.embedding) add(*s.embedding);
    for (const Instance& in : s.layers[l]) add(in);
  }
  return out;
}

// The tables of a spec's stages' bound tensors (`tensors[artifact]`).
TensorTables TablesOf(const spec::ModelSpec& spec, std::size_t stage,
                      std::span<const std::span<const BoundTensor>> tensors,
                      std::span<const BoundTensor> own) {
  TensorTables t{.own = own, .stages = {}};
  for (std::size_t i = 0; i < spec.stages.size(); ++i) {
    if (i == stage || spec.stages[i].artifact >= tensors.size()) continue;
    t.stages.emplace(spec.stages[i].name, tensors[spec.stages[i].artifact]);
  }
  return t;
}

// The stage a drafter's read of `kind` and `name` reads (each name of one
// stage: CheckReads refuses another).
std::optional<std::uint16_t> ReadSource(const spec::ModelSpec& spec, const spec::Stage& s,
                                        spec::ReadKind kind, std::string_view name) {
  for (const spec::Read& r : s.reads) {
    if (r.kind == kind && r.name == name) return StageIndex(spec, r.stage);
  }
  return std::nullopt;
}

// The bytes of one F32 cell of a tap at `point` of `source`: its width, or
// at its streams its streams times its width.
std::uint64_t TapCellBytes(const spec::Stage& source, spec::TapPoint point) {
  // A layer's output, its streams' mean (the stage's width) or its streams.
  const std::uint64_t streams = point == spec::TapPoint::kStreams ? source.stream.streams : 1;
  return streams * source.stream.width * 4;
}

// An embedding whose target-side injection projects joined taps into its own
// target_writes kFeatures state tensor (e.g. embedding.eagle3), rather than
// feeding layer-level injections (embedding.inject).
bool EmbeddingProjectsTap(const Instance& e) {
  return e.def->inject != nullptr && e.def->state != nullptr && e.def->inject_rows == nullptr;
}

bool EmbeddingFeedsLayers(const Instance& e) {
  return e.def->inject != nullptr && e.def->inject_rows != nullptr;
}

// The reads of a stage linked to its state contracts (ValidateSpec's rule).
std::expected<void, std::string> CheckReads(const spec::ModelSpec& spec,
                                            std::span<const StageInstances> stages,
                                            std::size_t si) {
  const spec::Stage& s = spec.stages[si];
  const std::vector<ContractTensor> mine = ContractTensors(stages[si]);
  const bool reads = std::ranges::any_of(mine, [](const ContractTensor& t) {
    return t.contract.borrowed_from_target || t.contract.target_writes;
  });
  if (s.drafting) {
    const bool borrowed = std::ranges::any_of(
        mine, [](const ContractTensor& t) { return t.contract.borrowed_from_target; });
    const bool features = std::ranges::any_of(mine, [](const ContractTensor& t) {
      if (!t.contract.target_writes) return false;
      if (t.instance != nullptr && t.instance->site == Site::kLayer &&
          t.instance->def->inject != nullptr) {
        return false;
      }
      if (t.instance != nullptr && t.instance->site == Site::kEmbedding &&
          EmbeddingFeedsLayers(*t.instance)) {
        return false;
      }
      return true;
    });
    const auto& emb = stages[si].embedding;
    const bool injected = emb && EmbeddingFeedsLayers(*emb);
    const bool anchored = std::holds_alternative<spec::AnchoredDraft>(*s.drafting);
    const bool block = std::holds_alternative<spec::BlockDraft>(*s.drafting);
    bool mismatch = borrowed || !features || injected;
    if (anchored) {
      mismatch = !borrowed || !features || injected;
    } else if (block) {
      mismatch = borrowed || features || !injected;
    }
    if (mismatch)
      return Refused(std::format(
          "stage {} drafting protocol disagrees with its state/taps/injection", s.name));
  }
  if ((reads || !s.reads.empty()) && s.role != spec::StageRole::kDrafter) {
    return Refused(std::format("stage {} reads another stage, but is no drafter", s.name));
  }
  if (!reads && s.reads.empty()) return {};
  // A drafter reads stages before it: its target (the spec's first stage,
  // of the target role), or in a cascade the drafter before it.
  if (si == 0 || spec.stages.front().role != spec::StageRole::kTarget) {
    return Refused(std::format("stage {} reads a target the spec does not begin with", s.name));
  }
  for (const spec::Read& r : s.reads) {
    const auto source = StageIndex(spec, r.stage);
    if (!source || *source >= si) {
      return Refused(
          std::format("stage {} reads stage {}, which is not before it", s.name, r.stage));
    }
    // A name of one stage: a contract tensor names what it reads, not where.
    for (const spec::Read& o : s.reads) {
      if (&o != &r && o.kind == r.kind && o.name == r.name) {
        return Refused(std::format("stage {} reads {} {} of two stages", s.name,
                                   spec::ReadKindName(r.kind), r.name));
      }
    }
  }
  for (const ContractTensor& t : mine) {
    const model::StateTensorContract& c = t.contract;
    const std::string at = std::format("stage {} layer {} state {}", s.name, t.layer, c.name);
    if (c.borrowed_from_target) {
      const auto source = ReadSource(spec, s, spec::ReadKind::kState, c.name);
      if (!source) return Refused(at + ": borrows another stage's state without reading it");
      const std::vector<ContractTensor> theirs = ContractTensors(stages[*source]);
      const auto found = std::ranges::find_if(theirs, [&](const ContractTensor& x) {
        return x.layer == c.target_layer && x.contract.name == c.name;
      });
      if (found == theirs.end()) {
        return Refused(std::format("{}: stage {} has no {} in layer {}", at,
                                   spec.stages[*source].name, c.name, c.target_layer));
      }
      const model::StateTensorContract& o = found->contract;
      if (o.borrowed_from_target || o.shared_in_stage || o.kind != c.kind ||
          o.encoding != c.encoding || o.cell_bytes != c.cell_bytes || o.cells != c.cells ||
          o.window != c.window || o.block_ratio != c.block_ratio || o.read_block != c.read_block ||
          o.fixed_cells != c.fixed_cells || o.row_carry != c.row_carry) {
        return Refused(at + ": not the tensor of that name of the stage it reads");
      }
    }
    // State its target writes by this drafter's injection needs no tap of
    // its name (the injection reads the taps its embedding names).
    if (c.target_writes && t.instance != nullptr && t.instance->def->inject != nullptr &&
        t.instance->site == Site::kLayer) {
      const auto& emb = stages[si].embedding;
      if (!emb || !EmbeddingFeedsLayers(*emb)) {
        return Refused(at + ": injected state of a drafter whose embedding injects nothing");
      }
      continue;
    }
    if (c.target_writes && t.instance != nullptr && t.instance->site == Site::kEmbedding &&
        t.instance->def->inject != nullptr) {
      const bool ok_cells = EmbeddingProjectsTap(*t.instance)
                                ? c.cells == model::CellRule::kPerRow
                                : c.cells == model::CellRule::kPositionRing;
      if (c.kind != model::StateKind::kFeatures || c.encoding != format::Encoding::kF32 ||
          !ok_cells || c.cell_bytes != s.stream.width * 4) {
        return Refused(at + ": projected tap state must be F32 of the stage's width");
      }
      continue;
    }
    if (c.target_writes) {
      const auto source = ReadSource(spec, s, spec::ReadKind::kTap, c.name);
      if (!source) return Refused(at + ": another stage writes it without a tap it reads");
      const spec::Stage& from = spec.stages[*source];
      const auto tap = std::ranges::find(from.taps, c.name, &spec::FeatureTap::name);
      if (tap == from.taps.end() || c.encoding != format::Encoding::kF32 ||
          c.cell_bytes != TapCellBytes(from, tap->point)) {
        return Refused(std::format(
            "{}: not a tap of stage {} in F32 of its width (or its streams' at its streams)", at,
            from.name));
      }
    }
  }
  // The taps an injection reads: each a tap read of one stage, which a
  // layer's tap point gives (not the final norm's: an injection runs
  // whether or not the target's step has a head).
  std::vector<std::string> injected;
  if (const auto& emb = stages[si].embedding; emb && emb->def->inject != nullptr) {
    const Instance& e = *emb;
    const bool projects_tap = EmbeddingProjectsTap(e);
    if (e.def->inject_reads == nullptr || (!projects_tap && e.def->inject_rows == nullptr)) {
      return Refused(std::format("stage {}: an injection without its reads or rows", s.name));
    }
    injected = e.def->inject_reads(e);
    std::optional<std::string> from;
    for (const std::string& name : injected) {
      const auto source = ReadSource(spec, s, spec::ReadKind::kTap, name);
      if (!source) {
        return Refused(
            std::format("stage {} injects from tap {}, which it does not read", s.name, name));
      }
      const spec::Stage& target = spec.stages[*source];
      if (from && *from != target.name) {
        return Refused(std::format("stage {} injects from two stages' taps", s.name));
      }
      from = target.name;
      const auto tap = std::ranges::find(target.taps, name, &spec::FeatureTap::name);
      if (tap == target.taps.end()) {
        return Refused(std::format("stage {} injects from tap {}, no tap of stage {}", s.name, name,
                                   target.name));
      }
    }
    const bool writes =
        projects_tap
            ? std::ranges::any_of(mine,
                                  [](const ContractTensor& t) {
                                    return t.contract.target_writes && t.instance != nullptr &&
                                           t.instance->site == Site::kEmbedding &&
                                           t.contract.kind == model::StateKind::kFeatures;
                                  })
            : std::ranges::any_of(mine, [](const ContractTensor& t) {
                return t.contract.target_writes && t.instance != nullptr &&
                       t.instance->site == Site::kLayer && t.instance->def->inject != nullptr;
              });
    if (!writes) return Refused(std::format("stage {} injects into no state", s.name));
  }
  // Every read used: a state read by a borrowed tensor, a tap read by a
  // tensor another stage writes or by an injection.
  for (const spec::Read& r : s.reads) {
    const bool used = std::ranges::any_of(mine,
                                          [&](const ContractTensor& t) {
                                            return t.contract.name == r.name &&
                                                   (r.kind == spec::ReadKind::kState
                                                        ? t.contract.borrowed_from_target
                                                        : t.contract.target_writes);
                                          }) ||
                      (r.kind == spec::ReadKind::kTap && std::ranges::contains(injected, r.name));
    if (!used) {
      return Refused(std::format("stage {} reads {} {} of stage {}, which nothing of it uses",
                                 s.name, spec::ReadKindName(r.kind), r.name, r.stage));
    }
  }
  return {};
}

}  // namespace

// --------------------------------------------------------------- hadamard

namespace {
template <class Emit>
void EmitHadamard(std::uint64_t n, Emit emit) {
  if (n == 0 || (n & (n - 1)) != 0) {
    for (std::uint64_t i = 0; i < n * n; ++i) emit(i, 0.0F);
    return;
  }
  const float value = 1.0F / std::sqrt(static_cast<float>(n));
  for (std::uint64_t i = 0; i < n; ++i)
    for (std::uint64_t j = 0; j < n; ++j)
      emit((i * n) + j, std::popcount(i & j) % 2 == 0 ? value : -value);
}
}  // namespace
std::vector<float> HadamardValues(std::uint64_t n) {
  std::vector<float> out(n * n, 0.0F);
  EmitHadamard(n, [&](std::uint64_t index, float value) { out[index] = value; });
  return out;
}
std::expected<void, std::string> WriteHadamard(std::uint64_t n, std::span<std::byte> into) {
  std::uint64_t values = 0;
  std::uint64_t bytes = 0;
  if (__builtin_mul_overflow(n, n, &values) ||
      __builtin_mul_overflow(values, std::uint64_t{sizeof(float)}, &bytes) || bytes != into.size())
    return std::unexpected("a Hadamard input's size");
  EmitHadamard(n, [&](std::uint64_t index, float value) {
    std::memcpy(into.data() + (index * sizeof(float)), &value, sizeof(float));
  });
  return {};
}

std::expected<void, std::string> WriteHadamardSigns(std::uint64_t width,
                                                    std::span<const std::uint8_t> bits,
                                                    std::span<std::byte> into) {
  std::uint64_t bytes = 0;
  if (width == 0 || bits.size() != (width + 7U) / 8U ||
      __builtin_mul_overflow(width, std::uint64_t{sizeof(float)}, &bytes) || bytes != into.size()) {
    return std::unexpected("a Hadamard sign input's size");
  }
  for (std::uint64_t i = 0; i < width; ++i) {
    const float value = ((bits[i >> 3U] >> (i & 7U)) & 1U) != 0U ? -1.0F : 1.0F;
    std::memcpy(into.data() + (i * sizeof(float)), &value, sizeof(float));
  }
  return {};
}

// --------------------------------------------------------------- instances

std::expected<Instance, std::string> MakeInstance(const spec::ComponentRef& ref,
                                                  const StageFacts& stage, Site site,
                                                  std::uint32_t layer, std::uint16_t index) {
  const ComponentDef* def = Find(ref.kind, ref.version);
  if (def == nullptr) {
    return Refused(std::format("no component {} version {} in the catalog", ref.kind, ref.version));
  }
  if (auto valid = ValidateNumericalSites(*def); !valid) return std::unexpected(valid.error());
  auto params = Params::Of(def->params, ref);
  if (!params) return std::unexpected(params.error());
  Instance in{.def = def,
              .ref = &ref,
              .params = std::move(*params),
              .stage = stage,
              .site = site,
              .layer = layer,
              .index = index};
  if (auto shapes = def->shapes(in); !shapes) {
    return Refused(std::format("{}: {}", ref.kind, shapes.error()));
  }
  if ((def->state != nullptr) != (def->max_state_tensors != 0) ||
      (def->state && def->state(in).tensors.size() > def->max_state_tensors))
    return Refused(std::format("{}: state contract exceeds its catalog bound", ref.kind));
  return in;
}

std::expected<StageInstances, std::string> InstancesOf(const spec::ModelSpec& spec,
                                                       std::size_t stage) {
  if (stage >= spec.stages.size()) return Refused("no such stage");
  const spec::Stage& s = spec.stages[stage];
  if (s.stream.mixing.has_value() != (s.stream.streams > 1)) {
    return Refused(std::format(
        "stage {}: a stream-mixing component exactly when it has several streams", s.name));
  }
  if (!s.heads.mtp.empty()) {
    return Refused(std::format("stage {}: MTP heads (a drafter stage instead)", s.name));
  }
  if (s.stream.width == 0 || s.stream.width > kMaxStreamWidth) {
    return Refused(std::format("stage {}: a stream width of {}", s.name, s.stream.width));
  }
  if (s.layers.size() > kMaxStageLayers) {
    return Refused(std::format("stage {}: {} layers", s.name, s.layers.size()));
  }
  const StageFacts facts{.width = s.stream.width,
                         .context = s.context,
                         .softcap = s.heads.softcap,
                         .streams = s.stream.streams,
                         .folds = s.folds};
  StageInstances out;
  std::uint32_t index = 1;
  const auto make = [&](const spec::ComponentRef& ref, Site site, std::uint32_t layer,
                        std::uint16_t at) -> std::expected<Instance, std::string> {
    auto in = MakeInstance(ref, facts, site, layer, at);
    if (!in) return Refused(std::format("{}: {}", Where(s, site, layer), in.error()));
    return in;
  };
  if (s.embedding) {
    auto in = make(*s.embedding, Site::kEmbedding, 0, 0);
    if (!in) return std::unexpected(in.error());
    out.embedding = std::move(*in);
  }
  for (const spec::SideInput& side : s.side) {
    if (index >= spec::kMaxComponents) return Refused("too many components");
    auto in = make(side.source, Site::kSide, 0, static_cast<std::uint16_t>(index++));
    if (!in) return std::unexpected(in.error());
    if (!in->def->side_source) {
      return Refused(
          std::format("{}: {} makes no side input", Where(s, Site::kSide, 0), side.source.kind));
    }
    out.side.push_back(std::move(*in));
  }
  if (s.stream.mixing) {
    if (index >= spec::kMaxComponents) return Refused("too many components");
    auto in = make(*s.stream.mixing, Site::kMixing, 0, static_cast<std::uint16_t>(index++));
    if (!in) return std::unexpected(in.error());
    if (!in->def->mixing) {
      return Refused(std::format("{}: {} mixes no streams", Where(s, Site::kMixing, 0),
                                 s.stream.mixing->kind));
    }
    out.mixing = std::move(*in);
  }
  for (std::uint32_t l = 0; l < s.layers.size(); ++l) {
    auto& layer = out.layers.emplace_back();
    for (const spec::ComponentRef& ref : s.layers[l].components) {
      if (index >= spec::kMaxComponents) return Refused("too many components");
      auto in = make(ref, Site::kLayer, l, static_cast<std::uint16_t>(index++));
      if (!in) return std::unexpected(in.error());
      layer.push_back(std::move(*in));
    }
  }
  if (s.heads.final_norm) {
    if (index >= spec::kMaxComponents) return Refused("too many components");
    auto in = make(*s.heads.final_norm, Site::kFinalNorm, 0, static_cast<std::uint16_t>(index++));
    if (!in) return std::unexpected(in.error());
    out.final_norm = std::move(*in);
  }
  if (s.heads.output) {
    if (index >= spec::kMaxComponents) return Refused("too many components");
    auto in = make(*s.heads.output, Site::kOutput, 0, static_cast<std::uint16_t>(index++));
    if (!in) return std::unexpected(in.error());
    out.output = std::move(*in);
  }
  // State lives on a layer's components and the embedding's (layer 0's).
  for (const Instance* in : All(out)) {
    if (in->def->state != nullptr && in->site != Site::kLayer &&
        (in->site != Site::kEmbedding || out.layers.empty())) {
      return Refused(std::format("{}: state off a layer", Where(s, in->site, in->layer)));
    }
    if ((in->def->side_source && in->site != Site::kSide) ||
        (in->def->mixing && in->site != Site::kMixing)) {
      return Refused(
          std::format("{}: {} out of its place", Where(s, in->site, in->layer), in->def->kind));
    }
  }
  // Each side input read by one component of each layer it lists, and by
  // no other.
  for (const spec::SideInput& side : s.side) {
    for (std::uint32_t l = 0; l < out.layers.size(); ++l) {
      const auto readers = std::ranges::count_if(out.layers[l], [&](const Instance& in) {
        return in.def->side_input != nullptr && in.def->side_input(in) == side.name;
      });
      const bool listed = std::ranges::contains(side.layers, l);
      if (readers != (listed ? 1 : 0)) {
        return Refused(std::format("{}: side input {} read {} times", Where(s, Site::kLayer, l),
                                   side.name, readers));
      }
    }
  }
  for (const Instance* in : All(out)) {
    if (in->def->side_input == nullptr) continue;
    // Stateless image compositions bind dynamic operands by typed owner-local
    // graph edges, not token side-table declarations. Their spatial builder
    // validates every required auxiliary/carry before allocating the graph.
    if (spec.pipeline == spec::PipelineKind::kImage && s.side.empty()) continue;
    const std::string_view name = in->def->side_input(*in);
    if (!name.empty() && !std::ranges::contains(s.side, name, &spec::SideInput::name)) {
      return Refused(std::format("{}: no side input {}", Where(s, in->site, in->layer), name));
    }
  }
  return out;
}

// --------------------------------------------------------------- validation

std::expected<void, std::string> ValidateSpec(const spec::ModelSpec& spec,
                                              std::span<const std::span<const BoundTensor>> tensors,
                                              ValidationPurpose purpose) {
  if (auto valid = spec::Validate(spec); !valid) return valid;
  std::vector<StageInstances> stages;
  for (std::size_t si = 0; si < spec.stages.size(); ++si) {
    const spec::Stage& s = spec.stages[si];
    auto instances = InstancesOf(spec, si);
    if (!instances) return std::unexpected(instances.error());
    if (s.artifact >= tensors.size()) {
      return Refused(std::format("stage {}: no artifact {} bound", s.name, s.artifact));
    }
    const TensorTables tables = TablesOf(spec, si, tensors, tensors[s.artifact]);
    for (const Instance* in : All(*instances)) {
      const std::string where = Where(s, in->site, in->layer);
      auto formats = CheckedRoleFormats(*in, tables, purpose);
      if (!formats) return Refused(std::format("{}: {}", where, formats.error()));
    }
    stages.push_back(std::move(*instances));
  }
  // A read of another stage's state names one of its state tensors.
  for (const spec::Stage& s : spec.stages) {
    for (const spec::Read& read : s.reads) {
      if (read.kind != spec::ReadKind::kState) continue;
      const auto source = StageIndex(spec, read.stage);
      bool found = false;
      if (source) {
        for (const ContractTensor& t : ContractTensors(stages[*source])) {
          found = found || t.contract.name == read.name;
        }
      }
      if (!found) {
        return Refused(std::format("stage {} reads state {} of stage {}, which has none of it",
                                   s.name, read.name, read.stage));
      }
    }
  }
  // Each stage's reads linked to its contracts.
  for (std::size_t si = 0; si < spec.stages.size(); ++si) {
    if (auto ok = CheckReads(spec, stages, si); !ok) return ok;
  }
  return {};
}

std::expected<void, std::string> ValidateSpec(const spec::ModelSpec& spec,
                                              std::span<const BoundTensor> tensors,
                                              ValidationPurpose purpose) {
  const std::array<std::span<const BoundTensor>, 1> one{tensors};
  return ValidateSpec(spec, one, purpose);
}

// --------------------------------------------------------------- state

std::expected<std::vector<std::pair<std::uint32_t, model::StateContract>>, std::string>
StageContracts(const spec::ModelSpec& spec, std::size_t stage) {
  auto instances = InstancesOf(spec, stage);
  if (!instances) return std::unexpected(instances.error());
  std::vector<std::pair<std::uint32_t, model::StateContract>> out;
  for (std::uint32_t l = 0; l < instances->layers.size(); ++l) {
    model::StateContract layer;
    const auto add = [&](const Instance& in) {
      if (in.def->state == nullptr) return;
      model::StateContract contract = in.def->state(in);
      for (auto& t : contract.tensors) layer.tensors.push_back(std::move(t));
    };
    if (l == 0 && instances->embedding) add(*instances->embedding);
    for (const Instance& in : instances->layers[l]) add(in);
    if (!layer.tensors.empty()) out.emplace_back(l, std::move(layer));
  }
  return out;
}

std::expected<model::StateLayoutDerived, std::string> StageLayout(const spec::ModelSpec& spec,
                                                                  std::size_t stage,
                                                                  std::uint32_t context,
                                                                  std::uint32_t max_rows,
                                                                  std::uint32_t span_rows) {
  auto contracts = StageContracts(spec, stage);
  if (!contracts) return std::unexpected(contracts.error());
  return model::ExtentLayout(*contracts, context, max_rows, model::kStateExtent, span_rows);
}

std::expected<std::uint32_t, std::string> StagePrefillRows(const spec::ModelSpec& model,
                                                           std::size_t stage, std::uint32_t context,
                                                           std::uint32_t requested,
                                                           bool rounded_selection) {
  if (!context || !requested || stage >= model.stages.size() ||
      context > model.stages[stage].context)
    return Refused("prompt mask bound requires a nonzero context/chunk within the stored spec");
  auto instances = InstancesOf(model, stage);
  if (!instances) return std::unexpected(instances.error());
  struct Geometry {
    model::StateContract contract;
    std::vector<MaskUse> masks;
    bool exact;
  };
  std::vector<Geometry> geometry;
  for (const Instance* in : All(*instances)) {
    if (!in->def->masks) continue;
    if (!in->def->state) return Refused("a mask declaration has no state contract");
    Geometry g{in->def->state(*in), in->def->masks(*in), in->def->exact_masks};
    if (g.masks.empty()) continue;
    // Laid out alone below: a tensor an earlier layer owns (shared_in_stage)
    // has its owner's geometry, sized as its own.
    for (auto& t : g.contract.tensors) t.shared_in_stage = false;
    for (const MaskUse& mask : g.masks)
      if (mask.tensor >= g.contract.tensors.size() || !mask.plane_bytes ||
          g.contract.tensors[mask.tensor].borrowed_from_target)
        return Refused("prompt mask declaration lacks owned state or a valid byte width");
    geometry.push_back(std::move(g));
  }
  const auto fits = [&](std::uint32_t rows) {
    ir::Builder builder;
    const std::uint64_t read = Pad(context, 256);
    StepContext step(
        builder,
        {{.rows = rows, .past = context - rows, .read_cells = static_cast<std::uint32_t>(read)}},
        false);
    constexpr std::uint64_t limit = std::numeric_limits<std::int32_t>::max();
    for (const Geometry& g : geometry) {
      const std::array contracts{std::pair{std::uint32_t{0}, g.contract}};
      // Rings at their widest (a span as wide as the chunk: RingSlackRows'
      // most), so the bound holds whatever spans the layout carries.
      auto layout = model::ExtentLayout(contracts, context, rows, model::kStateExtent, rows);
      if (!layout) return false;
      std::uint64_t bank = 0;
      for (const MaskUse& mask : g.masks) {
        const auto item =
            std::ranges::find(layout->items, mask.tensor, &model::StateLayoutDerived::Item::tensor);
        if (item == layout->items.end()) return false;
        const auto cells = step.ReadCells(0, KeyOf(item->contract, item->cells));
        bank = mask.join_previous ? bank + cells : cells;
        const auto padded_rows = g.exact ? rows : Pad(rows, kMaskRowAlign);
        if (cells > limit / mask.plane_bytes / padded_rows ||
            bank > limit / mask.plane_bytes / rows)
          return false;
        if ((!rounded_selection || !mask.indexer_selected || cells > mask.rounded_fusion_limit) &&
            mask.selection_bytes && cells > mask.selection_above &&
            cells > limit / mask.selection_bytes / rows)
          return false;
      }
    }
    return true;
  };
  std::uint32_t low = 0;
  std::uint32_t high = std::min(context, requested);
  while (low < high) {
    const auto middle = high - ((high - low) / 2);
    if (fits(middle))
      low = middle;
    else
      high = middle - 1;
  }
  if (!low) return Refused("even one prompt row exceeds its mask/state/index budget");
  return low;
}

std::expected<bool, std::string> StageIndexedMasks(const spec::ModelSpec& spec, std::size_t stage) {
  auto instances = InstancesOf(spec, stage);
  if (!instances) return std::unexpected(instances.error());
  return IndexedMasks(*instances);
}

std::expected<model::Batching, std::string> StageBatching(const spec::ModelSpec& spec,
                                                          std::size_t stage) {
  auto instances = InstancesOf(spec, stage);
  if (!instances) return std::unexpected(instances.error());
  // The primitive graph joins any rows of up to kMaxSegments owners: its
  // products join rows, attention runs per owner over its own cache.
  model::Batching out{.max_segments = static_cast<std::uint32_t>(kMaxSegments),
                      .join_prefill = true,
                      .mixed_heads = true};
  for (const Instance* in : All(*instances)) {
    if (in->def->batching != nullptr) out = Tighter(out, in->def->batching(*in));
  }
  return out;
}

// ------------------------------------------------------------ step context

StepContext::StepContext(ir::Builder& b, std::vector<SegmentRows> segments, bool greedy)
    : b_(b), segments_(std::move(segments)), greedy_(greedy) {
  for (const SegmentRows& s : segments_) {
    rows_ += s.rows;
    outputs_ += s.outputs;
    sampled_ = sampled_ || s.sampled;
  }
  segment_positions_.resize(segments_.size());
}

void StepContext::SetComponent(std::uint16_t component) { component_ = component; }

ir::TensorId StepContext::Input(InputKind kind, std::uint8_t segment,
                                const format::TensorFormat& format, const CellKey& cells,
                                std::uint64_t read, std::string_view name,
                                const ir::InputParams& fact) {
  // Cached and newly emitted framework inputs must leave the caller's
  // component and row ownership identical. Otherwise a first lazy input
  // silently makes the remainder of an owner's fragment joined.
  const auto context = b_.context();
  b_.SetComponent(kFrameworkComponent);
  if (segment == ir::kJoinedSegment) {
    b_.SetJoined();
  } else {
    b_.SetOwner(segment);
  }
  const ir::TensorId id = b_.Input(format, name, fact);
  b_.SetContext(context);
  inputs_.push_back({.tensor = id, .kind = kind, .segment = segment, .cells = cells, .read = read});
  return id;
}

ir::TensorId StepContext::Tokens() {
  if (!tokens_.valid()) {
    tokens_ = Input(InputKind::kTokens, ir::kJoinedSegment,
                    ir::Dense(format::Encoding::kI32, ir::ShapeOf({rows_})), {}, 0, "tokens");
  }
  return tokens_;
}

void StepContext::KeepSuffix(std::uint32_t rows) {
  base::Check(segments_.size() == 1 && rows >= outputs_ && rows > 0 && rows < rows_,
              "valid prompt suffix");
  const auto drop = rows_ - rows;
  skipped_ += drop;
  segments_[0].past += drop;
  segments_[0].rows = rows_ = rows;
  const auto slice = [&](ir::TensorId id) {
    const auto d = b_.tensor(id);
    return b_.View(id, ir::ShapeOf({rows}), d.nb, drop * d.nb[0]);
  };
  positions_ = slice(Positions());
  segment_positions_[0] = positions_;
  for (auto& [key, id] : store_cells_) id = slice(id);
  for (auto& [key, id] : visible_cells_) id = slice(id);
  // Rebase only the gather indices. Absolute positions and state addresses
  // above still refer to the original prompt.
  output_rows_ = {};
}

ir::TensorId StepContext::Positions() {
  if (!positions_.valid()) {
    positions_ = Input(InputKind::kPositions, ir::kJoinedSegment,
                       ir::Dense(format::Encoding::kI32, ir::ShapeOf({rows_})), {}, 0, "positions",
                       {.fact = ir::InputFact::kPositions, .sections = 1});
  }
  return positions_;
}

ir::TensorId StepContext::OutputRows() {
  if (skipped_) {
    static constexpr HostInputDef kSuffixOutputs{
        .name = "suffix_outputs",
        .joined = true,
        .count = [](const HostInputSpec&, std::span<const SegmentRows> segments, std::uint8_t,
                    const CellKey&) -> std::uint64_t { return segments.front().outputs; },
        .emit = [](const StepInput& input, const planner::StepShape& shape,
                   InputValueSink& out) -> std::expected<void, std::string> {
          if (shape.segments.size() != 1 || input.ratio < shape.outputs() ||
              input.ratio > shape.rows())
            return Refused("invalid suffix outputs");
          for (auto i = input.ratio - shape.outputs(); i < input.ratio; ++i) out.push_back(i);
          return out.Finish();
        }};
    return HostInput({.def = &kSuffixOutputs, .ratio = rows_});
  }
  if (!output_rows_.valid()) {
    output_rows_ =
        Input(InputKind::kOutputRows, ir::kJoinedSegment,
              ir::Dense(format::Encoding::kI32, ir::ShapeOf({outputs_})), {}, 0, "out_ids");
  }
  return output_rows_;
}

ir::TensorId StepContext::SampleRows() {
  if (!sample_rows_.valid()) {
    sample_rows_ =
        Input(InputKind::kSampleRows, ir::kJoinedSegment,
              ir::Dense(format::Encoding::kI32, ir::ShapeOf({ir::kSampleRowWords, outputs_})), {},
              0, "sample_rows");
  }
  return sample_rows_;
}

ir::TensorId StepContext::Features(std::uint64_t width) {
  if (!features_.valid()) {
    features_ =
        Input(InputKind::kFeatures, ir::kJoinedSegment,
              ir::Dense(format::Encoding::kF32, ir::ShapeOf({width, rows_})), {}, 0, "features");
  }
  return features_;
}

ir::TensorId StepContext::Embeds(std::size_t segment, std::uint64_t width) {
  if (const auto at = embeds_.find(segment); at != embeds_.end()) return at->second;
  const ir::TensorId id =
      Input(InputKind::kEmbeds, static_cast<std::uint8_t>(segment),
            ir::Dense(format::Encoding::kF32, ir::ShapeOf({width, segments_.at(segment).rows})), {},
            0, std::format("embeds.{}", segment));
  embeds_.emplace(segment, id);
  return id;
}

ir::TensorId StepContext::EmbedRows() {
  if (!embed_rows_.valid()) {
    embed_rows_ =
        Input(InputKind::kEmbedRows, ir::kJoinedSegment,
              ir::Dense(format::Encoding::kI32, ir::ShapeOf({rows_})), {}, 0, "embed_rows");
  }
  return embed_rows_;
}

ir::TensorId StepContext::LayerEmbeds(std::uint32_t index, std::uint64_t width) {
  if (const auto at = layer_embeds_.find(index); at != layer_embeds_.end()) return at->second;
  const ir::TensorId id = Input(InputKind::kLayerEmbeds, ir::kJoinedSegment,
                                ir::Dense(format::Encoding::kF32, ir::ShapeOf({width, rows_})), {},
                                0, std::format("layer_embeds.{}", index));
  inputs_.back().component = static_cast<std::uint16_t>(index);
  layer_embeds_.emplace(index, id);
  return id;
}

ir::TensorId StepContext::SpanEnds(std::size_t segment) {
  if (const auto at = span_ends_.find(segment); at != span_ends_.end()) return at->second;
  const ir::TensorId id =
      Input(InputKind::kSpanEnds, static_cast<std::uint8_t>(segment),
            ir::Dense(format::Encoding::kI32, ir::ShapeOf({segments_.at(segment).rows})), {}, 0,
            std::format("span_ends.{}", segment));
  span_ends_.emplace(segment, id);
  return id;
}

ir::TensorId StepContext::SequenceBounds() {
  if (!sequence_bounds_.valid()) {
    sequence_bounds_ =
        Input(InputKind::kSequenceBounds, ir::kJoinedSegment,
              ir::Dense(format::Encoding::kI32, ir::ShapeOf({2, rows_})), {}, 0, "sequence_bounds");
  }
  return sequence_bounds_;
}

ir::TensorId StepContext::QueryTags(std::size_t segment) {
  if (const auto at = query_tags_.find(segment); at != query_tags_.end()) return at->second;
  const ir::TensorId id =
      Input(InputKind::kQueryTags, static_cast<std::uint8_t>(segment),
            ir::Dense(format::Encoding::kI32, ir::ShapeOf({2, segments_.at(segment).rows})), {}, 0,
            std::format("q_tags.{}", segment));
  query_tags_.emplace(segment, id);
  return id;
}

ir::TensorId StepContext::CellTags(std::size_t segment, std::uint64_t read) {
  const auto key = std::pair{segment, read};
  if (const auto at = cell_tags_.find(key); at != cell_tags_.end()) return at->second;
  const ir::TensorId id = Input(InputKind::kCellTags, static_cast<std::uint8_t>(segment),
                                ir::Dense(format::Encoding::kI32, ir::ShapeOf({2, read})), {}, read,
                                std::format("cell_tags.{}.{}", segment, read));
  cell_tags_.emplace(key, id);
  return id;
}

ir::TensorId StepContext::FindDecisionMask(std::size_t segment, std::uint64_t read,
                                           std::uint64_t q_rows) const {
  const auto at = decision_masks_.find(std::tuple{segment, read, q_rows});
  return at == decision_masks_.end() ? ir::TensorId{} : at->second;
}

void StepContext::CacheDecisionMask(std::size_t segment, std::uint64_t read, ir::TensorId mask,
                                    std::uint64_t q_rows) {
  decision_masks_.emplace(std::tuple{segment, read, q_rows}, mask);
}

ir::TensorId StepContext::LabelIds(std::size_t segment) {
  if (const auto at = label_ids_.find(segment); at != label_ids_.end()) return at->second;
  const std::uint32_t count = segments_.at(segment).label_count;
  const ir::TensorId id = Input(InputKind::kLabelIds, static_cast<std::uint8_t>(segment),
                                ir::Dense(format::Encoding::kI32, ir::ShapeOf({count})), {}, count,
                                std::format("label_ids.{}", segment));
  label_ids_.emplace(segment, id);
  return id;
}

ir::TensorId StepContext::StoreCells(std::size_t segment, const CellKey& cells) {
  const auto key = std::pair{segment, cells};
  if (const auto at = store_cells_.find(key); at != store_cells_.end()) return at->second;
  const ir::TensorId id = Input(
      InputKind::kStoreCells, static_cast<std::uint8_t>(segment),
      ir::Dense(format::Encoding::kI64, ir::ShapeOf({segments_.at(segment).rows + skipped_})),
      cells, 0, std::format("cells.{}.{}{}", segment, cells.capacity, cells.ring ? ".ring" : ""));
  const auto active =
      skipped_ ? b_.View(id, ir::ShapeOf({rows_}), b_.tensor(id).nb, 8ULL * skipped_) : id;
  store_cells_.emplace(key, active);
  return active;
}

ir::TensorId StepContext::SubStoreCells(std::size_t segment, const CellKey& cells,
                                        std::uint32_t first, std::uint32_t rows) {
  const ir::TensorId all = StoreCells(segment, cells);
  const format::Shape shape = ir::ShapeOf({rows});
  const std::uint64_t row_bytes = sizeof(std::int64_t);
  return b_.View(all, shape, {row_bytes, row_bytes * rows, row_bytes * rows, row_bytes * rows},
                 std::uint64_t{first} * row_bytes);
}

std::expected<ir::TensorId, std::string> StepContext::SubMask(std::size_t segment,
                                                              const CellKey& cells,
                                                              std::uint32_t window,
                                                              std::uint32_t first,
                                                              std::uint32_t rows) {
  if (segment >= segments_.size()) return Refused("a sub-segment mask of no segment");
  const SegmentRows& seg = segments_[segment];
  if (rows == 0 || first >= seg.rows || rows > seg.rows - first)
    return Refused("a sub-segment past its segment's rows");
  if (!cells.ring || cells.chunk != 0 || cells.frozen || cells.recent || cells.block != 0)
    return Refused("sub-segments of other than a plain window ring");
  const auto key = std::tuple{segment, cells, window, first, rows};
  if (const auto at = sub_masks_.find(key); at != sub_masks_.end()) return at->second;
  const std::uint64_t read = ReadCells(segment, cells);
  const auto context = b_.context();
  b_.SetComponent(kFrameworkComponent);
  b_.SetOwner(static_cast<std::uint8_t>(segment));
  const ir::TensorId held =
      Input(InputKind::kCellPositions, static_cast<std::uint8_t>(segment),
            ir::Dense(format::Encoding::kI32, ir::ShapeOf({read})), cells, read,
            std::format("held.{}.{}.ring.sub{}+{}", segment, cells.capacity, first, rows));
  inputs_.back().sub_first = first;
  inputs_.back().sub_rows = rows;
  const ir::TensorId positions = SegmentPositions(segment);
  b_.SetComponent(kFrameworkComponent);
  b_.SetOwner(static_cast<std::uint8_t>(segment));
  const format::Shape row_shape = ir::ShapeOf({rows});
  const ir::TensorId sub_positions = b_.View(
      positions, row_shape, {4, 4ULL * rows, 4ULL * rows, 4ULL * rows}, std::uint64_t{first} * 4);
  const ir::MaskParams params{.kind = ir::MaskKind::kWindow, .window = window};
  // A segment's bidirectional spans: its sub-segment's rows see up to their
  // span's last row (each span within one sub-segment; the host mask
  // refuses one that crosses its rows, engine/step_inputs.cc).
  ir::TensorId mask{};
  if (seg.spans && SpansSee(MaskDecl{.cells = cells, .window = window})) {
    const ir::TensorId ends = SpanEnds(segment);
    b_.SetComponent(kFrameworkComponent);
    b_.SetOwner(static_cast<std::uint8_t>(segment));
    const ir::TensorId sub_ends = b_.View(
        ends, row_shape, {4, 4ULL * rows, 4ULL * rows, 4ULL * rows}, std::uint64_t{first} * 4);
    mask = b_.MaskBuild(sub_positions, held, sub_ends, Pad(rows, kMaskRowAlign), params,
                        format::Encoding::kF16);
  } else {
    mask =
        b_.MaskBuild(sub_positions, held, Pad(rows, kMaskRowAlign), params, format::Encoding::kF16);
  }
  b_.SetJoined();
  b_.SetContext(context);
  sub_masks_.emplace(key, mask);
  return mask;
}

ir::TensorId StepContext::OutputCells(std::size_t segment, const CellKey& cells) {
  const auto key = std::pair{segment, cells};
  if (const auto at = output_cells_.find(key); at != output_cells_.end()) return at->second;
  const ir::TensorId id =
      Input(InputKind::kOutputCells, static_cast<std::uint8_t>(segment),
            ir::Dense(format::Encoding::kI64, ir::ShapeOf({segments_.at(segment).outputs})), cells,
            0, std::format("tap_cells.{}.{}", segment, cells.capacity));
  output_cells_.emplace(key, id);
  return id;
}

ir::TensorId StepContext::BlockCells(std::size_t segment, const CellKey& cells,
                                     std::uint64_t blocks) {
  const auto key = std::tuple{segment, cells, blocks};
  if (const auto at = block_cells_.find(key); at != block_cells_.end()) return at->second;
  const ir::TensorId id = Input(InputKind::kStoreCells, static_cast<std::uint8_t>(segment),
                                ir::Dense(format::Encoding::kI64, ir::ShapeOf({blocks})), cells,
                                blocks, std::format("block_cells.{}.{}", segment, cells.block));
  block_cells_.emplace(key, id);
  return id;
}

namespace {
// A chunked ring's read of a segment (model::ChunkReadOf), within the
// cells every other read of the step covers (min(capacity, read cells):
// backed); nullopt where it reads those whole.
std::optional<model::ChunkRead> ChunkCells(const SegmentRows& seg, const CellKey& cells,
                                           std::uint32_t align) {
  if (cells.chunk == 0 || !cells.ring || cells.frozen || cells.recent || cells.block != 0)
    return std::nullopt;
  auto read = model::ChunkReadOf(seg.past, seg.rows, cells.chunk, cells.capacity, align);
  const std::uint64_t whole = std::min<std::uint64_t>(cells.capacity, seg.read_cells);
  if (!read || read->first >= whole) return std::nullopt;
  read->count = std::min(read->count, whole - read->first);
  return read;
}
}  // namespace

std::uint64_t StepContext::ReadFirst(std::size_t segment, const CellKey& cells) const {
  const auto chunk = ChunkCells(segments_.at(segment), cells, read_align_);
  return chunk ? chunk->first : 0;
}

std::uint64_t StepContext::ReadCells(std::size_t segment, const CellKey& cells) const {
  const SegmentRows& seg = segments_.at(segment);
  const std::uint64_t read = seg.read_cells;
  if (const auto chunk = ChunkCells(seg, cells, read_align_)) return chunk->count;
  // A positions-basis block tensor's: the blocks its positions complete,
  // aligned to both the state contract's cell padding and `read_align_ / block`.
  if (cells.block != 0 && cells.positions) {
    const std::uint64_t end = std::uint64_t{seg.past} + (cells.frozen ? 0 : seg.rows);
    const std::uint32_t pad = CompressedReadCellPad(cells.cell_pad, read_align_, cells.block);
    return std::min(cells.capacity, CompressedReadCells(end, cells.block, pad));
  }
  // A block tensor's cells are blocks of the read cells.
  if (cells.block != 0)
    return std::min<std::uint64_t>(cells.capacity, Pad(read, cells.block) / cells.block);
  // A ring of recent positions that reads whole (ring_reads_whole: a block
  // drafter's injected cache in attention.dense) is read whole: its
  // positions are its segments' last, in any of its cells, and its mask
  // hides the cells it does not hold. Other recent rings (DSpark's injected
  // window, compressor rings) keep min(capacity, read cells).
  if (cells.ring && cells.recent && cells.whole) return cells.capacity;
  const std::uint64_t cap = std::min<std::uint64_t>(cells.capacity, read);
  // A per-position tensor's last partial pad: the capacity is the context at the cell padding
  // (256), the cells past the context are backed and past every position (every mask hides them),
  // and a read within the final pad of it takes the whole capacity. Without this a context that
  // is not a multiple of 256 capped the widest read at the bare context, a count a kernel that
  // takes padded cells only (the absorbed-MLA attention) refuses, so the runtime did not start
  // (F5 review B1). Aligned reads below the capacity are multiples of the padding already, so
  // only the read at or just under the context's end changes, for any component.
  if (!cells.ring && !cells.fixed && !cells.per_row && !cells.recent) {
    if (cells.read_block != 0) {
      const std::uint64_t rounded = Pad(cap, cells.read_block);
      if (rounded <= cells.capacity) return rounded;
    }
    if (cells.cell_pad != 0 && cells.capacity >= 2 * std::uint64_t{cells.cell_pad} &&
        cap < cells.capacity && cells.capacity - cap < cells.cell_pad) {
      return cells.capacity;
    }
  }
  return cap;
}

std::expected<ir::TensorId, std::string> StepContext::Mask(std::size_t segment,
                                                           const CellKey& cells,
                                                           std::uint32_t window, bool ahead,
                                                           bool exact, bool chunked) const {
  const auto at = masks_.find(
      {segment,
       MaskKey{
           .cells = cells, .window = window, .ahead = ahead, .exact = exact, .chunked = chunked}});
  if (at == masks_.end()) return Refused("a mask its component did not declare");
  return at->second;
}

ir::TensorId StepContext::HeldPositions(std::size_t segment, const CellKey& cells) {
  const std::uint64_t read = ReadCells(segment, cells);
  const std::uint64_t first = ReadFirst(segment, cells);
  const auto key = std::tuple{segment, cells, read};
  if (const auto at = cell_positions_.find(key); at != cell_positions_.end()) return at->second;
  const ir::TensorId held =
      Input(InputKind::kCellPositions, static_cast<std::uint8_t>(segment),
            ir::Dense(format::Encoding::kI32, ir::ShapeOf({read})), cells, read,
            std::format("held.{}.{}{}{}{}{}", segment, cells.capacity, cells.ring ? ".ring" : "",
                        cells.frozen ? ".frozen" : "",
                        cells.block != 0 ? std::format(".block{}", cells.block) : std::string(),
                        first != 0 ? std::format(".from{}", first) : std::string()));
  inputs_.back().first = first;
  cell_positions_.emplace(key, held);
  return held;
}

ir::TensorId StepContext::CellPositionValues(std::size_t segment, const CellKey& cells,
                                             std::uint32_t sub_first, std::uint32_t sub_rows) {
  const std::uint64_t read = ReadCells(segment, cells);
  const std::uint64_t first = ReadFirst(segment, cells);
  const auto key = std::tuple{segment, cells, sub_first, sub_rows};
  if (const auto at = cell_position_values_.find(key); at != cell_position_values_.end())
    return at->second;
  const auto context = b_.context();
  b_.SetComponent(kFrameworkComponent);
  b_.SetOwner(static_cast<std::uint8_t>(segment));
  const ir::TensorId held =
      Input(InputKind::kCellPositions, static_cast<std::uint8_t>(segment),
            ir::Dense(format::Encoding::kI32, ir::ShapeOf({read})), cells, read,
            std::format("held.values.{}.{}{}{}+{}", segment, cells.capacity,
                        cells.ring ? ".ring" : "", sub_first, sub_rows));
  inputs_.back().first = first;
  inputs_.back().sub_first = sub_first;
  inputs_.back().sub_rows = sub_rows;
  inputs_.back().values = true;
  b_.SetContext(context);
  cell_position_values_.emplace(key, held);
  return held;
}

std::expected<ir::TensorId, std::string> StepContext::VisibleCells(std::size_t segment,
                                                                   const CellKey& cells,
                                                                   std::uint64_t read,
                                                                   std::uint64_t visible_capacity) {
  if (segment >= segments_.size()) return Refused("visible counts of no segment");
  const auto& seg = segments_[segment];
  StepInput input{.kind = InputKind::kVisibleCells,
                  .segment = 0,
                  .cells = cells,
                  .read = read,
                  .visible_capacity = visible_capacity};
  planner::StepShape shape;
  shape.segments.push_back({.slot = seg.slot, .rows = seg.rows, .past = seg.past});
  if (auto values = InputValues(input, shape, {}); !values) return std::unexpected(values.error());
  const auto key = std::tuple{segment, cells, read, visible_capacity};
  if (const auto at = visible_cells_.find(key); at != visible_cells_.end()) return at->second;
  const auto id =
      Input(InputKind::kVisibleCells, static_cast<std::uint8_t>(segment),
            ir::Dense(format::Encoding::kI32, ir::ShapeOf({seg.rows + skipped_})), cells, read,
            std::format("visible.{}.{}.{}", segment, read, visible_capacity));
  inputs_.back().visible_capacity = visible_capacity;
  const auto active =
      skipped_ ? b_.View(id, ir::ShapeOf({rows_}), b_.tensor(id).nb, 4ULL * skipped_) : id;
  visible_cells_.emplace(key, active);
  return active;
}

ir::TensorId StepContext::SegmentPositions(std::size_t segment) {
  if (!segment_positions_.at(segment).valid()) {
    const SegmentRows& seg = segments_.at(segment);
    const auto context = b_.context();
    b_.SetComponent(kFrameworkComponent);
    b_.SetJoined();
    const ir::TensorId all = Positions();
    const format::Shape shape = ir::ShapeOf({seg.rows});
    segment_positions_[segment] =
        b_.View(all, shape, {4, 4ULL * seg.rows, 4ULL * seg.rows, 4ULL * seg.rows},
                std::uint64_t{seg.first_row} * 4);
    b_.SetContext(context);
  }
  return segment_positions_[segment];
}

ir::TensorId StepContext::Positions(std::uint8_t sections) {
  if (sections <= 1) return Positions();
  if (const auto at = sectioned_.find(sections); at != sectioned_.end()) return at->second;
  const ir::TensorId id =
      Input(InputKind::kPositions, ir::kJoinedSegment,
            ir::Dense(format::Encoding::kI32, ir::ShapeOf({std::uint64_t{sections} * rows_})), {},
            0, std::format("positions.{}", sections),
            {.fact = ir::InputFact::kPositions, .sections = sections});
  inputs_.back().sections = sections;
  sectioned_.emplace(sections, id);
  return id;
}

ir::TensorId StepContext::StateRow() {
  if (!state_row_.valid()) {
    state_row_ = Input(InputKind::kStoreCells, ir::kJoinedSegment,
                       ir::Dense(format::Encoding::kI64, ir::ShapeOf({1})),
                       {.capacity = 1, .fixed = true}, 0, "state_row");
  }
  return state_row_;
}

ir::TensorId StepContext::BlockPositions(std::size_t segment, const CellKey& cells,
                                         std::uint64_t blocks, std::uint8_t sections) {
  const auto key = std::tuple{segment, cells, blocks, sections};
  if (const auto at = blocks_.find(key); at != blocks_.end()) return at->second;
  const ir::TensorId id =
      Input(InputKind::kBlockPositions, static_cast<std::uint8_t>(segment),
            ir::Dense(format::Encoding::kI32, ir::ShapeOf({std::uint64_t{sections} * blocks})),
            cells, blocks, std::format("block_pos.{}.{}", segment, cells.block));
  inputs_.back().sections = sections;
  blocks_.emplace(key, id);
  return id;
}

ir::TensorId StepContext::SideRows(std::uint16_t component, std::uint64_t count) {
  if (const auto at = side_rows_.find(component); at != side_rows_.end()) return at->second;
  const ir::TensorId id = Input(InputKind::kSideRows, ir::kJoinedSegment,
                                ir::Dense(format::Encoding::kI32, ir::ShapeOf({count * rows_})), {},
                                count, std::format("side_rows.{}", component));
  inputs_.back().component = component;
  side_rows_.emplace(component, id);
  return id;
}

void StepContext::PublishSharedIndex(std::size_t segment, std::string_view key,
                                     ir::TensorId indices, std::uint64_t read_cells,
                                     std::uint64_t top_k, std::uint64_t rows,
                                     std::uint32_t producer_layer) {
  shared_indices_.insert_or_assign(std::pair{segment, std::string(key)},
                                   SharedIndexEntry{.indices = indices,
                                                    .read_cells = read_cells,
                                                    .top_k = top_k,
                                                    .rows = rows,
                                                    .producer_layer = producer_layer});
}

std::expected<StepContext::SharedIndexEntry, std::string> StepContext::SharedIndex(
    std::size_t segment, std::string_view key, std::uint64_t read_cells, std::uint64_t top_k,
    std::uint64_t rows, std::uint32_t consumer_layer) const {
  const auto it = shared_indices_.find(std::pair{segment, std::string(key)});
  if (it == shared_indices_.end()) {
    return Refused(std::format(
        "shared index '{}' missing for segment {} (no preceding full producer)", key, segment));
  }
  const SharedIndexEntry& e = it->second;
  if (e.producer_layer >= consumer_layer) {
    return Refused(
        std::format("shared index '{}' invalid layer order on segment {}: producer {} >= "
                    "consumer {}",
                    key, segment, e.producer_layer, consumer_layer));
  }
  if (e.read_cells != read_cells || e.top_k != top_k || e.rows != rows) {
    return Refused(std::format(
        "shared index '{}' geometry mismatch on segment {}: producer ({},{},{}) vs consumer "
        "({},{},{})",
        key, segment, e.read_cells, e.top_k, e.rows, read_cells, top_k, rows));
  }
  if (read_cells > top_k && !e.indices.valid()) {
    return Refused(std::format(
        "shared index '{}' missing selection tensor on segment {} for read={} > top_k={}", key,
        segment, read_cells, top_k));
  }
  return e;
}

std::expected<std::uint64_t, std::string> CommitSaveBound(const spec::ModelSpec& model,
                                                          std::uint32_t owners) {
  if (owners == 0 || owners > kMaxSegments) return Refused("invalid commit-save owner envelope");
  std::uint64_t total = 0;
  const auto add = [&](const spec::ComponentRef& ref) -> bool {
    const auto* def = Find(ref.kind, ref.version);
    return def != nullptr &&
           !__builtin_add_overflow(total, std::uint64_t{def->max_commit_saves} * owners, &total);
  };
  const auto optional = [&](const std::optional<spec::ComponentRef>& ref) {
    return !ref || add(*ref);
  };
  for (const auto& stage : model.stages) {
    if (!optional(stage.embedding) || !optional(stage.stream.mixing) ||
        !optional(stage.heads.final_norm) || !optional(stage.heads.output))
      return Refused("unknown component or overflowing commit-save bound");
    for (const auto& side : stage.side)
      if (!add(side.source)) return Refused("unknown side component or commit-save overflow");
    for (const auto& layer : stage.layers)
      for (const auto& ref : layer.components)
        if (!add(ref)) return Refused("unknown layer component or commit-save overflow");
    for (const auto& ref : stage.heads.mtp)
      if (!add(ref)) return Refused("unknown head component or commit-save overflow");
  }
  return total;
}

void StepContext::Save(const Instance& in, std::string_view what, ir::TensorId tensor,
                       std::uint8_t segment) {
  const std::uint64_t limit =
      in.def ? std::uint64_t{in.def->max_commit_saves} * segments_.size() : 0;
  const auto count = std::ranges::count_if(saves_, [&](const CommitSave& save) {
    return save.layer == in.layer && save.component == in.index;
  });
  if (std::cmp_greater_equal(count, limit) ||
      (segment != ir::kJoinedSegment && segment >= segments_.size())) {
    b_.Refuse(ir::GraphError::kBounds, "component exceeds its declared commit-save bound");
    return;
  }

  // The rows of the save's buffer: the segment's (the step's, joined).
  ir::TensorId rows = save_rows_[segment];
  if (!rows.valid()) {
    const std::uint32_t n = segment == ir::kJoinedSegment ? rows_ : segments_.at(segment).rows;
    rows = Input(
        InputKind::kStoreCells, segment, ir::Dense(format::Encoding::kI64, ir::ShapeOf({n})),
        {.capacity = n, .per_row = true, .first_row = 0}, 0, std::format("save_rows.{}", segment));
    save_rows_[segment] = rows;
    // Lowerings store saves after the IR launches; the indices stay live
    // through those stores even though no IR node reads them.
    b_.Keep(rows);
  }
  // The save's explicitly named owner also applies to subsequent emission.
  if (segment != ir::kJoinedSegment) b_.SetOwner(segment);
  saves_.push_back({.layer = in.layer,
                    .component = in.index,
                    .what = std::string(what),
                    .segment = segment,
                    .tensor = tensor,
                    .rows = rows});
}

ir::TensorId StepContext::Saved(const Instance& in, std::string_view what, std::size_t segment,
                                std::uint64_t width) {
  const ir::TensorId id =
      Input(InputKind::kCommitRows, static_cast<std::uint8_t>(segment),
            ir::Dense(format::Encoding::kF32, ir::ShapeOf({width, segments_.at(segment).rows})), {},
            0, std::format("saved.{}.{}.{}", in.layer, what, segment));
  inputs_.back().component = in.index;
  inputs_.back().layer = in.layer;
  inputs_.back().what = std::string(what);
  return id;
}

std::expected<void, std::string> StepContext::DeclareMasks(std::span<const MaskKey> masks) {
  // Bidirectional spans (q_end) are host masks of a plain or windowed
  // causal kind: an exact-rows mask (a kernel that builds its own causal
  // rows from positions) or a chunked window would drop or misplace them.
  for (const SegmentRows& seg : segments_) {
    if (!seg.spans) continue;
    for (const MaskKey& key : masks)
      if (SpansSee(key) && (key.exact || key.chunked))
        return std::unexpected(
            "bidirectional spans in a stage whose masks are exact-rows or chunked windows");
  }
  // Causal first, then by window (each window's plain before its kind's);
  // cells within.
  std::vector<MaskKey> order(masks.begin(), masks.end());
  std::ranges::sort(order, [](const MaskKey& a, const MaskKey& b) {
    return std::tie(a.window, a.ahead, a.chunked, a.cells, a.exact) <
           std::tie(b.window, b.ahead, b.chunked, b.cells, b.exact);
  });
  order.erase(std::ranges::unique(order).begin(), order.end());
  for (std::size_t s = 0; s < segments_.size(); ++s) {
    const SegmentRows& seg = segments_[s];
    for (const MaskKey& key : order) {
      if (masks_.contains({s, key})) continue;
      const ir::TensorId held = HeldPositions(s, key.cells);
      const ir::TensorId positions = SegmentPositions(s);
      b_.SetComponent(kFrameworkComponent);
      b_.SetOwner(static_cast<std::uint8_t>(s));
      ir::MaskParams params{.kind = key.window == 0 ? ir::MaskKind::kCausal : ir::MaskKind::kWindow,
                            .exact_rows = key.exact,
                            .chunked = key.chunked,
                            .window = key.window};
      if (key.ahead) params.kind = ir::MaskKind::kAhead;
      const std::uint64_t mask_rows = key.exact ? seg.rows : Pad(seg.rows, kMaskRowAlign);
      // A segment with bidirectional spans (an injected image's rows): its
      // rows see up to their span's last row (kMaskBuild's q_end). A block
      // drafter's ahead mask sees later rows already; no span joins it.
      const ir::TensorId mask =
          seg.spans && SpansSee(key)
              ? b_.MaskBuild(positions, held, SpanEnds(s), mask_rows, params,
                             format::Encoding::kF16)
              : b_.MaskBuild(positions, held, mask_rows, params, format::Encoding::kF16);
      b_.SetJoined();
      b_.SetComponent(component_);
      masks_.emplace(std::pair{s, key}, mask);
    }
  }
  return {};
}

ir::TensorId StepContext::HostInput(const HostInputSpec& spec, std::size_t segment,
                                    const CellKey& cells) {
  base::Check(spec.def != nullptr && spec.def->count != nullptr && spec.def->emit != nullptr,
              "a host-computed input has a provider");
  const std::uint8_t seg =
      segment >= segments_.size() ? ir::kJoinedSegment : static_cast<std::uint8_t>(segment);
  const auto key = std::tuple{spec, static_cast<std::size_t>(seg), cells};
  if (const auto at = host_inputs_.find(key); at != host_inputs_.end()) return at->second;
  // Providers describe their input against the uncut step shape, the
  // same shape used when the runner stages this leaf.
  SegmentRows original;
  if (skipped_) {
    original = segments_.front();
    original.past -= skipped_;
    original.rows += skipped_;
  }
  const std::uint64_t count = spec.def->count(
      spec, skipped_ ? std::span<const SegmentRows>(&original, 1) : segments(), seg, cells);
  const std::string label = [&] {
    if (seg == ir::kJoinedSegment) return std::format("{}.{}", spec.def->name, spec.ratio);
    if (cells.capacity == 0) return std::format("{}.{}.{}", spec.def->name, seg, spec.ratio);
    if (spec.ratio != 0) {
      return std::format("{}.{}.{}.{}", spec.def->name, seg, spec.ratio, cells.capacity);
    }
    return std::format("{}.{}.{}", spec.def->name, seg, cells.capacity);
  }();
  const ir::TensorId id =
      Input(InputKind::kHostComputed, seg, ir::Dense(spec.def->encoding, ir::ShapeOf({count})),
            cells, 0, label);
  inputs_.back().host = spec;
  inputs_.back().ratio = spec.ratio;
  inputs_.back().overlap = spec.overlap;
  inputs_.back().ring = cells.capacity;
  host_inputs_.emplace(key, id);
  return id;
}

ir::TensorId StepContext::Hadamard(std::uint64_t n) {
  if (const auto at = hadamard_.find(n); at != hadamard_.end()) return at->second;
  const auto saved = b_.context();
  b_.SetComponent(kFrameworkComponent);
  b_.SetJoined();
  const ir::TensorId id = b_.Constant(ir::Dense(format::Encoding::kF32, ir::ShapeOf({n, n})),
                                      std::format("hadamard.{}", n));
  b_.SetContext(saved);
  inputs_.push_back({.tensor = id, .kind = InputKind::kHadamard, .read = n});
  hadamard_.emplace(n, id);
  return id;
}
// --------------------------------------------------------------- the step

namespace {

// The cells of a layer's contract tensor in the stage layout.
std::optional<std::size_t> ItemOf(const model::StateLayoutDerived& layout, std::uint32_t layer,
                                  std::uint32_t tensor) {
  for (std::size_t i = 0; i < layout.items.size(); ++i) {
    if (layout.items[i].layer == layer && layout.items[i].tensor == tensor) return i;
  }
  return std::nullopt;
}

CellKey KeyOf(const model::StateTensorContract& c, std::uint64_t cells) {
  CellKey key{.capacity = cells, .frozen = c.borrowed_from_target};
  switch (c.cells) {
    case model::CellRule::kRing:
      key.ring = true;
      key.chunk = c.chunked ? c.window : 0;
      // Only an owner's own ring attends in sub-segments (attention Emit):
      // a reader of a borrowed or shared ring keeps the chunk-fit check.
      key.sub_segments = c.sub_segments && !c.borrowed_from_target && !c.shared_in_stage;
      break;
    case model::CellRule::kPositionRing:
      key.ring = true;
      key.recent = true;
      key.whole = c.ring_reads_whole;
      break;
    case model::CellRule::kFixed:
      key.fixed = true;
      break;
    case model::CellRule::kPerBlock:
      key.block = c.block_ratio;
      key.positions = c.basis == model::BlockBasis::kPositions;
      key.cell_pad = c.cell_pad;
      break;
    case model::CellRule::kPerRow:
      key.per_row = true;
      key.first_row = c.row_carry;
      break;
    case model::CellRule::kPerPosition:
      key.read_block = c.read_block;
      break;
  }
  return key;
}

// The layout of stage `stage` from the bindings, if given.
const model::StateLayoutDerived* LayoutOf(const Bindings& bindings, std::size_t stage) {
  return stage < bindings.stages.size() ? bindings.stages[stage] : nullptr;
}

// Stage `owner`'s WeightRef of its tensor `name` (`part`): its first
// component binding it of its own artifact.
std::expected<ir::WeightRef, std::string> OwnerRef(const spec::ModelSpec& spec, std::uint16_t owner,
                                                   std::string_view name, format::PartRole part) {
  auto instances = InstancesOf(spec, owner);
  if (!instances) return std::unexpected(instances.error());
  for (const Instance* in : All(*instances)) {
    for (const spec::WeightBinding& w : in->ref->weights) {
      if (w.tensor == name && w.part == part && w.stage.empty()) {
        const auto role = RoleIndex(*in->def, w.role);
        if (!role) break;
        return ir::WeightRef{.stage = owner,
                             .component = in->index,
                             .role = *role,
                             .layer = in->layer,
                             .expert_array = w.experts};
      }
    }
  }
  return Refused(std::format("stage {} binds no {} of its own", spec.stages.at(owner).name, name));
}

std::expected<ir::WeightRef, std::string> ResolvedWeightRef(const spec::ModelSpec& spec,
                                                            std::uint16_t at, const Instance& in,
                                                            std::uint16_t role,
                                                            const RoleFormat& format) {
  if (!format.stage.empty()) {
    const auto owner = StageIndex(spec, format.stage);
    if (!owner) return Refused(std::format("no stage {}", format.stage));
    return OwnerRef(spec, *owner, format.parts.front().first, format.parts.front().second);
  }
  return ir::WeightRef{.stage = at,
                       .component = in.index,
                       .role = role,
                       .layer = in.layer,
                       .expert_array = format.experts};
}

// A streams tap's value of the streams `x` [width, streams, rows]: them as
// [width · streams, rows] (kStreams), or their mean (kStreamMean: each
// row's streams added in order onto the first's view, then scaled).
ir::TensorId TapOfStreams(ir::Builder& b, ir::TensorId x, spec::TapPoint point) {
  const ir::TensorDesc d = b.tensor(x);
  if (point == spec::TapPoint::kStreams) {
    return b.Reshape(x, ir::ShapeOf({d.ne(0) * d.ne(1), d.ne(2)}));
  }
  const format::Shape one = ir::ShapeOf({d.ne(0), d.ne(2)});
  const std::array<std::uint64_t, 4> nb{d.nb[0], d.nb[2], d.nb[2] * d.ne(2), d.nb[2] * d.ne(2)};
  ir::TensorId sum = b.View(x, one, nb, 0);
  for (std::uint64_t st = 1; st < d.ne(1); ++st) {
    const ir::TensorId next = b.View(x, one, nb, st * d.nb[1]);
    sum = b.Add(sum, next);
  }
  return b.Scale(sum, 1.0F / static_cast<float>(d.ne(1)));
}

// Slice the last min(seg.rows, cells) rows of each segment from a 2D
// [width, rows] or 3D [width, streams, rows] tensor. When `materialize` is
// true and a single-segment view was taken, copy into a contiguous tensor so
// the full-chunk source buffer can return immediately to the planner's pool.
ir::TensorId SliceTailRows(ir::Builder& b, ir::TensorId x, std::span<const SegmentRows> segments,
                           std::uint64_t cells, bool materialize) {
  if (cells == 0 ||
      std::ranges::all_of(segments, [&](const SegmentRows& seg) { return seg.rows <= cells; })) {
    return x;
  }
  const ir::TensorDesc d = b.tensor(x);
  const bool is_3d = d.shape().rank == 3;
  const std::uint8_t row_dim = is_3d ? 2U : 1U;
  ir::TensorId out{};
  for (const SegmentRows& seg : segments) {
    const std::uint64_t kept = std::min<std::uint64_t>(seg.rows, cells);
    const std::uint64_t offset = (std::uint64_t{seg.first_row} + seg.rows - kept) * d.nb[row_dim];
    const format::Shape shape =
        is_3d ? ir::ShapeOf({d.ne(0), d.ne(1), kept}) : ir::ShapeOf({d.ne(0), kept});
    const std::array<std::uint64_t, 4> nb =
        is_3d ? std::array<std::uint64_t, 4>{d.nb[0], d.nb[1], d.nb[2], d.nb[2] * kept}
              : std::array<std::uint64_t, 4>{d.nb[0], d.nb[1], d.nb[1] * kept, d.nb[1] * kept};
    const ir::TensorId one = b.View(x, shape, nb, offset);
    out = out.valid() ? b.Concat(out, one, row_dim) : one;
  }
  if (materialize && segments.size() == 1) {
    out = b.Cont(out);
  }
  return out;
}

// The taps of `stage` other stages read: (reader, its tensor, the tap).
struct TapWrite {
  std::uint16_t drafter = 0;
  ContractTensor tensor;
  spec::FeatureTap tap;
};
std::expected<std::vector<TapWrite>, std::string> TapWrites(const spec::ModelSpec& spec,
                                                            std::uint16_t stage) {
  std::vector<TapWrite> out;
  const spec::Stage& source = spec.stages[stage];
  for (std::size_t d = 0; d < spec.stages.size(); ++d) {
    if (d == stage) continue;
    const spec::Stage& s = spec.stages[d];
    std::optional<StageInstances> instances;
    for (const spec::Read& r : s.reads) {
      if (r.kind != spec::ReadKind::kTap || r.stage != source.name) continue;
      const auto tap = std::ranges::find(source.taps, r.name, &spec::FeatureTap::name);
      if (tap == source.taps.end()) {
        return Refused(std::format("stage {} reads tap {}, which stage {} has not", s.name, r.name,
                                   source.name));
      }
      if (!instances) {
        auto made = InstancesOf(spec, d);
        if (!made) return std::unexpected(made.error());
        instances = std::move(*made);
      }
      for (ContractTensor& t : ContractTensors(*instances)) {
        // Injected state is the injection's (Injections), not a tap's.
        const bool injected = t.instance != nullptr && t.instance->def->inject != nullptr;
        if (t.contract.target_writes && t.contract.name == r.name && !injected) {
          t.instance = nullptr;  // `instances` is this loop's
          out.push_back(
              {.drafter = static_cast<std::uint16_t>(d), .tensor = std::move(t), .tap = *tap});
        }
      }
    }
  }
  return out;
}

// The drafters that inject into their state from `stage`'s taps (their
// embedding's ComponentDef::inject): their instances and the taps their
// injection reads, in its order.
struct Injection {
  std::uint16_t drafter = 0;
  StageInstances instances;
  std::vector<spec::FeatureTap> taps;
};
std::expected<std::vector<Injection>, std::string> Injections(const spec::ModelSpec& spec,
                                                              std::uint16_t stage) {
  std::vector<Injection> out;
  const spec::Stage& source = spec.stages[stage];
  for (std::size_t d = 0; d < spec.stages.size(); ++d) {
    if (d == stage) continue;
    const spec::Stage& s = spec.stages[d];
    const bool reads = std::ranges::any_of(s.reads, [&](const spec::Read& r) {
      return r.kind == spec::ReadKind::kTap && r.stage == source.name;
    });
    if (!reads) continue;
    auto instances = InstancesOf(spec, d);
    if (!instances) return std::unexpected(instances.error());
    if (!instances->embedding || instances->embedding->def->inject == nullptr) continue;
    const Instance& e = *instances->embedding;
    if (e.def->inject_reads == nullptr) return Refused("an injection without its reads");
    Injection made{.drafter = static_cast<std::uint16_t>(d), .instances = {}, .taps = {}};
    for (const std::string& name : e.def->inject_reads(e)) {
      const bool mine = std::ranges::any_of(s.reads, [&](const spec::Read& r) {
        return r.kind == spec::ReadKind::kTap && r.stage == source.name && r.name == name;
      });
      if (!mine) continue;  // another stage's (CheckReads refuses two)
      const auto tap = std::ranges::find(source.taps, name, &spec::FeatureTap::name);
      if (tap == source.taps.end()) {
        return Refused(std::format("stage {} injects from tap {}, no tap of stage {}", s.name, name,
                                   source.name));
      }
      made.taps.push_back(*tap);
    }
    if (made.taps.empty()) continue;
    made.instances = std::move(*instances);
    out.push_back(std::move(made));
  }
  return out;
}

std::expected<void, std::string> AdmitStepOptions(const spec::ModelSpec& spec, std::uint16_t stage,
                                                  const StageInstances& instances,
                                                  const planner::StepShape& shape,
                                                  const Bindings& bindings,
                                                  const StepOptions& options) {
  const spec::Stage& self = spec.stages[stage];
  if (options.rounded_indexer) {
    if (stage != 0 || spec.stages.size() != 1 || self.role != spec::StageRole::kTarget ||
        !self.reads.empty() || !self.taps.empty() || bindings.state == nullptr ||
        !bindings.state->borrowed.empty() || bindings.state->context < 4 ||
        bindings.state->context > 4096 || shape.segments.size() != 1 || shape.row_invariant ||
        (shape.phase != planner::Phase::kPrefill && shape.phase != planner::Phase::kDecode &&
         shape.phase != planner::Phase::kScore)) {
      return Refused("rounded indexer requires one ordinary bounded target");
    }
    const auto& own = shape.segments.front();
    if (own.slot != 0 || own.rows > 8 || own.past > bindings.state->context ||
        own.rows > bindings.state->context - own.past || own.read_cells == 0 ||
        own.read_cells > bindings.state->context) {
      return Refused("rounded indexer owner exceeds its admitted context or rows");
    }
    if (!IndexedMasks(instances))
      return Refused("rounded indexer policy names no indexed attention");
  }
  for (const Instance* in : All(instances)) {
    if (in->def->admit_options == nullptr) continue;
    if (auto ok = in->def->admit_options(*in, options); !ok) return ok;
  }
  return {};
}

// Each layer's stateful instances: their contracts, first tensor and
// layout items (a borrowed tensor's that of the stage it reads).
struct Stateful {
  model::StateContract contract;
  std::uint16_t first = 0;
  std::vector<std::uint64_t> cells;
  std::vector<std::size_t> items;
  std::vector<std::uint16_t> sources;
  // Whether it writes state of its own (not only reads an earlier layer's
  // tensors, shared_in_stage): only such an instance's input is needed for
  // its writes.
  bool writes = false;
};

std::expected<std::vector<std::vector<std::optional<Stateful>>>, std::string> BindLayerState(
    const spec::ModelSpec& spec, std::uint16_t stage, const StageInstances& instances,
    const Bindings& bindings, const StepOptions& options, StepContext& ctx) {
  const spec::Stage& self = spec.stages[stage];
  std::vector<std::vector<std::optional<Stateful>>> stateful(instances.layers.size());
  std::vector<StepContext::MaskKey> masks;
  for (std::size_t l = 0; l < instances.layers.size(); ++l) {
    // The embedding's state comes first in layer 0's contract (a tap
    // another stage writes; the stage's own steps neither read nor write
    // it).
    std::uint16_t first = 0;
    if (l == 0 && instances.embedding && instances.embedding->def->state != nullptr) {
      first = static_cast<std::uint16_t>(
          instances.embedding->def->state(*instances.embedding).tensors.size());
    }
    for (const Instance& in : instances.layers[l]) {
      auto& slot = stateful[l].emplace_back();
      if (in.def->state == nullptr) continue;
      model::StateContract contract = in.def->state(in);
      if (contract.tensors.empty()) continue;
      if (bindings.state == nullptr) return Refused("a stateful stage without its state layout");
      Stateful st{
          .contract = std::move(contract), .first = first, .cells = {}, .items = {}, .sources = {}};
      for (std::size_t t = 0; t < st.contract.tensors.size(); ++t) {
        const model::StateTensorContract& c = st.contract.tensors[t];
        const auto index = static_cast<std::uint32_t>(first + t);
        if (c.borrowed_from_target) {
          // The tensor it reads of the stage it reads: its cells.
          const auto borrowed = std::ranges::find_if(bindings.state->borrowed, [&](const auto& b) {
            return b.layer == in.layer && b.tensor == index;
          });
          if (borrowed == bindings.state->borrowed.end() || borrowed->contract != c) {
            return Refused(std::format("layer {}: the state layout is not this spec's", in.layer));
          }
          const auto source = ReadSource(spec, self, spec::ReadKind::kState, c.name);
          const model::StateLayoutDerived* target = source ? LayoutOf(bindings, *source) : nullptr;
          if (target == nullptr) {
            return Refused(std::format(
                "layer {} borrows {} without the layout of the stage it reads", in.layer, c.name));
          }
          const auto* item = model::BorrowedItem(*target, *borrowed);
          if (item == nullptr) {
            return Refused(std::format("layer {}: the stage it reads has no {} in layer {}",
                                       in.layer, c.name, c.target_layer));
          }
          st.items.push_back(static_cast<std::size_t>(item - target->items.data()));
          st.cells.push_back(item->cells);
          st.sources.push_back(*source);
        } else if (c.shared_in_stage) {
          // The earlier layer's tensor it reads: that layer's item.
          const auto shared = std::ranges::find_if(bindings.state->shared, [&](const auto& sh) {
            return sh.layer == in.layer && sh.tensor == index;
          });
          if (shared == bindings.state->shared.end() || shared->contract != c ||
              shared->item >= bindings.state->items.size() ||
              bindings.state->items[shared->item].layer != c.shared_layer) {
            return Refused(std::format("layer {}: the state layout is not this spec's", in.layer));
          }
          st.items.push_back(shared->item);
          st.cells.push_back(bindings.state->items[shared->item].cells);
          st.sources.push_back(stage);
        } else {
          const auto item = ItemOf(*bindings.state, in.layer, index);
          if (!item || bindings.state->items[*item].contract != c) {
            return Refused(std::format("layer {}: the state layout is not this spec's", in.layer));
          }
          st.items.push_back(*item);
          st.cells.push_back(bindings.state->items[*item].cells);
          st.sources.push_back(stage);
        }
        st.writes = st.writes || (!c.borrowed_from_target && !c.shared_in_stage);
        const CellKey key = KeyOf(c, st.cells.back());
        for (const SegmentRows& seg : ctx.segments()) {
          if (auto ok = CheckCells(seg, key, c.window); !ok) {
            return Refused(std::format("layer {} state {}: {}", in.layer, c.name, ok.error()));
          }
        }
      }
      if (in.def->masks != nullptr) {
        for (const MaskUse& m : in.def->masks(in)) {
          if ((options.rounded_indexer || options.rounded_index_mask) && m.indexer_selected) {
            continue;
          }
          masks.push_back({.cells = KeyOf(st.contract.tensors.at(m.tensor), st.cells.at(m.tensor)),
                           .window = m.window,
                           .ahead = m.ahead,
                           .exact = in.def->exact_masks,
                           .chunked = m.chunked});
        }
      }
      first = static_cast<std::uint16_t>(first + st.contract.tensors.size());
      slot = std::move(st);
    }
  }
  if (auto declared = ctx.DeclareMasks(masks); !declared) return Refused(declared.error());
  return stateful;
}

}  // namespace

std::expected<void, std::string> CheckStateWrites(const ir::Graph& g,
                                                  std::span<const StepState> state,
                                                  std::span<const ir::TensorId> tensors,
                                                  std::uint16_t stage) {
  const auto mapped = [&](ir::TensorId t) {
    if (tensors.empty()) return t;
    return t.v < tensors.size() ? tensors[t.v] : ir::TensorId{};
  };
  for (const ir::Node& n : g.nodes()) {
    std::expected<void, std::string> allowed;
    ir::ForEachWrittenSource(n, [&](std::size_t source) {
      if (!allowed) return;
      const ir::TensorId root = g.root(n.src[source]);
      const ir::Role role = g.tensor(root).role;
      // A write into an activation is the step's own (a mask built by stores).
      if (role == ir::Role::kActivation || role == ir::Role::kOutput) return;
      const auto st = std::ranges::find_if(
          state, [&](const StepState& item) { return mapped(item.tensor) == root; });
      if (st == state.end()) {
        allowed = Refused("a store into a leaf that is no state");
      } else if (st->borrowed) {
        allowed = Refused(std::format("a store into stage {}'s borrowed {} (layer {})",
                                      st->ref.stage, st->ref.tensor, st->ref.layer));
      } else if (st->ref.stage != stage && !st->tap) {
        allowed =
            Refused(std::format("stage {}'s step stores into stage {}'s state, not a tap it writes",
                                stage, st->ref.stage));
      }
    });
    if (!allowed) return allowed;
  }
  return {};
}

std::expected<void, std::string> CheckStateWrites(const StepGraph& step, std::uint16_t stage) {
  return CheckStateWrites(step.graph, step.state, {}, stage);
}

namespace {

std::expected<void, std::string> CheckStateAccessImpl(const ir::Graph& graph,
                                                      std::span<const StepState> state,
                                                      std::span<const ir::TensorId> tensors,
                                                      bool exact_reads) {
  const auto mapped = [&](ir::TensorId original) {
    if (tensors.empty()) return original;
    return original.valid() && original.v < tensors.size() ? tensors[original.v] : ir::TensorId{};
  };
  for (const StepState& declared : state) {
    const auto tensor = mapped(declared.tensor);
    if (!tensor.valid() || tensor.v >= graph.tensor_count() || graph.root(tensor) != tensor)
      return Refused("state access declaration does not name a mapped graph root");
    const auto* ref = std::get_if<ir::StateRef>(&graph.tensor(tensor).binding);
    if (!ref || *ref != declared.ref)
      return Refused("state access declaration differs from its graph leaf binding");
    bool read = false;
    bool written = false;
    for (const ir::Node& node : graph.nodes()) {
      const auto target = PureOverwriteTarget(node);
      for (std::size_t source = 0; source < node.nsrc; ++source) {
        if (!node.src[source].valid() || graph.root(node.src[source]) != tensor) continue;
        if (target != source) read = true;
      }
      ir::ForEachWrittenSource(node, [&](std::size_t source) {
        if (graph.root(node.src[source]) == tensor) written = true;
      });
    }
    if ((read && !declared.read) || (exact_reads && declared.read != read) ||
        declared.written != written)
      return Refused(
          std::format("state read/write flags differ: stage {} layer {} tensor {} segment {} "
                      "declared {}/{} actual {}/{}",
                      declared.ref.stage, declared.ref.layer, declared.ref.tensor,
                      declared.ref.segment, declared.read, declared.written, read, written));
  }
  for (std::uint32_t i = 0; i < graph.tensor_count(); ++i) {
    const ir::TensorId tensor{i};
    const auto* ref = std::get_if<ir::StateRef>(&graph.tensor(tensor).binding);
    if (!ref) continue;
    const auto state_at = std::ranges::find_if(
        state, [&](const StepState& entry) { return mapped(entry.tensor) == tensor; });
    if (state_at == state.end() || state_at->ref != *ref)
      return Refused("state access declarations omit an original graph state leaf");
  }
  return {};
}

}  // namespace

std::expected<void, std::string> CheckStateAccess(const ir::Graph& graph,
                                                  std::span<const StepState> state,
                                                  std::span<const ir::TensorId> tensors) {
  return CheckStateAccessImpl(graph, state, tensors, true);
}

std::expected<void, std::string> CheckMappedStateAccess(
    const ir::Graph& graph, std::span<const StepState> state,
    std::span<const ir::TensorId> original_to_planned) {
  return CheckStateAccessImpl(graph, state, original_to_planned, false);
}

std::optional<std::pair<std::size_t, std::size_t>> NarrowPoint(const StageInstances& instances,
                                                               bool hidden) {
  // A hidden step's head is the final norm alone (BuildStep).
  if (hidden
          ? (!instances.final_norm || !instances.final_norm->def->row_local)
          : (!instances.output || (instances.final_norm && !instances.final_norm->def->row_local) ||
             !instances.output->def->row_local ||
             (instances.output->def->gathers != nullptr &&
              !instances.output->def->gathers(*instances.output)))) {
    return std::nullopt;
  }
  for (std::size_t l = instances.layers.size(); l-- > 0;) {
    for (std::size_t c = instances.layers[l].size(); c-- > 0;) {
      const ComponentDef& def = *instances.layers[l][c].def;
      if (RowLocal(instances.layers[l][c])) continue;
      if (def.narrows) return std::pair{l, c};
      return std::nullopt;  // the last component that mixes rows cannot narrow
    }
  }
  return std::nullopt;
}

// NOLINTNEXTLINE(readability-function-size) -- sequential step-graph assembly
std::expected<StepGraph, std::string> BuildStep(const spec::ModelSpec& spec, std::uint16_t stage,
                                                const planner::StepShape& shape,
                                                const Bindings& bindings,
                                                const StepOptions& options) {
  if (stage < spec.stages.size() && !spec.stages[stage].scalar_bindings.empty())
    return Refused("step compilation requires resolved stage scalar bindings");
  if (shape.stage != stage) return Refused("a shape of another stage");
  if (auto checked = CheckShape(shape); !checked) return std::unexpected(checked.error());
  auto instances = InstancesOf(spec, stage);
  if (!instances) return std::unexpected(instances.error());
  if (!instances->embedding) return Refused("a stage without an embedding");
  if (auto admitted = AdmitStepOptions(spec, stage, *instances, shape, bindings, options);
      !admitted) {
    return std::unexpected(admitted.error());
  }
  const spec::Stage& self = spec.stages[stage];
  // Same canonical component declaration as serving policy, reusing the
  // instances already paid and materialized for this graph.
  const bool has_indexer = options.rounded_index_mask && IndexedMasks(*instances);
  StepBuilder sb(stage, shape);
  StepContext& ctx = sb.ctx();
  ctx.EnableOwnerProducts(options.owner_products);
  ctx.SetWindowedSpans(options.windowed_spans);
  ctx.SetPagedEmbedding(options.paged_embedding);
  ctx.index_score.query = options.indexer_precision;
  ctx.SetMlaPrefill(options.mla_prefill, options.device_arch);
  if (options.rounded_indexer ||
      (options.rounded_index_mask && has_indexer && bindings.state != nullptr)) {
    ctx.SetRoundedIndexerContext(bindings.state->context);
  }
  const bool head = ctx.outputs() > 0;
  // A hidden step's head is its final norm: its rows are the step's
  // outputs, and the output head does not run (CheckShape: no step mixes).
  const bool hidden = head && std::ranges::any_of(shape.segments, [](const planner::Segment& s) {
                        return s.hidden && s.outputs != 0;
                      });
  // A hidden_logits step (P6a-2f) runs the output head as well.
  const bool hidden_logits =
      hidden && std::ranges::any_of(shape.segments, [](const planner::Segment& s) {
        return s.hidden_logits && s.outputs != 0;
      });
  if (hidden && !instances->final_norm)
    return Refused("hidden rows from a stage without a final norm");
  if (head && (!hidden || hidden_logits) && !instances->output)
    return Refused("outputs from a stage without an output head");
  TensorTables tables{.own = bindings.tensors, .stages = {}};
  for (std::size_t i = 0; i < spec.stages.size(); ++i) {
    if (i != stage && spec.stages[i].artifact < bindings.artifacts.size()) {
      tables.stages.emplace(spec.stages[i].name, bindings.artifacts[spec.stages[i].artifact]);
    }
  }
  // The taps other stages read of this one.
  auto taps = TapWrites(spec, stage);
  if (!taps) return std::unexpected(taps.error());
  auto bound_state = BindLayerState(spec, stage, *instances, bindings, options, ctx);
  if (!bound_state) return std::unexpected(bound_state.error());
  auto& stateful = *bound_state;

  std::map<std::string, ir::TensorId, std::less<>> sides;
  std::map<std::pair<std::int32_t, std::size_t>, ir::TensorId> shared_index_ids;
  decltype(shared_index_ids) shared_candidates;
  const auto lookup_rows = [&](const auto& table, std::int32_t layer, std::size_t segment) {
    const auto it = table.find({layer, segment});
    if (it == table.end()) return ir::TensorId{};
    const auto d = sb.b().tensor(it->second);
    const auto rows = ctx.segments()[segment].rows;
    if (d.ne(1) < rows) return ir::TensorId{};
    if (d.ne(1) == rows) return it->second;
    return sb.b().View(it->second, ir::ShapeOf({d.ne(0), rows}), d.nb, (d.ne(1) - rows) * d.nb[1]);
  };
  struct Flow {
    ir::TensorId stream{};
    ir::TensorId residual{};
    ir::TensorId carry{};
    ir::TensorId carry2{};
    ir::TensorId pre_mix{};
    ir::TensorId image_mask{};
  };
  // A component's fragment (`hook`: its emit, or a drafter's inject), with
  // the weights of `at`'s artifact (`at_tables`): this stage's, or an
  // injecting drafter's.
  using Hook = std::expected<FragmentOut, std::string> (*)(Fragment&);
  bool carry_needed = true;
  std::function<ir::TensorId(std::string_view)> side_lookup = [&](std::string_view name) {
    const auto at = sides.find(name);
    return at == sides.end() ? ir::TensorId{} : at->second;
  };
  const auto emit_at =
      [&](std::uint16_t at, const TensorTables& at_tables, Hook hook, const Instance& in,
          const Flow& flow, std::span<const ir::TensorId> state, std::size_t tensors, bool needed,
          bool narrow, bool narrowed, const std::function<ir::TensorId(std::string_view)>& side,
          bool keep_rows = false) -> std::expected<FragmentOut, std::string> {
    auto formats = CheckedRoleFormats(in, at_tables);
    if (!formats) return std::unexpected(formats.error());
    std::vector<ir::TensorId> leaves(in.def->roles.size());
    std::vector<bool> used(in.def->roles.size(), false);
    std::vector<std::optional<ir::WeightRef>> owners(in.def->roles.size());
    for (std::size_t role = 0; role != formats->size(); ++role) {
      if (!(*formats)[role]) continue;
      used[role] = true;
      auto ref =
          ResolvedWeightRef(spec, at, in, static_cast<std::uint16_t>(role), *(*formats)[role]);
      if (!ref) return std::unexpected(ref.error());
      owners[role] = *ref;
    }
    sb.Begin(in);
    // The output head's bound (StepOptions::vocabulary), the stage's own.
    const std::uint64_t vocabulary =
        instances->output && &in == &*instances->output ? options.vocabulary : 0;
    Fragment f{
        .b = sb.b(),
        .instance = in,
        .step = ctx,
        .stream = flow.stream,
        .weight = [&](std::uint16_t role) -> ir::TensorId {
          base::Check(role < used.size() && used[role], "a fragment uses its roles");
          if (!leaves[role].valid()) {
            const auto& rf = *(*formats)[role];
            leaves[role] = sb.Weight(in, role, rf.format, rf.parts, owners[role], rf.experts);
          }
          return leaves[role];
        },
        .state = state,
        .state_tensors = tensors,
        .stream_needed = needed,
        .narrow = narrow,
        .narrowed = narrowed,
        .keep_rows = keep_rows,
        .vocabulary = vocabulary,
        .residual = flow.residual,
        .carry = flow.carry,
        .carry2 = flow.carry2,
        .pre_mix = flow.pre_mix,
        .image_mask = flow.image_mask,
        .publish_index_ids = [&](std::int32_t layer, std::size_t segment,
                                 ir::TensorId ids) { shared_index_ids[{layer, segment}] = ids; },
        .shared_index_ids =
            [&](std::int32_t layer, std::size_t segment) {
              return lookup_rows(shared_index_ids, layer, segment);
            },
        .publish_candidates =
            [&](std::int32_t layer, std::size_t segment, ir::TensorId mask) {
              shared_candidates[{layer, segment}] = mask;
            },
        .shared_candidates =
            [&](std::int32_t layer, std::size_t segment) {
              return lookup_rows(shared_candidates, layer, segment);
            },
        .side = side,
        .carry_needed = carry_needed};
    if (hook == nullptr) return Refused("spatial component has no token fragment");
    auto out = hook(f);
    if (!out) return std::unexpected(out.error());
    sb.b().SetJoined();
    return out;
  };
  const auto emit = [&](const Instance& in, const Flow& flow, std::span<const ir::TensorId> state,
                        std::size_t tensors, bool needed, bool narrow = false,
                        bool narrowed = false, bool keep_rows = false) {
    return emit_at(stage, tables, in.def->emit, in, flow, state, tensors, needed, narrow, narrowed,
                   side_lookup, keep_rows);
  };
  // A component's outputs into the flow.
  const auto follow = [](Flow& flow, const FragmentOut& out) {
    if (out.stream.valid()) flow.stream = out.stream;
    if (out.residual.valid()) flow.residual = out.residual;
    if (out.carry.valid()) flow.carry = out.carry;
    if (out.carry2.valid()) flow.carry2 = out.carry2;
    if (out.pre_mix.valid()) flow.pre_mix = out.pre_mix;
  };
  // The drafters this stage's steps inject into, and the layers whose
  // streams their taps read.
  auto injections = Injections(spec, stage);
  if (!injections) return std::unexpected(injections.error());
  // A tapped layer's streams or stream, by tap name (TapPoint), kept until
  // the injection reads them; a stream mean is made when first read.
  std::map<std::string, ir::TensorId, std::less<>> captured;
  // When every injection reading a tap is an `embedding.inject` with the same
  // positive ring `cells` (and no `rnn_features`), only the last
  // min(seg.rows, cells) rows per segment are ever consumed. Slicing at
  // capture time (before TapOfStreams) lets full-chunk streams/residuals
  // return immediately to the planner's ping-pong pool.
  std::map<std::string, std::uint64_t, std::less<>> tap_tail_cells;
  for (const Injection& inj : *injections) {
    std::uint64_t cells = 0;
    if (inj.instances.embedding && inj.instances.embedding->def->kind == "embedding.inject" &&
        !inj.instances.embedding->params.Flag("rnn_features")) {
      const std::int64_t c = inj.instances.embedding->params.Int("cells");
      if (c > 0) cells = static_cast<std::uint64_t>(c);
    }
    for (const spec::FeatureTap& tap : inj.taps) {
      auto [it, inserted] = tap_tail_cells.emplace(tap.name, cells);
      if (!inserted && it->second != cells) it->second = 0;
    }
  }
  const auto tail_cells_of = [&](std::string_view name) -> std::uint64_t {
    const auto it = tap_tail_cells.find(name);
    return it != tap_tail_cells.end() ? it->second : 0;
  };

  Flow flow;
  std::vector<ir::TensorId> emb_state;
  std::size_t emb_state_tensors = 0;
  if (instances->embedding->def->state != nullptr && EmbeddingFeedsLayers(*instances->embedding)) {
    const model::StateContract ec = instances->embedding->def->state(*instances->embedding);
    if (!ec.tensors.empty()) {
      const model::StateLayoutDerived* own_layout = LayoutOf(bindings, stage);
      if (own_layout == nullptr) {
        return Refused("an embedding with state without its layout");
      }
      emb_state_tensors = ec.tensors.size();
      emb_state.resize(ctx.segments().size() * emb_state_tensors);
      for (std::size_t t = 0; t < emb_state_tensors; ++t) {
        const auto item = ItemOf(*own_layout, 0, static_cast<std::uint16_t>(t));
        if (!item || own_layout->items[*item].contract != ec.tensors[t]) {
          return Refused("embedding state layout is not this spec's");
        }
        const std::uint64_t cap = own_layout->items[*item].cells;
        for (std::size_t sg = 0; sg < ctx.segments().size(); ++sg) {
          emb_state[(sg * emb_state_tensors) + t] = sb.StateLeaf(
              stage, 0, static_cast<std::uint16_t>(t), ec.tensors[t], sg, cap, *item, false);
        }
      }
    }
  }
  auto embedded = emit(*instances->embedding, flow, emb_state, emb_state_tensors, true);
  if (!embedded) return Refused(std::format("embedding: {}", embedded.error()));
  follow(flow, *embedded);
  if (embedded->features.valid()) sides.emplace("f_rnn", embedded->features);
  // Injected rows (planner::Segment::embeds; docs/engine.md, "Injected
  // rows"): an encoder's rows replace the embedding's rows of the rows the
  // segment's work names, as they are (llama.cpp's and transformers' raw
  // multimodal embeddings take no token scale). One gather over the
  // embedding's rows followed by each embeds segment's values: a token row
  // keeps its own row, an injected row takes its value's.
  if (std::ranges::any_of(ctx.segments(), &SegmentRows::embeds)) {
    // What else reads the tokens would read a placeholder's: refused, but
    // for a side input that defines its media rows' own lookup
    // (ComponentDef::side_media_rows: per-layer inputs, n-gram PLE; if it also
    // sets side_reads_stream, it reads the already-injected stream).
    const bool sides_take_media = std::ranges::all_of(
        instances->side, [](const Instance& s) { return s.def->side_media_rows; });
    if (!sides_take_media || flow.residual.valid() || !instances->embedding->def->row_local)
      return Refused("injected rows need a row-local embedding whose stream alone the tokens make");
    ir::Builder& b = sb.b();
    const std::uint64_t width = b.tensor(flow.stream).ne(0);
    if (b.tensor(flow.stream).format.encoding != format::Encoding::kF32 ||
        b.tensor(flow.stream).shape().ne != ir::ShapeOf({width, ctx.rows()}).ne)
      return Refused("injected rows need an F32 [width, rows] embedding stream");
    b.SetComponent(kFrameworkComponent);
    b.SetJoined();
    if (instances->embedding->def->side_caller) {
      // Multi-codebook talker (embedding.sum): injected rows (e.g. a cloned
      // speaker embedding) add to the row's own embedding (tts_pad_embed +
      // speaker_embed); non-injected rows add 0.
      ir::TensorId table = b.Scale(flow.stream, 0.0F);
      for (std::size_t s = 0; s < ctx.segments().size(); ++s)
        if (ctx.segments()[s].embeds) table = b.Concat(table, ctx.Embeds(s, width), 1);
      flow.stream = b.Add(flow.stream, b.GetRows(table, ctx.EmbedRows()));
    } else {
      ir::TensorId table = flow.stream;
      std::vector<std::uint64_t> embed_counts;
      for (std::size_t s = 0; s < ctx.segments().size(); ++s) {
        if (ctx.segments()[s].embeds) {
          const ir::TensorId emb_s = ctx.Embeds(s, width);
          table = b.Concat(table, emb_s, 1);
          embed_counts.push_back(b.tensor(emb_s).ne(1));
        }
      }
      const ir::TensorId embed_rows = ctx.EmbedRows();
      flow.stream = b.GetRows(table, embed_rows);
      const bool needs_image_mask = std::ranges::any_of(instances->layers, [](const auto& layer) {
        return std::ranges::any_of(layer, [](const Instance& in) {
          return in.def->kind == "residual.engram" ||
                 (in.def->kind == "ffn.moe" && in.params.Flag("router_bias_vl"));
        });
      });
      if (needs_image_mask) {
        ir::TensorId mask_table =
            b.Fill(ir::ShapeOf({1, ctx.rows()}), 0.0F, format::Encoding::kF32);
        for (const std::uint64_t embed_count : embed_counts) {
          mask_table = b.Concat(
              mask_table, b.Fill(ir::ShapeOf({1, embed_count}), 1.0F, format::Encoding::kF32), 1);
        }
        flow.image_mask = b.GetRows(mask_table, embed_rows);
      }
    }
  }
  // The side inputs, then the streams made from the embedding (unless it
  // made them itself: an MTP drafter's).
  for (std::size_t i = 0; i < instances->side.size(); ++i) {
    // A side source that reads the embedding's stream gets it (per-layer
    // inputs); the others the tokens alone.
    const Flow none;
    auto made = emit(instances->side[i], instances->side[i].def->side_reads_stream ? flow : none,
                     {}, 0, true);
    if (!made) return Refused(std::format("side input {}: {}", self.side[i].name, made.error()));
    sides.emplace(self.side[i].name, made->stream);
  }
  if (instances->mixing && !flow.residual.valid()) {
    auto mixed = emit(*instances->mixing, flow, {}, 0, true);
    if (!mixed) return Refused(std::format("stream mixing: {}", mixed.error()));
    if (!mixed->residual.valid()) return Refused("stream mixing made no streams");
    follow(flow, *mixed);
  }

  // A layer's taps (its output or its streams, every row) are written
  // after its last component, a final norm's after the final norm.
  const auto layer_tap = [&](std::size_t l) {
    return std::ranges::any_of(*taps,
                               [&](const TapWrite& t) {
                                 return t.tap.point != spec::TapPoint::kPostFinalNorm &&
                                        t.tap.layer == l;
                               }) ||
           std::ranges::any_of(*injections, [&](const Injection& i) {
             return std::ranges::any_of(i.taps, [&](const spec::FeatureTap& t) {
               return t.point != spec::TapPoint::kPostFinalNorm && t.layer == l;
             });
           });
  };
  // A final norm's tap of every row (a reader's cells by row, not its
  // output rows': an MTP drafter's feature, llama.cpp's unmasked h_nextn,
  // or an injection's kPostFinalNorm tap): the final norm runs over every
  // row of every step, with or without a head, and nothing before it narrows
  // the rows.
  const bool row_final_tap =
      std::ranges::any_of(*taps,
                          [](const TapWrite& t) {
                            return t.tap.point == spec::TapPoint::kPostFinalNorm &&
                                   t.tensor.contract.cells == model::CellRule::kPerRow;
                          }) ||
      std::ranges::any_of(*injections, [](const Injection& i) {
        return std::ranges::any_of(i.taps, [](const spec::FeatureTap& t) {
          return t.point == spec::TapPoint::kPostFinalNorm;
        });
      });
  // Which components' output streams something reads: from the head back.
  // Also track producer layers whose CSA2 top-K index ids are consumed by a
  // live downstream layer so they execute with `stream_needed = true`.
  std::vector<std::vector<bool>> needed(instances->layers.size());
  std::vector<bool> force_index_producer(instances->layers.size(), false);
  bool need = head || row_final_tap;
  for (std::size_t l = instances->layers.size(); l-- > 0;) {
    need = need || layer_tap(l) || force_index_producer[l];
    needed[l].resize(instances->layers[l].size());
    for (std::size_t c = instances->layers[l].size(); c-- > 0;) {
      needed[l][c] = need;
      const Instance& in = instances->layers[l][c];
      if (need && in.def->kind == "attention.mqa" && in.params.Flag("indexer") &&
          in.params.Given("index_source_layer")) {
        const std::int64_t src_l = in.params.Int("index_source_layer");
        if (src_l >= 0 && static_cast<std::size_t>(src_l) < l) {
          force_index_producer[static_cast<std::size_t>(src_l)] = true;
        }
      }
      if (stateful[l][c] && stateful[l][c]->writes) need = true;  // its writes read its input
    }
  }
  // Writes `tap`'s tensor in its reader's stage: every row of `source`
  // [width, rows] at the rows' cells, or (`outputs`) the output rows of
  // `source` [width, outputs] at their positions' cells.
  const auto write_tap = [&](const TapWrite& tap, ir::TensorId source,
                             bool outputs) -> std::expected<void, std::string> {
    const model::StateTensorContract& c = tap.tensor.contract;
    const model::StateLayoutDerived* layout = LayoutOf(bindings, tap.drafter);
    if (layout == nullptr) {
      return Refused(std::format("a tap stage {} reads without its layout", tap.drafter));
    }
    const auto item = ItemOf(*layout, tap.tensor.layer, tap.tensor.index);
    if (!item || layout->items[*item].contract != c) {
      return Refused(std::format("stage {}'s layout is not this spec's", tap.drafter));
    }
    const CellKey key = KeyOf(c, layout->items[*item].cells);
    ir::Builder& b = sb.b();
    b.SetComponent(kFrameworkComponent);
    ctx.SetComponent(kFrameworkComponent);
    const std::uint64_t width = b.tensor(source).ne(0);
    if (width * 4 != c.cell_bytes) return Refused(std::format("tap {} of another width", c.name));
    const auto nb = b.tensor(source).nb;
    std::uint64_t first = 0;
    for (std::size_t s = 0; s < ctx.segments().size(); ++s) {
      const SegmentRows& seg = ctx.segments()[s];
      const std::uint32_t rows = outputs ? seg.outputs : seg.rows;
      // A segment without outputs (a prefill chunk beside another owner's
      // head rows) has no feature to tap.
      if (rows == 0) continue;
      if (auto ok = CheckCells(seg, key, 0); !ok && !outputs) {
        return Refused(std::format("tap {}: {}", c.name, ok.error()));
      }
      if (outputs && seg.outputs > key.capacity) {
        return Refused(std::format("{} outputs past the {} cells of tap {}", seg.outputs,
                                   key.capacity, c.name));
      }
      const ir::TensorId leaf = sb.StateLeaf(tap.drafter, tap.tensor.layer, tap.tensor.index, c, s,
                                             key.capacity, *item, true);
      // One segment's rows are the whole tensor; several, a view of each.
      const ir::TensorId mine =
          ctx.segments().size() == 1 && !outputs
              ? source
              : b.View(source, ir::ShapeOf({width, rows}),
                       {nb[0], nb[1], nb[1] * rows, nb[1] * rows}, first * nb[1]);
      b.SetOwner(static_cast<std::uint8_t>(s));
      b.CacheStore(leaf, mine, outputs ? ctx.OutputCells(s, key) : ctx.StoreCells(s, key));
      b.SetJoined();
      first += rows;
    }
    return {};
  };
  // The head reads only its output rows: the stage's last component that
  // mixes rows narrows its output to them when it can (the Gemma builders'
  // narrow_final), and what follows it, row-local, runs at their width;
  // unless the options keep every row (a policy without narrow_final) or a
  // layer at or after the narrow point has a tap that needs every row.
  std::optional<std::pair<std::size_t, std::size_t>> narrow_at =
      head && options.narrow && !row_final_tap ? NarrowPoint(*instances, hidden && !hidden_logits)
                                               : std::nullopt;
  const bool has_embeds = std::ranges::any_of(ctx.segments(), &SegmentRows::embeds);
  if (narrow_at) {
    for (std::size_t l = narrow_at->first; l < instances->layers.size(); ++l) {
      if (layer_tap(l) || (has_embeds && std::ranges::contains(self.inject_layers, l))) {
        narrow_at = std::nullopt;
        break;
      }
    }
  }
  if (options.yoco_keep_rows == 0) return Refused("YOCO keep count must be positive");
  std::vector<std::uint64_t> live;
  std::optional<std::pair<std::size_t, std::uint32_t>> query_cut;
  const bool gathers = !instances->output || !instances->output->def->gathers ||
                       instances->output->def->gathers(*instances->output);
  if (options.narrow && head && gathers && !options.snapshot_boundary && !row_final_tap &&
      !instances->layers.empty() &&
      std::ranges::any_of(instances->layers.back(),
                          [](const Instance& in) {
                            return in.def->kind == "attention.mqa" &&
                                   in.params.Int("kv_source_layer") >= 0;
                          }) &&
      shape.phase == planner::Phase::kPrefill && !shape.row_invariant &&
      shape.segments.size() == 1 && !has_embeds && !shape.segments.front().packed &&
      !shape.segments.front().decision && !shape.segments.front().spans && injections->empty() &&
      ctx.outputs() < ctx.rows()) {
    live = StageYocoRowLiveness(self,
                                {.chunk_rows = ctx.rows(),
                                 .total_prompt_rows = ctx.rows(),
                                 .requested_outputs = ctx.outputs()},
                                {})
               .row_count;
    // Only cut a suffix of shared-compressor layers. Any independent state
    // writer or all-row tap is a barrier for it and every earlier layer.
    std::uint64_t required = ctx.outputs();
    for (std::size_t l = live.size(); l-- > 0;) {
      bool consumer = false;
      bool source = false;
      std::uint64_t window = 0;
      bool barrier = layer_tap(l);
      for (const auto& in : instances->layers[l]) {
        if (in.def->kind == "attention.mqa") {
          barrier |= consumer || source;
          const auto owner = in.params.Int("kv_source_layer");
          consumer = owner >= 0 && std::cmp_less(owner, l) && in.params.Int("ratio") > 0 &&
                     in.params.Name("cache") != "injected";
          source = std::cmp_equal(owner, l) &&
                   std::cmp_equal(in.params.Int("candidate_source_layer"), l) &&
                   in.params.Int("ratio") == 1;
          window = static_cast<std::uint64_t>(in.params.Int("window"));
          barrier |= !consumer && !source;
          // A following decode must find its entire preceding window.
          required = std::max(required, static_cast<std::uint64_t>(in.params.Int("window") - 1));
        } else if (!RowLocal(in) || in.def->side_count ||
                   (in.def->side_input && !in.def->side_input(in).empty()) || in.def->state)
          barrier = true;
      }
      if (source && !barrier && required < ctx.rows()) {
        auto keep = std::min<std::uint64_t>(ctx.rows(), required + window - 1);
        if (options.yoco_keep_rows)
          keep = std::max(required, std::min<std::uint64_t>(keep, *options.yoco_keep_rows));
        if (keep < ctx.rows()) query_cut = std::pair{l, static_cast<std::uint32_t>(keep)};
      }
      if (barrier || !consumer) required = ctx.rows();
      if (options.yoco_keep_rows)
        live[l] = std::min<std::uint64_t>(live[l], *options.yoco_keep_rows);
      live[l] = required = std::max(required, live[l]);
    }
  }
  bool narrowed = false;
  bool preserve_shortcut_carry = false;
  for (std::size_t l = 0; l < instances->layers.size(); ++l) {
    if (!live.empty() && live[l] < ctx.rows()) {
      sb.b().SetComponent(kFrameworkComponent);
      sb.b().SetJoined();
      for (auto* id :
           {&flow.stream, &flow.residual, &flow.pre_mix, &flow.image_mask, &flow.carry}) {
        if (id->valid()) *id = SliceTailRows(sb.b(), *id, ctx.segments(), live[l], false);
      }
      ctx.KeepSuffix(static_cast<std::uint32_t>(live[l]));
    }
    const bool next_layer_reads_shortcut =
        (l + 1 < instances->layers.size()) &&
        std::ranges::any_of(instances->layers[l + 1], [](const Instance& cand) {
          return cand.def->kind == "ffn.moe" && cand.params.Flag("shortcut_routed");
        });
    if (!preserve_shortcut_carry) {
      flow.carry = {};  // a layer's own
    }
    preserve_shortcut_carry = false;
    flow.carry2 = {};
    bool captured_layer_mixed = false;
    for (std::size_t c = 0; c < instances->layers[l].size(); ++c) {
      const Instance& in = instances->layers[l][c];
      const auto& st = stateful[l][c];
      // Nothing reads its output and it writes nothing (a layer reading
      // only an earlier layer's state: a KV-shared layer past the last
      // layer that writes, in a step without outputs).
      if (!needed[l][c] && (!st || !st->writes)) continue;
      std::vector<ir::TensorId> state;
      if (st) state = sb.State(in, st->contract, st->first, st->cells, st->items, st->sources);
      // A KV-shared layer's owner stores first; its leaf missing (an owner
      // that made none in this step) is refused, never read as an invalid leaf.
      if (std::ranges::any_of(state, [](ir::TensorId t) { return !t.valid(); })) {
        // A builder that refused an earlier node makes no leaves: its error,
        // not a sharing one, is the reason.
        if (const auto& e = sb.b().error()) {
          return Refused(std::format("layer {} {}: the graph refused node {}: {} ({})", l,
                                     in.def->kind, e->node, ir::GraphErrorName(e->error),
                                     e->detail));
        }
        return Refused(
            std::format("layer {} {}: it reads an earlier layer's state that this "
                        "step does not hold",
                        l, in.def->kind));
      }
      const bool narrow = narrow_at == std::pair{l, c};
      // Whether a later component of the layer (or an immediately following
      // shortcut-routed MoE layer) runs to read its carry.
      carry_needed = next_layer_reads_shortcut ||
                     std::any_of(needed[l].begin() + static_cast<std::ptrdiff_t>(c) + 1,
                                 needed[l].end(), [](bool b) { return b; });
      const bool cut = query_cut && query_cut->first == l && in.def->kind == "attention.mqa";
      if (cut) {
        ctx.SetQueryRows(query_cut->second);
        for (auto* id :
             {&flow.residual, &flow.carry, &flow.carry2, &flow.pre_mix, &flow.image_mask}) {
          if (id->valid())
            *id = SliceTailRows(sb.b(), *id, ctx.segments(), query_cut->second, false);
        }
      }
      auto out = emit(in, flow, state, st ? st->contract.tensors.size() : 0, needed[l][c], narrow,
                      narrowed);
      if (cut) ctx.SetQueryRows(0);
      if (!out) {
        return Refused(std::format("layer {} {}: {}", l, in.def->kind, out.error()));
      }
      if (const auto& e = sb.b().error()) {
        return Refused(std::format("layer {} {}: the graph refused node {}: {} ({})", l,
                                   in.def->kind, e->node, ir::GraphErrorName(e->error), e->detail));
      }
      follow(flow, *out);
      if (next_layer_reads_shortcut && in.def->kind == "wide.read" && in.params.Flag("shortcut") &&
          out->carry.valid()) {
        preserve_shortcut_carry = true;
      }
      narrowed = narrowed || narrow;
      if (!captured_layer_mixed && in.def->kind == "hc.mix") {
        captured_layer_mixed = true;
        for (const TapWrite& tap : *taps) {
          if (tap.tap.point != spec::TapPoint::kLayerMixed || tap.tap.layer != l) continue;
          if (narrowed) return Refused("a layer's tap after the step narrowed its rows");
          if (auto ok = write_tap(tap, flow.stream, false); !ok) return std::unexpected(ok.error());
        }
        for (const Injection& inj : *injections) {
          for (const spec::FeatureTap& tap : inj.taps) {
            if (tap.point != spec::TapPoint::kLayerMixed || tap.layer != l ||
                captured.contains(tap.name))
              continue;
            if (narrowed) return Refused("an injection's tap after the step narrowed its rows");
            const std::uint64_t tail = tail_cells_of(tap.name);
            ir::TensorId value = flow.stream;
            if (tail != 0) {
              ir::Builder& b = sb.b();
              const ir::Builder::Context caller = b.context();
              b.SetComponent(kFrameworkComponent);
              value = SliceTailRows(b, flow.stream, ctx.segments(), tail, /*materialize=*/true);
              b.SetContext(caller);
            }
            captured.emplace(tap.name, value);
          }
        }
      }
    }
    if (has_embeds && !self.inject_layers.empty()) {
      for (std::size_t k = 0; k < self.inject_layers.size(); ++k) {
        if (self.inject_layers[k] != l) continue;
        if (narrowed) return Refused("a layer's injected rows after the step narrowed its rows");
        ir::Builder& b = sb.b();
        const std::uint64_t width = b.tensor(flow.stream).ne(0);
        if (b.tensor(flow.stream).format.encoding != format::Encoding::kF32 ||
            b.tensor(flow.stream).shape().ne != ir::ShapeOf({width, ctx.rows()}).ne)
          return Refused("layer injected rows need an F32 [width, rows] stream");
        b.SetComponent(kFrameworkComponent);
        b.SetJoined();
        flow.stream = b.Add(flow.stream, ctx.LayerEmbeds(static_cast<std::uint32_t>(k), width));
        break;
      }
    }
    for (const TapWrite& tap : *taps) {
      if (tap.tap.point == spec::TapPoint::kPostFinalNorm ||
          tap.tap.point == spec::TapPoint::kLayerMixed || tap.tap.layer != l)
        continue;
      ir::TensorId source = flow.stream;
      if (tap.tap.point == spec::TapPoint::kStreams ||
          tap.tap.point == spec::TapPoint::kStreamMean) {
        if (!flow.residual.valid()) return Refused("a streams tap of a stage of one stream");
        sb.b().SetComponent(kFrameworkComponent);
        source = TapOfStreams(sb.b(), flow.residual, tap.tap.point);
      }
      if (narrowed) return Refused("a layer's tap after the step narrowed its rows");
      if (auto ok = write_tap(tap, source, false); !ok) return std::unexpected(ok.error());
    }
    // The layer's taps an injection reads, kept for it.
    for (const Injection& inj : *injections) {
      for (const spec::FeatureTap& tap : inj.taps) {
        if (tap.point == spec::TapPoint::kPostFinalNorm ||
            tap.point == spec::TapPoint::kLayerMixed || tap.layer != l ||
            captured.contains(tap.name))
          continue;
        if (narrowed) return Refused("an injection's tap after the step narrowed its rows");
        const bool streams = tap.point != spec::TapPoint::kLayerOut;
        const std::uint64_t tail = tail_cells_of(tap.name);
        ir::TensorId value = flow.stream;
        if (streams) {
          if (!flow.residual.valid()) {
            return Refused("a streams tap of a stage of one stream");
          }
          // Reduce/reshape multi-stream residuals eagerly at capture time
          // (and slice to the drafter's ring tail when bounded) so full-chunk
          // multi-stream buffers return immediately to the ping-pong pool.
          ir::Builder& b = sb.b();
          const ir::Builder::Context caller = b.context();
          b.SetComponent(kFrameworkComponent);
          const ir::TensorId sliced =
              SliceTailRows(b, flow.residual, ctx.segments(), tail, /*materialize=*/false);
          value = TapOfStreams(b, sliced, tap.point);
          if (tap.point == spec::TapPoint::kStreams && sliced != flow.residual &&
              ctx.segments().size() == 1) {
            value = b.Cont(value);
          }
          b.SetContext(caller);
        } else if (tail != 0) {
          ir::Builder& b = sb.b();
          const ir::Builder::Context caller = b.context();
          b.SetComponent(kFrameworkComponent);
          value = SliceTailRows(b, flow.stream, ctx.segments(), tail, /*materialize=*/true);
          b.SetContext(caller);
        }
        captured.emplace(tap.name, value);
      }
    }
  }
  flow.carry = {};
  flow.carry2 = {};
  carry_needed = instances->output && instances->output->def->kind == "head.linear" &&
                 instances->output->params.Flag("confidence");
  ir::TensorId logits{};
  ir::TensorId greedy{};
  ir::TensorId sampled{};
  ir::TensorId features{};
  ir::TensorId confidence{};
  ir::TensorId hidden_rows{};
  if (row_final_tap) {
    if (!instances->final_norm) return Refused("a final norm's tap of a stage without one");
    // Nothing narrowed before it (narrow_at is off with such a tap), and the
    // final norm is asked not to narrow.
    base::Check(!narrowed, "a final norm's tap of every row reads every row");
    auto out = emit(*instances->final_norm, flow, {}, 0, true, false, narrowed,
                    /*keep_rows=*/true);
    if (!out) return Refused(std::format("final norm: {}", out.error()));
    follow(flow, *out);
    base::Check(!out->narrowed, "a final norm's tap of every row from a norm that kept them");
    // A hidden step's head is this same norm (its rows are taken below,
    // never a second norm).
    if (head && !hidden) features = out->features;
    for (const TapWrite& tap : *taps) {
      if (tap.tap.point != spec::TapPoint::kPostFinalNorm ||
          tap.tensor.contract.cells != model::CellRule::kPerRow)
        continue;
      if (auto ok = write_tap(tap, flow.stream, false); !ok) return std::unexpected(ok.error());
    }
    for (const Injection& inj : *injections) {
      for (const spec::FeatureTap& tap : inj.taps) {
        if (tap.point != spec::TapPoint::kPostFinalNorm || captured.contains(tap.name)) continue;
        const std::uint64_t tail = tail_cells_of(tap.name);
        ir::TensorId value = flow.stream;
        if (tail != 0) {
          ir::Builder& b = sb.b();
          const ir::Builder::Context caller = b.context();
          b.SetComponent(kFrameworkComponent);
          value = SliceTailRows(b, flow.stream, ctx.segments(), tail, /*materialize=*/true);
          b.SetContext(caller);
        }
        captured.emplace(tap.name, value);
      }
    }
  }
  if (head) {
    if (instances->final_norm && !row_final_tap) {
      auto out = emit(*instances->final_norm, flow, {}, 0, true, false, narrowed);
      if (!out) return Refused(std::format("final norm: {}", out.error()));
      follow(flow, *out);
      narrowed = narrowed || out->narrowed;
      if (!hidden) features = out->features;
    }
    // The final norm's output rows in segment order (the norm above, or a
    // per-row tap's early norm of every row): the stream itself when the
    // step narrowed it to them (its rows are no longer the step's rows) or
    // every row is an output (OutputRows is then each segment's every row,
    // in order), else the output rows gathered.
    ir::TensorId rows{};
    const auto final_rows = [&] {
      if (!rows.valid()) {
        sb.b().SetComponent(kFrameworkComponent);
        ctx.SetComponent(kFrameworkComponent);
        rows = narrowed || ctx.outputs() == ctx.rows()
                   ? flow.stream
                   : sb.b().GetRows(flow.stream, ctx.OutputRows());
      }
      return rows;
    };
    if (hidden) {
      // A hidden step publishes those rows (F32 [width, outputs]) and runs
      // no vocabulary head, unless it is a hidden_logits step.
      hidden_rows = final_rows();
      if (sb.b().tensor(hidden_rows).format.encoding != format::Encoding::kF32)
        return Refused("a hidden step's final norm rows are not F32");
    }
    if (hidden && !hidden_logits) {
      sb.b().Output(hidden_rows);
    } else {
      auto out = emit(*instances->output, flow, {}, 0, true, false, narrowed);
      if (!out) return Refused(std::format("output: {}", out.error()));
      logits = out->logits;
      greedy = out->greedy;
      sampled = out->sampled;
      if (out->features.valid()) features = out->features;
      confidence = out->confidence;
      if (!options.greedy_only || !greedy.valid() ||
          std::ranges::any_of(shape.segments, [](const auto& s) { return s.outputs && !s.greedy; }))
        sb.b().Output(logits);
      else
        logits = {};
      if (greedy.valid()) sb.b().Output(greedy);
      if (sampled.valid()) sb.b().Output(sampled);
      if (ctx.sampled() && !sampled.valid())
        return Refused("a sampled step's head draws no records (only a plain head samples)");
      if (features.valid()) {
        if (!narrowed && sb.b().tensor(features).ne(1) != ctx.outputs()) {
          sb.b().SetComponent(kFrameworkComponent);
          ctx.SetComponent(kFrameworkComponent);
          features = sb.b().GetRows(features, ctx.OutputRows());
        }
        sb.b().Output(features);
      }
      if (confidence.valid()) sb.b().Output(confidence);
      // A hidden_logits step's rows after its head's: the host outputs are
      // the logits, then the rows (the lowering's slot order).
      if (hidden_logits) {
        if (features.valid() || confidence.valid() || greedy.valid() || sampled.valid())
          return Refused("a hidden_logits step's head returns only its logits");
        sb.b().Output(hidden_rows);
      }
    }
    // The final norm's taps of output rows (per-row ones were written with
    // the early norm): its output rows, stored at their positions' cells
    // of each reader's tensor.
    for (const TapWrite& tap : *taps) {
      if (tap.tap.point != spec::TapPoint::kPostFinalNorm ||
          tap.tensor.contract.cells == model::CellRule::kPerRow)
        continue;
      if (!instances->final_norm) return Refused("a final norm's tap of a stage without one");
      if (auto ok = write_tap(tap, final_rows(), true); !ok) return std::unexpected(ok.error());
    }
  }
  // Each injecting drafter's injection, after the stage's own work (as
  // llama.cpp's target graph runs its drafter's part last): its embedding's
  // from the taps, then each of its layers' injecting components'.
  for (const Injection& inj : *injections) {
    const std::uint16_t d = inj.drafter;
    const spec::Stage& drafter = spec.stages[d];
    const model::StateLayoutDerived* layout = LayoutOf(bindings, d);
    if (layout == nullptr) {
      return Refused(std::format("an injection into stage {} without its layout", drafter.name));
    }
    if (drafter.artifact >= bindings.artifacts.size()) {
      return Refused(std::format("an injection into stage {} without its tensors", drafter.name));
    }
    TensorTables at_tables{.own = bindings.artifacts[drafter.artifact], .stages = {}};
    for (std::size_t i = 0; i < spec.stages.size(); ++i) {
      if (i != d && spec.stages[i].artifact < bindings.artifacts.size()) {
        at_tables.stages.emplace(spec.stages[i].name, bindings.artifacts[spec.stages[i].artifact]);
      }
    }
    // A tap's value, made when the injection first reads it: a layer's
    // output or streams as kept, its streams' mean (each row's streams
    // summed in order, then divided).
    std::map<std::string, ir::TensorId, std::less<>> values;
    std::string failure;
    const std::function<ir::TensorId(std::string_view)> tap_value =
        [&](std::string_view name) -> ir::TensorId {
      if (const auto at = values.find(name); at != values.end()) return at->second;
      const auto tap = std::ranges::find(inj.taps, name, &spec::FeatureTap::name);
      const auto kept = captured.find(name);
      if (tap == inj.taps.end() || kept == captured.end()) {
        failure = std::format("an injection's tap {} was not kept", name);
        return {};
      }
      // Streams taps (both kStreamMean and kStreams) are already reduced/reshaped
      // eagerly at capture time.
      const ir::TensorId value = kept->second;
      values.emplace(std::string(name), value);
      return value;
    };
    const Instance& e = *inj.instances.embedding;
    auto input =
        emit_at(d, at_tables, e.def->inject, e, Flow{}, {}, 0, true, false, false, tap_value);
    if (!failure.empty()) return Refused(failure);
    if (!input) return Refused(std::format("stage {} injection: {}", drafter.name, input.error()));
    if (!input->stream.valid()) {
      return Refused(std::format("stage {}'s injection made no input", drafter.name));
    }
    if (EmbeddingProjectsTap(e)) {
      const model::StateContract contract = e.def->state(e);
      bool wrote = false;
      for (std::size_t t = 0; t < contract.tensors.size(); ++t) {
        const model::StateTensorContract& c = contract.tensors[t];
        if (!c.target_writes) continue;
        const TapWrite tw{
            .drafter = d,
            .tensor = {.layer = 0, .index = static_cast<std::uint16_t>(t), .contract = c},
            .tap = {}};
        if (auto ok = write_tap(tw, input->stream, false); !ok) return std::unexpected(ok.error());
        wrote = true;
      }
      if (!wrote) {
        return Refused(
            std::format("stage {}'s tap projection wrote no target_writes state", drafter.name));
      }
      continue;
    }
    if (e.def->state != nullptr && input->features.valid()) {
      const model::StateContract contract = e.def->state(e);
      for (std::size_t t = 0; t < contract.tensors.size(); ++t) {
        const model::StateTensorContract& c = contract.tensors[t];
        if (!c.target_writes) continue;
        const auto item = ItemOf(*layout, 0, static_cast<std::uint16_t>(t));
        if (!item || layout->items[*item].contract != c) {
          return Refused(std::format("stage {} embedding: its injected state is not this spec's",
                                     drafter.name));
        }
        const CellKey key = KeyOf(c, layout->items[*item].cells);
        ir::Builder& b = sb.b();
        b.SetComponent(kFrameworkComponent);
        ctx.SetComponent(kFrameworkComponent);
        const std::uint64_t width = b.tensor(input->features).ne(0);
        if (width * 4 != c.cell_bytes) {
          return Refused(
              std::format("stage {} embedding: injected feature width mismatch", drafter.name));
        }
        const auto nb = b.tensor(input->features).nb;
        std::uint64_t first = 0;
        for (std::size_t sg = 0; sg < ctx.segments().size(); ++sg) {
          const std::uint64_t kept = std::min<std::uint64_t>(ctx.segments()[sg].rows, key.capacity);
          const ir::TensorId leaf =
              sb.StateLeaf(d, 0, static_cast<std::uint16_t>(t), c, sg, key.capacity, *item, true);
          const ir::TensorId mine =
              b.View(input->features, ir::ShapeOf({width, kept}),
                     {nb[0], nb[1], nb[1] * kept, nb[1] * kept}, first * nb[1]);
          b.SetOwner(static_cast<std::uint8_t>(sg));
          const ir::TensorId cells =
              key.ring ? ctx.HostInput({.def = &CompressorKeptCellsInput()}, sg, key)
                       : ctx.StoreCells(sg, key);
          b.CacheStore(leaf, mine, cells);
          b.SetJoined();
          first += kept;
        }
      }
    }
    const std::uint32_t kept_rows = e.def->inject_rows(e);
    for (std::size_t l = 0; l < inj.instances.layers.size(); ++l) {
      std::uint16_t first = 0;
      if (l == 0 && e.def->state != nullptr) {
        first = static_cast<std::uint16_t>(e.def->state(e).tensors.size());
      }
      for (const Instance& in : inj.instances.layers[l]) {
        const model::StateContract contract =
            in.def->state != nullptr ? in.def->state(in) : model::StateContract{};
        // Its injection writes the state its target writes (none: it has no
        // injection, as a kind of component may inject in one form only).
        const bool injects =
            in.def->inject != nullptr &&
            std::ranges::any_of(contract.tensors, &model::StateTensorContract::target_writes);
        if (injects) {
          std::vector<ir::TensorId> leaves(ctx.segments().size() * contract.tensors.size());
          for (std::size_t t = 0; t < contract.tensors.size(); ++t) {
            const model::StateTensorContract& c = contract.tensors[t];
            const auto index = static_cast<std::uint16_t>(first + t);
            const auto item = ItemOf(*layout, in.layer, index);
            if (!c.target_writes || !item || layout->items[*item].contract != c) {
              return Refused(std::format("stage {} layer {}: its injected state is not this spec's",
                                         drafter.name, in.layer));
            }
            const std::uint64_t cells = layout->items[*item].cells;
            if (c.cells == model::CellRule::kPositionRing && kept_rows != 0 && cells < kept_rows) {
              return Refused(std::format("stage {} layer {}: a ring of {} cells for {} rows",
                                         drafter.name, in.layer, cells, kept_rows));
            }
            for (std::size_t sg = 0; sg < ctx.segments().size(); ++sg) {
              leaves[(sg * contract.tensors.size()) + t] =
                  sb.StateLeaf(d, in.layer, index, c, sg, cells, *item, true);
            }
          }
          const Flow injected{.stream = input->stream};
          auto out = emit_at(d, at_tables, in.def->inject, in, injected, leaves,
                             contract.tensors.size(), true, false, false, tap_value);
          if (!out) {
            return Refused(std::format("stage {} layer {} {} injection: {}", drafter.name, l,
                                       in.def->kind, out.error()));
          }
        }
        first = static_cast<std::uint16_t>(first + contract.tensors.size());
      }
    }
  }
  auto step = std::move(sb).Finish({.logits = logits,
                                    .greedy = greedy,
                                    .sampled = sampled,
                                    .features = features,
                                    .confidence = confidence,
                                    .hidden = hidden_rows});
  if (!step) return step;
  if (self.hadamard) {
    const spec::Hadamard& hd = *self.hadamard;
    struct GdnPerm {
      std::uint64_t hd = 0;
      std::uint64_t nk = 0;
      std::uint64_t rep = 1;
      auto operator<=>(const GdnPerm&) const = default;
    };
    struct WeightMeta {
      std::string name;
      GdnPerm perm;
    };
    std::map<ir::WeightRef, WeightMeta> weight_meta;
    std::map<std::string_view, bool> bound_weights;
    for (const Instance* in : All(*instances)) {
      GdnPerm gdn_perm{};
      if (hd.gdn_v_grouped && in->def->kind == "attention.gdn") {
        const auto hk = static_cast<std::uint64_t>(in->params.Int("k_heads"));
        const auto hv = static_cast<std::uint64_t>(in->params.Int("v_heads"));
        const auto head_dim = static_cast<std::uint64_t>(in->params.Int("head_dim"));
        if (hk > 0 && hv > hk && hv % hk == 0) {
          gdn_perm = {.hd = head_dim, .nk = hk, .rep = hv / hk};
        }
      }
      for (const spec::WeightBinding& w : in->ref->weights) {
        if (!w.stage.empty()) continue;
        const auto role = RoleIndex(*in->def, w.role);
        if (!role) continue;
        const ir::WeightRef ref{.stage = stage,
                                .component = in->index,
                                .role = *role,
                                .layer = in->layer,
                                .expert_array = w.experts};
        GdnPerm perm = (w.role == "output") ? gdn_perm : GdnPerm{};
        weight_meta.emplace(ref, WeightMeta{.name = w.tensor, .perm = perm});
        bound_weights.emplace(w.tensor, true);
      }
    }
    for (const std::string& w : hd.weights) {
      if (!bound_weights.contains(w)) {
        return Refused(
            std::format("prism.hadamard: listed weight '{}' is not bound in this stage", w));
      }
    }
    for (const std::string& w : hd.inverse) {
      if (!bound_weights.contains(w)) {
        return Refused(std::format(
            "prism.hadamard: listed inverse weight '{}' is not bound in this stage", w));
      }
    }
    std::map<std::uint64_t, const spec::HadamardSigns*> sign_by_width;
    for (const spec::HadamardSigns& sg : hd.signs) {
      sign_by_width.emplace(sg.width, &sg);
    }

    const ir::Graph& orig = step->graph;
    ir::Builder nb(ir::Graph::kMaxNodes);
    std::vector<ir::TensorId> tmap(orig.tensor_count());
    std::vector<std::string> base_weight(orig.tensor_count());
    std::vector<GdnPerm> base_perm(orig.tensor_count());
    std::vector<std::uint32_t> root_weight_tensor(orig.tensor_count(), UINT32_MAX);
    std::vector<bool> weight_rotated(orig.tensor_count(), false);
    std::vector<std::pair<std::uint32_t, std::string>> emitted_hadamard_weights;
    std::map<std::uint64_t, ir::TensorId> sign_leaves;
    std::vector<StepInput> extra_inputs;

    const auto get_signs = [&](std::uint64_t width) -> std::expected<ir::TensorId, std::string> {
      if (hd.signs.empty()) return ir::TensorId{};
      if (const auto it = sign_leaves.find(width); it != sign_leaves.end()) return it->second;
      const auto sg_it = sign_by_width.find(width);
      if (sg_it == sign_by_width.end()) {
        return Refused(std::format("prism.hadamard: no sign vector for width {}", width));
      }
      std::vector<std::byte> bytes(width * sizeof(float));
      if (auto ok = WriteHadamardSigns(width, sg_it->second->bits, bytes); !ok) {
        return std::unexpected(ok.error());
      }
      const auto saved = nb.context();
      nb.SetComponent(kFrameworkComponent);
      nb.SetJoined();
      const ir::TensorId sid = nb.Constant(ir::Dense(format::Encoding::kF32, ir::ShapeOf({width})),
                                           std::format("hadamard.signs.{}", width), bytes);
      nb.SetContext(saved);
      extra_inputs.push_back({.tensor = sid,
                              .kind = InputKind::kHadamardSigns,
                              .read = width,
                              .sign_bits = sg_it->second->bits});
      sign_leaves.emplace(width, sid);
      return sid;
    };

    struct RotKey {
      ir::TensorId x{};
      ir::TensorId signs{};
      GdnPerm perm{};
      ir::Batch batch = ir::Batch::kJoined;
      std::uint8_t segment = ir::kJoinedSegment;
      std::uint8_t branch = 0;
      auto operator<=>(const RotKey&) const = default;
    };
    std::map<RotKey, ir::TensorId> rot_cache;

    const auto needs_req = [](ir::Op op) {
      return ir::IsLeaf(op) || op == ir::Op::kView || op == ir::Op::kReshape ||
             op == ir::Op::kCont || op == ir::Op::kRepeat || op == ir::Op::kConvert ||
             op == ir::Op::kPrepare || op == ir::Op::kMaskBuild || op == ir::Op::kFill ||
             op == ir::Op::kAllGather || op == ir::Op::kRecv;
    };

    for (const ir::Node& n : orig.nodes()) {
      const std::uint8_t seg = n.nout > 0 ? orig.tensor(n.out[0]).segment : ir::kJoinedSegment;
      nb.SetContext({n.component, n.batch, seg, n.branch});
      std::array<ir::TensorId, ir::kMaxSources> srcs{};
      for (std::size_t i = 0; i < n.nsrc; ++i) {
        srcs[i] = n.src[i].valid() ? tmap[n.src[i].v] : ir::TensorId{};
      }
      if (n.key == ir::Primitive(ir::Op::kMatMul) || n.key == ir::Primitive(ir::Op::kMatMulId)) {
        const std::string& w_name = base_weight[n.src[0].v];
        if (!w_name.empty() && std::ranges::binary_search(hd.weights, w_name)) {
          const ir::TensorId x_in = srcs[1];
          const std::uint64_t width = nb.tensor(x_in).ne(0);
          if (width == 0 || width % hd.block_size != 0) {
            return Refused(std::format("prism.hadamard: width {} not divisible by block_size {}",
                                       width, hd.block_size));
          }
          auto signs_id = get_signs(width);
          if (!signs_id) return std::unexpected(signs_id.error());
          const GdnPerm perm = base_perm[n.src[0].v];
          const RotKey key{x_in, *signs_id, perm, n.batch, seg, n.branch};
          if (const auto it = rot_cache.find(key); it != rot_cache.end()) {
            srcs[1] = it->second;
          } else {
            ir::TensorId cur = x_in;
            if (perm.rep > 1) {
              const ir::TensorDesc xd = nb.tensor(cur);
              if (xd.ne(0) != perm.hd * perm.nk * perm.rep) {
                return Refused("prism.hadamard: GDN ssm_out width disagrees with head geometry");
              }
              if (!ir::IsContiguous(xd)) cur = nb.Cont(cur);
              const std::uint64_t rows_total = xd.ne(1) * xd.ne(2) * xd.ne(3);
              cur = nb.Reshape(cur, ir::ShapeOf({perm.hd, perm.nk, perm.rep, rows_total}));
              cur = nb.Cont(nb.Permute(cur, {0, 2, 1, 3}));
              cur = nb.Reshape(cur, xd.shape());
            }
            if (!ir::IsContiguous(nb.tensor(cur))) cur = nb.Cont(cur);
            const ir::TensorId x_rot = nb.Fwht(
                cur, *signs_id, ir::FwhtParams{.block_size = hd.block_size, .signs_after = false});
            rot_cache.emplace(key, x_rot);
            srcs[1] = x_rot;
          }
          if (const std::uint32_t root = root_weight_tensor[n.src[0].v]; root != UINT32_MAX) {
            weight_rotated[root] = true;
          }
        }
      }

      std::array<ir::TensorDesc, ir::kMaxOutputs> reqs{};
      std::span<const ir::TensorDesc> req_span{};
      if (needs_req(n.key.op)) {
        for (std::size_t i = 0; i < n.nout; ++i) {
          reqs[i] = orig.tensor(n.out[i]);
          reqs[i].name = ir::kNoName;
          if (reqs[i].view_of.valid()) reqs[i].view_of = tmap[reqs[i].view_of.v];
        }
        req_span = std::span(reqs).first(n.nout);
      }
      const std::string_view name = n.nout > 0 ? orig.name(n.out[0]) : std::string_view{};
      const ir::Outputs emitted =
          nb.Emit(n.key, n.params, std::span(srcs).first(n.nsrc), req_span, name);
      if (!nb.ok()) {
        const auto& e = *nb.error();
        return Refused(std::format("hadamard rewrite failed at node {}: {} ({})", e.node,
                                   ir::GraphErrorName(e.error), e.detail));
      }
      for (std::size_t i = 0; i < n.nout; ++i) {
        tmap[n.out[i].v] = emitted[i];
      }
      if (n.key == ir::Primitive(ir::Op::kWeight) && n.nout > 0) {
        if (const auto* wr = std::get_if<ir::WeightRef>(&orig.tensor(n.out[0]).binding)) {
          if (const auto it = weight_meta.find(*wr); it != weight_meta.end()) {
            const std::uint32_t tid = n.out[0].v;
            base_weight[tid] = it->second.name;
            base_perm[tid] = it->second.perm;
            root_weight_tensor[tid] = tid;
            if (std::ranges::binary_search(hd.weights, it->second.name) ||
                std::ranges::binary_search(hd.inverse, it->second.name)) {
              emitted_hadamard_weights.emplace_back(tid, it->second.name);
            }
          }
        }
      } else if (n.key == ir::Primitive(ir::Op::kView) && n.nout > 0 && n.nsrc > 0) {
        base_weight[n.out[0].v] = base_weight[n.src[0].v];
        base_perm[n.out[0].v] = base_perm[n.src[0].v];
        root_weight_tensor[n.out[0].v] = root_weight_tensor[n.src[0].v];
      } else if (n.key == ir::Primitive(ir::Op::kGetRows) && n.nout > 0 && n.nsrc > 0) {
        const std::string& w_name = base_weight[n.src[0].v];
        if (!w_name.empty() && std::ranges::binary_search(hd.inverse, w_name)) {
          const ir::TensorId looked = emitted[0];
          const std::uint64_t width = nb.tensor(looked).ne(0);
          if (width == 0 || width % hd.block_size != 0) {
            return Refused(std::format("prism.hadamard: inverse width {} not divisible by {}",
                                       width, hd.block_size));
          }
          auto signs_id = get_signs(width);
          if (!signs_id) return std::unexpected(signs_id.error());
          tmap[n.out[0].v] = nb.Fwht(
              looked, *signs_id, ir::FwhtParams{.block_size = hd.block_size, .signs_after = true});
          if (const std::uint32_t root = root_weight_tensor[n.src[0].v]; root != UINT32_MAX) {
            weight_rotated[root] = true;
          }
        }
      }
    }
    for (const auto& [tid, name] : emitted_hadamard_weights) {
      if (!weight_rotated[tid]) {
        return Refused(std::format(
            "prism.hadamard: listed weight '{}' was emitted in graph but not rotated", name));
      }
    }

    const auto remap = [&](ir::TensorId id) -> ir::TensorId {
      return id.valid() ? tmap[id.v] : ir::TensorId{};
    };
    for (const ir::TensorId out_id : orig.outputs()) nb.Output(remap(out_id));
    for (const ir::TensorId keep_id : orig.keep()) nb.Keep(remap(keep_id));
    auto built = std::move(nb).Finish();
    if (!built) {
      return Refused(std::format("hadamard graph verification failed at node {}: {} ({})",
                                 built.error().node, ir::GraphErrorName(built.error().error),
                                 built.error().detail));
    }
    step->graph = std::move(*built);
    for (StepInput& in : step->inputs) in.tensor = remap(in.tensor);
    for (StepInput& ex : extra_inputs) step->inputs.push_back(std::move(ex));
    for (StepWeight& w : step->weights) w.tensor = remap(w.tensor);
    for (StepState& st : step->state) st.tensor = remap(st.tensor);
    for (CommitSave& sv : step->saves) {
      sv.tensor = remap(sv.tensor);
      sv.rows = remap(sv.rows);
    }
    for (ir::TensorId& op_id : step->owner_products) op_id = remap(op_id);
    step->logits = remap(step->logits);
    step->greedy = remap(step->greedy);
    step->sampled = remap(step->sampled);
    step->features = remap(step->features);
    step->confidence = remap(step->confidence);
    step->hidden = remap(step->hidden);
  }
  // A verify writes none of its stage's state that rolls back by commit:
  // a rejected row must leave no trace in it (its commit writes it).
  for (const StepState& st : step->state) {
    if (!st.written || st.ref.stage != stage || st.borrowed || bindings.state == nullptr ||
        st.item >= bindings.state->items.size()) {
      continue;
    }
    const bool seg_verify =
        shape.phase == planner::Phase::kVerify ||
        (st.ref.segment < shape.segments.size() &&
         shape.segments[st.ref.segment].origin_phase == planner::Phase::kVerify);
    if (!seg_verify) continue;
    const model::StateTensorContract& c = bindings.state->items[st.item].contract;
    if (c.rollback == model::Rollback::kCommit) {
      return Refused(std::format("a verify writes layer {} state {}, which its commit writes",
                                 st.ref.layer, c.name));
    }
  }
  return step;
}

std::expected<StepGraph, std::string> BuildCommit(const spec::ModelSpec& spec, std::uint16_t stage,
                                                  const planner::StepShape& kept,
                                                  const Bindings& bindings) {
  if (kept.stage != stage) return Refused("a shape of another stage");
  if (auto checked = CheckShape(kept); !checked) return std::unexpected(checked.error());
  if (kept.outputs() != 0) return Refused("a commit returns no outputs");
  auto instances = InstancesOf(spec, stage);
  if (!instances) return std::unexpected(instances.error());
  if (bindings.state == nullptr) return Refused("a commit without its state layout");
  TensorTables tables{.own = bindings.tensors, .stages = {}};
  for (std::size_t i = 0; i < spec.stages.size(); ++i) {
    if (i != stage && spec.stages[i].artifact < bindings.artifacts.size()) {
      tables.stages.emplace(spec.stages[i].name, bindings.artifacts[spec.stages[i].artifact]);
    }
  }
  const bool have_tensors = !tables.own.empty() || !tables.stages.empty();
  StepBuilder sb(stage, kept);
  StepContext& ctx = sb.ctx();
  bool any = false;
  for (std::size_t l = 0; l < instances->layers.size(); ++l) {
    std::uint16_t first = 0;
    if (l == 0 && instances->embedding && instances->embedding->def->state != nullptr) {
      first = static_cast<std::uint16_t>(
          instances->embedding->def->state(*instances->embedding).tensors.size());
    }
    for (const Instance& in : instances->layers[l]) {
      if (in.def->state == nullptr) continue;
      const model::StateContract contract = in.def->state(in);
      // A component commits only state that rolls back by commit (an
      // attention.dense's K/V convolution histories; its caches truncate).
      if (in.def->commit != nullptr &&
          std::ranges::any_of(contract.tensors, [](const model::StateTensorContract& t) {
            return t.rollback == model::Rollback::kCommit;
          })) {
        std::vector<std::optional<RoleFormat>> formats;
        std::vector<bool> used(in.def->roles.size(), false);
        std::vector<std::optional<ir::WeightRef>> owners(in.def->roles.size());
        if (have_tensors) {
          auto checked = CheckedRoleFormats(in, tables);
          if (!checked) return std::unexpected(checked.error());
          formats = std::move(*checked);
          for (std::size_t role = 0; role != formats.size(); ++role) {
            if (!formats[role]) continue;
            used[role] = true;
            auto ref = ResolvedWeightRef(spec, stage, in, static_cast<std::uint16_t>(role),
                                         *formats[role]);
            if (!ref) return std::unexpected(ref.error());
            owners[role] = *ref;
          }
        }
        std::vector<ir::TensorId> leaves(in.def->roles.size());
        std::vector<std::uint64_t> cells;
        std::vector<std::size_t> items;
        for (std::size_t t = 0; t < contract.tensors.size(); ++t) {
          const auto item =
              ItemOf(*bindings.state, in.layer, static_cast<std::uint32_t>(first + t));
          if (!item || bindings.state->items[*item].contract != contract.tensors[t]) {
            return Refused(std::format("layer {}: the state layout is not this spec's", in.layer));
          }
          items.push_back(*item);
          cells.push_back(bindings.state->items[*item].cells);
        }
        const std::vector<ir::TensorId> state = sb.State(in, contract, first, cells, items);
        sb.Begin(in);
        Fragment f{.b = sb.b(),
                   .instance = in,
                   .step = ctx,
                   .stream = {},
                   .weight = [&](std::uint16_t role) -> ir::TensorId {
                     base::Check(have_tensors, "a commit that reads weights needs tensor bindings");
                     base::Check(role < used.size() && used[role], "a fragment uses its roles");
                     if (!leaves[role].valid()) {
                       const auto& rf = *formats[role];
                       leaves[role] =
                           sb.Weight(in, role, rf.format, rf.parts, owners[role], rf.experts);
                     }
                     return leaves[role];
                   },
                   .state = state,
                   .state_tensors = contract.tensors.size(),
                   .stream_needed = false,
                   .narrow = false,
                   .narrowed = false,
                   .residual = {},
                   .carry = {},
                   .side = {}};
        if (auto ok = in.def->commit(f); !ok) {
          return Refused(std::format("layer {} {}: {}", l, in.def->kind, ok.error()));
        }
        sb.b().SetJoined();
        any = true;
      }
      first = static_cast<std::uint16_t>(first + contract.tensors.size());
    }
  }
  if (!any) return Refused("a stage with nothing to commit");
  return std::move(sb).Finish({});
}

std::expected<ComponentGraph, std::string> BuildComponent(
    const Instance& in, const planner::StepShape& shape,
    std::span<const format::TensorFormat> formats, std::span<const std::uint64_t> cells,
    const ComponentInputs& inputs) {
  if (auto checked = CheckShape(shape); !checked) return std::unexpected(checked.error());
  const auto shapes = in.def->shapes(in);
  if (!shapes) return std::unexpected(shapes.error());
  // A format for every role it uses (roles past `formats`, which a later
  // form of the component added, unused).
  if (formats.size() > in.def->roles.size()) return Refused("a format for no role");
  std::vector<bool> used(in.def->roles.size(), false);
  // A role's parts as its format stores them: the role's name for one data
  // part, "<role>.<part>" for each of a multi-part encoding's.
  const auto parts_of = [&](std::uint16_t role) {
    std::vector<std::pair<std::string, format::PartRole>> named;
    const auto list = format::PartsOf(formats[role]);
    const std::string name(in.def->roles[role].name);
    if (!list || (list->size() == 1 && (*list)[0].role == format::PartRole::kData)) {
      named.emplace_back(name, format::PartRole::kData);
      return named;
    }
    for (const auto& part : list->parts())
      named.emplace_back(std::format("{}.{}", name, format::PartRoleName(part.role)), part.role);
    return named;
  };
  // A routed-expert role's table of every expert (rank 3): an expert array,
  // as a serving binding marks it (spec WeightBinding::experts).
  const auto experts_of = [&](std::uint16_t role) {
    return in.def->roles[role].import_transform.expert != ExpertProjection::kNone &&
           formats[role].shape.rank >= 3;
  };
  for (const RoleShape& r : *shapes) {
    if (r.role >= formats.size()) return Refused("a format for every role it uses");
    const RoleFormat f{.format = formats[r.role],
                       .parts = parts_of(r.role),
                       .stage = {},
                       .experts = experts_of(r.role)};
    if (auto checked = CheckRole(in, r, f); !checked) return std::unexpected(checked.error());
    used[r.role] = true;
  }
  StepBuilder sb(shape.stage, shape);
  StepContext& ctx = sb.ctx();
  ctx.EnableOwnerProducts(inputs.owner_products);
  ctx.SetMlaPrefill(inputs.mla_prefill, inputs.device_arch);
  model::StateContract contract;
  if (in.def->state != nullptr) contract = in.def->state(in);
  if (cells.size() != contract.tensors.size()) return Refused("cells for every state tensor");
  std::vector<StepContext::MaskKey> masks;
  for (std::size_t t = 0; t < contract.tensors.size(); ++t) {
    // A tap another stage writes: the instance's own steps never touch it.
    if (contract.tensors[t].target_writes) continue;
    for (const SegmentRows& seg : ctx.segments()) {
      if (auto c =
              CheckCells(seg, KeyOf(contract.tensors[t], cells[t]), contract.tensors[t].window);
          !c) {
        return std::unexpected(c.error());
      }
    }
  }
  if (in.def->masks != nullptr) {
    for (const MaskUse& m : in.def->masks(in)) {
      masks.push_back({.cells = KeyOf(contract.tensors.at(m.tensor), cells[m.tensor]),
                       .window = m.window,
                       .ahead = m.ahead,
                       .exact = in.def->exact_masks,
                       .chunked = m.chunked});
    }
  }
  if (auto declared = ctx.DeclareMasks(masks); !declared) return std::unexpected(declared.error());
  struct Ids {
    ir::TensorId stream_in, stream_out, residual_in, residual_out, carry_in, carry_out, carry2_in,
        carry2_out, side_in, image_mask_in;
  } out{};
  std::vector<ir::TensorId> weights(in.def->roles.size());
  sb.Begin(in);
  const auto input = [&](std::uint64_t width, std::uint64_t streams, std::string_view name,
                         format::Encoding encoding = format::Encoding::kF32) {
    const format::TensorFormat f =
        ir::Dense(encoding, streams > 1 ? ir::ShapeOf({width, streams, ctx.rows()})
                                        : ir::ShapeOf({width, ctx.rows()}));
    sb.b().SetComponent(kFrameworkComponent);
    const ir::TensorId id = sb.b().Input(f, name);
    sb.b().SetComponent(in.index);
    return id;
  };
  if (in.site != Site::kEmbedding && (in.site != Site::kSide || in.def->side_reads_stream)) {
    out.stream_in = input(in.stage.width, 1, "stream");
  }
  if (inputs.residual) out.residual_in = input(in.stage.width, in.stage.streams, "residual");
  if (inputs.carry != 0) out.carry_in = input(inputs.carry, 1, "carry");
  if (inputs.carry2 != 0) out.carry2_in = input(in.stage.streams, in.stage.streams, "carry2");
  if (inputs.carry2_width != 0) {
    if (inputs.carry2 != 0) return Refused("a lone component's two second carries");
    out.carry2_in = input(inputs.carry2_width, 1, "carry2");
  }
  if (inputs.side != 0) {
    out.side_in = input(inputs.side, 1, "side",
                        inputs.side_ids ? format::Encoding::kI32 : format::Encoding::kF32);
  }
  if (inputs.image_mask) {
    out.image_mask_in = input(1, 1, "image_mask");
  }
  std::vector<ir::TensorId> state;
  if (!contract.tensors.empty()) state = sb.State(in, contract, 0, cells, {});
  Fragment f{.b = sb.b(),
             .instance = in,
             .step = ctx,
             .stream = out.stream_in,
             .weight = [&](std::uint16_t role) -> ir::TensorId {
               base::Check(role < used.size() && used[role], "a fragment uses its roles");
               if (!weights[role].valid()) {
                 weights[role] = sb.Weight(in, role, formats[role], parts_of(role), std::nullopt,
                                           experts_of(role));
               }
               return weights[role];
             },
             .state = state,
             .state_tensors = contract.tensors.size(),
             // A stateful component's state-only step: no outputs.
             .stream_needed = contract.tensors.empty() || ctx.outputs() > 0,
             .residual = out.residual_in,
             .carry = out.carry_in,
             .carry2 = out.carry2_in,
             .image_mask = out.image_mask_in,
             .side = [&](std::string_view) -> ir::TensorId { return out.side_in; },
             .carry_needed = in.site != Site::kFinalNorm};
  if (in.def->emit == nullptr) return Refused("spatial component has no token fragment");
  auto emitted = in.def->emit(f);
  if (!emitted) return std::unexpected(emitted.error());
  sb.b().SetJoined();
  if (emitted->logits.valid()) {
    sb.b().Output(emitted->logits);
    if (emitted->greedy.valid()) sb.b().Output(emitted->greedy);
    if (emitted->features.valid()) sb.b().Output(emitted->features);
    if (emitted->confidence.valid()) sb.b().Output(emitted->confidence);
  } else if (f.stream_needed) {
    if (emitted->features.valid()) sb.b().Output(emitted->features);
    if (emitted->stream.valid() && emitted->stream != out.stream_in) {
      out.stream_out = emitted->stream;
      sb.b().Output(out.stream_out);
    }
    if (emitted->residual.valid()) {
      out.residual_out = emitted->residual;
      sb.b().Output(out.residual_out);
    }
    if (emitted->carry.valid()) {
      out.carry_out = emitted->carry;
      sb.b().Output(out.carry_out);
    }
    if (emitted->carry2.valid()) {
      out.carry2_out = emitted->carry2;
      sb.b().Output(out.carry2_out);
    }
  }
  auto step = std::move(sb).Finish({.logits = emitted->logits,
                                    .greedy = emitted->greedy,
                                    .features = emitted->features,
                                    .confidence = emitted->confidence});
  if (!step) return std::unexpected(step.error());
  std::vector<StepInput> lone;
  for (const auto& [id, kind] :
       {std::pair{out.stream_in, InputKind::kStream},
        std::pair{out.residual_in, InputKind::kResidual},
        std::pair{out.carry_in, InputKind::kCarry}, std::pair{out.carry2_in, InputKind::kCarry},
        std::pair{out.side_in, InputKind::kSide}, std::pair{out.image_mask_in, InputKind::kSide}}) {
    if (id.valid()) lone.push_back(StepInput{.tensor = id, .kind = kind});
  }
  step->inputs.insert(step->inputs.begin(), lone.begin(), lone.end());
  return ComponentGraph{.step = std::move(*step),
                        .stream_in = out.stream_in,
                        .stream_out = out.stream_out,
                        .residual_in = out.residual_in,
                        .residual_out = out.residual_out,
                        .carry_in = out.carry_in,
                        .carry_out = out.carry_out,
                        .carry2_in = out.carry2_in,
                        .carry2_out = out.carry2_out,
                        .side_in = out.side_in,
                        .image_mask_in = out.image_mask_in,
                        .weights = std::move(weights)};
}

std::expected<void, std::string> EmitInputValues(const StepInput& input,
                                                 const planner::StepShape& shape,
                                                 std::span<const std::int32_t> tokens,
                                                 InputValueSink& out) {
  std::uint64_t rows = 0;
  for (const planner::Segment& s : shape.segments) rows += s.rows;
  switch (input.kind) {
    case InputKind::kStream:
    case InputKind::kResidual:
    case InputKind::kCarry:
    case InputKind::kSide:
      return Refused("a lone component's stream, streams, carry or side input are the caller's");
    case InputKind::kFeatures:
      return Refused("a feature's values are the caller's");
    case InputKind::kEmbeds:
    case InputKind::kEmbedRows:
    case InputKind::kSpanEnds:
    case InputKind::kLayerEmbeds:
    case InputKind::kQueryTags:
    case InputKind::kCellTags:
    case InputKind::kLabelIds:
      return Refused("injected rows, spans, decision tags and label ids are the caller's");
    case InputKind::kSideRows:
      return Refused("a side table's rows are the caller's (its source's lookup)");
    case InputKind::kSampleRows:
      return Refused("a device sampler's parameters and keys are the caller's");
    case InputKind::kCommitRows:
      return Refused("a verify's saved rows are the caller's");
    case InputKind::kVisibleCells: {
      const auto& c = input.cells;
      constexpr auto max = static_cast<std::uint64_t>(INT32_MAX);
      if (input.segment >= shape.segments.size() || c.capacity == 0 || c.capacity > max ||
          c.block == 0 || c.block > max || !c.positions || c.ring || c.frozen || c.fixed ||
          c.per_row || c.first_row != 0 || c.recent || c.cell_pad == 0 ||
          input.visible_capacity == 0 || input.visible_capacity > c.capacity || input.read == 0 ||
          input.read > c.capacity || input.sections != 1 || input.ratio != 0 || input.overlap ||
          input.ring != 0) {
        return Refused(
            "visible counts require zero-based positions blocks and bounded real/scored cells");
      }
      const auto& segment = shape.segments[input.segment];
      if (segment.rows == 0) return Refused("visible counts of no rows");
      for (std::uint32_t row = 0; row < segment.rows; ++row) {
        out.push_back(
            static_cast<std::int64_t>(std::min({(std::uint64_t{segment.past} + row + 1) / c.block,
                                                input.visible_capacity, input.read})));
      }
      return out.Finish();
    }
    case InputKind::kTokens:
      if (tokens.size() != rows) return Refused("a token per row");
      for (const auto token : tokens) out.push_back(token);
      return out.Finish();
    case InputKind::kPositions:
      for (std::uint8_t sec = 0; sec < std::max<std::uint8_t>(input.sections, 1); ++sec) {
        for (const planner::Segment& s : shape.segments) {
          if (s.packed) return Refused("packed positions are the caller's");
          for (std::uint32_t i = 0; i < s.rows; ++i) out.push_back(std::int64_t{s.past} + i);
        }
      }
      return out.Finish();
    case InputKind::kOutputRows: {
      for (const planner::Segment& s : shape.segments) {
        if (s.outputs > s.rows) return Refused("output rows past a segment's rows");
      }
      std::int64_t first = 0;
      for (const planner::Segment& s : shape.segments) {
        for (std::uint32_t i = s.rows - s.outputs; i < s.rows; ++i) out.push_back(first + i);
        first += s.rows;
      }
      return out.Finish();
    }
    case InputKind::kSequenceBounds: {
      std::int64_t first = 0;
      for (const planner::Segment& s : shape.segments) {
        if (s.packed) return Refused("packed sequence bounds are the caller's");
        const std::int64_t end = first + s.rows;
        for (std::uint32_t i = 0; i < s.rows; ++i) {
          out.push_back(first);
          out.push_back(end);
        }
        first = end;
      }
      return out.Finish();
    }
    case InputKind::kStoreCells:
      if (input.cells.capacity == 0) return Refused("a store of no cells");
      // A fixed tensor's one row.
      if (input.cells.fixed) {
        out.push_back(0);
        return out.Finish();
      }
      // A cell a row of the whole step (a verify's joined saves).
      if (input.cells.per_row && input.segment == ir::kJoinedSegment) {
        if (rows != 0 && (input.cells.first_row > input.cells.capacity ||
                          rows > input.cells.capacity - input.cells.first_row)) {
          return Refused("joined rows past a per-row tensor's cells");
        }
        for (std::uint64_t i = 0; i < rows; ++i)
          out.push_back(std::int64_t{input.cells.first_row} + static_cast<std::int64_t>(i));
        return out.Finish();
      }
      break;
    case InputKind::kHadamard:
      return Refused("a Hadamard matrix's values are floats (HadamardValues)");
    case InputKind::kHadamardSigns:
      return Refused("a Hadamard sign vector's values are floats (WriteHadamardSigns)");
    case InputKind::kHostComputed:
      if (input.host.def == nullptr || input.host.def->emit == nullptr) {
        return Refused("a host-computed input without a provider");
      }
      return input.host.def->emit(input, shape, out);
    case InputKind::kCellPositions:
    case InputKind::kOutputCells:
    case InputKind::kBlockPositions:
      break;
  }
  if (input.segment >= shape.segments.size() || input.cells.capacity == 0) {
    return Refused("an input of no segment of the shape");
  }
  const auto sub = SubSegment(shape.segments[input.segment], input.sub_first, input.sub_rows);
  if (!sub) return std::unexpected(sub.error());
  const planner::Segment& s = *sub;
  const std::uint64_t cap = input.cells.capacity;
  if (input.kind == InputKind::kBlockPositions) {
    if (input.cells.block == 0) return Refused("block positions of a tensor of no blocks");
    for (std::uint8_t sec = 0; sec < std::max<std::uint8_t>(input.sections, 1); ++sec) {
      for (std::uint64_t b = 0; b < input.read; ++b) {
        out.push_back(static_cast<std::int64_t>(b * input.cells.block));
      }
    }
    return out.Finish();
  }
  if (input.kind == InputKind::kStoreCells && input.cells.block != 0) {
    // A block tensor's first `read` blocks, each at its own cell.
    if (input.read > cap) return Refused("blocks past a block tensor's cells");
    for (std::uint64_t b = 0; b < input.read; ++b) out.push_back(static_cast<std::int64_t>(b));
    return out.Finish();
  }
  if (input.kind == InputKind::kStoreCells || input.kind == InputKind::kOutputCells) {
    if (input.cells.block != 0) return Refused("a block tensor's cells are not a row's");
    if (input.kind == InputKind::kOutputCells && s.outputs > s.rows) {
      return Refused("output cells past a segment's rows");
    }
    const std::uint32_t from = input.kind == InputKind::kStoreCells ? 0 : s.rows - s.outputs;
    const std::uint64_t count = s.rows - from;
    const std::uint64_t first =
        input.cells.per_row ? input.cells.first_row : std::uint64_t{s.past} + from;
    // Validate the complete range before touching the caller's sink. Rings may
    // wrap more than once; per-row saves use their own consecutive cells.
    if (count != 0 && (input.cells.per_row || !input.cells.ring) &&
        (first > cap || count > cap - first)) {
      return Refused("rows past a tensor's cells");
    }
    for (std::uint32_t i = from; i < s.rows; ++i) {
      if (input.cells.per_row) {
        out.push_back(std::int64_t{input.cells.first_row} +
                      (input.kind == InputKind::kStoreCells ? i : i - from));
        continue;
      }
      const std::uint64_t p = std::uint64_t{s.past} + i;
      out.push_back(static_cast<std::int64_t>(input.cells.ring ? p % cap : p));
    }
    return out.Finish();
  }
  // A frozen read's cells hold the positions before the segment's.
  const std::uint64_t end = std::uint64_t{s.past} + (input.cells.frozen ? 0 : s.rows);
  // A chunked ring's read starts at its chunk's first cell.
  if (input.first != 0 &&
      (input.cells.chunk == 0 || input.first > cap || input.read > cap - input.first))
    return Refused("cells read past a chunked ring's");
  for (std::uint64_t c = input.first; c < input.first + input.read; ++c) {
    if (input.cells.block != 0) {
      // A block's cell holds its last position once the block is complete.
      const std::uint64_t last = (c * input.cells.block) + input.cells.block - 1;
      out.push_back(last < end ? static_cast<std::int64_t>(last) : -1);
    } else if (c >= end) {
      out.push_back(-1);
    } else if (input.cells.ring) {
      out.push_back(static_cast<std::int64_t>(c + (((end - 1 - c) / cap) * cap)));
    } else {
      out.push_back(static_cast<std::int64_t>(c));
    }
  }
  return out.Finish();
}

std::expected<planner::Segment, std::string> SubSegment(const planner::Segment& segment,
                                                        std::uint32_t first, std::uint32_t rows) {
  if (rows == 0) {
    if (first != 0) return Refused("a sub-segment of no rows from a later row");
    return segment;
  }
  if (first >= segment.rows || rows > segment.rows - first)
    return Refused("a sub-segment past its segment's rows");
  planner::Segment sub = segment;
  sub.past = segment.past + first;
  sub.rows = rows;
  sub.outputs = 0;
  return sub;
}

std::expected<std::vector<std::int64_t>, std::string> InputValues(
    const StepInput& input, const planner::StepShape& shape, std::span<const std::int32_t> tokens) {
  std::vector<std::int64_t> values;
  InputValueSink sink(values);
  if (auto emitted = EmitInputValues(input, shape, tokens, sink); !emitted)
    return std::unexpected(emitted.error());
  return values;
}

std::expected<void, std::string> VisitWeightBindings(
    const spec::ModelSpec& spec, std::span<const std::span<const BoundTensor>> tensors,
    const WeightVisitor& visitor) {
  if (!visitor) return Refused("weight inventory needs a visitor");
  if (auto checked = ValidateSpec(spec, tensors); !checked) return checked;
  for (std::uint16_t stage = 0; stage != spec.stages.size(); ++stage) {
    auto instances = InstancesOf(spec, stage);
    if (!instances) return std::unexpected(instances.error());
    const auto tables = TablesOf(spec, stage, tensors, tensors[spec.stages[stage].artifact]);
    for (const auto* in : All(*instances)) {
      auto formats = CheckedRoleFormats(*in, tables);
      if (!formats) return std::unexpected(formats.error());
      for (std::size_t role = 0; role != formats->size(); ++role) {
        const auto& f = (*formats)[role];
        if (!f) continue;
        auto ref = ResolvedWeightRef(spec, stage, *in, static_cast<std::uint16_t>(role), *f);
        if (!ref) return std::unexpected(ref.error());
        const bool rows = in->def->roles[role].rows_on_demand &&
                          (in->site == Site::kSide || in->site == Site::kEmbedding);
        if (rows && !in->def->side_count) return Refused("row-paged role has no row count");
        const auto selected_rows =
            in->def->kind == "head.linear" && in->def->roles[role].name == "weight"
                ? static_cast<std::uint64_t>(in->params.Int("rows"))
                : 0;
        std::uint64_t head_rows = 0;
        if (in->site == Site::kOutput && in->def->roles[role].name == "weight") {
          head_rows = selected_rows ? selected_rows : f->format.shape.ne[1];
        }
        const WeightBindingView binding{.ref = *ref,
                                        .artifact = spec.stages[ref->stage].artifact,
                                        .format = f->format,
                                        .parts = f->parts,
                                        .rows_per_token = rows ? in->def->side_count(*in) : 0,
                                        .optional_row_table = rows && in->site == Site::kEmbedding,
                                        .head_rows = head_rows,
                                        .use_stage = stage,
                                        .use_component = in->index,
                                        .use_role = static_cast<std::uint16_t>(role)};
        if (auto result = visitor(binding); !result) return result;
      }
    }
  }
  return {};
}

namespace {

struct FoldClosure {
  std::set<std::string_view> included;
  std::set<std::string_view> excluded;
};

std::expected<FoldClosure, std::string> FoldTensorClosure(const spec::ModelSpec& model,
                                                          std::uint32_t artifact,
                                                          std::string_view fold) {
  if (!spec::FindFold(fold)) return Refused("preprocessing fold is absent from the catalog");
  FoldClosure closure;
  std::string error;
  for (const auto& stage : model.stages)
    spec::EachComponent(stage, [&](const spec::ComponentRef& component, const std::string&) {
      const auto* def = Find(component.kind, component.version);
      if (!def) {
        error = "preprocessing component is absent from the catalog";
        return;
      }
      for (const auto& binding : component.weights) {
        const auto* holder = spec::HoldingStage(model, stage, binding);
        const auto role = RoleIndex(*def, binding.role);
        if (!holder || !role) {
          error = "preprocessing binding is invalid";
          continue;
        }
        if (holder->artifact != artifact) continue;
        const auto& declaration = def->roles[*role];
        if (declaration.ordering_fold == fold) {
          closure.included.insert(binding.tensor);
          continue;
        }
        if (declaration.derived.fold != fold) continue;
        const spec::Param* flag = component.Find(declaration.derived.flag);
        if (flag != nullptr && !std::holds_alternative<bool>(flag->value)) {
          error = "preprocessing derived flag is not a boolean";
          continue;
        }
        const bool stage_folded = std::ranges::contains(holder->folds, fold);
        if (stage_folded) {
          if (flag != nullptr) {
            if (std::get<bool>(flag->value)) {
              error = "preprocessing fold contradicts a component's derived flag";
            } else {
              closure.excluded.insert(binding.tensor);
            }
            continue;
          }
          closure.included.insert(binding.tensor);
        } else {
          if (flag != nullptr && std::get<bool>(flag->value)) {
            closure.included.insert(binding.tensor);
          } else {
            closure.excluded.insert(binding.tensor);
          }
        }
      }
    });
  if (!error.empty()) return Refused(std::move(error));
  for (const std::string_view name : closure.included) {
    if (closure.excluded.contains(name))
      return Refused("preprocessing fold conflicts across bindings of one tensor");
  }
  return closure;
}

}  // namespace

std::expected<std::vector<std::string>, std::string> FoldTensors(const spec::ModelSpec& model,
                                                                 std::uint32_t artifact,
                                                                 std::string_view fold) {
  auto closure = FoldTensorClosure(model, artifact, fold);
  if (!closure) return std::unexpected(closure.error());
  std::vector<std::string> out;
  out.reserve(closure->included.size());
  for (auto name : closure->included) out.emplace_back(name);
  return out;
}

std::expected<void, std::string> ValidateFoldReceipts(const spec::ModelSpec& model,
                                                      std::uint32_t artifact,
                                                      const spec::Source& source) {
  std::map<std::string_view, const spec::SourceTensor*> tensors;
  for (const auto& tensor : source.tensors)
    if (!tensors.emplace(tensor.name, &tensor).second)
      return Refused("preprocessing tensor names are duplicated");
  for (const auto& tensor : source.tensors) {
    if (tensor.storage.empty()) continue;
    const auto storage = tensors.find(tensor.storage);
    if (storage == tensors.end() || !storage->second->storage.empty() ||
        storage->second->format != tensor.format || storage->second->part != tensor.part ||
        storage->second->experts != tensor.experts)
      return Refused("preprocessing tied alias disagrees with canonical tensor storage");
  }
  std::map<std::string_view, std::set<std::string_view>> recorded;
  std::set<std::pair<std::string_view, bool>> categories;
  std::set<std::string_view> imported;
  for (const auto& receipt : source.preprocessing) {
    if (!spec::FindFold(receipt.name) || receipt.tensors.empty() ||
        !categories.emplace(receipt.name, receipt.source).second)
      return Refused("preprocessing receipt name, coverage or origin is invalid");
    if (!receipt.source) imported.insert(receipt.name);
    auto& names = recorded[receipt.name];
    std::string_view previous;
    for (const auto& name : receipt.tensors) {
      if ((!previous.empty() && previous >= name) || !names.insert(name).second)
        return Refused("preprocessing receipt tensors overlap or are not canonical");
      previous = name;
      const auto at = tensors.find(name);
      if (at == tensors.end() || (!at->second->storage.empty() && at->second->storage != name))
        return Refused("preprocessing receipt does not name canonical tensor storage");
      if (!receipt.source &&
          (receipt.name == "norm.plus_one" || receipt.name == "ssm.a_neg_exp" ||
           receipt.name == "attn.softplus_scale") &&
          (at->second->format.encoding != format::Encoding::kF32 ||
           at->second->part != format::PartRole::kData))
        return Refused("native scalar fold does not carry its F32 data part");
    }
  }
  if (!std::ranges::equal(source.folds, imported))
    return Refused("native folds disagree with preprocessing receipts");
  for (const auto& stage : model.stages) {
    if (stage.artifact != artifact) continue;
    if (stage.folds.size() != recorded.size() ||
        !std::ranges::all_of(stage.folds,
                             [&](const auto& name) { return recorded.contains(name); }))
      return Refused("stored stage folds disagree with preprocessing receipts");
  }
  for (const auto& [fold, actual] : recorded) {
    auto closure = FoldTensorClosure(model, artifact, fold);
    if (!closure) return std::unexpected(closure.error());
    std::set<std::string_view> expected;
    for (const auto& name : closure->included) {
      const auto at = tensors.find(name);
      if (at == tensors.end()) return Refused("preprocessing role names an absent tensor");
      expected.insert(at->second->storage.empty() ? std::string_view(at->second->name)
                                                  : std::string_view(at->second->storage));
    }
    for (const auto& name : closure->excluded) {
      const auto at = tensors.find(name);
      if (at == tensors.end()) return Refused("preprocessing role names an absent tensor");
      const std::string_view storage = at->second->storage.empty()
                                           ? std::string_view(at->second->name)
                                           : std::string_view(at->second->storage);
      if (expected.contains(storage))
        return Refused("preprocessing fold conflicts across aliased tensor storage");
    }
    if (expected.empty() || expected != actual)
      return Refused("preprocessing receipt does not cover the complete component tensor roles");
  }
  return {};
}

namespace {

std::uint64_t CountAnchorCell(const HostInputSpec& /*spec*/,
                              std::span<const SegmentRows> /*segments*/, std::uint8_t /*stage*/,
                              const CellKey& /*key*/) {
  return 1;
}

std::expected<void, std::string> ValidateAnchorCell(const StepInput& input,
                                                    const planner::StepShape& shape) {
  constexpr auto max = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
  if (input.read != 0 || input.sections != 1 || input.segment >= shape.segments.size() ||
      !input.cells.ring || input.cells.capacity == 0 || input.cells.capacity > max) {
    return std::unexpected<std::string>("anchor cell input has invalid typed metadata");
  }
  return {};
}

std::expected<void, std::string> EmitAnchorCell(const StepInput& input,
                                                const planner::StepShape& shape,
                                                InputValueSink& out) {
  if (input.segment >= shape.segments.size()) return std::unexpected("anchor cell: no segment");
  const std::uint64_t past = shape.segments[input.segment].past;
  const std::uint64_t cell = past == 0 ? 0 : (past - 1) % input.cells.capacity;
  out.push_back(static_cast<std::int64_t>(cell));
  return out.Finish();
}

}  // namespace

const HostInputDef& AnchorCellInput() {
  static constexpr HostInputDef kDef{
      .name = "anchor_cell",
      .encoding = format::Encoding::kI32,
      .count = CountAnchorCell,
      .validate = ValidateAnchorCell,
      .emit = EmitAnchorCell,
  };
  return kDef;
}

std::uint64_t Dsv41PackedKvBytesForContext(std::uint64_t context_tokens, std::uint32_t total_layers,
                                           std::uint32_t window, std::uint32_t ratio2_owners,
                                           std::uint32_t ratio1_owners) {
  const std::uint64_t win_rows = std::min<std::uint64_t>(context_tokens, window);
  const std::uint64_t window_bytes =
      std::uint64_t{total_layers} * win_rows * kDsv41WindowKvRowBytes;
  const std::uint64_t r2_cells = context_tokens / 2ULL;
  const std::uint64_t r1_cells = context_tokens;
  const std::uint64_t per_cell_comp_idx = kDsv41CompressedKvRowBytes + kDsv41IndexKeyRowBytes;
  const std::uint64_t comp_bytes =
      (std::uint64_t{ratio2_owners} * r2_cells + std::uint64_t{ratio1_owners} * r1_cells) *
      per_cell_comp_idx;
  return window_bytes + comp_bytes;
}

std::vector<std::uint8_t> SelectCandidateBlocks(std::span<const float> logits,
                                                std::uint64_t compress_len,
                                                std::uint32_t topk_blocks,
                                                std::uint32_t block_size) {
  const std::uint64_t width = logits.size();
  std::vector<std::uint8_t> keep(width, 0);
  if (width == 0 || compress_len == 0 || topk_blocks == 0 || block_size == 0) return keep;

  const std::uint64_t num_blocks = (width + block_size - 1) / block_size;
  const std::uint64_t last_block = (compress_len - 1) / block_size;

  struct BlockScore {
    float score = -std::numeric_limits<float>::infinity();
    std::uint64_t block = 0;
  };
  std::vector<BlockScore> scores(num_blocks);
  for (std::uint64_t b = 0; b < num_blocks; ++b) {
    float mx = -std::numeric_limits<float>::infinity();
    const std::uint64_t start = b * block_size;
    const std::uint64_t end = std::min<std::uint64_t>(start + block_size, width);
    for (std::uint64_t i = start; i < end; ++i) {
      if (i < compress_len && logits[i] > mx) mx = logits[i];
    }
    if (b == last_block) mx = std::numeric_limits<float>::infinity();
    scores[b] = {.score = mx, .block = b};
  }
  const std::uint64_t take = std::min<std::uint64_t>(topk_blocks, num_blocks);
  std::ranges::stable_sort(scores, [](const BlockScore& a, const BlockScore& b) {
    if (a.score != b.score) return a.score > b.score;
    return a.block < b.block;
  });
  for (std::uint64_t k = 0; k < take; ++k) {
    if (scores[k].score <= -std::numeric_limits<float>::infinity()) break;
    const std::uint64_t start = scores[k].block * block_size;
    const std::uint64_t end = std::min<std::uint64_t>(start + block_size, width);
    for (std::uint64_t i = start; i < end; ++i) keep[i] = 1;
  }
  return keep;
}

YocoRowLiveness StageYocoRowLiveness(const spec::Stage& stage, const YocoChunkQuery& query,
                                     std::span<const std::uint32_t> dspark_tap_layers) {
  std::vector<YocoLayerInfo> info(stage.layers.size());
  for (std::size_t l = 0; l < stage.layers.size(); ++l) {
    YocoLayerInfo li;
    li.is_dspark_tap = std::ranges::contains(dspark_tap_layers, static_cast<std::uint32_t>(l));
    for (const auto& c : stage.layers[l].components) {
      if (c.kind != "attention.mqa") continue;
      if (const spec::Param* p = c.Find("window"); p != nullptr) {
        if (const auto* v = std::get_if<std::int64_t>(&p->value); v != nullptr && *v > 0) {
          li.sliding_window = static_cast<std::uint32_t>(*v);
        }
      }
      if (const spec::Param* p = c.Find("ratio"); p != nullptr) {
        if (const auto* v = std::get_if<std::int64_t>(&p->value); v != nullptr && *v >= 0) {
          li.compress_ratio = static_cast<std::uint32_t>(*v);
        }
      }
      if (const spec::Param* p = c.Find("kv_source_layer"); p != nullptr) {
        if (const auto* v = std::get_if<std::int64_t>(&p->value); v != nullptr) {
          li.kv_source_layer = static_cast<std::int32_t>(*v);
          li.is_kv_source = (*v >= 0 && std::cmp_equal(*v, l));
        }
      }
      if (const spec::Param* p = c.Find("index_source_layer"); p != nullptr) {
        if (const auto* v = std::get_if<std::int64_t>(&p->value); v != nullptr) {
          li.index_source_layer = static_cast<std::int32_t>(*v);
          li.is_index_source = (*v >= 0 && std::cmp_equal(*v, l));
        }
      }
      if (const spec::Param* p = c.Find("candidate_source_layer"); p != nullptr) {
        if (const auto* v = std::get_if<std::int64_t>(&p->value); v != nullptr) {
          li.is_candidate_source = (*v >= 0 && std::cmp_equal(*v, l));
        }
      }
    }
    info[l] = li;
  }
  return ComputeYocoRowLiveness(info, query);
}

YocoRowLiveness ComputeYocoRowLiveness(std::span<const YocoLayerInfo> layers,
                                       const YocoChunkQuery& query) {
  const std::size_t n = layers.size();
  YocoRowLiveness out{.first_row = std::vector<std::uint64_t>(n, 0),
                      .row_count = std::vector<std::uint64_t>(n, 0)};
  if (n == 0 || query.chunk_rows == 0) return out;

  const std::uint64_t chunk_end = query.chunk_start + query.chunk_rows;
  const bool has_future_chunk = query.total_prompt_rows > chunk_end;
  const std::uint64_t total_end = has_future_chunk ? query.total_prompt_rows : chunk_end;
  // Minimum absolute row index that must be computed at layer `l` (inclusive),
  // propagated across chunks up to `total_end` before projecting back onto
  // [chunk_start, chunk_end). When need_start[l] >= chunk_end, zero rows of
  // layer `l` are live in this chunk.
  std::vector<std::uint64_t> need_start(n, total_end);
  auto require_from = [&](std::size_t l, std::uint64_t abs_start) {
    need_start[l] = std::min(need_start[l], std::min(abs_start, total_end));
  };

  if (query.snapshot_boundary) {
    for (std::size_t l = 0; l < n; ++l) require_from(l, query.chunk_start);
  } else {
    // Requested final outputs at the tail of the prompt (or this chunk when
    // no future chunk remains). For intermediate chunks where the caller asks
    // for 0 logits on this chunk, still propagate backward from the prompt's
    // final output row so cross-chunk sliding-window KV needed by a short
    // final chunk stays live.
    const std::uint64_t out_rows =
        has_future_chunk ? (query.requested_outputs > 0 ? query.requested_outputs : 1)
                         : std::min<std::uint64_t>(query.requested_outputs, query.chunk_rows);
    if (out_rows > 0) {
      const std::uint64_t clamped_out = std::min(out_rows, total_end);
      require_from(n - 1, total_end - clamped_out);
    }

    // Every KV/index/candidate source layer must stay live for the full chunk
    // so downstream chunks and consumers have complete compressed state.
    for (std::size_t l = 0; l < n; ++l) {
      if (layers[l].is_kv_source || layers[l].is_candidate_source) {
        require_from(l, query.chunk_start);
      }
      if (layers[l].is_dspark_tap && out_rows > 0) {
        // DSpark taps the attention input of its target layers for the
        // requested tail output rows; backward propagation adds SWA reach.
        const std::uint64_t clamped_out = std::min(out_rows, total_end);
        require_from(l, total_end - clamped_out);
      }
    }

    // Backward propagation through SWA dependency cone (hidden-state demand
    // only; each layer's own `win - 1` window KV reach is applied once below
    // so it is never double-subtracted across passes).
    for (std::size_t i = n; i-- > 0;) {
      if (need_start[i] >= total_end) continue;
      const std::uint64_t win = layers[i].sliding_window;
      if (i > 0) {
        const std::uint64_t prev_reach = need_start[i] > win ? (need_start[i] - win) : 0;
        require_from(i - 1, prev_reach);
      }
    }

    // If a non-source consumer layer is live within this chunk (including via
    // its own window KV reach), ensure its shared KV source is live for the
    // full chunk; for index sources, top-K selection is per-row so only the
    // consumer's live rows are needed.
    for (std::size_t l = 0; l < n; ++l) {
      if (need_start[l] >= total_end) continue;
      const std::uint64_t win = layers[l].sliding_window;
      const std::uint64_t self_win = win > 0 ? (win - 1) : 0;
      const std::uint64_t self_reach = need_start[l] > self_win ? (need_start[l] - self_win) : 0;
      if (self_reach >= chunk_end) continue;
      if (layers[l].kv_source_layer >= 0 &&
          static_cast<std::size_t>(layers[l].kv_source_layer) < n) {
        require_from(static_cast<std::size_t>(layers[l].kv_source_layer), query.chunk_start);
      }
      if (!layers[l].is_index_source && layers[l].index_source_layer >= 0 &&
          static_cast<std::size_t>(layers[l].index_source_layer) < n) {
        require_from(static_cast<std::size_t>(layers[l].index_source_layer), need_start[l]);
      }
    }
    // Re-propagate backward once in case a source layer was newly activated.
    for (std::size_t i = n; i-- > 0;) {
      if (need_start[i] >= total_end) continue;
      const std::uint64_t win = layers[i].sliding_window;
      if (i > 0) {
        const std::uint64_t prev_reach = need_start[i] > win ? (need_start[i] - win) : 0;
        require_from(i - 1, prev_reach);
      }
    }
  }

  for (std::size_t l = 0; l < n; ++l) {
    if (need_start[l] >= total_end) continue;
    const std::uint64_t win = layers[l].sliding_window;
    const std::uint64_t self_win = win > 0 ? (win - 1) : 0;
    const std::uint64_t start_with_self = need_start[l] > self_win ? (need_start[l] - self_win) : 0;
    if (start_with_self < chunk_end) {
      const std::uint64_t start = std::max(start_with_self, query.chunk_start);
      out.first_row[l] = start - query.chunk_start;
      out.row_count[l] = chunk_end - start;
    }
  }
  return out;
}

}  // namespace llmp::components
