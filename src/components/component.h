// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The component catalog (D-107; docs/engine-components.md#components): a
// building block of a model declared once, as one ComponentDef in a
// compiled table. A model spec (spec/spec.h) names components by kind and
// version; only this catalog gives them meaning. A definition holds
//
//   - its parameters (ParamSpec: type, range, choices, default), which a
//     spec's values are validated against (Params);
//   - its weight roles (WeightRole) with the encodings each accepts, and
//     per instance the roles in use with the shapes their parameters imply
//     (RoleShape);
//   - its state contract per instance (model/state_contract.h), from which
//     the engine's slot lifecycle derives regions, spill and restore;
//   - its batching limits (model::Batching); the emitted IR nodes carry
//     whether they join requests or stay with one owner;
//   - how it splits across devices, as data: the roles and state tensors
//     each split divides and what it communicates per step (SplitOption),
//     for the partitioner;
//   - `emit`: the primitive IR fragment for a step's shape (a Fragment),
//     which the planner's patterns later rewrite;
//   - `reference`: a scalar CPU implementation written independently of
//     `emit` (RefIO), the oracle `emit` and every backend port are tested
//     against.
//
// A fragment emits the primitive ops in the order the M3 graph builders
// recorded them (GGML's execution order), so a lowering reproduces those
// graphs node for node: docs/engine-components.md's
// "Initial catalog" lists the rules and what a fragment cannot express.
//
// Model layer, after spec: no planner, kernel or engine type.

#ifndef LLMP_COMPONENTS_COMPONENT_H_
#define LLMP_COMPONENTS_COMPONENT_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "components/numerics.h"
#include "format/encoding.h"
#include "format/tensor_format.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "model/batching.h"
#include "model/shape_parameters.h"
#include "model/state_contract.h"
#include "spec/spec.h"

namespace llmp::components {

struct ComponentDef;
struct SpatialOps;
struct StepOptions;
class StepContext;

// ---------------------------------------------------------------- parameters

enum class ParamType : std::uint8_t { kInt, kReal, kBool, kName, kInts, kReals };
std::string_view ParamTypeName(ParamType type);

// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct ParamSpec {
  std::string_view name{};
  ParamType type = ParamType::kInt;
  bool required = true;
  // Numbers (and every member of a list): within [least, most].
  double least = 0.0;
  double most = 0.0;
  // kName: the names it takes (none listed: any name, one the spec gives
  // something else, such as a tap a read names); an absent optional name
  // is choices[0].
  std::span<const std::string_view> choices{};
  // An absent optional number's or flag's value (a flag: nonzero is true).
  double fallback = 0.0;
};
// NOLINTEND(readability-redundant-member-init)

// A component instance's parameters, validated against its definition:
// every parameter the definition lists, absent optional ones at their
// defaults. Lookups by a name the definition does not list are a bug
// (base::Check).
class Params {
 public:
  Params() = default;
  // Refused for a parameter the definition does not list, of another type,
  // out of range or not among the choices, or a required one absent.
  static std::expected<Params, std::string> Of(std::span<const ParamSpec> specs,
                                               const spec::ComponentRef& ref);

  std::int64_t Int(std::string_view name) const;
  double Real(std::string_view name) const;
  bool Flag(std::string_view name) const;
  std::string_view Name(std::string_view name) const;
  std::span<const std::int64_t> Ints(std::string_view name) const;
  std::span<const double> Reals(std::string_view name) const;
  // Whether the spec gave it (an optional one may be absent).
  bool Given(std::string_view name) const;

 private:
  const spec::ParamValue& At(std::string_view name) const;
  std::vector<spec::Param> values_;  // sorted by name
  std::vector<std::string> given_;
};

// --------------------------------------------------------------- instances

// Where in a stage a component sits: besides the embedding, the layers and
// the heads, a side input's source (spec.h SideInput: a table the layers
// read beside the stream) and the stream's mixing (spec.h ResidualStream:
// the hyper-connection streams made from the embedding).
enum class Site : std::uint8_t { kEmbedding, kLayer, kFinalNorm, kOutput, kSide, kMixing };

// What a component reads of its stage besides its own parameters.
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct StageFacts {
  std::uint64_t width = 0;          // the residual stream's
  std::uint32_t context = 0;        // the trained context (a rotation's original context)
  std::optional<double> softcap{};  // the heads' final logit softcap (the output's)
  std::uint32_t streams = 1;        // the residual's streams (hyper-connections: several)
  // The folds the stage's tensors carry (spec.h Stage::folds, its own
  // artifact's): a component whose arithmetic assumes one refuses a stage
  // without it. A binding to another stage's tensor carries that stage's
  // (spec.h HoldingStage).
  std::span<const std::string> folds{};
};
// NOLINTEND(readability-redundant-member-init)

// An instance's position-independent facts for its shape parameters
// (ComponentDef::shape_geometry), in the component's own encoding.
using ShapeGeometry = std::array<std::uint64_t, 8>;

// One component of a stage, ready to use: its definition, validated
// parameters and place. `index` is its ordinal in the stage (OrdinalOf in
// step.h): what ir::WeightRef::component and a node's component name.
struct Instance {
  const ComponentDef* def = nullptr;
  const spec::ComponentRef* ref = nullptr;
  Params params;
  StageFacts stage;
  Site site = Site::kLayer;
  std::uint32_t layer = 0;  // kLayer's; 0 elsewhere
  std::uint16_t index = 0;
};

// ------------------------------------------------------------------ weights

// A value a component derives at run time from a role's stored one when an
// instance's flag asks (a zero-centered norm's 1 + w, a logarithmic decay's
// -exp(A)): the flag, and the fold (spec.h's catalog) by which an importer
// stores the derived value instead, in F32 (D-108 as amended); a stage that
// carries the fold leaves the flag unset. Empty: the role derives nothing.
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct DerivedValue {
  std::string_view flag{};
  std::string_view fold{};
};

// How the importer brings a role's checkpoint tensor into the form its
// component reads, declared with the role so the importer applies it by
// role, never by architecture or name (D-108, D-113; import/normalize.h,
// import/expert_relayout.h). The checkpoint conventions themselves are the
// mapping's; these are what the component's contract makes of them.
// kGateUp: a table already stacked, a gate's rows then its up's (each
// expert's, the role's own convention).
enum class ExpertProjection : std::uint8_t { kNone, kGate, kUp, kDown, kGateUp };
enum class HeadAxis : std::uint8_t { kNone, kRows, kColumns };
struct ImportTransform {
  // A routed-expert table's projection. A gate's table relaid out with its
  // MoE's up of the same format is stacked into `stacked`, a role of the
  // same component.
  ExpertProjection expert = ExpertProjection::kNone;
  std::string_view stacked{};
  // A source of rank `squeeze_rank`, one more than the role's, drops its
  // first axis of extent 1 among `squeeze_axes` (a bit an axis): the same
  // bytes. A non-dense or several-part source only when that axis is not
  // the first (blocks run along it).
  std::uint8_t squeeze_rank = 0;
  std::uint8_t squeeze_axes = 0;
  // A dense rank-2 source flattened into a 1-D vector of the same bytes
  // (e.g. GGUF's grouped ssm_norm.weight [d_inner/groups, groups] -> [d_inner]).
  bool flatten_1d = false;
  // A dense source of rank > 2 with unit axes past dim 0 compacted into its
  // non-unit axes (e.g. LiLiCorr's 5D [1, 1, 7, 1, H] -> [H, 7] in ggml order),
  // same bytes.
  bool squeeze_unit_axes = false;
  // A row-gathered lookup table: a block-scaled table a device kernel reads
  // row-interleaved is relaid out so (import/expert_relayout.h
  // RelayoutRowTable).
  bool row_table = false;
  // The head permutation that realizes the role's ordering_fold from the
  // source's key-grouped order (the component's HeadOrdering gives the
  // geometry): along `head_axis`, in units of one head's width
  // (`head_width`) or of one element, after `leading_key_heads` blocks of
  // key heads that stay in place (a fused q and k before the values).
  HeadAxis head_axis = HeadAxis::kNone;
  bool head_width = false;
  std::uint8_t leading_key_heads = 0;
  // A merged per-head table (MLA's kv_b: each head's `nope` K rows then its
  // V rows, one latent-wide row each) stored dense is split at import into
  // the roles `split_k` (each head's K block transposed, latent by nope: the
  // pre-transposed operand the absorbed form reads) and `split_v` (each
  // head's V rows, the same bytes): import/kv_b_split.h. A role in a
  // quantized encoding stays merged.
  std::string_view split_k{}, split_v{};
};

struct WeightRole {
  std::string_view name{};
  // The encodings it accepts. Empty: any valid format the format layer
  // describes (a product's or a lookup's operand reads any of them through
  // its decoder).
  std::span<const format::Encoding> encodings{};
  // A per-channel parameter the component reads as F32 only, through a
  // widening convert of a narrower stored copy every step (defs.h NormScale
  // and F32Parameters: norm scales, gates' biases and decays, conv taps): the
  // importer widens a whole BF16 or F16 plain copy exactly to F32 instead
  // (import/parameter_folds.h WidenUndeclaredParameters, at most 1 MiB as
  // F32), so no step converts it. A tensor the import reshapes, permutes or
  // folds otherwise (HF conv taps, GDN's tiled heads) still converts per step. Lossless and small:
  // not a bulk weight's widening (D-108). NV4P-GLIM: Muse Glimmer 30B NVFP4 paid 209 such converts
  // a decode step.
  bool f32_read = false;
  // A table read by rows on demand (D-035): never resident whole; before a
  // step the engine reads the rows its lookup names into row slots, which
  // the step's lookup then reads (engine/ple_rows.h: Qwen3.8's n-gram
  // table). Its lookup's indices are a step input the engine computes.
  bool rows_on_demand = false;
  DerivedValue derived{};
  // A small per-channel parameter (a bias, sinks, rotary frequencies) that
  // the importer may widen to F32 when stored in an encoding the role does
  // not declare (import/parameter_folds.h WidenUndeclaredParameters). Bulk
  // weights and kernels never carry it, whatever their encodings.
  bool small_parameter = false;
  // A stored ordering convention governing every encoded part of this role.
  std::string_view ordering_fold{};
  ImportTransform import_transform{};
  // A read-only table read by rows (GetRows) that another stage of a
  // composition may hold (spec::WeightBinding::stage): a decision head's
  // read of its backbone's output-head rows. Only such a role binds a
  // borrowed tensor in a typed stage (components/spatial.h WithBorrowed).
  bool borrowable = false;
};

// The geometry of a component's head-ordering fold (WeightRole::
// ordering_fold, realized by ImportTransform's head permutation): the
// parameters that give its key and value head counts and one head's width.
struct HeadOrdering {
  std::string_view fold{};
  std::string_view keys{}, values{}, width{};
  // The component also runs the source's key-grouped order (the fold
  // absent): an import some of whose ordered parts no lossless head
  // permutation covers (EXL3's trellis, block-scaled codes whose blocks
  // straddle heads) keeps every part of the stage in source order and records
  // no fold (import/normalize.cc OrderHeads).
  bool source_order_runs = false;
};
// NOLINTEND(readability-redundant-member-init)

// A role in use for an instance and the logical shape its parameters
// imply; an extent of 0 is free (a vocabulary the parameters do not name).
struct RoleShape {
  std::uint16_t role = 0;  // index into the definition's roles
  std::array<std::uint64_t, format::kMaxDims> ne{1, 1, 1, 1};
  std::uint8_t rank = 1;
};

// -------------------------------------------------------- batching, splits

enum class SplitKind : std::uint8_t { kNone, kHeads, kColumns, kRows, kExperts, kWholeLayer };
std::string_view SplitKindName(SplitKind kind);

// A weight role or a state tensor (its index in the instance's contract)
// split along logical dim `dim` into equal parts, part r on the group's
// r-th device. A role or tensor a split does not list is whole on every
// device of the group.
struct RoleSplit {
  std::uint16_t role = 0;
  std::uint8_t dim = 0;
  std::uint8_t stacked = 1;
  // A replicated weight (dim 0xff) may still supply rank-local views along
  // this axis when only some of its consumers need the whole tensor.
  std::uint8_t view_dim = 0xFF;
};
struct StateSplit {
  std::uint16_t tensor = 0;
  std::uint8_t dim = 0;
};

// What a split's traffic depends on: the instance, its roles' bound shapes
// (by role; a role not in use has rank 0), and the step.
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct SplitStep {
  const Instance* instance = nullptr;
  std::span<const format::Shape> weights{};
  std::uint32_t rows = 0;     // the step's rows
  std::uint32_t outputs = 0;  // the head's rows
  std::uint32_t ways = 1;
  bool greedy = false;
};

// A way to split an instance across a group of `ways` devices, as data: the
// roles and state tensors it splits and along which dims (the planner's
// partitioner propagates the split through the fragment's ops and inserts
// the collectives, planner/partition.h), the collective that joins the
// parts (a partial sum's all-reduce, a column split's gather), the units
// `ways` must divide (whole KV heads; null: only the split roles' shapes
// and encodings bound it), and the bytes of the tensor that collective
// joins per step (the planner models what each link carries from it).
struct SplitOption {
  SplitKind kind = SplitKind::kNone;
  ir::Op collective = ir::Op::kAllReduce;
  std::uint32_t (*units)(const Instance& instance) = nullptr;
  std::uint64_t (*bytes_per_step)(const SplitStep& step) = nullptr;
  std::span<const RoleSplit> weights{};
  std::span<const StateSplit> state{};
  // Extra gathers needed to redistribute grouped inputs and outputs.
  std::array<std::uint64_t, 2> (*gather_bytes)(const SplitStep&) = nullptr;
};
// NOLINTEND(readability-redundant-member-init)

// ---------------------------------------------------------------- fragments

// What `emit` is given: the builder (its component already set, nodes
// joined; a fragment leaves it joined), the instance, the step's shared
// inputs, the stream it reads, its weight leaves by role and its state
// leaves by segment and contract tensor. `stream_needed` is false when nothing
// reads its output stream (a state-only step's last layer): a stateful
// component then emits only its state writes, a stateless one nothing.
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct Fragment {
  ir::Builder& b;
  const Instance& instance;
  StepContext& step;
  ir::TensorId stream{};
  // A role's weight leaf, made on first use (a role not in use is a bug).
  std::function<ir::TensorId(std::uint16_t role)> weight;
  // state[segment * tensors + tensor]
  std::span<const ir::TensorId> state{};
  std::size_t state_tensors = 0;
  bool stream_needed = true;
  // The step's head reads only its output rows (step.OutputRows()) of what
  // follows: `narrow` asks the stage's last component that mixes rows (its
  // ComponentDef::narrows) to return only those rows of its output stream,
  // gathered after the last of its own ops that mixes rows; `narrowed`
  // tells each component after it that its input stream holds only those
  // rows (the head then gathers none).
  bool narrow = false;
  bool narrowed = false;
  // When true (e.g. a per-row post-final-norm tap for an MTP drafter), a
  // final norm must keep every row and never gather down to output rows.
  bool keep_rows = false;
  bool spatial_layout = false;
  // A spatial fragment's images (SpatialShape::images): its stream's rows
  // are that many images' rows, image after image. Row-local arithmetic
  // ignores it; a stateless attention attends within each image.
  std::uint64_t spatial_images = 1;
  // An output head's rows past which no greedy choice reads: its
  // tokenizer's vocabulary where the head is wider (RE-050;
  // StepOptions::vocabulary), so a padding row never wins; 0: every row.
  std::uint64_t vocabulary = 0;
  // A stage of several streams (spec.h ResidualStream, hyper-connections):
  // the streams F32 [width, streams, rows] as this component finds them.
  // A block between a mix and its combine reads `stream` (the mix's
  // single stream) and returns its output there; the mix (hc.pre) reads
  // the streams, a combine (hc.post) or a side input's consumer writes
  // them (FragmentOut::residual). Invalid in a stage of one stream.
  ir::TensorId residual{};
  // The latest carry a component of its layer handed on (FragmentOut::
  // carry): a hyper-connection mix's normalized streams, which the
  // combine after its block reads; a Sinkhorn mix's post weights, with its
  // streams' combination as `carry2`.
  ir::TensorId carry{};
  ir::TensorId carry2{};
  // Shifted Sinkhorn hyper-connections (DeepSeek-V4.1): each sublayer
  // collapses residual streams with the *previous* sublayer's `pre_mix`
  // (init `[1, 0, ..., 0]`) and hands its newly computed `pre_mix` forward.
  ir::TensorId pre_mix{};
  // Per-row image token mask (1 = vision/image token, 0 = text token), used
  // by modality-aware routing (e.g. DeepSeek-V4.1 `router_bias_vl`) without
  // aliasing `carry` (which carries `hc.mix` post weights to `hc.combine`).
  ir::TensorId image_mask{};
  // Cross-layer CSA2 top-K index sharing: producer layers publish their
  // selected cell IDs (`I32 [top, rows]`); consumer layers with
  // `index_source_layer != self` read them directly.
  std::function<void(std::int32_t layer, std::size_t segment, ir::TensorId ids)>
      publish_index_ids{};
  std::function<ir::TensorId(std::int32_t layer, std::size_t segment)> shared_index_ids{};
  // Additive [blocks, rows] block mask shared by later independent indexers.
  std::function<void(std::int32_t, std::size_t, ir::TensorId)> publish_candidates{};
  std::function<ir::TensorId(std::int32_t, std::size_t)> shared_candidates{};
  // The stage's side inputs by name (made after the embedding, in name
  // order); invalid for a name the stage has not.
  std::function<ir::TensorId(std::string_view name)> side{};
  // Whether a later component of its layer runs (to read a carry it makes:
  // a state-only step's last layer runs no combine after its block).
  bool carry_needed = true;

  ir::TensorId Weight(std::uint16_t role) const { return weight(role); }
  ir::TensorId State(std::size_t segment, std::size_t tensor) const {
    return state[(segment * state_tensors) + tensor];
  }
  ir::TensorId Side(std::string_view name) const { return side ? side(name) : ir::TensorId{}; }
};

struct FragmentOut {
  ir::TensorId stream{};  // the output stream (the input when unchanged)
  // An output head's results: its logits, each row's token when greedy, and
  // a drafter's next feature (F32 [feature width, outputs], its rows
  // projected back to its target's width, or its streams before the
  // head's mix: an MTP drafter's).
  ir::TensorId logits{};
  ir::TensorId greedy{};
  // With the step sampled (StepContext::sampled): each output row's device
  // sampler record, I32 [kSampleRecordWords, outputs] (StepGraph::sampled).
  ir::TensorId sampled{};
  ir::TensorId features{};
  // A block drafter's per-row confidence in its proposals (F32 [1,
  // outputs], a Markov head's confidence projection): host output only.
  ir::TensorId confidence{};
  // The streams it wrote (a stage of several streams; invalid: unchanged).
  ir::TensorId residual{};
  // What the next component of its layer reads (Fragment::carry, carry2).
  ir::TensorId carry{};
  ir::TensorId carry2{};
  ir::TensorId pre_mix{};
  // It gathered the step's output rows itself (a final norm that mixes the
  // streams after gathering them): what follows reads only those rows.
  bool narrowed = false;
};
// NOLINTEND(readability-redundant-member-init)

// ---------------------------------------------------------------- reference

// One segment of a reference call, in row order.
struct RefSegment {
  std::uint32_t rows = 0;
  std::uint32_t past = 0;
  std::uint32_t read_cells = 0;  // the cells its attention reads (before the capacity cap)
  std::uint32_t outputs = 0;     // its last `outputs` rows are the head's
};

// A reference call's host buffers. Values are in logical order, ne[0]
// innermost. `stream` is [width, rows] in and out (an embedding's out
// only); `features` [feature width, rows] the feature a drafter's
// embedding reads; an output head writes `logits` [vocab, outputs], when
// `greedy` `tokens_out`, a drafter's head `features_out` [feature
// width, outputs] and a block drafter's confidence head `confidence_out`
// [1, outputs] (FragmentOut::confidence, never its features). Weights are decoded to F32 by role
// (empty where not in use), with their shapes. State is per segment and contract tensor: every
// cell's values, `state_cells[tensor]` cells, read and written in the
// contract's encoding (each value stored rounded to it).
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct RefIO {
  const Instance* instance = nullptr;
  std::vector<RefSegment> segments{};
  std::vector<std::int32_t> tokens{};  // [rows], an embedding's
  std::vector<double> stream{};
  // A stage of several streams: the streams [width, streams, rows] in and
  // out, the carry in and out (Fragment::carry), and the side input a
  // consumer reads ([its width, rows]) or a source's table rows (its
  // lookup's indices, as the step's input holds them).
  std::vector<double> residual{};
  std::vector<double> carry{};
  std::vector<double> carry2{};
  std::vector<double> pre_mix{};
  std::vector<double> image_mask{};
  // Optional cross-layer CSA2 top-K index sharing for CPU reference runs:
  // producer publishes selected cell IDs [row][idx]; consumer retrieves them.
  std::function<void(std::int32_t layer, std::size_t segment,
                     const std::vector<std::vector<std::int32_t>>& ids)>
      publish_index_ids{};
  std::function<const std::vector<std::vector<std::int32_t>>*(std::int32_t layer,
                                                              std::size_t segment)>
      shared_index_ids{};
  using Candidates = std::vector<std::vector<std::uint8_t>>;
  std::function<void(std::int32_t, std::size_t, const Candidates&)> publish_candidates{};
  std::function<const Candidates*(std::int32_t, std::size_t)> shared_candidates{};
  std::vector<double> side{};
  std::vector<std::int64_t> side_rows{};
  // A side input of integers (a token-hash side input's expert ids,
  // [used, rows]), which a consumer reads instead of `side`.
  std::vector<std::int64_t> side_ids{};
  std::vector<double> features{};
  std::vector<std::vector<float>> weights{};
  std::vector<format::Shape> weight_shapes{};
  std::vector<std::vector<std::vector<double>>> state{};  // [segment][tensor]
  std::vector<std::uint64_t> state_cells{};               // by tensor
  // Reference-only complete row encoding, supplied by the CPU reference
  // codec. Components do not link kernel libraries. Synchronous, no retained
  // spans; required for blocked state (never silently rounds each scalar).
  std::expected<void, std::string> (*store_row)(format::Encoding, std::span<const double>,
                                                std::span<double>) = nullptr;
  bool greedy = false;
  // The caller's effective greedy-pick policy for this call. A native
  // verify/draft head ignores NaNs; an ordinary host pick keeps column zero
  // when it is NaN. This is arithmetic policy, independent of dispatch.
  ir::ArgmaxNan greedy_nan = ir::ArgmaxNan::kFirstColumn;
  std::vector<double> logits{};
  std::vector<std::int32_t> tokens_out{};
  std::vector<double> features_out{};
  std::vector<double> confidence_out{};

  std::uint32_t rows() const {
    std::uint32_t n = 0;
    for (const RefSegment& s : segments) n += s.rows;
    return n;
  }
};
// NOLINTEND(readability-redundant-member-init)

// A stored weight as load-time admission reads it from an artifact
// (runtime/component_admission.h CheckStoredTables): its role, its stored
// format, its bytes and their offset in their shard file, and a bounded
// reader streaming them in order (each call a window of them at its offset
// from their start: whole entries of an encoding whose size divides 4,096
// when the offset is a multiple of that size).
using StoredBytes =
    std::function<std::expected<void, std::string>(std::uint64_t, std::span<const std::byte>)>;
struct StoredWeight {
  std::uint16_t role = 0;
  const format::TensorFormat* format = nullptr;
  std::uint64_t bytes = 0;
  std::uint64_t file_offset = 0;
  std::function<std::expected<void, std::string>(const StoredBytes&)> read;
};

// --------------------------------------------------------------- definition

// A mask a component reads (ComponentDef::masks): over the cells of its
// state tensor `tensor`, causal within `window` (0: every earlier cell), or
// `ahead`: every later row of the step's own seen too (ir::MaskKind::kAhead,
// a block drafter's).
struct MaskUse {
  std::uint16_t tensor = 0;
  std::uint32_t window = 0;
  bool ahead = false;
  bool chunked = false;
  // An enabled indexer mask policy supplies this mask through selection
  // instead of the framework's causal mask.
  bool indexer_selected = false;
  // Widest real plane over these cells (the selection's F32 masks too).
  std::uint8_t plane_bytes = 2;
  // The attention concatenates this mask with the preceding bank's.
  bool join_previous = false;
  // Unoptimized selection's additional plane; 0 when none. Rounded selected
  // masks replace it, as declared by the same component's lowering option.
  std::uint8_t selection_bytes = 0;
  // Rounded selection fuses away the score plane only through this width.
  std::uint32_t rounded_fusion_limit = UINT32_MAX;
  std::uint32_t selection_above = 0;  // selection exists only above these read cells
};

// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct ComponentDef {
  std::string_view kind{};  // "attention.dense"
  std::uint16_t version = 1;
  // Each output row from its own input row alone (no attention or
  // recurrence) and no state: what follows a narrowing (Fragment::narrow)
  // may run at the output rows.
  bool row_local = false;
  // It gathers its output stream's output rows when asked (Fragment::narrow).
  bool narrows = false;
  // It makes a side input (a spec SideInput's source, Site::kSide): its
  // output stream is the side input, [its width, rows].
  bool side_source = false;
  // A side source that reads the embedding's output stream (Fragment::
  // stream; per-layer inputs project it), not only the tokens.
  bool side_reads_stream = false;
  // Its side rows map a media row (an injected encoder row, its history key
  // a media key below -1): a media prompt may inject rows into its stage
  // (slice P4b; per-layer inputs read the pad token's row there).
  bool side_media_rows = false;
  // Its side rows are the caller's alone (SegmentWork::side or StepRequest::
  // side_rows): the token history does not determine them (embedding.sum's
  // codes beyond the first codebook, its text rows), so a step without them
  // is refused and a stage reading them reuses no prefix by its tokens.
  bool side_caller = false;
  // It makes a stage's several streams from the embedding's output (a spec
  // ResidualStream's mixing, Site::kMixing): FragmentOut::residual.
  bool mixing = false;
  // The side input an instance reads (a layer component's), by name; null
  // or empty: none.
  std::string_view (*side_input)(const Instance& instance) = nullptr;
  std::span<const ParamSpec> params{};
  std::span<const WeightRole> roles{};
  // Its head-ordering fold's geometry; an empty fold: none.
  HeadOrdering head_ordering{};
  std::span<const NumericalSite> numerical{};
  // The roles an instance uses and their shapes, or why its parameters do
  // not make a valid instance (heads not a multiple of the KV heads).
  std::expected<std::vector<RoleShape>, std::string> (*shapes)(const Instance& instance) = nullptr;
  // Its per-request state; null: none.
  model::StateContract (*state)(const Instance& instance) = nullptr;
  // Upper bound on tensors returned by state(), for import preflight accounting.
  std::uint16_t max_state_tensors = 0;
  // The limits it places on a step's joins; null: none of its own.
  model::Batching (*batching)(const Instance& instance) = nullptr;
  std::span<const SplitOption> splits{};
  // NOLINTEND(readability-redundant-member-init)
  // Masks it reads: made once per step and segment before the first layer
  // (StepContext::Mask).
  std::vector<MaskUse> (*masks)(const Instance& instance) = nullptr;
  // Its masks have exactly each segment's rows (ir::MaskParams::exact_rows)
  // rather than rows padded to kMaskRowAlign: the attention reads masks of
  // the query's rows, as GGML's flash attention at the pin and llmp's QSA
  // kernels do (Qwen3.8's QSA, whose builder makes them so).
  bool exact_masks = false;
  // An output head: whether an instance reads only the step's output rows;
  // null: it does. A head of every row (a drafter's) has none to narrow to.
  bool (*gathers)(const Instance& instance) = nullptr;
  // Definition-owned spatial construction and operand contracts. Stream-only
  // components leave this null; the spatial builder has no kind-name fallback.
  const SpatialOps* spatial = nullptr;
  std::expected<FragmentOut, std::string> (*emit)(Fragment& fragment) = nullptr;
  std::expected<void, std::string> (*reference)(RefIO& io) = nullptr;
  // A side input's source (side_source): the rows of its table the step
  // row at `position` reads (InputKind::kSideRows: `side_count` of them),
  // from the token history through that position, which the engine
  // computes before the step; refused for a position past the history.
  std::expected<void, std::string> (*side_rows)(const Instance& instance,
                                                std::span<const std::int32_t> history,
                                                std::uint32_t position,
                                                std::span<std::int32_t> out) = nullptr;
  std::uint64_t (*side_count)(const Instance& instance) = nullptr;
  // A side source's own check of a step's side row IDs (the engine's, before
  // anything is staged; engine StepSource::CheckSideRows); null: every ID
  // must be nonnegative (a table row).
  std::expected<void, std::string> (*side_check)(const Instance& instance,
                                                 std::span<const std::int32_t> ids) = nullptr;
  // State that rolls back by commit (model::Rollback::kCommit): a verify
  // step's fragment saves its rows' values (StepContext::Save) instead of
  // writing that state, and this, given those saves of each owner's kept
  // rows (StepContext::Saved), writes the state the kept rows alone would
  // have left (BuildCommit). Null: none.
  std::expected<void, std::string> (*commit)(Fragment& fragment) = nullptr;
  // Maximum saved roots per instance and owner, checked before Save grows
  // its metadata. Startup can pay lowering descriptors without building a graph.
  std::uint32_t max_commit_saves = 0;
  // A drafter's injection (a block drafter's, DSpark's): what its target's
  // steps compute into its state, run in its target's step after the
  // target's own (BuildStep's injection pass) over each segment's last rows
  // (as many as its rings hold). The drafter's embedding's reads the taps
  // `inject_reads` names (Fragment::side, each the tap's value for every
  // row of the target's step: a layer's streams' mean, its output or its
  // streams) and returns the injected rows' input (FragmentOut::stream, the
  // segments' rows joined); each of its layers' components that has one
  // reads that (Fragment::stream) and writes its state there, state its
  // target writes (StateTensorContract::target_writes) that needs no tap of
  // its name. Null: none.
  std::expected<FragmentOut, std::string> (*inject)(Fragment& fragment) = nullptr;
  std::vector<std::string> (*inject_reads)(const Instance& instance) = nullptr;
  // Baked graph dimensions that depend on positions, appended to the
  // step source's cache key for each segment. Null: positions affect only
  // input data. Uses the same geometry helpers as the fragment. Annotated
  // facts include their first actual change coordinate; unannotated words
  // deliberately leave specialization-query coverage Unknown. It reads only
  // the instance's ShapeGeometry (shape_geometry, taken once when a step
  // source is built), never its params: a decode step keys every shaped
  // instance for every segment, and re-reading the string-keyed params there
  // measured 1.15 ms of host time a 4-request Llama 3.3 70B step on the
  // GB10 (StepGap, docs/experiments/m35-stepgap).
  void (*shape_parameters)(const ShapeGeometry& geometry, std::uint32_t rows, std::uint32_t past,
                           std::uint32_t read_align, model::ShapeParameterSink& out) = nullptr;
  // The position-independent facts shape_parameters reads. Required with it.
  ShapeGeometry (*shape_geometry)(const Instance& instance) = nullptr;
  // Explicit immutable provider promise: annotated intervals cover every
  // position-dependent key word, including changes in emitted cardinality.
  // New/older emitters default Unknown even when they emit no words here.
  bool shape_parameter_intervals = false;
  // Admits requested step options (e.g. rounded_indexer) for this component
  // instance, checking its own mathematical/feature geometry.
  std::expected<void, std::string> (*admit_options)(const Instance& instance,
                                                    const StepOptions& options) = nullptr;
  // The rows of each segment an injection writes: its last min(rows, this).
  std::uint32_t (*inject_rows)(const Instance& instance) = nullptr;
  // Checks a stored weight whose values the instance's arithmetic indexes by
  // (a token-hash table's expert ids), once, when a stored artifact is
  // admitted and before any step reads it: its stored form, bytes and every
  // value. Null: none (its shapes and formats are checked as every role's).
  std::expected<void, std::string> (*check_stored)(const Instance& instance,
                                                   const StoredWeight& weight) = nullptr;
  // A row-local kind's instance that reads other rows after all (one
  // wrapped in conv.dynamic, whose taps read a block's earlier rows): what
  // follows a narrowing may not run at the output rows. Null: none does.
  bool (*mixes_rows)(const Instance& instance) = nullptr;
};

// Whether an instance's output rows come from its own input rows alone
// (ComponentDef::row_local, unless its mixes_rows says otherwise).
inline bool RowLocal(const Instance& instance) {
  return instance.def->row_local &&
         (instance.def->mixes_rows == nullptr || !instance.def->mixes_rows(instance));
}

// The compiled catalog, in kind order, and a lookup.
std::span<const ComponentDef* const> Catalog();
const ComponentDef* Find(std::string_view kind, std::uint16_t version);

// A definition's role index by name, if it has one.
std::optional<std::uint16_t> RoleIndex(const ComponentDef& def, std::string_view name);

// The import transform of a component's role (by kind, version and role
// name), or null for an unknown component or role.
const ImportTransform* ImportTransformOf(std::string_view kind, std::uint16_t version,
                                         std::string_view role);

}  // namespace llmp::components

#endif  // LLMP_COMPONENTS_COMPONENT_H_
