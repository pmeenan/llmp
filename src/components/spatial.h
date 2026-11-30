// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_COMPONENTS_SPATIAL_H_
#define LLMP_COMPONENTS_SPATIAL_H_

#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "components/step.h"
#include "spec/graph_links.h"

namespace llmp::components {

// The distinct owners one typed graph holds (its owner IDs' range): a
// batched stage's requests, an image's guidance branches.
inline constexpr std::size_t kMaxSpatialOwners = 16;

// Logical order WHCN, width innermost. No token rows, past or KV semantics.
struct SpatialShape {
  std::uint64_t width = 0, height = 0, channels = 0, images = 1;
  bool operator==(const SpatialShape&) const = default;
};
struct SpatialOperand {
  SpatialShape shape;
  format::Encoding encoding = format::Encoding::kF32;
  bool operator==(const SpatialOperand&) const = default;
};
// Representable dense/reference storage only, not an execution admission cap.
// Actual graph/reference construction and device liveness are paid separately.
std::optional<std::uint64_t> SpatialElements(SpatialShape shape);

struct SpatialOwner {
  std::uint8_t owner = 0;
  SpatialShape shape;
};
struct SpatialInput {
  std::uint8_t owner = 0;
  std::uint16_t slot = 0;
  SpatialShape shape;
  format::Encoding encoding = format::Encoding::kF32;
};
struct SpatialValue {
  ir::TensorId tensor;
  SpatialShape shape;
};
// Value zero is this owner's input; component i produces value i+1.
// Every edge points backward within the same owner. An absent link table
// preserves the serial chain. Source composition retains this table.
using SpatialLink = spec::GraphLink;
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct SpatialBuildOptions {
  std::span<const SpatialLink> links{};
  // Host reference copies are optional; real source/graph metadata is always paid.
  // False does not authorize a reference executor to allocate any buffers.
  bool reference_buffers = true;
  format::Encoding input_encoding = format::Encoding::kF32;
  // Empty retains the last value. Otherwise distinct produced value IDs, in
  // output-port order, repeated for each owner. Zero (the input) is not an export.
  std::span<const std::uint16_t> exports{};
  // Sorted (owner,slot), slots0..N-1 per owner, after its primary F32 input.
  std::span<const SpatialInput> inputs{};
  // The graph's layout round trips removed (ir/layout.h SinkLayouts): what
  // a planning policy enabling layout_sinking asks of the builder.
  bool sink_layouts = false;
  // Pipeline stage owning this graph's weights (standalone graphs use zero).
  std::uint16_t stage = 0;
  // Each owner's primary input arrives as a token stage's rows, F32
  // [channels, rows] with a row's channels contiguous (engine::HiddenPort, engine/model_runner.h:
  // a hidden export's port), its owner shape {1, rows, channels, 1}: the
  // graph's input root is that layout and is transposed into the channel
  // layout before the first component.
  bool token_rows = false;
  // Read-only weights another stage of the composition holds (spec::
  // WeightBinding::stage; a decision head's read of its backbone's output
  // head rows): each stage name a binding may name, the composition's index
  // of that stage (the weight leaves' WeightRef::stage) and its artifact's
  // tensors. A binding to a stage not listed is refused, as is every
  // borrowed binding when this is empty.
  struct Borrowed {
    std::string_view stage{};
    std::uint16_t index = 0;
    std::span<const BoundTensor> tensors{};
  };
  std::span<const Borrowed> borrowed{};
};
struct SpatialFragment {
  ir::Builder& builder;
  const Instance& instance;
  ir::TensorId input;
  SpatialShape shape;
  std::span<const ir::TensorId> weights;
  std::optional<SpatialValue> auxiliary{};
  std::optional<SpatialValue> carry{};
};
// Reference/control only. Decoded weights and complete output storage belong
// to the caller's admitted reference allowance, never resident widened weights.
struct SpatialRefIO {
  const Instance& instance;
  SpatialShape shape;
  std::span<const double> input;
  std::span<const float> kernel{};
  std::span<const float> bias{};
  std::vector<double> output{};
  std::span<const double> auxiliary{};
  std::optional<SpatialShape> auxiliary_shape{};
  std::span<const double> carry{};
  std::optional<SpatialShape> carry_shape{};
  std::span<const std::span<const float>> weights{};
};
// NOLINTEND(readability-redundant-member-init)
struct SpatialOps {
  std::expected<SpatialShape, std::string> (*infer_shape)(const Instance&, SpatialShape,
                                                          std::optional<SpatialShape>) = nullptr;
  std::expected<SpatialShape, std::string> infer(const Instance& instance, SpatialShape shape,
                                                 std::optional<SpatialShape> auxiliary = {}) const {
    return infer_shape(instance, shape, auxiliary);
  }
  std::expected<SpatialValue, std::string> (*emit)(SpatialFragment&) = nullptr;
  std::expected<void, std::string> (*reference)(SpatialRefIO&) = nullptr;
  // Includes all emitted descriptors and primitive-decomposition temporaries.
  std::uint16_t max_nodes = 1;
  std::uint64_t (*temporary_values)(const Instance&, SpatialShape) = nullptr;
  std::uint64_t (*temporary_values_aux)(const Instance&, SpatialShape,
                                        std::optional<SpatialShape>) = nullptr;
  format::Encoding input_encoding = format::Encoding::kF32;
  format::Encoding auxiliary_encoding = format::Encoding::kF32;
  bool needs_carry = false;
  bool optional_carry = false;
  // Null means the carry has the input geometry. Attention supplies a mask shape.
  SpatialShape (*carry_shape)(SpatialShape) = nullptr;
  // Allocation-free metadata preflight for a definition with optional state.
  // The instantiated state contract is checked again before graph construction.
  bool (*stateless_ref)(const spec::ComponentRef&) = nullptr;
  // A third operand of its own geometry (a decision head's per-request
  // index or mask beside its two streams): when set, the carry's shape is
  // not tied to the input's (carry_shape is unused) and this rule infers
  // the output from all three; the carry is then `carry_encoding` (F32 or
  // I32). Null: the carry, if any, is F32 of carry_shape's geometry.
  std::expected<SpatialShape, std::string> (*infer_three)(const Instance&, SpatialShape,
                                                          std::optional<SpatialShape>,
                                                          std::optional<SpatialShape>) = nullptr;
  format::Encoding carry_encoding = format::Encoding::kF32;
  // Optional per-ref / per-instance node bound overrides when a parameter mode
  // (e.g. block-diagonal masks) needs more nodes than the default mode.
  std::uint16_t (*max_nodes_ref)(const spec::ComponentRef&) = nullptr;
  std::uint16_t (*max_nodes_instance)(const Instance&) = nullptr;
};

// Paid before copies/graph construction. The callbacks retain their actual
// allowance owner. This synchronous compiler never submits device work.
struct SpatialPayment {
  std::function<bool(std::uint64_t)> charge;
  std::function<void(std::uint64_t)> release;
};
class SpatialGraph {
 public:
  ~SpatialGraph() = default;
  SpatialGraph(SpatialGraph&&) noexcept = default;
  SpatialGraph& operator=(SpatialGraph&&) = delete;
  SpatialGraph(const SpatialGraph&) = delete;
  SpatialGraph& operator=(const SpatialGraph&) = delete;
  const ir::Graph& graph() const { return graph_; }
  std::span<const StepWeight> weights() const { return weights_; }
  std::span<const SpatialOwner> inputs() const { return inputs_; }
  // Owner-major, then requested export order; multiple ports may share an owner.
  std::span<const SpatialOwner> outputs() const { return outputs_; }
  // Source-owned domain/version and complete input/output WHCN owner order.
  std::span<const std::uint64_t> parameters() const { return parameters_; }
  // The compiler's metadata payment while it built the graph, and what of it
  // the graph keeps paying for its life (its own nodes, tensors and lists).
  std::uint64_t metadata_bytes() const { return metadata_bytes_; }
  std::uint64_t retained_bytes() const { return retained_bytes_; }
  std::uint64_t reference_bytes() const { return reference_bytes_; }

 private:
  friend std::expected<SpatialGraph, std::string> BuildSpatialStep(
      const spec::ModelSpec& spec, std::span<const std::span<const BoundTensor>> tensors,
      std::span<const SpatialOwner> owners, SpatialPayment payment, SpatialBuildOptions options);
  SpatialGraph(std::shared_ptr<const void> payment, ir::Graph graph,
               std::vector<StepWeight> weights, std::vector<SpatialOwner> inputs,
               std::vector<SpatialOwner> outputs, std::vector<std::uint64_t> parameters,
               std::uint64_t metadata, std::uint64_t retained, std::uint64_t reference)
      : payment_(std::move(payment)),
        graph_(std::move(graph)),
        weights_(std::move(weights)),
        inputs_(std::move(inputs)),
        outputs_(std::move(outputs)),
        parameters_(std::move(parameters)),
        metadata_bytes_(metadata),
        retained_bytes_(retained),
        reference_bytes_(reference) {}
  // First member: every graph/port/weight copy dies before payment returns.
  std::shared_ptr<const void> payment_;
  ir::Graph graph_;
  std::vector<StepWeight> weights_;
  std::vector<SpatialOwner> inputs_, outputs_;
  std::vector<std::uint64_t> parameters_;
  std::uint64_t metadata_bytes_ = 0, retained_bytes_ = 0, reference_bytes_ = 0;
};

// A typed stage's spec (one stage) and its own tensors with its borrowed
// bindings brought in, as the spatial compiler validates and binds them:
// each binding to a stage of `borrowed` names that stage's tensor under a
// marked name (kBorrowedMark, the stage, '/', the tensor) in a copy of the
// spec and of the own table. Refused for a binding to a stage not listed,
// a tensor its stage lacks, a role that is not WeightRole::borrowable, or
// an own tensor carrying the mark.
inline constexpr char kBorrowedMark = '@';
struct BorrowedView {
  spec::ModelSpec spec;
  std::vector<BoundTensor> tensors;
  bool any = false;  // whether any binding was borrowed
};
std::expected<BorrowedView, std::string> WithBorrowed(
    const spec::ModelSpec& spec, std::span<const BoundTensor> own,
    std::span<const SpatialBuildOptions::Borrowed> borrowed);

std::uint16_t MaxSpatialNodes(const ComponentDef& def);
std::expected<SpatialValue, std::string> EmitSpatialFragment(SpatialFragment& fragment);
std::expected<SpatialShape, std::string> InferSpatialShape(
    const Instance& instance, SpatialShape shape, std::optional<SpatialShape> auxiliary = {});
// Shared shape-only typed edge contract for import preflight and spatial graph
// construction. Carry must be F32 and have the component's declared geometry.
std::expected<SpatialOperand, std::string> InferSpatialOutput(
    const Instance& instance, SpatialOperand input, std::optional<SpatialOperand> auxiliary = {},
    std::optional<SpatialOperand> carry = {});
std::expected<void, std::string> RunSpatialReference(SpatialRefIO& io);

// The shape a stateless spatial stage (`spec`'s first, its links) outputs
// for one owner's primary input of `input` (BuildSpatialStep's inference,
// shape only: no graph, no weights, no payment). Refused for a stage whose
// links read host ports, or exports other than its last value.
std::expected<SpatialShape, std::string> InferSpatialStage(
    const spec::ModelSpec& spec, SpatialShape input,
    format::Encoding input_encoding = format::Encoding::kF32);

// The encoding a stage's primary input takes: the declared input (or
// auxiliary) encoding of the first component reading value zero (I32 for a
// codec's codes, slice P6a-1), F32 when none declares another.
format::Encoding SpatialStageInputEncoding(const spec::ModelSpec& spec);

// A stage whose primary input is codes (lookup.codebook reading value zero):
// I32 [codebooks, frames], every code below `entries` (the least of its
// lookups'). Absent for any other stage. A request edge refuses codes
// outside [0, entries) before they reach the graph (GetRows reads no
// bounds).
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct SpatialCodesInput {
  std::uint64_t codebooks = 0;
  std::uint64_t entries = 0;
  // Each codebook index's bound (the least of its lookups' `entries`), 0
  // where no lookup reads that index: a code there reaches no row read.
  std::vector<std::uint64_t> index_entries{};
};
// NOLINTEND(readability-redundant-member-init)
std::optional<SpatialCodesInput> SpatialStageCodesInput(const spec::ModelSpec& spec);
// The same for the codebook lookups reading typed port `port` (I32
// [codebooks, rows]: the Qwen3-TTS code predictor's frame codes beside its
// tap rows, P6a-2d); nullopt where none reads it or their codebooks differ.
std::optional<SpatialCodesInput> SpatialStagePortCodes(const spec::ModelSpec& spec,
                                                       std::uint16_t port);
// The blocks of the sample.rows components reading typed port `port` as
// their row parameters (I32 [kSampleRowWords, blocks · rows]: the Qwen3-TTS
// code predictor's sampling rows, P6a-2h); nullopt where none reads it, 0
// where they disagree.
std::optional<std::uint64_t> SpatialStageSampleBlocks(const spec::ModelSpec& spec,
                                                      std::uint16_t port);

// One stateless image stage, up to the spec/value-ID component limit and 16 distinct owners.
// Complete checked trajectories/roles are validated before graph emission; branch edges are
// owner-local backward value references. Typed graph ports are graph.inputs()/outputs();
// descriptors retain owner IDs. No family mapping, backend lowering, executor, cache or admission
// is added.
std::expected<SpatialGraph, std::string> BuildSpatialStep(
    const spec::ModelSpec& spec, std::span<const std::span<const BoundTensor>> tensors,
    std::span<const SpatialOwner> owners, SpatialPayment payment, SpatialBuildOptions options = {});

}  // namespace llmp::components
#endif  // LLMP_COMPONENTS_SPATIAL_H_
