// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A step program (docs/engine-components.md, "Execution"; D-107): one
// planned and lowered step of a model, as the engine runs it, whatever
// kernel source implements it. A lowering (GGML's, the image kernels',
// EXL3's, the CPU reference's) makes one from a planned step and the
// addresses it binds; the engine stages its inputs, runs it, captures it
// for replay (D-090) and checks its tensors against the catalog (BP-A1)
// through this interface alone, so the engine names no kernel library.
//
// One virtual call per step at most: Run (or, once a graph is captured,
// the launch's replay), and before it Position for a program that is never
// captured. Everything else is per plan: what the program needs (its
// scratch, its host bytes, its launches), its input and output slots, the
// tensors it touches, binding and recording.
//
// StepLaunch is the backend's launch context: the GGML launch context on
// CUDA, the device runtime's recorded work (RecordingLaunch,
// recording_launch.h) for any backend that records a stream, the fake
// device's in the tests. A program and its launch come from one backend.
//
// Vendor-free: nothing here names a kernel library or a device API.

#ifndef LLMP_KERNELS_COMMON_STEP_PROGRAM_H_
#define LLMP_KERNELS_COMMON_STEP_PROGRAM_H_

#include <algorithm>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/sha256.h"
#include "execution/step_shape.h"
#include "format/encoding.h"
#include "ir/graph.h"
#include "providers/device_execution.h"

namespace llmp::providers {
struct ConditionalRelayParams;
class CollectiveProvider;
}  // namespace llmp::providers
namespace llmp::components {
struct HostInputDef;
}
namespace llmp::execution {
class BoundPlan;
}

#include "kernels/common/execution_resources.h"

namespace llmp::kernels {

class StepLaunch;
class RoutedProgram;

// What fails when queueing, binding or recording: refused with nothing queued
// (the step may be retried or run otherwise), or of unknown effect
// (something was or may have been queued: the job fences it).
enum class StepError : std::uint8_t { kRejected, kUnknown };
struct StepFailure {
  StepError error = StepError::kRejected;
  std::string detail;
};

// What an input slot holds each step, which the engine writes into its
// staging from the step's shape and tokens (components/step.h's step
// inputs, with the same rules):
//   kTokens, kPositions  a segment's token IDs or positions (I32, one a
//                        row; a joined slot, every segment's in order;
//                        positions in `sections` copies, one after another:
//                        a multi-section rotation's);
//   kSegmentBytes, kStepBytes  bytes the caller supplies per segment or
//                        for the step;
//   kOutputRows          I32 [outputs]: the joined rows the head reads,
//                        each segment's last `outputs` (a joined slot);
//   kStoreCells          I64 [segment rows]: the cell of `cells` each of
//                        the segment's rows is stored at (position, or
//                        position mod capacity for a ring); with `outputs`,
//                        I64 [outputs]: its last `outputs` rows' only
//                        (components/step.h kOutputCells: a target's tap
//                        rows, stored at their positions' cells of a
//                        drafter's tensor); the cells as `cells` names them
//                        (components/step.h CellKey: a fixed tensor's one
//                        cell, a chunk row's, a block's);
//   kMask / kMaskF32     F16 / F32 [read, mask_rows]: the segment's mask over the
//                        first `read` cells of `cells` (ir/op.h kMaskBuild:
//                        0 where a row's position sees the position the
//                        cell holds once the step's rows are stored, causal
//                        or within `window`, else -inf; rows past the
//                        segment's -inf): a mask built on the host.
//                        `ahead` also sees the step's later rows. A
//                        frozen read's cells (`cells.frozen`) hold the
//                        positions before the segment's rows, which the
//                        step never stores;
//   kFeatures            F32 [width, rows], joined: each row's feature (a
//                        drafter's, components/step.h kFeatures), which
//                        the engine copies on the device before the run
//                        from where the step's work names it (a stage's
//                        tap cell, the slot's carried feature): never
//                        staged from the host, so never in a recording.
//   kSideRows            I32 [count · rows]: the rows of a side table each
//                        step row reads (components/step.h kSideRows: the
//                        caller computes them from the token history);
//   kBlockPositions      I32 [sections · read]: the first position of each
//                        of `read` blocks of `cells.block` positions, in
//                        `sections` copies (blocks [0, read), or when
//                        `step_window` is set, the step's active window
//                        [past / cells.block, past / cells.block + read));
//   kEmbeds, kEmbedRows, kSpanEnds  injected rows (components/step.h's,
//                        slice I3), from the segment's work: its injected
//                        rows' values (F32 [width, rows], a segment's),
//                        each step row's row of the embedding's rows and
//                        the embeds segments' values (I32, joined), each
//                        row's last seen position (I32, a segment's). A
//                        mask with `spans` is a host mask whose rows see up
//                        to their span ends.
enum class InputKind : std::uint8_t {
  kTokens,
  kPositions,
  kSegmentBytes,
  kStepBytes,
  kOutputRows,
  kStoreCells,
  kMask,
  kFeatures,
  kSideRows,
  kBlockPositions,
  // Component-declared host-computed and constant inputs; components/step.h
  // defines their values. Never opaque caller bytes: the shape and metadata
  // determine them.
  kHostComputed,
  kHadamard,
  kHadamardSigns,
  kVisibleCells,  // I32 owner rows: completed blocks capped by real/scored capacity
  kMaskF32,       // The same mask recipe as kMask, stored as F32.
  kEmbeds,
  kEmbedRows,
  kSpanEnds,
  // F32 [width, rows], joined: additive per-layer injected rows (DeepStack),
  // `component` naming the 0-based index into stage.inject_layers.
  kLayerEmbeds,
  // I32 [kSampleRowWords, outputs], joined: each output row's device-sampler
  // parameters and key (components/step.h kSampleRows), from a sampled
  // segment's work (engine/model_runner.h SegmentWork::sample), a greedy
  // segment's rows at temperature 0.
  kSampleRows,
  // I32 [read]: the positions a segment's read cells hold once its rows (or
  // its sub-segment's, sub_first/sub_rows) are stored, -1 at an empty cell,
  // staged for a reader other than a mask (components/step.h
  // StepContext::CellPositionValues: attention.dense's relative bias).
  kCellPositions,
  // I32 [2, rows], joined: per-row sequence [start, end) token bounds for
  // fused stateless self-attention (components/step.h kSequenceBounds).
  kSequenceBounds,
  // I32 [2, segment rows] and I32 [2, read_cells]: structured decision
  // attention (owner_id, q_id) tag pairs (components/step.h kQueryTags / kCellTags).
  kQueryTags,
  kCellTags,
  // I32 [label_count]: selected candidate label token IDs for decision head.linear.
  kLabelIds,
};

// A state tensor's cells as an input indexes them (components/step.h
// CellKey): its capacity, and whether position p is in cell p mod capacity.
struct InputCells {
  std::uint64_t capacity = 0;
  bool ring = false;
  bool frozen = false;  // a frozen read's (components/step.h CellKey)
  // The other cell rules (components/step.h CellKey): a fixed tensor's one
  // cell, a cell per block of `block` positions, a cell per chunk row from
  // `first_row`.
  bool fixed = false;
  std::uint32_t block = 0;
  bool per_row = false;
  std::uint32_t first_row = 0;
  bool positions = false;
  bool recent = false;
  std::uint32_t chunk = 0;  // a chunked ring's chunk (components/step.h CellKey)
  bool operator==(const InputCells&) const = default;
};

struct InputSlot {
  std::uint64_t device_address = 0;
  std::uint64_t bytes = 0;
  ir::TensorId tensor{};
  std::uint8_t segment = ir::kJoinedSegment;
  InputKind kind = InputKind::kTokens;
  // kStoreCells' and kMask's.
  InputCells cells{};
  // kMask's: the cells it reads, its window (0: causal) and its rows
  // (the segment's, padded).
  std::uint64_t read = 0;
  std::uint64_t first = 0;  // kMask's first cell (a chunked ring's odd chunk)
  // kMask's sub-segment (components/step.h StepInput::sub_first, sub_rows;
  // sub_rows 0: the whole segment).
  std::uint32_t sub_first = 0;
  std::uint32_t sub_rows = 0;
  std::uint32_t window = 0;
  std::uint32_t mask_rows = 0;
  // kStoreCells': 0, every row's cell; else the last `outputs` rows'.
  std::uint32_t outputs = 0;
  // kPositions' and kBlockPositions' copies; kSideRows' rows a step row.
  std::uint32_t sections = 1;
  std::uint64_t count = 0;
  // Host-computed inputs (components/step.h StepInput).
  const components::HostInputDef* host = nullptr;
  std::uint32_t ratio = 0;
  bool overlap = false;
  std::uint64_t ring = 0;
  // A block drafter's mask also sees later rows of its current block.
  bool ahead = false;
  // A stateless bidirectional encoder mask (ir::MaskKind::kBidirectional):
  // sees every row in the segment within |row - cell| < window (or all if 0).
  bool bidirectional = false;
  bool chunked = false;
  // A mask whose rows see up to their bidirectional spans' ends (the
  // segment's work names them; ir/op.h kMaskBuild's q_end).
  bool spans = false;
  // Joined verify saves use stable slots, each max_verify_rows wide.
  // Their row indices are supplied by the runner, independently of past.
  bool commit_save = false;
  std::uint16_t component = 0;         // kSideRows' source component
  std::uint64_t visible_capacity = 0;  // kVisibleCells: excludes padded/dummy cells
  // NOLINTNEXTLINE(readability-redundant-member-init): kept for designated-initializer includers
  std::vector<std::uint8_t> sign_bits{};  // kHadamardSigns: packed +/-1 sign bits
  // kBlockPositions: when true, stages only the step's O(chunk) block window
  // [past / cells.block, past / cells.block + read) instead of [0, read).
  bool step_window = false;
  // The same between consecutive runs (planner/plan.h PlanOptions::
  // invariant): a warm run (RunWarm) neither copies nor reads it anew.
  bool invariant = false;
  bool partition_constant = false;  // Requires its own exact kStepBytes binding.
  bool phase_control = false;       // kStepBytes supplied by the conductor
};

// What an output slot holds, which decides where the engine sends it
// beyond the host (every slot is copied to the host).
enum class OutputKind : std::uint8_t {
  kHead,  // the head's logits or device-chosen tokens (a spatial result too)
  // A drafter head's next features (its segment's rows, F32 [width, rows],
  // after its logits): what the engine carries to the slot's next pass.
  kFeatures,
  // A block drafter's per-row confidence (F32 [1, rows]): host only.
  kConfidence,
  // A hidden step's final-norm rows (F32 [width, outputs]): the host, and
  // the consumer's device port (engine/model_runner.h HiddenPort).
  kHidden,
};

// An output the step returns: copied to the host after the run, each
// segment's to its owner alone (independent outputs), a joined one whole.
struct OutputSlot {
  std::uint64_t device_address = 0;
  std::uint64_t bytes = 0;
  ir::TensorId tensor{};
  std::uint8_t segment = ir::kJoinedSegment;
  OutputKind kind = OutputKind::kHead;
  bool features() const { return kind == OutputKind::kFeatures; }
};

// A range the program reads or writes, by role: a weight, a request's
// state, the step's activations, inputs and outputs (the workspace), or a
// constant the plan holds (the runner's own memory). The coverage check
// (engine/coverage.h) holds each against the catalog.
struct TensorUse {
  std::uint64_t address = 0;
  std::uint64_t bytes = 0;
  ir::Role role = ir::Role::kActivation;
  bool routed_experts = false;  // a weight in a routed-expert slab
};

// The addresses a lowering binds: weights by role and part, state by
// reference (its segment names the shape's segment, so the owner's slot),
// and the activations' range. Activations at 0 mean a placeless
// measurement: the program reports what it needs but never runs.
struct ExpertSliceBinding {
  std::uint64_t address = 0;
  std::uint64_t bytes = 0;
  std::uint64_t readable = 0;
  format::TensorFormat format{};
};
struct ExpertPartBinding {
  std::uint64_t address = 0, bytes = 0, pitch = 0;
  format::TensorFormat format;
  format::PartRole role = format::PartRole::kData;
  // Empty when uniform; size == expert count when experts vary in width or format.
  std::vector<ExpertSliceBinding> slices{};
  bool is_heterogeneous() const { return !slices.empty(); }
};
struct Addresses {
  std::function<std::uint64_t(const ir::WeightRef&, format::PartRole)> weight;
  // A row-paged weight's device slot capacity, replacing its on-disk row
  // count. Zero keeps the full tensor; only row lookup tables use it.
  std::function<std::uint64_t(const ir::WeightRef&)> weight_rows;
  std::function<std::uint64_t(const ir::StateRef&)> state;
  // A verify's save of `what` (components/step.h CommitSave: F32 [width,
  // the segment's rows]) where the caller keeps it, which the verify
  // stores and its commit reads; 0: none (a placeholder while measuring).
  std::function<std::uint64_t(std::uint32_t layer, std::uint16_t component, std::string_view what,
                              std::uint8_t segment)>
      save;
  // Capacity of a joined verify save (owners times max_verify_rows).
  // Zero retains the step's packed rows, for standalone lowerings.
  std::uint64_t save_rows = 0;
  std::uint64_t activations = 0;
  // Construction's address limit, which may be the owned virtual capacity.
  // It neither proves backing nor authorizes a launch. The consumer admits
  // the returned program's exact scratch requirement before binding/running.
  std::uint64_t activation_bytes = 0;
  // Physical reservation guarantees, identical for measurement and binding.
  // Zero/absent is unknown; neither logical offsets nor placeholders prove it.
  std::uint64_t activation_alignment = 0;
  // NOLINTBEGIN(readability-redundant-member-init)
  std::function<std::uint64_t(const ir::StateRef&)> state_alignment{};
  // Exact opened artifact slice/slab binding, never inferred from packed size.
  std::function<std::optional<ExpertPartBinding>(std::uint16_t, std::string_view)> expert_part{};
  // A single-part weight's actual reserved address, by its complete binding.
  // This promise is available before measurement; zero means unknown.
  std::function<std::uint64_t(const ir::WeightRef&, format::PartRole)> weight_alignment{};
  // NOLINTEND(readability-redundant-member-init)
  // An optional floor when measuring, allowing fast disjoint placement if
  // disjoint extent <= floor without increasing the running high-water mark.
  std::uint64_t measuring_activation_floor = 0;
  bool measuring() const { return activations == 0; }
};

// A captured sequence of a stream's work, replayed as one (a CUDA graph,
// the device runtime's recorded work). Destroyed only once no replay of it
// is queued (D-090: with its plan, before the launch and the memory it
// names).
class Recorded {
 public:
  // `owner`: the launch that recorded it, which alone replays it.
  explicit Recorded(const StepLaunch* owner) : owner_(owner) {}
  Recorded(const Recorded&) = delete;
  Recorded& operator=(const Recorded&) = delete;
  Recorded(Recorded&&) = delete;
  Recorded& operator=(Recorded&&) = delete;
  virtual ~Recorded() = default;
  // The recorded nodes (0 if the backend does not count them), and the
  // host time capturing it and instantiating it took.
  virtual std::size_t nodes() const = 0;
  virtual double capture_seconds() const = 0;
  virtual double instantiate_seconds() const = 0;
  const StepLaunch* owner() const { return owner_; }

 private:
  const StepLaunch* owner_;
};

class StepLaunch {
 public:
  using Body = std::function<std::expected<void, StepFailure>()>;
  StepLaunch() = default;
  StepLaunch(const StepLaunch&) = delete;
  StepLaunch& operator=(const StepLaunch&) = delete;
  StepLaunch(StepLaunch&&) = delete;
  StepLaunch& operator=(StepLaunch&&) = delete;
  virtual ~StepLaunch() = default;
  // What `body` queues on `stream` (the launch's own), recorded instead of
  // run and made replayable. Refused (kRejected) with nothing queued when
  // the backend cannot record it; kUnknown if the attempt may have queued
  // work.
  virtual std::expected<std::unique_ptr<Recorded>, StepFailure> Capture(
      providers::NativeStream stream, const Body& body) = 0;
  // Like Capture, but wraps the recorded work in a device-conditional IF node
  // guarded by `*params_dev` (providers::ConditionalRelayParams).
  virtual std::expected<std::unique_ptr<Recorded>, StepFailure> CaptureConditional(
      providers::NativeStream /*stream*/, const providers::ConditionalRelayParams* /*params_dev*/,
      const Body& /*body*/) {
    return std::unexpected(StepFailure{.error = StepError::kRejected,
                                       .detail = "conditional capture is not supported"});
  }
  // One replay of `recorded` on `stream`.
  virtual std::expected<void, StepFailure> Launch(providers::NativeStream stream,
                                                  const Recorded& recorded) = 0;
  // A fault the launch context latched (a GGML context's): every request
  // that shares it stops (the cohort's fault).
  virtual bool faulted() const { return retired_; }
  // Denies further execution; it grants no completion or release rights.
  void Retire() { retired_ = true; }
  bool retired() const { return retired_; }

 private:
  bool retired_ = false;
};

// Complete primitive weight-read inventory emitted by the lowering. A
// dynamic entry has only the exact selected routed readers proved there.
struct RoutedWeight {
  ir::WeightRef ref;
  format::TensorFormat format;
  std::vector<std::pair<std::string, format::PartRole>> parts;
  bool dynamic = false;
  bool operator==(const RoutedWeight&) const = default;
};

using PlanReportSink = std::function<void(std::string_view)>;
// Complete records without an assembly buffer. All views are borrowed only
// for the synchronous callback; begin/end carry no text, fragments omit '\n'.
enum class PlanReportEvent : std::uint8_t { kBegin, kFragment, kEnd };
using PlanRecordSink = std::function<void(PlanReportEvent, std::string_view)>;
// Registration has only fixed keys/static warnings and uint64 counters: each
// formatted representation is below 1KiB. Three simultaneous representations
// (summary, Printable, log line) plus allocator/control headers fit this bound.
inline constexpr std::uint64_t kRegistrationPlanReportMetadataBytes = 4096;
struct PlanCoverage {
  std::uint64_t primitive_fallbacks = 0;
  std::uint64_t available_fast_fallbacks = 0;
  std::uint64_t decode_expansion_rules = 0;
  std::uint64_t missing_numerical_qualifications = 0;
  std::uint64_t unqualified_numerical_candidates = 0;
  std::uint64_t logical_activation_bytes = 0;
  std::uint64_t physical_activation_bytes = 0;
  std::uint64_t unmaterialized_logical_bytes = 0;
  std::uint64_t unmaterialized_roots = 0;
};

// One contiguous range [first_step, end_step) of a StepProgram's execution
// plan (M6 P5c2; shared with M7 layer-major prefill). `groups` lists every
// ordered weight-group index touched by [first_step, end_step) (sorted,
// unique); `weights` lists the unique device weight ranges read by it.
struct StepSlice {
  std::uint32_t first_step = 0;
  std::uint32_t end_step = 0;
  std::vector<std::size_t> groups;
  std::vector<TensorUse> weights;
};

// Maps a device byte interval [address, address + bytes) to every ordered
// weight-group index it overlaps. Leaves `out_groups` unchanged (or appends)
// for non-weight ranges (activations, state, constants).
// Returns true if the range is completely attributed (either non-weight or all
// touched weight extents mapped into `out_groups`), false to refuse slicing.
using GroupLookup = std::function<bool(std::uint64_t address, std::uint64_t bytes,
                                       std::vector<std::size_t>& out_groups)>;

class StepProgram {
 public:
  StepProgram() = default;
  StepProgram(const StepProgram&) = delete;
  StepProgram& operator=(const StepProgram&) = delete;
  StepProgram(StepProgram&&) = delete;
  StepProgram& operator=(StepProgram&&) = delete;
  virtual ~StepProgram() = default;
  virtual base::Sha256Digest schedule_digest() const { return {}; }
  virtual providers::CollectiveProvider* collective() const { return nullptr; }
  virtual bool AllowsStream(providers::NativeStream) const { return true; }
  virtual std::uint64_t wire_ops() const { return 0; }
  struct PartitionConstant {
    ir::TensorId tensor;
    std::vector<std::byte> bytes;
  };
  void AddPartitionConstant(ir::TensorId tensor, std::span<const std::byte> bytes) {
    constants_.push_back({tensor, {bytes.begin(), bytes.end()}});
  }
  virtual std::span<const PartitionConstant> partition_constants() const { return constants_; }

  bool HoldResources(ExecutionResources owner) {
    if (!owner || resources_) return false;
    resources_ = std::move(owner);
    return true;
  }
  bool UsesResources(const ExecutionResources& owner) const {
    return owner.instance_ && resources_.instance_ == owner.instance_;
  }
  // A compiler's temporary payment follows the returned program until its
  // caller transfers the retained graph/arena to a paid plan or future. The
  // base member dies after derived storage, including failed measurements.
  bool HoldConstruction(std::shared_ptr<void> owner) {
    if (!owner || construction_) return false;
    construction_ = std::move(owner);
    return true;
  }
  virtual void ConstructionPaid() { construction_.reset(); }

  // What it needs: the activations' extent it was placed in, the backend's
  // ordinary pool scratch (excluding a launch's separately reserved slices),
  // the host bytes the plan holds (its arena, its steps), and
  // the launches it queues (a captured graph's cost, kGraphNodeHostBytes
  // each).
  virtual std::uint64_t scratch_bytes() const = 0;
  virtual std::uint64_t pool_bytes() const { return 0; }
  // Exact new main-pool backing for a private view when its producer reuses
  // already paid immutable lanes. This describes resources, never capability.
  virtual std::uint64_t private_pool_bytes() const { return pool_bytes(); }
  // The scratch each of its concurrent lanes draws (the widest lane's),
  // from the launch's lane slices; zero without lanes.
  virtual std::uint64_t lane_scratch_bytes() const { return 0; }
  virtual std::uint64_t host_bytes() const = 0;
  virtual std::uint64_t launches() const = 0;
  // Privacy-safe static plan facts only. No values, addresses or tensor names.
  // Retained report storage is included in host_bytes(); emission is on demand.
  virtual void ReportPlan(const PlanReportSink& /*sink*/) const {}
  // Same records as allocation-free fragments, including newlines. Called
  // only on demand; implementations use owned inventory and stack formatting.
  virtual void StreamPlanReport(const PlanReportSink& sink) const {
    if (!sink) return;
    ReportPlan([&sink](std::string_view record) {
      sink(record);
      sink("\n");
    });
  }

  void ReportPlanRecords(const PlanRecordSink& sink) const {
    if (!sink) return;
    bool begun = false;
    StreamPlanReport([&](std::string_view fragment) {
      while (!fragment.empty()) {
        if (!begun) {
          sink(PlanReportEvent::kBegin, {});
          begun = true;
        }
        const auto end = fragment.find('\n');
        const auto part = fragment.substr(0, end);
        if (!part.empty()) sink(PlanReportEvent::kFragment, part);
        if (end == std::string_view::npos) break;
        sink(PlanReportEvent::kEnd, {});
        begun = false;
        fragment.remove_prefix(end + 1);
      }
    });
    if (begun) sink(PlanReportEvent::kEnd, {});
  }

  virtual PlanCoverage plan_coverage() const { return {}; }

  virtual std::span<const InputSlot> inputs() const = 0;
  virtual std::span<const OutputSlot> outputs() const = 0;
  // Each greedy segment's head logits (F32 rows, its outputs' count), which
  // its device choices were made from: not copied after a run, but left in
  // the workspace, where they hold until the next run uses it. A caller
  // reads one back only when it needs it (engine/model_runner.h
  // HeadRowReadback). None: a program that keeps none.
  virtual std::span<const OutputSlot> retained() const { return {}; }
  virtual std::span<const TensorUse> tensors() const = 0;
  // The implementations it runs (D-053), if its source records them.
  virtual const execution::BoundPlan* bound() const { return nullptr; }
  // False for a program whose launch parameters take the step's positions
  // (DeepSeek's HCA prefill plan patched per position): it is never
  // recorded, ahead or beside a run, and Position gives it each step's
  // positions before its run. Asked once, when it is cached.
  virtual bool capturable() const { return true; }
  // Absent means no source authority, not an empty set of reads. Required
  // for every cached shape of a source using dynamic weight exclusions.
  virtual std::optional<std::span<const RoutedWeight>> weight_reads() const { return {}; }
  // Non-null: whole Run/Record refuse; only the owned routed continuation runs.
  virtual RoutedProgram* routed() { return nullptr; }
  virtual const RoutedProgram* routed() const { return nullptr; }

  // Once, before its first run, on the driver after the current job (a
  // plan built ahead is bound on its installation): its implementations
  // bound and its scratch checked against the launch. A measurement never
  // binds. Again after each Rebind.
  virtual std::expected<void, StepFailure> Bind(StepLaunch& launch) = 0;

  // Plans across slots (slice J1c; docs/engine-components.md, "Plans across
  // slots"). A program whose only slot-dependent addresses are its state's
  // and its verify saves' (Addresses::state, Addresses::save) may be bound
  // to another slot assignment of the same shape instead of lowered again.
  // RebindTable: those addresses under `addresses` (the other assignment's),
  // a pure query. Rebind: the program's descriptors, checks and tensor uses
  // moved to such a table, host work only, never while a run of it is being
  // queued; it leaves the program unbound (Bind next) or, refused, as it
  // was. Not rebindable (the default): planned per assignment.
  virtual bool rebindable() const { return false; }
  virtual std::expected<std::vector<std::uint64_t>, StepFailure> RebindTable(
      const Addresses& /*addresses*/) const {
    return std::unexpected(StepFailure{.detail = "the program is not rebindable"});
  }
  virtual std::expected<void, StepFailure> Rebind(std::span<const std::uint64_t> /*table*/) {
    return std::unexpected(StepFailure{.detail = "the program is not rebindable"});
  }
  // A program that is not capturable: each segment's positions before its
  // rows (`past`, by the shape's segment order), before each run, on the
  // driver between jobs (no run of it is in flight). Refused (kRejected)
  // with nothing changed.
  virtual std::expected<void, StepFailure> Position(std::span<const std::uint32_t> /*past*/) {
    return {};
  }
  // The step's work queued on `stream`, after what is queued there.
  virtual std::expected<void, StepFailure> Run(StepLaunch& launch,
                                               providers::NativeStream stream) const = 0;
  // Number of atomic plan steps (0 if the program does not expose slicing).
  virtual std::size_t step_count() const { return 0; }
  // Partitions the plan into contiguous layer-aligned slices according to
  // `lookup` (M6 P5c2; shared with M7 layer-major prefill). Returns empty
  // when slicing is unsupported or any weight range cannot be attributed to
  // a step (safe fallback to whole-step execution).
  virtual std::vector<StepSlice> Slices(const GroupLookup& /*lookup*/) const { return {}; }
  // Queues only plan steps [first_step, end_step) on `stream` (M6 P5c2).
  // Caller guarantees all weight extents of that slice are resident and leased,
  // and that no other program touches the launch's workspace between slices.
  virtual std::expected<void, StepFailure> RunSlice(StepLaunch& /*launch*/,
                                                    providers::NativeStream /*stream*/,
                                                    std::size_t /*first_step*/,
                                                    std::size_t /*end_step*/) const {
    return std::unexpected(StepFailure{.detail = "the program does not support sliced execution"});
  }
  // Whether a warm run differs from Run: the plan has invariant inputs
  // (InputSlot::invariant) or a prologue (planner/plan.h StepPlan::prologue).
  virtual bool warm() const { return false; }
  // The step's work after a run of this program whose invariant inputs were
  // the same, with nothing run on its activations since (the caller's to
  // know): its prologue skipped, whose results and the invariant inputs it
  // keeps in place. Its invariant inputs' copies are the caller's to skip.
  virtual std::expected<void, StepFailure> RunWarm(StepLaunch& launch,
                                                   providers::NativeStream stream) const {
    return Run(launch, stream);
  }
  // `body` (the engine's input copies, this program's Run and the output
  // copies) recorded as one replayable sequence; a program that cannot be
  // recorded refuses (kRejected) and runs launch by launch.
  virtual std::expected<std::unique_ptr<Recorded>, StepFailure> Record(
      StepLaunch& launch, providers::NativeStream stream, const StepLaunch::Body& body) const {
    return launch.Capture(stream, body);
  }
  virtual std::expected<std::unique_ptr<Recorded>, StepFailure> RecordConditional(
      StepLaunch& launch, providers::NativeStream stream,
      const providers::ConditionalRelayParams* params_dev, const StepLaunch::Body& body) const {
    return launch.CaptureConditional(stream, params_dev, body);
  }

 private:
  ExecutionResources resources_;
  std::shared_ptr<void> construction_;
  std::vector<PartitionConstant> constants_;
};

class ForwardingStepProgram : public StepProgram {
 public:
  explicit ForwardingStepProgram(std::unique_ptr<StepProgram> program = nullptr)
      : program_(std::move(program)) {}

  base::Sha256Digest schedule_digest() const override {
    return program_ ? program_->schedule_digest() : base::Sha256Digest{};
  }
  providers::CollectiveProvider* collective() const override {
    return program_ ? program_->collective() : nullptr;
  }
  bool AllowsStream(providers::NativeStream stream) const override {
    return program_ && program_->AllowsStream(stream);
  }
  std::uint64_t wire_ops() const override { return program_ ? program_->wire_ops() : 0; }
  std::span<const PartitionConstant> partition_constants() const override {
    if (!StepProgram::partition_constants().empty() || !program_)
      return StepProgram::partition_constants();
    return program_->partition_constants();
  }
  void ConstructionPaid() override {
    if (program_) program_->ConstructionPaid();
    StepProgram::ConstructionPaid();
  }
  std::uint64_t scratch_bytes() const override { return program_ ? program_->scratch_bytes() : 0; }
  std::uint64_t pool_bytes() const override { return program_ ? program_->pool_bytes() : 0; }
  std::uint64_t private_pool_bytes() const override {
    return program_ ? program_->private_pool_bytes() : 0;
  }
  std::uint64_t lane_scratch_bytes() const override {
    return program_ ? program_->lane_scratch_bytes() : 0;
  }
  std::uint64_t host_bytes() const override { return program_ ? program_->host_bytes() : 0; }
  std::uint64_t launches() const override { return program_ ? program_->launches() : 0; }
  void ReportPlan(const PlanReportSink& sink) const override {
    if (program_) program_->ReportPlan(sink);
  }
  void StreamPlanReport(const PlanReportSink& sink) const override {
    if (program_) program_->StreamPlanReport(sink);
  }
  PlanCoverage plan_coverage() const override {
    return program_ ? program_->plan_coverage() : PlanCoverage{};
  }
  std::span<const InputSlot> inputs() const override {
    return program_ ? program_->inputs() : std::span<const InputSlot>{};
  }
  std::span<const OutputSlot> outputs() const override {
    return program_ ? program_->outputs() : std::span<const OutputSlot>{};
  }
  std::span<const OutputSlot> retained() const override {
    return program_ ? program_->retained() : std::span<const OutputSlot>{};
  }
  std::span<const TensorUse> tensors() const override {
    return program_ ? program_->tensors() : std::span<const TensorUse>{};
  }
  const execution::BoundPlan* bound() const override {
    return program_ ? program_->bound() : nullptr;
  }
  bool capturable() const override { return program_ && program_->capturable(); }
  std::optional<std::span<const RoutedWeight>> weight_reads() const override {
    return program_ ? program_->weight_reads() : std::nullopt;
  }
  RoutedProgram* routed() override { return program_ ? program_->routed() : nullptr; }
  const RoutedProgram* routed() const override { return program_ ? program_->routed() : nullptr; }
  std::expected<void, StepFailure> Bind(StepLaunch& launch) override {
    return program_->Bind(launch);
  }
  bool rebindable() const override { return program_ && program_->rebindable(); }
  std::expected<std::vector<std::uint64_t>, StepFailure> RebindTable(
      const Addresses& addresses) const override {
    return program_->RebindTable(addresses);
  }
  std::expected<void, StepFailure> Rebind(std::span<const std::uint64_t> table) override {
    return program_->Rebind(table);
  }
  std::expected<void, StepFailure> Position(std::span<const std::uint32_t> past) override {
    return program_->Position(past);
  }
  std::expected<void, StepFailure> Run(StepLaunch& launch,
                                       providers::NativeStream stream) const override {
    return program_->Run(launch, stream);
  }
  std::size_t step_count() const override { return program_ ? program_->step_count() : 0; }
  std::vector<StepSlice> Slices(const GroupLookup& lookup) const override {
    return program_ ? program_->Slices(lookup) : std::vector<StepSlice>{};
  }
  std::expected<void, StepFailure> RunSlice(StepLaunch& launch, providers::NativeStream stream,
                                            std::size_t first_step,
                                            std::size_t end_step) const override {
    if (!program_) {
      return std::unexpected(
          StepFailure{.detail = "the program does not support sliced execution"});
    }
    return program_->RunSlice(launch, stream, first_step, end_step);
  }
  bool warm() const override { return program_ && program_->warm(); }
  std::expected<void, StepFailure> RunWarm(StepLaunch& launch,
                                           providers::NativeStream stream) const override {
    return program_->RunWarm(launch, stream);
  }
  std::expected<std::unique_ptr<Recorded>, StepFailure> Record(
      StepLaunch& launch, providers::NativeStream stream,
      const StepLaunch::Body& body) const override {
    return program_->Record(launch, stream, body);
  }
  std::expected<std::unique_ptr<Recorded>, StepFailure> RecordConditional(
      StepLaunch& launch, providers::NativeStream stream,
      const providers::ConditionalRelayParams* params_dev,
      const StepLaunch::Body& body) const override {
    return program_->RecordConditional(launch, stream, params_dev, body);
  }

 protected:
  StepProgram* forwarded_program() { return program_.get(); }
  const StepProgram* forwarded_program() const { return program_.get(); }
  void set_forwarded_program(std::unique_ptr<StepProgram> program) {
    program_ = std::move(program);
  }
  void ResetProgram() { program_.reset(); }

 private:
  std::unique_ptr<StepProgram> program_;
};

inline void UpdatePlanCoverage(PlanCoverage& kept, const PlanCoverage& observed) {
  kept.primitive_fallbacks = std::max(kept.primitive_fallbacks, observed.primitive_fallbacks);
  kept.available_fast_fallbacks =
      std::max(kept.available_fast_fallbacks, observed.available_fast_fallbacks);
  kept.unqualified_numerical_candidates =
      std::max(kept.unqualified_numerical_candidates, observed.unqualified_numerical_candidates);
  kept.missing_numerical_qualifications =
      std::max(kept.missing_numerical_qualifications, observed.missing_numerical_qualifications);
  kept.decode_expansion_rules =
      std::max(kept.decode_expansion_rules, observed.decode_expansion_rules);
  kept.logical_activation_bytes =
      std::max(kept.logical_activation_bytes, observed.logical_activation_bytes);
  kept.physical_activation_bytes =
      std::max(kept.physical_activation_bytes, observed.physical_activation_bytes);
  kept.unmaterialized_logical_bytes =
      std::max(kept.unmaterialized_logical_bytes, observed.unmaterialized_logical_bytes);
  kept.unmaterialized_roots = std::max(kept.unmaterialized_roots, observed.unmaterialized_roots);
}

inline void ObservePlanCoverage(PlanCoverage& kept, const StepProgram& program) {
  UpdatePlanCoverage(kept, program.plan_coverage());
}

inline std::string FormatPlanCoverageReport(std::size_t measured_shapes, const PlanCoverage& c) {
  const auto warning = [&]() -> std::string_view {
    if (c.unqualified_numerical_candidates) {
      return "UNQUALIFIED CANDIDATE arithmetic is active; results are diagnostic only";
    }
    if (c.missing_numerical_qualifications) {
      return "arithmetic opportunities lack qualification; enable --debug-plans for details";
    }
    if (c.available_fast_fallbacks) {
      return c.decode_expansion_rules
                 ? "fast implementations are ineligible for some measured ops; decode products "
                   "expand; enable --debug-plans for selected recipes"
                 : "fast implementations are ineligible for some measured ops; enable "
                   "--debug-plans for selected fallbacks";
    }
    return c.decode_expansion_rules
               ? "decode products expand; enable --debug-plans for selected recipes"
               : "";
  }();
  return std::format(
      R"({{"measured_shapes":{},"max_primitive_fallbacks":{},"max_available_fast_fallbacks":{},"max_decode_expansion_rules":{},"max_missing_numerical_qualifications":{},"max_unqualified_numerical_candidates":{},"max_logical_activation_bytes":{},"max_physical_activation_bytes":{},"max_omitted_logical_bytes":{},"max_omitted_roots":{},"warning":"{}"}})",
      measured_shapes, c.primitive_fallbacks, c.available_fast_fallbacks, c.decode_expansion_rules,
      c.missing_numerical_qualifications, c.unqualified_numerical_candidates,
      c.logical_activation_bytes, c.physical_activation_bytes, c.unmaterialized_logical_bytes,
      c.unmaterialized_roots, warning);
}

}  // namespace llmp::kernels

#endif  // LLMP_KERNELS_COMMON_STEP_PROGRAM_H_
