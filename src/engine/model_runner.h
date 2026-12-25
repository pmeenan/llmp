// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The one model runner (docs/engine.md, "The model runner";
// docs/engine-components.md, "Execution"; D-107): the shared skeleton
// (weights, the slot lifecycle with its live states, plans, step runs, the
// runner's own memory) composed once, over a step source that turns step
// shapes into step programs. It replaces each family's runner as the
// families migrate; no family code is here.
//
// Its life (the order every runner had): Setup (the slots' state regions
// first, then the weights' places, then every setup shape measured over
// placeless activations to size the workspace, the staging and the plan
// floor, and the staging pinned), Register (each source, the places
// pinned), Bind (the launch, the plan account, the closures), steps, and
// Release after the node's teardown (the plans and their recordings first,
// then the launch, then the memory they name).
//
// A step (RunStep) runs one composed shape: each owner checked active and
// at its positions, its state backed through what the step reads, the
// plan found or built (StepSource::Build, then StepProgram::Bind and the
// coverage check, BP-A1), its inputs staged, a write recorded for every
// owner, one device job queueing what the owners' states owe, the run and
// the output copies, and after its completion each owner's positions and
// its own outputs. A verify (D-068) first saves what it writes in every
// stage, from the stages' state contracts (model::WritesFor), into each
// stage's snapshot, queued in its job before its run; its rows then await
// the slot's Accept (SlotLifecycle::Accept), and a failed one is undone
// whole. The decoding modes that drive drafts and verifies are
// decoding.h's. Around it, what a caller predicts (StepAhead): paid owned
// future shapes built while the device runs this one (the prefill
// lookahead), the next one's recording captured beside this run, and the
// next one's fresh state prepared before the job. Policy (which futures,
// which captures, what joins) is the orchestrators' (wave_composer.h,
// prefill.h); the mechanics are here.
//
// Part of the engine core: no kernel library, every build profile.

#ifndef LLMP_ENGINE_MODEL_RUNNER_H_
#define LLMP_ENGINE_MODEL_RUNNER_H_

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "catalog/catalog.h"
#include "engine/batch_resources.h"
#include "engine/coverage.h"
#include "engine/execution_contract.h"
#include "engine/host_buffer.h"
#include "engine/injected_rows.h"
#include "engine/paged_node.h"
#include "engine/paged_weights.h"
#include "engine/plan_account.h"
#include "engine/plan_cache.h"
#include "engine/plan_share.h"
#include "engine/ple_rows.h"
#include "engine/program_lifecycle.h"
#include "engine/request_cohort.h"
#include "engine/run_stats.h"
#include "engine/runner_memory.h"
#include "engine/runner_owner.h"
#include "engine/slot_lifecycle.h"
#include "engine/specialization.h"
#include "engine/step_ahead.h"
#include "engine/step_runs.h"
#include "engine/tap_rows.h"
#include "engine/unproven_work.h"
#include "format/encoding.h"
#include "format/tensor_format.h"
#include "ir/graph.h"
#include "kernels/common/routed_program.h"
#include "kernels/common/step_program.h"
#include "memory/reclaim.h"
#include "model/shape_parameters.h"
#include "planner/step_shape.h"
#include "providers/device_runtime.h"
#include "scheduler/group_load.h"

namespace llmp::test_support {
class RoutedComponentInspection;
}

namespace llmp::engine {

// What the runner asks for a step program: one virtual call per plan miss
// (the planner and a lowering behind it: ComponentStepSource once the
// components exist; FakeStepSource in the tests).
class StepSource : public ShapeExecutionFacts {
 public:
  StepSource() = default;
  StepSource(const StepSource&) = delete;
  StepSource& operator=(const StepSource&) = delete;
  StepSource(StepSource&&) = delete;
  StepSource& operator=(StepSource&&) = delete;
  ~StepSource() override = default;
  // What every plan of this source shares in its key (the spec's digest,
  // the pattern set, the policy, the partition); the runner sets the shape.
  // Asked once, at Bind.
  virtual planner::PlanKey KeyBase() const = 0;
  // After paid kernel prepare, before measuring any source shape. Required
  // sources publish one immutable whole-composition identity here.
  virtual Status PrepareExecution() { return {}; }
  virtual Status CheckExecutionUse(NumericalUse use) const {
    (void)use;
    return {};
  }
  virtual Status CheckExecutionShape(const planner::StepShape& shape) const {
    (void)shape;
    return {};
  }
  virtual std::expected<std::optional<base::Sha256Digest>, std::string> ExecutionIdentity() const {
    return std::optional<base::Sha256Digest>{};
  }
  // Diagnostic convenience. Production key construction uses Count/Fill.
  std::vector<std::uint64_t> ShapeParameters(const planner::StepShape& shape) const;
  // Stage-level execution handshake queried by the runner per stage.
  virtual StageExecutionFacts StageFacts(std::uint16_t stage) const {
    return {
        .uses_side_rows = UsesSideRows(stage),
        .uses_non_token_side_rows = UsesNonTokenSideRows(stage),
        .commit_buffers = [this, stage](std::uint32_t rows) { return CommitBuffers(stage, rows); }};
  }
  // M6 P5b4: weight extents from drafter stages (weights[1..]) that stage 0's
  // own steps read (e.g. a tap-projection drafter's embedding weights such as
  // DSpark's fc.weight). Returns nullopt if the source cannot prove the set
  // (caller then checks TargetReadDrafterResources or disables deferral).
  virtual std::optional<std::vector<catalog::ExtentId>> TargetReadDrafterExtents(
      std::span<const PagedWeights* const> /*weights*/) const {
    return std::nullopt;
  }
  struct DrafterResourceRef {
    std::uint32_t stage = 0;
    std::string name;
  };
  // Pure host-side counterpart of TargetReadDrafterExtents: returns the
  // (stage, resource name) pairs from drafter stages (stage >= 1) read by
  // stage 0, so host-only step sources do not pull in PagedWeights/device
  // link dependencies. ModelRunner::Bind resolves them against weights[].
  virtual std::optional<std::vector<DrafterResourceRef>> TargetReadDrafterResources(
      std::size_t /*stage_count*/) const {
    return std::nullopt;
  }
  // A side-table component's row IDs from the owner's complete token
  // history. Pure host work before any state admission or device writes.
  virtual bool UsesSideRows(std::uint16_t /*stage*/) const { return false; }
  // True when a side-table component requires non-identity row derivation
  // (e.g. PLE n-gram hashing or caller-supplied IDs rather than token IDs).
  virtual bool UsesNonTokenSideRows(std::uint16_t stage) const { return UsesSideRows(stage); }
  // Whether every side table of the stage maps a media row's key (an
  // injected row's, Llm::MediaKey) in its side rows (slice P4b).
  virtual bool SideRowsTakeMedia(std::uint16_t /*stage*/) const { return false; }
  // Whether any side table of the stage takes the caller's rows alone
  // (components ComponentDef::side_caller): its steps need SegmentWork::side
  // (or StepRequest::side_rows), and its tokens identify no prefix.
  virtual bool SideRowsAreCallers(std::uint16_t /*stage*/) const { return false; }
  // The intermediates a stage's verify stores for its commit, per owner.
  // Empty for a source without commit-based state. Queried once at setup.
  virtual std::expected<std::vector<CommitBuffer>, std::string> CommitBuffers(
      std::uint16_t /*stage*/, std::uint32_t /*rows*/) const {
    return std::vector<CommitBuffer>{};
  }
  // A program for `shape` at `addresses`. Host-only: it may run on the
  // driver or its joined worker during submission (a lookahead), so it
  // never calls the node, the launch or the device; the runner binds it
  // (StepProgram::Bind) after. A measuring build (addresses.measuring())
  // only reports what it needs. The program serves every step with an equal
  // shape and ShapeParameters, whatever its segments' `past`: positions
  // reach it as input data, or, for a program that is not capturable,
  // through StepProgram::Position before each run; nothing it bakes may
  // follow `past` unless included in ShapeParameters.
  virtual std::expected<std::unique_ptr<kernels::StepProgram>, std::string> Build(
      const planner::StepShape& shape, const kernels::Addresses& addresses) = 0;
  virtual std::shared_ptr<const kernels::BackendOwner> ResourceBackend(
      std::uint16_t /*stage*/) const {
    return {};
  }
  virtual std::expected<std::unique_ptr<kernels::StepProgram>, std::string> BuildPrivate(
      const planner::StepShape& shape, const kernels::Addresses& addresses,
      const kernels::ExecutionResources& resources) {
    (void)shape;
    (void)addresses;
    (void)resources;
    return std::unexpected("the source has no private-resource lowering capability");
  }
};

// One stage's weights, opened by the caller; Setup reserves their places.
struct StageWeights {
  std::unique_ptr<PagedWeights> weights;
  std::vector<GroupPlace> places;  // one per group
  std::vector<SlabSpec> slabs;
};

struct RunnerConfig {
  // The slots and each stage's state (the target's, then each drafter's).
  // The runner chains its own plan drop into `drop_plans`.
  SlotLifecycleOptions slots;
  std::vector<StageWeights> weights;
  // The widest shapes a step may take, measured at Setup over placeless
  // activations: the workspace, the staging and the plan floor are their
  // largest needs with a quarter's margin. At least one.
  std::vector<planner::StepShape> setup_shapes;
  // NOLINTBEGIN(readability-redundant-member-init)
  // Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
  // callers using designated initializers.
  // Detailed debug observer of successful paid cache installation only.
  kernels::PlanRecordSink plan_report_sink{};
  // Told of every graph recorded with the host's memory before it (RE-057).
  RecordingObserver recording_observer{};
  // NOLINTEND(readability-redundant-member-init)
  // Graphs on (D-090). capture_phases permits recording in each phase
  // (bit 1 << Phase), including an explicit hint or first-use experiment.
  bool graphs = true;
  std::uint32_t capture_phases = 0x3F;
  // Within permitted phases, capture automatically on a shape's second use.
  // Turning this off leaves explicit repeat/future hints eligible. Production
  // prefill uses hints so arbitrary recurring chunks need not create graphs.
  std::uint32_t automatic_capture_phases = 0x3F;
  // Internal experiment: eligible phases may record beside their first eager
  // run. Still subject to capture_phases, graph payment and program capability;
  // zero preserves D-090. This never records before the warm eager execution.
  std::uint32_t capture_first_phases = 0;
  // Maximum total rows in a Phase::kPrefill step eligible for CUDA Graph
  // capture (0 = no row limit). Large prefill chunks are compute/DRAM-bound
  // (tens to hundreds of milliseconds per chunk), so CUDA Graph capture saves
  // negligible launch overhead while paying hundreds of milliseconds of host
  // cudaGraphInstantiate latency and extra device graph memory.
  std::uint32_t max_prefill_capture_rows = 512;
  // Device memory the step source's kernels hold beside the node's
  // workspace (cuBLAS workspace and persistent selected-source state): each
  // mapped at Setup before any
  // measurement, of the runtime class, pinned and in every closure as the
  // runner's own memory. `prepare` then makes what uses it (given each
  // one's base, in order: a cuBLAS handle on the model's stream), and
  // `retire` unmakes it at Release (also after a `prepare` that failed part
  // way), after the plans, their recordings and the launch are gone and
  // before the memory is released.
  struct KernelMemory {
    std::string name;
    std::uint64_t bytes = 0;
  };
  std::vector<KernelMemory> kernel_memory;
  std::function<std::expected<void, std::string>(std::span<const std::uint64_t> bases)> prepare;
  std::function<void()> retire;
  // The step launch, made at Bind (after the workspace is mapped), over
  // `pool`: the first ModelRunner::pool_bytes of the pool of the workspace
  // this model draws on (PagedNode::pool(owner): its own, or the shared
  // one), all its closures name of it.
  std::function<std::expected<std::unique_ptr<kernels::StepLaunch>, std::string>(
      providers::AddressRange pool)>
      launch;
  // Sizes the launch's concurrent lanes (GGML's) from the widest lane
  // scratch the setup shapes measured, with the pool's margin, and returns
  // what `launch` then sets apart of the pool for them: added to the pool
  // the setup shapes measured (with its margin), so what a step draws from
  // the rest never shrinks below it. Unset: the launch has no lanes.
  std::function<std::expected<std::uint64_t, std::string>(std::uint64_t per_lane)> size_lanes;
  // A weight's address by role and part (the spec's binding to the
  // weights); unset: 0, for sources that bind none.
  std::function<std::uint64_t(const ir::WeightRef&, format::PartRole)> weight_address;
  // Tables whose rows are read into bounded device slots before a step.
  // All row-addressable parts of each weight must be declared exactly once.
  // Their groups must contain only that resource and be placed kNone; a
  // matrix-wide tensor scale stays resident through ordinary weight binding.
  struct RowTable {
    ir::WeightRef weight;
    std::uint32_t resource = 0;
    format::TensorFormat format;
    format::PartRole part = format::PartRole::kData;
    std::uint64_t rows_per_token = 0;
    // Complete logical part assembly, including non-row tensor scales. Empty
    // retains ordinary resources whose recorded format already is logical.
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::vector<std::pair<format::PartRole, std::uint32_t>> source_parts{};
  };
  std::vector<RowTable> row_tables;
  // Search roots for content-addressed external row tables referenced by
  // `artifact::ExternalTableRef` (`<root>/shared-tables/<sha256>` or `<root>/<sha256>`).
  std::vector<std::filesystem::path>
      external_table_roots{};  // NOLINT(readability-redundant-member-init)
  // Node memory budget available for proportional paged row-table block-cache
  // sizing when ModelRunner::Setup runs before node_.Start() (0: use node_.budget()).
  std::uint64_t row_table_budget = 0;
  // On discrete GPUs (`!node_.unified_memory()`), host RAM budget available for
  // host-pinned row-table landing and block-cache allocations (`std::nullopt`:
  // unset, fall back to `row_table_budget`; `0`: zero host headroom -> 0 block
  // cache, never falling back to VRAM `row_table_budget`). Ignored on
  // unified-memory devices where host and device share one budget.
  std::optional<std::uint64_t> row_table_host_budget;
  // Test hooks only: each row table's own ring (unset: providers::
  // OpenStorage), and how long its reads may make no progress before a step
  // gives up on them (ReadPleRows).
  std::function<std::expected<std::unique_ptr<providers::Storage>, std::string>(std::size_t depth)>
      row_storage{};  // NOLINT(readability-redundant-member-init)
  std::chrono::milliseconds row_read_stall = kPleStall;
  // Explicit routed execution support. The weak owner names the caller's
  // complete node/source/runner environment; it grants lifetime, not source
  // or residency authority. A step locks it before effects and retains it on
  // uncertain retirement. Metadata uses an admitted catalog allowance.
  std::weak_ptr<const void> routed_owner;
  std::shared_ptr<ExecutionMetadataAllowance> routed_metadata;
  // Resident split-part expert arrays (the native importer's NVFP4 and
  // affine experts) in an ordinary program: the lowering binds each part
  // through its array's slab address and pitch, as routed steps do, but no
  // step is routed (the products build their worklists on the device).
  bool split_expert_parts = false;
  // Speculation: the most rows a verify takes (0: none; no snapshot is
  // mapped and a verify is refused). Setup maps each slot's stages'
  // snapshots, sized by model::VerifySaveBound, for the stages a target's
  // verify writes (the target, a drafter's feature taps) or that commit,
  // and refuses a feature tap ring of fewer cells than a verify's rows
  // (each verify row's feature has a cell of its own).
  std::uint32_t max_verify_rows = 0;
  // Device-native sampled drafting & GPU speculative rejection verification
  // (BP-20): per-slot draft-logit stash rows and full head logit width in F32
  // elements. Zero disables the VRAM stash allocation.
  std::uint32_t max_sampled_draft_rows = 0;
  std::uint32_t draft_logit_width = 0;
  // A stage's commit of a verify's kept rows (LiveState::Commit: Qwen3.8's
  // recurrent state), per slot; unset or empty: none.
  std::function<LiveState::Commit(std::uint32_t slot, std::size_t stage)> commit;
  // Plans across slots (J1c; plan_share.h): a shape's program is lowered
  // once and bound to each slot assignment that runs it. Off: lowered per
  // assignment (a diagnostic and the tests' fresh-lowering control).
  bool share_plans = true;
};

// Source validation with fixed part scratch, before row-table storage is created.
Status CheckRowTableSource(const RunnerConfig::RowTable& table, std::uint32_t version,
                           std::span<const artifact::Resource> resources);

// Where a segment's rows read their feature (a drafter's rows: the step
// program's kFeatures input, components/step.h kFeatures), copied on the
// device before the step's run, outside any recording (it moves with the
// positions).
struct FeatureFrom {
  enum class Kind : std::uint8_t {
    kNone,
    // The step's stage's feature tap (model::FeatureTap: the target's
    // features by position, which its steps write): row r reads position
    // `position + r`'s committed cell in the ring or currently held chunk.
    // A chunk tap retains its preceding tail through ordinary spill/restore;
    // checkpoint replacement or adoption clears the transient span until a
    // target step writes fresh features.
    kTap,
    // The slot's carry on the step's stage: the next features the last
    // drafter step with features of that slot on that stage returned (its
    // segment's rows, one a row; RunStep carries them after every such
    // step and forgets them when the slot's logical state is replaced;
    // ordinary spill/restore preserves them).
    kCarry,
  };
  Kind kind = Kind::kNone;
  std::uint32_t position = 0;
};

// A consumer-owned device range a hidden step's rows (planner::Segment::
// hidden) are copied into, on the runner's stream inside the step's own job,
// after its graph: the job's positive completion is the proof the range
// holds them. `owner` is the PagedModel owner whose reserved memory holds it:
// the range must be PagedNode::Covered for that owner as live state, runtime
// or communication memory (never the shared scratch workspace, which the next
// job reuses, nor weights). The runner checks that and every copy's bounds
// before queueing; it never reserves, charges, pins or frees the range.
struct HiddenPort {
  std::uint64_t address = 0;
  std::uint64_t bytes = 0;  // 0: no device port
  int owner = 0;
};
// One copy of a hidden segment's output rows [output, output + rows) into
// the port's rows from `port_row` on: port.address + port_row * row bytes,
// a row the final norm's width in F32 (the segment's hidden slot's bytes
// over its outputs).
struct HiddenWrite {
  std::uint32_t output = 0;
  std::uint32_t rows = 0;
  std::uint64_t port_row = 0;
};

// One segment's host data for a step, by the shape's segment order.
// Injected rows and bidirectional spans (planner::Segment::embeds, ::spans;
// engine/injected_rows.h) are in the segment's rows: sorted, disjoint.
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// callers using designated initializers.
struct SegmentWork {
  std::span<const std::int32_t> tokens{};  // kTokens inputs: one a row
  std::span<const std::byte> bytes{};      // kSegmentBytes inputs
  FeatureFrom feature{};                   // kFeatures inputs (a drafter's rows)
  // Optional full history for declarative side-row lookups. The rows at
  // the declared token coordinate (cache past + relation offset) must equal
  // tokens; an explicit StepRequest side_rows
  // remains authoritative and is never partially replaced from history.
  std::span<const std::int32_t> history{};
  // The segment's own side row IDs (the step's one kSideRows input's heads
  // for each of its rows, a row's together, in row order), the caller's: used in place
  // of the history's lookup, and required by a stage whose side rows are the
  // caller's (ModelRunner::SideRowsAreCallers). Empty: derived from history.
  std::span<const std::int32_t> side{};
  // A hidden segment's device publication (docs: the I2 port contract):
  // its writes into the port, borrowed for the synchronous step. Empty:
  // host outputs only.
  HiddenPort port{};
  std::span<const HiddenWrite> writes{};
  // Rows taking caller values in place of their token embeddings (each
  // F32 [embedding width, rows]; a segment with any is Segment::embeds),
  // and spans whose rows see one another (Segment::spans).
  std::span<const InjectedRows> injected{};
  std::span<const RowSpan> spans{};
  // The slot's rotary map (engine/injected_rows.h RotaryGrid: its media
  // grids over its cells, M-RoPE's), from which a step's multi-section
  // positions are its rows' (each section of a text row its cell plus the
  // shift of the grids before it; a grid's row its temporal, height and
  // width positions). Empty: every section a row's cell. A one-section
  // positions input (masks, single-axis rotations) is always the cells.
  std::span<const RotaryGrid> rotary{};
  // A sampled segment's (planner::Segment::sampled) sampling parameters and
  // key, execution::PackSampleRow's words (kSampleRowWords) for each of its
  // output rows: the step's kSampleRows input.
  std::span<const std::int32_t> sample{};
  // A packed stateless segment's (planner::Segment::packed) sub-sequence token
  // counts (all positive, summing to Segment::rows). Resets RoPE positions to
  // 0 per sub-sequence and populates kSequenceBounds with each sequence's
  // [start, end) token range.
  std::span<const std::uint32_t> packed_lengths{};
  // Optional explicit per-row positions (length == Segment::rows), overriding
  // monotonic past..past+rows-1 (e.g. restarted question positions in a
  // packed decision forward pass).
  std::span<const std::int32_t> positions{};
  // Optional sparse readout row indices in [0, Segment::rows) (length ==
  // Segment::outputs), overriding the trailing `outputs` rows so lm_head runs
  // only on selected readout rows.
  std::span<const std::int32_t> output_rows{};
  // Structured decision attention tags (Segment::decision): interleaved
  // (owner_id, q_id) I32 pairs for query rows (2 * rows) and read KV cells
  // (2 * read_cells). Unused/padding cells carry owner_id = -1.
  std::span<const std::int32_t> q_tags{};
  std::span<const std::int32_t> cell_tags{};
  // Optional output token IDs, shared by every segment in a joined step
  // (length == Segment::label_count), gathered before head.linear.
  std::span<const std::int32_t> label_ids{};
  // Device-native sampled drafting (Phase::kDraft): when >= 0, async D2D-stash
  // this segment's retained F32 logits into draft_logits_[slot, row].
  std::int32_t draft_stash_row = -1;
  // Parallel GPU speculative rejection verification (Phase::kVerify with
  // greedy=true, sampled=false): verify rows against draft_logits_ and/or
  // point-mass drafts, returning SampleRecord words in StepReport::outputs.
  bool sampled_verify = false;
  std::span<const std::int32_t> sampled_verify_drafts{};
  std::uint32_t sampled_verify_neural_rows = 0;
  std::uint32_t sampled_verify_vocab = 0;
};
// NOLINTEND(readability-redundant-member-init)

class ModelRunner;
class StepTransaction;
class CopySink;

// One exact segment's execution permission. Only the engine's decoding and
// prompt orchestrators can mint it; copying it grants no fresh ledger unit.
// A default permit authorizes no mixed-origin or borrowed-state work.
class StepAuthorization {
 public:
  StepAuthorization() = default;

 private:
  friend class ModelRunner;
  friend class StepTransaction;
  friend class DecodingOrchestrator;
  friend class WaveComposer;
  enum class Part : std::uint8_t { kNone, kOrigin };
  const ModelRunner* runner_ = nullptr;
  std::uint32_t slot_ = 0;
  std::uint16_t stage_ = 0;
  planner::Phase phase_ = planner::Phase::kPrefill;
  std::uint32_t past_ = 0, rows_ = 0, outputs_ = 0, label_count_ = 0;
  bool want_head_ = false, greedy_ = false, sampled_ = false, hidden_ = false, embeds_ = false,
       spans_ = false, hidden_logits_ = false;
  FeatureFrom feature_;
  Part part_ = Part::kNone;
  std::optional<StateBorrowPermit> borrowed_;
};

// A greedy owner's head row, read back after its step (D-048 completion
// first): `want` names one of the segment's output rows from its device
// choices (`outputs`, the segment's own output bytes), or none; `take` then
// receives that row's logits, those the device chose from (StepProgram::
// retained), or why they could not be read (none kept, a failed copy). Both
// run on the driver once the step completed and published, before any
// later step reuses the workspace; the bytes `take` sees are its call's.
struct HeadRowReadback {
  std::function<std::optional<std::uint32_t>(std::size_t segment,
                                             std::span<const std::byte> outputs)>
      want;
  std::function<void(std::size_t segment, std::uint32_t row,
                     std::expected<std::span<const std::byte>, std::string> logits)>
      take;
};

// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// callers using designated initializers.
struct StepRequest {
  planner::StepShape shape{};
  std::span<const SegmentWork> work{};      // one per segment
  std::span<const std::byte> step_bytes{};  // kStepBytes inputs
  // kSideRows inputs: the rows of a side table each row reads (a source's
  // lookup from the token history, components/component.h side_rows), the
  // step's rows in order.
  std::span<const std::int32_t> side_rows{};
  // After success each owner's positions become past + rows (prefill,
  // decode, score); a verify or a draft leaves them to its Accept (a
  // verify or a drafter's step that would advance is refused).
  bool advance = true;
  StepAhead ahead;
  // Empty for ordinary work, otherwise exactly one permit per segment.
  // Borrowed during RunStep; its transaction retains any queued witnesses.
  std::span<const StepAuthorization> authorization{};
  PromptBatch batch{};  // opaque owned preflight, independent of execution permissions
  // Its greedy owners' head rows read back on request (none: never).
  const HeadRowReadback* readback = nullptr;
  // Optional 1-step-ahead pipelined graph launch hint for plain decode steps.
  struct PipelineHint {
    bool enabled = false;
    std::uint32_t vocab_size = 0;
    std::span<const std::int32_t> stop_tokens{};
    std::array<std::span<const std::int32_t>, 16> next_sample{};
  };
  PipelineHint pipeline{};
  // Borrowed until RunStep returns. The conductor advances by wire_ops on success.
  const providers::PhaseControl* collective_phase = nullptr;
  // Exact bytes from DeviceGraph::constants, keyed by partition-local tensor.
  struct PartitionConstant {
    ir::TensorId tensor;
    std::span<const std::byte> bytes;
  };
  std::span<const PartitionConstant> partition_constants{};
};
// NOLINTEND(readability-redundant-member-init)

struct StepReport {
  std::uint64_t wire_ops = 0;
  RunPath path = RunPath::kEager;
  HostOutputs outputs;  // immutable paid descriptors/payload, by segment
  HostBuffer joined;    // shares the same private paid backing
  // Each segment's confidence rows within its outputs (a confidence
  // drafter's OutputKind::kConfidence, F32 one a row): where they start and
  // their bytes (0: none), so the host reads them typed, never by a size
  // match (WaveOutcome::confidence).
  struct OutputPart {
    std::uint64_t offset = 0, bytes = 0;
  };
  std::array<OutputPart, std::numeric_limits<SlotMask>::digits> confidence{};
  bool captured_first = false;  // captured on its first run (a hinted repeat)
  std::uint32_t built_ahead = 0, cached_ahead = 0;
  bool captured_ahead = false;
  bool prepared_ahead = false;
};

// Why a step did not run. `clean`: no unresolved own-state effects remain,
// so its owners stay usable and the step (or its peers without `slot`) may
// run again. A completed predecessor prefix may already have published.
// Otherwise every owner the step may have written is quarantined. `slot`: the
// one owner that refused (its state could not grow, it is not active), whose
// peers are untouched.
struct StepRefusal {
  std::string what;
  bool clean = true;
  std::optional<std::uint32_t> slot = std::nullopt;
  bool state_refused = false;  // `slot`'s growth was a clean capacity refusal
  // `slot` was refused only backing a joined step's wider reads (its
  // joined alignment, a common read): what it reads alone is backed, so it
  // may step alone with no growth.
  bool widening = false;
  // Authenticated clean resource refusal before any numeric batch child.
  // Diagnostic for whole-batch backoff; it grants no execution authority.
  bool capacity_refused = false;
  // With capacity_refused, the room the refused request lacked when it was
  // refused, when known (kernels::ResourceFailure::short_of, a step's host
  // outputs less what was free then). 0: not known.
  std::uint64_t short_bytes = 0;
};

struct StepLookaheadStats {
  std::uint64_t attempted = 0, built = 0, cached = 0, refused = 0;
  std::uint64_t captured_ahead = 0, captured_first = 0, dropped_ahead = 0, prepared = 0;
  double build_seconds = 0;
};

// One pass of a device-chained greedy autoregressive draft (RunChainedDraft).
// Pass 0 supplies host tokens; later passes receive the previous pass's device
// argmax token per segment on-device without a host synchronization barrier.
struct ChainedDraftPass {
  planner::StepShape shape{};
  std::span<const SegmentWork> work;
  std::span<const StepAuthorization> authorization;
};

struct ChainedDraftReport {
  // Proposed int32_t token for each (pass, segment) in row-major order:
  // tokens[pass * segments + segment], in the shape's ascending slot order.
  std::vector<std::int32_t> tokens;
  // Per-(pass, segment) SampleRecord status (word[1]) when any segment ran
  // sampled; empty for pure greedy chains.
  std::vector<std::int32_t> statuses;
  // Optional top-1 confidence (F32) per (pass, segment) in the same order when
  // every pass emits OutputKind::kConfidence; empty otherwise.
  std::vector<float> confidences;
  std::uint32_t steps = 0;
  std::vector<RunPath> paths;
};

struct ChainedDraftError {
  // True when pre-flight checks declined chaining with zero device work queued,
  // so the caller should fall back cleanly to the unchained per-pass loop.
  bool fallback = false;
  StepRefusal refusal{};
};

// NOLINTNEXTLINE(misc-multiple-inheritance)
// Context for running the first prefill unit across an early-committed
// grouped swap (M6 P5c2; shared with M7 layer-major prefill). Owned by the
// serving layer while an in-flight swap is open; cleared by `finish()`.
struct LayerSwapContext {
  std::shared_ptr<scheduler::GroupLoadProgress> progress;
  std::vector<scheduler::LoadGroup> groups;
  std::size_t commit_after = 0;  // prefix groups already resident & validated at commit
  // Driver-thread callbacks (never called under a catalog lock, D-007).
  std::function<Status(std::size_t group_index)> wait_group;
  std::function<Status(std::size_t group_index)> validate_group;
  // Completes the swap (awaits remaining groups, validates places, runs
  // UndoSwap on post-commit failure, clears this pointer, and refreshes the
  // request lease to the full closure on success).
  std::function<Status()> finish;
  // Telemetry populated by the first sliced prefill unit.
  std::size_t slices_run = 0;
  std::size_t slice_groups_waited = 0;
  double wait_seconds = 0.0;
};

class ModelRunner final : public PagedModel, public SpecializationQuery {
 public:
  using Plans = BasicPlanCache<planner::PlanKey, StepPlanned, 2, StepPlanRuns>;

  static std::expected<std::unique_ptr<ModelRunner>, std::string> Create(
      PagedNode& node, RunnerConfig config, std::unique_ptr<StepSource> source, int owner,
      std::uint32_t stream);
  ModelRunner(const ModelRunner&) = delete;
  ModelRunner& operator=(const ModelRunner&) = delete;
  ModelRunner(ModelRunner&&) = delete;
  ModelRunner& operator=(ModelRunner&&) = delete;
  ~ModelRunner() override;

  // A real retained owner is required for private resource views. Copies of
  // this token retain source, launch, bindings and payer together. Unique-only
  // callers cannot accidentally promise that lifetime.
  std::expected<kernels::ParentResources, kernels::ResourceFailure> KeepResources();
  RunnerOwner RetainedOwner() const;

  // ------------------------------------------------------------ its life

  // Before the node's workspace and Start.
  Status Setup();
  // After the node's Start, before Run.
  Status Register();
  // After the node runs.
  Status Bind();
  // After the node's teardown: plans and recordings, the launch, the
  // runner's memory, the slots' state, the weights. Once.
  Status Release() override;

  std::uint32_t stream() const override { return stream_; }
  const catalog::Closure& fence_closure() const override { return slots_.fence(); }
  std::vector<catalog::ExtentId> managed_extents() const override;

  // What Setup measured (for the node's workspace and the start's guard):
  // the activations and pool the widest step needs, the host bytes a step
  // copies its inputs and outputs through, and what one step's plans hold
  // at once (the lookahead's allowance too).
  std::uint64_t activations_needed() const { return activations_needed_; }
  std::uint64_t pool_needed() const { return pool_needed_; }
  // This model's prefix of each region of the node's shared workspace: its
  // need in whole extents (at least one), within what the node mapped. Its
  // steps are bound to it and its closures name only it, so a pageable
  // workspace brings in only what the running model uses (paged_node.h).
  std::uint64_t activation_bytes() const;
  std::uint64_t pool_bytes() const;
  std::uint64_t host_input_bytes() const { return host_input_bytes_; }
  Status CheckExecutionUse(NumericalUse use) const { return source_->CheckExecutionUse(use); }
  std::expected<std::optional<base::Sha256Digest>, std::string> ExecutionIdentity() const {
    return source_->ExecutionIdentity();
  }
  std::uint64_t plan_floor_bytes() const { return plan_floor_bytes_; }
  std::uint64_t host_plan_floor_bytes() const { return host_plan_floor_bytes_; }
  std::uint64_t device_plan_floor_bytes() const { return device_plan_floor_bytes_; }
  std::uint64_t single_plan_floor_bytes() const { return single_plan_floor_bytes_; }
  std::uint64_t working_set_plan_bytes() const { return working_set_plan_bytes_; }
  std::expected<HostPayment, std::string> PayHostMetadata(std::uint64_t bytes) {
    return node_.PrepayHost(bytes);
  }
  std::expected<StepAhead, std::string> Predict(
      std::span<const std::optional<planner::StepShape>> shapes, std::uint32_t builds = 0,
      bool capture = false, bool prepare = false) {
    return StepAhead::Create(node_, shapes, builds, capture, prepare);
  }
  std::expected<SpecializationChange, SpecializationError> NextSpecializationChange(
      const SpecializationRequest& request) const override {
    if (!ValidSpecializationRequest(request) || request.shape.stage >= slots_.stages() ||
        request.context != slots_.context(request.shape.stage))
      return std::unexpected(SpecializationError::kRequest);
    auto change = source_->NextSpecializationChange(request);
    if (!change) return std::unexpected(change.error());
    if (!ValidSpecializationChange(request, *change))
      return std::unexpected(SpecializationError::kProvider);
    return change;
  }

  SlotLifecycle& slots() { return slots_; }
  const SlotLifecycle& slots() const { return slots_; }
  // Every stage's weight extents, and what one full load of them reads
  // (a serving adapter's view of the weights, D-107).
  std::vector<catalog::ExtentId> weights() const { return weight_extents(); }
  std::vector<catalog::ExtentId> base_weights() const { return base_weight_extents(); }
  const std::vector<StageWeights>& stage_weights() const { return config_.weights; }
  std::uint64_t weight_read_bytes() const;
  // The most rows a verify takes (RunnerConfig::max_verify_rows).
  std::uint32_t max_verify_rows() const { return config_.max_verify_rows; }

  // ------------------------------------------------------------- steps

  // Compile the exact selected shape and admit any additional activation
  // prefix before state preparation or model work. Stable reservation places
  // alone permit construction, never execution. Pool and staging growth are
  // unsupported here and refuse before mutation. A completed request's lease
  // is extended atomically; clean capacity refusal preserves its old closure.
  Status PrepareStep(const planner::StepShape& shape);
  void set_layer_swap(LayerSwapContext* ctx) noexcept { layer_swap_ = ctx; }
  LayerSwapContext* layer_swap() const noexcept { return layer_swap_; }
  using StepResult = std::expected<StepReport, StepRefusal>;
  enum class StateAction { kSelect, kAccept, kDiscard, kSettle };
  using StateCoordinator =
      std::function<Status(StateAction, std::span<const std::uint32_t>, std::uint32_t)>;
  void SetStateCoordinator(StateCoordinator fn) { state_coordinator_ = std::move(fn); }
  bool coordinated() const { return static_cast<bool>(coordinator_); }
  Status ApplyState(StateAction action, std::span<const std::uint32_t> slots,
                    std::uint32_t keep = 0);
  StepResult RunCoordinatedStep(const StepRequest&);
  using StepCoordinator = std::function<StepResult(const StepRequest&)>;
  void SetStepCoordinator(StepCoordinator coordinator) { coordinator_ = std::move(coordinator); }
  // Borrowed until the next plan cache mutation.
  std::expected<const kernels::StepProgram*, std::string> CollectivePlan(
      const planner::StepShape& shape);
  std::expected<StepReport, StepRefusal> RunStep(const StepRequest& request);
  void CancelPipelined();
  Status DrainPipelined(bool discard_if_ran = false);
  static constexpr std::uint64_t kPipeRanFlagOffset = 1024;
  static constexpr std::uint64_t kPipeControlBytes = 2048;

  bool StageHasInPlaceState(std::size_t stage = 0) const noexcept;
  bool RowTablesSupportPipeline() const noexcept;
  bool CanPipelineConditional(const planner::StepShape& shape) const noexcept;
  bool HasPendingPipeline() const {
    return pipelined_.has_value() || completed_pipelined_.has_value();
  }
  std::uint64_t pipelined_hits() const { return pipelined_hits_; }
  std::uint64_t pipelined_skips() const { return pipelined_skips_; }
  std::expected<ChainedDraftReport, ChainedDraftError> RunChainedDraft(
      std::span<const ChainedDraftPass> passes);
  std::uint64_t chained_drafts() const { return chained_drafts_; }
  // A segment's owner admitted to a step on `stage`: active, its rows where
  // the stage's steps may run, and its state backed through every cell the
  // step reads (`past + rows`, or `read_cells` when wider: a common read)
  // at `read_align` (0: the stage's own). Where rows may run:
  // - on the target (stage 0), advancing or not (a verify), from the
  //   slot's committed positions (`past` == SlotLifecycle::positions);
  // - on a drafter, never advancing (drafts commit nothing): from anywhere
  //   its catch-up starts, ending at or past the committed positions (no
  //   step wholly behind them) and within one chunk bound of its stage (its
  //   layout's max_rows) past them; a drafter
  //   whose contract borrows the target's state only while the target's
  //   stage is borrowed (SlotLifecycle::Borrow).
  // Refusal names the slot; peers are untouched. RunStep admits a joined
  // step's owners through what each reads alone first (its rows at its
  // stage's alignment, SlotLifecycle::read_align(stage), as a lone step's
  // segment), then through the step's reads.
  std::expected<void, StepRefusal> Admit(const planner::Segment& segment, std::uint16_t stage,
                                         std::uint32_t read_align, bool advance,
                                         const StepAuthorization* authorization = nullptr);

  // ------------------------------------------------- plans and reclaim

  void ReclaimCandidates(std::uint32_t owner, bool running,
                         std::vector<memory::ReclaimCandidate>& out);
  std::uint64_t Reclaim(memory::ReclaimKind kind, std::uint64_t id);
  // Every plan and recording dropped, only between jobs.
  void DropPlans();
  // R3e2: before `slot`'s state moves to another region, between jobs:
  // refused while a batch or an unproven flight is open; any pipelined step
  // drained.
  Status PrepareMoveOf(std::uint32_t slot);
  // After it moved: every plan that binds its state rebound to the new
  // addresses where it is a shared plan (J1c), else dropped; their
  // recordings, which hold the old addresses, dropped; every shared
  // program bound for an assignment with it rebound at its next bind; the
  // completed route and prepared commits binding it forgotten, as
  // DropPlans forgets them.
  void RebindPlansOf(std::uint32_t slot);
  // Finishes a deferred SlotProgram rebind (Ensure + TakeTensors +
  // BindPrepared/CheckPorts) before a cached plan is used or captured.
  bool FinishRebind(Plans::Entry& entry);
  // Destroys recorded graphs retired by RebindPlansOf and uncharges their
  // bytes. When `only_while_pending` is true, destroys one at a time while
  // the current DirectStep's GPU fence remains pending.
  bool has_retired_graphs() const noexcept { return !retired_graphs_.empty(); }
  void DrainRetiredGraphs(bool only_while_pending = false);
  const Plans& plans() const { return plans_; }
  const GraphStats& graph_stats() const { return graph_stats_; }
  const Coverage& coverage() const { return coverage_; }
  const StepLookaheadStats& lookahead_stats() const { return lookahead_; }
  const PlanShareStats& share_stats() const { return share_stats_; }
  // Plans across slots on or off for plans made from now on (plans already
  // made are kept; DropPlans drops them), between jobs.
  void set_share_plans(bool on);
  bool has_commit_places(std::uint16_t stage) const {
    return stage < commit_places_.size() && !commit_places_[stage].empty();
  }
  bool can_batch_commit(std::uint16_t stage) const { return CanBatchCommit(stage); }

  struct PrewarmItem {
    planner::StepShape shape;
    // Which graph variant to pre-capture (when graphs are enabled and the
    // program is capturable and non-routed):
    //   kNone: lower/bind plan only (populates plans_ and shared_)
    //   kFull: capture entry->runs[0] with staged input copies + output copies
    //          (or commit staging for Phase::kCommit)
    //   kBody: capture entry->runs[1] with empty inputs/outputs (used by
    //          RunChainedDraft)
    enum class Capture : std::uint8_t { kNone, kFull, kBody };
    Capture capture = Capture::kNone;
  };
  struct PrewarmReport {
    std::uint32_t planned = 0;
    std::uint32_t captured = 0;
    std::uint32_t skipped = 0;
    double seconds = 0;
    std::string first_skip;
    bool stopped = false;  // `stop` asked before every item was tried
  };
  // Post-bind startup prewarm: lowers and optionally pre-captures canonical
  // hot shapes within plan_floor_bytes_ / host floor headroom plus a bounded
  // slice of free node budget headroom (never triggering reclaims or starving
  // tight discrete GPUs). Returns an error and faults the runner if a hard
  // capture error leaves the launch context in an unknown state.
  // `stop`, when given, is asked before each item, and again between an
  // item's lowering and its capture (M6 P5b): true ends the prewarm there
  // (`stopped`), what it built kept (a lowered plan without its graph
  // too); a later call resumes, every item already built found as such
  // (M6 P5's deferred prewarm).
  std::expected<PrewarmReport, std::string> PrewarmHotPlans(std::span<const PrewarmItem> items,
                                                            const std::function<bool()>& stop = {});
  // After Setup: every greedy target step it measured keeps the head logits
  // its device choices came from, so a step's HeadRowReadback can read any
  // of its greedy owners' rows (into staging that holds one).
  bool retains_head_rows() const { return retains_head_rows_; }
  // Setup measured hidden steps (a setup shape with Segment::hidden): one
  // published final-norm row's bytes (width × 4); 0 when none was measured,
  // so a hidden prompt would step unmeasured shapes and is refused.
  std::uint64_t hidden_row_bytes() const { return hidden_row_bytes_; }
  // Setup measured steps with injected rows (Segment::embeds): one
  // injected row's bytes (the embedding's width × 4); 0 when none was, so
  // a prompt with injected rows would step unmeasured shapes and is refused.
  std::uint64_t embeds_row_bytes() const { return embeds_row_bytes_; }
  // Number of mid-layer additive residual injection slices (DeepStack) measured
  // on stage 0's injected-row shapes (0 for models without mid-layer injection).
  std::uint32_t layer_embeds_count() const { return layer_embeds_count_; }
  // The most sections a setup-measured target step's positions input has:
  // above 1, the target rotates by multi-section positions (M-RoPE), which
  // a media prompt's grids (SegmentWork::rotary) must place.
  std::uint32_t rotary_sections() const { return rotary_sections_; }
  // Whether a setup-measured target step reads block positions (QSA's
  // block keys, which place blocks by cell): its steps refuse a rotary
  // map, so a media prompt placed by grids is refused before any work.
  bool reads_block_positions() const { return reads_block_positions_; }
  std::uint32_t head_rows(std::uint16_t stage = 0) const {
    return stage < stage_facts_.size() ? stage_facts_[stage].head_rows : 0U;
  }
  bool head_supports_label_gather(std::uint16_t stage = 0) const {
    return stage < stage_facts_.size() && stage_facts_[stage].head_supports_label_gather;
  }
  bool graphs() const { return programs_.runs().graphs(); }
  void set_graphs(bool on) { programs_.runs().set_graphs(on); }
  // Its counts, as one JSON object (the runtime's report).
  std::string phase_report_json() const;
  std::string report_json() const;
  std::string plan_report() const;
  void ReportPlans(const kernels::PlanRecordSink& sink) const;
  // The oldest committed position whose target feature `stage`'s tap
  // (model::FeatureTap) still holds for `slot`: a catch-up's first row may
  // read from there on (EmitFeatureCopies). None: the stage has no tap, or
  // it holds nothing of the slot's.
  std::optional<std::uint32_t> OldestTapFeature(std::uint32_t slot, std::uint16_t stage) const;
  // The slot's tap bookkeeping on every stage (engine/tap_rows.h). A restore
  // forgets it with the carried features (content_changed), since the tap's
  // cells it describes are replaced; RestoreTapRows puts back what
  // SaveTapRows recorded when the restored state is exactly the one captured
  // with it (the same committed positions), so the next draft catches up from
  // the same target features as it would have at the capture.
  SlotTapRows SaveTapRows(std::uint32_t slot) const;
  Status RestoreTapRows(std::uint32_t slot, const SlotTapRows& saved);
  // Whether `stage`'s steps read their owners' token histories (side-row
  // lookups): a step of a stage that does not needs none.
  bool ReadsHistory(std::uint16_t stage) const;
  // Whether everything that reads the stage's history by token ID maps a
  // media row's key (its side rows; row tables are addressed through them).
  bool HistoryTakesMedia(std::uint16_t stage) const;
  // Whether the stage's side rows are the caller's alone (StepSource::
  // SideRowsAreCallers): every step of it carries SegmentWork::side.
  bool SideRowsAreCallers(std::uint16_t stage) const { return source_->SideRowsAreCallers(stage); }
  // A step or routed flight whose end is unproven, retained until a fence of
  // the runner's stream (AcknowledgeFence, RetireAfterFence), or a row
  // table's stalled reads, until their completions are harvested.
  bool unproven() const noexcept;

 private:
  friend class StepTransaction;
  friend class llmp::test_support::RoutedComponentInspection;
  friend class PromptBatchInventory;
  friend class PromptBatch;
  friend class DecodingOrchestrator;
  std::expected<void, StepRefusal> CheckAdmission(const planner::Segment& segment,
                                                  std::uint16_t stage, bool advance,
                                                  const StepAuthorization* authorization);
  ModelRunner(PagedNode& node, RunnerConfig config, std::unique_ptr<StepSource> source, int owner,
              std::uint32_t stream);
  static SlotLifecycleOptions LifecycleOptions(ModelRunner* self, SlotLifecycleOptions options);
  // Each slot's stages' verify snapshots and commits (max_verify_rows).
  Status SetupSnapshots();
  Status SetupCommits();
  Status SetupRowTables();
  struct CommitItem {
    std::uint32_t slot = 0;
    std::uint32_t keep = 0;
  };
  bool CanBatchCommit(std::uint16_t stage) const {
    return stage < stage_facts_.size() && stage < commit_places_.size() &&
           stage_facts_[stage].runtime_keep_commit && !commit_places_[stage].empty() &&
           config_.max_verify_rows != 0 && config_.max_verify_rows <= 16;
  }
  Status PrepareCommit(std::uint32_t slot, std::uint16_t stage, std::uint32_t keep);
  LiveState::Queued QueueCommit(std::uint32_t slot, std::uint16_t stage,
                                providers::NativeStream stream);
  Status PrepareBatchedCommit(std::uint16_t stage, std::span<const CommitItem> items);
  LiveState::Queued QueueBatchedCommit(std::uint16_t stage, providers::NativeStream stream);
  // Each slot's carried features on each stage whose steps return them
  // (`carry_bytes` by stage, from the setup shapes' programs).
  Status SetupCarry(std::span<const std::uint64_t> carry_bytes);
  // Per-slot VRAM stash for sampled draft logits and GPU speculative verify
  // descriptor/output buffers (BP-20).
  Status SetupSampledDrafts();
  std::uint64_t DraftLogitsAddress(std::uint32_t slot, std::uint32_t row) const;
  // The device copies filling a step's kFeatures input from where each
  // segment's work names it.
  std::expected<std::vector<RunCopy>, std::string> FeatureCopies(
      const kernels::StepProgram& program, const StepRequest& request) const;
  // The device copies carrying each segment's next features (a drafter
  // head's) to its slot's carry on the step's stage.
  // And each hidden segment's rows to its consumer's port (HiddenWrite),
  // after the step's graph like the carries.
  std::expected<std::vector<RunCopy>, std::string> CarryCopies(const kernels::StepProgram& program,
                                                               const StepRequest& request) const;
  Status EmitFeatureCopies(const kernels::StepProgram& program, const StepRequest& request,
                           CopySink& copies) const;
  Status EmitCarryCopies(const kernels::StepProgram& program, const StepRequest& request,
                         CopySink& copies) const;
  std::uint64_t CarryAddress(std::uint32_t slot, std::size_t stage) const;
  void ForgetCarry(std::uint32_t slot);
  TapRows HeldTapRows(std::uint32_t slot, std::size_t stage) const;
  std::expected<std::vector<RunCopy>, std::string> TapCarries(
      const planner::StepShape& shape) const;
  Status EmitTapCarries(const planner::StepShape& shape, CopySink& copies) const;

  // A step's plan key: KeyOf a new one (a plan being added), FillKey into
  // one whose storage a lookup reuses (lookup_key_).
  std::expected<planner::PlanKey, std::string> KeyOf(const planner::StepShape& shape) const;
  void NormalizeKeyShape(const planner::StepShape& shape, planner::StepShape& into) const;
  Status FillKey(const planner::StepShape& shape, planner::PlanKey& key,
                 bool fixed_capacity = false) const;
  kernels::Addresses AddressesFor(const planner::StepShape& shape, bool measuring,
                                  std::uint64_t measuring_activation_floor = 0) const;
  std::expected<void, std::string> CheckShape(const planner::StepShape& shape) const;
  // A plan found, or built, bound, checked and cached.
  Status EnsureActivationBytes(std::uint64_t bytes, bool* capacity = nullptr);
  std::expected<Plans::Entry*, std::string> Planned(const planner::StepShape& shape);
  // A plan built ahead (or now) bound, checked and cached; `transfer` hands
  // its lookahead grant to the cache's charge.
  std::expected<Plans::Entry*, std::string> Install(const planner::StepShape& shape,
                                                    std::unique_ptr<StepPlanned> planned,
                                                    double seconds,
                                                    const std::function<void()>& transfer,
                                                    bool keep = true);
  // Plans across slots (plan_share.h). Share: a plan for `shape` made from
  // the kept program of another assignment of it, bound and checked; null
  // when none is kept or it cannot be (the caller lowers one). Keep: a
  // lowered program made the shared program of `shape`'s assignments, if it
  // is rebindable (left as it is otherwise).
  Plans::Entry* Share(const planner::StepShape& shape);
  void Keep(const planner::StepShape& shape, StepPlanned& planned, double seconds);
  // A key with each segment's slot replaced by its ordinal: its plan's
  // identity across assignments.
  static planner::PlanKey SlotFree(planner::PlanKey key);
  // What a lowering for `shape`'s slots reads of their addresses beyond
  // their offsets: each slot region's (each stage's state, each commit
  // buffer's rows) residue modulo the reservation alignment. Assignments
  // with equal residues lower identically but for the addresses bound.
  std::vector<std::uint64_t> Residues(const planner::StepShape& shape) const;
  std::expected<Copies, std::string> OutputCopies(const kernels::StepProgram& program) const;
  static std::expected<Copies, std::string> OutputCopies(const kernels::StepProgram& program,
                                                         std::byte* staging, std::uint64_t bytes);
  std::vector<catalog::ExtentId> weight_extents() const;
  struct RoutedState;
  struct RoutedFlight;
  struct RowTableState;
  std::expected<std::shared_ptr<RoutedFlight>, std::string> PrepareBatchRouting(
      Plans::Entry& planned, const kernels::ExecutionResources& resources,
      std::span<std::byte> pinned, StepRuns& execution, StepPlanRuns& runs,
      std::size_t input_copies, std::size_t output_copies, std::size_t carry_copies);
  Status BeginRouted(kernels::StepProgram& program, StepPlanRuns& runs, const Copies& inputs,
                     const Copies& outputs, const Copies& carries, bool capture,
                     std::shared_ptr<RoutedFlight> prepared = {}, const PromptBatch& batch = {});
  void ForgetRouted(bool retired);
  void ForgetCompletedRouting();
  // Private test-support observation of already completed retained host copies.
  // This grants no routed access token or execution authority.
  std::expected<std::pair<std::uint64_t, std::span<const std::int32_t>>, std::string>
  CompletedRoute(const kernels::RoutedProgram& program, std::size_t group) const;
  StepQueued QueueRoutedPrefix(providers::NativeStream native);
  Status ContinueRouted(RunPath& path, const std::shared_ptr<StepTransaction>& transaction);
  Status MeasureRouting(const kernels::StepProgram& program);
  Status FinishRoutingSetup();
  std::uint64_t RoutedPinnedBytes() const;
  Status CheckRouting(const kernels::StepProgram& program) const;
  Status CheckRoutingSource() const;
  Status CheckRoutingBindings(const kernels::StepProgram& program) const;
  static Status CheckPorts(const planner::StepShape& shape, const kernels::StepProgram& bound);
  Status CheckRoutedWeightBindings(std::span<const kernels::RoutedWeight> reads) const;
  std::vector<catalog::ExtentId> base_weight_extents() const;
  std::shared_ptr<RoutedState> routed_;
  // The step transaction under way (or whose end is unproven) and a routed
  // step's flight (unproven_work.h). Each goes when its own retirement
  // proves its end (ReleaseRetired); one left unproven, only with a fence of
  // the runner's stream (AcknowledgeFence, RetireAfterFence).
  StepCoordinator coordinator_;
  StateCoordinator state_coordinator_;
  RetainedFlight<StepTransaction> step_flight_;
  RetainedFlight<RoutedFlight> routed_flight_;
  // Whether a retained step's end is unproven, or a routed flight is held.
  bool flights_unproven() const noexcept;
  // Whether a target's verify saves in, or commits, a slot's stage.
  bool Verifies(std::uint32_t slot, std::size_t stage) const;
  // The cells an owner of `past` positions and `rows` rows reads alone on
  // `stage` (a stage that reads frozen, through `past` only): their read
  // class at the stage's alignment and the slots' read buckets
  // (execution::ReadCellsFor, as WaveComposer::LoneRead).
  std::uint32_t LoneRead(std::size_t stage, std::uint32_t past, std::uint32_t rows) const;
  // Its steps read only the cells before their rows (model::ReadsFrozen).
  bool Frozen(std::size_t stage) const { return frozen_.at(stage); }

  Status RetireAfterFence(const FenceProof& proof) override;
  Status AcknowledgeFence(const FenceProof& proof) override;
  // The fence-proven flights cleared, and every row table's landed stalled
  // reads settled.
  void ClearAfterFence(const FenceProof& proof);
  // A row table's stalled reads (RowTableState::reads_unproven): every
  // completion its ring has harvested without waiting and discarded (their
  // tokens are an earlier plan's), and the mark cleared once none is left
  // in flight. Whether the table may read again.
  static bool SettleRowReads(RowTableState& table);
  void RetireRoot();
  friend class RunnerOwner;
  struct Lifetime;
  struct ResourceLease;
  PromptBatch::Data* batch_active_ = nullptr;  // serialized paid batch, never a caller marker
  Lifetime* lifetime_ = nullptr;               // owned by the intrusive root containing this runner
  std::atomic<std::size_t> resource_leases_{0};  // each lease owns its root

  PagedNode& node_;
  RunnerConfig config_;
  std::unique_ptr<StepSource> source_;
  int owner_;
  std::uint32_t stream_;
  SlotLifecycle slots_;
  RunnerMemory memory_;
  ProgramLifecycle programs_;
  // Dead recordings moved out by RebindPlansOf, kept charged in
  // programs_.account() until drained during a pending GPU step, on charge
  // pressure, reclaimed (offered as kGraph with restore_seconds = 0), on
  // DropPlans/Release, or before ~ModelRunner destroys `programs_`.
  static constexpr std::uint64_t kRetiredGraphIdBit = std::uint64_t{1} << 63U;
  struct RetiredGraph {
    std::unique_ptr<kernels::Recorded> graph;
    std::unique_ptr<kernels::RoutedRecording> routed;
    std::uint64_t id = 0;  // kRetiredGraphIdBit | group serial (shared across one variant's parts)
    std::uint64_t bytes = 0;  // attached to the first-pushed (last-popped) part of the group
  };
  std::uint64_t next_retired_id_ = 1;
  std::vector<RetiredGraph> retired_graphs_;
  // Plans across slots: each kept program by its slot-free key (SlotFree),
  // alive while a plan holds it. Declared before the plans, which outlive
  // neither.
  PlanShareStats share_stats_;
  bool share_plans_ = true;
  std::unordered_map<planner::PlanKey, std::weak_ptr<SharedProgram>> shared_;
  Plans plans_;
  planner::PlanKey key_base_;
  planner::PlanKey lookup_key_;  // Planned's, reused

  std::uint64_t activations_needed_ = 0;
  std::uint64_t pool_needed_ = 0;
  // The launch's lane slices (RunnerConfig::size_lanes): each lane's scratch
  // and their reserve at the pool's end.
  std::uint64_t lane_scratch_ = 0, launch_pool_reserve_ = 0;
  std::uint64_t host_input_bytes_ = 0;
  std::uint64_t single_plan_floor_bytes_ = 0;
  std::vector<std::uint64_t> single_stage_plan_floor_bytes_;
  std::uint64_t working_set_plan_bytes_ = 0;
  std::uint64_t plan_floor_bytes_ = 0;
  std::uint64_t host_plan_floor_bytes_ = 0;
  std::uint64_t device_plan_floor_bytes_ = 0;
  void* inputs_staging_ = nullptr;
  std::uint64_t inputs_staging_bytes_ = 0;
  std::byte* outputs_staging_ = nullptr;
  std::uint64_t outputs_staging_bytes_ = 0;
  // 1-step-ahead pipelined decode resources (ping-pong slot 1 + device guard).
  struct PipeHostControl {
    std::array<providers::ConditionalRelayParams, 2> params{};
    std::array<std::uint32_t, 2> ran_flag{};
    std::array<std::atomic<std::uint32_t>, 2> cancel_flag{};
  };
  PipeHostControl* pipe_host_ctrl_ = nullptr;
  std::array<std::uint64_t, 2> pipe_cancel_dev_addr_{};
  std::byte* pipe_inputs_ = nullptr;
  std::uint64_t pipe_inputs_bytes_ = 0;
  std::byte* pipe_outputs_ = nullptr;
  std::uint64_t pipe_outputs_bytes_ = 0;
  Mapped pipe_dev_ctrl_;
  struct PipelinedStep {
    planner::StepShape shape{};
    Plans::Entry* entry = nullptr;
    std::uint8_t staging_slot = 0;
    bool advance = true;
    PagedNode::PendingJob pending{};
    Copies outputs;
    std::array<std::uint64_t, 16> segment_output_bytes{};
    std::uint64_t joined_output_bytes = 0;
    bool has_expected_tokens = false;
    std::array<std::int32_t, 16> expected_tokens{};
    std::array<std::vector<std::int32_t>, 16> staged_sample{};
  };
  struct CompletedPipelinedStep {
    planner::StepShape shape{};
    bool advance = true;
    std::vector<std::byte> output_bytes;
    std::array<std::uint64_t, 16> segment_output_bytes{};
    std::uint64_t joined_output_bytes = 0;
    std::vector<std::pair<std::uint32_t, std::uint64_t>> output_layout;
    bool has_expected_tokens = false;
    std::array<std::int32_t, 16> expected_tokens{};
    std::array<std::vector<std::int32_t>, 16> staged_sample{};
  };
  void QuarantinePipelineShape(const planner::StepShape& shape);
  void DiscardPipelinedShape(const planner::StepShape& shape);
  std::optional<PipelinedStep> pipelined_;
  std::optional<CompletedPipelinedStep> completed_pipelined_;
  std::uint64_t pipelined_hits_ = 0;
  std::uint64_t pipelined_skips_ = 0;
  bool retains_head_rows_ = false;        // Setup's: HeadRowReadback works
  std::uint64_t hidden_row_bytes_ = 0;    // Setup's: hidden_row_bytes()
  std::uint64_t embeds_row_bytes_ = 0;    // Setup's: embeds_row_bytes()
  std::uint32_t layer_embeds_count_ = 0;  // Setup's: layer_embeds_count()
  std::uint32_t rotary_sections_ = 0;     // Setup's: rotary_sections()
  bool reads_block_positions_ = false;    // Setup's: reads_block_positions()
  Mapped snapshots_;                      // every slot's stages' verify snapshots
  struct CommitPlace {
    CommitBuffer buffer;
    std::uint64_t offset = 0;
  };
  std::vector<std::vector<CommitPlace>> commit_places_;  // by stage
  Mapped commit_saves_;
  void* commit_staging_ = nullptr;
  std::uint64_t commit_staging_stride_ = 0;
  struct PreparedCommit {
    Plans::Entry* plan = nullptr;  // protected by the job's PlanStep
    Copies copies;
    bool capture = false;
  };
  std::vector<PreparedCommit> prepared_commits_;          // by slot, then stage
  std::vector<PreparedCommit> prepared_batched_commits_;  // by stage
  struct RowTableState {
    RunnerConfig::RowTable config;
    PleTable table;
    std::uint32_t shard = 0;
    artifact::FileDescriptor external_fd;
    std::uint64_t capacity = 0;
    Mapped slots;
    // Single contiguous pinned allocation holding:
    //   [0, landing_bytes) : primary/prefill landing buffer
    //   [landing_bytes, landing_bytes + prefetch_landing_bytes) : decode/verify prefetch A
    //   [landing_bytes + prefetch_landing_bytes, landing_bytes + 2*prefetch_landing_bytes) : B
    //   [cache_offset, cache_offset + cache_bytes) : 4-KiB block cache
    // All offsets written into `sources` are relative to `buffer_base` so
    // GatherPleRows reads directly from either the active landing or the cache.
    void* buffer_allocation = nullptr;  // raw owner retained if a read stalls
    std::byte* buffer_base = nullptr;
    std::uint64_t landing_bytes = 0;
    std::uint64_t prefetch_landing_bytes = 0;
    std::uint64_t landing_offset = 0;
    std::uint64_t prefetch_landing_offset = 0;
    std::uint64_t alt_prefetch_landing_offset = 0;
    std::uint64_t active_landing_offset = 0;
    std::uint64_t cache_offset = 0;
    PleBlockCache block_cache;
    std::uint32_t* block_slots = nullptr;
    std::uint64_t block_slots_count = 0;
    std::uint64_t buffer_dev_addr = 0;
    std::uint64_t block_slots_dev_addr = 0;
    PleBlockCache::StepPlan resolved_step;
    bool step_used_cache = false;
    bool step_from_prefetch = false;
    bool pending_cache_insert = false;
    bool pending_prefetch_warm = false;
    std::uint64_t pending_warm_landing_offset = 0;
    std::uint64_t* sources = nullptr;
    std::uint32_t* count = nullptr;
    std::unique_ptr<providers::Storage> storage;
    PleRowReadAhead read_ahead;
    PleRowReadAhead prefetch_ahead;
    PleRowPlan prefetched_plan{};
    std::optional<PleRowPlan> pending_prefetch_plan;
    bool prefetch_ready = false;
    std::uint8_t prefetch_age = 0;
    // A read gave up with reads still in flight (ReadPleRows): nothing may
    // reuse the ring or the landing until their completions are harvested.
    // Only that harvest proves them (SettleRowReads), never a stream fence.
    bool reads_unproven = false;

    std::byte* landing() const noexcept {
      return buffer_base != nullptr ? buffer_base + landing_offset : nullptr;
    }
    std::byte* prefetch_landing() const noexcept {
      return buffer_base != nullptr ? buffer_base + prefetch_landing_offset : nullptr;
    }
  };
  std::vector<std::unique_ptr<RowTableState>> row_tables_;
  struct DeferredPlePrefetch {
    std::uint16_t stage = 0;
    std::span<const std::int32_t> tokens;
    std::size_t current_end = 0;
    std::size_t upcoming_rows = 0;
    bool active = false;
  };
  DeferredPlePrefetch deferred_ple_prefetch_;
  // Every slot's carried features (by slot, then stage: carry_offset_ and
  // carry_bytes_ by stage, carry_stride_ a slot) and the rows each holds.
  Mapped carry_;
  std::vector<std::uint64_t> carry_offset_, carry_bytes_;
  std::uint64_t carry_stride_ = 0;
  std::uint64_t carry_used_ = 0;
  std::vector<std::uint32_t> carry_rows_;  // by slot, then stage
  // Device-native sampled drafting & GPU speculative rejection verification.
  Mapped draft_logits_;
  std::uint64_t draft_logits_row_bytes_ = 0;
  std::vector<std::uint64_t> draft_logits_stashed_bytes_;  // by slot, then row
  Mapped sampled_verify_dev_;
  std::uint64_t sampled_verify_out_offset_ = 0;
  std::uint32_t sampled_verify_capacity_ = 0;
  std::byte* sampled_verify_desc_host_ = nullptr;
  std::byte* sampled_verify_out_host_ = nullptr;
  std::uint64_t chained_drafts_ = 0;
  std::vector<TapRows> tap_rows_, previous_tap_rows_;  // per-row taps; by slot, then stage
  std::vector<bool> frozen_;                           // by stage
  std::vector<StageExecutionFacts> stage_facts_;       // by stage, queried at Setup
  // RunnerConfig::kernel_memory's mappings (each at a stable address).
  std::vector<std::unique_ptr<Mapped>> kernel_mapped_;
  bool prepared_ = false;      // RunnerConfig::prepare was called
  std::vector<bool> commits_;  // by slot, then stage: a commit is set

  GraphStats graph_stats_;
  // Diagnostic (S1b-2m): captures by stage and phase (stage << 8 | phase),
  // the deltas of graph_stats_ across each attributed capture site.
  struct PhaseGraphs {
    std::uint64_t captured = 0;
    double seconds = 0;  // capturing and instantiating
    std::int64_t memory_bytes = 0;
  };
  std::map<std::uint32_t, PhaseGraphs> phase_graphs_;
  // A stage and phase's key in phase_graphs_; attributes the recordings made
  // since `before` to `phase` (a capture site: the step's, the look-ahead's,
  // a commit's or a routed continuation's).
  // A prefill-phase step joining a verify reports as phase 0x80.
  static constexpr std::uint32_t kJoinedVerify = 0x80;
  static std::uint32_t PhaseKey(const planner::StepShape& shape);
  void AttributeGraphs(const GraphStats& before, std::uint32_t phase);
  Coverage coverage_;
  kernels::PlanCoverage setup_plan_coverage_{};
  std::uint64_t measured_plan_shapes_ = 0;
  void ObservePlanCoverage(const kernels::StepProgram& program);
  static void EmitPlanReport(const Plans::Entry& entry, const kernels::PlanRecordSink& sink);
  StepLookaheadStats lookahead_;
  bool setup_ = false, registered_ = false, bound_ = false, closing_ = false, released_ = false;
  // The workspace Bind bound (its activations' and pool's bases): a plan
  // is built only over it (PagedNode::MapModelWorkspace or
  // ReleaseModelWorkspace under a bound runner would move it).
  std::uint64_t bound_activations_ = 0, bound_pool_ = 0;
  LayerSwapContext* layer_swap_ = nullptr;
};

}  // namespace llmp::engine

#endif  // LLMP_ENGINE_MODEL_RUNNER_H_
