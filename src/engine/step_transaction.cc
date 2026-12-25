// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "engine/step_transaction.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <format>
#include <functional>
#include <limits>
#include <list>
#include <map>
#include <new>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "components/input_values.h"
#include "components/step.h"
#include "engine/batch_execution.h"
#include "engine/copy_sink.h"
#include "engine/prefill_lookahead.h"
#include "engine/step_inputs.h"
#include "engine/support.h"
#include "execution/sampling.h"
#include "kernels/paging/paging.h"
#include "model/state_contract.h"
#include "providers/collective_schedule.h"
#include "providers/device_runtime.h"
#include "providers/storage.h"

namespace llmp::engine {
namespace {
namespace pl = planner;
namespace kn = kernels;
namespace sc = scheduler;
using step_inputs::WriteComputed;
using step_inputs::WriteRows;
using support::Error;

// Each runner's draft head rows read back, by slot. Per runner, not one
// for the thread: another model's speculative wave may run on this thread
// from a step hook inside this runner's wave (M6 P4c's overlapped lanes),
// enabling and ending its own. A list: an entry stays where it is while
// another's is added (the readback below holds it across a step).
struct DraftReadback {
  const ModelRunner* runner = nullptr;
  std::array<std::vector<float>, 16> by_slot{};
  std::array<bool, 16> ready{};
};
thread_local std::list<DraftReadback> g_draft_readbacks;

DraftReadback* FindDraftReadback(const ModelRunner& runner) {
  const auto found = std::ranges::find(g_draft_readbacks, &runner, &DraftReadback::runner);
  return found == g_draft_readbacks.end() ? nullptr : &*found;
}
}  // namespace

void SetDraftLogitsReadback(ModelRunner* runner, bool enabled) {
  if (runner == nullptr) return;
  if (!enabled) {
    std::erase_if(g_draft_readbacks, [&](const DraftReadback& r) { return r.runner == runner; });
  } else if (FindDraftReadback(*runner) == nullptr) {
    g_draft_readbacks.push_back({.runner = runner});
  }
}

bool DraftLogitsReadbackEnabled(const ModelRunner& runner) {
  return FindDraftReadback(runner) != nullptr;
}

bool TakeDraftLogitsReadback(const ModelRunner& runner, std::uint32_t slot,
                             std::vector<float>& out) {
  DraftReadback* readback = FindDraftReadback(runner);
  if (readback == nullptr || slot >= readback->ready.size() || !readback->ready[slot]) {
    return false;
  }
  readback->ready[slot] = false;
  out = std::move(readback->by_slot[slot]);
  return !out.empty();
}

namespace {
// A prepared batch step's host inputs. A history counts by its length: what
// the step reads of it (its side rows) is derived again and compared
// (PreparedInputsMatch), never hashed whole.
base::Sha256Digest HostInputIdentity(const StepRequest& request) {
  base::Sha256 hash;
  const auto bytes = [&](std::span<const std::byte> values) {
    const auto count = std::uint64_t{values.size()};
    hash.Update(std::as_bytes(std::span(&count, 1)));
    hash.Update(values);
  };
  bytes(request.step_bytes);
  bytes(std::as_bytes(request.side_rows));
  for (const auto& work : request.work) {
    bytes(std::as_bytes(work.tokens));
    bytes(work.bytes);
    bytes(std::as_bytes(work.side));
    const auto history = std::uint64_t{work.history.size()};
    hash.Update(std::as_bytes(std::span(&history, 1)));
    const std::array<std::uint32_t, 2> feature{static_cast<std::uint32_t>(work.feature.kind),
                                               work.feature.position};
    bytes(std::as_bytes(std::span(feature)));
    // A hidden step's port and writes, and injected rows (their places,
    // values or device ranges), spans and rotary positions: a prepared
    // batch step's copies and staging follow them.
    const std::array<std::uint64_t, 3> port{work.port.address, work.port.bytes,
                                            static_cast<std::uint64_t>(work.port.owner)};
    bytes(std::as_bytes(std::span(port)));
    bytes(std::as_bytes(work.writes));
    for (const InjectedRows& r : work.injected) {
      const std::array<std::uint64_t, 5> at{r.first, r.rows, r.device, r.device_bytes,
                                            static_cast<std::uint64_t>(r.owner)};
      bytes(std::as_bytes(std::span(at)));
      // Host values are borrowed unchanged for the step (InjectedRows'
      // contract): their place and size name them, not a hash of bytes.
      const std::array<std::uint64_t, 2> values{reinterpret_cast<std::uintptr_t>(r.values.data()),
                                                r.values.size_bytes()};
      bytes(std::as_bytes(std::span(values)));
    }
    bytes(std::as_bytes(work.spans));
    bytes(std::as_bytes(work.packed_lengths));
    bytes(std::as_bytes(work.positions));
    bytes(std::as_bytes(work.output_rows));
    bytes(std::as_bytes(work.q_tags));
    bytes(std::as_bytes(work.cell_tags));
    bytes(std::as_bytes(work.label_ids));
    bytes(std::as_bytes(work.rotary));
    bytes(std::as_bytes(work.sample));
    const std::array<std::int64_t, 4> samp_meta{work.draft_stash_row, work.sampled_verify ? 1 : 0,
                                                work.sampled_verify_neural_rows,
                                                work.sampled_verify_vocab};
    bytes(std::as_bytes(std::span(samp_meta)));
    bytes(std::as_bytes(work.sampled_verify_drafts));
  }
  return hash.Finish();
}
constexpr std::uint32_t PhaseBit(pl::Phase phase) {
  return std::uint32_t{1} << static_cast<std::uint32_t>(phase);
}

std::unexpected<StepRefusal> Refused(std::string what, bool clean = true,
                                     std::optional<std::uint32_t> slot = std::nullopt) {
  return std::unexpected(StepRefusal{.what = std::move(what), .clean = clean, .slot = slot});
}
}  // namespace

std::expected<void, StepRefusal> StepTransaction::Validate(const StepRequest& request) const {
  if (runner_.routed_flight_.held())
    return Refused("a routed step retains unproven effects", false);
  if (!runner_.bound_ || runner_.released_ || runner_.closing_)
    return Refused("the model runner is not bound");
  const pl::StepShape& shape = request.shape;
  if (auto checked = runner_.CheckShape(shape); !checked) return Refused(checked.error());
  if (request.work.size() != shape.segments.size()) {
    return Refused("a step's work does not match its segments");
  }
  if (!request.authorization.empty() && request.authorization.size() != shape.segments.size())
    return Refused("a step's authorization does not match its segments");
  for (const auto& future : request.ahead.shapes()) {
    if (future && future->phase == pl::Phase::kCommit)
      return Refused("commits are internal and cannot be lookahead steps");
  }
  const bool verify = shape.phase == pl::Phase::kVerify;
  if (shape.phase == pl::Phase::kCommit) return Refused("commits run only after a verify's Accept");
  if (verify && (shape.stage != 0 || request.advance)) {
    return Refused("a verify runs on the target and leaves its rows to their Accept");
  }
  const auto check_verify_rows = [&](const pl::Segment& s) {
    const bool seg_verify = verify || s.origin_phase == pl::Phase::kVerify;
    return seg_verify &&
           (runner_.config_.max_verify_rows == 0 || s.rows > runner_.config_.max_verify_rows);
  };
  if (std::ranges::any_of(shape.segments, check_verify_rows)) {
    return Refused(
        std::format("the runner verifies at most {} rows", runner_.config_.max_verify_rows));
  }
  if (shape.stage != 0 && request.advance) {
    return Refused("a drafter's step never commits positions");
  }
  return ValidateAuthorization(request, request.authorization);
}

std::expected<void, StepRefusal> StepTransaction::ValidateAuthorization(
    const StepRequest& request, std::span<const StepAuthorization> authorization) const {
  const auto& shape = request.shape;
  const bool mixed_origin = std::ranges::any_of(
      shape.segments, [](const pl::Segment& s) { return s.origin_phase.has_value(); });
  for (std::size_t segment_index = 0; segment_index < shape.segments.size(); ++segment_index) {
    const auto& segment = shape.segments[segment_index];
    const auto* permit = authorization.empty() ? nullptr : &authorization[segment_index];
    const auto& feature = request.work[segment_index].feature;
    if (mixed_origin && (!permit || permit->part_ == StepAuthorization::Part::kNone)) {
      return Refused("mixed-origin step requires an execution permit for every owner", true,
                     segment.slot);
    }
    if (permit && permit->part_ != StepAuthorization::Part::kNone &&
        (permit->runner_ != &runner_ || permit->slot_ != segment.slot ||
         permit->stage_ != shape.stage ||
         permit->phase_ != segment.origin_phase.value_or(shape.phase) ||
         permit->past_ != segment.past || permit->rows_ != segment.rows ||
         permit->outputs_ != segment.outputs || permit->want_head_ != segment.want_head ||
         permit->greedy_ != segment.greedy || permit->sampled_ != segment.sampled ||
         permit->hidden_ != segment.hidden || permit->hidden_logits_ != segment.hidden_logits ||
         permit->embeds_ != segment.embeds || permit->spans_ != segment.spans ||
         permit->feature_.kind != feature.kind || permit->feature_.position != feature.position))
      return Refused("step differs from its exact execution permit", true, segment.slot);
    // Injected rows and spans only where the shape takes them, as sorted
    // spans of the segment's rows (a value staged nowhere is never lost).
    if (const auto& w = request.work[segment_index];
        (!w.injected.empty() && !segment.embeds) || (!w.spans.empty() && !segment.spans) ||
        !SortedSpans(w.injected, segment.rows) || !SortedSpans(w.spans, segment.rows))
      return Refused("a segment's injected rows or spans are not its shape's sorted spans", true,
                     segment.slot);
    if (const auto& w = request.work[segment_index]; segment.packed) {
      if (w.packed_lengths.empty())
        return Refused("a packed segment requires sub-sequence lengths", true, segment.slot);
      std::uint64_t sum = 0;
      for (const std::uint32_t len : w.packed_lengths) {
        if (len == 0) return Refused("a packed sub-sequence has zero length", true, segment.slot);
        sum += len;
      }
      if (sum != segment.rows)
        return Refused("packed sub-sequence lengths do not sum to segment rows", true,
                       segment.slot);
    } else if (!w.packed_lengths.empty()) {
      return Refused("packed sub-sequence lengths on an unpacked segment", true, segment.slot);
    }
    if (const auto& w = request.work[segment_index]; !w.positions.empty()) {
      if (w.positions.size() != segment.rows)
        return Refused("explicit positions do not match segment rows", true, segment.slot);
      for (const std::int32_t p : w.positions)
        if (p < 0) return Refused("explicit position is negative", true, segment.slot);
    }
    if (const auto& w = request.work[segment_index]; !w.output_rows.empty()) {
      if (w.output_rows.size() != segment.outputs)
        return Refused("explicit output_rows do not match segment outputs", true, segment.slot);
      for (const std::int32_t r : w.output_rows)
        if (r < 0 || static_cast<std::uint32_t>(r) >= segment.rows)
          return Refused("explicit output row out of segment bounds", true, segment.slot);
    }
    if (const auto& w = request.work[segment_index]; segment.decision) {
      if (w.q_tags.size() != std::size_t{segment.rows} * 2U)
        return Refused("decision segment requires q_tags of length 2 * rows", true, segment.slot);
      if (w.cell_tags.size() != std::size_t{segment.read_cells} * 2U)
        return Refused("decision segment requires cell_tags of length 2 * read_cells", true,
                       segment.slot);
      if (segment.label_count != 0 && w.label_ids.size() != segment.label_count)
        return Refused("decision segment label_ids length disagrees with label_count", true,
                       segment.slot);
      if (segment.label_count == 0 && !w.label_ids.empty())
        return Refused("decision label_ids provided without label_count", true, segment.slot);
      if (!w.label_ids.empty()) {
        const std::uint32_t vocab = runner_.head_rows(shape.stage);
        for (const std::int32_t id : w.label_ids) {
          if (id < 0 || (vocab != 0 && static_cast<std::uint32_t>(id) >= vocab))
            return Refused("decision label_id is out of vocabulary range", true, segment.slot);
        }
      }
    } else if (!w.q_tags.empty() || !w.cell_tags.empty() || segment.label_count != 0 ||
               !w.label_ids.empty()) {
      return Refused("decision tags or label_ids on a non-decision segment", true, segment.slot);
    }
    if (shape.stage != 0 && !runner_.slots_.layout(shape.stage).borrowed.empty() &&
        !runner_.slots_.borrowed(segment.slot, 0) &&
        (!permit || !permit->borrowed_ ||
         !runner_.slots_.CheckBorrowPermit(*permit->borrowed_, segment.slot, shape.stage,
                                           segment.past, segment.rows)))
      return Refused("draft target state has no exact ordered borrow permit", true, segment.slot);
  }
  if (runner_.slots_.faulted()) return Refused("the cohort is faulted", false);
  return {};
}

std::expected<std::shared_ptr<StepTransaction>, StepRefusal> StepTransaction::Begin(
    ModelRunner& runner, const StepRequest& request) {
  StepTransaction validation(runner);
  if (auto checked = validation.Validate(request); !checked)
    return std::unexpected(std::move(checked.error()));
  // The fixed allowance includes the shared control block, array cookies
  // and allocator bookkeeping in addition to the exact array payloads.
  std::uint64_t bytes = sizeof(StepTransaction) + 512;
  const auto add = [&](std::uint64_t count, std::uint64_t size) {
    std::uint64_t storage = 0;
    return !__builtin_mul_overflow(count, size, &storage) &&
           !__builtin_add_overflow(bytes, storage, &bytes) && bytes <= SIZE_MAX;
  };
  if (!add(request.authorization.size(), sizeof(StepAuthorization)))
    return Refused("step permission inventory overflows");
  std::shared_ptr<StepTransaction> transaction;
  if (request.batch) {
    auto& data = *request.batch.data_;
    auto found = data.Find(runner, request.shape);
    if (!found) return Refused(found.error());
    auto& prepared = data.entries[*found];
    if (!prepared.transaction || !prepared.transaction->prepared_ ||
        request.authorization.size() > prepared.transaction->permits_capacity_ ||
        !prepared.transaction->PreparedInputsMatch(request))
      return Refused("step differs from its owned prepaid batch inputs or permission capacity");
    transaction = std::move(prepared.transaction);
    transaction->frame_payment_ = std::move(prepared.frame_payment);
    transaction->batch_ = request.batch;
    transaction->batch_index_ = *found;
    prepared.consumed = true;
    ++data.pending;
  } else {
    // Payment precedes the owner, both exact arrays and shared control storage.
    if (!runner.node_.ChargeHost(bytes, false))
      return Refused("step permission metadata does not fit");
    transaction = std::shared_ptr<StepTransaction>(new StepTransaction(runner));
    transaction->charge_ = bytes;
    transaction->permits_capacity_ = request.authorization.size();
    if (!request.authorization.empty()) {
      // NOLINTNEXTLINE(modernize-avoid-c-arrays)
      transaction->permits_ = std::make_unique<StepAuthorization[]>(request.authorization.size());
    }
  }
  transaction->permits_count_ = request.authorization.size();
  for (std::size_t i = 0; i < transaction->permits_count_; ++i) {
    transaction->permits_[i] = request.authorization[i];
  }
  transaction->routed_owner_ = runner.config_.routed_owner.lock();
  return transaction;
}

std::expected<void, StepRefusal> StepTransaction::Admit(const StepRequest& request) {
  const auto& shape = request.shape;
  bool needs_widening = true;
  if (shape.segments.size() > 1) {
    const bool same_align =
        shape.read_align == 0 || shape.read_align == runner_.slots_.read_align(shape.stage);
    needs_widening = !same_align;
    for (std::size_t index = 0; index < shape.segments.size(); ++index) {
      pl::Segment own = shape.segments[index];
      own.read_cells = runner_.LoneRead(shape.stage, own.past, own.rows);
      if (own.read_cells != shape.segments[index].read_cells) needs_widening = true;
      const auto* permit = authorization().empty() ? nullptr : &authorization()[index];
      if (auto admitted = runner_.Admit(own, shape.stage, 0, request.advance, permit); !admitted) {
        return std::unexpected(std::move(admitted.error()));
      }
    }
  }
  if (!needs_widening) return {};
  for (std::size_t index = 0; index < shape.segments.size(); ++index) {
    const auto& s = shape.segments[index];
    const auto* permit = authorization().empty() ? nullptr : &authorization()[index];
    if (auto admitted = runner_.Admit(s, shape.stage, shape.read_align, request.advance, permit);
        !admitted) {
      admitted.error().widening = shape.segments.size() > 1;
      return std::unexpected(std::move(admitted.error()));
    }
  }
  return {};
}

Status StepTransaction::FinishPreparations() {
  auto result = runner_.slots_.FinishPreparations();
  if (!result) retirement_ = Retirement::kUnproven;
  return result;
}

void StepTransaction::JobRetired(const JobReport& report) {
  if (retirement_ == Retirement::kUnproven || report.retirement == JobReport::Retirement::kUnproven)
    retirement_ = Retirement::kUnproven;
  else if (report.retirement == JobReport::Retirement::kNotSubmitted)
    retirement_ = Retirement::kUnused;
  else
    retirement_ = Retirement::kRetired;
}

// All optional metadata is paid before allocation and retained with this
// transaction if native retirement is unknown. Builds use existing independent
// allowances; no callback retains a caller's prediction span.
struct StepTransaction::Lookahead {
  struct Slot {
    ModelRunner::Plans::Entry* cached = nullptr;
    bool keyed = false, distinct = false;
    const pl::StepShape* build = nullptr;
    std::optional<PrefillLookahead<StepPlanned>> future;
  };
  // Declared first: refunded after the arrays, key capacities and inventory die.
  HostPayment storage_payment, segment_payment, parameter_payment;
  StepAhead inventory;
  std::unique_ptr<Slot[]> slots;  // NOLINT(modernize-avoid-c-arrays)
  std::size_t count = 0;
  pl::PlanKey key, prior;
  void Abandon() const {
    for (std::size_t i = 0; i < count; ++i) {
      if (auto& future = slots[i].future; future) future->Abandon();
    }
  }
};

void StepTransaction::LookaheadDelete::operator()(Lookahead* owned) const {
  if (!owned) return;
  auto payment = std::move(owned->storage_payment);
  owned->~Lookahead();
  ::operator delete(owned);
  payment.Reset();
}

// Caller spans and speculative shape references live only in this stack
// frame. The driver does not return until every Job callback/meanwhile is
// gone. The retained transaction separately owns only its paid witnesses.
struct StepTransaction::Frame {
  struct RowRead {
    ModelRunner::RowTableState* table = nullptr;
    PleRowPlan plan;
  };
  struct Saving {
    LiveState* live = nullptr;
    std::uint32_t rows = 0;
    bool any = false, queued = false;
  };
  const StepRequest* request;
  struct Admission {
    LiveState* live = nullptr;
    std::vector<LiveState::Range> ranges;
  };
  std::vector<Admission> admitted;
  StepRuns execution{false};
  base::Sha256Digest host_inputs{};
  bool batch = false, preflight = false;
  std::byte* output_base = nullptr;
  std::uint64_t output_bytes = 0;
  std::size_t feature_capacity = 0, carry_capacity = 0, tap_capacity = 0;

  ModelRunner::Plans::Entry* entry = nullptr;
  std::vector<std::vector<std::int32_t>> side_rows;
  std::vector<RowRead> row_reads;
  std::expected<Copies, std::string> copies, outputs, features, carries, taps;
  const Copies* staged_copies = nullptr;
  const Copies& input_copies() const { return staged_copies != nullptr ? *staged_copies : *copies; }
  bool capture = false, capture_first = false;
  ModelRunner::Plans::Entry* upcoming = nullptr;
  ModelRunner::Plans::Entry* deferred_recording = nullptr;
  Copies upcoming_copies, upcoming_outputs;
  bool funded = false;
  StepReport report;
  std::function<void()> meanwhile;
  std::vector<Saving> saving;
  bool wrote = false, unknown = false, own_wrote = false;
  bool own_program_unknown = false;
  bool saves_queued = false, copies_queued = false;
  std::string failure;
  JobReport job_report;
  JobReport::Retirement prefix_retirement = JobReport::Retirement::kNotSubmitted;
  // One slot occupies one bit in the real cohort mask; no arbitrary owner cap.
  static constexpr auto kOwners = std::numeric_limits<SlotMask>::digits;
  std::array<std::uint32_t, kOwners> prefix_complete{}, prefix_partial{};
  std::size_t prefix_complete_count = 0, prefix_partial_count = 0;
  std::uint16_t batched_commit_stage = std::numeric_limits<std::uint16_t>::max();
  std::array<std::uint32_t, kOwners> batched_commit_slots{};
  std::size_t batched_commit_count = 0;
  struct DraftStash {
    std::uint64_t to = 0;
    std::uint64_t from = 0;
    std::uint64_t bytes = 0;
    std::uint32_t slot = 0;
    std::uint32_t row = 0;
  };
  bool any_sampled_verify = false;
  std::uint32_t sampled_verify_count = 0;
  std::array<std::uint32_t, kOwners> sampled_verify_offset{};
  std::array<bool, kOwners> seg_sampled_verify{};
  std::vector<kernels::paging::SampledVerifyRowDesc> sampled_verify_descs;
  std::vector<DraftStash> draft_stashes;
  Status posted, preparation;
  explicit Frame(const StepRequest& input) : request(&input) {}
};

bool StepTransaction::PreparedInputsMatch(const StepRequest& request) const {
  if (!prepared_ || prepared_->host_inputs != HostInputIdentity(request)) return false;
  if (!request.side_rows.empty() || prepared_->entry == nullptr) return true;
  const auto& inputs = prepared_->entry->planned->program->inputs();
  std::vector<std::int32_t> ids;
  for (std::size_t index = 0; index < inputs.size() && index < prepared_->side_rows.size();
       ++index) {
    if (inputs[index].kind != kn::InputKind::kSideRows) continue;
    if (!DeriveSideRows(request, inputs[index], ids) || ids != prepared_->side_rows[index])
      return false;
  }
  return true;
}

std::expected<void, StepRefusal> StepTransaction::DeriveSideRows(
    const StepRequest& request, const kn::InputSlot& input, std::vector<std::int32_t>& ids) const {
  const auto& shape = request.shape;
  std::uint64_t rows = 0;
  for (std::size_t i = 0; i < shape.segments.size(); ++i)
    if (input.segment == ir::kJoinedSegment || input.segment == i) rows += shape.segments[i].rows;
  if (rows == 0 || input.bytes % (rows * sizeof(std::int32_t)) != 0)
    return Refused("side rows have no whole number of heads");
  const auto heads = input.bytes / (rows * sizeof(std::int32_t));
  if (heads == 0) return Refused("side rows have no heads");
  ids.resize(input.bytes / sizeof(std::int32_t));
  std::size_t at = 0;
  for (std::size_t i = 0; i < shape.segments.size(); ++i) {
    if (input.segment != ir::kJoinedSegment && input.segment != i) continue;
    const auto& segment = shape.segments[i];
    const auto& work = request.work[i];
    // The caller's own IDs for the segment (SegmentWork::side): exactly its
    // rows' heads, in place of the history's lookup.
    if (!work.side.empty()) {
      if (work.side.size() != segment.rows * heads)
        return Refused("a segment's side rows must hold each of its rows' heads");
      std::ranges::copy(work.side, ids.begin() + static_cast<std::ptrdiff_t>(at));
      at += work.side.size();
      continue;
    }
    if (runner_.source_->SideRowsAreCallers(shape.stage))
      return Refused("this stage's side rows are the caller's (SegmentWork::side)");
    const auto token_first = std::uint64_t{segment.past};
    if (token_first > work.history.size() || segment.rows > work.history.size() - token_first ||
        work.tokens.size() != segment.rows ||
        !std::ranges::equal(
            work.tokens, work.history.subspan(token_first, segment.rows),
            // An injected row's history holds its media key
            // (Llm::MediaKey, below -1) where its step token
            // is the placeholder: its side rows are the
            // media row's (ComponentDef::side_media_rows).
            [](std::int32_t token, std::int32_t held) { return token == held || held < -1; }))
      return Refused("side rows require the owner's complete matching token history");
    for (std::uint32_t row = 0; row < segment.rows; ++row) {
      const auto derived = runner_.source_->SideRows(shape.stage, input.component, work.history,
                                                     static_cast<std::uint32_t>(token_first + row),
                                                     std::span(ids).subspan(at, heads));
      if (!derived) return Refused(derived.error());
      at += heads;
    }
  }
  return {};
}

StepTransaction::StepTransaction(ModelRunner& runner) : runner_(runner) {}

StepTransaction::~StepTransaction() {
  // The runner keeps every queued/unproven owner linked. Release's existing
  // whole-node drain contract is the only other path that destroys it.
  prepared_.reset();
  lookahead_.reset();
  permits_.reset();
  if (charge_) runner_.node_.UnchargeHost(charge_);
}

Status StepTransaction::PrepareBatch(
    PromptBatch& batch, std::span<const PendingWork> pending, std::span<const SegmentWork> work,
    [[maybe_unused]] std::span<const std::span<const std::int32_t>> histories,
    std::span<const std::byte> step_bytes, const BatchAhead& ahead, bool* over_budget) {
  if (over_budget) *over_budget = false;
  if (!batch || batch.data_->published || work.size() != pending.size())
    return Error("batch input preflight needs its unpublished actual work");
  auto& data = *batch.data_;
  auto& runner = *data.owner;
  // Drain any in-flight pipelined decode step before reserving state or
  // refreshing request closures: ReserveStateThrough -> RefreshClosures ->
  // EndRequest waits for all active direct jobs on runner.stream_ to finish.
  if (runner.pipelined_) {
    if (auto drained = runner.DrainPipelined(/*discard_if_ran=*/false); !drained) {
      return drained;
    }
  }
  if (!runner.node_.InRequest(runner.stream_)) {
    if (auto opened = runner.node_.BeginRequest(runner.stream_, runner.slots_.execution(),
                                                "complete batch resources");
        !opened)
      return opened;
    data.owns_request = true;
  }
  // All owners/stages back their complete actual future reads before execution.
  // UsedThrough is the canonical state declaration; zeroed capacity may remain
  // on a clean refusal, never unproven writes.
  for (const auto& shape : data.inventory.shapes())
    for (const auto& segment : shape.segments)
      if (auto grown = runner.slots_.ReserveStateThrough(
              segment.slot, std::max(segment.past + segment.rows, segment.read_cells),
              shape.read_align, shape.stage);
          !grown) {
        if (over_budget) *over_budget = runner.slots_.state_refused(segment.slot);
        return grown;
      }
  // Any initial restore/commit prefix is also part of this prepaid batch.
  for (const auto& target : pending)
    if (auto prepared = runner.slots_.PrepareOwed(target.slot); !prepared) return prepared;
  constexpr std::uint64_t kAllocatorMetadata = 64;
  const auto add = [](std::uint64_t& total, std::uint64_t n, std::uint64_t size) {
    std::uint64_t bytes = 0;
    return !__builtin_mul_overflow(n, size, &bytes) &&
           !__builtin_add_overflow(total, bytes, &total) && total <= PTRDIFF_MAX;
  };
  for (std::size_t i = 0; i < data.entries.size(); ++i) {
    if (data.inventory.fallback(i)) continue;
    auto& entry = data.entries[i];
    const auto& shape = data.inventory.shapes()[i];
    const auto& program = *entry.selected().planned->program;
    const auto owners = shape.segments.size();
    std::uint64_t feature_ports = 0;
    std::uint64_t carry_ports = 0;
    std::uint64_t tap_ports = 0;
    std::uint64_t proofs = 0;
    std::uint64_t ranges = 0;
    std::uint64_t largest_ranges = 0;
    std::uint64_t side_bytes = 0;
    std::uint64_t side_inputs = 0;
    std::uint64_t row_plans = 0;
    std::uint64_t retained_rows = 0;
    std::uint64_t scratch_rows = 0;
    std::uint64_t embed_copies = 0;  // a device range's copy at most a row (EmitFeatureCopies)
    for (const auto& input : program.inputs()) {
      if (input.kind == kn::InputKind::kFeatures) ++feature_ports;
      if (input.kind == kn::InputKind::kEmbeds && input.segment < shape.segments.size() &&
          !add(embed_copies, 1, shape.segments[input.segment].rows))
        return Error("batch injected-row copy count overflows");
      if (input.kind != kn::InputKind::kSideRows) continue;
      ++side_inputs;
      if (input.bytes % sizeof(std::int32_t)) return Error("batch side-row input is not I32");
      if (!add(side_bytes, 1, input.bytes)) return Error("batch side-row storage overflows");
      const auto lookups = input.bytes / sizeof(std::int32_t);
      scratch_rows = std::max(scratch_rows, lookups);
      for (const auto& table : runner.row_tables_)
        if (table->config.weight.stage == shape.stage &&
            table->config.weight.component == input.component) {
          ++row_plans;
          if (!add(retained_rows, lookups, kPleRetainedBytesPerLookup))
            return Error("batch row-plan storage overflows");
        }
    }
    for (const auto& output : program.outputs()) carry_ports += output.features() ? 1U : 0U;
    // A hidden owner's port writes ride with the carries (EmitCarryCopies).
    for (const auto& output : program.outputs())
      if (output.kind == kn::OutputKind::kHidden) {
        const auto found =
            std::ranges::find(pending, shape.segments.at(output.segment).slot, &PendingWork::slot);
        if (found != pending.end())
          carry_ports += work[static_cast<std::size_t>(found - pending.begin())].writes.size();
      }
    for (std::size_t stage = 1; stage < runner.slots_.stages(); ++stage)
      if (const auto* tap = model::FeatureTap(runner.slots_.layout(stage));
          shape.stage == 0 && tap && tap->contract.cells == model::CellRule::kPerRow)
        ++tap_ports;
    for (const auto& segment : shape.segments) {
      for (std::size_t stage = 0; stage < runner.slots_.stages(); ++stage) {
        if (shape.stage != 0 && stage != shape.stage) continue;
        auto through = std::max(segment.past + segment.rows, segment.read_cells);
        if (stage != shape.stage) through = std::min(through, runner.slots_.context(stage));
        const auto align =
            stage == shape.stage ? shape.read_align : runner.slots_.read_align(stage);
        auto count = model::UsedRangeCount(runner.slots_.layout(stage), through, align);
        if (!count) return Error(count.error());
        ++proofs;
        if (!add(ranges, 1, *count)) return Error("batch used-range count overflows");
        largest_ranges = std::max(largest_ranges, std::uint64_t{*count});
      }
    }
    std::uint64_t feature_copies = 0;
    std::uint64_t tap_copies = 0;
    std::uint64_t feature_bound = 0;
    if (__builtin_mul_overflow(feature_ports, std::uint64_t{2}, &feature_bound) ||
        __builtin_mul_overflow(std::uint64_t{owners}, feature_bound, &feature_copies) ||
        __builtin_add_overflow(feature_copies, embed_copies, &feature_copies) ||
        __builtin_mul_overflow(std::uint64_t{owners}, tap_ports, &tap_copies))
      return Error("batch copy descriptor extent overflows");
    std::uint64_t bytes = sizeof(StepTransaction) + sizeof(Frame) + 512;
    if (!add(bytes, owners, sizeof(StepAuthorization) + sizeof(pl::Segment)) ||
        !add(bytes, proofs, sizeof(Frame::Admission) + kAllocatorMetadata) ||
        !add(bytes, ranges, sizeof(LiveState::Range)) ||
        !add(bytes, program.inputs().size(), sizeof(std::vector<std::int32_t>) + sizeof(RunCopy)) ||
        !add(bytes, program.outputs().size(), sizeof(RunCopy)) ||
        !add(bytes, feature_copies + carry_ports + tap_copies, sizeof(RunCopy)) ||
        !add(bytes, row_plans, sizeof(Frame::RowRead) + (4 * kAllocatorMetadata)) ||
        !add(bytes, side_inputs, kAllocatorMetadata) || !add(bytes, 1, side_bytes) ||
        !add(bytes, 1, retained_rows) || !add(bytes, 10, kAllocatorMetadata))
      return Error("batch frame/transaction metadata extent overflows");
    auto paid = runner.node_.PrepayHost(bytes);
    if (!paid) {
      if (over_budget) *over_budget = true;
      return Error(paid.error());
    }
    entry.frame_payment = std::move(*paid);
    std::uint64_t temporary = 5 * kAllocatorMetadata;
    if (!add(temporary, owners, sizeof(SegmentWork) + sizeof(pl::Segment) + sizeof(std::size_t)) ||
        !add(temporary, program.inputs().size(), sizeof(std::uint16_t) + sizeof(RunCopy)) ||
        !add(temporary, scratch_rows, kPleScratchBytesPerLookup) ||
        !add(temporary, largest_ranges, sizeof(model::StateRange)))
      return Error("batch preflight scratch metadata overflows");
    auto scratch = runner.node_.PrepayHost(temporary);
    if (!scratch) {
      if (over_budget) *over_budget = true;
      return Error(scratch.error());
    }
    StepRequest request{.shape = shape,
                        .step_bytes = step_bytes,
                        .advance = (shape.stage == 0) && (shape.phase != pl::Phase::kVerify),
                        .ahead = {}};
    std::vector<SegmentWork> inputs;
    inputs.reserve(owners);
    for (const auto& segment : shape.segments) {
      const auto found = std::ranges::find(pending, segment.slot, &PendingWork::slot);
      if (found == pending.end()) return Error("batch shape names no original owner");
      const auto at = static_cast<std::size_t>(found - pending.begin());
      if (shape.stage == 0) {
        inputs.push_back(work[at]);
      } else {
        return Error("batch shapes have no non-zero stage");
      }
    }
    request.work = inputs;
    if (!data.private_resources && shape.stage == 0 && ahead) {
      ComposedStep predicted;
      predicted.shape = shape;
      predicted.work.reserve(owners);
      for (const auto& segment : shape.segments) {
        const auto found = std::ranges::find(pending, segment.slot, &PendingWork::slot);
        if (found == pending.end()) return Error("prediction shape names no actual owner");
        predicted.work.push_back(static_cast<std::size_t>(found - pending.begin()));
      }
      entry.ahead = ahead(predicted, predicted.work);
      request.ahead = entry.ahead;
    }
    auto transaction = std::shared_ptr<StepTransaction>(new StepTransaction(runner));
    transaction->permits_capacity_ = owners;
    if (owners) {
      // NOLINTNEXTLINE(modernize-avoid-c-arrays)
      transaction->permits_ = std::make_unique<StepAuthorization[]>(owners);
    }
    transaction->prepared_ = std::make_unique<Frame>(request);
    auto& frame = *transaction->prepared_;
    frame.entry = &entry.selected();
    frame.batch = frame.preflight = true;
    frame.execution = data.private_resources ? StepRuns(false) : runner.programs_.runs();
    if (data.private_resources) frame.execution.SetLaunch(data.views[shape.stage].launch());
    frame.execution.SetStaging(data.pinned ? data.pinned + entry.inputs_first : nullptr,
                               entry.measured.inputs);
    frame.output_base = [&]() -> std::byte* {
      if (!data.private_resources) return runner.outputs_staging_;
      return data.pinned ? data.pinned + data.output_first : nullptr;
    }();
    frame.output_bytes = data.private_resources ? data.route_first - data.output_first
                                                : runner.outputs_staging_bytes_;
    frame.feature_capacity = static_cast<std::size_t>(feature_copies);
    frame.carry_capacity = static_cast<std::size_t>(carry_ports);
    frame.tap_capacity = static_cast<std::size_t>(tap_copies);
    frame.admitted.reserve(static_cast<std::size_t>(proofs));
    std::vector<model::StateRange> used(static_cast<std::size_t>(largest_ranges));
    for (const auto& segment : shape.segments)
      for (std::size_t stage = 0; stage < runner.slots_.stages(); ++stage) {
        if (shape.stage != 0 && stage != shape.stage) continue;
        auto through = std::max(segment.past + segment.rows, segment.read_cells);
        if (stage != shape.stage) through = std::min(through, runner.slots_.context(stage));
        const auto align =
            stage == shape.stage ? shape.read_align : runner.slots_.read_align(stage);
        const auto& layout = runner.slots_.layout(stage);
        auto count = model::UsedRangeCount(layout, through, align);
        if (!count) return Error(count.error());
        if (auto filled =
                model::UsedThroughInto(layout, through, align, std::span(used).first(*count));
            !filled)
          return filled;
        Frame::Admission proof{.live = &runner.slots_.live(segment.slot, stage), .ranges = {}};
        proof.ranges.reserve(*count);
        for (const auto& range : std::span(used).first(*count))
          proof.ranges.push_back({.region = 0, .offset = range.offset, .bytes = range.bytes});
        if (auto backed = proof.live->CheckUsed(proof.ranges); !backed) return backed;
        frame.admitted.push_back(std::move(proof));
      }
    if (auto rows = transaction->PlanRows(frame); !rows) return Error(rows.error().what);
    if (auto staged = transaction->Stage(frame); !staged) {
      if (over_budget) *over_budget = staged.error().capacity_refused;
      return Error(staged.error().what);
    }
    if (!data.private_resources) {
      auto layout = runner.programs_.runs().Layout(program.inputs(), 0);
      if (!layout) return Error(layout.error());
      frame.copies = std::move(*layout);
      if (auto predicted = transaction->PrepareLookahead(frame); !predicted)
        return Error(predicted.error().what);
      if (auto fresh = transaction->PrepareFutureState(frame); !fresh)
        return Error(fresh.error().what);
      if (auto drained = transaction->FinishPreparations(); !drained) return drained;
    }
    if (entry.selected().planned->program->routed()) {
      auto route = runner.PrepareBatchRouting(
          entry.selected(), data.views[shape.stage],
          data.private_resources
              ? std::span<std::byte>{data.pinned + data.route_first, data.route_bytes}
              : std::span<std::byte>{},
          frame.execution, entry.selected().runs[0], frame.copies->size(), frame.outputs->size(),
          frame.carry_capacity);
      if (!route) return Error(route.error());
      entry.route = std::move(*route);
    }
    frame.host_inputs = HostInputIdentity(request);
    frame.preflight = false;
    frame.request = nullptr;  // no caller span escapes the synchronous preflight
    entry.transaction = std::move(transaction);
  }
  if (auto current = data.inventory.Revalidate(); !current) return current;
  auto& memory = data.backing->memory;
  const auto count = memory.ExtentCount();
  if (count == 0) return {};
  std::uint64_t bytes = (3 * kAllocatorMetadata) +
                        sizeof(decltype(data.empty.bytes_by_domain)::value_type) +
                        (3 * sizeof(void*));
  if (!add(bytes, count,
           sizeof(catalog::ExtentId) + sizeof(decltype(data.empty.extents)::value_type)))
    return Error("private batch lease source metadata overflows");
  auto paid = runner.node_.PrepayHost(bytes);
  if (!paid) {
    if (over_budget) *over_budget = true;
    return Error(paid.error());
  }
  std::vector<catalog::ExtentId> extents(count);
  if (auto filled = memory.FillExtents(extents); !filled) return filled;
  catalog::Closure closure;
  auto described = runner.node_.Call(
      [&]() -> Status {
        auto actual = runner.node_.catalog().ClosureOfExtents(extents);
        if (!actual) return Error(catalog::ToString(actual.error()));
        closure = std::move(*actual);
        return {};
      },
      "describing private batch source backing");
  if (!described) return described;
  auto extension = runner.node_.PrepareRequestExtension(runner.stream_, closure, over_budget);
  if (!extension) return Error(extension.error());
  data.extension = std::move(*extension);
  return runner.node_.ApplyRequestExtension(data.extension, over_budget);
}

bool StepTransaction::TryPrelaunchPipelined(ModelRunner& runner, ModelRunner::Plans::Entry& entry,
                                            const pl::StepShape& cur_shape,
                                            const StepRequest& cur_request,
                                            std::uint8_t next_slot) {
  if (!cur_request.pipeline.enabled || !cur_request.advance) return false;
  if (cur_request.readback != nullptr) return false;
  if (cur_shape.stage != 0 || cur_shape.phase != pl::Phase::kDecode) return false;
  if (runner.pipe_dev_ctrl_.base == 0 || runner.pipe_host_ctrl_ == nullptr) return false;
  if (!entry.runs[0].conditional || !entry.runs[0].graph) return false;
  if (runner.slots_.stages() != 1 || !runner.RowTablesSupportPipeline()) return false;
  if (cur_request.batch) return false;
  const std::size_t seg_count = cur_shape.segments.size();
  if (seg_count == 0 || seg_count > providers::ConditionalRelayParams::kMaxSegments) return false;
  if (!runner.row_tables_.empty() && seg_count != 1) return false;
  if (seg_count > 1 && runner.StageHasInPlaceState(cur_shape.stage)) return false;
  if (cur_request.pipeline.stop_tokens.size() > providers::ConditionalRelayParams::kMaxStopTokens) {
    return false;
  }
  if (cur_request.work.size() != seg_count) return false;
  pl::StepShape next_shape = cur_shape;
  for (std::size_t i = 0; i < seg_count; ++i) {
    const pl::Segment& seg = cur_shape.segments[i];
    const SegmentWork& w = cur_request.work[i];
    if (seg.rows != 1 || seg.outputs != 1 || !seg.want_head || !seg.greedy || seg.hidden ||
        seg.hidden_logits || seg.embeds || seg.spans || seg.packed || seg.decision ||
        seg.origin_phase.has_value() || !w.rotary.empty() || !w.bytes.empty() ||
        !w.injected.empty() || !w.side.empty() || !w.writes.empty() || !w.spans.empty() ||
        !w.packed_lengths.empty() || !w.positions.empty() || !w.output_rows.empty() ||
        !w.q_tags.empty() || !w.cell_tags.empty()) {
      return false;
    }
    if (seg.sampled && cur_request.pipeline.next_sample[i].size() != execution::kSampleRowWords) {
      return false;
    }
    const std::uint32_t next_past = seg.past + 1;
    // Crossing a read_cells bucket boundary requires a different plan/graph.
    if (next_past + 1 > seg.read_cells) return false;
    next_shape.segments[i].past = next_past;
  }
  // Verify the next step maps to the exact same cached plan & conditional graph.
  auto next_key = runner.KeyOf(next_shape);
  if (!next_key || *next_key != entry.key) return false;
  if (!runner.node_.CanSubmitDirect(runner.stream_, runner.slots_.execution())) return false;
  // Verify VMM backing for next_shape is already resident (no blocking page-in).
  const auto& layout = runner.slots_.layout(0);
  for (const pl::Segment& seg : next_shape.segments) {
    const std::uint32_t through = std::max(seg.past + seg.rows, seg.read_cells);
    auto count = model::UsedRangeCount(layout, through, next_shape.read_align);
    if (!count) return false;
    std::vector<model::StateRange> used(*count);
    if (!model::UsedThroughInto(layout, through, next_shape.read_align, used)) return false;
    std::vector<LiveState::Range> ranges;
    ranges.reserve(*count);
    for (const auto& r : used) {
      ranges.push_back({.region = 0, .offset = r.offset, .bytes = r.bytes});
    }
    if (!runner.slots_.live(seg.slot, 0).CheckUsed(ranges)) return false;
  }

  const auto& program = *entry.planned->program;
  if (program.collective() || program.routed() != nullptr || entry.planned->positioned)
    return false;

  // Collect head output and token input device addresses.
  std::array<std::uint64_t, providers::ConditionalRelayParams::kMaxSegments> head_out_dev{};
  std::array<std::uint64_t, providers::ConditionalRelayParams::kMaxSegments> head_out_bytes{};
  std::array<std::uint64_t, providers::ConditionalRelayParams::kMaxSegments> token_in_dev{};
  std::array<std::uint8_t, providers::ConditionalRelayParams::kMaxSegments> sampled_flags{};
  std::array<std::uint64_t, 16> seg_out_bytes{};
  std::uint64_t joined_out_bytes = 0;
  for (const kn::OutputSlot& out : program.outputs()) {
    if (out.kind == kn::OutputKind::kConfidence || out.kind == kn::OutputKind::kHidden ||
        out.kind == kn::OutputKind::kFeatures) {
      return false;
    }
    if (out.segment == ir::kJoinedSegment) {
      joined_out_bytes += out.bytes;
    } else if (out.segment < seg_count) {
      seg_out_bytes[out.segment] += out.bytes;
    } else {
      return false;
    }
    if (out.kind == kn::OutputKind::kHead) {
      if (out.segment >= seg_count) return false;
      const bool is_sampled = next_shape.segments[out.segment].sampled;
      const std::uint64_t expected_bytes =
          is_sampled ? std::uint64_t{execution::kSampleRecordWords} * sizeof(std::int32_t)
                     : sizeof(std::int32_t);
      if (out.bytes != expected_bytes) return false;
      head_out_dev[out.segment] = out.device_address;
      head_out_bytes[out.segment] = out.bytes;
      sampled_flags[out.segment] = is_sampled ? 1 : 0;
    }
  }
  for (std::size_t s = 0; s < seg_count; ++s) {
    if (head_out_dev[s] == 0) return false;
  }

  auto* const staging_base =
      next_slot == 0 ? static_cast<std::byte*>(runner.inputs_staging_) : runner.pipe_inputs_;
  const std::uint64_t staging_cap =
      next_slot == 0 ? runner.inputs_staging_bytes_ : runner.pipe_inputs_bytes_;
  auto* const out_base = next_slot == 0 ? runner.outputs_staging_ : runner.pipe_outputs_;
  const std::uint64_t out_cap =
      next_slot == 0 ? runner.outputs_staging_bytes_ : runner.pipe_outputs_bytes_;
  if (staging_base == nullptr || out_base == nullptr) return false;

  // Stage all inputs EXCEPT kTokens into next_slot's staging buffer.
  Copies next_inputs;
  next_inputs.reserve(program.inputs().size());
  std::uint64_t cursor = 0;
  bool has_side_rows = false;
  for (const kn::InputSlot& in : program.inputs()) {
    switch (in.kind) {
      case kn::InputKind::kSideRows:
        if (!runner.RowTablesSupportPipeline() || runner.row_tables_.empty() || seg_count != 1 ||
            in.bytes != sizeof(std::int32_t)) {
          return false;
        }
        has_side_rows = true;
        break;
      case kn::InputKind::kFeatures:
      case kn::InputKind::kEmbeds:
      case kn::InputKind::kEmbedRows:
      case kn::InputKind::kSpanEnds:
      case kn::InputKind::kLayerEmbeds:
      case kn::InputKind::kSequenceBounds:
      case kn::InputKind::kQueryTags:
      case kn::InputKind::kCellTags:
      case kn::InputKind::kLabelIds:
      case kn::InputKind::kSegmentBytes:
      case kn::InputKind::kStepBytes:
        return false;
      case kn::InputKind::kTokens:
        if (in.segment == ir::kJoinedSegment) {
          if (in.bytes != seg_count * sizeof(std::int32_t)) return false;
          for (std::size_t s = 0; s < seg_count; ++s) {
            token_in_dev[s] = in.device_address + (s * sizeof(std::int32_t));
          }
        } else {
          if (in.segment >= seg_count || in.bytes != sizeof(std::int32_t)) return false;
          token_in_dev[in.segment] = in.device_address;
        }
        continue;  // Relayed on device by GuardAndRelayKernel.
      default:
        break;
    }
    // Guard against any H2D input aliasing head_out_dev.
    for (std::size_t s = 0; s < seg_count; ++s) {
      if (in.device_address < head_out_dev[s] + head_out_bytes[s] &&
          head_out_dev[s] < in.device_address + in.bytes) {
        return false;
      }
    }
    if (cursor > staging_cap || in.bytes > staging_cap - cursor) return false;
    auto out = std::span(staging_base + cursor, in.bytes);
    const bool joined = in.segment == ir::kJoinedSegment;
    std::expected<void, std::string> filled;
    switch (in.kind) {
      case kn::InputKind::kPositions: {
        std::array<std::span<const RotaryGrid>, 16> rotary{};
        std::array<std::span<const std::uint32_t>, 16> packed{};
        filled = step_inputs::WritePositions(in, next_shape, std::span(rotary).first(seg_count),
                                             out, std::span(packed).first(seg_count));
        break;
      }
      case kn::InputKind::kSideRows: {
        const std::array<std::int32_t, 1> zero_slot{0};
        filled = WriteRows(out, zero_slot);
        break;
      }
      case kn::InputKind::kSampleRows: {
        if (!joined) return false;
        components::InputValueSink values(out, sizeof(std::int32_t), true);
        static const auto greedy_row =
            execution::PackSampleRow({.temperature = 0.0F}, execution::SamplingKey{});
        for (std::size_t i = 0; i < seg_count; ++i) {
          if (next_shape.segments[i].sampled) {
            for (const auto w : cur_request.pipeline.next_sample[i]) values.push_back(w);
          } else {
            for (const auto w : greedy_row) values.push_back(w);
          }
        }
        filled = values.Finish();
        break;
      }
      case kn::InputKind::kBlockPositions:
      case kn::InputKind::kOutputRows:
      case kn::InputKind::kStoreCells:
      case kn::InputKind::kMask:
      case kn::InputKind::kMaskF32:
      case kn::InputKind::kVisibleCells:
      case kn::InputKind::kCellPositions:
      case kn::InputKind::kHostComputed:
      case kn::InputKind::kHadamard:
      case kn::InputKind::kHadamardSigns:
        if (in.commit_save || in.spans) return false;
        filled = step_inputs::WriteComputed(in, next_shape, out);
        break;
      default:
        return false;
    }
    if (!filled) return false;
    next_inputs.push_back({in.device_address, in.bytes, cursor});
    cursor += support::Round(in.bytes, 256);
  }
  for (std::size_t s = 0; s < seg_count; ++s) {
    if (token_in_dev[s] == 0 && (seg_count != 1 || !has_side_rows || runner.row_tables_.empty())) {
      return false;
    }
  }

  auto next_outputs = ModelRunner::OutputCopies(program, out_base, out_cap);
  if (!next_outputs) return false;

  auto& params = runner.pipe_host_ctrl_->params[next_slot];
  params = providers::ConditionalRelayParams{};
  params.mode = 1;  // check & relay
  params.segment_count = static_cast<std::uint32_t>(seg_count);
  params.stop_count = static_cast<std::uint32_t>(cur_request.pipeline.stop_tokens.size());
  params.vocab_size = cur_request.pipeline.vocab_size;
  params.ran_flag_dev = runner.pipe_dev_ctrl_.base + ModelRunner::kPipeRanFlagOffset;
  params.cancel_flag_host = runner.pipe_cancel_dev_addr_[next_slot];
  for (std::size_t s = 0; s < seg_count; ++s) {
    params.head_out_dev[s] = head_out_dev[s];
    params.token_in_dev[s] = token_in_dev[s];
    params.sampled[s] = sampled_flags[s];
  }
  for (std::size_t k = 0; k < cur_request.pipeline.stop_tokens.size(); ++k) {
    params.stop_tokens[k] = cur_request.pipeline.stop_tokens[k];
  }
  if (!runner.row_tables_.empty()) {
    params.row_table_count = static_cast<std::uint32_t>(runner.row_tables_.size());
    for (std::size_t t = 0; t < runner.row_tables_.size(); ++t) {
      const auto& rt = *runner.row_tables_[t];
      params.row_tables[t] = {.slots_dev = rt.slots.base,
                              .buffer_dev = rt.buffer_dev_addr,
                              .block_slots_dev = rt.block_slots_dev_addr,
                              .file_offset = rt.table.file_offset,
                              .file_bytes = rt.table.file_bytes,
                              .row_bytes = rt.table.row_bytes,
                              .num_rows = static_cast<std::uint32_t>(rt.table.rows),
                              .num_blocks = static_cast<std::uint32_t>(rt.block_slots_count)};
    }
  }
  runner.pipe_host_ctrl_->ran_flag[next_slot] = 0;
  runner.pipe_host_ctrl_->cancel_flag[next_slot].store(0, std::memory_order_release);

  auto submitted = runner.node_.SubmitDirectJob(
      runner.slots_.execution(),
      [&](providers::NativeStream native) {
        const providers::ScopedSubmitRegion submit_guard;
        const StepQueued q = runner.programs_.runs().QueueConditional(
            entry.runs[0], next_inputs, staging_base, &params, runner.pipe_dev_ctrl_.base,
            *next_outputs, runner.pipe_dev_ctrl_.base + ModelRunner::kPipeRanFlagOffset,
            &runner.pipe_host_ctrl_->ran_flag[next_slot], native);
        if (!q.result) {
          return q.result.error().error == kn::StepError::kUnknown ? sc::JobResult::kUnknown
                                                                   : sc::JobResult::kFailed;
        }
        return sc::JobResult::kQueued;
      },
      "a pipelined model step", runner.stream_);
  if (!submitted) return false;

  std::array<std::vector<std::int32_t>, 16> staged_sample{};
  for (std::size_t s = 0; s < seg_count; ++s) {
    if (next_shape.segments[s].sampled) {
      staged_sample[s].assign(cur_request.pipeline.next_sample[s].begin(),
                              cur_request.pipeline.next_sample[s].end());
    }
  }
  runner.pipelined_.emplace(ModelRunner::PipelinedStep{
      .shape = std::move(next_shape),
      .entry = &entry,
      .staging_slot = next_slot,
      .advance = cur_request.advance,
      .pending = *submitted,
      .outputs = std::move(*next_outputs),
      .segment_output_bytes = seg_out_bytes,
      .joined_output_bytes = joined_out_bytes,
      .has_expected_tokens = false,
      .expected_tokens = {},
      .staged_sample = std::move(staged_sample),
  });
  return true;
}

bool SameExactShape(const pl::StepShape& a, const pl::StepShape& b) {
  if (a != b) return false;
  for (std::size_t i = 0; i < a.segments.size(); ++i) {
    if (a.segments[i].past != b.segments[i].past) return false;
  }
  return true;
}

bool ShapesOverlapSlots(const pl::StepShape& a, const pl::StepShape& b) {
  for (const auto& sa : a.segments) {
    for (const auto& sb : b.segments) {
      if (sa.slot == sb.slot) return true;
    }
  }
  return false;
}

bool MatchesPipelinedWork(const StepRequest& request, bool has_expected_tokens,
                          const std::array<std::int32_t, 16>& expected_tokens,
                          const std::array<std::vector<std::int32_t>, 16>& staged_sample) {
  if (!request.step_bytes.empty() || !request.side_rows.empty() ||
      request.work.size() != request.shape.segments.size()) {
    return false;
  }
  for (std::size_t i = 0; i < request.shape.segments.size(); ++i) {
    const pl::Segment& seg = request.shape.segments[i];
    const SegmentWork& w = request.work[i];
    if (!w.rotary.empty() || !w.bytes.empty() || !w.injected.empty() || !w.side.empty() ||
        !w.writes.empty() || !w.spans.empty() || !w.packed_lengths.empty() ||
        !w.positions.empty() || !w.output_rows.empty() || !w.q_tags.empty() ||
        !w.cell_tags.empty()) {
      return false;
    }
    if (w.tokens.size() != 1) return false;
    if (has_expected_tokens && w.tokens[0] != expected_tokens[i]) return false;
    if (seg.sampled) {
      if (!std::ranges::equal(w.sample, staged_sample[i])) return false;
    } else if (!w.sample.empty()) {
      return false;
    }
  }
  return true;
}

void StepTransaction::RecordProducedTokensForNextPipeline(ModelRunner& runner,
                                                          const kn::StepProgram& program,
                                                          const Copies& outputs,
                                                          std::size_t seg_count) {
  if (!runner.pipelined_ || runner.pipelined_->shape.segments.size() != seg_count) return;
  std::array<std::int32_t, 16> tokens{};
  std::array<bool, 16> found{};
  for (std::size_t i = 0; i < program.outputs().size(); ++i) {
    const auto& slot = program.outputs()[i];
    if (slot.kind == kn::OutputKind::kHead && slot.segment < seg_count &&
        slot.bytes >= sizeof(std::int32_t)) {
      std::int32_t tok = 0;
      std::memcpy(&tok, support::Pointer(outputs[i][0]), sizeof(tok));
      tokens[slot.segment] = tok;
      found[slot.segment] = true;
    }
  }
  for (std::size_t s = 0; s < seg_count; ++s) {
    if (!found[s]) return;
  }
  runner.pipelined_->expected_tokens = tokens;
  runner.pipelined_->has_expected_tokens = true;
}

namespace {
bool PipelinedReadbackWanted(const StepRequest& request, const StepReport& report) {
  if (request.readback == nullptr || !request.readback->want) return false;
  for (std::size_t s = 0; s < request.shape.segments.size(); ++s) {
    const pl::Segment& seg = request.shape.segments[s];
    if (!seg.greedy || seg.outputs == 0) continue;
    const HostBuffer out = report.outputs.at(s);
    if (request.readback->want(s, std::span(out.data(), out.size())).has_value()) return true;
  }
  return false;
}
}  // namespace

std::expected<StepReport, StepRefusal> StepTransaction::Run(const StepRequest& request) {
  if (ran_ || (batch_ && (!batch_.data_->Matches(batch_index_, request.shape) ||
                          !PreparedInputsMatch(request))))
    return Refused("a transaction runs once within its live batch boundary");
  ran_ = true;
  const PlanStep protection;

  // Fast path A: claim an already-completed pipelined step (drained earlier).
  if (runner_.completed_pipelined_) {
    const bool matches =
        !batch_ && SameExactShape(runner_.completed_pipelined_->shape, request.shape) &&
        runner_.completed_pipelined_->advance == request.advance &&
        MatchesPipelinedWork(request, runner_.completed_pipelined_->has_expected_tokens,
                             runner_.completed_pipelined_->expected_tokens,
                             runner_.completed_pipelined_->staged_sample);
    if (matches) {
      if (auto valid = Validate(request); !valid) return std::unexpected(valid.error());
      if (auto auth = ValidateAuthorization(request, authorization()); !auth) {
        return std::unexpected(auth.error());
      }
      auto completed = std::move(*runner_.completed_pipelined_);
      runner_.completed_pipelined_.reset();
      for (std::size_t i = 0; i < request.shape.segments.size(); ++i) {
        const auto* permit = authorization().empty() ? nullptr : &authorization()[i];
        if (auto allowed = runner_.CheckAdmission(request.shape.segments[i], request.shape.stage,
                                                  request.advance, permit);
            !allowed) {
          runner_.DiscardPipelinedShape(completed.shape);
          return std::unexpected(allowed.error());
        }
      }
      if (auto places = runner_.slots_.CheckPlaces(); !places) {
        runner_.DiscardPipelinedShape(completed.shape);
        return Refused(places.error());
      }
      bool over_budget = false;
      auto owned = HostOutputs::Allocate(
          runner_.node_,
          std::span(completed.segment_output_bytes).first(request.shape.segments.size()),
          completed.joined_output_bytes, &over_budget);
      if (!owned) {
        runner_.DiscardPipelinedShape(completed.shape);
        return std::unexpected(StepRefusal{.what = owned.error(), .capacity_refused = over_budget});
      }
      StepReport report;
      report.path = RunPath::kReplayed;
      report.outputs = std::move(*owned);
      report.joined = report.outputs.joined();
      std::array<std::size_t, Frame::kOwners> copied{};
      std::size_t joined_copied = 0;
      std::size_t src_off = 0;
      for (const auto& [seg, bytes] : completed.output_layout) {
        if (bytes == 0) continue;
        const bool joined = seg == ir::kJoinedSegment;
        auto buf = joined ? report.joined : report.outputs.at(seg);
        auto& dst_off = joined ? joined_copied : copied[seg];
        auto to = buf.Writable();
        std::memcpy(to.data() + dst_off, completed.output_bytes.data() + src_off,
                    static_cast<std::size_t>(bytes));
        dst_off += static_cast<std::size_t>(bytes);
        src_off += static_cast<std::size_t>(bytes);
      }
      if (PipelinedReadbackWanted(request, report)) {
        runner_.DiscardPipelinedShape(completed.shape);
        return Refused("a pipelined step unexpectedly requested head-row readback");
      }
      if (request.advance) {
        std::array<std::pair<std::uint32_t, std::uint32_t>, Frame::kOwners> positions{};
        for (std::size_t i = 0; i < request.shape.segments.size(); ++i) {
          positions[i] = {request.shape.segments[i].slot,
                          request.shape.segments[i].past + request.shape.segments[i].rows};
        }
        if (auto published = runner_.slots_.SetPositions(
                std::span(positions).first(request.shape.segments.size()));
            !published) {
          runner_.DiscardPipelinedShape(completed.shape);
          return Refused(published.error(), false);
        }
      }
      ++runner_.pipelined_hits_;
      Count(runner_.graph_stats_, RunPath::kReplayed);
      return report;
    }
    // Only discard/quarantine if the incoming request touches any slot whose
    // device state was already stepped by completed_pipelined_. Disjoint slots
    // (e.g. a new request's prefill on slot 1) leave slot 0's result intact.
    if (ShapesOverlapSlots(runner_.completed_pipelined_->shape, request.shape)) {
      runner_.DiscardPipelinedShape(runner_.completed_pipelined_->shape);
      runner_.completed_pipelined_.reset();
    }
  }

  // Fast path B: claim an in-flight pipelined step that was pre-launched during
  // the previous step's GPU execution, and pre-launch step t+1 behind it!
  if (runner_.pipelined_) {
    const bool matches = !batch_ && SameExactShape(runner_.pipelined_->shape, request.shape) &&
                         runner_.pipelined_->advance == request.advance &&
                         MatchesPipelinedWork(request, runner_.pipelined_->has_expected_tokens,
                                              runner_.pipelined_->expected_tokens,
                                              runner_.pipelined_->staged_sample);
    if (matches) {
      if (auto valid = Validate(request); !valid) {
        (void)runner_.DrainPipelined(/*discard_if_ran=*/false);
        return std::unexpected(valid.error());
      }
      if (auto auth = ValidateAuthorization(request, authorization()); !auth) {
        (void)runner_.DrainPipelined(/*discard_if_ran=*/false);
        return std::unexpected(auth.error());
      }
      bool admission_ok = true;
      for (std::size_t i = 0; i < request.shape.segments.size(); ++i) {
        const auto* permit = authorization().empty() ? nullptr : &authorization()[i];
        if (!runner_.CheckAdmission(request.shape.segments[i], request.shape.stage, request.advance,
                                    permit)) {
          admission_ok = false;
          break;
        }
      }
      if (admission_ok && runner_.slots_.CheckPlaces()) {
        runner_.plans_.Touch(*runner_.pipelined_->entry);
        auto cur = std::move(*runner_.pipelined_);
        runner_.pipelined_.reset();
        // Only pre-launch step t+1 if step t has not been cancelled!
        const bool cur_cancelled = runner_.pipe_host_ctrl_ != nullptr &&
                                   runner_.pipe_host_ctrl_->cancel_flag[cur.staging_slot].load(
                                       std::memory_order_acquire) != 0;
        if (!cur_cancelled) {
          (void)TryPrelaunchPipelined(runner_, *cur.entry, cur.shape, request,
                                      static_cast<std::uint8_t>(1U - cur.staging_slot));
        }
        JobReport job_report;
        Status awaited =
            runner_.node_.AwaitDirectJob(cur.pending, "a pipelined model step", {}, &job_report);
        if (!awaited) {
          (void)runner_.DrainPipelined(/*discard_if_ran=*/true);
          runner_.QuarantinePipelineShape(cur.shape);
          return Refused(awaited.error(), false);
        }
        const bool ran = runner_.pipe_host_ctrl_ != nullptr &&
                         runner_.pipe_host_ctrl_->ran_flag[cur.staging_slot] != 0;
        if (ran) {
          const auto& program = *cur.entry->planned->program;
          RecordProducedTokensForNextPipeline(runner_, program, cur.outputs,
                                              request.shape.segments.size());
          bool over_budget = false;
          auto owned = HostOutputs::Allocate(
              runner_.node_,
              std::span(cur.segment_output_bytes).first(request.shape.segments.size()),
              cur.joined_output_bytes, &over_budget);
          if (!owned) {
            (void)runner_.DrainPipelined(/*discard_if_ran=*/true);
            runner_.DiscardPipelinedShape(cur.shape);
            return std::unexpected(
                StepRefusal{.what = owned.error(), .capacity_refused = over_budget});
          }
          StepReport report;
          report.path = RunPath::kReplayed;
          report.outputs = std::move(*owned);
          report.joined = report.outputs.joined();
          std::array<std::size_t, Frame::kOwners> copied{};
          std::size_t joined_copied = 0;
          for (std::size_t i = 0; i < program.outputs().size(); ++i) {
            const auto& slot = program.outputs()[i];
            if (slot.bytes == 0) continue;
            const auto* from = support::Pointer(cur.outputs[i][0]);
            const bool joined = slot.segment == ir::kJoinedSegment;
            auto buf = joined ? report.joined : report.outputs.at(slot.segment);
            auto& offset = joined ? joined_copied : copied[slot.segment];
            auto to = buf.Writable();
            std::memcpy(to.data() + offset, from, static_cast<std::size_t>(slot.bytes));
            offset += static_cast<std::size_t>(slot.bytes);
          }
          if (PipelinedReadbackWanted(request, report)) {
            (void)runner_.DrainPipelined(/*discard_if_ran=*/true);
            runner_.DiscardPipelinedShape(cur.shape);
            return Refused("a pipelined step unexpectedly requested head-row readback");
          }
          if (request.advance) {
            std::array<std::pair<std::uint32_t, std::uint32_t>, Frame::kOwners> positions{};
            for (std::size_t i = 0; i < request.shape.segments.size(); ++i) {
              positions[i] = {request.shape.segments[i].slot,
                              request.shape.segments[i].past + request.shape.segments[i].rows};
            }
            if (auto published = runner_.slots_.SetPositions(
                    std::span(positions).first(request.shape.segments.size()));
                !published) {
              (void)runner_.DrainPipelined(/*discard_if_ran=*/true);
              runner_.DiscardPipelinedShape(cur.shape);
              return Refused(published.error(), false);
            }
          }
          ++runner_.pipelined_hits_;
          Count(runner_.graph_stats_, RunPath::kReplayed);
          return report;
        }
        // The guard skipped step t (e.g. cancel_flag or row-table cache miss):
        // cancel/drain any pipelined t+1 and fall through to execute step t normally.
        ++runner_.pipelined_skips_;
        runner_.CancelPipelined();
        if (auto drained = runner_.DrainPipelined(/*discard_if_ran=*/true); !drained) {
          return Refused(drained.error(), false);
        }
      } else {
        if (auto drained = runner_.DrainPipelined(/*discard_if_ran=*/false); !drained) {
          return Refused(drained.error(), false);
        }
        if (runner_.completed_pipelined_ &&
            ShapesOverlapSlots(runner_.completed_pipelined_->shape, request.shape)) {
          runner_.DiscardPipelinedShape(runner_.completed_pipelined_->shape);
          runner_.completed_pipelined_.reset();
        }
      }
    } else {
      if (auto drained = runner_.DrainPipelined(/*discard_if_ran=*/false); !drained) {
        return Refused(drained.error(), false);
      }
      if (runner_.completed_pipelined_ &&
          ShapesOverlapSlots(runner_.completed_pipelined_->shape, request.shape)) {
        runner_.DiscardPipelinedShape(runner_.completed_pipelined_->shape);
        runner_.completed_pipelined_.reset();
      }
    }
  }
  Frame ordinary(request);
  auto preflight = std::move(prepared_);
  auto& frame = preflight ? *preflight : ordinary;
  frame.request = &request;
  if (!frame.batch) {
    frame.execution = runner_.programs_.runs();
    frame.output_base = runner_.outputs_staging_;
    frame.output_bytes = runner_.outputs_staging_bytes_;
  }
  const auto execute = [&]() -> std::expected<StepReport, StepRefusal> {
    if (auto result = Plan(frame); !result) return std::unexpected(std::move(result.error()));
    if (auto result = Stage(frame); !result) return std::unexpected(std::move(result.error()));
    if (auto result = PrepareLookahead(frame); !result)
      return std::unexpected(std::move(result.error()));
    if (auto result = PrepareState(frame); !result)
      return std::unexpected(std::move(result.error()));
    Queue(frame);
    if (auto result = Settle(frame); !result) return std::unexpected(std::move(result.error()));
    return Publish(frame);
  };
  auto result = execute();
  if (!result) {
    if (runner_.pipelined_) {
      (void)runner_.DrainPipelined(/*discard_if_ran=*/true);
    }
    // A prepare phase may have submitted independent work before failing.
    // Its LiveState owner retains an unproven preparation; no frame span is
    // transferred into that owner. Optional builds likewise retire/retain
    // through their existing funded group before this frame is destroyed.
    if (!FinishPreparations()) result.error().clean = false;
    if (lookahead_) lookahead_->Abandon();
  }
  runner_.ForgetRouted(releasable());
  if (batch_) {
    auto& batch = *batch_.data_;
    if (releasable()) {
      base::Check(batch.pending != 0, "a batch step publishes its retirement once");
      --batch.pending;
    } else {
      batch.unproven.Mark();
    }
  }
  return result;
}

std::expected<void, StepRefusal> StepTransaction::PlanRows(Frame& frame) {
  const auto& request = *frame.request;
  const auto& shape = request.shape;
  const auto& program = *frame.entry->planned->program;
  if (std::ranges::none_of(program.inputs(), [](const auto& input) {
        return input.kind == kn::InputKind::kSideRows;
      }))
    return {};
  auto& side_rows = frame.side_rows;
  using RowRead = Frame::RowRead;
  std::vector<RowRead> planned_rows;
  std::size_t tables = 0;
  for (const auto& input : program.inputs())
    if (input.kind == kn::InputKind::kSideRows)
      for (const auto& table : runner_.row_tables_)
        if (table->config.weight.stage == shape.stage &&
            table->config.weight.component == input.component)
          ++tables;
  planned_rows.reserve(tables);
  side_rows.resize(program.inputs().size());
  // One joined slot per component owns its table's landing and row-slot
  // numbering. Independent segmented plans cannot share that storage.
  std::vector<std::uint16_t> components;
  components.reserve(program.inputs().size());
  for (const auto& input : program.inputs()) {
    if (input.kind != kn::InputKind::kSideRows) continue;
    if (std::ranges::find(components, input.component) != components.end())
      return Refused("side-table components require one joined row input");
    components.push_back(input.component);
  }
  // A segment's own IDs (SegmentWork::side) are one input's: a step reading
  // several side tables takes none.
  if (components.size() > 1 &&
      std::ranges::any_of(request.work, [](const SegmentWork& w) { return !w.side.empty(); }))
    return Refused("a segment's side rows name one side table; this step reads several");
  for (std::size_t index = 0; index < program.inputs().size(); ++index) {
    const auto& input = program.inputs()[index];
    if (input.kind != kn::InputKind::kSideRows) continue;
    auto& ids = side_rows[index];
    if (!request.side_rows.empty()) {
      if (input.bytes != request.side_rows.size_bytes())
        return Refused("the side rows must fill their slot");
      ids.assign(request.side_rows.begin(), request.side_rows.end());
    } else if (auto derived = DeriveSideRows(request, input, ids); !derived) {
      return derived;
    }
    if (auto checked = runner_.source_->CheckSideRows(shape.stage, input.component, ids); !checked)
      return Refused(checked.error());
    // Deduplicate and sort `ids` once per component and share across all parts
    // (e.g. MLX codes+scales+biases) that agree on row count and slot capacity.
    std::optional<PleDistinctRows> shared_distinct;
    std::uint64_t shared_table_rows = 0;
    std::uint64_t shared_capacity = 0;
    for (auto& table : runner_.row_tables_) {
      if (table->config.weight.stage != shape.stage ||
          table->config.weight.component != input.component)
        continue;
      // Stalled reads of an earlier step are harvested first: once none is
      // left in flight, the ring and its landing serve again.
      if (!ModelRunner::SettleRowReads(*table))
        return Refused("row-table reads have unproven completion", false);
      std::expected<PleRowPlan, std::string> plan;
      bool reused_shared = false;
      if (!shared_distinct.has_value()) {
        auto distinct = PlanPleDistinct(ids, table->table.rows, table->capacity);
        if (!distinct) return Refused(distinct.error());
        shared_distinct = std::move(*distinct);
        shared_table_rows = table->table.rows;
        shared_capacity = table->capacity;
        plan = PlanPleRowsFromDistinct(table->table, *shared_distinct, table->landing_bytes,
                                       table->capacity);
        reused_shared = true;
      } else if (table->table.rows == shared_table_rows && table->capacity == shared_capacity) {
        plan = PlanPleRowsFromDistinct(table->table, *shared_distinct, table->landing_bytes,
                                       table->capacity);
        reused_shared = true;
      } else {
        plan = PlanPleRows(table->table, ids, table->landing_bytes, table->capacity);
      }
      if (!plan) return Refused(plan.error());
      // One side-row input is staged from its first part's remap. Every
      // other part must agree in lookup order, not just in its unique IDs.
      if (!reused_shared) {
        for (const auto& prior : planned_rows) {
          if (prior.table->config.weight.stage == shape.stage &&
              prior.table->config.weight.component == input.component &&
              prior.plan.slots != plan->slots)
            return Refused("a side table's parts disagree on row-slot mapping");
        }
      }
      planned_rows.push_back({.table = table.get(), .plan = std::move(*plan)});
    }
  }

  frame.row_reads = std::move(planned_rows);
  return {};
}

std::expected<void, StepRefusal> StepTransaction::Plan(Frame& frame) {
  auto& transaction = *this;
  const auto& request = *frame.request;
  const auto& shape = request.shape;
  if (frame.batch) {
    for (std::size_t i = 0; i < shape.segments.size(); ++i) {
      const auto* permit = authorization().empty() ? nullptr : &authorization()[i];
      if (auto allowed =
              runner_.CheckAdmission(shape.segments[i], shape.stage, request.advance, permit);
          !allowed)
        return allowed;
    }
    for (const auto& proof : frame.admitted)
      if (auto backed = proof.live->CheckUsed(proof.ranges); !backed)
        return Refused(backed.error());
    if (auto places = runner_.slots_.CheckPlaces(); !places) return Refused(places.error());
    return {};
  }
  // Row-table input validation precedes admission: even zeroing newly
  // backed state is work a malformed set of side rows must not cause.
  // Planning binds stable virtual addresses only; PlanStep pins the plan
  // across admission and the eventual job.
  std::expected<ModelRunner::Plans::Entry*, std::string> entry_of = nullptr;
  const bool uses_side_rows = shape.stage < runner_.stage_facts_.size()
                                  ? runner_.stage_facts_[shape.stage].uses_side_rows
                                  : runner_.source_->StageFacts(shape.stage).uses_side_rows;
  if (!runner_.row_tables_.empty() || !request.side_rows.empty() || uses_side_rows) {
    entry_of = runner_.Planned(shape);
    if (!entry_of) return Refused(entry_of.error());
    frame.entry = *entry_of;
    if (auto reads = PlanRows(frame); !reads) return reads;
  }
  // Every owner's own cells (what it reads alone: its rows at its state's
  // alignment, exactly as a lone step's segment admits them) before any
  // owner's wider reads for the join (a joined alignment, a common read
  // through a peer's cells): widened first, an early owner could take what
  // a later owner's own rows need and keep it, refusing that owner in every
  // wave while capacity for both owners' own reads was there. A refusal
  // there is the owner's alone too; one in the widening is not (`widening`).
  // A widening refused for a later owner keeps the earlier owners' (clean,
  // leased growth they read once their positions reach it): bounded by the
  // join's reads, not released (docs/engine.md).
  if (auto admitted = transaction.Admit(request); !admitted)
    return std::unexpected(std::move(admitted.error()));
  if (auto places = runner_.slots_.CheckPlaces(); !places) return Refused(places.error());
  if (*entry_of == nullptr) {
    entry_of = runner_.Planned(shape);
    if (!entry_of) return Refused(entry_of.error());
    frame.entry = *entry_of;
    if (auto reads = PlanRows(frame); !reads) return reads;
  }
  frame.entry = *entry_of;

  return {};
}

std::expected<void, StepRefusal> StepTransaction::Stage(Frame& frame) {
  const auto& request = *frame.request;
  const auto& shape = request.shape;
  auto& entry = *frame.entry;
  auto& program = *entry.planned->program;
  if (auto* link = program.collective()) {
    const auto* phase = request.collective_phase;
    const auto health = link->Health();
    if (frame.batch || request.pipeline.enabled || !phase || !phase->timeout_ns ||
        !health.connected || health.error != providers::CollectiveError::kNone ||
        health.session != providers::SeqSession(phase->seq_base) ||
        !providers::AdvanceSeqBase(phase->seq_base, program.wire_ops()))
      return Refused("invalid collective phase, session or execution mode");
    frame.report.wire_ops = program.wire_ops();
  } else if (request.collective_phase) {
    return Refused("collective phase on a local program");
  }
  auto& side_rows = frame.side_rows;
  auto& row_reads = frame.row_reads;
  auto& copies = frame.copies;
  auto& outputs = frame.outputs;
  auto& features = frame.features;
  auto& carries = frame.carries;
  auto& taps = frame.taps;
  using RowRead = Frame::RowRead;
  if (frame.batch && !frame.preflight) {
    auto& data = *batch_.data_;
    if (!data.private_resources) {
      const auto& prepared = data.entries[batch_index_];
      auto* original = data.pinned + prepared.inputs_first;
      auto& ordinary = runner_.programs_.runs();
      if (prepared.measured.inputs)
        std::memcpy(ordinary.staging(), original,
                    static_cast<std::size_t>(prepared.measured.inputs));
      // The immutable preflight layout already names the existing global
      // staging used by these cached recordings. No new layout allocation or
      // optional capacity decision occurs between batch steps.
      frame.execution = ordinary;
    }
    features->resize(frame.feature_capacity);
    CopySink feature_sink{std::span(*features)};
    if (auto emitted = runner_.EmitFeatureCopies(program, request, feature_sink); !emitted)
      return Refused(emitted.error());
    features->resize(feature_sink.size());
    carries->resize(frame.carry_capacity);
    CopySink carry_sink{std::span(*carries)};
    if (auto emitted = runner_.EmitCarryCopies(program, request, carry_sink); !emitted)
      return Refused(emitted.error());
    carries->resize(carry_sink.size());
    taps->resize(frame.tap_capacity);
    CopySink tap_sink{std::span(*taps)};
    if (auto emitted = runner_.EmitTapCarries(shape, tap_sink); !emitted)
      return Refused(emitted.error());
    taps->resize(tap_sink.size());
    if (entry.planned->positioned) {
      std::array<std::uint32_t, Frame::kOwners> past{};
      for (std::size_t i = 0; i != shape.segments.size(); ++i) past[i] = shape.segments[i].past;
      if (auto positioned = program.Position(std::span(past).first(shape.segments.size()));
          !positioned)
        return Refused(positioned.error().detail);
    }
    return {};
  }
  // Helper: locate a segment's retained F32 logits slice (handles per-segment
  // and joined retained slots identically to ggml/lower.cc).
  const auto retained_slice =
      [&](std::size_t seg_idx) -> std::optional<std::pair<std::uint64_t, std::uint64_t>> {
    const auto retained = program.retained();
    const auto& seg = shape.segments[seg_idx];
    if (seg.outputs == 0) return std::nullopt;
    const auto kept = std::ranges::find_if(retained, [&](const kn::OutputSlot& slot) {
      return slot.segment == seg_idx || slot.segment == ir::kJoinedSegment;
    });
    if (kept == retained.end() || kept->bytes == 0) return std::nullopt;
    if (kept->segment == ir::kJoinedSegment) {
      std::uint64_t total_out = 0;
      std::uint64_t first_out = 0;
      for (std::size_t i = 0; i < shape.segments.size(); ++i) {
        if (i < seg_idx) first_out += shape.segments[i].outputs;
        total_out += shape.segments[i].outputs;
      }
      if (total_out == 0 || kept->bytes % total_out != 0) return std::nullopt;
      const std::uint64_t row_bytes = kept->bytes / total_out;
      return std::pair{kept->device_address + (first_out * row_bytes), row_bytes};
    }
    if (kept->bytes % seg.outputs != 0) return std::nullopt;
    return std::pair{kept->device_address, kept->bytes / seg.outputs};
  };

  // Unchained Phase::kDraft VRAM draft-logit stashes (BP-20).
  frame.draft_stashes.clear();
  if (shape.phase == pl::Phase::kDraft) {
    for (std::size_t s = 0; s < shape.segments.size(); ++s) {
      const auto& w = request.work[s];
      if (w.draft_stash_row < 0) continue;
      const auto& seg = shape.segments[s];
      if (seg.outputs != 1 || !seg.greedy || runner_.draft_logits_.base == 0 ||
          std::cmp_greater_equal(w.draft_stash_row, runner_.config_.max_sampled_draft_rows)) {
        return Refused("draft logit stash row exceeds runner capacity");
      }
      const auto slice = retained_slice(s);
      if (!slice || slice->second == 0 || slice->second > runner_.draft_logits_row_bytes_) {
        return Refused("draft step retained no stashable F32 logits");
      }
      frame.draft_stashes.push_back({.to = runner_.DraftLogitsAddress(
                                         seg.slot, static_cast<std::uint32_t>(w.draft_stash_row)),
                                     .from = slice->first,
                                     .bytes = slice->second,
                                     .slot = seg.slot,
                                     .row = static_cast<std::uint32_t>(w.draft_stash_row)});
    }
  }

  // Parallel GPU speculative rejection verification descriptors (BP-20).
  frame.any_sampled_verify = false;
  frame.sampled_verify_count = 0;
  frame.sampled_verify_offset = {};
  frame.seg_sampled_verify = {};
  frame.sampled_verify_descs.clear();
  for (std::size_t s = 0; s < shape.segments.size(); ++s) {
    const auto& w = request.work[s];
    if (!w.sampled_verify) continue;
    const auto& seg = shape.segments[s];
    if (shape.stage != 0 || shape.phase != pl::Phase::kVerify || !seg.greedy || seg.sampled ||
        !seg.want_head || seg.outputs == 0) {
      return Refused("sampled_verify requires a greedy non-sampled target kVerify segment");
    }
    if (w.sample.size() != std::size_t{seg.outputs} * execution::kSampleRowWords) {
      return Refused("sampled_verify requires one packed sample row per verify output");
    }
    if (!w.sampled_verify_drafts.empty() && w.sampled_verify_drafts.size() != seg.outputs) {
      return Refused("sampled_verify_drafts length must match verify output rows");
    }
    if (runner_.sampled_verify_dev_.base == 0 || runner_.sampled_verify_desc_host_ == nullptr ||
        runner_.sampled_verify_out_host_ == nullptr ||
        frame.sampled_verify_count > runner_.sampled_verify_capacity_ ||
        seg.outputs > runner_.sampled_verify_capacity_ - frame.sampled_verify_count) {
      return Refused("sampled_verify exceeds runner descriptor/output capacity");
    }
    const auto slice = retained_slice(s);
    if (!slice || slice->second == 0 || slice->second % sizeof(float) != 0) {
      return Refused("sampled_verify requires retained target F32 logits");
    }
    const std::uint64_t p_row_floats = slice->second / sizeof(float);
    const std::uint64_t n = (w.sampled_verify_vocab > 0 && w.sampled_verify_vocab < p_row_floats)
                                ? std::uint64_t{w.sampled_verify_vocab}
                                : p_row_floats;
    if (n == 0 || n > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
      return Refused("sampled_verify vocabulary width is out of range");
    }
    if (w.sampled_verify_neural_rows > 0 &&
        (runner_.draft_logits_.base == 0 ||
         w.sampled_verify_neural_rows > runner_.config_.max_sampled_draft_rows ||
         runner_.draft_logits_row_bytes_ < n * sizeof(float))) {
      return Refused("sampled_verify neural draft rows exceed runner draft-logit stash");
    }
    const std::uint32_t base_idx = frame.sampled_verify_count;
    const std::uint64_t out_dev_base =
        runner_.sampled_verify_dev_.base + runner_.sampled_verify_out_offset_;
    constexpr std::uint64_t kRecBytes =
        std::uint64_t{execution::kSampleRecordWords} * sizeof(std::int32_t);
    for (std::uint32_t r = 0; r < seg.outputs; ++r) {
      const std::int32_t* sw = w.sample.data() + (std::size_t{r} * execution::kSampleRowWords);
      const auto u32 = [sw](std::size_t idx) { return std::bit_cast<std::uint32_t>(sw[idx]); };
      std::int32_t draft_tok = -1;
      if (!w.sampled_verify_drafts.empty()) {
        draft_tok = w.sampled_verify_drafts[r];
      } else if (r + 1 < w.tokens.size()) {
        draft_tok = w.tokens[r + 1];
      }
      const bool use_q =
          (draft_tok >= 0 && r < w.sampled_verify_neural_rows && r + 1 < seg.outputs);
      if (use_q) {
        const std::size_t stash_at =
            (std::size_t{seg.slot} * runner_.config_.max_sampled_draft_rows) + r;
        if (stash_at >= runner_.draft_logits_stashed_bytes_.size() ||
            runner_.draft_logits_stashed_bytes_[stash_at] < n * sizeof(float)) {
          return Refused("sampled_verify draft-logit stash is narrower than verify vocabulary");
        }
      }
      const std::uint32_t rec_idx = base_idx + r;
      frame.sampled_verify_descs.push_back(kernels::paging::SampledVerifyRowDesc{
          .p_logits = slice->first + (std::uint64_t{r} * slice->second),
          .q_logits = use_q ? runner_.DraftLogitsAddress(seg.slot, r) : 0,
          .out_record = out_dev_base + (std::uint64_t{rec_idx} * kRecBytes),
          .seed = std::uint64_t{u32(4)} | (std::uint64_t{u32(5)} << 32U),
          .stream = std::uint64_t{u32(6)} | (std::uint64_t{u32(7)} << 32U),
          .position = std::uint64_t{u32(8)} | (std::uint64_t{u32(9)} << 32U),
          .n = static_cast<std::int32_t>(n),
          .draft_token = draft_tok,
          .temperature = std::bit_cast<float>(sw[0]),
          .top_k = u32(1),
          .top_p = std::bit_cast<float>(sw[2]),
          .min_p = std::bit_cast<float>(sw[3]),
          .score_top = u32(11),
          .reserved = 0});
    }
    frame.any_sampled_verify = true;
    frame.seg_sampled_verify[s] = true;
    frame.sampled_verify_offset[s] = base_idx;
    frame.sampled_verify_count += seg.outputs;
  }

  // Exact output payload and segment-view metadata are funded/allocated
  // before queueing. Joining owners shares immutable backing rather than
  // allocating one duplicate of the joined output for every owner.
  std::array<std::uint64_t, Frame::kOwners> segment_bytes{};
  std::uint64_t joined_bytes = 0;
  // Each owner's confidence rows sit where the publication's copy (in this
  // same order) puts them.
  frame.report.confidence = {};
  for (const auto& output : program.outputs()) {
    if (output.segment != ir::kJoinedSegment && output.segment >= shape.segments.size())
      return Refused("an output names no admitted segment");
    if (output.kind == kn::OutputKind::kConfidence) {
      if (output.segment == ir::kJoinedSegment ||
          frame.report.confidence.at(output.segment).bytes != 0)
        return Refused("a step's confidence rows are not one per owner");
      frame.report.confidence.at(output.segment) = {.offset = segment_bytes[output.segment],
                                                    .bytes = output.bytes};
    }
    const std::uint64_t out_bytes =
        (output.segment != ir::kJoinedSegment && output.kind == kn::OutputKind::kHead &&
         frame.seg_sampled_verify[output.segment])
            ? std::uint64_t{shape.segments[output.segment].outputs} *
                  execution::kSampleRecordWords * sizeof(std::int32_t)
            : output.bytes;
    auto& count =
        output.segment == ir::kJoinedSegment ? joined_bytes : segment_bytes[output.segment];
    if (__builtin_add_overflow(count, out_bytes, &count))
      return Refused("host output payload inventory overflows");
  }
  bool over_budget = false;
  auto owned =
      HostOutputs::Allocate(runner_.node_, std::span(segment_bytes).first(shape.segments.size()),
                            joined_bytes, &over_budget);
  if (!owned) {
    // Its shortfall, while the step's other resources are still held.
    std::uint64_t needed = joined_bytes;
    std::uint64_t short_bytes = 0;
    for (std::size_t s = 0; s < shape.segments.size(); ++s)
      if (__builtin_add_overflow(needed, segment_bytes[s], &needed)) needed = 0;
    if (const auto free = runner_.node_.FreeBytes(); over_budget && free && needed > *free)
      short_bytes = needed - *free;
    return std::unexpected(StepRefusal{
        .what = owned.error(), .capacity_refused = over_budget, .short_bytes = short_bytes});
  }
  frame.report.outputs = std::move(*owned);
  frame.report.joined = frame.report.outputs.joined();
  // Inputs, staged by slot.
  const auto fill = [&](std::size_t index,
                        std::span<std::byte> out) -> std::expected<void, std::string> {
    const kn::InputSlot& in = program.inputs()[index];
    const bool joined = in.segment == ir::kJoinedSegment;
    const std::size_t segment = in.segment;
    if (!joined && segment >= shape.segments.size()) return Error("an input names no segment");
    components::InputValueSink values(out, sizeof(std::int32_t), true);
    switch (in.kind) {
      case kn::InputKind::kTokens:
        if (!joined) {
          const auto tokens = request.work[in.segment].tokens;
          if (tokens.size() != shape.segments[in.segment].rows) return Error("a segment's tokens");
          return WriteRows(out, tokens);
        }
        for (std::size_t i = 0; i < shape.segments.size(); ++i) {
          const auto tokens = request.work[i].tokens;
          if (tokens.size() != shape.segments[i].rows) return Error("a segment's tokens");
          for (const auto token : tokens) values.push_back(token);
        }
        return values.Finish();
      case kn::InputKind::kPositions: {
        // Each segment's rotary positions under its rotary map (M-RoPE's),
        // per-sub-sequence positions for packed stateless segments, or
        // explicit positions (e.g. restarted decision question positions).
        std::array<std::span<const RotaryGrid>, Frame::kOwners> rotary{};
        std::array<std::span<const std::uint32_t>, Frame::kOwners> packed{};
        std::array<std::span<const std::int32_t>, Frame::kOwners> explicit_pos{};
        for (std::size_t i = 0; i < shape.segments.size(); ++i) {
          rotary[i] = request.work[i].rotary;
          packed[i] = request.work[i].packed_lengths;
          explicit_pos[i] = request.work[i].positions;
        }
        return step_inputs::WritePositions(in, shape,
                                           std::span(rotary).first(shape.segments.size()), out,
                                           std::span(packed).first(shape.segments.size()),
                                           std::span(explicit_pos).first(shape.segments.size()));
      }
      case kn::InputKind::kOutputRows: {
        bool any_explicit = false;
        std::array<std::span<const std::int32_t>, Frame::kOwners> explicit_out{};
        for (std::size_t i = 0; i < shape.segments.size(); ++i) {
          explicit_out[i] = request.work[i].output_rows;
          if (!explicit_out[i].empty()) any_explicit = true;
        }
        if (any_explicit) {
          return step_inputs::WriteOutputRows(
              shape, std::span(explicit_out).first(shape.segments.size()), out);
        }
        return step_inputs::WriteComputed(in, shape, out);
      }
      case kn::InputKind::kQueryTags:
        if (joined || !shape.segments[segment].decision)
          return Error("decision query tags of no decision segment");
        return step_inputs::WriteDecisionTags(request.work[segment].q_tags,
                                              shape.segments[segment].rows, out);
      case kn::InputKind::kCellTags:
        if (joined || !shape.segments[segment].decision)
          return Error("decision cell tags of no decision segment");
        return step_inputs::WriteDecisionTags(request.work[segment].cell_tags, in.read, out);
      case kn::InputKind::kLabelIds:
        if (joined || !shape.segments[segment].decision)
          return Error("decision label ids of no decision segment");
        return step_inputs::WriteLabelIds(request.work[segment].label_ids,
                                          shape.segments[segment].label_count, out);
      case kn::InputKind::kSequenceBounds: {
        if (!joined) return Error("sequence bounds are the step's");
        std::array<std::span<const std::uint32_t>, Frame::kOwners> packed{};
        for (std::size_t i = 0; i < shape.segments.size(); ++i)
          packed[i] = request.work[i].packed_lengths;
        return step_inputs::WriteSequenceBounds(
            shape, std::span(packed).first(shape.segments.size()), out);
      }
      case kn::InputKind::kEmbeds:
        if (joined || !shape.segments[segment].embeds) return Error("injected rows of no segment");
        return step_inputs::WriteEmbeds(request.work[segment].injected,
                                        shape.segments[segment].rows, out);
      case kn::InputKind::kEmbedRows: {
        if (!joined) return Error("the injected rows' map is the step's");
        std::array<std::span<const InjectedRows>, Frame::kOwners> injected{};
        for (std::size_t i = 0; i < shape.segments.size(); ++i)
          injected[i] = request.work[i].injected;
        return step_inputs::WriteEmbedRows(shape, std::span(injected).first(shape.segments.size()),
                                           out);
      }
      case kn::InputKind::kSpanEnds:
        if (joined || !shape.segments[segment].spans) return Error("span ends of no segment");
        return step_inputs::WriteSpanEnds(shape.segments[segment], request.work[segment].spans,
                                          out);
      case kn::InputKind::kLayerEmbeds: {
        if (!joined) return Error("layer injected rows are the step's");
        std::array<std::span<const InjectedRows>, Frame::kOwners> injected{};
        for (std::size_t i = 0; i < shape.segments.size(); ++i)
          injected[i] = request.work[i].injected;
        return step_inputs::WriteLayerEmbeds(
            shape, std::span(injected).first(shape.segments.size()), in.component, out);
      }
      case kn::InputKind::kSideRows: {
        const auto ids = std::span(side_rows[index]);
        if (ids.size_bytes() != out.size()) {
          return Error("the side rows must fill their slot");
        }
        for (const RowRead& read : row_reads) {
          if (read.table->config.weight.component == in.component) {
            return WriteRows(out, read.plan.slots);
          }
        }
        return WriteRows(out, ids);
      }
      case kn::InputKind::kSampleRows: {
        // Each output row's parameters and key: a sampled segment's from its
        // work, any other's at temperature 0 (its argmax is its output).
        if (!joined) return Error("the sample rows are the step's");
        static const auto greedy_row =
            execution::PackSampleRow({.temperature = 0.0F}, execution::SamplingKey{});
        for (std::size_t i = 0; i < shape.segments.size(); ++i) {
          const pl::Segment& s = shape.segments[i];
          const auto words = request.work[i].sample;
          if (s.sampled ? words.size() != std::size_t{s.outputs} * execution::kSampleRowWords
                        : (!request.work[i].sampled_verify && !words.empty()))
            return Error("a sampled segment's parameters and keys, a row each, and no others");
          if (s.sampled) {
            for (const auto word : words) values.push_back(word);
          } else {
            for (std::uint32_t o = 0; o < s.outputs; ++o)
              for (const auto word : greedy_row) values.push_back(word);
          }
        }
        return values.Finish();
      }
      case kn::InputKind::kSegmentBytes: {
        if (joined) return Error("a segment's bytes name no segment");
        const auto bytes = request.work[in.segment].bytes;
        if (bytes.size() > out.size()) return Error("a segment's bytes exceed their slot");
        std::ranges::copy(bytes, out.begin());
        std::fill(out.begin() + static_cast<std::ptrdiff_t>(bytes.size()), out.end(), std::byte{0});
        return {};
      }
      case kn::InputKind::kStepBytes:
        if (in.partition_constant) {
          std::span<const std::byte> value;
          for (const auto& binding : request.partition_constants) {
            if (binding.tensor != in.tensor) continue;
            if (!value.empty() || binding.bytes.empty() || binding.bytes.size() != out.size())
              return Error("duplicate or invalid partition constant");
            value = binding.bytes;
          }
          if (value.empty()) return Error("missing partition constant");
          std::ranges::copy(value, out.begin());
          return {};
        }
        if (in.phase_control) {
          if (!request.collective_phase || out.size() != sizeof(providers::PhaseControl))
            return Error("invalid phase slot");
          std::memcpy(out.data(), request.collective_phase, out.size());
          return {};
        }
        if (request.step_bytes.size() > out.size())
          return Error("the step's bytes exceed their slot");
        std::ranges::copy(request.step_bytes, out.begin());
        std::fill(out.begin() + static_cast<std::ptrdiff_t>(request.step_bytes.size()), out.end(),
                  std::byte{0});
        return {};
      case kn::InputKind::kBlockPositions: {
        std::array<std::span<const RotaryGrid>, Frame::kOwners> rotary{};
        for (std::size_t i = 0; i < shape.segments.size(); ++i) rotary[i] = request.work[i].rotary;
        return step_inputs::WriteBlockPositions(
            in, shape, std::span(rotary).first(shape.segments.size()), out);
      }
      case kn::InputKind::kStoreCells:
      case kn::InputKind::kMask:
      case kn::InputKind::kMaskF32:
      case kn::InputKind::kVisibleCells:
      case kn::InputKind::kCellPositions:
      case kn::InputKind::kHostComputed:
      case kn::InputKind::kHadamard:
      case kn::InputKind::kHadamardSigns:
        // A fixed tensor's cell, and a verify's whole step's rows, are
        // every segment's.
        if (in.kind != kn::InputKind::kOutputRows &&
            (in.kind != kn::InputKind::kHostComputed || in.host == nullptr || !in.host->joined) &&
            in.kind != kn::InputKind::kHadamard && in.kind != kn::InputKind::kHadamardSigns &&
            joined && !in.cells.fixed && !in.cells.per_row)
          return Error("an input names no segment");
        if (in.commit_save) {
          components::InputValueSink rows(out, sizeof(std::int64_t));
          for (const pl::Segment& s : shape.segments) {
            for (std::uint32_t r = 0; r < s.rows; ++r) {
              rows.push_back((std::int64_t{s.slot} * runner_.config_.max_verify_rows) + r);
            }
          }
          return rows.Finish();
        }
        if (in.spans) {
          if (joined || !shape.segments[segment].spans) return Error("a spans mask of no segment");
          return WriteComputed(in, shape, out, request.work[segment].spans);
        }
        return WriteComputed(in, shape, out);
      case kn::InputKind::kFeatures:
        return Error("a step's features are copied on the device, never staged");
    }
    return Error("an unknown input kind");
  };
  base::Check(
      entry.planned->shared_wrapper == nullptr || !entry.planned->shared_wrapper->needs_rebind(),
      "a step cannot stage or queue an unrebound shared plan");
  auto& runs = entry.runs[0];
  if (!frame.preflight && !program.routed() && frame.execution.graphs() && runs.has_graph()) {
    auto reused = frame.execution.StageInto(program.inputs(), runs.copies, fill, 0);
    if (!reused) return Refused(reused.error());
    if (*reused) {
      frame.staged_copies = &runs.copies;
    } else {
      copies = frame.execution.Stage(program.inputs(), fill, 0);
      if (!copies) return Refused(copies.error());
    }
  } else {
    copies = frame.execution.Stage(program.inputs(), fill, 0);
    if (!copies) return Refused(copies.error());
  }
  outputs = ModelRunner::OutputCopies(program, frame.output_base, frame.output_bytes);
  if (!outputs) return Refused(outputs.error());
  // A drafter's features, copied in on the device before its run, and its
  // next features carried to its slots' carries after it.
  if (frame.preflight) {
    features = Copies(frame.feature_capacity);
    carries = Copies(frame.carry_capacity);
    taps = Copies(frame.tap_capacity);
  } else {
    features = runner_.FeatureCopies(program, request);
    if (!features) return Refused(features.error());
  }
  if (!frame.preflight) {
    carries = runner_.CarryCopies(program, request);
    if (!carries) return Refused(carries.error());
    taps = runner_.TapCarries(shape);
    if (!taps) return Refused(taps.error());
  }
  if (entry.planned->positioned) {
    // Between jobs: no run of this program is in flight.
    std::array<std::uint32_t, Frame::kOwners> past{};
    for (std::size_t i = 0; i < shape.segments.size(); ++i) past[i] = shape.segments[i].past;
    if (auto positioned =
            entry.planned->program->Position(std::span(past).first(shape.segments.size()));
        !positioned) {
      return Refused(std::format("positioning a step: {}", positioned.error().detail));
    }
  }

  return {};
}

std::expected<void, StepRefusal> StepTransaction::PrepareLookahead(Frame& frame) {
  if (frame.batch && !frame.preflight) return {};  // prepared before any numeric child
  const auto& request = *frame.request;
  const auto& shape = request.shape;
  auto& entry = *frame.entry;
  auto& capture = frame.capture;
  auto& capture_first = frame.capture_first;
  auto& upcoming = frame.upcoming;
  auto& upcoming_copies = frame.upcoming_copies;
  auto& upcoming_outputs = frame.upcoming_outputs;
  auto& funded = frame.funded;
  auto& meanwhile = frame.meanwhile;
  const StepAhead& ahead = request.ahead;
  const auto shapes = ahead.shapes();
  // Admit actual container capacity before allocating any speculative metadata.
  // Two canonical keys suffice for exact O(n^2) deduplication. The emitter
  // counts words without allocating; a changed count/fill suppresses lookahead.
  const auto prepare = [&]() -> bool {
    if (shapes.empty()) return false;
    constexpr std::uint64_t kAllocatorMetadata = 64;
    std::uint64_t bytes = 0;
    if (__builtin_mul_overflow(std::uint64_t{shapes.size()}, std::uint64_t{sizeof(Lookahead::Slot)},
                               &bytes) ||
        __builtin_add_overflow(bytes, std::uint64_t{sizeof(Lookahead)} + (2 * kAllocatorMetadata),
                               &bytes) ||
        bytes > static_cast<std::uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()))
      return false;
    auto storage = runner_.node_.PrepayHost(bytes);
    if (!storage) return false;
    auto owned = std::unique_ptr<Lookahead, LookaheadDelete>(new (std::nothrow) Lookahead);
    if (!owned) return false;
    owned->storage_payment = std::move(*storage);
    owned->slots.reset(new (std::nothrow) Lookahead::Slot[shapes.size()]);
    if (!owned->slots) return false;
    owned->count = shapes.size();
    owned->inventory = ahead;
    std::size_t segments = 0;
    for (const auto& candidate : shapes)
      if (candidate) segments = std::max(segments, candidate->segments.size());
    if (segments) {
      if (__builtin_mul_overflow(std::uint64_t{segments}, std::uint64_t{2 * sizeof(pl::Segment)},
                                 &bytes) ||
          __builtin_add_overflow(bytes, 2 * kAllocatorMetadata, &bytes) ||
          bytes > static_cast<std::uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()))
        return false;
      auto paid = runner_.node_.PrepayHost(bytes);
      if (!paid) return false;
      owned->segment_payment = std::move(*paid);
      owned->key.shape.segments.reserve(segments);
      owned->prior.shape.segments.reserve(segments);
    }
    std::size_t words = 0;
    for (const auto& candidate : shapes) {
      if (!candidate || !runner_.CheckShape(*candidate)) continue;
      runner_.NormalizeKeyShape(*candidate, owned->key.shape);
      auto count = runner_.source_->CountShapeParameters(owned->key.shape);
      if (!count) return false;
      words = std::max(words, *count);
    }
    if (words) {
      if (__builtin_mul_overflow(std::uint64_t{words}, std::uint64_t{2 * sizeof(std::uint64_t)},
                                 &bytes) ||
          __builtin_add_overflow(bytes, 2 * kAllocatorMetadata, &bytes) ||
          bytes > static_cast<std::uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()))
        return false;
      auto paid = runner_.node_.PrepayHost(bytes);
      if (!paid) return false;
      owned->parameter_payment = std::move(*paid);
      owned->key.parameters.reserve(words);
      owned->prior.parameters.reserve(words);
    }
    for (std::size_t k = 0; k < shapes.size(); ++k) {
      if (!shapes[k] || !runner_.CheckShape(*shapes[k])) continue;
      if (!runner_.FillKey(*shapes[k], owned->key, true)) return false;
      auto& slot = owned->slots[k];
      slot.keyed = true;
      if (owned->key == entry.key) {
        slot.cached = &entry;
        continue;
      }
      bool duplicate = false;
      for (std::size_t prior = 0; prior < k; ++prior) {
        if (!owned->slots[prior].keyed) continue;
        if (!runner_.FillKey(*shapes[prior], owned->prior, true)) return false;
        if (owned->key == owned->prior) {
          slot.cached = owned->slots[prior].cached;
          duplicate = true;
          break;
        }
      }
      if (duplicate) continue;
      slot.distinct = true;
      slot.cached = runner_.plans_.Find(owned->key);
      // Another assignment's program bound for this one costs no build.
      if (slot.cached == nullptr) slot.cached = runner_.Share(*shapes[k]);
    }
    lookahead_ = std::move(owned);
    return true;
  };
  const bool prepared = prepare();
  if (!prepared && !shapes.empty()) ++runner_.lookahead_.refused;
  auto* slots = prepared ? lookahead_->slots.get() : nullptr;
  StepPlanRuns& runs = entry.runs[0];
  // A recording made ahead holds the layout its plan's inputs predicted;
  // one that differs from what was staged is dropped (its charge settles).
  if (runner_.programs_.runs().graphs() && runs.has_graph() &&
      &frame.input_copies() != &runs.copies && frame.input_copies() != runs.copies) {
    runs.DropGraph();
    ++runner_.lookahead_.dropped_ahead;
  }
  auto capture_eligible = [&](const pl::StepShape& s) {
    if ((runner_.config_.capture_phases & PhaseBit(s.phase)) == 0) return false;
    if (s.phase == pl::Phase::kPrefill && runner_.config_.max_prefill_capture_rows != 0 &&
        s.rows() > runner_.config_.max_prefill_capture_rows) {
      return false;
    }
    return true;
  };
  const bool shape_capture_eligible = capture_eligible(shape);
  const bool repeats = slots && slots[0].keyed && slots[0].cached == &entry;
  const bool first_capture = (runner_.config_.capture_first_phases & PhaseBit(shape.phase)) != 0 &&
                             shape_capture_eligible && runner_.programs_.runs().graphs() &&
                             runs.eager_runs == 0 && !runs.has_graph() && !runs.uncapturable;
  const bool requested_capture = (runs.capture_on_use || (ahead.capture_ahead && repeats)) &&
                                 shape_capture_eligible && runner_.programs_.runs().graphs() &&
                                 !runs.has_graph() && !runs.uncapturable;
  capture = first_capture ||
            (runs.CaptureDue(runner_.programs_.runs().graphs()) && shape_capture_eligible &&
             (runner_.config_.automatic_capture_phases & PhaseBit(shape.phase)) != 0) ||
            requested_capture;
  if (capture && !runner_.plans_.ChargeGraph(entry)) capture = false;
  capture_first = capture && runs.eager_runs == 0;
  // The next shape's recording, beside this run, when it differs and is
  // already planned.
  if (const pl::StepShape* next_shape = (!shapes.empty() && shapes[0]) ? &*shapes[0] : nullptr;
      ahead.capture_ahead && slots && next_shape != nullptr && !repeats &&
      runner_.programs_.runs().graphs() && capture_eligible(*next_shape) &&
      slots[0].cached != nullptr) {
    upcoming = slots[0].cached;
    const kn::StepProgram& next = *upcoming->planned->program;
    if (next.routed()) {
      // Actual selected experts do not exist yet. Publish an intent only
      // after this step succeeds; next use records under its real flight.
      frame.deferred_recording = upcoming;
      upcoming = nullptr;
    } else {
      auto layout = runner_.programs_.runs().Layout(next.inputs(), 0);
      auto out = runner_.OutputCopies(next);
      if (upcoming->runs[0].has_graph() || upcoming->runs[0].uncapturable ||
          upcoming->runs[0].ahead_refused ||
          (upcoming->planned->shared_wrapper != nullptr &&
           upcoming->planned->shared_wrapper->needs_rebind()) ||
          !layout || !out || !runner_.plans_.ChargeGraph(*upcoming)) {
        upcoming = nullptr;
      } else {
        upcoming_copies = std::move(*layout);
        upcoming_outputs = std::move(*out);
      }
    }
  }
  // Independent optional grants for the requested actual missing candidates.
  std::size_t requested = 0;
  if (slots && runner_.node_.threaded()) {
    for (std::size_t k = 0; k < shapes.size() && requested < ahead.build; ++k) {
      auto& slot = slots[k];
      const auto& candidate_shape = shapes[k];
      if (!slot.distinct || slot.cached || !candidate_shape) continue;
      ++requested;
      ++runner_.lookahead_.attempted;
      const std::uint64_t step_plan_bytes = runner_.single_plan_floor_bytes_ != 0
                                                ? runner_.single_plan_floor_bytes_
                                                : runner_.plan_floor_bytes_;
      std::uint64_t padded = step_plan_bytes;
      const std::uint64_t scale = std::max<std::uint64_t>(2, candidate_shape->segments.size() + 1);
      if (__builtin_mul_overflow(step_plan_bytes, scale, &padded))
        padded = std::numeric_limits<std::uint64_t>::max();
      slot.future.emplace(runner_.node_, padded);
      if (!slot.future->Fund()) {
        slot.future.emplace(runner_.node_, step_plan_bytes);
        if (!slot.future->Fund()) {
          ++runner_.lookahead_.refused;
          continue;
        }
      }
      const auto& inv_shape = lookahead_->inventory.shapes()[k];
      if (!inv_shape) continue;
      slot.build = &*inv_shape;
      funded = true;
    }
  }
  const bool any_row_prefetch =
      runner_.deferred_ple_prefetch_.active ||
      std::ranges::any_of(runner_.row_tables_, [](const auto& t) {
        return t && (t->pending_prefetch_plan.has_value() || t->prefetch_ahead.active());
      });
  meanwhile = (funded || any_row_prefetch) ? std::function<void()>([this, &frame, funded] {
    const auto pump_prefetches = [&]() {
      for (auto& table : runner_.row_tables_) {
        if (table && table->prefetch_ahead.active()) {
          if (table->prefetch_ahead.Pump()) {
            table->prefetch_ready = table->prefetch_ahead.succeeded();
            if (!table->prefetch_ready) {
              table->prefetch_age = 0;
            }
          }
        }
      }
    };
    if (runner_.deferred_ple_prefetch_.active) {
      const auto deferred = runner_.deferred_ple_prefetch_;
      runner_.deferred_ple_prefetch_ = {};
      PrefetchUpcomingPleRows(runner_, deferred.stage, deferred.tokens, deferred.current_end,
                              deferred.upcoming_rows);
    }
    BeginPendingPlePrefetches(runner_);
    pump_prefetches();
    if (funded) {
      for (std::size_t k = 0; k < lookahead_->count; ++k) {
        auto& slot = lookahead_->slots[k];
        if (!slot.build || !slot.future) continue;
        const bool built =
            slot.future->Build([&]() -> std::expected<std::unique_ptr<StepPlanned>, std::string> {
              auto program =
                  runner_.source_->Build(*slot.build, runner_.AddressesFor(*slot.build, false));
              if (!program) return std::unexpected(std::move(program.error()));
              if (!*program) return Error("lookahead source returned no program");
              auto planned = std::make_unique<StepPlanned>();
              planned->program = std::move(*program);
              if (PlannedHostBytes(*planned) <= slot.future->allowance())
                planned->program->ConstructionPaid();
              return planned;
            });
        runner_.lookahead_.built += built;
        frame.report.built_ahead += built;
        runner_.lookahead_.build_seconds += slot.future->seconds();
        pump_prefetches();
      }
    }
    // Drain all active upcoming-chunk PLE prefetches concurrently via WaitAll
    // while the current chunk executes on the GPU so all row-table io_uring
    // rings stay saturated in parallel.
    DrainActivePlePrefetches(runner_);
  })
                                           : std::function<void()>{};

  return {};
}

std::expected<void, StepRefusal> StepTransaction::PrepareFutureState(Frame& frame) {
  auto& transaction = *this;
  const auto& ahead = frame.request->ahead;
  auto& report = frame.report;
  // The next shape's fresh state, prepared before the job.
  if (ahead.prepare && !ahead.shapes().empty()) {
    if (const auto& first_shape = ahead.shapes()[0];
        first_shape && runner_.CheckShape(*first_shape)) {
      for (const pl::Segment& s : first_shape->segments) {
        // Through what that step will back (Admit): its reads, common or not.
        auto prepared =
            runner_.slots_.PrepareThrough(s.slot, std::max(s.past + s.rows, s.read_cells),
                                          first_shape->read_align, first_shape->stage);
        if (!prepared) {
          // A drain that cannot prove its page-ins retired quarantined a
          // state: then the refusal is not clean.
          const bool drained = transaction.FinishPreparations().has_value();
          if (!drained || runner_.slots_.faulted() || !runner_.slots_.usable(s.slot))
            return Refused(prepared.error(), false);
          ++runner_.lookahead_.refused;
          break;  // A clean speculative refusal cannot suppress required work.
        }
        report.prepared_ahead = report.prepared_ahead || *prepared;
      }
      runner_.lookahead_.prepared += report.prepared_ahead;
    }
  }

  return {};
}

std::expected<void, StepRefusal> StepTransaction::PrepareState(Frame& frame) {
  auto& transaction = *this;
  const auto& request = *frame.request;
  const auto& shape = request.shape;
  const bool verify = shape.phase == pl::Phase::kVerify;
  auto& entry = *frame.entry;
  auto& program = *entry.planned->program;
  base::Check(
      entry.planned->shared_wrapper == nullptr || !entry.planned->shared_wrapper->needs_rebind(),
      "a step cannot stage or queue an unrebound shared plan");
  auto& runs = entry.runs[0];
  auto& row_reads = frame.row_reads;
  auto& outputs = frame.outputs;
  auto& carries = frame.carries;
  auto& capture = frame.capture;
  auto& saving = frame.saving;
  using RowRead = Frame::RowRead;
  if (!frame.batch) {
    if (auto future = PrepareFutureState(frame); !future) return future;
  }

  // A verify's saves (D-068): what it writes in each stage, by row, into
  // that stage's snapshot, queued in its job before its run.
  struct ResetSavingOnFailure {
    explicit ResetSavingOnFailure(std::vector<Frame::Saving>& entries_in) : entries(entries_in) {}
    ResetSavingOnFailure(const ResetSavingOnFailure&) = delete;
    ResetSavingOnFailure& operator=(const ResetSavingOnFailure&) = delete;
    ResetSavingOnFailure(ResetSavingOnFailure&&) = delete;
    ResetSavingOnFailure& operator=(ResetSavingOnFailure&&) = delete;
    std::vector<Frame::Saving>& entries;
    bool committed = false;
    ~ResetSavingOnFailure() {
      if (!committed) {
        for (const Frame::Saving& saved_entry : entries) {
          if (saved_entry.live != nullptr) {
            saved_entry.live->BeginSaves();
          }
        }
        entries.clear();
      }
    }
  } reset_saving{saving};

  for (const pl::Segment& s : shape.segments) {
    const bool seg_verify = verify || s.origin_phase == pl::Phase::kVerify;
    if (!seg_verify) continue;
    for (std::size_t stage = 0; stage < runner_.slots_.stages(); ++stage) {
      if (!runner_.Verifies(s.slot, stage)) continue;
      const bool commits =
          runner_.commits_.at((std::size_t{s.slot} * runner_.slots_.stages()) + stage);
      auto writes = model::WritesFor(runner_.slots_.layout(stage), s.past, s.rows,
                                     {.commits = commits, .drafter = stage != 0});
      if (!writes) {
        const bool drained = transaction.FinishPreparations().has_value();
        return Refused(std::format("a verify's saves: {}", writes.error()), drained);
      }
      LiveState& live = runner_.slots_.live(s.slot, stage);
      live.BeginSaves();
      const std::uint64_t base = live.base(0);
      Status saved;
      bool any = false;
      for (std::uint32_t r = 0; r < s.rows && saved; ++r) {
        for (const model::StateRange& range : writes->rows[r]) {
          saved = live.Save(base + range.offset, range.bytes, r);
          if (!saved) break;
          any = true;
        }
      }
      for (const model::StateRange& range : writes->scratch) {
        if (!saved) break;
        saved = live.Save(base + range.offset, range.bytes, -1);
        any = true;
      }
      if (!saved) {
        live.BeginSaves();
        if (!transaction.FinishPreparations()) return Refused(saved.error(), false);
        return Refused(saved.error(), true, s.slot);
      }
      // Every stage it writes or commits, even one that saves nothing
      // (every tensor it writes there truncates): its rows await their
      // Accept, and a failure undoes it whole (by nothing), never
      // quarantines it.
      saving.push_back({.live = &live, .rows = s.rows, .any = any});
    }
  }

  if (!row_reads.empty()) {
    // Drain any in-flight prefetches (e.g. Chunk 0 early prefetch) across all
    // row tables concurrently before checking per-table hits.
    DrainActivePlePrefetches(runner_);
  }
  for (RowRead& read : row_reads) {
    ModelRunner::RowTableState& table = *read.table;
    const int fd =
        table.external_fd.valid()
            ? table.external_fd.get()
            : runner_.config_.weights[table.config.weight.stage].weights->shard_fd(table.shard);
    if (fd < 0)
      return Refused("a row table's shard is not open",
                     transaction.FinishPreparations().has_value());
    // A prepared batch step planned its rows at preparation: an earlier
    // step's reads that stalled since must be harvested before this ring
    // takes new ones (their tokens restart at 0, as these would).
    if (!ModelRunner::SettleRowReads(table)) {
      [[maybe_unused]] const auto finished = transaction.FinishPreparations();
      return Refused("row-table reads have unproven completion", false);
    }
    table.step_used_cache = false;
    table.step_from_prefetch = false;
    table.pending_cache_insert = false;
    table.pending_prefetch_warm = false;
    table.pending_warm_landing_offset = 0;
    table.active_landing_offset = table.landing_offset;
    if (table.prefetch_ready && table.prefetch_ahead.succeeded() &&
        table.prefetch_landing() != nullptr && table.prefetched_plan.reads == read.plan.reads) {
      table.active_landing_offset = table.prefetch_landing_offset;
      std::swap(table.prefetch_landing_offset, table.alt_prefetch_landing_offset);
      table.prefetch_ready = false;
      table.prefetch_age = 0;
      table.step_from_prefetch = true;
    } else {
      if (table.prefetch_ready) {
        if (table.pending_prefetch_plan.has_value() || runner_.deferred_ple_prefetch_.active ||
            table.prefetch_age >= 1) {
          table.prefetch_ready = false;
          table.prefetch_age = 0;
        } else {
          ++table.prefetch_age;
        }
      }
      if (table.block_cache.enabled()) {
        auto resolved = table.block_cache.ResolvePlan(table.table, read.plan, table.landing_offset,
                                                      table.landing_bytes, table.resolved_step);
        if (resolved) {
          table.step_used_cache = true;
          table.read_ahead.Begin(*table.storage, fd, table.resolved_step.reads, table.landing(),
                                 table.table.exact_file_bytes);
        } else {
          table.read_ahead.Begin(*table.storage, fd, read.plan, table.landing());
        }
      } else {
        table.read_ahead.Begin(*table.storage, fd, read.plan, table.landing());
      }
    }
  }
  const auto drain_read_aheads = [&]() -> bool {
    bool all_proven = true;
    for (RowRead& read : row_reads) {
      ModelRunner::RowTableState& table = *read.table;
      if (table.read_ahead.active()) {
        table.read_ahead.Cancel();
        if (table.storage->in_flight() != 0) {
          [[maybe_unused]] const auto waited =
              table.read_ahead.Wait(runner_.config_.row_read_stall);
        }
      }
      if (table.prefetch_ahead.active()) {
        table.prefetch_ahead.Cancel();
        table.prefetch_ready = false;
        table.prefetch_age = 0;
        if (table.storage->in_flight() != 0) {
          [[maybe_unused]] const auto waited =
              table.prefetch_ahead.Wait(runner_.config_.row_read_stall);
        }
      }
      if (table.storage->in_flight() != 0) {
        table.reads_unproven = true;
        all_proven = false;
      }
    }
    return all_proven;
  };
  struct ResetReadAheadOnFailure {
    explicit ResetReadAheadOnFailure(decltype(drain_read_aheads)& drain_in) : drain(drain_in) {}
    ResetReadAheadOnFailure(const ResetReadAheadOnFailure&) = delete;
    ResetReadAheadOnFailure& operator=(const ResetReadAheadOnFailure&) = delete;
    ResetReadAheadOnFailure(ResetReadAheadOnFailure&&) = delete;
    ResetReadAheadOnFailure& operator=(ResetReadAheadOnFailure&&) = delete;
    decltype(drain_read_aheads)& drain;
    bool committed = false;
    ~ResetReadAheadOnFailure() {
      if (!committed) (void)drain();
    }
  } reset_read_ahead{drain_read_aheads};

  std::shared_ptr<ModelRunner::RoutedFlight> prepared_route;
  if (batch_) prepared_route = std::move(batch_.data_->entries[batch_index_].route);
  if (auto begin = runner_.BeginRouted(program, runs, frame.input_copies(), *outputs, *carries,
                                       capture, std::move(prepared_route), batch_);
      !begin) {
    const bool reads_ok = drain_read_aheads();
    return Refused(begin.error(), transaction.FinishPreparations().has_value() && reads_ok);
  }
  for (RowRead& read : row_reads) {
    if (read.table->read_ahead.active()) (void)read.table->read_ahead.Pump();
  }
  // Plan construction and preparation may call driver-owned lifecycle hooks.
  // Only the current exact ledger units may proceed to recorded writes.
  if (auto current = transaction.Revalidate(request); !current) {
    const bool reads_ok = drain_read_aheads();
    if (!transaction.FinishPreparations() || !reads_ok) current.error().clean = false;
    return std::unexpected(std::move(current.error()));
  }
  // What the step writes, recorded before the job (incremental spill).
  for (const pl::Segment& s : shape.segments) {
    if (auto recorded = runner_.slots_.RecordWrite(s.slot, s.past, shape.stage); !recorded) {
      const bool reads_ok = drain_read_aheads();
      if (!transaction.FinishPreparations() || !reads_ok) return Refused(recorded.error(), false);
      return Refused(recorded.error(), true, s.slot);
    }
  }
  // What of `wrote` is the step's own work (its program's queueing), apart
  // from what its owners owed: owed work runs whole or stays owed, so a
  // failure after it alone leaves their states as consistent as before.
  // A verify's saves queued: work on the stream (the job never "not
  // started"), though they write no state.
  // Batch multi-owner commits on a runtime-keep-capable stage into one
  // multi-owner Phase::kCommit step instead of C separate solo graph replays.
  frame.batched_commit_stage = std::numeric_limits<std::uint16_t>::max();
  frame.batched_commit_count = 0;
  if (shape.segments.size() >= 2) {
    for (std::uint16_t st = 0; st < static_cast<std::uint16_t>(runner_.slots_.stages()); ++st) {
      if (!runner_.CanBatchCommit(st)) continue;
      std::array<ModelRunner::CommitItem, Frame::kOwners> items{};
      std::size_t count = 0;
      for (const pl::Segment& s : shape.segments) {
        const std::uint32_t keep = runner_.slots_.OwedCommitKeep(s.slot, st);
        if (keep != 0) items[count++] = {.slot = s.slot, .keep = keep};
      }
      if (count >= 2) {
        if (auto prepared = runner_.PrepareBatchedCommit(st, std::span(items).first(count));
            !prepared) {
          const bool reads_ok = drain_read_aheads();
          const bool drained = transaction.FinishPreparations().has_value();
          return Refused(prepared.error(), drained && reads_ok && !runner_.slots_.faulted());
        }
        frame.batched_commit_stage = st;
        frame.batched_commit_count = count;
        for (std::size_t i = 0; i < count; ++i) frame.batched_commit_slots[i] = items[i].slot;
        break;
      }
    }
  }
  for (const pl::Segment& s : shape.segments) {
    if (auto prepared = runner_.slots_.PrepareOwedExcluding(s.slot, frame.batched_commit_stage);
        !prepared) {
      const bool reads_ok = drain_read_aheads();
      const bool drained = transaction.FinishPreparations().has_value();
      return Refused(prepared.error(), drained && reads_ok && !runner_.slots_.faulted() &&
                                           runner_.slots_.usable(s.slot));
    }
  }
  // Drain all active row-table read-aheads concurrently so multi-part tables
  // (e.g. MLX codes+scales+biases) saturate all io_uring rings in parallel
  // rather than stalling one table at ring_depth while another drains.
  if (!row_reads.empty()) {
    std::vector<PleRowReadAhead*> active_readers;
    active_readers.reserve(row_reads.size());
    for (RowRead& read : row_reads) {
      if (!read.table->step_from_prefetch) {
        active_readers.push_back(&read.table->read_ahead);
      }
    }
    if (!active_readers.empty()) {
      if (auto loaded = PleRowReadAhead::WaitAll(active_readers, runner_.config_.row_read_stall);
          !loaded) {
        for (RowRead& read : row_reads) {
          if (read.table->storage->in_flight() != 0) {
            read.table->reads_unproven = true;
          }
        }
        const bool reads_ok = drain_read_aheads();
        const bool drained = transaction.FinishPreparations().has_value();
        const bool any_unproven = std::ranges::any_of(
            row_reads, [](const RowRead& r) { return r.table->reads_unproven; });
        return Refused(loaded.error(), drained && reads_ok && !any_unproven);
      }
    }
  }
  const bool defer_cache_insert = runner_.node_.threaded();
  for (RowRead& read : row_reads) {
    ModelRunner::RowTableState& table = *read.table;
    if (table.step_used_cache) {
      table.block_cache.AssembleHits(table.resolved_step, table.landing());
      std::ranges::copy(table.resolved_step.sources, table.sources);
      *table.count = static_cast<std::uint32_t>(table.resolved_step.sources.size());
      if (!table.resolved_step.reads.empty()) {
        if (defer_cache_insert) {
          table.pending_cache_insert = true;
        } else {
          table.block_cache.InsertStepReads(table.resolved_step, table.landing());
        }
      }
    } else {
      if (table.step_from_prefetch && table.block_cache.enabled()) {
        if (defer_cache_insert) {
          table.pending_prefetch_warm = true;
          table.pending_warm_landing_offset = table.active_landing_offset;
        } else {
          table.block_cache.WarmFromLanding(table.prefetched_plan.reads,
                                            table.buffer_base + table.active_landing_offset);
        }
      }
      for (std::size_t i = 0; i < read.plan.sources.size(); ++i) {
        table.sources[i] = table.active_landing_offset + read.plan.sources[i];
      }
      *table.count = static_cast<std::uint32_t>(read.plan.sources.size());
    }
  }
  if (!defer_cache_insert) {
    // Synchronous fallback when PagedNode does not invoke `meanwhile`: start
    // any explicitly queued prefetches now. In threaded mode, `meanwhile`
    // plans and starts upcoming-chunk prefetches after GPU launch.
    BeginPendingPlePrefetches(runner_);
  }
  reset_read_ahead.committed = true;
  reset_saving.committed = true;
  return {};
}

void StepTransaction::Queue(Frame& frame) {
  auto& transaction = *this;
  const auto& request = *frame.request;
  const auto& shape = request.shape;
  auto& entry = *frame.entry;
  auto& program = *entry.planned->program;
  base::Check(
      entry.planned->shared_wrapper == nullptr || !entry.planned->shared_wrapper->needs_rebind(),
      "a step cannot stage or queue an unrebound shared plan");
  auto& runs = entry.runs[0];
  auto& row_reads = frame.row_reads;
  auto& outputs = frame.outputs;
  auto& features = frame.features;
  auto& carries = frame.carries;
  auto& taps = frame.taps;
  auto& capture = frame.capture;
  auto& upcoming = frame.upcoming;
  auto& upcoming_copies = frame.upcoming_copies;
  auto& upcoming_outputs = frame.upcoming_outputs;
  auto& report = frame.report;
  auto& meanwhile = frame.meanwhile;
  auto& saving = frame.saving;
  auto& wrote = frame.wrote;
  auto& unknown = frame.unknown;
  auto& own_wrote = frame.own_wrote;
  auto& saves_queued = frame.saves_queued;
  auto& copies_queued = frame.copies_queued;
  auto& failure = frame.failure;
  auto& job_report = frame.job_report;
  auto& posted = frame.posted;
  using RowRead = Frame::RowRead;
  using Saving = Frame::Saving;
  transaction.Queued();
  const bool has_pending_cache_insert = std::ranges::any_of(row_reads, [](const RowRead& r) {
    return r.table->pending_cache_insert || r.table->pending_prefetch_warm;
  });
  const auto queue_gather_row_reads = [&](providers::NativeStream native) -> bool {
    for (const RowRead& read : row_reads) {
      const ModelRunner::RowTableState& table = *read.table;
      if (!kernels::paging::GatherPleRows(
              table.buffer_base, table.sources, table.count,
              static_cast<std::uint32_t>(read.plan.slots.size()),
              static_cast<std::uint32_t>(table.table.row_bytes),
              static_cast<std::byte*>(support::Pointer(table.slots.base)), native.handle)) {
        failure = "a row table's gather failed";
        unknown = true;
        return false;
      }
      saves_queued = true;
    }
    return true;
  };
  // Cold-start pipelining bootstrap: when replaying a conditional decode graph
  // on a direct stream with pipeline.enabled, submit step t without waiting,
  // immediately pre-launch step t+1 behind it on the CPU while step t runs on
  // the GPU, and then await step t's fence!
  const bool row_reads_pipelinable =
      row_reads.empty() || (!has_pending_cache_insert && runner_.RowTablesSupportPipeline() &&
                            shape.segments.size() == 1);
  const bool can_bootstrap_pipeline =
      !frame.batch && !program.routed() && frame.execution.graphs() && runs.conditional &&
      runs.graph && request.pipeline.enabled && request.readback == nullptr &&
      runner_.pipe_dev_ctrl_.base != 0 && runner_.pipe_host_ctrl_ != nullptr &&
      row_reads_pipelinable && saving.empty() && taps->empty() && features->empty() &&
      carries->empty() && upcoming == nullptr &&
      runner_.node_.CanSubmitDirect(runner_.stream_, runner_.slots_.execution());
  const auto queue_all_owed = [&](providers::NativeStream native) -> std::optional<sc::JobResult> {
    if (frame.batched_commit_count == 0) {
      for (const pl::Segment& s : shape.segments) {
        auto owed = runner_.slots_.QueueOwed(s.slot, native);
        wrote = wrote || owed.wrote;
        if (!owed.result) {
          if (owed.wrote || owed.result.error().unknown)
            frame.prefix_partial[frame.prefix_partial_count++] = s.slot;
          failure = owed.result.error().detail;
          unknown = owed.result.error().unknown;
          if (unknown) return sc::JobResult::kUnknown;
          return wrote ? sc::JobResult::kFailed : sc::JobResult::kNotStarted;
        }
        frame.prefix_complete[frame.prefix_complete_count++] = s.slot;
      }
      return std::nullopt;
    }
    const auto is_batched = [&](std::uint32_t slot) {
      for (std::size_t i = 0; i < frame.batched_commit_count; ++i) {
        if (frame.batched_commit_slots[i] == slot) return true;
      }
      return false;
    };
    std::array<std::uint32_t, Frame::kOwners> batched_started{};
    std::size_t batched_started_count = 0;
    for (const pl::Segment& s : shape.segments) {
      const bool batched = is_batched(s.slot);
      auto owed = runner_.slots_.QueueOwedExcluding(s.slot, frame.batched_commit_stage, native,
                                                    /*mark_borrowed=*/!batched);
      wrote = wrote || owed.wrote;
      if (!owed.result) {
        for (std::size_t i = 0; i < batched_started_count; ++i) {
          frame.prefix_partial[frame.prefix_partial_count++] = batched_started[i];
        }
        if (owed.wrote || owed.result.error().unknown)
          frame.prefix_partial[frame.prefix_partial_count++] = s.slot;
        failure = owed.result.error().detail;
        unknown = owed.result.error().unknown;
        if (unknown) return sc::JobResult::kUnknown;
        return wrote ? sc::JobResult::kFailed : sc::JobResult::kNotStarted;
      }
      if (batched) {
        if (owed.wrote) batched_started[batched_started_count++] = s.slot;
      } else {
        frame.prefix_complete[frame.prefix_complete_count++] = s.slot;
      }
    }
    auto committed = runner_.QueueBatchedCommit(frame.batched_commit_stage, native);
    if (!committed) {
      for (std::size_t i = 0; i < frame.batched_commit_count; ++i) {
        if (wrote || committed.error().unknown) {
          frame.prefix_partial[frame.prefix_partial_count++] = frame.batched_commit_slots[i];
        }
      }
      failure = committed.error().detail;
      unknown = committed.error().unknown;
      if (unknown) return sc::JobResult::kUnknown;
      return wrote ? sc::JobResult::kFailed : sc::JobResult::kNotStarted;
    }
    wrote = true;
    for (std::size_t i = 0; i < frame.batched_commit_count; ++i) {
      const std::uint32_t slot = frame.batched_commit_slots[i];
      runner_.slots_.FinishBatchedCommit(slot, frame.batched_commit_stage);
      frame.prefix_complete[frame.prefix_complete_count++] = slot;
    }
    return std::nullopt;
  };
  if (LayerSwapContext* swap = runner_.layer_swap(); swap != nullptr) {
    const bool can_slice = !program.collective() && shape.phase == pl::Phase::kPrefill &&
                           !frame.batch && program.routed() == nullptr && row_reads.empty() &&
                           features->empty() && runner_.node_.InLoadingRequest(runner_.stream_) &&
                           swap->progress && !swap->groups.empty();
    std::vector<catalog::ExtentId> deferred_group_extents;
    std::vector<catalog::ExtentId> base_required_extents;
    std::vector<kn::StepSlice> slices;
    if (can_slice) {
      std::vector<std::pair<catalog::ExtentId, std::size_t>> extent_to_group;
      for (std::size_t g = 0; g < swap->groups.size(); ++g) {
        for (const auto& [extent, gen] : swap->groups[g].closure.extents) {
          (void)gen;
          extent_to_group.emplace_back(extent, g);
          if (g >= swap->commit_after) {
            deferred_group_extents.push_back(extent);
          }
        }
      }
      std::ranges::sort(extent_to_group, {}, &std::pair<catalog::ExtentId, std::size_t>::first);
      std::ranges::sort(deferred_group_extents);
      deferred_group_extents.erase(std::ranges::unique(deferred_group_extents).begin(),
                                   deferred_group_extents.end());
      // Include every non-deferred extent of the request closure (workspace,
      // state, runtime, prelude) in each slice's required_extents (pager invariant 1).
      const catalog::Closure& exec_closure = runner_.slots_.execution();
      base_required_extents.reserve(exec_closure.extents.size());
      for (const auto& [extent, gen] : exec_closure.extents) {
        (void)gen;
        if (!std::ranges::binary_search(deferred_group_extents, extent)) {
          base_required_extents.push_back(extent);
        }
      }
      std::ranges::sort(base_required_extents);
      base_required_extents.erase(std::ranges::unique(base_required_extents).begin(),
                                  base_required_extents.end());
      const auto weight_sets = runner_.slots_.weight_sets();
      std::vector<catalog::ExtentId> touched(64);
      bool attribution_complete = true;
      const kn::GroupLookup lookup = [&](std::uint64_t addr, std::uint64_t bytes,
                                         std::vector<std::size_t>& out_groups) -> bool {
        for (const PagedWeights* w : weight_sets) {
          if (w == nullptr || !w->Contains(addr, bytes)) continue;
          auto count = w->ExtentsTouching(addr, bytes, touched);
          while (!count && touched.size() < 65536) {
            touched.resize(touched.size() * 2);
            count = w->ExtentsTouching(addr, bytes, touched);
          }
          if (!count) {
            attribution_complete = false;
            return false;
          }
          for (std::size_t i = 0; i < *count; ++i) {
            const auto it = std::ranges::lower_bound(
                extent_to_group, touched[i], {}, &std::pair<catalog::ExtentId, std::size_t>::first);
            if (it == extent_to_group.end() || it->first != touched[i]) {
              attribution_complete = false;
              return false;
            }
            out_groups.push_back(it->second);
          }
        }
        return true;
      };
      slices = program.Slices(lookup);
      if (!attribution_complete) {
        slices.clear();
      }
    }
    if (slices.size() > 1) {
      const auto group_ready = [&](std::size_t g) {
        return g < swap->commit_after ||
               swap->progress->StatusOf(g).state == sc::GroupState::kReady;
      };
      const auto slice_ready = [&](const kn::StepSlice& sl) {
        return std::ranges::all_of(sl.groups, group_ready);
      };
      bool slice_ok = true;
      bool any_ran = false;
      bool any_unproven = false;
      for (std::size_t s = 0; s < slices.size() && slice_ok;) {
        // Wait for any unready group of slice `s`.
        for (const std::size_t g : slices[s].groups) {
          if (g < swap->commit_after || group_ready(g)) continue;
          const auto wait_began = std::chrono::steady_clock::now();
          const Status waited = swap->wait_group ? swap->wait_group(g) : Status{};
          swap->wait_seconds +=
              std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_began).count();
          ++swap->slice_groups_waited;
          if (!waited) {
            failure = waited.error();
            posted = waited;
            slice_ok = false;
            break;
          }
        }
        if (!slice_ok) break;
        // Coalesce contiguous slices whose groups are already ready to avoid
        // unnecessary fence round-trips when I/O stays ahead of compute.
        std::size_t end_s = s + 1;
        while (end_s < slices.size() && slice_ready(slices[end_s])) {
          ++end_s;
        }
        std::vector<std::size_t> batch_groups;
        for (std::size_t k = s; k < end_s; ++k) {
          batch_groups.insert(batch_groups.end(), slices[k].groups.begin(), slices[k].groups.end());
        }
        std::ranges::sort(batch_groups);
        batch_groups.erase(std::ranges::unique(batch_groups).begin(), batch_groups.end());
        catalog::Closure group_closure;
        std::vector<catalog::ExtentId> required_extents = base_required_extents;
        std::vector<std::shared_ptr<sc::GroupEvent>> wait_events;
        for (const std::size_t g : batch_groups) {
          if (g >= swap->commit_after && swap->validate_group) {
            if (auto valid = swap->validate_group(g); !valid) {
              failure = valid.error();
              posted = valid;
              slice_ok = false;
              break;
            }
          }
          if (g >= swap->commit_after) {
            for (const auto& entry_pair : swap->groups[g].closure.extents) {
              group_closure.extents.push_back(entry_pair);
            }
          }
          for (const auto& entry_pair : swap->groups[g].closure.extents) {
            required_extents.push_back(entry_pair.first);
          }
          const auto st = swap->progress->StatusOf(g);
          if (st.event && !st.event->complete.load(std::memory_order_acquire)) {
            wait_events.push_back(st.event);
          }
        }
        if (!slice_ok) break;
        std::ranges::sort(group_closure.extents, {},
                          &std::pair<catalog::ExtentId, std::uint64_t>::first);
        group_closure.extents.erase(
            std::ranges::unique(group_closure.extents,
                                [](const auto& a, const auto& b) { return a.first == b.first; })
                .begin(),
            group_closure.extents.end());
        std::ranges::sort(required_extents);
        required_extents.erase(std::ranges::unique(required_extents).begin(),
                               required_extents.end());
        const bool is_first = (s == 0);
        const bool is_last = (end_s == slices.size());
        JobReport slice_report;
        const Status slice_posted = runner_.node_.SliceJob(
            group_closure, required_extents, wait_events,
            [&](providers::NativeStream native) {
              const providers::ScopedSubmitRegion submit_guard;
              if (is_first) {
                if (const auto failed = queue_all_owed(native)) return *failed;
                for (Saving& sv : saving) {
                  if (sv.any) {
                    if (auto saved = sv.live->QueueSaves(native); !saved) {
                      failure = saved.error().detail;
                      unknown = saved.error().unknown;
                      return unknown ? sc::JobResult::kUnknown
                                     : ((wrote || saves_queued || copies_queued)
                                            ? sc::JobResult::kFailed
                                            : sc::JobResult::kNotStarted);
                    }
                    saves_queued = true;
                  }
                  sv.queued = true;
                }
                for (const auto& [to, from, bytes] : *taps) {
                  const auto copied =
                      providers::CopyAsync(native, support::Pointer(to), support::Pointer(from),
                                           bytes, providers::CopyKind::kDeviceToDevice);
                  if (!copied.ok()) {
                    failure = std::format("a chunk tap's carry: {}", copied.text());
                    unknown = true;
                    return sc::JobResult::kUnknown;
                  }
                  copies_queued = true;
                  own_wrote = true;
                }
                for (const auto& [to, bytes, at] : frame.input_copies()) {
                  const auto copied = providers::CopyAsync(native, support::Pointer(to),
                                                           frame.execution.staging() + at, bytes,
                                                           providers::CopyKind::kHostToDevice);
                  if (!copied.ok()) {
                    failure = std::format("an input copy: {}", copied.text());
                    unknown = true;
                    return sc::JobResult::kUnknown;
                  }
                  copies_queued = true;
                }
              }
              for (std::size_t k = s; k < end_s; ++k) {
                if (auto ran = program.RunSlice(*frame.execution.launch(), native,
                                                slices[k].first_step, slices[k].end_step);
                    !ran) {
                  failure = ran.error().detail;
                  unknown = ran.error().error == kn::StepError::kUnknown;
                  frame.own_program_unknown = unknown;
                  return unknown ? sc::JobResult::kUnknown
                                 : ((wrote || saves_queued || copies_queued)
                                        ? sc::JobResult::kFailed
                                        : sc::JobResult::kNotStarted);
                }
                own_wrote = true;
                wrote = true;
              }
              if (is_last) {
                for (const auto& [to, from, bytes] : *carries) {
                  const auto copied =
                      providers::CopyAsync(native, support::Pointer(to), support::Pointer(from),
                                           bytes, providers::CopyKind::kDeviceToDevice);
                  if (!copied.ok()) {
                    failure = std::format("a step's carried features: {}", copied.text());
                    unknown = true;
                    return sc::JobResult::kUnknown;
                  }
                }
                for (const auto& [to, from, bytes] : *outputs) {
                  const auto copied =
                      providers::CopyAsync(native, support::Pointer(to), support::Pointer(from),
                                           bytes, providers::CopyKind::kDeviceToHost);
                  if (!copied.ok()) {
                    failure = std::format("an output's copy: {}", copied.text());
                    unknown = true;
                    return sc::JobResult::kUnknown;
                  }
                }
              }
              return sc::JobResult::kQueued;
            },
            "a model step slice", runner_.stream_, &slice_report);
        ++swap->slices_run;
        if (is_first) {
          frame.prefix_retirement = slice_report.retirement;
        }
        if (slice_report.retirement == JobReport::Retirement::kUnproven) {
          any_unproven = true;
        }
        if (slice_report.retirement != JobReport::Retirement::kNotSubmitted) {
          any_ran = true;
        }
        if (!slice_posted) {
          if (failure.empty()) failure = slice_posted.error();
          posted = slice_posted;
          slice_ok = false;
          break;
        }
        if (slice_report.retirement != JobReport::Retirement::kRetired) {
          if (failure.empty()) failure = "a model step slice did not prove retirement";
          if (posted) posted = Error(failure);
          slice_ok = false;
          break;
        }
        s = end_s;
      }
      report.path = RunPath::kEager;
      if (any_unproven) {
        job_report.retirement = JobReport::Retirement::kUnproven;
      } else if (any_ran) {
        job_report.retirement = JobReport::Retirement::kRetired;
      } else {
        job_report.retirement = JobReport::Retirement::kNotSubmitted;
      }
      if (swap->finish) {
        const Status finished = swap->finish();
        if (!finished && posted) {
          posted = finished;
        }
      }
      return;
    }
    // Not sliceable (single slice, capture, routed, etc.): complete the
    // in-flight swap before any un-sliced launch can touch unresident backing.
    if (swap->finish) {
      const Status finished = swap->finish();
      if (!finished) {
        posted = finished;
        frame.prefix_retirement = job_report.retirement;
        return;
      }
    }
  }
  if (can_bootstrap_pipeline) {
    auto& params0 = runner_.pipe_host_ctrl_->params[0];
    params0 = providers::ConditionalRelayParams{};
    params0.mode = 0;  // always run
    params0.ran_flag_dev = runner_.pipe_dev_ctrl_.base + ModelRunner::kPipeRanFlagOffset;
    runner_.pipe_host_ctrl_->ran_flag[0] = 0;
    auto submitted = runner_.node_.SubmitDirectJob(
        runner_.slots_.execution(),
        [&](providers::NativeStream native) {
          const providers::ScopedSubmitRegion submit_guard;
          if (const auto failed = queue_all_owed(native)) return *failed;
          if (!queue_gather_row_reads(native)) return sc::JobResult::kUnknown;
          const StepQueued q = frame.execution.QueueConditional(
              runs, frame.input_copies(), frame.execution.staging(), &params0,
              runner_.pipe_dev_ctrl_.base, *outputs,
              runner_.pipe_dev_ctrl_.base + ModelRunner::kPipeRanFlagOffset,
              &runner_.pipe_host_ctrl_->ran_flag[0], native);
          copies_queued = copies_queued || (q.before && !frame.input_copies().empty());
          own_wrote = own_wrote || q.result.has_value() ||
                      (!q.result && q.result.error().error == kn::StepError::kUnknown);
          wrote = wrote || own_wrote;
          report.path = q.path;
          if (!q.result) {
            failure = q.result.error().detail;
            unknown = q.result.error().error == kn::StepError::kUnknown;
            frame.own_program_unknown = q.program_unknown;
            return [&]() {
              if (unknown) return sc::JobResult::kUnknown;
              return (wrote || saves_queued || copies_queued) ? sc::JobResult::kFailed
                                                              : sc::JobResult::kNotStarted;
            }();
          }
          return sc::JobResult::kQueued;
        },
        "a model step", runner_.stream_);
    if (!submitted) {
      posted = Error(submitted.error());
      frame.prefix_retirement = job_report.retirement;
      return;
    }
    if (failure.empty()) {
      // Pre-launch step t+1 onto the stream WHILE step t is executing on GPU!
      (void)TryPrelaunchPipelined(runner_, entry, shape, request, /*next_slot=*/1);
    }
    posted = runner_.node_.AwaitDirectJob(*submitted, "a model step", meanwhile, &job_report);
    if (!posted) {
      (void)runner_.DrainPipelined(/*discard_if_ran=*/true);
    }
    frame.prefix_retirement = job_report.retirement;
    return;
  }
  const auto drain_ple_cache_inserts = [&]() {
    for (RowRead& read : row_reads) {
      ModelRunner::RowTableState& table = *read.table;
      if (table.pending_cache_insert) {
        table.pending_cache_insert = false;
        table.block_cache.InsertStepReads(table.resolved_step, table.landing());
      }
      if (table.pending_prefetch_warm) {
        table.pending_prefetch_warm = false;
        table.block_cache.WarmFromLanding(table.prefetched_plan.reads,
                                          table.buffer_base + table.pending_warm_landing_offset);
      }
    }
  };
  const bool has_retired_graphs = runner_.has_retired_graphs();
  std::function<void()> job_meanwhile;
  if (has_pending_cache_insert || has_retired_graphs) {
    job_meanwhile = [&]() {
      if (has_pending_cache_insert) drain_ple_cache_inserts();
      if (has_retired_graphs) runner_.DrainRetiredGraphs(/*only_while_pending=*/true);
      if (meanwhile) meanwhile();
    };
  }
  const std::function<void()>& active_meanwhile =
      (has_pending_cache_insert || has_retired_graphs) ? job_meanwhile : meanwhile;
  posted = runner_.node_.Job(
      runner_.slots_.execution(),
      [&](providers::NativeStream native) {
        std::optional<providers::ScopedSubmitRegion> submit_guard;
        if (!capture) {
          submit_guard.emplace();
        }
        // What the owners' states owe (a verify's restore and commit)
        // before this step's own work.
        if (const auto failed = queue_all_owed(native)) return *failed;
        for (Saving& sv : saving) {
          // Nothing to save (what it writes truncates, or a commit rebuilds
          // it): undone whole by nothing.
          if (sv.any) {
            if (auto saved = sv.live->QueueSaves(native); !saved) {
              failure = saved.error().detail;
              unknown = saved.error().unknown;
              return [&]() {
                if (unknown) return sc::JobResult::kUnknown;
                return (wrote || saves_queued || copies_queued) ? sc::JobResult::kFailed
                                                                : sc::JobResult::kNotStarted;
              }();
            }
            saves_queued = true;
          }
          sv.queued = true;
        }
        // Outside any recording: their sources move with the positions.
        for (const auto& [to, from, bytes] : *taps) {
          const auto copied =
              providers::CopyAsync(native, support::Pointer(to), support::Pointer(from), bytes,
                                   providers::CopyKind::kDeviceToDevice);
          if (!copied.ok()) {
            failure = std::format("a chunk tap's carry: {}", copied.text());
            unknown = true;
            return sc::JobResult::kUnknown;
          }
          copies_queued = true;
          own_wrote = true;  // a drafter's tap cells: the step's own write
        }
        // A target's injected rows from a device range: copied into the
        // host staging of their input (device to host) before the input
        // copies, which then carry them like host values. Every run's
        // copies leave from the request's current range, outside any
        // recording, and a replayed graph's input copies read the staging
        // at its fixed address: no recording holds a range or a row. Only
        // a drafter's steps read features, and only a target's take
        // injected rows, so a program's device copies are one or the other.
        const bool embeds = std::ranges::any_of(program.inputs(), [](const kn::InputSlot& in) {
          return in.kind == kn::InputKind::kEmbeds;
        });
        for (const auto& [to, from, bytes] : *features) {
          std::byte* host = nullptr;
          if (embeds) {
            for (const auto& [dst, staged, at] : frame.input_copies())
              if (to >= dst && bytes <= staged && to - dst <= staged - bytes)
                host = frame.execution.staging() + at + (to - dst);
            if (host == nullptr) {
              failure = "injected rows' device range has no staged input";
              return wrote || saves_queued || copies_queued ? sc::JobResult::kFailed
                                                            : sc::JobResult::kNotStarted;
            }
          }
          if (const providers::DeviceStatus copied =
                  embeds
                      ? providers::CopyAsync(native, host, support::Pointer(from), bytes,
                                             providers::CopyKind::kDeviceToHost)
                      : providers::CopyAsync(native, support::Pointer(to), support::Pointer(from),
                                             bytes, providers::CopyKind::kDeviceToDevice);
              !copied.ok()) {
            failure = std::format("a step's features: {}", copied.text());
            unknown = true;
            return sc::JobResult::kUnknown;
          }
          copies_queued = true;
        }
        if (!queue_gather_row_reads(native)) {
          return sc::JobResult::kUnknown;
        }
        const GraphStats graphs_before = runner_.graph_stats_;
        const providers::ConditionalRelayParams* cond_params_dev =
            (!program.collective() && !frame.batch && runner_.CanPipelineConditional(shape))
                ? reinterpret_cast<const providers::ConditionalRelayParams*>(
                      support::Pointer(runner_.pipe_dev_ctrl_.base))
                : nullptr;
        const StepQueued q = [&]() -> StepQueued {
          if (program.routed()) {
            return runner_.QueueRoutedPrefix(native);
          }
          if (frame.execution.graphs() && runs.conditional && runs.graph &&
              runner_.pipe_dev_ctrl_.base != 0 && runner_.pipe_host_ctrl_ != nullptr) {
            auto& params0 = runner_.pipe_host_ctrl_->params[0];
            params0 = providers::ConditionalRelayParams{};
            params0.mode = 0;  // always run
            params0.ran_flag_dev = runner_.pipe_dev_ctrl_.base + ModelRunner::kPipeRanFlagOffset;
            return frame.execution.QueueConditional(
                runs, frame.input_copies(), frame.execution.staging(), &params0,
                runner_.pipe_dev_ctrl_.base, *outputs, 0, nullptr, native);
          }
          return frame.execution.Queue(runs, frame.input_copies(), {}, program, *outputs, capture,
                                       runner_.graph_stats_, native, /*warm=*/false,
                                       cond_params_dev);
        }();
        runner_.AttributeGraphs(graphs_before, ModelRunner::PhaseKey(entry.key.shape));
        // `before` includes input staging. A rejected program promises no
        // program work; copying its inputs cannot quarantine numeric state.
        copies_queued = copies_queued || (q.before && !frame.input_copies().empty());
        own_wrote = own_wrote || q.result.has_value() ||
                    (!q.result && q.result.error().error == kn::StepError::kUnknown);
        wrote = wrote || own_wrote;
        report.path = q.path;
        if (!q.result) {
          failure = q.result.error().detail;
          unknown = q.result.error().error == kn::StepError::kUnknown;
          frame.own_program_unknown = q.program_unknown;
          return [&]() {
            if (unknown) return sc::JobResult::kUnknown;
            return (wrote || saves_queued || copies_queued) ? sc::JobResult::kFailed
                                                            : sc::JobResult::kNotStarted;
          }();
        }
        if (!program.routed()) {
          for (const auto& [to, from, bytes] : *carries) {
            if (const providers::DeviceStatus copied =
                    providers::CopyAsync(native, support::Pointer(to), support::Pointer(from),
                                         bytes, providers::CopyKind::kDeviceToDevice);
                !copied.ok()) {
              failure = std::format("a step's carried features: {}", copied.text());
              unknown = true;
              return sc::JobResult::kUnknown;
            }
          }
          for (const auto& stash : frame.draft_stashes) {
            if (const providers::DeviceStatus copied = providers::CopyAsync(
                    native, support::Pointer(stash.to), support::Pointer(stash.from), stash.bytes,
                    providers::CopyKind::kDeviceToDevice);
                !copied.ok()) {
              failure = std::format("a draft's logit stash: {}", copied.text());
              unknown = true;
              return sc::JobResult::kUnknown;
            }
          }
          if (frame.any_sampled_verify) {
            constexpr std::uint64_t kRecBytes =
                std::uint64_t{execution::kSampleRecordWords} * sizeof(std::int32_t);
            const std::uint64_t desc_bytes = std::uint64_t{frame.sampled_verify_count} *
                                             sizeof(kernels::paging::SampledVerifyRowDesc);
            const std::uint64_t rec_bytes = std::uint64_t{frame.sampled_verify_count} * kRecBytes;
            const std::uint64_t out_dev_base =
                runner_.sampled_verify_dev_.base + runner_.sampled_verify_out_offset_;
            std::memcpy(runner_.sampled_verify_desc_host_, frame.sampled_verify_descs.data(),
                        desc_bytes);
            if (const providers::DeviceStatus h2d =
                    providers::CopyAsync(native, support::Pointer(runner_.sampled_verify_dev_.base),
                                         runner_.sampled_verify_desc_host_, desc_bytes,
                                         providers::CopyKind::kHostToDevice);
                !h2d.ok()) {
              failure = std::format("sampled verify descriptors H2D: {}", h2d.text());
              unknown = true;
              return sc::JobResult::kUnknown;
            }
            if (!kernels::paging::VerifySampledDraftRows(
                    reinterpret_cast<const kernels::paging::SampledVerifyRowDesc*>(
                        support::Pointer(runner_.sampled_verify_dev_.base)),
                    frame.sampled_verify_count, native.handle)) {
              failure = "sampled verify kernel launch failed";
              unknown = true;
              return sc::JobResult::kUnknown;
            }
            if (const providers::DeviceStatus d2h = providers::CopyAsync(
                    native, runner_.sampled_verify_out_host_, support::Pointer(out_dev_base),
                    rec_bytes, providers::CopyKind::kDeviceToHost);
                !d2h.ok()) {
              failure = std::format("sampled verify records D2H: {}", d2h.text());
              unknown = true;
              return sc::JobResult::kUnknown;
            }
          }
        }
        submit_guard.reset();
        if (upcoming != nullptr) {
          const GraphStats ahead_before = runner_.graph_stats_;
          const providers::ConditionalRelayParams* ahead_cond_params_dev =
              !upcoming->planned->program->collective() &&
                      runner_.CanPipelineConditional(upcoming->key.shape)
                  ? reinterpret_cast<const providers::ConditionalRelayParams*>(
                        support::Pointer(runner_.pipe_dev_ctrl_.base))
                  : nullptr;
          auto captured = runner_.programs_.runs().CaptureAhead(
              upcoming->runs[0], upcoming_copies, *upcoming->planned->program, upcoming_outputs,
              runner_.graph_stats_, native, {}, /*warm=*/false, ahead_cond_params_dev);
          runner_.AttributeGraphs(ahead_before, ModelRunner::PhaseKey(upcoming->key.shape));
          if (!captured) {
            // This run's work is queued; the capture's fault is the launch's.
            failure = captured.error().detail;
            unknown = true;
            return sc::JobResult::kUnknown;
          }
          report.captured_ahead = *captured;
        }
        return sc::JobResult::kQueued;
      },
      "a model step", runner_.stream_, active_meanwhile, &job_report,
      // Only pure host lowering can run alongside submission. Cache insertion,
      // retirement and row prefetch still need the normal post-launch hook.
      frame.funded && shape.phase == pl::Phase::kPrefill && !has_pending_cache_insert &&
          !has_retired_graphs && runner_.row_tables_.empty());
  if (has_pending_cache_insert) {
    if (posted && failure.empty()) {
      drain_ple_cache_inserts();
    } else {
      for (RowRead& read : row_reads) {
        read.table->pending_cache_insert = false;
        read.table->pending_prefetch_warm = false;
      }
    }
  }
  // Later routed jobs have their own effects/retirement. Their failure cannot
  // erase positive completion of this first job's ordered prefix.
  frame.prefix_retirement = job_report.retirement;
  if (program.routed() && posted && failure.empty() && !frame.execution.launch()->faulted()) {
    if (auto continued = runner_.ContinueRouted(report.path, runner_.step_flight_.get());
        !continued) {
      failure = continued.error();
      unknown = true;  // prefix effects exist; no completion inferred from refusal
      posted = Error(continued.error());
      job_report.retirement = JobReport::Retirement::kUnproven;
    } else if (!frame.draft_stashes.empty() || frame.any_sampled_verify) {
      JobReport tail_job;
      const Status tail_posted = runner_.node_.Job(
          runner_.slots_.execution(),
          [&](providers::NativeStream native) {
            for (const auto& stash : frame.draft_stashes) {
              if (const providers::DeviceStatus copied = providers::CopyAsync(
                      native, support::Pointer(stash.to), support::Pointer(stash.from), stash.bytes,
                      providers::CopyKind::kDeviceToDevice);
                  !copied.ok()) {
                failure = std::format("a draft's logit stash: {}", copied.text());
                unknown = true;
                return sc::JobResult::kUnknown;
              }
            }
            if (frame.any_sampled_verify) {
              constexpr std::uint64_t kRecBytes =
                  std::uint64_t{execution::kSampleRecordWords} * sizeof(std::int32_t);
              const std::uint64_t desc_bytes = std::uint64_t{frame.sampled_verify_count} *
                                               sizeof(kernels::paging::SampledVerifyRowDesc);
              const std::uint64_t rec_bytes = std::uint64_t{frame.sampled_verify_count} * kRecBytes;
              const std::uint64_t out_dev_base =
                  runner_.sampled_verify_dev_.base + runner_.sampled_verify_out_offset_;
              std::memcpy(runner_.sampled_verify_desc_host_, frame.sampled_verify_descs.data(),
                          desc_bytes);
              if (const providers::DeviceStatus h2d = providers::CopyAsync(
                      native, support::Pointer(runner_.sampled_verify_dev_.base),
                      runner_.sampled_verify_desc_host_, desc_bytes,
                      providers::CopyKind::kHostToDevice);
                  !h2d.ok()) {
                failure = std::format("sampled verify descriptors H2D: {}", h2d.text());
                unknown = true;
                return sc::JobResult::kUnknown;
              }
              if (!kernels::paging::VerifySampledDraftRows(
                      reinterpret_cast<const kernels::paging::SampledVerifyRowDesc*>(
                          support::Pointer(runner_.sampled_verify_dev_.base)),
                      frame.sampled_verify_count, native.handle)) {
                failure = "sampled verify kernel launch failed";
                unknown = true;
                return sc::JobResult::kUnknown;
              }
              if (const providers::DeviceStatus d2h = providers::CopyAsync(
                      native, runner_.sampled_verify_out_host_, support::Pointer(out_dev_base),
                      rec_bytes, providers::CopyKind::kDeviceToHost);
                  !d2h.ok()) {
                failure = std::format("sampled verify records D2H: {}", d2h.text());
                unknown = true;
                return sc::JobResult::kUnknown;
              }
            }
            return sc::JobResult::kQueued;
          },
          "routed sampled verify", runner_.stream_, {}, &tail_job);
      if (!tail_posted || !failure.empty() ||
          tail_job.retirement != JobReport::Retirement::kRetired) {
        if (failure.empty())
          failure = !tail_posted ? tail_posted.error() : "routed sampled verify did not retire";
        unknown = true;
        posted = Error(failure);
        job_report.retirement = JobReport::Retirement::kUnproven;
      }
    }
  }
}

std::expected<void, StepRefusal> StepTransaction::Settle(Frame& frame) {
  auto& transaction = *this;
  const auto& request = *frame.request;
  const auto& shape = request.shape;
  auto& saving = frame.saving;
  auto& unknown = frame.unknown;
  auto& own_wrote = frame.own_wrote;
  auto& failure = frame.failure;
  auto& job_report = frame.job_report;
  auto& posted = frame.posted;
  auto& preparation = frame.preparation;
  using Saving = Frame::Saving;
  // The job retired: every optional preparation drained before anything
  // else touches the state.
  preparation = transaction.FinishPreparations();
  transaction.JobRetired(job_report);
  // What a drafter step carried, by its slots: nothing until it ran.
  for (const pl::Segment& seg : shape.segments) {
    runner_.carry_rows_.at((std::size_t{seg.slot} * runner_.slots_.stages()) + shape.stage) = 0;
  }
  for (const auto& stash : frame.draft_stashes) {
    const std::size_t at =
        (std::size_t{stash.slot} * runner_.config_.max_sampled_draft_rows) + stash.row;
    if (at < runner_.draft_logits_stashed_bytes_.size()) {
      runner_.draft_logits_stashed_bytes_[at] = 0;
    }
  }
  const bool prefix_retired = frame.prefix_retirement == JobReport::Retirement::kRetired;
  const bool unproven = job_report.retirement == JobReport::Retirement::kUnproven;
  const auto complete = std::span(frame.prefix_complete).first(frame.prefix_complete_count);
  const auto partial = std::span(frame.prefix_partial).first(frame.prefix_partial_count);
  // A failed own program does not undo a fully queued predecessor prefix.
  // Positive retirement, rather than the job's success Status, proves its data
  // and controls completed. One atomic preflight spans every completed owner.
  Status prefixes = runner_.slots_.CompleteOwed(
      complete, prefix_retired,
      prefix_retired ? LiveState::CopyRetirement::kProven : LiveState::CopyRetirement::kUnproven);
  if (!partial.empty()) {
    // A partial prefix has no publication proof. Its immutable pinned words
    // stay retained even if the job's later fence itself positively retired.
    [[maybe_unused]] const auto completed_owed =
        runner_.slots_.CompleteOwed(partial, false, LiveState::CopyRetirement::kUnproven);
    runner_.slots_.QuarantineOwners(partial);
  }
  if (!prefixes || !partial.empty()) {
    if (failure.empty()) failure = !prefixes ? prefixes.error() : "an owed prefix was only partial";
  }
  // Health acquires the sticky device and host words after retirement.
  if (auto* link = frame.entry->planned->program->collective()) {
    const auto health = link->Health();
    if (!health.connected || health.error != providers::CollectiveError::kNone ||
        health.session != providers::SeqSession(request.collective_phase->seq_base)) {
      if (failure.empty()) failure = "collective failed during step";
      unknown = true;
    } else if (own_wrote && (!posted || !failure.empty() || frame.execution.launch()->faulted() ||
                             !preparation || unproven)) {
      // No successful report will advance the conductor's sequence.
      link->Abort(providers::CollectiveError::kLocalAbort);
    }
  }
  unknown = unknown || unproven;
  if (!posted || !failure.empty() || frame.execution.launch()->faulted()) {
    runner_.slots_.CheckFailedJob();
    // A program can report uncertain numeric effects even though the fence
    // positively retired. Only that program's declared writes are uncertain
    // when every earlier publication completed. Lost retirement or an unknown
    // copy, recording, control transition or cohort remains broader.
    const bool isolated_unknown =
        frame.own_program_unknown && job_report.retirement == JobReport::Retirement::kRetired &&
        prefix_retired && prefixes.has_value() && partial.empty() && preparation.has_value() &&
        !runner_.slots_.faulted() && !frame.execution.launch()->faulted();
    // What the step's own work may write: its stage, and on the target the
    // drafters' taps (Admit's rule). Another stage changed only by what it
    // owed, which ran whole or stays owed (a partial queueing is unknown).
    const auto written = [&](std::size_t stage) {
      return stage == shape.stage ||
             (shape.stage == 0 &&
              std::ranges::any_of(runner_.slots_.layout(stage).items,
                                  [](const auto& item) { return item.contract.target_writes; }));
    };
    for (const pl::Segment& s : shape.segments) {
      for (std::size_t stage = 0; stage < runner_.slots_.stages(); ++stage) {
        LiveState& live = runner_.slots_.live(s.slot, stage);
        // A verify whose saves were queued is undone whole; anything else
        // the step's own work may have written quarantines (not what its
        // owners owed, which ran whole: counting it would quarantine a
        // state the failure left consistent).
        const auto sv = std::ranges::find(saving, &live, &Saving::live);
        const bool stage_unknown = unknown && (!isolated_unknown || written(stage));
        (void)live.Settle(sv != saving.end() && sv->queued, own_wrote && written(stage),
                          stage_unknown);
      }
    }
    if (frame.execution.launch()->faulted()) runner_.slots_.Fault();
    if (lookahead_) lookahead_->Abandon();
    // A faulted cohort (the launch's fault, or one CheckFailedJob found:
    // a scheduler fault, a lost lease) quarantined every owner, written or
    // not: never clean.
    return Refused(
        [&]() -> std::string {
          if (!failure.empty()) return failure;
          return !posted ? posted.error() : "the launch faulted";
        }(),
        !own_wrote && !unknown && prefixes.has_value() && partial.empty() &&
            !runner_.slots_.faulted() && preparation.has_value());
  }
  // The verify ran: its rows await their Accept in every stage it writes or
  // that commits.
  for (const Saving& sv : saving) sv.live->Verified(sv.rows);
  if (!preparation) {
    // This step's writes completed but no position is published: every
    // owner becomes unusable rather than expose state at an old cursor.
    for (const pl::Segment& s : shape.segments) {
      for (std::size_t stage = 0; stage < runner_.slots_.stages(); ++stage) {
        runner_.slots_.live(s.slot, stage).Quarantine();
      }
    }
    if (lookahead_) lookahead_->Abandon();
    return Refused(preparation.error(), false);
  }
  return {};
}

// The head rows the request's greedy owners ask for, from the logits the
// completed step left in the workspace (StepProgram::retained), each copied
// by a job of its own through the output staging, which the published
// outputs no longer need. Nothing has run since: the step's own job
// retired, and no later one reuses the workspace before this returns. A
// readback whose retirement is unknown leaves this transaction unproven
// (the staging may still be written), so the runner takes no further step
// until its stream is fenced.
void StepTransaction::ReadBack(Frame& frame) {
  const auto& request = *frame.request;
  const auto& readback = *request.readback;
  const auto& program = *frame.entry->planned->program;
  const auto retained = program.retained();
  for (std::size_t s = 0; s < request.shape.segments.size(); ++s) {
    const pl::Segment& segment = request.shape.segments[s];
    if (!segment.greedy || segment.outputs == 0) continue;
    const HostBuffer outputs = frame.report.outputs.at(s);
    const auto wanted = readback.want(s, std::span(outputs.data(), outputs.size()));
    if (!wanted) continue;
    if (runner_.pipelined_) {
      runner_.CancelPipelined();
      (void)runner_.DrainPipelined(/*discard_if_ran=*/true);
    }
    const auto row = *wanted;
    const auto kept = std::ranges::find_if(
        retained, [&](const kn::OutputSlot& slot) { return slot.segment == s; });
    const auto fail = [&](std::string why) {
      readback.take(s, row, std::unexpected(std::move(why)));
    };
    if (kept == retained.end() || kept->bytes % segment.outputs != 0) {
      fail("the step kept no head logits for its greedy owner");
      continue;
    }
    const std::uint64_t bytes = kept->bytes / segment.outputs;
    if (row >= segment.outputs || bytes == 0 || frame.output_base == nullptr ||
        bytes > frame.output_bytes) {
      fail("a head row's readback exceeds its step's outputs or staging");
      continue;
    }
    const std::uint64_t from = kept->device_address + (std::uint64_t{row} * bytes);
    std::string failure;
    JobReport job;
    const auto before = retirement_;
    Queued();
    const auto posted = runner_.node_.Job(
        runner_.slots_.execution(),
        [&](providers::NativeStream native) {
          const auto copied =
              providers::CopyAsync(native, frame.output_base, support::Pointer(from), bytes,
                                   providers::CopyKind::kDeviceToHost);
          if (copied.ok()) return sc::JobResult::kQueued;
          failure = std::format("a head row's readback: {}", copied.text());
          return sc::JobResult::kUnknown;
        },
        "a head row's readback", runner_.stream_, {}, &job);
    retirement_ =
        job.retirement == JobReport::Retirement::kUnproven ? Retirement::kUnproven : before;
    if (!posted || !failure.empty() || job.retirement != JobReport::Retirement::kRetired) {
      runner_.slots_.CheckFailedJob();
      fail([&]() -> std::string {
        if (!failure.empty()) return failure;
        return !posted ? posted.error() : std::string("a head row's readback did not retire");
      }());
      continue;
    }
    readback.take(s, row, std::span<const std::byte>(frame.output_base, bytes));
  }
}

std::expected<StepReport, StepRefusal> StepTransaction::Publish(Frame& frame) {
  const auto& request = *frame.request;
  const auto& shape = request.shape;
  const bool verify = shape.phase == pl::Phase::kVerify;
  auto& entry = *frame.entry;
  auto& program = *entry.planned->program;
  auto& outputs = frame.outputs;
  auto& capture_first = frame.capture_first;
  auto& report = frame.report;
  // A deferred request is consumed only after actual routed use either made
  // its recording or proved it uncapturable. A graph-payment refusal leaves
  // the intent for a later use and never counts as a capture ahead.
  if (program.routed() && (entry.runs[0].has_graph() || entry.runs[0].uncapturable))
    entry.runs[0].capture_on_use = false;
  if (frame.deferred_recording) frame.deferred_recording->runs[0].capture_on_use = true;
  if (lookahead_) {
    for (std::size_t i = 0; i < lookahead_->count; ++i) {
      auto& slot = lookahead_->slots[i];
      if (!slot.build || !slot.future) continue;
      const bool cached = slot.future->InstallAfterCompletion(
          [&](std::unique_ptr<StepPlanned> planned, double seconds, const auto& transfer) {
            auto installed = runner_.Install(*slot.build, std::move(planned), seconds, transfer);
            if (installed && i == 0 && request.ahead.capture_ahead &&
                (*installed)->planned->program->routed()) {
              const pl::StepShape& installed_shape = (*installed)->key.shape;
              if (installed_shape.phase != pl::Phase::kPrefill ||
                  runner_.config_.max_prefill_capture_rows == 0 ||
                  installed_shape.rows() <= runner_.config_.max_prefill_capture_rows) {
                (*installed)->runs[0].capture_on_use = true;
              }
            }
            return installed.has_value();
          });
      runner_.lookahead_.cached += cached;
      report.cached_ahead += cached;
    }
  }
  for (const kn::OutputSlot& out : program.outputs()) {
    if (out.features() && out.segment < shape.segments.size()) {
      const pl::Segment& seg = shape.segments[out.segment];
      runner_.carry_rows_.at((std::size_t{seg.slot} * runner_.slots_.stages()) + shape.stage) =
          seg.outputs;
    }
  }
  for (const auto& stash : frame.draft_stashes) {
    const std::size_t at =
        (std::size_t{stash.slot} * runner_.config_.max_sampled_draft_rows) + stash.row;
    if (at < runner_.draft_logits_stashed_bytes_.size()) {
      runner_.draft_logits_stashed_bytes_[at] = stash.bytes;
    }
  }
  runner_.lookahead_.captured_ahead += report.captured_ahead;
  if (shape.stage == 0) {
    for (const pl::Segment& seg : shape.segments) {
      for (std::size_t stage = 1; stage < runner_.slots_.stages(); ++stage) {
        const auto* tap = model::FeatureTap(runner_.slots_.layout(stage));
        if (tap == nullptr || tap->contract.cells != model::CellRule::kPerRow) continue;
        const std::size_t at = (std::size_t{seg.slot} * runner_.slots_.stages()) + stage;
        const TapRows held = runner_.HeldTapRows(seg.slot, stage);
        const bool seg_verify = verify || seg.origin_phase == pl::Phase::kVerify;
        runner_.previous_tap_rows_[at] = seg_verify ? held : TapRows{};
        runner_.tap_rows_[at] = {
            .first = seg.past,
            .count = seg.rows,
            .preceding = shape.phase != pl::Phase::kDecode &&
                                 std::uint64_t{held.first} + held.count == seg.past
                             ? std::min(held.count, tap->contract.row_carry)
                             : 0};
      }
    }
  }
  report.captured_first = capture_first && report.path == RunPath::kCaptured;
  runner_.lookahead_.captured_first += report.captured_first;
  Count(runner_.graph_stats_, report.path);

  std::array<std::uint32_t, Frame::kOwners> publication_owners{};
  std::array<std::pair<std::uint32_t, std::uint32_t>, Frame::kOwners> positions{};
  std::size_t advancing = 0;
  for (std::size_t i = 0; i < shape.segments.size(); ++i) {
    const auto& segment = shape.segments[i];
    publication_owners[i] = segment.slot;
    if (shape.phase != pl::Phase::kVerify && segment.origin_phase != pl::Phase::kVerify) {
      positions[advancing++] = {segment.slot, segment.past + segment.rows};
    }
  }
  const auto owners = std::span(publication_owners).first(shape.segments.size());
  const auto refuse_publication = [&](std::string what) -> std::unexpected<StepRefusal> {
    runner_.slots_.QuarantineOwners(owners);
    return Refused(std::move(what), false);
  };
  if (request.advance)
    for (const auto& segment : shape.segments) {
      if (shape.phase == pl::Phase::kVerify || segment.origin_phase == pl::Phase::kVerify) continue;
      if (auto checked = runner_.slots_.CheckPositions(segment.slot, segment.past + segment.rows);
          !checked)
        return refuse_publication(checked.error());
    }
  // Copy only into the prepaid exact views; no allocation or capacity growth
  // occurs after completion or after any owner publication.
  std::array<std::size_t, Frame::kOwners> copied{};
  std::size_t joined_copied = 0;
  for (std::size_t i = 0; i < program.outputs().size(); ++i) {
    const auto& slot = program.outputs()[i];
    if (slot.bytes == 0) continue;
    const bool joined = slot.segment == ir::kJoinedSegment;
    auto buffer = joined ? report.joined : report.outputs.at(slot.segment);
    auto& offset = joined ? joined_copied : copied[slot.segment];
    auto to = buffer.Writable();
    if (!joined && slot.kind == kn::OutputKind::kHead && frame.seg_sampled_verify[slot.segment]) {
      constexpr std::uint64_t kRecBytes =
          std::uint64_t{execution::kSampleRecordWords} * sizeof(std::int32_t);
      const std::uint64_t bytes = std::uint64_t{shape.segments[slot.segment].outputs} * kRecBytes;
      if (offset > to.size() || bytes > to.size() - offset)
        return refuse_publication("completed sampled verify output exceeds its prepaid view");
      const auto* from = runner_.sampled_verify_out_host_ +
                         (frame.sampled_verify_offset[slot.segment] * kRecBytes);
      std::memcpy(to.data() + offset, from, static_cast<std::size_t>(bytes));
      offset += static_cast<std::size_t>(bytes);
      continue;
    }
    const auto* from = support::Pointer((*outputs)[i][0]);
    if (offset > to.size() || slot.bytes > to.size() - offset)
      return refuse_publication("completed host output exceeds its prepaid view");
    std::memcpy(to.data() + offset, from, slot.bytes);
    offset += static_cast<std::size_t>(slot.bytes);
  }
  if (request.advance && advancing > 0) {
    if (auto published = runner_.slots_.SetPositions(std::span(positions).first(advancing));
        !published)
      return refuse_publication(published.error());
  }
  if (runner_.pipelined_) {
    RecordProducedTokensForNextPipeline(runner_, program, *outputs, shape.segments.size());
  }
  if (request.readback != nullptr && request.readback->want && request.readback->take)
    ReadBack(frame);
  if (DraftReadback* readback = FindDraftReadback(runner_);
      readback != nullptr && shape.phase == pl::Phase::kDraft && !program.retained().empty() &&
      frame.output_base != nullptr) {
    const auto retained = program.retained();
    for (std::size_t s = 0; s < shape.segments.size(); ++s) {
      const pl::Segment& segment = shape.segments[s];
      if (!segment.greedy || segment.outputs == 0 || segment.slot >= readback->ready.size()) {
        continue;
      }
      const auto kept = std::ranges::find_if(retained, [&](const kn::OutputSlot& slot) {
        return slot.segment == s || slot.segment == ir::kJoinedSegment;
      });
      if (kept == retained.end() || kept->bytes == 0 || kept->bytes % sizeof(float) != 0) {
        continue;
      }
      std::uint64_t bytes = kept->bytes;
      std::uint64_t from = kept->device_address;
      if (kept->segment == ir::kJoinedSegment && shape.segments.size() > 1) {
        if (kept->bytes % shape.segments.size() != 0) continue;
        bytes = kept->bytes / shape.segments.size();
        from += s * bytes;
      }
      if (bytes == 0 || bytes > frame.output_bytes || bytes % sizeof(float) != 0) {
        continue;
      }
      std::string failure;
      JobReport job;
      const auto before = retirement_;
      Queued();
      const auto posted = runner_.node_.Job(
          runner_.slots_.execution(),
          [&](providers::NativeStream native) {
            const auto copied =
                providers::CopyAsync(native, frame.output_base, support::Pointer(from), bytes,
                                     providers::CopyKind::kDeviceToHost);
            if (copied.ok()) return sc::JobResult::kQueued;
            failure = std::format("a draft head row's readback: {}", copied.text());
            return sc::JobResult::kUnknown;
          },
          "a draft head row's readback", runner_.stream_, {}, &job);
      retirement_ =
          job.retirement == JobReport::Retirement::kUnproven ? Retirement::kUnproven : before;
      if (!posted || !failure.empty() || job.retirement != JobReport::Retirement::kRetired) {
        runner_.slots_.CheckFailedJob();
        continue;
      }
      const auto count = static_cast<std::size_t>(bytes / sizeof(float));
      readback->by_slot[segment.slot].resize(count);
      std::memcpy(readback->by_slot[segment.slot].data(), frame.output_base,
                  static_cast<std::size_t>(bytes));
      readback->ready[segment.slot] = true;
    }
  }
  if (const auto& sink = runner_.config_.plan_report_sink; sink) {
    // A paid install (including lookahead) is not evidence of use. Emit
    // only after positive completion and successful state publication.
    std::array<char, 256> text{};
    const auto written = std::format_to_n(
        text.data(), text.size(),
        R"({{"kind":"completed_plan","id":{},"sequence":{},"transient":{},"stage":{},"phase":{},"rows":{},"path":{}}})",
        entry.serial,
        runner_.graph_stats_.eager + runner_.graph_stats_.captured + runner_.graph_stats_.replayed,
        entry.serial == 0, shape.stage, static_cast<unsigned>(shape.phase), shape.rows(),
        static_cast<unsigned>(report.path));
    base::Check(static_cast<std::size_t>(written.size) <= text.size(),
                "bounded completed-plan report");
    sink(kn::PlanReportEvent::kBegin, {});
    sink(kn::PlanReportEvent::kFragment,
         std::string_view(text.data(), static_cast<std::size_t>(written.size)));
    sink(kn::PlanReportEvent::kEnd, {});
    // Private batch plans have paid inventory but no cache-install serial.
    // Stream that inventory after its unique successful-use marker instead.
    if (entry.serial == 0) program.ReportPlanRecords(sink);
  }
  return std::move(report);
}

void StepTransaction::BeginPendingPlePrefetches(ModelRunner& runner) {
  for (auto& table : runner.row_tables_) {
    if (!table || table->prefetch_ready || !table->pending_prefetch_plan.has_value() ||
        table->prefetch_landing() == nullptr || table->reads_unproven ||
        table->storage == nullptr || table->storage->in_flight() != 0) {
      continue;
    }
    if (table->config.weight.stage >= runner.config_.weights.size() ||
        runner.config_.weights[table->config.weight.stage].weights == nullptr) {
      table->pending_prefetch_plan.reset();
      continue;
    }
    const int fd =
        table->external_fd.valid()
            ? table->external_fd.get()
            : runner.config_.weights[table->config.weight.stage].weights->shard_fd(table->shard);
    if (fd >= 0) {
      table->prefetched_plan = std::move(*table->pending_prefetch_plan);
      table->pending_prefetch_plan.reset();
      table->prefetch_age = 0;
      table->prefetch_ahead.Begin(*table->storage, fd, table->prefetched_plan,
                                  table->prefetch_landing());
      if (table->prefetch_ahead.Pump()) {
        table->prefetch_ready = table->prefetch_ahead.succeeded();
        if (!table->prefetch_ready) {
          table->prefetch_age = 0;
        }
      }
    } else {
      table->pending_prefetch_plan.reset();
    }
  }
}

void StepTransaction::DrainActivePlePrefetches(ModelRunner& runner) {
  std::vector<PleRowReadAhead*> active_readers;
  std::vector<ModelRunner::RowTableState*> active_tables;
  for (auto& table : runner.row_tables_) {
    if (table && table->prefetch_ahead.active()) {
      active_readers.push_back(&table->prefetch_ahead);
      active_tables.push_back(table.get());
    }
  }
  if (active_readers.empty()) {
    return;
  }
  [[maybe_unused]] const auto loaded =
      PleRowReadAhead::WaitAll(active_readers, runner.config_.row_read_stall);
  for (ModelRunner::RowTableState* table : active_tables) {
    if (!table->prefetch_ahead.active() && table->prefetch_ahead.succeeded()) {
      table->prefetch_ready = true;
    } else {
      if (table->prefetch_ahead.active()) {
        table->prefetch_ahead.Cancel();
      }
      table->prefetch_ready = false;
      table->prefetch_age = 0;
      if (table->storage != nullptr && table->storage->in_flight() != 0) {
        table->reads_unproven = true;
      }
    }
  }
}

void StepTransaction::ScheduleUpcomingPlePrefetch(ModelRunner& runner, std::uint16_t stage,
                                                  std::span<const std::int32_t> tokens,
                                                  std::size_t current_end,
                                                  std::size_t upcoming_rows) {
  if (runner.row_tables_.empty() || current_end >= tokens.size() || upcoming_rows == 0) {
    runner.deferred_ple_prefetch_ = {};
    return;
  }
  runner.deferred_ple_prefetch_ = {.stage = stage,
                                   .tokens = tokens,
                                   .current_end = current_end,
                                   .upcoming_rows = upcoming_rows,
                                   .active = true};
}

void StepTransaction::ClearUpcomingPlePrefetch(ModelRunner& runner) {
  runner.deferred_ple_prefetch_ = {};
}

void StepTransaction::StartUpcomingPlePrefetch(ModelRunner& runner, std::uint16_t stage,
                                               std::span<const std::int32_t> tokens,
                                               std::size_t current_end, std::size_t upcoming_rows) {
  if (runner.row_tables_.empty() || current_end >= tokens.size() || upcoming_rows == 0) {
    return;
  }
  PrefetchUpcomingPleRows(runner, stage, tokens, current_end, upcoming_rows);
  BeginPendingPlePrefetches(runner);
}

void StepTransaction::PrefetchUpcomingPleRows(ModelRunner& runner, std::uint16_t stage,
                                              std::span<const std::int32_t> tokens,
                                              std::size_t current_end, std::size_t upcoming_rows) {
  if (runner.row_tables_.empty() || current_end >= tokens.size() || upcoming_rows == 0) {
    return;
  }
  const std::size_t next_end = std::min(tokens.size(), current_end + upcoming_rows);
  const std::size_t chunk_len = next_end - current_end;
  const auto upcoming_tokens = tokens.subspan(current_end, chunk_len);
  const bool uses_side_rows =
      runner.source_ != nullptr &&
      (stage < runner.stage_facts_.size() ? runner.stage_facts_[stage].uses_side_rows
                                          : runner.source_->UsesSideRows(stage));
  // Deduplicate SideRows derivation and PlanPleDistinct radix sort across
  // multi-part row tables (e.g. EXL3 trellis/suh/svh or MLX codes/scales/biases)
  // that share (component, heads, table_rows, capacity).
  using IdsKey = std::tuple<std::uint16_t, std::size_t, std::uint64_t>;
  using DistinctKey = std::tuple<std::uint16_t, std::size_t, std::uint64_t, std::uint64_t>;
  std::map<IdsKey, std::optional<std::vector<std::int32_t>>> ids_cache;
  std::map<DistinctKey, std::optional<PleDistinctRows>> distinct_cache;

  for (auto& table : runner.row_tables_) {
    if (!table || table->config.weight.stage != stage || table->config.rows_per_token == 0 ||
        table->config.weight.stage >= runner.config_.weights.size() ||
        runner.config_.weights[table->config.weight.stage].weights == nullptr) {
      continue;
    }
    const int fd =
        table->external_fd.valid()
            ? table->external_fd.get()
            : runner.config_.weights[table->config.weight.stage].weights->shard_fd(table->shard);
    if (fd < 0) continue;
    if (table->prefetch_landing() == nullptr || !ModelRunner::SettleRowReads(*table)) {
      continue;
    }
    const auto component = table->config.weight.component;
    const auto heads = static_cast<std::size_t>(table->config.rows_per_token);
    const std::uint64_t table_rows = table->table.rows;
    const std::uint64_t capacity = table->capacity;

    const DistinctKey dkey{component, heads, table_rows, capacity};
    auto distinct_it = distinct_cache.find(dkey);
    if (distinct_it == distinct_cache.end()) {
      const IdsKey ikey{component, heads, uses_side_rows ? std::uint64_t{0} : table_rows};
      auto ids_it = ids_cache.find(ikey);
      if (ids_it == ids_cache.end()) {
        std::vector<std::int32_t> ids;
        bool derived_ok = true;
        if (uses_side_rows) {
          ids.resize(chunk_len * heads, -1);
          for (std::size_t row = 0; row < chunk_len; ++row) {
            if (!runner.source_->SideRows(stage, component, tokens,
                                          static_cast<std::uint32_t>(current_end + row),
                                          std::span(ids).subspan(row * heads, heads))) {
              derived_ok = false;
              break;
            }
          }
        } else {
          if (heads != 1) {
            derived_ok = false;
          } else {
            ids.reserve(upcoming_tokens.size());
            const auto max_id = static_cast<std::int64_t>(table_rows);
            for (const std::int32_t tok : upcoming_tokens) {
              if (tok >= 0 && tok < max_id) {
                ids.push_back(tok);
              }
            }
          }
        }
        if (derived_ok && !ids.empty()) {
          ids_it = ids_cache.emplace(ikey, std::move(ids)).first;
        } else {
          ids_it = ids_cache.emplace(ikey, std::nullopt).first;
        }
      }
      if (!ids_it->second.has_value()) {
        distinct_it = distinct_cache.emplace(dkey, std::nullopt).first;
      } else {
        auto distinct = PlanPleDistinct(*ids_it->second, table_rows, capacity);
        if (distinct) {
          distinct_it = distinct_cache.emplace(dkey, std::move(*distinct)).first;
        } else {
          distinct_it = distinct_cache.emplace(dkey, std::nullopt).first;
        }
      }
    }
    if (!distinct_it->second.has_value()) {
      continue;
    }
    auto plan = PlanPleRowsFromDistinct(table->table, *distinct_it->second,
                                        table->prefetch_landing_bytes, capacity);
    if (!plan || plan->reads.empty() || plan->landing_bytes > table->prefetch_landing_bytes) {
      continue;
    }
    if (table->prefetch_ready && table->prefetched_plan.reads == plan->reads) {
      table->pending_prefetch_plan.reset();
      continue;
    }
    if (table->prefetch_ahead.active() && table->prefetched_plan.reads == plan->reads) {
      table->pending_prefetch_plan.reset();
      continue;
    }
    table->pending_prefetch_plan = std::move(*plan);
  }
}

std::expected<ChainedDraftReport, ChainedDraftError> StepTransaction::RunChainedDraft(
    ModelRunner& runner, std::span<const ChainedDraftPass> passes) {
  const auto fallback = []() -> std::unexpected<ChainedDraftError> {
    return std::unexpected(ChainedDraftError{.fallback = true});
  };
  if (runner.HasPendingPipeline()) {
    (void)runner.DrainPipelined(/*discard_if_ran=*/false);
  }
  if (!runner.bound_ || runner.released_ || runner.closing_ || runner.slots_.faulted() ||
      runner.batch_active_ != nullptr || runner.step_flight_.held() ||
      runner.programs_.runs().launch() == nullptr) {
    return fallback();
  }
  const std::size_t k = passes.size();
  if (k < 2) return fallback();
  const auto stage = passes[0].shape.stage;
  const bool stage_has_row_tables = std::ranges::any_of(
      runner.row_tables_, [stage](const auto& t) { return t && t->config.weight.stage == stage; });
  if (stage == 0 || stage >= runner.slots_.stages() || runner.ReadsHistory(stage) ||
      stage_has_row_tables) {
    return fallback();
  }
  const std::size_t seg_count = passes[0].shape.segments.size();
  if (seg_count == 0 || seg_count > Frame::kOwners) return fallback();
  bool any_sampled = false;
  for (std::size_t p = 0; p < k; ++p) {
    const auto& shape = passes[p].shape;
    if (shape.stage != stage || shape.phase != pl::Phase::kDraft || shape.row_invariant ||
        shape.segments.size() != seg_count || passes[p].work.size() != seg_count ||
        (!passes[p].authorization.empty() && passes[p].authorization.size() != seg_count)) {
      return fallback();
    }
    if (!runner.CheckShape(shape)) return fallback();
    for (std::size_t s = 0; s < seg_count; ++s) {
      const auto& seg = shape.segments[s];
      const auto& w = passes[p].work[s];
      if (seg.slot != passes[0].shape.segments[s].slot || !seg.want_head || !seg.greedy ||
          seg.outputs != 1 || seg.hidden || seg.hidden_logits || seg.embeds || seg.spans ||
          seg.packed || seg.decision || seg.origin_phase.has_value() || !w.injected.empty() ||
          !w.spans.empty() || !w.side.empty() || !w.packed_lengths.empty() ||
          !w.positions.empty() || !w.output_rows.empty() || !w.q_tags.empty() ||
          !w.cell_tags.empty() || !w.writes.empty() || w.sampled_verify ||
          !w.sampled_verify_drafts.empty()) {
        return fallback();
      }
      if (seg.sampled) {
        if (w.sample.size() != execution::kSampleRowWords) return fallback();
        any_sampled = true;
      } else if (!w.sample.empty()) {
        return fallback();
      }
      if (w.draft_stash_row >= 0 &&
          (runner.draft_logits_.base == 0 ||
           std::cmp_greater_equal(w.draft_stash_row, runner.config_.max_sampled_draft_rows))) {
        return fallback();
      }
      if (p > 0 && seg.rows != 1) return fallback();
      const StepAuthorization* auth =
          passes[p].authorization.empty() ? nullptr : &passes[p].authorization[s];
      if (!runner.CheckAdmission(seg, stage, /*advance=*/false, auth)) return fallback();
    }
  }

  // Pre-reserve VMM backing for every segment across all k passes up front.
  // Any clean refusal here falls back to the unchained per-pass loop so
  // per-slot isolation and partial drafting behave identically.
  if (seg_count > 1) {
    for (std::size_t s = 0; s < seg_count; ++s) {
      const std::uint32_t slot = passes[0].shape.segments[s].slot;
      std::uint32_t max_own = 0;
      for (std::size_t p = 0; p < k; ++p) {
        const auto& seg = passes[p].shape.segments[s];
        max_own = std::max(max_own, runner.LoneRead(stage, seg.past, seg.rows));
      }
      runner.slots_.ForgetRefusal(slot);
      if (!runner.slots_.ReserveStateThrough(slot, max_own, 0, stage)) return fallback();
    }
  }
  for (std::size_t s = 0; s < seg_count; ++s) {
    const std::uint32_t slot = passes[0].shape.segments[s].slot;
    std::uint32_t max_end = 0;
    std::uint32_t max_align = 0;
    for (std::size_t p = 0; p < k; ++p) {
      const auto& seg = passes[p].shape.segments[s];
      max_end = std::max(max_end, std::max(seg.past + seg.rows, seg.read_cells));
      max_align = std::max(max_align, passes[p].shape.read_align);
    }
    runner.slots_.ForgetRefusal(slot);
    if (!runner.slots_.ReserveStateThrough(slot, max_end, max_align, stage)) return fallback();
  }
  if (!runner.slots_.CheckPlaces()) return fallback();

  const PlanStep protection;
  std::vector<ModelRunner::Plans::Entry*> entries(k, nullptr);
  std::vector<std::vector<std::uint64_t>> head_out_addr(k,
                                                        std::vector<std::uint64_t>(seg_count, 0));
  std::vector<std::vector<std::uint64_t>> conf_out_addr(k,
                                                        std::vector<std::uint64_t>(seg_count, 0));
  std::vector<std::vector<std::uint64_t>> tok_in_addr(k, std::vector<std::uint64_t>(seg_count, 0));
  std::vector<std::vector<std::uint64_t>> feat_out_bytes(k,
                                                         std::vector<std::uint64_t>(seg_count, 0));
  std::vector<std::vector<StepTransaction::Frame::DraftStash>> pass_stashes(k);
  bool any_confidence = false;
  for (std::size_t p = 0; p < k; ++p) {
    auto planned = runner.Planned(passes[p].shape);
    if (!planned) return fallback();
    entries[p] = *planned;
    const auto& program = *entries[p]->planned->program;
    if (program.collective() || program.routed() != nullptr || entries[p]->planned->positioned)
      return fallback();
    for (const kn::OutputSlot& out : program.outputs()) {
      if (out.kind == kn::OutputKind::kHidden) {
        return fallback();
      }
      if (out.kind == kn::OutputKind::kHead) {
        if (out.segment >= seg_count) return fallback();
        const std::uint64_t expected_bytes =
            passes[p].shape.segments[out.segment].sampled
                ? std::uint64_t{execution::kSampleRecordWords} * sizeof(std::int32_t)
                : std::uint64_t{sizeof(std::int32_t)};
        if (out.bytes != expected_bytes) return fallback();
        head_out_addr[p][out.segment] = out.device_address;
      } else if (out.kind == kn::OutputKind::kConfidence) {
        if (out.segment >= seg_count || out.bytes != sizeof(float)) return fallback();
        conf_out_addr[p][out.segment] = out.device_address;
        any_confidence = true;
      } else if (out.kind == kn::OutputKind::kFeatures) {
        if (out.segment >= seg_count) return fallback();
        feat_out_bytes[p][out.segment] = out.bytes;
      }
    }
    for (std::size_t s = 0; s < seg_count; ++s) {
      if (head_out_addr[p][s] == 0) return fallback();
      const auto& w = passes[p].work[s];
      if (w.draft_stash_row >= 0) {
        const auto retained = program.retained();
        const auto kept = std::ranges::find_if(retained, [&](const kn::OutputSlot& slot) {
          return slot.segment == s || slot.segment == ir::kJoinedSegment;
        });
        if (kept == retained.end() || kept->bytes == 0) return fallback();
        std::uint64_t bytes = kept->bytes;
        std::uint64_t from = kept->device_address;
        if (kept->segment == ir::kJoinedSegment) {
          if (kept->bytes % seg_count != 0) return fallback();
          bytes = kept->bytes / seg_count;
          from += s * bytes;
        }
        if (bytes == 0 || bytes > runner.draft_logits_row_bytes_) return fallback();
        pass_stashes[p].push_back(
            {.to = runner.DraftLogitsAddress(passes[p].shape.segments[s].slot,
                                             static_cast<std::uint32_t>(w.draft_stash_row)),
             .from = from,
             .bytes = bytes,
             .slot = passes[p].shape.segments[s].slot,
             .row = static_cast<std::uint32_t>(w.draft_stash_row)});
      }
    }
    for (const kn::InputSlot& in : program.inputs()) {
      switch (in.kind) {
        case kn::InputKind::kSideRows:
        case kn::InputKind::kEmbeds:
        case kn::InputKind::kEmbedRows:
        case kn::InputKind::kSpanEnds:
        case kn::InputKind::kLayerEmbeds:
        case kn::InputKind::kSequenceBounds:
        case kn::InputKind::kQueryTags:
        case kn::InputKind::kCellTags:
        case kn::InputKind::kLabelIds:
          return fallback();
        case kn::InputKind::kSampleRows:
          if (!any_sampled || in.segment != ir::kJoinedSegment) return fallback();
          break;
        case kn::InputKind::kTokens:
          if (p > 0) {
            if (in.segment == ir::kJoinedSegment) {
              if (in.bytes != seg_count * sizeof(std::int32_t)) return fallback();
              for (std::size_t s = 0; s < seg_count; ++s) {
                tok_in_addr[p][s] = in.device_address + (s * sizeof(std::int32_t));
              }
            } else {
              if (in.segment >= seg_count || in.bytes != sizeof(std::int32_t)) return fallback();
              tok_in_addr[p][in.segment] = in.device_address;
            }
          }
          break;
        default:
          break;
      }
    }
    if (p > 0) {
      for (std::size_t s = 0; s < seg_count; ++s) {
        if (tok_in_addr[p][s] == 0) return fallback();
      }
    }
  }

  bool all_confidence = any_confidence;
  if (any_confidence) {
    for (std::size_t p = 0; p < k && all_confidence; ++p) {
      for (std::size_t s = 0; s < seg_count; ++s) {
        if (conf_out_addr[p][s] == 0) {
          all_confidence = false;
          break;
        }
      }
    }
    if (!all_confidence) return fallback();
  }

  std::uint64_t total_tok_bytes = 0;
  if (__builtin_mul_overflow(std::uint64_t{k}, std::uint64_t{seg_count}, &total_tok_bytes) ||
      __builtin_mul_overflow(total_tok_bytes, std::uint64_t{sizeof(std::int32_t)},
                             &total_tok_bytes)) {
    return fallback();
  }
  const std::uint64_t total_status_bytes = any_sampled ? total_tok_bytes : 0;
  const std::uint64_t total_conf_bytes = all_confidence ? total_tok_bytes : 0;
  std::uint64_t total_out_bytes = 0;
  if (__builtin_add_overflow(total_tok_bytes, total_status_bytes, &total_out_bytes) ||
      __builtin_add_overflow(total_out_bytes, total_conf_bytes, &total_out_bytes) ||
      total_out_bytes > runner.outputs_staging_bytes_) {
    return fallback();
  }
  const bool use_dev_relay = runner.carry_.base != 0 && runner.carry_.bytes > runner.carry_used_ &&
                             total_out_bytes <= runner.carry_.bytes - runner.carry_used_;
  const std::uint64_t relay_dev_base = use_dev_relay ? runner.carry_.base + runner.carry_used_ : 0;

  // Stage all k passes' host inputs into disjoint 256-byte-aligned slices of
  // inputs_staging_ before queueing the single device job. Pass >= 1 skips
  // kTokens (relayed from pass p-1 on the stream).
  auto* const staging = static_cast<std::byte*>(runner.inputs_staging_);
  std::uint64_t staging_cursor = 0;
  std::vector<Copies> pass_h2d(k);
  std::vector<Copies> pass_features(k);
  std::vector<Copies> pass_carries(k);
  for (std::size_t p = 0; p < k; ++p) {
    const auto& shape = passes[p].shape;
    const auto& program = *entries[p]->planned->program;
    StepRequest req;
    req.shape = shape;
    req.work = passes[p].work;
    req.advance = false;
    // Stage all non-feature inputs for every pass (pass p >= 1 still skips
    // kTokens, which are relayed from pass p - 1 on the stream right before
    // pass p runs). Non-token inputs cannot be reused from pass p - 1 because
    // activation placement gives staged inputs live range [-1, last_reader_step],
    // allowing pass p - 1 to overwrite their addresses with later activations.
    for (const kn::InputSlot& in : program.inputs()) {
      if (in.kind == kn::InputKind::kFeatures) continue;
      if (p > 0 && in.kind == kn::InputKind::kTokens) continue;
      if (staging_cursor > runner.inputs_staging_bytes_ ||
          in.bytes > runner.inputs_staging_bytes_ - staging_cursor) {
        return fallback();
      }
      auto out = std::span(staging + staging_cursor, in.bytes);
      const bool joined = in.segment == ir::kJoinedSegment;
      const std::size_t segment = in.segment;
      if (!joined && segment >= seg_count) return fallback();
      components::InputValueSink values(out, sizeof(std::int32_t), true);
      std::expected<void, std::string> filled;
      switch (in.kind) {
        case kn::InputKind::kTokens:
          if (!joined) {
            const auto tokens = passes[p].work[segment].tokens;
            if (tokens.size() != shape.segments[segment].rows) return fallback();
            filled = WriteRows(out, tokens);
          } else {
            for (std::size_t i = 0; i < seg_count; ++i) {
              const auto tokens = passes[p].work[i].tokens;
              if (tokens.size() != shape.segments[i].rows) return fallback();
              for (const auto token : tokens) values.push_back(token);
            }
            filled = values.Finish();
          }
          break;
        case kn::InputKind::kPositions: {
          std::array<std::span<const RotaryGrid>, Frame::kOwners> rotary{};
          std::array<std::span<const std::uint32_t>, Frame::kOwners> packed{};
          for (std::size_t i = 0; i < seg_count; ++i) rotary[i] = passes[p].work[i].rotary;
          filled = step_inputs::WritePositions(in, shape, std::span(rotary).first(seg_count), out,
                                               std::span(packed).first(seg_count));
          break;
        }
        case kn::InputKind::kSegmentBytes: {
          if (joined) return fallback();
          const auto bytes = passes[p].work[segment].bytes;
          if (bytes.size() > out.size()) return fallback();
          std::ranges::copy(bytes, out.begin());
          std::fill(out.begin() + static_cast<std::ptrdiff_t>(bytes.size()), out.end(),
                    std::byte{0});
          break;
        }
        case kn::InputKind::kStepBytes:
          if (in.partition_constant || in.phase_control) return fallback();
          std::fill(out.begin(), out.end(), std::byte{0});
          break;
        case kn::InputKind::kBlockPositions: {
          std::array<std::span<const RotaryGrid>, Frame::kOwners> rotary{};
          for (std::size_t i = 0; i < seg_count; ++i) rotary[i] = passes[p].work[i].rotary;
          filled =
              step_inputs::WriteBlockPositions(in, shape, std::span(rotary).first(seg_count), out);
          break;
        }
        case kn::InputKind::kSampleRows: {
          static const auto greedy_row =
              execution::PackSampleRow({.temperature = 0.0F}, execution::SamplingKey{});
          for (std::size_t i = 0; i < seg_count; ++i) {
            if (shape.segments[i].sampled) {
              for (const auto word : passes[p].work[i].sample) values.push_back(word);
            } else {
              for (const auto word : greedy_row) values.push_back(word);
            }
          }
          filled = values.Finish();
          break;
        }
        case kn::InputKind::kOutputRows:
        case kn::InputKind::kStoreCells:
        case kn::InputKind::kMask:
        case kn::InputKind::kMaskF32:
        case kn::InputKind::kVisibleCells:
        case kn::InputKind::kCellPositions:
        case kn::InputKind::kHostComputed:
        case kn::InputKind::kHadamard:
        case kn::InputKind::kHadamardSigns:
          if (in.commit_save || in.spans) return fallback();
          filled = WriteComputed(in, shape, out);
          break;
        default:
          return fallback();
      }
      if (!filled) return fallback();
      pass_h2d[p].push_back({in.device_address, in.bytes, staging_cursor});
      staging_cursor += support::Round(in.bytes, 16);
    }

    if (p == 0) {
      auto feats = runner.FeatureCopies(program, req);
      if (!feats) return fallback();
      pass_features[0] = std::move(*feats);
    } else {
      for (const kn::InputSlot& in : program.inputs()) {
        if (in.kind != kn::InputKind::kFeatures) continue;
        if (in.segment != ir::kJoinedSegment || in.bytes % seg_count != 0) return fallback();
        const std::uint64_t row_bytes = in.bytes / seg_count;
        for (std::size_t s = 0; s < seg_count; ++s) {
          if (passes[p].work[s].feature.kind != FeatureFrom::Kind::kCarry ||
              feat_out_bytes[p - 1][s] != row_bytes || row_bytes > runner.carry_bytes_.at(stage)) {
            return fallback();
          }
          pass_features[p].push_back({in.device_address + (s * row_bytes),
                                      runner.CarryAddress(shape.segments[s].slot, stage),
                                      row_bytes});
        }
      }
    }
    auto carries = runner.CarryCopies(program, req);
    if (!carries) return fallback();
    pass_carries[p] = std::move(*carries);
  }

  // Decide D-090 body-only graph capture (variant 1) per distinct plan entry.
  std::vector<bool> capture(k, false);
  bool any_capture = false;
  const bool graphs_on = runner.programs_.runs().graphs();
  const std::uint32_t draft_bit = PhaseBit(pl::Phase::kDraft);
  for (std::size_t p = 0; p < k; ++p) {
    auto* entry = entries[p];
    bool seen = false;
    for (std::size_t prev = 0; prev < p; ++prev) {
      if (entries[prev] == entry) {
        seen = true;
        break;
      }
    }
    if (seen) continue;
    auto& runs = entry->runs[1];
    const bool first_capture =
        (runner.config_.capture_first_phases & runner.config_.capture_phases & draft_bit) != 0 &&
        graphs_on && runs.eager_runs == 0 && !runs.has_graph() && !runs.uncapturable;
    const bool due =
        runs.CaptureDue(graphs_on) &&
        (runner.config_.capture_phases & runner.config_.automatic_capture_phases & draft_bit) != 0;
    if ((first_capture || due) && runner.plans_.ChargeGraph(*entry, 1)) {
      capture[p] = true;
      any_capture = true;
    }
  }

  // Charge and retain a StepTransaction for completion-aware flight tracking.
  const std::uint64_t tx_bytes = sizeof(StepTransaction) + 512;
  if (!runner.node_.ChargeHost(tx_bytes, false)) return fallback();
  auto transaction = std::shared_ptr<StepTransaction>(new StepTransaction(runner));
  transaction->charge_ = tx_bytes;
  transaction->routed_owner_ = runner.config_.routed_owner.lock();

  // Record incremental-spill writes and prepare any owed work before the job.
  for (std::size_t s = 0; s < seg_count; ++s) {
    const std::uint32_t slot = passes[0].shape.segments[s].slot;
    std::uint32_t min_past = passes[0].shape.segments[s].past;
    for (std::size_t p = 1; p < k; ++p) {
      min_past = std::min(min_past, passes[p].shape.segments[s].past);
    }
    if (auto recorded = runner.slots_.RecordWrite(slot, min_past, stage); !recorded) {
      return std::unexpected(ChainedDraftError{
          .fallback = false, .refusal = {.what = recorded.error(), .slot = slot}});
    }
  }
  std::uint16_t batched_commit_stage = std::numeric_limits<std::uint16_t>::max();
  std::array<std::uint32_t, Frame::kOwners> batched_commit_slots{};
  std::size_t batched_commit_count = 0;
  if (seg_count >= 2) {
    for (std::uint16_t st = 0; st < static_cast<std::uint16_t>(runner.slots_.stages()); ++st) {
      if (!runner.CanBatchCommit(st)) continue;
      std::array<ModelRunner::CommitItem, Frame::kOwners> items{};
      std::size_t count = 0;
      for (std::size_t s = 0; s < seg_count; ++s) {
        const std::uint32_t slot = passes[0].shape.segments[s].slot;
        const std::uint32_t keep = runner.slots_.OwedCommitKeep(slot, st);
        if (keep != 0) items[count++] = {.slot = slot, .keep = keep};
      }
      if (count >= 2) {
        if (auto prepared = runner.PrepareBatchedCommit(st, std::span(items).first(count));
            !prepared) {
          return std::unexpected(ChainedDraftError{
              .fallback = false,
              .refusal = {.what = prepared.error(), .clean = !runner.slots_.faulted()}});
        }
        batched_commit_stage = st;
        batched_commit_count = count;
        for (std::size_t i = 0; i < count; ++i) batched_commit_slots[i] = items[i].slot;
        break;
      }
    }
  }
  for (std::size_t s = 0; s < seg_count; ++s) {
    const std::uint32_t slot = passes[0].shape.segments[s].slot;
    if (auto prepared = runner.slots_.PrepareOwedExcluding(slot, batched_commit_stage); !prepared) {
      return std::unexpected(ChainedDraftError{
          .fallback = false,
          .refusal = {.what = prepared.error(),
                      .clean = !runner.slots_.faulted() && runner.slots_.usable(slot),
                      .slot = slot}});
    }
  }

  runner.step_flight_.Retain(std::move(transaction));
  runner.step_flight_->Queued();

  bool wrote = false;
  bool unknown = false;
  bool own_wrote = false;
  bool own_program_unknown = false;
  bool copies_queued = false;
  std::string failure;
  JobReport job_report;
  std::array<std::uint32_t, Frame::kOwners> prefix_complete{};
  std::size_t prefix_complete_count = 0;
  std::array<std::uint32_t, Frame::kOwners> prefix_partial{};
  std::size_t prefix_partial_count = 0;
  std::vector<RunPath> paths(k, RunPath::kEager);

  const Status posted = runner.node_.Job(
      runner.slots_.execution(),
      [&](providers::NativeStream native) {
        std::optional<providers::ScopedSubmitRegion> submit_guard;
        if (!any_capture) submit_guard.emplace();

        if (batched_commit_count == 0) {
          for (const pl::Segment& s : passes[0].shape.segments) {
            auto owed = runner.slots_.QueueOwed(s.slot, native);
            wrote = wrote || owed.wrote;
            if (!owed.result) {
              if (owed.wrote || owed.result.error().unknown)
                prefix_partial[prefix_partial_count++] = s.slot;
              failure = owed.result.error().detail;
              unknown = owed.result.error().unknown;
              return [&]() {
                if (unknown) return sc::JobResult::kUnknown;
                return wrote ? sc::JobResult::kFailed : sc::JobResult::kNotStarted;
              }();
            }
            prefix_complete[prefix_complete_count++] = s.slot;
          }
        } else {
          const auto is_batched = [&](std::uint32_t slot) {
            for (std::size_t i = 0; i < batched_commit_count; ++i) {
              if (batched_commit_slots[i] == slot) return true;
            }
            return false;
          };
          std::array<std::uint32_t, Frame::kOwners> batched_started{};
          std::size_t batched_started_count = 0;
          for (const pl::Segment& s : passes[0].shape.segments) {
            const bool batched = is_batched(s.slot);
            auto owed = runner.slots_.QueueOwedExcluding(s.slot, batched_commit_stage, native,
                                                         /*mark_borrowed=*/!batched);
            wrote = wrote || owed.wrote;
            if (!owed.result) {
              for (std::size_t i = 0; i < batched_started_count; ++i) {
                prefix_partial[prefix_partial_count++] = batched_started[i];
              }
              if (owed.wrote || owed.result.error().unknown)
                prefix_partial[prefix_partial_count++] = s.slot;
              failure = owed.result.error().detail;
              unknown = owed.result.error().unknown;
              return [&]() {
                if (unknown) return sc::JobResult::kUnknown;
                return wrote ? sc::JobResult::kFailed : sc::JobResult::kNotStarted;
              }();
            }
            if (batched) {
              if (owed.wrote) batched_started[batched_started_count++] = s.slot;
            } else {
              prefix_complete[prefix_complete_count++] = s.slot;
            }
          }
          auto committed = runner.QueueBatchedCommit(batched_commit_stage, native);
          if (!committed) {
            for (std::size_t i = 0; i < batched_commit_count; ++i) {
              if (wrote || committed.error().unknown) {
                prefix_partial[prefix_partial_count++] = batched_commit_slots[i];
              }
            }
            failure = committed.error().detail;
            unknown = committed.error().unknown;
            return [&]() {
              if (unknown) return sc::JobResult::kUnknown;
              return wrote ? sc::JobResult::kFailed : sc::JobResult::kNotStarted;
            }();
          }
          wrote = true;
          for (std::size_t i = 0; i < batched_commit_count; ++i) {
            const std::uint32_t slot = batched_commit_slots[i];
            runner.slots_.FinishBatchedCommit(slot, batched_commit_stage);
            prefix_complete[prefix_complete_count++] = slot;
          }
        }

        const Copies empty_inputs;
        for (std::size_t p = 0; p < k; ++p) {
          for (const auto& [to, from, bytes] : pass_features[p]) {
            const auto copied =
                providers::CopyAsync(native, support::Pointer(to), support::Pointer(from), bytes,
                                     providers::CopyKind::kDeviceToDevice);
            if (!copied.ok()) {
              failure = std::format("a chained draft's features: {}", copied.text());
              unknown = true;
              return sc::JobResult::kUnknown;
            }
            copies_queued = true;
          }
          for (const auto& [to, bytes, at] : pass_h2d[p]) {
            const auto copied = providers::CopyAsync(native, support::Pointer(to), staging + at,
                                                     bytes, providers::CopyKind::kHostToDevice);
            if (!copied.ok()) {
              failure = std::format("a chained draft's inputs: {}", copied.text());
              unknown = true;
              return sc::JobResult::kUnknown;
            }
            copies_queued = true;
          }
          if (p > 0) {
            const std::uint64_t prev_offset =
                std::uint64_t{p - 1} * seg_count * sizeof(std::int32_t);
            for (std::size_t s = 0; s < seg_count; ++s) {
              const std::uint64_t elem_off = prev_offset + (s * sizeof(std::int32_t));
              const auto copied =
                  use_dev_relay ? providers::CopyAsync(native, support::Pointer(tok_in_addr[p][s]),
                                                       support::Pointer(relay_dev_base + elem_off),
                                                       sizeof(std::int32_t),
                                                       providers::CopyKind::kDeviceToDevice)
                                : providers::CopyAsync(native, support::Pointer(tok_in_addr[p][s]),
                                                       runner.outputs_staging_ + elem_off,
                                                       sizeof(std::int32_t),
                                                       providers::CopyKind::kHostToDevice);
              if (!copied.ok()) {
                failure = std::format("a chained draft's token relay: {}", copied.text());
                unknown = true;
                return sc::JobResult::kUnknown;
              }
              copies_queued = true;
            }
          }

          const GraphStats graphs_before = runner.graph_stats_;
          const StepQueued q = runner.programs_.runs().Queue(
              entries[p]->runs[1], empty_inputs, {}, *entries[p]->planned->program, {}, capture[p],
              runner.graph_stats_, native);
          runner.AttributeGraphs(graphs_before, ModelRunner::PhaseKey(entries[p]->key.shape));
          own_wrote = own_wrote || q.result.has_value() ||
                      (!q.result && q.result.error().error == kn::StepError::kUnknown);
          wrote = wrote || own_wrote;
          paths[p] = q.path;
          if (!q.result) {
            failure = q.result.error().detail;
            unknown = q.result.error().error == kn::StepError::kUnknown;
            own_program_unknown = q.program_unknown;
            return [&]() {
              if (unknown) return sc::JobResult::kUnknown;
              return (wrote || copies_queued) ? sc::JobResult::kFailed : sc::JobResult::kNotStarted;
            }();
          }

          const std::uint64_t cur_offset = std::uint64_t{p} * seg_count * sizeof(std::int32_t);
          for (std::size_t s = 0; s < seg_count; ++s) {
            const std::uint64_t elem_off = cur_offset + (s * sizeof(std::int32_t));
            const auto copied =
                use_dev_relay ? providers::CopyAsync(
                                    native, support::Pointer(relay_dev_base + elem_off),
                                    support::Pointer(head_out_addr[p][s]), sizeof(std::int32_t),
                                    providers::CopyKind::kDeviceToDevice)
                              : providers::CopyAsync(native, runner.outputs_staging_ + elem_off,
                                                     support::Pointer(head_out_addr[p][s]),
                                                     sizeof(std::int32_t),
                                                     providers::CopyKind::kDeviceToHost);
            if (!copied.ok()) {
              failure = std::format("a chained draft's token save: {}", copied.text());
              unknown = true;
              return sc::JobResult::kUnknown;
            }
            if (any_sampled && passes[p].shape.segments[s].sampled) {
              const std::uint64_t status_off = total_tok_bytes + elem_off;
              const std::uint64_t status_addr = head_out_addr[p][s] + sizeof(std::int32_t);
              const auto st_copied =
                  use_dev_relay
                      ? providers::CopyAsync(native, support::Pointer(relay_dev_base + status_off),
                                             support::Pointer(status_addr), sizeof(std::int32_t),
                                             providers::CopyKind::kDeviceToDevice)
                      : providers::CopyAsync(native, runner.outputs_staging_ + status_off,
                                             support::Pointer(status_addr), sizeof(std::int32_t),
                                             providers::CopyKind::kDeviceToHost);
              if (!st_copied.ok()) {
                failure = std::format("a chained draft's status save: {}", st_copied.text());
                unknown = true;
                return sc::JobResult::kUnknown;
              }
            }
            if (all_confidence) {
              const std::uint64_t conf_off = total_tok_bytes + total_status_bytes + elem_off;
              const auto conf_copied =
                  use_dev_relay
                      ? providers::CopyAsync(native, support::Pointer(relay_dev_base + conf_off),
                                             support::Pointer(conf_out_addr[p][s]), sizeof(float),
                                             providers::CopyKind::kDeviceToDevice)
                      : providers::CopyAsync(native, runner.outputs_staging_ + conf_off,
                                             support::Pointer(conf_out_addr[p][s]), sizeof(float),
                                             providers::CopyKind::kDeviceToHost);
              if (!conf_copied.ok()) {
                failure = std::format("a chained draft's confidence save: {}", conf_copied.text());
                unknown = true;
                return sc::JobResult::kUnknown;
              }
            }
          }
          for (const auto& stash : pass_stashes[p]) {
            const auto copied = providers::CopyAsync(native, support::Pointer(stash.to),
                                                     support::Pointer(stash.from), stash.bytes,
                                                     providers::CopyKind::kDeviceToDevice);
            if (!copied.ok()) {
              failure = std::format("a chained draft's logit stash: {}", copied.text());
              unknown = true;
              return sc::JobResult::kUnknown;
            }
          }
          for (const auto& [to, from, bytes] : pass_carries[p]) {
            const auto copied =
                providers::CopyAsync(native, support::Pointer(to), support::Pointer(from), bytes,
                                     providers::CopyKind::kDeviceToDevice);
            if (!copied.ok()) {
              failure = std::format("a chained draft's carried features: {}", copied.text());
              unknown = true;
              return sc::JobResult::kUnknown;
            }
          }
        }

        if (use_dev_relay) {
          const auto copied = providers::CopyAsync(
              native, runner.outputs_staging_, support::Pointer(relay_dev_base), total_out_bytes,
              providers::CopyKind::kDeviceToHost);
          if (!copied.ok()) {
            failure = std::format("a chained draft's token readback: {}", copied.text());
            unknown = true;
            return sc::JobResult::kUnknown;
          }
        }
        return sc::JobResult::kQueued;
      },
      "a chained draft", runner.stream_, {}, &job_report);

  runner.step_flight_->JobRetired(job_report);
  const bool releasable = runner.step_flight_->releasable();
  if (releasable) runner.step_flight_.ReleaseRetired();

  for (const pl::Segment& seg : passes[0].shape.segments) {
    runner.carry_rows_.at((std::size_t{seg.slot} * runner.slots_.stages()) + stage) = 0;
  }
  for (std::size_t p = 0; p < k; ++p) {
    for (const auto& stash : pass_stashes[p]) {
      const std::size_t at =
          (std::size_t{stash.slot} * runner.config_.max_sampled_draft_rows) + stash.row;
      if (at < runner.draft_logits_stashed_bytes_.size()) {
        runner.draft_logits_stashed_bytes_[at] = 0;
      }
    }
  }

  const bool prefix_retired = job_report.retirement == JobReport::Retirement::kRetired;
  const bool unproven = job_report.retirement == JobReport::Retirement::kUnproven;
  const auto complete = std::span(prefix_complete).first(prefix_complete_count);
  const auto partial = std::span(prefix_partial).first(prefix_partial_count);
  Status prefixes = runner.slots_.CompleteOwed(
      complete, prefix_retired,
      prefix_retired ? LiveState::CopyRetirement::kProven : LiveState::CopyRetirement::kUnproven);
  if (!partial.empty()) {
    [[maybe_unused]] const auto completed_owed =
        runner.slots_.CompleteOwed(partial, false, LiveState::CopyRetirement::kUnproven);
    runner.slots_.QuarantineOwners(partial);
  }
  if (!prefixes || !partial.empty()) {
    if (failure.empty()) failure = !prefixes ? prefixes.error() : "an owed prefix was only partial";
  }
  unknown = unknown || unproven;
  if (!posted || !failure.empty() || runner.programs_.runs().launch()->faulted()) {
    runner.slots_.CheckFailedJob();
    const bool isolated_unknown = own_program_unknown && prefix_retired && prefixes.has_value() &&
                                  partial.empty() && !runner.slots_.faulted() &&
                                  !runner.programs_.runs().launch()->faulted();
    for (const pl::Segment& s : passes[0].shape.segments) {
      for (std::size_t st = 0; st < runner.slots_.stages(); ++st) {
        const bool stage_unknown = unknown && (!isolated_unknown || st == stage);
        (void)runner.slots_.live(s.slot, st).Settle(false, own_wrote && st == stage, stage_unknown);
      }
    }
    if (runner.programs_.runs().launch()->faulted()) runner.slots_.Fault();
    return std::unexpected(ChainedDraftError{
        .fallback = false,
        .refusal = {.what = !failure.empty() ? failure
                            : !posted        ? posted.error()
                                             : "the launch faulted",
                    .clean = releasable && !own_wrote && !unknown && prefixes.has_value() &&
                             partial.empty() && !runner.slots_.faulted()}});
  }

  for (std::size_t s = 0; s < seg_count; ++s) {
    if (feat_out_bytes[k - 1][s] != 0) {
      runner.carry_rows_.at(
          (std::size_t{passes[0].shape.segments[s].slot} * runner.slots_.stages()) + stage) = 1;
    }
  }
  for (std::size_t p = 0; p < k; ++p) {
    for (const auto& stash : pass_stashes[p]) {
      const std::size_t at =
          (std::size_t{stash.slot} * runner.config_.max_sampled_draft_rows) + stash.row;
      if (at < runner.draft_logits_stashed_bytes_.size()) {
        runner.draft_logits_stashed_bytes_[at] = stash.bytes;
      }
    }
  }
  for (const RunPath path : paths) Count(runner.graph_stats_, path);
  ++runner.chained_drafts_;

  ChainedDraftReport report;
  report.tokens.resize(k * seg_count);
  std::memcpy(report.tokens.data(), runner.outputs_staging_, total_tok_bytes);
  if (any_sampled) {
    report.statuses.assign(k * seg_count, 0);
    std::memcpy(report.statuses.data(), runner.outputs_staging_ + total_tok_bytes,
                total_status_bytes);
    for (std::size_t p = 0; p < k; ++p) {
      for (std::size_t s = 0; s < seg_count; ++s) {
        if (!passes[p].shape.segments[s].sampled) report.statuses[(p * seg_count) + s] = 0;
      }
    }
  }
  if (all_confidence) {
    report.confidences.resize(k * seg_count);
    std::memcpy(report.confidences.data(),
                runner.outputs_staging_ + total_tok_bytes + total_status_bytes, total_conf_bytes);
  }
  report.steps = static_cast<std::uint32_t>(k);
  report.paths = std::move(paths);
  return report;
}

}  // namespace llmp::engine
