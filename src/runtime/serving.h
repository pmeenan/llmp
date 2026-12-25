// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Serving on the node (D-096; docs/runtime-serving.md): the configured
// models registered on one paged node (engine/paged_node.h), the full swap
// between them, and each model's turns. The server (serving.cc) is CUDA
// builds only; the concrete Llm and the image adapter (engine_image.h)
// over the shared runner build in
// every profile. The commands
// (commands.h) drive it from the runtime's main thread, the node's one
// driver.
//
// - Registration (Server::Start): every configured model's artifacts opened
//   and checked, its runner set up on its own stream, its tokenizer and chat
//   renderer found (D-067: a template runs only if a native renderer has
//   its hash), the shared workspace virtually reserved and cataloged at the largest
//   model's need (pageable: each model's closure names its own prefix), and
//   the scheduler started with a physical cap from available memory,
//   leaving room for host-built chunk inputs and a 6 GiB guard. The largest
//   active footprint (a model's weights and its workspace) must fit beside
//   the fixed allocations. Nothing is paged yet: a model's weights and
//   workspace come in when it is first activated.
// - One model is resident at a time (M3's full swap). Activating another
//   swaps: the resident model's conversation state is written back through
//   the landing zone if it holds a conversation (0 context: it stays), its
//   weights (and the workspace only it used) evicted with their backing
//   handed to the incoming model's loads (D-033), and the incoming model's
//   whole closure paged in (its
//   state restored if it was spilled); then its checks of what its kernels
//   index unchecked, and its places checked still pinned (D-090). Each part
//   is timed (SwapParts).
// - Each LLM branch holds one conversation: `history` is every token its state has
//   seen. A turn's tokens extend it when they start with it; otherwise a
//   matching retained turn checkpoint restores its prefix, or the state
//   clears before fresh prefill. Generation is greedy, speculative by default
//   where the model has a drafter (DSpark for DeepSeek, MTP for Qwen3.8),
//   and each turn is one request: the model's closure leased once, every
//   chunk a step under it (D-093). The prefill's chunk is the model's
//   (runtime/prefill.h), and a caller's `go_on` may stop a prefill between
//   chunks, the history then the chunks that ran.
// - Image requests replace paid prompt/noise buffers at completed boundaries;
//   the engine owns typed stage execution, captures and atomic geometry changes.

#ifndef LLMP_RUNTIME_SERVING_H_
#define LLMP_RUNTIME_SERVING_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "base/check.h"
#include "base/sha256.h"
#include "base/xxh3.h"
#include "catalog/catalog.h"
#include "chat/chat.h"
#include "chat/tool_sampling.h"
#include "config/node_config.h"
#include "config/storage_roles.h"
#include "engine/checkpoint_file.h"
#include "engine/component_source.h"
#include "engine/decoding.h"
#include "engine/execution_contract.h"
#include "engine/file_transfers.h"
#include "engine/host_buffer.h"
#include "engine/injected_rows.h"
#include "engine/live_state.h"
#include "engine/model_runner.h"
#include "engine/paged_node.h"
#include "engine/prefill.h"
#include "engine/runner_owner.h"
#include "engine/wave_composer.h"
#include "execution/acceptance_profile.h"
#include "execution/adaptive_wave_mode.h"
#include "execution/confidence_budget.h"
#include "execution/cross_history.h"
#include "execution/draft_schedule.h"
#include "execution/history_drafts.h"
#include "execution/sampling.h"
#include "kernels/common/step_program.h"
#include "memory/reclaim.h"
#include "memory/reclaim_explain.h"
#include "memory/spill_budget.h"
#include "platform/memory_pressure.h"
#include "runtime/api.h"
#include "runtime/calibration.h"
#include "runtime/commands.h"
#include "runtime/entry_meta.h"
#include "runtime/grammar_constraint.h"
#include "runtime/intake_limits.h"
#include "runtime/llm_build.h"
#include "runtime/memory_guard.h"
#include "runtime/memory_policy.h"
#include "runtime/model_index_cache.h"
#include "runtime/model_settings.h"
#include "runtime/prefill.h"
#include "runtime/prefix_key.h"
#include "runtime/pressure_trim.h"
#include "runtime/retention_serving.h"
#include "runtime/runtime_tuning_store.h"
#include "runtime/snapshot_store.h"
#include "runtime/spill_store.h"
#include "runtime/step_record.h"
#include "runtime/turn_reuse.h"
#include "runtime/warm_jobs.h"
#include "runtime/watchdog.h"
#include "scheduler/scheduler.h"
#include "tokenizer/tokenizer.h"

namespace llmp::runtime {
namespace serving_support {
struct Paid;
}
// Node diagnostics (runtime/node_diagnostics.h).
struct NodeStatusReport;
struct ReclaimWhatIf;
struct ActivationWhatIf;
struct RequestWhatIf;

using Status = std::expected<void, std::string>;
using Clock = std::chrono::steady_clock;

// Storage is destroyed before its retained payment. Move assignment is not
// needed: replacing a cache entry must retire its old storage/charge together.
struct EncodedText {
  MemoryCharge charge;
  std::vector<std::int32_t> tokens;
  EncodedText() = default;
  ~EncodedText() = default;
  EncodedText(const EncodedText&) = delete;
  EncodedText& operator=(const EncodedText&) = delete;
  EncodedText(EncodedText&&) = default;
  EncodedText& operator=(EncodedText&&) = delete;
};

// Fill already-funded, fixed-size context storage. A short/long/erroring
// stream refuses; it never grows storage to accommodate a changed file.
Status ReadContextText(std::istream& input, std::span<char> storage);

// The lowest available memory (platform::AvailableMemoryBytes, Linux's
// MemAvailable) since the last Reset, sampled every 20 ms on a thread of its
// own, and the lowest over its life.
class MemorySampler {
 public:
  MemorySampler();
  MemorySampler(const MemorySampler&) = delete;
  MemorySampler& operator=(const MemorySampler&) = delete;
  MemorySampler(MemorySampler&&) = delete;
  MemorySampler& operator=(MemorySampler&&) = delete;
  ~MemorySampler();
  void Reset();
  std::uint64_t low() const { return low_.load(); }
  std::uint64_t all() const { return all_.load(); }
  std::uint64_t start() const { return start_; }
  // In use at the lowest point since the last Reset, against the start.
  std::uint64_t peak() const { return start_ > low() ? start_ - low() : 0; }

  static std::uint64_t Available();

 private:
  void Loop();
  std::uint64_t start_ = 0;
  std::atomic<std::uint64_t> low_{0};
  std::atomic<std::uint64_t> all_{0};
  std::atomic<bool> stop_{false};
  std::jthread thread_;
};

// When each extent last became resident (the scheduler's page-in
// observer): written on the scheduler's thread, read by the driver once
// the program that paged it in is gone.
class ResidentTimes final : public scheduler::PageInObserver {
 public:
  explicit ResidentTimes(std::size_t extents) : at_(extents) {}
  void Staged(catalog::ExtentId extent, scheduler::PageInEvent event) override;
  Clock::time_point Latest(std::span<const catalog::ExtentId> extents) const;
  // Every event so far, of any kind: progress for the chat route's hang
  // watch (api_server.h ServerOptions::activity). Any thread.
  std::uint64_t events() const { return events_.load(std::memory_order_relaxed); }

 private:
  std::vector<Clock::time_point> at_;
  std::atomic<std::uint64_t> events_{0};
};

// How a model's chunks ran: launched, captured as decode graphs and
// replayed (D-090), the target's and a drafter's summed.
struct GraphCounts {
  std::uint64_t eager = 0;
  std::uint64_t captured = 0;
  std::uint64_t replayed = 0;
  std::uint64_t refused = 0;
  std::uint64_t kept = 0;  // captured and not yet destroyed
};

// Internal cap-only attribution: cumulative driver-side host phases. The
// phases overlap (room contains gather/selection/take/heap release), so they
// must not be summed. Selection includes RunReclaim bookkeeping outside its
// separately timed gather/take callbacks.
struct SwapHostPhases {
  double room_seconds = 0;
  double gather_seconds = 0;
  double selection_bookkeeping_seconds = 0;
  double take_seconds = 0;
  double heap_release_seconds = 0;
  double partition_seconds = 0;
  std::uint64_t reclaim_calls = 0;
  std::uint64_t heap_release_calls = 0;
};

struct SwapDiagnostic {
  bool enabled = false;
  // Existing scheduler endpoints split evict; absent for a direct first Load.
  bool eviction_split_available = false;
  double eviction_prepare_seconds = 0;
  double eviction_retire_seconds = 0;
  std::uint64_t requested_ns = 0;
  std::uint64_t scheduler_started_ns = 0;
  std::uint64_t scheduler_evicted_ns = 0;
  std::uint64_t scheduler_loaded_ns = 0;
  SwapHostPhases requested;
  SwapHostPhases ready;
  SwapHostPhases finished;
  // Cumulative backing-lane snapshots at activation endpoints, including
  // reserve activity; these are not per-receipt create counts.
  scheduler::BackingCreateCounts creates_requested;
  scheduler::BackingCreateCounts creates_loaded;
  scheduler::BackingCreateCounts creates_ready;
  scheduler::BackingCreateCounts creates_finished;
};

// One model's prepared weights a switch displaced (M6 P2): the extents the
// swap evicted (selected through the reclaim order, or every one under the
// whole-model control) whose eviction completed (or parked for a handoff),
// and those any reclaim inside the activation took (its prewarm's plan
// charges among them), so S2's per-request breakdown and M0b's displacement
// measurement read what moved, not what was planned.
struct DisplacedWeights {
  std::string model;
  std::uint64_t extents = 0;
  std::uint64_t bytes = 0;
};
// Adds one model's displaced extents to a switch's record, one entry a model.
void AddDisplaced(std::vector<DisplacedWeights>& record, std::string_view model,
                  std::uint64_t extents, std::uint64_t bytes);

// One swap's parts, in seconds, each from the end of the one before.
struct SwapParts {
 private:
  friend class Server;
  // Declaration order keeps the payment alive until the owned storage is
  // destroyed. Scheduler work may independently retain the same paid receipt.
  std::shared_ptr<scheduler::EvictionReceipt> receipt_;
  // NOLINTNEXTLINE(modernize-avoid-c-arrays)
  std::unique_ptr<char[]> names_;
  // Populated by FinishInFlightSwap() for early-committed activations so
  // PollSwap/FinishSwap observe finalized metrics without dangling pointers.
  std::shared_ptr<SwapParts> async_parts_;

 public:
  SwapParts() = default;
  SwapParts(const SwapParts&) = delete;
  SwapParts& operator=(const SwapParts&) = delete;
  SwapParts(SwapParts&&) noexcept = default;
  SwapParts& operator=(SwapParts&& other) noexcept {
    if (this != &other) {
      // Default member assignment would refund this observer before freeing
      // its old payload. Retire the whole old owner first, in destructor order.
      std::destroy_at(this);
      std::construct_at(this, std::move(other));
    }
    return *this;
  }
  ~SwapParts() = default;
  static std::expected<SwapParts, std::string> Create(engine::PagedNode& node,
                                                      std::string_view from, std::string_view to);
  SwapDiagnostic diagnostic;
  std::string_view from;
  std::string_view to;
  bool with_state = false;  // the outgoing model's conversation spilled
  double evict = 0;         // the request to every outgoing extent evicted (or parked)
  double restore = 0;       // then the incoming model's state resident (0 if it had none spilled)
  double page_in = 0;       // then its weights resident
  double setup = 0;         // then its checks (DeepSeek's hash routing, Qwen3.8's n-gram hash)
  double total = 0;         // the request to the end of setup (the first output is the turn's)
  double release = 0;       // after it: backing no load took, released (off the path)
  // M6 P5c2 early-commit overlap telemetry (0 when synchronous).
  double committed_seconds = 0;
  std::size_t slices_run = 0;
  std::uint64_t groups_committed = 0;
  bool early_committed = false;
  // M6 P5b4: target committed with separate drafter weights deferred.
  bool deferred_drafter = false;
  std::uint64_t evicted = 0;
  std::uint64_t loaded = 0;
  std::uint64_t read_bytes = 0;  // weights and state paged in
  std::uint64_t read_submitted_bytes = 0;
  std::uint64_t occupancy_requested = 0;
  std::uint64_t occupancy_released = 0;
  std::uint64_t retained_incoming_weight_bytes = 0;
  // At commit, after the prewarm: with the outgoing model's displaced
  // bytes, all of its weights resident at the request.
  std::uint64_t retained_outgoing_weight_bytes = 0;
  std::uint64_t evicted_weight_bytes = 0;  // logical, includes parked backing; not freed credit
  // One entry a model, the swap's own evictions first (configuration
  // order), then any model the reclaim order displaced later inside the
  // activation, in the order it did.
  std::vector<DisplacedWeights> displaced;
  // The incoming closure's extents (weights, state, workspace) nonresident
  // at the request, set when the swap commits: what it paged in or restored
  // from storage (a parked extent returns without a read and is not counted).
  std::uint64_t reloaded_extents = 0;
  std::uint64_t reloaded_bytes = 0;
  // The outgoing state written back, and that of every co-resident model
  // a time-slicing swap sends out beside it (M6 P4; their evicted extents
  // count in `evicted`, their write-backs' time in `evict`).
  std::uint64_t spilled_bytes = 0;
  std::uint64_t handed_off = 0;
  std::uint64_t released_unused = 0;
  std::uint64_t dropped_graphs = 0;  // graphs the reclaim order took for the incoming model
  Clock::time_point requested;
  Clock::time_point ready;  // setup's end

 private:
  Clock::time_point ended_;  // activation success or failure, before sealing
  bool capture_failed_ = false;
  bool finished_ = false;
};

// A switch's selected future weight releases, distinct from actual reclaimed
// memory. Each identity/generation is authenticated again before using credit.
struct PendingWeightEviction {
  catalog::ExtentId extent;
  std::uint64_t generation = 0;
  memory::ReclaimCandidate candidate;
  double priority = 0;
};
struct PendingWeightEvictions {
  std::vector<PendingWeightEviction> selected;
  std::set<catalog::ExtentId> rejected;
};

// What the node holds of one configured model (M6 P1; runtime-serving.md
// "Registration and the swap"): each model carries its record, and only
// the server writes it, as each swap, recovery, failed activation or
// release of the working set moves the model. Several records are active
// when their placements fit together (M6 P4, co-resident placements).
struct ModelResidency {
  // Admitted to the node's co-resident set: an activation brought it in and
  // no swap has sent it out since. Its conversation state stays resident
  // (its idle state is in the reclaim order), its weight files stay open,
  // and its weights stay unless the reclaim order takes them as idle
  // weights (the catalog is the truth: its next activation pages in what
  // is missing).
  bool active = false;
  // A swap out (or a recovery, a failed check after a load, a failed undo,
  // a first load clearing the others, a release of the working set) wrote
  // its conversation state back: all of it is on disk until its next
  // activation restores it (Server::SpilledBytes counts it whole).
  bool written_back = false;
  // Memory pressure (D-055 as amended 2026-12-17): during this residency
  // the server reclaimed persistable state (spilled, wrote back or dropped
  // an idle conversation's state to make room), any active model's, as
  // memory is node-wide (Server::NotePersistableReclaim). Cleared when the
  // model becomes active and when it stops being so.
  bool pressure = false;
};

// A configured model on the node.
class Served {
  friend class Server;

 public:
  Served() = default;
  Served(const Served&) = delete;
  Served& operator=(const Served&) = delete;
  Served(Served&&) = delete;
  Served& operator=(Served&&) = delete;
  virtual ~Served() = default;

  const std::string& name() const { return name_; }
  virtual bool llm() const = 0;
  virtual engine::PagedModel& paged() = 0;
  // Whether paged() exists: an engine-backed adapter has no runner until
  // its Setup makes one (a start that failed before, or at, its Setup).
  virtual bool has_paged() const { return true; }
  virtual Status Setup() = 0;
  virtual std::uint64_t activations_needed() const = 0;
  virtual std::uint64_t pool_needed() const = 0;
  // What a chunk builds on the host before staging it (its inputs), at
  // most: the node's fixed memory beside what the catalog maps.
  virtual std::uint64_t host_input_bytes() const { return 0; }
  // What one step of the model holds of plans at once at most
  // (engine/plan_account.h): set apart beside the catalog's budget, as the host
  // inputs are, by the start's memory guard. Every plan and graph past it
  // is charged inside the budget and given back through the node's one
  // reclaim order (Server::Reclaim); a swap keeps them (D-090 as amended).
  virtual std::uint64_t plan_floor_bytes() const { return 0; }
  virtual std::uint64_t host_plan_floor_bytes() const { return plan_floor_bytes(); }
  virtual std::uint64_t device_plan_floor_bytes() const { return 0; }
  // Actual source-derived startup reservations, separate from live plan charges.
  virtual std::uint64_t startup_host_bytes() const { return 0; }
  // What its kept graphs took of the device's free memory at their
  // captures (the count's check, for the teardown's log).
  virtual std::uint64_t graph_measured_bytes() const { return 0; }
  // Bounded setup/registration coverage and physical-plan summary.
  virtual std::string plan_report() const { return {}; }
  // Optional debug records, once per successfully installed paid cache entry.
  // A disabled sink emits nothing. Cached details remain available on demand.
  // NOLINTNEXTLINE(performance-unnecessary-value-param)
  virtual void set_plan_report_sink(kernels::PlanRecordSink /*sink*/) {}
  // Told of every graph its runner records, with the host's memory before
  // it (RE-057); the serving log's.
  // NOLINTNEXTLINE(performance-unnecessary-value-param)
  virtual void set_recording_observer(engine::RecordingObserver /*observer*/) {}
  virtual void ReportPlans(const kernels::PlanRecordSink& /*sink*/) const {}
  // Why a model that batches concurrent requests serves this artifact one
  // at a time, for the start's log (empty: it batches as configured, or
  // never batches). A model is never refused only because its artifact
  // cannot batch.
  virtual std::string serial_reason() const { return {}; }
  // Its request slots and where their number came from, for the start's
  // log (empty: a model without them).
  virtual std::string slots_report() const { return {}; }
  // Its plans and graphs as candidates for the reclaim order (memory/
  // reclaim.h), `owner` its registration index, `running` if resident;
  // and one's reclaim: the bytes it freed (0: gone or held).
  virtual void ReclaimCandidates(std::uint32_t /*owner*/, bool /*running*/,
                                 std::vector<memory::ReclaimCandidate>& /*out*/) {}
  virtual std::uint64_t Reclaim(memory::ReclaimKind /*kind*/, std::uint64_t /*id*/) { return 0; }
  virtual Status Register() = 0;
  virtual Status Bind() = 0;
  virtual std::vector<catalog::ExtentId> weights() const = 0;
  // Separate drafter weight extents (M6 P5b4: weight_sets[1..], empty for
  // undrafted models or fused in-artifact MTP heads).
  virtual std::vector<catalog::ExtentId> drafter_weights() const { return {}; }
  virtual bool has_separate_drafter() const noexcept { return false; }
  virtual bool drafter_pending() const noexcept { return false; }
  virtual Status SetDrafterPending(bool /*pending*/) { return {}; }
  virtual Status CheckDrafterPlaces() { return {}; }
  virtual std::vector<catalog::ExtentId> state() const { return {}; }
  // Zeroed backing its clears kept outside the state: no contents, freed
  // with the model on a swap and the reclaim order's first victims.
  virtual std::vector<catalog::ExtentId> kept_state() const { return {}; }
  // A swap's incremental write-back: the state extents nothing wrote since
  // their spill files last held them (released without writing,
  // scheduler::EvictOptions::unchanged); and, after the swap's write-back,
  // whether it wrote the rest (`whole`) or failed.
  virtual std::vector<catalog::ExtentId> unchanged_state() const { return {}; }
  virtual void StateWrittenBack(bool /*whole*/) {}
  virtual bool HasRetainedState() const { return false; }
  virtual const catalog::Closure& everything() const = 0;
  // Closure required to activate/commit this model (omits deferred drafter
  // weights when drafter_pending() is true; otherwise identical to everything()).
  virtual const catalog::Closure& activation_closure() const { return everything(); }
  // Execution may protect fewer idle retained states than full swaps do.
  virtual const catalog::Closure& request_closure() const { return everything(); }
  virtual Status PrepareDefaultRequest() { return {}; }
  virtual std::uint64_t weight_read_bytes() const = 0;
  // After a full load: the checks of what the kernels index unchecked.
  virtual Status AfterLoad() { return {}; }
  // After a swap in: a model's own check of its places beyond the pins.
  virtual Status CheckPlaces() { return {}; }
  // Forgets every plan and graph: the next chunks plan (and capture) again,
  // as a model first used in the process would.
  virtual void DropPlans() {}
  // Post-bind startup prewarm: lowers and optionally pre-captures canonical
  // hot shapes within the model's plan floor so fresh starts run warm.
  // `stop`, when given, ends it between items (`stopped` says so; a later
  // call resumes where it stopped): the deferred prewarm (M6 P5).
  virtual Status Prewarm(const std::function<bool()>& stop = {}, bool* stopped = nullptr) {
    (void)stop;
    if (stopped != nullptr) *stopped = false;
    return {};
  }
  // D-102's hang recovery, rung 2 (Server::RecoverModel): after its stream
  // was fenced and with no request open on it, the model made usable again
  // in place (an LLM's runner recovered, the conversations whose state it
  // discarded forgotten). By default its plans and graphs are dropped.
  virtual Status RecoverInPlace() {
    DropPlans();
    return {};
  }
  // Releases cached non-conversation KV state (e.g. LlmDecisionModel's
  // shared-state LRU cache) on eviction or deactivation. Embedding KV is
  // disposable and also released at every wave boundary. When clear_slots is
  // true, live runner slots are cleared before eviction.
  virtual void ReleaseCachedState(bool clear_slots) { (void)clear_slots; }
  virtual double plan_seconds() const { return 0; }
  // What a model reads on demand during its chunks (Qwen3.8's n-gram rows).
  virtual double demand_seconds() const { return 0; }
  virtual std::uint64_t demand_bytes() const { return 0; }
  virtual GraphCounts graphs() const { return {}; }
  // Bound tensors outside cataloged extents of their class (BP-A1), or "".
  virtual std::string violations() const { return {}; }
  // The model's own counters, a JSON object.
  virtual std::string extra() const { return "{}"; }
  // Experimental allocation diagnostics, read after successful Setup and
  // before node.Start. Empty for runners without detailed diagnostics.
  virtual std::string allocation_report() const { return {}; }
  // Its settings as registration resolved them (D-103), each with its
  // source; the reasoning markers once Setup read the vocabulary.
  const ModelSettings& settings() const { return settings_; }
  // Recorded at a completed request boundary, never at prefetch/load alone.
  void RecordWeightsUsed(std::uint64_t tick) {
    if (tick > weight_tick_) {
      weight_tick_ = tick;
      weight_use_ = memory::StampUse();
    }
  }
  const memory::ReclaimStamp& weight_use() const { return weight_use_; }
  std::uint64_t weight_tick() const { return weight_tick_; }
  const ModelResidency& residency() const { return residency_; }

 protected:
  std::string name_;
  ModelSettings settings_;
  memory::ReclaimStamp weight_use_;
  std::uint64_t weight_tick_ = 0;

 private:
  ModelResidency residency_;  // the server's alone to write
};

// A generation's result.
struct Generation {
  std::vector<std::int32_t> tokens;        // generated, the first from the prefill
  std::vector<std::vector<float>> logits;  // each token's row, when asked for
  bool stopped = false;                    // ended at a stop token
  bool cancelled = false;                  // ended by GenerateOptions::on_tokens
  std::uint64_t drafted = 0;
  std::uint64_t accepted = 0;
  std::uint64_t steps = 0;       // decode steps (verifies, when speculating)
  Clock::time_point first_step;  // when the first decode step ended
  double decode_seconds = 0;     // the tokens after the first
};

// The swap table's continuation check: the prefill's `last` row and
// `steps` rows of each generation, every one `width` finite logits, where
// `width` is the model's logit width (Llm::logit_width), not its
// tokenizer's size.
bool CompleteContinuationRows(std::span<const float> last, const Generation& reference,
                              const Generation& continued, std::size_t steps, std::size_t width);

struct GenerateOptions {
  std::uint32_t max_tokens = 256;
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const std::int32_t> extra_stops = {};  // route-only controls; borrowed through Finish
  bool stop = true;                                // end at the model's stop tokens
  bool keep_logits = false;                        // every token's logits in Generation::logits
  // Seeded sampling (execution/sampling.h), keyed by the seed and each
  // token's position in the conversation; absent, or temperature 0, is
  // greedy. Speculation then verifies drafts by speculative sampling
  // (VerifyDraft), so the tokens are distributed as plain sampling's.
  std::optional<execution::SamplingParams> sampling;
  std::uint64_t seed = 0;
  std::shared_ptr<chat::ToolSampling> tool_sampling = nullptr;
  const execution::SamplingModifiers* modifiers = nullptr;  // paid request owner
  std::shared_ptr<GrammarConstraint> grammar_constraint = nullptr;
  // Called with each step's new tokens (the first call with the token from
  // the prefill's logits), a stop token left out; returning false ends
  // the generation after that step, the state holding what it accepted.
  std::function<bool(std::span<const std::int32_t>)> on_tokens;
  // Once per unit that committed tokens (the first token, each step or
  // verify), stop tokens included and before on_tokens hears of them:
  // `/metrics`' time to first token and inter-token latency (D-044).
  std::function<void()> on_unit = nullptr;
  // Called at a completed boundary before sampling/dispatch, with the next
  // unit's conservative token bound (one for the initial token). It may grow
  // paid output capacity here. False cancels without running that unit.
  std::function<bool(std::uint32_t)> prepare_output = nullptr;
  // One natural target row per generated token, including a stop token.
  // False cancels after this completed step. Rows are borrowed only during
  // the call and never accumulated unless keep_logits was also requested.
  std::function<bool(std::int32_t, std::span<const float>)> on_logits = nullptr;
  // With on_logits: a generated token's scores as execution::ScoreToken
  // gives them for `score_top` top scores (at most execution::kSampleTopMost),
  // when its plain step or device-sampled verify scores the row on the device
  // (T6a-3; the device sampler's record): on_logits gets the rows the host
  // scores instead.
  std::function<bool(std::int32_t, const execution::TokenScores&)> on_scores = nullptr;
  std::uint32_t score_top = 0;
  // A scoring diagnostic (teacher forcing): the generation's first tokens
  // are these, in order, in place of the model's choices, so a decode's
  // rows (keep_logits) score a known continuation; ordinary steps only (no
  // tool sampling or drafts). Borrowed through Finish.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const std::int32_t> teacher = {};
  // Optional authenticated principal scope for cross-conversation history
  // isolation (D-014, D-031, D-097). Unset keeps the branch's current scope;
  // empty string means local/unauthenticated shared pool (D-019).
  std::optional<std::string> principal_scope = std::nullopt;
};

// Llm::RenderChat's bounds and why it failed (D-102).
struct ChatRenderOptions {
  std::size_t max_tokens = std::numeric_limits<std::size_t>::max();  // the context's
  const std::function<bool()>* cancelled = nullptr;                  // the request's end
  // When given, the tokenization's working set (Tokenizer::WorkingBytes
  // and the tokens) is charged to it while it runs; when it does not fit,
  // kMemory, with the actual bytes it needed in *memory_needed.
  RequestMemory* memory = nullptr;
  std::uint64_t* memory_needed = nullptr;
  bool* reasoning = nullptr;  // only the renderer-owned generation suffix
  // The generation suffix neither opens nor closes the template's reasoning:
  // the model may open it itself (its tool format's reasoning_begin).
  bool* may_reason = nullptr;
  std::uint32_t* prefix_boundary = nullptr;
  // A vision model's images (Conversation::media): each image's first row
  // in the rendered tokens, in conversation order.
  std::vector<std::uint32_t>* media = nullptr;
  std::string* rendered_prompt = nullptr;  // /tokenize, before tokenization normalization
};
enum class ChatRenderFailure : std::uint8_t { kOther, kTooLong, kCancelled, kMemory };

// What rendering a conversation may take (Llm::RenderChargeFor, D-102).
struct RenderCharge {
  std::uint64_t output = 0;  // the rendering's bytes (Conversation::max_render_bytes)
  std::uint64_t live = 0;    // an interpreted rendering's values (Conversation::max_live_bytes)
  std::uint64_t bytes = 0;   // what its request is charged while it renders
};

// The concrete LLM pipeline: conversation sessions and their shared runner.
// Served is the LLM/image boundary; branch work and state use direct calls.
//
// Thread-safety contract:
// - Post-`Setup()` read-only metadata and rendering helpers (`tokenizer()`,
//   `usable_context()`, `render_bytes()`, `RenderChat()`, `RenderChargeFor()`,
//   `Defaults()`, `tool_format()`, `name()`) read only immutable post-setup
//   members (`tokenizer_`, `template_`, `usable_context_`, `render_bytes_`,
//   `defaults_`, `name_`) and may be called concurrently from the HTTP/parse
//   worker thread (`NodeBackend::CountTokens`, `PrepareChat`) while the driver
//   thread mutates branch, slot, or execution state.
// - All branch, slot, checkpoint, prefix-table, and runner execution methods
//   are owned exclusively by the serialized driver thread.
//
// One subclass only: D-129's vision LLM (runtime/engine_vision.h), the LLM
// with its typed encoder stage on the same stream, served as this model.
// The error BeginMediaPrompt gives when the host budget cannot hold a media
// prompt's injected-row metadata: a capacity refusal (503), never a fault.
inline constexpr std::string_view kMediaMetadataRefusal =
    "the host budget cannot hold the prompt's media rows' metadata";

class Llm : public Served {
  friend struct LlmTestAccess;

 private:
  struct TurnCheckpoint {
    TurnBoundary boundary;
    engine::CheckpointFile file;
    std::vector<engine::LiveState::Range> footprint;
    std::uint32_t cursor = 0;
    execution::DraftSchedule decoding;
    // The kept layout ID (D-105) of the state it holds: the process's own
    // (KeptLayout) for one it saved, its kept record's for one adopted.
    std::string layout;
    // The drafter taps' bookkeeping beside the state it saved (the taps'
    // cells are state it holds: model::CheckpointWrites keeps a per-row
    // tap whole), put back by its restore, so the next draft catches up
    // from the same features as at the capture. None for one adopted from a
    // kept record (its next draft starts without them, as before).
    engine::SlotTapRows taps;
  };

  struct SharedPrefixCheckpoint {
    std::uint64_t handle = 0;
    PrefixEndpointKey key;
    MemoryCharge tokens_charge;
    std::vector<std::int32_t> tokens;
    engine::CheckpointFile file;
    std::vector<engine::LiveState::Range> footprint;
    std::uint32_t cursor = 0;
    std::string layout;
    engine::SlotTapRows taps;
    Clock::time_point created;
    Clock::time_point last_used;
    std::uint64_t reuses = 0;
    std::size_t active_transfers = 0;
  };

 public:
  class PromptSession;
  class GenerationSession;
  // An encoder's rows for a prompt (slice I3; docs/engine.md, "Injected
  // rows"): prompt rows [first, first + rows) take `values`
  // (F32 [embedding width, rows], row-major by row; the encoder's output,
  // borrowed unchanged until the prompt session finishes) in place of their token
  // embeddings; or, with `device` (values empty), the same rows in the
  // encoder stage's device port (its `owner`'s reserved memory,
  // `device_bytes` from `device`; engine/injected_rows.h), copied on the
  // device inside each chunk's job. `digest` is the caller's
  // contract for everything the rows depend on: the media's bytes, the
  // encoder's identity (its artifact), its preprocessing (resize,
  // normalization, the grid) and `bidirectional`. The branch's history
  // holds a key of it for each of the rows (MediaKey), so a prefix is
  // reused only over the same digest at the same positions; two encodings
  // under one digest would alias. With `bidirectional`, the rows see one
  // another (an image's: llama.cpp's non-causal image ubatch, transformers'
  // token-type mask); no prefill chunk splits them. `grid_w` x `grid_h`
  // (raster, w fastest; their product `rows`) is the rows' merged grid, which
  // a model rotating by multi-section positions (M-RoPE) places them by
  // (engine/injected_rows.h RotaryGrid); 0 states none, which such a model
  // refuses and every other ignores.
  struct PromptMedia {
    std::uint32_t first = 0, rows = 0;
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::span<const float> values{};
    base::Sha256Digest digest{};
    bool bidirectional = true;
    std::uint64_t device = 0, device_bytes = 0;
    int owner = 0;
    std::uint32_t grid_w = 0, grid_h = 0;
    // True for 1-D sequential media spans (e.g. audio, speaker/prompt embeddings)
    // that intentionally carry no 2-D rotary grid on M-RoPE targets.
    bool sequential = false;
  };
  // The history's key of row `row` of a media span of `rows` rows under
  // `digest` (a negative ID no token has; MediaKeyRegistry: the span's
  // first-row key belongs to its full identity, digest and rows, alone, so a
  // reuse never ends inside a span). MediaKeysOf fills a span's keys at once.
  static std::int32_t MediaKey(const base::Sha256Digest& digest, std::uint32_t rows,
                               std::uint32_t row);
  static void MediaKeysOf(const base::Sha256Digest& digest, std::span<std::int32_t> out);
  // Host conversation ownership over this model's immutable metadata. Only
  // this model constructs branches; each names one of its native state slots.
  // A branch never registers or owns another model.
  class Branch {
   public:
    Branch(const Branch&) = delete;
    Branch& operator=(const Branch&) = delete;
    Branch(Branch&&) = delete;
    Branch& operator=(Branch&&) = delete;
    ~Branch();

    void SetPrediction(const std::shared_ptr<const std::vector<std::int32_t>>& tokens,
                       std::size_t prompt) {
      prediction_ = tokens;
      prediction_start_ = prompt;
    }
    const Llm& model() const { return model_; }
    const std::vector<std::int32_t>& history() const { return history_; }
    bool HasRetainedState() const { return !history_.empty(); }
    // A paused in-flight request keeps its exact branch through a swap.
    // This protects logical state and its spill files, not GPU residency.
    // The last continuation can be released by an I/O-side queue refusal.
    void HoldContinuation() { continuations_.fetch_add(1, std::memory_order_relaxed); }
    void ReleaseContinuation() { continuations_.fetch_sub(1, std::memory_order_relaxed); }
    bool HeldByContinuation() const { return continuations_.load(std::memory_order_relaxed) != 0; }
    // R5b2b: whether an admission's entry offer waits for its prompt session.
    bool entry_offered() const { return entry_offer_.has_value(); }
    Status Clear();
    // Clears an idle branch's retained state (its finished conversation's
    // reuse cache) while it is outside the selected cohort.
    Status ReleaseIdleState();
    // Drops its state because its write-back was refused (the spill write
    // budget or its value gate, D-055): its entries end with the miss
    // reason `write budget`. A paused request's too: its continuation
    // keeps every token and input (ChatResume), so it prefills them again
    // when it resumes.
    Status DropUnwritten();
    // Whether its state is spilled (Llm::SpillIdle): resident again only
    // once its next prompt's first unit restores it.
    bool spilled() const;
    // Its own state's spills and restores so far (Llm::Spill,
    // Llm::RestoreSpilled): a request's paging (M6 S2) is what they grew by
    // across a unit.
    struct Paged {
      std::uint64_t spilled_bytes = 0;
      double spill_seconds = 0;
      std::uint64_t restored_bytes = 0;
      double restore_seconds = 0;
    };
    const Paged& paged() const { return paged_; }
    void Forget();
    Status Prefill(std::span<const std::int32_t> tokens, std::vector<float>& last,
                   const PrefillGoOn& go_on = {}, PrefillRun* run = nullptr);
    Status ScorePrompt(std::span<const std::int32_t> tokens, std::vector<float>& last,
                       const std::function<bool(std::int32_t, std::span<const float>)>& on_row,
                       const PrefillGoOn& go_on = {}, PrefillRun* run = nullptr);
    Status PreparePrompt(std::span<const std::int32_t> tokens, std::uint32_t stable_boundary,
                         std::vector<float>& last, std::uint32_t& reused,
                         const PrefillGoOn& go_on = {}, PrefillRun* run = nullptr,
                         bool fresh = false, bool resume = false,
                         std::uint32_t prefix_boundary = 0);
    // Host-only admission. The session owns the supplied prompt and performs
    // reuse, chunks and checkpointing only through declared completed units.
    // With `resume`, `tokens` may equal the history exactly (a generation
    // set aside for its peers, its state spilled): the session then only
    // restores the state and completes with no logits (ResumeGeneration
    // needs none).
    std::expected<std::unique_ptr<PromptSession>, std::string> BeginPrompt(
        std::span<const std::int32_t> tokens, std::uint32_t stable_boundary = 0, bool fresh = false,
        bool resume = false, std::uint32_t prefix_boundary = 0) &;
    // A prompt whose rows read the caller's side row IDs (a model whose
    // token stage takes them, engine::ModelRunner::SideRowsAreCallers:
    // Qwen3-TTS's talker, embedding.sum): `side` holds each of the tokens'
    // rows' IDs together, in row order (a whole multiple of the tokens,
    // exactly the stage's heads a row, which the first step checks). The
    // tokens are the history's (a talker's first codebook) and identify no
    // prefix, so the prompt runs fresh from an empty history and reuses
    // nothing; with `on_row` it scores as BeginScoringPrompt does (teacher
    // forcing). Such a model refuses every other prompt.
    std::expected<std::unique_ptr<PromptSession>, std::string> BeginSidePrompt(
        std::span<const std::int32_t> tokens, std::span<const std::int32_t> side,
        std::function<bool(std::int32_t, std::span<const float>)> on_row = {}) &;
    // A side step (slice P6a-2f: a speech talker's generation, one frame a
    // step): `tokens` rows with their side IDs (`side`, as BeginSidePrompt
    // takes them) appended to this branch's history, which only its own side
    // prompts and steps built (such a model takes no other prompt); an empty
    // history is refused; `start` begins a fresh one (the talker's prompt:
    // the branch's history cleared). Its last chunk runs the
    // head and the final norm alike: the session's last() is its last row's
    // logits and `port` (the consumer's device memory) holds that row's
    // final-norm row (F32 [width]) once it completed. Nothing else is
    // reused: the live history alone, restored when it was spilled
    // (a preempted step resumes); a history no longer usable (cleared,
    // failed, expired) is refused, never rebuilt from its tokens, whose
    // side IDs the branch does not keep. Joins other side steps only.
    std::expected<std::unique_ptr<PromptSession>, std::string> BeginSideStep(
        std::span<const std::int32_t> tokens, std::span<const std::int32_t> side,
        engine::HiddenPort port, bool start, std::span<const PromptMedia> media = {}) &;
    // Literal teacher forcing in resource-admitted batches, as ScorePrompt.
    // A new scorer clears history; a resumed scorer restores its completed
    // prefix and first publishes any undelivered retired rows. The first supplied token has
    // no preceding row and remains the caller's responsibility.
    std::expected<std::unique_ptr<PromptSession>, std::string> BeginScoringPrompt(
        std::span<const std::int32_t> tokens,
        std::function<bool(std::int32_t, std::span<const float>)> on_row, bool resume = false) &;
    // A hidden prompt (slice I2; engine/prefill.h PromptWork::hidden): a
    // prefill-only program from an empty history whose chunks publish the
    // final norm's rows, F32 [width, rows] packed in prompt order, into
    // `port` (the consumer's resident device memory, its owner's) inside
    // each chunk's job: every row without `select`, else exactly the
    // selected prompt rows (sorted, disjoint, nonempty spans). The port holds
    // the rows once the session completed without error. It joins
    // RunPromptWave with other hidden sessions only, generates nothing, and
    // leaves state the caller discards (Branch::Clear) after Finish.
    // With `media` (slice P1c: a decision record's images), its injected
    // rows as BeginMediaPrompt takes them, from an empty history; the model
    // must have been set up for both (hidden and injected prompt shapes).
    // With `side`, its rows' side IDs as BeginSidePrompt takes them (a
    // model whose token stage reads them; no media then).
    std::expected<std::unique_ptr<PromptSession>, std::string> BeginHiddenPrompt(
        std::span<const std::int32_t> tokens, std::span<const engine::RowSpan> select,
        engine::HiddenPort port, std::span<const PromptMedia> media = {},
        std::span<const std::int32_t> side = {}) &;
    // A prompt with injected media rows (PromptMedia, sorted and disjoint
    // within the tokens; the tokens at its rows are placeholders, any row of
    // the token table), otherwise as BeginPrompt: reuse of the history up to
    // the same media (its keys), chunks that never split a bidirectional
    // span, joined prompt waves with plain prompts. Refused on a model that
    // speculates (its drafters read the tokens), one whose steps read the
    // tokens otherwise (side inputs: BuildStep's refusal), or a span wider
    // than the model's prefill chunk or crossed by a turn boundary.
    std::expected<std::unique_ptr<PromptSession>, std::string> BeginMediaPrompt(
        std::span<const std::int32_t> tokens, std::span<const PromptMedia> media,
        std::uint32_t stable_boundary = 0, bool fresh = false, std::uint32_t prefix_boundary = 0) &;
    // Release identity of the last retaining turn published from this branch
    // (tracks branch-level spills that have no RetentionIndex entry, e.g.
    // when retained_state_gib = 0).
    struct BranchRelease {
      std::string scope;
      std::optional<Affinity> affinity;
      std::uint64_t lineage = 0;  // 0: unset
    };
    const std::optional<BranchRelease>& release() const { return release_; }
    void set_release(BranchRelease r) { release_ = std::move(r); }
    void clear_release() { release_.reset(); }
    std::uint64_t store_entry() const { return store_entry_; }
    bool store_entry_clean() const { return store_entry_clean_; }
    bool store_entry_evicted() const { return store_entry_evicted_; }
    std::size_t turn_checkpoints() const { return turn_checkpoints_.size(); }
    // Retained padded files plus the disk capacity reserved by a capture
    // under way (not a residency lease); held until publication or failure.
    std::uint64_t turn_checkpoint_bytes() const;
    std::expected<std::unique_ptr<GenerationSession>, std::string> BeginGeneration(
        const std::vector<float>& last, const GenerateOptions& options, Generation& out) &;
    std::expected<std::unique_ptr<GenerationSession>, std::string> BeginGeneration(
        const std::vector<float>& last, const GenerateOptions&& options,
        Generation& out) & = delete;
    // Continues a generation `out` whose anchor (its last token, generated
    // and reported but not yet in the state) follows exactly this branch's
    // history: after a preemption spilled the state and a prompt session
    // restored it (or discarded it and rebuilt it by prefill from the history
    // the preempted session published). Nothing is chosen or reported again;
    // `last` is not read (empty after a restore).
    std::expected<std::unique_ptr<GenerationSession>, std::string> ResumeGeneration(
        const std::vector<float>& last, const GenerateOptions& options, Generation& out) &;
    std::expected<std::unique_ptr<GenerationSession>, std::string> ResumeGeneration(
        const std::vector<float>& last, const GenerateOptions&& options,
        Generation& out) & = delete;
    Status Generate(const std::vector<float>& last, const GenerateOptions& options,
                    Generation& out);
    std::uint64_t state_snapshot_bytes() const;
    Status SaveState(void* host);
    Status RestoreState(void* host);
    std::expected<StateSnapshot, std::string> CaptureState(SnapshotStore& store);
    Status RestoreState(SnapshotStore& store, const StateSnapshot& snapshot);
    void InvalidateStateSnapshot();
    // Whether the last serial Prefill, ScorePrompt, PreparePrompt or
    // Generate of this branch ended on a capacity refusal (Llm::
    // set_capacity_reclaim): the state usable at its completed prefix.
    bool capacity_refused() const { return capacity_refused_; }
    std::uint64_t sampling_scratch_bytes() const {
      return ((scratch_.capacity() + draft_scratch_.capacity() + draft_kept_q_scratch_.capacity()) *
              sizeof(execution::SamplingCandidate)) +
             (draft_logits_scratch_.capacity() * sizeof(float));
    }
    std::uint64_t conv_id() const noexcept { return conv_id_; }
    const std::string& principal_scope() const noexcept { return principal_scope_; }
    void set_principal_scope(std::string scope);

   private:
    friend class Llm;
    friend class PromptSession;
    friend class GenerationSession;
    friend struct LlmTestAccess;
    explicit Branch(Llm& model, std::uint32_t slot = 0)
        : model_(model), slot_(slot), conv_id_(Llm::NextCrossHistoryConvId()) {}

    Llm& model_;
    const std::uint32_t slot_;
    std::uint64_t conv_id_ = 0;
    std::size_t cross_published_len_ = 0;
    std::string principal_scope_;
    MemoryCharge history_charge_;
    std::vector<std::int32_t> history_;
    // A drafterless model's whole-context history-copy index over its
    // conversation (HDraft-b): rebuilt from the history, never carried in a
    // spill, checkpoint or kept record; dropped wherever the history is
    // released or replaced (Llm::DropHistoryIndex), and charged to the token
    // pool beside the history.
    std::weak_ptr<const std::vector<std::int32_t>> prediction_;
    std::size_t prediction_start_ = 0;
    execution::HistoryIndex history_index_;
    MemoryCharge history_index_charge_;
    // A possibly run failed step invalidates this branch until native clear.
    bool needs_clear_ = false;
    // What the last ReusePrompt kept (logged once per prompt): its live
    // history, a turn checkpoint, a shared-prefix checkpoint, a peer's live
    // pages, or nothing.
    std::string_view last_reuse_ = "nothing";
    // R5b2b: a retained entry the request's admission found (OfferEntry),
    // taken off the branch by the next prompt begun on it (the admitted
    // request's own, begun right after it, refused or not) and consumed by
    // its session's ReusePrompt:
    // a fork from it where nothing closer to the prompt is reused.
    struct EntryOffer {
      StateHandle claim = 0;
      std::size_t reuse = 0;      // positions the fork takes (< the prompt)
      std::size_t sealed = 0;     // the entry's own count (its claim's rows)
      base::Xxh3Digest prefix{};  // of the prompt's first `reuse` tokens
      // R5b2c: the entry's state is on the entry spill store (its entry
      // there; `claim` 0): restored into the branch, not forked.
      std::uint64_t spilled = 0;
      // R5b6: per-stage sealed counts for multi-stage entries (empty for
      // single-stage entries).
      std::vector<std::uint32_t> stage_counts;
    };
    std::optional<EntryOffer> entry_offer_;
    // R5b6: a shared-prefix entry this admission may publish over blocks
    // (RetentionIndex::PublishPrefix) at the prompt's prefix boundary instead
    // of a host-file checkpoint.
    struct PrefixEntry {
      std::uint64_t request_id = 0;
      std::size_t min_tokens = 0;
    };
    std::optional<PrefixEntry> prefix_entry_;
    // BP-19: a scoped in-VRAM continuation snapshot at stable_boundary_ (never
    // global kPrefix, D-055) for SWA/GDN warm-slot divergence.
    std::optional<PrefixEntry> scoped_snapshot_;
    // R5b3: the request publishes an entry, so a snapshot contract's state
    // is snapshotted at its input's end: the room (the retained-state cap
    // the entry must fit; 0: none) its turn's next fresh generation takes
    // off the branch (WantEntrySnapshot) ...
    std::uint64_t entry_snapshot_room_ = 0;
    // ... the capture that generation owes, once its first token is out
    // and before its first decode step changes the state (or at its
    // retirement, a turn that never steps) ...
    std::uint64_t entry_snapshot_pending_ = 0;
    // ... and the snapshot (SlotLifecycle::SnapshotEntry): its claim over
    // the state at `position` (the prompt's first `position` tokens hash to
    // `prefix`), until the request's retirement publishes it or drops it.
    struct EntrySnapshot {
      StateHandle claim = 0;
      std::size_t position = 0;
      base::Xxh3Digest prefix{};
      std::vector<std::uint32_t> stage_counts;  // R5b6: multi-stage settled counts
    };
    std::optional<EntrySnapshot> entry_snapshot_;
    // BP-19: unpublished scoped snapshot captured at stable_boundary_ during
    // prefill, held until RetireRetention publishes it (or DropEntrySnapshot /
    // DropHeldEntrySnapshots releases its claim on cancel, preempt, yield,
    // close, or capacity pressure).
    std::optional<EntrySnapshot> scoped_entry_snapshot_;
    // R5b2f3: branch conversation spill on the entry spill store (0: none).
    std::uint64_t store_entry_ = 0;
    bool store_entry_clean_ = false;
    bool store_entry_evicted_ = false;
    std::optional<BranchRelease> release_;
    Paged paged_;
    // A capability never owns this issuer. Expiry rejects before payload reads.
    std::shared_ptr<const std::byte> snapshot_issuer_ = std::make_shared<const std::byte>();
    ScoreRows score_rows_;
    ScoreRows saved_score_rows_;
    MemoryCharge saved_history_charge_;
    std::vector<std::int32_t> saved_history_;
    std::uint32_t saved_cursor_ = 0;
    engine::SlotTapRows saved_taps_;  // the drafter taps beside the saved state
    std::vector<engine::LiveState::Range> saved_ranges_;
    bool saved_valid_ = false;
    std::optional<execution::SamplingParams> sampling_;
    chat::ToolSampling* tool_sampling_ = nullptr;  // active session's paid request owner
    const execution::SamplingModifiers* modifiers_ = nullptr;
    bool HostOnly() const { return grammar_constraint_ || modifiers_; }
    GrammarConstraint* grammar_constraint_ = nullptr;  // active session's grammar matcher
    std::vector<float> constrained_logits_;
    std::vector<std::int32_t> lazy_ids_;  // the tokens a lazy top-k choice compacted
    std::uint64_t seed_ = 0;

    std::vector<execution::SamplingCandidate> scratch_;
    std::vector<execution::SamplingCandidate> draft_scratch_;
    std::vector<execution::SamplingCandidate> draft_kept_q_scratch_;
    std::vector<float> draft_logits_scratch_;
    std::vector<TurnCheckpoint> turn_checkpoints_;
    std::uint64_t checkpoint_capture_bytes_ = 0;
    // When its history was last extended or reused, with the reclaim
    // order's inflation value then (memory::ReclaimInflation): its
    // retention's clock and its priority in the order.
    struct UseStamp {
      Clock::time_point at = Clock::now();
      memory::ReclaimStamp reclaim = memory::StampUse();
      UseStamp& operator=(Clock::time_point when) {
        at = when;
        reclaim = memory::StampUse();
        return *this;
      }
    };
    UseStamp history_used_;
    bool generation_active_ = false;
    bool funding_history_ = false;
    std::atomic<std::uint32_t> continuations_{0};
    bool capacity_refused_ = false;
    const PromptSession* prompt_session_ = nullptr;
    // The rotary map of its latest prompt (a media prompt's grids, M-RoPE;
    // engine/injected_rows.h), which its steps take (SegmentWork::rotary):
    // every prompt sets it, from the whole prompt, so it covers whatever
    // prefix the prompt reused. Host metadata, paid (rotary_payment_).
    std::vector<engine::RotaryGrid> rotary_;
    engine::HostPayment rotary_payment_;
    void ReleaseRotary() {
      rotary_ = {};
      rotary_payment_ = {};
    }
    const GenerationSession* generation_session_ = nullptr;
    execution::DraftSchedule decoding_{1};
    execution::DraftSchedule saved_decoding_{1};
  };

  engine::PagedModel& paged() override;
  bool has_paged() const override { return static_cast<bool>(runner_); }
  Status Setup() override;
  Status Register() override;
  Status Bind() override;
  std::uint64_t activations_needed() const override;
  std::uint64_t pool_needed() const override;
  std::uint64_t host_input_bytes() const override;
  std::uint64_t plan_floor_bytes() const override;
  std::uint64_t host_plan_floor_bytes() const override;
  std::uint64_t device_plan_floor_bytes() const override;
  std::string plan_report() const override;
  void set_plan_report_sink(kernels::PlanRecordSink sink) override;
  void set_recording_observer(engine::RecordingObserver observer) override;
  void ReportPlans(const kernels::PlanRecordSink& sink) const override;
  std::uint64_t startup_host_bytes() const override;
  std::string slots_report() const override;
  void ReclaimCandidates(std::uint32_t owner, bool running,
                         std::vector<memory::ReclaimCandidate>& out) override;
  std::uint64_t Reclaim(memory::ReclaimKind kind, std::uint64_t id) override;
  std::vector<catalog::ExtentId> weights() const override;
  std::vector<catalog::ExtentId> kept_state() const override;
  std::vector<catalog::ExtentId> unchanged_state() const override;
  void StateWrittenBack(bool whole) override;
  bool HasRetainedState() const override { return AnyBranchHasRetainedState(); }
  std::vector<catalog::ExtentId> drafter_weights() const override;
  bool has_separate_drafter() const noexcept override;
  bool drafter_pending() const noexcept override { return drafter_pending_; }
  Status SetDrafterPending(bool pending) override;
  Status CheckDrafterPlaces() override;
  Status ClearDrafterDeferred();
  const catalog::Closure& everything() const override;
  const catalog::Closure& activation_closure() const override;
  const catalog::Closure& request_closure() const override;
  Status PrepareDefaultRequest() override;
  std::uint64_t weight_read_bytes() const override;
  Status CheckPlaces() override;
  void set_layer_swap(engine::LayerSwapContext* ctx) noexcept;
  std::span<const engine::PagedWeights* const> weight_sets() const noexcept;
  void DropPlans() override;
  Status PrewarmPaired(const std::function<bool()>& stop);
  Status Prewarm(const std::function<bool()>& stop = {}, bool* stopped = nullptr) override;
  // D-102's rung 2: the lifecycle's recovery (its untouched spilled slots
  // kept, the rest discarded, their records removed first), the discarded
  // conversations forgotten, every plan dropped.
  Status RecoverInPlace() override;
  GraphCounts graphs() const override;
  std::string violations() const override;
  std::string extra() const override;
  std::string WaveFormsJson() const;  // extra()'s "waves"

  Llm(engine::PagedNode& node, const config::ModelEntry& entry, const ModelSettings& settings,
      const config::RuntimeRoles& roles, int index, LlmBuild build, StartupReaderLoan reader = {});
  Llm(const Llm&) = delete;
  Llm& operator=(const Llm&) = delete;
  Llm(Llm&&) = delete;
  Llm& operator=(Llm&&) = delete;
  ~Llm() override;

  // Attach before any history allocation; the pool outlives this model.
  void SetTokenMemory(RequestMemory& memory);
  std::uint64_t token_history_bytes() const;
  std::uint64_t IdleHistoryBytes(const Branch& branch) const;
  bool HistoryReclaimable(const Branch& branch) const;
  Branch& default_branch() & { return default_branch_; }
  const Branch& default_branch() const& { return default_branch_; }
  // Each branch names a native request slot (engine/request_cohort.h kMaxRequestSlots).
  static constexpr std::size_t kMaxBranches = 16;
  std::size_t branches() const { return branch_count_; }
  // A stable model-owned wrapper. Looking it up performs no native work.
  std::expected<Branch*, std::string> branch(std::size_t index) &;
  // Between completed native units. The slot lifecycle protects the
  // complete selected set; selecting performs no model registration.
  Status SelectBranches(std::span<Branch* const> active);
  // Serial state capacity (docs/runtime-serving.md#state-capacity-in-a-
  // cohort). A serial Prefill, ScorePrompt, PreparePrompt or Generate of a
  // branch whose prefill chunk or decode step only the state's capacity
  // refused (StateRefusedFor: before dispatch, the state usable as it was)
  // asks `reclaim` to free capacity and runs the same unit again while it
  // returns true (at most kMaxBranches times a unit). A refusal it cannot
  // relieve ends the call with the refusal, the state holding its completed
  // prefix, and Branch::capacity_refused() true. Every other failure ends it
  // as before. Called on the driver thread between completed units, with
  // the refused branch's session still open; empty clears it.
  using CapacityReclaim = std::function<bool(const Branch& refused)>;
  void set_capacity_reclaim(CapacityReclaim reclaim) { capacity_reclaim_ = std::move(reclaim); }
  // Room for a serial unit's work that is not state (a scoring batch's head
  // rows, D3a-j): asked for `bytes`, the measured shortfall, it spills idle
  // conversations for all of it or for nothing (Server::RelieveRoom;
  // docs/runtime-serving.md "The reclaim order") and returns what it made
  // available. A scoring batch asks it before it would shrink, so its rows
  // (and their arithmetic) do not depend on what idle conversations retain
  // while spilling them covers the shortfall; otherwise it shrinks.
  // Same thread and lifetime rules as CapacityReclaim; empty clears it.
  using RoomReclaim = std::function<std::uint64_t(std::uint64_t bytes)>;
  void set_room_reclaim(RoomReclaim reclaim) { room_reclaim_ = std::move(reclaim); }
  // Spill, not clear (docs/runtime-serving.md#state-capacity-in-a-cohort):
  // an idle branch's state (no session open, not leased by a request)
  // written to its slot's spill file and its backing released, between
  // completed units; its history kept, so its next turn restores the state
  // exactly and continues it (the prompt's first unit). A branch whose
  // state cannot be spilled (unknown contents) is cleared instead.
  // `try_store` (R5b2f): it first tries the entry store (SpillOntoStore);
  // a caller that already asked it and was refused passes false, so the
  // fallback is its slot's file alone (never a second store write, nor
  // its charge, nor its copies again). `may_delete` (R5b2f2): false when
  // the caller (cohort room) must not delete other spilled state or
  // checkpoints to make room in S_spill.
  Status SpillIdle(Branch& branch, bool try_store = true, bool may_delete = true);
  // Whether SpillIdle would spill the branch's state exactly (idle, known
  // contents, resident and not spilled yet), never clear it.
  bool SpillsIdle(const Branch& branch) const;
  // The same for a cohort member set aside for its peers (its sessions
  // ended at a completed unit, its state still leased): it leaves the
  // request's lease, and begins again from its restored state.
  Status SpillSetAside(Branch& branch);
  // M6 R5b2f: an idle conversation whose whole state is the retained
  // entry resting on it at its full length (MovesOntoStore) goes onto the
  // entry store instead of its slot's spill file: the entry is spilled
  // there (its blocks keyed, so one another entry or fork already put on
  // the store is written no more), then the branch's state is dropped
  // (its other entries, prefixes of it, end: a partial restore serves
  // them) and its next turn restores from the store through the entry
  // (Branch::EntryOffer). True if it went; false (nothing changed: the
  // store refused it, or it is not such a conversation) leaves the
  // caller's spill to its slot's file. SpillIdle tries it first; the
  // callers that gate a spill on its file's size try it before that. A
  // conversation that keeps its slot's file (restored from it, a swap's
  // write-back's included) goes onto the store only if that writes no
  // more than its file's spill would (only its changed blocks): a block
  // its file holds is never written again (D-055).
  bool SpillOntoStore(Branch& branch, bool may_delete = true);
  // Whether the branch is such a conversation as far as the model sees:
  // idle, settled and usable, per-position state only across all stages
  // (what a retained entry holds whole, R5b2b/R5b6/R5b2f2), its positions
  // its history, no turn checkpoint and no continuation holding it, nothing
  // borrowing it. A fork mapping blocks of a file-spilled source is
  // allowed (R5b2f2: orphaned home write-backs are charged and released).
  // The entry itself is the server's to find (set_onto_store).
  bool MovesOntoStore(const Branch& branch) const;
  // The hook: the branch, the most it may newly write onto the store
  // (SpillOntoStore's bound; the largest value: none), whether room
  // making may delete older spills or checkpoints (`may_delete`, R5b2f2),
  // and any orphaned-home write-back bytes charged right after (R5b2f2).
  using OntoStoreHook = std::function<bool(Branch&, std::uint64_t most_writes, bool may_delete,
                                           std::uint64_t reserved_writes)>;
  void set_onto_store(OntoStoreHook hook) { onto_store_ = std::move(hook); }
  // Whether a branch is idle: no session open, its state not leased by a
  // request open on the model's stream.
  bool BranchIdle(const Branch& branch) const;
  // What a branch's state holds (resident, spilled, or written back by a
  // swap), what of it is resident (0 while spilled), and spilled.
  std::uint64_t StateBytes(const Branch& branch) const;
  std::uint64_t ResidentStateBytes(const Branch& branch) const;
  std::uint64_t SpilledStateBytes(const Branch& branch) const;
  // What a branch's spill files still occupy on disk while it is not
  // spilled (an incremental spill keeps them past a restore), and that
  // disk given back, its state kept (its next spill writes it whole).
  std::uint64_t RetainedSpillBytes(const Branch& branch) const;
  Status ReleaseRetainedSpill(Branch& branch);
  // Explicit warm-job access to a branch's spilled size and restore path (M3.11).
  std::uint64_t SpilledBytes(const Branch& branch) const { return SpilledBytesFor(branch); }
  Status RestoreBranchIfSpilled(Branch& branch, bool& refused) {
    return RestoreSpilled(branch, refused);
  }
  // What a branch's state would hold once it has run through `positions`,
  // from empty, as ResidentStateBytes counts it: an admission's estimate
  // (docs/runtime-serving.md#request-slots). 0 when the model keeps no
  // such state; an error when its layout could not be measured (never an
  // estimate of nothing, which would admit a request the budget lacks).
  std::expected<std::uint64_t, std::string> StateBytesThrough(std::uint32_t positions) const;
  // When a branch was last used (its history extended or reused): its
  // retention's clock and the reclaim order's recency.
  Clock::time_point LastUsed(const Branch& branch) const;
  // The reclaim order's stamp at that last use (GreedyDual, memory/
  // reclaim.h): its idle state's priority beside its cost.
  memory::ReclaimStamp LastStamp(const Branch& branch) const;
  // What spilling its resident state would write: only what changed since
  // the slot's spill file last held it (written back, or restored from it).
  std::uint64_t SpillWriteBytes(const Branch& branch) const;
  // A spill of its idle state sized block by block from the catalog (M6
  // R5b2a; engine::LiveState::SizeSpill): what it writes (the write budget's
  // charge), what it frees (the reclaim order's credit: its own resident
  // blocks no other holder keeps, its own entries' claims aside since the
  // spill drops them) and what its restore reads back (the value gate's).
  // Falls back to the whole used state where the catalog cannot size it.
  engine::LiveState::SpillSizes SpillSizesOf(const Branch& branch) const;
  // R5b2f2: resident own and mapped blocks of a non-spilled branch (for
  // plan-time shared-block group credit across resident holders).
  engine::SlotLifecycle::LiveBlockSets LiveBlocksOf(const Branch& branch) const;
  // R5b2f2: claims of entries resting on `branch` (dropped when it spills).
  std::vector<StateHandle> EntryClaimsOf(const Branch& branch) const;
  // What of `tokens` a prompt on `branch` would reuse, as its first unit
  // decides (host-only): its live history when the prompt continues it,
  // else the latest turn checkpoint inside their common prefix; 0 when
  // neither, or when the branch's state is unusable or past its retention.
  std::size_t ReusablePrefix(const Branch& branch, std::span<const std::int32_t> tokens) const;
  // How long an idle conversation's state, resident or spilled, and its
  // turn checkpoints stay reusable (`[memory] retention_hours`; D-055's
  // idle cap): past it the next turn starts afresh.
  void set_retention(Clock::duration retention) { retention_ = retention; }
  Clock::duration retention() const { return retention_; }
  // Where it reports what the runtime's log should show (a turn
  // checkpoint not captured or not restored); unset, nothing is reported.
  virtual void set_log(std::function<void(std::string_view)> log) { log_ = std::move(log); }
  // A gate-only diagnostic (ServingOptions::diagnostic_skip_turn_checkpoints;
  // temporary): false skips each turn checkpoint's save after the branch
  // settled and its ranges were taken, where the M3 Gemma classes' save
  // failed (docs/experiments/m36-baselines), so a speed gate compares equal
  // work. Nothing else of a turn changes.
  void set_turn_checkpoints(bool save) { turn_checkpoints_ = save; }
  // Whether shared-prefix checkpoints may spill to disk (`Server` disables
  // when `[memory] spill_budget_gib == 0`, avoiding synchronous drains and
  // micro-prefix chunk splits whose optional cache cannot be admitted).
  void set_prefix_checkpoints(bool save) { prefix_checkpoints_ = save; }
  bool prefix_checkpoints() const { return prefix_checkpoints_; }
  // Whether turn-boundary checkpoint splits and synchronous GPU drains run at
  // `stable_boundary` (`Server` disables when `spill_budget_gib == 0`, where
  // no turn checkpoint can ever be admitted to disk).
  void set_turn_checkpoint_capture(bool capture) { turn_checkpoint_capture_ = capture; }
  bool turn_checkpoint_capture() const { return turn_checkpoint_capture_; }
  // The driver's admission of a new checkpoint's complete padded file,
  // before any disk write. False skips the optional cache, preserving the
  // conversation. Standalone harnesses without a Server may leave it unset.
  void set_checkpoint_admission(std::function<bool(std::uint64_t)> admit) {
    checkpoint_admission_ = std::move(admit);
  }
  // The spill write budget (D-055 as amended 2026-12-17; Server's
  // ChargeSpillWrite): `charge` asks, before a slot's write-back or a
  // checkpoint's file is written, whether `bytes` (what it newly writes;
  // the branch whose state it is, if any) are worth writing and within
  // the budget, charging them if so; `admits` asks the same without
  // charging (before room is made for a checkpoint, so nothing is deleted
  // for one the budget refuses); `wrote` reports a write-back's bytes
  // once it retired whole. A refused write-back drops the state instead
  // (`write budget`), a refused checkpoint is not made. Unset: no budget.
  // Each is asked with the conversation the write is cut from, the bytes
  // it newly writes and the bytes its restore would read.
  struct SpillWrites {
    std::function<bool(const Branch& branch, std::uint64_t bytes, std::uint64_t restore)> charge;
    std::function<bool(const Branch& branch, std::uint64_t bytes, std::uint64_t restore)> admits;
    std::function<void(std::uint64_t bytes)> wrote;
    // Whether the model is under memory pressure (ModelResidency::pressure):
    // a reuse cache's checkpoint (a shared prefix's, a turn's of a
    // conversation not kept across a restart) is written only then; a kept
    // conversation's turn checkpoints (D-105) are durability writes the
    // configuration opts into, exempt. Unset: always.
    std::function<bool()> pressure;
  };
  void set_spill_writes(SpillWrites writes) { spill_writes_ = std::move(writes); }
  // After a capacity refusal of `branch` (StateRefusedFor): the bytes its
  // refused growth or restore asked for (0: unknown).
  std::uint64_t RefusedBytes(const Branch& branch) const {
    CheckBranch(branch);
    return RefusedBytesFor(branch);
  }
  // Whether the branch's last unit was refused only for its state's
  // capacity (before dispatch, the state usable): a joined prompt wave's
  // state reservation included, which Branch::capacity_refused does not
  // mark (it marks the prefill step's own refusals).
  bool StateCapacityRefused(const Branch& branch) const {
    CheckBranch(branch);
    return CapacityRefused(branch);
  }
  // The state layout identity (after Setup) for entry-store compatibility.
  std::string KeptLayout() const;
  // The content digest (D-138) of the artifact the model was built from.
  ChatAssets::Role role() const { return role_; }
  const std::string& artifact_content() const { return artifact_content_; }
  const std::string& architecture() const { return architecture_; }
  // The runner's execution seal, when its source supplies one. Snapshot
  // capture and restore compare it before any native effects.
  std::expected<std::optional<base::Sha256Digest>, std::string> ExecutionIdentity() const;
  // An idle branch's owed verify restore (or commit) run now, so its state
  // can be kept whole: only when no request holds the model's stream (the
  // branch is selected alone for it). False when it could not.
  bool SettleIdle(Branch& branch);
  // At the process's end: the named checkpoint files stay for the next.
  void PreserveKeptFiles();
  // After Register: why each slot whose spill file could not be named
  // (LiveState::spill_note) keeps nothing across a restart, one a slot.
  std::vector<std::string> UnkeptSlots() const;
  // D-102's rung 2: the conversations of the slots in `discarded` (a
  // runner's RecoverInPlace) forgotten: their state is gone.
  void ForgetDiscarded(std::uint32_t discarded);
  // An idle branch's turn checkpoints past their retention dropped (their
  // files deleted), its kept record rewritten without them (Server::
  // Maintain: retention holds while the service runs, not only at its
  // next start). How many went.
  std::size_t ExpireTurnCheckpoints(Branch& branch, Clock::time_point now);
  // An idle branch's oldest turn checkpoint, the one the spill budget drops
  // first (Server::TrimTurnCheckpoints): when it was saved, if the branch
  // has one it may drop (idle, no continuation holding it). Dropped with
  // its file, its kept record rewritten without it: the bytes it held.
  std::optional<Clock::time_point> OldestTurnCheckpoint(const Branch& branch) const;
  std::uint64_t DropOldestTurnCheckpoint(Branch& branch);

  // Spills and restores so far, measured: the reclaim order's cost of idle
  // state (Server::Reclaim).
  struct SpillStats {
    std::uint64_t spills = 0;
    std::uint64_t spilled_bytes = 0;
    double spill_seconds = 0;
    std::uint64_t restores = 0;
    std::uint64_t restored_bytes = 0;
    double restore_seconds = 0;
    // Idle conversations moved onto the entry store instead (R5b2f): their
    // writes are the store's (llmp_spill_write_bytes_total counts them).
    std::uint64_t onto_store = 0;
  };
  const SpillStats& spill_stats() const { return spill_stats_; }
  bool llm() const override { return true; }
  // The prefill chunk's rows, and the configuration's prefill_chunk if set
  // (max_rows is at most it, capped by the model at its context).
  std::uint32_t max_rows() const { return max_rows_; }
  // The widest bidirectional media span a media prompt's chunk takes whole
  // (Branch::BeginMediaPrompt; D-129): the measured layout's chunk rows,
  // at least max_rows(), when the model was set up for injected rows (its
  // build raised the layout's rows to its encoder's widest image), else 0.
  // A media prompt's chunk holding such a span is raised to it for that
  // request; every other chunk keeps max_rows().
  std::uint32_t media_rows() const;
  std::optional<std::uint32_t> configured_rows() const { return configured_rows_; }
  std::uint32_t context() const { return context_; }
  // What a conversation may use of the context: its speculative steps may
  // need rows past the last token (Qwen3.8's MTP drafts).
  std::uint32_t usable_context() const {
    const auto capacity = std::min(context_, pair_context_.load());
    return capacity - std::min(capacity, context_margin_);
  }
  // A replacement follower has no live KV. Keep only histories whose
  // matching spill entries will be checked at rendezvous.
  void InvalidatePairHistory() {
    for (std::size_t i = 0; i < branch_count_; ++i) {
      auto& b = i == 0 ? default_branch_ : *extra_branches_[i - 1];
      if (!b.store_entry_evicted_) b.needs_clear_ = true;
    }
  }
  void SetPairLimits(std::uint64_t context, std::uint32_t slots) {
    pair_context_.store(static_cast<std::uint32_t>(std::min<std::uint64_t>(context, UINT32_MAX)));
    pair_slots_.store(slots);
  }
  // Its request slots (conversations that run together), and the positions
  // `branch`'s state holds in its slot (0 unbuilt).
  std::uint32_t slots() const { return std::min(slots_, pair_slots_.load()); }
  std::uint32_t StatePositions(const Branch& branch) const;
  const std::optional<artifact::IdentityPartition>& cell_partition() const {
    return cell_partition_;
  }
  const std::string& cell_index() const { return cell_index_; }
  std::string placement() const { return entry_.Text("placement").value_or("auto"); }
  const auto& paired_drafter() const { return entry_.drafter; }
  bool speculative() const { return speculate_; }
  // Speculating with drafters: a decode unit then costs a verify's rows, and
  // prompts cannot join, run media or hidden rows.
  bool drafted() const { return drafted_; }
  std::uint32_t verify_rows() const { return verify_rows_; }
  std::uint32_t drafter_verify_rows() const { return drafter_verify_rows_; }
  // The throughput floors the chat route figures this model's work at
  // (watchdog.h), resolved once at registration (D-103).
  Floors floors() const {
    return {.prefill = settings_.prefill_floor_tok_s.value,
            .decode = settings_.decode_floor_tok_s.value};
  }
  // A request's sampling defaults where it sends none (api.h): the
  // checkpoint's own, an override, or OpenAI's.
  api::SamplingDefaults sampling_defaults() const {
    return {.temperature = settings_.temperature.value,
            .top_p = settings_.top_p.value,
            .top_k = settings_.top_k.value,
            .min_p = settings_.min_p.value};
  }
  // Its calibration on this machine (calibration.h): what its uses measure
  // (the driver's thread records), and its record: the key it is measured
  // for and the values known (the record's when it registered, then what
  // Server::RecordCalibrations wrote).
  CalibrationSamples& calibration_samples() { return calibration_samples_; }
  const RuntimeTuningTracker& tuning_tracker() const { return tuning_tracker_; }
  void PersistRuntimeTuning();
  void ObservePrefillTelemetry(std::uint32_t tokens, double elapsed_seconds, bool full_prompt);
  // While another model's units run beside this one's (M6 P4c), its timed
  // samples (calibration, prefill telemetry) are dropped: their host times
  // hold the other model's work.
  void HoldSamples(bool held) {
    samples_held_ = held;
    calibration_samples_.Hold(held);
    sampled_samples_.Hold(held);
  }
  // Moves whenever a step is queued inside another step's hook, beside it
  // in flight (PagedNode::overlapped_steps): a host-timed sample whose
  // window it moved in, the outer model's or the nested one's, is not this
  // model's alone (the steady marks). A host-only hook moves nothing.
  std::uint64_t OverlapMark() const { return node_ != nullptr ? node_->overlapped_steps() : 0; }
  struct CalibrationRecord {
    CalibrationKey key;
    Calibration known;
  };
  CalibrationRecord& calibration_record() { return calibration_record_; }
  // Wave costs first measured in this service (Server::RecordCalibrations):
  // each width without a cost in force takes its measurement now, so a
  // first service stops running a form the measurement shows losing
  // (execution/adaptive_wave_mode.h Calibrate; a bound is replaced, and
  // the width's own timed waves replace any cost in force in the driver).
  void TakeWaveCosts(const Calibration& measured) {
    if (!wave_mode_) return;
    for (std::size_t w = 0; w < measured.wave_costs.size(); ++w)
      if (const auto& cost = measured.wave_costs[w])
        wave_mode_->Calibrate(static_cast<std::uint32_t>(w + 1), *cost);
  }
  // The reasoning markers as tokens (settings' reasoning_start and
  // reasoning_end: "<think>" and "</think>" where the vocabulary has them).
  std::optional<std::int32_t> think_start() const { return think_start_; }
  std::optional<std::int32_t> think_end() const { return think_end_; }
  std::string_view reasoning_end_marker() const { return settings_.reasoning_end.value; }
  const tokenizer::Tokenizer& tokenizer() const { return *tokenizer_; }
  // A logit row's width: the model's output vocabulary, which may be wider
  // than its tokenizer (Qwen3.8's 248,320 rows over tokenizer.json's 248,077
  // tokens).
  std::uint32_t logit_width() const { return logit_width_; }
  // The rows its device's greedy choices read where its head is wider than
  // its tokenizer: the tokenizer's vocabulary (RE-050); 0: every row.
  std::uint32_t choice_vocabulary() const { return choice_vocabulary_; }
  std::span<const std::int32_t> ChatStops() const { return chat_stops_; }
  std::span<const std::int32_t> StopTokens() const { return stops_; }
  // Lazily builds and weakly caches this model's grammar::VocabularyAdapter
  // (tokenizer + stop tokens) so repeated constrained requests reuse the same
  // xgrammar::TokenizerInfo without retaining memory outside the grammar cache.
  std::expected<grammar::VocabularyAdapter, grammar::Error> GrammarVocabulary() const;
  // The chat template (null before Setup or without turns).
  const chat::ChatTemplate* chat_template() const { return template_ ? &*template_ : nullptr; }
  const chat::ToolCallFormat* tool_format() const {
    return template_ ? template_->tool_calls() : nullptr;
  }
  // The template's whitespace around a forced tool-call opener
  // (chat::ToolSpellingFor), read once when the template is chosen.
  const chat::ToolOpenerSpelling& tool_spelling() const { return tool_spelling_; }

  // Tokens of plain text (no template; BOS first where the vocabulary has
  // one, as the reference runs fed it). With `memory`, temporary work is
  // charged during encoding and output capacity remains charged until the
  // returned owner is destroyed. The memory must outlive that owner. On
  // refusal, *needed gives the complete working+output requirement.
  std::expected<EncodedText, std::string> EncodeText(std::string_view text,
                                                     RequestMemory* memory = nullptr,
                                                     std::uint64_t* needed = nullptr,
                                                     bool add_special = true) const;
  // A conversation of `messages` messages holding `message_bytes` renders
  // to at most min(render_bytes(), 4 × message_bytes + kRenderBytesPerMessage
  // × messages + 1 MiB); an interpreted rendering's values hold at most
  // min(the template's bound, that + 16 MiB). It is charged that output,
  // and where the template may interpret, a second rendering (without the
  // generation prompt), the values and the interpreter's copy of the
  // messages.
  static constexpr std::uint64_t kRenderBytesPerMessage = 4096;
  RenderCharge RenderChargeFor(std::uint64_t message_bytes, std::size_t messages) const;
  // A conversation rendered by the model's chat template and tokenized,
  // bounded by the model, not by fixed caps (D-102): the rendering by
  // conversation.max_render_bytes (at most render_bytes(); RenderChargeFor),
  // the tokens by `options.max_tokens` (past them, kTooLong: the context is
  // exceeded, as when the rendering passes render_bytes()).
  // `options.cancelled`, asked as an interpreted template renders, ends it
  // (kCancelled: the request ended).
  std::expected<std::vector<std::int32_t>, std::string> RenderChat(
      const chat::Conversation& conversation, std::uint32_t* stable_boundary = nullptr,
      const ChatRenderOptions& options = {}, ChatRenderFailure* failure = nullptr) const;
  // A rendering's most bytes: what a prompt that fits the usable context
  // could occupy (runtime/intake_limits.h RenderBytes); a conversation
  // whose text alone is longer cannot fit, and is refused before rendering.
  std::size_t render_bytes() const { return render_bytes_; }
  // The vocabulary's longest token text, in bytes.
  std::size_t longest_token() const { return longest_token_; }
  // Text of generated tokens (control tokens left out).
  std::string Detokenize(std::span<const std::int32_t> tokens) const;
  // Template options this model's reference runs rendered with.
  void Defaults(chat::Conversation& conversation) const;

  // The conversation: every token the state has seen.
  const std::vector<std::int32_t>& history() const { return default_branch_.history(); }
  // The state zeroed and the conversation empty.
  Status Clear();
  Status ClearBranches(std::span<Branch* const> branches);
  // The conversation dropped without a job: the state's contents are no
  // longer wanted (a swap out does not spill them), and the next use clears
  // it first.
  void Forget();
  // Runs `tokens` after the history in chunks of max_rows (with the
  // drafter's injection when speculating): the last row's logits. With
  // `go_on`, asked with each chunk's rows before it (runtime/prefill.h):
  // false stops the prefill there, not an error: the history then holds
  // the chunks that ran (a prefix of `tokens` after it, which the state
  // processed and a later prefill continues from), `last` is empty, and
  // `run` (if given) says so.
  Status Prefill(std::span<const std::int32_t> tokens, std::vector<float>& last,
                 const PrefillGoOn& go_on = {}, PrefillRun* run = nullptr);
  // Literal teacher forcing from an empty history. Reports token j's row
  // from j-1 in order, batching by actual paid model capacity. The first
  // supplied token has no preceding distribution. Cancellation stops further
  // callbacks/submission; executed history and delivered-score frontiers may
  // differ. A resumed scorer publishes retained rows before any new work.
  Status ScorePrompt(std::span<const std::int32_t> tokens, std::vector<float>& last,
                     const std::function<bool(std::int32_t, std::span<const float>)>& on_row,
                     const PrefillGoOn& go_on = {}, PrefillRun* run = nullptr);
  // Reuse the live prefix or restore its nearest matching turn checkpoint,
  // then prefill the suffix. Capture before the renderer's unstable assistant
  // opening, at stable_boundary; zero means no renderer boundary supplied.
  Status PreparePrompt(std::span<const std::int32_t> tokens, std::uint32_t stable_boundary,
                       std::vector<float>& last, std::uint32_t& reused,
                       const PrefillGoOn& go_on = {}, PrefillRun* run = nullptr, bool fresh = false,
                       bool resume = false, std::uint32_t prefix_boundary = 0);
  // PreparePrompt on the default branch with injected media rows
  // (Branch::BeginMediaPrompt; a vision LLM's serial request, D-129): its
  // units run as PreparePrompt's do, a capacity refusal reclaiming first.
  Status PrepareMediaPrompt(std::span<const std::int32_t> tokens,
                            std::span<const PromptMedia> media, std::uint32_t stable_boundary,
                            std::vector<float>& last, std::uint32_t& reused,
                            const PrefillGoOn& go_on = {}, PrefillRun* run = nullptr,
                            std::uint32_t prefix_boundary = 0);
  // A prompt on one branch, advanced separately from peer decode steps.
  // NextUnit is host-only; Advance owns native work through its completed
  // boundary. Finish releases host ownership, not proof of GPU retirement.
  // The model outlives the session; an unfinished session cannot be destroyed.
  class PromptSession {
   public:
    enum class Phase { kReuse, kChunk, kCheckpoint, kScores };
    struct Unit {
      Phase phase = Phase::kReuse;
      std::uint32_t rows = 0;
      bool want_head = false;
      // Reuse and checkpoint capture can repeat at a resumed stable boundary;
      // neither alone earns another model switch without request progress.
      bool advances_request() const { return phase == Phase::kChunk || phase == Phase::kScores; }
    };
    PromptSession(const PromptSession&) = delete;
    PromptSession& operator=(const PromptSession&) = delete;
    PromptSession(PromptSession&&) = delete;
    PromptSession& operator=(PromptSession&&) = delete;
    ~PromptSession();
    bool done() const;
    std::expected<Unit, std::string> NextUnit() const;
    // With `defer_capacity`, a chunk the model refused only for state
    // capacity (Llm::StateRefusedFor, the state usable) returns its error
    // but leaves the session resumable: refused() is true, nothing was
    // processed, and the next Advance retries the same unit. Otherwise
    // (and by default) every failure ends the session.
    Status Advance(const PrefillGoOn& go_on = {}, bool defer_capacity = false);
    bool refused() const { return refused_; }
    // Per-owner result of the last shared prompt unit; inspect only after
    // RunPromptWave returns, before Finish or a new unit.
    const Status& last_unit_result() const { return unit_result_; }
    // Only between completed units; keeps exactly the processed prefix.
    void Cancel();
    Status Finish();
    std::uint32_t reused() const { return reused_; }
    // Whether it reused or ran any rows: a session begun again for the same
    // prompt would reuse them as if the turn found them (a preemption mid-
    // prompt keeps the turn's first reuse instead).
    bool began() const { return reused_ > 0 || run_.end > 0; }
    // The prompt tokens left to prefill, a scheduling hint
    // (scheduler/cohort_schedule.h): before its reuse, past what the reuse
    // would keep (Llm::ReusableFor; none of a stale history).
    std::uint32_t remaining_rows() const;
    // Its reuse settled: its first unit ran.
    bool started() const;
    bool scoring() const { return scoring_; }
    // BP-19: cohort-level in-flight prefix leader/follower hooks (only before
    // reuse settles; OfferEntry keeps the longest offer).
    Phase phase() const { return phase_; }
    std::uint32_t stable_boundary() const { return stable_boundary_; }
    std::uint32_t prefix_boundary() const { return prefix_boundary_; }
    // Clamps to stable_boundary_ when non-zero (0 if boundary >= prompt size)
    // and returns the actual stored boundary.
    std::uint32_t SetPrefixBoundary(std::uint32_t boundary);
    std::uint32_t prefix_checkpoint_attempted() const { return prefix_checkpoint_attempted_; }
    bool prefix_entry_published() const { return prefix_entry_published_; }
    bool prefix_entry_pending() const { return prefix_entry_pending_; }
    bool has_prefix_entry() const {
      return prefix_entry_.has_value() && prefix_entry_->request_id != 0;
    }
    bool entry_offered() const { return entry_offer_.has_value(); }
    std::size_t offered_reuse() const { return entry_offer_ ? entry_offer_->reuse : 0; }
    std::size_t history_size() const { return branch_.history_.size(); }
    std::span<const std::int32_t> tokens() const { return tokens_; }
    bool fresh() const { return fresh_; }
    bool resume() const { return resume_; }
    std::uint32_t reusable_rows() const;
    // Returns true when the offer is installed or replaces an existing one.
    bool OfferEntry(StateHandle claim, std::size_t reuse, std::size_t sealed,
                    std::uint64_t spilled = 0, std::span<const std::uint32_t> stage_counts = {});
    // A hidden prompt's (Branch::BeginHiddenPrompt): whether it is one, and
    // the rows its completed chunks published to its port so far.
    bool hidden() const { return hidden_; }
    std::uint64_t published_rows() const { return published_; }
    // A side step's (Branch::BeginSideStep): its head's logits and its
    // final-norm row both.
    bool side_step() const { return hidden_logits_; }
    // A media prompt's (Branch::BeginMediaPrompt): whether it is one.
    bool media() const { return !injected_.empty(); }
    // Plain chunks only, with the same publication mode. Reuse, checkpoints
    // and scoring keep independent completed-session boundaries.
    bool CanJoin(const PromptSession& peer) const;
    // Prediction only. Exact future target input rows, after any initial
    // token chosen from prompt logits. No supplied budget means Unknown.
    void SetContinuationRows(std::optional<std::uint32_t> rows, bool sampling) {
      continuation_rows_ = rows;
      continuation_sampling_ = sampling;
    }
    bool has_continuation() const { return continuation_sampling_.has_value(); }
    std::optional<bool> continuation_sampling() const { return continuation_sampling_; }
    // A scoring prompt's rows scored on the device (T6a-3) where the model
    // can (Llm::samples_on_device) and `top` is at most
    // execution::kSampleTopMost: each supplied token's scores to
    // `on_scores` (as ScoreToken's for `top`) in place of its row to
    // on_row. With `final_row`, the prompt's last row stays logits (the
    // continuation chooses from it) in a host-scored chunk of its own.
    // Before any work.
    void ScoreOnDevice(std::function<bool(std::int32_t, const execution::TokenScores&)> on_scores,
                       std::uint32_t top, bool final_row);
    // Whether the chunk [at, at + rows) is scored on the device.
    bool DeviceScores(std::uint32_t at, std::uint32_t rows) const {
      return device_top_ != 0 && (std::size_t{at} + rows < tokens_.size() || !final_row_);
    }
    std::uint32_t prompt_rows() const { return static_cast<std::uint32_t>(tokens_.size()); }
    std::uint32_t chunk_rows() const {
      if (scoring_) return model_.ScoreChunkRowsFor(branch_);
      return chunk_rows_ > 0 ? chunk_rows_ : model_.max_rows_;
    }
    std::optional<std::uint32_t> continuation_rows() const { return continuation_rows_; }
    // Keep the schedule's chunk anchor, but first settle one compatible
    // peer's scalar reuse/checkpoint unit. A due decode is never replaced.
    static std::optional<std::size_t> SelectForWave(bool decode, std::optional<std::size_t> chosen,
                                                    std::span<PromptSession* const> sessions);
    const PrefillRun& run() const { return run_; }
    const std::vector<float>& last() const { return last_; }
    // Opt in before the first chunk using the actual generation contract.
    // Call BeginGeneration on this session to consume its result while it
    // still owns the branch. Finish alone discards a device token.
    void SetGenerationOutput(const GenerateOptions& options);
    // Classification only, before the first chunk. last() follows label order.
    void SelectLabels(std::span<const std::int32_t> ids) { labels_.assign(ids.begin(), ids.end()); }
    bool has_device_token() const { return chosen_.has_value(); }
    std::expected<std::unique_ptr<GenerationSession>, std::string> BeginGeneration(
        const GenerateOptions& options, Generation& out);

   private:
    friend class Llm;
    friend struct LlmTestAccess;
    PromptSession(Llm& model, Branch& branch, std::uint32_t stable_boundary, bool fresh,
                  bool resume, bool scoring,
                  std::function<bool(std::int32_t, std::span<const float>)> on_row,
                  std::uint32_t prefix_boundary = 0);
    void NextPhase();
    PrefillHint NextPrefillHint(std::uint32_t current_end) const;
    // A chunk's rows from `at` toward `end` within `cap` (PrefillRows), cut
    // so that no bidirectional media span is split.
    std::uint32_t PlanRows(std::uint32_t at, std::uint32_t end, std::uint32_t cap) const;
    // Whether the chunk [at, at + rows) holds a media prompt's injected rows
    // or bidirectional spans (both false for a plain prompt).
    void MediaShape(std::uint32_t at, std::uint32_t rows, bool& embeds, bool& spans) const;
    // A reusable prefix of `rows` rows, or the start of the bidirectional
    // media span it would end inside.
    std::uint32_t MediaSafePrefix(std::uint32_t rows) const;
    Status PrepareChunk(std::uint32_t rows, bool defer_capacity);
    Status CompleteChunk(std::uint32_t rows, double wall_seconds, double accounted_seconds,
                         Status result, bool defer_capacity, ScoreRows scored = {});
    Status PublishScores();
    void Stop();
    Status Fail(std::string error);
    Llm& model_;
    Branch& branch_;
    MemoryCharge tokens_charge_;
    std::vector<std::int32_t> tokens_;
    const std::uint32_t stable_boundary_;
    std::uint32_t prefix_boundary_ = 0;
    // The entry its admission offered (R5b2b), taken from the branch when
    // the session began, so no other request's prompt can use it. Mutable:
    // ReusePrompt sees the session const; a capacity refusal puts it back
    // for the retry.
    mutable std::optional<Branch::EntryOffer> entry_offer_;
    // R5b6: shared-prefix publication request from admission (moved from the
    // branch when the session began).
    std::optional<Branch::PrefixEntry> prefix_entry_;
    // BP-19: scoped continuation snapshot request from admission.
    std::optional<Branch::PrefixEntry> scoped_snapshot_;
    const bool fresh_;
    const bool resume_;
    const bool scoring_;
    const std::function<bool(std::int32_t, std::span<const float>)> on_row_;
    std::function<bool(std::int32_t, const execution::TokenScores&)> on_scores_;
    std::uint32_t device_top_ = 0;  // ScoreOnDevice's top (at least 1), 0: host rows
    bool final_row_ = true;
    // A hidden prompt's selection (prompt rows), port and published rows.
    bool hidden_ = false;
    std::vector<engine::RowSpan> select_;
    engine::HiddenPort port_{};
    std::uint64_t published_ = 0;
    // A media prompt's injected rows and bidirectional spans (prompt
    // rows), and its tokens as the steps read them (tokens_ holds the
    // media keys the history keeps; these the caller's placeholders).
    // Their host metadata, paid before they grow (BeginMediaPrompt); declared
    // first so the vectors are freed before the refund.
    engine::HostPayment media_payment_;
    std::vector<engine::InjectedRows> injected_;
    std::vector<engine::RowSpan> media_spans_;
    MemoryCharge step_tokens_charge_;
    std::vector<std::int32_t> step_tokens_;
    // A side prompt's IDs (Branch::BeginSidePrompt), side_heads_ a row,
    // from prompt row side_first_ (a side step's: the history before it
    // has none here).
    MemoryCharge side_charge_;
    std::vector<std::int32_t> side_;
    std::uint32_t side_heads_ = 0;
    std::uint32_t side_first_ = 0;
    // A side step's (BeginSideStep): the head and final norm on its last
    // chunk, and the live history it must keep whole.
    bool hidden_logits_ = false;
    // Whether its head runs on chunk [at, at + rows).
    bool HeadAt(std::uint32_t at, std::uint32_t rows) const;
    std::vector<float> last_;
    std::optional<std::int32_t> chosen_;
    std::vector<std::int32_t> labels_;
    bool device_first_ = false;
    std::uint32_t reused_ = 0;
    PrefillRun run_;
    // Its chunks' seconds, and whether they started at position 0: a whole
    // prefill, which measures the recompute cost (calibration.h).
    double chunk_seconds_ = 0;
    bool from_zero_ = false;
    std::uint32_t chunk_rows_ = 0;
    Phase phase_ = Phase::kReuse;
    Status ran_;
    Status unit_result_;
    std::optional<std::uint32_t> continuation_rows_;
    std::optional<bool> continuation_sampling_;
    struct ContinuationOutput {
      bool decode_greedy = false;
      bool decode_sampled = false;
      bool verify_greedy = false;
      bool verify_sampled = false;
    };
    std::optional<ContinuationOutput> continuation_output_;
    bool checkpoint_pending_ = false;
    bool prefix_checkpoint_pending_ = false;
    bool prefix_entry_pending_ = false;
    bool scoped_snapshot_pending_ = false;
    bool stable_split_ = false;
    bool prefix_split_ = false;
    std::uint32_t prefix_checkpoint_attempted_ = 0;
    bool prefix_entry_published_ = false;
    bool complete_ = false;
    bool finished_ = false;
    bool advancing_ = false;
    bool refused_ = false;
  };
  // Each callback is checked before funding/dispatch; cancelled or cleanly
  // capacity-refused owners are omitted without preventing completed peers.
  Status RunPromptWave(std::span<PromptSession* const> sessions, std::span<const PrefillGoOn> go_on,
                       bool defer_capacity = false);
  // Measured-policy candidate; every participant still completes through its
  // ordinary session Apply/CompleteChunk contract after the common native unit.
  bool supports_causal_waves() const {
    return caps_.mixed_causal && caps_.join_prefill && caps_.max_segments > 1;
  }
  Status RunCausalWave(std::span<PromptSession* const> prompts, std::span<const PrefillGoOn> go_on,
                       std::span<GenerationSession* const> generations,
                       bool defer_capacity = false);
  std::size_t prefill_wave_capacity() const;
  bool CompatiblePrefill(std::uint32_t past, std::uint32_t rows, std::uint32_t peer_past,
                         std::uint32_t peer_rows, bool want_head = true,
                         bool peer_want_head = true) const;
  std::size_t turn_checkpoints() const { return default_branch_.turn_checkpoints(); }
  std::uint64_t turn_checkpoint_bytes() const;
  std::size_t shared_prefix_checkpoints() const { return shared_prefix_checkpoints_.size(); }
  std::uint64_t shared_prefix_checkpoint_bytes(bool held_only = false) const;
  std::uint64_t shared_prefix_reuses() const;
  std::uint64_t shared_prefix_capture_bytes() const { return shared_prefix_capture_bytes_; }
  bool shared_prefix_transfers_active() const {
    return prefix_transfers_.ActiveTransfers() != 0 || prefix_transfers_.HasPendingWaiters() ||
           std::ranges::any_of(shared_prefix_checkpoints_, [](const SharedPrefixCheckpoint& c) {
             return c.active_transfers != 0;
           });
  }
  // Shared prefixes are node-wide per model: keyed by artifact, layout and
  // exact tokens (media keyed in them), never by caller (D-055, 2026-11-13).
  std::size_t ReusableSharedPrefix(std::span<const std::int32_t> tokens) const;
  bool HasSharedPrefixCheckpoint(std::span<const std::int32_t> prefix) const;
  PrefixDomain PrefixDomainFor() const;
  // The prepared artifact's identity entries name (PrefixDomain's).
  std::string ArtifactId() const;
  // Retention entries (M6 R4; runtime/retention_serving.h). The node's
  // hook is told before a branch's state is lost (cleared, released,
  // rewound by a restore, discarded by RecoverInPlace) or spilled whole, so an entry's claim never
  // outlives what the branch may rewrite; a lost state's restore then
  // writes no extent a dropped claim left marked shared (LiveState::Guard).
  using SourceChangeHook = std::function<void(const Branch&, SourceChange)>;
  void set_source_change(SourceChangeHook hook) { source_change_ = std::move(hook); }
  // The claims of the retention entries published from a branch (the node's
  // ServingRetention::ClaimsOf), which its spill drops first: SpillSizesOf
  // does not count them as other holders. Unset: none.
  using EntryClaimsHook = std::function<std::vector<StateHandle>(const Branch&)>;
  void set_entry_claims(EntryClaimsHook hook) { entry_claims_ = std::move(hook); }
  // Tells the hook, then clears the marks Publish left on extents whose
  // holders all ended (LiveState::Guard), so a restore or spill finds them
  // the branch's alone. Every path that loses or spills a branch's state
  // calls it first.
  void SourceChanged(Branch& branch, SourceChange change);
  // Before a swap's write-back: every block a branch maps from another made
  // its own (copy on write), since the catalog refuses to evict a block
  // still mapped elsewhere; a branch whose copy fails is released (its
  // next turn prefills).
  void UnshareState();
  // A retiring branch's whole state blocks no later position writes
  // (model::ShareableExtents at its positions), claimed for its
  // continuation entry (engine::LiveState::Publish): the claim and its
  // extents' identities. None while nothing is shareable, and for a model
  // with drafter stages (an entry claims each stage at its own count:
  // R3e2).
  std::expected<PublishedBlocks, std::string> PublishBlocks(Branch& branch);
  // Blocks its usable idle branches let go that other holders (entries'
  // claims, forks' places) keep (LiveState's detached extents), sorted: what
  // a retained entry alone frees by ending, CollectDetached collecting them
  // (the reclaim order's kRetainedEntry, R6).
  std::vector<catalog::ExtentId> DetachedState() const;
  // R5b2b: the request on `branch` may fork from the retained entry whose
  // whole state `claim` holds, at `reuse` positions of `prompt` (the
  // lookup's reuse, below the prompt's length), if its ReusePrompt finds
  // nothing closer (ForkEntryFor).
  void OfferEntry(Branch& branch, StateHandle claim, std::span<const std::int32_t> prompt,
                  std::size_t reuse, std::size_t sealed, std::uint64_t spilled = 0,
                  std::span<const std::uint32_t> stage_counts = {});
  // R5b6: whether this model supports shared-prefix entries over blocks
  // (stage 0 has state-block granularity).
  bool PrefixEntriesSupported() const;
  // BP-19: alignment required for a shared-prefix boundary (lcm of compressor
  // block_ratios across all stages; 1 when none exceed 1).
  std::size_t PrefixBlockAlignment() const;
  // R5b6: marks the next prompt on `branch` as eligible to publish a
  // shared-prefix entry over blocks (`request_id == 0` clears it).
  void WantPrefixEntry(Branch& branch, std::uint64_t request_id, std::size_t min_tokens);
  // Hook wired by Server to publish a shared-prefix entry at `boundary`.
  // Returns true if an entry was published or an equal unexpired one was
  // refreshed; false lets the caller fall back to the host-file checkpoint.
  using PrefixEntryHook =
      std::function<bool(Branch&, std::uint64_t request_id, std::size_t boundary)>;
  void set_prefix_entry(PrefixEntryHook hook) { prefix_entry_ = std::move(hook); }
  // Invoked by PromptSession at Phase::kCheckpoint for a prefix entry.
  bool CapturePrefixEntry(Branch& branch, std::uint64_t request_id, std::size_t boundary);
  // BP-19: hook wired by Server to publish a scoped in-VRAM continuation
  // snapshot at stable_boundary_ (never global kPrefix, D-055).
  void set_scoped_snapshot(PrefixEntryHook hook) { scoped_snapshot_ = std::move(hook); }
  bool ScopedSnapshotsSupported() const;
  void WantScopedSnapshot(Branch& branch, std::uint64_t request_id, std::size_t min_tokens);
  bool CaptureScopedSnapshot(Branch& branch, std::uint64_t request_id, std::size_t boundary);
  // BP-19: captures branch's current state (at stable_boundary_) into
  // branch.scoped_entry_snapshot_ without publishing until RetireRetention.
  bool SnapshotScopedEntryFor(Branch& branch, std::uint64_t room = UINT64_MAX);
  std::optional<PublishedBlocks> TakeScopedEntrySnapshot(Branch& branch,
                                                         std::span<const std::int32_t> input);
  void DropScopedEntrySnapshot(Branch& branch);
  std::uint64_t scoped_entry_snapshots() const { return scoped_entry_snapshots_; }
  // R5b6: snapshots `branch`'s every stage at its settled count into one
  // claim (used by SnapshotEntryFor and Server::PublishPrefixEntry).
  // `describe`: false skips ClaimClosure when the caller needs no extent list.
  // `count_input_end`: false records under scoped_entry_snapshots_ instead.
  // `conversation_cursors`: whole-branch spill only. Return logical cursors
  // separately so the snapshot can retain pending feature-drafter cells.
  std::expected<PublishedBlocks, std::string> SnapshotEntryBlocks(
      Branch& branch, std::uint64_t max_bytes = UINT64_MAX, bool describe = true,
      bool count_input_end = true, std::vector<std::uint32_t>* conversation_cursors = nullptr);
  // R5b3: whether this model's entries are snapshots (one stage of state
  // blocks whose contract is no per-position state alone: rings,
  // recurrent, compressed), published at an input's end (SnapshotEntryFor)
  // rather than claimed in place at retirement (PublishBlocks).
  bool SnapshotEntries() const;
  // The next fresh generation begun on `branch` (BeginGeneration, not a
  // resumption) snapshots its state at its input's end, when
  // SnapshotEntries, within `room` bytes (the retained-state cap; 0: no
  // snapshot): off the first token's path, once that token is out and
  // before the first decode step (CaptureEntrySnapshot).
  void WantEntrySnapshot(Branch& branch, std::uint64_t room) { branch.entry_snapshot_room_ = room; }
  // The snapshot of the state's positions (an input's end: every row
  // prefilled, nothing generated in the state), within `room` bytes,
  // replacing any earlier one; a refusal (room, a busy slot) only
  // logged, the turn then publishes nothing.
  void SnapshotEntryFor(Branch& branch, std::uint64_t room = UINT64_MAX);
  // A capture its fresh generation owes (WantEntrySnapshot), taken now:
  // before its first decode step, or at its retirement when it never
  // stepped (one token). Nothing once the state moved past the input.
  void CaptureEntrySnapshot(Branch& branch);
  // At retirement: the snapshot at `input`'s end, as the entry's
  // published state (its claim, extents, count; `own`), taken off the
  // branch; none when it holds no snapshot of exactly `input`.
  std::optional<PublishedBlocks> TakeEntrySnapshot(Branch& branch,
                                                   std::span<const std::int32_t> input);
  // Any snapshot not taken: its claim dropped, its region collected; and
  // any capture wanted or owed, forgotten (a preemption, a yield, a turn
  // that publishes nothing).
  void DropEntrySnapshot(Branch& branch);
  // Every branch's (the server's teardown: a turn parked or abandoned
  // after its snapshot never retires, and no claim may outlive it).
  void DropEntrySnapshots();
  // Before active work is refused for capacity: every snapshot taken and
  // not yet published dropped (an entry lost, recomputed later), their
  // regions collected. Whether any was.
  bool DropHeldEntrySnapshots();
  std::uint64_t entry_snapshots() const { return entry_snapshots_; }
  // Wall seconds the snapshots took (tests, telemetry).
  double entry_snapshot_seconds() const { return entry_snapshot_seconds_; }
  // R5b2c (runtime/entry_spill.cc): the entry spill store retained entries
  // move onto under pressure, and its write budget (the server's; null:
  // entries are dropped, never spilled). `ended` ends the retention entries
  // whose store entry the store ended (a failed write, a corrupt read).
  using StoreEndedHook = std::function<void(std::uint64_t store, MissReason reason)>;
  // `io`: the pinned staging slots the spill's writes and the restore's
  // reads go through on the node's storage lane (R5b2e; null: none, and
  // every entry is dropped instead).
  void set_entry_store(spill::SpillStore* store, memory::SpillWriteBudget* budget,
                       StoreEndedHook ended, engine::FileTransfers* io) {
    entry_store_ = store;
    entry_writes_ = budget;
    store_ended_ = std::move(ended);
    entry_io_ = io;
  }
  using PairAction = std::function<bool(pair::Verb, const PairEntry&)>;
  void SetPairStore(std::string domain, std::uint32_t rank, PairAction action) {
    pair_domain_ = std::move(domain);
    pair_rank_ = rank;
    pair_action_ = std::move(action);
  }
  // Decode publishes branch history on Finish. Until then the session
  // holds the processed prefix plus its pending anchor.
  std::span<const std::int32_t> PairHistory(const Branch& branch) const {
    // Catch-up runs before the prompt session publishes this chunk.
    for (const auto& chunk : catching_up_)
      if (chunk.slot == Slot(branch)) return chunk.history;
    return branch.generation_session_ ? branch.generation_session_->all_ : branch.history_;
  }
  Status RecordFollowerTokens(std::uint32_t slot, std::uint32_t past,
                              std::span<const std::int32_t> tokens);
  bool has_entry_store() const { return entry_store_ != nullptr && static_cast<bool>(runner_); }
  // Spilling the retained entry whose claim `claim` holds its whole state
  // (`tokens`, its count) onto the entry store, block by block: each whole
  // block known there (written by an earlier spill, or restored from it
  // unchanged since) written no more, the rest charged to the write budget
  // (all or nothing) and written through pinned staging with direct I/O,
  // each slot's XXH3-128 recorded (R5b2e: on the storage lane, several
  // slots in flight, the claim held until every write retired). `meta`
  // describes the entry
  // (EncodeEntryMeta; its count and blocks filled here). The store's entry
  // on success; otherwise why not (write budget, spill full, evicted for
  // a failure), the store keeping nothing of it.
  struct EntrySpillResult {
    std::uint64_t store = 0;
    MissReason refused = MissReason::kNone;
    std::uint64_t written = 0;  // bytes newly written
  };
  // In two steps (R5b2d), so its owner gates the spill on the
  // bytes it newly writes: Prepare lists the claim's blocks, binds those
  // restored unchanged to their slots, and holds the shared blocks already
  // on the store (SpillStore::Hold: making room never frees one it
  // claims), sizing what it would write (`held.new_bytes`: blocks not
  // already bound to a valid slot) and read back (`read_bytes`, every
  // block); Write then spills it (its holds released once the store took
  // its references). A plan is move-only and its holds are released when
  // it goes (spill::Holding, R5b2e), written or not. A plan does not
  // outlive the driver turn it was made in.
  struct EntrySpillPlan {
    spill::EntrySpec spec;
    std::vector<engine::SlotLifecycle::EntryExtent> shared;
    std::vector<engine::SlotLifecycle::EntryExtent> privates;
    engine::SlotLifecycle::EntryRestore keep;
    std::vector<engine::SlotLifecycle::EntryRestore> stage_keeps;  // R5b2f2: multi-stage
    spill::Holding held;
    std::uint64_t read_bytes = 0;
    bool stopped = false;  // a staging copy's end unproven: nothing more written
    std::string why;
  };
  std::expected<EntrySpillPlan, std::string> PrepareEntrySpill(StateHandle claim,
                                                               std::span<const std::int32_t> tokens,
                                                               std::int64_t used_unix_ms,
                                                               EntryMeta meta);
  EntrySpillResult WriteEntrySpill(EntrySpillPlan plan);
  // R5b2f3: branch conversation spill onto the entry store (for snapshot-
  // contract, past-/no-entry, paused-request, turn-checkpointed, swap and
  // eviction write-backs). Holds a temporary claim dropped when the plan
  // finishes or is destroyed.
  struct BranchSpillPlan {
    Llm* owner = nullptr;
    StateHandle claim = 0;
    std::optional<EntrySpillPlan> entry;
    bool already_clean = false;  // branch.store_entry_ already holds this exact state
    BranchSpillPlan() = default;
    BranchSpillPlan(const BranchSpillPlan&) = delete;
    BranchSpillPlan& operator=(const BranchSpillPlan&) = delete;
    BranchSpillPlan(BranchSpillPlan&& other) noexcept;
    BranchSpillPlan& operator=(BranchSpillPlan&& other) noexcept;
    ~BranchSpillPlan();
    std::uint64_t new_bytes() const { return already_clean || !entry ? 0U : entry->held.new_bytes; }
    std::uint64_t read_bytes() const { return already_clean || !entry ? 0U : entry->read_bytes; }
  };
  std::expected<BranchSpillPlan, std::string> PrepareBranchSpill(Branch& branch,
                                                                 std::int64_t used_unix_ms);
  EntrySpillResult WriteBranchSpill(Branch& branch, BranchSpillPlan plan, bool drop_state = true);
  std::expected<bool, std::string> RestoreBranchFromStore(Branch& branch);
  // Inside PhaseGo, both ranks perform only the local half (no nested phase).
  bool CommitPairedSpill(Branch& branch, std::uint64_t id);
  std::expected<bool, std::string> RestoreLocalBranch(Branch& branch);
  Status SpillForPairSwap(Branch& branch, std::uint64_t& written);
  void DropStoreEntry(Branch& branch);
  void MarkStoreEntryDirty(Branch& branch);
  void StoreEntryEnded(std::uint64_t store, MissReason reason);
  // Releases branch-level spills matching `(scope, affinity)` (compaction) or
  // `(scope, lineage)` (close), even when no RetentionIndex entry exists
  // (e.g. retained_state_gib = 0). Never touches held or resident state (D-007,
  // D-050); for resident branches only drops any stale spilled copy.
  void ReleaseBranchSpills(std::string_view scope, std::optional<Affinity> affinity,
                           std::uint64_t lineage);
  bool AdoptStoredConversation(std::uint64_t store, const spill::SpilledEntry& entry,
                               const EntryMeta& meta, MemoryCharge token_charge);
  // A test seam on the entry I/O (R5b2e): the descriptor each transfer of
  // `fd` uses (a write made to fail on a read-only descriptor, say); the
  // store's own when unset.
  using EntryTransferHook = std::function<int(int fd, bool write)>;
  void set_entry_transfer(EntryTransferHook hook) { entry_transfer_ = std::move(hook); }
  // Spilled entries restored into a branch (R5b2c), and of them partial
  // prefixes (fewer positions than the entry's count).
  std::uint64_t entry_restores() const { return entry_restores_; }
  std::uint64_t partial_entry_restores() const { return partial_entry_restores_; }
  // Before a slot takes back blocks only retention claims keep (its move
  // off them refused, SlotLifecycleOptions::release_claims): the hook ends
  // the entries claiming them.
  using ClaimsEndHook = std::function<void(std::span<const std::uint64_t> extents)>;
  void set_claims_end(ClaimsEndHook hook) { claims_end_ = std::move(hook); }
  void EndClaimsOn(std::span<const catalog::ExtentId> blocks);
  // Prompts whose reuse was a fork from a retained entry (R5b2b).
  std::uint64_t entry_forks() const { return entry_forks_; }
  // Every detached block whose last holder ended evicted (its backing
  // released), across the usable idle branches: after the reclaim order
  // ends an entry.
  Status CollectDetached();
  // Where the branch's state can resume (docs/retention-policy.md,
  // "Restore boundaries"): any position for per-position, non-replayable
  // state alone; else its current endpoint and its turn checkpoints'
  // boundaries (turn_checkpoints_), each resting on that checkpoint
  // (SnapshotBackings).
  RestorePoints RestorePointsFor(const Branch& branch) const;
  // The branch's turn checkpoints and its live endpoint, as an entry's
  // snapshot restore points name them (ServingRetention::Verify).
  static std::vector<SnapshotBacking> SnapshotBackings(const Branch& branch);
  EntrySource SourceOf(const Branch& branch) const { return {.model = this, .slot = Slot(branch)}; }
  void RebuildPrefixIndex() const;
  std::size_t ExpireSharedPrefixCheckpoints(Clock::time_point now);
  std::optional<Clock::time_point> OldestSharedPrefixCheckpoint() const;
  std::uint64_t DropOldestSharedPrefixCheckpoint();
  Status CaptureSharedPrefixCheckpoint(Branch& branch, const PrefillGoOn& go_on, bool& stopped,
                                       const PromptSession* prompt = nullptr);
  // One resumable generation on the default conversation. The model,
  // options and `out` outlive the session; no other operation may mutate that
  // conversation before Finish. Borrowing preserves stateful callbacks.
  // Finish is explicit: destroying an unfinished session violates ownership.
  class GenerationSession {
   public:
    struct Step {
      std::span<const std::int32_t> all;
      std::uint32_t position = 0;
      std::uint32_t left = 0;
      bool speculative = false;
      bool need_logits = false;
      // NOLINTNEXTLINE(readability-redundant-member-init)
      std::span<const std::int32_t> certain{};
      bool forced = false;
      // With need_logits for on_logits alone: the top count its plain step
      // may score on the device instead (GenerateOptions::on_scores; 0: none).
      std::uint32_t device_top = 0;
    };
    // The prepared step verifies (its anchor alone, with no proposal): a
    // drafterless wave of both kinds runs as one verify wave (Llm).
    void VerifyAnchorAlone() { speculative_ = true; }
    GenerationSession(const GenerationSession&) = delete;
    GenerationSession& operator=(const GenerationSession&) = delete;
    GenerationSession(GenerationSession&&) = delete;
    GenerationSession& operator=(GenerationSession&&) = delete;
    ~GenerationSession();

    bool done() const;
    // Runs existing context/growth preparation; called within a declared
    // native unit, not from a scheduler's host-only eligibility check.
    // The returned tokens are borrowed until Apply/FailStep, never rebound.
    // With `defer_capacity`, a growth the model refused only for state
    // capacity (Llm::StateRefusedFor, the state usable) returns its error
    // but leaves the session active and unprepared: refused() is true and a
    // later PrepareStep retries. Otherwise every refusal ends the session.
    std::expected<Step, std::string> PrepareStep(bool defer_capacity = false);
    bool refused() const { return !refusal_.empty(); }
    const std::string& refusal() const { return refusal_; }
    // The legacy native path, applying exactly one completed scalar step;
    // `defer_capacity` as PrepareStep's.
    Status RunScalarStep(bool defer_capacity = false);
    // Apply only after the named native step completed. A speculative result
    // already includes per-model selection/Accept; drafted is an increment.
    Status ApplyPlain(std::vector<float> row);
    // A plain step's token chosen by the model on the device (greedy or
    // drawn), with its scores when the device scored its row (T6a-3).
    Status ApplyChosen(std::int32_t token,
                       std::optional<execution::TokenScores> scores = std::nullopt);
    Status ApplyCertain(std::vector<float> row, std::vector<std::vector<float>> logits);
    Status ApplySpeculative(std::vector<std::int32_t> kept, std::vector<std::vector<float>> logits,
                            std::uint64_t drafted, std::uint64_t filler_kept = 0,
                            std::vector<execution::TokenScores> scores = {});
    // A failed submitted step: prefix_valid requires an independently proven
    // prefix at Step::position. False invalidates history; neither proves retirement.
    Status FailStep(std::string error, bool prefix_valid = false);
    // A prepared step whose anchor the state holds but whose next token
    // failed to be chosen: as ApplyPlain's failure, the prefix through the
    // anchor is kept if the state is usable.
    Status FailAfterAnchor(std::string error);
    // Called at a completed boundary, with no step awaiting Apply/FailStep.
    void Cancel();
    // Once done or cancelled, settles and publishes history once. An Error
    // retains the runner's completion/lifetime obligations, not retirement proof.
    Status Finish();
    // Disables 1-step-ahead pipelined graph launch for this session (e.g.,
    // when string stop sequences require host inspection before the next step).
    void SetDisablePipeline(bool disable) { disable_pipeline_ = disable; }
    bool pipeline_disabled() const { return disable_pipeline_; }

   private:
    friend class Llm;
    GenerationSession(Llm& model, Branch& branch, const GenerateOptions& options, Generation& out);
    Status Begin(const std::vector<float>& last, bool resume,
                 std::optional<std::int32_t> chosen = std::nullopt);
    bool IsStop(std::int32_t token, const chat::ToolSampling* constraint = nullptr) const;
    bool Report();
    // Ends a deferred capacity refusal as an undeferred one would have.
    void EndRefused();
    Status ApplyTokens(std::vector<std::int32_t> kept, std::vector<std::vector<float>> logits,
                       std::size_t known = 0, std::span<const execution::TokenScores> scores = {});
    void Close();

    Llm& model_;
    Branch& branch_;
    const GenerateOptions& options_;
    Generation& out_;
    MemoryCharge all_charge_;
    std::vector<std::int32_t> all_;
    std::uint32_t position_ = 0;
    std::uint32_t left_ = 0;
    std::size_t certain_rows_ = 0;
    std::size_t reported_ = 0;
    Clock::time_point start_;
    Status ran_;
    std::string refusal_;  // the last PrepareStep's deferred capacity refusal
    bool failed_prefix_valid_ = false;
    bool prepared_ = false;
    bool speculative_ = false;  // the prepared step speculates (Llm::SpeculatesFrom)
    bool initialized_ = false, publishing_ = false;
    bool finished_ = false;
    bool disable_pipeline_ = false;
    // This request's identity among the process's (a run's members,
    // AdaptiveWaveMode::Shaped): never reused, unlike its address or slot.
    static inline std::atomic<std::uint64_t> next_policy_serial_{0};
    std::uint64_t policy_serial_ = ++next_policy_serial_;
  };
  std::expected<std::unique_ptr<GenerationSession>, std::string> BeginGeneration(
      const std::vector<float>& last, const GenerateOptions& options, Generation& out) &;
  std::expected<std::unique_ptr<GenerationSession>, std::string> BeginGeneration(
      const std::vector<float>& last, const GenerateOptions&& options, Generation& out) & = delete;
  // One completed native unit over stable sessions belonging to this model.
  // The caller selects/leases their branches before entry. Shared dispatch
  // retains independent judgement, sampling and history publication. A
  // per-session preparation or sampling error is retained by that session:
  // it becomes done(), and Finish reports its error while peers continue.
  // An error return here means invalid cohort input or a shared native error.
  // Finish settles host ownership; neither success, StateUsable nor Finish
  // alone proves native-reference retirement after a shared native failure.
  // With `defer_capacity`, a session whose preparation was refused only for
  // state capacity stays active and unstepped instead (refused(); its peers
  // still run), for the caller to retry or end (GenerationSession::PrepareStep).
  Status RunGenerationWave(std::span<GenerationSession* const> sessions,
                           bool defer_capacity = false);
  Status DrainPipelined(bool discard_if_ran = false) {
    return runner_ ? runner_->DrainPipelined(discard_if_ran) : Status{};
  }
  static bool supports_generation_waves() { return true; }
  // Immutable live-owner bound after runner setup. Native branch identifiers
  // may be sparse; capacity limits simultaneous owners, not their slot IDs.
  std::size_t generation_wave_capacity() const;
  // A dispatch/fence admission guard only; a healthy cohort is not proof
  // that native references have retired. The Server fences explicitly.
  bool generation_cohort_usable() const { return GenerationCohortUsable(); }
  // Drives the same resumable core to completion using ordinary native steps.
  Status Generate(const std::vector<float>& last, const GenerateOptions& options, Generation& out,
                  bool resume = false);
  // The whole conversation state (the target's and the drafter's, and the
  // host's speculation cursor) saved to or put back from pinned host
  // memory the caller keeps (state_snapshot_bytes() long), by one job; and
  // the history with it.
  std::uint64_t state_snapshot_bytes() const;
  Status SaveState(void* host);
  Status RestoreState(void* host);
  void InvalidateStateSnapshot() { default_branch_.InvalidateStateSnapshot(); }

  std::vector<catalog::ExtentId> state() const override;

  // The runner, after Setup (the tests' and the report's view).
  const engine::ModelRunner& runner() const { return *runner_; }
  engine::ModelRunner& runner() { return *runner_; }
  std::size_t state_stages() const { return runner_ ? runner_->slots().stages() : 0; }
  engine::PagedNode* paged_node() const { return node_; }
  const model::Batching& batching_caps() const { return caps_; }
  // Units run so far: joined prefill steps and their rows, generation
  // waves of more than one owner, speculative units and what they drafted
  // and kept.
  struct Counts {
    // Prompt steps, the chunks they ran and their rows, alone or joined.
    std::uint64_t prefill_steps = 0, prefill_chunks = 0, prefill_rows = 0;
    std::uint64_t joined_prefill_steps = 0, joined_prefill_rows = 0;
    std::uint64_t joined_causal_steps = 0, joined_causal_rows = 0;
    std::uint64_t joined_waves = 0, joined_units = 0;
    std::uint64_t speculative_units = 0, drafted = 0, accepted = 0, discarded = 0;
    // Speculative units that proposed drafts: vLLM's num_drafts (/metrics,
    // D-044); a unit that verified none is not one.
    std::uint64_t drafts = 0;
    std::uint64_t budget_trimmed = 0;  // drafts the wave's admission did not verify
    std::uint64_t greedy_tokens = 0;
    std::uint64_t sampled_tokens = 0;  // drawn by the device sampler (T6a-2)
    // /metrics' (D-044): every prompt row a completed unit ran (alone,
    // joined or in a mixed wave; rows run again after a preemption or a
    // dropped state count again), and every token a generation committed
    // to its output (its first, a step's, a verify's kept; a stop token
    // too, as a response's completion_tokens count it).
    std::uint64_t prompt_rows = 0;
    std::uint64_t generated_tokens = 0;
    // /metrics' prefix-cache queries and hits (vLLM's, in tokens): each
    // turn's prompt and what it reused, once (CountTurnReuse).
    std::uint64_t prefix_queries = 0;
    std::uint64_t prefix_hits = 0;
    // Verify rows drawn by the device sampler (SampSpec), the rows of
    // rejected drafts too.
    std::uint64_t sampled_verify_rows = 0;
    std::uint64_t scored_rows = 0;  // scored by the device sampler (T6a-3)
    std::uint64_t head_rows = 0;    // refused device choices' rows read back
    // Drafterless history proposals (HistoryProposals): calls, the index's
    // syncs that extended or rebuilt it, and the calls' time.
    std::uint64_t history_calls = 0, history_extends = 0, history_rebuilds = 0;
    std::uint64_t history_ns = 0;
  };
  const Counts& counts() const { return counts_; }
  // A turn's prompt of `prompt` tokens reused `reused` of them, counted
  // once a turn (never a continuation's): Counts' prefix_queries and hits.
  void CountTurnReuse(std::uint32_t prompt, std::uint32_t reused) {
    counts_.prefix_queries += prompt;
    counts_.prefix_hits += reused;
  }
  // The acceptance profile of the request on `slot` (its schedule's,
  // carried with its conversation).
  const execution::AcceptanceProfile& acceptance_profile(std::uint32_t slot) const {
    base::Check(slot < branch_count_, "an acceptance profile of a prepared slot");
    return (slot == 0 ? default_branch_ : *extra_branches_.at(slot - 1)).decoding_.profile();
  }
  void set_min_draft_confidence(float threshold) noexcept { min_draft_confidence_ = threshold; }
  float min_draft_confidence() const noexcept { return min_draft_confidence_; }
  // Diagnostic (the drafter calibration screen): every judged verify's
  // drafter confidences and accepted count go to `log`
  // (ServingOptions::diagnostic_draft_calibration); unset, nothing is kept.
  void set_draft_calibration_log(std::unique_ptr<execution::DraftCalibrationLog> log) noexcept {
    draft_calibration_ = std::move(log);
  }
  // Diagnostic (HDraft-b's side measurement): per unit of a drafter model,
  // the history-copy rule's proposal length at its anchor beside the
  // drafter's depth and kept count (`u LEN DRAFTER DEPTH KEPT COMPLETE`), and, once
  // the committed tokens resolve it, how many of that proposal were right
  // (`h LEN ACCEPTED`). Takes ownership of `file`. Set before Setup: the
  // policies install the probe only when the log is set.
  void set_history_probe_log(std::FILE* file) noexcept { history_probe_.reset(file); }
  // Confidence-budgeted verification: by wave width, a speculative wave's
  // cost with r draft rows in all at [r] (execution::ChooseWaveConfidenceBudgets);
  // a width without costs verifies what min_draft_confidence admits.
  using BudgetCosts = std::array<std::vector<double>, kMaxBranches + 1>;
  void set_confidence_budget_costs(BudgetCosts costs) { budget_costs_ = std::move(costs); }

  // Process-wide in-RAM cross-conversation / cross-model history pool
  // (default 128 MiB, keyed by (principal_scope, tokenizer_fingerprint)).
  static execution::CrossHistoryPool& SharedCrossHistoryPool();
  // Keyed HMAC-SHA256 principal scope derived with a process-ephemeral 32-byte
  // random secret; empty API key returns "" (local/unauthenticated scope).
  static std::string PrincipalScopeForApiKey(std::string_view api_key);
  // Monotonic non-zero conversation ID for CrossHistoryPool isolation.
  static std::uint64_t NextCrossHistoryConvId() noexcept;
  void set_cross_history_pool(execution::CrossHistoryPool* pool) noexcept {
    cross_history_pool_ = pool;
  }
  execution::CrossHistoryPool& cross_history_pool() const noexcept;
  const std::string& tokenizer_fingerprint() const noexcept { return tokenizer_fingerprint_; }
  void set_tokenizer_fingerprint(std::string fingerprint) {
    tokenizer_fingerprint_ = std::move(fingerprint);
  }
  std::span<const std::int32_t> excluded_history_tokens() const noexcept {
    return excluded_history_tokens_;
  }
  void AddExcludedHistoryTokens(std::span<const std::int32_t> tokens);

 private:
  struct PreparedGeneration {
    GenerationSession* session = nullptr;
    Branch* branch = nullptr;
    GenerationSession::Step step;
    // Promoted into a verify wave with no proposal (a drafterless model): its
    // verify takes its anchor alone, whatever its history says.
    bool anchor_only = false;
    std::vector<float> row;
    std::vector<std::int32_t> kept;
    std::vector<std::vector<float>> logits;
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::vector<execution::TokenScores> kept_scores = {};
    std::uint64_t drafted = 0;
    // Kept tokens a filled verify's filler rows produced (fill_verify): real
    // tokens of the reply, but not accepted drafts.
    std::uint64_t filler_kept = 0;
    Status result;
    // Only after independently restoring this step's starting prefix.
    bool failed_prefix_valid = false;
    // A failed plain step whose anchor the state already holds: the prefix
    // through the anchor is kept, as an ordinary plain step's choice failing
    // keeps it (GenerationSession::FailAfterAnchor).
    bool anchor_processed = false;
    // A greedy plain step whose token the model chose on the device: no row
    // was published.
    std::optional<std::int32_t> chosen;
    // With chosen: its row's scores from the device's record (Step::device_top).
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::optional<execution::TokenScores> scores = {};
  };
  // Greedy output with no caller of its rows, including a policy-selected
  // plain wave whose sessions still apply speculative results, whose tool
  // constraint (if any) restricts nothing (ToolsUnrestricted).
  static bool GreedyWithoutRows(const PreparedGeneration& unit);
  // Whether the branch's tool constraint (if any) restricts nothing at its
  // next row: no forced span pending and the mask the identity
  // (chat::ToolSampling::Identity), so a device's own greedy choice or
  // verdict there is exact.
  static bool ToolsUnrestricted(const chat::ToolSampling* mask);
  static bool ToolsUnrestricted(const Branch& branch);
  // Whether a greedy plain step or verify of the branch keeps the device's
  // choices: its constraint restricts nothing, or (no forced span pending)
  // the runner reads back the head row of a choice the constraint refuses,
  // which the host then makes from that row (HeadRows). Never without
  // retained head rows where the head is still wider than the tokenizer
  // (RE-050: a build that did not bound it at the tokenizer's vocabulary).
  bool DeviceChooses(const chat::ToolSampling* mask) const;
  bool DeviceChooses(const Branch& branch) const;
  // Resolved per-owner device output contract for plain decode and verify,
  // shared between execution (RunPlain / RunSpeculative) and continuation
  // prediction (PromptSession::SetGenerationOutput / StepPrompts).
  using DecodeOutputMode = PromptSession::ContinuationOutput;
  DecodeOutputMode ResolveDecodeOutput(bool sampling, bool need_logits, std::uint32_t device_top,
                                       bool forced, const chat::ToolSampling* mask,
                                       const GrammarConstraint* grammar = nullptr) const;
  DecodeOutputMode DecodeOutputFor(const GenerateOptions& options) const;
  // The head has rows past the tokenizer's vocabulary (RE-050) that a
  // device's argmax over the whole head may pick, which the host never
  // does. False for a served model, whose build bounds its device's
  // choices at the tokenizer (LlmBuildParts::choice_vocabulary); the guards
  // stay for any other.
  bool PaddedHead() const;
  // GreedyWithoutRows with DeviceChooses for its constraint: a decode or
  // plain-form wave, whose head rows the policy reads back.
  bool DeviceGreedy(const PreparedGeneration& unit) const;
  // Whether a plain sampled step's token is drawn on the device (T6a-2):
  // a build with device sampling, a sampled branch whose constraint
  // restricts nothing, no rows asked for (logprobs, kept logits, a teacher)
  // and a head that chooses within the tokenizer's vocabulary. The host
  // samples everything else (Choose).
  bool DeviceSampled(const PreparedGeneration& unit) const;
  // Whether a sampled branch's verify is drawn on the device (SampSpec,
  // SampledSpeculation::kDevice): a build that verifies and samples on the
  // device, a constraint that restricts nothing and no rows asked for.
  // `wave` is the verify's owners (0: not yet known, a drafterless unit's
  // choice to speculate at all).
  bool DeviceSampledVerify(const Branch& branch, bool need_logits, std::size_t wave = 0) const;
  bool SupportsDeviceSampledDrafters() const {
    return !drafter_specs_.empty() &&
           std::ranges::all_of(drafter_specs_, [](const engine::DrafterSpec& d) {
             return d.shape == engine::DrafterSpec::Shape::kAutoregressive && d.device_tokens &&
                    d.device_sampling && !d.point_mass;
           });
  }
  // A device sampler record's token (execution::SampleRecord), or its
  // refusal as the host sampler's error.
  std::expected<std::int32_t, std::string> RecordToken(std::span<const std::byte> bytes) const;

 public:
  // Whether this build's plain decode draws a sampled owner's token on the
  // device when nothing else asks for its row (DeviceSampled's model-wide
  // conditions).
  bool samples_on_device() const {
    return device_sampling_ && !caps_.mixed_causal && !PaddedHead();
  }
  // How a sampled owner speculates (SampSpec; docs/experiments/
  // m35-sampled-speculation): kDevice verifies point-mass drafts (a
  // drafter's device argmax, a history copy) by the device sampler's draw at
  // each verify row, keyed as plain decode keys that position, so a draft is
  // kept exactly when the target's own draw is that token (speculative
  // sampling with a point-mass q, exact in distribution); kHost draws a
  // drafter's drafts from its distribution q on the host and verifies them
  // by min(1, p/q) with residual resampling (VerifySampledDraft) from read
  // back rows; kPlain decodes a sampled owner without speculation. kAuto,
  // the default, is kDevice for a drafterless model or a model with
  // device-sampled drafters (SupportsDeviceSampledDrafters()), and main's path
  // (kHost at a wave of one, plain wider) for other drafter models
  // (docs/experiments/m35-sampled-speculation). Whether a sampled wave
  // speculates at all is the speed policy's (SpeedPolicy-1: sampled waves'
  // own costs a width); which verify it takes stays this proxy until
  // SpeedPolicy-2 costs both. A measurement diagnostic picks one
  // (LLMP_DIAGNOSTIC_SAMPLED_SPECULATION).
  enum class SampledSpeculation : std::uint8_t { kAuto, kDevice, kHost, kPlain };
  void set_sampled_speculation(SampledSpeculation mode) noexcept { sampled_spec_ = mode; }
  SampledSpeculation sampled_speculation() const noexcept { return sampled_spec_; }

 private:
  // A head row read back after a greedy step (engine::HeadRowReadback):
  // the output row whose device choice the constraint refused, and its
  // logits (or why they could not be read). Each slot's is reset before its
  // step and consumed by the step's judge or plain result.
  struct HeadRow {
    std::uint32_t row = 0;
    std::expected<std::vector<float>, std::string> logits = std::vector<float>{};
  };
  // The device verdict on a verify (or, with one token, a plain step) of
  // `verified` whose rows chose `tokens`: kept while the branch's tool
  // constraint allows each row's choice. `row`: the read-back row of the
  // first choice it refuses, which the host then makes. A refused row
  // without it: its index (`refused`), and with `refused` null the verdict
  // ends before it (an error at row 0).
  std::expected<engine::Verdict, std::string> DeviceVerdict(Branch& branch,
                                                            std::span<const std::int32_t> verified,
                                                            std::span<const std::int32_t> tokens,
                                                            const HeadRow* row,
                                                            std::optional<std::uint32_t>* refused);
  // Success means the native unit completed. Each independent judgement
  // supplies its own result. A shared error supplies no result to apply.
  Status RunPreparedGenerationWave(std::span<PreparedGeneration> prepared);
  // Execution health only: false prevents dispatch after a shared failure.
  // This is deliberately separate from native-reference retirement proof.
  bool GenerationCohortUsable() const;
  // Sampling workspace lives with the active session and is retired by it.
  Status PrepareSamplingScratchFor(Branch& branch, std::size_t rows);
  void RetireSamplingScratchFor(Branch& branch);
  void ReserveBranchSamplingScratch(Branch& branch, std::size_t capacity);
  void DropBranchSamplingScratch(Branch& branch);
  // Called once, after the native slots exist.
  Status PrepareBranches(std::uint32_t count, std::uint32_t draft_depth);
  std::uint32_t BranchIndex(const Branch& branch) const;
  bool AnyBranchHasRetainedState() const;
  execution::DraftSchedule& BranchDecoding(Branch& branch);
  const execution::DraftSchedule& BranchDecoding(const Branch& branch) const;
  void SaveBranchDecoding(Branch& branch);
  void RestoreBranchDecoding(Branch& branch);

  // A branch's units of work and its state, one interface, per branch (a
  // model with one conversation has its default branch alone).
  //
  // One chunk: all[n_past, end) after n_past (all holds every token from
  // position 0); the shared pipeline updates its drafters' state and
  // returns the last row's logits.
  Status RunChunkFor(Branch& branch, std::span<const std::int32_t> all, std::uint32_t past,
                     std::vector<float>& logits);
  // RunChunkFor for a plain greedy step with no caller of its row
  // with its token chosen on the device and no row published. Nullopt
  // when the built pipeline has no device-token capability.

  // Non-final, non-scoring prompt chunks may omit their unused head when
  // the built pipeline supports a state-only graph.
  Status RunPrefillChunkFor(Branch& branch, std::span<const std::int32_t> all, std::uint32_t past,
                            bool want_head, std::vector<float>& logits, PrefillHint next);
  struct PreparedPrefill {
    PromptSession* session = nullptr;
    Branch* branch = nullptr;
    std::span<const std::int32_t> all;
    std::uint32_t past = 0, rows = 0;
    bool want_head = false;
    PrefillHint next;
    std::vector<float>* logits = nullptr;
    Status result;
    ScoreRows scored{};
    bool capacity_refused = false;
    // With capacity_refused, the room the refused step lacked, as the
    // engine measured it (engine::StepRefusal::short_bytes; 0: not known).
    std::uint64_t short_bytes = 0;
    GenerationSession* generation = nullptr;
    std::optional<std::int32_t>* chosen = nullptr;
    bool retired = false;
    // A scoring chunk scored on the device (PromptSession::DeviceScores):
    // each output row's sampler words, and its records in `scored`.
    bool device_scored = false;
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::vector<std::int32_t> sample = {};
  };
  Status RunPreparedCausalWave(std::span<PreparedPrefill> prompts,
                               std::span<PreparedGeneration> generations);
  // Fund state before shared dispatch; a clean refusal leaves its completed
  // prefix usable and does not publish another owner's prepared history.
  Status PreparePrefillStateFor(Branch& branch, std::uint32_t past, std::uint32_t rows);
  // Legal scoring geometry, independently of currently paid output staging.
  std::uint32_t ScoreChunkRowsFor(const Branch& branch) const;
  Status RunPreparedPrefillWave(std::span<PreparedPrefill> prepared);
  // One speculative step from `pos`, the anchor `all.back()` (at pos, not
  // in the state yet): the verify's kept tokens (the anchor's accepted
  // drafts then the next token) and, with `logits`, each kept row's logits.
  // `prefix_kept`, when given, is set on a failure whose verify was undone
  // (a host judgement failing after the native verify completed): the
  // step's starting prefix still holds, as a wave's failed_prefix_valid.
  // `anchor_processed`, when given, is set when a width-0 plain decode step
  // already advanced the slot through the anchor before judge/validation refused.
  Status SpecStepFor(Branch& branch, std::span<const std::int32_t> all, std::uint32_t pos,
                     std::uint32_t left, std::vector<std::int32_t>& kept,
                     std::vector<std::vector<float>>* logits, std::uint64_t& drafted,
                     bool* prefix_kept, bool* anchor_processed = nullptr);
  // Runs any pending restore or commit (the last verify's).
  Status SettleFor(Branch& branch);
  Status ClearStateFor(Branch& branch);
  void ResetDecodingFor(Branch& branch);
  bool StateUsableFor(const Branch& branch) const;
  // After a failed RunChunkFor or PrepareDecodeStateFor of this branch: true
  // when only the state's capacity refused it, before any dispatch, leaving
  // the state usable as it was. Waiting for peers' state to be freed may
  // then let it succeed.
  bool StateRefusedFor(const Branch& branch) const;
  // Completed-boundary diagnostic, never an authority to submit.
  static void MarkCapacityRefused(Branch& branch, bool refused) {
    branch.capacity_refused_ = refused;
  }
  // Discards an unselected branch's native state (Branch::ReleaseIdleState).
  Status ReleaseIdleStateFor(Branch& branch, bool may_write_orphaned = false);
  // A branch's native state spilled to its slot's spill file, and restored
  // (a clean capacity refusal: StateRefusedFor true, still spilled);
  // whether it is spilled, and what its spill holds; whether a request
  // open on the model's stream leases its state now.
  Status SpillFor(Branch& branch);
  // D-105's operations on a branch's native slot: its live state, whether its
  // spill file holds its whole settled state, whether its last verify
  // still owes a restore, its adoption of a kept conversation, and where
  // its slots' spill files live.
  // Every live state whose spill file a record names, in file order: one
  // a stage (none: the model keeps nothing across a restart).
  std::vector<const engine::LiveState*> KeptLivesFor(const Branch& branch) const;
  bool KeptWholeFor(const Branch& branch) const;
  bool OwedFor(const Branch& branch) const;

  // Where each slot's stage spills (a file a stage). Empty: unnamed files.
  using StageSpillPlace =
      std::function<engine::LiveState::SpillPlace(std::uint32_t slot, std::uint32_t stage)>;
  void SetStageSpillPlaces(const StageSpillPlace& place);
  Status RestoreFor(Branch& branch);
  bool SpilledFor(const Branch& branch) const;
  std::uint64_t SpilledBytesFor(const Branch& branch) const;
  std::uint64_t RetainedSpillBytesFor(const Branch& branch) const;
  Status ReleaseRetainedSpillFor(Branch& branch);
  bool LeasedFor(const Branch& branch) const;
  std::uint64_t RefusedBytesFor(const Branch& branch) const;
  // What a spill would write, excluding unchanged retained extents.
  std::uint64_t SpillWriteBytesFor(const Branch& branch) const;
  Status PrepareDecodeStateFor(Branch& branch, std::uint32_t pos, std::uint32_t left,
                               std::uint32_t certain_rows = 0, bool speculative = false);

  std::uint64_t UsedStateBytesFor(const Branch& branch) const;
  std::vector<engine::LiveState::Range> UsedStateRangesFor(const Branch& branch) const;
  Status SaveUsedStateFor(Branch& branch, void* host,
                          std::span<const engine::LiveState::Range> ranges,
                          engine::LiveState::CopyRetirement* retirement = nullptr);

  std::expected<std::vector<engine::LiveState::Range>, std::string> CheckpointRangesFor(
      const Branch& branch, std::uint32_t positions) const;
  std::expected<std::vector<engine::LiveState::Range>, std::string> MutableCheckpointRangesFor(
      const Branch& branch, std::uint32_t positions) const;
  std::expected<std::vector<engine::LiveState::Range>, std::string> FullCheckpointRangesFor(
      const Branch& branch, std::uint32_t positions) const;

  Status CopyCheckpointStateFor(Branch& branch, void* host,
                                std::span<const engine::LiveState::Range> ranges, bool to_host,
                                engine::LiveState::CopyRetirement* retirement = nullptr,
                                const std::function<void()>& meanwhile = {});
  // Position-aware restoration: the slot lifecycle authenticates completed
  // positions before the host history can be restored.
  // `layout` is the kept layout ID (D-105) of the state being restored or
  // adopted: this process's own for its turn checkpoints, a kept record's
  // for what it names; the shared runner's lifecycle refuses another than
  // its own.
  Status PreparePositionRestoreFor(Branch& branch, std::uint32_t position, std::uint32_t cursor,
                                   std::span<const engine::LiveState::Range> footprint,
                                   std::string_view layout, bool full_footprint = false,
                                   bool mutable_ranges = false,
                                   std::span<const engine::LiveState::Range> needed = {});
  Status CheckCheckpointMetadataFor(const Branch& branch, std::uint32_t position,
                                    std::uint32_t cursor,
                                    std::span<const engine::LiveState::Range> footprint) const;
  Status CompletePositionRestoreFor(Branch& branch, std::uint32_t position);
  // D-146: `branch` (cleared, its tokens reserved) takes `peer`'s whole
  // state at its `position` positions as a fork (engine::SlotLifecycle::
  // Fork, each stage at its own settled count): blocks no later step
  // rewrites mapped, the rest copied device to device. False on a miss
  // (the branch empty, or unusable after an unproven failure); an error
  // for a capacity refusal (StateRefusedFor, the state usable).
  std::expected<bool, std::string> ForkPeerFor(Branch& branch, const Branch& peer,
                                               std::uint32_t position);
  // R5b2b: `branch` (cleared, its tokens reserved) takes the offered
  // entry's state at its reuse (engine::SlotLifecycle::ForkEntry): blocks
  // mapped, the private part copied device to device. False on a miss (the
  // entry gone, or not usable as a fork), an error for a capacity refusal.
  std::expected<bool, std::string> ForkEntryFor(Branch& branch, const Branch::EntryOffer& offer);
  Status RestoreSnapshotFor(Branch& branch, void* host,
                            std::span<const engine::LiveState::Range> ranges, std::uint32_t cursor,
                            std::string_view layout,
                            engine::LiveState::CopyRetirement* retirement = nullptr);
  Status AdoptPositionFor(Branch& branch, std::span<const std::int32_t> tokens,
                          std::uint32_t cursor, std::span<const engine::LiveState::Range> ranges,
                          std::string_view layout);
  Status CheckConversation(const chat::Conversation& conversation) const;
  // A branch's completed cursor and persisted decoding policy.
  std::uint32_t CursorFor(const Branch& branch) const;

  void SaveDecodingStateFor(Branch& branch) { SaveBranchDecoding(branch); }
  void RestoreDecodingStateFor(Branch& branch) { RestoreBranchDecoding(branch); }
  execution::DraftSchedule TurnDecodingStateFor(const Branch& branch) const {
    return BranchDecoding(branch);
  }
  void RestoreTurnDecodingStateFor(Branch& branch, const execution::DraftSchedule& state) {
    BranchDecoding(branch) = state;
  }

  // Live cooperative session facts, queried only at completed driver
  // boundaries. The session owns options/output; no duplicated remaining
  // counter can become stale between Apply and the next PrepareStep.
  bool GenerationReadyFor(const Branch& branch) const;
  std::optional<std::uint32_t> RemainingGenerationRowsFor(const Branch& branch) const;

  // During Generate: whether it samples, the token for a row's logits at
  // a position in the conversation (greedy: the argmax), and whether the
  // target keeps a draft there (greedy: the argmax equals it); if not,
  // `next` is the token in its place.
  bool sampling(const Branch& branch) const;

  static std::expected<std::span<const float>, std::string> ConstrainedRow(
      Branch& branch, std::span<const float> row, chat::ToolSampling* constraint);
  // A constrained choice that judges only the row's leading tokens where
  // that is exact (nullopt: mask the whole row). Greedy takes the row's
  // argmax when the constraint allows it; top-k draws from the k best allowed
  // tokens, all the masked distribution keeps (LeadingAllowed); temperature
  // alone keeps an allowed draw from the row and redraws a refused one from
  // the masked row (rejection sampling, by an independent stream).
  std::expected<std::optional<std::int32_t>, std::string> LazyChoice(Branch& branch,
                                                                     std::span<const float> row,
                                                                     chat::ToolSampling& mask,
                                                                     std::uint64_t position);
  // The k best tokens of `row` the constraint allows, compacted in ID order
  // into the branch's constrained_logits_ (their IDs in lazy_ids_); false
  // when too many leading tokens would have to be judged, or none is allowed.
  static bool LeadingAllowed(Branch& branch, std::span<const float> row,
                             const chat::ToolSampling& mask, std::size_t k);
  std::expected<std::int32_t, std::string> Choose(Branch& branch, std::span<const float> row,
                                                  std::uint64_t position,
                                                  chat::ToolSampling* constraint = nullptr);
  std::expected<bool, std::string> Keep(
      Branch& branch, std::span<const float> row, std::int32_t draft, std::uint64_t position,
      std::int32_t& next, chat::ToolSampling* constraint = nullptr,
      std::span<const float> draft_logits = {},
      std::span<const execution::SamplingCandidate> cached_kept_q = {});
  // The model's tokenizer, reasoning markers (its settings') and chat
  // template, from its artifact or the files `entry` names
  // (model_settings.h ReadChatAssets); then UseTemplate.
  Status UseChatAssets(const artifact::Artifact& artifact, const config::ModelEntry& entry,
                       std::uint64_t startup_cap = 0);
  // The same from assets already read (its build's, LlmBuildParts::
  // chat_assets), under the payment or loan their read had.
  Status AdoptChatAssets(std::expected<ChatAssets, std::string> assets,
                         const config::ModelEntry& entry, std::uint64_t startup_cap);
  // Chooses how the model's chat template renders (chat::ChatTemplate) and
  // its stop tokens (after the tokenizer); an error refuses the model.
  Status UseTemplate(std::string_view text);

  engine::PagedNode* node_ = nullptr;
  std::uint32_t max_rows_ = 0;  // the prefill chunk (runtime/prefill.h), set at construction
  // The target's sub-segmented window rings' sub-segment rows (RingW,
  // model::SubSegmentRows): a prompt chunk starts at a bidirectional span
  // that would cross one's end (PromptSession::PlanRows).
  std::vector<std::uint32_t> ring_sub_rows_;
  std::optional<std::uint32_t> configured_rows_;  // the configuration's prefill_chunk
  std::uint32_t context_ = config::kDefaultContext;
  bool speculate_ = false;
  bool drafted_ = false;  // speculating with drafters (history copies alone do not)
  // M6 P5b4: true while separate drafter weight extents are deferred/not yet
  // resident and validated; speculation stays off until cleared.
  bool drafter_pending_ = false;
  // Reset speculative drafter cursors across all slots before re-enabling.
  void ResetDeferredDrafters();
  // Its token stage takes the caller's side rows (a speech talker): no chat
  // turns, so no chat template is required (Setup).
  bool turnless_ = false;
  bool side_steps_ = false;  // its side steps measured (Branch::BeginSideStep)
  bool bos_ = false;         // EncodeText puts BOS first
  StartupReaderLoan chat_reader_;
  // One reusable node-lifetime high-water pool, with a separate live asset
  // charge. Payload members below die before their charge returns to the pool.
  std::shared_ptr<engine::ExecutionMetadataAllowance> chat_startup_;
  std::unique_ptr<serving_support::Paid> chat_charge_;
  std::unique_ptr<tokenizer::Tokenizer> tokenizer_;
  std::optional<chat::ChatTemplate> template_;
  chat::ToolOpenerSpelling tool_spelling_;                             // with template_
  std::size_t render_bytes_ = chat::jinja::Limits{}.max_output_bytes;  // set by UseTemplate
  std::size_t longest_token_ = 1;                                      // likewise
  std::vector<std::int32_t> stops_;
  std::optional<std::int32_t> think_start_;
  std::optional<std::int32_t> think_end_;
  // Adaptive draft depth's cost of a third draft over two (its settings',
  // where a conversation owns its depth; 0: DraftSchedule's own prior).
  double depth_cost_ratio_ = 0;
  CalibrationSamples calibration_samples_;
  bool samples_held_ = false;  // HoldSamples
  CalibrationRecord calibration_record_;

  // Whether a cleared branch's next prompt starts a new conversation (its
  // draft schedule restarts: ResetDecodingFor) or continues this one and is
  // prefilled again from its start: a prompt that extends the branch's
  // history (ReusePrompt's rule), or a spilled conversation or turn
  // checkpoint that did not restore.
  enum class Conversation : std::uint8_t { kNew, kContinues };
  std::expected<bool, std::string> ReadStoreEntryInto(
      Branch& branch, std::uint64_t store_id, std::uint32_t position, const PromptSession* prompt,
      Conversation conversation, bool expect_conversation, EntryMeta* out_meta = nullptr);
  Status Clear(Branch& branch, const PromptSession* prompt = nullptr,
               Conversation conversation = Conversation::kNew);
  Status ReleaseIdleState(Branch& branch);
  Status DropUnwritten(Branch& branch);
  // ReleaseIdleState's and DropUnwritten's release, whoever holds it.
  Status DropState(Branch& branch, bool may_write_orphaned = false);
  void Forget(Branch& branch, const PromptSession* prompt = nullptr);
  // R5b2c: the branch's state becomes a spilled entry's at `offer.reuse`
  // positions, read from the entry store slot by slot (each checked
  // against its digest in host memory before any device copy) into the
  // restore's footprint. False (a miss, the branch cleared; the store's
  // entries using a corrupt slot ended) or an error for a capacity refusal
  // to retry, as ForkEntryFor.
  // `prompt` and `conversation` are the caller's clear's: a restore that
  // fails after preparing the branch clears it again as they did.
  std::expected<bool, std::string> RestoreEntryFor(Branch& branch, const Branch::EntryOffer& offer,
                                                   const PromptSession* prompt,
                                                   Conversation conversation);
  // Immediately doubles max_rows_ when an un-overridden adaptive model sees a
  // long remaining prompt (>= threshold) with >= 8 GiB free VRAM, provided the
  // doubled chunk fits slot limits and has not already been probed-and-rejected.
  std::uint32_t MaybeAdmitDoubledPrefillChunk(std::size_t remaining_tokens, bool scoring = false);
  Status Prefill(Branch& branch, std::span<const std::int32_t> tokens, std::vector<float>& last,
                 const PrefillGoOn& go_on, PrefillRun* run);
  Status ScorePrompt(Branch& branch, std::span<const std::int32_t> tokens, std::vector<float>& last,
                     const std::function<bool(std::int32_t, std::span<const float>)>& on_row,
                     const PrefillGoOn& go_on, PrefillRun* run);
  Status PreparePrompt(Branch& branch, std::span<const std::int32_t> tokens,
                       std::uint32_t stable_boundary, std::vector<float>& last,
                       std::uint32_t& reused, const PrefillGoOn& go_on, PrefillRun* run, bool fresh,
                       bool resume, std::uint32_t prefix_boundary = 0);
  Status CaptureTurnCheckpoint(Branch& branch, const PrefillGoOn& go_on, bool& stopped,
                               const PromptSession* prompt = nullptr);
  Status ReusePrompt(Branch& branch, std::span<const std::int32_t> tokens, std::uint32_t& reused,
                     bool fresh, bool resume, const PrefillGoOn& go_on, bool& stopped,
                     const PromptSession* prompt = nullptr);
  // The prompt tokens ReusePrompt would keep now, without its effects
  // (ReusablePrefix, with its fresh and resume cases): the live history it
  // continues, or a matching turn checkpoint's boundary; none where it
  // would clear (a stale history that shares a few tokens).
  std::uint32_t ReusableFor(const Branch& branch, std::span<const std::int32_t> tokens, bool fresh,
                            bool resume) const;
  std::expected<std::unique_ptr<PromptSession>, std::string> BeginPrompt(
      Branch& branch, std::span<const std::int32_t> tokens, std::uint32_t stable_boundary,
      bool fresh, bool resume = false, bool scoring = false,
      std::function<bool(std::int32_t, std::span<const float>)> on_row = {},
      std::uint32_t prefix_boundary = 0, std::span<const std::int32_t> side = {},
      std::uint32_t side_first = 0);
  // A prompt unit's side row IDs (PromptSession::side_, rows [past, past +
  // rows)); empty without them.
  static std::span<const std::int32_t> SideOf(const PromptSession* session, std::uint32_t past,
                                              std::uint32_t rows);
  std::expected<std::unique_ptr<GenerationSession>, std::string> BeginGeneration(
      Branch& branch, const std::vector<float>& last, const GenerateOptions& options,
      Generation& out, bool resume = false, std::optional<std::int32_t> chosen = std::nullopt);
  Status Generate(Branch& branch, const std::vector<float>& last, const GenerateOptions& options,
                  Generation& out, bool resume = false);
  Status SaveState(Branch& branch, void* host);
  Status RestoreState(Branch& branch, void* host);
  std::expected<StateSnapshot, std::string> CaptureState(Branch& branch, SnapshotStore& store);
  Status RestoreState(Branch& branch, SnapshotStore& store, const StateSnapshot& snapshot);
  void CheckBranch(const Branch& branch) const;
  void CheckIdleGeneration(const Branch& branch, const PromptSession* prompt = nullptr) const;
  // After a serial unit of `branch` failed: whether only the state's
  // capacity refused it (the state usable); and then whether reclaiming
  // freed capacity for it to run again (set_capacity_reclaim).
  bool CapacityRefused(const Branch& branch) const;
  bool ReclaimFor(const Branch& branch);

  std::uint32_t StepTokenBoundFor(const Branch& branch, std::uint32_t left, bool speculative) const;

  bool ReserveTokens(Branch& branch, std::vector<std::int32_t>& tokens, MemoryCharge& charge,
                     std::size_t capacity);
  void ReleaseTokens(std::vector<std::int32_t>& tokens, MemoryCharge& charge);
  void PublishTokens(Branch& branch, std::vector<std::int32_t>& tokens, MemoryCharge& charge,
                     std::size_t size);

  RequestMemory local_token_memory_{std::numeric_limits<std::uint64_t>::max()};
  RequestMemory* token_memory_ = &local_token_memory_;
  // Declared before `default_branch_` and `extra_branches_` so these remain
  // live when `Branch::~Branch()` publishes any trailing cross-history segment.
  execution::CrossHistoryPool* cross_history_pool_ = nullptr;
  std::string tokenizer_fingerprint_;
  std::vector<std::int32_t> excluded_history_tokens_;
  Branch default_branch_;
  CapacityReclaim capacity_reclaim_;
  RoomReclaim room_reclaim_;
  std::array<std::unique_ptr<Branch>, kMaxBranches - 1> extra_branches_;
  std::uint32_t branch_count_ = 1;
  bool branches_prepared_ = false;
  SpillStats spill_stats_;
  // Restores the branch's spilled state (a prompt's first unit): a clean
  // capacity refusal sets `refused`, the branch still spilled.
  Status RestoreSpilled(Branch& branch, bool& refused);
  Status Spill(Branch& branch, bool set_aside, bool try_store = false, bool may_delete = true);

  std::filesystem::path checkpoint_directory_;
  std::optional<artifact::IdentityPartition> cell_partition_;
  std::string cell_index_;
  ChatAssets::Role role_ = ChatAssets::Role::kChat;
  std::string artifact_content_;
  std::uint64_t checkpoint_serial_ = 0;  // the next kept checkpoint file's
  Clock::duration retention_ = kTurnCheckpointRetention;
  SourceChangeHook source_change_;
  EntryClaimsHook entry_claims_;
  OntoStoreHook onto_store_;
  PrefixEntryHook prefix_entry_;
  PrefixEntryHook scoped_snapshot_;
  ClaimsEndHook claims_end_;
  std::uint64_t entry_forks_ = 0;
  std::uint64_t entry_snapshots_ = 0;         // R5b3: snapshots taken at an input's end
  std::uint64_t scoped_entry_snapshots_ = 0;  // BP-19: snapshots at stable_boundary_
  double entry_snapshot_seconds_ = 0;
  spill::SpillStore* entry_store_ = nullptr;
  memory::SpillWriteBudget* entry_writes_ = nullptr;
  StoreEndedHook store_ended_;
  std::string pair_domain_;
  std::uint32_t pair_rank_ = 0;
  PairAction pair_action_;
  EntryTransferHook entry_transfer_;
  engine::FileTransfers* entry_io_ = nullptr;
  int EntryFd(int fd, bool write) const {
    return entry_transfer_ ? entry_transfer_(fd, write) : fd;
  }
  std::uint64_t entry_restores_ = 0;
  std::uint64_t partial_entry_restores_ = 0;
  // Whole blocks restored from the store (R5b2c): each catalog extent's
  // content generation once restored and its store slot. A later spill of
  // an entry claiming the same extent at that generation with the same
  // bytes (their XXH3-128 the slot's digest: the generation alone does not
  // prove it, entry_spill.cc) binds its key to the slot, so the block is
  // not written again.
  struct RestoredBlock {
    std::uint64_t generation = 0;
    spill::SlotRef slot;
  };
  std::map<catalog::ExtentId, RestoredBlock> restored_blocks_;
  bool turn_checkpoints_ = true;         // set_turn_checkpoints
  bool turn_checkpoint_capture_ = true;  // set_turn_checkpoint_capture
  bool prefix_checkpoints_ = true;       // set_prefix_checkpoints
  std::function<bool(std::uint64_t)> checkpoint_admission_;
  SpillWrites spill_writes_;
  std::list<SharedPrefixCheckpoint> shared_prefix_checkpoints_;
  std::uint64_t next_shared_prefix_handle_ = 1;
  std::uint64_t shared_prefix_capture_bytes_ = 0;
  mutable PrefixBucketTable prefix_index_;
  mutable SharedPrefixTransfers prefix_transfers_;
  std::function<void(std::string_view)> log_;
  void Say(std::string_view text) const {
    if (log_) {
      log_(text);
    }
  }

  // One prompt chunk a unit, run as one wave (RunWave): each unit's result
  // its own.
  Status RunPrefill(std::span<PreparedPrefill> prepared);
  // One plain decode row a unit (greedy on the device where `greedy` and
  // the parts allow).
  void RunPlain(std::span<PreparedGeneration> units);
  // One speculative unit each.
  void RunSpeculative(std::span<PreparedGeneration> units);
  // A head row's logits from a step's outputs (`row` of them), in place: a
  // view of `outputs`, which must outlive it.
  std::expected<std::span<const float>, std::string> LogitsRow(std::span<const std::byte> outputs,
                                                               std::size_t row) const;
  std::expected<std::size_t, std::string> HeadRows(std::span<const std::byte> outputs) const;
  // The decoding orchestrators' drafter cursors follow a slot's positions
  // after anything that changes its state from outside a unit.
  void ResetDrafters(std::uint32_t slot);
  void SyncDrafters(std::span<const engine::DecodeWork> work);
  // A model's history-copy proposals for the position after `history` (or
  // `[...history, ...drafted]` for post-drafter suffix chaining), querying own
  // HistoryIndex and CrossHistoryPool with longest-suffix tie-breaking and
  // media-token boundary guards.
  engine::HistoryProposal HistoryProposalsMatch(Branch& branch,
                                                std::span<const std::int32_t> history,
                                                std::span<const std::int32_t> drafted,
                                                std::size_t want, std::size_t min_match_own = 4,
                                                std::size_t min_match_cross = 4);
  std::vector<std::int32_t> HistoryProposals(Branch& branch, std::span<const std::int32_t> history,
                                             std::uint32_t want);
  void InitCrossHistoryMetadata();
  execution::CrossHistoryKey CrossHistoryKeyFor(const Branch& branch) const;
  void PublishCrossHistory(Branch& branch);
  void PublishCrossHistory(Branch& branch, std::span<const std::int32_t> committed);
  bool SpeculatesFrom(std::span<const std::int32_t> history, Branch& branch,
                      bool need_logits = false);
  // Whether a drafterless unit of `branch` (greedy, or sampled on the device)
  // may have its verify filled to the verify rows (DecodeWork::fill_verify) in
  // a wave of several: its Prepare then reserves a verify's state and tokens
  // even when it proposes nothing, since a wave may promote it to verify its
  // anchor (filled).
  bool FillsVerifyFor(const Branch& branch) const {
    return speculate_ && history_only_ && slots_ > 1 && !branch.HostOnly() &&
           (!sampling(branch) || samples_on_device());
  }
  // Funds `branch`'s history index for `tokens` tokens: `granted` within the
  // token pool's grant only (mid-unit, where the driver must not reclaim).
  // SpeculatesFrom funds it (at a generation step's Prepare, where the pool
  // may grow its grant) for the history it then indexes, so the unit's own
  // proposal finds it funded; only a speculating branch is charged.
  bool FundHistoryIndex(Branch& branch, std::size_t tokens, bool granted);
  // Drops `branch`'s history index and its charge: every release or
  // replacement of its history, and every conversation boundary. `settle`:
  // settle the token pool after (never in the middle of a unit).
  void DropHistoryIndex(Branch& branch, bool settle = true);
  // Releases `branch`'s history and its index.
  void ReleaseHistory(Branch& branch);
  std::uint32_t Slot(const Branch& branch) const { return BranchIndex(branch); }
  Status Built() const;
  engine::DecodingPolicy Policy();

  engine::PagedNode& node_ref_;
  config::ModelEntry entry_;
  std::filesystem::path store_;
  std::filesystem::path spill_;
  std::filesystem::path state_dir_;
  int index_;
  LlmBuild build_;
  StageSpillPlace stage_place_;
  std::string architecture_;

  // Declared before the runner, so it outlives it (LlmBuildParts::keep).
  std::shared_ptr<void> keep_;
  std::uint64_t startup_host_bytes_ = 0;
  std::shared_ptr<engine::ExecutionMetadataAllowance> execution_metadata_;
  engine::RunnerOwner runner_;
  std::optional<base::Sha256Digest> execution_identity_;
  std::optional<engine::WaveComposer> composer_;
  std::optional<engine::DecodingOrchestrator> plain_;
  void CatchUpPrompt(std::span<const engine::PromptCatchUp> chunks);
  std::span<const engine::PromptCatchUp> catching_up_{};
  std::optional<engine::DecodingOrchestrator> speculative_;
  std::optional<engine::AdaptiveDraftPrior> adaptive_draft_prior_;
  std::string adaptive_drafter_kind_;
  void PersistAdaptivePriorForSlot(std::uint32_t slot);
  RuntimeTuningTracker tuning_tracker_;
  std::string tuning_device_fingerprint_;
  RuntimeTuningKey TuningKey() const;
  std::optional<execution::AdaptiveWaveMode> wave_mode_;
  // Both forms alternate at a width with no cost known until it is measured.
  WaveCostExploration wave_exploration_;
  // Sampled waves' costs, measured in each service only (their verify reads
  // logits back, so they cost differently from greedy waves).
  WaveCostExploration sampled_exploration_;
  CalibrationSamples sampled_samples_;
  // The forms a speculative model's generation ran, by width (the report's
  // "waves"): waves in each form, those the cost exploration chose against
  // the policy's choice, and lone steps (width 1).
  struct WaveForms {
    std::uint64_t speculative = 0, plain = 0, explored_speculative = 0, explored_plain = 0;
    std::uint64_t lone_speculative = 0, lone_plain = 0;
    std::uint64_t timed_speculative = 0, timed_plain = 0;  // calibration samples
    std::uint64_t unsteady = 0;  // planned or captured a graph (not timed)
    // Draft-verify members whose verify was full, and those of them the
    // reply's end cut (the policy's samples are the rest).
    std::uint64_t full_members = 0, cut_members = 0;
  };
  std::array<WaveForms, execution::AdaptiveWaveMode::kMaxWidth + 1> wave_forms_{};
  // By greedy/sampled and width, a moving average of steady plain waves'
  // seconds (what a probe's time is charged against).
  std::array<std::array<double, execution::AdaptiveWaveMode::kMaxWidth + 1>, 2>
      plain_wave_seconds_{};
  // Bounded per-(width, context_band) plain-baseline probes for history_only_
  // so VerifyBucketCosts measures bucket 0 on the prewarmed plain decode plan
  // once a b > 0 verify bucket is observed.
  std::array<std::array<std::uint8_t, execution::VerifyBucketCosts::kContextBands>,
             execution::AdaptiveWaveMode::kMaxWidth + 1>
      history_plain_probes_{};
  std::uint64_t complete_waves_ = 0;  // draft-verify waves whose every verify was full
  // An identity of the plans used since `mark` (engine::NextPlanUse; 1
  // when none): a wave's shape for the speed policy's probes
  // (AdaptiveWaveMode::Shaped).
  std::uint64_t PlansUsedSince(std::uint64_t mark) const;
  model::Batching caps_;
  engine::PrefillOptions prefill_;
  std::uint32_t logit_width_ = 0;
  // The rows its device's greedy choices read (LlmBuildParts::
  // choice_vocabulary): the tokenizer's vocabulary below a wider head; 0:
  // every row.
  std::uint32_t choice_vocabulary_ = 0;
  bool device_greedy_ = false;
  bool device_sampling_ = false;  // LlmBuildParts::device_sampling
  bool device_verify_ = false;
  std::uint32_t branch_depth_ = 0;
  std::atomic<std::uint32_t> pair_context_{UINT32_MAX}, pair_slots_{UINT32_MAX};
  std::uint32_t context_margin_ = 0;
  std::vector<engine::DrafterSpec> drafter_specs_;
  LlmBuildParts::ChatSlice chat_;
  std::vector<std::int32_t> chat_stops_;
  mutable std::mutex grammar_vocab_mu_;
  mutable std::weak_ptr<const grammar::VocabularyAdapter::Impl> grammar_vocab_;
  std::uint32_t slots_ = 1;
  std::vector<Branch*> active_branches_;
  std::uint32_t verify_rows_ = 1;
  std::uint32_t drafter_verify_rows_ = 0;
  enum class DraftProposalKind : std::uint8_t {
    kPointMass,
    kSampledDistribution,
  };
  struct DraftProposalMeta {
    DraftProposalKind kind = DraftProposalKind::kPointMass;
    std::int32_t token = -1;
    std::uint64_t position = 0;
    std::size_t logits_offset = 0;
    std::size_t logits_size = 0;
    std::size_t kept_q_offset = 0;
    std::size_t kept_q_size = 0;
  };

  // Per slot: its drafters' cursors to reset before its next speculative
  // unit; and the judge's record of a verify's kept rows' logits, when the
  // unit asked for them.
  std::array<bool, kMaxBranches> reset_{};
  std::array<bool, kMaxBranches> want_rows_{};
  std::array<bool, kMaxBranches> verify_tokens_{};
  // A verify drawn by the device sampler, a record a row (SampSpec).
  std::array<bool, kMaxBranches> verify_sampled_{};
  // With verify_sampled_: the top-k score count requested on the device (0: none).
  std::array<std::uint32_t, kMaxBranches> verify_score_top_{};
  SampledSpeculation sampled_spec_ = SampledSpeculation::kAuto;
  std::array<std::vector<std::vector<float>>, kMaxBranches> verified_rows_{};
  std::array<std::vector<execution::TokenScores>, kMaxBranches> verified_scores_{};
  std::array<std::vector<DraftProposalMeta>, kMaxBranches> draft_proposals_{};
  std::array<std::vector<float>, kMaxBranches> draft_confidences_{};
  std::unique_ptr<execution::DraftCalibrationLog> draft_calibration_;
  struct CloseFile {
    void operator()(std::FILE* file) const noexcept { (void)std::fclose(file); }
  };
  std::unique_ptr<std::FILE, CloseFile> history_probe_;
  // The probe's own index a slot (uncharged: a diagnostic), its last
  // proposal's length and the proposals awaiting their committed tokens.
  struct HistoryProbe {
    execution::HistoryIndex index;
    std::uint32_t length = 0;
    struct Pending {
      std::size_t at = 0;
      std::vector<std::int32_t> tokens;
    };
    std::vector<Pending> pending;
  };
  std::array<HistoryProbe, kMaxBranches> history_probes_;
  BudgetCosts budget_costs_{};
  std::uint32_t speculative_wave_width_ = 0;  // RunSpeculative's units, for the record
  std::uint64_t speculative_waves_ = 0;       // RunSpeculative's serial, for the record
  float min_draft_confidence_ = 0.0f;
  bool has_history_ = false;   // history-copy speculation enabled (drafterless or hybrid)
  bool history_only_ = false;  // drafterless speculation from history copies
  // Per slot, for the wave in hand: its unit verifies its anchor alone (it was
  // promoted into a verify wave without a proposal), whatever its history says,
  // so its rows are its anchor, filled to the verify rows when it is greedy
  // (fill_verify; its Prepare reserved them, FillsVerifyFor), never drafts.
  std::array<bool, kMaxBranches> anchor_only_{};
  // A drafterless unit's history proposals this verify (the rest of a
  // filled verify's rows are filler, DecodeWork::fill_verify).
  std::array<std::uint32_t, kMaxBranches> history_given_{};
  std::array<execution::ProposalSource, kMaxBranches> history_source_{};
  // The draft rows a verify of `rows` rows judged: real drafter + history
  // proposals only, never trailing padded filler rows.
  std::size_t JudgedDrafts(std::uint32_t slot, std::size_t rows) const {
    if (rows < 2) return 0;
    if (has_history_ && history_given_.at(slot) > 0) {
      return std::min<std::size_t>(draft_proposals_.at(slot).size() + history_given_.at(slot),
                                   rows - 1);
    }
    return history_only_ ? std::min<std::size_t>(history_given_.at(slot), rows - 1) : rows - 1;
  }
  // The runner reads back refused device choices' head rows (Setup's
  // ModelRunner::retains_head_rows), and each slot's from its last step.
  bool head_rows_ = false;
  std::array<std::optional<HeadRow>, kMaxBranches> read_rows_{};
  Counts counts_;
  kernels::PlanRecordSink plan_report_sink_;
  engine::RecordingObserver recording_observer_;
};

// Buffer input owns its payment and exact encoded bytes, independently of the
// producer's lifetime. Layout is explicit: row-major [image row, channel].
enum class ImageNoiseLayout : std::uint8_t { kRowsChannels };
struct ImageNoise {
  engine::HostBuffer bytes;
  format::Encoding encoding = format::Encoding::kBF16;
  ImageNoiseLayout layout = ImageNoiseLayout::kRowsChannels;
};
// One serial image request. Zero dimensions/steps keep the model settings;
// absent buffer/path keeps the configured seed input. No count accumulation.
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct ImageInput {
  std::string_view prompt;
  std::uint32_t width = 0, height = 0, steps = 0;
  std::uint32_t num_frames = 1, fps = 24;
  std::optional<std::uint64_t> seed{};
  std::filesystem::path noise{};
  std::optional<ImageNoise> noise_buffer{};
  // Optional encoded reference images (PNG/JPEG bytes) for image editing (P7a).
  std::span<const std::vector<std::uint8_t>> reference_images{};
  // Explicit quality/export observer only. Empty leaves timing unobserved.
  std::filesystem::path output{};
};
// NOLINTEND(readability-redundant-member-init)

// An image pipeline (its serving adapter: engine_image.h).
class Image : public Served {
 public:
  bool llm() const override { return false; }
  // Called outside the request lease, before activation/execution or after
  // a completed generation. Legacy adapters may retain their
  // registered-request restriction.
  virtual Status PrepareRequest(const ImageInput& input) {
    (void)input;
    return std::unexpected("this image adapter cannot replace its registered request");
  }
  // A batch of images generated as one (slice IMGB): each its own prompt,
  // seed or noise and output, one size and step count, at most
  // batch_capacity(); its denoising steps run every member at once, and
  // Finish's hash is each member's pixels' SHA-256 in order, comma-separated.
  // One input is PrepareRequest.
  virtual Status PrepareBatch(std::span<const ImageInput> inputs) {
    if (inputs.size() == 1) return PrepareRequest(inputs.front());
    return std::unexpected("this image adapter generates one image at a time");
  }
  // The most images one batch takes (its graphs' owners).
  virtual std::size_t batch_capacity() const { return 1; }
  // Whether this pipeline can execute image-conditioned edit requests.
  virtual bool supports_edits() const { return false; }
  // Whether one denoising wave may mix prompts of different token lengths
  // (joint attention mask or fixed-length prompt padding).
  virtual bool supports_mixed_prompt_batch() const { return true; }
  // Whether this pipeline runs a built-in guidance schedule rather than
  // unguided CFG=1.0 (refuses explicit guidance_scale overrides).
  virtual bool uses_preset_guidance() const { return false; }
  // Whether this pipeline generates video (/v1/videos) rather than still images.
  virtual bool is_video() const { return false; }
  // Encode and the first denoising step (the swap table's endpoint); its
  // noise prediction's SHA-256.
  virtual Status FirstOutput(std::string& sha) = 0;
  // The remaining steps and the decoder; the RGBA pixels' SHA-256.
  virtual Status Finish(std::string& sha) = 0;
  // NOLINTNEXTLINE(performance-unnecessary-value-param)
  virtual Status Finish(std::string& sha, std::function<bool()> should_continue) {
    if (should_continue && !should_continue()) {
      if (auto abandoned = Abandon(); !abandoned) {
      }
      return std::unexpected("cancelled");
    }
    return Finish(sha);
  }
  // Ends a generation stopped after its first output without finishing it
  // (the swap table's B, whose endpoint is that output): the next
  // FirstOutput starts a generation again and a request may be prepared.
  // Nothing in flight; a completed or unstarted generation is unchanged.
  virtual Status Abandon() = 0;
  // Where the adapter reports what it does not refuse for (the server's log).
  virtual void set_log(std::function<void(std::string_view)> log) { log_ = std::move(log); }

 protected:
  std::function<void(std::string_view)> log_observer() const { return log_; }
  void Log(std::string_view text) const {
    if (log_) log_(text);
  }

 private:
  std::function<void(std::string_view)> log_;
};

// The reclaim order's candidates for `model`'s idle conversations
// (Server::Reclaim): each idle branch (BranchIdle) with resident state,
// but `spare` (a request's chosen branch, which admission must not spill
// for its own room), its restore cost a spill of what changed and a
// restore at the rates given, or its recomputation when it is dropped
// instead (larger than the whole spill budget, or any with a budget of 0).
// One that can only be dropped while a continuation holds it is no
// candidate: its drop is refused, so it would give nothing back.
struct IdleStateRates {
  double spill_rate = 0;    // bytes a second
  double restore_rate = 0;  // bytes a second
  // `[memory] spill_budget_gib`: state larger is dropped, not spilled, and
  // recomputed at its next turn (all of it with a budget of 0).
  std::uint64_t spill_budget = std::numeric_limits<std::uint64_t>::max();
  // Whether a spill of `sizes` (Llm::SpillSizesOf, sized once by its
  // caller) is worth its writes and within the write budget, and fits the
  // spill budget by its file, and what the spilled conversations it deletes
  // then cost (Server::SpillRoomSeconds); unset, any spill within
  // spill_budget fits at no further cost.
  using SpillRoom = std::function<std::optional<double>(
      const Llm::Branch& branch, const engine::LiveState::SpillSizes& sizes)>;
  // NOLINTNEXTLINE(readability-redundant-member-init)
  SpillRoom spill_room = {};
};
// One model a room ask may spill from (Server::RelieveRoom): every active
// model's (co-resident placements, M6 P4), each priced at its own rates.
struct RoomOwner {
  Llm* model = nullptr;
  std::uint32_t owner = 0;
  IdleStateRates rates;
  bool connected_realtime = false;
};
// A room ask's victim: one model's idle conversation.
struct RoomVictim {
  Llm* model = nullptr;
  Llm::Branch* branch = nullptr;
};
// A room ask's victims (Server::RelieveRoom, D3a-j): the owners' idle
// conversations that spill exactly (Llm::SpillsIdle), in the reclaim
// order's priority within their kind (memory::ReclaimOrder: reuse chance
// and idle time, the least recently used first) across all of them, each
// taken while `fits` admits the spills chosen so far plus its whole state
// (what its spill adds to the spill budget), until what their spills free
// (Llm::SpillSizesOf) covers `needed`. Empty when they cannot cover it (all
// of it or nothing).
std::vector<RoomVictim> RoomVictims(std::span<const RoomOwner> owners, std::uint64_t needed,
                                    const std::function<bool(std::uint64_t)>& fits);
// One model's (above, its conversations alone).
std::vector<Llm::Branch*> RoomVictims(Llm& model, std::uint32_t owner, std::uint64_t needed,
                                      const IdleStateRates& rates,
                                      const std::function<bool(std::uint64_t)>& fits);
// The node's catalog occupancy in its domain (Total, as the budget counts
// it); nullopt when the node cannot be asked.
std::optional<std::uint64_t> CatalogOccupancyOf(engine::PagedNode& node, catalog::DomainId domain);
std::optional<std::uint64_t> CatalogOccupancy(engine::PagedNode& node);
// Filters reclaim candidates emitted from `first` onward to match the target
// domain on discrete GPUs (`!unified`). On unified memory, all candidates stay.
inline void FilterReclaimCandidatesForDomain(std::vector<memory::ReclaimCandidate>& candidates,
                                             std::size_t first, bool unified, bool host_reclaim) {
  if (unified || first >= candidates.size()) return;
  const auto keep_end =
      std::remove_if(candidates.begin() + static_cast<std::ptrdiff_t>(first), candidates.end(),
                     [host_reclaim](const memory::ReclaimCandidate& c) {
                       const bool is_host_only =
                           !c.in_device_domain && (c.kind == memory::ReclaimKind::kPlan ||
                                                   c.kind == memory::ReclaimKind::kTokenHistory);
                       return host_reclaim ? !is_host_only : is_host_only;
                     });
  candidates.erase(keep_end, candidates.end());
}
// Runs one reclaim `step` and credits what it actually freed: the drop in
// `node`'s catalog occupancy across it. None of a state already out of
// residence (counted state the node evicted unspilled: ResidentStateBytes
// still counts it), none of blocks other holders keep. `step` returns
// nullopt when nothing went (credited nothing, unmeasured), else what to
// credit only when occupancy cannot be measured (no node, or it cannot be
// asked).
std::uint64_t MeasuredFree(engine::PagedNode* node,
                           const std::function<std::optional<std::uint64_t>()>& step);
// Spills `victims` in order with `spill` (Llm::SpillIdle when empty),
// stopping at the first that fails (a spill that fails part way drops that
// conversation, Llm::SpillIdle); earlier spills stay. What it freed, each
// spill or drop credited as MeasuredFree measures it on the victim's node
// (its counted ResidentStateBytes only when that cannot be measured).
std::uint64_t SpillForRoom(std::span<const RoomVictim> victims,
                           const std::function<Status(Llm::Branch&)>& spill = {});
std::uint64_t SpillForRoom(Llm& model, std::span<Llm::Branch* const> victims,
                           const std::function<Status(Llm::Branch&)>& spill = {});
// One spill Server::DeleteSpilledPast may delete for room: a restored
// conversation's retained files (released, its state kept) or a spilled
// conversation, its bytes as SpilledBytes counts them, and what deleting it
// costs (a deleted conversation's recomputation).
struct SpillVictim {
  bool conversation = true;
  Clock::time_point used;
  std::uint64_t counted = 0;
  double seconds = 0;
};
// DeleteSpilledPast's order over `victims` (retained files first, then
// conversations, the least recently used first) until `extra` more bytes
// fit beside `spilled` and the held `checkpoints` within `budget`
// (TurnCheckpointFits): what those deletions cost, or nullopt when even all
// of them leave too little room.
std::optional<double> SpillRoomCost(std::vector<SpillVictim> victims, std::uint64_t spilled,
                                    std::uint64_t checkpoints, std::uint64_t budget,
                                    std::uint64_t extra);
void AddIdleStateCandidates(Llm& model, std::uint32_t owner, bool running, const Llm::Branch* spare,
                            const IdleStateRates& rates,
                            std::vector<memory::ReclaimCandidate>& out);

// What Server::SpilledBytes counts as spilled, now or as a swap about to
// run will leave it: `out` (the resident model, its conversations about to
// be written back) counted whole, as a swap's write-back is; `in` (the
// model coming in) counted as resident, only what the reclaim order
// spilled of it, and none of its conversations deleted for the budget
// (what it brings back stops counting once it is resident).
struct SpillView {
  const Served* out = nullptr;
  const Served* in = nullptr;
  // The co-resident models a swap sends out beside `out` (M6 P4), counted
  // whole as it is.
  std::span<Served* const> retiring = {};
  bool Out(const Served* m) const {
    return m != in && (m == out || std::ranges::find(retiring, m) != retiring.end());
  }
  // The conversation about to spill: the files it kept past its last
  // restore are part of the whole state the caller's `extra` counts, so
  // they are neither counted again nor released to make its room.
  const Llm::Branch* spilling = nullptr;
  // The outgoing model's conversations a swap will drop, not write back
  // (the spill write budget refuses them): only their files on disk count.
  const std::set<const Llm::Branch*>* dropping = nullptr;
};

// Whether `needed` bytes are free (`free`, unknown: yes), or `reclaim` of
// the shortfall frees all of it (Server::RoomFor's rule).
bool RoomFor(std::uint64_t needed, std::optional<std::uint64_t> free,
             const std::function<std::uint64_t(std::uint64_t)>& reclaim);

// The node with the configured models on it.
// NOLINTNEXTLINE(clang-analyzer-optin.performance.Padding)
namespace pair {
class Service;
}
class Server {
  friend class pair::Service;
  friend struct ServerTestAccess;

 public:
  Server(const config::NodeConfig& config, const config::RuntimeRoles& roles,
         const ServingOptions& options, std::FILE* log);
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;
  Server(Server&&) = delete;
  Server& operator=(Server&&) = delete;
  ~Server();

  // Registers every configured model (above), and with `snapshot` enables
  // a lazy pinned copy of initialized LLM state (snapshot()), for
  // a check that saves a state and puts it back. Once.
  Status Start(bool snapshot);
  pair::Service* pair_service() const { return pair_service_; }
  // Called by Start after each step that made progress (a model set up, a
  // kept conversation checked): the service tells its manager to extend
  // its start timeout (EXTEND_TIMEOUT_USEC), so a slow start is never cut
  // short while one that stops making progress still is. Before Start.
  void set_start_progress(std::function<void()> progress) { start_progress_ = std::move(progress); }
  std::expected<base::Sha256Digest, std::string> SnapshotDigest() const;
  Status SaveSnapshot(Llm& model);
  Status RestoreSnapshot(Llm& model);
  // Every model's memory released and the node torn down. Once; the
  // destructor stops the node's threads if it never ran.
  Status TearDown();

  Served* Find(std::string_view name);
  void SetRealtimePinnedModels(std::vector<std::string> models) {
    std::set<std::string> next(models.begin(), models.end());
    const std::scoped_lock lock(realtime_mutex_);
    realtime_models_.swap(next);
  }
  std::set<std::string> RealtimeModels() const {
    const std::scoped_lock lock(realtime_mutex_);
    return realtime_models_;
  }
  std::span<const std::unique_ptr<Served>> models() const { return models_; }
  // The model that runs: the one last activated (its record active), or
  // none. Others may be active beside it (active_models()).
  Served* resident() const { return current_; }
  // Every model whose record is active (co-resident placements, M6 P4), the
  // least recently activated first; the resident one among them.
  std::span<Served* const> active_models() const { return active_; }
  // Concurrent cohorts (M6 P4b, D-144): the models whose cohorts run as
  // lanes beside one another (runtime/service_backend.h), each on its own
  // workspace with its own request on its stream. A model in a lane runs
  // (Runs) for the reclaim order (its weights, plans' floor and parked state
  // are not taken), for the weight-file reserve and for every activation: a
  // co-resident activation keeps its request open, and one that does not fit
  // beside the other lanes is refused rather than sending them out. On the
  // driver between completed units. Without concurrent cohorts
  // (overlapped_lanes off) BeginLane records nothing: InLane is false and
  // Runs is the resident model alone, as in P4a.
  void BeginLane(Served& m);
  void EndLane(Served& m);
  bool InLane(const Served& m) const { return std::ranges::find(lanes_, &m) != lanes_.end(); }
  bool Runs(const Served& m) const { return &m == current_ || InLane(m); }
  // Whether `m`'s lane runs its next unit without an activation (RunLane):
  // it is the resident model, or an active one in a lane whose request on its
  // stream is open (its closure leased, so resident).
  bool LaneReady(Served& m) const;
  // Makes `m` (LaneReady) the model that runs, at a completed unit and
  // without an activation: nothing of either model moves or is checked
  // again. The previous one's work in flight stays in flight (each lane's on
  // its own stream over its own workspace), and its request stays open.
  Status RunLane(Served& m);
  // Opens the request on the resident model `m`'s stream (its closure
  // leased) once its lane's swap unit made it resident while other lanes run,
  // so it stays LaneReady when the next lane's unit runs: a lane's request
  // otherwise begins only at its first device unit (SelectRequestBranches).
  Status OpenLane(Served& m);
  // Whether concurrent cohorts may run (ServingOptions::overlapped_lanes):
  // each LLM beside another has a workspace of its own then.
  bool overlapped_lanes() const { return own_workspaces_; }

  // Model lifecycle (M5-10): compact installed-model index cache, shallow
  // startup scan, background registration state, and idle detail drop.
  const ModelLifecycleRegistry& lifecycle() const { return lifecycle_; }
  ModelLifecycleRegistry& lifecycle() { return lifecycle_; }
  ModelLifecycleTelemetry lifecycle_telemetry() const { return lifecycle_.telemetry(); }
  ModelRegistrationState RegistrationState(std::string_view name) const;
  std::optional<RegistrationRefusal> CheckRegistrationReady(std::string_view name) const;
  bool DropIdleModelDetail(std::string_view name);

  // Makes `m` the resident model (above); `parts` gets a swap's parts, or
  // with nothing resident the first load's (evict and restore 0).
  // `spill_state` false keeps the outgoing LLM's state resident (0
  // context); by default it is spilled when the LLM holds a conversation.
  Status Activate(Served& m, SwapParts& parts, std::optional<bool> spill_state = {});
  // Nonblocking observation of this activation's owned evictions. Other
  // activations can run meanwhile; counters and the terminal timestamp are
  // captured at the owned events, not when a response reads them.
  std::expected<bool, std::string> PollSwap(SwapParts& parts);
  // Commands/benchmarks explicitly wait for this measurement alone. The
  // service uses PollSwap between units and never waits for reporting.
  Status FinishSwap(SwapParts& parts);
  // Completes an early-committed grouped swap (M6 P5c2), awaiting remaining
  // layer groups, validating places, and running UndoSwap if a later group
  // failed. No-op returning {} if no swap is in flight.
  Status FinishInFlightSwap();
  bool has_in_flight_swap() const noexcept { return in_flight_swap_ != nullptr; }
  bool has_in_flight_swap_for(const Served& m) const noexcept;
  catalog::Closure in_flight_committed_prefix() const;
  std::vector<catalog::ExtentId> in_flight_deferred_extents() const;
  std::size_t last_swap_slices_run() const noexcept { return last_swap_slices_run_; }
  // Test hook (M6 P5c2): deterministically fails the first post-commit layer
  // group immediately after early commit to test serving UndoSwap unwind.
  void SetFailAfterCommitForTest(bool fail) noexcept { fail_after_commit_for_test_ = fail; }
  // `body` as one request of `m` (D-093): its closure leased once, every
  // job of `body` a step under it.
  // `capacity_refused`, if given, is true only when the request was refused
  // for room before it opened (the default slot's initial state could not be
  // made resident): `body` never ran and nothing is held, so the caller may
  // relieve (RelieveRefusedState) and call again.
  Status InRequest(Served& m, const std::function<Status()>& body,
                   bool* capacity_refused = nullptr);
  // A cooperative cohort retains one stream lease between completed units.
  // The selected branch set can change only at such a boundary. The caller
  // ends this lease before changing models or freeing the cohort owner.
  Status SelectRequestBranches(Llm& model, std::span<Llm::Branch* const> active);
  Status EndRequestBranches(Llm& model);
  struct ReferenceRetirement {
    Status result;
    bool references_retired = false;
  };
  // After completed prompt/generation settlement, with the complete active
  // union selected. A queued no-op job records and waits for a stream fence.
  // Success of that explicit fence proves reference retirement; an ordinary
  // error from another operation, or cohort health, does not. End the stream
  // request only for the last owner; peers keep their selected state leases.
  ReferenceRetirement RetireRequestBranches(Llm& model, bool last_owner);
  // The node's one reclaim order (memory/reclaim.h; D-055 as amended
  // 2026-10-02; docs/retention-policy.md#victims-spill-and-exhaustion):
  // everything that can give memory back, whoever holds it (every model's
  // plans and graphs, and with `states` the resident model's idle
  // conversations' state, spilled), the kinds cheapest to restore a byte
  // first by their measured costs, least recently used within a kind,
  // until `needed` bytes are freed. On the driver's thread between
  // completed units (or from a charge inside a step, which it spares); the
  // freed heap returned to the system. Returns what it freed; `why` names
  // the occasion in its log line (counts and bytes only, D-014).
  // Kept zeroed state backing (ReleaseKept) goes first, up to `needed`,
  // and stays released even when the rest cannot be covered (the return
  // is then short of `needed`, which every caller re-checks).
  // `running`: the model about to run (the resident one by default),
  // whose in-use floor is never taken (memory::ProtectFloor: its most
  // recently used plans with their graphs, within its plan_floor_bytes) and
  // whose other plans and graphs go last within their kinds. All of it or
  // nothing: when the order cannot free `needed`, nothing is taken (the
  // caller waits or refuses), and no more than `needed` is taken
  // (candidates are whole), but for one case (memory::RunReclaim): a victim
  // that gives back less than it counted (held, or gone meanwhile) has the
  // order select again for the rest without it, and if the rest cannot be
  // covered, what was taken before stays taken and less than `needed` is
  // returned (every caller compares, and waits or refuses as for nothing).
  // No candidate is offered that its owner would refuse (an idle
  // conversation that can only be dropped while a continuation holds it).
  // With `below_kind` (an optional charge of that kind, a graph's capture),
  // only what costs less to restore than it. `partial` (pressure from
  // outside): whatever part of it the order has.
  std::uint64_t Reclaim(std::uint64_t needed, bool states, std::string_view why,
                        const Served* running = nullptr,
                        std::optional<memory::ReclaimKind> below_kind = std::nullopt,
                        bool partial = false, const Llm::Branch* spare = nullptr,
                        std::uint64_t token_incoming = 0,
                        std::span<const catalog::ExtentId> protect = {},
                        PendingWeightEvictions* pending = nullptr, bool allow_weights = true,
                        bool host_domain = false, bool ordinary_only = false);
  // Whether the resident model has `needed` bytes of the budget for another
  // request slot's state (docs/runtime-serving.md#request-slots): free now,
  // or freed through the reclaim order (Reclaim with idle state, all of it
  // or nothing), never spilling `spare` (the branch the request is about to
  // continue or clear). On the driver's thread between completed units. An
  // unreadable budget says yes: the cohort's capacity policy still governs.
  bool RoomFor(std::uint64_t needed, std::string_view why, const Llm::Branch* spare = nullptr);
  // Between units and when idle (the chat route's driver): spilled
  // conversations past `[memory] retention_hours` deleted, and past
  // `spill_budget_gib` the least recently used deleted first; and when
  // memory from outside presses (PressureTrim: MemAvailable under its low
  // mark, or a full memory stall), one reclaim of what would restore its
  // target headroom, spaced by a growing back-off while it persists; and
  // each model's newly measured calibration recorded (RecordCalibrations).
  void Maintain();
  // While the node is idle (the chat route's driver, nothing running or
  // queued): the resident model's deferred prewarm, if its activation left
  // one (ServingOptions::deferred_prewarm), stopping before the next item
  // once `stop` says work arrived; what it built stays, the rest waits for
  // the next idle time. A prewarm that fails recovers the model (it loads
  // whole at its next activation), as a failed swap's would not serve it.
  void RunDeferredPrewarm(const std::function<bool()>& stop);
  bool prewarm_deferred() const { return deferred_prewarm_ != nullptr; }
  // M6 P5b4: deferred drafter paging after target commit.
  // AdvanceDeferredDrafter is safe at completed step boundaries (starts async
  // load once after first token; non-blocking poll thereafter; validates and
  // re-enables speculation once resident). RunDeferredDrafter waits in short
  // slices while idle until done or `stop()` returns true.
  void AdvanceDeferredDrafter(Served& m);
  void RunDeferredDrafter(const std::function<bool()>& stop);
  void CancelDeferredDrafter();
  bool drafter_deferred() const { return deferred_drafter_ != nullptr; }
  // Writes each model's calibration record when its uses measured a value
  // it did not have (calibration.h), in force from the next registration.
  // Also at teardown.
  void RecordCalibrations();
  // What a swap to `m` pages in beyond what it evicts and the budget's free
  // room: reclaimed before the swap (its plans and graphs; the outgoing
  // state is spilled by the swap itself).
  Status MakeRoomForSwap(Served& m, std::span<const catalog::ExtentId> out,
                         PendingWeightEvictions* pending = nullptr);
  // MakeRoomForSwap's sizing, inside a node_.Call: the occupancy with what
  // of `m`'s closure is missing charged (`need`: past the budget), what of
  // `out` is resident (`credit`, each extent once: `counted`), an earlier
  // activation's evicting bytes but `m`'s own, and `m`'s closure's bytes
  // already resident and to come in, by how: weights read from the
  // artifact, state restored from spill, the rest (workspace, runtime)
  // created afresh. Refuses a stale closure.
  struct SwapRoomSize {
    std::uint64_t need = 0;
    std::uint64_t credit = 0;
    std::uint64_t evicting = 0;
    std::uint64_t resident = 0;
    std::uint64_t read = 0;
    std::uint64_t restored = 0;
    std::uint64_t created = 0;
    catalog::Occupancy occupancy;  // as sized
    std::set<catalog::ExtentId> counted;
  };
  Status SizeSwapRoom(const Served& m, std::span<const catalog::ExtentId> out, SwapRoomSize& size);
  // After a swap from `out` to `in` failed partway: what of `in` came in
  // (its weights and state) evicted again and `out` loaded back whole, so
  // `out` stays resident and usable; an error when that could not be done
  // either (no model is then resident: the next activation loads one whole).
  Status UndoSwap(Served& out, Served& in, std::span<const catalog::ExtentId> preexisting = {});
  // Evicts a model's resident weights and conversation state (state
  // written back), never the shared workspace or its own pinned memory.
  // `evicted`, if given, gets how many resident extents it sent out.
  Status EvictPaged(Served& m, bool weights = true, std::uint64_t* evicted = nullptr);
  // The resident extents of the pageable shared workspace that `in`'s
  // closure does not name: what only the models going out used, which an
  // activation of `in` evicts with them (engine/paged_node.h MapWorkspace).
  std::expected<std::vector<catalog::ExtentId>, std::string> SpareWorkspace(const Served& in);
  // Weight files (engine/paged_node.h, SetActive): a model's are open only
  // while it is active, which is while it is resident and, during its
  // Activate, from the start. ActivateFiles opens `m`'s (each checked
  // against its installed manifest's size; the first refusal returned,
  // none left open), first closing the files of active models that are not
  // running, the least recently activated first, while `m`'s would pass the
  // weight-file reserve (ServingOptions::diagnostic_weight_file_reserve) or
  // an open is refused: such a model stays active with its weights and
  // state, and its next activation opens them again (nothing else reads its
  // weights while it does not run). DeactivateIdleModels marks every model
  // but the active ones inactive, closing its files once no read uses them.
  Status ActivateFiles(const Served& m);
  void DeactivateIdleModels() { DeactivateIdleModels(RealtimeModels()); }
  void DeactivateIdleModels(const std::set<std::string>& keep_detail);
  Status RecordWeightUse(Served& m);
  // Evicts resident kept zeroed state backing (Model::kept_state) until
  // `needed` bytes are freed, other models' before `last`'s: no contents,
  // so the cheapest of reclaims. The bytes it freed.
  std::uint64_t ReleaseKept(std::uint64_t needed, const Served* last,
                            std::span<const catalog::ExtentId> protect = {});
  // What ReleaseKept would evict, in its order: listed, not evicted.
  struct KeptBacking {
    std::vector<catalog::ExtentId> extents;
    std::uint64_t bytes = 0;
  };
  std::expected<KeptBacking, std::string> ListKeptBacking(
      std::uint64_t needed, const Served* last, std::span<const catalog::ExtentId> protect = {});
  // Node diagnostics (M6 D1; runtime/node_diagnostics.h,
  // docs/runtime-serving.md#node-diagnostics), on the driver's thread
  // between completed units. The reclaims taken so far, each with why its
  // victims were chosen (bounded: memory::ReclaimLog).
  const memory::ReclaimLog& reclaim_log() const { return reclaim_log_; }
  // The node's memory and every model's residency, now.
  NodeStatusReport DescribeNode();
  // What activating `m` now would do: its path (resident, beside the
  // active models, a swap, a first load), what goes out and what the
  // reclaim order would take for the rest, from the activation's own
  // sizing and selection (Activate, MakeRoomForSwap), none of it taken,
  // as the budget stands (shared mode's raise toward the configured budget
  // before a swap is not modelled).
  std::expected<ActivationWhatIf, std::string> WhatIfActivation(Served& m);
  // What admitting a new conversation of `tokens` prompt tokens on the
  // running model `m` would take: its state's room in the budget, free or
  // through the reclaim order (RoomFor's, none of it taken). Changes
  // nothing: the retention sweep admission's reclaim runs first is not run;
  // the entries it would end are the order's first (stale) candidates.
  std::expected<RequestWhatIf, std::string> WhatIfRequest(Llm& m, std::size_t tokens);
  // One step of an explicit warm job (D-041, M6 W2; warm_jobs.h): reads
  // `m`'s absent weight extents, in their order, through the ordinary
  // page-in path (PagedNode::Load, its weight files open for the step), up
  // to `chunk_bytes` (the first one alone when it is larger) and only into
  // the budget's free room now: it never evicts or reclaims anything for
  // room (D-007), and what it read stays as unheld cache, the reclaim order's
  // inactive weights while `m` is not active. `chunk_bytes` 0 sizes only.
  // On the driver's thread while idle (no request open); an absent extent
  // that does not fit ends it (kNoRoom), or waits for releases in flight that
  // would make the room (kWaiting). Memory pressure from outside leaves no
  // room (PressureTrim would take it back). Warming is not use: `m`'s
  // weight-use stamp (the reclaim order's LRU) is left as it was.
  std::expected<WarmStepReport, std::string> Warm(Served& m, std::uint64_t chunk_bytes);
  // Restores a saved/spilled conversation state identified by
  // `conversation_handle` into free room (never evicting for room, D-007).
  // Returns true if the conversation state is resident/warmed, false if no
  // matching entry exists on `m`, or an error on failure/insufficient room.
  std::expected<bool, std::string> WarmConversation(Served& m, std::string_view conversation_handle,
                                                    std::string_view principal_scope = {});
  // Explicitly unloads an idle model's resident weights and state (spilling
  // idle LLM conversations first when policy admits). Returns "busy" if the
  // model has active requests in flight (409 Conflict), or "not found" if
  // `alias` is not configured.
  std::expected<api::ReleaseReport, std::string> UnloadModel(std::string_view alias);
  // `[memory] retained_state_gib` in force: the configuration's, or the
  // management API's override (nullopt: the configuration's again) until
  // the process ends. A lower cap trims the entries now (the sweep).
  std::uint64_t retained_state_gib() const;
  bool retained_state_overridden() const { return retained_state_gib_override_.has_value(); }
  // Tests only: S_spill as if `[memory] spill_budget_gib` and the
  // filesystem left `bytes` (the entry store's own capacity unchanged).
  void SetSpillBudgetForTest(std::uint64_t bytes) { spill_budget_ = bytes; }
  void SetRetainedStateGib(std::optional<std::uint64_t> gib);
  // D-102's hang recovery. FenceModel: the model's stream fenced, any
  // request still open on it ended first: proof that nothing it queued
  // still runs (a fence that never completes is the hang ladder's to
  // escalate). RecoverModel, rung 2, after a hang's cancellation drained:
  // fenced, the fence acknowledged by its runner (PagedNode::
  // RecoverAfterFence: unproven steps and routes no longer refuse its
  // next steps), recovered in place (Served::RecoverInPlace) and evicted, its
  // weights and the state it kept written back, so its next activation
  // loads it whole; an error when nothing less than a restart frees it.
  Status FenceModel(Served& m);
  Status RecoverModel(Served& m);
  // Whether the node can go on after a failed activation (its scheduler has
  // not faulted): the failure is then the request's alone (D-102, recovery
  // first); otherwise the service stops for its supervisor's restart.
  bool NodeHealthy();
  // Spilled conversations deleted, the least recently used first, until
  // what is spilled, retained checkpoints and `extra` more fit `[memory]
  // spill_budget_gib` (eligible checkpoint caches yield first); false
  // if they still would not with every deletable one gone, and then none is
  // deleted. With `older_than`, only those last used before it (a
  // conversation kept for `extra` never displaces a more recent one).
  // SpillBudgetFits: whether it would return true, deleting nothing (a
  // swap asks before it makes room, and deletes only once the room is
  // made).
  // Turn checkpoints, the oldest first, deleted until they fit `[memory]
  // spill_budget_gib` beside the spilled conversations (which come first:
  // a checkpoint lost costs a rewind's recomputation at most). Only an idle
  // conversation's that no request holds. Also admits `extra` padded bytes
  // before a capture: false skips it if held state leaves too little room.
  // Driver-only, as captures and spills are. An admitted capture holds
  // disk capacity through staging, copies and publication, so synchronous
  // reclaim cannot spend its capacity on a state spill meanwhile.
  bool TrimTurnCheckpoints(std::uint64_t extra = 0, SpillView view = {});
  // All padded checkpoint files and in-flight disk capacity, or just
  // those no trim can remove (active or continuation-held). Spill admission
  // accounts for the latter before deleting anything and for all remaining
  // files and capacity before writing.
  std::uint64_t TurnCheckpointBytes(bool held_only = false);
  bool KeepWithinSpillBudget(std::uint64_t extra, SpillView view = {},
                             std::optional<Clock::time_point> older_than = std::nullopt);
  bool SpillBudgetFits(std::uint64_t extra, SpillView view = {},
                       std::optional<Clock::time_point> older_than = std::nullopt);
  // KeepWithinSpillBudget's deletions without its check first: as many as
  // it takes, or all it may when even that is not enough (Maintain's trim
  // of a budget passed, by state a request holds or a lowered budget).
  bool DeleteSpilledPast(std::uint64_t extra, SpillView view = {},
                         std::optional<Clock::time_point> older_than = std::nullopt);
  // Each spilled conversation the budget may delete (idle, no request
  // holding it, never `view.in`'s, last used before `older_than` when
  // given) with what it counts on disk as SpilledBytes(view) does; and,
  // `retained`, each such resident conversation's spill files kept past
  // its restore, which go (Llm::ReleaseRetainedSpill) before any spilled
  // conversation is deleted.
  void ForEachDeletableSpill(SpillView view, std::optional<Clock::time_point> older_than,
                             const std::function<void(Llm& model, Llm::Branch& branch,
                                                      std::uint64_t counted, bool retained)>& each);
  // Each entry on the entry store the budget may delete beside them (R5b2c:
  // spilled, last used before `older_than` when given), with its last use
  // on this clock, the bytes its end frees after those before it (least
  // recently used first, the budget's order: SpillStore::FreedInOrder) and
  // the seconds its tokens' recomputation costs.
  void ForEachDeletableStoreEntry(
      std::optional<Clock::time_point> older_than,
      const std::function<void(spill::EntryId id, Clock::time_point used, std::uint64_t counted,
                               double seconds)>& each);
  // What spilling `extra` more bytes costs besides its own write and
  // restore (C3, the reclaim order's price): the recomputation of the
  // spilled conversations DeleteSpilledPast would delete to make room, in
  // its order; nullopt when even deleting every one leaves too little, so
  // the state would be dropped instead.
  std::optional<double> SpillRoomSeconds(std::uint64_t extra, SpillView view = {});
  // What every model's spilled conversations hold on disk now (or as
  // `view` will leave them).
  std::uint64_t SpilledBytes(SpillView view = {});

  engine::PagedNode& node() { return node_; }
  MemorySampler& memory() { return memory_; }
  bool handoff() const { return handoff_; }
  void set_handoff(bool on) { handoff_ = on; }
  std::uint64_t budget() const { return budget_; }
  // Retention entries (M6 R4; runtime/retention_serving.h): the node's
  // index, release ledger and the claims their entries hold. Set at Start.
  ServingRetention* retention_entries() {
    return retention_entries_ ? &*retention_entries_ : nullptr;
  }
  // M_state, the most distinct bytes entries' claims may hold
  // (retention-policy.md "Bounds and defaults"): the dynamic ceiling
  // B - F - J - max_m(R_m + E_m), never below 0 (J, the spill zone and the
  // checkpoints' staging, is inside F here), within `[memory]
  // retained_state_gib` (default 16 GiB).
  std::uint64_t RetainedCap() const;
  // Ends the entries whose snapshot restore points' turn checkpoints or
  // live endpoints their branches no longer hold (ServingRetention::Verify):
  // before every lookup and at maintenance.
  void VerifyRetentionEntries();
  // R5b2c: the entries the entry store adopted at its start (kept by an
  // earlier process, keep_across_restart) registered in the retention
  // index, each its own lineage; one that does not describe itself as its
  // record does, or whose artifact no model here serves, removed.
  void AdoptSpilledEntries();
  // R5b2c: retained entries whose claims hold their whole state, spilled
  // onto the entry store where the value gate and the write budget admit
  // them (Llm::PrepareEntrySpill, WriteEntrySpill), their claims then dropped; the others ended
  // for why (spill full, write budget). `view` is the caller's (a swap's
  // or an eviction's: its write-backs to come count in S_spill, the
  // incoming model's spills are not deleted for room). The entries spilled.
  std::size_t SpillEntries(Llm& owner, std::span<const EntryVictim> victims, bool pressure,
                           SpillView view = {});
  // One of them (`entry` its index record): nullopt once it is on the
  // store (its claim dropped, ServingRetention::Spilled); kNone when it
  // ended while room was made; otherwise why it was not spilled, the
  // entry left as it was (SpillEntries then ends it for that).
  // At most `most_writes` newly written (more: kWriteBudget, nothing
  // changed).
  std::optional<MissReason> SpillEntry(
      Llm& owner, const EntryVictim& v, const RetainedEntry& entry, SpillView view,
      std::uint64_t most_writes = std::numeric_limits<std::uint64_t>::max(), bool may_delete = true,
      std::uint64_t reserved_writes = 0);
  // R5b2f (Llm::SpillOntoStore's hook): an idle conversation's entry at
  // its whole length spilled onto the entry store in its branch's place
  // (SpillEntry, under its gates); true if it went, the caller then
  // dropping the branch's state; false with nothing changed. At most
  // `most_writes` newly written (Llm::SpillOntoStore's bound).
  // `may_delete` (R5b2f2): false refuses instead of deleting older spills.
  // `reserved_writes` (R5b2f2): orphaned-home write-back bytes the caller
  // will charge right after a successful move.
  bool ConversationOntoStore(Llm& owner, Llm::Branch& branch, std::uint64_t most_writes,
                             SpillView view = {}, bool may_delete = true,
                             std::uint64_t reserved_writes = 0);
  // R5b6 (Llm::CapturePrefixEntry's hook): snapshots and publishes a
  // shared-prefix entry over blocks at `boundary` under `request_id`'s
  // ticket, refreshing an equal existing entry without copying. Returns true
  // if published or refreshed, false when the caller may fall back to a
  // host-file checkpoint.
  bool PublishPrefixEntry(Llm& owner, Llm::Branch& branch, std::uint64_t request_id,
                          std::size_t boundary);
  // BP-19: captures a held scoped snapshot at `stable_boundary_` (never
  // global kPrefix, D-055) for SWA/GDN warm-slot divergence, refreshing an
  // equal in-VRAM entry in the same lineage without copying; RetireRetention
  // publishes it only if the turn completes and still publishes.
  bool CaptureScopedSnapshot(Llm& owner, Llm::Branch& branch, std::uint64_t request_id,
                             std::size_t boundary);
  // The retention sweep (M6 R6), as of `later` past now (tests advance the
  // idle clocks with it): idle conversations past `[memory] retention_hours`
  // released (never a branch a request holds, `spare`, or one a
  // continuation holds: D-050), entries past their idle caps or resting on
  // gone snapshots ended, dead parked records dropped, and the entries
  // trimmed to M_state as the budget now sets it, in victim order. Run by
  // Maintain at its interval and at once by a reclaim that may take state
  // (admission pressure). What it freed, by the catalog's occupancy.
  std::uint64_t SweepRetention(std::chrono::nanoseconds later = {},
                               const Llm::Branch* spare = nullptr);
  std::uint64_t dynamic_budget() const { return dynamic_budget_; }
  std::uint64_t fixed_bytes() const { return fixed_; }
  const MemoryPolicy& memory_policy() const { return policy_; }
  // The host's memory before the node's start and after it (RE-057), as
  // the swap table reports them; unknown where unread.
  const std::optional<platform::HostMemory>& host_before_start() const {
    return host_before_start_;
  }
  const std::optional<platform::HostMemory>& host_after_start() const { return host_after_start_; }
  // The most any model's chunk builds on the host (Served::host_input_bytes;
  // one model runs at a time), which the start's memory guard counts beside
  // its margin.
  std::uint64_t host_input_bytes() const { return host_inputs_; }
  // The most one step of any model holds of plans at once (Served::
  // plan_floor_bytes): what the start's guard set apart beside the budget.
  std::uint64_t plan_floor_bytes() const { return plans_; }
  std::uint64_t state_room() const { return state_room_; }
  std::uint64_t state_room_for(const Served& model) const;
  bool state_room_known() const { return started_ && budget_ != 0; }
  std::uint64_t workspace_bytes() const { return workspace_; }  // the shared activations and pool
  // The request memory's floor set apart at Start (intake_limits.h), out of
  // the catalog's budget: kRequestMemoryFloor, or [client]
  // request_memory_bytes when smaller; and the most it may grow to: that
  // key, or the floor and the state room.
  std::uint64_t request_memory() const { return request_memory_; }
  std::uint64_t request_capacity() const;
  // The request memory's grower (RequestMemory::Grower; on the driver):
  // set to `to` bytes, what passes the floor charged inside the budget
  // through the reclaim order (PagedNode::SetRequestCharge); whether it
  // holds `to` now.
  bool SetRequestMemory(std::uint64_t to);
  bool SetTokenMemory(std::uint64_t incoming);
  std::uint64_t token_history_bytes() const { return token_memory_.used(); }
  std::uint64_t token_catalog_bytes() const { return node_.token_charged(); }
  // The bytes a body needs to carry the largest registered context's
  // prompt (intake_limits.h ContextBodyBytes).
  std::uint64_t context_body_bytes() const;
  // Page-in events the scheduler has reported (ResidentTimes): a count
  // that moves while weights or state page in. Any thread.
  std::uint64_t page_in_events() const { return times_.events(); }
  // The spill write budget (D-055 as amended 2026-12-17;
  // memory/spill_budget.h), sized from the spill filesystem's capacity,
  // S_spill (the entry store's own files counted as free) and
  // `[memory] spill_write_gib_per_day`, its level the one the process
  // before kept (OpenEntryStore). Every spill write is charged to it: the
  // entry store's, the slots' write-backs (Llm::Spill, a swap's) and
  // turn and shared-prefix checkpoints (ChargeSpillWrite). Driver only.
  memory::SpillWriteBudget& spill_writes() { return spill_writes_; }
  const memory::SpillWriteBudget& spill_writes() const { return spill_writes_; }
  // The entry spill store (runtime/spill_store.h): opened once, at a
  // service's start; none in a command (which must neither adopt nor wipe
  // what the service keeps) or before Start. Driver only.
  spill::SpillStore* entry_store() { return entry_store_.get(); }
  // A spill write of `bytes` newly written, cut from `branch`'s
  // conversation (a slot's write-back of its state, or a turn or
  // shared-prefix checkpoint's file), whose restore reads `restore` bytes:
  // the value gate at the node's measured rates (recomputing the
  // conversation against writing and restoring it, a paused request's
  // state too), then the budget's charge, its level kept first. False:
  // nothing charged; the write is not made.
  bool ChargeSpillWrite(const Llm& model, const Llm::Branch& branch, std::uint64_t bytes,
                        std::uint64_t restore);
  // Whether ChargeSpillWrite would pass now, charging nothing: asked before
  // anything is deleted to make room for a write (spilled conversations,
  // checkpoints), so nothing is deleted for a write the budget refuses.
  bool SpillWriteAdmits(const Llm& model, const Llm::Branch& branch, std::uint64_t bytes,
                        std::uint64_t restore);
  // For `branch`'s spill (what it would newly write; its restore reads
  // all its resident state).
  bool SpillWriteAdmits(const Llm& model, const Llm::Branch& branch);
  // The node's progress count (engine::PagedNode::progress): moves with any
  // lane's completion or any wait of the driver's ending. Any thread, once
  // started.
  std::uint64_t progress() const { return node_.progress(); }
  // The node's waits' patience (D-102's hang recovery; not owned).
  void SetPatience(engine::Patience* patience) { node_.SetPatience(patience); }

  // Conversations kept across a restart (D-105): at a graceful stop, the
  // resident model's idle conversations are settled and spilled (their
  // records follow), then the keeper writes every record queued, until
  // `deadline`; `progress`, unless empty, is called at least every second
  // meanwhile (the service manager's extension of its stop timeout). On
  // the driver, after the last request.
  void Persist(Clock::time_point deadline, const std::function<void()>& progress);
  void PersistEntryStore();
  void NotifyStoreEnded(spill::EntryId id, MissReason reason);
  void ReleaseSpilledBranches(std::string_view scope, std::optional<Affinity> affinity,
                              std::uint64_t lineage);

  std::expected<api::ReleaseReport, std::string> ReleaseWorkingSet(
      std::string_view reason = "manual", const std::set<std::string>& keep_models = {});
  bool HasActiveTurnWork() const;
  // Shared mode's budget floor (SharedBudgetFloor): the fixed memory and the
  // largest footprint, and the state the requests hold now (HeldStateBytes:
  // resident state of the branches in a session, leased, or held for a
  // continuation), measured at each use so it follows their growth.
  std::uint64_t HeldStateBytes() const;
  std::uint64_t SharedFloor() const;
  // A request's refused state growth of `needed` bytes (both execution
  // paths): the reclaim order first, then in shared mode, the budget lent
  // back by what it fell short (LiftSharedBudget). What it made available
  // (`needed` once the budget is lent back to the configured one), past
  // whatever is occupied beyond the budget, which is asked for too. `why`
  // names the need in the reclaim's log: an image encoder's refused
  // workspace (VisionLlm::encoder_bytes) is relieved the same way, the
  // budget lent for a request's transient scratch, which the floor does
  // not hold (a later shrink may take it back once the request is done).
  // Short after the order, before any lending, every model's entry
  // snapshots taken and not yet published (R5b3) go: an entry lost is only
  // recomputed later, so no active work waits or is refused while one is
  // held (DropHeldEntrySnapshots).
  std::uint64_t RelieveRefusedState(std::uint64_t needed,
                                    std::string_view why = "conversation state refused");
  // Every model's unpublished entry snapshots (Llm::DropHeldEntrySnapshots)
  // dropped and their regions collected; the occupancy that freed.
  std::uint64_t DropHeldEntrySnapshots();
  // Room for a request's work that is not state (a scoring batch's head
  // rows, Llm::RoomReclaim; docs/runtime-serving.md "The reclaim order").
  // First an earlier activation's release tail lands (as a swap's room
  // waits for it), counted toward `needed`; then the active models' idle
  // conversations (co-resident placements, M6 P4) are spilled, never dropped, each within the spill
  // budget's free room (no spilled conversation deleted for it), cheapest
  // restore a byte first, until `needed` is covered: all of it or nothing
  // (nothing is spilled when they cannot cover it). Whatever is occupied
  // beyond the budget is asked for too, and only what is freed past it
  // counts (RelieveRefusedState's rule). Nothing else is taken: no plans,
  // graphs, weights, token histories or spill files. What it made
  // available (at least `needed`, or what the tail alone gave).
  std::uint64_t RelieveRoom(std::uint64_t needed, std::string_view why);
  // Work in a request that is not conversation state (an image model's) or
  // a reclaim: a shared-mode shrink waits for its end.
  bool HasActiveNonStateWork() const;
  void TouchActivity() noexcept { last_activity_ = Clock::now(); }
  bool AnyResidentState(const std::set<std::string>& keep = {});
  const ServingOptions& serving_options() const { return options_; }

 private:
  struct Activation;
  struct Reclamation;

  Status Make(const config::ModelEntry& entry, const ModelSettings& settings, int index,
              std::shared_ptr<OpenedModelArtifacts> opened = {});
  void Log(std::string_view text);
  // The entry spill store opened and the write budget sized and restored
  // (at a service's start); kept (its level, its records) at idle, at most
  // once an interval, and at a graceful stop.
  Status OpenEntryStore();
  bool WorthWriting(const Llm& model, const Llm::Branch& branch, std::uint64_t bytes,
                    std::uint64_t restore, Clock::time_point now);
  // Each of `l`'s resident conversations' write-back (a swap's or an
  // eviction's) charged to the spill write budget (ChargeSpillWrite), or
  // its state dropped instead (Branch::DropUnwritten, a paused request's
  // too: it prefills again when it resumes). The bytes charged (counted
  // written once the write-back retires, refunded if it never starts) and
  // how many idle and paused states were dropped. Refused whole, nothing
  // charged or dropped, when it would drop a live request's state
  // (LiveDrop).
  struct WriteBacks {
    std::uint64_t charged = 0;
    std::size_t dropped = 0;
    std::size_t paused = 0;
    // Each charged conversation's charge, to give back if it is deleted
    // before it is written (RefundDeleted).
    std::vector<std::pair<const Llm::Branch*, std::uint64_t>> charges;
  };
  std::expected<WriteBacks, std::string> ChargeWriteBacks(Llm& l);
  // R5b2f3: move `l`'s resident branch state onto the entry spill store at
  // a swap/eviction commit point (value-gated and bucket-checked on new bytes;
  // unchanged store-backed branches write 0 bytes). Live requests refused
  // by the write budget fail the whole call with nothing dropped or written;
  // refused idle/paused branches are dropped unwritten.
  Status SpillBranchesToStore(Llm& l, SpillView view, bool allow_partial_room,
                              std::size_t* dropped_idle = nullptr,
                              std::size_t* dropped_paused = nullptr,
                              std::uint64_t* written_bytes = nullptr, bool paused_only = false);
  // The conversations ChargeWriteBacks would drop now, charging nothing,
  // when `models` are charged in this order: a spill budget preflight (a
  // swap's, its co-residents', a parked model's) leaves them out.
  std::set<const Llm::Branch*> PlannedDrops(std::span<Llm* const> models);
  // Whether any of `drops` holds a live request's state (its branch not
  // idle: a session open on it), which is never dropped: what would drop
  // it is refused instead.
  static bool LiveDrop(const std::set<const Llm::Branch*>& drops);
  // Gives back the charge of each conversation in `charged` deleted since
  // (no resident state left to write).
  void RefundDeleted(const Llm& l, WriteBacks& charged);
  // Each model's residency record (ModelResidency) written only through
  // these: `m`'s record the one active (nullptr: none); an eviction wrote
  // its conversation state back, so the engine's slots are told their files
  // hold it, the record says so and its kept conversations' records follow
  // (D-105), all together; and it is resident again (an activation restored
  // it: its files still hold what they held, so the engine is not told
  // otherwise) or there is none.
  // `m` the only active model and the resident one (nullptr: none).
  std::shared_ptr<providers::CollectiveProvider> pair_collective_;
  pair::Service* pair_service_ = nullptr;
  void SetResident(Served* m);
  // `m` active beside the models already active, and the resident one.
  void AddResident(Served& m);
  // `m` no longer active (no longer the resident one either).
  void Deactivate(Served& m);
  // Persistable state was reclaimed (any model's): every active model is
  // under pressure.
  void NotePersistableReclaim();
  static void WroteBack(Served& m);
  static void ClearWrittenBack(Served& m) { m.residency_.written_back = false; }

  const config::NodeConfig& config_;
  const config::RuntimeRoles& roles_;
  const ServingOptions& options_;
  // Retain admitted source owners independently of mutable caller options.
  std::vector<std::shared_ptr<const PreparedImageGeneration>> prepared_images_;
  // Start's prepaid parser loan and the execution ceiling it was admitted
  // under (a diagnostic cap, else the node's measured memory): what an image
  // source's readers and construction are bounded by before the node runs.
  // Weak views expire when the actual parser extent is retired.
  std::shared_ptr<const std::byte> startup_reader_lifetime_;
  StartupReaderLoan startup_reader_;
  std::uint64_t startup_parser_loan_ = 0;
  std::uint64_t startup_cap_ = 0;
  std::uint64_t device_startup_cap_ = 0;
  std::FILE* log_;
  MemorySampler memory_;
  ResidentTimes times_;
  // Before the node and the models, so it outlives the files they name.
  RequestMemory token_memory_{0, std::numeric_limits<std::uint64_t>::max(), true};
  std::function<void()> start_progress_;
  void StartProgress() const {
    if (start_progress_) {
      start_progress_();
    }
  }
  engine::PagedNode node_;
  // Outlives model sources; its one extent remains pinned through node teardown.
  std::shared_ptr<engine::SharedCompilerAllowance> compiler_;
  // Startup's construction payment (Start): automatic, the default, pays a
  // parser loan and each model's construction (an LLM's inventory, an image
  // source's retained metadata) against startup_cap_, the node's measured
  // headroom (memory_guard.h MeasuredStartupCeiling) or a diagnostic cap
  // below it; explicit diagnostic startup bytes select the fixed prepayment
  // instead.
  bool AutomaticStartup() const {
    return options_.diagnostic_auto_startup || (options_.diagnostic_startup_host_bytes == 0 &&
                                                options_.diagnostic_prepared_images.empty());
  }
  // Before models_, so it outlives every branch that reports to it.
  std::optional<ServingRetention> retention_entries_;
  struct InFlightSwap;
  struct InFlightSwapDeleter {
    void operator()(InFlightSwap* p) const noexcept;
  };
  std::unique_ptr<InFlightSwap, InFlightSwapDeleter> in_flight_swap_;
  std::size_t last_swap_slices_run_ = 0;
  bool fail_after_commit_for_test_ = false;
  mutable std::mutex realtime_mutex_;
  std::set<std::string> realtime_models_;
  std::vector<std::unique_ptr<Served>> models_;
  // The records' active set and the resident model among it, written only
  // through SetResident, AddResident and Deactivate.
  std::vector<Served*> active_;
  Served* current_ = nullptr;
  // The model whose activation deferred its prewarm (RunDeferredPrewarm),
  // until it completes or another model becomes resident.
  Served* deferred_prewarm_ = nullptr;
  // M6 P5b4: model whose separate drafter weights are deferred past commit.
  struct DeferredDrafterLoad;
  struct DeferredDrafterDeleter {
    void operator()(DeferredDrafterLoad* p) const noexcept;
  };
  Served* deferred_drafter_ = nullptr;
  bool deferred_drafter_retry_logged_ = false;
  std::unique_ptr<DeferredDrafterLoad, DeferredDrafterDeleter> drafter_load_;
  // The models whose cohorts run as lanes (BeginLane), in no order.
  std::vector<Served*> lanes_;
  // Each LLM beside another maps a workspace of its own (Start; lanes may run).
  bool own_workspaces_ = false;
  // Extra closure protection during a switch/rollback, also honored by
  // preliminary zero-state release and policy-managed acquisitions.
  std::vector<catalog::ExtentId> activation_protect_;
  bool handoff_ = true;
  std::uint64_t page_read_bytes_ = 0;
  double page_read_seconds_ = 0;
  RuntimeTuningTracker pager_tuning_;
  std::string pager_device_fingerprint_;
  std::uint64_t last_observed_spilled_bytes_ = 0;
  double last_observed_spill_seconds_ = 0.0;
  std::uint64_t last_observed_restored_bytes_ = 0;
  double last_observed_restore_seconds_ = 0.0;
  void PersistPagerTuning();
  bool started_ = false;
  bool token_catalog_ready_ = false;
  std::uint64_t startup_token_capacity_ = 0;
  bool torn_down_ = false;
  std::uint64_t budget_ = 0;
  // max_m(R_m + E_m) at Start (RetainedCap): each model's largest phase
  // envelope (its active footprint) beside its retained-state allowance
  // (one request's state through its context).
  std::uint64_t retained_reserve_ = 0;
  std::uint64_t dynamic_budget_ = 0;  // ordinary guard-derived B before an internal cap
  std::uint64_t fixed_ = 0;
  std::uint64_t configured_budget_ = 0;
  // The fixed part of what a shared-mode shrink never goes below
  // (SharedFloor): the fixed memory and the largest active footprint.
  std::uint64_t floor_budget_ = 0;
  // The physical memory policy, decided at Start (memory_policy.h), and
  // whether the device's memory is the host's.
  MemoryPolicy policy_;
  bool unified_ = true;
  std::optional<platform::HostMemory> host_before_start_;
  std::optional<platform::HostMemory> host_after_start_;
  // The node pool kept from growing: by pressure from outside until it
  // ends, and by a release of the working set until the next activation.
  bool pool_pressed_ = false;
  bool pool_released_ = false;
  // The last activation's eviction receipt, once sealed: its releases may
  // still be in flight when the next swap sizes its room.
  std::weak_ptr<scheduler::EvictionReceipt> release_tail_;
  std::set<std::string> idle_kept_;  // revisit weights after the last socket closes
  Clock::time_point last_activity_{Clock::now()};
  std::uint64_t host_inputs_ = 0;
  std::uint64_t plans_ = 0;  // plan_floor_bytes()
  std::uint64_t request_memory_ = kRequestMemoryFloor;
  std::uint64_t state_room_ = 0;  // the budget beside the fixed memory and the largest weights
  std::uint64_t workspace_ = 0;
  std::unique_ptr<SnapshotStore> snapshot_store_;
  StateSnapshot snapshot_;
  bool snapshot_enabled_ = false;
  Llm* snapshot_model_ = nullptr;
  SwapHostPhases swap_host_phases_;  // cap-only cumulative attribution, driver owned
  // The running activation's parts (Activation): weights any reclaim inside
  // it takes (its prewarm's plan charges, the idle settling, an undo's
  // room) count in its displacement record and evicted weight bytes.
  SwapParts* displacing_ = nullptr;
  // The reclaim order's state (Reclaim, Maintain).
  bool reclaiming_ = false;
  bool sweeping_ = false;             // SweepRetention under way (never re-entered)
  std::uint64_t reclaims_short_ = 0;  // reclaims that took nothing: too little to take
  // Reclaims that took part of what they needed: a victim gave back less
  // than it counted and the rest could not be covered (memory::RunReclaim).
  std::uint64_t reclaims_cut_short_ = 0;
  memory::ReclaimLog reclaim_log_;  // why each reclaim took what it took (D1)
  std::optional<std::uint64_t> retained_state_gib_override_;
  // The order's selection for `needed` as Reclaim would make it (none of
  // it taken): the what-if's (WhatIfActivation, WhatIfRequest).
  ReclaimWhatIf PlanReclaim(std::uint64_t needed, bool states, const Served* running,
                            std::span<const catalog::ExtentId> protect, bool swap,
                            bool host_domain = false);
  Clock::duration retention_;
  std::uint64_t spill_budget_ = 0;
  memory::SpillWriteBudget spill_writes_;
  std::unique_ptr<spill::SpillStore> entry_store_;
  // The entry store's I/O staging on the storage lane (R5b2e): a few
  // pinned slots set apart at start, shared by the models' spills and
  // restores (one at a time: the driver's).
  std::unique_ptr<engine::FileTransfers> entry_io_;
  Clock::time_point next_entry_persist_;
  Clock::time_point next_maintenance_;
  // When the shared budget was last lent back to a refused state growth
  // (RelieveRefusedState): no shrink before its retry.
  std::optional<Clock::time_point> lent_at_;
  PressureTrim pressure_;  // when pressure from outside has it trim
  ModelIndexEnvironment lifecycle_env_;
  ModelLifecycleRegistry lifecycle_;
};

// The commands (commands.h), on a started server; the process's exit
// status comes from their result.
Status RunChat(Server& server, const ChatOptions& options, const ServingOptions& serving,
               std::FILE* out);
Status RunSwapTable(Server& server, const SwapTableOptions& options, const ServingOptions& serving,
                    std::FILE* out);

// The service with models configured (serve_api.cc; D-097): registers
// them, serves the loopback chat route until SIGTERM or SIGINT (which the
// caller has blocked in every thread), and tears the node down. Returns
// the process's exit status (runtime.h).
int RunService(const config::NodeConfig& config, const config::RuntimeRoles& roles,
               ServingOptions serving, std::FILE* log);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_SERVING_H_
