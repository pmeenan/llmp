// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The paged node (docs/runtime-serving.md; first built for the backend
// proof's P2-P5 and BP-S3, docs/backend-proof.md, then M3's swap path):
// device 0 with its providers (opened through the device runtime,
// providers/device_runtime.h), a stream per model plus the copy stream,
// a storage ring (io_uring on Linux, providers/storage.h's OpenStorage),
// one catalog domain, the landing zone (D-081), the scheduler and
// its lanes (the zone's copies on a copy lane of their own by default,
// RE-029), and the workspace the models share. Model runners
// (engine/model_runner.h; the
// harnesses' benchmarks/fp16_runner.h) register their memory
// and sources with it and post their work through it, so several models
// share one catalog, one scheduler and one zone. llmp-runtime drives one
// (runtime/serving.h), and so do the paged harnesses. CUDA builds only (the
// build's device backend, docs/portability.md).
//
// One thread drives the node (the driver): every call below but the
// accessors is the driver's, and none may be made concurrently. The node
// starts its lanes' threads in Run and joins them in TearDown or its
// destructor.
//
// The order of use:
// 1. Open: the device, providers, streams, storage, domain and zone.
// 2. Each model maps its own memory (MapResident, Pinned) and reserves its
//    weights' places, then MapWorkspace maps the shared workspace at the
//    largest request (or, pageable, virtually reserves and catalogs it: each model's
//    closure then pages in its own prefix of it). A model may instead have
//    a workspace of its own (MapModelWorkspace, below).
// 3. Start(B) builds the scheduler with the execution budget B; each model
//    registers its sources (scheduler().SetSource).
// 4. Run puts the scheduler and every lane on its own thread (unless the
//    lanes are driven inline); from then on only the scheduler's thread
//    touches the scheduler and the catalog (Call runs a function there).
// 5. TearDown: a fence on each model's stream, the models' weights (and a
//    pageable workspace) evicted, the scheduler stopped and the lanes drained (or, if setup
//    ended before Start, a fence on each compute stream); then each
//    model's Release (launch contexts, its memory); then the streams, the
//    zone and the workspace, with every backing checked released.
//
// The shared workspace orders nothing between the models' streams: leases
// are shared, so two models' jobs over it would race. They never overlap
// because Post (and Load, Evict, Job, Call, Acquire) returns only once its
// program is gone, a job's only after its fence completed. A caller that
// Submits without waiting runs no other model's job until that request is
// gone. LiveState's optional preparation is the narrow exception: a no-victim
// acquisition of disjoint unpublished zero pages may overlap the current
// model's job; its owned ticket drains before source changes or teardown.
//
// Model workspaces (M6, D-144's concurrency when it fits): a model given a
// workspace of its own (MapModelWorkspace) draws on it instead of the
// shared one, at a disjoint reservation: its runner's addresses, closures
// and launch come from activations(owner) and pool(owner), which name the
// model's own workspace if it has one and the shared one otherwise. Two
// models with workspaces of their own share no scratch, so their jobs may
// overlap as far as the rest of what they lease is disjoint. Each is
// cataloged (kScratch, discardable, spans owned by the model), grows
// (GrowWorkspace(owner, ...)) and is released (ReleaseModelWorkspace)
// apart from every other, and follows the node's one workspace mode:
// resident (backed when mapped or grown) or pageable (only reserved and
// cataloged, backed when a closure naming it pages in, given back when it
// is evicted). Like the shared one, no acquisition ever takes it as a
// victim; only an explicit Evict or a swap that names it does.
//
// Requests (M3's lease per request; scheduler.h): BeginRequest opens one
// on a model's stream, whose task (RequestProgram) materializes the
// model's closure and leases it once. Until EndRequest, every Job on that
// stream is a step of the request: handed to its task and run under that
// lease (its closure must lie within the request's), with no closure
// walked and nothing leased or released per step; Job still returns only
// once the step's fence completed. Ending it releases the lease; the
// extents stay resident. A swap or an eviction asked for between a
// request's steps ends the requests holding what it evicts first (the
// swap would otherwise wait for their release), and TearDown ends every
// one. Every Job's time is noted per stream (StepTimes).
//
// Direct steps (NodeSettings::direct_steps, the default): the driver
// queues a request's step on its stream itself, records the step's fence
// and waits for it, under the lease the request's task holds: no thread
// lies between a step's call and its end, and the scheduler and the lanes
// may sleep through a decode. The task's lease counts the steps in flight
// (RequestChannel::external), so it is never released under one, even if
// the request is cancelled meanwhile (a hang's rung 1): the driver goes on
// watching the fence, and a step whose end can never be proven keeps the
// lease for good (unproven, as a quarantined operation's). The step is the
// request's only work on its stream, so nothing else orders around it.
//
// Memory is registered as spans for BP-A1's in-process check: each has an
// owner (a model's index, or kShared for the zone and the shared
// workspace), and Covered accepts a model's own spans and the shared ones.
//
// Weight files (AddWeightFile; each shard of a model's artifacts,
// paged_weights.h) are read by identity (scheduler/files.h), and a file's
// descriptor is open only while its owner is active and may page in: an
// owner is active until SetActive deactivates it (a harness never does;
// the runtime keeps only the model it activates active,
// docs/runtime-serving.md#registration-and-the-swap). A file opens
// lazily, on the driver: when SetActive activates its owner, or at the
// next page-in entry (Load, Swap, Job, BeginRequest, RefreshRequest,
// Acquire, Post, Submit) after its registration. It closes when its owner is
// deactivated, once no read that began on it is in flight (a read still
// in flight keeps it open until a later SetActive or entry finds it
// done; one whose completion is never proven keeps it to the process's
// end). Neither the open nor the close runs on the scheduler's thread or
// under any lock of the scheduler's.

#ifndef LLMP_ENGINE_PAGED_NODE_H_
#define LLMP_ENGINE_PAGED_NODE_H_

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
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "base/wake.h"
#include "catalog/catalog.h"
#include "engine/supplemental_run.h"
#include "engine/unproven_work.h"
#include "kernels/common/execution_resources.h"
#include "providers/collective.h"
#include "providers/device_execution.h"
#include "providers/device_memory.h"
#include "providers/device_runtime.h"
#include "providers/storage.h"
#include "scheduler/commands.h"
#include "scheduler/completions.h"
#include "scheduler/files.h"
#include "scheduler/programs.h"
#include "scheduler/scheduler.h"
#include "scheduler/services.h"

namespace llmp::engine {

class LiveState;
class ModelRunner;
class SupplementalRun;
class ExecutionMetadataAllowance;

using Status = std::expected<void, std::string>;

// Where a stream's jobs (PagedNode::Job, a request's steps or not) spent
// their time, summed: the wall from the call to its return; within it,
// until the job began on the device lane (dispatch), the job itself (its
// host time: inputs staged, work queued, waits for room in the stream
// included), and from its end to the return (after); and the device's
// span of the job's work, by timing marks on the stream around it
// (providers/device_runtime.h). The round trip a step adds to the device's
// time is wall - device.
struct StepTimes {
  std::uint64_t steps = 0;
  double wall = 0;
  double dispatch = 0;
  double job = 0;
  double after = 0;
  double device = 0;
};

inline constexpr std::uint64_t kPagedExtent = std::uint64_t{2} << 20U;  // D-033, D-056's chunk
inline constexpr std::size_t kPagedDepth = 4;                           // D-034's bulk depth
inline constexpr std::size_t kPagedSlots = 2 * kPagedDepth;             // D-081's zone
// 2 MiB device handles created ahead of need (NodeSettings::handle_reserve):
// 64 MiB, a few chunks' state growth (D-033 as amended 2026-10-07).
inline constexpr std::size_t kHandleReserve = 32;
inline constexpr int kShared = -1;  // the owner of the zone and the shared workspace

// Pinned host memory (providers/device_runtime.h) of `bytes` at `pointer`,
// unless it holds some already. False, leaving it null, if the allocation
// failed. A runner's own, uncataloged (its state's host copy); the node's
// staging comes from PagedNode::Pinned.
bool HavePinned(void*& pointer, std::uint64_t bytes);

// A cataloged range of memory, for the coverage check.
struct Span {
  std::uint64_t base = 0;
  std::uint64_t size = 0;
  catalog::ExtentId extent;
  catalog::MemoryClass memory_class = catalog::MemoryClass::kUnknown;
  bool device = true;
  int owner = kShared;
};

// Memory mapped at setup and released at teardown: one reservation, one
// 2 MiB backing and one resident extent per 2 MiB.
struct Mapped {
  std::string name;
  providers::ReservationId reservation;
  std::uint64_t base = 0;
  std::uint64_t bytes = 0;           // backed/cataloged prefix, rounded to extents
  std::uint64_t capacity_bytes = 0;  // virtual reservation only
  std::uint64_t metadata_bytes = 0;  // runtime-grown host metadata charge
  std::size_t allocation_class = 0;
  std::vector<providers::BackingId> backings;
  std::vector<catalog::ExtentId> extents;
};

// Unmaps and releases `mapped`'s backing (it holds none once the VMM lane
// manages it, D-033) and frees its reservation; false if any step failed.
// A mapped that holds nothing is left as it is.
bool ReleaseMapped(providers::VmmProvider& memory, Mapped& mapped);

// A model's places checked still where it registered them and pinned there
// (D-090), on the scheduler's thread: how many are not, and the first.
struct PlaceCheck {
  std::size_t moved = 0;
  std::string first;
  void Check(const scheduler::Scheduler& scheduler, catalog::ExtentId extent,
             const scheduler::PageSource& registered);
  // Something registered is missing (`what`).
  void Missing(std::string what);
};

struct LoadStats {
  std::string what;
  std::uint64_t extents = 0;  // nonresident when it was posted
  double seconds = 0;
  std::uint64_t requests = 0;  // direct-I/O requests the load's reads took
  std::uint64_t pieces = 0;    // the chunks (segments) they carried
};

// D-124's dedicated node pool (PagedNode::Start; as amended 2026-10-25):
// created, unmapped 2 MiB device handles the VMM lane keeps for loads to
// take, at most `ceiling` bytes of them, and never more than the budget
// leaves beside the domain's occupancy (scheduler::HandleReserve): what it
// holds is not occupancy, so it shrinks as charges outside it grow or the
// budget falls, and grows back (lazily, as the lane idles) as they shrink.
// `fill`: created at Start up to that headroom, as many as the device gives
// (best effort: a refusal leaves a smaller pool, never a refused start).
struct NodePool {
  base::Bytes ceiling;
  bool fill = true;
  // What its refills leave free below the budget's headroom
  // (scheduler::ReserveSettings::refill_gap, G7; g7-refill-gap.md in
  // docs/experiments/m35-gpt-oss-120b): a decode step's host payments come
  // and go within it, with no release and create on the backing lane.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  base::Bytes refill_gap = base::Bytes();  // none: refills fill the headroom
  // G8: total device-backing cap across all configured models (weights +
  // pageable workspace + state capacity + image growth). When nonzero, pool
  // refills stop at `max(0, total_device_ceiling - resident_paged_device)` so
  // handles drawn by a model load are not redundantly recreated behind it.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  base::Bytes total_device_ceiling = base::Bytes();
};
// The runtime's refill gap (NodePool::refill_gap; pre-registered in
// docs/experiments/m35-gpt-oss-120b/g7-refill-gap.md): 128 handles, many
// times a decode step's host payments, and only a load's worth of creates
// (about 9 ms) when a load needs more than the pool holds.
inline constexpr std::uint64_t kPoolRefillGap = std::uint64_t{256} << 20U;

struct NodeSettings {
  int device_ordinal = 0;
  std::size_t compute_streams = 1;  // one per model: streams 0..n-1; the copy stream is n
  std::size_t slots = kPagedSlots;
  bool inline_lanes = false;
  // BP-P1's coalesced reads (64 MiB spans): the reader's option, off by
  // default as the reader's own default is.
  bool coalesce = false;
  // The zone's copies on a lane of their own (RE-029; scheduler.h), on
  // the copy stream, so a model's long job never holds them up; otherwise
  // on the device lane, as in M2.
  bool copy_lane = true;
  // Handoff evictions keep their backing mapped until a load takes it
  // (scheduler::SchedulerSettings::lazy_handoff).
  bool lazy_handoff = true;
  // A conversation state's fresh extents are zeroed on the device rather
  // than read from the sparse spill file's holes (scheduler::PageSource::
  // zero), unless the file was kept across a restart (D-105: its adopted
  // extents are read); off is an internal override for matched controls.
  bool zero_state = true;
  // At most this many 2 MiB device handles the VMM lane keeps created
  // ahead, filled as it idles, within the budget's headroom as Start's
  // NodePool is (scheduler::HandleReserve; D-033 as amended 2026-10-07).
  // None by default: a harness's budget counts only what it maps. Start's
  // NodePool, if given, takes its place. With either, the VMM lane calls
  // the device-memory provider while idle, so once the lanes run nothing
  // else may call it until they have joined (device_memory.h).
  std::size_t handle_reserve = 0;
  bool diagnostic_backing_timing = false;  // internal cap-only attribution, no public setting
  // Each slot's bytes (and the reader's largest request): 2 MiB, or more
  // for reads longer than their extent (a DeepSeek expert slab's pages,
  // paged_weights.h kSlabSlotBytes). A multiple of 4 KiB.
  std::uint64_t slot_bytes = kPagedExtent;
  // Told of each page-in's progress, on the scheduler's thread; outlives
  // the node. Optional.
  scheduler::PageInObserver* observer = nullptr;
  // A diagnostic only: how long the scheduler (while a critical operation
  // is in flight or a request holds its lease) and the device lane's
  // submission thread keep polling after their last progress before they
  // sleep (RE-017). Unset, the node runs the runtime's own wake (its
  // defaults, docs/experiments/runtime-wake/), which is what the harness
  // measures. The harness once set 100 ms, longer than a decode step, so
  // that neither slept between a request's steps; its figures are labelled
  // harness-polled (docs/experiments/fast-swap/swap.md).
  // Initialized so callers may designate only the fields they change.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::optional<std::chrono::microseconds> poll_window = {};
  // A diagnostic only: how long before a step's likely end the device lane
  // (DeviceSettings::spin_ahead) and a request's driver start to spin.
  // Unset, the runtime's default (1 ms).
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::optional<std::chrono::microseconds> spin_ahead = {};
  // The node's own patience (QuietPatience) when SetPatience gives none:
  // how long a wait may see nothing move before its request is cancelled
  // (D-102: no progress, not a time limit).
  std::chrono::milliseconds quiet{std::chrono::minutes(10)};
  // A request's steps run on the driver itself (the header's Requests):
  // submitted on its stream under the request's lease and their fence
  // awaited there, with no other thread between a step's call and its end.
  // Off, each step goes through the request's task and the device lane, as
  // before (a comparison).
  bool direct_steps = true;
  // A test hook only (CountingStorage): while set, reads are held, and
  // with hold_cancellable a held read completes as cancelled when the lane
  // cancels it (otherwise, as a drive's, it does not).
  const std::atomic<bool>* hold_reads = nullptr;
  bool hold_cancellable = false;
  // A test hook only: while set, a direct step's fence reads as pending
  // (its wait polls the patience, an overlap hook keeps going), as if the
  // device had stalled; the work itself runs and ends as queued.
  const std::atomic<bool>* hold_steps = nullptr;
};

// What the storage lane hands io_uring (BP-P1): requests, and the pieces
// they carry (a segment each; a plain request is one). Counted on the
// lane's thread, read between loads.
//
// Every operation it hands on is timed until its completion is harvested:
// the oldest still in flight tells D-102's hang recovery whether a
// cancelled wait's own reads and writes drained (oldest_in_flight).
//
// A test hook (NodeSettings::hold_reads): while the flag it is given is
// set, reads are held instead of handed on, accepted but neither started
// nor completed, as a read stuck in a drive or a hung mount would be (D-102's
// hang recovery is tested with it). As a real drive's, a held read is not
// cancelled by the lane's cancellation (io_uring's is best effort: a read
// the device has does not end), and is handed on once the flag clears.
// With `cancellable`, a held read instead completes as cancelled
// (-ECANCELED) when the lane cancels it, as one still queued would. Unset,
// nothing is held.
class CountingStorage final : public providers::Storage {
 public:
  explicit CountingStorage(providers::Storage& inner, const std::atomic<bool>* hold = nullptr,
                           bool cancellable = false)
      : inner_(inner), hold_(hold), cancellable_(cancellable) {}
  std::size_t depth() const override { return inner_.depth(); }
  std::size_t in_flight() const override;
  providers::Submission Submit(const providers::IoRequest& request) override;
  providers::Submission Cancel(std::uint64_t token) override;
  std::size_t Harvest(std::span<providers::IoCompletion> out, bool wait) override;
  void Wake() override { inner_.Wake(); }
  std::expected<void, std::error_code> RegisterBuffers(
      std::span<const providers::IoSegment> buffers) override {
    return inner_.RegisterBuffers(buffers);
  }

  // When the oldest operation still in flight (submitted, its completion
  // not yet harvested) was submitted; none when nothing is. Any thread.
  std::optional<std::chrono::steady_clock::time_point> oldest_in_flight() const;

  // Test hook (M6 P5c2): when set, subsequent read requests fail with -EIO in
  // Harvest so post-commit swap unwind (UndoSwap) can be tested
  // deterministically on real storage lanes.
  std::atomic<std::uint64_t> requests{0};
  std::atomic<std::uint64_t> pieces{0};
  // Actual storage reads, independently of write-backs and zero-fill loads.
  // Submission counts only when handed to the inner provider; completion
  // counts positive bytes harvested, including short reads.
  std::atomic<std::uint64_t> read_submitted_bytes{0};
  std::atomic<std::uint64_t> read_completed_bytes{0};
  // Storage writes (write-backs) handed to the inner provider.
  std::atomic<std::uint64_t> write_submitted_bytes{0};
  // Reads held so far (the test hook). Any thread.
  std::atomic<std::uint64_t> held{0};

 private:
  // Held reads handed on once the hold clears, as the ring takes them.
  void PassHeld();
  // The lane's thread: an operation submitted, or completions harvested;
  // the oldest published again.
  void Started(const providers::IoRequest& request, bool submitted);
  void Ended(std::span<const providers::IoCompletion> done);
  void Publish();

  providers::Storage& inner_;
  const std::atomic<bool>* hold_;
  bool cancellable_;
  // The lane's thread only: reads held (with their segments' copies), and
  // held reads cancelled (their completions not yet harvested).
  std::vector<providers::IoRequest> held_;
  std::vector<std::vector<providers::IoSegment>> held_segments_;
  std::vector<std::uint64_t> cancelled_;
  // The lane's thread only: each operation in flight and when it was
  // submitted (steady clock, nanoseconds).
  struct StartedRead {
    std::int64_t at = 0;
    providers::IoKind kind = providers::IoKind::kRead;
    std::uint32_t length = 0;
    bool submitted = false;
  };
  std::map<std::uint64_t, StartedRead> started_;
  // The oldest of started_, for any thread: 0 when none.
  std::atomic<std::int64_t> oldest_ns_{0};
};

// How the driver's waits tell a hang from slow work (D-102;
// docs/runtime-serving.md#hang-recovery). Every wait of the driver's
// (Post's, a request's lease, a step) tells its patience when it begins and
// ends, and asks it every kPatienceCheck while it waits what to do, with the
// node's progress count (PagedNode::progress) as it reads it then.
enum class WaitVerdict : std::uint8_t {
  kWait,    // go on waiting
  kCancel,  // cancel the request waited for (once), then wait for it to drain
  kGiveUp,  // it will never drain: the node aborts the process (the default's last resort)
};
struct WaitState {
  std::string_view what;
  std::chrono::steady_clock::time_point began;
  // When the wait last saw the node's progress count move (or began).
  std::chrono::steady_clock::time_point progressed;
  // When it cancelled its request (unset: it has not).
  std::optional<std::chrono::steady_clock::time_point> cancelled;
};
class Patience {
 public:
  Patience() = default;
  Patience(const Patience&) = delete;
  Patience& operator=(const Patience&) = delete;
  Patience(Patience&&) = delete;
  Patience& operator=(Patience&&) = delete;
  virtual ~Patience() = default;
  virtual void Begin() {}
  virtual void End() {}
  virtual WaitVerdict Check(const WaitState& wait, std::uint64_t progress) = 0;
};
// The node's own patience, when nothing else is given (the harnesses, the
// serving commands): a wait whose node made no progress for `quiet` is
// cancelled, and one that has not drained `quiet` after that, with nothing
// moving, gives up. No time limit stops a wait that keeps moving.
class QuietPatience final : public Patience {
 public:
  explicit QuietPatience(std::chrono::milliseconds quiet) : quiet_(quiet) {}
  WaitVerdict Check(const WaitState& wait, std::uint64_t progress) override;

 private:
  std::chrono::milliseconds quiet_;
};
// How often a wait asks its patience.
inline constexpr std::chrono::milliseconds kPatienceCheck{50};

// What a model gives the node's teardown.
class PagedModel {
 public:
  PagedModel() = default;
  PagedModel(const PagedModel&) = delete;
  PagedModel& operator=(const PagedModel&) = delete;
  PagedModel(PagedModel&&) = delete;
  PagedModel& operator=(PagedModel&&) = delete;
  virtual ~PagedModel() = default;
  // Its compute stream's index (TearDown's fence there leases nothing),
  // and a closure a fence job there may lease: its own clears, copies and
  // reads use it, and it may be nonresident while the model is swapped out.
  virtual std::uint32_t stream() const = 0;
  virtual const catalog::Closure& fence_closure() const = 0;
  // What must be evicted before the scheduler stops: every extent whose
  // backing the VMM lane manages.
  virtual std::vector<catalog::ExtentId> managed_extents() const = 0;
  // After the scheduler stopped cleanly: its launch contexts, memory and
  // files.
  virtual Status Release() = 0;

 private:
  friend class PagedNode;
  // Only the node calls this after real stream fences and before eviction,
  // with the proof of its stream's fence (unproven_work.h). Host callback
  // status, a caller boolean or a destructor cannot grant it.
  virtual Status RetireAfterFence(const FenceProof& /*proof*/) { return {}; }
  // Only the node calls this, after a real fence of stream() outside
  // teardown (RecoverAfterFence), with its proof: the work an earlier
  // failure left unproven has ended. The model stays in service: it clears
  // every hold that fence proves (its flights, marks and plans, each with
  // the proof), so its next step is admitted.
  virtual Status AcknowledgeFence(const FenceProof& /*proof*/) { return {}; }
};

// Embedded in an adopted runner's paid root, so registration needs no second
// allocation/container. Its node-owned reference is retired only after the
// node's authenticated fence/release path; adapter/view last-drop cannot run
// driver cleanup or orphan a mapped runner.
struct RetainedModelRoot {
  PagedModel* model = nullptr;
  kernels::ResourceKeep keep;
  RetainedModelRoot* next = nullptr;
};

// Driver-thread observation only. Even a retained observer cannot keep this
// validity flag live after node teardown; it never owns the node or its bytes.
class StagingLifetime {
 public:
  bool live() const { return live_; }

 private:
  friend class PagedNode;
  bool live_ = true;
};

// A host allocation's paid lifetime, independent of the node's lifetime.
// Exported buffers may be destroyed by consumer threads: release only appends
// to this shared counter. The driver applies it to its normal host account.
// The counter carries its own prepaid metadata receipt and outstanding result
// total. If the node dies first, those original receipts remain with the last
// result owner; destruction never calls a dead node or creates fresh funding.
class HostPayment {
 public:
  HostPayment() = default;
  HostPayment(const HostPayment&) = delete;
  HostPayment& operator=(const HostPayment&) = delete;
  HostPayment(HostPayment&& other) noexcept
      : releases_(std::exchange(other.releases_, nullptr)),
        bytes_(std::exchange(other.bytes_, 0)) {}
  HostPayment& operator=(HostPayment&& other) noexcept {
    if (this != &other) {
      Reset();
      releases_ = std::exchange(other.releases_, nullptr);
      bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
  }
  ~HostPayment() { Reset(); }
  void Reset() {
    if (releases_) {
      releases_->paid.fetch_sub(bytes_, std::memory_order_release);
      releases_->bytes.fetch_add(bytes_, std::memory_order_release);
    }
    if (releases_) releases_->Drop();
    releases_ = nullptr;
    bytes_ = 0;
  }
  std::uint64_t bytes() const { return bytes_; }
  std::uint64_t accounted_bytes() const {
    return releases_ ? releases_->paid.load(std::memory_order_acquire) : 0;
  }

 private:
  friend class PagedNode;
  struct Releases {
    explicit Releases(std::uint64_t metadata_in) : paid(metadata_in) {}
    void Drop() {
      if (references.fetch_sub(1, std::memory_order_acq_rel) == 1) delete this;
    }
    std::atomic<std::size_t> references{1};  // the node's initial owner
    std::atomic<std::uint64_t> bytes{0};     // refunds awaiting the live driver
    std::atomic<std::uint64_t> paid;         // surviving receipts, including this counter
  };
  struct DropReleases {
    void operator()(Releases* releases) const { releases->Drop(); }
  };
  HostPayment(Releases* releases, std::uint64_t bytes) : releases_(releases), bytes_(bytes) {
    releases_->references.fetch_add(1, std::memory_order_relaxed);
    releases_->paid.fetch_add(bytes_, std::memory_order_relaxed);
  }
  Releases* releases_ = nullptr;
  std::uint64_t bytes_ = 0;
};

// A prepaid extension of one exact live request/lease. Copying retains only
// metadata; it grants no work, retirement or cleanup proof. Only the issuing
// node can close it after canonical Held::Drained validation.
class RequestExtension {
 public:
  RequestExtension() = default;
  RequestExtension(const RequestExtension&) = default;
  RequestExtension& operator=(const RequestExtension&) = default;
  RequestExtension(RequestExtension&&) noexcept = default;
  RequestExtension& operator=(RequestExtension&&) noexcept = default;
  ~RequestExtension() = default;
  explicit operator bool() const { return static_cast<bool>(keep_); }

 private:
  friend class PagedNode;
  struct Data;
  RequestExtension(kernels::ResourceKeep keep, Data* data) : keep_(std::move(keep)), data_(data) {}
  kernels::ResourceKeep keep_;
  Data* data_ = nullptr;
};

// A job's effects and retirement are independent of its success Status.
// Written by Job and SupplementalJob; no callback result alone proves a fence.
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// callers using designated initializers.
struct JobReport {
  enum class Retirement : std::uint8_t { kNotSubmitted, kRetired, kUnproven };
  Retirement retirement = Retirement::kNotSubmitted;
  std::optional<scheduler::JobResult> callback_result{};
};
// NOLINTEND(readability-redundant-member-init)

// Declaration order governs reverse destruction order.
class PagedNode {  // NOLINT(clang-analyzer-optin.performance.Padding)
 public:
  explicit PagedNode(NodeSettings settings);
  PagedNode(const PagedNode&) = delete;
  PagedNode& operator=(const PagedNode&) = delete;
  PagedNode(PagedNode&&) = delete;
  PagedNode& operator=(PagedNode&&) = delete;
  // Stops the scheduler and joins the threads if TearDown did not.
  ~PagedNode();

  Status Open();
  int device_ordinal() const noexcept { return settings_.device_ordinal; }
  bool open_for_setup() const {
    return memory_ && execution_ && domain_.valid() && !scheduler_ && !torn_down_;
  }
  // The shared workspace (scratch, discardable): the activations and the
  // GGML pool, each at the largest size a model asked for (at least one
  // extent). Once, before Start.
  //
  // Mapped resident for the node's life, or, `pageable` (the runtime's),
  // only virtually reserved and cataloged: each extent is then paged like a weight, at
  // its fixed place, by a map-only source the node registers at Start, so a
  // model's closure (each model names only its own prefix of both regions)
  // brings in what it uses and a swap evicts what the incoming model does
  // not use (docs/runtime-serving.md, "Registration and the swap"). Its
  // places are pinned, so a captured graph finds them again. Nothing but a
  // swap or an explicit Evict takes one: every acquisition protects the
  // whole workspace. It holds no contents from one job to the next (every
  // model's steps draw on it from its base; an eviction keeps no bytes and
  // its generation, catalog::KeepsGenerationOnEviction), so nothing may
  // keep state in it across jobs (RE-058: EXL3's selected source does,
  // across requests and swaps). One exception, bounded by a lease: a plan's
  // prologue results and invariant inputs (planner/plan.h
  // PlanOptions::invariant) stay between consecutive jobs of one caller
  // that holds its request lease throughout (EngineImage::RunThrough's
  // denoising steps), where nothing evicts the workspace and no other
  // model runs on it; a newly opened lease runs cold.
  Status MapWorkspace(std::uint64_t activations, std::uint64_t pool,
                      std::uint64_t virtual_capacity = 0, bool pageable = false);
  // Grows only cataloged prefixes, preserving every existing address and
  // extent: backed at once, or for a pageable workspace cataloged with its
  // sources, paged in by the closures that name it. Its virtual capacity is reserved
  // before Start from the node's physical admission bound. No shrinking:
  // retained borrowers keep their high-water workspace.
  // `over_budget`, when given, says a refusal was for room;
  // refused_shortfall() then says by how much.
  Status GrowWorkspace(std::uint64_t activations, std::uint64_t pool, bool* over_budget = nullptr) {
    return GrowWorkspace(kShared, activations, pool, over_budget);
  }
  // The same for the workspace `owner` draws on: its own, or the shared one.
  Status GrowWorkspace(int owner, std::uint64_t activations, std::uint64_t pool,
                       bool* over_budget = nullptr);
  // A workspace of model `owner`'s own (the header's Model workspaces): its
  // activations and pool, each at its own disjoint virtual reservation of
  // `virtual_capacity` (0: 16 GiB, or the region's size if that cannot be
  // reserved), cataloged as the shared one is. `pageable` must match every
  // workspace already mapped (the node has one mode). Before Start, as
  // MapWorkspace (a pageable one's sources registered at Start); after it,
  // reserved on the backing lane and grown as GrowWorkspace grows: backed
  // at once, or pageable, only cataloged with its pinned sources. Never
  // from inside a Call. A refusal before Start leaves what it mapped to
  // TearDown (as MapWorkspace's); after Start, nothing of it (unless undoing
  // it was refused too: then ReleaseModelWorkspace or TearDown). `over_budget`
  // as GrowWorkspace's. Before the model's runner binds (Bind reads the
  // workspace it draws on); a runner bound before plans nothing more.
  Status MapModelWorkspace(int owner, std::uint64_t activations, std::uint64_t pool,
                           std::uint64_t virtual_capacity = 0, bool pageable = false,
                           bool* over_budget = nullptr);
  // Unmaps model `owner`'s own workspace and forgets its extents, after
  // Start (before it, TearDown releases it). Every request holding any of
  // it is ended first (its step drained: EndRequest), then a pageable one's
  // resident extents are evicted and a resident one's backing retired on
  // the backing lane, each once nothing leases it; only then are its places,
  // extents, spans and reservations forgotten. The caller has destroyed
  // every plan, graph and launch that names its addresses (the runner's
  // Release, or before its Bind): the node cannot see them. Afterwards the
  // model draws on the shared workspace. A refusal leaves what it had not
  // released yet (its backing possibly evicted) for a retry or TearDown.
  Status ReleaseModelWorkspace(int owner);
  bool has_model_workspace(int owner) const { return model_workspaces_.contains(owner); }
  // What the last GrowWorkspace, MapResident, Pinned or Acquire refused for
  // room fell short of the budget, measured at the refusal (the growth's,
  // the staging's or the closure's missing bytes beyond the free budget; a
  // refused activations growth adds the pool growth that follows it): what
  // relief must free for its retry. 0 after a success, or when the refusal
  // came from a task that does not measure it (an acquisition program's
  // kOverBudget).
  std::uint64_t refused_shortfall() const { return refused_shortfall_; }
  bool workspace_pageable() const { return workspace_pageable_; }
  // Every workspace's extents (the shared one's and each model's), each
  // workspace's activations before its pool.
  std::vector<catalog::ExtentId> workspace_extents() const;
  // The extents of the workspace `owner` draws on (its own, or the shared
  // one), the activations' first.
  std::vector<catalog::ExtentId> workspace_extents(int owner) const;
  // Only the owning model's unreferenced pinned allocation, after positive
  // device completion and destruction of every plan/registration naming it.
  Status RetireMapped(Mapped& mapped);
  // `pool`: the dedicated node pool (NodePool); none, the settings'
  // handle_reserve.
  Status Start(base::Bytes budget, std::optional<NodePool> pool = std::nullopt);
  // What a NodePool's fill could not create, and why ("" if nothing).
  const std::string& pool_shortfall() const { return pool_shortfall_; }
  void Run();
  // Every problem in one error. Once.
  Status TearDown(std::span<PagedModel* const> models);
  // Driver-only: a linked owner must survive until scoped page-in retirement.
  // If teardown refuses with this true, callers must retain the complete
  // node/model/state lifetime or failstop before returning to destruction.
  bool has_pending_state_preparation() const { return preparing_state_ != nullptr; }

  // Borrowed host-staging owners must stop using this node when its
  // lifetime expires, before teardown frees allocations. The token cannot
  // keep the node alive and is never an address or execution identity.
  std::weak_ptr<const StagingLifetime> staging_lifetime() const { return staging_lifetime_; }

  providers::VmmProvider& memory() { return *memory_; }
  providers::DeviceExecution& execution() { return *execution_; }
  providers::StreamId stream(std::uint32_t index) const { return streams_.at(index); }
  std::size_t device_class() const { return device_class_; }
  bool zero_state() const { return settings_.zero_state; }
  std::size_t host_class() const { return host_class_; }
  catalog::Catalog& catalog() { return catalog_; }
  const catalog::Catalog& catalog() const { return catalog_; }
  catalog::DomainId domain() const { return domain_; }
  catalog::DomainId host_domain() const { return host_domain_; }
  bool unified_memory() const { return unified_memory_; }
  scheduler::Scheduler& scheduler() { return *scheduler_; }
  [[nodiscard]] base::Bytes budget() const noexcept;
  // The driver's: the execution budget for every later page-in, applied by
  // the scheduler at a turn's boundary and never below the domain's
  // outstanding claims (scheduler::Scheduler::SetBudget, D-050). Returns
  // the budget applied. Before Start it only records it.
  std::expected<base::Bytes, std::string> SetBudget(base::Bytes budget);
  // The same on the scheduler's thread (inside a Call), at once.
  base::Bytes ApplyBudget(base::Bytes budget);
  // The physical bytes needed if all registered live-state ceilings were
  // used. A harness may budget this without mapping any unused state.
  std::uint64_t StateCapacity() const;
  bool threaded() const { return !threads_.empty(); }
  bool inline_lanes() const { return settings_.inline_lanes; }
  bool coalesce() const { return settings_.coalesce; }
  const Mapped& zone() const { return zone_; }
  const Mapped& activations() const { return workspace_.activations; }
  const Mapped& pool() const { return workspace_.pool; }
  // The regions of the workspace `owner` draws on: its own if it has one
  // (MapModelWorkspace), the shared one otherwise. Valid until that
  // workspace is released.
  const Mapped& activations(int owner) const { return WorkspaceOf(owner).activations; }
  const Mapped& pool(int owner) const { return WorkspaceOf(owner).pool; }
  std::size_t slots() const { return settings_.slots; }

  // Maps `bytes` (rounded up to extents) of device or host VMM with
  // access, one resident extent of `memory_class` per 2 MiB. Before Run.
  Status MapResident(Mapped& mapped, std::string name, std::uint64_t bytes,
                     providers::BackingKind kind, catalog::MemoryClass memory_class,
                     catalog::Recovery recovery, int owner, bool* over_budget = nullptr);
  // Reserves a live-state region and catalogs its extents without physical
  // backing. Each extent is materialized through its registered page source
  // before a job reads or writes it. Normally before Start; after Run the
  // reservation goes through the backing lane and the catalog through the
  // scheduler's thread, so never from inside a Call.
  Status ReserveState(Mapped& mapped, std::string name, std::uint64_t bytes, int owner);
  // A state region ReserveState reserved after Run released once nothing
  // uses it (every extent NONRESIDENT, with no lease, registration, claim
  // or alias place, and no graph naming it): its places (sources and pins)
  // forgotten, its extents removed from the catalog, its reservation freed
  // through the backing lane. Refused, nothing forgotten, while one is in
  // use. Never from inside a Call.
  Status ReleaseState(Mapped& mapped);
  // Pinned host memory, cataloged as staging. After Run, added on the
  // scheduler's thread within the execution budget: what does not fit has
  // the reclaimer free it first (as ChargeHost does), and is refused only
  // when it still does not. When `host_domain` is true on a discrete GPU
  // (`!unified_memory()`), the allocation is cataloged in `host_domain()`
  // rather than the discrete-VRAM `domain()` (on unified memory, both are
  // the same shared domain).
  std::expected<void*, std::string> Pinned(std::uint64_t bytes, int owner,
                                           std::vector<catalog::ExtentId>& staging,
                                           bool* over_budget = nullptr, bool host_domain = false);
  // Registers once. TearDown disconnects after fencing all users of this node.
  std::expected<providers::CollectivePool, std::string> CommunicationPool(
      const std::shared_ptr<providers::CollectiveProvider>& provider,
      providers::CollectiveLimits limits = {});
  // Pinned staging set apart once, at the runtime's start, for one user at
  // a time (a turn checkpoint's capture or restore, engine/
  // checkpoint_file.h), so a budget full of reclaimable plans, graphs and
  // idle state never starves it. TakeStaging returns it if it is at least
  // `bytes` and free (nullptr otherwise: the caller allocates its own);
  // ReturnStaging gives it back, or, `proven` false (a copy's completion
  // unknown), hands it to the quarantine; once a fence has freed it, the
  // reservation is made again (FenceStream).
  Status ReserveStaging(std::uint64_t bytes);
  void* TakeStaging(std::uint64_t bytes);
  void ReturnStaging(void* pointer, bool proven);
  // Caller proves no access is in flight. Removes its staging extent.
  Status FreePinned(void* pointer);
  // Unknown completion: the node's quarantine (unproven_work.h) takes an
  // allocation of its own (from Pinned) out of use. Tagged with the stream
  // whose work may still touch it, a fence of that stream (FenceStream)
  // frees it; untagged, only teardown's fence of every stream does. A
  // pointer the node does not own (already quarantined, or not its own)
  // only marks the stream as holding unproven work until its fence.
  void KeepPinned(void* pointer, std::optional<std::uint32_t> stream = std::nullopt);
  // A model's own storage ring, at its end. With reads still in flight
  // (stalled ones, which may yet land), the ring and the pinned memory
  // (from Pinned) those reads write are kept to the process's end, neither
  // destroyed nor freed, since only a read's completion retires its memory
  // (storage.h); returns true then. Otherwise the ring is destroyed.
  bool RetireRing(std::unique_ptr<providers::Storage> ring, std::span<void* const> landings);
  // Pinned allocations quarantined (KeepPinned, RetireRing), and rings kept.
  std::size_t kept_pinned() const noexcept { return quarantine_.size(); }
  std::size_t unproven_storage_rings() const noexcept { return retired_rings_.size(); }
  // Whether anything the node tracks is unproven: a request's step, a
  // supplemental operation, or what the quarantine holds.
  bool unproven() const noexcept;
  // Whether `stream`'s quarantine holds anything a fence of it would free
  // or clear (its tagged allocations, or a recorded unproven mark).
  bool Quarantining(std::uint32_t stream) const noexcept;

  // Memory the node counts beside the catalog's extents (D-090 as amended
  // 2026-10-02): the models' plans and graphs (engine/plan_account.h
  // PlanAccount), host heap and driver memory. The first `floor` bytes of
  // them are what the start's guard sets apart outside the budget (what
  // one step of the largest model holds at once); the rest is charged
  // inside the budget, as one pinned runtime extent of the domain in whole
  // 2 MiB steps, so every materialization's check against the budget sees
  // it and growing state can take it back through the reclaim order.
  // Unset (a harness), nothing is charged: plans and graphs are only
  // counted, as before the runtime set its floor.
  void SetHostFloor(std::uint64_t floor) { host_floor_ = floor; }
  std::uint64_t host_floor() const { return host_floor_; }
  std::uint64_t host_floor_headroom() const {
    const std::uint64_t used = host_counted();
    return host_floor_ > used ? host_floor_ - used : 0;
  }
  // On discrete GPUs (`!unified_memory()`), host RAM (`host_domain_`) has its
  // own budget separate from discrete VRAM (`budget()`). Device-side CUDA graph
  // allocations keep their own floor against VRAM (`domain_`).
  void SetHostBudget(base::Bytes budget) {
    host_budget_ = budget;
    host_budget_set_ = true;
  }
  base::Bytes host_budget() const { return host_budget_; }
  bool host_budget_set() const { return host_budget_set_; }
  void SetDeviceGraphFloor(std::uint64_t floor) { device_graph_floor_ = floor; }
  std::uint64_t device_graph_floor() const { return device_graph_floor_; }
  // What a charge or a pinned allocation that does not fit asks first: free
  // at least `needed` bytes through the node's one reclaim order (the
  // runtime's), between completed jobs, sparing what the step under way
  // holds; all of it or nothing. What asks: a plan (a cache charge a step
  // needs, or a host payment a request needs: PrepayHost) or a graph's
  // capture (an optional cache charge, which takes
  // only what costs less to restore than a graph) displace only other
  // plans and graphs, never conversation state; pinned staging (a turn
  // checkpoint's, a snapshot's) may spill idle conversations too.
  // Returns what it freed. Unset, nothing is reclaimed.
  enum class ReclaimFor : std::uint8_t { kPlan, kGraph, kStaging, kMaterialize };
  using Reclaimer = std::function<std::uint64_t(std::uint64_t needed, ReclaimFor what,
                                                std::span<const catalog::ExtentId> protect)>;
  void SetReclaimer(Reclaimer reclaimer) { reclaimer_ = std::move(reclaimer); }
  // Charges `bytes` more (on the driver's thread): false, charging
  // nothing, when they do not fit beside the occupancy even after the
  // reclaimer ran, unless `required` (what a step needs to run at all),
  // which is always taken: the excess then refuses later growth until a
  // reclaim gives it back.
  bool ChargeHost(std::uint64_t bytes, bool required);
  // Device-side CUDA graph charges: on unified memory these delegate to
  // ChargeHost/UnchargeHost; on discrete GPUs they are booked in `domain_`
  // (VRAM) against `device_graph_floor_`.
  bool ChargeDeviceGraph(std::uint64_t bytes, bool required);
  void UnchargeDeviceGraph(std::uint64_t bytes);
  // Execution metadata once the node has started (on the driver's thread,
  // outside a job): an allowance admitted, or grown to fund `bytes` more
  // of its live charge, in this node's domain, judged against the execution
  // budget (at most `cap`) alone (ExecutionMetadataAllowance's InBudget
  // forms: the budget already sets the uncounted margin apart, and a
  // dedicated pool fills its headroom, so the physical availability is not
  // judged again). What does not fit has the reclaim order free it first,
  // as a plan's charge does (ReclaimFor::kPlan: what costs least to restore
  // first, inactive weights among it, never conversation state), and is
  // refused only when it still does not.
  std::expected<std::shared_ptr<ExecutionMetadataAllowance>, std::string> AdmitMetadata(
      std::uint64_t bytes, std::uint64_t cap);
  Status ChargeMetadata(ExecutionMetadataAllowance& allowance, std::uint64_t bytes,
                        std::uint64_t cap);
  // ExecutionMetadataAllowance::Trim of a running node's allowance, under
  // the same serialized catalog ownership.
  Status TrimMetadata(ExecutionMetadataAllowance& allowance);
  // Optional state-preparation descriptors: headroom only, never AskReclaim
  // or a forced charge. Called before submitting preparation, outside Job.
  bool TryChargeHost(std::uint64_t bytes);
  void UnchargeHost(std::uint64_t bytes);
  // Refusal-capable prepayment for exported owned host bytes. Release has no
  // node/catalog borrower and is safe after teardown and on other threads.
  // What a request needs to run, so what does not fit has the reclaim order
  // free it first as a plan's charge does (ReclaimFor::kPlan: plans, graphs,
  // inactive weights, never conversation state), and is refused only when
  // it still does not (F63).
  std::expected<HostPayment, std::string> PrepayHost(std::uint64_t bytes);
  // The chat route's request memory past the start's floor (runtime/
  // intake_limits.h, D-102), charged inside the budget as its own pinned
  // runtime extent in whole extents and set to `bytes` (on the driver's
  // thread): growth that does not fit is refused (false, nothing changed,
  // what it lacks in *shortfall; the caller reclaims and asks again), and
  // shrinking always succeeds.
  bool SetRequestCharge(std::uint64_t bytes, std::uint64_t* shortfall = nullptr);
  bool SetTokenCharge(std::uint64_t bytes, std::uint64_t* shortfall = nullptr);
  std::uint64_t token_charged() const { return token_charged_; }
  std::uint64_t request_charged() const { return request_charged_; }
  // Every model's counted bytes, and the part charged inside the budget.
  std::uint64_t host_counted() const {
    const auto released =
        host_releases_ ? host_releases_->bytes.load(std::memory_order_acquire) : 0;
    return released > host_total_ ? 0 : host_total_ - released;
  }
  std::uint64_t host_charged() const { return host_charged_; }
  std::uint64_t device_graph_counted() const { return device_graph_total_; }
  std::uint64_t device_graph_charged() const { return device_graph_charged_; }
  std::uint64_t device_graph_reclaimable() const;
  bool device_graph_asking() const { return device_graph_asking_ != 0; }
  // What dropping plans and graphs can give back (RE-155): the charge past
  // the floor; while a host charge asks the reclaimer for room (ChargeHost,
  // PrepayHost: host_asking), the charge the counted bytes and the asking
  // ones would need, since dropping plans then shrinks that charge, from
  // below the floor too. What a dropped plan or graph gave back is how much
  // this fell (the runtime's reclaim credits it so).
  std::uint64_t host_reclaimable() const;
  bool host_asking() const { return host_asking_ != 0; }
  // How often a required charge went past the budget (the floor too small
  // for a step's plans), for the runtime's log.
  std::uint64_t host_overcharges() const { return host_overcharges_; }
  // The budget less the domain's occupancy, now (0 if it is past it).
  std::expected<std::uint64_t, std::string> FreeBytes();

  void AddSpan(const Span& span) { spans_.push_back(span); }
  void EraseSpans(const std::function<bool(const Span&)>& which) { std::erase_if(spans_, which); }
  void SortSpans();
  // Every byte lies in cataloged spans of device memory of one class,
  // each `owner`'s or shared; returns that class. Normally also requires
  // residency. A live-state tensor may describe its entire virtual cache:
  // resident=false checks that reservation, while its model materializes
  // the actual read/write ranges before dispatch, and reads no catalog
  // state (the driver may ask it beside the scheduler's page-ins). With
  // residency, read without concurrent page-in or eviction.
  std::optional<catalog::MemoryClass> Covered(std::uint64_t address, std::uint64_t bytes, int owner,
                                              bool resident = true) const;

  // The driver's waits' patience (D-102): unset (or null), the node's own
  // QuietPatience over NodeSettings::quiet. The runtime gives its hang
  // ladder's (runtime/hang_ladder.h). Not owned; outlives the node's waits.
  void SetPatience(Patience* patience) { patience_ = patience; }
  // NodeSettings::quiet: the node's own patience, and how long a wait of
  // the runtime's own that sees nothing move gives up after.
  std::chrono::milliseconds quiet() const { return settings_.quiet; }
  // Any thread: a count that moves whenever the node makes progress of any
  // kind: a lane's completion published (a fence seen complete, a read or
  // write landed, a VMM operation), or a wait of the driver's ending.
  std::uint64_t progress() const;
  // Any thread, once started: when the oldest storage operation still in
  // flight was submitted (CountingStorage::oldest_in_flight); none when
  // none is. A cancelled wait returns while its reads may still be in the
  // drive: the hang ladder judges its cancellation drained on these.
  std::optional<std::chrono::steady_clock::time_point> oldest_io() const {
    return counting_ != nullptr ? counting_->oldest_in_flight() : std::nullopt;
  }
  // Whether a wait failed because its patience cancelled its request (a
  // hang's rung 1) since the last call; clears it. The runtime then fails
  // the requests that needed the work and recovers the model in place.
  bool TakeHangCancelled() { return std::exchange(hang_cancelled_, false); }
  std::uint64_t hang_cancels() const { return hang_cancels_; }
  // The storage wrapper (its held reads, NodeSettings::hold_reads).
  const CountingStorage& counting() const { return *counting_; }
  bool zone_buffers_registered() const noexcept { return zone_buffers_registered_; }

  // Posts a program and waits for it to be destroyed. It refers to `done`,
  // and a job it queues may refer to the caller's frame, so this never
  // returns while either may still run. Its patience may cancel the request
  // (when nothing moves: a hang's rung 1), and the wait then goes on until
  // the cancellation drains; the default patience aborts the process if
  // even that does not come (the runtime's ladder exits for its supervisor
  // instead).
  Status Post(std::unique_ptr<scheduler::TaskProgram> program, scheduler::ProgramDone& done,
              std::string_view what);
  Status Await(scheduler::ProgramDone& done, std::string_view what, std::uint64_t request);
  // Posts without waiting (with threads): the request, to cancel or await.
  std::uint64_t Submit(std::unique_ptr<scheduler::TaskProgram> program);
  void Cancel(std::uint64_t request);

  Status Load(std::vector<catalog::ExtentId> extents, std::string what,
              std::vector<LoadStats>& log);
  Status Evict(std::vector<catalog::ExtentId> extents, scheduler::EvictOptions options = {});
  // Driver-scoped ownership of all evictions an operation issues, including
  // reclaim and rollback programs. The caller restores the previous owner
  // only once every issuing program retired, then seals on the scheduler.
  std::shared_ptr<scheduler::EvictionReceipt> SetEvictionReceipt(
      std::shared_ptr<scheduler::EvictionReceipt> receipt) {
    return std::exchange(eviction_receipt_, std::move(receipt));
  }
  // Includes payment for the retained observer/list entry and its strings.
  std::expected<std::shared_ptr<scheduler::EvictionReceipt>, std::string> NewEvictionReceipt(
      std::uint64_t observer_bytes);
  // A full swap (SwapProgram): `out` evicted, with their backing handed
  // to `in`'s loads if `handoff`, then `in` materialized.
  Status Swap(std::vector<catalog::ExtentId> out, const catalog::Closure& in, bool handoff,
              scheduler::SwapReport& report, std::vector<catalog::ExtentId> release = {},
              catalog::Closure weights = {});
  // Asynchronous grouped swap (M6 P5c2): caller owns `handle` until
  // AwaitSwap returns (completion-aware lifetime, D-048).
  struct AsyncSwapHandle {
    std::vector<catalog::ExtentId> out;
    catalog::Closure in;
    std::vector<catalog::ExtentId> release;
    catalog::Closure weights;
    std::vector<scheduler::LoadGroup> groups;
    std::shared_ptr<scheduler::GroupLoadProgress> progress;
    scheduler::ProgramDone done;
    scheduler::SwapReport report;
    std::uint64_t request_id = 0;
    std::uint64_t requests_ended = 0;
    bool submitted = false;
    bool awaited = false;
  };
  Status SubmitSwap(AsyncSwapHandle& handle, bool handoff);
  Status AwaitSwap(AsyncSwapHandle& handle);
  void CancelSwap(AsyncSwapHandle& handle);
  // Opens a progressive loading request on `stream` holding HoldLoadingLease
  // on `committed_prefix` (M6 P5c2; D-008). Slices execute via SliceJob.
  Status BeginLoadingRequest(std::uint32_t stream, const catalog::Closure& committed_prefix,
                             std::string_view what,
                             std::span<const catalog::ExtentId> deferred_extents = {});
  // Executes one slice of a loading request opened by BeginLoadingRequest:
  // extends the lease with `group_closure`, enforces `required_extents` are
  // resident and leased (pager invariant 1), and waits on `wait_events`.
  Status SliceJob(const catalog::Closure& group_closure,
                  std::span<const catalog::ExtentId> required_extents,
                  std::span<const std::shared_ptr<scheduler::GroupEvent>> wait_events,
                  scheduler::DeviceJob job, std::string_view what, std::uint32_t stream,
                  JobReport* report = nullptr);
  Status RefreshLoadingRequest(std::uint32_t stream, const catalog::Closure& closure,
                               bool* over_budget);
  Status SliceJobImpl(const catalog::Closure& group_closure,
                      std::span<const catalog::ExtentId> required_extents,
                      std::span<const std::shared_ptr<scheduler::GroupEvent>> wait_events,
                      scheduler::DeviceJob job, std::string_view what, std::uint32_t stream,
                      JobReport* report);
  bool InLoadingRequest(std::uint32_t stream) const;
  // The scheduler's counters, read on its thread.
  std::expected<scheduler::SchedulerStats, std::string> Stats();
  // The backing lane's atomic/mutex counters, without a scheduler call.
  // Its object survives TearDown's lane joins, so a final snapshot includes
  // every completed provider Create even after scheduler retirement.
  scheduler::BackingCreateStats backing_create_stats() const {
    return backing_lane_ != nullptr ? backing_lane_->create_stats()
                                    : scheduler::BackingCreateStats{};
  }
  // The charges' waits for the pool's sheds (G3; any thread, a snapshot).
  scheduler::ShedWaitCounts shed_wait_counts() const;
  // The handle pool's refills, releases and sheds (G7; any thread).
  scheduler::PoolChurnCounts pool_churn() const {
    return backing_lane_ != nullptr ? backing_lane_->pool_churn() : scheduler::PoolChurnCounts{};
  }
  scheduler::BackingCreateCounts backing_create_counts() const {
    return backing_lane_ != nullptr ? backing_lane_->create_counts()
                                    : scheduler::BackingCreateCounts{};
  }
  // The handle pool (NodePool, or the settings' handle_reserve): the empty
  // handles it holds, and what it aims to hold now (any thread; snapshots).
  std::size_t ReserveAvailable() const {
    return backing_lane_ != nullptr ? backing_lane_->ReserveAvailable() : 0;
  }
  std::size_t ReserveTarget() const {
    return backing_lane_ != nullptr ? backing_lane_->ReserveTarget() : 0;
  }
  // The driver's: the pool kept to at most `keep` handles and never
  // refilled (no create; an eviction's backing is kept only up to `keep`,
  // released past it) until RestorePool; what it held past that released
  // (the release route, and
  // pressure from outside, give the pool's empty handles back before any
  // cache, D-124 as amended). Returns how many the provider released.
  std::size_t DrainPool(std::size_t keep = 0) {
    return backing_lane_ != nullptr ? backing_lane_->DrainReserve(keep) : 0;
  }
  void RestorePool() {
    if (backing_lane_ != nullptr) backing_lane_->RestoreReserve();
  }
  // Any thread: the provider's live backings (an atomic count).
  std::size_t LiveBackings() const { return memory_ != nullptr ? memory_->backings() : 0; }
  std::uint64_t CreatedBackings() const {
    return memory_ != nullptr ? memory_->created_backings() : 0;
  }
  std::uint64_t ReleasedBackings() const {
    return memory_ != nullptr ? memory_->released_backings() : 0;
  }
  // Owner-only board counters become readable after teardown joins the
  // scheduler and lanes. Never read them concurrently with Harvest.
  std::optional<scheduler::HarvestStats> retired_harvest_stats() const {
    if (!torn_down_ || !threads_.empty() || !stopped_.has_value() || board_ == nullptr) {
      return std::nullopt;
    }
    return board_->harvest_stats();
  }
  // Requests and pieces the storage lane has handed io_uring so far.
  std::uint64_t requests() const { return counting_->requests.load(); }
  const std::string& zone_buffer_registration_error() const noexcept {
    return zone_buffer_registration_error_;
  }
  // One job on `stream` over `closure`: a step of the request open there
  // (refused unless every entry of its closure, extent and contents, is
  // the request's), or else a program of its own that materializes and
  // leases the closure for it (RunProgram). Returns once the job's fence
  // completed. The node has one driver: a swap or eviction cannot be
  // asked for while a step is in flight.
  // Optional host-only work runs on the driver after submission, before the
  // normal completed-job wait: beside the job's host part on the device
  // lane, or, for a direct step, once that has queued the work, beside the
  // device's run of it. It may not call the node, inspect run state,
  // dispatch GPU work or change the closure. Inline lanes skip it.
  // With overlap_submission, meanwhile must also be safe on a worker
  // during driver submission. It joins before Job returns.
  Status Job(const catalog::Closure& closure, scheduler::DeviceJob job, std::string_view what,
             std::uint32_t stream, const std::function<void()>& meanwhile = {},
             JobReport* report = nullptr, bool overlap_submission = false);
  // Explicit dependency-discovery continuation. The request's original lease
  // stays held while the scheduler materializes and leases `selected` for this
  // job. Complete payload/source ownership and admitted metadata are mandatory;
  // neither grants closure authority. Admission needs SupplementalRun::Bound
  // plus 4096 bytes for the initial control, with a label of at most 256 bytes.
  // No implicit request refresh is performed.
  // Any post-submission failure ends normal continuation. Unknown retirement
  // retains the entire payload and base lease until FinishSupplemental proves
  // the scoped page-ins and submitted operation have ended. `over_budget`,
  // if given, says whether a refusal was the budget's: the selection did not
  // fit even after the reclaim Acquire would make (ReclaimFor::kMaterialize),
  // a capacity refusal rather than a fault, as Acquire reports it.
  Status SupplementalJob(const catalog::Closure& selected, scheduler::DeviceJob job,
                         std::shared_ptr<const void> payload,
                         std::shared_ptr<ExecutionMetadataAllowance> allowance,
                         std::string_view what, std::uint32_t stream, JobReport* report = nullptr,
                         const SupplementalCapacity& capacity = {}, bool* over_budget = nullptr);
  std::expected<SupplementalCapacity, std::string> PrepareSupplementalCapacity(
      std::uint32_t stream, std::uint64_t max_extents,
      std::shared_ptr<ExecutionMetadataAllowance> allowance);
  // Retirement only, never success of the failed work. A refusal leaves the
  // pending owner linked; callers must retain their complete node environment.
  Status FinishSupplemental();
  // Opens a request on `stream` (the header's Requests): returns once its
  // task holds its lease on `closure` (copied). Refused if one is open
  // there already.
  // `over_budget`, if given, says whether a refusal was the budget's (its
  // task failed with WorkError::kOverBudget before any lease).
  Status BeginRequest(std::uint32_t stream, const catalog::Closure& closure, std::string_view what,
                      bool* over_budget = nullptr);
  // If a request is open, replaces its lease between completed steps.
  // Growing state calls this only when its set of initialized extents changes.
  Status RefreshRequest(std::uint32_t stream, const catalog::Closure& closure);
  // Completed-boundary replacement with no protection gap. Materialize the
  // new closure while retaining the old authenticated lease; publish the new
  // authority only after atomic scheduler/catalog replacement. A clean
  // capacity refusal preserves the old request. Shrinking does not evict.
  Status TryRefreshRequest(std::uint32_t stream, const catalog::Closure& requested,
                           bool* over_budget = nullptr);
  // All forward storage is paid before materialization/publication. Closing
  // removes only these private additions IN PLACE, preserving any permanent
  // state/workspace growth; no optional reverse allocation is needed.
  std::expected<RequestExtension, std::string> PrepareRequestExtension(
      std::uint32_t stream, const catalog::Closure& additions, bool* over_budget = nullptr);
  Status ApplyRequestExtension(const RequestExtension& extension, bool* over_budget = nullptr);
  Status CloseRequestExtension(const RequestExtension& extension);

  // Ends it: its lease released (no step is in flight between Jobs), its
  // extents resident. Its task's failure, if it failed.
  Status EndRequest(std::uint32_t stream);
  // Proof that nothing queued on `stream` still runs: a request still open
  // there ended (its failure ignored: it may have ended with a hang's
  // cancellation), a withdrawn supplemental operation and the state
  // preparations drained, then a fence job on the stream that completed.
  // Refused when any of that cannot be proven.
  Status FenceStream(std::uint32_t stream);
  // D-102's hang recovery, rung 2: FenceStream on `model`'s stream, then the
  // fence acknowledged (PagedModel::AcknowledgeFence) by every private batch
  // retained on that stream and by `model`, which may step again: work an
  // earlier failure left unproven no longer refuses its steps and plan
  // drops. Nothing is acknowledged when the fence is refused.
  Status RecoverAfterFence(PagedModel& model);
  bool InRequest(std::uint32_t stream) const { return requests_.contains(stream); }
  // Whether the request open on `stream` leases `extent` (its closure, as
  // its lease holds it); false with none open. The driver's books only.
  bool RequestLeases(std::uint32_t stream, catalog::ExtentId extent) const;
  // How many requests are open (any stream), from any thread: a snapshot
  // the driver updates as requests open and end (a background worker's
  // "is the node busy").
  std::size_t open_requests() const noexcept {
    return open_requests_.load(std::memory_order_acquire);
  }
  bool HasUnprovenWork(std::uint32_t stream) const noexcept {
    return InRequest(stream) || Quarantining(stream);
  }
  // `body` run as one request on `stream` over `closure` (BeginRequest,
  // then EndRequest whatever `body` returned): its failure, else the end's.
  // `over_budget`, if given, is true only when the request was refused for
  // room before it opened (BeginRequest's): `body` never ran, nothing leased.
  Status WithRequest(std::uint32_t stream, const catalog::Closure& closure, std::string_view what,
                     const std::function<Status()>& body, bool* over_budget = nullptr);
  // The stream's StepTimes since the last call, which resets them.
  StepTimes TakeTimes(std::uint32_t stream);
  // Whether a request's steps run directly (NodeSettings::direct_steps), and
  // how many have so far.
  bool direct() const { return settings_.direct_steps; }
  std::uint64_t direct_steps() const { return direct_steps_; }
  // Direct submissions that started a host lowering worker.
  std::uint64_t submission_lookaheads() const { return submission_lookaheads_; }

  // A direct job submitted onto an open request whose completion fence has not
  // yet been awaited. Used for 1-step-ahead pipelined graph submission so the
  // next step's CPU launch overlaps with the current step's GPU execution.
  struct PendingJob {
    std::uint32_t stream = 0;
    std::uint64_t request_id = 0;
    bool active = false;
    std::chrono::steady_clock::time_point called;
    providers::FenceId fence;
    bool has_fence = false;
    bool queued = false;
    scheduler::JobResult result = scheduler::JobResult::kNotStarted;
    bool valid() const { return active; }
  };

  // True when `stream` has an open healthy request covering `closure` and
  // direct steps are enabled.
  bool CanSubmitDirect(std::uint32_t stream, const catalog::Closure& closure) const;

  // Native submission handle for `stream` when the node is running and not
  // torn down (for stream-only work such as startup CUDA graph capture that
  // executes no GPU memory accesses).
  std::expected<providers::NativeStream, std::string> StreamSubmission(
      std::uint32_t stream = 0) const;

  // Submits `job` directly on `stream`'s open request and records its fence
  // without waiting. The caller must pass the returned PendingJob to
  // AwaitDirectJob before ending the request.
  std::expected<PendingJob, std::string> SubmitDirectJob(const catalog::Closure& closure,
                                                         scheduler::DeviceJob job,
                                                         std::string_view what,
                                                         std::uint32_t stream = 0);

  // Waits for a PendingJob submitted by SubmitDirectJob to retire on the
  // device, releases its fence, and decrements the request's external count.
  Status AwaitDirectJob(PendingJob& pending, std::string_view what,
                        const std::function<void()>& meanwhile = {}, JobReport* report = nullptr);
  // One-shot host callback invoked on the driver thread immediately after the
  // next DirectStep queues its GPU work and records its fence (while the GPU
  // executes). Used to overlap host bookkeeping (such as streaming token
  // detokenization/JSON drain) with GPU step execution, and (M6 P4c) to run
  // another model's unit beside the step: unlike a job's `meanwhile`, the
  // callback may call the node as between jobs (the step's job is queued, so
  // no job is active while it runs): run jobs of requests on other streams
  // (their own DirectSteps do not fire it again: it is taken before it
  // runs), acquire and reclaim. The request whose step is in flight keeps
  // its lease and cannot end meanwhile (EndRequest refuses it), so the
  // step's wait finds it as it left it.
  // Inside a step hook: whether the step that fired it has finished on
  // the device (its fence, queried without waiting), so that a hook running
  // other lanes' units beside it knows when to hand back (M6 P4c). True
  // outside any hook, and when the fence cannot be read (the step's own wait
  // then reports it).
  bool OverlappedStepDone();
  // Inside a DirectStep's `meanwhile` callback: whether the step that fired
  // it is still pending on the device (queried without waiting). False
  // outside `meanwhile` or once complete/unreadable.
  bool DirectStepPending();
  // A step's fence state (NodeSettings::hold_steps: pending while held).
  std::expected<providers::FenceState, providers::Failure> QueryStep(providers::FenceId fence);
  // Direct steps queued inside another step's hook, beside it in flight
  // (a host-only hook, such as the streaming drain's, queues none): a
  // host-timed sample whose window it moved in, the outer step's or the
  // nested one's, timed other work too.
  std::uint64_t overlapped_steps() const { return overlapped_steps_; }
  // Of those, the ones queued while the outer step was still in flight on
  // the device (its fence pending): simultaneous device work, not a hook
  // that ran after the outer step had already finished.
  std::uint64_t concurrent_steps() const { return concurrent_steps_; }
  class ScopedStepOverlap {
   public:
    ScopedStepOverlap(PagedNode& node, std::function<void()> callback) : node_(node) {
      if (!callback) return;
      active_ = true;
      previous_ = std::exchange(node_.step_overlap_, {});
      if (previous_) {
        node_.step_overlap_ = [this, cb = std::move(callback)]() {
          if (auto prev = std::exchange(previous_, {})) prev();
          cb();
        };
      } else {
        node_.step_overlap_ = std::move(callback);
      }
    }
    ScopedStepOverlap(const ScopedStepOverlap&) = delete;
    ScopedStepOverlap& operator=(const ScopedStepOverlap&) = delete;
    ScopedStepOverlap(ScopedStepOverlap&&) = delete;
    ScopedStepOverlap& operator=(ScopedStepOverlap&&) = delete;
    ~ScopedStepOverlap() {
      if (active_) node_.step_overlap_ = std::move(previous_);
    }

   private:
    PagedNode& node_;
    std::function<void()> previous_;
    bool active_ = false;
  };
  // The scheduler's wake flag and the device lane, for tests of the
  // runtime wake (whether they are told to poll ahead of a step's end).
  const base::WakeFlag& wake() const { return wake_; }
  const scheduler::DeviceService& device_lane() const { return *device_lane_; }
  // Runs `call` on the scheduler's thread.
  Status Call(std::function<Status()> call, std::string_view what);
  // Runs scheduler-owned metadata work (SetSource, PinPlaces, etc.) on the
  // scheduler's thread: directly before Run() or when already on it, or via
  // CallMetadata() (without SyncWeightFiles) once Run() has started threads.
  Status WithScheduler(std::function<Status()> call, std::string_view what);

  // Weight files (the header's paragraph). `open` opens the file for
  // direct reads and checks it, returning a descriptor the node then owns,
  // or why not; it runs on the driver whenever the file opens. After
  // Start. The file stays registered for the node's life.
  using WeightFileOpener = std::function<std::expected<int, std::string>()>;
  std::expected<scheduler::FileId, std::string> AddWeightFile(int owner, WeightFileOpener open);
  // Activating opens each of the owner's files that is closed, all or none
  // (the first refusal leaves the owner inactive with none open, and is
  // returned); deactivating closes each one no read is using now, the rest
  // at a later SetActive or page-in entry. Driver.
  Status SetActive(int owner, bool on);
  bool active(int owner) const { return !inactive_.contains(owner); }
  // What SetActive left to do: active owners' closed files opened (the
  // first refusal returned) and inactive owners' files closed once no read
  // uses them. Each page-in entry calls it first; nothing to do costs a
  // flag's test. Driver.
  Status SyncWeightFiles();
  // A file's descriptor now (-1: closed); a model's own direct reads
  // (Qwen3.8's n-gram rows) take it while the model runs. Driver.
  int WeightFileDescriptor(scheduler::FileId file) const;
  // Weight files open now: all, or `owner`'s. Driver.
  std::size_t open_weight_files(std::optional<int> owner = std::nullopt) const;
  // Weight files registered, open or not: all, or `owner`'s. Driver.
  std::size_t weight_files(std::optional<int> owner = std::nullopt) const;
  // Makes room for `closure` under the budget and materializes it
  // (AcquireProgram), never evicting a workspace. `over_budget`,
  // if given, says whether a refusal was the budget's (WorkError::
  // kOverBudget: the closure does not fit beside what is leased), a clean
  // refusal before any victim was chosen.
  Status Acquire(const catalog::Closure& closure, scheduler::AcquireReport& report,
                 std::string_view what, bool* over_budget = nullptr);
  // Copies `bytes` between device memory at `device` and pinned host memory
  // at `host` (to the host if `to_host`), as one job on `stream` over
  // `closure`, which must hold the device range (a step of the request
  // open there, if one is). Returns once the copy's fence completed.
  Status Copy(std::uint32_t stream, const catalog::Closure& closure, std::uint64_t device,
              void* host, std::uint64_t bytes, bool to_host, std::string_view what);
  // A branch's places of shared state blocks (D-146) mapped (kAlias) or
  // unmapped (kUnalias) on the VMM lane, between jobs, with no create or
  // release (scheduler::RegionWork). The provider's outcome is left in
  // `work.result`, an unknown one included (unlike the node's own region
  // work, which fails stop on it): its caller keeps what that leaves
  // charged and quarantined (LiveState). The lane concludes it (the call
  // returned and it leases nothing), so the scheduler serves on.
  Status Alias(scheduler::RegionWork work, std::string_view what);

 private:
  std::shared_ptr<providers::CollectiveProvider> collective_;
  providers::CollectivePool communication_{};
  Status FreePinnedRegion(void* pointer, catalog::MemoryClass kind);
  std::expected<void*, std::string> AllocatePinnedRegion(std::uint64_t bytes, int owner,
                                                         std::vector<catalog::ExtentId>& staging,
                                                         bool* over_budget, bool host_domain,
                                                         catalog::MemoryClass kind);
  friend struct PagedWeightsTestAccess;
  friend class LiveState;
  friend class ModelRunner;
  friend class StagedExecution;
  friend class RunnerOwner;
  friend class PromptBatch;
  void KeepModelRoot(RetainedModelRoot& root);
  void RetireModelRoot(RetainedModelRoot& root);
  RetainedModelRoot* model_roots_ = nullptr;
  struct WeightFile {
    int owner = kShared;
    scheduler::FileId id;
    WeightFileOpener open;
    int fd = -1;  // owned, and installed in the scheduler's table, while open
  };
  // Opens `owner`'s closed files, all or none.
  Status OpenWeightFiles(int owner);
  // Closes the files of inactive owners (all files with `every`, at the
  // end) that no read uses; true if none is left open that should not be.
  bool CloseWeightFiles(bool every);
  std::set<int> inactive_;
  bool files_unsettled_ = false;  // SyncWeightFiles has something to do
  // The scheduler's closed-file read refusals a failed lease last reported
  // (BeginRequest names the cause when the count grew).
  std::uint64_t closed_reads_reported_ = 0;
  // Driver-owned intrusive list. TearDown drains these tickets before model
  // extents or sources can be released; each LiveState owns its stable ticket.
  LiveState* preparing_state_ = nullptr;
  std::unique_ptr<SupplementalRun> supplemental_;
  // Scheduler control only: unlike page-in entry points, no file opens precede
  // validation of a supplemental closure. Uses the normal control queue.
  Status CallMetadata(std::function<Status()> call, std::string_view what);
  // A request open on a stream: its task's channel and ProgramDone, and a
  // sorted copy of its closure.
  Status MapRegion(Mapped& mapped, std::string name, std::uint64_t bytes,
                   providers::BackingKind kind, catalog::MemoryClass memory_class,
                   catalog::Recovery recovery, int owner, bool resident,
                   std::uint64_t virtual_capacity = 0);
  Status GrowMapped(Mapped& mapped, std::uint64_t bytes, providers::BackingKind kind,
                    catalog::MemoryClass memory_class, catalog::Recovery recovery, int owner,
                    bool* over_budget = nullptr);
  // RetireMapped's work: an owned region's backing retired on the backing
  // lane and its extents forgotten. `pinned`: its extents are kPinned
  // (an owner's allocation, Catalog::BeginRetirePinned); otherwise they
  // are a resident workspace's discardable scratch, retired as an eviction
  // (Catalog::BeginEvict) once nothing leases them.
  Status RetireOwned(Mapped& mapped, bool pinned);
  Status RetireBacking(Mapped& mapped, bool pinned,
                       const std::shared_ptr<scheduler::RegionResult>& result);
  Status Region(scheduler::RegionWork work, std::string_view what, bool unknown_returns = false);
  Status RegionCatalog(std::function<Status()> mutation, std::string_view what);
  // The driver, after a charge for memory outside the pool (host payments,
  // pinned staging) shed the pool's empty handles it displaced (G3): waits
  // until they are released, never for a pool regrowing within its
  // headroom, under the node's patience. False, with what the pool still
  // holds past the headroom in `excess_bytes`, when it could not give them
  // back (a release refused or of unknown outcome, or a hang cancelled):
  // the caller refuses the charge, or, forced, keeps it (counted, logged).
  bool SettleShed(std::string_view what, std::uint64_t* excess_bytes);
  // The scheduler's thread, in a charge's transaction: charges whose
  // forgetting failed (their transaction never ran), forgotten now.
  void ForgetStaleCharges();
  struct OpenRequest {
    OpenRequest() = default;
    OpenRequest(const OpenRequest&) = delete;
    OpenRequest& operator=(const OpenRequest&) = delete;
    OpenRequest(OpenRequest&&) = delete;
    OpenRequest& operator=(OpenRequest&&) = delete;
    // Extra closure/catalog/held capacities, destroyed before their refund.
    ~OpenRequest();
    HostPayment replacement_payment;
    RequestExtension extension;
    std::string what;
    catalog::Closure closure;
    std::uint64_t request = 0;
    scheduler::ProgramDone done;
    scheduler::RequestChannel channel;
    // Set only for progressive loading requests (BeginLoadingRequest, M6 P5c2).
    std::unique_ptr<scheduler::LoadingRequestChannel> loading_channel;
    // Extents owned by still-loading swap groups (>= commit_after).
    std::vector<catalog::ExtentId> deferred_extents;
    // Direct steps: the request was cancelled (its task ends; no step may
    // follow), or a step's end can never be proven (its lease kept).
    bool cancelled = false;
    bool unproven = false;
    // Of those, the direct steps whose external work (each counted on the
    // channel) was never seen to end, which a later stream fence can prove
    // (ProveDirectStep); a supplemental operation's, which its retirement
    // proves (FinishSupplemental); and other work's (a scheduled step's,
    // whose operation the device lane quarantined, faulting the scheduler),
    // which nothing short of a restart does (FenceStream refuses it).
    std::uint32_t direct_unproven = 0;
    // A direct step of this request is in flight while the step hook
    // (ScopedStepOverlap) runs other work on the driver: it cannot end.
    bool overlapped = false;
    bool supplemental_unproven = false;
    bool other_unproven = false;
    // The fences of those direct steps, recorded but never seen complete:
    // released once a later fence proves them (ProveDirectStep).
    std::vector<providers::FenceId> lost_fences;
  };
  Status ApplyRequestReplacement(OpenRequest& open, catalog::Closure& next,
                                 scheduler::Scheduler::LeaseReplacementStorage* prepared,
                                 HostPayment& payment, bool& applied);
  // A job's times on the device lane's thread, read once it has retired.
  struct Timing {
    std::chrono::steady_clock::time_point started;
    std::chrono::steady_clock::time_point queued;
    bool ran = false;
  };

  void Round();
  // One wait of the driver's under its patience: Begin and End told, the
  // node's progress watched, the patience asked every kPatienceCheck.
  class Waiter;
  Patience& patience() { return patience_ != nullptr ? *patience_ : own_patience_; }
  // A cancelled wait's patience gave up: the default's last resort.
  [[noreturn]] static void GiveUp(std::string_view what);
  // `job`, timed into `timing` and between the stream's events.
  scheduler::DeviceJob Timed(scheduler::DeviceJob job, std::uint32_t stream, Timing& timing);
  void Note(std::uint32_t stream, std::chrono::steady_clock::time_point called,
            const Timing& timing, std::optional<double> device_ms = std::nullopt);
  Status Step(std::uint32_t stream, OpenRequest& open, const catalog::Closure& closure,
              scheduler::DeviceJob job, std::string_view what,
              const std::function<void()>& meanwhile, JobReport* report, bool overlap_submission);
  // Step's direct form (NodeSettings::direct_steps).
  Status DirectStep(std::uint32_t stream, OpenRequest& open, scheduler::DeviceJob job,
                    std::string_view what, const std::function<void()>& meanwhile,
                    JobReport* report);
  // Direct steps whose end could not be proven (their request's lease
  // kept), and nothing else unproven: a later fence on their stream,
  // recorded and seen complete on the driver, proves they ended (stream
  // order). Their external work is then counted retired and the request
  // cancelled, so EndRequest releases its lease.
  Status ProveDirectStep(std::uint32_t stream, OpenRequest& open);
  // A request that can take no further step: awaited and erased, with the
  // error `why`; one whose work is unproven is kept (as EndRequest keeps
  // it), for FenceStream to prove and end.
  Status Ended(std::uint32_t stream, std::string_view what, std::string_view why);
  void Signal(std::uint64_t request);
  // Ends every open request holding any of `extents`; how many.
  std::expected<std::uint64_t, std::string> EndRequestsOver(
      std::span<const catalog::ExtentId> extents);

  const std::uint64_t lifetime_generation_;  // process-local opaque token issuer
  NodeSettings settings_;
  QuietPatience own_patience_{settings_.quiet};
  Patience* patience_ = nullptr;
  std::uint64_t hang_cancels_ = 0;
  // SettleShed's counts (shed_wait_counts), and the charges whose
  // forgetting failed (ForgetStaleCharges; the driver adds, a transaction
  // the driver waits for takes).
  std::atomic<std::uint64_t> shed_calls_{0};
  std::atomic<std::uint64_t> shed_blocked_{0};
  std::atomic<std::uint64_t> shed_blocked_ns_{0};
  std::atomic<std::uint64_t> shed_longest_ns_{0};
  std::atomic<std::uint64_t> shed_refused_{0};
  std::vector<catalog::ExtentId> stale_charges_;
  std::atomic<std::uint64_t> waits_ended_{0};  // part of progress()
  std::unique_ptr<providers::VmmProvider> memory_;
  std::unique_ptr<providers::DeviceExecution> execution_;
  std::unique_ptr<providers::Storage> storage_;
  std::unique_ptr<CountingStorage> counting_;  // over storage_: what the storage lane calls
  std::vector<providers::StreamId> streams_;   // compute streams, then the copy stream
  // Each stream's recent step walls, for the driver's wait (Step,
  // DirectStep): kept across its requests, as the device lanes keep theirs.
  // The driver's alone.
  std::map<std::uint32_t, base::Expectation> walls_;
  std::size_t device_class_ = 0;
  std::size_t host_class_ = 0;

  catalog::Catalog catalog_;
  // Shard openers may own paid artifact metadata. The scheduler/lanes retire
  // before these callbacks; their final payments must refund a live catalog.
  std::vector<WeightFile> weight_files_;
  catalog::DomainId domain_;
  catalog::DomainId host_domain_;
  bool unified_memory_ = true;
  std::vector<Span> spans_;  // sorted by base once setup ends
  base::Bytes budget_;
  std::string pool_shortfall_;

  Mapped zone_;
  // A workspace: the activations and the GGML pool (MapWorkspace).
  struct Workspace {
    Mapped activations;
    Mapped pool;
  };
  Workspace workspace_;  // the shared one (kShared)
  // Models' own workspaces (MapModelWorkspace), by owner. A map: entries
  // stay where they are while others come and go.
  std::map<int, Workspace> model_workspaces_;
  bool workspace_pageable_ = false;
  const Workspace& WorkspaceOf(int owner) const {
    const auto found = model_workspaces_.find(owner);
    return found == model_workspaces_.end() ? workspace_ : found->second;
  }
  Workspace& WorkspaceOf(int owner) {
    const auto found = model_workspaces_.find(owner);
    return found == model_workspaces_.end() ? workspace_ : found->second;
  }
  bool any_workspace_mapped() const {
    return workspace_.activations.reservation.valid() || workspace_.pool.reservation.valid() ||
           !model_workspaces_.empty();
  }
  // Before Start: both regions reserved (and, resident, backed) and
  // cataloged, their spans owned by `owner`.
  Status MapWorkspaceRegions(Workspace& workspace, int owner, std::uint64_t activations,
                             std::uint64_t pool, std::uint64_t virtual_capacity, bool pageable);
  // After Start: both regions' virtual reservations, on the backing lane.
  Status ReserveWorkspaceRegions(Workspace& workspace, int owner, std::uint64_t activations,
                                 std::uint64_t pool, std::uint64_t virtual_capacity,
                                 bool* over_budget);
  Status GrowWorkspaceRegions(Workspace& workspace, int owner, std::uint64_t activations,
                              std::uint64_t pool, bool* over_budget);
  // A pageable workspace's extents get their map-only sources, pinned at
  // their places: every extent at Start, each new one as it grows after.
  scheduler::PageSource WorkspaceSource(const Mapped& mapped, std::size_t index) const;
  Status RegisterWorkspaceSources(const Mapped& mapped);
  Status GrowPageable(Mapped& mapped, int owner, std::uint64_t bytes, bool* over_budget = nullptr);
  // ReleaseModelWorkspace's last step for a pageable workspace once none
  // of its extents is resident: its places, extents and spans forgotten,
  // then its reservations freed.
  Status ForgetPageable(Workspace& workspace);
  std::shared_ptr<StagingLifetime> staging_lifetime_ = std::make_shared<StagingLifetime>();
  std::vector<void*> pinned_;
  // The quarantine (KeepPinned): allocations of pinned_ taken out of use,
  // each with the stream whose fence frees it (none: teardown's), or a
  // ring's landing (never freed); the streams marked unproven; the rings
  // RetireRing kept (never destroyed).
  struct Quarantined {
    void* pointer = nullptr;
    std::optional<std::uint32_t> stream;
    bool ring = false;
  };
  std::vector<Quarantined> quarantine_;
  std::vector<std::uint32_t> unproven_streams_;
  std::vector<providers::Storage*> retired_rings_;
  // Frees what the quarantine holds for `stream` (none: every stream's,
  // untagged included, at teardown) now that a fence proved its end, and
  // clears the stream's mark; what cannot be freed stays quarantined, and
  // every failure is returned. Rings' landings are never freed.
  Status ReleaseQuarantine(std::optional<std::uint32_t> stream);
  Status ReleaseQuarantinedPinned(void* pointer);

  // ChargeHost, with what a refused charge asks the reclaim order for.
  bool ChargeHostFor(std::uint64_t bytes, ReclaimFor what, bool required);
  // The host memory charged beside the catalog (ChargeHost).
  bool Recharge(std::uint64_t total, bool force, std::uint64_t* shortfall);
  // The device-side CUDA graph memory charged in domain_ (discrete GPUs).
  bool RechargeDeviceGraph(std::uint64_t total, bool force, std::uint64_t* shortfall);
  // One pinned runtime extent `held`, of `charged` bytes, set to `bytes` in
  // whole extents in `target_domain`: growth that does not fit the domain's
  // budget is refused (unless `force`), the shortfall in *shortfall.
  bool ChargeRuntime(catalog::ExtentId& held, std::uint64_t& charged, std::uint64_t bytes,
                     bool force, std::uint64_t* shortfall, std::string_view what,
                     catalog::DomainId target_domain);
  base::Bytes host_budget_;
  bool host_budget_set_ = false;
  std::uint64_t token_charged_ = 0;
  catalog::ExtentId token_extent_;
  std::uint64_t request_charged_ = 0;
  catalog::ExtentId request_extent_;
  std::uint64_t host_floor_ = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t host_total_ = 0;
  std::uint64_t device_graph_floor_ = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t device_graph_total_ = 0;
  std::uint64_t device_graph_charged_ = 0;
  std::uint64_t device_graph_asking_ = 0;
  catalog::ExtentId device_graph_extent_;
  std::unique_ptr<HostPayment::Releases, HostPayment::DropReleases> host_releases_;
  void CollectHostReleases();
  // Catalog/span vector capacity remains node-owned after geometry retirement.
  std::shared_ptr<scheduler::EvictionReceipt> eviction_receipt_;  // driver only
  std::uint64_t region_metadata_bytes_ = 0;
  // Fixed runtime metadata admitted at Open, before a backing lane can allocate
  // its shared transfer ledger (also in shared mode). Retained with the node.
  std::shared_ptr<ExecutionMetadataAllowance> pool_metadata_;
  std::uint64_t host_charged_ = 0;  // the extent's size: whole extents past the floor
  std::uint64_t host_asking_ = 0;   // a host charge's bytes while it asks the reclaimer
  std::uint64_t host_overcharges_ = 0;
  std::uint64_t refused_shortfall_ = 0;
  catalog::ExtentId host_extent_;
  Reclaimer reclaimer_;
  bool reclaiming_ = false;
  // The reclaimer asked for `needed` (ChargeHost, Pinned); what it freed.
  std::uint64_t AskReclaim(std::uint64_t needed, ReclaimFor what,
                           std::span<const catalog::ExtentId> protect = {});
  // The bytes past the budget an allocation of `bytes` would take now (0:
  // it fits), on the scheduler's thread.
  std::uint64_t Shortfall(std::uint64_t bytes) const;

  // ReserveStaging's buffer; and one an unproven copy took out of use
  // (ReturnStaging), whose reservation RestoreStaging makes again once a
  // fence has freed it.
  void* staging_ = nullptr;
  std::uint64_t staging_bytes_ = 0;
  bool staging_taken_ = false;
  void* staging_lost_ = nullptr;
  std::uint64_t staging_owed_ = 0;
  void RestoreStaging();

  // Before the scheduler, so it outlives the programs that refer to it.
  std::map<std::uint32_t, std::unique_ptr<OpenRequest>> requests_;  // by stream
  std::atomic<std::size_t> open_requests_{0};  // requests_.size(), for other threads
  base::WakeFlag wake_;
  std::unique_ptr<scheduler::CompletionBoard> board_;
  std::unique_ptr<scheduler::StorageService> storage_lane_;
  std::unique_ptr<scheduler::DeviceService> device_lane_;
  std::unique_ptr<scheduler::BackingService> backing_lane_;
  std::unique_ptr<scheduler::DeviceService> copy_lane_;  // settings_.copy_lane
  std::unique_ptr<scheduler::Scheduler> scheduler_;
  std::vector<std::jthread> threads_;  // the scheduler first
  std::optional<std::expected<void, scheduler::Fault>> stopped_;
  std::uint64_t request_ = 0;
  bool torn_down_ = false;
  bool zone_buffers_registered_ = false;
  std::string zone_buffer_registration_error_;
  bool hang_cancelled_ = false;   // TakeHangCancelled
  std::vector<StepTimes> times_;  // by compute stream
  friend class SharedCompilerAllowance;
  // A freshly created worker borrows only this driver's compiler until join.
  inline static thread_local std::thread::id compiler_driver_{};
  std::uint64_t submission_lookaheads_ = 0;
  std::uint64_t direct_steps_ = 0;
  bool job_active_ = false;  // no acquisition/reclaimer callback from a job's meanwhile hook
  std::function<void()> step_overlap_;
  std::vector<providers::FenceId> overlap_fences_;  // the steps whose hooks run, innermost last
  std::optional<providers::FenceId> meanwhile_fence_;
  std::uint64_t overlapped_steps_ = 0;
  std::uint64_t concurrent_steps_ = 0;
  // By compute stream: the marks before and after its job.
  std::vector<std::pair<providers::TimingMark, providers::TimingMark>> events_;
};

}  // namespace llmp::engine

#endif  // LLMP_ENGINE_PAGED_NODE_H_
