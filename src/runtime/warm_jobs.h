// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Explicit warm jobs (D-041, M6 W2; docs/runtime-serving.md#warm-jobs): a
// request on the management API (D-064) to bring a model's weights into the
// node's free room ahead of its use. Capacity-constrained: a step reads only
// what fits in the budget's free room now, through the ordinary page-in path,
// and never evicts anything for room (D-007); an absent or unregistered model
// is refused, never downloaded. Each job has an id, progress (the model's
// weight bytes and extents resident against all of them), a status with the
// reason it stopped, cancellation and retry. It yields to serving: the driver
// runs a bounded step only while idle (no request queued or running), so a
// request for any model waits at most for the step under way.
//
// This is the jobs' state machine, vendor-free: the node's side is a
// WarmNode (the serving backend over Server::Warm, a fake in the tests). All
// of it runs on the driver's thread (the node routes' answers and the idle
// steps alike), so it takes no lock.

#ifndef LLMP_RUNTIME_WARM_JOBS_H_
#define LLMP_RUNTIME_WARM_JOBS_H_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "runtime/api.h"

namespace llmp::runtime {

// One warm step's outcome and the model's weights after it.
struct WarmStepReport {
  enum class Outcome : std::uint8_t {
    kProgress,  // read something (or sized only), more is absent
    kResident,  // every weight extent is resident: nothing left to do
    kNoRoom,    // the next absent extent does not fit in the free room
    kWaiting,   // it fits once releases already in flight land
  };
  Outcome outcome = Outcome::kProgress;
  std::uint64_t weight_bytes = 0;  // all of the model's weights
  std::uint64_t resident_bytes = 0;
  std::size_t weight_extents = 0;
  std::size_t resident_extents = 0;
  std::uint64_t loaded_bytes = 0;  // this step read in
  std::uint64_t free_bytes = 0;    // the budget's free room after it
  std::uint64_t next_bytes = 0;    // kNoRoom, kWaiting: the next absent extent
  double seconds = 0;              // the step's read
  bool read = false;               // a read ran (a job counts it as a step)
};

// One of a model's weight extents as a warm step sizes it.
struct WarmExtent {
  enum class State : std::uint8_t {
    kResident,
    kAbsent,    // not resident, nothing moving it: a step may read it
    kInFlight,  // another reader's load or an eviction under way
  };
  std::uint64_t bytes = 0;
  State state = State::kAbsent;
};

// A step's plan over a model's extents (each once, in their order): the
// report's totals, room and outcome, and the batch to read (indices into
// the extents): a prefix of the absent ones, the first layers first, within
// the free room and `chunk_bytes` (the first alone when larger, if it
// fits). It ends at an extent in flight, so the order holds. Without a
// batch the step waits when the next extent is in flight or fits once the
// releases in flight (`evicting_bytes`) land, and has no room otherwise.
// `chunk_bytes` 0 sizes only (kProgress while any is absent).
struct WarmPlan {
  WarmStepReport report;
  std::vector<std::size_t> batch;
  std::uint64_t batch_bytes = 0;
};
WarmPlan PlanWarmStep(std::span<const WarmExtent> extents, std::uint64_t free_bytes,
                      std::uint64_t evicting_bytes, std::uint64_t chunk_bytes);

// Request parameters for explicit warm jobs (M6 W2, D-041): warms the
// model's weights and, when provided, saved/spilled conversation state.
struct WarmRequest {
  std::string model;
  std::optional<std::string> conversation_handle;  // optional continuation/conversation ID
  std::string principal_scope;  // caller scope for handle lookup (never rendered)
};

// The node's side of warm jobs.
class WarmNode {
 public:
  WarmNode() = default;
  WarmNode(const WarmNode&) = delete;
  WarmNode& operator=(const WarmNode&) = delete;
  WarmNode(WarmNode&&) = delete;
  WarmNode& operator=(WarmNode&&) = delete;
  virtual ~WarmNode() = default;
  // Why `model` cannot be warmed (no such model: 404; still registering:
  // 503; its registration failed or is unsupported), or nothing.
  virtual std::optional<api::Error> Refusal(std::string_view model) = 0;
  // One bounded step: at most `chunk_bytes` of the model's absent weights,
  // in their order, read into the free room (the first absent extent alone
  // when it is larger, if it fits); 0 sizes only, reading nothing. An error
  // is the step's failure (the job fails with it).
  virtual std::expected<WarmStepReport, std::string> Step(std::string_view model,
                                                          std::uint64_t chunk_bytes) = 0;
  // Restores saved/spilled conversation state identified by
  // `conversation_handle` into free room (never evicting for room, D-007).
  // Returns true if the conversation state is resident/warmed, false if the
  // handle was not found, or an error on failure/insufficient room.
  virtual std::expected<bool, std::string> WarmConversation(
      std::string_view model, std::string_view conversation_handle,
      std::string_view principal_scope = {}) {
    (void)model;
    (void)conversation_handle;
    (void)principal_scope;
    return false;
  }
};

enum class WarmStatus : std::uint8_t { kQueued, kRunning, kDone, kFailed, kCancelled };
std::string_view ToString(WarmStatus status);

struct WarmJob {
  std::string id;  // "warm-N", the model's for the process's life
  std::string model;
  WarmStatus status = WarmStatus::kQueued;
  std::string reason;          // why it stopped (empty while queued or running)
  std::uint32_t attempts = 0;  // submissions and retries that started it again
  // Progress, as of its last step (or its submission's sizing).
  std::uint64_t weight_bytes = 0;
  std::uint64_t resident_bytes = 0;
  std::size_t weight_extents = 0;
  std::size_t resident_extents = 0;
  std::uint64_t free_bytes = 0;
  // This attempt's work: bytes read, steps and their seconds, and the
  // requests served ahead of it while it waited (it yields to serving).
  std::uint64_t warmed_bytes = 0;
  std::uint32_t steps = 0;
  double step_seconds = 0;
  std::uint32_t yields = 0;
  std::string conversation_handle;  // optional requested continuation/conversation handle
  std::string principal_scope;      // caller scope for handle lookup (never rendered)
  bool conversation_warmed = false;
  struct PendingConversation {
    std::string principal_scope;
    std::string handle;
  };
  std::vector<PendingConversation> pending_conversations;
  bool active() const { return status == WarmStatus::kQueued || status == WarmStatus::kRunning; }
};

class WarmJobs {
 public:
  using Clock = std::chrono::steady_clock;
  // A step's read at most: one extent past it when an extent is larger.
  // The chunk bounds how long a request arriving mid-step waits: on GB10
  // 128 MiB read at 12.2-12.7 GB/s with ~12 ms steps, against 13.0-13.3
  // GB/s with 41-100 ms steps for 512 MiB-2 GiB
  // (docs/runtime-serving.md#warm-jobs-measured).
  static constexpr std::uint64_t kChunkBytes = std::uint64_t{128} << 20U;
  // How soon a job whose room is still in flight (releases, or another
  // reader's load of its next extent) steps again: the driver's idle poll
  // waits for it (Backend::WarmDue), not for its maintenance tick.
  static constexpr std::chrono::milliseconds kWaitRetry{50};

  explicit WarmJobs(std::uint64_t chunk_bytes = kChunkBytes) : chunk_bytes_(chunk_bytes) {}

  // The management API's warm routes, as the node's queries name them:
  //   "warm"                   POST {"model": NAME}: submit (idempotent: an
  //                            active job is returned as it is; an ended
  //                            one starts again)
  //   "warm-jobs"              GET: every job
  //   "warm-jobs/ID"           GET: one job
  //   "warm-jobs/ID/cancel"    POST: cancel a queued or running job
  //   "warm-jobs/ID/retry"     POST: start an ended job again (an active
  //                            one is returned as it is)
  // A JSON body (one object and a newline), or the refusal.
  std::expected<std::string, api::Error> Answer(std::string_view query, std::string_view body,
                                                WarmNode& node,
                                                std::string_view principal_scope = {});
  // Whether `query` is one of the routes above.
  static bool Handles(std::string_view query);

  std::expected<WarmJob, api::Error> Submit(std::string_view model, WarmNode& node);
  std::expected<WarmJob, api::Error> Submit(const WarmRequest& request, WarmNode& node);
  std::expected<WarmJob, api::Error> Retry(std::string_view id, WarmNode& node);
  std::expected<WarmJob, api::Error> Cancel(std::string_view id);
  std::optional<WarmJob> Get(std::string_view id) const;
  std::vector<WarmJob> List() const;  // by id

  // Whether a job is queued or running.
  bool Pending() const { return !queue_.empty(); }
  // When the head job's next step is due: none without a job, zero when it
  // may run now, else how long its room in flight is still waited for
  // (rounded up to whole milliseconds, so a poll on it never spins).
  std::optional<std::chrono::milliseconds> Due(Clock::time_point now) const;
  // Whether the idle driver may run a step now.
  bool Ready(Clock::time_point now) const { return !queue_.empty() && now >= wait_until_; }
  // One bounded step of the job at the head of the queue (the driver's,
  // idle; nothing before it is due). It finishes the job (done, failed or no
  // room) or leaves it running for the next. Only a step that read counts
  // in the job's steps; one that waited does not.
  void Step(WarmNode& node, Clock::time_point now);
  // The driver took a request while a job was pending: it yielded to it.
  void Yielded();

  static std::string Render(const WarmJob& job, std::string_view viewer_scope = {});
  std::string RenderList(std::string_view viewer_scope = {}) const;

 private:
  WarmJob* Find(std::string_view id);
  std::expected<WarmJob, api::Error> Start(WarmJob& job, WarmNode& node);
  void Finish(WarmJob& job, WarmStatus status, std::string reason);
  static void Apply(WarmJob& job, const WarmStepReport& report);

  std::uint64_t chunk_bytes_;
  std::uint64_t next_id_ = 1;
  std::map<std::string, WarmJob, std::less<>> jobs_;  // by model: one each
  std::deque<std::string> queue_;                     // models, the running one first
  Clock::time_point wait_until_{};
};

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_WARM_JOBS_H_
