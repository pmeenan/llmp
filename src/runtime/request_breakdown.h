// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Where a request's time went (M6 S2; docs/runtime-serving.md "Request
// breakdown"): its wall time, from arrival to its response's end, split
// into the time it waited in the queue before it was first taken up,
// paging it waited for while admitted (a swap that made its model
// resident, its own conversation state spilled or restored), the device
// units it took part in through its first token and after it, and the
// time it was set aside (a yield to the queue for its client or for
// another model's turn, a preemption within its cohort). What none of
// them covers (other members' units, host work between units, delivering
// output) is the remainder, `other`, reported as its own part, so the
// parts always add up to the wall time.
//
// Each part is measured on its own, from timestamps the driver takes at
// unit boundaries: no device synchronization and no lock (D-007). Counts,
// bytes and times only: no request or output text (D-014).

#ifndef LLMP_RUNTIME_REQUEST_BREAKDOWN_H_
#define LLMP_RUNTIME_REQUEST_BREAKDOWN_H_

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>

namespace llmp::runtime::api {

// Paging a request waited for while admitted: a swap unit for its model
// (SwapParts' bytes), or its own state spilled or restored within a unit.
struct Paging {
  double seconds = 0;               // the driver's wall time it took
  double restore_seconds = 0;       // of which restoring conversation state
  std::uint64_t read_bytes = 0;     // weights and state read in
  std::uint64_t written_bytes = 0;  // conversation state written out (spilled)
  bool swap = false;                // a swap made its model resident
};

// The accumulation, carried with the request across its yields (the
// server's queued record) and finished when its response ends. Driver only.
class RequestBreakdown {
 public:
  using Clock = std::chrono::steady_clock;

  // Taken up by the driver (a cooperative Start that took it, or the
  // serial path): the first time ends its queue wait from `queued_at`, a
  // later one the pause its last SetAside began.
  void TakenUp(Clock::time_point queued_at, Clock::time_point now);
  // Set aside to wait in the queue again (it yielded its place).
  void SetAside(Clock::time_point now);
  // Preempted within its cohort (its state set aside for its peers) for
  // `seconds`, now ended.
  void Preempted(double seconds);
  void Paged(const Paging& paging);
  // A unit committed its tokens (Exchange::Generated): the first is its
  // first token.
  void Emitted(Clock::time_point now);
  // A device unit it took part in, `seconds` of it its own compute: its
  // first token's through the unit that committed it (Emitted before this).
  void Computed(double seconds);

  struct Report {
    double wall = 0;   // arrival to the end
    double queue = 0;  // arrival to first taken up
    double paging = 0;
    double restore = 0;      // of paging, conversation state restored
    double first_token = 0;  // device units through the first token
    double compute = 0;      // device units after it
    double paused = 0;       // set aside: in the queue again, or preempted
    double other = 0;        // wall less every part above (restore inside paging)
    std::optional<double> time_to_first_token;
    std::uint32_t pauses = 0;
    std::uint32_t swaps = 0;
    std::uint64_t read_bytes = 0;
    std::uint64_t written_bytes = 0;
    // A swap, paging or a pause touched it (what the log reports).
    bool involved() const {
      return swaps != 0 || pauses != 0 || paging > 0 || read_bytes != 0 || written_bytes != 0;
    }
  };
  // The report at `ended`.
  Report Finish(Clock::time_point queued_at, Clock::time_point ended) const;

 private:
  bool taken_up_ = false;
  std::optional<Clock::time_point> set_aside_;
  std::optional<Clock::time_point> first_token_at_;
  bool first_token_done_ = false;  // a unit after the first token's: compute
  double queue_ = 0;
  double paused_ = 0;
  double paging_ = 0;
  double restore_ = 0;
  double first_token_ = 0;
  double compute_ = 0;
  std::uint32_t pauses_ = 0;
  std::uint32_t swaps_ = 0;
  std::uint64_t read_bytes_ = 0;
  std::uint64_t written_bytes_ = 0;
};

// The request log's text for a report ("queue 0.010 s, paging ...").
std::string Describe(const RequestBreakdown::Report& report);

}  // namespace llmp::runtime::api

#endif  // LLMP_RUNTIME_REQUEST_BREAKDOWN_H_
