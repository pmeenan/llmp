// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/request_breakdown.h"

#include <format>

namespace llmp::runtime::api {
namespace {
double Seconds(RequestBreakdown::Clock::duration d) {
  return std::chrono::duration<double>(d).count();
}
}  // namespace

void RequestBreakdown::TakenUp(Clock::time_point queued_at, Clock::time_point now) {
  if (!taken_up_) {
    taken_up_ = true;
    queue_ = Seconds(now - queued_at);
  } else if (set_aside_) {
    paused_ += Seconds(now - *set_aside_);
  }
  set_aside_.reset();
}

void RequestBreakdown::SetAside(Clock::time_point now) {
  if (set_aside_) return;  // already waiting: its pause began then
  set_aside_ = now;
  ++pauses_;
}

void RequestBreakdown::Preempted(double seconds) {
  paused_ += seconds;
  ++pauses_;
}

void RequestBreakdown::Paged(const Paging& paging) {
  paging_ += paging.seconds;
  restore_ += paging.restore_seconds;
  read_bytes_ += paging.read_bytes;
  written_bytes_ += paging.written_bytes;
  if (paging.swap) ++swaps_;
}

void RequestBreakdown::Emitted(Clock::time_point now) {
  if (!first_token_at_) first_token_at_ = now;
}

void RequestBreakdown::Computed(double seconds) {
  (first_token_done_ ? compute_ : first_token_) += seconds;
  first_token_done_ = first_token_at_.has_value();
}

RequestBreakdown::Report RequestBreakdown::Finish(Clock::time_point queued_at,
                                                  Clock::time_point ended) const {
  Report r;
  r.wall = Seconds(ended - queued_at);
  // Never taken up (a refusal before admission): it waited throughout.
  r.queue = taken_up_ ? queue_ : r.wall;
  r.paused = paused_ + (set_aside_ ? Seconds(ended - *set_aside_) : 0.0);
  r.paging = paging_;
  r.restore = restore_;
  r.first_token = first_token_;
  r.compute = compute_;
  r.other = r.wall - r.queue - r.paused - r.paging - r.first_token - r.compute;
  if (first_token_at_) r.time_to_first_token = Seconds(*first_token_at_ - queued_at);
  r.pauses = pauses_;
  r.swaps = swaps_;
  r.read_bytes = read_bytes_;
  r.written_bytes = written_bytes_;
  return r;
}

std::string Describe(const RequestBreakdown::Report& r) {
  constexpr double kMiB = 1024.0 * 1024.0;
  return std::format(
      "queue {:.3f} s, paging {:.3f} s ({} swaps, restore {:.3f} s, read {:.1f} MiB, wrote "
      "{:.1f} MiB), first-token compute {:.3f} s, compute {:.3f} s, paused {} times {:.3f} s, "
      "other {:.3f} s",
      r.queue, r.paging, r.swaps, r.restore, static_cast<double>(r.read_bytes) / kMiB,
      static_cast<double>(r.written_bytes) / kMiB, r.first_token, r.compute, r.pauses, r.paused,
      r.other);
}

}  // namespace llmp::runtime::api
