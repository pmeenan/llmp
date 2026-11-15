// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The media worker (slice P5b): one host thread that decodes and fits a
// cohort member's video (and the images beside it) off the node's driver,
// so a long stream's decode, linear in the frames before its last sampled
// one, never holds up the cohort's other members, their output or the
// next request's admission. The driver plans the fit and charges its memory
// first (PlanChatImages); a job then only decodes into its member's own
// storage, which the driver reads only once the job is done (acquire).
//
// Bounded: at most `capacity` jobs outstanding (one a cohort slot), run one
// at a time in submission order. Cancellable: a job's `cancel` is polled at
// every read and packet of its decode; Cancel sets it, Wait returns once the
// job has stopped (its member's storage free to drop). The thread starts
// with the first job and is joined by the destructor, after every
// outstanding job has run or been cancelled.

#ifndef LLMP_RUNTIME_MEDIA_WORKER_H_
#define LLMP_RUNTIME_MEDIA_WORKER_H_

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

#include "runtime/api.h"

namespace llmp::runtime {

class MediaWorker {
 public:
  class Job {
   public:
    // `run` does the work, polling the predicate it is given; its error
    // (or none) is the job's result.
    explicit Job(std::function<std::optional<api::Error>(const std::function<bool()>&)> run)
        : run_(std::move(run)) {}
    Job(const Job&) = delete;
    Job& operator=(const Job&) = delete;
    Job(Job&&) = delete;
    Job& operator=(Job&&) = delete;
    ~Job() = default;

    void Cancel() { cancel_.store(true, std::memory_order_relaxed); }
    bool cancelled() const { return cancel_.load(std::memory_order_relaxed); }
    // Whether it has run (its result and the storage it wrote are visible).
    bool done() const { return done_.load(std::memory_order_acquire); }
    // Its result, once done.
    const std::optional<api::Error>& result() const { return result_; }

   private:
    friend class MediaWorker;
    std::function<std::optional<api::Error>(const std::function<bool()>&)> run_;
    std::atomic<bool> cancel_{false};
    std::atomic<bool> done_{false};
    std::optional<api::Error> result_;
  };

  explicit MediaWorker(std::size_t capacity) : capacity_(capacity) {}
  MediaWorker(const MediaWorker&) = delete;
  MediaWorker& operator=(const MediaWorker&) = delete;
  MediaWorker(MediaWorker&&) = delete;
  MediaWorker& operator=(MediaWorker&&) = delete;
  ~MediaWorker();

  // Queues `job`; false (nothing queued) when `capacity` jobs are
  // outstanding or the worker is stopping.
  bool Submit(std::shared_ptr<Job> job);
  // Until `ready` holds (looked at now and after each job completes), or
  // `timeout` passes.
  void WaitAny(std::chrono::milliseconds timeout, const std::function<bool()>& ready);
  // Until `job` (submitted here) has run or been dropped as cancelled: a
  // cancelled job still queued is dropped at once (done, as cancelled),
  // so a waiter never waits out the job running ahead of it.
  void Wait(Job& job);
  std::size_t outstanding() const;

 private:
  void Run();
  // Its result as cancelled, published (mutex_ held).
  void FinishCancelled(Job& job);

  const std::size_t capacity_;
  mutable std::mutex mutex_;
  std::condition_variable work_;      // the thread: a job queued, or stop
  std::condition_variable finished_;  // waiters: a job completed
  std::deque<std::shared_ptr<Job>> queue_;
  std::size_t running_ = 0;
  Job* running_job_ = nullptr;  // the destructor cancels it
  bool stop_ = false;
  std::thread thread_;
};

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_MEDIA_WORKER_H_
