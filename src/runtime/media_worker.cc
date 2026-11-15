// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/media_worker.h"

#include <algorithm>
#include <utility>

namespace llmp::runtime {

MediaWorker::~MediaWorker() {
  {
    const std::scoped_lock lock(mutex_);
    stop_ = true;
    for (const auto& job : queue_) job->Cancel();
    if (running_job_ != nullptr) running_job_->Cancel();
  }
  work_.notify_all();
  if (thread_.joinable()) thread_.join();
}

bool MediaWorker::Submit(std::shared_ptr<Job> job) {
  if (job == nullptr) return false;
  {
    const std::scoped_lock lock(mutex_);
    if (stop_ || queue_.size() + running_ >= capacity_) return false;
    queue_.push_back(std::move(job));
    if (!thread_.joinable()) thread_ = std::thread([this] { Run(); });
  }
  work_.notify_one();
  return true;
}

void MediaWorker::WaitAny(std::chrono::milliseconds timeout, const std::function<bool()>& ready) {
  std::unique_lock lock(mutex_);
  finished_.wait_for(lock, timeout, [&] { return ready(); });
}

void MediaWorker::Wait(Job& job) {
  std::unique_lock lock(mutex_);
  if (job.cancelled()) {
    const auto queued = std::ranges::find_if(
        queue_, [&job](const std::shared_ptr<Job>& q) { return q.get() == &job; });
    if (queued != queue_.end()) {
      const std::shared_ptr<Job> dropped = std::move(*queued);  // kept alive until done
      queue_.erase(queued);
      dropped->run_ = {};
      FinishCancelled(*dropped);
      return;
    }
  }
  finished_.wait(lock, [&] { return job.done(); });
}

void MediaWorker::FinishCancelled(Job& job) {
  job.result_ = api::Error{.status = 499,
                           .type = "invalid_request_error",
                           .message = "cancelled",
                           .param = {},
                           .code = {}};
  job.done_.store(true, std::memory_order_release);
  finished_.notify_all();
}

std::size_t MediaWorker::outstanding() const {
  const std::scoped_lock lock(mutex_);
  return queue_.size() + running_;
}

void MediaWorker::Run() {
  std::unique_lock lock(mutex_);
  for (;;) {
    work_.wait(lock, [&] { return stop_ || !queue_.empty(); });
    if (queue_.empty()) return;  // stopping, nothing left
    std::shared_ptr<Job> job = std::move(queue_.front());
    queue_.pop_front();
    ++running_;
    running_job_ = job.get();
    lock.unlock();
    const std::function<bool()> cancelled = [&job] { return job->cancelled(); };
    std::optional<api::Error> result;
    if (job->cancelled()) {
      result = api::Error{.status = 499,
                          .type = "invalid_request_error",
                          .message = "cancelled",
                          .param = {},
                          .code = {}};
    } else {
      result = job->run_(cancelled);
    }
    job->run_ = {};  // its captures released on this thread, before it is seen done
    lock.lock();
    running_job_ = nullptr;
    job->result_ = std::move(result);
    job->done_.store(true, std::memory_order_release);
    --running_;
    finished_.notify_all();
  }
}

}  // namespace llmp::runtime
