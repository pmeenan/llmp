// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The media worker (slice P5b): jobs run off the caller's thread, in order,
// bounded, cancellable, and waited for.

#include "runtime/media_worker.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <memory>
#include <thread>
#include <vector>

namespace llmp::runtime {
namespace {

using Job = MediaWorker::Job;

TEST(MediaWorker, RunsJobsOffTheCallersThreadInOrder) {
  MediaWorker worker(4);
  const auto caller = std::this_thread::get_id();
  std::vector<int> order;
  std::atomic<bool> other_thread{true};
  std::vector<std::shared_ptr<Job>> jobs;
  for (int i = 0; i < 3; ++i) {
    jobs.push_back(std::make_shared<Job>([&, i](const std::function<bool()>&) {
      if (std::this_thread::get_id() == caller) other_thread = false;
      order.push_back(i);
      return std::optional<api::Error>{};
    }));
    ASSERT_TRUE(worker.Submit(jobs.back()));
  }
  for (const auto& job : jobs) worker.Wait(*job);
  for (const auto& job : jobs) {
    EXPECT_TRUE(job->done());
    EXPECT_FALSE(job->result().has_value());
  }
  EXPECT_TRUE(other_thread);
  EXPECT_EQ(order, (std::vector<int>{0, 1, 2}));
  EXPECT_EQ(worker.outstanding(), 0u);
}

TEST(MediaWorker, IsBoundedAndCancellable) {
  MediaWorker worker(2);
  std::atomic<bool> started{false};
  // A long job that runs until it is cancelled (polling, as a decode does).
  auto spinning = std::make_shared<Job>([&](const std::function<bool()>& cancelled) {
    started = true;
    while (!cancelled()) std::this_thread::yield();
    return std::optional<api::Error>{api::Error{.status = 400,
                                                .type = "invalid_request_error",
                                                .message = "cancelled",
                                                .param = {},
                                                .code = {}}};
  });
  auto queued = std::make_shared<Job>(
      [](const std::function<bool()>&) { return std::optional<api::Error>{}; });
  ASSERT_TRUE(worker.Submit(spinning));
  ASSERT_TRUE(worker.Submit(queued));
  // A third is refused while two are outstanding.
  auto third = std::make_shared<Job>(
      [](const std::function<bool()>&) { return std::optional<api::Error>{}; });
  EXPECT_FALSE(worker.Submit(third));
  // WaitAny returns at its timeout while nothing is ready.
  const auto before = std::chrono::steady_clock::now();
  worker.WaitAny(std::chrono::milliseconds(20), [&] { return spinning->done(); });
  EXPECT_GE(std::chrono::steady_clock::now() - before, std::chrono::milliseconds(15));
  EXPECT_FALSE(spinning->done());
  // A queued job cancelled before it runs is dropped as cancelled.
  while (!started) std::this_thread::yield();
  queued->Cancel();
  spinning->Cancel();
  worker.Wait(*spinning);
  worker.Wait(*queued);
  EXPECT_TRUE(started);
  ASSERT_TRUE(spinning->result().has_value());
  ASSERT_TRUE(queued->result().has_value());
  EXPECT_EQ(queued->result()->message, "cancelled");
  // Room again.
  EXPECT_TRUE(worker.Submit(third));
  worker.WaitAny(std::chrono::seconds(10), [&] { return third->done(); });
  EXPECT_TRUE(third->done());
}

TEST(MediaWorker, DestructorCancelsQueuedJobsAndJoins) {
  std::atomic<int> ran{0};
  std::atomic<bool> started{false};
  // Runs until cancelled: only the destructor cancels it.
  auto first = std::make_shared<Job>([&](const std::function<bool()>& cancelled) {
    started = true;
    while (!cancelled()) std::this_thread::yield();
    return std::optional<api::Error>{};
  });
  auto second = std::make_shared<Job>([&](const std::function<bool()>&) {
    ++ran;
    return std::optional<api::Error>{};
  });
  {
    MediaWorker worker(2);
    ASSERT_TRUE(worker.Submit(first));
    ASSERT_TRUE(worker.Submit(second));
    while (!started) std::this_thread::yield();
  }
  EXPECT_TRUE(first->done());
  EXPECT_TRUE(first->cancelled());
  ASSERT_TRUE(second->done());
  ASSERT_TRUE(second->result().has_value());
  EXPECT_EQ(second->result()->message, "cancelled");
  EXPECT_EQ(ran.load(), 0);
}

// A cancelled job still queued is dropped by its waiter at once, not after
// the job running ahead of it.
TEST(MediaWorker, WaitDropsACancelledQueuedJobAtOnce) {
  MediaWorker worker(2);
  std::atomic<bool> started{false};
  auto running = std::make_shared<Job>([&](const std::function<bool()>& cancelled) {
    started = true;
    while (!cancelled()) std::this_thread::yield();
    return std::optional<api::Error>{};
  });
  std::atomic<int> ran{0};
  auto queued = std::make_shared<Job>([&](const std::function<bool()>&) {
    ++ran;
    return std::optional<api::Error>{};
  });
  ASSERT_TRUE(worker.Submit(running));
  ASSERT_TRUE(worker.Submit(queued));
  while (!started) std::this_thread::yield();
  queued->Cancel();
  worker.Wait(*queued);  // returns while `running` still runs
  EXPECT_FALSE(running->done());
  ASSERT_TRUE(queued->done());
  ASSERT_TRUE(queued->result().has_value());
  EXPECT_EQ(queued->result()->message, "cancelled");
  EXPECT_EQ(worker.outstanding(), 1u);
  running->Cancel();
  worker.Wait(*running);
  EXPECT_EQ(ran.load(), 0);
  EXPECT_EQ(worker.outstanding(), 0u);
}

}  // namespace
}  // namespace llmp::runtime
