// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Multi-threaded unified reaper tests (D-074): verifies that spawning and
// reaping children from non-main worker threads concurrently with a dedicated
// ReapExited() thread never races, never steals claimed children, and leaves
// no unreaped zombies.

#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "platform/job.h"
#include "platform/process.h"

namespace {

TEST(PlatformReaperTest, ConcurrentWorkersAndReaperNeverRace) {
  constexpr int kWorkerThreads = 4;
  constexpr int kIterationsPerWorker = 20;

  std::atomic<bool> stop_reaper{false};
  std::atomic<int> total_reaped{0};
  std::atomic<int> unclaimed_spawned{0};
  std::atomic<int> capture_failures{0};

  // Dedicated reaper thread continuously calling ReapExited().
  std::thread reaper([&] {
    while (!stop_reaper.load(std::memory_order_relaxed)) {
      total_reaped.fetch_add(llmp::platform::ReapExited(), std::memory_order_relaxed);
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });

  // Worker threads launching both claimed helpers (RunCapturing) and unclaimed
  // short-lived children (fork + _exit) concurrently with the reaper.
  std::vector<std::thread> workers;
  workers.reserve(kWorkerThreads);
  for (int w = 0; w < kWorkerThreads; ++w) {
    workers.emplace_back([&, w] {
      const std::string expected = std::to_string(w);
      const std::vector<std::string> args = {"-c", "echo -n " + expected + "; exit " + expected};
      for (int i = 0; i < kIterationsPerWorker; ++i) {
        // 1. Spawn a claimed child via RunCapturing; ReapExited() must not steal it.
        auto captured = llmp::platform::RunCapturing("/bin/sh", args, {}, 4096, {});
        if (!captured || captured->exit_code != w || captured->out != expected) {
          capture_failures.fetch_add(1, std::memory_order_relaxed);
        }

        // 2. Spawn an unclaimed child that exits immediately; ReapExited() must reap it.
        const pid_t pid = ::fork();
        if (pid == 0) {
          ::_exit(0);
        }
        if (pid > 0) {
          unclaimed_spawned.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }

  for (auto& t : workers) t.join();

  // Drain any remaining unclaimed children until no children remain (ECHILD).
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  int status = 0;
  while (std::chrono::steady_clock::now() < deadline) {
    total_reaped.fetch_add(llmp::platform::ReapExited(), std::memory_order_relaxed);
    if (::waitpid(-1, &status, WNOHANG) == -1 && errno == ECHILD) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }

  stop_reaper.store(true, std::memory_order_relaxed);
  reaper.join();
  total_reaped.fetch_add(llmp::platform::ReapExited(), std::memory_order_relaxed);

  EXPECT_EQ(capture_failures.load(), 0);
  EXPECT_EQ(unclaimed_spawned.load(), kWorkerThreads * kIterationsPerWorker);

  // Confirm no zombie or living children remain.
  EXPECT_EQ(::waitpid(-1, &status, WNOHANG), -1);
  EXPECT_EQ(errno, ECHILD);
}

}  // namespace
