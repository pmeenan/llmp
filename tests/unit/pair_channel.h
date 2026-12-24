// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_TESTS_UNIT_PAIR_CHANNEL_H_
#define LLMP_TESTS_UNIT_PAIR_CHANNEL_H_
#include <gtest/gtest.h>

#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

#include "runtime/pair_follower.h"
namespace llmp::runtime::pair {
namespace {
using namespace std::chrono_literals;
struct Pipe {
  std::mutex mutex;
  std::condition_variable cv;
  std::deque<Message> queue;
  bool closed = false;
};
struct Fake final : PairTransport {
  Pipe& in;
  Pipe& out;
  bool drop_ack = false, disconnect = false, lose_echo = false;
  std::optional<Message> delayed;
  std::vector<Deadline> deadlines;
  void DeliverAck() {
    std::lock_guard lock(out.mutex);
    ASSERT_TRUE(delayed);
    out.queue.push_back(std::move(*delayed));
    delayed.reset();
    out.cv.notify_all();
  }
  int go = 0;
  Fake(Pipe& a, Pipe& b) : in(a), out(b) {}
  bool Send(const Message& m, Deadline) override {
    if ((disconnect && std::holds_alternative<SwapReady>(m)) ||
        (lose_echo && std::holds_alternative<PhaseGo>(m))) {
      Close();
      return false;
    }

    if (std::holds_alternative<PhaseGo>(m)) ++go;
    std::lock_guard lock(out.mutex);
    if (out.closed) return false;
    if (drop_ack && std::holds_alternative<SwapAbortAck>(m)) {
      delayed = m;
      return true;
    }
    out.queue.push_back(m);
    out.cv.notify_all();
    return true;
  }
  bool Readable(Deadline end) override {
    std::unique_lock lock(in.mutex);
    return in.cv.wait_until(lock, end, [&] { return !in.queue.empty() || in.closed; });
  }
  std::optional<Message> Receive(Deadline end) override {
    if (!Readable(end)) return {};
    std::lock_guard lock(in.mutex);
    if (in.queue.empty()) return {};
    deadlines.push_back(end);
    auto m = std::move(in.queue.front());
    in.queue.pop_front();
    return m;
  }
  void Close() override {
    for (auto* p : {&in, &out}) {
      std::lock_guard lock(p->mutex);
      p->closed = true;
      p->cv.notify_all();
    }
  }
};
struct Channel {
  Pipe a, b;
  Fake root{a, b}, peer{b, a};
};
}  // namespace
}  // namespace llmp::runtime::pair
#endif
