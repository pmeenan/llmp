// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_RUNTIME_PAIR_FOLLOWER_H_
#define LLMP_RUNTIME_PAIR_FOLLOWER_H_

#include "runtime/pair_conductor.h"
namespace llmp::runtime::pair {
class Follower {
 public:
  Follower(Hooks& hooks, Identity self, Timeout timeout = std::chrono::seconds(30))
      : hooks_(hooks), self_(std::move(self)), timeout_(timeout) {}
  // Serve one connection until Stop or a fault. Idle waits use the supplied
  // heartbeat allowance, independent of the preparation deadline.
  bool Run(PairTransport&, Timeout idle = std::chrono::minutes(5));

 private:
  Deadline End() const { return Clock::now() + timeout_; }
  bool Handle(const Message&);
  bool Prepare(const PrepareSwap&);
  bool Release(const SwapAbort&);
  Hooks& hooks_;
  Identity self_;
  Timeout timeout_;
  PairTransport* link_ = nullptr;
  std::uint64_t session_ = 0, high_ = 0, phase_ = 0, peer_ = 0;
  std::uint64_t received_ = 0;
  bool active_ = false, pending_ = false;
  std::optional<Precheck> checked_;
  std::optional<SwapReady> ready_;
  std::optional<SwapAbortAck> ack_;
  std::optional<PhaseBegin> begin_;
  std::optional<Record> record_;
};
}  // namespace llmp::runtime::pair
#endif  // LLMP_RUNTIME_PAIR_FOLLOWER_H_
